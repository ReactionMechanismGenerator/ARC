"""
A module for working with levels of theory.
"""

import copy
import os
import re
from collections.abc import Iterable

from arc.common import ARC_PATH, get_logger, get_ordered_intersection_of_two_lists, read_yaml_file
from arc.imports import settings


logger = get_logger()

levels_ess, supported_ess = settings['levels_ess'], settings['supported_ess']
default_levels_of_theory = settings['default_levels_of_theory']

# ``block`` args whose values are case-sensitive (filesystem paths, shell commands, queue names) and
# must not be lowercased along with the rest of a level's args. Consumed by the ASE job adapter when
# running queue jobs (see ASEAdapter.determine_submit_config).
CASE_SENSITIVE_BLOCK_ARGS = ('python', 'env_setup', 'queue', 'gpu_resource')

# Dunning basis sets for which ORCA ships a matching /C correlation fitting set:
# cc-pVnZ, aug-cc-pVnZ, cc-pwCVnZ, aug-cc-pwCVnZ, each optionally with a -PP suffix.
# Orbital basis sets ORCA ships a /C correlation fitting set for. Valid for ORCA 5 and 6: taken from the ORCA 5.0.3
# manual (Table 6.4) and the ORCA 6.0 manual ("Basis Sets"), whose lists match. ORCA 4 has fewer: its 4.0.1 and 4.1.2
# manuals do not list def2-SVPD/C. If ORCA rejects a set chosen here, troubleshooting resubmits once with AutoAux.
DEF2_WITH_C_FIT = {'def2-svp', 'def2-tzvp', 'def2-tzvpp', 'def2-qzvpp',
                   'def2-svpd', 'def2-tzvpd', 'def2-tzvppd', 'def2-qzvppd'}
DUNNING_WITH_C_FIT_REGEX = re.compile(r'^(aug-)?cc-p(v[dtq56]z|wcv[dtq5]z|(wc)?v[dtq]z-pp)$')


class Level(object):
    """
    Uniquely defines the settings used for a quantum calculation level of theory.
    Either ``repr`` or ``method`` must be specified.

    Args:
        repr (str, dict, Level optional): A dictionary or a simple string representation of the level of theory,
                                          e.g. "wb97xd/def2-tzvp", or {'method': 'b3lyp', 'basis': '6-31g'}.
                                          Not in ``LevelOfTheory``.
        method (str, optional): Quantum chemistry method.
        basis (str, optional): Basis set.
        auxiliary_basis (str, optional): Auxiliary basis set for correlated methods.
        dispersion (str, optional): The DFT dispersion info (if not already included in method).
        cabs (str, optional): Complementary auxiliary basis set for F12 calculations.
        method_type (str, optional): The level of theory method type (DFT, wavefunction, force field, semi-empirical,
                                     or composite). Not in ``LevelOfTheory``.
        software (str, optional): Quantum chemistry software.
        software_version (int | float | str, optional): Quantum chemistry software version.
        solvation_method (str, optional): Solvation method.
        solvent (str, optional): The solvent. Values are strings of "known" solvents, see https://gaussian.com/scrf/.
        solvation_scheme_level (Level, optional): A Level class representing the level of theory to calculate a
                                                  solvation energy correction at. Not in ``LevelOfTheory``.
        args (dict[dict[str, str]], optional): Additional arguments provided to the software.
                                               Different than the ``args`` in ``LevelOfTheory``.
        compatible_ess (list, optional): Entries are names of compatible ESS. Not in ``LevelOfTheory``.
        year (int, optional): Optional 4-digit year suffix for differentiating methods such as b97d3/b97d32023.
    """

    def __init__(self,
                 repr: str | dict | Level | None = None,
                 method: str | None = None,
                 basis: str | None = None,
                 auxiliary_basis: str | None = None,
                 dispersion: str | None = None,
                 cabs: str | None = None,
                 method_type: str | None = None,
                 software: str | None = None,
                 software_version: int | float | str | None = None,
                 compatible_ess: list[str] | None = None,
                 solvation_method: str | None = None,
                 solvent: str | None = None,
                 solvation_scheme_level: Level | None = None,
                 args: dict[str, str] | Iterable | str | None = None,
                 year: int | None = None,
                 ):
        self.repr = repr
        self.method = method
        if self.repr is not None and self.method is not None:
            raise ValueError(f'Either repr or method must be specified, not both.\n'
                             f'Got: "{self.repr}" and "{self.method}".')
        if self.repr is None and self.method is None:
            raise ValueError('Either repr or method must be specified, got neither.')

        self.basis = basis
        self.auxiliary_basis = auxiliary_basis
        self.dispersion = dispersion
        self.cabs = cabs
        self.method_type = method_type
        self.software = software
        self.software_version = software_version
        self.compatible_ess = compatible_ess
        self.solvation_method = solvation_method
        self.solvent = solvent
        if isinstance(solvation_scheme_level, (dict, str)):
            solvation_scheme_level = Level(repr=solvation_scheme_level)
        if solvation_scheme_level is not None \
                and (solvation_scheme_level.solvent is not None
                     or solvation_scheme_level.solvation_method is not None
                     or solvation_scheme_level.solvation_scheme_level is not None):
            raise ValueError('Cannot represent a solvation_scheme_level which itself has solvation attributes.')
        self.solvation_scheme_level = solvation_scheme_level
        if (self.solvation_method is None) != (self.solvent is None):
            raise ValueError(
                'Both solvation method and solvent must be defined together, or both must be None. '
                f'Got solvation method = "{self.solvation_method}", solvent = "{self.solvent}".'
            )
        if year is not None:
            self.year = int(year)
            if self.year < 1000 or self.year > 9999:
                raise ValueError(f'year must be a 4-digit integer (1000-9999), got {self.year}.')
        else:
            self.year = None
        self.args = args or {'keyword': dict(), 'block': dict()}

        if self.repr is not None:
            self.build()

        self.lower()
        self.set_default_dlpno_auxiliary_basis()

        if self.method_type is None:
            self.deduce_method_type()
        if self.dispersion is not None and self.method_type not in ['dft', 'composite']:
            raise ValueError(f'Dispersion is only allowed for DFT (or composite) methods, got {self.dispersion} '
                             f'for {self.method} which is a {self.method_type}')
        if self.software is None:
            # it wasn't set by the user, try determining it
            self.deduce_software()

    def __eq__(self, other: Level) -> bool:
        """
        Determine equality between Level object instances.
        """
        if isinstance(other, Level):
            return str(self) == str(other)
        return False

    def __str__(self) -> str:
        """
        Return a humane-readable string representation of the object.

        Returns:
            str: The level of theory string representation.
        """
        return self.string_representation()

    def string_representation(self, include_args: bool = True) -> str:
        """
        Return a humane-readable string representation of the object.

        Args:
            include_args (bool, optional): Whether to include the software-specific ``args``.
                                           Keyword args are listed in sorted key order, block args in the given order.

        Returns:
            str: The level of theory string representation.
        """
        str_ = self.method
        if self.basis is not None:
            str_ += f'/{self.basis}'
        if self.year is not None:
            str_ += f', year: {self.year}'
        if self.auxiliary_basis is not None:
            str_ += f', auxiliary_basis: {self.auxiliary_basis}'
        if self.dispersion is not None:
            str_ += f', dispersion: {self.dispersion}'
        if self.cabs is not None:
            str_ += f', cabs: {self.cabs}'
        if self.solvation_method is not None:
            str_ += f', solvation_method: {self.solvation_method}'
            if self.solvent is not None:
                str_ += f', solvent: {self.solvent}'
            if self.solvation_scheme_level is not None:
                str_ += f", solvation_scheme_level: '{str(self.solvation_scheme_level)}'"
        if self.software is not None:
            str_ += f', software: {self.software}'
            if self.software_version is not None:
                str_ += f', software_version: {self.software_version}'
        if include_args and self.args is not None and any([val for val in self.args.values()]):
            for key, arg in self.args.items():
                if arg:
                    if key == 'keyword' and isinstance(arg, dict):
                        arg = dict(sorted(arg.items()))
                    str_ += f', {key} args: {arg}'
        return str_

    def copy(self):
        """
        A method to create a copy of the object.

        Returns:
            Level: A copy of the object.
        """
        return Level(repr=self.as_dict())

    def get_args(self) -> dict:
        """
        A method to get the args of the object, detached from it.

        Returns:
            dict: A deep copy of the args, which can be mutated without affecting this object.
        """
        return copy.deepcopy(self.args)

    def simple(self) -> str:
        """
        Return a simple humane-readable string representation of the object.

        Returns:
            str: The simple level of theory string representation.
        """
        str_ = self.method
        if self.basis is not None:
            str_ += f'/{self.basis}'
        if self.year is not None:
            str_ += f' ({self.year})'
        return str_

    def as_dict(self) -> dict:
        """
        Returns a minimal dictionary representation from which the object can be reconstructed.
        Useful for ARC restart files.
        """
        original_dict = self.__dict__
        clean_dict = {}
        for key, val in original_dict.items():
            if (val is not None and key != 'args') or (key == 'args' and any(v for v in self.args.values())):
                clean_dict[key] = val
        return clean_dict

    def build(self):
        """
        Assign object attributes from a dictionary representation of the object or a simple string ("method/basis").
        Useful for ARC restart files.
        """
        level_dict = {'method': '',
                      'basis': None,
                      'auxiliary_basis': None,
                      'dispersion': None,
                      'cabs': None,
                      'method_type': None,
                      'software': None,
                      'software_version': None,
                      'compatible_ess': None,
                      'solvation_method': None,
                      'solvent': None,
                      'solvation_scheme_level': None,
                      'args': None,
                      'year': None}
        allowed_keys = list(level_dict.keys())

        if isinstance(self.repr, str):
            if ' ' in self.repr:
                # illegal inputs like 'dlpno-ccsd(t)/def2-svp def2-svp/c' or 'b3 lyp'
                raise ValueError(f'{self.repr} has empty spaces. Please use a dictionary format '
                                 f'to clearly specify method, basis, auxiliary basis, and dispersion in this case. '
                                 f'See documentation for more details.')
            if self.repr.count('/') >= 2:
                # illegal inputs like 'dlpno-ccsd(t)/def2-svp/def2-svp/c'
                raise ValueError(f'{self.repr} has multiple slashes. Please use a dictionary format '
                                 f'to specify method, basis, auxiliary basis, and dispersion in this case. '
                                 f'See documentation for more details.')
            if '/' not in self.repr:
                # e.g., 'AM1', 'XTB', 'CBS-QB3'
                # Note that this function is not designed to distinguish between composite and semi-empirical methods.
                level_dict['method'] = self.repr
            else:
                splits = self.repr.split('/')
                level_dict['method'] = splits[0]
                if len (splits) > 1:
                    level_dict['basis'] = splits[1]

        elif isinstance(self.repr, dict):
            # also treats representations of LevelOfTheory.as_dict from a restart file
            if 'method' not in self.repr.keys():
                raise ValueError(f'The repr dictionary argument must at least have a "method" key, got:\n{self.repr}')
            for key, value in self.repr.items():
                if key in allowed_keys and value:
                    level_dict[key] = value
                elif key not in allowed_keys:
                    raise ValueError(f'Got an illegal key "{key}" in level of theory dictionary representation'
                                     f'\n{self.repr}')

        elif isinstance(self.repr, Level):
            level_dict = self.repr.as_dict()

        else:
            raise ValueError(f'The repr argument must be either a string, a dictionary or a Level type.\n'
                             f'Got {self.repr} which is a {type(self.repr)}.')

        self.repr = None  # reset
        self.__init__(**level_dict)

    def lower(self):
        """
        Set arguments to lowercase.
        """
        self.method = self.method.lower()
        if self.basis is not None:
            self.basis = self.basis.lower()
        if self.auxiliary_basis is not None:
            self.auxiliary_basis = self.auxiliary_basis.lower()
        if self.dispersion is not None:
            self.dispersion = self.dispersion.lower()
        if self.cabs is not None:
            self.cabs = self.cabs.lower()
        if self.method_type is not None:
            self.method_type = self.method_type.lower()
        if self.software is not None:
            self.software = self.software.lower()
        if isinstance(self.software_version, str):
            self.software_version = self.software_version.lower()
        if self.solvation_method is not None:
            self.solvation_method = self.solvation_method.lower()
        if self.solvent is not None:
            self.solvent = self.solvent.lower()

        args = {'keyword': dict(), 'block': dict()}

        # 1st level dict, set self.args in place
        if isinstance(self.args, (list, tuple)):
            for arg in self.args:
                if not isinstance(arg, str):
                    raise ValueError(f'All entries in the args argument must be strings.\n'
                                     f'Got {arg} which is a {type(arg)} in {self.args}.')
            self.args = ' '.join([arg.lower() for arg in self.args])
        if isinstance(self.args, str):
            self.args = {'keyword': {'general': args.lower()}, 'block': dict()}
        elif self.args is not None and not isinstance(args, dict):
            raise ValueError(f'The args argument must be either a string, an iterable or a dictionary.\n'
                             f'Got {self.args} which is a {type(self.args)}.')

        # 2nd level dict, set in args, then transfer to self.args
        for key1, val1 in self.args.items():
            args[key1.lower()] = dict()
            if isinstance(val1, dict):
                for key2, val2 in val1.items():
                    new_val2 = str(val2) if isinstance(val2, (int, float)) else val2
                    if not isinstance(new_val2, str):
                        raise ValueError(f'All entries in the args argument must be str, int, or float types.\n'
                                         f'Got {new_val2} which is a {type(new_val2)} in {self.args}.')
                    keep_case = key1.lower() == 'block' and key2.lower() in CASE_SENSITIVE_BLOCK_ARGS
                    args[key1.lower()][key2.lower()] = new_val2 if keep_case else new_val2.lower()
            elif isinstance(val1, str):
                args[key1.lower()]['general'] = val1.lower()
            elif isinstance(val1, (list, tuple)):
                for v1 in val1:
                    if not isinstance(v1, str):
                        raise ValueError(f'All entries in the args argument must be strings.\n'
                                         f'Got {v1} which is a {type(v1)} in {self.args}.')
                args['keyword']['general'] = ' '.join([v1.lower() for v1 in val1])
            else:
                raise ValueError(f'Values of the args dictionary must be either dictionaries, strings, or lists, '
                                 f'got {val1} which is a {type(val1)}.')

        self.args = args

    def set_default_dlpno_auxiliary_basis(self) -> None:
        """
        Set or repair the auxiliary basis set of a DLPNO level using ``repair_dlpno_auxiliary_basis``, logging one
        warning when it changes. ORCA aborts a DLPNO job that has no correlation fitting set it can use.
        Called after ``build()``, so the inner construction sets the value (and warns); the outer one and any later
        rebuild or copy find a fitting set already in place and leave it.
        The /C and AutoAux names are ORCA's, so a level explicitly set to run in another ESS is left alone
        (a level with no software yet is repaired, since DLPNO levels are deduced to run in ORCA).
        """
        if 'dlpno' not in self.method or self.software not in (None, 'orca'):
            return
        new_auxiliary_basis = repair_dlpno_auxiliary_basis(basis=self.basis, auxiliary_basis=self.auxiliary_basis)
        if new_auxiliary_basis is None or new_auxiliary_basis == self.auxiliary_basis:
            return
        old_auxiliary_basis, self.auxiliary_basis = self.auxiliary_basis, new_auxiliary_basis
        if old_auxiliary_basis:
            logger.warning(f'The auxiliary basis set {old_auxiliary_basis} given for the DLPNO level '
                           f'{self.method}/{self.basis} is not a correlation fitting set (ORCA needs a /C set or '
                           f'AutoAux). ARC will use {self.auxiliary_basis}. '
                           f'Set `auxiliary_basis` in the level of theory to use a different one.')
        elif self.auxiliary_basis == 'autoaux':
            logger.warning(f'No auxiliary basis set was given for {self.method}/{self.basis}, and ORCA has no '
                           f'matching /C fitting set for {self.basis}. ARC will use ORCA\'s AutoAux, which generates '
                           f'one (up to twice the size of a hand-optimized /C set, so the job may run slower). '
                           f'Set `auxiliary_basis` in the level of theory to use a different one.')
        else:
            logger.warning(f'No auxiliary basis set was given for the DLPNO level {self.method}/{self.basis}. '
                           f'ARC will use {self.auxiliary_basis}, ORCA\'s matching correlation fitting set. '
                           f'Set `auxiliary_basis` in the level of theory to use a different one.')

    def warn_if_year_set(self, attr_name: str):
        """
        Warn if ``year`` is set on this Level. The ``year`` attribute only affects Arkane
        database matching and is ignored on non-``arkane_level_of_theory`` levels.

        Args:
            attr_name (str): The name of the attribute this Level is assigned to (for the warning message).
        """
        if self.year is not None:
            logger.warning(
                f'The "year" attribute on {attr_name} ({self.simple()}) has no effect. '
                f'Year is only used for Arkane database matching via arkane_level_of_theory.'
            )

    def deduce_method_type(self):
        """
        Determine the model chemistry type:
        DFT, wavefunction, force field, semi-empirical, or composite
        """
        # Markers are matched as substrings, so a short one fires inside an unrelated name.
        # The wave function markers are the shortest and are matched last for that reason;
        # the semi-empirical ones are spelled out in full ('am1' rather than 'am', which also
        # matches 'cam-b3lyp' and 'amber').
        wave_function_methods = ['hf', 'cc', 'ci', 'mp2', 'mp3', 'cp', 'cep', 'nevpt', 'dmrg', 'ri', 'cas', 'ic', 'mr',
                                 'bd', 'mbpt']
        semiempirical_methods = ['am1', 'pm3', 'pm6', 'pm7', 'zindo', 'mndo', 'xtb', 'nddo']
        force_field_methods = ['amber', 'mmff', 'dreiding', 'uff', 'qmdff', 'gfn', 'gaff', 'ghemical', 'charmm', 'ani']
        # all composite methods supported by Gaussian
        composite_methods = ['cbs-4m', 'cbs-qb3', 'cbs-qb3-paraskevas', 'rocbs-qb3', 'cbs-apno', 'w1u', 'w1ro', 'w1bd',
                             'g1', 'g2', 'g3', 'g4', 'g2mp2', 'g3mp2', 'g3b3', 'g3mp2b3', 'g4mp2']
        # Composite methods
        if self.method in composite_methods:
            self.method_type = 'composite'
        # Special cases
        elif self.method in ['m06hf', 'm06-hf']:
            self.method_type = 'dft'
        # General cases
        elif any(ff_method in self.method for ff_method in force_field_methods):
            self.method_type = 'force_field'
        elif any(sm_method in self.method for sm_method in semiempirical_methods):
            self.method_type = 'semiempirical'
        elif any(wf_method in self.method for wf_method in wave_function_methods):
            self.method_type = 'wavefunction'
        else:
            # assume DFT
            self.method_type = 'dft'

    def deduce_software(self,
                        job_type: str | None = None):
        """
        Deduce the ESS to be used for a given level of theory.
        Populates the .software attribute.

        Args:
            job_type (str, optional): An ARC job type, assists in determining the software.
        """
        if self.software is not None and job_type is None:
            return

        # UMA (run via the ASE adapter; 'uma' resolves to UMA_LATEST_MODEL; specific checkpoints named explicitly)
        if self.method in ('uma', 'uma-s-1', 'uma-s-1p1', 'uma-s-1p2', 'uma-m-1p1'):
            self.software = 'ase'
            return

        # OneDMin
        if job_type == 'onedmin':
            if 'onedmin' not in supported_ess:
                raise ValueError(f'Could not find the OneDMin software to compute Lennard-Jones parameters.\n'
                                 f'levels_ess is:\n{levels_ess}')
            self.software = 'onedmin'

        # QChem
        if job_type == 'orbitals':
            # currently we only have a script to print orbitals on QChem,
            # could/should be elaborated to additional ESS
            if 'qchem' not in supported_ess:
                raise ValueError(f'Could not find the QChem software to compute molecular orbitals.\n'
                                 f'levels_ess is:\n{levels_ess}')
            self.software = 'qchem'

        # Orca
        if 'dlpno' in self.method:
            if 'orca' not in supported_ess:
                raise ValueError(f'Could not find Orca to run a DLPNO job.\nlevels_ess is:\n{levels_ess}')
            self.software = 'orca'

        # Gaussian
        if self.method_type == 'composite' or job_type == 'composite' or job_type == 'irc' \
                or any([sum(['iop' in value.lower() for value in subdict.values()]) for subdict in self.args.values()]):
            if 'gaussian' not in supported_ess:
                raise ValueError(f'Could not find Gaussian to run the {self.method}.\n'
                                 f'levels_ess is:\n{levels_ess}')
            self.software = 'gaussian'

        # TorchANI
        if 'torchani' in self.method:
            self.software = 'torchani'

        # xTB
        if 'xtb' in self.method or 'gfn' in self.method:
            self.software = 'xtb'

        # User phrases from settings (levels_ess)
        if self.software is None:
            for ess, phrase_list in levels_ess.items():
                for phrase in phrase_list:
                    if self.software is None and \
                            (phrase in self.method or self.basis is not None and phrase in self.basis):
                        self.software = ess.lower()

        if self.software is None:
            preferred_ess_order = ['gaussian', 'qchem', 'orca', 'molpro', 'terachem', 'cfour']

            if self.method_type in ['force_field', 'semiempirical']:
                preferred_ess_order = ['gaussian', 'qchem', 'orca', 'molpro', 'terachem']
            elif self.method_type in ['wavefunction']:
                preferred_ess_order = ['molpro', 'gaussian', 'orca', 'cfour', 'qchem']
            elif self.method_type in ['composite']:
                preferred_ess_order = ['gaussian']
            elif self.method_type in ['dft']:
                preferred_ess_order = ['gaussian', 'qchem', 'terachem', 'orca']

            self.determine_compatible_ess()
            relevant_software = get_ordered_intersection_of_two_lists(self.compatible_ess, supported_ess)
            self.software = get_ordered_intersection_of_two_lists(preferred_ess_order, relevant_software)[0] \
                if relevant_software else None

    def determine_compatible_ess(self):
        """
        Determine compatible ESS.
        """
        if self.compatible_ess is None:
            # Don't append if the user already specified a restricted list.
            self.compatible_ess = list()
            ess_methods = read_yaml_file(path=os.path.join(ARC_PATH, 'data', 'ess_methods.yml'))
            ess_methods = {ess: [method.lower() for method in methods] for ess, methods in ess_methods.items()}
            for ess in supported_ess:
                if ess in ess_methods and self.method in ess_methods[ess]:
                    self.compatible_ess.append(ess)


def get_default_dlpno_auxiliary_basis(basis: str) -> str:
    """
    Get the default auxiliary (correlation fitting) basis set for a DLPNO calculation in ORCA.
    The /C list is valid for ORCA 5 and 6 (see ``DEF2_WITH_C_FIT``).

    Args:
        basis (str): The orbital basis set, e.g., 'def2-tzvp' or 'cc-pvtz'.

    Returns:
        str: ``'<basis>/c'`` for def2 and Dunning basis sets that ORCA ships a /C set for, ``'autoaux'`` otherwise.
    """
    basis_lower = basis.lower()
    if basis_lower and _has_a_c_fitting_set(basis_lower):
        return f'{basis_lower}/c'
    return 'autoaux'


def _has_a_c_fitting_set(basis: str) -> bool:
    """
    Whether ORCA ships a matching /C correlation fitting set for a (lowercase) orbital basis set.
    Valid for ORCA 5 and 6; ORCA 4 lacks some of these sets (see ``DEF2_WITH_C_FIT``).

    Args:
        basis (str): The lowercase orbital basis set.

    Returns:
        bool: ``True`` for the sets in ``DEF2_WITH_C_FIT`` (with or without the dash after 'def2') and
              ``DUNNING_WITH_C_FIT_REGEX``.
    """
    return re.sub(r'^def2(?!-)', 'def2-', basis) in DEF2_WITH_C_FIT or DUNNING_WITH_C_FIT_REGEX.match(basis) is not None


def repair_dlpno_auxiliary_basis(basis: str | None, auxiliary_basis: str | None) -> str | None:
    """
    Get the auxiliary basis set a DLPNO calculation in ORCA should use, keeping the user's choice where it is usable.
    The auxiliary basis set may hold several whitespace-separated sets (e.g., 'def2-tzvp/c def2/j').

    Rules, in order:
        - No auxiliary basis set: the default for the orbital basis set (see ``get_default_dlpno_auxiliary_basis``).
        - Any correlation fitting set ('/c', '-mp2fit', 'autoaux'): kept as given.
        - Any Coulomb fitting set ('/j', '/jk'): kept as given; ARC does not guess, troubleshooting is the net.
        - Otherwise the first set is not a fitting set: it becomes '<set>/c' if ORCA ships one for it,
          else the default for the orbital basis set.

    Args:
        basis (str, optional): The orbital basis set.
        auxiliary_basis (str, optional): The auxiliary basis set(s) given.

    Returns:
        str | None: The auxiliary basis set to use, or ``None`` if there is no answer (no orbital basis set to go by).
    """
    tokens = auxiliary_basis.lower().split() if auxiliary_basis else list()
    default = get_default_dlpno_auxiliary_basis(basis) if basis else None
    if not tokens:
        return default
    if any(token.endswith(('/c', '-mp2fit')) or token == 'autoaux' for token in tokens):
        return auxiliary_basis
    if any(token.endswith(('/j', '/jk')) for token in tokens):
        return auxiliary_basis
    if _has_a_c_fitting_set(tokens[0]):
        return ' '.join([f'{tokens[0]}/c'] + tokens[1:])
    return default


def get_freq_level_for_composite_method(composite_method: str | Level) -> str:
    """
    Get the frequency level of theory prescribed by a composite method.

    Each composite protocol defines its own frequency level, and the scale factor stored for it in
    ``data/freq_scale_factors.yml`` is that protocol's own ZPE scale factor times 1.014. Computing
    the frequencies at some other level therefore applies a factor fitted against a different
    basis, in a job that converges and terminates normally, so this mapping raises on an unknown
    composite rather than falling back to an arbitrary default.

    Args:
        composite_method (str | Level): The composite method.

    Raises:
        ValueError: If the prescribed frequency level for ``composite_method`` is not known.

    Returns:
        str: The frequency level of theory to use with this composite method.
    """
    method = composite_method.method if isinstance(composite_method, Level) else str(composite_method).lower()
    freq_levels = default_levels_of_theory['freq_for_composite']
    if isinstance(freq_levels, str):
        # A local ~/.arc/settings.py that overrides default_levels_of_theory predates this mapping
        # and still carries a single level for every composite. Honor it rather than breaking the
        # user's run, but say plainly what it costs: this is the mispairing the mapping exists to
        # prevent, and it cannot be detected from the output of the job it corrupts.
        logger.warning(f'Your local ~/.arc/settings.py sets default_levels_of_theory["freq_for_composite"] '
                       f'to the single level {freq_levels!r}, which predates per-composite frequency '
                       f'levels. Using it for {method!r}.\nIf {method!r} does not prescribe that level, its '
                       f'frequency scale factor is being applied to frequencies from a different basis. '
                       f'Update ~/.arc/settings.py to a {{composite: level}} mapping, or set `freq_level` '
                       f'explicitly in the input file.')
        return freq_levels
    if method not in freq_levels:
        raise ValueError(f'Cannot determine the frequency level prescribed by the composite method '
                         f'{method!r}: it is not in default_levels_of_theory["freq_for_composite"] '
                         f'(known: {sorted(freq_levels.keys())}).\n'
                         f'ARC will not guess one, since the frequency scale factor stored for a composite '
                         f'method is that protocol\'s own ZPE scale factor and pairing it with another '
                         f'protocol\'s frequency level fails silently.\n'
                         f'Specify `freq_level` explicitly in the input file to proceed.')
    return freq_levels[method]


def get_freq_scale_factor_key(level: str | dict | Level) -> str:
    """
    Get the key under which a level of theory is stored in ``data/freq_scale_factors.yml``.
    The key is the level of theory string representation without the software-specific ``args``.

    Args:
        level (str | dict | Level): The level of theory.

    Returns:
        str: The frequency scale factor database key.
    """
    if isinstance(level, dict):
        level = Level(repr=level)
    if isinstance(level, Level):
        return level.string_representation(include_args=False)
    return str(level)


def assign_frequency_scale_factor(level: str | Level) -> float | None:
    """
    Assign a frequency scaling factor to a level of theory.

    Args:
        level (str | Level): The level of theory.

    Returns:
        float | None: The frequency scaling factor.
    """
    freq_scale_factors = read_yaml_file(os.path.join(ARC_PATH, 'data', 'freq_scale_factors.yml'))['freq_scale_factors']
    if isinstance(level, str):
        entry = freq_scale_factors.get(level)
        if entry is not None:
            return entry['factor'] if isinstance(entry, dict) else entry
        try:
            level = Level(repr=level)
        except ValueError:
            # A string ARC cannot parse as a level has no scale factor on file.
            return None
    entry = freq_scale_factors.get(get_freq_scale_factor_key(level))
    if entry is not None:
        return entry['factor'] if isinstance(entry, dict) else entry
    return None
