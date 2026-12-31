"""
A module for working with levels of theory.
"""

import copy
import os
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

ESS_METHOD_SPELLINGS = (
    {'gaussian': 'm062x', 'qchem': 'm06-2x'},
    {'gaussian': 'wb97xd', 'qchem': 'wb97x-d'},
    {'gaussian': 'm06hf', 'qchem': 'm06-hf'},
    {'gaussian': 'm06l', 'qchem': 'm06-l'},
    {'gaussian': 'm052x', 'qchem': 'm05-2x'},
    {'gaussian': 'm08hx', 'qchem': 'm08-hx'},
    {'gaussian': 'b97d', 'qchem': 'b97-d'},
    {'gaussian': 'mn15l', 'qchem': 'mn15-l'},
    {'gaussian': 'mn12l', 'qchem': 'mn12-l'},
    {'gaussian': 'mn12sx', 'qchem': 'mn12-sx'},
    {'gaussian': 'n12sx', 'qchem': 'n12-sx'},
    {'gaussian': 'm11l', 'qchem': 'm11-l'},
    {'gaussian': 'sogga11x', 'qchem': 'sogga11-x'},
    {'gaussian': 'pbe1pbe', 'qchem': 'pbe0'},
)


def get_ess_method_spellings(method: str | None) -> dict[str, str]:
    """
    Get the spellings of a method by ESS, from the entry of ``ESS_METHOD_SPELLINGS`` that has the method.
    The comparison is case-insensitive.

    Args:
        method (str): The method name, in the spelling of any ESS.

    Returns:
        dict[str, str]: Keys are ESS, values are their spellings of the method. Empty if no entry has the method.
    """
    if method:
        for spellings in ESS_METHOD_SPELLINGS:
            if method.lower() in spellings.values():
                return dict(spellings)
    return dict()


def get_ess_method_spelling(method: str | None, software: str | None) -> str | None:
    """
    Get the spelling an ESS uses for a method that ESSs spell differently, according to ``ESS_METHOD_SPELLINGS``.
    The comparison is case-insensitive.

    Args:
        method (str): The method name, in the spelling of any ESS.
        software (str): The ESS.

    Returns:
        str | None: The method as ``software`` writes it, or ``method`` unchanged if no entry of
                    ``ESS_METHOD_SPELLINGS`` has ``method`` or if that entry has no spelling for ``software``.
    """
    if not software:
        return method
    return get_ess_method_spellings(method).get(software.lower(), method)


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
        check_levels_ess (bool, optional): Whether deducing the software raises when the method or basis matches a
                                           ``levels_ess`` phrase of a program not in ``supported_ess``. If ``False``,
                                           that program is assigned. Not stored on the object.

    Once the software is known, ``method`` is stored in that software's spelling (see ``ESS_METHOD_SPELLINGS``).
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
                 check_levels_ess: bool = True,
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
            self.build(check_levels_ess=check_levels_ess)

        self.lower()

        if self.method_type is None:
            self.deduce_method_type()
        if self.dispersion is not None and self.method_type not in ['dft', 'composite']:
            raise ValueError(f'Dispersion is only allowed for DFT (or composite) methods, got {self.dispersion} '
                             f'for {self.method} which is a {self.method_type}')
        if self.software is None:
            # it wasn't set by the user, try determining it
            self.deduce_software(check_levels_ess=check_levels_ess)
        self.method = get_ess_method_spelling(self.method, self.software)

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

    def build(self, check_levels_ess: bool = True):
        """
        Assign object attributes from a dictionary representation of the object or a simple string ("method/basis").
        Useful for ARC restart files.

        Args:
            check_levels_ess (bool, optional): Whether deducing the software raises when the method or basis matches a
                                               ``levels_ess`` phrase of a program not in ``supported_ess``.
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
        self.__init__(**level_dict, check_levels_ess=check_levels_ess)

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
            self.args = {'keyword': {'general': self.args.lower()}, 'block': dict()}
        elif self.args is not None and not isinstance(self.args, dict):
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
                        job_type: str | None = None,
                        check_levels_ess: bool = True,
                        ):
        """
        Deduce the ESS to be used for a given level of theory.
        Populates the .software attribute, and stores ``method`` in the spelling of that software
        (see ``ESS_METHOD_SPELLINGS``).

        Args:
            job_type (str, optional): An ARC job type, assists in determining the software.
            check_levels_ess (bool, optional): Whether a method or basis that matches a ``levels_ess`` phrase of a
                                               program not in ``supported_ess`` raises. If ``False``, that program
                                               is assigned.

        Raises:
            ValueError: If ``job_type`` is ``'onedmin'`` and OneDMin is not in ``supported_ess``;
                        if ``job_type`` is ``'orbitals'`` and Q-Chem is not in ``supported_ess``;
                        if the method is a DLPNO method and ORCA is not in ``supported_ess``;
                        if the method or ``job_type`` is composite, ``job_type`` is ``'irc'`` and the software is
                        neither Q-Chem nor ORCA, or the args contain an IOp, and Gaussian is not in ``supported_ess``;
                        if the software is not otherwise set, ``check_levels_ess`` is ``True``, and the method or
                        basis matches a ``levels_ess`` phrase of a program not in ``supported_ess``.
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
        if self.method_type == 'composite' or job_type == 'composite' \
                or (job_type == 'irc' and self.software not in ('qchem', 'orca')) \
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
            match = match_levels_ess(self.method, self.basis)
            if match is not None:
                phrase, ess = match
                if check_levels_ess and ess not in supported_ess:
                    raise ValueError(self.unsupported_levels_ess_message(phrase=phrase, ess=ess))
                self.software = ess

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
        self.method = get_ess_method_spelling(self.method, self.software)

    def determine_compatible_ess(self):
        """
        Determine compatible ESS: the ESS in ``supported_ess`` whose method list in ``data/ess_methods.yml`` has the
        method as written. If there is none, the ESS whose list has the method in that ESS's spelling
        (see ``ESS_METHOD_SPELLINGS``). A list the user already specified is kept.
        """
        if self.compatible_ess is None:
            # Don't append if the user already specified a restricted list.
            self.compatible_ess = list()
            ess_methods = read_yaml_file(path=os.path.join(ARC_PATH, 'data', 'ess_methods.yml'))
            ess_methods = {ess: [method.lower() for method in methods] for ess, methods in ess_methods.items()}
            for ess in supported_ess:
                if ess in ess_methods and self.method in ess_methods[ess]:
                    self.compatible_ess.append(ess)
            if not self.compatible_ess:
                for ess in supported_ess:
                    if ess in ess_methods and get_ess_method_spelling(self.method, ess) in ess_methods[ess]:
                        self.compatible_ess.append(ess)

    def unsupported_levels_ess_message(self, phrase: str, ess: str) -> str:
        """
        Compose the error message for a method or basis that matches a ``levels_ess`` phrase of a program
        not in ``supported_ess``. It always asks to set ``software`` explicitly. If the phrase matched the method
        and an ESS in ``supported_ess`` has a spelling of the method in ``ESS_METHOD_SPELLINGS``, the example names
        that ESS and the message gives its spelling.

        Args:
            phrase (str): The matched ``levels_ess`` phrase.
            ess (str): The program ``levels_ess`` assigns the phrase to.

        Returns:
            str: The error message.
        """
        field = 'method' if phrase in self.method else 'basis'
        respelling = None
        if field == 'method':
            respelling = next(((other_ess, spelling) for other_ess, spelling
                               in get_ess_method_spellings(self.method).items() if other_ess in supported_ess), None)
        example = {'method': self.method, 'basis': self.basis,
                   'software': respelling[0] if respelling is not None else '<program>'}
        example = {key: value for key, value in example.items() if value is not None}
        message = (f'The {field} {getattr(self, field)!r} matches the phrase {phrase!r} that levels_ess in settings '
                   f'assigns to {ess!r}, but {ess!r} is not in supported_ess {supported_ess}.\n'
                   f'Set the software explicitly in this level of theory in the input file, e.g. {example}')
        if respelling is None:
            return message + ', where <program> is one of supported_ess.'
        return message + f'. {respelling[0]!r} writes this functional {respelling[1]!r}.'


def match_levels_ess(method: str, basis: str | None) -> tuple[str, str] | None:
    """
    Find the first ``levels_ess`` phrase that is part of the method or of the basis.

    Args:
        method (str): The method.
        basis (str, optional): The basis set.

    Returns:
        tuple[str, str] | None: The phrase and the lowercase program ``levels_ess`` assigns it to,
                                or ``None`` if no phrase matches.
    """
    for ess, phrase_list in levels_ess.items():
        for phrase in phrase_list:
            if phrase in method or basis is not None and phrase in basis:
                return phrase, ess.lower()
    return None


def plain_level_dict(level: Level | None) -> dict | None:
    """
    Serialize a Level object into a plain, YAML-safe dictionary.

    Removes the derived 'repr' and 'compatible_ess' keys, and converts a nested
    solvation_scheme_level Level object into its string representation.
    This is the representation used for recording levels of theory in output.yml
    and on TSGuess objects.

    Args:
        level (Level, optional): The level of theory to serialize.

    Returns:
        dict | None: A plain dictionary representation, or ``None`` if ``level`` is ``None``.
    """
    if level is None:
        return None
    level_dict = level.as_dict()
    level_dict.pop('repr', None)
    level_dict.pop('compatible_ess', None)
    if isinstance(level_dict.get('solvation_scheme_level'), Level):
        level_dict['solvation_scheme_level'] = str(level_dict['solvation_scheme_level'])
    return level_dict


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


RECORDED_LEVEL_STRIPPED_KEYS = ('repr', 'compatible_ess', 'software', 'solvation_scheme_level')


def level_as_plain_dict(level: 'Level | dict | None', strip: tuple = ()) -> dict | None:
    """
    Convert a level to a plain, independent dictionary of plain types.

    The result is a deep copy, so it shares no mutable value (such as ``args``) with the level it came from,
    and a YAML dump of it contains no anchors or aliases. A nested ``solvation_scheme_level`` is converted
    recursively, unless ``'solvation_scheme_level'`` is in ``strip``, in which case it is dropped.

    Args:
        level (Level | dict, optional): A Level object, a stored level dictionary, or ``None``.
        strip (tuple, optional): Keys to remove at every nesting depth, e.g. ``('repr', 'compatible_ess')``.

    Returns:
        dict | None: The plain dictionary, or ``None`` if ``level`` is ``None``, empty, or not a level.
    """
    if hasattr(level, 'as_dict'):
        level = level.as_dict()
    if not isinstance(level, dict) or not level:
        return None
    level_dict = copy.deepcopy(level)
    for key in strip:
        level_dict.pop(key, None)
    if level_dict.get('solvation_scheme_level') is not None:
        level_dict['solvation_scheme_level'] = level_as_plain_dict(level_dict['solvation_scheme_level'], strip=strip)
    return level_dict


def adaptive_levels_as_list(adaptive_levels: dict | None, strip: tuple = ()) -> list | None:
    """
    Convert the processed adaptive levels to the list form ARC writes to restart.yml and output.yml.

    Each entry is ``{'atom_range': [min, max], 'levels': {'<job types>': level dict}}``, the job types of one
    level joined by a space.

    Args:
        adaptive_levels (dict, optional): The processed adaptive levels, keyed by atom-range tuples.
        strip (tuple, optional): Keys to remove from every level dict, see ``level_as_plain_dict``.

    Returns:
        list | None: The entries, or ``None`` if there are no adaptive levels.
    """
    if not adaptive_levels:
        return None
    return [{'atom_range': [atom_range[0], atom_range[1]],
             'levels': {' '.join(job_types): level_as_plain_dict(level, strip=strip)
                        for job_types, level in levels_dict.items()}}
            for atom_range, levels_dict in adaptive_levels.items()]


def set_recorded_level(levels: dict, job_key: str, level: 'Level | dict | None') -> None:
    """
    Record the level of the job whose log is exported under ``job_key`` in a per-species ``levels`` dictionary
    (``Scheduler.output[label]['levels']``). The nested ``solvation_scheme_level`` is not recorded, since the
    energies of the scheme's extra jobs are not the exported ones. A ``None`` or empty level removes the record.

    Args:
        levels (dict): The per-species levels dictionary, modified in place.
        job_key (str): 'opt', 'freq', 'sp', 'composite', or 'irc'.
        level (Level | dict, optional): The level of the job.
    """
    level_dict = level_as_plain_dict(level, strip=('solvation_scheme_level',))
    if level_dict:
        levels[job_key] = level_dict
    else:
        levels.pop(job_key, None)


def set_recorded_irc_level(levels: dict, level: 'Level | dict | None', n_irc_logs: int) -> None:
    """
    Record the level of the IRC jobs of a TS. Forward and reverse logs are exported together under one key:
    the first log records its level, and a second log at a different level makes the level of the pair
    undeterminable, so the record is removed. Levels are compared without their ``repr``, ``compatible_ess``,
    ``software`` and ``solvation_scheme_level``, the fields ``output.yml`` does not state for a job.

    Args:
        levels (dict): The per-species levels dictionary, modified in place.
        level (Level | dict, optional): The level of the IRC job whose log was just recorded.
        n_irc_logs (int): The number of IRC logs recorded, including the one just added.
    """
    if n_irc_logs <= 1:
        set_recorded_level(levels, 'irc', level)
    elif level_as_plain_dict(levels.get('irc'), strip=RECORDED_LEVEL_STRIPPED_KEYS) \
            != level_as_plain_dict(level, strip=RECORDED_LEVEL_STRIPPED_KEYS):
        levels.pop('irc', None)


def set_recorded_irc_log_level(paths: dict, level: 'Level | dict | None') -> None:
    """
    Record the level of the IRC job whose log was just appended to ``paths['irc']``, in ``paths['irc_levels']``,
    which stays in lockstep with ``paths['irc']`` (an entry is ``None`` where the level is not known).
    The nested ``solvation_scheme_level`` is not recorded.

    Args:
        paths (dict): The per-species paths dictionary (``Scheduler.output[label]['paths']``), modified in place.
        level (Level | dict, optional): The level of the IRC job whose log was just recorded.
    """
    append_irc_log_entry(paths, 'irc_levels', level_as_plain_dict(level, strip=('solvation_scheme_level',)))


def append_irc_log_entry(paths: dict, key: str, value) -> None:
    """
    Append the entry of the IRC log just appended to ``paths['irc']`` to the list ``paths[key]``, keeping that list
    in lockstep with ``paths['irc']``: entries beyond the logs recorded before it are removed, and logs recorded
    without an entry are padded with ``None``, so the new entry sits at the index of its log.

    Args:
        paths (dict): The per-species paths dictionary (``Scheduler.output[label]['paths']``), modified in place.
        key (str): The key of the list, e.g., ``'irc_levels'`` or ``'irc_directions'``.
        value: The entry of the log.
    """
    entries = paths.setdefault(key, list())
    n_before = max(len(paths.get('irc') or list()) - 1, 0)
    del entries[n_before:]
    entries.extend([None] * (n_before - len(entries)))
    entries.append(value)
