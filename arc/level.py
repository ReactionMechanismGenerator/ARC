"""
A module for working with levels of theory.
"""

import copy
import os
import re
from collections.abc import Iterable

from arc.common import (ARC_PATH, get_logger, get_ordered_intersection_of_two_lists, normalize_name,
                        read_yaml_file)
from arc.imports import settings


logger = get_logger()

levels_ess, supported_ess = settings['levels_ess'], settings['supported_ess']
default_levels_of_theory = settings['default_levels_of_theory']

# ``block`` args whose values are case-sensitive (filesystem paths, shell commands, queue names) and
# must not be lowercased along with the rest of a level's args. Consumed by the ASE job adapter when
# running queue jobs (see ASEAdapter.determine_submit_config).
CASE_SENSITIVE_BLOCK_ARGS = ('python', 'env_setup', 'queue', 'gpu_resource')

HYPHEN_SENSITIVE_METHODS = {'b97d3': ('gaussian', 'qchem'),
                            'wb97xd': ('terachem',),
                            'wb97xd3': ('terachem',),
                            }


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
        available_ess (Iterable[str], optional): The ESS the run has. If ``software`` is not given, it is chosen from
                                                 these if one of them can run the method, and otherwise from all
                                                 supported ESS. Not stored on the object.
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
                 available_ess: Iterable[str] | None = None,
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
            solvation_scheme_level = Level(repr=solvation_scheme_level, available_ess=available_ess)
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
            self.build(available_ess=available_ess)

        self.lower()

        if self.method_type is None:
            self.deduce_method_type()
        if self.dispersion is not None and self.method_type not in ['dft', 'composite']:
            raise ValueError(f'Dispersion is only allowed for DFT (or composite) methods, got {self.dispersion} '
                             f'for {self.method} which is a {self.method_type}')
        if self.software is None:
            # it wasn't set by the user, try determining it
            self.deduce_software(available_ess=available_ess)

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
        A nested ``solvation_scheme_level`` is given as a dictionary too, so a YAML file can hold the result.
        """
        original_dict = self.__dict__
        clean_dict = {}
        for key, val in original_dict.items():
            if (val is not None and key != 'args') or (key == 'args' and any(v for v in self.args.values())):
                clean_dict[key] = val.as_dict() if isinstance(val, Level) else val
        return clean_dict

    def build(self, available_ess: Iterable[str] | None = None):
        """
        Assign object attributes from a dictionary representation of the object or a simple string ("method/basis").
        Useful for ARC restart files.

        A level that no ESS was found for is saved without ``software`` and with an empty ``compatible_ess`` list.
        The empty list is kept, so the level stays without a software whichever ESS the run has.

        Args:
            available_ess (Iterable[str], optional): The ESS the run has, see ``deduce_software()``.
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
                if key in allowed_keys and (value or key == 'compatible_ess' and value is not None):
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
        self.__init__(**level_dict, available_ess=available_ess)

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
                        available_ess: Iterable[str] | None = None,
                        ):
        """
        Deduce the ESS to be used for a given level of theory.
        Populates the .software attribute.

        A method or job type that only one ESS can run gets that ESS, whether or not it is in ``available_ess``.

        Args:
            job_type (str, optional): An ARC job type, assists in determining the software.
            available_ess (Iterable[str], optional): The ESS the run has. An ESS that can run the method is chosen from
                                                     these, and only if there is none, from all supported ESS.

        Raises:
            ValueError: If the method or the job type needs a program that is not in ``supported_ess``, or if only
                        programs without a place in the preference order of the method type have the method.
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

        if self.software is None and available_ess is not None:
            self.choose_software_of_run(available_ess)

        # User phrases from settings (levels_ess)
        if self.software is None:
            self.software = self.match_levels_ess()

        if self.software is None:
            self.determine_compatible_ess()
            relevant_software = get_ordered_intersection_of_two_lists(self.compatible_ess, supported_ess)
            self.software = self.get_preferred_ess(relevant_software)
            if self.software is None and relevant_software:
                raise ValueError(f'ARC has no preferred program for the {self.method_type} method {self.method}. '
                                 f'State the software of this level, one of {", ".join(relevant_software)}.')

    def match_levels_ess(self, available_ess: Iterable[str] | None = None) -> str | None:
        """
        Get the ESS that ``levels_ess`` in the settings assigns to a phrase of the method or basis.

        Args:
            available_ess (Iterable[str], optional): The only ESS to consider. ``None`` to consider all.

        Returns:
            str | None: The ESS, ``None`` if no phrase matches.
        """
        for ess, phrases in levels_ess.items():
            if (available_ess is None or ess.lower() in available_ess) \
                    and any(phrase in self.method or self.basis is not None and phrase in self.basis
                            for phrase in phrases):
                return ess.lower()
        return None

    def get_preferred_ess(self, ess_list: list[str]) -> str | None:
        """
        Get the preferred ESS for the method type.

        Args:
            ess_list (list[str]): The ESS to choose from.

        Returns:
            str | None: The preferred ESS, ``None`` if the preference order of the method type has none of them.
        """
        preferred_ess_order = ['gaussian', 'qchem', 'orca', 'molpro', 'terachem', 'cfour']

        if self.method_type in ['force_field', 'semiempirical']:
            preferred_ess_order = ['gaussian', 'qchem', 'orca', 'molpro', 'terachem']
        elif self.method_type in ['wavefunction']:
            preferred_ess_order = ['molpro', 'gaussian', 'orca', 'cfour', 'qchem']
        elif self.method_type in ['composite']:
            preferred_ess_order = ['gaussian']
        elif self.method_type in ['dft']:
            preferred_ess_order = ['gaussian', 'qchem', 'terachem', 'orca']

        return next(iter(get_ordered_intersection_of_two_lists(preferred_ess_order, ess_list)), None)

    def choose_software_of_run(self, available_ess: Iterable[str]) -> None:
        """
        Set the software to an ESS of the run that can run the method, and leave it as it is if there is none.
        An ESS that ``levels_ess`` assigns is preferred, then the ESS that list the method as written in
        ``data/ess_methods.yml``, then those that list it with different hyphens. In the last case ``method`` is set
        to the spelling of the ESS (e.g., ``'wb97xd3'`` becomes ``'wb97x-d3'`` for ORCA).
        Only the ESS in ``compatible_ess`` are considered if it is given.

        Args:
            available_ess (Iterable[str]): The ESS the run has.
        """
        self.software = self.match_levels_ess(available_ess)
        if self.software is not None:
            return
        candidates = [ess for ess in supported_ess if ess in available_ess]
        if self.compatible_ess is not None:
            compatible_candidates = [ess for ess in candidates if ess in self.compatible_ess]
            self.software = self.get_preferred_ess(compatible_candidates) or next(iter(compatible_candidates), None)
            return
        ess_methods = read_ess_methods()
        listed = {ess: ess_methods.get(ess, list()) + ess_methods.get(f'{ess}_in_run', list()) for ess in candidates}
        spellings = {ess: self.method for ess, methods in listed.items() if self.method in methods} \
            or get_hyphen_variants(self.method, listed)
        self.software = self.get_preferred_ess(list(spellings)) or next(iter(spellings), None)
        if self.software is not None:
            self.method = spellings[self.software]
            self.compatible_ess = list(spellings)

    def determine_compatible_ess(self):
        """
        Determine compatible ESS.
        """
        if self.compatible_ess is None:
            # Don't append if the user already specified a restricted list.
            self.compatible_ess = list()
            ess_methods = read_ess_methods()
            for ess in supported_ess:
                if ess in ess_methods and self.method in ess_methods[ess]:
                    self.compatible_ess.append(ess)


def read_ess_methods() -> dict[str, list[str]]:
    """
    Read the methods each ESS can run from ``data/ess_methods.yml``. The methods under ``'<ess>_in_run'`` are those
    for which the ESS is chosen only if it is one of the ESS of the run.

    Returns:
        dict[str, list[str]]: Keys are ESS, values are their methods in lowercase.
    """
    ess_methods = read_yaml_file(path=os.path.join(ARC_PATH, 'data', 'ess_methods.yml'))
    return {ess: [method.lower() for method in methods] for ess, methods in ess_methods.items()}


def normalize_method(method: str, software: str | None) -> str:
    """
    Normalize a method name for comparing it with another name in the same software.
    Hyphens, spaces, and letter case are ignored. Hyphens are kept for a method that ``HYPHEN_SENSITIVE_METHODS``
    lists for the software, where the spellings may be different functionals. Gaussian and Q-Chem use different
    dispersion for B97-D3, and ARC runs wB97X-D and wB97X-D3 in TeraChem as wB97X with a dispersion correction.

    Args:
        method (str): The method name.
        software (str, optional): The software.

    Returns:
        str: The normalized name.
    """
    normalized_method = normalize_name(method)
    return method.lower() if software in HYPHEN_SENSITIVE_METHODS.get(normalized_method, tuple()) \
        else normalized_method


def get_hyphen_variants(method: str, ess_methods: dict[str, list[str]]) -> dict[str, str]:
    """
    Get the spelling of a method in each ESS that lists it, regardless of hyphens.
    The names are compared by ``normalize_method()``.

    Args:
        method (str): The method name.
        ess_methods (dict[str, list[str]]): The methods of each ESS to consider, in lowercase.

    Returns:
        dict[str, str]: Keys are ESS, values are their spellings of the method.
    """
    variants = dict()
    for ess, methods in ess_methods.items():
        normalized_method = normalize_method(method, ess)
        for ess_method in methods:
            if normalize_method(ess_method, ess) == normalized_method:
                variants[ess] = ess_method
                break
    return variants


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


def normalize_freq_scale_factor_key(level_key: str) -> str:
    """
    Normalize a key of ``data/freq_scale_factors.yml`` for comparing it with another key.
    The method is normalized by ``normalize_method()`` for the software of the key, and the rest by
    ``normalize_name()``. A key with a ``solvation_scheme_level`` is returned as it is.

    Args:
        level_key (str): The string representation of a level of theory, without ``args``.

    Returns:
        str: The normalized key.
    """
    if 'solvation_scheme_level' in level_key:
        return level_key
    method = re.split('[/,]', level_key, maxsplit=1)[0]
    software = re.search(r'software: *([^,]+)', level_key)
    return normalize_method(method, software.group(1).strip().lower() if software is not None else None) \
        + normalize_name(level_key[len(method):])


def find_freq_scale_factor_key(level: str | dict | Level, freq_scale_factors: dict) -> str | None:
    """
    Find the key of a level of theory in the ``freq_scale_factors`` of ``data/freq_scale_factors.yml``.
    An exact key is preferred over one that differs only in hyphens, spaces, or letter case. Everything else in the
    key, e.g., the software, the solvation, and the year, has to be the same. Hyphens in the method count where
    the spellings may be different functionals in the software, see ``normalize_method()``.

    Args:
        level (str | dict | Level): The level of theory.
        freq_scale_factors (dict): The frequency scale factors, keys are level of theory string representations.

    Returns:
        str | None: The matching key, ``None`` if there is none.
    """
    level_key = get_freq_scale_factor_key(level)
    if level_key in freq_scale_factors:
        return level_key
    normalized_key = normalize_freq_scale_factor_key(level_key)
    return next((key for key in freq_scale_factors if normalize_freq_scale_factor_key(key) == normalized_key), None)


def assign_frequency_scale_factor(level: str | Level) -> float | None:
    """
    Assign a frequency scaling factor to a level of theory. Hyphens in the names are ignored,
    see ``find_freq_scale_factor_key()``.

    Args:
        level (str | Level): The level of theory.

    Returns:
        float | None: The frequency scaling factor.
    """
    freq_scale_factors = read_yaml_file(os.path.join(ARC_PATH, 'data', 'freq_scale_factors.yml'))['freq_scale_factors']
    if isinstance(level, str):
        entry = freq_scale_factors.get(find_freq_scale_factor_key(level, freq_scale_factors))
        if entry is not None:
            return entry['factor'] if isinstance(entry, dict) else entry
        try:
            level = Level(repr=level)
        except ValueError:
            # A string ARC cannot parse as a level has no scale factor on file.
            return None
    entry = freq_scale_factors.get(find_freq_scale_factor_key(level, freq_scale_factors))
    if entry is not None:
        return entry['factor'] if isinstance(entry, dict) else entry
    return None
