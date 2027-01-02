"""
An adapter for executing Gaussian jobs

https://gaussian.com/
"""

import datetime
import math
import os
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

from mako.template import Template

from arc.common import get_logger, get_memory_headroom_fraction, torsions_to_scans
from arc.imports import incore_commands, settings
from arc.job.adapter import JobAdapter, constraint_type_dict
from arc.job.adapters.common import (_initialize_adapter,
                                     adopted_reference_is_unrestricted,
                                     is_restricted,
                                     species_may_read_previous_orbitals,
                                     update_input_dict_with_args,
                                     which,
                                     combine_parameters
                                     )
from arc.job.factory import register_job_adapter
from arc.job.input_options import capture_input_options, get_input_options
from arc.job.local import execute_command
from arc.job.trsh import (GAUSSIAN_CARTESIAN_JOB_TYPES,
                          GAUSSIAN_CC_METHOD_PATTERN,
                          GAUSSIAN_OPT_JOB_TYPES,
                          GaussianRemedies,
                          gaussian_method_has_analytic_hessian,
                          get_gaussian_cc_maxcyc_target,
                          get_gaussian_history_remedies,
                          get_maxcycle_value,
                          is_maxcycle_option,
                          prioritize_opt_methods,
                          read_remedies,
                          split_gaussian_maxcyc_options,
                          )
from arc.level import Level, get_ess_method_spelling
from arc.species.converter import xyz_to_str

if TYPE_CHECKING:
    from arc.reaction import ARCReaction
    from arc.species import ARCSpecies


logger = get_logger()

default_job_settings, gaussian_memory_headroom_fractions, global_ess_settings, input_filenames, \
    output_filenames, servers, submit_filenames = \
    settings['default_job_settings'], settings['gaussian_memory_headroom_fractions'], settings['global_ess_settings'], \
    settings['input_filenames'], settings['output_filenames'], settings['servers'], settings['submit_filenames']

# Gaussian should not consume the entire scheduler allocation. ARC reserves a
# fixed fraction of the submit-script memory for non-Gaussian overhead such as
# the scheduler, runtime, scratch bookkeeping, and Gaussian allocations outside
# the explicit %mem budget. On a Gaussian memory allocation failure, ARC steps down
# gaussian_memory_headroom_fractions (see settings.py) while holding the queue
# reservation constant.
GAUSSIAN_MEMORY_HEADROOM_FRACTION = gaussian_memory_headroom_fractions[0]

STABILITY_KEYWORD = 'stable=(rext,noopt)'


INTEGRAL_GRID_NAMES = frozenset({'coarse', 'coarsegrid', 'fine', 'finegrid', 'pass0grid', 'sg1', 'sg1grid',
                                 'superfine', 'superfinegrid', 'ultrafine', 'ultrafinegrid'})
INTEGRAL_RELATIVISTIC_NAMES = frozenset({'dkh', 'dkh0', 'dkh2', 'dkhso', 'douglaskrollhess', 'nodkh',
                                         'nonrelativistic', 'resc'})
OPT_CONVERGENCE_NAMES = frozenset({'loose', 'tight', 'verytight'})
SCF_ALGORITHM_NAMES = frozenset({'qc', 'xqc', 'yqc'})
SCF_CONVERGENCE_NAMES = frozenset({'tight', 'verytight'})
GUESS_SOURCE_NAMES = frozenset({'am1', 'cards', 'checkpoint', 'core', 'harris', 'huckel', 'indo', 'local', 'read'})
INTEGRAL_GROUPS = {'grid': INTEGRAL_GRID_NAMES, 'relativistic': INTEGRAL_RELATIVISTIC_NAMES}
OPT_GROUPS = {'convergence': OPT_CONVERGENCE_NAMES}
SCF_GROUPS = {'algorithm': SCF_ALGORITHM_NAMES, 'convergence': SCF_CONVERGENCE_NAMES}
GUESS_GROUPS = {'source': GUESS_SOURCE_NAMES}


def get_integral_option_name(option: str) -> str:
    """
    Get the name under which a Gaussian ``Integral`` option competes with other options.
    All integration grid specifications (``grid=ultrafine``, ``UltraFineGrid``, ``grid=300590``, ``-96032``) share
    the name ``grid``, and all relativistic Hamiltonian options (``DKH``, ``DKH0``, ``DKH2``, ``DKHSO``,
    ``DouglasKrollHess``, ``RESC``, ``NoDKH``, ``NonRelativistic``) share the name ``relativistic``.

    Args:
        option (str): A single option of the ``Integral`` keyword.

    Returns:
        str: The lowercase option name.
    """
    option = option.strip().lower()
    if re.fullmatch(r'-?\d+', option):
        return 'grid'
    return get_route_option_name(option, INTEGRAL_GROUPS)


def get_route_option_name(option: str, groups: dict[str, frozenset[str]] | None = None) -> str:
    """
    Get the name under which an option of a route keyword competes with other options of that keyword.

    Args:
        option (str): A single option, e.g., ``'maxcycle=100'`` or ``'tight'``.
        groups (dict, optional): Names of mutually exclusive bare options, keyed by the shared option name.

    Returns:
        str: The lowercase option name.
    """
    option = option.strip().lower()
    if '=' in option:
        return option.split('=', 1)[0].strip()
    return next((name for name, members in (groups or dict()).items() if option in members), option)


def pop_route_options(text: str, keywords: tuple[str, ...]) -> tuple[str, list[str]]:
    """
    Remove all occurrences of the given keywords from a string of route keywords and return their options.

    Args:
        text (str): Route keywords, e.g., ``'int=dkh2 scf=(tight)'``.
        keywords (tuple[str, ...]): The keyword names to remove, e.g., ``('int', 'integral')``.

    Returns:
        tuple[str, list[str]]: The text without the keywords, and their options in order of appearance.
    """
    pattern = re.compile(r'(?<!\w)(?:' + '|'.join(keywords) + r')(?:=(\([^)]*\)|[^\s()]+)|(\([^)]*\)))',
                         re.IGNORECASE)
    options = list()
    for match in pattern.finditer(text):
        options.extend(option for option in re.split(r'[,\s]+', (match.group(1) or match.group(2)).strip('()'))
                       if option)
    return pattern.sub('', text), options


def fold_route_options(option_lists: list[list[str]],
                       name_fn: Callable[[str], str] = get_route_option_name,
                       ) -> list[str]:
    """
    Fold lists of options of one route keyword into a single list in which each option name appears once.
    A later list overrides an earlier one on the same option name, keeping the position of the first occurrence.

    Args:
        option_lists (list[list[str]]): Lists of options, from lowest to highest precedence.
        name_fn (Callable, optional): Maps an option to the name under which it competes with others.

    Returns:
        list[str]: The folded options.
    """
    folded = dict()
    for options in option_lists:
        for option in options:
            folded[name_fn(option)] = option
    return list(folded.values())


def get_opt_option_name(option: str) -> str:
    """The name under which an ``Opt`` option competes with others (see ``get_route_option_name``)."""
    return get_route_option_name(option, OPT_GROUPS)


def get_scf_option_name(option: str) -> str:
    """The name under which an ``SCF`` option competes with others (see ``get_route_option_name``)."""
    return get_route_option_name(option, SCF_GROUPS)


def get_guess_option_name(option: str) -> str:
    """The name under which a ``Guess`` option competes with others (see ``get_route_option_name``)."""
    return get_route_option_name(option, GUESS_GROUPS)


def pop_integral_options(text: str) -> tuple[str, list[str]]:
    """
    Remove all ``Integral`` (``int``) keywords from a string of route keywords and return their options.

    Args:
        text (str): Route keywords, e.g., ``'int=dkh2 scf=(tight)'``.

    Returns:
        tuple[str, list[str]]: The text without the ``Integral`` keywords, and their options in order of appearance.
    """
    return pop_route_options(text, ('int', 'integral'))


def fold_integral_options(*option_lists: list[str]) -> str:
    """
    Fold lists of ``Integral`` options into a single ``integral=(...)`` keyword.
    A later list overrides an earlier one on the same option name, keeping the position of the first occurrence.

    Args:
        *option_lists (list[str]): Lists of options, from lowest to highest precedence.

    Returns:
        str: The single ``Integral`` keyword, or an empty string if there are no options.
    """
    folded = fold_route_options(list(option_lists), get_integral_option_name)
    return f"integral=({', '.join(folded)})" if folded else ''


# job_type_1: '' for sp, irc, or composite methods, 'opt=calcfc', 'opt=(calcfc,ts,noeigen)',
# job_type_2: '' or 'freq iop(7/33=1)' (cannot be combined with CBS-QB3)
#             'scf=(tight,direct) int=finegrid irc=(rcfc,forward,maxpoints=100,stepsize=10) geom=check' for irc f
#             'scf=(tight,direct) int=finegrid irc=(rcfc,reverse,maxpoints=100,stepsize=10) geom=check' for irc r
# scan: '\nD 3 1 5 8 S 36 10.000000' (with the line break)
# restricted: '' or 'u' for restricted / unrestricted
# `iop(2/9=2000)` makes Gaussian print the geometry in the input orientation even for molecules with more
#   than 50 atoms (important so it matches the hessian, and so that Arkane can parse the geometry)
input_template = """${checkfile}
%%mem=${memory}mb
%%NProcShared=${cpus}

#P ${job_type_1} ${restricted}${method}${slash_1}${basis}${slash_2}${auxiliary_basis} ${job_type_2} ${fine} IOp(2/9=2000) ${keywords} ${dispersion} ${trsh}

${label}

${charge} ${multiplicity}
${xyz}${scan}${scan_trsh}${block}


"""


def set_cc_maxcyc(method: str, cycles: int) -> str:
    """
    Set ``MaxCyc=N`` in the option list of an iterative coupled-cluster, QCI, Brueckner or CI method.

    Any ``MaxCyc`` option the method already carries (``maxcyc``, ``maxcycle`` or ``maxcycles``, in any letter
    case, with any value) is replaced by a single ``maxcyc=`` at the end of the option list. Its value is the
    larger of the existing limit and the requested one. The other options keep their order.

    Args:
        method (str): The method name, e.g. ``'ccsd(t)'``, ``'uccsd'`` or ``'qcisd(t)'``.
        cycles (int): The iteration limit.

    Returns:
        str: The method with the limit among its options, e.g. ``'ccsd(t,maxcyc=100)'``. A method that is
             not a CCSD, CCD, QCISD, BD, CISD or CID variant is returned unchanged.
    """
    match = re.fullmatch(GAUSSIAN_CC_METHOD_PATTERN, method, re.IGNORECASE)
    if match is None:
        return method
    options, user_limit = split_gaussian_maxcyc_options((match.group('options') or '').split(','))
    return f"{match.group('name')}({','.join(options + [f'maxcyc={max(cycles, user_limit or 0)}'])})"


def split_quadratic_scf_options(options: list[str]) -> tuple[list[str], bool]:
    """
    Separate the quadratic-convergence options of an ``scf=(...)`` option list from the others.

    The ``qc`` and ``xqc`` options are removed, in any letter case, and the other options are kept in order.

    Args:
        options (list[str]): The options of the ``scf=(...)`` keyword.

    Returns:
        tuple[list[str], bool]: The options that were kept, and whether a quadratic-convergence option was removed.
    """
    kept = [option for option in options if option.lower() not in ('qc', 'xqc')]
    return kept, len(kept) != len(options)


def upgrade_legacy_gaussian_trsh_args(trsh_args: dict | None,
                                      ess_trsh_methods: list[str] | None,
                                      ) -> GaussianRemedies:
    """
    Read the remedies of a Gaussian job whose ``args['trsh']`` holds route text instead of structured remedies.

    The text is a string, or a list of route keywords, under the ``'trsh'`` key. The ``opt``, ``scf`` and ``irc``
    option groups, the two-electron accuracy, the guess and ``nosymm`` are read from it, and any other keyword is
    kept as an extra keyword, together with ``nosymm`` if there is one, so that the keywords keep their order. The
    optimization cycle limit is the first ``maxcycle=N`` option of an ``opt`` keyword, and the other ``maxcycle``
    options of the ``opt`` keyword are dropped; a ``maxcycle`` of an ``scf`` or ``irc`` keyword is not a limit of
    the optimization. The integration grid, the coupled-cluster iteration limit, ``no_tight`` and ``no_xqc`` are
    read from the troubleshooting history, and a ``'no_xqc'`` value of ``args['trsh']`` also disables the ``xqc``
    upgrade. The arguments are not modified.

    Args:
        trsh_args (dict | None): The ``args['trsh']`` of the job.
        ess_trsh_methods (list[str] | None): The troubleshooting methods tried for the job.

    Returns:
        GaussianRemedies: The remedies.
    """
    trsh_args = trsh_args if isinstance(trsh_args, dict) else dict()
    history = get_gaussian_history_remedies(ess_trsh_methods)
    texts = update_input_dict_with_args(args={'trsh': trsh_args}, input_dict={'trsh': ''})
    two_electron_accuracy = 14 if 'Acc2E=14' in texts['trsh'] else None
    texts['trsh'] = texts['trsh'].replace('int=(Acc2E=14)', '')
    if history['integration_grid'] is not None:
        texts['trsh'] = re.sub(r'\s*int=grid=\S+', '', texts['trsh'])
    guess = 'INDO' if 'guess=INDO' in texts['trsh'] else None
    texts['trsh'] = texts['trsh'].replace('guess=INDO', '')
    groups = dict()
    for group in ('opt', 'scf', 'irc'):
        texts, groups[group] = combine_parameters(texts, [rf'{group}=\((.*?)\)', rf'{group}=(\w+)'])
    opt_options, opt_max_cycles = list(), None
    for option in groups['opt']:
        if is_maxcycle_option(option):
            value = get_maxcycle_value(option)
            if value is None:
                continue
            if opt_max_cycles is None:
                opt_max_cycles = value
            if value != opt_max_cycles:
                continue
        opt_options.append(option)
    tokens = texts['trsh'].split()
    extra_keywords = [token for token in tokens if token != 'nosymm']
    nosymm = 'nosymm' in tokens
    if nosymm and extra_keywords:
        extra_keywords, nosymm = tokens, False
    xqc_allowed = history['xqc_allowed'] and 'no_xqc' not in list(trsh_args.values())
    return GaussianRemedies(opt=opt_options,
                            opt_max_cycles=opt_max_cycles,
                            opt_tight=history['opt_tight'],
                            scf=groups['scf'],
                            xqc_allowed=xqc_allowed,
                            irc=groups['irc'],
                            guess=guess,
                            two_electron_accuracy=two_electron_accuracy,
                            integration_grid=history['integration_grid'],
                            cc_max_cycles=history['cc_max_cycles'],
                            nosymm=nosymm,
                            extra_keywords=extra_keywords,
                            )


def needs_broken_symmetry_guess(species: ARCSpecies, restricted: bool) -> bool:
    """
    Check whether a Gaussian job of this species starts from a broken-symmetry guess (``guess=mix``).

    Two kinds of species do: a singlet declared with more than one radical center, and a species
    whose wavefunction-stability verdict ARC acts on, which ``adopted_reference_is_unrestricted``
    defines. Gaussian's default guess has identical alpha and beta orbitals, and an unrestricted
    SCF started from it converges to the restricted solution, so the broken-symmetry solution is
    reached only from a guess that mixes the frontier orbitals. A restricted route, with no ``u``
    prefix on its method, has no broken-symmetry solution to reach, so it never carries the guess.

    In a multi-species input the decision is made per species, against that species' own route.

    Args:
        species (ARCSpecies): The species the job runs.
        restricted (bool): Whether the route written for this species is restricted, as ``is_restricted`` decides.

    Returns:
        bool: Whether the route carries ``guess=mix``.
    """
    if restricted:
        return False
    if species.multiplicity == 1 and species.number_of_radicals is not None and species.number_of_radicals > 1:
        return True
    return adopted_reference_is_unrestricted(species)


def get_gaussian_basis(basis: str) -> str:
    """
    Get the name that Gaussian uses for a basis set, e.g., ``def2tzvp`` for ``def2-TZVP``.

    Args:
        basis (str): The basis set name.

    Returns:
        str: The Gaussian basis set name.
    """
    return re.sub('def2-', 'def2', basis.lower())


class GaussianAdapter(JobAdapter):
    """
    A class for executing Gaussian jobs.

    Args:
        project (str): The project's name. Used for setting the remote path.
        project_directory (str): The path to the local project directory.
        job_type (list, str): The job's type, validated against ``JobTypeEnum``. If it's a list, pipe.py will be called.
        args (dict, optional): Methods (including troubleshooting) to be used in input files.
                               Keys are either 'keyword', 'block', or 'trsh', values are dictionaries with values
                               to be used either as keywords or as blocks in the respective software input file.
                               If 'trsh' is specified, an action might be taken instead of appending a keyword or a
                               block to the input file (e.g., change server or change scan resolution).
                               The route remedies of troubleshooting are the ``GaussianRemedies`` dictionary stored
                               under ``args['trsh']['remedies']``. Route text under ``args['trsh']['trsh']`` is
                               read as remedies as well.
        bath_gas (str, optional): A bath gas. Currently only used in OneDMin to calculate L-J parameters. Allowed values
                                  are: ``'He'``, ``'Ne'``, ``'Ar'``, ``'Kr'``, ``'H2'``, ``'N2'``, or ``'O2'``.
        checkfile (str, optional): The path to a previous Gaussian checkfile to be used in the current job.
        conformer (int, optional): Conformer number if optimizing conformers.
        constraints (list, optional): A list of constraints to use during an optimization or scan.
        cpu_cores (int, optional): The total number of cpu cores requested for a job.
        dihedral_increment (float, optional): The degrees increment to use when scanning dihedrals of TS guesses.
        dihedrals (list[float], optional): The dihedral angels corresponding to self.torsions.
        directed_scan_type (str, optional): The type of the directed scan.
        ess_settings (dict, optional): A dictionary of available ESS and a corresponding server list.
        ess_trsh_methods (list[str], optional): A list of troubleshooting methods already tried out.
        execution_type (str, optional): The execution type, 'incore', 'queue', or 'pipe'.
        fine (bool, optional): Whether to use fine geometry optimization parameters. Default: ``False``.
        initial_time (datetime.datetime or str, optional): The time at which this job was initiated.
        irc_direction (str, optional): The direction of the IRC job (`forward` or `reverse`).
        job_id (int, optional): The job's ID determined by the server.
        job_memory_gb (int, optional): The total job allocated memory in GB (14 by default).
        job_name (str, optional): The job's name (e.g., 'opt_a103').
        job_num (int, optional): Used as the entry number in the database, as well as in ``job_name``.
        job_server_name (str, optional): Job's name on the server (e.g., 'a103').
        job_status (list, optional): The job's server and ESS statuses.
        level (Level, optional): The level of theory to use.
        max_job_time (float, optional): The maximal allowed job time on the server in hours (can be fractional).
        run_multi_species (bool, optional): Whether to run a job for multiple species in the same input file.
        reactions (list[ARCReaction], optional): Entries are ARCReaction instances, used for TS search methods.
        rotor_index (int, optional): The 0-indexed rotor number (key) in the species.rotors_dict dictionary.
        server (str): The server to run on.
        server_nodes (list, optional): The nodes this job was previously submitted to.
        species (list[ARCSpecies], optional): Entries are ARCSpecies instances.
                                              Either ``reactions`` or ``species`` must be given.
        testing (bool, optional): Whether the object is generated for testing purposes, ``True`` if it is.
        times_rerun (int, optional): Number of times this job was re-run with the same arguments (no trsh methods).
        torsions (list[list[int]], optional): The 0-indexed atom indices of the torsion(s).
        tsg (int, optional): TSGuess number if optimizing TS guesses.
        xyz (dict | list[dict], optional): The 3D coordinates to use. If not give, species.get_xyz() will be used.
    """

    def __init__(self,
                 project: str,
                 project_directory: str,
                 job_type: list[str] | str,
                 args: dict | None = None,
                 bath_gas: str | None = None,
                 checkfile: str | None = None,
                 conformer: int | None = None,
                 constraints: list[tuple[list[int], float]] | None = None,
                 cpu_cores: str | None = None,
                 dihedral_increment: float | None = None,
                 dihedrals: list[float] | None = None,
                 directed_scan_type: str | None = None,
                 ess_settings: dict | None = None,
                 ess_trsh_methods: list[str] | None = None,
                 execution_type: str | None = None,
                 fine: bool = False,
                 initial_time: datetime.datetime | str | None = None,
                 irc_direction: str | None = None,
                 job_id: int | None = None,
                 job_memory_gb: float = 14.0,
                 job_name: str | None = None,
                 job_num: int | None = None,
                 job_server_name: str | None = None,
                 job_status: list[dict | str] | None = None,
                 level: Level | None = None,
                 max_job_time: float | None = None,
                 run_multi_species: bool = False,
                 reactions: list[ARCReaction] | None = None,
                 rotor_index: int | None = None,
                 server: str | None = None,
                 server_nodes: list | None = None,
                 queue: str | None = None,
                 attempted_queues: list[str] | None = None,
                 species: list[ARCSpecies] | None = None,
                 testing: bool = False,
                 times_rerun: int = 0,
                 torsions: list[list[int]] | None = None,
                 tsg: int | None = None,
                 xyz: dict | list[dict] | None = None,
                 ):

        self.incore_capacity = 1
        self.job_adapter = 'gaussian'
        self.execution_type = execution_type or 'queue'
        self.command = ['g16', 'g09', 'g03']
        self.url = 'https://gaussian.com/'

        if species is None:
            raise ValueError('Cannot execute Gaussian without an ARCSpecies object.')

        _initialize_adapter(obj=self,
                            is_ts=False,
                            project=project,
                            project_directory=project_directory,
                            job_type=job_type,
                            args=args,
                            bath_gas=bath_gas,
                            checkfile=checkfile,
                            conformer=conformer,
                            constraints=constraints,
                            cpu_cores=cpu_cores,
                            dihedral_increment=dihedral_increment,
                            dihedrals=dihedrals,
                            directed_scan_type=directed_scan_type,
                            ess_settings=ess_settings,
                            ess_trsh_methods=ess_trsh_methods,
                            fine=fine,
                            initial_time=initial_time,
                            irc_direction=irc_direction,
                            job_id=job_id,
                            job_memory_gb=job_memory_gb,
                            job_name=job_name,
                            job_num=job_num,
                            job_server_name=job_server_name,
                            job_status=job_status,
                            level=level,
                            max_job_time=max_job_time,
                            run_multi_species=run_multi_species,
                            reactions=reactions,
                            rotor_index=rotor_index,
                            server=server,
                            server_nodes=server_nodes,
                            queue=queue,
                            attempted_queues=attempted_queues,
                            species=species,
                            testing=testing,
                            times_rerun=times_rerun,
                            torsions=torsions,
                            tsg=tsg,
                            xyz=xyz,
                            )
        if self.checkfile is None and species_may_read_previous_orbitals(self.species[0]):
            if os.path.isfile(os.path.join(self.local_path, self.check_file_name)):
                self.checkfile = self.readable_checkfile(os.path.join(self.local_path, self.check_file_name))
            elif self.species[0].checkfile is not None:
                self.checkfile = self.readable_checkfile(self.species[0].checkfile)

    def _user_requested_verytight(self) -> bool:
        """
        Return True if the user passed ``verytight`` through ``self.args``.

        When True, the fine-mode opt-keyword builder will skip auto-adding
        ``tight`` so the user's ``verytight`` wins unambiguously in the final
        ``opt=(...)`` clause assembled by ``combine_parameters``.

        Scope: only the ``keyword`` channel is meaningful here — ``block`` is for
        Gaussian input blocks and ``trsh`` is for ARC's troubleshooting layer,
        neither of which is the right place for a user opt-cutoff override.

        Notes for the implementer:
            - ``self.args['keyword']`` is a ``dict[str, str]`` (see
              ``Level._check_args`` at arc/level.py:281). Values may be in any
              case and may contain other keywords too (e.g. ``"opt=(verytight)
              freq=hpmodes"``).
            - Match must be word-bounded: a stray ``verytightscf`` should not
              count, and ``tight`` alone must NOT match.
            - Be defensive: ``self.args`` or ``self.args['keyword']`` may be
              missing or empty depending on how the Level was constructed.
        """
        keyword_args = (self.args or {}).get('keyword') or {}
        joined = ' '.join(str(v) for v in keyword_args.values())
        return re.search(r'\bverytight\b', joined, re.IGNORECASE) is not None

    @staticmethod
    def _fold_route_keyword(input_dict: dict,
                            keys: list[str],
                            keywords: tuple[str, ...],
                            name_fn: Callable[[str], str],
                            ) -> tuple[dict, list[str]]:
        """
        Remove a route keyword from the given entries of ``input_dict`` and fold its options into one list.
        The entries are read in the order given, so a later entry overrides an earlier one on the same option name.

        Args:
            input_dict (dict): The input dictionary.
            keys (list[str]): The entries to read, from lowest to highest precedence.
            keywords (tuple[str, ...]): The names of the route keyword, e.g., ``('scf',)``.
            name_fn (Callable): Maps an option to the name under which it competes with others.

        Returns:
            tuple[dict, list[str]]: A copy of ``input_dict`` without the keyword, and the folded options.
        """
        input_dict = input_dict.copy()
        option_lists = list()
        for key in keys:
            input_dict[key], options = pop_route_options(input_dict[key], keywords)
            option_lists.append(options)
        return input_dict, fold_route_options(option_lists, name_fn)

    def write_input_file(self) -> None:
        """
        Write the input file to execute the job on the server.

        The route remedies of ``args['trsh']`` are rendered as structured ``GaussianRemedies``, see
        ``read_remedies``. ``args`` is not modified. Each of the ``integral``, ``opt``, ``scf`` and ``guess`` keywords
        is written once per route. Where an option is given more than once, the precedence is ARC's job default, then
        the level's option, then a troubleshooting remedy, and the highest wins. ARC's job defaults are collected apart
        from the troubleshooting remedies. Once the quadratic-convergence SCF algorithm has failed (``no_xqc``), a
        quadratic-convergence option of the level is not written.
        """
        input_dict = dict()
        for key in ['block',
                    'dispersion',
                    'arc_defaults',
                    'fine',
                    'job_type_1',
                    'job_type_2',
                    'keywords',
                    'restricted',
                    'scan',
                    'slash_1',
                    'slash_2',
                    'trsh'
                    ]:
            input_dict[key] = ''
        update_input_dict_with_args(args={key: value for key, value in self.args.items() if key != 'trsh'},
                                    input_dict=input_dict)
        remedies = read_remedies(self.args.get('trsh'),
                                 GaussianRemedies,
                                 lambda trsh_args: upgrade_legacy_gaussian_trsh_args(trsh_args, self.ess_trsh_methods))
        method = 'cbs-qb3' if self.level.method == 'cbs-qb3-paraskevas' else self.level.method
        input_dict['auxiliary_basis'] = self.level.auxiliary_basis or ''
        input_dict['basis'] = get_gaussian_basis(self.level.basis) if self.level.basis else ''
        input_dict['charge'] = self.charge
        input_dict['checkfile'] = '%chk=check.chk'
        input_dict['cpus'] = self.cpu_cores
        input_dict['label'] = self.species_label
        input_dict['memory'] = self.input_file_memory
        input_dict['method'] = get_ess_method_spelling(method, 'gaussian')
        input_dict['multiplicity'] = self.multiplicity
        input_dict['scan_trsh'] = self.args['keyword']['scan_trsh'] if 'scan_trsh' in self.args['keyword'] else ''
        integral_algorithm = f'Acc2E={remedies.two_electron_accuracy}' \
            if remedies.two_electron_accuracy is not None else 'Acc2E=12'
        grid_remedy = remedies.integration_grid is not None
        input_dict['xyz'] = [xyz_to_str(xyz) for xyz in self.xyz] if self.run_multi_species else xyz_to_str(self.xyz)

        if self.level.basis is not None:
            input_dict['slash_1'] = '/'
            if self.level.auxiliary_basis is not None:
                input_dict['slash_2'] = '/'

        if self.level.method_type in ['semiempirical', 'force_field']:
            self.checkfile = None

        if self.level.dispersion is not None:
            input_dict['dispersion'] = self.level.dispersion

        is_ro_method = method[:2] == 'ro'
        scf_remedies = ['xqc' if option == 'qc' else option for option in remedies.scf] \
            if not is_ro_method and remedies.xqc_allowed else list(remedies.scf)

        analytic_hessian = gaussian_method_has_analytic_hessian(method, self.level.method_type)

        cc_keyword = ''
        cc_target = get_gaussian_cc_maxcyc_target(method) if remedies.cc_max_cycles is not None else None
        if cc_target == 'method':
            input_dict['method'] = set_cc_maxcyc(input_dict['method'], remedies.cc_max_cycles)
        elif cc_target is not None:
            cc_keyword = f'{cc_target}=(maxcyc={remedies.cc_max_cycles})'

        hoist_guess = self.species[0].number_of_atoms > 1
        input_dict['keywords'], level_guess_options = pop_route_options(input_dict['keywords'], ('guess',))
        trsh_guess_options = [remedies.guess] if remedies.guess else list()
        trsh_tokens = list()
        if not hoist_guess:
            if level_guess_options:
                guess_options = fold_route_options([level_guess_options, trsh_guess_options], get_guess_option_name)
                input_dict['keywords'] = ' '.join(part for part in [input_dict['keywords'],
                                                                    f"guess=({','.join(guess_options)})"] if part)
            elif remedies.guess:
                trsh_tokens.append(f'guess={remedies.guess}')
        if remedies.nosymm:
            trsh_tokens.append('nosymm')
        trsh_tokens.extend(remedies.extra_keywords)
        if cc_keyword:
            trsh_tokens.append(cc_keyword)
        input_dict['trsh'], extra_trsh_integral_options = pop_integral_options(' '.join(trsh_tokens))

        input_dict['keywords'], level_integral_options = pop_integral_options(input_dict['keywords'])
        trsh_integral_options = list(extra_trsh_integral_options)
        if grid_remedy:
            trsh_integral_options.append(f'grid={remedies.integration_grid}')
        if remedies.two_electron_accuracy is not None:
            trsh_integral_options.append(integral_algorithm)
        integral = fold_integral_options(['grid=ultrafine', 'Acc2E=12'], level_integral_options, trsh_integral_options)
        integral_placed = False

        max_c = remedies.opt_max_cycles or 100

        if self.job_type in GAUSSIAN_CARTESIAN_JOB_TYPES:
            keywords = ['ts', 'calcfc', 'noeigentest', f'maxcycle={max_c}'] if self.is_ts else ['calcfc']
            if not analytic_hessian:
                keywords = ['ts', 'noeigentest', f'maxcycle={max_c}'] if self.is_ts else []
                if self.is_ts:
                    logger.warning(f'The transition state optimization of {self.species_label} uses '
                                   f'{self.level.method}, which has no analytic Hessian. The search starts from an '
                                   f'estimated Hessian.')
            if self.fine:
                tight_keyword = ['tight'] if remedies.opt_tight and not self._user_requested_verytight() else []
                if self.level.method_type in ['dft', 'composite']:
                    input_dict['fine'] = integral
                    integral_placed = True
                    input_dict['arc_defaults'] += ' scf=(tight,direct)'
                if self.is_ts:
                    keywords.extend([*tight_keyword, 'maxstep=5'])
                else:
                    keywords.extend([*tight_keyword, 'maxstep=5', f'maxcycle={max_c}'])
            input_dict['job_type_1'] = "opt" if not keywords or self.level.method_type not in ['dft', 'composite', 'wavefunction']\
                else f"opt=({', '.join(key for key in keywords)})"

        elif self.job_type == 'freq':
            input_dict['job_type_2'] = f'freq IOp(7/33=1) scf=(tight, direct) {integral}'
            integral_placed = True

        elif self.job_type == 'optfreq':
            input_dict['job_type_2'] = 'freq IOp(7/33=1)'

        elif self.job_type in ['sp', 'conf_sp']:
            input_dict['job_type_1'] = integral
            integral_placed = True
            input_dict['arc_defaults'] += ' scf=(tight, direct)'

        elif self.job_type == 'stability':
            input_dict['job_type_1'] = f'{STABILITY_KEYWORD} {integral}'
            integral_placed = True
            input_dict['arc_defaults'] += ' scf=(tight, direct)'

        elif self.job_type == 'scan':
            scans, scans_strings = list(), list()
            if self.rotor_index is not None and self.species[0].rotors_dict:
                scans = self.species[0].rotors_dict[self.rotor_index]['scan']
            elif len(self.torsions):
                scans = torsions_to_scans(self.torsions)
            else:
                raise ValueError(f'Could not determine scan parameters for scan job {self.job_name}')
            scans = [scans] if not isinstance(scans[0], list) else scans
            for scan_indices in scans:
                scans_strings.append(' '.join([str(atom_index) for atom_index in scan_indices]))
            if self.torsions is None or not len(self.torsions):
                self.torsions = torsions_to_scans(scans, direction=-1)

            ts = 'ts, ' if self.is_ts else ''
            force_constants = 'calcfc, ' if analytic_hessian else ''
            input_dict['job_type_1'] = f'opt=({ts}modredundant, {force_constants}noeigentest, maxStep=5){integral}'
            integral_placed = True
            input_dict['arc_defaults'] += ' scf=(tight, direct)'
            input_dict['scan'] = '\n\n' if not input_dict['scan'] else input_dict['scan']
            for scan in scans_strings:
                input_dict['scan'] += f'D {scan} S {int(360 / self.scan_res)} {self.scan_res:.1f}\n'

        elif self.job_type == 'irc':
            if self.fine:
                input_dict['fine'] = integral
                integral_placed = True
                input_dict['arc_defaults'] += ' scf=(direct)'
            force_constants = 'CalcAll' if analytic_hessian else 'CalcFC, GradientOnly'
            input_dict['job_type_1'] = f'irc=({force_constants}, {self.irc_direction}, maxpoints=50, stepsize=7)'

        if (remedies.two_electron_accuracy is not None or grid_remedy) and not input_dict['fine'] \
                and not integral_placed and self.job_type in (*GAUSSIAN_CARTESIAN_JOB_TYPES, 'irc', 'directed_scan'):
            level_sets_accuracy = any(get_integral_option_name(option) == 'acc2e' for option in level_integral_options)
            accuracy_options = [integral_algorithm] \
                if remedies.two_electron_accuracy is not None or not level_sets_accuracy else list()
            grid_options = [f'grid={remedies.integration_grid}'] if grid_remedy else list()
            input_dict['fine'] = fold_integral_options(level_integral_options,
                                                       list(extra_trsh_integral_options),
                                                       grid_options + accuracy_options)
            integral_placed = True

        if not integral_placed and (level_integral_options or trsh_integral_options):
            input_dict['keywords'] = ' '.join(
                part for part in [input_dict['keywords'],
                                  fold_integral_options(level_integral_options, trsh_integral_options)] if part)

        for constraint_tuple in self.constraints:
            constraint_type = constraint_type_dict[len(constraint_tuple[0])]
            constraint_atom_indices = ' '.join([str(atom_index) for atom_index in constraint_tuple[0]])
            input_dict['scan'] = '\n\n' if not input_dict['scan'] else input_dict['scan']
            input_dict['scan'] += f"{constraint_type} {constraint_atom_indices} ={constraint_tuple[1]:.2f} B\n" \
                                  f"{constraint_type} {constraint_atom_indices} F\n"

        if self.level.solvation_method is not None:
            input_dict['job_type_1'] += f' SCRF=({self.level.solvation_method}, Solvent={self.level.solvent})'

        restricted_flags = is_restricted(self)
        restricted_list = ["" if flag else 'u' for flag in ([restricted_flags]
                           if isinstance(restricted_flags, bool) else restricted_flags)]

        shared_guess_options, species_guess_options = list(), list()
        if hoist_guess:
            guess_options = fold_route_options([level_guess_options, trsh_guess_options], get_guess_option_name)
            has_source = any(get_guess_option_name(option) == 'source' for option in guess_options)
            always = any(option.lower() == 'always' for option in guess_options)
            if not has_source and not always and self.checkfile is not None and os.path.isfile(self.checkfile):
                guess_options = ['read'] + guess_options
                has_source = True
            if has_source:
                shared_guess_options = guess_options
            else:
                species_guess_options = guess_options
        if shared_guess_options:
            shared_guess = f'guess={shared_guess_options[0]}' if len(shared_guess_options) == 1 \
                else f"guess=({','.join(shared_guess_options)})"
            input_dict['job_type_1'] = f"{input_dict['job_type_1']} {shared_guess}".strip()
        mix_guess_flags = [not shared_guess_options and spc.number_of_atoms > 1
                           and needs_broken_symmetry_guess(spc, restricted=restricted_list[index] == '')
                           for index, spc in enumerate(self.species if self.run_multi_species else self.species[:1])]

        route_keys = ['arc_defaults', 'job_type_1', 'job_type_2', 'fine', 'keywords', 'trsh']
        input_dict, other_opt_parameters = self._fold_route_keyword(input_dict, route_keys, ('opt',),
                                                                    get_opt_option_name)
        trsh_opt_parameters = list(remedies.opt)
        if trsh_opt_parameters or other_opt_parameters:
            if not analytic_hessian:
                kept_trsh_parameters = prioritize_opt_methods(trsh_opt_parameters, analytic_hessian=False)
                dropped_parameters = [p for p in trsh_opt_parameters if p not in kept_trsh_parameters]
                if dropped_parameters:
                    logger.debug(f'Dropped the Hessian options {dropped_parameters} of the {self.level.method} '
                                 f'{self.job_type} job of {self.species_label}, which has no analytic Hessian.')
                trsh_opt_parameters = kept_trsh_parameters
            folded_opt_parameters = fold_route_options([other_opt_parameters, trsh_opt_parameters],
                                                       get_opt_option_name)
            parameters_opt = prioritize_opt_methods(sorted(folded_opt_parameters))
            bare_opt_removed = re.sub(r'(?<!\S)opt(?!\S)', '', input_dict['job_type_1']).strip()
            if parameters_opt:
                input_dict['job_type_1'] = f"opt=({','.join(parameters_opt)}) {bare_opt_removed}"
            elif self.job_type in GAUSSIAN_OPT_JOB_TYPES:
                input_dict['job_type_1'] = f'opt {bare_opt_removed}'.strip()
            else:
                input_dict['job_type_1'] = bare_opt_removed

        input_dict, scf_options = self._fold_route_keyword(input_dict, route_keys, ('scf',), get_scf_option_name)
        no_xqc = not remedies.xqc_allowed or 'no_xqc' in (self.ess_trsh_methods or list()) \
            or 'no_xqc' in list((self.args.get('trsh') or dict()).values())
        if no_xqc:
            scf_options = [option for option in scf_options if option.lower() not in SCF_ALGORITHM_NAMES]
        parameters = sorted(fold_route_options([scf_options, scf_remedies], get_scf_option_name))
        trsh_base = ' '.join(input_dict['trsh'].split())
        input_dict['trsh'] = trsh_base + (f" scf=({','.join(parameters)})" if parameters else '')

        terms_irc = [r'irc=\((.*?)\)', r'irc=(\w+)']
        input_dict, other_irc_parameters = combine_parameters(input_dict, terms_irc)
        trsh_irc_parameters = list(remedies.irc)
        if not analytic_hessian:
            trsh_irc_parameters = [parameter for parameter in trsh_irc_parameters if parameter != 'LQA']
        parameters_irc = sorted(set(trsh_irc_parameters) | set(other_irc_parameters))
        if parameters_irc:
            input_dict['job_type_1'] = f"irc=({','.join(parameters_irc)}) {input_dict['job_type_1']}"

        input_dict['job_type_1'] = input_dict['job_type_1'].replace('  ', ' ')

        input_file = ''
        input_dict_origin = input_dict.copy()

        def get_trsh_slot(spc: ARCSpecies) -> str:
            """
            Get the trsh slot of a species: the route fragment, with its quadratic-convergence SCF request replaced
            by ``use=L506`` if the method is restricted open-shell and the species has unpaired electrons.
            """
            if not (is_ro_method and spc.multiplicity > 1):
                return input_dict_origin['trsh']
            kept, removed = split_quadratic_scf_options(parameters)
            if not removed:
                return input_dict_origin['trsh']
            tokens = trsh_base.split() + ([f"scf=({','.join(kept)})"] if kept else [])
            if not any('use=l506' in token.lower() for token in tokens):
                tokens.append('use=L506')
            return ' '.join(tokens)

        def get_job_type_1(index: int) -> str:
            """
            Get the first route slot of a species: the shared slot with the species' ``guess=mix`` and the guess
            options that name no guess source.
            """
            options = (['mix'] if mix_guess_flags[index] else list()) + species_guess_options
            if not options:
                return input_dict_origin['job_type_1']
            guess = f'guess={options[0]}' if len(options) == 1 else f"guess=({','.join(options)})"
            return f"{input_dict_origin['job_type_1']} {guess}".strip()

        if not self.run_multi_species:
            input_dict['trsh'] = get_trsh_slot(self.species[0])
            input_dict['restricted'] = restricted_list[0]
            input_dict['job_type_1'] = get_job_type_1(0)
            input_file = Template(input_template).render(**input_dict)
            capture_input_options(self, input_file)
        else:
            input_options = dict()
            for index, spc in enumerate(self.species):
                input_dict['charge'] = input_dict_origin['charge'][index]
                input_dict['label'] = input_dict_origin['label'][index]
                input_dict['multiplicity'] = input_dict_origin['multiplicity'][index]
                input_dict['xyz'] = input_dict_origin['xyz'][index]
                input_dict['restricted'] = restricted_list[index]
                input_dict['trsh'] = get_trsh_slot(spc)
                input_dict['job_type_1'] = get_job_type_1(index)
                species_input = Template(input_template).render(**input_dict)
                input_options[spc.label] = get_input_options(self.job_adapter, species_input)
                input_file += species_input
                if index < len(self.species) - 1:
                    input_file += '\n--link1--\n'
            self.input_options = input_options
        with open(os.path.join(self.local_path, input_filenames[self.job_adapter]), 'w') as f:
            f.write(input_file)

    def set_files(self) -> None:
        """
        Set files to be uploaded and downloaded. Writes the files if needed.
        Modifies the self.files_to_upload and self.files_to_download attributes.

        self.files_to_download is a list of remote paths.

        self.files_to_upload is a list of dictionaries, each with the following keys:
        ``'name'``, ``'source'``, ``'make_x'``, ``'local'``, and ``'remote'``.
        If ``'source'`` = ``'path'``, then the value in ``'local'`` is treated as a file path.
        Else if ``'source'`` = ``'input_files'``, then the value in ``'local'`` will be taken
        from the respective entry in inputs.py
        If ``'make_x'`` is ``True``, the file will be made executable.
        """
        # 1. ** Upload **
        # 1.1. submit file
        if self.execution_type != 'incore':
            # we need a submit file for single or array jobs (either submitted to local or via SSH)
            self.write_submit_script()
            self.files_to_upload.append(self.get_file_property_dictionary(
                file_name=submit_filenames[servers[self.server]['cluster_soft']]))
        # 1.2. input file
        if not self.iterate_by:
            # if this is not a job array, we need the ESS input file
            self.write_input_file()
            self.files_to_upload.append(self.get_file_property_dictionary(file_name=input_filenames[self.job_adapter]))
        # 1.3. checkfile
        if self.checkfile is not None and os.path.isfile(self.checkfile):
            self.files_to_upload.append(self.get_file_property_dictionary(file_name='check.chk',
                                                                          local=self.checkfile))
        # 1.4. HDF5 file
        if self.iterate_by and os.path.isfile(os.path.join(self.local_path, 'data.hdf5')):
            self.files_to_upload.append(self.get_file_property_dictionary(file_name='data.hdf5'))
        # 1.5 job.sh
        job_sh_dict = self.set_job_shell_file_to_upload()  # Set optional job.sh files if relevant.
        if job_sh_dict is not None:
            self.files_to_upload.append(job_sh_dict)
        # 2. ** Download **
        # 2.1. HDF5 file
        if self.iterate_by and os.path.isfile(os.path.join(self.local_path, 'data.hdf5')):
            self.files_to_download.append(self.get_file_property_dictionary(file_name='data.hdf5'))
        else:
            # 2.2. log file
            self.files_to_download.append(self.get_file_property_dictionary(
                file_name=output_filenames[self.job_adapter]))
            # 2.3. checkfile
            self.files_to_download.append(self.get_file_property_dictionary(file_name='check.chk'))

    def set_additional_file_paths(self) -> None:
        """
        Set additional file paths specific for the adapter.
        Called from set_file_paths() and extends it.
        """
        pass

    def set_input_file_memory(self) -> None:
        """
        Set the input_file_memory attribute.
        """
        # Gaussian's %mem is the total memory budget for the process. ARC keeps
        # scheduler memory in MiB and intentionally gives Gaussian only part of
        # that total so the queue allocation retains headroom. This matters most
        # on capped nodes: e.g., a human "10 GB" node is only ~9.31 GiB, and if
        # ARC already requests ~95% of a node, passing the entire allocation to
        # %mem leaves too little room for runtime overhead and can trigger galloc.
        submit_script_memory_mib = self.submit_script_memory_mib or math.ceil(self.job_memory_gb * 1024)
        headroom_fraction = get_memory_headroom_fraction(self.ess_trsh_methods)
        self.input_file_memory = max(1, math.floor(submit_script_memory_mib * headroom_fraction))

    def execute_incore(self):
        """
        Execute a job incore.
        """
        binary = which(self.command,
                       return_bool=False,
                       raise_error=True,
                       raise_msg=f'Please install {self.job_adapter}, see {self.url} for more information.',
                       )
        binary_name = os.path.basename(binary)
        self._log_job_execution()
        commands = [cmd.replace('g16', binary_name) for cmd in incore_commands[self.job_adapter]]
        execute_command(commands)

    def execute_queue(self):
        """
        Execute a job to the server's queue.
        """
        self.legacy_queue_execution()


register_job_adapter('gaussian', GaussianAdapter)
