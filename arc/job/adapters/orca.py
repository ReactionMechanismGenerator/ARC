"""
An adapter for executing Orca 5/6 jobs

https://orcaforum.kofo.mpg.de/app.php/portal
"""

import datetime
import math
import os
import re
from typing import TYPE_CHECKING

from mako.template import Template

from arc.common import (count_electrons,
                        get_angle_in_180_range,
                        get_logger,
                        is_multiplicity_parity_valid,
                        torsions_to_scans,
                        )
from arc.exceptions import InputError
from arc.imports import incore_commands, settings
from arc.job.adapter import JobAdapter, constraint_type_dict
from arc.job.adapters.common import (BROKEN_SYMMETRY_METHODS,
                                     DOUBLE_HYBRID_METHODS,
                                     _initialize_adapter,
                                     adopted_reference_is_unrestricted,
                                     derived_instability_breaks_spin_symmetry,
                                     is_restricted,
                                     job_scf_reference_is_restricted,
                                     species_may_read_previous_orbitals,
                                     update_input_dict_with_args,
                                     which,
                                     )
from arc.job.factory import register_job_adapter
from arc.job.input_options import capture_input_options
from arc.job.local import execute_command
from arc.level import Level
from arc.settings.settings import orca_default_options_dict
from arc.species.converter import xyz_to_str
from arc.species.vectors import calculate_dihedral_angle

if TYPE_CHECKING:
    from arc.reaction import ARCReaction
    from arc.species import ARCSpecies


logger = get_logger()

ORCA_PNO_THRESHOLD_TOKENS = ('loosepno', 'normalpno', 'tightpno')


def _keywords_carry_pno_threshold(keywords: dict) -> bool:
    """
    Whether any keyword value already carries a DLPNO accuracy keyword (LoosePNO, NormalPNO or TightPNO).
    The match is case-insensitive and on whole whitespace-separated tokens, ignoring non-alphanumeric characters
    around and within a token (so ``!TightPNO`` matches). Values which are not strings, and a ``keywords`` which is
    not a dictionary, carry no threshold.

    Args:
        keywords (dict): The ``keyword`` entry of the job args.

    Returns:
        bool: Whether a PNO threshold keyword is present.
    """
    if not isinstance(keywords, dict):
        return False
    return any(re.sub(r'[^a-z0-9]', '', token) in ORCA_PNO_THRESHOLD_TOKENS
               for val in keywords.values() if isinstance(val, str)
               for token in val.lower().split())


ORCA_METHOD_ALIASES = {
    'wb97xd3': 'wb97x-d3',
}

ORCA_RI_COSX_KEYWORDS = frozenset({'ri', 'ri-j', 'splitrij', 'split-ri-j', 'rijonx', 'rijdx', 'rijcosx', 'rijk', 'ri-jk',
                                   'nocosx', 'norijcosx'})
ORCA_OFF_VALUES = frozenset({'off', 'false', '0', 'no'})


def strip_orca_ri_cosx_keywords(args: dict) -> tuple[dict, list[str], list[str]]:
    """
    Remove the keywords that select an RI or COSX approximation of the Coulomb and exchange integrals
    from the ``keyword`` entries and the ``!`` lines of the ``block`` entries of a level's args.

    Keywords are matched token by token, case-insensitively, so a value holding several keywords loses only the
    matching ones. An entry or a ``!`` line left without any token is removed. Also removes ``NoCOSX`` and
    ``NoRIJCOSX``, which switch ORCA to RIJONX rather than to exact integrals.
    All other keywords, and the lines of the ``block`` entries which do not start with ``!``, are kept as given.
    A line of the latter kind that selects an RI or COSX approximation (e.g., ``RI on`` within a ``%method`` block)
    is not rewritten; the key of its block entry is reported instead.

    Args:
        args (dict): The level's args, e.g. ``{'keyword': {'general': 'rijcosx tightpno'}, 'block': {}}``.

    Returns:
        tuple[dict, list[str], list[str]]: A new args dictionary (``args`` itself is not modified), the removed
                                           keyword tokens as given in order of appearance, and the keys of the
                                           ``block`` entries still selecting an RI or COSX approximation.
    """
    new_args = {key: (dict(val) if isinstance(val, dict) else val) for key, val in args.items()}
    removed, unresolved_blocks = list(), list()
    keywords = new_args.get('keyword')
    if isinstance(keywords, dict):
        for key, value in list(keywords.items()):
            kept, removed_tokens = _split_orca_ri_cosx_tokens(str(value).split())
            if not removed_tokens:
                continue
            removed.extend(removed_tokens)
            if kept:
                keywords[key] = ' '.join(kept)
            else:
                del keywords[key]
    blocks = new_args.get('block')
    if isinstance(blocks, dict):
        for key, value in list(blocks.items()):
            if not isinstance(value, str):
                continue
            lines = list()
            for line in value.split('\n'):
                stripped = line.strip()
                if stripped.startswith('!'):
                    kept, removed_tokens = _split_orca_ri_cosx_tokens(stripped[1:].split())
                    removed.extend(removed_tokens)
                    if removed_tokens and not kept:
                        continue
                    if removed_tokens:
                        line = line[:len(line) - len(line.lstrip())] + '!' + ' '.join(kept)
                elif _selects_orca_ri_cosx(stripped.split('#')[0].split()) and key not in unresolved_blocks:
                    unresolved_blocks.append(key)
                lines.append(line)
            blocks[key] = '\n'.join(lines)
    return new_args, removed, unresolved_blocks


def _split_orca_ri_cosx_tokens(tokens: list[str]) -> tuple[list[str], list[str]]:
    """
    Split keyword tokens into those which are not and those which are an RI or COSX keyword.

    Args:
        tokens (list[str]): The keyword tokens.

    Returns:
        tuple[list[str], list[str]]: The kept tokens and the removed tokens, each in the given order.
    """
    kept = [token for token in tokens if token.lower() not in ORCA_RI_COSX_KEYWORDS]
    removed = [token for token in tokens if token.lower() in ORCA_RI_COSX_KEYWORDS]
    return kept, removed


def _selects_orca_ri_cosx(tokens: list[str]) -> bool:
    """
    Determine whether the tokens of an ORCA input line select an RI or COSX approximation.

    A ``RI`` token selects it unless it is followed by a value that switches it off (e.g., ``RI off``).

    Args:
        tokens (list[str]): The tokens of the line.

    Returns:
        bool: Whether an RI or COSX approximation is selected.
    """
    for i, token in enumerate(tokens):
        if token.lower() not in ORCA_RI_COSX_KEYWORDS:
            continue
        if token.lower() == 'ri' and i + 1 < len(tokens) and tokens[i + 1].lower() in ORCA_OFF_VALUES:
            continue
        return True
    return False


def _format_orca_method(method: str) -> str:
    """
    Convert ARC method names to ORCA-friendly labels when needed.
    """
    if not method:
        return method
    if method.lower() == 'wb97xd':
        logger.warning('ORCA does not support wb97xd; use wb97x or wb97x-d3.')
    return ORCA_METHOD_ALIASES.get(method.lower(), method)


def _format_orca_basis_token(token: str) -> str:
    """
    Convert def2 basis tokens to ORCA formatting (e.g., def2tzvp -> def2-tzvp).
    """
    if not token:
        return token
    parts = token.split('/')
    base = parts[0]
    if base.lower().startswith('def2'):
        base_rest = base[4:]
        if base_rest.startswith('-'):
            base_rest = base_rest[1:]
        if base_rest:
            base = f"def2-{base_rest.lower()}"
    if len(parts) > 1:
        parts = [base] + [part.lower() for part in parts[1:]]
        return '/'.join(parts)
    return base


def _format_orca_basis(basis: str) -> str:
    """
    Convert basis strings to ORCA-friendly labels where applicable.
    """
    if not basis:
        return basis
    return ' '.join(_format_orca_basis_token(token) for token in basis.split())

default_job_settings, global_ess_settings, input_filenames, output_filenames, servers, submit_filenames = \
    settings['default_job_settings'], settings['global_ess_settings'], settings['input_filenames'], \
    settings['output_filenames'], settings['servers'], settings['submit_filenames']

# job_type_1: 'SP', 'Opt', 'OptTS', 'Freq'
# job_type_2: reserved for Opt + Freq.
# restricted: 'R' = closed-shell SCF, 'U' = spin unrestricted SCF, 'RO' = open-shell spin restricted SCF
# auxiliary_basis: required for DLPNO calculations (speed up calculation)
# cabs: Complementary Auxiliary Basis Set for F12 calculations (e.g., cc-pVTZ-F12-CABS)
# memory: MB per core (must increase as system gets larger)
# cpus: must be less than number of electron pairs, defaults to min(heavy atoms, cpus limit)
# job_options_blocks: input blocks that enable detailed control over program
# job_options_keywords: input keywords that control the job
# method_class: 'HF' for wavefunction methods (hf, mp, cc, dlpno ...). 'KS' for DFT methods.
# options: additional keywords to control job (e.g., TightSCF, NormalPNO ...)
input_template = """!${restricted}${method_class} ${method} ${basis} ${auxiliary_basis}${cabs} ${keywords}
!${job_type_1} 
${job_type_2}${orbital_guess}
%%maxcore ${memory}
%%pal nprocs ${cpus} end

* xyz ${charge} ${multiplicity}
${xyz}
*

%%scf
MaxIter 999${scf_keys}
end${scan}
${block}
"""


ORBITALS_DOWNLOAD_JOB_TYPES = ['composite', 'opt', 'optfreq', 'stability']
ORBITALS_GUESS_JOB_TYPES = ['conf_opt', 'conf_sp', 'freq', 'irc', 'opt', 'optfreq', 'scan', 'sp', 'stability']
SYMMETRY_BREAKING_JOB_TYPES = ['conf_opt', 'conf_sp', 'freq', 'irc', 'opt', 'optfreq', 'scan', 'sp']
MULTIREFERENCE_METHOD_TOKENS = ('casscf', 'mrci', 'nevpt2', 'caspt2', 'rs2')
ORCA_IRC_DIRECTIONS = {'forward': 'forward', 'reverse': 'backward'}
ORCA_IRC_TRAJECTORY_LETTERS = {'forward': 'F', 'reverse': 'B'}
ORCA_IRC_MAX_ITERATIONS = 100
ORCA_IRC_SUB_BLOCKS = ('monitor_internals',)
ORCA_IRC_RESERVED_SETTINGS = ('Direction', 'Hess_Filename')
ORCA_DOUBLE_HYBRID_FAMILIES = ('b2ncplyp', 'wb2', 'revdsd', 'revdod', 'dsd', 'dod', 'rsxqidh', 'rsx0dh', 'wb88pp86',
                               'wpbepp86', 'pr2scan', 'wpr2scan', 'kpr2scan', 'r2scan0dh', 'r2scan02', 'r2scancidh',
                               'r2scanqidh')


def _is_double_hybrid(method: str) -> bool:
    """
    Determine whether a method is a double hybrid functional.

    Args:
        method (str): The method, in any of its spellings.

    Returns:
        bool: Whether the method, without its ``dlpno-``, ``ri-``, ``scs-`` and ``sos-`` prefixes,
              starts with the name of a double hybrid functional.
    """
    name = re.sub(r'^(?:(?:dlpno|ri|scs|sos\d?)-)+', '', method.lower())
    name = re.sub(r'[-()]', '', name)
    return name.startswith((*DOUBLE_HYBRID_METHODS, *ORCA_DOUBLE_HYBRID_FAMILIES))


def _is_mp2(method: str) -> bool:
    """
    Determine whether a method is an MP2 variant.

    Args:
        method (str): The method.

    Returns:
        bool: Whether the method is MP2, RI-MP2, DLPNO-MP2 or a spin-scaled form of them.
    """
    return method.lower().endswith('mp2')


def orca_can_follow_irc(level: Level, restricted: bool = True) -> bool:
    """
    Determine whether ORCA can follow an IRC path at a level of theory.

    HF, DFT (double hybrids included), MP2 and RI-MP2 have the gradients a path needs, and so do DLPNO-MP2
    and DLPNO double hybrids with a restricted reference. Coupled cluster, DLPNO coupled cluster,
    configuration interaction, multireference methods and perturbation theory beyond second order do not.

    Args:
        level (Level): The level of theory.
        restricted (bool, optional): Whether the job runs a restricted reference.

    Returns:
        bool: Whether an IRC job can be run.
    """
    method = level.method.lower()
    if any(token in method for token in MULTIREFERENCE_METHOD_TOKENS) or 'f12' in method \
            or re.search(r'mp(?:[3-9]|2\.\d)', method) is not None \
            or ('dlpno' in method and not restricted):
        return False
    return _is_mp2(method) \
        or method.replace('-', '') in BROKEN_SYMMETRY_METHODS \
        or _is_double_hybrid(method) \
        or level.method_type == 'dft'


def _read_irc_blocks(block: str) -> list[tuple[int, set[str]]]:
    """
    Read the ``%irc`` blocks of ORCA input blocks. A comment runs from ``#`` to the next ``#`` or to the end
    of its line, and ``=``, ``;`` and ``,`` separate words as whitespace does. Comments and the content of
    sub-blocks are not read.

    Args:
        block (str): The input blocks.

    Returns:
        list[tuple[int, set[str]]]: For each ``%irc`` block, the index in ``block`` right after ``%irc``
                                    and the lowercase words of its settings.
    """
    text = re.sub(r'#[^#\n]*#?', lambda comment: ' ' * len(comment.group()), block)
    blocks = list()
    for header in re.finditer(r'%irc\b', text, flags=re.IGNORECASE):
        depth, words = 0, set()
        for token in re.findall(r'"[^"]*"|[^\s"=;,]+', text[header.end():]):
            word = token.lower()
            if word == 'end':
                if not depth:
                    break
                depth -= 1
            elif word in ORCA_IRC_SUB_BLOCKS:
                depth += 1
            elif not depth:
                words.add(word)
        blocks.append((header.end(), words))
    return blocks


def _read_use_num_freq(args: dict) -> bool:
    """
    Read the ``use_num_freq`` option of a job, taken from the settings if the job's arguments do not give it.

    Args:
        args (dict): The job arguments.

    Returns:
        bool: Whether numerical frequencies were requested.

    Raises:
        InputError: If the value is not ``true``, ``yes``, ``1``, ``false``, ``no`` or ``0``.
    """
    value = args['keyword'].get('use_num_freq',
                                orca_default_options_dict['freq']['keyword'].get('use_num_freq', False))
    word = str(value).strip().lower()
    if word in ('true', 'yes', '1'):
        return True
    if word in ('false', 'no', '0'):
        return False
    raise InputError(f'use_num_freq must be one of true, yes, 1, false, no or 0, got {value!r}.')


def get_reserved_irc_settings(args: dict | None) -> list[str]:
    """
    Get the ``%irc`` settings which the input blocks of a level set although only ARC may set them.

    Args:
        args (dict | None): The job or level arguments.

    Returns:
        list[str]: The reserved settings found, in the spelling of ``ORCA_IRC_RESERVED_SETTINGS``.
    """
    blocks = '\n'.join(str(value) for value in ((args or dict()).get('block') or dict()).values())
    words = set().union(*[words for _, words in _read_irc_blocks(blocks)])
    return [setting for setting in ORCA_IRC_RESERVED_SETTINGS if setting.lower() in words]


def _merge_irc_block(block: str, settings_lines: dict) -> str:
    """
    Add ARC's IRC settings to the input blocks, keeping the settings of an existing ``%irc`` block.

    Args:
        block (str): The input blocks.
        settings_lines (dict): ARC's ``%irc`` settings, keyed by keyword, with the value as written.

    Returns:
        str: The blocks, holding exactly one ``%irc`` block if they held at most one.
    """
    user_blocks = _read_irc_blocks(block)
    user_words = user_blocks[0][1] if user_blocks else set()
    lines = ''.join(f'\n{key} {value}' for key, value in settings_lines.items() if key.lower() not in user_words)
    if not user_blocks:
        return f'{block}\n%irc{lines}\nend\n'
    start = user_blocks[0][0]
    return f'{block[:start]}{lines}\n{block[start:]}'


class OrcaAdapter(JobAdapter):
    """
    A class for executing Orca jobs.

    Args:
        project (str): The project's name. Used for setting the remote path.
        project_directory (str): The path to the local project directory.
        job_type (list, str): The job's type, validated against ``JobTypeEnum``. If it's a list, pipe.py will be called.
        args (dict, optional): Methods (including troubleshooting) to be used in input files.
                               Keys are either 'keyword', 'block', or 'trsh', values are dictionaries with values
                               to be used either as keywords or as blocks in the respective software input file.
                               If 'trsh' is specified, an action might be taken instead of appending a keyword or a
                               block to the input file (e.g., change server or change scan resolution).
        bath_gas (str, optional): A bath gas. Currently only used in OneDMin to calculate L-J parameters. Allowed values
                                  are: ``'He'``, ``'Ne'``, ``'Ar'``, ``'Kr'``, ``'H2'``, ``'N2'``, or ``'O2'``.
        checkfile (str, optional): The path to a previous job's orbitals file (``.gbw``) to be used in the current job.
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
        xyz (dict, optional): The 3D coordinates to use. If not give, species.get_xyz() will be used.
    """

    check_file_name = 'input.gbw'
    guess_file_name = 'guess.gbw'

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
                 xyz: dict | None = None,
                 ):

        self.incore_capacity = 1
        self.job_adapter = 'orca'
        self.execution_type = execution_type or 'queue'
        self.command = 'orca'
        self.url = 'https://orcaforum.kofo.mpg.de/app.php/portal'

        if species is None:
            raise ValueError('Cannot execute Orca without an ARCSpecies object.')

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

    def scf_accepts_a_starting_guess(self) -> bool:
        """
        Report whether this job composes an SCF a starting guess can be handed to.

        The shape of the job alone, without asking whether a guess is available: the job type,
        the job array and the atom count. ``reads_orbital_guess`` answers it together with the
        presence of a readable orbitals file, and ``spin_symmetry_breaking_operands`` answers it
        together with the absence of one, so the same SCF is described by whichever of the two
        mechanisms is open to it.

        ``ORBITALS_GUESS_JOB_TYPES`` holds the job types this adapter writes an SCF on one
        starting structure for: the ``opt``, ``conf_opt``, ``optfreq`` and ``scan`` jobs, whose
        first SCF is the one the guess seeds and whose later points ORCA propagates orbitals
        through itself, and the ``freq``, ``sp``, ``conf_sp`` and ``stability`` jobs, which run
        a single SCF, and the ``irc`` job, whose first SCF is that of the transition state the path
        starts from. The job types absent from it are those ``write_input_file`` writes no
        keyword for, so ORCA is handed no calculation for a guess to seed: ``composite``, for
        which ORCA offers no composite method; ``orbitals``, for which this adapter
        writes no orbital-printing input; ``directed_scan``, for
        which it writes neither the scan block nor the constraints such a job needs; and
        ``gen_confs``, ``tsg`` and ``onedmin``, which belong to other adapters entirely.

        A job array writes no input file at all and its members share one remote path, where a
        single uploaded guess would stand in for every member; this is the reason its orbitals
        are not downloaded either. A monatomic species is excluded as it is in Gaussian, since
        ARC spawns it neither an optimization nor a frequency job; it is excluded for
        ``spin_symmetry_breaking_operands`` too, which acts for a transition state only and so
        reaches no monatomic species at all.

        Returns: bool
            Whether this job composes an SCF that a starting guess seeds.
        """
        return self.job_type in ORBITALS_GUESS_JOB_TYPES \
            and not self.iterate_by \
            and self.species[0].number_of_atoms > 1

    def reads_orbital_guess(self) -> bool:
        """
        Report whether this job starts its SCF from a previous job's orbitals.

        The single predicate behind both halves of reading a guess: the ``!MORead`` and
        ``%moinp`` keywords ``write_input_file`` emits and the ``guess.gbw`` upload
        ``set_files`` adds. Emitting the keywords without uploading the file aborts the job on
        a missing guess, so the two are answered here rather than tested twice.

        ORCA names its own orbitals after the input file and cannot read and write one file the
        way Gaussian reuses a single checkfile, so the guess is uploaded under a name the job
        will not overwrite. ORCA projects a guess written in another basis set onto this job's
        basis, so no level or basis is tracked here and the question is only whether a checkfile
        this adapter's ESS wrote exists and holds orbitals. An empty one holds none: a failed
        download leaves a zero-byte file behind, and the server-side copy of a ``.gbw`` an ORCA
        job died before writing is silent, so the file can be present and empty at the moment the
        input is composed.

        Returns: bool
            Whether this job reads a previous job's orbitals as its initial guess.
        """
        return self.scf_accepts_a_starting_guess() \
            and self.checkfile is not None \
            and os.path.isfile(self.checkfile) \
            and bool(os.path.getsize(self.checkfile))

    def spin_symmetry_breaking_operands(self) -> tuple[int, int] | None:
        """
        Report the ``BrokenSym`` operands that break this job's spin symmetry, or ``None`` for none.

        WHAT THE DIRECTIVE IS FOR. A species carrying an adopted wavefunction-stability verdict
        runs every job that follows it unrestricted, and an unrestricted SCF started from a
        spin-symmetric guess converges in all but pathological cases back to the restricted
        solution the verdict rejected: a restricted solution is a stationary point of the
        unrestricted equations too, so a gradient-following SCF sits on it. ORCA reaches the lower
        solution only when the symmetry is broken for it, either by the orbitals of a previous
        broken-symmetry job, which is what ``reads_orbital_guess`` supplies, or by ``BrokenSym``,
        which needs no guess at all: it converges a high-spin determinant of Na + Nb unpaired
        electrons, localizes its singly-occupied orbitals and flips the Nb of them on the second
        fragment. This is what a species optimized in one ESS and given a single point in ORCA
        depends on, since ORCA refuses the foreign orbitals of the first. It is not the same
        construction as Gaussian's ``guess=mix``, which perturbs the closed-shell guess by mixing
        the frontier orbitals, so the two can converge to different broken-symmetry solutions.

        WHEN IT IS EMITTED. Only where all of the following hold. The species carries a verdict
        ARC acts on, which ``adopted_reference_is_unrestricted`` defines, and that verdict names a
        SPIN relaxation, which ``derived_instability_breaks_spin_symmetry`` defines: an external
        instability that relaxed a constraint other than spin pairing, Gaussian's RHF -> CRHF
        among them, points at a lower solution no real symmetry-broken determinant reaches. The
        job composes an unrestricted reference, read off the memo ``is_restricted`` writes while
        the input is composed, so the reference-agnostic method types and a multi-species job, for
        which that memo is not a single reference decision, emit nothing. The job type is one of
        ``SYMMETRY_BREAKING_JOB_TYPES``, which is the guess-reading job types without
        ``stability``: the analysis job's subject is the reference ARC composed for it, and
        ``check_stability_job`` reads the first analysis of its log as that subject, so a forced
        broken-symmetry determinant would replace what is under test. The job composes an SCF a
        guess could seed, and no readable orbitals file is held: where one is, ``!MORead`` already
        starts the SCF from the broken-symmetry solution and the two must not both fire, since
        ``BrokenSym`` discards the guess to converge its own high-spin determinant first. The
        level is not a multireference one: ``BrokenSym`` is the single-determinant substitute for
        a multireference treatment, and seeding a CASSCF or MRCI job from localized
        spin-contaminated orbitals changes which reference space it converges to.

        THE OPERANDS. ``BrokenSym Na,Nb`` leaves Ms = (Na - Nb) / 2, so the target multiplicity
        fixes Na = Nb, and the number of pairs to break is what the verdict establishes. An
        adopted verdict is an external instability of a RESTRICTED reference: ARC composes a
        restricted reference only at multiplicity 1 with no declared ``number_of_radicals``, so
        the species is a closed-shell singlet, and a spin instability of its closed-shell
        determinant says that at least ONE electron pair prefers to break. The count of negative
        eigenvectors the verdict also carries is not read: a species whose lower solution breaks
        two pairs is under-corrected by ``1,1``, which fails in the same direction as emitting
        nothing, while over-correcting it forces unpaired electrons the measurement did not ask
        for. One pair is what a single directive describes, so the operands are ``1,1``.

        WHAT IS RELIED ON AND WHAT IS CHECKED. The multiplicity is checked here rather than
        inferred from the verdict, because the verdict records the reference that was tested and
        not the multiplicity it was tested at, and a species whose multiplicity is not 1 admits
        no Na = Nb that reaches its Ms. The electron count is checked against the multiplicity for
        the same reason: ``1,1`` describes one broken pair, which a composition of fewer than two
        electrons does not have and a composition of odd electron count cannot pair off. A species
        failing either check is handed no directive rather than a guessed one.

        Returns: tuple[int, int] | None
            The ``Na, Nb`` operands, or ``None`` where this job is handed no directive.
        """
        if not adopted_reference_is_unrestricted(self.species[0]) \
                or derived_instability_breaks_spin_symmetry(self.species[0]) is not True \
                or job_scf_reference_is_restricted(self) is not False \
                or self.job_type not in SYMMETRY_BREAKING_JOB_TYPES \
                or not self.scf_accepts_a_starting_guess() \
                or self.reads_orbital_guess() \
                or self.multiplicity != 1 \
                or any(token in (self.level.method or '').lower() for token in MULTIREFERENCE_METHOD_TOKENS):
            return None
        xyz = self.xyz or self.species[0].get_xyz(generate=False)
        symbols = xyz.get('symbols', tuple()) if isinstance(xyz, dict) else tuple()
        if not len(symbols):
            return None
        n_electrons = count_electrons(symbols=symbols, charge=self.charge, label=self.species_label)
        if n_electrons < 2 or not is_multiplicity_parity_valid(n_electrons=n_electrons,
                                                               multiplicity=self.multiplicity):
            return None
        return 1, 1

    def write_input_file(self) -> None:
        """
        Write the input file to execute the job on the server.

        Where ``reads_orbital_guess`` holds, the input carries ``!MORead`` and a ``%moinp``
        naming the uploaded ``guess.gbw``, so the SCF starts from the orbitals a previous job
        converged and a species' jobs describe one wavefunction rather than whichever solution
        each fresh SCF happens to reach.

        Where ``spin_symmetry_breaking_operands`` returns operands instead, the ``%scf`` block
        carries a ``BrokenSym``, which breaks the spin symmetry of a species running on an
        adopted unrestricted reference with no orbitals of that reference to start from. The two
        are alternatives of one another and exactly one of them is written.

        A ``'scan'`` job writes a ``%geom Scan`` block holding one ``D`` line per torsion. The
        third argument of an ORCA ``Scan`` line is the number of points the scan visits, not the
        increment between them, so each line reads
        ``D <atoms> = <dihedral>, <dihedral + 360>, <360 / scan_res + 1>``: a full rotation
        starting at that torsion's current dihedral, sampled every ``scan_res`` degrees, whose
        final point returns to the starting dihedral. The dihedral is written in the [-180, 180)
        range, so the end value, which is not folded, stays below 540 degrees: ORCA does not hold
        a scanned dihedral at targets above that. Several ``D`` lines in one block are an
        ORCA nested surface scan, so N torsions describe one N-dimensional surface of
        ``(360 / scan_res + 1) ** N`` constrained optimizations rather than N separate rotations.
        Both the ``Scan`` block and the enclosing ``%geom`` block are closed, whatever the number
        of torsions.

        An ``irc`` job follows one side of the path from the transition state: ``forward`` is ORCA's
        ``forward`` and ``reverse`` is ORCA's ``backward``, labels which refer to the sign of the
        transition mode and not to the reactants or the products. The job computes the Hessian at its
        own level with ``Freq``, or with ``NumFreq`` for double hybrids, MP2 methods, VV10 (``-v``)
        functionals and on ``use_num_freq``, and reads it from ``input.hess``. The path is limited to
        ``ORCA_IRC_MAX_ITERATIONS`` iterations. Settings of a ``%irc`` block given in the level's
        arguments replace those of ARC, and may not include ``ORCA_IRC_RESERVED_SETTINGS``.

        The ``use_num_freq`` keyword argument of the ``freq`` and ``irc`` jobs is ``true``, ``yes`` or ``1``,
        or ``false``, ``no`` or ``0``, taken from the settings if the job's arguments do not give it; any
        other value raises an ``InputError``. It is not written to the input as a keyword.

        The ``constraints`` of a ``'scan'`` job are written as a ``Constraints`` block inside the same
        ``%geom`` block, ahead of the ``Scan`` block. Their 1-indexed atoms are written 0-indexed and
        their values are not written, so ORCA holds each coordinate at its value in the job's geometry.
        The scan of a TS is an ``OptTs`` job if it has no constraints, and an ``Opt`` job if it has.

        A ``stability`` job is a single point that adds ``STABPerform`` and
        ``STABRestartUHFifUnstable true`` to the ``%scf`` block. ORCA follows an instability it
        finds and analyses the relaxed solution again, so such a log holds two analyses; the
        verdict of the wavefunction under test is the first of them.
        ``docs/source/advanced.rst`` records why the follow is not optional.
        """
        if self.job_type == 'irc':
            if self.irc_direction not in ORCA_IRC_DIRECTIONS:
                raise InputError(f'An Orca IRC job needs an irc_direction of {" or ".join(ORCA_IRC_DIRECTIONS)}, '
                                 f'got {self.irc_direction} for {self.species_label}.')
            if not orca_can_follow_irc(self.level, restricted=is_restricted(self)):
                raise InputError(f'Orca cannot follow an IRC path at the level of theory {self.level} for '
                                 f'{self.species_label}. Use HF, DFT, MP2 or restricted DLPNO-MP2 in irc_level.')
            reserved = get_reserved_irc_settings(self.args)
            if reserved:
                raise InputError(f'ARC sets {" and ".join(reserved)} of the %irc block itself, remove '
                                 f'{"them" if len(reserved) > 1 else "it"} from the args of irc_level.')
        if 'f12' in self.level.method and not self.level.cabs:
            raise ValueError(
                f"Level '{self.level}' uses an F12 method without a CABS basis. "
                f"Set `cabs:` in the level spec (e.g. cc-pVTZ-F12-CABS). "
                f"Without it ORCA runs with DimCABS = 0 and returns non-F12 energies."
            )
        input_dict = dict()
        for key in ['block',
                    'orbital_guess',
                    'scan',
                    'scf_keys',
                    'job_type_1',
                    'job_type_2',
                    'keywords',
                    ]:
            input_dict[key] = ''
        input_dict['auxiliary_basis'] = _format_orca_basis(self.level.auxiliary_basis or '')
        input_dict['basis'] = _format_orca_basis(self.level.basis or '')
        input_dict['cabs'] = f' {_format_orca_basis(self.level.cabs)}' if self.level.cabs else ''
        input_dict['charge'] = self.charge
        input_dict['cpus'] = self.cpu_cores
        input_dict['label'] = self.species_label
        input_dict['memory'] = self.input_file_memory
        input_dict['method'] = _format_orca_method(self.level.method) if 'mrci' not in self.level.method else ''
        input_dict['multiplicity'] = self.multiplicity
        input_dict['xyz'] = xyz_to_str(self.xyz)

        self.args['keyword'].setdefault(
            'scf_convergence',
            orca_default_options_dict['global']['keyword'].get('scf_convergence', '').lower())
        if not self.args['keyword']['scf_convergence']:
            raise ValueError('Orca SCF convergence is not specified. Please specify this variable either in '
                             'settings.py as default or in the input file as additional options.')

        # Orca requires different blocks for wavefunction methods and DFT methods
        if self.level.method_type == 'dft':
            input_dict['method_class'] = 'KS'
            # Use a consistent DFT grid for fine_opt jobs and for any job with a frequency calculation
            # (`freq` and `optfreq`), so `optfreq` is treated like `freq` here and defaults to `defgrid3`.
            # Users can override by setting `dft_grid` in args.keyword (e.g. dft_grid: DEFGRID1).
            self.args['keyword'].setdefault('dft_grid', 'defgrid3' if self.fine or self.job_type in ['freq', 'irc', 'optfreq', 'stability'] else 'defgrid2')
        elif self.level.method_type == 'wavefunction':
            input_dict['method_class'] = 'HF'
            if 'dlpno' in self.level.method:
                if 'dlpno_threshold' not in self.args['keyword'] \
                        and not _keywords_carry_pno_threshold(self.args['keyword']):
                    self.args['keyword']['dlpno_threshold'] = \
                        orca_default_options_dict['global']['keyword'].get('dlpno_threshold', '').lower()
                if not self.args['keyword'].get('dlpno_threshold', True):
                    raise ValueError('Orca DLPNO threshold is not specified. Please specify this variable either in '
                                     'settings.py as default or in the input file as additional options.')
        else:
            logger.debug(f'Running {self.level.method_type} {self.level.method} method in Orca.')

        input_dict['restricted'] = 'r' if is_restricted(self) else 'u'

        # Job type specific options
        if self.job_type in ['opt', 'conf_opt', 'optfreq']:
            opt_convergence_key = 'fine_opt_convergence' if self.fine else 'opt_convergence'
            opt_convergence = self.args['keyword'].get(opt_convergence_key, '').lower() or \
                orca_default_options_dict['opt']['keyword'].get(opt_convergence_key, '').lower()
            if not opt_convergence:
                raise ValueError('Orca optimization convergence (NormalOpt or TightOpt) is not specified. '
                                 'Please specify this variable either in the settings.py as default options '
                                 'or in the input file as additional options.')
            self.add_to_args(val=opt_convergence, key1='keyword')
            if not self.is_ts:
                input_dict['job_type_1'] = 'Opt'
            else:
                input_dict['job_type_1'] = 'OptTS'
                self.add_to_args(val="""
%geom
Calc_Hess true # calculation of the exact Hessian before the first opt step
end
""",
                                 key1='block')
            if 'dlpno' in self.level.method:
                input_dict['job_type_1'] += '\n!NUMGRAD'  # Numerical gradient for DLPNO opt

        elif self.job_type in ['freq', 'optfreq']:
            if self.job_type == 'freq':
                input_dict['job_type_1'] = 'Freq'
            elif self.job_type == 'optfreq':
                input_dict['job_type_2'] = '!Freq'
            if _read_use_num_freq(self.args):
                self.add_to_args(val='NumFreq', key1='keyword')
                logger.info('Using numerical frequencies calculation in Orca. Note: This job might therefore be '
                            'time-consuming.')

        elif self.job_type == 'irc':
            method = self.level.method.lower()
            numerical = _read_use_num_freq(self.args) or _is_double_hybrid(method) or _is_mp2(method) or method.endswith('-v')
            input_dict['job_type_1'] = f'{"NumFreq" if numerical else "Freq"} IRC'

        elif self.job_type in ['sp', 'conf_sp']:
            input_dict['job_type_1'] = 'sp'
            if 'mrci' in self.level.method:
                active = self.species[0].active
                if active is None or active.get('e_o') is None:
                    missing = 'is None' if active is None else "has no 'e_o' (active electrons and orbitals)"
                    raise InputError(f'Cannot write the %casscf block of an Orca {self.level.method} input for species '
                                     f'{self.species[0].label}: an active space is required, '
                                     f'but species.active {missing}.')
                if '_' in self.level.method:
                    methods = self.level.method.split('_')
                    block = ''
                    for method in methods:
                        if method == 'mp2':
                            block += '\n\n%mp2\n    RI true\nend'
                        elif method == 'casscf':
                            nel, norb = active['e_o']
                            block += (f'\n\n%casscf\n    nel {nel}'
                                      f'\n    norb {norb}\n    nroots 1\n    maxiter 999\nend')
                        elif method == 'mrci':
                            block += f'\n\n%mrci\n    citype MRCI\n    davidsonopt true\n    maxiter 999\nend\n'
                    input_dict['block'] += block

        elif self.job_type == 'stability':
            input_dict['job_type_1'] = 'sp'
            input_dict['scf_keys'] = '\nSTABPerform true\nSTABRestartUHFifUnstable true'

        elif self.job_type == 'scan':
            scans, torsion_strings = list(), list()
            if self.rotor_index is not None:
                if self.species[0].rotors_dict \
                        and self.species[0].rotors_dict[self.rotor_index]['directed_scan_type'] == 'ess':
                    scans = self.species[0].rotors_dict[self.rotor_index]['scan']
                    scans = [scans] if not isinstance(scans[0], list) else scans
            elif len(self.torsions):
                scans = torsions_to_scans(self.torsions)
            if self.torsions is None or not len(self.torsions):
                self.torsions = torsions_to_scans(scans, direction=-1)
            for torsion_indices in self.torsions:
                torsion_strings.append(' '.join([str(atom_index) for atom_index in torsion_indices]))
            input_dict['job_type_1'] = f"Opt{'Ts' if self.is_ts and not self.constraints else ''}"
            scan_steps = int(360 / self.scan_res)
            input_dict['scan'] = '\n%geom Scan'
            if self.constraints:
                input_dict['scan'] = '\n%geom\nConstraints'
                for atoms, _ in self.constraints:
                    input_dict['scan'] += f"\n{{ {constraint_type_dict[len(atoms)]} " \
                                          f"{' '.join(str(atom - 1) for atom in atoms)} C }}"
                input_dict['scan'] += '\nend\nScan'
            for i, torsion in enumerate(torsion_strings):
                dihedral = calculate_dihedral_angle(coords=self.species[0].get_xyz(), torsion=self.torsions[i])
                start = get_angle_in_180_range(round(dihedral, 1), round_to=1)
                input_dict['scan'] += f'\nD {torsion} = {start:.1f}, ' \
                                      f'{start + scan_steps * self.scan_res:.1f}, {scan_steps + 1}'
            input_dict['scan'] += '\nend\nend'

        if self.level.solvation_method:
            if self.level.solvation_method.lower() == 'smd':
                self.add_to_args(val=f"""
%cpcm SMD true
      SMDsolvent "{self.level.solvent}"
end
""",
                                key1='block')
            elif self.level.solvation_method.lower() in ['pcm', 'cpcm']:
                self.add_to_args(val=f"""
!CPCM({self.level.solvent})
""",
                                key1='block')

        if self.reads_orbital_guess():
            orbital_guess = f'!MORead\n%moinp "{self.guess_file_name}"'
            input_dict['orbital_guess'] = f'\n{orbital_guess}' if input_dict['job_type_2'] else orbital_guess
        else:
            operands = self.spin_symmetry_breaking_operands()
            if operands is not None:
                input_dict['scf_keys'] += f'\nBrokenSym {operands[0]},{operands[1]}'

        keywords = {key: value for key, value in self.args.get('keyword', dict()).items() if key != 'use_num_freq'}
        input_dict = update_input_dict_with_args(args={**self.args, 'keyword': keywords}, input_dict=input_dict)
        if self.job_type == 'irc':
            input_dict['block'] = _merge_irc_block(block=input_dict['block'],
                                                   settings_lines={'MaxIter': ORCA_IRC_MAX_ITERATIONS,
                                                                   'Direction': ORCA_IRC_DIRECTIONS[self.irc_direction],
                                                                   'InitHess': 'read',
                                                                   'Hess_Filename': '"input.hess"'})

        input_file = Template(input_template).render(**input_dict)
        capture_input_options(self, input_file)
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

        An ``irc`` job downloads the trajectory of its direction, ``input_IRC_F_trj.xyz`` or
        ``input_IRC_B_trj.xyz``.

        THE ORBITALS FILE. Where ``reads_orbital_guess`` holds, the checkfile the job holds is
        uploaded as ``guess.gbw``, a name ORCA will not overwrite with the ``input.gbw`` the
        job itself writes; that same predicate decides the ``!MORead`` and ``%moinp`` keywords
        of the input file, so the file is uploaded for exactly the jobs that read it.
        ``input.gbw`` is downloaded only for the job types something later reads it from: the
        ``opt``, ``optfreq`` and ``composite`` jobs ``Scheduler.end_job`` adopts a checkfile
        from, and the ``stability`` job, whose own orbitals are the relaxed solution. Every
        other job type would download tens of MB that nothing consumes; a job reading a guess
        is not thereby a job whose own orbitals anything reads. A job array takes the
        ``data.hdf5`` branch and downloads no orbitals at all, since its members share one
        remote path and would overwrite one another's.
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
        # 1.3. orbitals file, uploaded under a name the job will not overwrite with its own
        if self.reads_orbital_guess():
            self.files_to_upload.append(self.get_file_property_dictionary(file_name=self.guess_file_name,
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
            # 2.3. orbitals file, the guess of any job that follows
            if self.job_type in ORBITALS_DOWNLOAD_JOB_TYPES:
                self.files_to_download.append(self.get_file_property_dictionary(file_name=self.check_file_name))
            # 2.4. Hessian file generated by frequency calculations
            # The Hessian file is useful when the user would like to project out the rotors
            if self.job_type in ['freq', 'optfreq']:
                self.files_to_download.append(self.get_file_property_dictionary(file_name='input.hess'))
            if self.job_type == 'irc':
                letter = ORCA_IRC_TRAJECTORY_LETTERS[self.irc_direction]
                self.files_to_download.append(self.get_file_property_dictionary(file_name=f'input_IRC_{letter}_trj.xyz'))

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
        # Orca's memory is per cpu core and in MB
        self.input_file_memory = math.ceil(self.job_memory_gb * 1024 / self.cpu_cores)

    def execute_incore(self):
        """
        Execute a job incore.
        """
        which(self.command,
              return_bool=True,
              raise_error=True,
              raise_msg=f'Please install {self.job_adapter}, see {self.url} for more information.',
              )
        self._log_job_execution()
        execute_command(incore_commands[self.job_adapter])

    def execute_queue(self):
        """
        Execute a job to the server's queue.
        """
        self.legacy_queue_execution()


register_job_adapter('orca', OrcaAdapter)
