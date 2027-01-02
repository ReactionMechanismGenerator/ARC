"""
ESS-level determination of the status of a job and troubleshooting of an ESS job, delegating to one module per ESS
"""

import os

from arc.common import get_logger, read_yaml_file
from arc.job.trsh.base import TrshContext, TrshResult, UnsupportedESSTroubleshooter, get_ess_troubleshooter
from arc.level import Level
from arc.parser.parser import determine_ess

logger = get_logger()


def determine_ess_status(output_path: str,
                         species_label: str,
                         job_type: str,
                         job_log: str | None = None,
                         software: str | None = None,
                         ) -> tuple[str, list[str], str, str]:
    """
    Determine the reason that caused an ESS job to crash, assign error keywords for troubleshooting.

    An output file that does not exist, such as the output of a remote job that never wrote one, is errored with the
    ``NoOutput`` keyword, as is one too short to read.

    Args:
        output_path (str): The path to the ESS output file.
        species_label (str): The species label.
        job_type (str): The job type (e.g., 'opt, 'freq', 'ts', 'sp').
        job_log (str, optional): The path to the server job log file (not the ESS output file) or its content.
        software (str, optional): The ESS software.

    Returns: tuple[str, list[str], str, str]
        - The status. Either 'done' or 'errored'.
        - The standardized error keywords.
        - A description of the error.
        - The parsed line from the ESS output file indicating the error.
    """
    keywords, error, line = determine_job_log_memory_issues(job_log=job_log)
    if error:
        return 'errored', keywords, error, line

    if not os.path.isfile(output_path):
        return 'errored', ['NoOutput'], 'Log file is missing', ''

    if software is None:
        software = determine_ess(log_file_path=output_path)

    if output_path.endswith('.yml'):
        return determine_ess_status_from_yaml(output_path=output_path)

    with open(output_path, 'r') as f:
        lines = f.readlines()
        if len(lines) < 5:
            return 'errored', ['NoOutput'], 'Log file could not be read', ''
        forward_lines = tuple(lines)
        reverse_lines = tuple(lines[::-1])

    troubleshooter_class = get_ess_troubleshooter(software) or UnsupportedESSTroubleshooter
    return troubleshooter_class.determine_status(lines=lines,
                                                 forward_lines=forward_lines,
                                                 reverse_lines=reverse_lines,
                                                 species_label=species_label,
                                                 job_type=job_type)


def determine_ess_status_from_yaml(output_path: str) -> tuple[str, list[str], str, str]:
    """
    Determine the status of a job run by an in-core ESS adapter that reports results via YAML.

    In-core adapters (e.g., 'ase', 'pyscf', 'torchani') hand off results in ARC's internal schema
    rather than writing a text log, so the textual error signatures used for the queue-based ESS
    software do not apply.

    Two conventions are supported. An adapter that reports an explicit ``success`` key (e.g., 'pyscf')
    is taken at its word. The older adapters ('ase', 'torchani', 'openbabel') omit ``success`` and
    write an ``error`` key only when something goes wrong, so for those the absence of an error means
    the job is done -- treating a missing ``success`` as failure would mark every one of their
    successful jobs as errored.

    Args:
        output_path (str): The path to the adapter's output.yml file.

    Returns: tuple[str, list[str], str, str]
        - The status, either 'done' or 'errored'.
        - The standardized error keywords.
        - A description of the error.
        - The parsed line indicating the error (always empty for a YAML output).
    """
    content = read_yaml_file(path=output_path)
    if not isinstance(content, dict):
        return 'errored', ['NoOutput'], f'Could not read {output_path}', ''
    error = content.get('error')
    if 'success' in content:
        if content['success']:
            return 'done', list(), '', ''
        return 'errored', ['Unknown'], error or 'The in-core ESS job did not report success.', ''
    if error:
        return 'errored', ['Unknown'], error, ''
    return 'done', list(), '', ''


def determine_job_log_memory_issues(job_log: str | None = None) -> tuple[list[str], str, str]:
    """
    Determine the reason that caused an ESS job to crash, assign error keywords for troubleshooting.

    Args:
        job_log (str, optional): The path to the server job log file (not the ESS output file) or its content.

    Returns: tuple[list[str], str, str]
        - The standardized error keywords.
        - A description of the error.
        - The parsed line from the ESS output file indicating the error.
    """
    keywords, error, line = list(), '', ''
    if job_log is not None:
        if os.path.isfile(job_log):
            with open(job_log, 'r') as f:
                lines = f.readlines()
        else:
            lines = job_log.splitlines()
        mem_usage = ''
        for line in lines:
            if 'MemoryUsage of job' in line:
                # E.g.: "      3162  -  MemoryUsage of job (MB)"
                mem_usage = f', used only {0.001 * int(line.split()[0])} GB'
            if 'memory exceeded' in line.lower():
                keywords = ['Memory']
                error = 'Insufficient job memory.'
                break
            if 'using less than' in line and 'percent of requested' in line:
                # e.g., "using less than 20 percent of requested"
                keywords = ['Memory']
                error = f'Memory requested is too high{mem_usage}.'
                break
    line = line if error else ''
    return keywords, error, line


def troubleshoot_ess_job(context: TrshContext) -> TrshResult:
    """
    Troubleshoot issues related to the electronic structure software, such as convergence.

    The troubleshooter is the one registered for the software of the context, an exact name match taking priority
    over a match by substring (e.g., ``orca_neb`` is troubleshooted as Orca). A software with no troubleshooter
    cannot be troubleshooted.

    Args:
        context (TrshContext): The failed job. Its ``ess_trsh_methods`` is appended to in place.

    Returns: TrshResult
        The outcome of the troubleshooting pass, whose fields follow the order of the tuple ``trsh_ess_job`` returns.
    """
    troubleshooter_class = get_ess_troubleshooter(context.software, match_substring=True) \
        or UnsupportedESSTroubleshooter
    return troubleshooter_class(context).troubleshoot()


def trsh_ess_job(label: str,
                 level_of_theory: Level | dict | str,
                 server: str,
                 job_status: dict,
                 job_type: str,
                 software: str,
                 fine: bool,
                 memory_gb: float,
                 num_heavy_atoms: int,
                 cpu_cores: int,
                 ess_trsh_methods: list,
                 is_h: bool = False,
                 is_monoatomic: bool = False,
                 is_ts: bool = False,
                 job_args: dict | None = None,
                 has_constraints: bool = False,
                 has_restart_geometry: bool = False,
                 ) -> tuple:
    """
    Troubleshoot issues related to the electronic structure software, such as convergence.

    Args:
        label (str): The species label.
        level_of_theory (Level | dict | str): The original level of theory dictionary of the problematic job.
        server (str): The server used for this job.
        job_status (dict): The ESS job status dictionary with standardized error keywords
                           as generated using the `determine_ess_status` function.
        job_type (str): The original job type.
        software (str): The ESS software.
        fine (bool): Whether the job used an ultrafine grid, `True` if it did.
        memory_gb (float): The memory in GB used for the job.
        num_heavy_atoms (int): Number of heavy atoms in a molecule.
        cpu_cores (int): The total number of cpu cores requested for a job.
        ess_trsh_methods (list): The troubleshooting methods tried for this job.
        is_h (bool): Whether the species has a single electron, e.g., H, D, T.
        is_monoatomic (bool): Whether the species is monoatomic (single atom).
        is_ts (bool): Whether the species is a transition state. A fine transition-state optimization has the
                      cartesian rung in its opt-cycle remedy ladder.
        job_args (dict, optional): The ``args`` of the failed job, which holds the keywords and blocks of the user.
        has_constraints (bool, optional): Whether the failed job had constraints.
        has_restart_geometry (bool, optional): Whether the caller has a geometry of the failed job that the next job
                                               can start from.

    Todo:
        - Change server to one that has the same ESS if running out of disk space.

    Returns: tuple
        - output_errors (list): Errors to report.
        - ess_trsh_methods (list): The updated troubleshooting methods tried for this job.
        - remove_checkfile (bool): Whether to remove the checkfile from the job, `True` to remove.
        - level_of_theory (Level): The new level of theory dictionary to use.
        - software (str, optional): The new ESS software to use.
        - job_type (str): The new job type to use.
        - fine (bool): whether the new job should use a fine grid, `True` if it should.
        - trsh_keyword (str | dict): The troubleshooting remedies to use: a dictionary under ``REMEDIES_KEY``,
                                     or an empty string if the pass has no remedies that change the input.
        - memory (float): The new memory in GB to use for the job.
        - shift (str): Always an empty string. The Molpro level shift is part of its remedies.
        - cpus (int): The total number of cpu cores requested for a job.
        - couldnt_trsh (bool): Whether a troubleshooting solution was found. `True` if it was not found.
    """
    context = TrshContext(label=label,
                          level_of_theory=Level(repr=level_of_theory),
                          server=server,
                          job_status=job_status,
                          job_type=job_type,
                          software=software,
                          fine=fine,
                          memory_gb=memory_gb,
                          num_heavy_atoms=num_heavy_atoms,
                          cpu_cores=cpu_cores,
                          ess_trsh_methods=ess_trsh_methods,
                          is_h=is_h,
                          is_monoatomic=is_monoatomic,
                          is_ts=is_ts,
                          job_args=job_args,
                          has_constraints=has_constraints,
                          has_restart_geometry=has_restart_geometry)
    return tuple(troubleshoot_ess_job(context))


def trsh_conformer_isomorphism(software: str,
                               ess_trsh_methods: list = None,
                               ) -> str | None:
    """
    Troubleshoot conformer optimization for a species that failed isomorphic test in
    `determine_most_stable_conformer` by specifying a "good" level of theory.

    Args:
        software (str): The ESS used.
        ess_trsh_methods (list, optional): The troubleshooting methods tried for this job.

    Returns: str | None
        The level of theory to troubleshoot at.
    """
    ess_trsh_methods = ess_trsh_methods if ess_trsh_methods is not None else list()
    troubleshooter_class = get_ess_troubleshooter(software)
    if troubleshooter_class is None or troubleshooter_class.conformer_trsh_levels is None:
        logger.warning(f'The troubleshoot_conformer_isomorphism() method is not implemented for {software}.')
        return None
    return troubleshooter_class.next_conformer_trsh_level(ess_trsh_methods)
