"""
ESS-level determination of the status of a job and troubleshooting of an ESS job, delegating to one module per ESS
"""

import os

from arc.common import get_logger, read_yaml_file
from arc.imports import settings
from arc.job.trsh.gaussian import (determine_gaussian_status,
                                   get_gaussian_non_retryable_keyword,
                                   trsh_gaussian_job
                                   )
from arc.job.trsh.molpro import determine_molpro_status, trsh_molpro_job
from arc.job.trsh.orca import determine_orca_status, trsh_orca_job
from arc.job.trsh.qchem import determine_qchem_status, trsh_qchem_job
from arc.job.trsh.terachem import determine_terachem_status
from arc.level import Level
from arc.parser.parser import determine_ess

logger = get_logger()

servers = settings['servers']


def determine_ess_status(output_path: str,
                         species_label: str,
                         job_type: str,
                         job_log: str | None = None,
                         software: str | None = None,
                         ) -> tuple[str, list[str], str, str]:
    """
    Determine the reason that caused an ESS job to crash, assign error keywords for troubleshooting.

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

        if software == 'gaussian':
            return determine_gaussian_status(forward_lines=forward_lines, reverse_lines=reverse_lines)

        elif software == 'qchem':
            return determine_qchem_status(reverse_lines=reverse_lines, species_label=species_label, job_type=job_type)

        elif software == 'orca':
            return determine_orca_status(
                forward_lines=forward_lines,
                reverse_lines=reverse_lines,
                species_label=species_label)

        elif software == 'molpro':
            return determine_molpro_status(reverse_lines=reverse_lines)

        elif software == 'terachem':
            return determine_terachem_status(lines=lines)

    return '', list(), '', ''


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
        is_h (bool): Whether the species is a hydrogen atom (or its isotope). e.g., H, D, T.
        is_monoatomic (bool): Whether the species is monoatomic (single atom).
        is_ts (bool): Whether the species is a transition state. A fine transition-state optimization has the
                      cartesian rung in its opt-cycle remedy ladder.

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
        - trsh_keyword (str): The troubleshooting keyword to use.
        - memory (float): The new memory in GB to use for the job.
        - shift (str): The shift to use (only in Molpro).
        - cpus (int): The total number of cpu cores requested for a job.
        - couldnt_trsh (bool): Whether a troubleshooting solution was found. `True` if it was not found.
    """
    level_of_theory = Level(repr=level_of_theory)
    output_errors = list()
    remove_checkfile, couldnt_trsh = False, False
    trsh_keyword, shift = '', ''
    memory = memory_gb

    if server is not None and 'memory' not in servers[server]:
        servers[server]['memory'] = 64
        logger.warning(f'A "memory" key (relating to the *maximum* physical node memory) was not defined '
                       f'for server {server}. Setting it to 64 GB (as a guess). This will affect job troubleshooting '
                       f'methods which attempt to increase the job memory. This value should be specified in the '
                       f'servers dictionary in settings.py')

    if 'DiskSpace' in job_status['keywords']:
        output_errors.append(f'Error: Could not troubleshoot {job_type} for {label}! '
                             f'The job ran out of disc space on {server}; ')
        logger.error(f'Could not troubleshoot {job_type} for {label}! The job ran out of disc space on {server}')
        couldnt_trsh = True
    elif 'BasisSet' in job_status['keywords']\
            and ('Unrecognized basis set' in job_status['error']
                 or 'is not appropriate for the this chemistry' in job_status['error']):
        output_errors.append(f'Error: Could not recognize basis set {job_status["error"].split()[-1]} in {software}; ')
        couldnt_trsh = True
        logger.error(f'Could not troubleshoot {job_type} job in {software} for {label}: the basis set is not '
                     f'recognized or is not appropriate for this chemistry.')

    elif software == 'gaussian' \
            and get_gaussian_non_retryable_keyword(job_status['keywords'], job_type, level_of_theory.method) is not None:
        non_retryable = get_gaussian_non_retryable_keyword(job_status['keywords'], job_type, level_of_theory.method)
        output_errors.append(f'Error: Could not troubleshoot {job_type} for {label}! Gaussian reported a '
                             f'non-retryable "{non_retryable}" error that resubmission cannot fix for a '
                             f'{job_type} job ({job_status.get("error", "").strip() or "no further detail"}); ')
        logger.error(f'Could not troubleshoot {job_type} job in {software} for {label}: non-retryable '
                     f'"{non_retryable}" error for a {job_type} job. {job_status.get("error", "").strip()}')
        couldnt_trsh = True

    elif software == 'gaussian':
        ess_trsh_methods, remove_checkfile, trsh_keyword, memory, couldnt_trsh = trsh_gaussian_job(
            label=label,
            level_of_theory=level_of_theory,
            server=server,
            job_status=job_status,
            job_type=job_type,
            software=software,
            fine=fine,
            memory_gb=memory_gb,
            memory=memory,
            ess_trsh_methods=ess_trsh_methods,
            is_ts=is_ts,
            output_errors=output_errors)

    elif software == 'qchem':
        trsh_keyword, couldnt_trsh = trsh_qchem_job(
            label=label,
            job_status=job_status,
            job_type=job_type,
            software=software,
            ess_trsh_methods=ess_trsh_methods,
            trsh_keyword=trsh_keyword,
            couldnt_trsh=couldnt_trsh)

    elif 'orca' in software:
        memory, cpu_cores, couldnt_trsh = trsh_orca_job(
            label=label,
            level_of_theory=level_of_theory,
            server=server,
            job_status=job_status,
            job_type=job_type,
            software=software,
            memory_gb=memory_gb,
            memory=memory,
            num_heavy_atoms=num_heavy_atoms,
            cpu_cores=cpu_cores,
            ess_trsh_methods=ess_trsh_methods,
            is_h=is_h,
            couldnt_trsh=couldnt_trsh)

    elif 'molpro' in software:
        trsh_keyword, memory, shift, couldnt_trsh = trsh_molpro_job(
            label=label,
            server=server,
            job_status=job_status,
            job_type=job_type,
            software=software,
            memory_gb=memory_gb,
            memory=memory,
            ess_trsh_methods=ess_trsh_methods,
            trsh_keyword=trsh_keyword,
            shift=shift,
            couldnt_trsh=couldnt_trsh)

    elif 'terachem' in software:
        """
        scf diis+a
        maxit 50

        solve in freq:
        Maximum gradient component at reference geometry: 2.19e-02
        Maximum component of gradient is too large
        Optimize the geometry and try again
        """
        couldnt_trsh = True

    else:
        logger.error(f'Troubleshooting methods are not implemented for {software}')
        couldnt_trsh = True

    if couldnt_trsh:
        # Count and remove 'trsh_attempt' entries for cleaner reporting
        trsh_attempt_count = ess_trsh_methods.count('trsh_attempt')
        filtered_methods = [method for method in ess_trsh_methods if method != 'trsh_attempt']

        # Build the message with the count and filtered methods
        if trsh_attempt_count > 0:
            # We attempted troubleshooting some number of times.
            if filtered_methods:
                message = f'Tried troubleshooting {trsh_attempt_count} time(s), with the following methods: {filtered_methods}'
            else:
                # Edge case: scheduler/appender added 'trsh_attempt' but no concrete methods were applied
                message = f'Tried troubleshooting {trsh_attempt_count} time(s); No applicable troubleshooting methods found'
        else:
            # No explicit 'trsh_attempt' marker present. Could be called directly (e.g. unit tests)
            if filtered_methods:
                message = f'Tried troubleshooting with the following methods: {filtered_methods}'
            else:
                # No methods at all
                message = 'No applicable troubleshooting methods found'

        logger.error(f'Could not troubleshoot {job_type} for {label}! '
                     f'{message}')
        output_errors.append(f'Error: Could not troubleshoot {job_type} for {label}! '
                             f'{message}; ')
    return (output_errors,
            ess_trsh_methods,
            remove_checkfile,
            level_of_theory,
            software,
            job_type,
            fine,
            trsh_keyword,
            memory,
            shift,
            cpu_cores,
            couldnt_trsh,
            )


def trsh_conformer_isomorphism(software: str,
                               ess_trsh_methods: list = None,
                               ) -> str | None:
    """
    Troubleshoot conformer optimization for a species that failed isomorphic test in
    `determine_most_stable_conformer` by specifying a "good" level of theory.

    Args:
        software (str): The ESS used.
        ess_trsh_methods (list, optional): The troubleshooting methods tried for this job.

    Raises:
        TrshError: If the requested ``ess_trsh_methods`` is not supported.

    Returns: str | None
        The level of theory to troubleshoot at.
    """
    ess_trsh_methods = ess_trsh_methods if ess_trsh_methods is not None else list()
    if software == 'gaussian':
        conformer_trsh_methods = ['wb97xd/def2TZVP', 'apfd/def2TZVP']
    elif software == 'qchem':
        conformer_trsh_methods = ['wb97x-d3/def2-TZVP']
    elif software == 'orca':
        conformer_trsh_methods = ['wB97X-D3/def2-TZVP']
    elif software == 'terachem':
        conformer_trsh_methods = ['wb97xd3/def2-TZVP']
    else:
        logger.warning(f'The troubleshoot_conformer_isomorphism() method is not implemented for {software}.')
        return None

    level_of_theory = None
    for method in conformer_trsh_methods:
        if 'conformer ' + method in ess_trsh_methods:
            continue
        ess_trsh_methods.append('conformer ' + method)
        level_of_theory = method
        break
    return level_of_theory
