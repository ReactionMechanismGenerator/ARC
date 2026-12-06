"""
Status determination and troubleshooting of Molpro jobs
"""

import re

import numpy as np

from arc.common import get_logger
from arc.imports import settings

logger = get_logger()

servers = settings['servers']


def determine_molpro_status(reverse_lines: tuple[str, ...],
                            ) -> tuple[str, list[str], str, str]:
    """
    Determine the status of a Molpro job from the lines of its output file.

    Args:
        reverse_lines (tuple[str, ...]): The lines of the ESS output file, in reverse order.

    Returns: tuple[str, list[str], str, str]
        - The status. Either 'done' or 'errored'.
        - The standardized error keywords.
        - A description of the error.
        - The parsed line from the ESS output file indicating the error.
    """
    keywords, error, line = list(), '', ''
    for line in reverse_lines:
        if 'molpro calculation terminated' in line.lower() \
                or 'variable memory released' in line.lower():
            return 'done', list(), '', ''
        elif 'No convergence' in line and '?No convergence in rhfpr' not in line:
            keywords = ['Unconverged']
            error = 'Unconverged'
            break
        elif 'error exit can be avoided using the IGNORE_ERROR option on the ORBITAL directive' in line:
            keywords = ['IGNORE_ERROR in the ORBITAL directive']
            error = 'Unconverged'
            break
        elif 'A further' in line and 'Mwords of memory are needed' in line and 'Increase memory to' in line:
            # e.g.: `A further 246.03 Mwords of memory are needed for the triples to run.
            # Increase memory to 996.31 Mwords.` (w/o the line break)
            keywords = ['Memory']
            for line0 in reverse_lines:
                if ' For full I/O' in line0 and 'increase memory by' in line0 and 'Mwords to' in line0:
                    memory_increase = re.findall(r"[\d.]+", line0)[0]
                    error = f"Additional memory required: {memory_increase} MW"
                    break
            error = f'Additional memory required: {line.split()[2]} MW' if 'error' not in locals() else error
            break
        elif 'insufficient memory available - require' in line:
            # e.g.: `insufficient memory available - require              228765625  have
            #        62928590
            #        the request was for real words`
            keywords = ['Memory']
            error = f'Additional memory required: {float(line.split()[-2]) / 1e6} MW'
            break
        elif 'Insufficient memory to allocate' in line or 'The problem occurs in memory' in line:
            # e.g.: `Insufficient memory to allocate a new array of length 321843600 8-byte words
            #        The problem occurs in memory`
            keywords = ['Memory']
            error = 'Additional memory required'
            break
        elif 'Basis library exhausted' in line:
            # e.g.:
            # ` SETTING BASIS          =    6-311G**
            #
            #
            #  Using spherical harmonics
            #
            #  LIBRARY EXHAUSTED
            #   Searching for I  S 6-311G
            #   Library contains the following bases:
            #  ? Error
            #  ? Basis library exhausted
            #  ? The problem occurs in Binput`
            keywords = ['BasisSet']
            basis_set = None
            for line0 in reverse_lines:
                if 'SETTING BASIS' in line0:
                    basis_set = line0.split()[-1]
            error = f'Unrecognized basis set {basis_set}'
            break
        elif 'the problem occurs' in line:
            keywords = ['Unknown']
            error = 'Unknown'
            break
    error = error if error else 'Molpro job terminated for an unknown reason.'
    keywords = keywords if keywords else ['Unknown']
    return 'errored', keywords, error, line


def trsh_molpro_job(label: str,
                    server: str,
                    job_status: dict,
                    job_type: str,
                    software: str,
                    memory_gb: float,
                    memory: float,
                    ess_trsh_methods: list,
                    trsh_keyword: str,
                    shift: str,
                    couldnt_trsh: bool,
                    ) -> tuple[str, float, str, bool]:
    """
    Troubleshoot a failed Molpro job.

    Args:
        label (str): The species label.
        server (str): The server name.
        job_status (dict): The job status dictionary, with the keys "keywords" and "error".
        job_type (str): The job type.
        software (str): The ESS software.
        memory_gb (float): The memory (in GB) the job was run with.
        memory (float): The memory (in GB) to use.
        ess_trsh_methods (list): The troubleshooting methods already attempted. Appended to in place.
        trsh_keyword (str): The troubleshooting keyword to add to the job.
        shift (str): The Molpro shift directive.
        couldnt_trsh (bool): Whether the job could not be troubleshooted.

    Returns: tuple[str, float, str, bool]
        - The Molpro troubleshooting keyword to add to the job.
        - The memory (in GB) to use.
        - The Molpro shift directive.
        - Whether the job could not be troubleshooted.
    """
    if 'Memory' in job_status['keywords']:
        # Increase memory allocation.
        # molpro gives something like `'errored: additional memory (mW) required: 996.31'`.
        # job_status standardizes the format to be:  `'Additional memory required: {0} MW'`
        # The number is the ADDITIONAL memory required in GB
        ess_trsh_methods.append('memory')
        add_mem_str = job_status['error'].split()[-2]  # parse Molpro's requirement in MW
        if all(c.isdigit() or c == '.' for c in add_mem_str):
            add_mem = float(add_mem_str)
            add_mem = int(np.ceil(add_mem / 100.0)) * 100  # round up to the next hundred
            memory = memory_gb + add_mem / 128. + 5  # convert MW to GB, add 5 extra GB (be conservative)
        else:
            # The required memory is not specified
            memory = memory_gb * 3  # convert MW to GB, add 5 extra GB (be conservative)
        logger.info(f'Troubleshooting {job_type} job in {software} for {label} using memory: {memory:.2f} GB '
                    f'instead of {memory_gb} GB')
    elif 'shift' not in ess_trsh_methods:
        # Try adding a level shift for alpha- and beta-spin orbitals
        # Applying large negative level shifts like {rhf; shift,-1.0,-0.5}
        # will often stabilize convergence at the expense of making it somewhat slower.
        logger.info(f'Troubleshooting {job_type} job in {software} for {label} using shift')
        ess_trsh_methods.append('shift')
        shift = 'shift,-1.0,-0.5;'
    elif 'vdz' not in ess_trsh_methods:
        # degrade the basis set
        logger.info(f'Troubleshooting {job_type} job in {software} for {label} using vdz')
        ess_trsh_methods.append('vdz')
        trsh_keyword = 'vdz'
    elif 'vdz & shift' not in ess_trsh_methods:
        # try adding a level shift for alpha- and beta-spin orbitals
        logger.info(f'Troubleshooting {job_type} job in {software} for {label} using vdz')
        ess_trsh_methods.append('vdz & shift')
        shift = 'shift,-1.0,-0.5;'
        trsh_keyword = 'vdz'
    elif 'memory' not in ess_trsh_methods:
        # Increase memory allocation, also run with a shift
        ess_trsh_methods.append('memory')
        memory = servers[server]['memory']  # set memory to the value of an entire node (in GB)
        logger.info(f'Troubleshooting {job_type} job in {software} for {label} using memory: {memory:.2f} GB '
                    f'instead of {memory_gb} GB')
        shift = 'shift,-1.0,-0.5;'
    else:
        couldnt_trsh = True
    return trsh_keyword, memory, shift, couldnt_trsh
