"""
Status determination and troubleshooting of Q-Chem jobs
"""

from arc.common import get_logger
from arc.exceptions import SpeciesError

logger = get_logger()


def determine_qchem_status(reverse_lines: tuple[str, ...],
                           species_label: str,
                           job_type: str,
                           ) -> tuple[str, list[str], str, str]:
    """
    Determine the status of a Q-Chem job from the lines of its output file.

    Args:
        reverse_lines (tuple[str, ...]): The lines of the ESS output file, in reverse order.
        species_label (str): The species label.
        job_type (str): The job type (e.g., 'opt, 'freq', 'ts', 'sp').

    Raises:
        SpeciesError: If Q-Chem reports an invalid charge and multiplicity combination.

    Returns: tuple[str, list[str], str, str]
        - The status. Either 'done' or 'errored'.
        - The standardized error keywords.
        - A description of the error.
        - The parsed line from the ESS output file indicating the error.
    """
    keywords, error, line = list(), '', ''
    done = False
    for line in reverse_lines:
        if 'Thank you very much for using Q-Chem' in line:
            done = True
            # If this is an opt job, we must also check that the max num of cycles hasn't been reached,
            # so don't break yet.
            if 'opt' not in job_type and 'conf_opt' not in job_type and 'ts' not in job_type:
                break
        elif 'SCF failed' in line:
            keywords = ['SCF']
            error = 'SCF failed'
            break
        elif 'error' in line and 'DIIS' not in line:
            # These are **normal** lines that we should not capture:
            # "SCF converges when DIIS error is below 1.0E-08", or
            # "Cycle       Energy         DIIS Error"
            keywords = ['SCF', 'DIIS']
            error = 'SCF failed'
            break
        elif 'Invalid charge/multiplicity combination' in line:
            raise SpeciesError(f'The multiplicity and charge combination for species '
                               f'{species_label} are wrong.')
        if 'opt' in job_type or 'conf_opt' in job_type or 'ts' in job_type:
            if 'MAXIMUM OPTIMIZATION CYCLES REACHED' in line:
                keywords = ['MaxOptCycles']
                error = 'Maximum optimization cycles reached.'
                break
            elif 'OPTIMIZATION CONVERGED' in line and done:  # `done` should already be assigned
                done = True
                break
    if done:
        return 'done', keywords, '', ''
    error = error if error else 'QChem job terminated for an unknown reason.'
    keywords = keywords if keywords else ['Unknown']
    return 'errored', keywords, error, line


def trsh_qchem_job(label: str,
                   job_status: dict,
                   job_type: str,
                   software: str,
                   ess_trsh_methods: list,
                   trsh_keyword: str,
                   couldnt_trsh: bool,
                   ) -> tuple[str, bool]:
    """
    Troubleshoot a failed Q-Chem job.

    Args:
        label (str): The species label.
        job_status (dict): The job status dictionary, with the keys "keywords" and "error".
        job_type (str): The job type.
        software (str): The ESS software.
        ess_trsh_methods (list): The troubleshooting methods already attempted. Appended to in place.
        trsh_keyword (str): The troubleshooting keyword to add to the job.
        couldnt_trsh (bool): Whether the job could not be troubleshooted.

    Returns: tuple[str, bool]
        - The Q-Chem troubleshooting keyword to add to the job.
        - Whether the job could not be troubleshooted.
    """
    if 'MaxOptCycles' in job_status['keywords'] and 'max_cycles' not in ess_trsh_methods:
        # this is a common error, increase max cycles and continue running from last geometry
        logger.info(f'Troubleshooting {job_type} job in {software} for {label} using max_cycles')
        ess_trsh_methods.append('max_cycles')
        trsh_keyword = '\n   GEOM_OPT_MAX_CYCLES 250'  # default is 50
    elif 'SCF' in job_status['keywords'] and 'DIIS_GDM' not in ess_trsh_methods:
        # change the SCF algorithm and increase max SCF cycles
        logger.info(f'Troubleshooting {job_type} job in {software} for {label} using the DIIS_GDM SCF algorithm')
        ess_trsh_methods.append('DIIS_GDM')
        trsh_keyword = '\n   SCF_ALGORITHM DIIS_GDM\n   MAX_SCF_CYCLES 1000'  # default is 50
    elif 'SYM_IGNORE' not in ess_trsh_methods:  # symmetry - look in manual, no symm if fails
        # change the SCF algorithm and increase max SCF cycles
        logger.info(f'Troubleshooting {job_type} job in {software} for {label} using SYM_IGNORE as well as the '
                    f'DIIS_GDM SCF algorithm')
        ess_trsh_methods.append('SYM_IGNORE')
        trsh_keyword = '\n   SCF_ALGORITHM DIIS_GDM\n   MAX_SCF_CYCLES 250\n   SYM_IGNORE     True'
    else:
        couldnt_trsh = True
    return trsh_keyword, couldnt_trsh
