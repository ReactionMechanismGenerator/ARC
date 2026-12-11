"""
Status determination and troubleshooting of Q-Chem jobs
"""

from arc.common import get_logger
from arc.exceptions import SpeciesError
from arc.job.trsh.base import ESSTroubleshooter, register_ess_troubleshooter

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


class QChemTroubleshooter(ESSTroubleshooter):
    """
    Determine the status of a failed Q-Chem job and troubleshoot it.

    The remedies, one per retry: raise the maximum number of optimization cycles to 250 after
    ``MaxOptCycles``, switch the SCF algorithm to ``DIIS_GDM`` with more SCF cycles after an SCF failure, and
    finally ignore the symmetry. The default ``GEOM_OPT_MAX_CYCLES`` and ``MAX_SCF_CYCLES`` are 50.
    """

    conformer_trsh_levels = ('wb97x-d3/def2-TZVP',)

    @classmethod
    def determine_status(cls,
                         *,
                         lines: list[str],
                         forward_lines: tuple[str, ...],
                         reverse_lines: tuple[str, ...],
                         species_label: str,
                         job_type: str,
                         ) -> tuple[str, list[str], str, str]:
        """
        Determine the status of a Q-Chem job from the lines of its output file.
        """
        return determine_qchem_status(reverse_lines=reverse_lines, species_label=species_label, job_type=job_type)

    def apply_remedies(self) -> None:
        """
        Apply the next Q-Chem remedy that was not yet attempted, or mark the job as not troubleshooted.
        """
        context = self.context
        phrase = f'Troubleshooting {context.job_type} job in {context.software} for {context.label}'
        if 'MaxOptCycles' in context.job_status['keywords'] and 'max_cycles' not in self.ess_trsh_methods:
            logger.info(f'{phrase} using max_cycles')
            self.ess_trsh_methods.append('max_cycles')
            self.trsh_keyword = '\n   GEOM_OPT_MAX_CYCLES 250'
        elif 'SCF' in context.job_status['keywords'] and 'DIIS_GDM' not in self.ess_trsh_methods:
            logger.info(f'{phrase} using the DIIS_GDM SCF algorithm')
            self.ess_trsh_methods.append('DIIS_GDM')
            self.trsh_keyword = '\n   SCF_ALGORITHM DIIS_GDM\n   MAX_SCF_CYCLES 1000'
        elif 'SYM_IGNORE' not in self.ess_trsh_methods:
            logger.info(f'{phrase} using SYM_IGNORE as well as the DIIS_GDM SCF algorithm')
            self.ess_trsh_methods.append('SYM_IGNORE')
            self.trsh_keyword = '\n   SCF_ALGORITHM DIIS_GDM\n   MAX_SCF_CYCLES 250\n   SYM_IGNORE     True'
        else:
            self.couldnt_trsh = True


register_ess_troubleshooter('qchem', QChemTroubleshooter)
