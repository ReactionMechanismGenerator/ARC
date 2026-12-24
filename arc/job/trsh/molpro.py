"""
Status determination and troubleshooting of Molpro jobs
"""

import re

import numpy as np

from arc.common import get_logger
from arc.imports import settings
from arc.job.trsh.base import ESSTroubleshooter, register_ess_troubleshooter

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


class MolproTroubleshooter(ESSTroubleshooter):
    """
    Determine the status of a failed Molpro job and troubleshoot it.

    After a ``Memory`` failure the memory is increased: Molpro reports the additional memory required in
    megawords (``Additional memory required: {0} MW``), which is rounded up to the next hundred, converted to GB
    (128 MW per GB), and added to the current memory together with 5 extra GB. When the number is not specified, the
    memory is tripled. Any other failure is retried with, in order: a level shift of the alpha and beta spin
    orbitals (``shift,-1.0,-0.5;``, where large negative shifts often stabilize convergence at the expense of speed),
    a degraded basis set (``vdz``), both together, and finally the memory of an entire node together with a shift.
    """

    match_software_by_substring = True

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
        Determine the status of a Molpro job from the lines of its output file.
        """
        return determine_molpro_status(reverse_lines=reverse_lines)

    def apply_remedies(self) -> None:
        """
        Apply the next Molpro remedy that was not yet attempted, or mark the job as not troubleshooted.
        """
        context = self.context
        memory_gb = context.memory_gb
        phrase = f'Troubleshooting {context.job_type} job in {context.software} for {context.label}'
        if 'Memory' in context.job_status['keywords']:
            self.ess_trsh_methods.append('memory')
            add_mem_str = context.job_status['error'].split()[-2]
            if all(c.isdigit() or c == '.' for c in add_mem_str):
                add_mem = float(add_mem_str)
                add_mem = int(np.ceil(add_mem / 100.0)) * 100
                self.memory = memory_gb + add_mem / 128. + 5
            else:
                self.memory = memory_gb * 3
            logger.info(f'{phrase} using memory: {self.memory:.2f} GB instead of {memory_gb} GB')
        elif 'shift' not in self.ess_trsh_methods:
            logger.info(f'{phrase} using shift')
            self.ess_trsh_methods.append('shift')
            self.shift = 'shift,-1.0,-0.5;'
        elif 'vdz' not in self.ess_trsh_methods:
            logger.info(f'{phrase} using vdz')
            self.ess_trsh_methods.append('vdz')
            self.trsh_keyword = 'vdz'
        elif 'vdz & shift' not in self.ess_trsh_methods:
            logger.info(f'{phrase} using vdz')
            self.ess_trsh_methods.append('vdz & shift')
            self.shift = 'shift,-1.0,-0.5;'
            self.trsh_keyword = 'vdz'
        elif 'memory' not in self.ess_trsh_methods:
            self.ess_trsh_methods.append('memory')
            self.memory = servers[context.server]['memory']
            logger.info(f'{phrase} using memory: {self.memory:.2f} GB instead of {memory_gb} GB')
            self.shift = 'shift,-1.0,-0.5;'
        else:
            self.couldnt_trsh = True


register_ess_troubleshooter('molpro', MolproTroubleshooter)
