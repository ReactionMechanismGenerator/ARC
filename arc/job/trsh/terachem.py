"""
Status determination of TeraChem jobs, and the TeraChem troubleshooter, which has no remedies.
"""

from arc.job.trsh.base import ESSTroubleshooter, register_ess_troubleshooter


def determine_terachem_status(lines: list[str],
                              ) -> tuple[str, list[str], str, str]:
    """
    Determine the status of a TeraChem job from the lines of its output file.

    Args:
        lines (list[str]): The lines of the ESS output file, in file order.

    Returns: tuple[str, list[str], str, str]
        - The status. Either 'done' or 'errored'.
        - The standardized error keywords.
        - A description of the error.
        - The parsed line from the ESS output file indicating the error.
    """
    keywords, error, line = list(), '', ''
    for line in lines[::-1]:
        if 'Job finished:' in line:
            return 'done', list(), '', ''
        elif 'incorrect method' in line.lower():
            keywords = ['IncorrectMethod']
            error = 'incorrect method'
            break
        elif 'error: ' in line.lower():
            # e.g.: "ERROR: Closed shell calculations can't have spin multiplicity 0."
            keywords = ['Unknown']  # Todo
            error = line.split()[1]
            break
        elif 'unable to open file: ' in line.lower() and 'basis' in line.lower():
            # e.g.: "Unable to open file /<..path..>/TeraChem/basis/6-311++g[d,p]"
            keywords = ['MissingBasisSet']
            error = 'Could not find basis set {0} in TeraChem'.format(
                     line.split('/')[-1].replace('[', '(').replace(']', ')'))
    error = error if error else 'TeraChem job terminated for an unknown reason.'
    keywords = keywords if keywords else ['Unknown']
    return 'errored', keywords, error, line


class TeraChemTroubleshooter(ESSTroubleshooter):
    """
    Determine the status of a failed TeraChem job. TeraChem jobs cannot be troubleshooted.
    """

    match_software_by_substring = True
    conformer_trsh_levels = ('wb97xd3/def2-TZVP',)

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
        Determine the status of a TeraChem job from the lines of its output file.
        """
        return determine_terachem_status(lines=lines)

    def apply_remedies(self) -> None:
        """
        Mark the job as not troubleshooted.
        """
        self.couldnt_trsh = True


register_ess_troubleshooter('terachem', TeraChemTroubleshooter)
