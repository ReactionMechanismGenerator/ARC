"""
Status determination and troubleshooting of Orca jobs
"""

import math

import numpy as np

from arc.common import estimate_orca_mem_cpu_requirement, get_logger, is_str_float
from arc.exceptions import TrshError
from arc.job.trsh.base import ESSTroubleshooter, register_ess_troubleshooter

logger = get_logger()


def determine_orca_status(forward_lines: tuple[str, ...],
                          reverse_lines: tuple[str, ...],
                          species_label: str,
                          ) -> tuple[str, list[str], str, str]:
    """
    Determine the status of an Orca job from the lines of its output file.

    Args:
        forward_lines (tuple[str, ...]): The lines of the ESS output file, in file order.
        reverse_lines (tuple[str, ...]): The lines of the ESS output file, in reverse order.
        species_label (str): The species label.

    Returns: tuple[str, list[str], str, str]
        - The status. Either 'done' or 'errored'.
        - The standardized error keywords.
        - A description of the error.
        - The parsed line from the ESS output file indicating the error.
    """
    keywords, error, line = list(), '', ''
    done = False
    for i, line in enumerate(reverse_lines):
        if 'ORCA TERMINATED NORMALLY' in line:
            scf_energy_initial_iteration = None
            # not done yet, things can still go wrong (e.g., SCF energy might blow up)
            for j, info in enumerate(forward_lines):
                if 'Starting incremental Fock matrix formation' in info:
                    while not is_str_float(forward_lines[j + 1].split()[1]):
                        j += 1
                    scf_energy_initial_iteration = float(forward_lines[j + 1].split()[1])
                if 'TOTAL SCF ENERGY' in info:
                    # this value is very close to the scf energy at last iteration and is easier to parse
                    scf_energy_last_iteration = float(forward_lines[j + 3].split()[3])
                    break
            if scf_energy_initial_iteration is not None:
                # Check if final SCF energy makes sense
                scf_energy_ratio = scf_energy_last_iteration / scf_energy_initial_iteration
                scf_energy_ratio_threshold = 2  # it is rare that this ratio > 2
                if scf_energy_ratio > scf_energy_ratio_threshold:
                    keywords = ['SCF']
                    error = f'The SCF energy seems diverged during iterations. SCF energy after initial ' \
                            f'iteration is {scf_energy_initial_iteration}. SCF energy after final iteration ' \
                            f'is {scf_energy_last_iteration}. The ratio between final and initial SCF energy ' \
                            f'is {scf_energy_ratio}. This ratio is greater than the default threshold of ' \
                            f'{scf_energy_ratio_threshold}. Please consider using alternative methods or larger ' \
                            f'basis sets.'
                    line = ''
                else:
                    done = True
                break
            if scf_energy_initial_iteration is None:
                done = True
        elif 'ORCA finished by error termination in SCF' in line:
            keywords = ['SCF']
            for j, info in enumerate(reverse_lines):
                if 'Please increase MaxCore' in info:
                    try:
                        # e.g., Please increase MaxCore to more than: 289 MB
                        estimated_mem = float(info.split()[-2]) + 500
                    except ValueError:
                        error = 'Insufficient job memory.'
                        keywords.append('Memory')
                        break
                    keywords.append('Memory')
                    # e.g., Error (ORCA_SCF): Not enough memory available!
                    line = reverse_lines[j + 3].rstrip()
                    error = f'Orca suggests to increase per cpu core memory to {estimated_mem} MB.'
                    break
            else:
                error = 'SCF error in Orca.'
            break
        elif 'ORCA finished by error termination in MDCI' in line:
            keywords = ['MDCI']
            for j, info in enumerate(reverse_lines):
                if 'Please increase MaxCore' in info:
                    estimated_mem_list = []
                    for message in reverse_lines:
                        if 'Please increase MaxCore' in message:
                            try:
                                # e.g., Please increase MaxCore - by at least ( 9717.9 MB)
                                # This message appears multiple times, and suggests different memory at each
                                # appearance. Need to store all suggested memory values, and then pick the
                                # largest one. This error msg appears in Orca version 4.2.x
                                estimated_mem = math.ceil(float(message.split()[-2]))
                            except ValueError:
                                # e.g., Please increase MaxCore
                                # In old Orca versions, there is no indication on the minimum memory requirement
                                error = 'Insufficient job memory.'
                                break
                            estimated_mem_list.append(estimated_mem)
                    if estimated_mem_list:
                        estimated_max_mem = np.max(estimated_mem_list) + 500
                        error = f'Orca suggests to increase per cpu core memory to {estimated_max_mem} MB.'
                    keywords.append('Memory')
                    line = info
                    break
                elif 'parallel calculation exceeds number of pairs' in info:
                    try:
                        # e.g., Error (ORCA_MDCI): Number of processes (16) in parallel calculation exceeds
                        # number of pairs (10) - error msg in Orca version 4.2.x
                        max_core = int(info.split()[-1].strip('()'))
                        error = f'Orca cannot utilize cpu cores more than electron pairs in a molecule. The ' \
                                f'maximum number of cpu cores can be used for this job is {max_core}.'
                    except ValueError:
                        # e.g., Error (ORCA_MDCI): Number of processes in parallel calculation exceeds
                        # number of pairs - error msg in Orca version 4.1.x
                        error = 'Orca cannot utilize cpu cores more than electron pairs in a molecule. ARC ' \
                                'will estimate the number of cpu cores needed based on the number of heavy ' \
                                'atoms in the molecule.'
                    keywords.append('cpu')
                    line = info
                    break
            else:
                error = 'MDCI error in Orca. Assuming memory allocation error.'
                keywords.append('Memory')
            break
        elif 'Error : multiplicity' in line:
            keywords = ['Input']
            error = f'The multiplicity and charge combination for species {species_label} are wrong.'
            break
        elif 'UNRECOGNIZED OR DUPLICATED KEYWORD' in line:
            # e.g., UNRECOGNIZED OR DUPLICATED KEYWORD(S) IN SIMPLE INPUT LINE
            keywords = ['Syntax']
            line = reverse_lines[i - 1]  # this line in the log file suggests which keyword might be problematic
            problematic_keyword = line.split()[0]
            error = f'There was keyword syntax error in the Orca input file. In particular, keywords ' \
                    f'{problematic_keyword} can either be duplicated or illegal. Please check your Orca ' \
                    f'input file template under arc/job/inputs.py. Alternatively, perhaps the level of ' \
                    f'theory or the job option is not supported by Orca in the format it was given.'
            break
        elif 'There are no CABS' in line:
            # e.g., ** There are no CABS   basis functions on atom number   2 (Br) **
            keywords = ['Basis']
            problematic_atom = line.split()[-2].strip('()')
            error = f'There was a basis set error in the Orca input file. In particular, basis for atom type ' \
                    f'{problematic_atom} is missing. Please check if specified basis set supports this atom.'
            break
        elif 'This wavefunction IS NOT FULLY CONVERGED!' in line:
            keywords = ['Convergence']
            error = 'Specified wavefunction method is not converged. Please restart calculation with larger ' \
                    'max iterations or with different convergence flags.'
            break
        elif 'ORCA finished by error termination in GTOInt' in line:
            error = 'GTOInt error in Orca. Assuming memory allocation error.'
            keywords.append('GTOInt')
            keywords.append('Memory')
            break
    if done:
        return 'done', keywords, '', ''
    error = error if error else 'Orca job terminated for an unknown reason.'
    keywords = keywords if keywords else ['Unknown']
    return 'errored', keywords, error, line


class OrcaTroubleshooter(ESSTroubleshooter):
    """
    Determine the status of a failed Orca job and troubleshoot it.

    A ``Memory`` failure increases the memory, using the per-core requirement Orca reports (e.g.,
    ``Error  (ORCA_SCF): Not enough memory available! Please increase MaxCore to more than: 289 MB``) rounded up to
    the next hundred MB, or an estimate when the message does not give one. When the job had already requested the
    maximum node memory, the number of cpu cores is reduced instead. A ``cpu`` failure reduces the number of cpu
    cores to the maximum Orca allows (e.g., ``Error (ORCA_MDCI): Number of processes (16) in parallel calculation
    exceeds number of pairs (10)``), or to an estimate when the message does not give one. A software name that
    contains ``orca`` (e.g., ``orca_neb``) is troubleshooted the same way.
    """

    match_software_by_substring = True
    conformer_trsh_levels = ('wB97X-D3/def2-TZVP',)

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
        Determine the status of an Orca job from the lines of its output file.
        """
        return determine_orca_status(forward_lines=forward_lines,
                                     reverse_lines=reverse_lines,
                                     species_label=species_label)

    def apply_remedies(self) -> None:
        """
        Apply the next Orca remedy, or mark the job as not troubleshooted.

        Raises:
            TrshError: If a DLPNO method is used for a single-electron species.
        """
        context = self.context
        job_status = context.job_status
        label = context.label
        if 'dlpno' in context.level_of_theory.method and context.is_h:
            raise TrshError(f'DLPNO methods are incompatible with single-electron species {label} in Orca. '
                            f'This should have been caught by the Scheduler before job submission.')
        elif 'Memory' in job_status['keywords']:
            if 'memory' not in self.ess_trsh_methods:
                self.ess_trsh_methods.append('memory')
            try:
                estimated_mem_per_core = float(job_status['error'].split()[-2])
            except ValueError:
                estimated_mem_per_core = estimate_orca_mem_cpu_requirement(num_heavy_atoms=context.num_heavy_atoms,
                                                                           server=context.server,
                                                                           consider_server_limits=True,
                                                                           node_memory_gb=self.node_memory_gb)[1] \
                                         / self.cpu_cores
            estimated_mem_per_core = int(np.ceil(estimated_mem_per_core / 100.0)) * 100
            if 'max_total_job_memory' in job_status['keywords']:
                per_cpu_core_memory = np.ceil(context.memory_gb / self.cpu_cores * 1024)
                logger.info(f'The crashed Orca job {label} was ran with {self.cpu_cores} cpu cores and '
                            f'{per_cpu_core_memory} MB memory per cpu core. It requires at least '
                            f'{estimated_mem_per_core} MB per cpu core. Since the job had already requested the '
                            f'maximum amount of available total node memory, ARC will attempt to reduce the number '
                            f'of cpu cores to increase memory per cpu core.')
                if 'cpu' not in self.ess_trsh_methods:
                    self.ess_trsh_methods.append('cpu')
                self.cpu_cores = math.floor(self.cpu_cores * per_cpu_core_memory / estimated_mem_per_core) - 2
                if self.cpu_cores > 1:
                    logger.info(f'Troubleshooting job {label} using {self.cpu_cores} cpu cores.')
                elif self.cpu_cores == 1:
                    logger.info(f'Troubleshooting job {label} using only {self.cpu_cores} cpu core. Notice that the '
                                f'required job time may be unrealistically long or exceed limits on servers.')
                else:
                    logger.info(f'Not enough computational resource to accomplish job {label}. Please consider '
                                f'cheaper methods or allocate more resources if possible.')
                    self.couldnt_trsh = True
            if not self.couldnt_trsh:
                self.memory = estimated_mem_per_core * self.cpu_cores
                self.memory = np.ceil(self.memory / 1024 + 5)
                logger.info(f'Troubleshooting {context.job_type} job in {context.software} for {label} using '
                            f'{self.memory} GB total memory and {self.cpu_cores} cpu cores.')
        elif 'cpu' in job_status['keywords']:
            try:
                self.cpu_cores = int(job_status['error'].split()[-1].strip('.'))
            except ValueError:
                self.cpu_cores = estimate_orca_mem_cpu_requirement(num_heavy_atoms=context.num_heavy_atoms,
                                                                   server=context.server,
                                                                   consider_server_limits=True)[0]
            logger.info(f'Troubleshooting {context.job_type} job in {context.software} for {label} using '
                        f'{self.cpu_cores} cpu cores.')
            if 'cpu' not in self.ess_trsh_methods:
                self.ess_trsh_methods.append('cpu')
        else:
            self.couldnt_trsh = True


register_ess_troubleshooter('orca', OrcaTroubleshooter)
