"""
Status determination and troubleshooting of Orca jobs
"""

import math

import numpy as np

from arc.common import estimate_orca_mem_cpu_requirement, get_logger, is_str_float
from arc.exceptions import TrshError
from arc.job.trsh.base import ESSTroubleshooter, register_ess_troubleshooter
from arc.level import Level

logger = get_logger()


def determine_orca_status(forward_lines: tuple[str, ...],
                          reverse_lines: tuple[str, ...],
                          species_label: str,
                          job_type: str | None = None,
                          ) -> tuple[str, list[str], str, str]:
    """
    Determine the status of an Orca job from the lines of its output file.

    A normally terminated job is done unless its SCF energy diverged, which is judged from the energy of the first
    SCF iteration and the total SCF energy. A job for which either energy cannot be read is done. A non-RI F12-CC job
    of an open-shell species, which Orca rejects for a UHF reference, is ``F12_UHF``.

    A normally terminated IRC job, recognized by its job type or by the IRC header of its output, is done only if
    it reports a path summary. It is ``IRC`` and ``MaxIter`` if Orca stopped the path at the iteration limit, and
    ``IRC`` and ``NoPath`` if it reports no path.

    Args:
        forward_lines (tuple[str, ...]): The lines of the ESS output file, in file order.
        reverse_lines (tuple[str, ...]): The lines of the ESS output file, in reverse order.
        species_label (str): The species label.
        job_type (str, optional): The job type.

    Returns: tuple[str, list[str], str, str]
        - The status. Either 'done' or 'errored'.
        - The standardized error keywords.
        - A description of the error.
        - The parsed line from the ESS output file indicating the error.
    """
    keywords, error, line = list(), '', ''
    len_forward_lines = len(forward_lines)
    done = False
    is_irc = job_type == 'irc' \
        or any('Intrinsic Reaction Coordinate Calculation' in line for line in forward_lines)
    if is_irc and any('ORCA TERMINATED NORMALLY' in line for line in reverse_lines):
        for line in reverse_lines:
            if 'MAXIMUM NUMBER OF ITERATIONS REACHED - STOPPING IRC RUN' in line:
                error = 'ORCA reached the maximum number of IRC iterations before the path converged.'
                return 'errored', ['IRC', 'MaxIter'], error, line
        if any('IRC PATH SUMMARY' in line for line in reverse_lines):
            return 'done', list(), '', ''
        return 'errored', ['IRC', 'NoPath'], 'ORCA wrote no IRC path.', ''
    for i, line in enumerate(reverse_lines):
        if 'ORCA TERMINATED NORMALLY' in line:
            scf_energy_initial_iteration = None
            scf_energy_last_iteration = None
            # not done yet, things can still go wrong (e.g., SCF energy might blow up)
            for j, info in enumerate(forward_lines):
                if 'Starting incremental Fock matrix formation' in info:
                    k = j + 1
                    while k < len_forward_lines:
                        splits = forward_lines[k].split()
                        if len(splits) > 1 and is_str_float(splits[1]):
                            scf_energy_initial_iteration = float(splits[1])
                            break
                        k += 1
                if 'TOTAL SCF ENERGY' in info:
                    # this value is very close to the scf energy at last iteration and is easier to parse
                    scf_energy_last_iteration = float(forward_lines[j + 3].split()[3])
                    break
            if scf_energy_initial_iteration is not None and scf_energy_last_iteration is not None:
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
            if scf_energy_initial_iteration is None or scf_energy_last_iteration is None:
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
        elif 'F12-CC method not implemented for UHF references' in line:
            keywords = ['F12_UHF']
            error = 'ORCA does not support non-RI F12-CC methods on UHF references. ' \
                    'Retrying with /RI appended to the method.'
            break
    if done:
        return 'done', keywords, '', ''
    error = error if error else 'Orca job terminated for an unknown reason.'
    keywords = keywords if keywords else ['Unknown']
    return 'errored', keywords, error, line


class OrcaTroubleshooter(ESSTroubleshooter):
    """
    Determine the status of a failed Orca job and troubleshoot it.

    A ``Memory`` failure keeps the total job memory and reduces the number of cpu cores, so that ``%maxcore`` rises.
    The cores are the total memory divided by the per-core requirement Orca reports (e.g.,
    ``Error  (ORCA_SCF): Not enough memory available! Please increase MaxCore to more than: 289 MB``) rounded up to
    the next hundred MB, and at least two fewer cores (one fewer from two cores) than the failed job had, which is
    also the reduction when the message does not give a requirement. The job is not troubleshooted if not even one
    core is left. A ``cpu`` failure reduces the number of cpu cores to the maximum Orca allows (e.g.,
    ``Error (ORCA_MDCI): Number of processes (16) in parallel calculation exceeds number of pairs (10)``), or to an
    estimate when the message does not give one. An ``F12_UHF`` failure appends ``/RI`` to the method, once. A
    software name that contains ``orca`` (e.g., ``orca_neb``) is troubleshooted the same way.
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
                                     species_label=species_label,
                                     job_type=job_type)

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
            original_cpu_cores = self.cpu_cores
            reduced_cpu_cores = original_cpu_cores - 2 if original_cpu_cores > 2 else original_cpu_cores - 1
            total_memory_mb = math.ceil(context.memory_gb * 1024)
            estimated_mem_per_core = job_status['error'].split()[-2] if job_status['error'].split() else ''
            if is_str_float(estimated_mem_per_core):
                estimated_mem_per_core = int(np.ceil(float(estimated_mem_per_core) / 100.0)) * 100
                self.cpu_cores = math.floor(total_memory_mb / estimated_mem_per_core)
            else:
                self.cpu_cores = reduced_cpu_cores
            if self.cpu_cores >= original_cpu_cores:
                self.cpu_cores = reduced_cpu_cores
            self.memory = context.memory_gb
            if self.cpu_cores < 1:
                logger.info(f'Not enough computational resource to accomplish job {label}. Please consider cheaper '
                            f'methods or allocate more resources if possible.')
                self.couldnt_trsh = True
            else:
                if self.cpu_cores != original_cpu_cores and 'cpu' not in self.ess_trsh_methods:
                    self.ess_trsh_methods.append('cpu')
                per_cpu_core_memory = np.ceil(self.memory * 1024 / self.cpu_cores)
                logger.info(f'Troubleshooting {context.job_type} job in {context.software} for {label} using '
                            f'{self.memory} GB total memory and {self.cpu_cores} cpu cores '
                            f'({per_cpu_core_memory:.0f} MB per cpu core).')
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
        elif 'F12_UHF' in job_status['keywords'] and 'f12_ri' not in self.ess_trsh_methods:
            level_dict = context.level_of_theory.as_dict()
            level_dict.pop('method_type', None)
            level_dict['method'] = f'{context.level_of_theory.method}/ri'
            self.level_of_theory = Level(repr=level_dict)
            self.ess_trsh_methods.append('f12_ri')
            logger.info(f"Troubleshooting {context.job_type} job in {context.software} for {label}: appending '/RI' "
                        f"to the method (non-RI F12-CC is unsupported for UHF references in this ORCA version). "
                        f"Retrying with {self.level_of_theory.method}.")
        else:
            self.couldnt_trsh = True


register_ess_troubleshooter('orca', OrcaTroubleshooter)
