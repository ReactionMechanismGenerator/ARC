"""
An adapter for executing molpro jobs

https://www.molpro.net/
"""

import datetime
import math
import os
import re
from typing import TYPE_CHECKING

from mako.template import Template

from arc.common import get_logger, is_str_float, submit_script_memory_mib
from arc.imports import incore_commands, settings
from arc.job.adapter import JobAdapter
from arc.job.adapters.common import (_initialize_adapter,
                                     is_restricted,
                                     update_input_dict_with_args,
                                     which,
                                     )
from arc.job.factory import register_job_adapter
from arc.job.input_options import capture_input_options
from arc.job.local import execute_command
from arc.job.trsh import (MOLPRO_MAX_ITERATIONS,
                          MOLPRO_MIN_STACK_MW,
                          MolproRemedies,
                          is_molpro_functional,
                          molpro_job_memory_gb,
                          molpro_max_processes,
                          molpro_stack_mw_per_process,
                          read_remedies,
                          )
from arc.level import Level
from arc.species.converter import xyz_to_str

if TYPE_CHECKING:
    from arc.reaction import ARCReaction
    from arc.species import ARCSpecies


logger = get_logger()

default_job_settings, global_ess_settings, input_filenames, output_filenames, servers, submit_filenames = \
    settings['default_job_settings'], settings['global_ess_settings'], settings['input_filenames'], \
    settings['output_filenames'], settings['servers'], settings['submit_filenames']

MOLPRO_OPEN_SHELL_METHOD_NAMES = {'mp2': 'rmp2',
                                  'df-mp2': 'df-rmp2',
                                  'mp2-f12': 'rmp2-f12',
                                  'df-mp2-f12': 'df-rmp2-f12',
                                  'casscf': 'casscf',
                                  }

MOLPRO_SUFFIX_WITHOUT_AN_OPEN_SHELL_FORM = '-f12c'

MOLPRO_MAX_MULTI_ITERATIONS = 40

input_template = """***,${label}
memory,${memory},m;

geometry={angstrom;
${xyz}}
${orbitals}
basis=${basis}
${keywords}
${auxiliary_basis}
${cabs}
int;

{hf${hf_options};${shift}
 maxit,${hf_maxit};
 wf,spin=${spin},charge=${charge};
}

${method}

${job_type_1}
${job_type_2}${block}
---;

"""


def upgrade_legacy_molpro_trsh_args(trsh_args: dict, shift: str | None) -> MolproRemedies:
    """
    Read the remedies of a Molpro job whose arguments hold the level shift as text instead of structured remedies.

    Earlier versions of ARC wrote the level shift as the text ``shift,<closed>,<open>;`` under ``args['shift']``,
    which is read here. They also wrote ``vdz`` under the ``'trsh'`` key of ``args['trsh']`` to request a smaller
    basis set, which ARC no longer applies. It is dropped with a warning. The arguments are not modified.

    Args:
        trsh_args (dict): The ``args['trsh']`` of the job.
        shift (str | None): The ``args['shift']`` of the job.

    Returns:
        MolproRemedies: The remedies.
    """
    text = update_input_dict_with_args(args={'trsh': trsh_args}, input_dict={'trsh': ''})['trsh']
    if re.search(r'\bvdz\b', text):
        logger.warning('Ignoring the legacy Molpro troubleshooting remedy "vdz", ARC no longer computes a job at a '
                       'basis set other than the requested one.')
    if not shift:
        return MolproRemedies()
    match = re.search(r'shift\s*,\s*([^,;\s]+)\s*,\s*([^,;\s]+)\s*;?', str(shift), flags=re.IGNORECASE)
    if match is None or not is_str_float(match.group(1)) or not is_str_float(match.group(2)):
        logger.warning(f'Dropping the Molpro level shift "{shift}", which is not of the form shift,<closed>,<open>;')
        return MolproRemedies()
    return MolproRemedies(shift_closed=float(match.group(1)), shift_open=float(match.group(2)))


class MolproAdapter(JobAdapter):
    """
    A class for executing Molpro jobs.

    Args:
        project (str): The project's name. Used for setting the remote path.
        project_directory (str): The path to the local project directory.
        job_type (list, str): The job's type, validated against ``JobTypeEnum``. If it's a list, pipe.py will be called.
        args (dict, optional): Methods (including troubleshooting) to be used in input files.
                               Keys are either 'keyword', 'block', or 'trsh', values are dictionaries with values
                               to be used either as keywords or as blocks in the respective software input file.
                               If 'trsh' is specified, an action might be taken instead of appending a keyword or a
                               block to the input file (e.g., change server or change scan resolution).
        bath_gas (str, optional): A bath gas. Currently only used in OneDMin to calculate L-J parameters.
        checkfile (str, optional): The path to a previous Gaussian checkfile to be used in the current job.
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
        self.job_adapter = 'molpro'
        self.execution_type = execution_type or 'queue'
        self.command = 'molpro'
        self.url = 'https://www.molpro.net/'

        if species is None:
            raise ValueError('Cannot execute Molpro without an ARCSpecies object.')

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

    def write_input_file(self) -> None:
        """
        Write the input file to execute the job on the server.

        The troubleshooting remedies of ``args['trsh']`` are rendered as structured ``MolproRemedies``, see
        ``read_remedies``: the options and the level shift of the Hartree-Fock command, the ``numhess`` option of
        the geometry optimization, and the stack memory per process of the ``memory`` directive, which is derived from
        the job memory otherwise. A DFT method is written as an ``rks`` or ``uks`` command with the functional, which
        carries the remedies of the Hartree-Fock program except SO-SCI. ``args`` is not modified.
        """
        input_dict = dict()
        for key in ['block',
                    'job_type_1',
                    'job_type_2',
                    'keywords',
                    'memory',
                    'method',
                    ]:
            input_dict[key] = ''
        remedies = self.get_remedies()
        input_dict['auxiliary_basis'] = self.level.auxiliary_basis or ''
        input_dict['basis'] = self.level.basis or ''
        input_dict['cabs'] = self.level.cabs or ''
        input_dict['charge'] = self.charge
        input_dict['label'] = self.species_label
        input_dict['memory'] = self.input_file_memory
        input_dict['method'] = f'{self.level.method};'
        input_dict['hf_options'] = remedies.get_hf_options()
        input_dict['hf_maxit'] = remedies.get_hf_maxit()
        input_dict['shift'] = remedies.get_shift_directive()
        input_dict['spin'] = self.multiplicity - 1
        input_dict['xyz'] = xyz_to_str(self.xyz)
        input_dict['orbitals'] = '\ngprint,orbitals;\n'

        restricted = is_restricted(self)
        multireference = 'mrci' in self.level.method or 'rs2' in self.level.method
        if is_molpro_functional(self.level):
            input_dict['method'] = get_kohn_sham_command(self.level.method, restricted, remedies)
        elif not restricted and not multireference:
            input_dict['method'] = f'{get_open_shell_method(self.level.method)};'

        # Job type specific options
        if self.job_type in ['opt', 'optfreq', 'conf_opt']:
            keywords = ['optg', 'root=2', 'method=qsd', 'readhess'] if self.is_ts else ['optg']
            if remedies.optg_numhess is not None:
                keywords.append(f'numhess={remedies.optg_numhess}')
            keywords.append("savexyz='geometry.xyz'")
            input_dict['job_type_1'] = ', '.join(key for key in keywords)

        elif self.job_type in ['freq', 'optfreq']:
            input_dict['job_type_2'] = '{frequencies;\nthermo;\nprint,HESSIAN,thermo;}'

        elif self.job_type in ['sp', 'conf_sp']:
            pass

        elif self.job_type == 'scan':
            # Todo: Automatically go with directed scans instead of ess scan
            pass

        if multireference:
            active = self.species[0].active
            if '_' in self.level.method:
                methods = self.level.method.split('_')
                input_dict['method'] = ''
                for method in methods:
                    input_dict['method'] += '\n{' + method.lower() + ';\n'
                    if 'mp2' not in method.lower():
                        input_dict['method'] += f' {get_maximum_iterations_directive(method)}\n'
                    input_dict['method'] += f' wf,spin={input_dict["spin"]},charge={input_dict["charge"]};\n'
                    if 'casscf' in method.lower() and active is not None:
                        if 'occ' in active:
                            input_dict['method'] += f' occ,{",".join([str(i) for i in active["occ"]])};\n'
                        if 'closed' in active:
                            input_dict['method'] += f' closed,{",".join([str(i) for i in active["closed"]])};\n'
                        input_dict['method'] += ' state,1;\n'  # ground state
                    input_dict['method'] += '}\n'
            else:
                input_dict['method'] = f"""{{casscf;
 maxiter,{MOLPRO_MAX_MULTI_ITERATIONS};
 wf,spin={input_dict['spin']},charge={input_dict['charge']};
"""
                if active is not None:
                    if 'occ' in active:
                        input_dict['method'] += f' occ,{",".join([str(i) for i in active["occ"]])};\n'
                    if 'closed' in active:
                        input_dict['method'] += f' closed,{",".join([str(i) for i in active["closed"]])};\n'
                    input_dict['method'] += ' state,1;\n'  # ground state
                input_dict['method'] += '}\n\n'
                input_dict['method'] += f"""{{mrci{"-f12" if "f12" in self.level.method.lower() else ""};
 maxit,{MOLPRO_MAX_ITERATIONS};
 wf,spin={input_dict['spin']},charge={input_dict['charge']};
}}"""
            if 'mrci' in self.level.method:
                input_dict['block'] += '\n\nE_mrci=energy;\nE_mrci_Davidson=energd;\n\ntable,E_mrci,E_mrci_Davidson;'

        args_without_trsh = {key: value for key, value in self.args.items() if key != 'trsh'}
        input_dict = update_input_dict_with_args(args=args_without_trsh, input_dict=input_dict)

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
        # 1.3. HDF5 file
        if self.iterate_by and os.path.isfile(os.path.join(self.local_path, 'data.hdf5')):
            self.files_to_upload.append(self.get_file_property_dictionary(file_name='data.hdf5'))
        # 1.4 job.sh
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

    def set_additional_file_paths(self) -> None:
        """
        Set additional file paths specific for the adapter.
        Called from set_file_paths() and extends it.
        """
        pass

    def get_remedies(self) -> MolproRemedies:
        """
        Read the troubleshooting remedies of the job from its arguments, see ``read_remedies``.

        Returns:
            MolproRemedies: The remedies.
        """
        return read_remedies(self.args.get('trsh'),
                             MolproRemedies,
                             lambda trsh_args: upgrade_legacy_molpro_trsh_args(trsh_args, self.args.get('shift')))

    def set_input_file_memory(self) -> None:
        """
        Set the input_file_memory attribute: the stack memory per process in megawords.

        The stack memory is what the job memory allows after the memory every process needs for the program itself.
        The job memory is not raised, with one exception. If that leaves less than ``MOLPRO_MIN_STACK_MW``, or less
        than the stack memory of the troubleshooting remedies, the number of processes is reduced to the number that
        allows it (at least one). If the job memory does not allow ``MOLPRO_MIN_STACK_MW`` even for one process, the
        stack memory is ``MOLPRO_MIN_STACK_MW`` for one process, and the job memory is raised, with a warning, to
        what that process needs. A stack memory of the troubleshooting remedies that one process cannot reach is
        what the job memory allows for one process.
        """
        cores = self.cpu_cores
        target = max(self.get_remedies().memory_mw_per_process or 0, MOLPRO_MIN_STACK_MW)
        if molpro_stack_mw_per_process(self.job_memory_gb, cores) < target:
            fitting_cores = max(1, min(cores, molpro_max_processes(self.job_memory_gb, target)))
            logger.warning(f'The job memory of {self.job_memory_gb:.1f} GB of Molpro job {self.job_name} does not '
                           f'allow {target} MW per process on {cores} processes. Using {fitting_cores} processes.')
            cores = fitting_cores
            self.cpu_cores = cores
            self.set_submit_script_memory(self.submit_script_memory_mib)
        if molpro_stack_mw_per_process(self.job_memory_gb, cores) < MOLPRO_MIN_STACK_MW:
            needed_gb = math.ceil(molpro_job_memory_gb(MOLPRO_MIN_STACK_MW, cores) * 100) / 100
            logger.warning(f'The job memory of {self.job_memory_gb:.2f} GB of Molpro job {self.job_name} does not '
                           f'allow {MOLPRO_MIN_STACK_MW} MW for one process. Raising it to {needed_gb:.2f} GB.')
            self.job_memory_gb = needed_gb
            self.set_submit_script_memory(submit_script_memory_mib(self.job_memory_gb))
            self.input_file_memory = MOLPRO_MIN_STACK_MW
        else:
            self.input_file_memory = molpro_stack_mw_per_process(self.job_memory_gb, cores)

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


def get_maximum_iterations_directive(method: str) -> str:
    """
    Get the directive that sets the maximum number of iterations of a program of a multi-step multireference method.

    Args:
        method (str): The program, e.g. ``casscf``, ``mrci-f12`` or ``rs2c``.

    Returns:
        str: ``maxiter,40;`` for the MCSCF program, whose maximum number of iterations is at most 40, and
             ``maxit,999;`` for the others.
    """
    if method.lower() in ('casscf', 'multi', 'mcscf'):
        return f'maxiter,{MOLPRO_MAX_MULTI_ITERATIONS};'
    return f'maxit,{MOLPRO_MAX_ITERATIONS};'


def get_kohn_sham_command(functional: str,
                          restricted: bool,
                          remedies: MolproRemedies,
                          ) -> str:
    """
    Get the Molpro command of a Kohn-Sham calculation with a functional, with the options and directives of the
    Hartree-Fock program that the Kohn-Sham program accepts: the iteration limit of the Hartree-Fock program and the
    Hartree-Fock remedies that apply to the Kohn-Sham program.

    Args:
        functional (str): The functional, as the key name Molpro knows it by.
        restricted (bool): Whether the calculation is spin-restricted (``rks``) or spin-unrestricted (``uks``).
        remedies (MolproRemedies): The remedies of the job.

    Returns:
        str: The command in a block: the options of the remedies, if any, on the command line, then
             ``maxit,<MOLPRO_MAX_ITERATIONS>;`` and the level shift of the remedies, if any.
    """
    command = f'{"rks" if restricted else "uks"},{functional.lower()}{remedies.get_hf_options(kohn_sham=True)}'
    return f'{{{command};maxit,{MOLPRO_MAX_ITERATIONS};{remedies.get_shift_directive()}}}'


def get_open_shell_method(method: str) -> str:
    """
    Get the Molpro command that computes ``method`` for an open-shell species on top of the
    spin-restricted Hartree-Fock reference this adapter writes.

    Args:
        method (str): The method of the requested level of theory.

    Returns:
        str: The corresponding open-shell Molpro command.

    Raises:
        NotImplementedError: If Molpro has no open-shell implementation of ``method``.
    """
    method = method.lower()
    if method.endswith(MOLPRO_SUFFIX_WITHOUT_AN_OPEN_SHELL_FORM):
        raise NotImplementedError(f'Molpro does not implement {method} for open-shell species, its F12c '
                                  f'(CCSD(F12*)) programs are closed-shell only. Either request {method} only '
                                  f'for closed-shell species, or use {method[:-1]} instead.')
    if method not in MOLPRO_OPEN_SHELL_METHOD_NAMES:
        return f'u{method}'
    open_shell_method = MOLPRO_OPEN_SHELL_METHOD_NAMES[method]
    logger.warning(f'Molpro has no "u{method}" command. Writing "{open_shell_method}" instead, '
                   f'which is the Molpro command for {method} with an open-shell reference.')
    return open_shell_method


register_job_adapter('molpro', MolproAdapter)
