"""
An adapter for executing Orca's Nudged Elastic Band (NEB) jobs.

Orca NEB:
https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/neb.html
"""

import datetime
import os
import re
import shlex
from typing import TYPE_CHECKING

from mako.template import Template

from arc.common import get_logger
from arc.exceptions import SettingsError
from arc.imports import incore_commands, settings
from arc.job.adapters.common import is_restricted, which
from arc.job.adapters.orca import OrcaAdapter, _format_orca_method, _format_orca_basis
from arc.job.factory import register_job_adapter
from arc.job.local import execute_command
from arc.level import Level
from arc.parser.parser import parse_neb_ts_failure, parse_neb_ts_geometry
from arc.species import TSGuess
from arc.species.converter import xyz_to_xyz_file_format
from arc.species.species import colliding_atoms

from arc.species import ARCSpecies

if TYPE_CHECKING:
    from arc.reaction import ARCReaction


logger = get_logger()

input_filenames, output_filenames, servers, submit_filenames, orca_neb_settings = \
    settings['input_filenames'], settings['output_filenames'], settings['servers'], settings['submit_filenames'], \
    settings.get('orca_neb_settings', {})

input_template = """
!${restricted}HF ${method} ${basis} NEB-TS
%%maxcore ${memory}
%%pal nprocs ${cpus} end

%%neb 
   Interpolation    ${interpolation}
   NImages  ${nnodes}
   PrintLevel   3
   PreOpt           ${preopt}
   NEB_END_XYZFILE "${abs_path}/product.xyz"
END

* XYZFILE ${charge} ${multiplicity} ${abs_path}/reactant.xyz
"""

# The files Orca 6 writes for a NEB-TS run that describe the path, as suffixes to the input file's basename.
# Orca writes them next to its output in the directory it runs in, which a submit script usually removes.
NEB_PATH_FILE_SUFFIXES = ('_initial_path_trj.xyz',  # The interpolated path, before any NEB iteration.
                          '_MEP_ALL_trj.xyz',  # The path at every NEB iteration.
                          '_MEP_trj.xyz',  # The final path.
                          '_MEP.allxyz',  # The final path, as a multi-structure file with energies.
                          '.interp',  # The energy profile along the path at every NEB iteration.
                          '.final.interp',  # The energy profile along the final path.
                          '_NEB-CI_converged.xyz',  # The converged climbing image.
                          '_NEB-TS_converged.xyz',  # The TS optimized from the climbing image.
                          '.NEB.log',  # The NEB optimizer log.
                          '_reactant.xyz',  # The pre-optimized reactant endpoint.
                          '_product.xyz',  # The pre-optimized product endpoint.
                          )


class OrcaNEBAdapter(OrcaAdapter):
    """
    A class for executing Orca NEB jobs.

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

        if reactions is None:
            raise ValueError('Cannot execute Orca NEB without an ARCReaction object.')

        if reactions and reactions[0].ts_species is None:
            # Create a dummy TS species from the reactants (or products).
            # This is a temporary placeholder to satisfy OrcaAdapter's species requirement.
            # The actual TS geometry will be obtained from the NEB calculation.
            if reactions[0].r_species:
                reactions[0].ts_species = ARCSpecies(label=f'{reactions[0].label}_TS',
                                                      is_ts=True,
                                                      charge=reactions[0].charge,
                                                      multiplicity=reactions[0].multiplicity,
                                                      xyz=reactions[0].r_species[0].get_xyz())
            else:
                raise ValueError('ARCReaction object must contain reactant species to initialize Orca NEB.')

        level = level or orca_neb_settings.get('level', '')
        if not level:
            raise ValueError('A level of theory must be specified for Orca NEB jobs, either in the job arguments or in the settings file.')
        species_for_super = [reactions[0].ts_species]
        super().__init__(project=project,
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
                         execution_type=execution_type,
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
                         species=species_for_super,
                         testing=testing,
                         times_rerun=times_rerun,
                         torsions=torsions,
                         tsg=tsg,
                         xyz=xyz,
                         )

        self.job_adapter = 'orca_neb'
        self.url = 'https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/neb.html'
        self.command = 'orca'
        self.local_path_to_output_file = os.path.join(self.local_path, output_filenames[self.job_adapter])
        self.execution_type = execution_type or 'queue'

    def write_input_file(self) -> None:
        """
        Write the input file to execute the job on the server.

        The NEB endpoint files are named in the deck by an absolute path, since Orca reads them
        after the submit script has changed into a scratch directory. The path is
        ``self.remote_path`` for a remote server, where the files are uploaded to, and
        ``self.local_path`` for the local server.

        Raises:
            ValueError: If the reaction has no atom map.
            SettingsError: If the remote path of a remote server is not absolute.
        """
        input_dict = dict()

        input_dict['restricted'] = 'r' if is_restricted(self) else 'u'
        input_dict['method'] = _format_orca_method(self.level.method)
        input_dict['basis'] = _format_orca_basis(self.level.basis)
        input_dict['memory'] = self.input_file_memory
        input_dict['cpus'] = self.cpu_cores
        input_dict['charge'] = self.charge
        input_dict['multiplicity'] = self.multiplicity
        input_dict['abs_path'] = self._get_abs_path()

        # NEB specific parameters
        neb_settings = orca_neb_settings.get('keyword', {})
        input_dict['interpolation'] = neb_settings.get('interpolation', 'IDPP')
        input_dict['nnodes'] = neb_settings.get('nnodes', 15)
        input_dict['preopt'] = neb_settings.get('preopt', 'true')

        # Write reactant.xyz and product.xyz
        atom_map = self.reactions[0].atom_map
        if atom_map is None:
            raise ValueError('Cannot write Orca NEB input file without an atom map in the reaction.')

        reactant_xyz = self.reactions[0].get_reactants_xyz(return_format=dict)
        product_xyz = self.reactions[0].get_products_xyz(return_format=dict) # This implicitly uses the atom map.

        with open(os.path.join(self.local_path, 'reactant.xyz'), 'w') as f:
            f.write(xyz_to_xyz_file_format(reactant_xyz))
        with open(os.path.join(self.local_path, 'product.xyz'), 'w') as f:
            f.write(xyz_to_xyz_file_format(product_xyz))

        # Render and write the NEB input file
        with open(os.path.join(self.local_path, input_filenames[self.job_adapter]), 'w') as f:
            f.write(Template(input_template).render(**input_dict))

    def _get_abs_path(self) -> str:
        """
        Determine the directory Orca will read the NEB endpoint files from.

        A server that a run reaches here without an absolute path was not caught by
        :func:`arc.common.check_remote_paths_of_path_naming_adapters`, which reports the same
        condition at startup for every server this adapter is configured to run on. This is the
        backstop for the paths that validation does not see, such as a job moved to another
        server by troubleshooting, so it refuses rather than writing a deck Orca cannot follow.

        Returns: str
            ``self.remote_path`` for a remote server, ``self.local_path`` otherwise.

        Raises:
            SettingsError: If the server is remote and its remote path is not absolute.
        """
        if self.server is None or self.server.lower() == 'local':
            return self.local_path
        if not self.remote_path or not os.path.isabs(self.remote_path):
            raise SettingsError(f'Cannot write an Orca NEB input file for server "{self.server}": '
                                f'the remote path is {self.remote_path!r}, which is not absolute, '
                                f'and Orca reads the NEB endpoint files after the submit script '
                                f'changed into a scratch directory. Set an absolute "path" for this '
                                f'server in the settings.')
        return self.remote_path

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
            # 1.2.1 reactant.xyz and product.xyz
            self.files_to_upload.append(self.get_file_property_dictionary(file_name='reactant.xyz'))
            self.files_to_upload.append(self.get_file_property_dictionary(file_name='product.xyz'))

        # 1.3. HDF5 file
        if self.iterate_by and os.path.isfile(os.path.join(self.local_path, 'data.hdf5')):
            self.files_to_upload.append(self.get_file_property_dictionary(file_name='data.hdf5'))
        # 1.4 job.sh
        job_sh_dict = self.set_job_shell_file_to_upload()  # Set optional job.sh files if relevant.
        if job_sh_dict is not None:
            self.files_to_upload.append(job_sh_dict)
        # 1.5 Copy the NEB path files back from where Orca runs.
        if self.execution_type != 'incore' and self.server is not None:
            script_names = [submit_filenames[servers[self.server]['cluster_soft']]]
            if job_sh_dict is not None:
                script_names.append(job_sh_dict['file_name'])
            self.add_path_file_copy_back(script_names=script_names)
        # 2. ** Download **
        # 2.1. HDF5 file
        if self.iterate_by and os.path.isfile(os.path.join(self.local_path, 'data.hdf5')):
            self.files_to_download.append(self.get_file_property_dictionary(file_name='data.hdf5'))
        else:
            # 2.2. log file
            self.files_to_download.append(self.get_file_property_dictionary(
                file_name=output_filenames[self.job_adapter]))
            # 2.3. Hessian file generated by frequency calculations
            # The Hessian file is useful when the user would like to project out the rotors
            if self.job_type in ['freq', 'optfreq']:
                self.files_to_download.append(self.get_file_property_dictionary(file_name='input.hess'))

    @property
    def path_file_names(self) -> list[str]:
        """
        The names of the files Orca writes for this job that describe the NEB path.

        Returns: list[str]
        """
        base_name = os.path.splitext(input_filenames[self.job_adapter])[0]
        return [f'{base_name}{suffix}' for suffix in NEB_PATH_FILE_SUFFIXES]

    def add_path_file_copy_back(self, script_names: list[str]) -> bool:
        """
        Make the job copy the NEB path files to the job directory as soon as Orca exits.

        A submit script typically runs Orca in a scratch directory, copies back the files every
        Orca job writes, and removes the scratch directory, so the files only a NEB writes are
        lost. Submit scripts differ in how they do this, and the NEB shares the ``orca`` script
        with all other Orca jobs, so instead of relying on a script to copy these files, the copy
        is inserted right after the line that runs Orca, in the submit script or in ``job.sh``
        (where HTCondor runs Orca). That line runs in the directory Orca runs in, wherever it is,
        and the files are copied to the absolute job directory Orca reads the endpoints from.

        Args:
            script_names (list[str]): The names of the written scripts in the local job directory
                                      that may run Orca.

        Returns: bool
            Whether the copy was inserted.
        """
        inserted = False
        for script_name in script_names:
            script_path = os.path.join(self.local_path, script_name)
            if os.path.isfile(script_path):
                with open(script_path, 'r') as f:
                    script = f.read()
                new_script = insert_path_file_copy_back(script=script,
                                                        input_file_name=input_filenames[self.job_adapter],
                                                        path_file_names=self.path_file_names,
                                                        destination=self._get_abs_path())
                if new_script is not None:
                    with open(script_path, 'w') as f:
                        f.write(new_script)
                    inserted = True
        if not inserted:
            logger.warning(f'Could not find the line that runs Orca on {input_filenames[self.job_adapter]} in the '
                           f'Orca submit script of server {self.server}. The NEB path files of {self.job_name} '
                           f'are only returned if the submit script copies them to the job directory itself.')
        return inserted

    def download_files(self) -> None:
        """
        Download the relevant files, and the NEB path files Orca wrote.

        Which path files Orca writes depends on how far the NEB got and on its settings, so only
        the ones found in the remote job directory are downloaded.
        """
        super().download_files()
        if self.testing or self.execution_type == 'incore' or self.server is None or self.server == 'local':
            return
        with self._open_or_borrow_ssh() as ssh:
            remote_file_names = set(ssh.list_file_names(remote_path=self.remote_path))
            for file_name in self.path_file_names:
                if file_name in remote_file_names:
                    ssh.download_file(remote_file_path=os.path.join(self.remote_path, file_name),
                                      local_file_path=os.path.join(self.local_path, file_name))

    def set_additional_file_paths(self) -> None:
        """
        Set additional file paths specific for the adapter.
        Called from set_file_paths() and extends it.
        """
        self.reactant_path = os.path.join(self.local_path, 'reactant.xyz')
        self.product_path = os.path.join(self.local_path, 'product.xyz')

    def cleanup_files(self):
        """Remove unneeded files after run."""
        files_to_remove = ['reactant.xyz', 'product.xyz', input_filenames[self.job_adapter]]
        for file_name in files_to_remove:
            file_path = os.path.join(self.local_path, file_name)
            if os.path.exists(file_path):
                os.remove(file_path)

    def process_run(self):
        """
        Process an orca-NEB run, retaining only usable post-convergence geometries.

        Missing or colliding geometries produce a failed guess with an error message.
        """
        tsg = TSGuess(method='orca_neb',
                      success=False,
                      t0=self.initial_time,
                      )
        if os.path.isfile(self.local_path_to_output_file):
            tsg.errors = parse_neb_ts_failure(self.local_path_to_output_file) or ''
            if parse_neb_ts_failure(self.local_path_to_output_file, require_finished=False) is None:
                xyz = parse_neb_ts_geometry(self.local_path_to_output_file)
                if xyz is not None and not colliding_atoms(xyz):
                    tsg.initial_xyz = xyz
                    tsg.success = True
                else:
                    tsg.errors += ('; ' if tsg.errors else '') + 'no usable post-convergence geometry'
            tsg.execution_time = self.final_time - self.initial_time
            tsg.log_path = self.local_path_to_output_file
        self.reactions[0].ts_species.append_ts_guess(tsg)

    def write_submit_script(self) -> None:
        """
        Write a submit script to execute the job.
        """
        original_job_adapter = self.job_adapter
        self.job_adapter = 'orca' # Temporarily change to 'orca' for submit script lookup
        try:
            super().write_submit_script()
        finally:
            self.job_adapter = original_job_adapter # Revert job_adapter

    def set_job_shell_file_to_upload(self) -> dict | None:
        """
        Write the server's ``orca_job`` shell file, if it has one, as ``job.sh``.

        Returns:
            dict | None: A file representation.
        """
        original_job_adapter = self.job_adapter
        self.job_adapter = 'orca'  # The NEB runs with the job shell file of every Orca job.
        try:
            return super().set_job_shell_file_to_upload()
        finally:
            self.job_adapter = original_job_adapter

    def set_input_file_memory(self) -> None:
        """
        Set the input_file_memory attribute.
        """
        super().set_input_file_memory()

    def execute_incore(self):
        """
        Execute a job incore.
        """
        self.initial_time = self.initial_time if self.initial_time else datetime.datetime.now()
        which(self.command,
              return_bool=True,
              raise_error=True,
              raise_msg=f'Please install {self.job_adapter}, see {self.url} for more information.',
              )
        self._log_job_execution()
        execute_command([f'cd {self.local_path}'] + incore_commands[self.job_adapter], executable='/bin/bash')
        self.cleanup_files()
        self.final_time = datetime.datetime.now()
        self.process_run()

    def execute_queue(self):
        """
        Execute a job to the server's queue.
        """
        self.legacy_queue_execution()


def insert_path_file_copy_back(script: str,
                               input_file_name: str,
                               path_file_names: list[str],
                               destination: str,
                               ) -> str | None:
    """
    Insert shell commands that copy the NEB path files to ``destination`` after the line that runs Orca.

    The commands run in the directory the line that runs Orca leaves the shell in, which is the
    directory Orca ran in. They copy each path file found there, and skip the copy if that
    directory is ``destination`` itself. They never fail, so a script that exits on an error
    still reaches its own clean up.

    Args:
        script (str): The content of a submit script or job shell file.
        input_file_name (str): The name of the Orca input file, e.g., ``input.in``.
        path_file_names (list[str]): The names of the files to copy.
        destination (str): The absolute directory to copy the files to.

    Returns: str | None
        The script with the copy inserted, or ``None`` if no line in it runs Orca on the input file.
    """
    orca_call = re.compile(rf'(?:^|[\s/;&|(])orca["\']?\s+["\']?{re.escape(input_file_name)}(?![\w.])')
    lines = script.splitlines(keepends=True)
    orca_line_index = None
    for i, line in enumerate(lines):
        if not line.lstrip().startswith('#') and orca_call.search(line) is not None:
            orca_line_index = i
    if orca_line_index is None:
        return None
    indent = re.match(r'[ \t]*', lines[orca_line_index]).group()
    end_index = orca_line_index
    while lines[end_index].rstrip().endswith('\\') and end_index + 1 < len(lines):
        end_index += 1  # The command that runs Orca continues on the next line.
    quoted_destination = shlex.quote(destination)
    copy_back = ['# Copy the Orca NEB path files to the job directory (added by ARC).',
                 f'if ! [ . -ef {quoted_destination} ]; then',
                 f'    for arc_neb_file in {" ".join(path_file_names)}; do',
                 f'        if [ -f "$arc_neb_file" ]; then cp -f "$arc_neb_file" {quoted_destination}/ || true; fi',
                 '    done',
                 'fi']
    if not lines[end_index].endswith('\n'):
        lines[end_index] += '\n'
    lines[end_index + 1:end_index + 1] = [f'{indent}{line}\n' for line in copy_back]
    return ''.join(lines)


register_job_adapter('orca_neb', OrcaNEBAdapter)
