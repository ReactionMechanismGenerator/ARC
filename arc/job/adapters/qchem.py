"""
An adapter for executing QChem jobs

https://www.q-chem.com/

Placeholders of the input template:
    job_type_1: 'opt', 'ts', 'sp', 'freq', 'pes_scan'.
    job_type_2: the frequency job of 'optfreq' and the rpath job of 'irc', written after the first job.
    fine: the GEOM_OPT_TOL_* lines of a fine geometry optimization, then XC_GRID 3 for a density functional.
    unrestricted: 'False' or 'True' for restricted / unrestricted.
"""

import datetime
import math
import os
import re
from typing import TYPE_CHECKING

from mako.template import Template

from arc.common import (get_angle_in_180_range,
                        get_logger,
                        is_str_float,
                        is_str_int,
                        is_xyz_linear,
                        torsions_to_scans,
                        )
from arc.imports import incore_commands, settings
from arc.job.adapter import JobAdapter
from arc.job.adapters.common import (_initialize_adapter,
                                     get_scan_trsh,
                                     is_restricted,
                                     job_has_constraints,
                                     update_input_dict_with_args,
                                     which,
                                     )
from arc.job.factory import register_job_adapter
from arc.job.input_options import capture_input_options
from arc.job.local import execute_command
from arc.job.trsh import QChemRemedies, get_user_rem_settings, read_remedies, select_qchem_remedies
from arc.level import Level, get_ess_method_spelling
from arc.species.converter import xyz_to_str

if TYPE_CHECKING:
    from arc.reaction import ARCReaction
    from arc.species import ARCSpecies


logger = get_logger()

constraint_type_dict = {2: 'stre', 3: 'bend', 4: 'tors'}  # https://manual.q-chem.com/4.4/sec-constrained_opt.html

QCHEM_MEM_TOTAL_FRACTION = 0.9

default_job_settings, global_ess_settings, input_filenames, output_filenames, servers, submit_filenames = \
    settings['default_job_settings'], settings['global_ess_settings'], settings['input_filenames'], \
    settings['output_filenames'], settings['servers'], settings['submit_filenames']


IRC_RPATH_COORDS = '0'
IRC_RPATH_DIRECTION = {'forward': '-1', 'reverse': '1'}
IRC_RPATH_MAX_CYCLES = '100'
QCHEM_SYM_IGNORE_JOB_TYPES = ('conf_opt', 'freq', 'opt', 'optfreq', 'orbitals', 'scan')
QCHEM_GEOMETRY_SECTIONS = ('$geom_opt', '$opt')
QCHEM_GEOMETRY_VARIABLE_PREFIX = 'geom_opt'
QCHEM_CONSTRAINED_OPT_DRIVER = 'optimize'

input_template = """$molecule
${molecule}
$end
$rem
   JOBTYPE       ${job_type_1}
   METHOD        ${method}
   UNRESTRICTED  ${unrestricted}
   BASIS         ${basis}${fine}${memory}${vibman}${trsh}${keywords}${block}
$end
${geom_opt}${constraint}${job_type_2}
${scan}

"""


def format_rem_lines(text: str) -> str:
    """
    Format the text of a keyword as lines of a ``$rem`` section.

    Args:
        text (str): The text, whose lines are each a ``$rem`` variable and its value.

    Returns:
        str: Each non-empty line indented and preceded by a line break.
    """
    return ''.join(f'\n   {line.strip()}' for line in str(text).splitlines() if line.strip())


def get_qchem_scan_grid(scan_res: float) -> list[float]:
    """
    Get the dihedral angles of the points of a Q-Chem torsion scan of ``tors a b c d -180 180 <scan_res>``, in the order
    in which a ``pes_scan`` job visits them: from -180 degrees up to 180 degrees in steps of ``scan_res``, both ends
    included if ``scan_res`` divides 360 degrees.

    Args:
        scan_res (float): The scan resolution in degrees.

    Returns:
        list[float]: The dihedral angles in degrees.
    """
    return [-180.0 + index * scan_res for index in range(int(math.floor(360.0 / scan_res + 1e-9)) + 1)]


def read_qchem_frozen_coordinates(text: str,
                                  number_of_atoms: int,
                                  scanned: list[int],
                                  ) -> str | None:
    """
    Read the internal coordinates that the troubleshooting of a rotor scan freezes as lines of a Q-Chem ``CONSTRAINT``
    section, see ``ics_to_scan_constraints``: each a ``stre``, ``bend`` or ``tors`` line of two, three or four distinct
    atom indices from 1 to ``number_of_atoms`` and a finite value, and no ``tors`` line a torsion about the central
    bond of the scanned torsion, which includes the scanned torsion.

    Args:
        text (str): The lines.
        number_of_atoms (int): The number of atoms of the species.
        scanned (list[int]): The 1-indexed atoms of the scanned torsion.

    Returns:
        str | None: The lines, each followed by a line break, or None if there is none or one is not such a line.
    """
    atom_counts = {constraint_type: count for count, constraint_type in constraint_type_dict.items()}
    lines = list()
    for line in str(text).splitlines():
        tokens = line.split()
        if not tokens:
            continue
        count = atom_counts.get(tokens[0])
        if count is None or len(tokens) != count + 2 or not all(is_str_int(token) for token in tokens[1:-1]) \
                or not is_str_float(tokens[-1]) or not math.isfinite(float(tokens[-1])):
            return None
        atoms = [int(token) for token in tokens[1:-1]]
        if len(set(atoms)) != count or not all(1 <= atom <= number_of_atoms for atom in atoms) \
                or count == 4 and set(atoms[1:3]) == set(scanned[1:3]):
            return None
        lines.append(' '.join(tokens) + '\n')
    return ''.join(lines) or None


def remove_geometry_settings(text: str) -> str:
    """
    Remove what only concerns the geometry optimization from the text of a keyword or block: the ``GEOM_OPT_*``
    variables of the ``$rem`` section, and the ``$geom_opt`` and ``$opt`` sections with their ``$end``.

    Args:
        text (str): The text, of ``$rem`` variables and sections that follow them.

    Returns:
        str: The text without those lines. A ``$rem`` variable that is not part of the geometry optimization, and
             every other section, are unchanged.
    """
    lines = list()
    dropping = False
    for line in str(text).splitlines():
        tokens = line.replace('=', ' = ', 1).split()
        name = tokens[0].lower() if tokens else ''
        if dropping:
            dropping = name != '$end'
        elif name in QCHEM_GEOMETRY_SECTIONS:
            dropping = True
        elif not name.startswith(QCHEM_GEOMETRY_VARIABLE_PREFIX):
            lines.append(line)
    return '\n'.join(lines) + ('\n' if str(text).endswith('\n') else '')


def merge_into_user_section(text: str, section: str, variables: list[tuple[str, str]]) -> tuple[str, bool]:
    """
    Add variables to a section that the user wrote in a keyword or block text.

    Args:
        text (str): The text.
        section (str): The name of the section, e.g. ``$geom_opt``.
        variables (list[tuple[str, str]]): The names and values to add, as lines directly after the section header.

    Returns:
        tuple[str, bool]: The text, and whether it holds the section.
    """
    header = re.compile(rf'^([ \t]*){re.escape(section)}[ \t]*$', re.IGNORECASE | re.MULTILINE)
    if header.search(text) is None:
        return text, False
    lines = ''.join(f'\n   {name} {value}' for name, value in variables)
    return header.sub(lambda match: f'{match.group(0)}{lines}', text, count=1), True


def upgrade_legacy_qchem_trsh_args(trsh_args: dict) -> QChemRemedies:
    """
    Read the remedies of a Q-Chem job whose ``args['trsh']`` holds ``$rem`` text instead of structured remedies.

    The text is the one earlier versions of ARC wrote under the ``'trsh'`` key: lines of ``GEOM_OPT_MAX_CYCLES``,
    ``SCF_ALGORITHM`` and ``MAX_SCF_CYCLES`` with their values, and ``SYM_IGNORE True``, which is read as
    ``POINT_GROUP_SYMMETRY FALSE`` (symmetry turned off in all modules, point group C1), as is
    ``POINT_GROUP_SYMMETRY FALSE`` itself. A line of any other kind, or with a value that
    is not valid, is dropped with a warning. The arguments are not modified.

    Args:
        trsh_args (dict): The ``args['trsh']`` of the job.

    Returns:
        QChemRemedies: The remedies.
    """
    text = update_input_dict_with_args(args={'trsh': trsh_args}, input_dict={'trsh': ''})['trsh']
    fields = dict()
    for line in text.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        name, values = tokens[0].upper(), tokens[1:]
        if name in ('GEOM_OPT_MAX_CYCLES', 'MAX_SCF_CYCLES') and len(values) == 1 \
                and is_str_int(values[0]) and int(values[0]) > 0:
            fields[name.lower()] = int(values[0])
        elif name == 'SCF_ALGORITHM' and len(values) == 1:
            fields['scf_algorithm'] = values[0]
        elif name == 'SYM_IGNORE' and len(values) == 1 and values[0].lower() == 'true':
            fields['ignore_symmetry'] = True
        elif name == 'POINT_GROUP_SYMMETRY' and len(values) == 1 and values[0].lower() == 'false':
            fields['ignore_symmetry'] = True
        else:
            logger.warning(f'Dropping the Q-Chem troubleshooting line "{line.strip()}", which is not a remedy ARC '
                           f'knows.')
    return QChemRemedies(**fields)


class QChemAdapter(JobAdapter):
    """
    A class for executing QChem jobs.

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
        self.job_adapter = 'qchem'
        self.execution_type = execution_type or 'queue'
        self.command = 'qchem'
        self.url = 'https://www.q-chem.com/'

        if species is None:
            raise ValueError('Cannot execute QChem without an ARCSpecies object.')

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

        The troubleshooting remedies of ``args['trsh']`` are rendered as structured ``QChemRemedies``, see
        ``read_remedies``: the ``$rem`` variables in the first ``$rem`` section, and the ``$geom_opt`` variables in
        a ``$geom_opt`` section, which is the section of the user if the user writes one, with the variables of the
        user kept. Remedies for variables that the user sets in the ``keyword`` or ``block`` arguments are not
        rendered, and neither are the ``$geom_opt`` remedies of a job with constraints or with
        ``GEOM_OPT_DRIVER OPTIMIZE``, see ``select_qchem_remedies``. Every ``$rem`` variable is on a line of its own.
        ``MEM_TOTAL`` is always written from the job memory, unless the user sets it. An ``optfreq`` job writes its
        frequency job as a second job, whose ``$rem`` section holds the variables of the optimization job that
        define the surface and the resources (the keywords and blocks of the user, the ``XC_GRID``, ``MEM_TOTAL`` and
        the SCF remedies) and not the ``JOBTYPE``, the ``GEOM_OPT_*`` variables and the ``$geom_opt`` and ``$opt``
        sections of the user, or the remedies of the geometry optimization. The constraints are written in an ``$opt``
        section, with the values of torsions in the range from -180 to 180 degrees. An ``opt``, ``conf_opt``,
        ``optfreq``, ``orbitals``, ``freq`` and ``scan`` job, of a stable species or of a transition state, has
        ``SYM_IGNORE TRUE`` in every one of its jobs, with which Q-Chem neither reorients the molecule into its
        standard orientation nor symmetrizes its geometry, so the geometries and the Hessian of the output are in
        the frame of the input geometry, and the constrained optimization of a symmetric molecule reaches the
        scanned dihedral. It is not written if the user sets ``SYM_IGNORE`` or ``POINT_GROUP_SYMMETRY``, if a
        remedy sets ``POINT_GROUP_SYMMETRY``, or, for any of these job types but ``scan``, if the species is linear
        (see ``is_species_linear``). An ``sp``, ``conf_sp`` and ``irc`` job does not have it. A ``scan`` job is a
        ``pes_scan`` job with a ``$scan`` section
        that has a ``tors`` line per torsion from -180 to 180 degrees in steps of the scan resolution; a scan of
        more than two variables, and the scan of a transition state, are not implemented. A ``pes_scan`` job ignores
        the constraints of an ``$opt`` section, so the scan of one torsion that freezes other internal coordinates
        (the ``scan_trsh`` lines of the ``keyword``, or of the ``trsh``, argument, see ``get_scan_trsh``) is a chain
        of ``opt`` jobs instead, one per point of the grid of the ``pes_scan`` job and in its order (see
        ``get_qchem_scan_grid``): the ``$opt`` section of each holds the scanned torsion at the value of its point,
        then the frozen internal coordinates, then the constraints of the job. Every job of the chain has the ``$rem``
        section of the ``pes_scan`` job with ``JOBTYPE opt`` and ``GEOM_OPT_DRIVER optimize`` (LIBOPT3 does not optimize
        with constraints), unless the user sets ``GEOM_OPT_DRIVER``, which is written with a warning if it is not
        ``optimize``, and every job but the first reads the geometry of the previous job (``$molecule read``) and its
        orbitals, with ``SCF_GUESS read`` in place of an ``SCF_GUESS`` remedy, unless the user sets ``SCF_GUESS``. A job
        of the chain is a job with constraints, see ``job_has_constraints``. Frozen internal coordinates that are not
        ``stre``, ``bend`` and ``tors`` constraints of the atoms of the species other than torsions about the central
        bond of the scanned torsion (see ``read_qchem_frozen_coordinates``) are not written, with a warning, and neither
        are frozen internal coordinates of a job that is not a scan; the scan of two torsions that freezes internal
        coordinates is not implemented. A job of a density
        functional method has ``XC_GRID 3`` (SG-3) for every job type, unless the user sets ``XC_GRID``, and a job of
        any other method has no ``XC_GRID``; ``fine`` only adds the ``GEOM_OPT_TOL_*`` tolerances. ``args`` is not
        modified. A ``freq`` job, and the frequency job of an ``optfreq`` job, has ``VIBMAN_PRINT 4``, which makes
        Q-Chem 6.1 print the mass-weighted Cartesian Hessian, unless the user sets ``VIBMAN_PRINT``. An ``irc`` job
        is a ``freq`` job followed by an ``rpath`` job, which has ``SCF_GUESS read``, ``RPATH_COORDS 0`` (the path is
        followed in mass-weighted Cartesian coordinates), ``RPATH_MAX_CYCLES 100``, and
        ``RPATH_DIRECTION`` -1 for the ``forward`` and 1 for the ``reverse`` direction, unless the user sets them.
        Q-Chem traces both directions in one ``rpath`` job, and ``RPATH_DIRECTION`` is the one it traces first. The
        output of the ``forward`` job is read for the path that Q-Chem labels FORWARD, and the output of the
        ``reverse`` job for the path that Q-Chem labels BACKWARD.
        """
        input_dict = dict()
        for key in ['fine',
                    'job_type_1',
                    'job_type_2',
                    'keywords',
                    'block',
                    'scan',
                    'constraint',
                    'trsh',
                    'memory',
                    'geom_opt',
                    'vibman',
                    ]:
            input_dict[key] = ''
        input_dict['basis'] = self.level.basis or ''
        input_dict['method'] = get_ess_method_spelling(self.level.method, 'qchem')
        input_dict['molecule'] = f'{self.charge} {self.multiplicity}\n{xyz_to_str(self.xyz)}'
        scan_trsh = get_scan_trsh(self.args)
        chain_torsion, frozen = None, None

        # In QChem the attribute is called "unrestricted", so the logic is in reverse than in other adapters
        input_dict['unrestricted'] = 'True' if not is_restricted(self) else 'False'

        user_settings = get_user_rem_settings(self.args)
        mem_total = ''
        if 'MEM_TOTAL' in user_settings:
            logger.info(f'Not writing MEM_TOTAL for job {self.job_name}, since the user sets it.')
        else:
            mem_total = f'\n   MEM_TOTAL     {self.input_file_memory}'
        input_dict['memory'] = mem_total

        vibman_print = '' if 'VIBMAN_PRINT' in user_settings else '\n   VIBMAN_PRINT  4'
        fine_grid = '\n   XC_GRID 3' if self.level.method_type == 'dft' and 'XC_GRID' not in user_settings else ''
        input_dict['fine'] = fine_grid
        # Job type specific options
        if self.job_type in ['opt', 'conf_opt', 'optfreq', 'orbitals']:
            input_dict['job_type_1'] = 'ts' if self.is_ts else 'opt'
            if self.fine:
                input_dict['fine'] = '\n   GEOM_OPT_TOL_GRADIENT 15' \
                                     '\n   GEOM_OPT_TOL_DISPLACEMENT 60' \
                                     '\n   GEOM_OPT_TOL_ENERGY 5' + fine_grid

        elif self.job_type == 'freq':
            input_dict['job_type_1'] = 'freq'
            input_dict['vibman'] = vibman_print

        elif self.job_type == 'irc':
            input_dict['job_type_1'] = 'freq'

        elif self.job_type in ['sp', 'conf_sp']:
            input_dict['job_type_1'] = 'sp'

        elif self.job_type == 'orbitals':
            input_dict['block'] = "\n   NBO       TRUE" \
                                  "\n   RUN_NBO6  TRUE" \
                                  "\n   PRINT_ORBITALS TRUE" \
                                  "\n   GUI       2"

        elif self.job_type == 'scan':
            input_dict['job_type_1'] = 'pes_scan'
            scans = list()
            if self.rotor_index is not None:
                if self.species[0].rotors_dict \
                        and self.species[0].rotors_dict[self.rotor_index]['directed_scan_type'] == 'ess':
                    scans = self.species[0].rotors_dict[self.rotor_index]['scan']
                    scans = [scans] if not isinstance(scans[0], list) else scans
            elif self.torsions is not None and len(self.torsions):
                scans = torsions_to_scans(self.torsions)
            if not scans:
                raise ValueError(f'Could not determine scan parameters for scan job {self.job_name}')
            if len(scans) > 2:
                raise NotImplementedError(f'The {self.job_adapter} job adapter scans at most two variables, '
                                          f'got {len(scans)} for scan job {self.job_name}.')
            if scan_trsh:
                if len(scans) != 1:
                    raise NotImplementedError(f'The {self.job_adapter} job adapter freezes internal coordinates only '
                                              f'in the scan of one torsion, got {len(scans)} for scan job '
                                              f'{self.job_name}.')
                frozen = read_qchem_frozen_coordinates(scan_trsh, len(self.xyz['symbols']), scans[0])
                if frozen is None:
                    logger.warning(f'Not writing the internal coordinates that the troubleshooting of a rotor scan '
                                   f'freezes to job {self.job_name}, since they are not Q-Chem constraints of the '
                                   f'atoms of the species other than torsions about the central bond of the scanned '
                                   f'torsion:\n{scan_trsh}')
                else:
                    chain_torsion = scans[0]
            if chain_torsion is None:
                input_dict['scan'] = '$scan\n' + ''.join(
                    f"tors {' '.join(str(atom_index) for atom_index in scan)} -180 180 {self.scan_res:g}\n"
                    for scan in scans) + '$end\n'
            else:
                input_dict['job_type_1'] = 'opt'
            if self.torsions is None or not len(self.torsions):
                self.torsions = torsions_to_scans(scans, direction=-1)

        if scan_trsh and self.job_type != 'scan':
            logger.warning(f'Not writing the internal coordinates that the troubleshooting of a rotor scan freezes to '
                           f'job {self.job_name}, since it is not a rotor scan.')

        constraint_lines = ''
        for constraint_tuple in self.constraints or list():
            constraint_type = constraint_type_dict[len(constraint_tuple[0])]
            constraint_atom_indices = ' '.join([str(atom_index) for atom_index in constraint_tuple[0]])
            value = get_angle_in_180_range(constraint_tuple[1], round_to=None) \
                if constraint_type == 'tors' else constraint_tuple[1]
            constraint_lines += f"{constraint_type} {constraint_atom_indices} {value:.2f}\n"
        if self.constraints:
            input_dict['constraint'] = '$opt\nCONSTRAINT\n' + constraint_lines + 'ENDCONSTRAINT\n$end\n'

        args_without_trsh = {key: value for key, value in self.args.items() if key not in ('trsh', 'keyword')}
        input_dict = update_input_dict_with_args(args=args_without_trsh, input_dict=input_dict)
        user_keywords = self.args.get('keyword') or dict()
        input_dict['keywords'] = ''.join(format_rem_lines(text) for key, text in user_keywords.items()
                                         if key != 'scan_trsh')

        freq_keywords = remove_geometry_settings(input_dict['keywords'])
        freq_block = remove_geometry_settings(input_dict['block'])
        remedies = read_remedies(self.args.get('trsh'), QChemRemedies, upgrade_legacy_qchem_trsh_args)
        rem_variables, geom_opt_variables, suppressed = select_qchem_remedies(
            remedies, user_settings, has_constraints=job_has_constraints(self.job_type, self.constraints, self.args))
        for description in suppressed:
            logger.warning(f'Not applying the troubleshooting remedy {description}, to job {self.job_name}.')
        sym_ignore = ''
        if self.job_type in QCHEM_SYM_IGNORE_JOB_TYPES:
            if 'SYM_IGNORE' in user_settings or 'POINT_GROUP_SYMMETRY' in user_settings \
                    or any(name == 'POINT_GROUP_SYMMETRY' for name, _ in rem_variables):
                logger.info(f'Not writing SYM_IGNORE for job {self.job_name}, since the symmetry is set.')
            elif self.job_type != 'scan' and self.is_species_linear():
                logger.info(f'Not writing SYM_IGNORE for job {self.job_name}, since the species is linear.')
            else:
                sym_ignore = '\n   SYM_IGNORE    TRUE'
        driver = ''
        if chain_torsion is not None:
            user_driver = user_settings.get('GEOM_OPT_DRIVER')
            if user_driver is None:
                driver = f'\n   GEOM_OPT_DRIVER {QCHEM_CONSTRAINED_OPT_DRIVER}'
            elif user_driver != QCHEM_CONSTRAINED_OPT_DRIVER.upper():
                logger.warning(f'Not writing GEOM_OPT_DRIVER {QCHEM_CONSTRAINED_OPT_DRIVER} for job {self.job_name}, '
                               f'since the user sets GEOM_OPT_DRIVER {user_driver}.')
        trsh_prefix = input_dict['trsh']
        input_dict['trsh'] += sym_ignore + driver
        for name, value in rem_variables:
            input_dict['trsh'] += f'\n   {name} {value}'
        if geom_opt_variables:
            merged = False
            for key in ('keywords', 'block'):
                input_dict[key], merged = merge_into_user_section(input_dict[key], '$geom_opt', geom_opt_variables)
                if merged:
                    break
            if not merged:
                input_dict['geom_opt'] = '$geom_opt\n' + ''.join(f'   {name} {value}\n'
                                                                for name, value in geom_opt_variables) + '$end\n'

        if self.job_type in ('optfreq', 'irc'):
            freq_variables = ''.join(f'\n   {name} {value}' for name, value in rem_variables
                                     if name not in ('GEOM_OPT_MAX_CYCLES', 'SCF_GUESS'))
            scf_guess = '' if 'SCF_GUESS' in user_settings else '\n   SCF_GUESS     read'
            if self.job_type == 'optfreq':
                second_job_type, second_job_options = 'freq', vibman_print
            else:
                if self.irc_direction not in IRC_RPATH_DIRECTION:
                    raise ValueError(f'The irc_direction of IRC job {self.job_name} must be "forward" or "reverse", '
                                     f'got {self.irc_direction}.')
                second_job_type = 'rpath'
                rpath_variables = (('RPATH_COORDS', IRC_RPATH_COORDS),
                                   ('RPATH_DIRECTION', IRC_RPATH_DIRECTION[self.irc_direction]),
                                   ('RPATH_MAX_CYCLES', IRC_RPATH_MAX_CYCLES))
                second_job_options = ''.join(f'\n   {name} {value}' for name, value in rpath_variables
                                             if name not in user_settings)
            input_dict['job_type_2'] = f"\n\n@@@\n$molecule\nread\n$end\n$rem" \
                                       f"\n   JOBTYPE       {second_job_type}" \
                                       f"\n   METHOD        {input_dict['method']}" \
                                       f"\n   UNRESTRICTED  {input_dict['unrestricted']}" \
                                       f"\n   BASIS         {self.level.basis}{fine_grid}{scf_guess}{mem_total}" \
                                       f"{second_job_options}{sym_ignore}{freq_variables}{freq_keywords}" \
                                       f"{freq_block}\n$end\n"

        if chain_torsion is None:
            content = Template(input_template).render(**input_dict)
        else:
            scf_guess = '' if 'SCF_GUESS' in user_settings else '\n   SCF_GUESS     read'
            later_trsh = trsh_prefix + sym_ignore + driver + scf_guess + ''.join(
                f'\n   {name} {value}' for name, value in rem_variables if name != 'SCF_GUESS')
            atoms = ' '.join(str(atom_index) for atom_index in chain_torsion)
            jobs = list()
            for index, value in enumerate(get_qchem_scan_grid(self.scan_res)):
                job_dict = dict(input_dict,
                                constraint=f'$opt\nCONSTRAINT\ntors {atoms} {value:.2f}\n{frozen}{constraint_lines}'
                                           f'ENDCONSTRAINT\n$end\n')
                if index:
                    job_dict.update(molecule='read', trsh=later_trsh)
                jobs.append(Template(input_template).render(**job_dict).strip() + '\n')
            content = '\n@@@\n\n'.join(jobs)
        capture_input_options(self, content)
        with open(os.path.join(self.local_path, input_filenames[self.job_adapter]), 'w') as f:
            f.write(content)

    def is_species_linear(self) -> bool:
        """
        Determine whether the species of the job is linear. The molecular graph of a species that is not a transition
        state decides (``Molecule.is_linear``: a diatomic, a molecule of double bonds only, or a chain of alternating
        single and triple bonds), whatever its geometry. A transition state, and a species without a molecular graph,
        is linear if its geometry is (``is_xyz_linear``: two atoms, or every angle of three atoms that are consecutive
        in the geometry within 0.1 degrees of 180 or of 0 degrees).

        Returns:
            bool: Whether the species is linear.
        """
        species = self.species[0] if self.species else None
        if species is not None and not self.is_ts and species.mol is not None:
            return species.mol.is_linear()
        return bool(is_xyz_linear(self.xyz))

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
            # 2.3. checkfile
            self.files_to_download.append(self.get_file_property_dictionary(file_name='orbitals.fchk'))

    def set_additional_file_paths(self) -> None:
        """
        Set additional file paths specific for the adapter.
        Called from set_file_paths() and extends it.
        """
        pass

    def set_input_file_memory(self) -> None:
        """
        Set the input_file_memory attribute: the ``MEM_TOTAL`` in MB, a fraction of the job memory.
        """
        self.input_file_memory = int(QCHEM_MEM_TOTAL_FRACTION * self.job_memory_gb * 1024)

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


register_job_adapter('qchem', QChemAdapter)
