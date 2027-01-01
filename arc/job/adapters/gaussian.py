"""
An adapter for executing Gaussian jobs

https://gaussian.com/
"""

import datetime
import math
import os
import re
from typing import TYPE_CHECKING

from mako.template import Template

from arc.common import get_logger, get_memory_headroom_fraction, torsions_to_scans
from arc.imports import incore_commands, settings
from arc.job.adapter import JobAdapter, constraint_type_dict
from arc.job.adapters.common import (_initialize_adapter,
                                     adopted_reference_is_unrestricted,
                                     is_restricted,
                                     species_may_read_previous_orbitals,
                                     update_input_dict_with_args,
                                     which,
                                     combine_parameters
                                     )
from arc.job.factory import register_job_adapter
from arc.job.local import execute_command
from arc.job.trsh import (GAUSSIAN_CARTESIAN_JOB_TYPES,
                          GAUSSIAN_CC_METHOD_PATTERN,
                          GAUSSIAN_OPT_JOB_TYPES,
                          gaussian_method_has_analytic_hessian,
                          get_gaussian_cc_maxcyc_target,
                          prioritize_opt_methods,
                          split_gaussian_maxcyc_options,
                          )
from arc.level import Level
from arc.species.converter import xyz_to_str

if TYPE_CHECKING:
    from arc.reaction import ARCReaction
    from arc.species import ARCSpecies


logger = get_logger()

default_job_settings, gaussian_memory_headroom_fractions, global_ess_settings, input_filenames, \
    output_filenames, servers, submit_filenames = \
    settings['default_job_settings'], settings['gaussian_memory_headroom_fractions'], settings['global_ess_settings'], \
    settings['input_filenames'], settings['output_filenames'], settings['servers'], settings['submit_filenames']

# Gaussian should not consume the entire scheduler allocation. ARC reserves a
# fixed fraction of the submit-script memory for non-Gaussian overhead such as
# the scheduler, runtime, scratch bookkeeping, and Gaussian allocations outside
# the explicit %mem budget. On a Gaussian memory allocation failure, ARC steps down
# gaussian_memory_headroom_fractions (see settings.py) while holding the queue
# reservation constant.
GAUSSIAN_MEMORY_HEADROOM_FRACTION = gaussian_memory_headroom_fractions[0]

STABILITY_KEYWORD = 'stable=(rext,noopt)'


# job_type_1: '' for sp, irc, or composite methods, 'opt=calcfc', 'opt=(calcfc,ts,noeigen)',
# job_type_2: '' or 'freq iop(7/33=1)' (cannot be combined with CBS-QB3)
#             'scf=(tight,direct) int=finegrid irc=(rcfc,forward,maxpoints=100,stepsize=10) geom=check' for irc f
#             'scf=(tight,direct) int=finegrid irc=(rcfc,reverse,maxpoints=100,stepsize=10) geom=check' for irc r
# scan: '\nD 3 1 5 8 S 36 10.000000' (with the line break)
# restricted: '' or 'u' for restricted / unrestricted
# `iop(2/9=2000)` makes Gaussian print the geometry in the input orientation even for molecules with more
#   than 50 atoms (important so it matches the hessian, and so that Arkane can parse the geometry)
input_template = """${checkfile}
%%mem=${memory}mb
%%NProcShared=${cpus}

#P ${job_type_1} ${restricted}${method}${slash_1}${basis}${slash_2}${auxiliary_basis} ${job_type_2} ${fine} IOp(2/9=2000) ${keywords} ${dispersion} ${trsh}

${label}

${charge} ${multiplicity}
${xyz}${scan}${scan_trsh}${block}


"""


def get_gaussian_basis(basis: str) -> str:
    """
    Get the name that Gaussian uses for a basis set, e.g., ``def2tzvp`` for ``def2-TZVP``.

    Args:
        basis (str): The basis set name.

    Returns:
        str: The Gaussian basis set name.
    """
    return re.sub('def2-', 'def2', basis.lower())


def set_cc_maxcyc(method: str, cycles: int) -> str:
    """
    Set ``MaxCyc=N`` in the option list of an iterative coupled-cluster, QCI, Brueckner or CI method.

    Any ``MaxCyc`` option the method already carries (``maxcyc``, ``maxcycle`` or ``maxcycles``, in any letter
    case, with any value) is replaced by a single ``maxcyc=`` at the end of the option list. Its value is the
    larger of the existing limit and the requested one. The other options keep their order.

    Args:
        method (str): The method name, e.g. ``'ccsd(t)'``, ``'uccsd'`` or ``'qcisd(t)'``.
        cycles (int): The iteration limit.

    Returns:
        str: The method with the limit among its options, e.g. ``'ccsd(t,maxcyc=100)'``. A method that is
             not a CCSD, CCD, QCISD, BD, CISD or CID variant is returned unchanged.
    """
    match = re.fullmatch(GAUSSIAN_CC_METHOD_PATTERN, method, re.IGNORECASE)
    if match is None:
        return method
    options, user_limit = split_gaussian_maxcyc_options((match.group('options') or '').split(','))
    return f"{match.group('name')}({','.join(options + [f'maxcyc={max(cycles, user_limit or 0)}'])})"


def replace_quadratic_scf_with_use_l506(trsh: str) -> str:
    """
    Replace a quadratic-convergence SCF request in a route fragment by ``use=L506``.

    The ``qc`` and ``xqc`` options are removed from each ``scf=(...)`` group and from a bare ``scf=qc``, in any
    letter case, the other options of the group are kept, and a group left empty is dropped.

    Args:
        trsh (str): The route fragment of the troubleshooting keywords.

    Returns:
        str: The fragment, with ``use=L506`` appended if a quadratic SCF request was removed.
    """
    removed = False

    def strip_quadratic(match: re.Match) -> str:
        nonlocal removed
        options = [option.strip() for option in (match.group(1) or match.group(2)).split(',') if option.strip()]
        kept = [option for option in options if option.lower() not in ('qc', 'xqc')]
        if len(kept) == len(options):
            return match.group(0)
        removed = True
        return f"scf=({','.join(kept)})" if kept else ''

    stripped = re.sub(r'scf=\(([^)]*)\)|scf=(\w+)', strip_quadratic, trsh, flags=re.IGNORECASE)
    if not removed:
        return trsh
    stripped = re.sub(r'\s{2,}', ' ', stripped).strip()
    return stripped if 'use=l506' in stripped.lower() else f'{stripped} use=L506'.strip()


def needs_broken_symmetry_guess(species: ARCSpecies, restricted: bool) -> bool:
    """
    Check whether a Gaussian job of this species starts from a broken-symmetry guess (``guess=mix``).

    Two kinds of species do: a singlet declared with more than one radical center, and a species
    whose wavefunction-stability verdict ARC acts on, which ``adopted_reference_is_unrestricted``
    defines. Gaussian's default guess has identical alpha and beta orbitals, and an unrestricted
    SCF started from it converges to the restricted solution, so the broken-symmetry solution is
    reached only from a guess that mixes the frontier orbitals. A restricted route, with no ``u``
    prefix on its method, has no broken-symmetry solution to reach, so it never carries the guess.

    In a multi-species input the decision is made per species, against that species' own route.

    Args:
        species (ARCSpecies): The species the job runs.
        restricted (bool): Whether the route written for this species is restricted, as ``is_restricted`` decides.

    Returns:
        bool: Whether the route carries ``guess=mix``.
    """
    if restricted:
        return False
    if species.multiplicity == 1 and species.number_of_radicals is not None and species.number_of_radicals > 1:
        return True
    return adopted_reference_is_unrestricted(species)


class GaussianAdapter(JobAdapter):
    """
    A class for executing Gaussian jobs.

    Args:
        project (str): The project's name. Used for setting the remote path.
        project_directory (str): The path to the local project directory.
        job_type (list, str): The job's type, validated against ``JobTypeEnum``. If it's a list, pipe.py will be called.
        args (dict, optional): Methods (including troubleshooting) to be used in input files.
                               Keys are either 'keyword', 'block', or 'trsh', values are dictionaries with values
                               to be used either as keywords or as blocks in the respective software input file.
                               If 'trsh' is specified, an action might be taken instead of appending a keyword or a
                               block to the input file (e.g., change server or change scan resolution).
        bath_gas (str, optional): A bath gas. Currently only used in OneDMin to calculate L-J parameters. Allowed values
                                  are: ``'He'``, ``'Ne'``, ``'Ar'``, ``'Kr'``, ``'H2'``, ``'N2'``, or ``'O2'``.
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
        xyz (dict | list[dict], optional): The 3D coordinates to use. If not give, species.get_xyz() will be used.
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
                 xyz: dict | list[dict] | None = None,
                 ):

        self.incore_capacity = 1
        self.job_adapter = 'gaussian'
        self.execution_type = execution_type or 'queue'
        self.command = ['g16', 'g09', 'g03']
        self.url = 'https://gaussian.com/'

        if species is None:
            raise ValueError('Cannot execute Gaussian without an ARCSpecies object.')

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
        if isinstance(self.level, Level) and self.level.basis is not None:
            self.level.basis = get_gaussian_basis(self.level.basis)

        if self.checkfile is None and species_may_read_previous_orbitals(self.species[0]):
            if os.path.isfile(os.path.join(self.local_path, self.check_file_name)):
                self.checkfile = self.readable_checkfile(os.path.join(self.local_path, self.check_file_name))
            elif self.species[0].checkfile is not None:
                self.checkfile = self.readable_checkfile(self.species[0].checkfile)

    def write_input_file(self) -> None:
        """
        Write the input file to execute the job on the server.
        """
        input_dict = dict()
        for key in ['block',
                    'dispersion',
                    'fine',
                    'job_type_1',
                    'job_type_2',
                    'keywords',
                    'restricted',
                    'scan',
                    'slash_1',
                    'slash_2',
                    'trsh'
                    ]:
            input_dict[key] = ''
        update_input_dict_with_args(args=self.args, input_dict=input_dict)
        input_dict['auxiliary_basis'] = self.level.auxiliary_basis or ''
        input_dict['basis'] = self.level.basis or ''
        input_dict['charge'] = self.charge
        input_dict['checkfile'] = '%chk=check.chk'
        input_dict['cpus'] = self.cpu_cores
        input_dict['label'] = self.species_label
        input_dict['memory'] = self.input_file_memory
        input_dict['method'] = self.level.method
        input_dict['multiplicity'] = self.multiplicity
        input_dict['scan_trsh'] = self.args['keyword']['scan_trsh'] if 'scan_trsh' in self.args['keyword'] else ''
        acc2e_requested = 'Acc2E=14' in input_dict['trsh']
        integral_algorithm = 'Acc2E=14' if acc2e_requested else 'Acc2E=12'
        input_dict['trsh'] = input_dict['trsh'].replace('int=(Acc2E=14)', '') if acc2e_requested else input_dict['trsh']
        grid_remedy = next((m for m in (self.ess_trsh_methods or []) if m.startswith('int=grid=')), None)
        integration_grid = grid_remedy.split('int=grid=', 1)[1] if grid_remedy else 'ultrafine'
        input_dict['trsh'] = re.sub(r'\s*int=grid=\S+', '', input_dict['trsh']) if grid_remedy else input_dict['trsh']
        input_dict['xyz'] = [xyz_to_str(xyz) for xyz in self.xyz] if self.run_multi_species else xyz_to_str(self.xyz)

        if self.level.basis is not None:
            input_dict['slash_1'] = '/'
            if self.level.auxiliary_basis is not None:
                input_dict['slash_2'] = '/'

        if self.level.method_type in ['semiempirical', 'force_field']:
            self.checkfile = None

        if self.level.dispersion is not None:
            input_dict['dispersion'] = self.level.dispersion

        is_ro_method = self.level.method[:2] == 'ro'
        if not is_ro_method and 'no_xqc' not in self.ess_trsh_methods \
                and not('no_xqc' in list(self.args['trsh'].values())) and 'qc' in input_dict['trsh']:
            # xqc will do qc (quadratic convergence) if the job fails w/o it, so use it by default.
            # replace qc with xqc if it's not already there
            input_dict['trsh'] = input_dict['trsh'].replace('qc', 'xqc')

        if self.level.method == 'cbs-qb3-paraskevas':
            # convert cbs-qb3-paraskevas to cbs-qb3
            self.level.method = 'cbs-qb3'

        analytic_hessian = gaussian_method_has_analytic_hessian(self.level.method, self.level.method_type)

        cc_cycles = [int(method.split('=')[1]) for method in self.ess_trsh_methods or list()
                     if method.startswith('cc_maxcyc=')]
        cc_target = get_gaussian_cc_maxcyc_target(self.level.method) if cc_cycles else None
        if cc_target == 'method':
            input_dict['method'] = set_cc_maxcyc(self.level.method, max(cc_cycles))
        elif cc_target is not None:
            input_dict['trsh'] = f"{input_dict['trsh']} {cc_target}=(maxcyc={max(cc_cycles)})".strip()

        # Job type specific options
        max_c = 100
        if 'trsh' in self.args and 'trsh' in self.args['trsh']:
            for item in self.args['trsh']['trsh']:
                match = re.search(r'maxcycle=(\d+)', item)
                if match:
                    max_c = int(match.group(1))
                    break

        if self.job_type in GAUSSIAN_CARTESIAN_JOB_TYPES:
            keywords = ['ts', 'calcfc', 'noeigentest', f'maxcycle={max_c}'] if self.is_ts else ['calcfc']
            if not analytic_hessian:
                # There are no analytical 2nd derivatives (FC) for this method.
                keywords = ['ts', 'noeigentest', f'maxcycle={max_c}'] if self.is_ts else []
                if self.is_ts:
                    logger.warning(f'The transition state optimization of {self.species_label} uses '
                                   f'{self.level.method}, which has no analytic Hessian. The search starts from an '
                                   f'estimated Hessian.')
            if self.fine:
                tight_keyword = [] if 'no_tight' in self.ess_trsh_methods else ['tight']
                if self.level.method_type in ['dft', 'composite']:
                    # Note that the Acc2E argument is not available in Gaussian03
                    input_dict['fine'] = f'integral=(grid={integration_grid}, {integral_algorithm})'
                    # input_dict['trsh'] may have scf=(...) in it, so we need to add the tight and direct keywords to it
                    scf_start = input_dict['trsh'].find('scf=(')
                    scf_end = input_dict['trsh'].find(')', scf_start)
                    scf_fine_content = 'tight,direct'
                    if scf_start != -1 and scf_end != -1:
                        scf_content = input_dict['trsh'][scf_start + 5:scf_end]
                        scf_fine_content += ',' + scf_content
                        # Remove ')' if it's the last character in the scf content
                        if scf_fine_content == ')':
                            scf_fine_content = scf_fine_content[:-1]
                        input_dict['trsh'] = input_dict['trsh'][:scf_start + 4] + '(' + scf_fine_content + ')' + input_dict['trsh'][scf_end + 1:]
                    else:
                        if input_dict['trsh']:
                            input_dict['trsh'] += ' '
                        input_dict['trsh'] += 'scf=(tight,direct)'
                if self.is_ts:
                    keywords.extend([*tight_keyword, 'maxstep=5'])
                else:
                    keywords.extend([*tight_keyword, 'maxstep=5', f'maxcycle={max_c}'])
            input_dict['job_type_1'] = "opt" if not keywords or self.level.method_type not in ['dft', 'composite', 'wavefunction']\
                else f"opt=({', '.join(key for key in keywords)})"

        elif self.job_type == 'freq':
            input_dict['job_type_2'] = f'freq IOp(7/33=1) scf=(tight, direct) integral=(grid={integration_grid}, {integral_algorithm})'

        elif self.job_type == 'optfreq':
            input_dict['job_type_2'] = 'freq IOp(7/33=1)'

        elif self.job_type in ['sp', 'conf_sp']:
            input_dict['job_type_1'] = f'integral=(grid={integration_grid}, {integral_algorithm})'
            if input_dict['trsh']:
                input_dict['trsh'] += ' '
            input_dict['trsh'] += 'scf=(tight, direct)'

        elif self.job_type == 'stability':
            input_dict['job_type_1'] = f'{STABILITY_KEYWORD} ' \
                                       f'integral=(grid={integration_grid}, {integral_algorithm})'
            if input_dict['trsh']:
                input_dict['trsh'] += ' '
            input_dict['trsh'] += 'scf=(tight, direct)'

        elif self.job_type == 'scan':
            scans, scans_strings = list(), list()
            if self.rotor_index is not None and self.species[0].rotors_dict:
                scans = self.species[0].rotors_dict[self.rotor_index]['scan']
            elif len(self.torsions):
                scans = torsions_to_scans(self.torsions)
            else:
                raise ValueError(f'Could not determine scan parameters for scan job {self.job_name}')
            scans = [scans] if not isinstance(scans[0], list) else scans
            for scan_indices in scans:
                scans_strings.append(' '.join([str(atom_index) for atom_index in scan_indices]))
            if self.torsions is None or not len(self.torsions):
                self.torsions = torsions_to_scans(scans, direction=-1)

            ts = 'ts, ' if self.is_ts else ''
            force_constants = 'calcfc, ' if analytic_hessian else ''
            input_dict['job_type_1'] = f'opt=({ts}modredundant, {force_constants}noeigentest, maxStep=5)' \
                                       f'integral=(grid={integration_grid}, {integral_algorithm})'
            if input_dict['trsh']:
                input_dict['trsh'] += ' '
            input_dict['trsh'] += 'scf=(tight, direct)'
            input_dict['scan'] = '\n\n' if not input_dict['scan'] else input_dict['scan']
            for scan in scans_strings:
                input_dict['scan'] += f'D {scan} S {int(360 / self.scan_res)} {self.scan_res:.1f}\n'

        elif self.job_type == 'irc':
            if self.fine:
                # Note that the Acc2E argument is not available in Gaussian03
                input_dict['fine'] = f'integral=(grid={integration_grid}, {integral_algorithm})'
                # We need to add scf=(direct) to the trsh argument
                # But we to check if it's already there, and
                if 'direct' not in input_dict['trsh']:
                    scf_start = input_dict['trsh'].find('scf=(')
                    scf_end = input_dict['trsh'].find(')', scf_start)
                    scf_fine_content = 'direct'
                    if scf_start != -1 and scf_end != -1:
                        scf_content = input_dict['trsh'][scf_start + 5:scf_end]
                        scf_fine_content += ',' + scf_content
                        # Remove ')' if it's the last character in the scf content
                        if scf_fine_content == ')':
                            scf_fine_content = scf_fine_content[:-1]
                        input_dict['trsh'] = input_dict['trsh'][:scf_start + 4] + '(' + scf_fine_content + ')' + input_dict['trsh'][scf_end + 1:]
                    else:
                        if input_dict['trsh']:
                            input_dict['trsh'] += ' '
                        input_dict['trsh'] += 'scf=(direct)'
                
            force_constants = 'CalcAll' if analytic_hessian else 'CalcFC, GradientOnly'
            input_dict['job_type_1'] = f'irc=({force_constants}, {self.irc_direction}, maxpoints=50, stepsize=7)'

        if (acc2e_requested or grid_remedy) \
                and not any('integral=' in input_dict[key] for key in ['fine', 'job_type_1', 'job_type_2']):
            grid_part = f'grid={integration_grid}, ' if grid_remedy else ''
            input_dict['fine'] = f'integral=({grid_part}{integral_algorithm})'
            if self.job_type == 'directed_scan':
                input_dict['keywords'], input_dict['fine'] = merge_integral_remedies(
                    keywords=input_dict['keywords'],
                    grid=integration_grid if grid_remedy else None,
                    accuracy=integral_algorithm if acc2e_requested else None)

        for constraint_tuple in self.constraints:
            constraint_type = constraint_type_dict[len(constraint_tuple[0])]
            constraint_atom_indices = ' '.join([str(atom_index) for atom_index in constraint_tuple[0]])
            input_dict['scan'] = '\n\n' if not input_dict['scan'] else input_dict['scan']
            input_dict['scan'] += f"{constraint_type} {constraint_atom_indices} ={constraint_tuple[1]:.2f} B\n" \
                                  f"{constraint_type} {constraint_atom_indices} F\n"

        if self.level.solvation_method is not None:
            input_dict['job_type_1'] += f' SCRF=({self.level.solvation_method}, Solvent={self.level.solvent})'

        restricted_flags = is_restricted(self)
        restricted_list = ["" if flag else 'u' for flag in ([restricted_flags]
                           if isinstance(restricted_flags, bool) else restricted_flags)]

        shared_guess = ''
        if self.species[0].number_of_atoms > 1:
            if 'guess=INDO' in input_dict['trsh']:
                shared_guess = 'guess=INDO'
                input_dict['trsh'] = input_dict['trsh'].replace('guess=INDO', '')
            elif self.checkfile is not None and os.path.isfile(self.checkfile):
                shared_guess = 'guess=read'
        mix_guess_flags = [not shared_guess and spc.number_of_atoms > 1
                           and needs_broken_symmetry_guess(spc, restricted=restricted_list[index] == '')
                           for index, spc in enumerate(self.species if self.run_multi_species else self.species[:1])]
        if shared_guess:
            input_dict['job_type_1'] = f"{input_dict['job_type_1']} {shared_guess}".strip()

        # Fix OPT
        terms_opt = [r'opt=\((.*?)\)', r'opt=(\w+)']
        trsh_field, trsh_opt_parameters = combine_parameters({'trsh': input_dict['trsh']}, terms_opt)
        input_dict['trsh'] = trsh_field['trsh']
        input_dict, other_opt_parameters = combine_parameters(input_dict, terms_opt)
        if trsh_opt_parameters or other_opt_parameters:
            if not analytic_hessian:
                kept_trsh_parameters = prioritize_opt_methods(trsh_opt_parameters, analytic_hessian=False)
                dropped_parameters = [p for p in trsh_opt_parameters if p not in kept_trsh_parameters]
                if dropped_parameters:
                    logger.debug(f'Dropped the Hessian options {dropped_parameters} of the {self.level.method} '
                                 f'{self.job_type} job of {self.species_label}, which has no analytic Hessian.')
                trsh_opt_parameters = kept_trsh_parameters
            parameters_opt = prioritize_opt_methods(sorted(set(trsh_opt_parameters) | set(other_opt_parameters)))
            bare_opt_removed = re.sub(r'(?<!\S)opt(?!\S)', '', input_dict['job_type_1']).strip()
            if parameters_opt:
                input_dict['job_type_1'] = f"opt=({','.join(parameters_opt)}) {bare_opt_removed}"
            elif self.job_type in GAUSSIAN_OPT_JOB_TYPES:
                input_dict['job_type_1'] = f'opt {bare_opt_removed}'.strip()
            else:
                input_dict['job_type_1'] = bare_opt_removed

        #Fix SCF
        # This may be redundant due to additional fixes in the above code
        terms = [r'scf=\((.*?)\)', r'scf=(\w+)']
        input_dict, parameters = combine_parameters(input_dict, terms)
        if parameters:
            input_dict['trsh'] += f" scf=({','.join(parameters)})"

        # Fix IRC
        terms_irc = [r'irc=\((.*?)\)', r'irc=(\w+)']
        trsh_field, trsh_irc_parameters = combine_parameters({'trsh': input_dict['trsh']}, terms_irc)
        input_dict['trsh'] = trsh_field['trsh']
        if not analytic_hessian:
            trsh_irc_parameters = [parameter for parameter in trsh_irc_parameters if parameter != 'LQA']
        input_dict, other_irc_parameters = combine_parameters(input_dict, terms_irc)
        parameters_irc = sorted(set(trsh_irc_parameters) | set(other_irc_parameters))
        if parameters_irc:
            input_dict['job_type_1'] = f"irc=({','.join(parameters_irc)}) {input_dict['job_type_1']}"
        
        # Remove double spaces
        input_dict['job_type_1'] = input_dict['job_type_1'].replace('  ', ' ')
        
        input_file = ''
        input_dict_origin = input_dict.copy()

        with open(os.path.join(self.local_path, input_filenames[self.job_adapter]), 'w') as f:
            if not self.run_multi_species:
                if is_ro_method and self.species[0].multiplicity > 1:
                    input_dict['trsh'] = replace_quadratic_scf_with_use_l506(input_dict_origin['trsh'])
                input_dict['restricted'] = restricted_list[0]
                if mix_guess_flags[0]:
                    input_dict['job_type_1'] = f"{input_dict['job_type_1']} guess=mix".strip()
                f.write(Template(input_template).render(**input_dict))
            else:
                for index, spc in enumerate(self.species):
                    input_dict['charge'] = input_dict_origin['charge'][index]
                    input_dict['label'] = input_dict_origin['label'][index]
                    input_dict['multiplicity'] = input_dict_origin['multiplicity'][index]
                    input_dict['xyz'] = input_dict_origin['xyz'][index]
                    input_dict['restricted'] = restricted_list[index]
                    input_dict['trsh'] = replace_quadratic_scf_with_use_l506(input_dict_origin['trsh']) \
                        if is_ro_method and spc.multiplicity > 1 else input_dict_origin['trsh']
                    input_dict['job_type_1'] = f"{input_dict_origin['job_type_1']} guess=mix".strip() \
                        if mix_guess_flags[index] else input_dict_origin['job_type_1']
                    input_file += Template(input_template).render(**input_dict)
                    if index < len(self.species) - 1:
                        input_file += '\n--link1--\n'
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
        # 1.3. checkfile
        if self.checkfile is not None and os.path.isfile(self.checkfile):
            self.files_to_upload.append(self.get_file_property_dictionary(file_name='check.chk',
                                                                          local=self.checkfile))
        # 1.4. HDF5 file
        if self.iterate_by and os.path.isfile(os.path.join(self.local_path, 'data.hdf5')):
            self.files_to_upload.append(self.get_file_property_dictionary(file_name='data.hdf5'))
        # 1.5 job.sh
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
            self.files_to_download.append(self.get_file_property_dictionary(file_name='check.chk'))

    def set_additional_file_paths(self) -> None:
        """
        Set additional file paths specific for the adapter.
        Called from set_file_paths() and extends it.
        """
        pass

    def set_input_file_memory(self) -> None:
        """
        Set the input_file_memory attribute.
        """
        # Gaussian's %mem is the total memory budget for the process. ARC keeps
        # scheduler memory in MiB and intentionally gives Gaussian only part of
        # that total so the queue allocation retains headroom. This matters most
        # on capped nodes: e.g., a human "10 GB" node is only ~9.31 GiB, and if
        # ARC already requests ~95% of a node, passing the entire allocation to
        # %mem leaves too little room for runtime overhead and can trigger galloc.
        submit_script_memory_mib = self.submit_script_memory_mib or math.ceil(self.job_memory_gb * 1024)
        headroom_fraction = get_memory_headroom_fraction(self.ess_trsh_methods)
        self.input_file_memory = max(1, math.floor(submit_script_memory_mib * headroom_fraction))

    def execute_incore(self):
        """
        Execute a job incore.
        """
        binary = which(self.command,
                       return_bool=False,
                       raise_error=True,
                       raise_msg=f'Please install {self.job_adapter}, see {self.url} for more information.',
                       )
        binary_name = os.path.basename(binary)
        self._log_job_execution()
        commands = [cmd.replace('g16', binary_name) for cmd in incore_commands[self.job_adapter]]
        execute_command(commands)

    def execute_queue(self):
        """
        Execute a job to the server's queue.
        """
        self.legacy_queue_execution()


def merge_integral_remedies(keywords: str,
                            grid: str | None = None,
                            accuracy: str | None = None,
                            ) -> tuple[str, str]:
    """
    Merge the integration grid and integral accuracy remedies with the ``integral`` keyword given by the user.

    A remedy replaces the option of the same kind that the user gave, and all other options of the user are kept.
    The accuracy is ``Acc2E=12`` if neither a remedy nor the user sets it.

    Args:
        keywords (str): The route keywords given by the user.
        grid (str, optional): The grid of the grid remedy, e.g., ``300590``.
        accuracy (str, optional): The option of the accuracy remedy, e.g., ``Acc2E=14``.

    Returns:
        tuple[str, str]: The user's keywords without an ``integral`` keyword, and the merged ``integral`` keyword.
    """
    terms = [r'(?i)\bint(?:egral)?=?\((.*?)\)', r'(?i)\bint(?:egral)?=([\w=-]+)']
    remaining, options = combine_parameters({'keywords': keywords}, terms)
    if grid is not None:
        named_grid = r'(?i)grid=.*|(coarse|sg1|fine|ultrafine|superfine|pass0)(grid)?'
        options = [f'grid={grid}'] + [option for option in options if not re.fullmatch(named_grid, option)]
    if accuracy is not None or not any(option.lower().startswith('acc2e=') for option in options):
        options = [option for option in options if not option.lower().startswith('acc2e=')] + [accuracy or 'Acc2E=12']
    return remaining['keywords'], f"integral=({', '.join(options)})"


register_job_adapter('gaussian', GaussianAdapter)
