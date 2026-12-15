#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.adapters.qchem module
"""

import copy
import itertools
import math
import os
import shutil
import tempfile
import unittest

from arc.common import read_yaml_file, save_yaml_file
from arc.job.adapters.qchem import (QChemAdapter,
                                    get_qchem_scan_grid,
                                    read_qchem_frozen_coordinates,
                                    remove_geometry_settings,
                                    upgrade_legacy_qchem_trsh_args,
                                    )
from arc.job.factory import job_factory
from arc.job.trsh import REMEDIES_KEY, QChemRemedies, QChemTroubleshooter, TrshContext, get_user_rem_settings
from arc.level import Level
from arc.settings.settings import input_filenames
from arc.species import ARCSpecies

MEMORY_ONLY_LINE = '\n   MEM_TOTAL     12902'
MEMORY_LINE = '\n   XC_GRID 3' + MEMORY_ONLY_LINE
SYM_IGNORE_LINE = '\n   SYM_IGNORE    TRUE'

RUNGS = {1: QChemRemedies(geom_opt_max_cycles=200),
         2: QChemRemedies(scf_algorithm='DIIS_GDM', max_scf_cycles=200),
         3: QChemRemedies(scf_algorithm='DIIS_GDM', max_scf_cycles=200, scf_guess='SAP', incdft=False, thresh=14),
         }

RUNG_LINES = {1: '\n   GEOM_OPT_MAX_CYCLES 200',
              2: '\n   SCF_ALGORITHM DIIS_GDM\n   MAX_SCF_CYCLES 200',
              3: '\n   SCF_ALGORITHM DIIS_GDM\n   MAX_SCF_CYCLES 200\n   SCF_GUESS SAP\n   INCDFT FALSE\n   THRESH 14',
              }

LEGACY_REMEDIES = {1: QChemRemedies(geom_opt_max_cycles=250),
                   2: QChemRemedies(scf_algorithm='DIIS_GDM', max_scf_cycles=1000),
                   3: QChemRemedies(scf_algorithm='DIIS_GDM', max_scf_cycles=250, ignore_symmetry=True),
                   }

LEGACY_TEXT = {1: '\n   GEOM_OPT_MAX_CYCLES 250',
               2: '\n   SCF_ALGORITHM DIIS_GDM\n   MAX_SCF_CYCLES 1000',
               3: '\n   SCF_ALGORITHM DIIS_GDM\n   MAX_SCF_CYCLES 250\n   SYM_IGNORE     True',
               }

PLAIN_INPUT = """$molecule
0 3
O       0.00000000    0.00000000    1.00000000
$end
$rem
   JOBTYPE       opt
   METHOD        wb97x-d
   UNRESTRICTED  True
   BASIS         def2tzvp{}
$end



"""

WATER_XYZ = ['O 0.0 0.0 0.1173', 'H 0.0 0.7572 -0.4692', 'H 0.0 -0.7572 -0.4692']
CO2_XYZ = ['C 0.0 0.0 0.0', 'O 0.0 0.0 1.16', 'O 0.0 0.0 -1.16']
HCCH_XYZ = ['C 0.0 0.0 0.0', 'C 0.0 0.0 1.20', 'H 0.0 0.0 -1.06', 'H 0.0 0.0 2.26']
HCCH_BENT_XYZ = ['C 0.31000000 -0.17000000 0.23000000', 'C 1.25140321 0.07508076 0.93263463',
                 'H -0.53493105 -0.39669469 -0.36858252', 'H 2.07585868 0.30829814 1.55672023']
OH_XYZ = ['O 0.31000000 -0.17000000 0.23000000', 'H 1.07096759 0.02810695 0.79796299']
CH3OH_XYZ = ['C 0.65668324 -0.03944071 0.00239320', 'O -0.74456071 0.13025265 -0.00214804',
             'H 1.01336027 -0.56916322 -0.88831238', 'H 1.00754504 -0.57159471 0.89392848',
             'H 1.09903672 0.95612772 0.00524898', 'H -1.15949459 -0.73268233 0.00656897']


class TestQChemAdapter(unittest.TestCase):
    """
    Contains unit tests for the rendering of troubleshooting remedies by the QChemAdapter class
    """

    def make_job(self, args=None, job_type='opt', fine=False, xyz=None, multiplicity=3, method='wb97xd',
                 is_ts=False, level=None, **kwargs) -> QChemAdapter:
        """
        Make a Q-Chem job of one triplet oxygen atom, or of the given geometry, in its own scratch directory,
        at the given level, or at the method with the def2tzvp basis.
        """
        project_directory = tempfile.mkdtemp(prefix='arc_test_qchem_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        return QChemAdapter(execution_type='queue',
                            job_type=job_type,
                            fine=fine,
                            level=level or Level(method=method, basis='def2tzvp'),
                            project='test',
                            project_directory=project_directory,
                            species=[ARCSpecies(label='spc1',
                                                xyz='\n'.join(xyz) if isinstance(xyz, list) else xyz or 'O 0 0 1',
                                                multiplicity=multiplicity, is_ts=is_ts)],
                            testing=True,
                            args=args,
                            **kwargs)

    @staticmethod
    def render(job: QChemAdapter) -> str:
        """
        Write the input file of a job and read it back.
        """
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return f.read()

    def test_an_input_without_remedies(self):
        """Test the input of a job with no remedies, for both an empty and an absent trsh argument"""
        self.assertEqual(self.render(self.make_job()), PLAIN_INPUT.format(MEMORY_LINE + SYM_IGNORE_LINE))
        self.assertEqual(self.render(self.make_job(args={'trsh': {}})),
                         PLAIN_INPUT.format(MEMORY_LINE + SYM_IGNORE_LINE))

    def test_the_memory_is_always_written_from_the_job_memory(self):
        """Test that MEM_TOTAL is 90% of the job memory in MB, for every job type"""
        for job_type in ('opt', 'freq', 'sp', 'conf_opt', 'optfreq'):
            with self.subTest(job_type=job_type):
                self.assertIn('\n   MEM_TOTAL     12902\n', self.render(self.make_job(job_type=job_type)))
        self.assertIn('\n   MEM_TOTAL     18432\n', self.render(self.make_job(job_memory_gb=20)))

    def test_a_user_memory_wins_and_is_not_duplicated(self):
        """Test that MEM_TOTAL is not written if the user sets it, in any spelling"""
        for text in ('\n   MEM_TOTAL 5000', '\n   mem_total 5000', '\n   MEM_TOTAL=5000'):
            with self.subTest(text=text):
                content = self.render(self.make_job(args={'keyword': {'user': text}}))
                self.assertEqual(content.upper().count('MEM_TOTAL'), 1)
                self.assertIn('5000', content)

    def test_each_rung_renders_its_lines_inside_the_first_rem_section(self):
        """Test that the remedy lines follow the memory and the fine block and precede the end of the $rem section"""
        for rung, remedies in RUNGS.items():
            with self.subTest(rung=rung):
                content = self.render(self.make_job(args={'trsh': remedies.as_trsh_keyword()}, fine=True))
                fine_lines = '\n   GEOM_OPT_TOL_GRADIENT 15\n   GEOM_OPT_TOL_DISPLACEMENT 60\n' \
                             '   GEOM_OPT_TOL_ENERGY 5'
                self.assertIn(f'   BASIS         def2tzvp{fine_lines}{MEMORY_LINE}{SYM_IGNORE_LINE}{RUNG_LINES[rung]}'
                              f'\n$end\n',
                              content)
                self.assertEqual(content.count('$end'), 3 if rung == 1 else 2)

    def test_the_legacy_symmetry_remedy_is_rendered_as_the_point_group_symmetry_variable(self):
        """Test that ignoring the symmetry renders POINT_GROUP_SYMMETRY FALSE and never SYM_IGNORE"""
        content = self.render(self.make_job(args={'trsh': LEGACY_REMEDIES[3].as_trsh_keyword()}))
        self.assertIn('\n   POINT_GROUP_SYMMETRY FALSE\n', content)
        self.assertNotIn('SYM_IGNORE', content)

    def test_the_geom_opt_section_follows_the_rem_section(self):
        """Test that the Hessian and coordinate remedies are written in a $geom_opt section, in the restart order"""
        remedies = QChemRemedies(geom_opt_max_cycles=200, geom_opt_initial_hessian='EXACT',
                                 geom_opt_recompute_hessian_cycles=5, geom_opt_coordinates='CARTESIAN')
        content = self.render(self.make_job(args={'trsh': remedies.as_trsh_keyword()}))
        self.assertIn(f'   BASIS         def2tzvp{MEMORY_LINE}{SYM_IGNORE_LINE}\n   GEOM_OPT_MAX_CYCLES 200\n$end\n'
                      '$geom_opt\n   MAXITER 200\n   INITIAL_HESSIAN EXACT\n   RECOMPUTE_HESSIAN RECOMPUTE\n'
                      '   RECOMPUTE_HESSIAN_CYCLES 5\n   COORDINATES CARTESIAN\n$end\n', content)
        self.assertEqual(content.count('$geom_opt'), 1)

    def test_no_geom_opt_section_is_written_without_geometry_remedies(self):
        """Test that the plain and the SCF-only inputs have no $geom_opt section"""
        for remedies in (QChemRemedies(), RUNGS[2], RUNGS[3]):
            self.assertNotIn('$geom_opt', self.render(self.make_job(args={'trsh': remedies.as_trsh_keyword()})))

    def test_the_geom_opt_section_is_not_written_for_a_job_with_constraints(self):
        """Test that the $geom_opt remedies are skipped, with a warning, for a job with constraints"""
        remedies = QChemRemedies(geom_opt_max_cycles=200, geom_opt_initial_hessian='EXACT',
                                 geom_opt_recompute_hessian_cycles=5)
        job = self.make_job(args={'trsh': remedies.as_trsh_keyword()}, xyz=WATER_XYZ, multiplicity=1,
                            constraints=[([1, 2], 1.0)])
        with self.assertLogs('arc', level='WARNING') as logs:
            content = self.render(job)
        self.assertNotIn('$geom_opt', content)
        self.assertIn('\n   GEOM_OPT_MAX_CYCLES 200\n', content)
        self.assertEqual(len(logs.records), 4)
        self.assertIn('constraints', logs.records[0].getMessage())

    def test_the_geom_opt_remedies_are_merged_into_the_section_of_the_user(self):
        """Test that the remedies are added to the $geom_opt section of the user, whose variables win, and that no
        second section is written"""
        remedies = QChemRemedies(geom_opt_max_cycles=200, geom_opt_initial_hessian='EXACT',
                                 geom_opt_coordinates='CARTESIAN')
        for arg_type, prefix in (('block', '$end\n'), ('keyword', '$end\n')):
            with self.subTest(arg_type=arg_type):
                user = f'{prefix}$geom_opt\n   COORDINATES REDUNDANT\n   PRINT_LEVEL 10'
                job = self.make_job(args={'trsh': remedies.as_trsh_keyword(), arg_type: {'user': user}})
                with self.assertLogs('arc', level='WARNING') as logs:
                    content = self.render(job)
                self.assertEqual(content.count('$geom_opt'), 1)
                self.assertIn('$geom_opt\n   MAXITER 200\n   INITIAL_HESSIAN EXACT\n', content)
                self.assertEqual(content.count('COORDINATES'), 1)
                self.assertIn('COORDINATES REDUNDANT', content)
                self.assertIn('PRINT_LEVEL 10', content)
                self.assertEqual(len(logs.records), 1)
                self.assertIn('COORDINATES CARTESIAN', logs.records[0].getMessage())

    def test_the_geom_opt_remedies_are_not_written_for_the_optimize_driver(self):
        """Test that the $geom_opt remedies are skipped, with a warning, if the user sets GEOM_OPT_DRIVER OPTIMIZE"""
        remedies = QChemRemedies(geom_opt_max_cycles=200, geom_opt_initial_hessian='EXACT')
        job = self.make_job(args={'trsh': remedies.as_trsh_keyword(), 'keyword': {'user': 'GEOM_OPT_DRIVER OPTIMIZE'}})
        with self.assertLogs('arc', level='WARNING') as logs:
            content = self.render(job)
        self.assertNotIn('$geom_opt', content)
        self.assertIn('\n   GEOM_OPT_MAX_CYCLES 200\n', content)
        self.assertEqual(len(logs.records), 2)
        self.assertIn('GEOM_OPT_DRIVER', logs.records[0].getMessage())

    def test_a_user_cycle_limit_suppresses_the_maxiter_remedy(self):
        """Test that MAXITER is not written if the user sets GEOM_OPT_MAX_CYCLES"""
        job = self.make_job(args={'trsh': RUNGS[1].as_trsh_keyword(), 'keyword': {'user': 'GEOM_OPT_MAX_CYCLES 80'}})
        with self.assertLogs('arc', level='WARNING'):
            content = self.render(job)
        self.assertNotIn('MAXITER', content)
        self.assertNotIn('$geom_opt', content)
        self.assertEqual(content.count('GEOM_OPT_MAX_CYCLES'), 1)

    def test_the_sap_guess_is_not_written_if_the_user_sets_the_scf_code(self):
        """Test that SCF_GUESS SAP, which needs GEN_SCFMAN, is skipped, with a warning, if the user sets it"""
        job = self.make_job(args={'trsh': RUNGS[3].as_trsh_keyword(), 'keyword': {'user': '\n   GEN_SCFMAN FALSE'}})
        with self.assertLogs('arc', level='WARNING') as logs:
            content = self.render(job)
        self.assertNotIn('SAP', content)
        self.assertIn('GEN_SCFMAN', logs.records[0].getMessage())
        self.assertIn('\n   THRESH 14', content)

    def test_the_remedies_are_rendered_for_every_job_type(self):
        """Test that the remedies reach the first $rem section of the job types that write one"""
        for job_type in ('opt', 'freq', 'sp', 'conf_opt'):
            with self.subTest(job_type=job_type):
                content = self.render(self.make_job(args={'trsh': RUNGS[2].as_trsh_keyword()}, job_type=job_type))
                self.assertIn(RUNG_LINES[2] + '\n$end\n', content)

    def test_an_optfreq_job_writes_its_frequency_job(self):
        """Test that the second job of an optfreq job is written, with the SCF remedies and the memory but not the
        optimization remedies, nor a guess that would not read the orbitals"""
        remedies = QChemRemedies(geom_opt_max_cycles=200, scf_algorithm='DIIS_GDM', max_scf_cycles=200,
                                 scf_guess='SAP', thresh=14)
        content = self.render(self.make_job(args={'trsh': remedies.as_trsh_keyword()}, job_type='optfreq'))
        first, second = content.split('@@@')
        self.assertIn('JOBTYPE       opt', first)
        self.assertIn('GEOM_OPT_MAX_CYCLES 200', first)
        self.assertIn('SCF_GUESS SAP', first)
        self.assertIn('JOBTYPE       freq', second)
        self.assertIn('SCF_GUESS     read', second)
        self.assertEqual(second.count('SCF_GUESS'), 1)
        self.assertNotIn('GEOM_OPT_MAX_CYCLES', second)
        for line in ('MEM_TOTAL     12902', 'SCF_ALGORITHM DIIS_GDM', 'MAX_SCF_CYCLES 200', 'THRESH 14'):
            self.assertIn(line, second)
        self.assertIn('$molecule\nread\n$end', second)

    def test_an_optfreq_job_without_remedies_writes_its_frequency_job(self):
        """Test that the frequency job is written even if there are no remedies"""
        content = self.render(self.make_job(job_type='optfreq'))
        self.assertEqual(content.count('@@@'), 1)
        self.assertEqual(content.count('JOBTYPE       freq'), 1)

    def test_the_frequency_job_of_an_optfreq_job_has_the_surface_and_the_resources_of_the_optimization(self):
        """Test that the second job carries the keywords and blocks of the user, the fine grid, the user MEM_TOTAL
        and the SCF remedies, and not the variables of the geometry optimization"""
        remedies = QChemRemedies(geom_opt_max_cycles=200, geom_opt_initial_hessian='EXACT', scf_algorithm='DIIS_GDM',
                                 max_scf_cycles=200, thresh=14)
        args = {'trsh': remedies.as_trsh_keyword(),
                'keyword': {'dispersion': 'DFT_D D3_BJ', 'memory': 'MEM_TOTAL 4000'},
                'block': {'grid': 'XC_GRID 2\n$end\n$solvent\n   DIELECTRIC 78.4'}}
        content = self.render(self.make_job(args=args, job_type='optfreq', fine=True))
        first, second = content.split('@@@')
        for line in ('DFT_D D3_BJ', 'MEM_TOTAL 4000', 'XC_GRID 2', '$solvent', 'DIELECTRIC 78.4',
                     'SCF_ALGORITHM DIIS_GDM', 'MAX_SCF_CYCLES 200', 'THRESH 14'):
            self.assertIn(line, first)
            self.assertIn(line, second)
        self.assertEqual(first.count('XC_GRID'), 1)
        self.assertEqual(second.count('XC_GRID'), 1)
        self.assertEqual(second.count('MEM_TOTAL'), 1)
        for name in ('GEOM_OPT', 'MAXITER', 'INITIAL_HESSIAN', '$geom_opt'):
            self.assertNotIn(name, second)
        self.assertIn('JOBTYPE       freq', second)
        self.assertIn('SCF_GUESS     read', second)
        self.assertTrue(second.rstrip().endswith('$end'))

    def test_every_density_functional_job_has_the_sg3_grid(self):
        """Test that XC_GRID 3 is written for every job type of a density functional, with and without fine, in both
        jobs of an optfreq job, and that fine only adds the tolerances of the geometry optimization"""
        for job_type in ('opt', 'conf_opt', 'freq', 'optfreq', 'sp', 'conf_sp'):
            for fine in (False, True):
                with self.subTest(job_type=job_type, fine=fine):
                    content = self.render(self.make_job(job_type=job_type, fine=fine))
                    for part in content.split('@@@'):
                        self.assertEqual(part.count('XC_GRID'), 1)
                        self.assertIn('\n   XC_GRID 3\n', part)
                    self.assertEqual('GEOM_OPT_TOL_GRADIENT' in content.split('@@@')[0],
                                     fine and job_type in ('opt', 'conf_opt', 'optfreq'))
        content = self.render(self.make_job(is_ts=True))
        self.assertIn('\n   JOBTYPE       ts\n', content)
        self.assertIn('\n   XC_GRID 3\n', content)
        xyz = ['C 1.9346 -0.1288 -0.0002', 'C 0.5566 0.5267 0.0002', 'C -0.5566 -0.5267 0.0002',
               'C -1.9346 0.1288 -0.0001']
        content = self.render(self.make_job(job_type='scan', xyz=xyz, multiplicity=1, torsions=[[0, 1, 2, 3]]))
        self.assertIn('\n   XC_GRID 3\n', content)

    def test_a_job_that_is_not_a_density_functional_has_no_grid(self):
        """Test that no job of a wave function method has XC_GRID, whatever its job type"""
        for method in ('hf', 'mp2', 'ccsd(t)'):
            for job_type in ('opt', 'freq', 'optfreq', 'sp'):
                with self.subTest(method=method, job_type=job_type):
                    self.assertNotIn('XC_GRID', self.render(self.make_job(method=method, job_type=job_type,
                                                                           fine=True)))

    def test_a_user_grid_wins_in_every_job_of_an_optfreq_job(self):
        """Test that the XC_GRID of the user is the only one in both jobs, in the keyword and in the block"""
        for arg_type in ('keyword', 'block'):
            with self.subTest(arg_type=arg_type):
                content = self.render(self.make_job(job_type='optfreq', args={arg_type: {'user': 'XC_GRID 1'}}))
                for part in content.split('@@@'):
                    self.assertEqual(part.count('XC_GRID'), 1)
                    self.assertIn('XC_GRID 1', part)

    def test_the_fine_grid_is_in_the_frequency_job_of_an_optfreq_job(self):
        """Test that the fine DFT grid is in both jobs, and the tolerances of the optimization are in the first"""
        content = self.render(self.make_job(job_type='optfreq', fine=True))
        first, second = content.split('@@@')
        self.assertIn('XC_GRID 3', first)
        self.assertIn('XC_GRID 3', second)
        self.assertIn('GEOM_OPT_TOL_GRADIENT 15', first)
        self.assertNotIn('GEOM_OPT_TOL', second)

    def test_the_frequency_job_leaves_out_what_only_concerns_the_geometry_optimization(self):
        """Test that the GEOM_OPT variables and the $geom_opt and $opt sections of the user are in the first job
        only, while the other variables and sections of the user are in both"""
        block = ('GEOM_OPT_COORDINATES 0\n$end\n$geom_opt\n   PRINT_LEVEL 10\n$end\n$opt\nCONSTRAINT\n'
                 'stre 1 2 1.0\nENDCONSTRAINT\n$end\n$solvent\n   DIELECTRIC 78.4')
        args = {'keyword': {'cycles': 'GEOM_OPT_MAX_CYCLES 80', 'dispersion': 'DFT_D D3_BJ',
                            'tol': 'geom_opt_tol_energy=9'},
                'block': {'user': block}}
        content = self.render(self.make_job(args=args, job_type='optfreq'))
        first, second = content.split('@@@')
        for text in ('GEOM_OPT_MAX_CYCLES 80', 'geom_opt_tol_energy=9', 'GEOM_OPT_COORDINATES 0', '$geom_opt',
                     'PRINT_LEVEL 10', '$opt', 'CONSTRAINT'):
            self.assertIn(text, first)
            self.assertNotIn(text, second)
        for text in ('DFT_D D3_BJ', '$solvent', 'DIELECTRIC 78.4'):
            self.assertIn(text, first)
            self.assertIn(text, second)
        self.assertEqual(second.count('$end'), 3)
        self.assertTrue(second.rstrip().endswith('DIELECTRIC 78.4\n$end'))

    def test_the_geometry_settings_are_removed_from_a_text(self):
        """Test the removal of the GEOM_OPT variables and of the sections of the geometry optimization"""
        self.assertEqual(remove_geometry_settings('A 1\nGEOM_OPT_MAX_CYCLES 5\nB=2\n'), 'A 1\nB=2\n')
        self.assertEqual(remove_geometry_settings('A 1\n$end\n$geom_opt\nX 1\n'), 'A 1\n$end\n')
        self.assertEqual(remove_geometry_settings('A 1\n$end\n$opt\nCONSTRAINT\n$end\n$other\nC 3\n'),
                         'A 1\n$end\n$other\nC 3\n')
        self.assertEqual(remove_geometry_settings(''), '')
        self.assertEqual(remove_geometry_settings('GEOMETRY_X 1'), 'GEOMETRY_X 1')

    def test_a_scan_job_is_a_pes_scan_with_a_scan_section(self):
        """Test that a torsion scan is JOBTYPE pes_scan with a tors line over the full range in the scan resolution,
        with atoms numbered from one"""
        xyz = self.gauche_xyz(180.0)
        job = self.make_job(job_type='scan', xyz=xyz, multiplicity=1, torsions=[[0, 1, 2, 3]])
        content = self.render(job)
        self.assertIn('\n   JOBTYPE       pes_scan\n', content)
        self.assertNotIn('JOBTYPE       opt', content)
        self.assertEqual(content.count('$scan'), 1)
        self.assertIn(f'\n$scan\ntors 1 2 3 4 -180 180 {job.scan_res:g}\n$end\n', content)
        self.assertEqual(content.count('$end'), 3)
        self.assertEqual(divmod(360, job.scan_res)[1], 0)

    @staticmethod
    def gauche_xyz(dihedral: float) -> list[str]:
        """
        Get the xyz of four atoms whose first torsion has a given dihedral in degrees, by the ARC convention.
        """
        phi = math.radians(dihedral)
        return ['C 1.0 0.0 0.0', 'C 0.0 0.0 0.0', 'C 0.0 0.0 1.5', f'C {math.cos(phi):.6f} {math.sin(phi):.6f} 1.5']

    def test_the_scan_grid_is_closed_whatever_the_dihedral_of_the_geometry(self):
        """Test that the grid of a scan is from -180 to 180 degrees in steps of the scan resolution, which Arkane
        needs to read the raw log, whatever the dihedral of the geometry"""
        for scan_res, dihedral in ((20, 50.0), (20, 60.0), (15, -179.9996), (8, 90.0), (8, -75.5)):
            xyz = self.gauche_xyz(dihedral)
            job = self.make_job(job_type='scan', xyz=xyz, multiplicity=1, torsions=[[0, 1, 2, 3]],
                                args={'trsh': {'scan_res': scan_res}})
            with self.subTest(scan_res=scan_res, dihedral=dihedral):
                self.assertIn(f'\n$scan\ntors 1 2 3 4 -180 180 {scan_res}\n$end\n', self.render(job))

    def test_a_scan_ignores_the_symmetry_of_the_molecule(self):
        """Test that a scan writes SYM_IGNORE TRUE once, and that the SYM_IGNORE of the user is not overridden,
        whether it is a keyword or a block"""
        xyz = self.gauche_xyz(50.0)
        content = self.render(self.make_job(job_type='scan', xyz=xyz, multiplicity=1, torsions=[[0, 1, 2, 3]]))
        self.assertEqual(content.count('SYM_IGNORE'), 1)
        self.assertIn('\n   SYM_IGNORE    TRUE', content.split('$end')[1])
        for arg_type, setting in itertools.product(('keyword', 'block'),
                                                   ('SYM_IGNORE FALSE', 'POINT_GROUP_SYMMETRY TRUE')):
            with self.subTest(arg_type=arg_type, setting=setting):
                content = self.render(self.make_job(job_type='scan', xyz=xyz, multiplicity=1,
                                                    torsions=[[0, 1, 2, 3]], args={arg_type: {'1': setting}}))
                self.assertEqual(content.count('SYM_IGNORE') + content.count('POINT_GROUP_SYMMETRY'), 1)
                self.assertIn(setting, content)
        content = self.render(self.make_job(job_type='scan', xyz=xyz, multiplicity=1, torsions=[[0, 1, 2, 3]],
                                            args={'trsh': QChemRemedies(ignore_symmetry=True).as_trsh_keyword()}))
        self.assertNotIn('SYM_IGNORE', content)
        self.assertEqual(content.count('POINT_GROUP_SYMMETRY FALSE'), 1)

    def test_every_job_that_optimizes_or_computes_a_hessian_ignores_the_symmetry(self):
        """Test that SYM_IGNORE TRUE is written once in every job of an opt, conf_opt, optfreq, orbitals and freq job,
        of a stable species and of a transition state, and in no job of an sp, conf_sp and irc job"""
        for job_type, is_ts in itertools.product(('opt', 'conf_opt', 'optfreq', 'orbitals', 'freq'), (False, True)):
            with self.subTest(job_type=job_type, is_ts=is_ts):
                parts = self.render(self.make_job(job_type=job_type, is_ts=is_ts)).split('@@@')
                self.assertEqual(len(parts), 2 if job_type == 'optfreq' else 1)
                for part in parts:
                    self.assertEqual(part.count('\n   SYM_IGNORE    TRUE\n'), 1)
        for job_type, kwargs in (('sp', dict()), ('conf_sp', dict()),
                                 ('irc', dict(irc_direction='forward', is_ts=True))):
            with self.subTest(job_type=job_type):
                self.assertNotIn('SYM_IGNORE', self.render(self.make_job(job_type=job_type, **kwargs)))

    def test_a_linear_species_does_not_ignore_the_symmetry(self):
        """Test that no job of an opt, conf_opt, optfreq, orbitals and freq job of CO2, HCCH (also bent by 1.5
        degrees), and OH has SYM_IGNORE, since its molecular graph is linear, and that every job of CH3OH has it"""
        for job_type in ('opt', 'conf_opt', 'optfreq', 'orbitals', 'freq'):
            for label, xyz, multiplicity in (('CO2', CO2_XYZ, 1), ('HCCH', HCCH_XYZ, 1),
                                             ('bent HCCH', HCCH_BENT_XYZ, 1), ('OH', OH_XYZ, 2)):
                with self.subTest(job_type=job_type, species=label):
                    job = self.make_job(job_type=job_type, xyz=xyz, multiplicity=multiplicity)
                    self.assertTrue(job.is_species_linear())
                    self.assertNotIn('SYM_IGNORE', self.render(job))
            with self.subTest(job_type=job_type, species='CH3OH'):
                job = self.make_job(job_type=job_type, xyz=CH3OH_XYZ, multiplicity=1)
                self.assertFalse(job.is_species_linear())
                parts = self.render(job).split('@@@')
                self.assertEqual(len(parts), 2 if job_type == 'optfreq' else 1)
                for part in parts:
                    self.assertEqual(part.count('\n   SYM_IGNORE    TRUE\n'), 1)

    def test_the_geometry_decides_the_linearity_without_a_molecular_graph(self):
        """Test that the geometry decides whether a transition state, and a species without a molecular graph, is
        linear: HCCH on an axis is, and HCCH bent by 1.5 degrees is not"""
        for xyz, linear in ((HCCH_XYZ, True), (HCCH_BENT_XYZ, False)):
            for is_ts in (False, True):
                with self.subTest(linear=linear, is_ts=is_ts):
                    job = self.make_job(job_type='freq', xyz=xyz, multiplicity=1, is_ts=is_ts)
                    if not is_ts:
                        job.species[0].mol = None
                    self.assertEqual(job.is_species_linear(), linear)
                    content = self.render(job)
                    if linear:
                        self.assertNotIn('SYM_IGNORE', content)
                    else:
                        self.assertIn('\n   SYM_IGNORE    TRUE\n', content)

    def test_a_scan_of_a_linear_species_ignores_the_symmetry(self):
        """Test that a scan of a species whose molecular graph is linear writes SYM_IGNORE TRUE once"""
        job = self.make_job(job_type='scan', xyz=HCCH_BENT_XYZ, multiplicity=1, torsions=[[2, 0, 1, 3]])
        self.assertTrue(job.is_species_linear())
        content = self.render(job)
        self.assertEqual(content.count('SYM_IGNORE'), 1)
        self.assertIn('\n   SYM_IGNORE    TRUE\n', content)

    def test_a_symmetry_setting_of_the_user_or_of_a_remedy_is_not_overridden(self):
        """Test that SYM_IGNORE is not written in any job of an opt, optfreq and freq job if the user sets
        SYM_IGNORE or POINT_GROUP_SYMMETRY, as a keyword or a block, or if a remedy sets POINT_GROUP_SYMMETRY"""
        for job_type, arg_type, setting in itertools.product(('opt', 'optfreq', 'freq'), ('keyword', 'block'),
                                                             ('SYM_IGNORE FALSE', 'POINT_GROUP_SYMMETRY TRUE')):
            with self.subTest(job_type=job_type, arg_type=arg_type, setting=setting):
                content = self.render(self.make_job(job_type=job_type, args={arg_type: {'1': setting}}))
                for part in content.split('@@@'):
                    self.assertEqual(part.count('SYM_IGNORE') + part.count('POINT_GROUP_SYMMETRY'), 1)
                    self.assertIn(setting, part)
        for job_type in ('opt', 'optfreq', 'freq'):
            with self.subTest(job_type=job_type, remedy='ignore_symmetry'):
                content = self.render(self.make_job(
                    job_type=job_type, args={'trsh': QChemRemedies(ignore_symmetry=True).as_trsh_keyword()}))
                self.assertNotIn('SYM_IGNORE', content)
                for part in content.split('@@@'):
                    self.assertEqual(part.count('\n   POINT_GROUP_SYMMETRY FALSE\n'), 1)

    def test_the_rem_section_of_each_job_type(self):
        """Test the exact $rem sections of an opt, a TS opt, a freq, an optfreq and an IRC job"""
        head = '$rem\n   JOBTYPE       {}\n   METHOD        wb97x-d\n   UNRESTRICTED  True\n   BASIS         def2tzvp\n'
        cases = (('opt', False, dict(), [head.format('opt') + '   XC_GRID 3\n   MEM_TOTAL     12902\n'
                                                               '   SYM_IGNORE    TRUE\n$end']),
                 ('opt', True, dict(), [head.format('ts') + '   XC_GRID 3\n   MEM_TOTAL     12902\n'
                                                             '   SYM_IGNORE    TRUE\n$end']),
                 ('freq', False, dict(), [head.format('freq') + '   XC_GRID 3\n   MEM_TOTAL     12902\n'
                                                                 '   VIBMAN_PRINT  4\n   SYM_IGNORE    TRUE\n$end']),
                 ('optfreq', False, dict(), [head.format('opt') + '   XC_GRID 3\n   MEM_TOTAL     12902\n'
                                                                   '   SYM_IGNORE    TRUE\n$end',
                                             head.format('freq') + '   XC_GRID 3\n   SCF_GUESS     read\n'
                                                                    '   MEM_TOTAL     12902\n   VIBMAN_PRINT  4\n'
                                                                    '   SYM_IGNORE    TRUE\n$end']),
                 ('irc', True, dict(irc_direction='forward'),
                  [head.format('freq') + '   XC_GRID 3\n   MEM_TOTAL     12902\n$end',
                   head.format('rpath') + '   XC_GRID 3\n   SCF_GUESS     read\n   MEM_TOTAL     12902\n'
                                          '   RPATH_COORDS 0\n   RPATH_DIRECTION -1\n   RPATH_MAX_CYCLES 100\n$end']))
        for job_type, is_ts, kwargs, expected in cases:
            with self.subTest(job_type=job_type, is_ts=is_ts):
                content = self.render(self.make_job(job_type=job_type, is_ts=is_ts, **kwargs))
                rem_sections = ['$rem' + part.split('$rem', 1)[1].split('$end', 1)[0] + '$end'
                                for part in content.split('@@@')]
                self.assertEqual(rem_sections, expected)

    def test_a_scan_of_two_torsions_has_a_line_for_each(self):
        """Test the scan section of two torsions and of a scan resolution set by troubleshooting"""
        xyz = ['C 1.9346 -0.1288 -0.0002', 'C 0.5566 0.5267 0.0002', 'C -0.5566 -0.5267 0.0002',
               'C -1.9346 0.1288 -0.0001', 'C -3.0 1.0 0.5']
        job = self.make_job(job_type='scan', xyz=xyz, multiplicity=1, torsions=[[0, 1, 2, 3], [1, 2, 3, 4]],
                            args={'trsh': {'scan_res': 15}})
        content = self.render(job)
        self.assertEqual(job.scan_res, 15)
        self.assertEqual(content.count('\ntors '), 2)
        self.assertRegex(content, r'\$scan\ntors 1 2 3 4 -?[\d.]+ -?[\d.]+ 15\n'
                                  r'tors 2 3 4 5 -?[\d.]+ -?[\d.]+ 15\n\$end')

    def test_a_scan_of_more_than_two_torsions_is_not_implemented(self):
        """Test that Q-Chem, which scans at most two variables, refuses a scan of three torsions"""
        xyz = ['C 1.9346 -0.1288 -0.0002', 'C 0.5566 0.5267 0.0002', 'C -0.5566 -0.5267 0.0002',
               'C -1.9346 0.1288 -0.0001', 'C -3.0 1.0 0.5', 'C -4.0 1.0 1.0']
        with self.assertRaisesRegex(NotImplementedError, 'at most two variables, got 3'):
            self.make_job(job_type='scan', xyz=xyz, multiplicity=1,
                          torsions=[[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]])

    def test_a_scan_of_a_transition_state_is_not_implemented(self):
        """Test that the pes_scan job of Q-Chem, which minimizes under constraints, is refused for a transition
        state, and that the same scan of a stable species is not"""
        xyz = ['C 1.9346 -0.1288 -0.0002', 'C 0.5566 0.5267 0.0002', 'C -0.5566 -0.5267 0.0002',
               'C -1.9346 0.1288 -0.0001']
        with self.assertRaisesRegex(NotImplementedError, 'does not scan a transition state'):
            self.make_job(job_type='scan', xyz=xyz, multiplicity=1, torsions=[[0, 1, 2, 3]], is_ts=True)
        self.make_job(job_type='scan', xyz=xyz, multiplicity=1, torsions=[[0, 1, 2, 3]])

    def test_a_scan_job_without_a_torsion_raises(self):
        """Test that a scan job that has no torsion cannot write its input"""
        with self.assertRaisesRegex(ValueError, 'Could not determine scan parameters'):
            self.make_job(job_type='scan', xyz=WATER_XYZ, multiplicity=1)

    def test_other_jobs_have_no_scan_section(self):
        """Test that no other job type writes a $scan section"""
        for job_type in ('opt', 'optfreq', 'freq', 'sp', 'conf_opt'):
            with self.subTest(job_type=job_type):
                self.assertNotIn('$scan', self.render(self.make_job(job_type=job_type)))

    def test_a_user_scf_guess_is_not_overridden_in_the_frequency_job(self):
        """Test that the frequency job does not write SCF_GUESS read in addition to the guess of the user"""
        content = self.render(self.make_job(job_type='optfreq', args={'keyword': {'user': 'SCF_GUESS GWH'}}))
        first, second = content.split('@@@')
        self.assertEqual(second.count('SCF_GUESS'), 1)
        self.assertIn('SCF_GUESS GWH', second)

    def test_every_keyword_entry_is_on_its_own_line(self):
        """Test that two keyword entries are two $rem lines, not one"""
        job = self.make_job(args={'keyword': {'first': 'SCF_CONVERGENCE 8', 'second': 'XC_GRID 3'}})
        self.assertIn(f'def2tzvp{MEMORY_ONLY_LINE}{SYM_IGNORE_LINE}\n   SCF_CONVERGENCE 8\n   XC_GRID 3\n$end\n',
                      self.render(job))
        job = self.make_job(args={'keyword': {'first': 'SCF_CONVERGENCE 8\nTHRESH 12', 'second': '\n  XC_GRID 3\n'}})
        self.assertIn('\n   SCF_CONVERGENCE 8\n   THRESH 12\n   XC_GRID 3\n$end\n', self.render(job))

    def test_the_constraints_are_written_in_an_opt_section(self):
        """Test that all of the constraints are written, in a $opt section, and not in the $rem section"""
        job = self.make_job(xyz=WATER_XYZ, multiplicity=1, constraints=[([1, 2], 1.0), ([2, 1, 3], 104.5)])
        content = self.render(job)
        rem, rest = content.split('$end\n', 2)[1:3]
        self.assertNotIn('CONSTRAINT', rem.upper())
        self.assertIn('$opt\nCONSTRAINT\nstre 1 2 1.00\nbend 2 1 3 104.50\nENDCONSTRAINT\n$end\n', content)

    def test_torsion_constraints_are_written_in_the_range_from_minus_180_to_180(self):
        """Test the values of the constraints: a torsion is wrapped, a distance and an angle are not"""
        job = self.make_job(xyz=['C 0 0 0', 'C 0 0 1.5', 'C 0 1.4 2.0', 'C 1.2 1.4 2.6'], multiplicity=1,
                            constraints=[([1, 2, 3, 4], 270.0), ([2, 1, 3, 4], -190.0), ([1, 2], 1.0),
                                         ([2, 1, 3], 190.0)])
        content = self.render(job)
        self.assertIn('tors 1 2 3 4 -90.00\n', content)
        self.assertIn('tors 2 1 3 4 170.00\n', content)
        self.assertIn('stre 1 2 1.00\n', content)
        self.assertIn('bend 2 1 3 190.00\n', content)

    @staticmethod
    def two_rotor_xyz() -> list[str]:
        """
        Get the xyz of a chain of five atoms with a rotor about the 2-3 bond, scanned by the torsion 1-2-3-4, and a
        rotor about the 3-4 bond, whose torsion 2-3-4-5 has a dihedral of 60 degrees.
        """
        phi = math.radians(60.0)
        return ['C 1.5 0.0 -1.5', 'C 1.5 0.0 0.0', 'C 0.0 0.0 0.0', 'C 0.0 0.0 1.5',
                f'C {1.5 * math.cos(phi):.6f} {1.5 * math.sin(phi):.6f} 1.5']

    def make_frozen_scan(self, args: dict | None = None, **kwargs) -> QChemAdapter:
        """
        Make a B3LYP scan job of the torsion 1-2-3-4 of the five-atom chain at a resolution of 20 degrees.
        """
        args = args or dict()
        args['trsh'] = dict(args.get('trsh') or dict(), scan_res=20)
        return self.make_job(job_type='scan', xyz=self.two_rotor_xyz(), multiplicity=1, method='b3lyp',
                             torsions=[[0, 1, 2, 3]], args=args, **kwargs)

    @staticmethod
    def rem_section(job_input: str) -> str:
        """
        Get the lines of the first $rem section of the input of a job.
        """
        return job_input.split('$rem\n', 1)[1].split('$end\n', 1)[0]

    def test_the_grid_of_a_qchem_scan(self):
        """Test that the grid of a scan is the one of the pes_scan job, from -180 to 180 degrees in its order"""
        self.assertEqual(get_qchem_scan_grid(90), [-180.0, -90.0, 0.0, 90.0, 180.0])
        grid = get_qchem_scan_grid(8)
        self.assertEqual(len(grid), 46)
        self.assertEqual((grid[0], grid[1], grid[-1]), (-180.0, -172.0, 180.0))

    def test_a_scan_that_freezes_internal_coordinates_is_a_chain_of_constrained_optimizations(self):
        """Test that a scan whose troubleshooting freezes internal coordinates, of the keyword or of the legacy trsh
        argument, is a chain of opt jobs, one per point of the grid of the pes_scan job and in its order, each holding
        the scanned torsion at the value of its point and the frozen coordinates with the original driver, every job
        but the first reading the geometry and the orbitals of the previous one"""
        plain = self.render(self.make_frozen_scan())
        self.assertIn('\n$scan\ntors 1 2 3 4 -180 180 20\n$end\n', plain)
        contents = list()
        for args in ({'keyword': {'scan_trsh': 'tors 2 3 4 5 60.00\nstre 3 4 1.5000\n'}},
                     {'trsh': {'scan_trsh': 'tors 2 3 4 5 60.00\nstre 3 4 1.5000\n'}}):
            with self.subTest(args=args):
                job = self.make_frozen_scan(args)
                contents.append(self.render(job))
        self.assertEqual(contents[0], contents[1])
        jobs = contents[0].split('\n@@@\n\n')
        self.assertEqual(len(jobs), 19)
        memory = f'\n   MEM_TOTAL     {job.input_file_memory}'
        rem = ('$rem\n   JOBTYPE       opt\n   METHOD        b3lyp\n   UNRESTRICTED  False\n   BASIS         def2tzvp'
               f'\n   XC_GRID 3{memory}{SYM_IGNORE_LINE}\n   GEOM_OPT_DRIVER optimize')
        self.assertEqual(jobs[0], '$molecule\n0 1\n' + plain.split('$molecule\n0 1\n', 1)[1].split('$end\n', 1)[0]
                         + '$end\n' + rem + '\n$end\n$opt\nCONSTRAINT\ntors 1 2 3 4 -180.00\ntors 2 3 4 5 60.00\n'
                         'stre 3 4 1.5000\nENDCONSTRAINT\n$end\n')
        for index, value in enumerate(get_qchem_scan_grid(20)[1:], start=1):
            self.assertEqual(jobs[index], '$molecule\nread\n$end\n' + rem + '\n   SCF_GUESS     read\n$end\n'
                             f'$opt\nCONSTRAINT\ntors 1 2 3 4 {value:.2f}\ntors 2 3 4 5 60.00\nstre 3 4 1.5000\n'
                             'ENDCONSTRAINT\n$end\n')
        self.assertTrue(jobs[-1].endswith('tors 1 2 3 4 180.00\ntors 2 3 4 5 60.00\nstre 3 4 1.5000\n'
                                          'ENDCONSTRAINT\n$end\n'))
        self.assertNotIn('$scan', contents[0])
        self.assertNotIn('pes_scan', contents[0])

    def test_the_jobs_of_a_frozen_scan_have_the_rem_section_of_the_scan(self):
        """Test that every job of the chain has the $rem section of the pes_scan job, with the variables and the
        remedies of the user but the $geom_opt remedies, which a job with constraints does not take, and with the
        SCF guess of the previous job instead of an SCF_GUESS remedy, unless the user sets SCF_GUESS or the driver,
        with a warning if the driver of the user is not the original driver"""
        remedies = QChemRemedies(geom_opt_max_cycles=200, geom_opt_initial_hessian='EXACT', scf_algorithm='DIIS_GDM',
                                 max_scf_cycles=200, scf_guess='SAP').as_trsh_keyword()
        for user in ('SCF_CONVERGENCE 8', 'SCF_CONVERGENCE 8\nSCF_GUESS core', 'GEOM_OPT_DRIVER libopt3',
                     'GEOM_OPT_DRIVER optimize', 'geom_opt_driver = Optimize'):
            with self.subTest(user=user):
                plain = self.render(self.make_frozen_scan({'keyword': {'general': user}, 'trsh': dict(remedies)}))
                self.assertEqual('$geom_opt' in plain, 'OPTIMIZE' not in user.upper())
                with self.assertLogs('arc', level='WARNING') as logs:
                    content = self.render(self.make_frozen_scan({'keyword': {'general': user,
                                                                             'scan_trsh': 'tors 2 3 4 5 60.00'},
                                                                 'trsh': dict(remedies)}))
                self.assertIn('since the job has constraints', '\n'.join(logs.output))
                self.assertEqual(any('Not writing GEOM_OPT_DRIVER' in message for message in logs.output),
                                 'libopt3' in user)
                self.assertNotIn('$geom_opt', content)
                jobs = content.split('\n@@@\n\n')
                driver = '' if 'GEOM_OPT_DRIVER' in user.upper() else '\n   GEOM_OPT_DRIVER optimize'
                expected = self.rem_section(plain).replace('JOBTYPE       pes_scan', 'JOBTYPE       opt').replace(
                    SYM_IGNORE_LINE, SYM_IGNORE_LINE + driver)
                self.assertEqual(self.rem_section(jobs[0]), expected)
                guess = '' if 'SCF_GUESS' in user else '\n   SCF_GUESS     read'
                later = expected.replace('\n   SCF_GUESS SAP', '').replace(SYM_IGNORE_LINE + driver,
                                                                          SYM_IGNORE_LINE + driver + guess)
                for job_input in jobs[1:]:
                    self.assertEqual(self.rem_section(job_input), later)
                self.assertEqual(content.upper().count('GEOM_OPT_DRIVER'), 19)

    def test_the_constraints_of_a_frozen_scan_follow_the_scanned_torsion_and_the_frozen_coordinates(self):
        """Test that the constraints of the job are in the $opt section of every job of the chain, after the scanned
        torsion and the frozen coordinates"""
        content = self.render(self.make_frozen_scan({'keyword': {'scan_trsh': 'tors 2 3 4 5 60.00\n'}},
                                                    constraints=[([3, 4], 1.5)]))
        jobs = content.split('\n@@@\n\n')
        self.assertEqual(len(jobs), 19)
        for job_input, value in zip(jobs, get_qchem_scan_grid(20)):
            self.assertEqual(job_input.split('$opt\n', 1)[1],
                             f'CONSTRAINT\ntors 1 2 3 4 {value:.2f}\ntors 2 3 4 5 60.00\nstre 3 4 1.50\n'
                             'ENDCONSTRAINT\n$end\n')

    def test_frozen_coordinates_that_are_not_qchem_constraints_are_not_written(self):
        """Test that frozen coordinates that are not stre, bend and tors constraints of the atoms of the species
        other than the scanned torsion are not written, with a warning, and the job is the pes_scan job"""
        plain = self.render(self.make_frozen_scan())
        for scan_trsh in ('D 2 3 4 5 F\n', 'tors 2 3 4 6 60.00\n', 'tors 2 3 3 5 60.00\n', 'tors 2 3 4 5 nan\n',
                          'tors 2 3 4 5\n', 'bend 2 3 60.00\n', 'tors 4 3 2 1 60.00\n', 'tors 1 2 3 4 60.00\n',
                          'tors 2 3 4 5 60.00\nD 2 3 4 5 F\n'):
            with self.subTest(scan_trsh=scan_trsh):
                with self.assertLogs('arc', level='WARNING') as logs:
                    content = self.render(self.make_frozen_scan({'keyword': {'scan_trsh': scan_trsh}}))
                self.assertIn('are not Q-Chem constraints', '\n'.join(logs.output))
                self.assertEqual(content, plain)

    def test_a_frozen_torsion_about_the_bond_of_the_scanned_torsion_is_not_written(self):
        """Test that a frozen torsion about the central bond of the scanned torsion, in either direction, is not a
        frozen coordinate of the scan, with a warning, and that a torsion about another bond is"""
        self.assertEqual(read_qchem_frozen_coordinates('tors 1 2 4 5 60.00\ntors 2 3 4 5 60.00\n', 5, [1, 2, 3, 4]),
                         'tors 1 2 4 5 60.00\ntors 2 3 4 5 60.00\n')
        plain = self.render(self.make_frozen_scan())
        for scan_trsh in ('tors 5 2 3 4 60.00\n', 'tors 1 3 2 5 60.00\n', 'tors 5 3 2 1 60.00\n',
                          'tors 2 3 4 5 60.00\ntors 5 2 3 1 60.00\n'):
            with self.subTest(scan_trsh=scan_trsh):
                self.assertIsNone(read_qchem_frozen_coordinates(scan_trsh, 5, [1, 2, 3, 4]))
                with self.assertLogs('arc', level='WARNING') as logs:
                    content = self.render(self.make_frozen_scan({'keyword': {'scan_trsh': scan_trsh}}))
                self.assertIn('torsions about the central bond of the scanned torsion', '\n'.join(logs.output))
                self.assertEqual(content, plain)

    def test_a_frozen_scan_of_two_torsions_is_not_implemented(self):
        """Test that the scan of two torsions that freezes internal coordinates is refused"""
        with self.assertRaises(NotImplementedError):
            self.make_job(job_type='scan', xyz=self.two_rotor_xyz(), multiplicity=1,
                          torsions=[[0, 1, 2, 3], [1, 2, 3, 4]],
                          args={'keyword': {'scan_trsh': 'stre 1 2 1.5000\n'}, 'trsh': {'scan_res': 20}})

    def test_the_frozen_coordinates_of_a_job_that_is_not_a_scan_are_not_written(self):
        """Test that an optimization that carries frozen coordinates is written without them, with a warning"""
        plain = self.render(self.make_job(xyz=self.two_rotor_xyz(), multiplicity=1))
        job = self.make_job(xyz=self.two_rotor_xyz(), multiplicity=1,
                            args={'keyword': {'scan_trsh': 'tors 2 3 4 5 60.00\n'}})
        with self.assertLogs('arc', level='WARNING') as logs:
            content = self.render(job)
        self.assertEqual(content, plain)
        self.assertIn('since it is not a rotor scan', '\n'.join(logs.output))

    def test_the_frozen_internal_coordinates_of_a_scan_are_not_user_rem_settings(self):
        """Test that the scan_trsh keyword is not read as $rem variables of the user"""
        self.assertEqual(get_user_rem_settings({'keyword': {'scan_trsh': 'tors 2 3 4 5 60.00\n',
                                                            'other': 'XC_GRID 3'}}),
                         {'XC_GRID': '3'})

    def test_each_legacy_text_renders_the_input_of_its_structured_form(self):
        """Test that the text earlier versions of ARC wrote renders the same file as the structured remedies"""
        for rung in LEGACY_REMEDIES:
            with self.subTest(rung=rung):
                legacy = self.render(self.make_job(args={'trsh': {'trsh': LEGACY_TEXT[rung]}}))
                structured = self.render(self.make_job(args={'trsh': LEGACY_REMEDIES[rung].as_trsh_keyword()}))
                self.assertEqual(legacy, structured)

    def test_the_legacy_upgrade_reads_the_text_of_every_rung(self):
        """Test the remedies read from the text of each rung, the symmetry spelling and a dropped line"""
        for rung in LEGACY_REMEDIES:
            self.assertEqual(upgrade_legacy_qchem_trsh_args({'trsh': LEGACY_TEXT[rung]}), LEGACY_REMEDIES[rung])
        self.assertEqual(upgrade_legacy_qchem_trsh_args({'trsh': '\n   POINT_GROUP_SYMMETRY false'}),
                         QChemRemedies(ignore_symmetry=True))
        self.assertEqual(upgrade_legacy_qchem_trsh_args({'trsh': ['\n   max_scf_cycles 77', '\n   scf_algorithm gdm']}),
                         QChemRemedies(max_scf_cycles=77, scf_algorithm='GDM'))
        self.assertEqual(upgrade_legacy_qchem_trsh_args(dict()), QChemRemedies())

    def test_the_legacy_upgrade_drops_an_unknown_line_with_a_warning(self):
        """Test that a line that is not a known remedy, or has an invalid value, is dropped and reported"""
        text = '\n   GEOM_OPT_MAX_CYCLES 250\n   MAX_SCF_CYCLES many\n   SCF_ALGORITHM\n   NEW_KEYWORD 1'
        with self.assertLogs('arc', level='WARNING') as logs:
            remedies = upgrade_legacy_qchem_trsh_args({'trsh': text})
        self.assertEqual(remedies, QChemRemedies(geom_opt_max_cycles=250))
        self.assertEqual(len(logs.records), 3)
        self.assertIn('MAX_SCF_CYCLES many', logs.records[0].getMessage())
        self.assertIn('NEW_KEYWORD 1', logs.records[2].getMessage())

    def test_the_legacy_upgrade_does_not_modify_its_arguments(self):
        """Test that the arguments are the same before and after the upgrade"""
        trsh_args = {'trsh': LEGACY_TEXT[3], 'server': 'server1'}
        before = copy.deepcopy(trsh_args)
        upgrade_legacy_qchem_trsh_args(trsh_args)
        self.assertEqual(trsh_args, before)

    def test_writing_the_input_does_not_modify_the_arguments(self):
        """Test that the job arguments are the same before and after writing the input, structured and legacy"""
        for trsh_args in (RUNGS[3].as_trsh_keyword(), {'trsh': LEGACY_TEXT[3]}):
            job = self.make_job(args={'trsh': trsh_args})
            before = copy.deepcopy(job.args)
            self.render(job)
            self.assertEqual(job.args, before)

    def test_a_user_keyword_wins_over_a_remedy_for_the_same_variable(self):
        """Test that a remedy for a variable the user sets is skipped with a warning, and the others are kept"""
        for arg_type in ('keyword', 'block'):
            with self.subTest(arg_type=arg_type):
                args = {arg_type: {'user': '\n   max_scf_cycles 500\n   SCF_CONVERGENCE 8'},
                        'trsh': RUNGS[3].as_trsh_keyword()}
                job = self.make_job(args=args)
                with self.assertLogs('arc', level='WARNING') as logs:
                    content = self.render(job)
                self.assertEqual(len(logs.records), 1)
                self.assertIn('MAX_SCF_CYCLES 200', logs.records[0].getMessage())
                self.assertEqual(content.lower().count('max_scf_cycles'), 1)
                self.assertIn('max_scf_cycles 500', content)
                self.assertNotIn('MAX_SCF_CYCLES 200', content)
                self.assertIn('\n   SCF_ALGORITHM DIIS_GDM', content)
                self.assertIn('\n   THRESH 14', content)
                self.assertEqual(content.count('SCF_CONVERGENCE 8'), 1)

    def test_a_user_variable_with_an_equals_sign_is_detected(self):
        """Test that NAME=VALUE with or without spaces around the equals sign wins over a remedy, once"""
        for text in ('\n   MAX_SCF_CYCLES=500', '\n   MAX_SCF_CYCLES = 500', '\n   max_scf_cycles= 500'):
            with self.subTest(text=text):
                job = self.make_job(args={'keyword': {'user': text}, 'trsh': RUNGS[2].as_trsh_keyword()})
                with self.assertLogs('arc', level='WARNING'):
                    content = self.render(job)
                self.assertEqual(content.lower().count('max_scf_cycles'), 1)
                self.assertIn('500', content)

    def test_a_remedy_precedes_the_user_keywords(self):
        """Test that the remedy lines come before the keyword text of the user, inside the $rem section"""
        job = self.make_job(args={'keyword': {'user': '\n   SCF_CONVERGENCE 8'}, 'trsh': RUNGS[1].as_trsh_keyword()})
        self.assertIn(f'def2tzvp{MEMORY_LINE}{SYM_IGNORE_LINE}\n   GEOM_OPT_MAX_CYCLES 200\n   SCF_CONVERGENCE 8\n$end',
                      self.render(job))

    def test_every_rem_line_is_on_its_own_line_whatever_the_user_wrote(self):
        """Test that a user keyword without a leading newline does not glue onto the line before it"""
        for trsh in ({}, RUNGS[1].as_trsh_keyword()):
            for arg_type in ('keyword', 'block'):
                with self.subTest(trsh=bool(trsh), arg_type=arg_type):
                    content = self.render(self.make_job(args={arg_type: {'general': 'SCF_CONVERGENCE 8'},
                                                              'trsh': trsh}))
                    indent = '   ' if arg_type == 'keyword' else ''
                    self.assertIn(f'\n{indent}SCF_CONVERGENCE 8\n$end', content)
                    self.assertEqual(content.count('SCF_CONVERGENCE'), 1)

    def test_user_variables_are_read_from_the_keyword_and_block_arguments(self):
        """Test the names read from the user texts"""
        args = {'keyword': {'a': '\n   Scf_Algorithm   GDM\n\n   MEM_STATIC 100\n   MAX_SCF_CYCLES=50\n   THRESH = 9'},
                'block': {'b': 'GUI 2'}, 'trsh': {'trsh': '\n   IGNORED 1'}}
        self.assertEqual(get_user_rem_settings(args), {'SCF_ALGORITHM': 'GDM', 'MEM_STATIC': '100', 'GUI': '2',
                                                       'MAX_SCF_CYCLES': '50', 'THRESH': '9'})
        self.assertEqual(get_user_rem_settings({}), dict())
        self.assertEqual(get_user_rem_settings({'block': {'a': '$end\n$geom_opt\n  maxiter 100'}}),
                         {'$END': '', '$GEOM_OPT': '', 'MAXITER': '100'})

    def test_remedies_survive_a_restart_round_trip(self):
        """Test that a job saved to a YAML file and rebuilt by job_factory writes the same input"""
        directory = tempfile.mkdtemp(prefix='arc_test_qchem_restart_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        job = self.make_job(args={'trsh': RUNGS[3].as_trsh_keyword()})
        original = self.render(job)
        self.assertIn(RUNG_LINES[3], original)
        path = os.path.join(directory, 'restart.yml')
        save_yaml_file(path, job.as_dict())
        restored = read_yaml_file(path)
        self.assertEqual(restored['args']['trsh'], job.args['trsh'])
        restored['species'] = job.species
        for key in ('species_labels', 'reaction_indices', 'restricted_used', 'input_options'):
            restored.pop(key, None)
        restored['reactions'] = None
        rebuilt = job_factory(**restored)
        self.assertEqual(self.render(rebuilt), original)

    def test_the_remedies_of_another_software_raise(self):
        """Test that remedies tagged with another software are an error and are never translated"""
        with self.assertRaisesRegex(ValueError, 'tagged with software "qchem"'):
            self.make_job(args={'trsh': {REMEDIES_KEY: {'software': 'gaussian', 'opt': ['cartesian']}}})

    def test_an_unknown_remedy_raises(self):
        """Test that a remedy that Q-Chem does not have is an error"""
        with self.assertRaisesRegex(ValueError, 'Unknown Q-Chem remedies'):
            self.make_job(args={'trsh': {REMEDIES_KEY: {'software': 'qchem', 'sym_ignore': True}}})

    def test_the_ladder_renders_through_the_adapter(self):
        """Test that the structured remedies a troubleshooting pass returns render in the next input"""
        methods = list()
        context = TrshContext(label='spc1', level_of_theory=Level(method='wb97xd', basis='def2tzvp'), server=None,
                              job_status={'keywords': ['SCF'], 'error': ''}, job_type='opt', software='qchem',
                              fine=False, memory_gb=16, num_heavy_atoms=1, cpu_cores=8, ess_trsh_methods=methods)
        result = QChemTroubleshooter(context).troubleshoot()
        content = self.render(self.make_job(args={'trsh': result.trsh_keyword}))
        self.assertIn(RUNG_LINES[2], content)

    def run_ladder(self, keywords: list[str], user_args: dict, passes: int, **job_kwargs) -> list[str]:
        """
        Run troubleshooting passes of a failure, each rendering the next input of the job with the user arguments,
        until the troubleshooter gives up or the passes are used.
        """
        methods = list()
        inputs = list()
        for _ in range(passes):
            context = TrshContext(label='spc1', level_of_theory=Level(method='wb97xd', basis='def2tzvp'), server=None,
                                  job_status={'keywords': keywords, 'error': ''}, job_type='opt', software='qchem',
                                  fine=False, memory_gb=16, num_heavy_atoms=1, cpu_cores=8, ess_trsh_methods=methods,
                                  job_args=user_args, has_constraints=bool(job_kwargs.get('constraints')))
            result = QChemTroubleshooter(context).troubleshoot()
            if result.couldnt_trsh:
                break
            inputs.append(self.render(self.make_job(args={**user_args, 'trsh': result.trsh_keyword}, **job_kwargs)))
        return inputs

    def test_consecutive_passes_render_different_inputs_when_the_user_overrides_rungs(self):
        """Test that no pass resubmits the input of the pass before it, for each kind of rung that the adapter
        does not render"""
        cases = [(['SCF'], {'keyword': {'user': 'SCF_ALGORITHM GDM'}}, 3, dict()),
                 (['SCF'], {'keyword': {'user': 'MAX_SCF_CYCLES 500'}}, 5, dict()),
                 (['SCF'], {'keyword': {'user': 'SCF_ALGORITHM GDM\nMAX_SCF_CYCLES 500'}}, 2, dict()),
                 (['SCF'], {'keyword': {'u': 'SCF_GUESS CORE'}}, 4, dict()),
                 (['SCF'], {'keyword': {'u': 'GEN_SCFMAN FALSE'}}, 4, dict()),
                 (['SCF'], {'keyword': {'u': 'SCF_GUESS CORE', 'v': 'GEN_SCFMAN FALSE'}}, 4, dict()),
                 (['MaxOptCycles'], dict(), 3, dict()),
                 (['MaxOptCycles'], dict(), 1, {'constraints': [([1, 2], 1.0)], 'xyz': WATER_XYZ,
                                                'multiplicity': 1}),
                 (['MaxOptCycles'], {'keyword': {'user': 'GEOM_OPT_DRIVER OPTIMIZE'}}, 1, dict()),
                 (['MaxOptCycles'], {'block': {'user': '$end\n$geom_opt\n   PRINT_LEVEL 10'}}, 3, dict())]
        for keywords, user_args, expected, job_kwargs in cases:
            with self.subTest(keywords=keywords, user_args=user_args, job_kwargs=sorted(job_kwargs)):
                inputs = self.run_ladder(keywords, user_args, 8, **job_kwargs)
                self.assertEqual(len(inputs), expected)
                self.assertEqual(len(set(inputs)), len(inputs))
                plain = self.render(self.make_job(args=user_args, **job_kwargs))
                self.assertNotIn(plain, inputs)

    def test_a_frequency_job_prints_the_mass_weighted_hessian(self):
        """Test that the frequency job, alone or after the optimization of an optfreq job, has VIBMAN_PRINT 4, which
        makes Q-Chem 6.1 print the Hessian that Arkane needs, and no other job does"""
        content = self.render(self.make_job(job_type='freq'))
        self.assertEqual(content, PLAIN_INPUT.format(MEMORY_LINE + '\n   VIBMAN_PRINT  4' + SYM_IGNORE_LINE)
                         .replace('opt', 'freq', 1))
        first, second = self.render(self.make_job(job_type='optfreq')).split('@@@')
        self.assertNotIn('VIBMAN_PRINT', first)
        self.assertEqual(second.count('VIBMAN_PRINT  4'), 1)
        for job_type in ('opt', 'conf_opt', 'sp', 'conf_sp'):
            with self.subTest(job_type=job_type):
                self.assertNotIn('VIBMAN_PRINT', self.render(self.make_job(job_type=job_type)))

    def test_a_user_vibman_print_wins(self):
        """Test that VIBMAN_PRINT of the user is written once, in every frequency job"""
        for job_type, n_jobs in (('freq', 1), ('optfreq', 2)):
            for arg_type in ('keyword', 'block'):
                with self.subTest(job_type=job_type, arg_type=arg_type):
                    content = self.render(self.make_job(job_type=job_type, args={arg_type: {'user': 'VIBMAN_PRINT 2'}}))
                    self.assertNotIn('VIBMAN_PRINT  4', content)
                    self.assertEqual(content.count('VIBMAN_PRINT 2'), n_jobs)

    def test_an_irc_job_is_a_frequency_job_followed_by_a_reaction_path_job(self):
        """Test that an IRC job reads the Hessian of its own frequency job, in the same input, and that RPATH_DIRECTION,
        the direction that Q-Chem traces first, is -1 for the forward job and 1 for the reverse job"""
        for direction, sign in (('forward', '-1'), ('reverse', '1')):
            with self.subTest(direction=direction):
                content = self.render(self.make_job(job_type='irc', irc_direction=direction, is_ts=True))
                expected = ('$molecule\n0 3\nO       0.00000000    0.00000000    1.00000000\n$end\n'
                            '$rem\n   JOBTYPE       freq\n   METHOD        wb97x-d\n   UNRESTRICTED  True\n'
                            '   BASIS         def2tzvp\n   XC_GRID 3\n   MEM_TOTAL     12902\n$end\n\n\n'
                            '@@@\n$molecule\nread\n$end\n'
                            '$rem\n   JOBTYPE       rpath\n   METHOD        wb97x-d\n   UNRESTRICTED  True\n'
                            '   BASIS         def2tzvp\n   XC_GRID 3\n   SCF_GUESS     read\n'
                            f'   MEM_TOTAL     12902\n   RPATH_COORDS 0\n   RPATH_DIRECTION {sign}\n'
                            '   RPATH_MAX_CYCLES 100\n$end\n\n\n\n')
                self.assertEqual(content, expected)

    def test_the_reaction_path_job_of_an_irc_job_has_the_resources_and_the_remedies_of_the_job(self):
        """Test that the second job of an IRC job has the keywords and blocks of the user, the memory and the SCF
        remedies, reads the orbitals of the first, and does not have the variables of a geometry optimization"""
        remedies = QChemRemedies(geom_opt_max_cycles=200, scf_algorithm='DIIS_GDM', max_scf_cycles=200,
                                 scf_guess='SAP', thresh=14)
        args = {'trsh': remedies.as_trsh_keyword(), 'keyword': {'dispersion': 'DFT_D D3_BJ'}}
        first, second = self.render(self.make_job(args=args, job_type='irc', irc_direction='forward')).split('@@@')
        self.assertIn('JOBTYPE       freq', first)
        self.assertIn('SCF_GUESS SAP', first)
        self.assertNotIn('VIBMAN_PRINT', first)
        self.assertIn('JOBTYPE       rpath', second)
        self.assertEqual(second.count('SCF_GUESS'), 1)
        self.assertIn('SCF_GUESS     read', second)
        self.assertNotIn('GEOM_OPT_MAX_CYCLES', second)
        for line in ('DFT_D D3_BJ', 'SCF_ALGORITHM DIIS_GDM', 'MAX_SCF_CYCLES 200', 'THRESH 14', 'MEM_TOTAL     12902'):
            self.assertIn(line, first)
            self.assertIn(line, second)

    def test_a_user_reaction_path_setting_wins(self):
        """Test that RPATH_COORDS, RPATH_DIRECTION and RPATH_MAX_CYCLES of the user are not written a second time"""
        args = {'keyword': {'user': 'RPATH_MAX_CYCLES 30\nRPATH_COORDS 1'}, 'block': {'user': 'RPATH_DIRECTION 1'}}
        second = self.render(self.make_job(args=args, job_type='irc', irc_direction='forward')).split('@@@')[1]
        self.assertEqual(second.count('RPATH_MAX_CYCLES'), 1)
        self.assertEqual(second.count('RPATH_DIRECTION'), 1)
        self.assertEqual(second.count('RPATH_COORDS'), 1)
        self.assertIn('RPATH_MAX_CYCLES 30', second)
        self.assertIn('RPATH_DIRECTION 1', second)
        self.assertIn('RPATH_COORDS 1', second)

    def test_an_irc_job_needs_a_direction(self):
        """Test that an IRC job without a direction, or with another one, is not written"""
        for direction in (None, 'both'):
            with self.subTest(direction=direction):
                with self.assertRaises(ValueError):
                    self.make_job(job_type='irc', irc_direction=direction)

    def test_the_memory_of_a_troubleshooting_pass_reaches_the_input(self):
        """Test that the memory a memory pass returns is written as MEM_TOTAL of the next job"""
        context = TrshContext(label='spc1', level_of_theory=Level(method='wb97xd', basis='def2tzvp'), server=None,
                              job_status={'keywords': ['Memory'], 'error': ''}, job_type='opt', software='qchem',
                              fine=False, memory_gb=16, num_heavy_atoms=1, cpu_cores=8, ess_trsh_methods=list())
        result = QChemTroubleshooter(context).troubleshoot()
        self.assertEqual(result.memory, 32)
        self.assertIn('\n   MEM_TOTAL     29491\n', self.render(self.make_job(job_memory_gb=result.memory)))

    def test_a_level_given_in_the_gaussian_spelling_is_written_in_the_qchem_spelling(self):
        """Test that a Q-Chem level written with the Gaussian spelling stores the Q-Chem spelling and writes it in
        every job of the input"""
        for job_type, kwargs, n_jobs in (('opt', dict(), 1), ('irc', dict(irc_direction='forward', is_ts=True), 2)):
            with self.subTest(job_type=job_type):
                job = self.make_job(job_type=job_type, level=Level(method='m062x', basis='def2tzvp', software='qchem'),
                                    **kwargs)
                content = self.render(job)
                self.assertEqual(content.count('\n   METHOD        m06-2x\n'), n_jobs)
                self.assertNotIn('m062x', content)
                self.assertEqual(job.level.method, 'm06-2x')

    def test_a_level_whose_software_is_set_afterwards_is_written_in_the_qchem_spelling(self):
        """Test that a level deduced to Gaussian whose software is then set to Q-Chem, as the scheduler does when it
        cannot deduce the software, is written in the Q-Chem spelling and keeps its method"""
        level = Level(repr='m062x/def2tzvp')
        self.assertEqual(level.software, 'gaussian')
        level.software = 'qchem'
        job = self.make_job(level=level)
        self.assertIn('\n   METHOD        m06-2x\n', self.render(job))
        self.assertEqual(job.level.method, 'm062x')


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
