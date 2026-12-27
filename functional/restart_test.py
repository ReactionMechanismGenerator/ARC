#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.main module related to the restart feature of ARC
"""

import os
import shutil
import tempfile
import unittest
import warnings

from arc.molecule.molecule import Molecule

from arc.common import ARC_PATH, read_yaml_file, save_yaml_file
from arc.main import ARC
from arc.scheduler import Scheduler

OLD_WELL_E0 = 50000000.0


class TestRestart(unittest.TestCase):
    """
    Contains unit tests for restarting ARC.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        warnings.filterwarnings(action='ignore', module='.*matplotlib.*')

    def setUp(self):
        """Run each test from a scratch working directory so that ESS helper programs do not write into the repo."""
        working_directory = tempfile.mkdtemp(prefix='arc_test_restart_cwd_')
        original_directory = os.getcwd()
        os.chdir(working_directory)
        self.addCleanup(os.chdir, original_directory)
        self.addCleanup(shutil.rmtree, working_directory, ignore_errors=True)

    def make_project_directory(self, project: str) -> str:
        """Get a path to a temporary project directory that is deleted when the test ends."""
        project_directory = os.path.join(tempfile.mkdtemp(prefix='arc_test_restart_'), project)
        self.addCleanup(shutil.rmtree, os.path.dirname(project_directory), ignore_errors=True)
        return project_directory

    def copy_restart_file(self, restart_dir: str, project_directory: str) -> str:
        """Copy a fixture restart.yml into the project directory and return the copy's path."""
        os.makedirs(project_directory, exist_ok=True)
        return shutil.copy(os.path.join(restart_dir, 'restart.yml'), project_directory)

    def restart_gfn2_project(self, well_e0: float | None, ts_e0_check: bool | None, compute_rates: bool = True) -> ARC:
        """
        Restart the project of ``2_restart_rate`` without thermo and with ``gfn2`` as the level that Arkane is given.

        Args:
            well_e0 (float | None): The E0 of each well in the restart file in kJ/mol, ``None`` for a file without E0.
            ts_e0_check (bool | None): The result of the E0 check of TS0 in the restart file.
            compute_rates (bool, optional): Whether the project computes rates.

        Returns:
            ARC: The project as restored from its restart file.
        """
        restart_dir = os.path.join(ARC_PATH, 'arc', 'testing', 'restart', '2_restart_rate')
        project = 'arc_project_for_testing_delete_after_usage_restart_gfn2'
        project_directory = self.make_project_directory(project)
        restart_path = self.copy_restart_file(restart_dir, project_directory)
        shutil.copytree(os.path.join(restart_dir, 'calcs'), os.path.join(project_directory, 'calcs'))
        content = read_yaml_file(path=restart_path, project_directory=project_directory)
        content.update(sp_level='gfn2', arkane_level_of_theory='gfn2')
        content.update(compute_thermo=False, compute_rates=compute_rates)
        for species in content['species']:
            if species['is_ts']:
                species['ts_checks']['E0'] = ts_e0_check
            elif well_e0 is not None:
                species['e0'] = well_e0
        save_yaml_file(path=restart_path, content=content)
        input_dict = read_yaml_file(path=restart_path, project_directory=project_directory)
        input_dict['project'], input_dict['project_directory'] = project, project_directory
        return ARC(**input_dict)

    def check_e0_values(self, restarted: dict[str, float | None], control: dict[str, float | None]) -> None:
        """
        Check that no record has the older E0 of a well, and that each record has the E0 of the control.

        Args:
            restarted (dict[str, float | None]): The E0 of each record of the project whose wells have an older E0.
            control (dict[str, float | None]): The E0 of each record of the project without an older E0.
        """
        self.assertEqual(set(restarted), {'NH2', 'N2H3', 'NH', 'N2H4', 'TS0'})
        for label, e0 in restarted.items():
            with self.subTest(label=label):
                self.assertNotEqual(e0, OLD_WELL_E0, f'restarted: {restarted}, control: {control}')
                self.assertIsNotNone(control[label])
                self.assertAlmostEqual(e0, control[label], delta=0.01)

    def test_restart_thermo(self):
        """
        Test restarting ARC through the ARC class in main.py via the input_dict argument of the API
        Rather than through ARC.py. Check that all files are in place and the log file content.
        """
        restart_dir = os.path.join(ARC_PATH, 'arc', 'testing', 'restart', '1_restart_thermo')
        project = 'arc_project_for_testing_delete_after_usage_restart_thermo'
        project_directory = self.make_project_directory(project)
        restart_path = self.copy_restart_file(restart_dir, project_directory)
        os.makedirs(os.path.dirname(project_directory), exist_ok=True)
        shutil.copytree(os.path.join(restart_dir, 'calcs'), os.path.join(project_directory, 'calcs', 'Species'), dirs_exist_ok=True)
        input_dict = read_yaml_file(path=restart_path, project_directory=project_directory)
        input_dict['project'], input_dict['project_directory'] = project, project_directory
        arc1 = ARC(**input_dict)
        arc1.execute()
        self.assertEqual(arc1.freq_scale_factor, 0.988)

        self.assertTrue(os.path.isfile(os.path.join(project_directory, 'output', 'thermo.info')))
        with open(os.path.join(project_directory, 'output', 'thermo.info'), 'r') as f:
            thermo_dft_ccsdtf12_bac = False
            for line in f.readlines():
                if 'thermo_DFT_CCSDTF12_BAC' in line:
                    thermo_dft_ccsdtf12_bac = True
                    break
        self.assertTrue(thermo_dft_ccsdtf12_bac)

        with open(os.path.join(project_directory, f'{project}.info'), 'r') as f:
            sts, n2h3, oet, lot, ap = False, False, False, False, False
            for line in f.readlines():
                if 'Considered the following species and TSs:' in line:
                    sts = True
                elif 'Species N2H3' in line:
                    n2h3 = True
                elif 'Overall time since project initiation:' in line:
                    oet = True
                elif 'Levels of theory used:' in line:
                    lot = True
                elif f'ARC project {project}' in line:
                    ap = True
        self.assertTrue(sts)
        self.assertTrue(n2h3)
        self.assertTrue(oet)
        self.assertTrue(lot)
        self.assertTrue(ap)

        with open(os.path.join(project_directory, 'arc.log'), 'r') as f:
            aei, ver, git, spc, rtm, ldb, therm, src, ter =\
                False, False, False, False, False, False, False, False, False
            for line in f.readlines():
                if 'ARC execution initiated on' in line:
                    aei = True
                elif '#   Version:' in line:
                    ver = True
                elif 'The current git HEAD for ARC is:' in line:
                    git = True
                elif 'Considering species: CH3CO2_rad' in line:
                    spc = True
                elif 'All jobs for species N2H3 successfully converged. Run time' in line:
                    rtm = True
                elif any(f'   H2O2              -135.82          {s298}' in line for s298 in ('233.28', '233.29')):
                    therm = True
                elif 'Sources of thermodynamic properties determined by RMG for the parity plots:' in line:
                    src = True
                elif 'ARC execution terminated on' in line:
                    ter = True
        self.assertTrue(aei)
        self.assertTrue(ver)
        self.assertTrue(git)
        self.assertTrue(spc)
        self.assertTrue(rtm)
        self.assertTrue(therm)
        self.assertTrue(src)
        self.assertTrue(ter)

        self.assertTrue(os.path.isfile(os.path.join(project_directory, 'output', 'thermo_parity_plots.pdf')))

        status = read_yaml_file(os.path.join(project_directory, 'output', 'status.yml'))
        self.assertEqual(status['CH3CO2_rad']['isomorphism'],
                         'opt passed isomorphism check; '
                         'Conformers optimized and compared at b3lyp/6-31g(d,p) empiricaldispersion=gd3bj; ')
        self.assertTrue(status['CH3CO2_rad']['job_types']['sp'])

        with open(os.path.join(project_directory, 'output', 'RMG libraries', 'thermo', 'species_dictionary.txt'), 'r') as f:
            lines = f.readlines()
        species_name = 'H2O2'
        adj_lines = list()
        found = False
        for line in lines:
            text = line.strip()
            if not found:
                if text == species_name:
                    found = True
                continue
            if text == '':
                break
            adj_lines.append(line)
        adj_list = ''.join(adj_lines)
        mol1 = Molecule().from_adjacency_list(adj_list)
        self.assertEqual(mol1.to_smiles(), 'OO')

    def test_restart_rate_1(self):
        """Test restarting ARC and attaining a reaction rate coefficient"""
        restart_dir = os.path.join(ARC_PATH, 'arc', 'testing', 'restart', '2_restart_rate')
        project = 'arc_project_for_testing_delete_after_usage_restart_rate_1'
        project_directory = self.make_project_directory(project)
        restart_path = self.copy_restart_file(restart_dir, project_directory)
        os.makedirs(os.path.dirname(project_directory), exist_ok=True)
        shutil.copytree(os.path.join(restart_dir, 'calcs'), os.path.join(project_directory, 'calcs'), dirs_exist_ok=True)
        input_dict = read_yaml_file(path=restart_path, project_directory=project_directory)
        input_dict['project'], input_dict['project_directory'] = project, project_directory
        arc1 = ARC(**input_dict)
        arc1.execute()

        kinetics_library_path = os.path.join(project_directory, 'output', 'RMG libraries', 'kinetics', 'reactions.py')

        with open(kinetics_library_path, 'r') as f:
            got_rate = False
            for line in f.readlines():
                if "kinetics = Arrhenius(A=(6.37e-02, 'cm^3/(mol*s)'), n=4.08, Ea=(57.55, 'kJ/mol')," in line:
                    got_rate = True
                    break
        self.assertTrue(got_rate)

    def test_restart_older_well_e0_ts_check(self):
        """The TS energy check gives each well of a restarted project an E0 on the scale of its TS."""
        values = list()
        for well_e0 in (OLD_WELL_E0, None):
            arc1 = self.restart_gfn2_project(well_e0=well_e0, ts_e0_check=None)
            scheduler = Scheduler(project=arc1.project, ess_settings=arc1.ess_settings, species_list=arc1.species,
                                  rxn_list=arc1.reactions, project_directory=arc1.project_directory,
                                  opt_level=arc1.opt_level, freq_level=arc1.freq_level, sp_level=arc1.sp_level,
                                  job_types=arc1.job_types, restart_dict=arc1.restart_dict, testing=True)
            for label, spc in scheduler.species_dict.items():
                geometry_path = os.path.join(arc1.project_directory, 'output', 'rxns' if spc.is_ts else 'Species',
                                             label, 'geometry')
                os.makedirs(geometry_path, exist_ok=True)
                shutil.copy(scheduler.output[label]['paths']['freq'], os.path.join(geometry_path, 'freq.out'))
            scheduler.check_rxn_e0_by_spc('TS0')
            self.assertTrue(scheduler.species_dict['TS0'].ts_checks['E0'])
            self.assertFalse(any(scheduler.job_dict.values()))
            values.append({label: spc.e0 for label, spc in scheduler.species_dict.items()})
        self.check_e0_values(restarted=values[0], control=values[1])

    def test_restart_older_well_e0_kinetics(self):
        """The kinetics step gives each well of a restarted project an E0 on the scale of its TS."""
        values = list()
        for well_e0 in (OLD_WELL_E0, None):
            arc1 = self.restart_gfn2_project(well_e0=well_e0, ts_e0_check=True)
            arc1.execute()
            self.assertFalse(any(arc1.scheduler.job_dict.values()))
            output = read_yaml_file(os.path.join(arc1.project_directory, 'output', 'output.yml'))
            values.append({record['label']: record['statmech']['e0_kj_mol']
                           for record in output['species'] + output['transition_states']})
        self.check_e0_values(restarted=values[0], control=values[1])

    def test_restart_older_well_e0_without_an_arkane_step(self):
        """A well keeps the E0 of the restart file, with no ``statmech_failure``, when the run has no Arkane step."""
        arc1 = self.restart_gfn2_project(well_e0=OLD_WELL_E0, ts_e0_check=True, compute_rates=False)
        arc1.execute()
        self.assertFalse(any(arc1.scheduler.job_dict.values()))
        self.assertFalse(os.path.exists(os.path.join(arc1.project_directory, 'calcs', 'statmech')))
        output = read_yaml_file(os.path.join(arc1.project_directory, 'output', 'output.yml'))
        self.assertEqual({record['label']: (record['statmech']['e0_kj_mol'], record['statmech_failure'])
                          for record in output['species']},
                         {label: (OLD_WELL_E0, None) for label in ('NH2', 'N2H3', 'NH', 'N2H4')})

    def test_restart_rate_2(self):
        """Test restarting ARC and attaining a reaction rate coefficient"""
        project = 'arc_project_for_testing_delete_after_usage_restart_rate_2'
        project_directory = self.make_project_directory(project)
        base_path = os.path.join(ARC_PATH, 'arc', 'testing', 'restart', '5_TS1')
        restart_path = self.copy_restart_file(base_path, project_directory)
        input_dict = read_yaml_file(path=restart_path, project_directory=project_directory)
        input_dict['output']['TS0']['paths']['freq'] = os.path.join(ARC_PATH, input_dict['output']['TS0']['paths']['freq'])
        input_dict['output']['TS0']['paths']['geo'] = os.path.join(ARC_PATH, input_dict['output']['TS0']['paths']['geo'])
        input_dict['output']['TS0']['paths']['sp'] = os.path.join(ARC_PATH, input_dict['output']['TS0']['paths']['sp'])
        for spc in input_dict['species']:
            if 'TS' not in spc['label']:
                spc['yml_path'] = os.path.join(ARC_PATH, spc['yml_path'])
        input_dict['project'], input_dict['project_directory'] = project, project_directory
        arc1 = ARC(**input_dict)
        arc1.execute()

        kinetics_library_path = os.path.join(project_directory, 'output', 'RMG libraries', 'kinetics', 'reactions.py')

        with open(kinetics_library_path, 'r') as f:
            got_rate = False
            for line in f.readlines():
                if "Arrhenius(A=" in line:
                    got_rate = True
                    break
        self.assertTrue(got_rate)

    def test_restart_bde (self):
        """Test restarting ARC and attaining a BDE for anilino_radical."""
        restart_dir   = os.path.join(ARC_PATH, 'arc', 'testing', 'restart', '3_restart_bde')
        project = 'test_restart_bde'
        project_directory = self.make_project_directory(project)
        restart_path = self.copy_restart_file(restart_dir, project_directory)
        os.makedirs(os.path.dirname(project_directory), exist_ok=True)
        shutil.copytree(os.path.join(restart_dir, 'calcs'), os.path.join(project_directory, 'calcs'), dirs_exist_ok=True)
        input_dict = read_yaml_file(path=restart_path, project_directory=project_directory)
        input_dict['project'], input_dict['project_directory'] = project, project_directory
        arc1 = ARC(**input_dict)
        arc1.execute()

        report_path = os.path.join(project_directory, 'output', 'BDE_report.txt')
        with open(report_path, 'r') as f:
            lines = f.readlines()
        self.assertIn(' BDE report for anilino_radical:\n', lines)
        self.assertIn(' (1, 9)            N - H           353.92\n', lines)

    def test_globalize_paths(self):
        """Test modifying a YAML file's contents to correct absolute file paths"""
        fixture_dir = os.path.join(ARC_PATH, 'arc', 'testing', 'restart', '4_globalized_paths')
        project_directory = os.path.join(tempfile.mkdtemp(prefix='arc_test_restart_'), '4_globalized_paths')
        self.addCleanup(shutil.rmtree, os.path.dirname(project_directory), ignore_errors=True)
        shutil.copytree(fixture_dir, project_directory)
        restart_path = os.path.join(project_directory, 'restart_paths.yml')
        input_dict = read_yaml_file(path=restart_path, project_directory=project_directory)
        input_dict['project_directory'] = project_directory
        ARC(**input_dict)
        globalized_restart_path = os.path.join(project_directory, 'restart_paths_globalized.yml')
        content = read_yaml_file(globalized_restart_path)  # not giving a project directory, this is tested in common
        self.assertEqual(content['output']['restart'], 'Restarted ARC at 2020-02-28 12:51:14.446086; ')
        self.assertIn(os.path.join(project_directory, 'calcs', 'Species', 'HCN', 'freq_a38229', 'output.out'),
                      content['output']['spc']['paths']['freq'])
        self.assertNotIn('gpfs/workspace/users/user', content['output']['spc']['paths']['freq'])


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))

