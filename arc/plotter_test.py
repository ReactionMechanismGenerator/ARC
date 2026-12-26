#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the plotter functions
"""

import copy
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import arc.plotter as plotter
from arc.common import ARC_TESTING_PATH, read_yaml_file, safe_copy_file
from arc.reaction import ARCReaction
from arc.species.converter import str_to_xyz, xyz_to_str
from arc.species.species import ARCSpecies


OH_ADJLIST = """1 O u1 p2 c0 {2,S}
2 H u0 p0 c0 {1,S}"""

OH_NASA = ("NASA(polynomials=[NASAPolynomial(coeffs=[3.49683, 0.000188285, -1.03135e-06, 1.63951e-09, "
           "-6.45157e-13, 2675.74, 1.48391], Tmin=(10,'K'), Tmax=(974.045,'K')), "
           "NASAPolynomial(coeffs=[3.44056, -0.000267412, 7.28022e-07, -2.88523e-10, 3.54839e-14, 2719.28, "
           "1.92114], Tmin=(974.045,'K'), Tmax=(3000,'K'))], Tmin=(10,'K'), Tmax=(3000,'K'))")


def _rmg_env_available() -> bool:
    """Check whether the rmg_env conda environment is available."""
    try:
        result = subprocess.run(['conda', 'run', '-n', 'rmg_env', 'python', '-c', 'import rmgpy'],
                                capture_output=True, timeout=60)
        return result.returncode == 0
    except Exception:
        return False


RMG_ENV = _rmg_env_available()


def _make_oh_species(label: str) -> ARCSpecies:
    """Return an OH ARCSpecies carrying enough computed thermo to be written to a library."""
    spc = ARCSpecies(label=label, smiles='[OH]', multiplicity=2)
    spc.final_xyz = str_to_xyz("""O 0.0 0.0 0.0\nH 0.0 0.0 0.97""")
    spc.external_symmetry, spc.optical_isomers = 1, 1
    spc.thermo.data = OH_NASA
    spc.thermo.H298, spc.thermo.S298 = 30.93, 178.17
    return spc


class TestSaveThermoLibDuplicates(unittest.TestCase):
    """
    A reaction whose two reactants are the same species reaches save_thermo_lib as two separately
    labeled entries with identical adjacency lists. RMG refuses to load a library containing both.
    """

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix='test_thermo_lib_')
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)

    def _lib_path(self, name='aa_project'):
        return os.path.join(self.tmp_dir, 'thermo', f'{name}.py')

    def test_identical_species_written_once(self):
        """The A+A duplicate is omitted from the library; the distinct species are both kept."""
        r1, r2 = _make_oh_species('R1'), _make_oh_species('R2')
        p1 = ARCSpecies(label='P1', smiles='O', multiplicity=1)
        p1.final_xyz = str_to_xyz("""O 0.0 0.0 0.0\nH 0.0 0.0 0.96\nH 0.93 0.0 -0.24""")
        p1.external_symmetry, p1.optical_isomers = 2, 1
        p1.thermo.data = OH_NASA
        p1.thermo.H298, p1.thermo.S298 = -240.63, 188.62
        plotter.save_thermo_lib([r1, r2, p1], path=self.tmp_dir, name='aa_project', lib_long_desc='test')
        with open(self._lib_path(), 'r') as f:
            content = f.read()
        self.assertIn('label = "R1"', content)
        self.assertNotIn('label = "R2"', content)
        self.assertIn('label = "P1"', content)
        self.assertEqual(content.count('entry('), 2)

    def test_distinct_species_all_written(self):
        """Regression: species that are not duplicates are all written."""
        a = _make_oh_species('A')
        b = ARCSpecies(label='B', smiles='O', multiplicity=1)
        b.final_xyz = str_to_xyz("""O 0.0 0.0 0.0\nH 0.0 0.0 0.96\nH 0.93 0.0 -0.24""")
        b.external_symmetry, b.optical_isomers = 2, 1
        b.thermo.data = OH_NASA
        b.thermo.H298, b.thermo.S298 = -240.63, 188.62
        plotter.save_thermo_lib([a, b], path=self.tmp_dir, name='distinct', lib_long_desc='test')
        with open(self._lib_path('distinct'), 'r') as f:
            content = f.read()
        self.assertEqual(content.count('entry('), 2)
        self.assertIn('label = "A"', content)
        self.assertIn('label = "B"', content)

    @unittest.skipUnless(RMG_ENV, 'rmg_env not available')
    def test_generated_library_loads_in_rmg(self):
        """The generated library must actually load with RMG, not merely look right."""
        r1, r2 = _make_oh_species('R1'), _make_oh_species('R2')
        plotter.save_thermo_lib([r1, r2], path=self.tmp_dir, name='aa_project', lib_long_desc='test')
        loader = os.path.join(self.tmp_dir, 'load_lib.py')
        with open(loader, 'w') as f:
            f.write('import sys\n'
                    'from rmgpy.data.thermo import ThermoLibrary\n'
                    'from rmgpy.thermo import NASA, NASAPolynomial, ThermoData, Wilhoit\n'
                    'local_context = {"ThermoData": ThermoData, "Wilhoit": Wilhoit,\n'
                    '                 "NASAPolynomial": NASAPolynomial, "NASA": NASA}\n'
                    'lib = ThermoLibrary()\n'
                    f'lib.load({self._lib_path()!r}, local_context, {{}})\n'
                    'sys.stdout.write("LOADED %d\\n" % len(lib.entries))\n')
        result = subprocess.run(['conda', 'run', '-n', 'rmg_env', 'python', loader],
                                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0,
                         f'RMG could not load the generated thermo library:\n{result.stdout}\n{result.stderr}')
        self.assertIn('LOADED 1', result.stdout)


class TestSaveKineticsLibRotorNote(unittest.TestCase):
    """The kinetics library states "No rotors considered" exactly when no TS rotor was treated."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='test_kinetics_lib_rotors_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)

    def save_and_read(self, rotors_dict, long_thermo_description='', saves=1):
        """Save a one-reaction library whose TS carries ``rotors_dict`` and return its reactions.py text.

        ``saves`` repeats the export on the SAME reaction object, which is what an ARC run does across
        repeated exports and restarts: ``long_thermo_description`` is a persisted species attribute, not
        a local, so anything appended to it survives into the next save.
        """
        rxn = ARCReaction(r_species=[ARCSpecies(label='nitroethane', smiles='CC[N+](=O)[O-]')],
                          p_species=[ARCSpecies(label='ethyl_nitrite', smiles='CCON=O')])
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True, xyz=str_to_xyz("""C 0.0 0.0 0.0
                                                                                H 0.0 0.0 1.09"""))
        rxn.ts_species.final_xyz = rxn.ts_species.get_xyz()
        rxn.ts_species.rotors_dict = rotors_dict
        rxn.ts_species.long_thermo_description = long_thermo_description
        rxn.kinetics = {'A': (5.0, 's^-1'), 'n': 1.0, 'Ea': (20.0, 'kJ/mol')}
        for _ in range(saves):
            plotter.save_kinetics_lib(rxn_list=[rxn], path=self.tmpdir, name='test', lib_long_desc='')
        with open(os.path.join(self.tmpdir, 'kinetics', 'reactions.py'), 'r') as f:
            return f.read()

    def test_treated_rotor_is_not_reported_as_absent(self):
        """A TS with a successfully treated rotor must not be described as having none."""
        content = self.save_and_read(rotors_dict={0: {'pivots': [1, 2], 'success': True}})
        self.assertNotIn('No rotors considered for this TS.', content)

    def test_untreated_rotors_are_reported_even_if_the_description_mentions_rotors(self):
        """Rotors that were rejected or never completed count as untreated, whatever the free text says."""
        content = self.save_and_read(rotors_dict={0: {'pivots': [1, 2], 'success': False},
                                                  1: {'pivots': [2, 3], 'success': None}},
                                     long_thermo_description='Hindered rotors were scanned at B3LYP.')
        self.assertIn('No rotors considered for this TS.', content)

    def test_ts_without_rotors_dict_is_reported(self):
        """A TS that never had a rotors_dict is described as having no rotors."""
        content = self.save_and_read(rotors_dict=None)
        self.assertIn('No rotors considered for this TS.', content)

    def test_the_note_is_written_once_however_often_the_library_is_saved(self):
        """Exporting the same reaction repeatedly must not stack the sentence up.

        The note is appended to ``long_thermo_description``, which persists on the species and through
        restart.yml, so an unconditional append writes it once per save. The substring guard this
        replaced happened to prevent that; deciding from the rotor data has to prevent it explicitly.
        """
        content = self.save_and_read(rotors_dict={0: {'pivots': [1, 2], 'success': None}}, saves=3)
        self.assertEqual(content.count('No rotors considered for this TS.'), 1)

    def test_a_stale_note_is_dropped_once_a_rotor_is_treated(self):
        """A note left by an earlier export must not outlive the condition that produced it.

        A TS whose rotor failed in one session and succeeded in the next carries the old sentence in
        its description, which would then contradict the model actually shipped -- the same class of
        error as the substring guard this change replaced, just in the other direction.
        """
        content = self.save_and_read(rotors_dict={0: {'pivots': [1, 2], 'success': True}},
                                     long_thermo_description='\nNo rotors considered for this TS.')
        self.assertNotIn('No rotors considered for this TS.', content)


class TestSaveLibNotVerified(unittest.TestCase):
    """
    A not verified entry that the user opted to write carries the cause in its library comment.
    """

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix='test_lib_not_verified_')
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        self.text = 'NOT VERIFIED: Rotor scan of OH still finds a conformer 3.20 kJ/mol lower.'

    def test_thermo_lib_comment_states_not_verified(self):
        """The thermo entry of a not verified species states the cause in shortDesc and longDesc."""
        a, b = _make_oh_species('A'), ARCSpecies(label='B', smiles='O', multiplicity=1)
        b.final_xyz = str_to_xyz("""O 0.0 0.0 0.0\nH 0.0 0.0 0.96\nH 0.93 0.0 -0.24""")
        b.external_symmetry, b.optical_isomers = 2, 1
        b.thermo.data = OH_NASA
        plotter.save_thermo_lib([a, b], path=self.tmp_dir, name='nv', lib_long_desc='test',
                                not_verified={'A': self.text})
        with open(os.path.join(self.tmp_dir, 'thermo', 'nv.py'), 'r') as f:
            content = f.read()
        entry_a, entry_b = content.split('label = "A"')[1].split('entry(')[0], content.split('label = "B"')[1]
        self.assertIn(f'shortDesc = u"""{self.text}', entry_a)
        self.assertEqual(entry_a.count(self.text), 2)
        self.assertNotIn('NOT VERIFIED', entry_b)

    def test_kinetics_lib_comment_states_not_verified(self):
        """The kinetics entry of a not verified reaction states the cause in the Arrhenius comment."""
        oh, h2 = ARCSpecies(label='OH', smiles='[OH]'), ARCSpecies(label='H2', smiles='[H][H]')
        h2o, h = ARCSpecies(label='H2O', smiles='O'), ARCSpecies(label='H', smiles='[H]')
        rxn = ARCReaction(r_species=[oh, h2], p_species=[h2o, h])
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True, multiplicity=2,
                                    xyz=str_to_xyz("""O 0.0 0.0 0.0\nH 0.0 0.0 0.97\nH 0.0 0.0 2.2\nH 0.0 0.0 3.0"""))
        rxn.kinetics = {'A': (1.0e10, 'cm^3/(mol*s)'), 'n': 0.5, 'Ea': (10.0, 'kJ/mol')}
        plotter.save_kinetics_lib(rxn_list=[rxn], path=self.tmp_dir, name='nv', lib_long_desc='test',
                                  not_verified={rxn.label: self.text})
        with open(os.path.join(self.tmp_dir, 'kinetics', 'reactions.py'), 'r') as f:
            content = f.read()
        self.assertIn(f'comment="{self.text}"', content)

    def test_library_comment_text(self):
        """Free text placed in a library comment loses double quotes, backslashes, and line breaks."""
        self.assertEqual(plotter.library_comment_text('plain'), 'plain')
        self.assertEqual(plotter.library_comment_text('scan "A"\nfailed\\here'), "scan 'A' failed/here")


class TestPlotter(unittest.TestCase):
    """
    Contains unit tests for the parser functions
    """

    def setUp(self):
        """A method that is run before each unit test in this class."""
        self.scratch_dir = tempfile.mkdtemp(prefix='arc_test_plotter_')
        self.addCleanup(shutil.rmtree, self.scratch_dir, ignore_errors=True)
        self.project_directory = os.path.join(self.scratch_dir, 'arc_project_for_testing_delete_after_usage')

    def test_save_geo(self):
        """Test saving the geometry files for a species"""
        spc = ARCSpecies(label='methylamine', smiles='CN', multiplicity=1, charge=0)
        spc.final_xyz = str_to_xyz("""N      -0.74566988   -0.11773792    0.00000000
C       0.70395487    0.03951260    0.00000000
H       1.12173564   -0.45689176   -0.87930074
H       1.06080468    1.07995075    0.00000000
H       1.12173564   -0.45689176    0.87930074
H      -1.16115119    0.31478894    0.81506145
H      -1.16115119    0.31478894   -0.81506145""")
        spc.opt_level = 'opt/level'
        project_directory = self.project_directory
        xyz_path = os.path.join(project_directory, 'output', 'Species', spc.label, 'geometry', 'methylamine.xyz')
        gjf_path = os.path.join(project_directory, 'output', 'Species', spc.label, 'geometry', 'methylamine.gjf')
        plotter.save_geo(species=spc, project_directory=project_directory)
        xyz_data = """7
methylamine optimized at opt/level
N      -0.74566988   -0.11773792    0.00000000
C       0.70395487    0.03951260    0.00000000
H       1.12173564   -0.45689176   -0.87930074
H       1.06080468    1.07995075    0.00000000
H       1.12173564   -0.45689176    0.87930074
H      -1.16115119    0.31478894    0.81506145
H      -1.16115119    0.31478894   -0.81506145
"""
        gjf_data = """# hf/3-21g

methylamine optimized at opt/level

0 1
N      -0.74566988   -0.11773792    0.00000000
C       0.70395487    0.03951260    0.00000000
H       1.12173564   -0.45689176   -0.87930074
H       1.06080468    1.07995075    0.00000000
H       1.12173564   -0.45689176    0.87930074
H      -1.16115119    0.31478894    0.81506145
H      -1.16115119    0.31478894   -0.81506145
"""
        with open(xyz_path, 'r') as f:
            data = f.read()
        self.assertEqual(data, xyz_data)
        with open(gjf_path, 'r') as f:
            data = f.read()
        self.assertEqual(data, gjf_data)

    def test_augment_arkane_yml_file_with_mol_repr(self):
        """Test the augment_arkane_yml_file_with_mol_repr() function"""
        project_directory = self.project_directory
        n4h6_yml_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'N4H6.yml')
        n4h6_yml_path_copy = os.path.join(project_directory, 'Species', 'N4H6', 'N4H6.yml')
        os.makedirs(os.path.join(project_directory, 'Species', 'N4H6'), exist_ok=True)
        safe_copy_file(source=n4h6_yml_path, destination=n4h6_yml_path_copy)
        content_0 = read_yaml_file(path=n4h6_yml_path_copy)
        self.assertNotIn('mol', content_0.keys())
        n4h6 = ARCSpecies(label='N4H6', smiles='NNNN')
        plotter.augment_arkane_yml_file_with_mol_repr(species=n4h6, output_directory=project_directory)
        content_1 = read_yaml_file(path=n4h6_yml_path_copy)
        self.assertIn('mol', content_1.keys())

    def test_save_conformers_file(self):
        """test the save_conformers_file function"""
        project_directory = self.project_directory
        label = 'butanol'
        spc1 = ARCSpecies(label=label, smiles='CCCCO')
        spc1.generate_conformers(n_confs=3)
        self.assertIn(len(spc1.conformers), [2, 3])
        plotter.save_conformers_file(project_directory=project_directory, label=spc1.label,
                                     xyzs=spc1.conformers, level_of_theory='APFD/def2tzvp',
                                     multiplicity=spc1.multiplicity, charge=spc1.charge, is_ts=False,
                                     energies=spc1.conformer_energies,
                                     before_optimization=True,)
        conf_file_path = os.path.join(project_directory, 'output', 'Species', label, 'geometry', 'conformers',
                                      'conformers_before_optimization.txt')
        self.assertTrue(os.path.isfile(conf_file_path))

    def test_save_rotor_text_file(self):
        """Test the save_rotor_text_file function"""
        angles = [0, 90, 180, 270, 360]
        energies = [0, 10, 0, 10, 0]
        pivots = [1, 2]
        path = os.path.join(self.project_directory, 'rotors', '{0}_directed_scan.txt'.format(pivots))
        plotter.save_rotor_text_file(angles, energies, path)
        self.assertTrue(os.path.isfile(path))
        with open(path, 'r') as f:
            lines = f.readlines()
        self.assertIn('Angle (degrees)        Energy (kJ/mol)\n', lines)

    def test_log_bde_report(self):
        """Test the log_bde_report() function"""
        path = os.path.join(self.scratch_dir, 'bde_report_test.txt')
        bde_report = {'aniline': {(1, 2): 431.43, (5, 8): 465.36, (6, 9): 458.70, (3, 10): 463.16, (4, 11): 463.16,
                                  (7, 12): 458.70, (1, 13): 372.31, (1, 14): 372.31, (5, 6): 'N/A'}}
        xyz = """N       2.28116100   -0.20275000   -0.29653100
        C       0.90749600   -0.08067400   -0.11852200
        C       0.09862900   -1.21367300   -0.02143500
        C       0.30223500    1.17638000   -0.08930600
        C      -1.87236600    0.16329100    0.13332800
        C      -1.27400900   -1.08769400    0.10342700
        C      -1.07133200    1.29144700    0.03586700
        H      -2.94554700    0.25749800    0.23136900
        H      -1.88237600   -1.98069300    0.17844600
        H       0.55264300   -2.19782900   -0.04842100
        H       0.91592000    2.06653500   -0.16951700
        H      -1.51965000    2.27721000    0.05753400
        H       2.68270800   -1.06667200    0.02551200
        H       2.82448700    0.59762700   -0.02174900"""
        aniline = ARCSpecies(label='aniline', xyz=xyz, smiles='c1ccc(cc1)N', bdes=['all_h', (1, 2), (5, 6)])
        spc_dict = {'aniline': aniline}
        plotter.log_bde_report(path, bde_report, spc_dict)

        with open(path, 'r') as f:
            content = f.read()
        expected_content = """ BDE report for aniline:
  Pivots           Atoms        BDE (kJ/mol)
 --------          -----        ------------
 (1, 13)           N - H           372.31
 (1, 14)           N - H           372.31
 (1, 2)            N - C           431.43
 (6, 9)            C - H           458.70
 (7, 12)           C - H           458.70
 (3, 10)           C - H           463.16
 (4, 11)           C - H           463.16
 (5, 8)            C - H           465.36
 (5, 6)            C - C           N/A


"""
        self.assertEqual(content, expected_content)

    def test_clean_scan_results(self):
        """Test the clean_scan_results function"""
        correct_results = {(1, 1): {'energy': 0},
                           (1, 2): {'energy': 7},
                           (1, 3): {'energy': 4.5},
                           (1, 4): {'energy': 5}}

        results_1 = {(1, 1): {'energy': -2},
                     (1, 2): {'energy': '5'},
                     (1, 3): {'energy': 2.5},
                     (1, 4): {'energy': 3}}
        filtered_results_1 = plotter.clean_scan_results(results_1)
        self.assertEqual(filtered_results_1, correct_results)

        results_2 = {(1, 1): {'energy': '-2'},
                     (1, 2): {'energy': 5},
                     (1, 3): {'energy': 2.5},
                     (1, 4): {'energy': 3},
                     (1, 5): {'energy': 1100}}
        filtered_results_2 = plotter.clean_scan_results(results_2)
        self.assertEqual(filtered_results_2, correct_results)

    def test_clean_scan_results_leaves_out_a_point_with_no_energy(self):
        results = {(1, 1): {'energy': -2}, (1, 2): {'energy': 5}, (1, 3): {'energy': None}, (1, 4): {'energy': 3}}
        self.assertEqual(plotter.clean_scan_results(results),
                         {(1, 1): {'energy': 0}, (1, 2): {'energy': 7}, (1, 4): {'energy': 5}})

    def test_save_nd_rotor_yaml(self):
        """The file holds the energies and the geometries as text, and the given results stay as they were."""
        xyz = str_to_xyz('O 0.0 0.0 0.0\nH 0.0 0.0 0.97')
        results = {'directed_scan_type': 'brute_force_sp', 'scans': [[3, 1, 2, 5]], 'directed_scan': {
            (angle,): {'energy': energy, 'xyz': xyz, 'is_isomorphic': True, 'trsh': []}
            for angle, energy in (('0.00', 0.0), ('120.00', 7.126))}}
        given, path = copy.deepcopy(results), os.path.join(self.scratch_dir, 'rotors', 'scan.yml')
        plotter.save_nd_rotor_yaml(results, path=path)
        points = {(angle,): {'energy': energy, 'xyz': xyz_to_str(xyz), 'is_isomorphic': True, 'trsh': []}
                  for angle, energy in (('0.00', '0.00'), ('120.00', '7.13'))}
        self.assertEqual(read_yaml_file(path), {**given, 'directed_scan': points})
        self.assertEqual(results, given)

    def assert_1d_plot_after(self, plot_2d):
        """
        Draw a 2D scan and then a 1D scan in one process, and check that both figures are saved.

        Args:
            plot_2d (Callable): The function that draws the 2D scan.
        """
        for name in ('xlim', 'ylim'):
            self.addCleanup(setattr, plotter.plt, name, getattr(plotter.plt, name))
        points = {(120.0 * i, 120.0 * j): {'energy': i + j} for i in range(-1, 2) for j in range(-1, 2)}
        plot_2d(results={'directed_scan_type': 'cont_opt', 'scans': [[1, 2, 3, 4], [2, 3, 4, 5]],
                         'directed_scan': points}, path=self.scratch_dir)
        plotter.plot_1d_rotor_scan(angles=[-180, -60, 60, 180], energies=[0, 5, 5, 0], path=self.scratch_dir,
                                   scan=[1, 2, 3, 4])
        self.assertEqual(sorted(os.listdir(self.scratch_dir)),
                         ['[2, 3].png', 'cont_opt_[[1, 2, 3, 4], [2, 3, 4, 5]].png'])
        self.assertTrue(callable(plotter.plt.xlim) and callable(plotter.plt.ylim))

    def test_a_1d_rotor_scan_is_plotted_after_a_2d_one(self):
        self.assert_1d_plot_after(plotter.plot_2d_rotor_scan)

    def test_a_1d_rotor_scan_is_plotted_after_a_scan_of_a_bond_and_a_dihedral(self):
        self.assert_1d_plot_after(plotter.plot_2d_scan_bond_dihedral)

    def test_make_multi_species_output_file(self):
        """Test the make_multi_species_output_file function"""
        # The xyzs used in the ARCSpecies are dummy xyzs, they are not the actual xyzs used in the output file
        path = os.path.join(self.scratch_dir, 'mltspc_output.out')
        safe_copy_file(source=os.path.join(ARC_TESTING_PATH, 'mltspc_output.out'), destination=path)
        plotter.make_multi_species_output_file(species_list=[ARCSpecies(label='water', smiles='O', multi_species='mltspc1'),
                                                             ARCSpecies(label='acetylene', smiles='C#C', multi_species='mltspc1'),
                                                             ARCSpecies(label='N-Valeric_Acid', smiles='CCCCC(O)=O', multi_species='mltspc1')],
                                               label='mltspc1',
                                               path=path,
                                               )
        self.assertTrue(os.path.isfile(os.path.join(self.scratch_dir, 'water.log')))
        self.assertTrue(os.path.isfile(os.path.join(self.scratch_dir, 'acetylene.log')))
        self.assertTrue(os.path.isfile(os.path.join(self.scratch_dir, 'N-Valeric_Acid.log')))

    def test_delete_multi_species_output_file(self):
        """Test the delete_multi_species_output_file function"""
        # The xyzs used in the ARCSpecies are dummy xyzs, they are not the actual xyzs used in the output file
        path = os.path.join(self.scratch_dir, 'mltspc_output.out')
        safe_copy_file(source=os.path.join(ARC_TESTING_PATH, 'mltspc_output.out'), destination=path)
        species_list = [ARCSpecies(label='water', smiles='O', multi_species='mltspc1'),
                        ARCSpecies(label='acetylene', smiles='C#C', multi_species='mltspc1'),
                        ARCSpecies(label='N-Valeric_Acid', smiles='CCCCC(O)=O', multi_species='mltspc1')]
        multi_species_path_dict = plotter.make_multi_species_output_file(species_list=species_list,
                                                                         label='mltspc1',
                                                                         path=path,
                                                                         )
        self.assertTrue(os.path.isfile(os.path.join(self.scratch_dir, 'water.log')))
        self.assertTrue(os.path.isfile(os.path.join(self.scratch_dir, 'acetylene.log')))
        self.assertTrue(os.path.isfile(os.path.join(self.scratch_dir, 'N-Valeric_Acid.log')))
        plotter.delete_multi_species_output_file(species_list=species_list,
                                                 label='mltspc1',
                                                 multi_species_path_dict=multi_species_path_dict,
                                                 )
        self.assertFalse(os.path.isfile(os.path.join(self.scratch_dir, 'water.log')))
        self.assertFalse(os.path.isfile(os.path.join(self.scratch_dir, 'acetylene.log')))
        self.assertFalse(os.path.isfile(os.path.join(self.scratch_dir, 'N-Valeric_Acid.log')))

    def test_save_irc_traj_animation(self):
        """Test the save_irc_traj_animation function"""
        irc_f_path = os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out')
        irc_r_path = os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_2.out')
        out_path = os.path.join(self.scratch_dir, 'irc', 'rxn_1_irc_animation.out')
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        self.assertFalse(os.path.isfile(out_path))
        plotter.save_irc_traj_animation(irc_f_path, irc_r_path, out_path)
        self.assertTrue(os.path.isfile(out_path))

    def test_draw_kinetics_plots_bare_scalar_t_max(self):
        """Regression test: a bare scalar T_max must be used as-is, not silently replaced by T_min
        (a prior bug normalized T_max to (T_min, 'K') instead of (T_max, 'K'))"""
        with patch.object(plotter.np, 'linspace') as mock_linspace:
            plotter.draw_kinetics_plots(rxn_list=[], T_min=500, T_max=3000, T_count=10)
        mock_linspace.assert_called_once_with(500, 3000, 10)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
