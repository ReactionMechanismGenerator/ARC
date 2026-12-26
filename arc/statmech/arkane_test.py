#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for ARC's statmech.arkane module
"""

import logging
import math
import os
import re
import shutil
import tempfile
import unittest
import unittest.mock

from arc.checks.common import TS_IRC_FAILED_MARKER
from arc.common import ARC_TESTING_PATH, save_yaml_file
from arc.exceptions import InputError
from arc.level import Level
from arc.output import _spc_to_dict
from arc.reaction import ARCReaction
from arc.species import ARCSpecies
from arc.species.species import ThermoData
from arc.statmech.adapter import THERMO_NOT_COMPUTED_MESSAGE, StatmechEnum
from arc.statmech.arkane import ArkaneAdapter
from arc.statmech.arkane import (
    _all_available_years,
    _available_years_for_level,
    _extract_section,
    find_best_across_files,
    find_unphysical_frequencies,
    _find_best_level_key_for_sp_level,
    get_qm_corrections_files,
    _level_to_str,
    _normalize_name,
    _parse_lot_params,
    _split_method_year,
    _warn_no_match,
    check_arkane_aec,
    check_arkane_bacs,
    get_arkane_model_chemistry,
    get_geometry_log_path,
    parse_e0,
    parse_reaction_kinetics,
    parse_species_thermo,
    parse_thermo_data_block,
    run_arkane,
    _classify_arkane_stderr,
    _extract_conformer_block,
    _parse_conformer_statmech,
    _summarize_arkane_stderr,
)


class TestEnumerationClasses(unittest.TestCase):
    """
    Contains unit tests for various enumeration classes.
    """

    def test_statmech_enum(self):
        """Test the StatmechEnum class"""
        self.assertEqual(StatmechEnum('arkane').value, 'arkane')
        with self.assertRaises(ValueError):
            StatmechEnum('wrong')


class TestArkaneAdapter(unittest.TestCase):
    """
    Contains unit tests for ArkaneAdapter.
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.tmpdir = tempfile.mkdtemp(prefix='test_Arkane_')
        cls.addClassCleanup(shutil.rmtree, cls.tmpdir, ignore_errors=True)
        output_path_1 = os.path.join(cls.tmpdir, 'output_1')
        calcs_path_1 = os.path.join(cls.tmpdir, 'calcs_1')
        output_path_2 = os.path.join(cls.tmpdir, 'output_2')
        calcs_path_2 = os.path.join(cls.tmpdir, 'calcs_2')
        output_path_3 = os.path.join(cls.tmpdir, 'output_3')
        calcs_path_3 = os.path.join(cls.tmpdir, 'calcs_3')
        for path in [output_path_1, calcs_path_1, output_path_2, calcs_path_2, output_path_3, calcs_path_3]:
            if not os.path.isdir(path):
                os.makedirs(path)
        rxn_1 = ARCReaction(r_species=[ARCSpecies(label='CH3NH', smiles='C[NH]')],
                            p_species=[ARCSpecies(label='CH2NH2', smiles='[CH2]N')])
        rxn_1.ts_species = ARCSpecies(label='TS1', is_ts=True, xyz="""C      -0.68121000   -0.03232800    0.00786900
                                                                      H      -1.26057500    0.83953400   -0.27338400
                                                                      H      -1.14918300   -1.01052100   -0.06991000
                                                                      H       0.10325500    0.27373300    0.96444200
                                                                      N       0.74713700    0.12694800   -0.09842700
                                                                      H       1.16150600   -0.79827600    0.01973500""")
        cls.arkane_1 = ArkaneAdapter(output_directory=output_path_1,
                                     calcs_directory=calcs_path_1,
                                     output_dict=dict(),
                                     bac_type=None,
                                     sp_level=Level('gfn2'),
                                     freq_level=Level('gfn2'),
                                     freq_scale_factor=1.0,
                                     species=rxn_1.r_species + rxn_1.p_species + [rxn_1.ts_species],
                                     reactions=[rxn_1],
                                     )
        cls.arkane_2 = ArkaneAdapter(output_directory=output_path_2,
                                     calcs_directory=calcs_path_2,
                                     output_dict=dict(),
                                     bac_type=None,
                                     species=rxn_1.r_species[0])
        cls.ic3h7 = ARCSpecies(label='iC3H7', smiles='C[CH]C')
        cls.ic3h7.e_elect = 150.1
        opt_path = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out')
        cls.arkane_3 = ArkaneAdapter(output_directory=output_path_3,
                                     calcs_directory=calcs_path_3,
                                     output_dict={'iC3H7': {'paths': {'freq': freq_path,
                                                                      'sp': opt_path,
                                                                      'opt': opt_path,
                                                                      'composite': '',
                                                                      }}},
                                     bac_type=None,
                                     species=[cls.ic3h7],
                                     sp_level=Level('gfn2'),
                                     )

    def test__str__(self):
        """Test the __str__ function"""
        for arkane in [self.arkane_1, self.arkane_2, self.arkane_3]:
            repr = arkane.__str__()
            self.assertIn('ArkaneAdapter(', repr)
            self.assertIn(f'output_directory={arkane.output_directory}, ', repr)
            self.assertIn(f'calcs_directory={arkane.calcs_directory}, ', repr)
            self.assertIn(f'bac_type={arkane.bac_type}, ', repr)
            self.assertIn(f'freq_scale_factor={arkane.freq_scale_factor}, ', repr)
            self.assertIn(f'species={[s.label for s in arkane.species]}, ', repr)
            if arkane.reactions is not None:
                self.assertIn(f'reactions={[r.label for r in arkane.reactions]}, ', repr)
            self.assertIn(f'T_min={arkane.T_min}, ', repr)
            self.assertIn(f'T_max={arkane.T_max}, ', repr)
            self.assertIn(f'T_count={arkane.T_count})', repr)
            if arkane.sp_level is not None:
                self.assertIn(f'sp_level={arkane.sp_level.simple()}', repr)

    def test_run_statmech_using_molecular_properties(self):
        """Test running statmech using molecular properties."""
        self.arkane_3.compute_thermo()
        plot_path = os.path.join(self.tmpdir, 'calcs_3', 'statmech', 'thermo', 'plots', 'iC3H7.pdf')
        if not os.path.isfile(plot_path):
            log_dir = os.path.dirname(os.path.dirname(plot_path))
            stdout_log = os.path.join(log_dir, 'stdout.log')
            stderr_log = os.path.join(log_dir, 'stderr.log')
            stdout_text = ''
            stderr_text = ''
            if os.path.isfile(stdout_log):
                with open(stdout_log, 'r') as f:
                    stdout_text = f.read()
            if os.path.isfile(stderr_log):
                with open(stderr_log, 'r') as f:
                    stderr_text = f.read()
            self.fail(f'Arkane did not generate {plot_path}.\nstdout.log:\n{stdout_text}\nstderr.log:\n{stderr_text}')
        self.assertTrue(os.path.isfile(plot_path))
        self.assertAlmostEqual(self.ic3h7.e0, 6.75565e+07)

    def test_parse_arkane_thermo_output_recovers_missing_thermo_container(self):
        """
        Test that ``parse_arkane_thermo_output`` does not crash when a species reaches the
        result-assignment loop with ``spc.thermo`` set to ``None`` (rather than the
        ``ARCSpecies.__init__`` default of a ``ThermoData`` instance), and that a well-formed
        sibling species (with the default ``ThermoData``) is populated correctly regardless.

        This is a regression test for a real campaign crash: ``arc/statmech/arkane.py`` assumed
        ``spc.thermo`` is never ``None`` at this point, even though other call sites in the
        codebase (``ArkaneAdapter.set_reaction_dh_rxn``, ``processor.process_arc_project``,
        ``output.get_species_output_dict``) already guard against exactly that.
        """
        tmpdir = tempfile.mkdtemp(prefix='test_Arkane_thermo_none_')
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        output_dir = os.path.join(tmpdir, 'output')
        calcs_dir = os.path.join(tmpdir, 'calcs')
        statmech_dir = os.path.join(calcs_dir, 'statmech', 'thermo')
        os.makedirs(statmech_dir)
        with open(os.path.join(statmech_dir, 'output.py'), 'w') as f:
            f.write('')
        content = {
            'none_thermo': {'H298': 1.0, 'S298': 2.0, 'data': 'NASA()'},
            'ok_thermo': {'H298': 3.0, 'S298': 4.0, 'data': 'NASA()'},
        }
        save_yaml_file(path=os.path.join(statmech_dir, 'thermo.yaml'), content=content)

        spc_none = ARCSpecies(label='none_thermo', smiles='O')
        spc_none.thermo = None
        spc_ok = ARCSpecies(label='ok_thermo', smiles='C')
        arkane = ArkaneAdapter(output_directory=output_dir,
                               calcs_directory=calcs_dir,
                               output_dict=dict(),
                               bac_type=None,
                               species=[spc_none, spc_ok])

        with unittest.mock.patch('arc.statmech.arkane.execute_command', return_value=('', '')):
            arkane.parse_arkane_thermo_output(statmech_dir)

        self.assertIsNotNone(spc_none.thermo)
        self.assertEqual(spc_none.thermo.H298, 1.0)
        self.assertEqual(spc_none.thermo.S298, 2.0)
        self.assertIsNotNone(spc_ok.thermo)
        self.assertEqual(spc_ok.thermo.H298, 3.0)
        self.assertEqual(spc_ok.thermo.S298, 4.0)

    def test_level_to_str(self):
        """Test the _level_to_str function"""
        self.assertEqual(_level_to_str(Level('gfn2')),
                         "LevelOfTheory(method='gfn2',software='xtb')")
        self.assertEqual(_level_to_str(Level(method='b3lyp', basis='6-31g(d)')),
                         "LevelOfTheory(method='b3lyp',basis='631g(d)',software='gaussian')")
        self.assertEqual(_level_to_str(Level(method='CCSD(T)-F12', basis='cc-pVTZ-F12')),
                         "LevelOfTheory(method='ccsd(t)f12',basis='ccpvtzf12',software='molpro')")
        self.assertEqual(_level_to_str(Level(method='b97d3', basis='def2tzvp', software='gaussian', year=2023)),
                         "LevelOfTheory(method='b97d32023',basis='def2tzvp',software='gaussian')")

    def test_get_arkane_model_chemistry(self):
        """Test the get_arkane_model_chemistry function"""
        self.assertEqual(get_arkane_model_chemistry(sp_level=Level(method='CCSD(T)-F12', basis='cc-pVTZ-F12'),
                                                    freq_scale_factor=1.0),
                         "LevelOfTheory(method='ccsd(t)f12',basis='ccpvtzf12',software='molpro')")
        self.assertEqual(get_arkane_model_chemistry(sp_level=Level(method='CBS-QB3'),
                                                    freq_scale_factor=1.0),
                         "LevelOfTheory(method='cbsqb3',software='gaussian')")

    def test_get_arkane_model_chemistry_year_not_found(self):
        """Test warnings when a requested year is not found in the Arkane database."""
        level = Level(method='b97d3', basis='def2tzvp', software='gaussian', year=2099)
        with self.assertLogs('arc', level='WARNING') as cm:
            model_chemistry = get_arkane_model_chemistry(sp_level=level, freq_scale_factor=1.0)
        self.assertIsNone(model_chemistry)
        self.assertTrue(any('available years' in msg for msg in cm.output))

    def test_get_arkane_model_chemistry_latest_year(self):
        """Test selecting the latest available year when no year is specified."""
        model_chemistry = get_arkane_model_chemistry(sp_level=Level(method='CBS-QB3'),
                                                     freq_scale_factor=1.0)
        self.assertEqual(model_chemistry, "LevelOfTheory(method='cbsqb3',software='gaussian')")

    def test_level_helpers(self):
        """Test helper functions for method/basis/year parsing."""
        self.assertEqual(_normalize_name("DLPNO-CCSD(T)-F12"), "dlpnoccsd(t)f12")
        self.assertEqual(_normalize_name("dlpnoccsd(t)f122023"), "dlpnoccsd(t)f122023")

        base, year = _split_method_year("dlpnoccsd(t)f122023")
        self.assertEqual(base, "dlpnoccsd(t)f12")
        self.assertEqual(year, 2023)
        base, year = _split_method_year("dlpnoccsd(t)f12")
        self.assertEqual(base, "dlpnoccsd(t)f12")
        self.assertIsNone(year)

        self.assertEqual(_normalize_name("cc-pVTZ-F12"), "ccpvtzf12")
        self.assertEqual(_normalize_name("ccpvtz f12"), "ccpvtzf12")
        self.assertIsNone(_normalize_name(None))

        params = _parse_lot_params(
            "LevelOfTheory(method='dlpnoccsd(t)f122023',basis='ccpvtzf12',software='orca')"
        )
        self.assertEqual(params["method"], "dlpnoccsd(t)f122023")
        self.assertEqual(params["basis"], "ccpvtzf12")
        self.assertEqual(params["software"], "orca")

    def test_level_key_selection(self):
        """Test matching of LevelOfTheory keys by year and no-year preference."""
        section = '\n'.join([
            'atom_energies = {',
            "    \"LevelOfTheory(method='cbsqb3',software='gaussian')\": {},",
            "    \"LevelOfTheory(method='cbsqb32023',software='gaussian')\": {},",
            "}",
            "pbac = {",
        ])
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as f:
            f.write(section)
            path = f.name
        try:
            level = Level(method="CBS-QB3", software="gaussian")
            best = _find_best_level_key_for_sp_level(level, path, "atom_energies = {", "pbac = {")
            self.assertEqual(best, "LevelOfTheory(method='cbsqb3',software='gaussian')")

            level_year = Level(method="CBS-QB3", software="gaussian", year=2023)
            best_year = _find_best_level_key_for_sp_level(level_year, path, "atom_energies = {", "pbac = {")
            self.assertEqual(best_year, "LevelOfTheory(method='cbsqb32023',software='gaussian')")

            years = _available_years_for_level(level, path, "atom_energies = {", "pbac = {")
            self.assertEqual(years, [None, 2023])
        finally:
            os.remove(path)

    def test_conflicting_year_spec(self):
        """Test conflicting year in method suffix vs explicit year."""
        section = '\n'.join([
            'atom_energies = {',
            "    \"LevelOfTheory(method='b97d32023',software='gaussian')\": {},",
            "}",
            "pbac = {",
        ])
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as f:
            f.write(section)
            path = f.name
        try:
            level = Level(method="b97d32023", software="gaussian", year=2022)
            with self.assertRaises(InputError):
                _find_best_level_key_for_sp_level(level, path, "atom_energies = {", "pbac = {")
        finally:
            os.remove(path)

    def test_qm_corrections_file_path(self):
        """Test quantum corrections files are read from the RMG database path."""
        with tempfile.TemporaryDirectory() as rmg_root:
            rmg_qc = os.path.join(rmg_root, 'input', 'quantum_corrections', 'data.py')
            os.makedirs(os.path.dirname(rmg_qc), exist_ok=True)
            with open(rmg_qc, 'w') as f:
                f.write('# rmg qc\n')

            with unittest.mock.patch('arc.statmech.arkane.RMG_DB_PATH', rmg_root):
                paths = get_qm_corrections_files()
                self.assertTrue(paths)
                self.assertEqual(paths[0], rmg_qc)

    def test_get_arkane_model_chemistry_from_qm_file(self):
        """Test reading LevelOfTheory keys from a quantum corrections file."""
        section = '\n'.join([
            'atom_energies = {',
            "    \"LevelOfTheory(method='cbsqb3',software='gaussian')\": {},",
            "}",
            "pbac = {",
        ])
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as f:
            f.write(section)
            path = f.name
        try:
            with unittest.mock.patch('arc.statmech.arkane.get_qm_corrections_files', return_value=[path]):
                model_chemistry = get_arkane_model_chemistry(
                    sp_level=Level(method='CBS-QB3'),
                    freq_scale_factor=1.0,
                )
            self.assertEqual(model_chemistry, "LevelOfTheory(method='cbsqb3',software='gaussian')")
        finally:
            os.remove(path)

    def test_extract_section_eof(self):
        """Test _extract_section with section_end=None reads to EOF."""
        content = "header\nfreq_dict = {\n    key: val,\n}\ntrailer\n"
        with tempfile.NamedTemporaryFile(mode="w+", delete=False, suffix=".py") as f:
            f.write(content)
            path = f.name
        try:
            section = _extract_section(path, "freq_dict = {", None)
            self.assertIn("key: val", section)
            self.assertIn("trailer", section)
            # With an explicit end marker, trailer is excluded
            section_bounded = _extract_section(path, "freq_dict = {", "}")
            self.assertNotIn("trailer", section_bounded)
        finally:
            os.remove(path)

    def testfind_best_across_files(self):
        """Test multi-file search returns first match without overwriting."""
        file1_content = '\n'.join([
            'atom_energies = {',
            "    \"LevelOfTheory(method='b3lyp',basis='631g(d)',software='gaussian')\": {},",
            '}',
            'pbac = {',
        ])
        file2_content = '\n'.join([
            'atom_energies = {',
            "    \"LevelOfTheory(method='wb97xd',basis='def2tzvp',software='gaussian')\": {},",
            '}',
            'pbac = {',
        ])
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as f1, \
             tempfile.NamedTemporaryFile(mode="w+", delete=False) as f2:
            f1.write(file1_content)
            f2.write(file2_content)
            path1, path2 = f1.name, f2.name
        try:
            # b3lyp is only in file1 — should be found
            level_b3 = Level(method='B3LYP', basis='6-31G(d)', software='gaussian')
            result = find_best_across_files(level_b3, [path1, path2], "atom_energies = {", "pbac = {")
            self.assertIn("b3lyp", result)
            # wb97xd is only in file2 — should still be found
            level_wb = Level(method='wB97X-D', basis='def2-TZVP', software='gaussian')
            result = find_best_across_files(level_wb, [path1, path2], "atom_energies = {", "pbac = {")
            self.assertIn("wb97xd", result)
            # imaginary method — not in either file
            level_fake = Level(method='fake', basis='fake')
            result = find_best_across_files(level_fake, [path1, path2], "atom_energies = {", "pbac = {")
            self.assertIsNone(result)
        finally:
            os.remove(path1)
            os.remove(path2)

    def test_all_available_years_aggregates(self):
        """Test _all_available_years aggregates across files."""
        file1 = '\n'.join([
            'atom_energies = {',
            "    \"LevelOfTheory(method='b97d3',basis='def2tzvp',software='gaussian')\": {},",
            '}',
            'pbac = {',
        ])
        file2 = '\n'.join([
            'atom_energies = {',
            "    \"LevelOfTheory(method='b97d32023',basis='def2tzvp',software='gaussian')\": {},",
            '}',
            'pbac = {',
        ])
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as f1, \
             tempfile.NamedTemporaryFile(mode="w+", delete=False) as f2:
            f1.write(file1)
            f2.write(file2)
            path1, path2 = f1.name, f2.name
        try:
            level = Level(method='b97d3', basis='def2tzvp', software='gaussian')
            years = _all_available_years(level, [path1, path2], "atom_energies = {", "pbac = {")
            self.assertIn(None, years)
            self.assertIn(2023, years)
        finally:
            os.remove(path1)
            os.remove(path2)

    def test_warn_no_match_logs(self):
        """Test _warn_no_match emits a warning with available years."""
        file_content = '\n'.join([
            'atom_energies = {',
            "    \"LevelOfTheory(method='b97d32023',basis='def2tzvp',software='gaussian')\": {},",
            '}',
            'pbac = {',
        ])
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as f:
            f.write(file_content)
            path = f.name
        try:
            level = Level(method='b97d3', basis='def2tzvp', software='gaussian', year=2099)
            with self.assertLogs('arc', level='WARNING') as cm:
                _warn_no_match(level, [path], "atom_energies = {", "pbac = {", label="AEC")
            self.assertTrue(any('year 2099' in msg for msg in cm.output))
            self.assertTrue(any('2023' in msg for msg in cm.output))
        finally:
            os.remove(path)

    def test_generate_arkane_input(self):
        """Test generating Arkane input"""
        statmech_dir = os.path.join(self.tmpdir, 'arkane_input_tests_delete')
        os.makedirs(statmech_dir, exist_ok=True)
        self.arkane_1.generate_arkane_input(statmech_dir=statmech_dir)
        input_path = os.path.join(statmech_dir, 'input.py')
        expected_lines = ["#!/usr/bin/env python",
                          "title = 'Arkane kinetics calculation'",
                          "        structure=SMILES('C[NH]'), spinMultiplicity=2)",
                          "        structure=SMILES('[CH2]N'), spinMultiplicity=2)",
                          "    label='CH3NH <=> CH2NH2',",
                          "    reactants=['CH3NH'],",
                          "    products=['CH2NH2'],",
                          "    transitionState='TS1',",
                          "    tunneling='Eckart',",
                          "kinetics(label='CH3NH <=> CH2NH2',",
                          "         Tmin=(300, 'K'), Tmax=(3000, 'K'), Tcount=50)",
                          ]
        with open(input_path, 'r') as f:
            lines = f.readlines()
        for expected_line in expected_lines:
            self.assertIn(expected_line + '\n', lines, f"Expected line '{expected_line}' not found in {input_path}")

    def test_lone_pair_species_uses_adjacency_list(self):
        """A lone-pair singlet (singlet carbene [CH2], mult 1) whose SMILES round-trips to a different
        multiplicity must be written to Arkane as an adjacency list, not SMILES + spinMultiplicity —
        the latter re-perceives [CH2] as a u2 biradical, violating Hund's rule when Arkane saves the
        thermo library. Normal species must still use SMILES."""
        ch2 = ARCSpecies(label='R2', smiles='[CH2]', multiplicity=1)
        h2o = ARCSpecies(label='P1', smiles='O', multiplicity=1)
        adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir,
                                output_dict={}, species=[ch2, h2o], sp_level=Level('gfn2'))
        content = adapter.render_arkane_input_template(statmech_dir=self.tmpdir)
        self.assertIn('adjacencyList(', content)
        self.assertIn('1 C u0 p1', content)              # correct singlet-carbene adjlist
        self.assertNotIn("SMILES('[CH2]')", content)     # must NOT use the lossy SMILES
        self.assertIn("structure=SMILES('O')", content)  # normal species unchanged

    def test_kinetics_input_declares_reaction_species_without_compute_thermo(self):
        """A reactant/product carrying ``compute_thermo=False`` must still be declared as a
        ``species(...)`` line in a rendered kinetics input. Otherwise the ``reaction(...)`` block
        references a species Arkane never declared, and Arkane raises ``KeyError`` on the label
        (``arkane/input.py`` builds ``reactants`` from the declared-species dict). A species that no
        reaction names must still be excluded by ``compute_thermo=False``."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C[NH]', compute_thermo=False)],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]N', compute_thermo=False)])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True)
        spc_x = ARCSpecies(label='X', smiles='O', compute_thermo=False)
        adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir,
                                output_dict=dict(), sp_level=Level('gfn2'),
                                species=rxn.r_species + rxn.p_species + [rxn.ts_species, spc_x],
                                reactions=[rxn])
        content = adapter.render_arkane_input_template(statmech_dir=self.tmpdir)
        self.assertIn("species('R',", content)
        self.assertIn("species('P',", content)
        self.assertNotIn("species('X',", content)


class TestArkaneOutputParsing(unittest.TestCase):
    """Tests for parsing functions that read Arkane output.py content."""

    kinetics_output_content = """
conformer(label='TS0', E0=(50.0, 'kJ/mol'), modes=[], spin_multiplicity=2, optical_isomers=1)

kinetics(
    label = 'nitroethane <=> ethyl_nitrite',
    kinetics = Arrhenius(
        A = (5.0, 's^-1'),
        n = 1.0,
        Ea = (20.0, 'kJ/mol'),
        T0 = (1, 'K'),
        Tmin = (300, 'K'),
        Tmax = (2000, 'K'),
        comment = 'Fitted to 10 data points; dA = *|/ 1.1, dn = +|- 0.01, dEa = +|- 0.1 kJ/mol',
    ),
)
"""

    @staticmethod
    def isomerization_reaction() -> ARCReaction:
        """Build the real nitroethane <=> ethyl nitrite reaction with a TS species named 'TS0'."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='nitroethane', smiles='CC[N+](=O)[O-]')],
                          p_species=[ARCSpecies(label='ethyl_nitrite', smiles='CCON=O')])
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True)
        return rxn

    def test_parse_e0(self):
        """Test parse_e0 extracts E0 from conformer blocks."""
        content = """
conformer(
    label = 'CH4',
    E0 = (-88.8458, 'kJ/mol'),
    modes = [NonlinearRotor(symmetry=12)],
    spin_multiplicity = 1,
    optical_isomers = 1,
)
"""
        self.assertAlmostEqual(parse_e0('CH4', content), -88.8458)
        self.assertIsNone(parse_e0('missing_species', content))

    def test_parse_e0_positive(self):
        content = "conformer(label='CHO', E0=(44.0971, 'kJ/mol'), modes=[], spin_multiplicity=2, optical_isomers=1)"
        self.assertAlmostEqual(parse_e0('CHO', content), 44.0971)

    def test_parse_conformer_statmech(self):
        """Test extraction of external_symmetry and optical_isomers."""
        content = """
conformer(
    label = 'H2O',
    E0 = (-200.0, 'kJ/mol'),
    modes = [
        NonlinearRotor(
            inertia = ([1.0, 2.0, 3.0], 'amu*angstrom^2'),
            symmetry = 2,
        ),
    ],
    spin_multiplicity = 1,
    optical_isomers = 1,
)
"""
        spc = ARCSpecies(label='H2O', smiles='O')
        _parse_conformer_statmech(spc, content)
        self.assertEqual(spc.optical_isomers, 1)
        self.assertEqual(spc.external_symmetry, 2)

    def test_parse_conformer_statmech_linear(self):
        """Test with LinearRotor."""
        content = """
conformer(
    label = 'CO2',
    E0 = (-100.0, 'kJ/mol'),
    modes = [LinearRotor(inertia=(44.0, 'amu*angstrom^2'), symmetry=2)],
    spin_multiplicity = 1,
    optical_isomers = 1,
)
"""
        spc = ARCSpecies(label='CO2', smiles='O=C=O')
        _parse_conformer_statmech(spc, content)
        self.assertEqual(spc.external_symmetry, 2)
        self.assertEqual(spc.optical_isomers, 1)

    def test_parse_reaction_kinetics_with_uncertainties(self):
        """Test that dA, dn, dEa, n_data_points are parsed from the comment."""
        content = """
conformer(label='TS0', E0=(50.0, 'kJ/mol'), modes=[], spin_multiplicity=2, optical_isomers=1)

kinetics(
    label = 'CH4 + OH <=> CH3 + H2O',
    kinetics = Arrhenius(
        A = (1.2e10, 'cm^3/(mol*s)'),
        n = 2.5,
        Ea = (45.6, 'kJ/mol'),
        T0 = (1, 'K'),
        Tmin = (300, 'K'),
        Tmax = (3000, 'K'),
        comment = 'Fitted to 50 data points; dA = *|/ 1.48, dn = +|- 0.05, dEa = +|- 0.29 kJ/mol',
    ),
)
"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                     ARCSpecies(label='H2O', smiles='O')])
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True)
        parse_reaction_kinetics(rxn, content)
        self.assertIsNotNone(rxn.kinetics)
        self.assertAlmostEqual(rxn.kinetics['A'][0], 1.2e10)
        self.assertAlmostEqual(rxn.kinetics['n'], 2.5)
        self.assertAlmostEqual(rxn.kinetics['Ea'][0], 45.6)
        self.assertAlmostEqual(rxn.kinetics['dA'], 1.48)
        self.assertAlmostEqual(rxn.kinetics['dn'], 0.05)
        self.assertAlmostEqual(rxn.kinetics['dEa'], 0.29)
        self.assertEqual(rxn.kinetics['dEa_units'], 'kJ/mol')
        self.assertEqual(rxn.kinetics['n_data_points'], 50)

    def test_parse_reaction_kinetics_no_comment(self):
        """Kinetics without a comment should still parse A, n, Ea."""
        content = """
conformer(label='TS0', E0=(50.0, 'kJ/mol'), modes=[], spin_multiplicity=2, optical_isomers=1)

kinetics(
    label = 'nitroethane <=> ethyl_nitrite',
    kinetics = Arrhenius(
        A = (5.0, 's^-1'),
        n = 1.0,
        Ea = (20.0, 'kJ/mol'),
        T0 = (1, 'K'),
        Tmin = (300, 'K'),
        Tmax = (2000, 'K'),
    ),
)
"""
        rxn = self.isomerization_reaction()
        parse_reaction_kinetics(rxn, content)
        self.assertAlmostEqual(rxn.kinetics['A'][0], 5.0)
        self.assertAlmostEqual(rxn.kinetics['n'], 1.0)
        self.assertNotIn('dA', rxn.kinetics)

    def test_parse_reaction_kinetics_marks_an_irc_invalid_ts(self):
        """Kinetics of a TS that failed the IRC check are reported, and are labeled as invalid."""
        content = self.kinetics_output_content
        rxn = self.isomerization_reaction()
        rxn.ts_species.ts_checks['IRC'] = False
        rxn.ts_species.ts_checks['NMD'] = True
        parse_reaction_kinetics(rxn, content)
        self.assertAlmostEqual(rxn.kinetics['A'][0], 5.0)
        self.assertAlmostEqual(rxn.kinetics['Ea'][0], 20.0)
        self.assertIn(TS_IRC_FAILED_MARKER, rxn.kinetics['ts_validation'])
        self.assertIn(TS_IRC_FAILED_MARKER, rxn.kinetics['comment'])
        self.assertIn('Fitted to 10 data points', rxn.kinetics['comment'])

    def test_parse_reaction_kinetics_does_not_mark_an_unchecked_or_valid_ts(self):
        """Kinetics of a TS for which the IRC check was not performed or was passed are not labeled."""
        content = self.kinetics_output_content
        for irc_value in [None, True]:
            rxn = self.isomerization_reaction()
            rxn.ts_species.ts_checks['IRC'] = irc_value
            parse_reaction_kinetics(rxn, content)
            self.assertAlmostEqual(rxn.kinetics['A'][0], 5.0)
            self.assertNotIn('ts_validation', rxn.kinetics)
            self.assertNotIn(TS_IRC_FAILED_MARKER, rxn.kinetics['comment'])

    near_zero_freq_kinetics_output_content = """
conformer(
    label = 'TS0',
    E0 = (50.0, 'kJ/mol'),
    modes = [
        NonlinearRotor(inertia=([10.0, 20.0, 30.0], 'amu*angstrom^2'), symmetry=1),
        HarmonicOscillator(frequencies=([0.0, 3.2, 125.4, 1450.1, 3050.7], 'cm^-1')),
    ],
    spin_multiplicity = 1,
    optical_isomers = 1,
)

conformer(
    label = 'nitroethane',
    E0 = (-100.0, 'kJ/mol'),
    modes = [
        NonlinearRotor(inertia=([10.0, 20.0, 30.0], 'amu*angstrom^2'), symmetry=1),
        HarmonicOscillator(frequencies=([45.3, 610.2, 1500.0], 'cm^-1')),
    ],
    spin_multiplicity = 1,
    optical_isomers = 1,
)

kinetics(
    label = 'nitroethane <=> ethyl_nitrite',
    kinetics = Arrhenius(
        A = (5.0e20, 's^-1'),
        n = 1.0,
        Ea = (20.0, 'kJ/mol'),
        T0 = (1, 'K'),
        Tmin = (300, 'K'),
        Tmax = (2000, 'K'),
    ),
)
"""

    def test_find_unphysical_frequencies(self):
        """Near-zero harmonic frequencies are reported per conformer; physical ones are not."""
        content = self.near_zero_freq_kinetics_output_content
        self.assertEqual(find_unphysical_frequencies('TS0', content), [0.0, 3.2])
        self.assertEqual(find_unphysical_frequencies('nitroethane', content), [])
        self.assertEqual(find_unphysical_frequencies('missing_species', content), [])

    def test_find_unphysical_frequencies_at_the_threshold(self):
        """Modes just below the threshold, of either sign, are unphysical; a mode at it is not."""
        content = self.near_zero_freq_kinetics_output_content.replace('[0.0, 3.2, 125.4', '[4.99, -4.99, 5.0, 125.4')
        self.assertEqual(find_unphysical_frequencies('TS0', content), [4.99, -4.99])

    def test_find_unphysical_frequencies_reports_nan(self):
        """Arkane's sqrt of a slightly negative eigenvalue is nan, which compares False against any threshold."""
        content = self.near_zero_freq_kinetics_output_content.replace('[0.0, 3.2, 125.4', '[nan, 125.4')
        freqs = find_unphysical_frequencies('TS0', content)
        self.assertEqual(len(freqs), 1)
        self.assertTrue(math.isnan(freqs[0]))

    def parse_kinetics(self, content: str, rxn: ARCReaction | None = None) -> ARCReaction:
        """Run the adapter's kinetics parser over an Arkane ``output.py`` with ``content``."""
        statmech_dir = tempfile.mkdtemp(prefix='test_Arkane_kinetics_')
        self.addCleanup(shutil.rmtree, statmech_dir, ignore_errors=True)
        with open(os.path.join(statmech_dir, 'output.py'), 'w') as f:
            f.write(content)
        rxn = rxn or self.isomerization_reaction()
        adapter = ArkaneAdapter(output_directory=os.path.join(statmech_dir, 'output'),
                                calcs_directory=os.path.join(statmech_dir, 'calcs'),
                                output_dict=dict(),
                                bac_type=None,
                                species=rxn.r_species + rxn.p_species + [rxn.ts_species],
                                reactions=[rxn],
                                )
        adapter.parse_arkane_kinetics_output(statmech_dir)
        return rxn

    def test_kinetics_parsed_from_a_near_zero_frequency_conformer_are_discarded(self):
        """A rate coefficient whose TS carried a ~0 cm^-1 oscillator is discarded, with the reason in output.yml."""
        rxn = self.parse_kinetics(self.near_zero_freq_kinetics_output_content)
        self.assertIsNone(rxn.kinetics)
        self.assertIn('TS0: [0.0, 3.2] cm^-1', rxn.long_kinetic_description)

    def test_kinetics_discarded_for_a_product_only_offender(self):
        """A near-zero mode in a product, with a physical TS, also discards the rate coefficient."""
        physical_ts = self.near_zero_freq_kinetics_output_content.replace('[0.0, 3.2, 125.4', '[85.0, 125.4')
        content = physical_ts + self.near_zero_freq_kinetics_output_content[
            self.near_zero_freq_kinetics_output_content.index("conformer(\n    label = 'nitroethane'"):
            self.near_zero_freq_kinetics_output_content.index('kinetics(')].replace(
            "'nitroethane'", "'ethyl_nitrite'").replace('[45.3, 610.2', '[1.5, 610.2')
        rxn = self.parse_kinetics(content)
        self.assertIsNone(rxn.kinetics)
        self.assertIn('ethyl_nitrite: [1.5] cm^-1', rxn.long_kinetic_description)
        self.assertNotIn('TS0', rxn.long_kinetic_description)

    def test_discard_reason_does_not_stack_and_clears_once_resolved(self):
        """A reaction parsed again (as on a restart) carries the reason once, and none once its modes are physical."""
        rxn = self.parse_kinetics(self.near_zero_freq_kinetics_output_content)
        rxn = self.parse_kinetics(self.near_zero_freq_kinetics_output_content, rxn=rxn)
        self.assertEqual(rxn.long_kinetic_description.count('discarded'), 1)
        physical = self.near_zero_freq_kinetics_output_content.replace('[0.0, 3.2, 125.4', '[85.0, 125.4')
        rxn = self.parse_kinetics(physical, rxn=rxn)
        self.assertNotIn('discarded', rxn.long_kinetic_description)

    def test_kinetics_parsed_from_physical_conformers_are_kept(self):
        """Kinetics whose conformers carry only physical frequencies are kept as parsed."""
        content = self.near_zero_freq_kinetics_output_content.replace('[0.0, 3.2, 125.4', '[85.0, 125.4')
        rxn = self.parse_kinetics(content)
        self.assertAlmostEqual(rxn.kinetics['A'][0], 5.0e20)
        self.assertNotIn('discarded', rxn.long_kinetic_description)

    def test_parse_thermo_data_block_scalars_are_float(self):
        """Verify Tmin, Tmax, H298, S298 are parsed as floats, not strings."""
        block = """
            H298 = (-108.9, 'kJ/mol'),
            S298 = (218.4, 'J/(mol*K)'),
            Tmin = (10.0, 'K'),
            Tmax = (3000.0, 'K'),
        """
        result = parse_thermo_data_block(block)
        self.assertIsInstance(result['Tmin'], float)
        self.assertIsInstance(result['Tmax'], float)
        self.assertAlmostEqual(result['Tmin'], 10.0)
        self.assertAlmostEqual(result['Tmax'], 3000.0)

    def test_find_scalar_word_boundary(self):
        """The ``n`` parameter must not match ``Tmin`` or substrings in the comment."""
        # Simulate find_scalar with word boundary
        arr_block = "A = (1.0, 's^-1'), n = 2.5, Ea = (30.0, 'kJ/mol'), Tmin = (300, 'K')"
        pat = rf"\bn\s*=\s*([-+]?[\d.eE+-]+)"
        m = re.search(pat, arr_block)
        self.assertIsNotNone(m)
        self.assertAlmostEqual(float(m.group(1)), 2.5)


class TestArkaneSpeciesFileSymmetry(unittest.TestCase):
    """Tests for passing a user-given external symmetry number and optical isomer count to Arkane."""

    def setUp(self):
        """Create a fresh scratch directory for each test."""
        self.tmpdir = tempfile.mkdtemp(prefix='test_Arkane_symmetry_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)

    @staticmethod
    def conformer_output(label: str, symmetry: int, optical_isomers: int) -> str:
        """
        Build a minimal Arkane ``output.py`` conformer block.

        Args:
            label (str): The species label.
            symmetry (int): The external symmetry number Arkane reports.
            optical_isomers (int): The number of optical isomers Arkane reports.

        Returns:
            str: The conformer block.
        """
        return f"""
conformer(
    label = '{label}',
    E0 = (-100.0, 'kJ/mol'),
    modes = [
        NonlinearRotor(
            inertia = ([1.0, 2.0, 3.0], 'amu*angstrom^2'),
            symmetry = {symmetry},
        ),
    ],
    spin_multiplicity = 1,
    optical_isomers = {optical_isomers},
)
"""

    def render(self, species: ARCSpecies, is_ts: bool = False) -> str:
        """
        Generate the Arkane species (or TS) file for a species and return its content.

        Args:
            species (ARCSpecies): The species to render.
            is_ts (bool, optional): Whether to render it through ``generate_ts_files``.

        Returns:
            str: The content of the generated file.
        """
        output_dict = {species.label: {'paths': {'freq': '/path/freq.out', 'sp': '/path/sp.out', 'composite': ''}}}
        if is_ts:
            rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C[NH]')],
                              p_species=[ARCSpecies(label='P', smiles='[CH2]N')])
            rxn.ts_species = species
            adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir,
                                    output_dict=output_dict, species=list(), reactions=[rxn])
            adapter.generate_ts_files(statmech_dir=self.tmpdir, skip_rotors=True)
            file_path = os.path.join(self.tmpdir, 'TSs', f'{species.label}.py')
        else:
            adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir,
                                    output_dict=output_dict, species=[species])
            adapter.generate_species_files(statmech_dir=self.tmpdir, skip_rotors=True)
            file_path = os.path.join(self.tmpdir, 'species', f'{species.label}.py')
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()

    def test_user_values_are_passed_to_arkane(self):
        """A user-given external symmetry and optical isomer count are written to the species file."""
        spc = ARCSpecies(label='CHFClBr', smiles='FC(Cl)Br', external_symmetry=1, optical_isomers=2)
        content = self.render(spc)
        self.assertIn('externalSymmetry = 1\n', content)
        self.assertIn('opticalIsomers = 2\n', content)

    def test_only_external_symmetry_given(self):
        """Only the given value is written; Arkane determines the other."""
        spc = ARCSpecies(label='NH3', smiles='N', external_symmetry=3)
        content = self.render(spc)
        self.assertIn('externalSymmetry = 3\n', content)
        self.assertNotIn('opticalIsomers', content)

    def test_only_optical_isomers_given(self):
        """Only the given value is written; Arkane determines the other."""
        spc = ARCSpecies(label='NH3', smiles='N', optical_isomers=1)
        content = self.render(spc)
        self.assertIn('opticalIsomers = 1\n', content)
        self.assertNotIn('externalSymmetry', content)

    def test_no_user_values(self):
        """Without user values the species file leaves both to Arkane."""
        spc = ARCSpecies(label='NH3', smiles='N')
        expected = ("#!/usr/bin/env python\n# -*- coding: utf-8 -*-\n\nlinear = False\nspinMultiplicity = 1\n"
                    "spin_multiplicity = 1\n\nenergy = Log('/path/sp.out')\ngeometry = Log('/path/freq.out')\n"
                    "frequencies = Log('/path/freq.out')\n\n\n")
        self.assertEqual(self.render(spc), expected)

    def test_ts_species_file(self):
        """A TS file in the TSs directory carries the TS multiplicity under both keys and its user-given values."""
        ts = ARCSpecies(label='TS0', is_ts=True, multiplicity=2, optical_isomers=2)
        content = self.render(ts, is_ts=True)
        self.assertIn('spinMultiplicity = 2\n', content)
        self.assertIn('spin_multiplicity = 2\n', content)
        self.assertIn('opticalIsomers = 2\n', content)
        self.assertNotIn('externalSymmetry', content)

    def test_multiplicity_is_written_under_both_keys(self):
        """The species multiplicity is written as both spinMultiplicity and spin_multiplicity."""
        spc = ARCSpecies(label='CH3', smiles='[CH3]')
        content = self.render(spc)
        self.assertIn('spinMultiplicity = 2\n', content)
        self.assertIn('spin_multiplicity = 2\n', content)

    def test_unknown_multiplicity_is_not_written(self):
        """A TS whose multiplicity is unknown gets neither multiplicity key, so Arkane reads it from the log."""
        ts = ARCSpecies(label='TS0', is_ts=True)
        self.assertIsNone(ts.multiplicity)
        content = self.render(ts, is_ts=True)
        self.assertNotIn('spinMultiplicity', content)
        self.assertNotIn('spin_multiplicity', content)

    def test_values_adopted_from_arkane_are_not_passed_back(self):
        """Values parsed from an Arkane run are reported but never written to a later species file."""
        spc = ARCSpecies(label='NH3', smiles='N')
        _parse_conformer_statmech(spc, self.conformer_output('NH3', symmetry=3, optical_isomers=1))
        self.assertEqual(spc.external_symmetry, 3)
        self.assertEqual(spc.optical_isomers, 1)
        content = self.render(spc)
        self.assertNotIn('externalSymmetry', content)
        self.assertNotIn('opticalIsomers', content)

    def test_adopted_values_follow_the_latest_arkane_run(self):
        """A value adopted from Arkane is replaced by the next run, while a user value never is."""
        spc = ARCSpecies(label='NH3', smiles='N', optical_isomers=1)
        _parse_conformer_statmech(spc, self.conformer_output('NH3', symmetry=3, optical_isomers=2))
        self.assertEqual(spc.external_symmetry, 3)
        self.assertEqual(spc.optical_isomers, 1)
        _parse_conformer_statmech(spc, self.conformer_output('NH3', symmetry=1, optical_isomers=2))
        self.assertEqual(spc.external_symmetry, 1)
        self.assertEqual(spc.optical_isomers, 1)

    def test_restart_round_trip_keeps_only_user_values(self):
        """After an as_dict/from_dict round trip a user value is still passed to Arkane and an adopted one is not."""
        spc = ARCSpecies(label='NH3', smiles='N', external_symmetry=3)
        _parse_conformer_statmech(spc, self.conformer_output('NH3', symmetry=3, optical_isomers=1))
        restarted = ARCSpecies(species_dict=spc.as_dict())
        self.assertEqual(restarted.external_symmetry, 3)
        self.assertIsNone(restarted.optical_isomers)
        content = self.render(restarted)
        self.assertIn('externalSymmetry = 3\n', content)
        self.assertNotIn('opticalIsomers', content)

    def test_disagreeing_arkane_value_is_warned_and_the_user_value_kept(self):
        """An Arkane output value that differs from the user's is logged, and the user's value stays."""
        spc = ARCSpecies(label='NH3', smiles='N', external_symmetry=3, optical_isomers=1)
        with self.assertLogs('arc', level='WARNING') as cm:
            _parse_conformer_statmech(spc, self.conformer_output('NH3', symmetry=1, optical_isomers=1))
        self.assertEqual(len(cm.output), 1)
        self.assertIn('NH3', cm.output[0])
        self.assertIn('external_symmetry of 3', cm.output[0])
        self.assertIn('reports 1', cm.output[0])
        self.assertEqual(spc.external_symmetry, 3)
        self.assertEqual(spc.optical_isomers, 1)
        self.assertEqual(spc.statmech_derived, set())

    def test_agreeing_arkane_value_is_not_warned(self):
        """An Arkane output value equal to the user's logs no warning."""
        spc = ARCSpecies(label='NH3', smiles='N', external_symmetry=3, optical_isomers=1)
        with self.assertNoLogs('arc', level='WARNING'):
            _parse_conformer_statmech(spc, self.conformer_output('NH3', symmetry=3, optical_isomers=1))
        self.assertEqual(spc.statmech_derived, set())

    def test_kinetics_output_adopts_derived_values_and_keeps_user_values(self):
        """Parsing a kinetics output adopts Arkane's values for reactants, products and the TS, but not the user's."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='nitroethane', smiles='CC[N+](=O)[O-]', optical_isomers=1)],
                          p_species=[ARCSpecies(label='ethyl_nitrite', smiles='CCON=O')])
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True, external_symmetry=1)
        content = (self.conformer_output('nitroethane', symmetry=1, optical_isomers=2)
                   + self.conformer_output('ethyl_nitrite', symmetry=1, optical_isomers=2)
                   + self.conformer_output('TS0', symmetry=1, optical_isomers=2))
        with open(os.path.join(self.tmpdir, 'output.py'), 'w', encoding='utf-8') as f:
            f.write(content)
        adapter = ArkaneAdapter(output_directory=os.path.join(self.tmpdir, 'output'),
                                calcs_directory=os.path.join(self.tmpdir, 'calcs'),
                                output_dict=dict(),
                                bac_type=None,
                                species=rxn.r_species + rxn.p_species,
                                reactions=[rxn],
                                )
        with self.assertLogs('arc', level='WARNING') as cm:
            adapter.parse_arkane_kinetics_output(self.tmpdir)
        self.assertEqual(len([line for line in cm.output if 'optical_isomers of 1' in line]), 1)
        nitroethane, ethyl_nitrite, ts = rxn.r_species[0], rxn.p_species[0], rxn.ts_species
        self.assertEqual((nitroethane.external_symmetry, nitroethane.optical_isomers), (1, 1))
        self.assertEqual(nitroethane.statmech_derived, {'external_symmetry'})
        self.assertEqual((ethyl_nitrite.external_symmetry, ethyl_nitrite.optical_isomers), (1, 2))
        self.assertEqual(ethyl_nitrite.statmech_derived, {'external_symmetry', 'optical_isomers'})
        self.assertEqual((ts.external_symmetry, ts.optical_isomers), (1, 2))
        self.assertEqual(ts.statmech_derived, {'optical_isomers'})

    def test_arkane_uses_the_user_external_symmetry(self):
        """Arkane computes thermo with the user's external symmetry number instead of its own (1 for iC3H7)."""
        spc = ARCSpecies(label='iC3H7', smiles='C[CH]C', external_symmetry=2)
        opt_path = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out')
        calcs_directory = os.path.join(self.tmpdir, 'calcs')
        adapter = ArkaneAdapter(output_directory=os.path.join(self.tmpdir, 'output'),
                                calcs_directory=calcs_directory,
                                output_dict={'iC3H7': {'paths': {'freq': freq_path, 'sp': opt_path,
                                                                 'opt': opt_path, 'composite': ''}}},
                                bac_type=None,
                                species=[spc],
                                sp_level=Level('gfn2'),
                                )
        adapter.compute_thermo()
        output_path = os.path.join(calcs_directory, 'statmech', 'thermo', 'output.py')
        with open(output_path, 'r', encoding='utf-8') as f:
            block = _extract_conformer_block('iC3H7', f.read())
        self.assertIsNotNone(block)
        self.assertIn('symmetry = 2,', block)
        self.assertEqual(spc.external_symmetry, 2)
        self.assertEqual(spc.optical_isomers, 1)
        self.assertEqual(spc.statmech_derived, {'optical_isomers'})


class TestArkaneSpeciesFileGeometry(unittest.TestCase):
    """Tests for the log an Arkane species file reads the species geometry from."""

    @classmethod
    def setUpClass(cls):
        """Locate the xTB and Gaussian iC3H7 fixtures."""
        xtb_dir = os.path.join(ARC_TESTING_PATH, 'statmech', 'iC3H7_xtb')
        cls.xtb_opt = os.path.join(xtb_dir, 'opt_a1596', 'output.out')
        cls.xtb_freq = os.path.join(xtb_dir, 'freq_a1597', 'output.out')
        cls.gaussian_opt = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        cls.gaussian_freq = os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out')

    def setUp(self):
        """Create a fresh scratch directory for each test."""
        self.tmpdir = tempfile.mkdtemp(prefix='test_Arkane_geometry_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)

    def render(self, species: ARCSpecies, paths: dict, is_ts: bool = False) -> dict[str, str]:
        """
        Generate the Arkane species (or TS) file for a species and return the logs it points at.

        Args:
            species (ARCSpecies): The species to render.
            paths (dict): The species' ``paths`` entry of the ARC output dictionary.
            is_ts (bool, optional): Whether to render it through ``generate_ts_files``.

        Returns:
            dict[str, str]: The log path of each of ``energy``, ``geometry`` and ``frequencies``.
        """
        output_dict = {species.label: {'paths': paths}}
        if is_ts:
            rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C[NH]')],
                              p_species=[ARCSpecies(label='P', smiles='[CH2]N')])
            rxn.ts_species = species
            adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir,
                                    output_dict=output_dict, species=list(), reactions=[rxn])
            adapter.generate_ts_files(statmech_dir=self.tmpdir, skip_rotors=True)
            file_path = os.path.join(self.tmpdir, 'TSs', f'{species.label}.py')
        else:
            adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir,
                                    output_dict=output_dict, species=[species])
            adapter.generate_species_files(statmech_dir=self.tmpdir, skip_rotors=True)
            file_path = os.path.join(self.tmpdir, 'species', f'{species.label}.py')
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return dict(re.findall(r"^(energy|geometry|frequencies) = Log\('(.*)'\)$", content, re.MULTILINE))

    def test_xtb_frequency_log_without_a_geometry_reads_the_geometry_from_the_opt_log(self):
        """An xTB ``--hess`` output has no geometry, so Arkane reads it from the opt log and the frequencies from the freq log."""
        logs = self.render(ARCSpecies(label='iC3H7', smiles='C[CH]C'),
                           {'freq': self.xtb_freq, 'sp': self.xtb_opt, 'geo': self.xtb_opt, 'composite': ''})
        self.assertEqual(logs, {'energy': self.xtb_opt, 'geometry': self.xtb_opt, 'frequencies': self.xtb_freq})

    def xtb_ts_opt_output(self) -> str:
        """
        Write an xTB TS optimization output, the YAML file ARC's Sella runner produces, into the scratch directory.

        Returns:
            str: The path to the YAML file.
        """
        path = os.path.join(self.tmpdir, 'opt_ts', 'output.yml')
        os.makedirs(os.path.dirname(path))
        save_yaml_file(path=path, content={'coords': [[0.0, 0.0, 0.0], [0.0, 0.0, 1.1]], 'sp': -5.07})
        return path

    def xtb_opt_with_frequencies(self) -> str:
        """
        Write an xTB output that holds both a geometry and frequencies into the scratch directory.

        Returns:
            str: The path to the output file.
        """
        path = os.path.join(self.tmpdir, 'optfreq', 'output.out')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as out:
            for source in (self.xtb_opt, self.xtb_freq):
                with open(source, 'r', encoding='utf-8') as f:
                    out.write(f.read())
        return path

    def test_xtb_opt_log_with_frequencies_is_not_the_geometry_log(self):
        """An xTB opt log that also holds frequencies is not used as the geometry log of an xTB ``--hess`` freq log."""
        logs = self.render(ARCSpecies(label='iC3H7', smiles='C[CH]C'),
                           {'freq': self.xtb_freq, 'sp': self.xtb_opt, 'geo': self.xtb_opt_with_frequencies(),
                            'composite': ''})
        self.assertEqual(logs, {'energy': self.xtb_opt, 'geometry': self.xtb_freq, 'frequencies': self.xtb_freq})

    def test_xtb_ts_with_a_yaml_opt_output_keeps_the_geometry_in_the_frequency_log(self):
        """The YAML output of an xTB TS optimization is not an xTB log, so the TS file keeps the freq log."""
        ts = ARCSpecies(label='TS0', is_ts=True, multiplicity=2)
        logs = self.render(ts, {'freq': self.xtb_freq, 'sp': self.xtb_opt, 'geo': self.xtb_ts_opt_output(),
                                'composite': ''},
                           is_ts=True)
        self.assertEqual(logs['geometry'], self.xtb_freq)
        self.assertEqual(logs['frequencies'], self.xtb_freq)

    def test_xtb_frequency_log_with_a_gaussian_opt_log_keeps_the_geometry_in_the_frequency_log(self):
        """An opt log from another ESS is not used as the geometry of an xTB freq log."""
        logs = self.render(ARCSpecies(label='iC3H7', smiles='C[CH]C'),
                           {'freq': self.xtb_freq, 'sp': self.xtb_opt, 'geo': self.gaussian_opt, 'composite': ''})
        self.assertEqual(logs['geometry'], self.xtb_freq)
        self.assertEqual(logs['frequencies'], self.xtb_freq)

    def test_xtb_sp_log_with_a_geometry_is_the_geometry_log(self):
        """Without a freq log the frequencies come from the sp log, and an xTB sp log that has a geometry also supplies it."""
        geo = os.path.join(self.tmpdir, 'opt', 'output.out')
        os.makedirs(os.path.dirname(geo))
        shutil.copyfile(self.xtb_opt, geo)
        logs = self.render(ARCSpecies(label='iC3H7', smiles='C[CH]C'),
                           {'freq': '', 'sp': self.xtb_opt, 'geo': geo, 'composite': ''})
        self.assertEqual(logs['geometry'], self.xtb_opt)
        self.assertEqual(logs['frequencies'], self.xtb_opt)

    def test_gaussian_frequency_log_keeps_the_geometry_in_the_frequency_log(self):
        """A Gaussian freq log is both the geometry and the frequencies log even when the opt log is a different file."""
        logs = self.render(ARCSpecies(label='iC3H7', smiles='C[CH]C'),
                           {'freq': self.gaussian_freq, 'sp': self.gaussian_opt, 'geo': self.gaussian_opt,
                            'composite': ''})
        self.assertEqual(logs['geometry'], self.gaussian_freq)
        self.assertEqual(logs['frequencies'], self.gaussian_freq)

    def test_missing_opt_log_keeps_the_geometry_in_the_frequency_log(self):
        """Without a usable opt log the geometry stays in the freq log and the file is still written."""
        missing = os.path.join(self.tmpdir, 'no_such_dir', 'output.out')
        for geo in ({}, {'geo': ''}, {'geo': None}, {'geo': missing}):
            with self.subTest(geo=geo):
                paths = {'freq': self.xtb_freq, 'sp': self.xtb_opt, 'composite': ''}
                paths.update(geo)
                logs = self.render(ARCSpecies(label='iC3H7', smiles='C[CH]C'), paths)
                self.assertEqual(logs['geometry'], self.xtb_freq)
                self.assertEqual(logs['frequencies'], self.xtb_freq)

    def test_get_geometry_log_path(self):
        """The opt log is returned only for an xTB freq log without a geometry and an xTB opt log with one."""
        missing = os.path.join(self.tmpdir, 'missing.out')
        self.assertEqual(get_geometry_log_path(freq_path=self.xtb_freq, geo_path=self.xtb_opt), self.xtb_opt)
        self.assertEqual(get_geometry_log_path(freq_path=self.xtb_opt, geo_path=self.xtb_freq), self.xtb_opt)
        self.assertEqual(get_geometry_log_path(freq_path=self.gaussian_freq, geo_path=self.xtb_opt),
                         self.gaussian_freq)
        self.assertEqual(get_geometry_log_path(freq_path=self.xtb_freq, geo_path=self.gaussian_opt), self.xtb_freq)
        self.assertEqual(get_geometry_log_path(freq_path=self.xtb_freq, geo_path=self.xtb_ts_opt_output()),
                         self.xtb_freq)
        self.assertEqual(get_geometry_log_path(freq_path=self.xtb_freq, geo_path=self.xtb_freq), self.xtb_freq)
        self.assertEqual(get_geometry_log_path(freq_path=self.xtb_freq, geo_path=self.xtb_opt_with_frequencies()),
                         self.xtb_freq)
        self.assertEqual(get_geometry_log_path(freq_path=self.xtb_freq, geo_path=missing), self.xtb_freq)
        self.assertEqual(get_geometry_log_path(freq_path=missing, geo_path=self.xtb_opt), missing)
        self.assertEqual(get_geometry_log_path(freq_path='', geo_path=self.xtb_opt), '')

    def test_arkane_computes_statmech_from_an_xtb_frequency_log(self):
        """Arkane loads the conformer of a species whose frequencies come from an xTB ``--hess`` output."""
        spc = ARCSpecies(label='iC3H7', smiles='C[CH]C')
        calcs_directory = os.path.join(self.tmpdir, 'calcs')
        adapter = ArkaneAdapter(output_directory=os.path.join(self.tmpdir, 'output'),
                                calcs_directory=calcs_directory,
                                output_dict={'iC3H7': {'paths': {'freq': self.xtb_freq, 'sp': self.xtb_opt,
                                                                 'geo': self.xtb_opt, 'composite': ''}}},
                                bac_type=None,
                                species=[spc],
                                sp_level=Level('gfn2'),
                                )
        adapter.compute_thermo()
        output_path = os.path.join(calcs_directory, 'statmech', 'thermo', 'output.py')
        self.assertTrue(os.path.isfile(output_path))
        with open(output_path, 'r', encoding='utf-8') as f:
            block = _extract_conformer_block('iC3H7', f.read())
        self.assertIsNotNone(block)
        self.assertIn('symmetry = 1,', block)
        self.assertIn('optical_isomers = 1,', block)
        self.assertIn('spin_multiplicity = 2,', block)
        self.assertEqual(spc.external_symmetry, 1)
        self.assertEqual(spc.optical_isomers, 1)
        self.assertIn('HarmonicOscillator(', block)
        frequencies = re.search(r'frequencies = \(\[([^\]]*)\]', block)
        self.assertIsNotNone(frequencies)
        self.assertEqual(len(frequencies.group(1).split(',')), 24)
        self.assertIsNotNone(spc.thermo.S298)
        self.assertTrue(math.isfinite(spc.thermo.S298))
        self.assertAlmostEqual(spc.thermo.S298, 300.4, delta=1.0)


class TestCheckArkaneCorrections(unittest.TestCase):
    """Tests for check_arkane_aec and check_arkane_bacs logging and matching."""

    def setUp(self):
        self._temp_files = []

    def tearDown(self):
        for path in self._temp_files:
            if os.path.exists(path):
                os.remove(path)

    def _make_data_file(self, aec_entries=None, pbac_entries=None, mbac_entries=None):
        """Create a temporary data.py with given section entries."""
        lines = ['atom_energies = {']
        for entry in (aec_entries or []):
            lines.append(f'    "{entry}": {{}},')
        lines.append('}')
        lines.append('pbac = {')
        for entry in (pbac_entries or []):
            lines.append(f'    "{entry}": {{}},')
        lines.append('}')
        lines.append('mbac = {')
        for entry in (mbac_entries or []):
            lines.append(f'    "{entry}": {{}},')
        lines.append('}')
        lines.append('freq_dict = {')
        lines.append('}')
        f = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.py')
        f.write('\n'.join(lines))
        f.close()
        self._temp_files.append(f.name)
        return f.name

    def test_check_bacs_both_found_logs_info(self):
        """When both AEC and BAC match, check_arkane_bacs should log success and return True."""
        aec_key = "LevelOfTheory(method='b3lyp',basis='631g(d)',software='gaussian')"
        path = self._make_data_file(aec_entries=[aec_key], pbac_entries=[aec_key])
        level = Level(method='B3LYP', basis='6-31G(d)', software='gaussian')
        with unittest.mock.patch('arc.statmech.arkane.get_qm_corrections_files', return_value=[path]):
            with self.assertLogs('arc', level='INFO') as cm:
                result = check_arkane_bacs(sp_level=level, bac_type='p')
        self.assertTrue(result)
        self.assertTrue(any('AEC and PBAC' in msg for msg in cm.output))

    def test_check_bacs_aec_only_logs_warning(self):
        """When AEC matches but BAC doesn't, should warn about missing BAC."""
        aec_key = "LevelOfTheory(method='dlpnoccsd(t)',basis='def2tzvp',software='orca')"
        path = self._make_data_file(aec_entries=[aec_key], pbac_entries=[])
        level = Level(method='DLPNO-CCSD(T)', basis='def2-TZVP', software='orca')
        with unittest.mock.patch('arc.statmech.arkane.get_qm_corrections_files', return_value=[path]):
            with self.assertLogs('arc', level='WARNING') as cm:
                result = check_arkane_bacs(sp_level=level, bac_type='p')
        self.assertFalse(result)
        self.assertTrue(any('AEC' in msg and 'BAC' in msg for msg in cm.output))

    def test_check_bacs_neither_found_logs_warning(self):
        """When neither AEC nor BAC match, should warn about both missing."""
        path = self._make_data_file()
        level = Level(method='fake-method', basis='fake-basis')
        with unittest.mock.patch('arc.statmech.arkane.get_qm_corrections_files', return_value=[path]):
            with self.assertLogs('arc', level='WARNING') as cm:
                result = check_arkane_bacs(sp_level=level, bac_type='p')
        self.assertFalse(result)
        self.assertTrue(any('AEC' in msg or 'BAC' in msg for msg in cm.output))

    def test_check_bacs_mbac_type(self):
        """When bac_type='m', should search the mbac section."""
        key = "LevelOfTheory(method='b3lyp',basis='631g(d)',software='gaussian')"
        path = self._make_data_file(aec_entries=[key], mbac_entries=[key])
        level = Level(method='B3LYP', basis='6-31G(d)', software='gaussian')
        with unittest.mock.patch('arc.statmech.arkane.get_qm_corrections_files', return_value=[path]):
            with self.assertLogs('arc', level='INFO') as cm:
                result = check_arkane_bacs(sp_level=level, bac_type='m')
        self.assertTrue(result)
        self.assertTrue(any('MBAC' in msg for msg in cm.output))

    def test_check_aec_found_logs_info(self):
        """check_arkane_aec should log success when AEC matches."""
        aec_key = "LevelOfTheory(method='b3lyp',basis='631g(d)',software='gaussian')"
        path = self._make_data_file(aec_entries=[aec_key])
        level = Level(method='B3LYP', basis='6-31G(d)', software='gaussian')
        with unittest.mock.patch('arc.statmech.arkane.get_qm_corrections_files', return_value=[path]):
            with self.assertLogs('arc', level='INFO') as cm:
                result = check_arkane_aec(sp_level=level)
        self.assertTrue(result)
        self.assertTrue(any('AEC' in msg and 'BAC disabled' in msg for msg in cm.output))

    def test_check_aec_not_found_logs_warning(self):
        """check_arkane_aec should warn when AEC doesn't match."""
        path = self._make_data_file()
        level = Level(method='fake-method', basis='fake-basis')
        with unittest.mock.patch('arc.statmech.arkane.get_qm_corrections_files', return_value=[path]):
            with self.assertLogs('arc', level='WARNING') as cm:
                result = check_arkane_aec(sp_level=level)
        self.assertFalse(result)
        self.assertTrue(any('AEC' in msg for msg in cm.output))

    def test_check_bacs_different_aec_and_bac_keys(self):
        """AEC and BAC can have different LevelOfTheory keys and both should match independently."""
        aec_key = "LevelOfTheory(method='dlpnoccsd(t)2023',basis='def2tzvp',software='orca')"
        bac_key = "LevelOfTheory(method='dlpnoccsd(t)2023',basis='def2tzvp')"
        path = self._make_data_file(aec_entries=[aec_key], pbac_entries=[bac_key])
        level = Level(method='DLPNO-CCSD(T)', basis='def2-TZVP', software='orca')
        with unittest.mock.patch('arc.statmech.arkane.get_qm_corrections_files', return_value=[path]):
            with self.assertLogs('arc', level='INFO') as cm:
                result = check_arkane_bacs(sp_level=level, bac_type='p')
        self.assertTrue(result)


class TestThermoFailureRecording(unittest.TestCase):
    """
    Contains unit tests for recording the species whose requested thermo Arkane did not compute.
    """

    ARKANE_TRACEBACK = ['Traceback (most recent call last):',
                        '  File "arkane/ess/xtb.py", line 135, in load_geometry',
                        'arkane.exceptions.LogError: Could not find geometry in freq_a12/output.out',
                        ]
    COSMETIC_STDERR = ['fatal: not a git repository (or any of the parent directories): .git',
                       '*** Open Babel Warning  in InChI code',
                       '  #1 :Accepted unusual valence(s): C(3)',
                       ]

    def setUp(self):
        """
        A method that is run before each unit test in this class.
        """
        self.tmpdir = tempfile.mkdtemp(prefix='test_Arkane_thermo_failure_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.opt_path = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        self.freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out')
        self.output_dict = {label: {'convergence': True, 'errors': '', 'warnings': '', 'info': '',
                                    'paths': {'freq': self.freq_path, 'sp': self.opt_path,
                                              'opt': self.opt_path, 'composite': ''}}
                            for label in ['spc_a', 'spc_b']}
        self.spc_a = ARCSpecies(label='spc_a', smiles='C[CH]C')
        self.spc_b = ARCSpecies(label='spc_b', smiles='C[CH]C')

    @staticmethod
    def thermo_block(label: str) -> str:
        """Return an Arkane ``output.py`` thermo block for a species."""
        return (f"thermo(\n    label = '{label}',\n    thermo = NASA(\n        polynomials = [],\n"
                f"        Tmin = (10, 'K'), Tmax = (3000, 'K'),\n    ),\n)\n\n")

    @staticmethod
    def thermo_data_block(label: str, prettified: bool = True) -> str:
        """
        Return an Arkane ``output.py`` thermo block holding a ``ThermoData``.

        Args:
            label (str): The species label.
            prettified (bool, optional): Whether the block is laid out as Arkane's ``prettify`` writes it,
                                         rather than on one line as the object's ``repr`` gives it.
        """
        if not prettified:
            return (f"thermo(label='{label}', thermo=ThermoData(Tdata=([300,400,500,600,800,1000,1500],'K'), "
                    f"Cpdata=([66.5,83.3,99.2,112.1,133.1,148.5,172.4],'J/(mol*K)'), H298=(90.8,'kJ/mol'), "
                    f"S298=(288.4,'J/(mol*K)'), Cp0=(33.2579,'J/(mol*K)'), CpInf=(224.491,'J/(mol*K)')))\n\n")
        return (f"thermo(\n    label = '{label}',\n    thermo = ThermoData(\n"
                f"        Tdata = ([300, 400, 500, 600, 800, 1000, 1500], 'K'),\n"
                f"        Cpdata = ([66.5, 83.3, 99.2, 112.1, 133.1, 148.5, 172.4], 'J/(mol*K)'),\n"
                f"        H298 = (90.8, 'kJ/mol'),\n        S298 = (288.4, 'J/(mol*K)'),\n"
                f"        Cp0 = (33.2579, 'J/(mol*K)'),\n        CpInf = (224.491, 'J/(mol*K)'),\n    ),\n)\n\n")

    @staticmethod
    def thermo_data_block_in_calories(label: str, h298_unit: str = 'kcal/mol') -> str:
        """
        Return an Arkane ``output.py`` thermo block holding a ``ThermoData`` in kcal/mol and cal/(mol*K) with
        uncertainties, followed by an ``E0`` in kJ/mol, as Arkane writes an RMG-database estimate.

        Args:
            label (str): The species label.
            h298_unit (str, optional): The unit H298 is written in.
        """
        return (f"thermo(\n    label = '{label}',\n    thermo = ThermoData(\n"
                f"        Tdata = ([300, 400, 500, 600, 800, 1000, 1500], 'K'),\n"
                f"        Cpdata = ([15.9, 19.9, 23.7, 26.8, 31.8, 35.5, 41.2], 'cal/(mol*K)', '+|-', "
                f"[0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]),\n"
                f"        H298 = (21.5, '{h298_unit}', '+|-', 0.4),\n"
                f"        S298 = (69.3, 'cal/(mol*K)', '+|-', 0.5),\n"
                f"        Cp0 = (7.95, 'cal/(mol*K)'),\n        CpInf = (53.66, 'cal/(mol*K)'),\n"
                f"        E0 = (75, 'kJ/mol'),\n        comment = 'Thermo group additivity estimation',\n"
                f"    ),\n)\n\n")

    @staticmethod
    def thermo_entry(h298: float) -> dict:
        """Return a ``thermo.yaml`` entry as ARC's thermo script writes it."""
        return {'H298': h298, 'S298': 290.0, 'data': 'NASA()'}

    def run_thermo(self,
                   output_py: str,
                   thermo_yaml: dict,
                   stderr: list,
                   species: list | None = None,
                   e0_only: bool = False,
                   ) -> ArkaneAdapter:
        """
        Run ``compute_thermo`` with Arkane and ARC's thermo script replaced by stubs that write their files.

        Args:
            output_py (str): The content the Arkane stub writes to ``output.py``.
            thermo_yaml (dict): The content the thermo script stub writes to ``thermo.yaml``.
            stderr (list): The stderr lines the Arkane stub returns.
            species (list, optional): The species to compute thermo for, ``spc_a`` and ``spc_b`` by default.
            e0_only (bool, optional): Whether to only compute E0.

        Returns:
            ArkaneAdapter: The adapter that ran.
        """
        calcs_dir = os.path.join(self.tmpdir, 'calcs')
        statmech_dir = os.path.join(calcs_dir, 'statmech', 'thermo')

        def execute_command_stub(command, **kwargs):
            """Write the file Arkane or the thermo script would write, and return its output streams."""
            if 'save_arkane_thermo' in command:
                save_yaml_file(path=os.path.join(statmech_dir, 'thermo.yaml'), content=thermo_yaml)
                return list(), list()
            with open(os.path.join(statmech_dir, 'output.py'), 'w') as f:
                f.write(output_py)
            return ['ok'], stderr

        adapter = ArkaneAdapter(output_directory=os.path.join(self.tmpdir, 'output'),
                                calcs_directory=calcs_dir,
                                output_dict=self.output_dict,
                                bac_type=None,
                                species=species or [self.spc_a, self.spc_b],
                                sp_level=Level('gfn2'),
                                )
        with unittest.mock.patch('arc.statmech.arkane.execute_command', side_effect=execute_command_stub):
            adapter.compute_thermo(e0_only=e0_only)
        return adapter

    def test_empty_output_py_records_every_requested_species_as_failed(self):
        """An empty output.py fails the run: its Arkane error line is logged as an error and recorded per species."""
        with self.assertLogs('arc', level='WARNING') as logs:
            self.run_thermo(output_py='', thermo_yaml=dict(), stderr=self.ARKANE_TRACEBACK)
        self.assertEqual({record.levelno for record in logs.records if 'LogError' in record.getMessage()},
                         {logging.ERROR})
        messages = [record.getMessage() for record in logs.records]
        self.assertIn('Arkane run failed: arkane.exceptions.LogError: Could not find geometry in '
                      'freq_a12/output.out [+2 more stderr line(s)]', messages)
        for label in ['spc_a', 'spc_b']:
            self.assertIn(f'No thermo was read for species {label}; Arkane reported: '
                          f'arkane.exceptions.LogError: Could not find geometry in freq_a12/output.out', messages)
            self.assertEqual(self.output_dict[label]['errors'],
                             'Error: thermo was not computed; Arkane reported: '
                             'arkane.exceptions.LogError: Could not find geometry in freq_a12/output.out; ')
            self.assertIs(self.output_dict[label]['convergence'], True)

    def test_a_species_missing_without_an_arkane_error_records_the_bare_message(self):
        """A requested species that got no thermo, in a run whose stderr holds no error, records no Arkane line."""
        with self.assertLogs('arc', level='ERROR') as logs:
            self.run_thermo(output_py=self.thermo_block('spc_a') + self.thermo_block('spc_b'),
                            thermo_yaml={'spc_a': self.thermo_entry(h298=89.5)},
                            stderr=self.COSMETIC_STDERR)
        self.assertEqual([record.getMessage() for record in logs.records], ['No thermo was read for species spc_b'])
        self.assertEqual(self.output_dict['spc_a']['errors'], '')
        self.assertEqual(self.output_dict['spc_b']['errors'], THERMO_NOT_COMPUTED_MESSAGE)

    def test_partial_output_py_keeps_the_thermo_arkane_computed(self):
        """A species whose thermo Arkane wrote before failing keeps it; only the other one is a failure."""
        self.run_thermo(output_py=self.thermo_block('spc_a'),
                        thermo_yaml={'spc_a': self.thermo_entry(h298=89.5)},
                        stderr=['Traceback (most recent call last):', 'ValueError: Hund rule violated'])
        self.assertAlmostEqual(self.spc_a.thermo.H298, 89.5)
        self.assertEqual(self.output_dict['spc_a']['errors'], '')
        self.assertIsNone(self.spc_b.thermo.H298)
        self.assertEqual(self.output_dict['spc_b']['errors'],
                         'Error: thermo was not computed; Arkane reported: ValueError: Hund rule violated; ')

    def test_cosmetic_stderr_with_a_complete_output_py_records_no_failure(self):
        """Cosmetic stderr never fails a run whose output.py holds every species' thermo."""
        with self.assertNoLogs('arc', level='ERROR'):
            self.run_thermo(output_py=self.thermo_block('spc_a') + self.thermo_block('spc_b'),
                            thermo_yaml={'spc_a': self.thermo_entry(h298=89.5),
                                         'spc_b': self.thermo_entry(h298=90.5)},
                            stderr=self.COSMETIC_STDERR)
        self.assertAlmostEqual(self.spc_b.thermo.H298, 90.5)
        for label in ['spc_a', 'spc_b']:
            self.assertEqual(self.output_dict[label]['errors'], '')

    def test_a_successful_run_removes_an_earlier_thermo_failure(self):
        """A run that delivers the thermo removes the earlier run's record and keeps the other errors."""
        self.run_thermo(output_py='', thermo_yaml=dict(), stderr=self.ARKANE_TRACEBACK)
        self.assertIn(THERMO_NOT_COMPUTED_MESSAGE, self.output_dict['spc_a']['errors'])
        other_error = 'Error: ESS troubleshooting attempts exhausted for spc_a opt; '
        self.output_dict['spc_a']['errors'] += other_error
        self.output_dict['spc_b']['errors'] = THERMO_NOT_COMPUTED_MESSAGE + other_error
        self.run_thermo(output_py=self.thermo_block('spc_a') + self.thermo_block('spc_b'),
                        thermo_yaml={'spc_a': self.thermo_entry(h298=89.5),
                                     'spc_b': self.thermo_entry(h298=90.5)},
                        stderr=list())
        self.assertEqual(self.output_dict['spc_a']['errors'], other_error)
        self.assertEqual(self.output_dict['spc_b']['errors'], other_error)

    def test_two_failed_runs_leave_one_thermo_failure(self):
        """A second failed run replaces the first run's record rather than adding to it."""
        self.run_thermo(output_py='', thermo_yaml=dict(), stderr=self.ARKANE_TRACEBACK)
        self.run_thermo(output_py='', thermo_yaml=dict(),
                        stderr=['Traceback (most recent call last):', 'ValueError: Hund rule violated'])
        for label in ['spc_a', 'spc_b']:
            self.assertEqual(self.output_dict[label]['errors'],
                             'Error: thermo was not computed; Arkane reported: ValueError: Hund rule violated; ')

    def mixed_thermo_outputs(self) -> dict:
        """
        Return ``output.py`` contents holding a NASA block for ``spc_a`` and a ThermoData block for ``spc_b``.

        Returns:
            dict: Keys are (block order, ThermoData layout) descriptions, values are the ``output.py`` contents.
        """
        outputs = dict()
        for layout, prettified in [('prettified', True), ('one line', False)]:
            thermo_data_block = self.thermo_data_block('spc_b', prettified=prettified)
            outputs[('NASA block first', layout)] = self.thermo_block('spc_a') + thermo_data_block
            outputs[('ThermoData block first', layout)] = thermo_data_block + self.thermo_block('spc_a')
        return outputs

    def test_a_thermo_data_block_is_assigned_only_to_its_own_species(self):
        """A species with a NASA block is not assigned the ThermoData block of the species next to it."""
        for (order, layout), output_py in self.mixed_thermo_outputs().items():
            with self.subTest(order=order, layout=layout):
                spc_a = ARCSpecies(label='spc_a', smiles='C[CH]C')
                spc_b = ARCSpecies(label='spc_b', smiles='C[CH]C')
                self.assertFalse(parse_species_thermo(spc_a, output_py))
                self.assertIsNone(spc_a.thermo.H298)
                self.assertIsNone(spc_a.thermo.S298)
                self.assertTrue(parse_species_thermo(spc_b, output_py))
                self.assertAlmostEqual(spc_b.thermo.H298, 90.8)
                self.assertAlmostEqual(spc_b.thermo.S298, 288.4)
                self.assertEqual(spc_b.thermo.Tdata, ([300.0, 400.0, 500.0, 600.0, 800.0, 1000.0, 1500.0], 'K'))
                self.assertEqual(spc_b.thermo.Cpdata, ([66.5, 83.3, 99.2, 112.1, 133.1, 148.5, 172.4], 'J/(mol*K)'))
                self.assertEqual(spc_b.thermo.Cp0, (33.2579, 'J/(mol*K)'))
                self.assertEqual(spc_b.thermo.CpInf, (224.491, 'J/(mol*K)'))

    def test_a_thermo_data_block_in_calories_is_converted(self):
        """Each ThermoData quantity is converted from its own unit, and its uncertainty is ignored."""
        spc_b = ARCSpecies(label='spc_b', smiles='C[CH]C')
        self.assertTrue(parse_species_thermo(spc_b, self.thermo_data_block_in_calories('spc_b')))
        self.assertAlmostEqual(spc_b.thermo.H298, 89.956)
        self.assertAlmostEqual(spc_b.thermo.S298, 289.9512)
        self.assertEqual(spc_b.thermo.Cpdata[1], 'J/(mol*K)')
        for cp, expected in zip(spc_b.thermo.Cpdata[0], [66.5256, 83.2616, 99.1608, 112.1312, 133.0512, 148.532,
                                                         172.3808]):
            self.assertAlmostEqual(cp, expected)
        self.assertAlmostEqual(spc_b.thermo.Cp0[0], 33.2628)
        self.assertAlmostEqual(spc_b.thermo.CpInf[0], 224.51344)
        self.assertEqual(spc_b.thermo.Tdata, ([300.0, 400.0, 500.0, 600.0, 800.0, 1000.0, 1500.0], 'K'))

    def test_a_thermo_data_block_in_an_unknown_unit_is_refused(self):
        """A ThermoData quantity in a unit ARC does not convert refuses the block, with an error logged."""
        spc_b = ARCSpecies(label='spc_b', smiles='C[CH]C')
        with self.assertLogs('arc', level='ERROR') as logs:
            self.assertFalse(parse_species_thermo(spc_b, self.thermo_data_block_in_calories('spc_b', h298_unit='kcal')))
        self.assertEqual([record.getMessage() for record in logs.records],
                         ["Refusing an Arkane ThermoData block: its H298 is given in 'kcal', which ARC does not "
                          "convert to kJ/mol."])
        self.assertIsNone(spc_b.thermo.H298)
        self.assertIsNone(spc_b.thermo.S298)

    def test_thermo_read_from_a_thermo_data_block_is_exported(self):
        """A species whose thermo comes from a ThermoData block alone is written to output.yml with its values."""
        self.run_thermo(output_py=self.thermo_block('spc_a') + self.thermo_data_block('spc_b'),
                        thermo_yaml={'spc_a': self.thermo_entry(h298=89.5)},
                        stderr=list())
        self.assertEqual(self.output_dict['spc_b']['errors'], '')
        thermo = _spc_to_dict(self.spc_b, self.output_dict, self.tmpdir)['thermo']
        self.assertAlmostEqual(thermo['h298_kj_mol'], 90.8)
        self.assertAlmostEqual(thermo['s298_j_mol_k'], 288.4)
        self.assertEqual(thermo['thermo_points'],
                         [{'temperature_k': t, 'cp_j_mol_k': cp}
                          for t, cp in zip([300.0, 400.0, 500.0, 600.0, 800.0, 1000.0, 1500.0],
                                           [66.5, 83.3, 99.2, 112.1, 133.1, 148.5, 172.4])])
        self.assertIsNone(thermo['nasa_low'])
        self.assertIsNone(thermo['nasa_high'])

    def test_thermo_read_from_a_thermo_data_block_holds_only_this_run(self):
        """A species whose thermo a rerun reads from a ThermoData block keeps nothing from the earlier run."""
        earlier = {**self.thermo_entry(h298=90.5),
                   'nasa_low': {'tmin_k': 10.0, 'tmax_k': 1000.0, 'coeffs': [1.0] * 7},
                   'nasa_high': {'tmin_k': 1000.0, 'tmax_k': 3000.0, 'coeffs': [2.0] * 7},
                   'thermo_points': [{'temperature_k': 300.0, 'cp_j_mol_k': 70.0}]}
        self.run_thermo(output_py=self.thermo_block('spc_a') + self.thermo_block('spc_b'),
                        thermo_yaml={'spc_a': self.thermo_entry(h298=89.5), 'spc_b': earlier},
                        stderr=list())
        self.assertIsNotNone(self.spc_b.thermo.nasa_low)
        self.run_thermo(output_py=self.thermo_block('spc_a') + self.thermo_data_block('spc_b'),
                        thermo_yaml={'spc_a': self.thermo_entry(h298=89.5)},
                        stderr=list())
        self.assertAlmostEqual(self.spc_b.thermo.H298, 90.8)
        self.assertAlmostEqual(self.spc_b.thermo.S298, 288.4)
        self.assertIsNone(self.spc_b.thermo.data)
        self.assertIsNone(self.spc_b.thermo.nasa_low)
        self.assertIsNone(self.spc_b.thermo.nasa_high)
        self.assertIsNone(self.spc_b.thermo.thermo_points)

    def test_a_neighbouring_thermo_data_block_does_not_hide_a_thermo_failure(self):
        """A species missing from thermo.yaml is recorded as failed whichever side of it a ThermoData block lies."""
        for (order, layout), output_py in self.mixed_thermo_outputs().items():
            with self.subTest(order=order, layout=layout):
                self.spc_a = ARCSpecies(label='spc_a', smiles='C[CH]C')
                self.spc_b = ARCSpecies(label='spc_b', smiles='C[CH]C')
                for label in ['spc_a', 'spc_b']:
                    self.output_dict[label]['errors'] = ''
                with self.assertLogs('arc', level='ERROR'):
                    self.run_thermo(output_py=output_py,
                                    thermo_yaml={'spc_b': self.thermo_entry(h298=90.8)},
                                    stderr=list())
                self.assertIsNone(self.spc_a.thermo.H298)
                self.assertEqual(self.output_dict['spc_a']['errors'], THERMO_NOT_COMPUTED_MESSAGE)
                self.assertAlmostEqual(self.spc_b.thermo.H298, 90.8)
                self.assertEqual(self.output_dict['spc_b']['errors'], '')

    def test_a_failed_rerun_removes_the_thermo_of_the_earlier_run(self):
        """A species whose thermo a rerun did not compute keeps no thermo from the run before, nor exports it."""
        nasa = {'nasa_low': {'tmin_k': 10.0, 'tmax_k': 1000.0, 'coeffs': [1.0] * 7},
                'nasa_high': {'tmin_k': 1000.0, 'tmax_k': 3000.0, 'coeffs': [2.0] * 7}}
        self.run_thermo(output_py=self.thermo_block('spc_a') + self.thermo_block('spc_b'),
                        thermo_yaml={'spc_a': {**self.thermo_entry(h298=89.5), **nasa},
                                     'spc_b': {**self.thermo_entry(h298=90.5), **nasa}},
                        stderr=list())
        for spc in [self.spc_a, self.spc_b]:
            self.assertIsNotNone(spc.thermo.H298)
            self.assertIsNotNone(spc.thermo.nasa_low)
            self.assertIsNotNone(_spc_to_dict(spc, self.output_dict, self.tmpdir)['thermo'])
        self.run_thermo(output_py='', thermo_yaml=dict(), stderr=self.ARKANE_TRACEBACK)
        for spc in [self.spc_a, self.spc_b]:
            self.assertIn(THERMO_NOT_COMPUTED_MESSAGE, self.output_dict[spc.label]['errors'])
            self.assertIs(self.output_dict[spc.label]['convergence'], True)
            self.assertIsNone(spc.thermo.H298)
            self.assertIsNone(spc.thermo.S298)
            self.assertIsNone(spc.thermo.data)
            self.assertIsNone(spc.thermo.nasa_low)
            self.assertIsNone(spc.thermo.nasa_high)
            self.assertIsNone(_spc_to_dict(spc, self.output_dict, self.tmpdir)['thermo'])

    def test_a_species_whose_thermo_was_not_requested_is_not_recorded(self):
        """A species with compute_thermo off gets no thermo() job, so missing thermo is not a failure."""
        self.spc_b.compute_thermo = False
        self.spc_b.thermo = ThermoData(H298=90.5, S298=290.0)
        self.run_thermo(output_py='', thermo_yaml=dict(), stderr=self.ARKANE_TRACEBACK)
        self.assertIn(THERMO_NOT_COMPUTED_MESSAGE, self.output_dict['spc_a']['errors'])
        self.assertEqual(self.output_dict['spc_b']['errors'], '')
        self.assertEqual(self.spc_b.thermo.H298, 90.5)
        self.assertEqual(self.spc_b.thermo.S298, 290.0)

    def test_an_e0_only_run_records_no_thermo_failure(self):
        """An E0-only run requests no thermo, so it records no thermo failure and leaves the thermo in place."""
        for spc in [self.spc_a, self.spc_b]:
            spc.thermo = ThermoData(H298=90.5, S298=290.0)
        self.run_thermo(output_py='', thermo_yaml=dict(), stderr=self.ARKANE_TRACEBACK, e0_only=True)
        for spc in [self.spc_a, self.spc_b]:
            self.assertEqual(self.output_dict[spc.label]['errors'], '')
            self.assertEqual(spc.thermo.H298, 90.5)
            self.assertEqual(spc.thermo.S298, 290.0)

    def test_real_arkane_failure_is_recorded(self):
        """Real Arkane, given a species whose frequency file it cannot read, fails and the failure is recorded."""
        unreadable_path = os.path.join(self.tmpdir, 'unreadable', 'output.out')
        os.makedirs(os.path.dirname(unreadable_path))
        with open(unreadable_path, 'w') as f:
            f.write('not an ESS output file\n')
        self.output_dict['spc_a']['paths'] = {'freq': unreadable_path, 'sp': unreadable_path,
                                              'opt': unreadable_path, 'composite': ''}
        adapter = ArkaneAdapter(output_directory=os.path.join(self.tmpdir, 'output'),
                                calcs_directory=os.path.join(self.tmpdir, 'calcs'),
                                output_dict=self.output_dict,
                                bac_type=None,
                                species=[self.spc_a, self.spc_b],
                                sp_level=Level('gfn2'),
                                )
        with self.assertLogs('arc', level='ERROR') as logs:
            adapter.compute_thermo()
        output_py = os.path.join(self.tmpdir, 'calcs', 'statmech', 'thermo', 'output.py')
        self.assertTrue(os.path.isfile(output_py))
        self.assertEqual(os.path.getsize(output_py), 0)
        self.assertTrue(any('Arkane run failed' in line for line in logs.output))
        for label in ['spc_a', 'spc_b']:
            self.assertTrue(self.output_dict[label]['errors'].startswith(
                f'{THERMO_NOT_COMPUTED_MESSAGE}Arkane reported: '))
            self.assertIs(self.output_dict[label]['convergence'], True)


class TestRunArkaneOutputPySignal(unittest.TestCase):
    """``run_arkane``'s pass/fail signal is whether a non-empty ``output.py``
    was produced — NOT whether stderr is empty. The stderr classification
    is now advisory (logged) but doesn't gate the return value.

    Pre-fix bug: complete Arkane runs were discarded because cosmetic
    stderr noise (git rev-parse failure, OpenBabel warnings) tripped
    a false-failure gate. Both the thermo and kinetics callers now
    use the same authoritative non-empty-output.py signal.
    """

    def setUp(self):
        self._run_arkane = run_arkane
        self.tmp = tempfile.mkdtemp(prefix='arkane-stderr-test-')
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # Pre-flight check in run_arkane requires input.py before the
        # subprocess fires.
        with open(os.path.join(self.tmp, 'input.py'), 'w') as f:
            f.write('# fake arkane input\n')

    def _create_output_py(self):
        with open(os.path.join(self.tmp, 'output.py'), 'w') as f:
            f.write('# fake arkane output\n')

    def _run_with_stderr(self, stderr_lines):
        with unittest.mock.patch('arc.statmech.arkane.execute_command',
                                 return_value=(['ok'], stderr_lines)):
            return self._run_arkane(self.tmp)

    # ---- output.py present: success regardless of stderr ----

    def test_empty_stderr_with_output_returns_true(self):
        self._create_output_py()
        self.assertTrue(self._run_with_stderr([]))

    def test_cosmetic_stderr_with_output_returns_true(self):
        """OpenBabel + git warnings are classified as cosmetic and don't gate."""
        self._create_output_py()
        self.assertTrue(self._run_with_stderr([
            'fatal: not a git repository (or any of the parent directories): .git',
            '*** Open Babel Warning  in InChI code',
            '  #1 :Accepted unusual valence(s): C(3)',
        ]))

    def test_real_error_with_output_returns_true_and_warns(self):
        """If output.py was produced, even a Python traceback in stderr
        doesn't fail the run — but it IS logged at WARNING so the
        operator sees it. This is the load-bearing change vs. the old
        behavior that would have returned False here.
        """
        self._create_output_py()
        with self.assertLogs('arc', level='WARNING') as logs:
            result = self._run_with_stderr([
                'Traceback (most recent call last):',
                'KeyError: "level_of_theory"',
            ])
        self.assertTrue(result, "output.py exists → success regardless of stderr")
        self.assertTrue(
            any('still produced output.py' in m for m in logs.output),
            f"expected the advisory warning to fire; got {logs.output}",
        )

    # ---- output.py missing: failure ----

    def test_missing_output_py_returns_false(self):
        """No output.py = Arkane never wrote its result. That's the
        only condition that should mean 'failure'."""
        self.assertFalse(self._run_with_stderr([]))

    def test_empty_output_py_returns_false_and_logs_the_arkane_error(self):
        """An empty output.py fails the run, and the Arkane error line is logged as an error."""
        with open(os.path.join(self.tmp, 'output.py'), 'w') as f:
            f.write('')
        with self.assertLogs('arc', level='WARNING') as logs:
            result = self._run_with_stderr([
                'Traceback (most recent call last):',
                'arkane.exceptions.LogError: Could not find geometry in freq_a12/output.out',
            ])
        self.assertFalse(result)
        self.assertEqual({record.levelno for record in logs.records if 'LogError' in record.getMessage()},
                         {logging.ERROR})
        self.assertIn('Arkane run failed: arkane.exceptions.LogError: Could not find geometry in '
                      'freq_a12/output.out [+1 more stderr line(s)]',
                      [record.getMessage() for record in logs.records])

    def test_missing_output_py_with_real_error_logs_both_diagnostics(self):
        """When output is missing AND stderr has real errors, log both
        — the operator gets cause (stderr) and effect (no output)."""
        with self.assertLogs('arc', level='ERROR') as logs:
            result = self._run_with_stderr([
                'Traceback (most recent call last):',
                'ImportError: rmgpy not installed',
            ])
        self.assertFalse(result)
        joined = '\n'.join(logs.output)
        self.assertIn('Arkane run failed', joined)
        self.assertIn('ImportError', joined)
        self.assertIn('was not created', joined)

    # ---- pre-flight checks still gate ----

    def test_missing_input_py_returns_false_pre_flight(self):
        """If the pre-flight finds no input.py, we never even run the
        subprocess — and return False without checking stderr."""
        os.unlink(os.path.join(self.tmp, 'input.py'))
        self.assertFalse(self._run_with_stderr([]))

    def test_missing_statmech_dir_returns_false_pre_flight(self):
        self.assertFalse(run_arkane('/nonexistent/dir'))


class TestClassifyArkaneStderr(unittest.TestCase):
    """Direct tests of the stderr-noise filter, independent of run_arkane."""

    def setUp(self):
        self._classify = _classify_arkane_stderr

    def test_empty_input_returns_empty(self):
        self.assertEqual(self._classify(None), [])
        self.assertEqual(self._classify([]), [])

    def test_only_cosmetic_lines_return_empty(self):
        self.assertEqual(self._classify([
            '==============================',
            '*** Open Babel Warning  in InChI code',
            '  #1 :Accepted unusual valence(s): C(3)',
            'fatal: not a git repository (or any of the parent directories): .git',
            '',  # blank lines also dropped
        ]), [])

    def test_real_lines_returned_stripped(self):
        result = self._classify([
            'fatal: not a git repository',
            '  KeyError: "level_of_theory"  ',
            '*** Open Babel Warning in InChI code',
        ])
        self.assertEqual(result, ['KeyError: "level_of_theory"'])


class TestSummarizeArkaneStderr(unittest.TestCase):
    """The stderr summarizer condenses a traceback to the salient exception line for arc.log."""

    def setUp(self):
        self._summarize = _summarize_arkane_stderr

    def test_empty(self):
        self.assertEqual(self._summarize([]), '')

    def test_picks_exception_line_over_conda_wrapper(self):
        lines = [
            'Traceback (most recent call last):',
            '  File ".../kinetics.py", line 183, in generate_kinetics',
            'ValueError: One or both of the barrier heights of -20.7 and 28.2 kJ/mol are invalid.',
            'ERROR conda.cli.main_run:execute(148): `conda run python -m arkane input.py` failed.',
        ]
        summary = self._summarize(lines)
        self.assertTrue(summary.startswith('ValueError: One or both of the barrier heights'))
        self.assertIn('[+3 more stderr line(s)]', summary)
        self.assertNotIn('Traceback', summary)

    def test_single_line_no_extra_suffix(self):
        self.assertEqual(self._summarize(['RuntimeError: boom']), 'RuntimeError: boom')


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
