#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for ARC's statmech.arkane module
"""

import hashlib
import importlib
import importlib.util
import math
import os
import re
import shutil
import sys
import tempfile
import unittest
import unittest.mock
from types import SimpleNamespace

import numpy as np

from arc.checks.common import TS_IRC_FAILED_MARKER
from arc.common import ARC_PATH, ARC_TESTING_PATH, read_yaml_file, save_yaml_file
from arc.constants import E_h_kJmol
from arc.exceptions import InputError
from arc.level import Level
from arc.parser.parser import parse_geometry
from arc.parser import parser
from arc.parser.adapters.qchem import QChemParser
from arc.testing.qchem_outputs import qchem_scan_as_chain
from arc.reaction import ARCReaction
from arc.species import ARCSpecies
from arc.species.conformers import find_internal_rotors
from arc.species.conformers_test import NC3H7OO_XYZ, QOOH_XYZ, TS0_XYZ
from arc.species.species import USER_OPTICAL_ISOMERS_CAUSE
from arc.statmech.adapter import StatmechEnum
from arc.statmech.arkane import ARKANE_STANDARD_STATE_PRESSURE_PA, ArkaneAdapter
from arc.statmech.arkane import (
    AEC_SECTION_END,
    AEC_SECTION_START,
    FREQ_SECTION_START,
    PBAC_SECTION_END,
    PBAC_SECTION_START,
    HARMONIC_FALLBACK_MESSAGE_PREFIX,
    ROTOR_FALLBACK_REACTIVE_RING,
    ROTOR_FALLBACK_RING,
    ROTOR_FALLBACK_SCAN_FAILED,
    ROTOR_FALLBACK_SCAN_INCOMPLETE,
    ROTOR_FALLBACK_SCAN_STOPPED,
    ROTOR_FALLBACK_TS_GRAPH,
    ROTOR_FALLBACK_TS_REACTION_ZONE,
    ROTOR_FALLBACK_USER_CHOICE,
    ROTOR_FALLBACK_BDE_FRAGMENT,
    _all_available_years,
    _available_years_for_level,
    _effective_method,
    _extract_section,
    _match_aec_yml_key,
    find_best_across_files,
    find_unphysical_frequencies,
    _find_best_level_key_for_sp_level,
    get_qm_corrections_files,
    _level_to_str,
    _normalize_name,
    _parse_lot_params,
    _split_method_year,
    _warn_no_match,
    arkane_computed_reverse_rate,
    check_arkane_aec,
    check_arkane_bacs,
    count_harmonic_fallback_torsions,
    get_arkane_freq_log,
    get_arkane_model_chemistry,
    get_arkane_treatment,
    get_file_sha256,
    normalized_method_and_basis,
    get_harmonic_fallback_torsions,
    parse_e0,
    find_t_min_for_arrhenius_fit,
    parse_arkane_forward_rates,
    parse_reaction_kinetics,
    parse_thermo_data_block,
    record_harmonic_fallback_warnings,
    replace_discard_note,
    run_arkane,
    warn_of_yml_optical_isomers,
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
        self.assertIsNotNone(self.ic3h7.thermo.H298)
        self.assertIs(self.ic3h7.thermo.atom_corrections_applied, True)
        self.assertIs(self.ic3h7.thermo.bond_corrections_applied, False)
        self.assertEqual(self.ic3h7.thermo.atom_corrections_level, Level('gfn2'))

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

    def test_generate_arkane_input_with_a_temperature_range(self):
        """Test that the temperature range is written as Arkane quantities, however the user gave it"""
        for T_min, T_max in [([600, 'K'], [2500, 'K']), ((600, 'K'), (2500, 'K')), (600, 2500)]:
            adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir, output_dict=dict(),
                                    species=self.arkane_1.species, reactions=self.arkane_1.reactions,
                                    sp_level=Level('gfn2'), T_min=T_min, T_max=T_max)
            content = adapter.render_arkane_input_template(statmech_dir=self.tmpdir)
            self.assertIn("Tmin=(600, 'K'), Tmax=(2500, 'K'), Tcount=50)", content)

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

    def test_failed_kinetics_run_is_not_retried_without_tunneling(self):
        """An invalid Eckart barrier must not be accepted through an untunneled retry."""
        with tempfile.TemporaryDirectory() as statmech_dir:
            with open(os.path.join(statmech_dir, 'stderr.log'), 'w') as f:
                f.write('One or both of the barrier heights encountered in Eckart method are invalid')
            with unittest.mock.patch('arc.statmech.arkane.create_statmech_dir', return_value=statmech_dir), \
                    unittest.mock.patch.object(self.arkane_1, 'generate_arkane_input'), \
                    unittest.mock.patch.object(self.arkane_1, 'generate_species_files'), \
                    unittest.mock.patch.object(self.arkane_1, 'generate_ts_files'), \
                    unittest.mock.patch('arc.statmech.arkane.run_arkane', return_value=True) as mock_run, \
                    unittest.mock.patch.object(self.arkane_1, 'parse_arkane_kinetics_output') as mock_parse:
                self.arkane_1.compute_high_p_rate_coefficient(require_ts_convergence=False)

        mock_run.assert_called_once_with(statmech_dir)
        mock_parse.assert_called_once_with(statmech_dir)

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


class TestDispersionAndSolvationMatching(unittest.TestCase):
    """
    Contains unit tests for matching a level's separate ``dispersion`` and ``solvation_method`` fields against
    Arkane's quantum corrections database and ARC's data/AEC.yml.
    """

    @staticmethod
    def _write_qm_file(keys):
        """Write a minimal quantum corrections data.py whose AEC section holds ``keys``, in order."""
        content = '\n'.join(['atom_energies = {']
                            + [f'    "{key}": {{}},' for key in keys]
                            + ['}', 'pbac = {'])
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.py') as f:
            f.write(content)
        return f.name

    @staticmethod
    def _write_qm_sections(key):
        """Write a quantum corrections data.py whose atom energy, Petersson and Melius sections each hold ``key``."""
        sections = ('atom_energies = {', 'pbac = {', 'mbac = {')
        content = '\n'.join(line for start in sections for line in (start, f'    "{key}": {{}},', '}'))
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.py') as f:
            f.write(content + '\nfreq_dict = {\n}\n')
        return f.name

    def _best(self, level, keys):
        """The AEC key matched for ``level`` among ``keys``."""
        path = self._write_qm_file(keys)
        self.addCleanup(os.remove, path)
        return _find_best_level_key_for_sp_level(level, path, 'atom_energies = {', 'pbac = {')

    def test_effective_method(self):
        """The dispersion is folded into the method in one spelling, wherever the level carries it."""
        self.assertEqual(_effective_method('b3lyp', 'gd3bj'), ('b3lypd3bj', None))
        self.assertEqual(_effective_method('B3LYP-D3(BJ)'), ('b3lypd3bj', None))
        self.assertEqual(_effective_method('b3lyp', 'EmpiricalDispersion=GD3BJ'), ('b3lypd3bj', None))
        self.assertEqual(_effective_method('b2plypd32023'), ('b2plypd3', 2023))
        self.assertEqual(_effective_method('wb97xd2023'), ('wb97xd', 2023))
        self.assertEqual(_effective_method('wb97xd3'), ('wb97xd3', None))
        self.assertEqual(_effective_method('dlpnoccsd(t)f122023'), ('dlpnoccsd(t)f12', 2023))
        self.assertEqual(_effective_method(None, 'gd3bj'), (None, None))
        self.assertEqual(_effective_method('b2plyp-gd3'), ('b2plypd3', None))
        self.assertEqual(_effective_method('b97', 'gd3'), ('b97 + d3', None))
        self.assertEqual(_effective_method('b97-gd3'), ('b97 + d3', None))
        self.assertEqual(_effective_method('wb97x', 'gd3'), ('wb97x + d3', None))
        self.assertEqual(_effective_method('wB97X-GD3'), ('wb97x + d3', None))
        self.assertEqual(_effective_method('b97-d3'), ('b97d3', None))
        self.assertEqual(_effective_method('b97d32023'), ('b97d3', 2023))
        self.assertEqual(_effective_method('wb97x-d3'), ('wb97xd3', None))

    def test_a_dispersion_field_does_not_match_the_plain_method(self):
        """b3lyp/def2tzvp with dispersion gd3bj and plain b3lyp/def2tzvp each match only their own key."""
        plain = Level(method='b3lyp', basis='def2tzvp', software='gaussian')
        d3bj = Level(method='b3lyp', basis='def2tzvp', software='gaussian', dispersion='gd3bj')
        plain_key = "LevelOfTheory(method='b3lyp2023',basis='def2tzvp',software='gaussian')"
        d3bj_key = "LevelOfTheory(method='b3lypd3bj2023',basis='def2tzvp',software='gaussian')"
        self.assertEqual(self._best(plain, [d3bj_key, plain_key]), plain_key)
        self.assertEqual(self._best(d3bj, [plain_key, d3bj_key]), d3bj_key)
        self.assertIsNone(self._best(plain, [d3bj_key]))
        self.assertIsNone(self._best(d3bj, [plain_key]))
        path = self._write_qm_sections(plain_key)
        self.addCleanup(os.remove, path)
        with unittest.mock.patch('arc.statmech.arkane.get_qm_corrections_files', return_value=[path]):
            for start, end in ((AEC_SECTION_START, AEC_SECTION_END), (PBAC_SECTION_START, PBAC_SECTION_END)):
                with self.subTest(section=start):
                    self.assertEqual(find_best_across_files(plain, [path], start, end), plain_key)
                    self.assertIsNone(find_best_across_files(d3bj, [path], start, end))
            self.assertIsNone(get_arkane_model_chemistry(sp_level=d3bj, freq_scale_factor=1.0))
            self.assertFalse(check_arkane_bacs(sp_level=d3bj, bac_type='p'))
            with self.assertRaises(ValueError):
                check_arkane_aec(sp_level=d3bj, raise_error=True)

    def test_a_dispersion_field_matches_a_key_with_that_dispersion(self):
        """b2plyp with dispersion gd3 is Arkane's b2plypd3 for the AEC and the BAC entries. Frequency keys are
        matched as before, which reads only the method string."""
        qm_corr_files = get_qm_corrections_files()
        expected = "LevelOfTheory(method='b2plypd32023',basis='def2tzvp',software='gaussian')"
        freq_key = "LevelOfTheory(method='b2plypd3',basis='def2tzvp')"
        for level, expected_freq_key in (
                (Level(method='b2plyp', basis='def2tzvp', software='gaussian', dispersion='gd3'), None),
                (Level(method='b2plyp-gd3', basis='def2tzvp', software='gaussian'), None),
                (Level(method='b2plypd3', basis='def2tzvp', software='gaussian'), freq_key),
                (Level(method='b2plyp-d3', basis='def2-tzvp', software='gaussian'), freq_key)):
            with self.subTest(level=str(level)):
                self.assertEqual(find_best_across_files(level, qm_corr_files, AEC_SECTION_START, AEC_SECTION_END),
                                 expected)
                self.assertEqual(find_best_across_files(level, qm_corr_files, PBAC_SECTION_START,
                                                        PBAC_SECTION_END), expected)
                self.assertEqual(find_best_across_files(level, qm_corr_files, FREQ_SECTION_START, None),
                                 expected_freq_key)
                self.assertEqual(get_arkane_model_chemistry(sp_level=level, freq_scale_factor=1.0), expected)

    def test_a_dispersion_added_to_a_separately_parametrized_functional_matches_nothing(self):
        """B97 + D3 is not Grimme's B97-D3, and wB97X + D3 is not wB97X-D3: the separate field and Gaussian's
        g-prefixed spelling match none of Arkane's energy-correction keys, while the functionals' own names still
        match as they did before."""
        qm_corr_files = get_qm_corrections_files()
        for level in (Level(method='b97', basis='def2tzvp', software='gaussian', dispersion='gd3'),
                      Level(method='b97-gd3', basis='def2tzvp', software='gaussian'),
                      Level(method='wb97x', basis='def2tzvp', software='qchem', dispersion='gd3'),
                      Level(method='wb97x-gd3', basis='def2tzvp', software='qchem'),
                      Level(method='b97', basis='def2msvp', software='qchem', dispersion='d3')):
            for start, end in ((AEC_SECTION_START, AEC_SECTION_END), (PBAC_SECTION_START, PBAC_SECTION_END)):
                with self.subTest(level=str(level), section=start):
                    self.assertIsNone(find_best_across_files(level, qm_corr_files, start, end))
        for level, key in ((Level(method='b97-d3', basis='def2tzvp', software='gaussian'),
                            "LevelOfTheory(method='b97d32023',basis='def2tzvp',software='gaussian')"),
                           (Level(method='b97d3', basis='def2msvp', software='qchem'),
                            "LevelOfTheory(method='b97d3',basis='def2msvp',software='qchem')"),
                           (Level(method='wb97xd3', basis='def2tzvp', software='qchem'),
                            "LevelOfTheory(method='wb97xd3',basis='def2tzvp',software='qchem')"),
                           (Level(method='wb97x-d3', basis='def2-tzvp', software='qchem'),
                            "LevelOfTheory(method='wb97xd3',basis='def2tzvp',software='qchem')")):
            with self.subTest(level=str(level)):
                self.assertEqual(find_best_across_files(level, qm_corr_files, AEC_SECTION_START, AEC_SECTION_END),
                                 key)

    def test_frequency_keys_are_matched_as_before(self):
        """The dispersion field and the solvation method are not read for frequency keys: with no scale factor
        set, a missing frequency key would drop the whole model chemistry and the sp level's corrections."""
        qm_corr_files = get_qm_corrections_files()
        for level, key in ((Level(method='b3lyp', basis='6-31g(d,p)', software='gaussian', dispersion='gd3bj'),
                            "LevelOfTheory(method='b3lyp',basis='631g(d,p)')"),
                           (Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                                  solvation_method='smd', solvent='water'),
                            "LevelOfTheory(method='wb97xd',basis='def2tzvp',software='gaussian')")):
            with self.subTest(level=str(level)):
                self.assertEqual(find_best_across_files(level, qm_corr_files, FREQ_SECTION_START, None), key)

    def test_a_gas_phase_sp_level_with_a_solvated_freq_level_keeps_its_corrections(self):
        """With no frequency scale factor, a gas-phase sp level and an SMD frequency level still get the composite
        model chemistry, and so the sp level's atom energy corrections, as before."""
        model_chemistry = get_arkane_model_chemistry(
            sp_level=Level(method='wb97xd', basis='def2tzvp', software='gaussian'),
            freq_level=Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                             solvation_method='smd', solvent='water'),
            freq_scale_factor=None)
        self.assertEqual(model_chemistry,
                         "CompositeLevelOfTheory(\n"
                         "    freq=LevelOfTheory(method='wb97xd',basis='def2tzvp',software='gaussian'),\n"
                         "    energy=LevelOfTheory(method='wb97xd2023',basis='def2tzvp',software='gaussian')\n"
                         ")")

    def test_string_and_field_dispersion_forms_match_alike(self):
        """The dispersion in the method string or the separate field selects the same key, and only that key."""
        keys = ["LevelOfTheory(method='b3lypd3bj',basis='def2tzvp',software='gaussian')",
                "LevelOfTheory(method='b3lyp',basis='def2tzvp',software='gaussian')"]
        for level in (Level(method='b3lyp', basis='def2tzvp', software='gaussian', dispersion='gd3bj'),
                      Level(method='b3lyp-d3bj', basis='def2tzvp', software='gaussian'),
                      Level(method='b3lyp-d3(bj)', basis='def2tzvp', software='gaussian'),
                      Level(method='b3lyp', basis='def2tzvp', software='gaussian',
                            dispersion='empiricaldispersion=gd3bj')):
            with self.subTest(level=str(level)):
                self.assertEqual(self._best(level, keys), keys[0])
        self.assertEqual(self._best(Level(method='b3lyp', basis='def2tzvp', software='gaussian'), keys), keys[1])
        self.assertIsNone(self._best(Level(method='b3lyp', basis='def2tzvp', software='gaussian', dispersion='gd3'),
                                     keys))

    def test_wb97xd_and_wb97xd3_stay_distinct(self):
        """wB97X-D (built-in D2) and wB97X-D3 are two functionals."""
        keys = ["LevelOfTheory(method='wb97xd3',basis='def2tzvp',software='qchem')",
                "LevelOfTheory(method='wb97xd',basis='def2tzvp',software='qchem')"]
        self.assertEqual(self._best(Level(method='wb97xd', basis='def2tzvp', software='qchem'), keys), keys[1])
        self.assertEqual(self._best(Level(method='wb97xd3', basis='def2tzvp', software='qchem'), keys), keys[0])

    def test_a_solvated_level_matches_no_key(self):
        """Arkane has only gas-phase corrections, so a solvated level has none, and says why."""
        qm_corr_files = get_qm_corrections_files()
        solvated = Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                         solvation_method='smd', solvent='water')
        for start, end in ((AEC_SECTION_START, AEC_SECTION_END), (PBAC_SECTION_START, PBAC_SECTION_END)):
            with self.subTest(section=start):
                self.assertIsNone(find_best_across_files(solvated, qm_corr_files, start, end))
                self.assertEqual(_all_available_years(solvated, qm_corr_files, start, end), [])
        with self.assertLogs('arc', level='WARNING') as cm:
            self.assertIsNone(get_arkane_model_chemistry(sp_level=solvated, freq_scale_factor=1.0))
        self.assertTrue(any('solvation method smd' in msg for msg in cm.output))
        with self.assertRaises(ValueError) as error:
            check_arkane_aec(sp_level=solvated, raise_error=True)
        for remedy in ('solvated', 'compute_thermo', 'gas-phase arkane_level_of_theory', 'data/AEC.yml'):
            self.assertIn(remedy, str(error.exception))
        with self.assertRaises(ValueError):
            check_arkane_bacs(sp_level=solvated, bac_type='p', raise_error=True)
        self.assertFalse(check_arkane_bacs(sp_level=solvated, bac_type='p'))

    def test_common_levels_match_as_before(self):
        """Levels with no dispersion field and no solvation keep their keys."""
        qm_corr_files = get_qm_corrections_files()
        expected = [
            (Level(method='wb97xd', basis='def2tzvp', software='gaussian'),
             "LevelOfTheory(method='wb97xd2023',basis='def2tzvp',software='gaussian')"),
            (Level(method='CBS-QB3'), "LevelOfTheory(method='cbsqb3',software='gaussian')"),
            (Level(method='dlpno-ccsd(t)-f12', basis='cc-pvtz-f12', software='orca'),
             "LevelOfTheory(method='dlpnoccsd(t)f122023',basis='ccpvtzf12',software='orca')"),
            (Level(method='DLPNO-CCSD(T)', basis='def2-TZVP', software='orca'),
             "LevelOfTheory(method='dlpnoccsd(t)2023',basis='def2tzvp',software='orca')"),
            (Level(method='b97d3', basis='def2tzvp', software='gaussian'),
             "LevelOfTheory(method='b97d32023',basis='def2tzvp',software='gaussian')"),
            (Level(method='b3lyp', basis='6-31g(d,p)', software='gaussian'),
             "LevelOfTheory(method='b3lyp',basis='631g(d,p)',software='gaussian')"),
        ]
        for level, key in expected:
            with self.subTest(level=str(level)):
                self.assertEqual(find_best_across_files(level, qm_corr_files, AEC_SECTION_START, AEC_SECTION_END),
                                 key)
        self.assertEqual(find_best_across_files(Level(method='wb97xd', basis='def2tzvp', software='gaussian'),
                                                qm_corr_files, FREQ_SECTION_START, None),
                         "LevelOfTheory(method='wb97xd',basis='def2tzvp',software='gaussian')")

    def test_aec_yml_lookup(self):
        """ARC's data/AEC.yml is matched like Arkane's keys: dispersion folded in, and no solvated match."""
        aec_dict = read_yaml_file(os.path.join(ARC_PATH, 'data', 'AEC.yml'))
        self.assertEqual(_match_aec_yml_key(Level('gfn2'), aec_dict), 'gfn2')
        self.assertIsNone(_match_aec_yml_key(Level(method='gfn2', solvation_method='alpb', solvent='water'),
                                             aec_dict))
        self.assertIsNone(_match_aec_yml_key(Level(method='wb97xd', basis='def2tzvp'), aec_dict))
        aec_dict = {'b3lyp-d3bj/def2-tzvp': {'H': 1}, 'b3lyp/def2tzvp': {'H': 2}, 'b3lyp/def2tzvp (2023)': {'H': 3}}
        for level in (Level(method='b3lyp', basis='def2tzvp', dispersion='gd3bj'),
                      Level(method='b3lyp-d3bj', basis='def2tzvp'),
                      Level(method='B3LYP-D3(BJ)', basis='def2-TZVP')):
            with self.subTest(level=str(level)):
                self.assertEqual(_match_aec_yml_key(level, aec_dict), 'b3lyp-d3bj/def2-tzvp')
        self.assertEqual(_match_aec_yml_key(Level(method='b3lyp', basis='def2tzvp'), aec_dict), 'b3lyp/def2tzvp')
        self.assertEqual(_match_aec_yml_key(Level(method='b3lyp', basis='def2tzvp', year=2023), aec_dict),
                         'b3lyp/def2tzvp (2023)')
        self.assertIsNone(_match_aec_yml_key(Level(method='b3lyp', basis='def2tzvp', dispersion='gd3'), aec_dict))
        self.assertIsNone(_match_aec_yml_key(Level(method='b3lyp', basis='def2tzvp', solvation_method='smd',
                                                   solvent='water'), aec_dict))


class TestArkaneCorrectionFlags(unittest.TestCase):
    """
    Contains unit tests for the energy-correction switches ArkaneAdapter records on the thermo it parses.
    """

    def _compute_thermo_with_mocked_arkane(self, sp_level, bac_type, species=None,
                                           freq_level=None, freq_scale_factor=1.0,
                                           output_content='', e0_only=False):
        """
        Run ``compute_thermo`` with the Arkane and RMG subprocesses mocked out.

        The mocked Arkane run writes the ``thermo.yaml`` that ``save_arkane_thermo.py`` would, so the
        rendered ``input.py`` and the parsed thermo come from the same ``compute_thermo`` call.

        Args:
            species (list, optional): The species to run; a single CH4 by default.
            freq_level (Level, optional): Defaults to ``sp_level``.
            output_content (str, optional): The text of the ``output.py`` the mocked Arkane run writes.
            e0_only (bool, optional): Whether to run the E0-only mode.

        Returns:
            tuple: The first species and the text of the ``input.py`` Arkane was handed.
        """
        tmpdir = tempfile.mkdtemp(prefix='test_Arkane_corrections_')
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        species = species or [ARCSpecies(label='CH4', smiles='C')]
        arkane = ArkaneAdapter(output_directory=os.path.join(tmpdir, 'output'),
                               calcs_directory=os.path.join(tmpdir, 'calcs'),
                               output_dict=dict(),
                               bac_type=bac_type,
                               species=species,
                               sp_level=sp_level,
                               freq_level=freq_level or sp_level,
                               freq_scale_factor=freq_scale_factor)
        inputs = list()

        def fake_run_arkane(statmech_dir):
            with open(os.path.join(statmech_dir, 'input.py'), 'r') as f:
                inputs.append(f.read())
            with open(os.path.join(statmech_dir, 'output.py'), 'w') as f:
                f.write(output_content)
            save_yaml_file(path=os.path.join(statmech_dir, 'thermo.yaml'),
                           content={spc.label: {'H298': -74.6, 'S298': 186.3, 'data': 'NASA()'} for spc in species})
            return True

        with unittest.mock.patch('arc.statmech.arkane.run_arkane', side_effect=fake_run_arkane), \
                unittest.mock.patch.object(ArkaneAdapter, 'generate_species_files'), \
                unittest.mock.patch('arc.statmech.arkane.execute_command', return_value=('', '')):
            arkane.compute_thermo(e0_only=e0_only)
        self.assertEqual(len(inputs), 1)
        return species[0], inputs[0]

    def test_thermo_records_arkane_native_atom_corrections(self):
        """A level Arkane's database has AEC for: the thermo records AEC, the requested BAC, and the
        sp level as the level whose atom energies were subtracted."""
        sp_level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        spc, input_py = self._compute_thermo_with_mocked_arkane(sp_level=sp_level, bac_type='p')
        self.assertIn('modelChemistry = ', input_py)
        self.assertNotIn('atomEnergies = ', input_py)
        self.assertIn('useAtomCorrections = True\n', input_py)
        self.assertIn('useBondCorrections = True\n', input_py)
        self.assertEqual(spc.thermo.H298, -74.6)
        self.assertIs(spc.thermo.atom_corrections_applied, True)
        self.assertIs(spc.thermo.bond_corrections_applied, True)
        self.assertEqual(spc.thermo.atom_corrections_level, sp_level)

    def test_thermo_records_a_dummy_arkane_level(self):
        """The examples/Stationary/bde setup: energies at apfd/def2svp, which Arkane has no AEC for, and a dummy
        arkane_level_of_theory of bmk/cbsb7, which the processor hands the adapter as its sp level. Arkane is
        told to apply AEC, so the flag is true, and the level recorded is the dummy one a consumer must compare
        with the apfd/def2svp energy level."""
        dummy = Level(method='bmk', basis='cbsb7', software='gaussian')
        spc, input_py = self._compute_thermo_with_mocked_arkane(
            sp_level=dummy, bac_type=None, freq_level=Level(method='apfd', basis='def2svp', software='gaussian'))
        self.assertIn("modelChemistry = LevelOfTheory(method='bmk'", input_py)
        self.assertIn('useAtomCorrections = True\n', input_py)
        self.assertIs(spc.thermo.atom_corrections_applied, True)
        self.assertIs(spc.thermo.bond_corrections_applied, False)
        self.assertEqual(spc.thermo.atom_corrections_level, dummy)
        self.assertNotEqual(spc.thermo.atom_corrections_level.method, 'apfd')

    def test_thermo_records_arc_aec_yml_atom_corrections(self):
        """A level only ARC's data/AEC.yml has atom energies for: AEC is applied although no
        Arkane key matched, which is the case the ``energy_corrections`` list cannot show."""
        spc, input_py = self._compute_thermo_with_mocked_arkane(sp_level=Level('gfn2'), bac_type=None)
        self.assertNotIn('modelChemistry = ', input_py)
        self.assertIn('atomEnergies = ', input_py)
        self.assertIn('useAtomCorrections = True\n', input_py)
        self.assertIn('useBondCorrections = False\n', input_py)
        self.assertIs(spc.thermo.atom_corrections_applied, True)
        self.assertIs(spc.thermo.bond_corrections_applied, False)
        self.assertEqual(spc.thermo.atom_corrections_level, Level('gfn2'))

    def test_thermo_records_the_no_atom_corrections_fallback(self):
        """A level neither Arkane nor ARC has atom energies for: Arkane runs without corrections,
        the requested BAC is dropped with them, and the thermo says so."""
        spc, input_py = self._compute_thermo_with_mocked_arkane(
            sp_level=Level(method='b3lyp', basis='sto-3g', software='gaussian'), bac_type='p')
        self.assertIn('useAtomCorrections = False\n', input_py)
        self.assertIn('useBondCorrections = False\n', input_py)
        self.assertEqual(spc.thermo.H298, -74.6)
        self.assertIs(spc.thermo.atom_corrections_applied, False)
        self.assertIs(spc.thermo.bond_corrections_applied, False)
        self.assertIsNone(spc.thermo.atom_corrections_level)

    def test_thermo_of_a_solvated_level_has_no_corrections(self):
        """Arkane has no corrections for a solvated level, so the run is the no-correction fallback, although
        the gas-phase wb97xd/def2tzvp has them."""
        for sp_level in (Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                               solvation_method='smd', solvent='water'),
                         Level(method='gfn2', solvation_method='alpb', solvent='water')):
            with self.subTest(sp_level=str(sp_level)):
                spc, input_py = self._compute_thermo_with_mocked_arkane(sp_level=sp_level, bac_type='p')
                self.assertNotIn('modelChemistry = ', input_py)
                self.assertNotIn('atomEnergies = ', input_py)
                self.assertIn('useAtomCorrections = False\n', input_py)
                self.assertIn('useBondCorrections = False\n', input_py)
                self.assertIs(spc.thermo.atom_corrections_applied, False)
                self.assertIs(spc.thermo.bond_corrections_applied, False)
                self.assertIsNone(spc.thermo.atom_corrections_level)

    def test_thermo_of_a_dispersion_field_level_uses_only_that_dispersion(self):
        """b3lyp/def2tzvp + gd3bj gets no plain b3lyp corrections; b2plyp/def2tzvp + gd3 gets the b2plypd3 ones."""
        path = TestDispersionAndSolvationMatching._write_qm_sections(
            "LevelOfTheory(method='b3lyp2023',basis='def2tzvp',software='gaussian')")
        self.addCleanup(os.remove, path)
        with unittest.mock.patch('arc.statmech.arkane.get_qm_corrections_files', return_value=[path]):
            spc, input_py = self._compute_thermo_with_mocked_arkane(
                sp_level=Level(method='b3lyp', basis='def2tzvp', software='gaussian', dispersion='gd3bj'),
                bac_type='p')
        self.assertNotIn('modelChemistry = ', input_py)
        self.assertIn('useAtomCorrections = False\n', input_py)
        self.assertIs(spc.thermo.atom_corrections_applied, False)
        self.assertIsNone(spc.thermo.atom_corrections_level)
        sp_level = Level(method='b2plyp', basis='def2tzvp', software='gaussian', dispersion='gd3')
        spc, input_py = self._compute_thermo_with_mocked_arkane(sp_level=sp_level, bac_type='p')
        self.assertIn("modelChemistry = LevelOfTheory(method='b2plypd32023'", input_py)
        self.assertIn('useAtomCorrections = True\n', input_py)
        self.assertIn('useBondCorrections = True\n', input_py)
        self.assertIs(spc.thermo.atom_corrections_applied, True)
        self.assertEqual(spc.thermo.atom_corrections_level, sp_level)

    def test_thermo_of_a_gas_phase_sp_level_with_a_solvated_freq_level_is_corrected(self):
        """With no frequency scale factor, an SMD frequency level still matches its gas-phase Arkane frequency key,
        as before, so the gas-phase sp level's corrections are applied."""
        sp_level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        spc, input_py = self._compute_thermo_with_mocked_arkane(
            sp_level=sp_level, bac_type='p', freq_scale_factor=None,
            freq_level=Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                             solvation_method='smd', solvent='water'))
        self.assertIn('modelChemistry = CompositeLevelOfTheory(', input_py)
        self.assertIn('useAtomCorrections = True\n', input_py)
        self.assertIn('useBondCorrections = True\n', input_py)
        self.assertIs(spc.thermo.atom_corrections_applied, True)
        self.assertEqual(spc.thermo.atom_corrections_level, sp_level)

    def test_thermo_records_the_fallback_of_an_unmatched_frequency_level(self):
        """Without a frequency scale factor ARC asks Arkane for a composite model chemistry, which needs a
        frequency entry too. With none for the frequency level Arkane gets no model chemistry, and so no atom
        energy corrections, although the sp level alone has them."""
        spc, input_py = self._compute_thermo_with_mocked_arkane(
            sp_level=Level(method='wb97xd', basis='def2tzvp', software='gaussian'), bac_type='p',
            freq_level=Level(method='b3lyp', basis='sto-3g', software='gaussian'), freq_scale_factor=None)
        self.assertNotIn('modelChemistry = ', input_py)
        self.assertIn('useAtomCorrections = False\n', input_py)
        self.assertIs(spc.thermo.atom_corrections_applied, False)
        self.assertIs(spc.thermo.bond_corrections_applied, False)
        self.assertIsNone(spc.thermo.atom_corrections_level)

    def test_thermo_of_a_species_loaded_from_an_arkane_yaml_is_unknown(self):
        """Arkane loads a species declared by its own YAML file as-is and applies no correction to it, so this
        run's switches say nothing about its energy. A computed species in the same run is still stamped."""
        yml_spc = ARCSpecies(label='H2O', smiles='O')
        yml_spc.yml_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'H2O.yml')
        computed = ARCSpecies(label='CH4', smiles='C')
        self._compute_thermo_with_mocked_arkane(
            sp_level=Level(method='wb97xd', basis='def2tzvp', software='gaussian'), bac_type='p',
            species=[yml_spc, computed])
        self.assertEqual(yml_spc.thermo.H298, -74.6)
        self.assertIsNone(yml_spc.thermo.atom_corrections_applied)
        self.assertIsNone(yml_spc.thermo.bond_corrections_applied)
        self.assertIsNone(yml_spc.thermo.atom_corrections_level)
        self.assertIs(computed.thermo.atom_corrections_applied, True)
        self.assertIs(computed.thermo.bond_corrections_applied, True)

    def test_thermo_correction_flags_stay_unknown_without_a_rendered_input(self):
        """Thermo parsed by an adapter that rendered no Arkane input is not stamped with a guess,
        and a species the run produced no thermo for is left untouched."""
        tmpdir = tempfile.mkdtemp(prefix='test_Arkane_corrections_unknown_')
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        statmech_dir = os.path.join(tmpdir, 'calcs', 'statmech', 'thermo')
        os.makedirs(statmech_dir)
        with open(os.path.join(statmech_dir, 'output.py'), 'w') as f:
            f.write('')
        save_yaml_file(path=os.path.join(statmech_dir, 'thermo.yaml'),
                       content={'CH4': {'H298': -74.6, 'S298': 186.3, 'data': 'NASA()'}})
        spc, other = ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='H2O', smiles='O')
        other.thermo.H298 = -241.8
        arkane = ArkaneAdapter(output_directory=os.path.join(tmpdir, 'output'),
                               calcs_directory=os.path.join(tmpdir, 'calcs'),
                               output_dict=dict(),
                               species=[spc, other])
        with unittest.mock.patch('arc.statmech.arkane.execute_command', return_value=('', '')):
            arkane.parse_arkane_thermo_output(statmech_dir)
        self.assertEqual(spc.thermo.H298, -74.6)
        self.assertIsNone(spc.thermo.atom_corrections_applied)
        self.assertIsNone(spc.thermo.bond_corrections_applied)
        self.assertFalse(hasattr(other.thermo, 'atom_corrections_applied'))

        arkane.use_aec, arkane.use_bac = False, False
        with unittest.mock.patch('arc.statmech.arkane.execute_command', return_value=('', '')):
            arkane.parse_arkane_thermo_output(statmech_dir)
        self.assertIs(spc.thermo.atom_corrections_applied, False)
        self.assertFalse(hasattr(other.thermo, 'atom_corrections_applied'))


THERMO_BLOCK = ("thermo(\n    label = '{label}',\n    thermo = ThermoData(\n"
                "        Tdata = ([300.0, 400.0], 'K'),\n        Cpdata = ([33.0, 36.0], 'J/(mol*K)'),\n"
                "        H298 = (-74.6, 'kJ/mol'),\n        S298 = (186.3, 'J/(mol*K)'),\n    )\n)\n")


class TestArkaneStandardStatePressure(unittest.TestCase):
    """Tests for the standard-state pressure recorded on the thermo of an Arkane run."""

    def _parse(self, species, output_content, thermo_yaml):
        """Run ``parse_arkane_thermo_output`` on a mocked run directory, with ``thermo_yaml`` (if any) in it."""
        tmpdir = tempfile.mkdtemp(prefix='test_Arkane_pressure_')
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        statmech_dir = os.path.join(tmpdir, 'calcs', 'statmech', 'thermo')
        os.makedirs(statmech_dir)
        with open(os.path.join(statmech_dir, 'output.py'), 'w') as f:
            f.write(output_content)
        if thermo_yaml is not None:
            save_yaml_file(path=os.path.join(statmech_dir, 'thermo.yaml'), content=thermo_yaml)
        arkane = ArkaneAdapter(output_directory=os.path.join(tmpdir, 'output'),
                               calcs_directory=os.path.join(tmpdir, 'calcs'),
                               output_dict=dict(),
                               species=species)
        with unittest.mock.patch('arc.statmech.arkane.execute_command', return_value=('', '')):
            arkane.parse_arkane_thermo_output(statmech_dir)

    @unittest.skipUnless(importlib.util.find_spec('rmgpy') is not None, 'rmgpy is not importable')
    def test_the_constant_is_the_pressure_the_thermo_script_measures(self):
        """Test that the pressure recorded for thermo read from output.py is the one RMG's partition function applies"""
        scripts_path = os.path.join(ARC_PATH, 'arc', 'scripts')
        sys.path.insert(0, scripts_path)
        self.addCleanup(sys.path.remove, scripts_path)
        script = importlib.import_module('save_arkane_thermo')
        self.assertAlmostEqual(script.standard_state_pressure_pa(), ARKANE_STANDARD_STATE_PRESSURE_PA, places=3)

    def test_the_pressure_the_thermo_script_measured_is_recorded(self):
        """Test that a pressure carried by thermo.yaml is recorded as it is, whatever its value"""
        spc = ARCSpecies(label='CH4', smiles='C')
        self._parse([spc], '', {'CH4': {'H298': -74.6, 'S298': 186.3, 'data': 'NASA()',
                                         'standard_state_pressure_pa': 100000.0}})
        self.assertEqual(spc.thermo.standard_state_pressure_pa, 100000.0)

    def test_a_thermo_read_from_arkane_output_without_a_thermo_yaml_is_at_one_atmosphere(self):
        """Test that thermo parsed from output.py when thermo.yaml is missing or carries no pressure is at 1 atm"""
        for thermo_yaml in (None, {'CH4': {'H298': -74.6, 'S298': 186.3, 'data': 'NASA()'}}):
            with self.subTest(thermo_yaml=thermo_yaml):
                spc = ARCSpecies(label='CH4', smiles='C')
                self._parse([spc], THERMO_BLOCK.format(label='CH4'), thermo_yaml)
                self.assertEqual(spc.thermo.H298, -74.6)
                self.assertEqual(spc.thermo.standard_state_pressure_pa, 101325.0)

    def test_a_thermo_that_no_arkane_run_wrote_has_no_pressure(self):
        """Test that thermo set by a caller, with no block in the output and no thermo.yaml entry, stays null"""
        spc, other = ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='H2O', smiles='O')
        other.thermo.H298 = -241.8
        self._parse([spc, other], THERMO_BLOCK.format(label='CH4'), None)
        self.assertEqual(spc.thermo.standard_state_pressure_pa, 101325.0)
        self.assertIsNone(other.thermo.standard_state_pressure_pa)

    def test_a_species_without_thermo_in_the_output_has_none(self):
        """Test that the fallback needs a thermo block of the species in the output"""
        spc = ARCSpecies(label='CH4', smiles='C')
        self._parse([spc], '', None)
        self.assertIsNone(spc.thermo.H298)
        self.assertIsNone(getattr(spc.thermo, 'standard_state_pressure_pa', None))


def conformer_block(label: str, e0: float, modes: list[str]) -> str:
    """A ``conformer(...)`` block in the syntax Arkane writes to ``output.py``, with the given mode reprs."""
    mode_lines = ''.join(f'        {mode},\n' for mode in modes)
    return (f"conformer(\n    label = '{label}',\n    E0 = ({e0}, 'kJ/mol'),\n    modes = [\n"
            f"        IdealGasTranslation(mass=(16.0313, 'amu')),\n"
            f"        NonlinearRotor(inertia=([3.2, 3.2, 3.2], 'amu*angstrom^2'), symmetry=12),\n"
            f"        HarmonicOscillator(frequencies=([1300.0, 1500.0], 'cm^-1')),\n{mode_lines}    ],\n"
            f"    spin_multiplicity = 1,\n    optical_isomers = 1,\n)\n\n")


HINDERED_ROTOR = "HinderedRotor(inertia=(1.5, 'amu*angstrom^2'), symmetry=3, barrier=(12.0, 'kJ/mol'))"
FREE_ROTOR = "FreeRotor(inertia=(1.1, 'amu*angstrom^2'), symmetry=1)"
ND_ROTOR = "Mode(quantum=False)"


class TestArkaneE0CorrectionsAndTreatment(unittest.TestCase):
    """
    Tests for the correction switches stamped on every E0 an Arkane run writes, on the kinetics of a run, and for
    the rotor treatment read back from the conformer blocks of Arkane's own output. The Arkane and RMG subprocesses
    are mocked, and the rendered input and the parsed output come from the same adapter call.
    """
    wb97xd = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
    no_corrections = Level(method='b3lyp', basis='sto-3g', software='gaussian')

    def _compute_thermo(self, sp_level, bac_type, output_content, species=None, e0_only=False):
        return TestArkaneCorrectionFlags._compute_thermo_with_mocked_arkane(
            self, sp_level=sp_level, bac_type=bac_type, species=species, output_content=output_content,
            e0_only=e0_only)

    def test_the_thermo_and_e0_only_runs_stamp_their_own_switches_on_e0(self):
        """E0 is stamped with the atom and bond switches of the run that rendered the input: BAC on for a run
        with a bac_type, off without one, and both off at a level Arkane has no atom energies for."""
        content = conformer_block('CH4', -88.8, [])
        for e0_only in (False, True):
            for sp_level, bac_type, expected in ((self.wb97xd, 'p', (True, True)),
                                                 (self.wb97xd, None, (True, False)),
                                                 (self.no_corrections, 'p', (False, False))):
                with self.subTest(e0_only=e0_only, level=sp_level.simple(), bac_type=bac_type):
                    spc, _ = self._compute_thermo(sp_level, bac_type, content, e0_only=e0_only)
                    self.assertAlmostEqual(spc.e0, -88.8)
                    self.assertEqual((spc.e0_atom_corrections_applied, spc.e0_bond_corrections_applied), expected)

    def test_the_e0_is_stamped_with_the_aec_yml_digest_of_the_run_that_rendered_atom_energies_from_it(self):
        """E0 carries the digest of data/AEC.yml when the run rendered atom energies from it, in the thermo and the
        E0-only mode, and no digest when it did not or when the species is loaded from an Arkane YAML."""
        with open(os.path.join(ARC_PATH, 'data', 'AEC.yml'), 'rb') as f:
            expected = hashlib.sha256(f.read()).hexdigest()
        content = conformer_block('CH4', -88.8, [])
        for e0_only in (False, True):
            for sp_level, digest in ((Level('gfn2'), expected), (self.no_corrections, None)):
                with self.subTest(e0_only=e0_only, level=sp_level.simple()):
                    spc, _ = self._compute_thermo(sp_level, None, content, e0_only=e0_only)
                    self.assertEqual(spc.e0_aec_yml_sha256, digest)
        yml_spc = ARCSpecies(label='H2O', smiles='O')
        yml_spc.yml_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'H2O.yml')
        computed = ARCSpecies(label='CH4', smiles='C')
        self._compute_thermo(Level('gfn2'), None, conformer_block('H2O', -240.0, []) + content,
                             species=[yml_spc, computed])
        self.assertIsNone(yml_spc.e0_aec_yml_sha256)
        self.assertEqual(computed.e0_aec_yml_sha256, expected)

    def test_an_e0_the_run_did_not_write_keeps_its_earlier_switches(self):
        """A species Arkane's output has no conformer block for keeps the E0 and the switches it had."""
        spc = ARCSpecies(label='CH4', smiles='C')
        spc.e0, spc.e0_atom_corrections_applied, spc.e0_bond_corrections_applied = -90.0, True, True
        self._compute_thermo(self.no_corrections, None, '', species=[spc])
        self.assertEqual((spc.e0, spc.e0_atom_corrections_applied, spc.e0_bond_corrections_applied),
                         (-90.0, True, True))

    def test_the_e0_of_a_species_loaded_from_an_arkane_yaml_has_unknown_switches(self):
        """Arkane loads a YAML species as-is, so the run's switches say nothing about its E0."""
        yml_spc = ARCSpecies(label='H2O', smiles='O')
        yml_spc.yml_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'H2O.yml')
        computed = ARCSpecies(label='CH4', smiles='C')
        self._compute_thermo(self.wb97xd, 'p', conformer_block('H2O', -240.0, []) + conformer_block('CH4', -88.8, []),
                             species=[yml_spc, computed])
        self.assertAlmostEqual(yml_spc.e0, -240.0)
        self.assertIsNone(yml_spc.e0_atom_corrections_applied)
        self.assertIsNone(yml_spc.e0_bond_corrections_applied)
        self.assertIs(computed.e0_atom_corrections_applied, True)

    def test_the_rotor_modes_arkane_kept_are_read_from_its_own_output(self):
        """The hindered and free rotors in the modes list are recorded in order, and so is a ``Mode``, which is how
        Arkane writes a multi-dimensional rotor and whose treatment is unknown. An output with no rotor, which is
        what Arkane writes after dropping every rotor for lack of a force-constant matrix, is an empty list."""
        for modes, expected, treatment in (([HINDERED_ROTOR, FREE_ROTOR, HINDERED_ROTOR],
                                            ['HinderedRotor', 'FreeRotor', 'HinderedRotor'], 'rrho_1d'),
                                           ([], [], 'rrho'),
                                           ([ND_ROTOR], ['Mode'], None),
                                           ([HINDERED_ROTOR, ND_ROTOR], ['HinderedRotor', 'Mode'], None)):
            with self.subTest(expected=expected):
                spc, _ = self._compute_thermo(self.wb97xd, 'p', conformer_block('CH4', -88.8, modes))
                self.assertEqual(spc.arkane_rotor_modes, expected)
                self.assertEqual(get_arkane_treatment(spc.arkane_rotor_modes), treatment)

    def test_a_conformer_block_without_modes_leaves_the_rotor_modes_unparsed(self):
        spc, _ = self._compute_thermo(self.wb97xd, 'p', "conformer(label='CH4', E0=(-88.8, 'kJ/mol'))\n")
        self.assertIsNone(spc.arkane_rotor_modes)
        spc, _ = self._compute_thermo(self.wb97xd, 'p', '')
        self.assertIsNone(spc.arkane_rotor_modes)

    def test_the_treatment_names_follow_the_rotor_modes(self):
        self.assertIsNone(get_arkane_treatment(None))
        self.assertEqual(get_arkane_treatment([]), 'rrho')
        self.assertEqual(get_arkane_treatment(['FreeRotor']), 'rrho_1d')
        self.assertEqual(get_arkane_treatment(['HinderedRotor2D']), 'rrho_nd')
        self.assertEqual(get_arkane_treatment(['HinderedRotor2D', 'FreeRotor']), 'rrho_1d_nd')
        self.assertIsNone(get_arkane_treatment(['Mode']))
        self.assertIsNone(get_arkane_treatment(['HinderedRotor', 'Mode']))

    def test_a_yml_ts_or_well_leaves_the_kinetics_switch_unknown(self):
        """Arkane applies no correction to a species it loads from a YAML, so the kinetics run's switch is not
        stated for a reaction with such a TS or well, and the TS's own E0 switches are unknown too."""
        content = conformer_block('TS0', 50.0, []) + TestArkaneOutputParsing.kinetics_output_content.replace(
            "conformer(label='TS0', E0=(50.0, 'kJ/mol'), modes=[], spin_multiplicity=2, optical_isomers=1)", '')
        yml_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'H2O.yml')
        for yml_holder in ('ts', 'well', None):
            with self.subTest(yml_holder=yml_holder):
                rxn = TestArkaneOutputParsing.isomerization_reaction()
                if yml_holder == 'ts':
                    rxn.ts_species.yml_path = yml_path
                elif yml_holder == 'well':
                    rxn.r_species[0].yml_path = yml_path
                parse_reaction_kinetics(rxn, content, use_aec=True, use_bac=False)
                self.assertEqual(rxn.kinetics['atom_corrections_applied'], None if yml_holder else True)
                self.assertEqual(rxn.ts_species.e0_atom_corrections_applied, None if yml_holder == 'ts' else True)

    def test_the_species_file_declares_the_bonds_the_corrections_are_computed_from(self):
        """``bonds`` is written from ``bond_corrections`` so Arkane's BAC and ARC's exported components use one
        dictionary, and is not written when ARC has none."""
        tmpdir = tempfile.mkdtemp(prefix='test_Arkane_bonds_')
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        spc = ARCSpecies(label='CH4', smiles='C')
        output_dict = {'CH4': {'paths': {'composite': '', 'sp': 'sp.log', 'freq': 'freq.log'}}}
        arkane = ArkaneAdapter(output_directory=tmpdir, calcs_directory=tmpdir, output_dict=output_dict,
                               species=[spc], sp_level=self.wb97xd)
        for bond_corrections in ({'C-H': 4}, dict()):
            with self.subTest(bond_corrections=bond_corrections):
                spc.bond_corrections = bond_corrections
                arkane.generate_species_file(spc, tmpdir, skip_rotors=True)
                with open(spc.arkane_file, 'r') as f:
                    content = f.read()
                if bond_corrections:
                    self.assertIn("bonds = {'C-H': 4}\n", content)
                else:
                    self.assertNotIn('bonds', content)
                local_context = dict()
                exec(content, {'Log': lambda path: path}, local_context)
                self.assertEqual(local_context.get('bonds'), bond_corrections or None)

    def test_the_adapter_records_the_digest_of_aec_yml_when_it_renders_atom_energies_from_it(self):
        """The digest of data/AEC.yml is recorded at render time, once however often an input is rendered, and not
        recorded for a level whose atom energies ARC does not render from it."""
        tmpdir = tempfile.mkdtemp(prefix='test_Arkane_aec_digest_')
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        with open(os.path.join(ARC_PATH, 'data', 'AEC.yml'), 'rb') as f:
            expected = hashlib.sha256(f.read()).hexdigest()
        for sp_level, recorded in ((Level('gfn2'), {expected}),
                                   (Level(method='b3lyp', basis='sto-3g', software='gaussian'), set())):
            with self.subTest(sp_level=sp_level):
                arkane = ArkaneAdapter(output_directory=tmpdir, calcs_directory=tmpdir, output_dict=dict(),
                                       species=[ARCSpecies(label='CH4', smiles='C')], sp_level=sp_level)
                self.assertEqual(arkane.aec_yml_sha256s, set())
                for _ in range(2):
                    arkane.render_arkane_input_template(statmech_dir=tmpdir, skip_rotors=True)
                self.assertEqual(arkane.aec_yml_sha256s, recorded)

    def test_get_file_sha256(self):
        """The digest is that of the file bytes, and ``None`` for a file that cannot be read."""
        tmpdir = tempfile.mkdtemp(prefix='test_Arkane_file_sha256_')
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        path = os.path.join(tmpdir, 'table.txt')
        with open(path, 'wb') as f:
            f.write(b'atom energies\n')
        self.assertEqual(get_file_sha256(path), hashlib.sha256(b'atom energies\n').hexdigest())
        self.assertIsNone(get_file_sha256(os.path.join(tmpdir, 'missing.txt')))

    def test_normalized_method_and_basis(self):
        """A level's method carries its dispersion, and its basis is normalized."""
        self.assertEqual(normalized_method_and_basis(Level(method='B3LYP-D3(BJ)', basis='def2-TZVP')),
                         ('b3lypd3bj', 'def2tzvp'))
        self.assertEqual(normalized_method_and_basis(Level(method='b3lyp', basis='def2tzvp', dispersion='gd3bj')),
                         ('b3lypd3bj', 'def2tzvp'))

    def _compute_kinetics(self, sp_level, output_content):
        """Run ``compute_high_p_rate_coefficient`` with Arkane mocked, for the nitroethane isomerization."""
        tmpdir = tempfile.mkdtemp(prefix='test_Arkane_kinetics_corrections_')
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        rxn = TestArkaneOutputParsing.isomerization_reaction()
        arkane = ArkaneAdapter(output_directory=os.path.join(tmpdir, 'output'),
                               calcs_directory=os.path.join(tmpdir, 'calcs'),
                               output_dict=dict(),
                               bac_type=None,
                               species=rxn.r_species + rxn.p_species,
                               reactions=[rxn],
                               sp_level=sp_level,
                               freq_level=sp_level,
                               freq_scale_factor=1.0)

        def fake_run_arkane(statmech_dir):
            with open(os.path.join(statmech_dir, 'output.py'), 'w') as f:
                f.write(output_content)
            return True

        with unittest.mock.patch('arc.statmech.arkane.run_arkane', side_effect=fake_run_arkane), \
                unittest.mock.patch.object(ArkaneAdapter, 'generate_species_files'), \
                unittest.mock.patch.object(ArkaneAdapter, 'generate_ts_files'), \
                unittest.mock.patch.object(ArkaneAdapter, 'filter_out_unconverged_reactions'), \
                unittest.mock.patch('arc.statmech.arkane.plotter.log_kinetics'), \
                unittest.mock.patch('arc.statmech.arkane.clean_output_directory'):
            arkane.compute_high_p_rate_coefficient()
        return rxn

    def test_the_kinetics_run_stamps_its_switches_on_the_ts_e0_and_on_the_kinetics(self):
        """The kinetics run applies no BAC. Its atom switch is stamped on the TS's E0 and recorded as
        ``atom_corrections_applied`` of the kinetics; the rotor modes of the TS and the wells are read as well."""
        content = (conformer_block('nitroethane', -10.0, [HINDERED_ROTOR])
                   + conformer_block('ethyl_nitrite', -5.0, [])
                   + TestArkaneOutputParsing.kinetics_output_content.replace(
                       "conformer(label='TS0', E0=(50.0, 'kJ/mol'), modes=[], spin_multiplicity=2, optical_isomers=1)",
                       conformer_block('TS0', 50.0, [FREE_ROTOR])))
        for sp_level, expected_atom in ((self.wb97xd, True), (self.no_corrections, False)):
            with self.subTest(level=sp_level.simple()):
                rxn = self._compute_kinetics(sp_level, content)
                self.assertIs(rxn.kinetics['atom_corrections_applied'], expected_atom)
                self.assertAlmostEqual(rxn.ts_species.e0, 50.0)
                self.assertIs(rxn.ts_species.e0_atom_corrections_applied, expected_atom)
                self.assertIs(rxn.ts_species.e0_bond_corrections_applied, False)
                self.assertEqual(rxn.ts_species.arkane_rotor_modes, ['FreeRotor'])
                self.assertEqual(rxn.r_species[0].arkane_rotor_modes, ['HinderedRotor'])
                self.assertEqual(rxn.p_species[0].arkane_rotor_modes, [])

    def test_the_kinetics_run_stamps_the_aec_yml_digest_on_the_ts_e0(self):
        """The TS E0 written by a kinetics run carries the digest of data/AEC.yml the run rendered atom energies from."""
        with open(os.path.join(ARC_PATH, 'data', 'AEC.yml'), 'rb') as f:
            expected = hashlib.sha256(f.read()).hexdigest()
        content = (conformer_block('nitroethane', -10.0, []) + conformer_block('ethyl_nitrite', -5.0, [])
                   + TestArkaneOutputParsing.kinetics_output_content.replace(
                       "conformer(label='TS0', E0=(50.0, 'kJ/mol'), modes=[], spin_multiplicity=2, optical_isomers=1)",
                       conformer_block('TS0', 50.0, [])))
        self.assertEqual(self._compute_kinetics(Level('gfn2'), content).ts_species.e0_aec_yml_sha256, expected)
        self.assertIsNone(self._compute_kinetics(self.no_corrections, content).ts_species.e0_aec_yml_sha256)

    def test_kinetics_parsed_without_a_rendered_input_state_no_switch(self):
        """Parsing with no record of the run's switches stamps null, never a default."""
        rxn = TestArkaneOutputParsing.isomerization_reaction()
        parse_reaction_kinetics(rxn, TestArkaneOutputParsing.kinetics_output_content)
        self.assertIsNone(rxn.kinetics['atom_corrections_applied'])
        self.assertIsNone(rxn.ts_species.e0_atom_corrections_applied)
        self.assertIsNone(rxn.ts_species.e0_bond_corrections_applied)

    def test_the_ts_check_e0_run_switches_travel_with_the_copied_e0(self):
        """``compute_rxn_e0`` runs an E0-only Arkane job without BAC on a copy of the reaction, and
        ``copy_e0_values`` brings each E0 and its switches back, so the TS carries the switches of that run while a
        well that already has an E0 keeps its own E0 and switches."""
        rxn = TestArkaneOutputParsing.isomerization_reaction()
        well = rxn.r_species[0]
        well.e0, well.e0_atom_corrections_applied, well.e0_bond_corrections_applied = -10.0, True, True
        rxn_copy = rxn.copy()
        content = (conformer_block('nitroethane', -11.0, []) + conformer_block('ethyl_nitrite', -5.0, [])
                   + conformer_block('TS0', 50.0, []))
        species = rxn_copy.r_species + rxn_copy.p_species + [rxn_copy.ts_species]
        self._compute_thermo(self.wb97xd, None, content, species=species, e0_only=True)
        rxn.copy_e0_values(rxn_copy)
        self.assertEqual((rxn.ts_species.e0, rxn.ts_species.e0_atom_corrections_applied,
                          rxn.ts_species.e0_bond_corrections_applied), (50.0, True, False))
        self.assertEqual((well.e0, well.e0_atom_corrections_applied, well.e0_bond_corrections_applied),
                         (-10.0, True, True))
        product = rxn.p_species[0]
        self.assertEqual((product.e0, product.e0_atom_corrections_applied, product.e0_bond_corrections_applied),
                         (-5.0, True, False))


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

    def test_the_reverse_rate_is_read_from_the_arkane_output_of_the_reaction(self):
        """A real Arkane kinetics output, which holds the reverse rate Arkane computed from transition state theory,
        states that the reverse rate was computed; an output whose section of the reaction holds no reverse rate
        states that it was not."""
        with open(os.path.join(ARC_TESTING_PATH, 'statmech', 'kinetics_reverse_rate', 'output.py'), 'r') as f:
            content = f.read()
        rxn = self.isomerization_reaction()
        rxn.label = 'rxn_209_C + rxn_209_CO[O] <=> rxn_209_[CH3] + rxn_209_COO'
        parse_reaction_kinetics(rxn, content)
        self.assertAlmostEqual(rxn.kinetics['A'][0], 8.38148e-05)
        self.assertIs(rxn.kinetics['reverse_rate_computed'], True)
        self.assertEqual(rxn.kinetics['tunneling'], 'Eckart')
        rxn = self.isomerization_reaction()
        parse_reaction_kinetics(rxn, self.kinetics_output_content)
        self.assertIs(rxn.kinetics['reverse_rate_computed'], False)

    def test_the_reverse_rate_of_one_reaction_is_not_read_for_the_next(self):
        """The section of a reaction starts after the kinetics statement of the reaction before it."""
        with_reverse = ("# k_rev (TST+T) = Arrhenius(A=(1,'s^-1'), n=0, Ea=(1,'kJ/mol'), T0=(1,'K')) \n\n"
                        "kinetics(\n    label = 'A <=> B',\n    kinetics = Arrhenius(A = (1.0, 's^-1')),\n)\n\n")
        without_reverse = "kinetics(\n    label = 'C <=> D',\n    kinetics = Arrhenius(A = (2.0, 's^-1')),\n)\n"
        content = with_reverse + without_reverse
        self.assertIs(arkane_computed_reverse_rate(content, content.index("kinetics(\n    label = 'A")), True)
        self.assertIs(arkane_computed_reverse_rate(content, content.index("kinetics(\n    label = 'C")), False)
        content = without_reverse + with_reverse
        self.assertIs(arkane_computed_reverse_rate(content, content.index("kinetics(\n    label = 'C")), False)
        self.assertIs(arkane_computed_reverse_rate(content, content.index("kinetics(\n    label = 'A")), True)

    def test_kinetics_not_found_in_the_output_state_no_reverse_rate(self):
        """A reaction whose kinetics statement Arkane did not write gets no kinetics, so no reverse rate flag."""
        rxn = self.isomerization_reaction()
        rxn.label = 'missing <=> reaction'
        parse_reaction_kinetics(rxn, self.kinetics_output_content)
        self.assertIsNone(rxn.kinetics)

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

    ch4_oh_kinetics_output_content = """
conformer(
    label = 'CH4',
    E0 = (-105.336, 'kJ/mol'),
    modes = [
        IdealGasTranslation(mass=(16.0313, 'amu')),
        NonlinearRotor(inertia=([3.17245, 3.17245, 3.17245], 'amu*angstrom^2'), symmetry=12),
        HarmonicOscillator(frequencies=([1306.48, 1306.48, 1306.48, 1534.21, 1534.21, 2994.63, 3101.98, 3101.98,
                                         3101.98], 'cm^-1')),
    ],
    spin_multiplicity = 1,
    optical_isomers = 1,
)

conformer(
    label = 'OH',
    E0 = (22.2577, 'kJ/mol'),
    modes = [
        IdealGasTranslation(mass=(17.0027, 'amu')),
        LinearRotor(inertia=(0.904473, 'amu*angstrom^2'), symmetry=1),
        HarmonicOscillator(frequencies=([3675.45], 'cm^-1')),
    ],
    spin_multiplicity = 2,
    optical_isomers = 1,
)

conformer(
    label = 'CH3',
    E0 = (128.583, 'kJ/mol'),
    modes = [
        IdealGasTranslation(mass=(15.0235, 'amu')),
        NonlinearRotor(inertia=([1.78005, 1.78005, 3.56011], 'amu*angstrom^2'), symmetry=6),
        HarmonicOscillator(frequencies=([537.94, 1395.31, 1395.31, 3097.85, 3276.88, 3276.88], 'cm^-1')),
    ],
    spin_multiplicity = 2,
    optical_isomers = 1,
)

conformer(
    label = 'H2O',
    E0 = (-250.574, 'kJ/mol'),
    modes = [
        IdealGasTranslation(mass=(18.0106, 'amu')),
        NonlinearRotor(inertia=([0.611436, 1.17966, 1.7911], 'amu*angstrom^2'), symmetry=2),
        HarmonicOscillator(frequencies=([1615.43, 3782.01, 3887.1], 'cm^-1')),
    ],
    spin_multiplicity = 1,
    optical_isomers = 1,
)

conformer(
    label = 'TS0',
    E0 = (-58.6912, 'kJ/mol'),
    modes = [
        IdealGasTranslation(mass=(33.0340, 'amu')),
        NonlinearRotor(inertia=([3.84218, 31.1962, 32.0507], 'amu*angstrom^2'), symmetry=1),
        HarmonicOscillator(frequencies=([-16.5, 297.43, 474.12, 765.31, 1066.24, 1093.52, 1209.83, 1399.61,
                                         1442.74, 1453.02, 3055.13, 3171.42, 3177.95, 3794.21], 'cm^-1')),
    ],
    spin_multiplicity = 2,
    optical_isomers = 1,
    frequency = (-1823.56, 'cm^-1'),
)

kinetics(
    label = 'CH4 + OH <=> CH3 + H2O',
    kinetics = Arrhenius(
        A = (-2065, 'cm^3/(mol*s)'),
        n = 3.41,
        Ea = (5.61, 'kJ/mol'),
        T0 = (1, 'K'),
        Tmin = (300, 'K'),
        Tmax = (3000, 'K'),
        comment = 'Fitted to 50 data points; dA = *|/ 1.31, dn = +|- 0.03, dEa = +|- 0.19 kJ/mol',
    ),
)
"""

    @staticmethod
    def ch4_oh_reaction() -> ARCReaction:
        """Build the CH4 + OH <=> CH3 + H2O reaction with a TS species named 'TS0'."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True)
        return rxn

    def test_find_unphysical_frequencies_reports_a_negative_vibration(self):
        """A negative frequency Arkane kept in a TS oscillator is reported, whatever its magnitude."""
        content = self.ch4_oh_kinetics_output_content
        self.assertEqual(find_unphysical_frequencies('TS0', content), [-16.5])
        self.assertEqual(find_unphysical_frequencies('CH4', content), [])
        large = content.replace('[-16.5, 297.43', '[-412.3, 297.43')
        self.assertEqual(find_unphysical_frequencies('TS0', large), [-412.3])

    def test_kinetics_discarded_for_a_negative_ts_vibration(self):
        """A rate coefficient whose TS kept a second imaginary mode as a vibration is discarded, naming the case."""
        with self.assertLogs('arc', level='ERROR') as cm:
            rxn = self.parse_kinetics(self.ch4_oh_kinetics_output_content, rxn=self.ch4_oh_reaction())
        self.assertIsNone(rxn.kinetics)
        self.assertIn('TS0: [-16.5] cm^-1', rxn.long_kinetic_description)
        log = '\n'.join(cm.output)
        self.assertIn('second imaginary frequency of the TS that Arkane kept as a vibration (Q-Chem logs)', log)
        self.assertIn('hindered rotor via a rotor scan', log)
        self.assertIn('unphysical, and negative for an odd number of them', log)

    def test_kinetics_kept_for_a_healthy_ts(self):
        """A rate coefficient whose reactants, products and TS carry only positive vibrations is kept."""
        content = self.ch4_oh_kinetics_output_content.replace('[-16.5, 297.43', '[297.43').replace(
            "A = (-2065, 'cm^3/(mol*s)')", "A = (2.31e+07, 'cm^3/(mol*s)')")
        rxn = self.parse_kinetics(content, rxn=self.ch4_oh_reaction())
        self.assertAlmostEqual(rxn.kinetics['A'][0], 2.31e+07)
        self.assertNotIn('discarded', rxn.long_kinetic_description)

    def test_kinetics_discarded_for_a_negative_reactant_vibration(self):
        """A negative vibration in a reactant, with a healthy TS, also discards the rate coefficient."""
        content = self.ch4_oh_kinetics_output_content.replace('[-16.5, 297.43', '[297.43').replace(
            '[1306.48, 1306.48, 1306.48', '[-35.2, 1306.48, 1306.48')
        with self.assertLogs('arc', level='ERROR') as cm:
            rxn = self.parse_kinetics(content, rxn=self.ch4_oh_reaction())
        self.assertIsNone(rxn.kinetics)
        self.assertIn('CH4: [-35.2] cm^-1', rxn.long_kinetic_description)
        self.assertNotIn('TS0', rxn.long_kinetic_description)
        self.assertNotIn('second imaginary frequency of the TS', '\n'.join(cm.output))

    ch4_oh_ts_frequencies = """[-16.5, 297.43, 474.12, 765.31, 1066.24, 1093.52, 1209.83, 1399.61,
                                         1442.74, 1453.02, 3055.13, 3171.42, 3177.95, 3794.21]"""
    gaussian_ts_log = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
    gaussian_ts_frequencies = """[266.95, 362.85, 705.25, 885.55, 1127.56, 1249.61, 1389.68, 1441.34, 1471.72,
                                         3081.17, 3206.08, 3211.75, 3750.37]"""
    projected_gaussian_ts_frequencies = """[262.41, 360.12, 703.88, 884.97, 1126.85, 1249.02, 1389.11, 1440.96,
                                         1471.20, 3081.03, 3205.97, 3211.62, 3750.29]"""
    hindered_rotor_mode = """        HinderedRotor(inertia=(0.85213, 'amu*angstrom^2'), symmetry=1,
                      fourier=([[-0.0302, -0.4167, 0.0122, -0.0381, -0.0091], [0.1527, 0.0213, -0.0154, 0.0076,
                      0.0033]], 'kJ/mol'), quantum=None, semiclassical=True),
"""
    free_rotor_mode = """        FreeRotor(inertia=(0.85213, 'amu*angstrom^2'), symmetry=1),
"""

    def ts_kinetics_output_content(self, ts_frequencies: str, rotor_mode: str | None = None) -> str:
        """
        Return the CH4 + OH Arkane output with a positive rate, the TS oscillator set to ``ts_frequencies``,
        and ``rotor_mode`` among the TS modes.
        """
        content = self.ch4_oh_kinetics_output_content.replace(self.ch4_oh_ts_frequencies, ts_frequencies).replace(
            "A = (-2065, 'cm^3/(mol*s)')", "A = (2.31e+07, 'cm^3/(mol*s)')")
        if rotor_mode is not None:
            ts_modes = "        NonlinearRotor(inertia=([3.84218, 31.1962, 32.0507], 'amu*angstrom^2'), symmetry=1),\n"
            content = content.replace(ts_modes, ts_modes + rotor_mode)
        return content

    def gaussian_ts_reaction(self, freqs: list[float] | None = None) -> ARCReaction:
        """Build the CH4 + OH reaction, its TS with ``freqs`` or the frequencies ARC parses from a real Gaussian log."""
        rxn = self.ch4_oh_reaction()
        rxn.ts_species.freqs = freqs if freqs is not None \
            else [float(freq) for freq in parser.parse_frequencies(self.gaussian_ts_log)]
        return rxn

    def test_kinetics_flagged_for_a_gaussian_ts_with_an_uncovered_imaginary_mode(self):
        """A Gaussian TS whose second imaginary mode Arkane dropped keeps its rate coefficient, flagged, once."""
        content = self.ts_kinetics_output_content(self.gaussian_ts_frequencies)
        with self.assertLogs('arc', level='WARNING') as cm:
            rxn = self.parse_kinetics(content, rxn=self.gaussian_ts_reaction())
        self.assertAlmostEqual(rxn.kinetics['A'][0], 2.31e+07)
        self.assertIn('Rate coefficient likely underestimated: TS TS0 has additional imaginary frequencies '
                      '[-60.4674] cm^-1', rxn.long_kinetic_description)
        log = '\n'.join(cm.output)
        self.assertIn('CH4 + OH <=> CH3 + H2O', log)
        self.assertIn('likely underestimated. If a mode is a torsion, treat it as a hindered rotor with a rotor '
                      'scan; otherwise check whether it is numerical noise.', log)
        rxn = self.parse_kinetics(content, rxn=rxn)
        self.assertEqual(rxn.long_kinetic_description.count('likely underestimated'), 1)

    def test_kinetics_flagged_for_an_orca_ts_with_an_uncovered_imaginary_mode(self):
        """An ORCA TS whose second imaginary mode Arkane dropped (it keeps f > 0) keeps its rate, flagged."""
        content = self.ts_kinetics_output_content(self.ch4_oh_ts_frequencies.replace('[-16.5, ', '['))
        freqs = [-1823.56, -28.71, 297.43, 474.12, 765.31, 1066.24, 1093.52, 1209.83, 1399.61, 1442.74, 1453.02,
                 3055.13, 3171.42, 3177.95, 3794.21]
        rxn = self.parse_kinetics(content, rxn=self.gaussian_ts_reaction(freqs=freqs))
        self.assertAlmostEqual(rxn.kinetics['A'][0], 2.31e+07)
        self.assertIn('TS TS0 has additional imaginary frequencies [-28.71] cm^-1', rxn.long_kinetic_description)

    def test_kinetics_not_flagged_when_a_hindered_rotor_covers_the_mode(self):
        """A TS whose Arkane conformer has a hindered rotor is not flagged: Arkane projected the rotor out."""
        content = self.ts_kinetics_output_content(self.projected_gaussian_ts_frequencies,
                                                  rotor_mode=self.hindered_rotor_mode)
        rxn = self.parse_kinetics(content, rxn=self.gaussian_ts_reaction())
        self.assertAlmostEqual(rxn.kinetics['A'][0], 2.31e+07)
        self.assertNotIn('likely underestimated', rxn.long_kinetic_description)

    def test_kinetics_not_flagged_when_a_free_rotor_covers_the_mode(self):
        """A TS whose Arkane conformer has a free rotor is not flagged either."""
        content = self.ts_kinetics_output_content(self.projected_gaussian_ts_frequencies,
                                                  rotor_mode=self.free_rotor_mode)
        rxn = self.parse_kinetics(content, rxn=self.gaussian_ts_reaction())
        self.assertAlmostEqual(rxn.kinetics['A'][0], 2.31e+07)
        self.assertNotIn('likely underestimated', rxn.long_kinetic_description)

    def test_kinetics_not_flagged_for_a_single_imaginary_mode(self):
        """A TS with only its reaction mode imaginary is not flagged."""
        freqs = [float(freq) for freq in parser.parse_frequencies(self.gaussian_ts_log) if not -100 < freq < 0]
        rxn = self.parse_kinetics(self.ts_kinetics_output_content(self.gaussian_ts_frequencies),
                                  rxn=self.gaussian_ts_reaction(freqs=freqs))
        self.assertAlmostEqual(rxn.kinetics['A'][0], 2.31e+07)
        self.assertNotIn('likely underestimated', rxn.long_kinetic_description)

    def test_a_negative_vibration_discards_without_a_flag(self):
        """A Q-Chem TS whose second imaginary mode Arkane kept as a negative vibration is discarded, not flagged."""
        freqs = [-1823.56, -16.5, 297.43, 474.12, 765.31, 1066.24, 1093.52, 1209.83, 1399.61, 1442.74, 1453.02,
                 3055.13, 3171.42, 3177.95, 3794.21]
        with self.assertLogs('arc', level='WARNING') as cm:
            rxn = self.parse_kinetics(self.ch4_oh_kinetics_output_content, rxn=self.gaussian_ts_reaction(freqs=freqs))
        self.assertIsNone(rxn.kinetics)
        self.assertIn('Rate coefficient discarded:', rxn.long_kinetic_description)
        self.assertNotIn('likely underestimated', rxn.long_kinetic_description)
        self.assertNotIn('likely underestimated', '\n'.join(cm.output))

    def parse_thermo(self, output_content: str, species: list[ARCSpecies], e0_only: bool = False) -> None:
        """Run the adapter's thermo parser over an Arkane ``output.py`` with ``output_content``."""
        statmech_dir = tempfile.mkdtemp(prefix='test_Arkane_thermo_')
        self.addCleanup(shutil.rmtree, statmech_dir, ignore_errors=True)
        with open(os.path.join(statmech_dir, 'output.py'), 'w') as f:
            f.write(output_content)
        save_yaml_file(path=os.path.join(statmech_dir, 'thermo.yaml'),
                       content={spc.label: {'H298': -74.6, 'S298': 186.3, 'data': 'NASA()'} for spc in species})
        adapter = ArkaneAdapter(output_directory=os.path.join(statmech_dir, 'output'),
                                calcs_directory=os.path.join(statmech_dir, 'calcs'),
                                output_dict=dict(),
                                bac_type=None,
                                species=species,
                                )
        with unittest.mock.patch('arc.statmech.arkane.execute_command', return_value=('', '')):
            adapter.parse_arkane_thermo_output(statmech_dir, e0_only=e0_only)

    def test_thermo_discarded_for_a_negative_vibration(self):
        """Thermo computed from a conformer with a negative vibration is discarded; a sound sibling keeps its thermo."""
        content = self.ch4_oh_kinetics_output_content.replace(
            '[1306.48, 1306.48, 1306.48', '[-35.2, 1306.48, 1306.48')
        ch4, h2o = ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='H2O', smiles='O')
        h2o.long_thermo_description = "Bond corrections: {'O-H': 2}\n"
        self.parse_thermo(content, [ch4, h2o])
        self.assertIsNone(ch4.thermo.H298)
        self.assertIn('Thermo discarded: unphysical vibrational frequencies (CH4: [-35.2] cm^-1).',
                      ch4.long_thermo_description)
        self.assertEqual(h2o.thermo.H298, -74.6)
        self.assertEqual(h2o.long_thermo_description, "Bond corrections: {'O-H': 2}\n")

    def test_thermo_discard_note_clears_once_resolved(self):
        """A species parsed again with physical vibrations keeps its thermo and drops the earlier discard note."""
        ch4 = ARCSpecies(label='CH4', smiles='C')
        self.parse_thermo(self.ch4_oh_kinetics_output_content.replace(
            '[1306.48, 1306.48, 1306.48', '[-35.2, 1306.48, 1306.48'), [ch4])
        self.parse_thermo(self.ch4_oh_kinetics_output_content, [ch4])
        self.assertEqual(ch4.thermo.H298, -74.6)
        self.assertNotIn('discarded', ch4.long_thermo_description)

    ch4_thermo_block = """
thermo(
    label = 'CH4',
    thermo = ThermoData(H298=(-74.87, 'kJ/mol'), S298=(186.25, 'J/(mol*K)'), Tmin=(10, 'K'), Tmax=(3000, 'K')),
)
"""

    def test_thermo_parsed_clean_then_with_a_negative_vibration_is_discarded(self):
        """Thermo a species had from a clean parse is removed when it is parsed again with a negative vibration."""
        ch4 = ARCSpecies(label='CH4', smiles='C')
        self.parse_thermo(self.ch4_oh_kinetics_output_content + self.ch4_thermo_block, [ch4])
        self.assertEqual(ch4.thermo.H298, -74.6)
        self.assertEqual(ch4.thermo.S298, 186.3)
        self.assertEqual(ch4.thermo.data, 'NASA()')
        self.parse_thermo(self.ch4_oh_kinetics_output_content.replace(
            '[1306.48, 1306.48, 1306.48', '[-35.2, 1306.48, 1306.48') + self.ch4_thermo_block, [ch4])
        self.assertIsNone(ch4.thermo.H298)
        self.assertIsNone(ch4.thermo.S298)
        self.assertIsNone(ch4.thermo.data)

    def test_e0_only_pass_does_not_discard_thermo(self):
        """An E0-only pass parses E0 from a conformer with a negative vibration without discarding any thermo."""
        ts = ARCSpecies(label='TS0', is_ts=True)
        with self.assertNoLogs('arc', level='ERROR'):
            self.parse_thermo(self.ch4_oh_kinetics_output_content, [ts], e0_only=True)
        self.assertAlmostEqual(ts.e0, -58.6912)
        self.assertEqual(ts.long_thermo_description, '')

    def test_replace_discard_note(self):
        """A discard note replaces an earlier one, and a missing description with no note becomes empty."""
        self.assertEqual(replace_discard_note(None, prefix='Thermo discarded:', note=None), '')
        self.assertEqual(replace_discard_note('Bond corrections\n', prefix='Thermo discarded:', note=None),
                         'Bond corrections\n')
        self.assertEqual(replace_discard_note('Bond corrections\nThermo discarded: old.', prefix='Thermo discarded:',
                                              note='Thermo discarded: new.'),
                         'Bond corrections\nThermo discarded: new.')

    @staticmethod
    def enol_reaction() -> ARCReaction:
        """Build the vinyl alcohol <=> acetaldehyde reaction of the kinetics fixture."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R1', smiles='C=CO')],
                          p_species=[ARCSpecies(label='P1', smiles='CC=O')])
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True)
        return rxn

    @staticmethod
    def abstraction_reaction() -> ARCReaction:
        """Build an H abstraction reaction with the label of the kinetics fixture."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R1', smiles='C'), ARCSpecies(label='R2', smiles='[OH]')],
                          p_species=[ARCSpecies(label='P1', smiles='[CH3]'), ARCSpecies(label='P2', smiles='O')])
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True)
        return rxn

    @staticmethod
    def read_kinetics_fixture() -> str:
        """Read an Arkane output with a reaction that is fitted well, followed by one that is fitted poorly."""
        with open(os.path.join(ARC_TESTING_PATH, 'statmech', 'kinetics', 'output.py'), 'r') as f:
            return f.read()

    def get_fit_logs(self, content: str, rxn: ARCReaction, level: str = 'WARNING') -> list[str]:
        """Parse the kinetics of a reaction, and return the log messages on its Arrhenius fit."""
        with unittest.mock.patch('arc.statmech.arkane.logger') as mock_logger:
            self.parse_kinetics(content, rxn=rxn)
        return [call.args[0] for call in getattr(mock_logger, level.lower()).call_args_list
                if 'Arrhenius fit' in call.args[0]]

    def test_a_poor_arrhenius_fit_is_warned_about(self):
        """Test the warning on a fit that is far from the rate coefficients of Arkane, and that the rate is kept"""
        rxn = self.enol_reaction()
        self.assertEqual(self.get_fit_logs(self.read_kinetics_fixture(), rxn),
                         ['The Arrhenius fit of reaction R1 <=> P1 over 300-3000 K is poor: compared to the rate '
                          'coefficients that Arkane computed, it is up to 11.9 times too high (at 3000 K). '
                          'Consider raising T_min to 450 K: a fit over 450-3000 K should be within a '
                          'factor of about 1.7.'])
        self.assertEqual(rxn.kinetics['A'], (4.21307e-25, 's^-1'))
        self.assertEqual(rxn.kinetics['n'], 10.6302)
        self.assertEqual(rxn.kinetics['Ea'], (130.464, 'kJ/mol'))

    def test_a_good_arrhenius_fit_is_not_warned_about(self):
        """Test that a good fit gives no warning, in the same output file as a poor one and in either order"""
        content = self.read_kinetics_fixture()
        split = content.index('#   ======= =========== ===', content.index('kinetics('))
        for output in (content, content[split:] + '\n' + content[:split]):
            self.assertEqual(self.get_fit_logs(output, self.abstraction_reaction()), list())
            self.assertEqual(self.get_fit_logs(output, self.abstraction_reaction(), level='DEBUG'), list())
            self.assertEqual(len(self.get_fit_logs(output, self.enol_reaction())), 1)

    def test_an_arrhenius_fit_that_is_too_low_is_warned_about(self):
        """Test that a fit below the rate coefficients of Arkane is reported as too low"""
        content = self.read_kinetics_fixture().replace("A = (5473.9, 'cm^3/(mol*s)')", "A = (547.39, 'cm^3/(mol*s)')")
        logs = self.get_fit_logs(content, self.abstraction_reaction())
        self.assertEqual(len(logs), 1)
        self.assertIn('times too low', logs[0])

    def test_the_arrhenius_fit_check_honors_t0_ea_units_and_the_fit_range(self):
        """Test that the same rate written with another T0 or Ea unit, or a narrower range, is checked correctly"""
        content = self.read_kinetics_fixture()
        start = content.index("label = 'R1 + R2 <=> P1 + P2'")
        end = content.index('#   =======', start)
        fit = content[start:end]
        other_units = fit.replace('A = (5473.9,', f'A = ({5473.9 * 298 ** 3.11255},').replace(
            'T0 = (1,', 'T0 = (298,').replace("(39.9862, 'kJ/mol')", f"({39.9862 / 4.184}, 'kcal/mol')")
        self.assertEqual(self.get_fit_logs(content.replace(fit, other_units), self.abstraction_reaction()), list())
        poor_fit = content[content.index("label = 'R1 <=> P1'"):]
        narrow = content.replace(poor_fit, poor_fit.replace('Tmax = (3000,', 'Tmax = (1000,'))
        logs = self.get_fit_logs(narrow, self.enol_reaction())
        self.assertFalse(any('3000 K' in log for log in logs))

    def test_an_arrhenius_fit_without_a_readable_table_is_not_checked(self):
        """Test that a missing, malformed, or mismatched table gives a debug record, and no warning or error"""
        content = self.read_kinetics_fixture()
        first_end = content.index('#   ======= =========== ===', content.index('kinetics('))
        no_table = content[:first_end] + content[content.index('# kinetics fitted', first_end):]
        malformed = content.replace('1.734e+09 s^-1', '********* s^-1')
        other_units = content.replace("A = (4.21307e-25, 's^-1')", "A = (4.21307e-25, 'min^-1')")
        zero_t0 = content.replace("T0 = (1, 'K')", "T0 = (0, 'K')")
        no_ea = content.replace("Ea = (130.464, 'kJ/mol'),", '')
        overflow = content.replace('n = 10.6302', 'n = 1000').replace("T0 = (1, 'K')", "T0 = (298, 'K')")
        for output in (no_table, malformed, other_units, zero_t0, no_ea, overflow):
            self.assertEqual(self.get_fit_logs(output, self.enol_reaction()), list())
            self.assertEqual(len(self.get_fit_logs(output, self.enol_reaction(), level='DEBUG')), 1)

    def test_find_t_min_for_arrhenius_fit(self):
        """Test that a higher T_min is found for a rate that tunnels at low temperatures, and only for such a rate"""
        rates, _ = parse_arkane_forward_rates('R1 <=> P1', self.read_kinetics_fixture())
        T_min, factor = find_t_min_for_arrhenius_fit(rates)
        self.assertEqual(T_min, 450)
        self.assertLess(factor, 2)
        scattered = [(T, k * 10 ** (-1) ** i) for i, (T, k) in enumerate(rates)]
        self.assertIsNone(find_t_min_for_arrhenius_fit(scattered))
        self.assertIsNone(find_t_min_for_arrhenius_fit(rates[:3]))

    def test_the_suggested_t_min_holds_for_the_temperatures_of_a_new_run(self):
        """Test that the fit from the suggested T_min is good on a new temperature grid, and that a coarse table
        gives no suggestion"""
        def get_rates(T_min: float, count: int) -> list[tuple[float, float]]:
            """Tabulate a rate with a sharp change of slope at 414 K, at temperatures evenly spaced in 1/T."""
            temperatures = 1 / np.linspace(1 / 3000, 1 / T_min, count)
            return [(float(T), float(1 + np.exp(40 * (1 - 414 / T)))) for T in temperatures]

        self.assertIsNone(find_t_min_for_arrhenius_fit(get_rates(T_min=300, count=10)))
        for count in (20, 50):
            T_min, _ = find_t_min_for_arrhenius_fit(get_rates(T_min=300, count=count))
            T, k = np.array(get_rates(T_min=T_min, count=count)).T
            terms = np.column_stack((np.ones_like(T), np.log(T), 1 / T))
            residuals = terms @ np.linalg.lstsq(terms, np.log(k), rcond=None)[0] - np.log(k)
            self.assertLess(np.exp(np.max(np.abs(residuals))), 2)

    def test_the_arrhenius_fit_warning_does_not_suggest_t_min_if_it_does_not_help(self):
        """Test the advice on a poor fit that a higher T_min does not improve"""
        content = self.read_kinetics_fixture()
        for i, k in enumerate(('1.734e+09', '5.333e+07', '1.748e+06', '6.005e+04', '2.140e+03', '7.872e+01')):
            content = content.replace(f'{k} s^-1', f'{float(k) * 100 ** (-1) ** i:.3e} s^-1')
        logs = self.get_fit_logs(content, self.enol_reaction())
        self.assertEqual(len(logs), 1)
        self.assertNotIn('raising', logs[0])
        self.assertIn('Consider a narrower temperature range (T_min, T_max).', logs[0])

    def test_parse_arkane_forward_rates(self):
        """Test that the forward table of the right reaction is read, without rows Arkane did not compute by TST"""
        content = self.read_kinetics_fixture()
        rates, units = parse_arkane_forward_rates('R1 <=> P1', content)
        self.assertEqual(units, 's^-1')
        self.assertEqual(len(rates), 50)
        self.assertEqual(rates[0], (3000.0, 1.734e9))
        self.assertEqual(rates[-1], (300.0, 1.944e-20))
        rates, units = parse_arkane_forward_rates('R1 + R2 <=> P1 + P2', content)
        self.assertEqual(units, 'cm^3/(mol*s)')
        self.assertEqual(len(rates), 50)
        self.assertEqual(parse_arkane_forward_rates('R1 <=> P2', content), (list(), None))
        no_tst_row = content.replace('     1.05046   1.734e+09', '           0   1.734e+03')
        rates, _ = parse_arkane_forward_rates('R1 <=> P1', no_tst_row)
        self.assertEqual(rates[0], (2534.48, 3.012e8))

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
        self.assertNotIn('opticalIsomers =', content)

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
                    "spin_multiplicity = 1\n# opticalIsomers not set by ARC (not determined: no optimised geometry); "
                    "Arkane estimates it from the point group\n\nenergy = Log('/path/sp.out')\n"
                    "geometry = Log('/path/freq.out')\nfrequencies = Log('/path/freq.out')\n\nbonds = {'H-N': 3}\n\n\n")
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
        self.assertNotIn('opticalIsomers =', content)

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
        self.assertNotIn('opticalIsomers =', content)

    def test_arkane_derived_optical_isomers_are_not_user_given(self):
        """An optical isomer count from Arkane or from ARC is neither saved by as_dict nor written as user-given."""
        spc = ARCSpecies(label='CHFClBr', smiles='FC(Cl)Br')
        spc.final_xyz = spc.get_xyz()
        _parse_conformer_statmech(spc, self.conformer_output('CHFClBr', symmetry=1, optical_isomers=1))
        self.assertEqual(spc.optical_isomers, 1)
        self.assertIn('optical_isomers', spc.statmech_derived)
        self.assertFalse(spc.has_user_optical_isomers())
        self.assertNotIn('optical_isomers', spc.as_dict())
        content = self.render(spc)
        self.assertNotIn(USER_OPTICAL_ISOMERS_CAUSE, content)
        self.assertNotIn('opticalIsomers = 1\n', content)
        self.assertIn('opticalIsomers = 2\n', content)
        self.assertEqual(spc.optical_isomers, 2)
        self.assertNotEqual(spc.optical_isomers_cause, USER_OPTICAL_ISOMERS_CAUSE)
        self.assertFalse(spc.has_user_optical_isomers())
        self.assertNotIn('optical_isomers', spc.as_dict())
        fresh = ARCSpecies(label='CHFClBr', smiles='FC(Cl)Br')
        fresh.final_xyz = spc.final_xyz
        self.assertIn('opticalIsomers = 2\n', self.render(fresh))
        self.assertIn('optical_isomers', fresh.statmech_derived)
        self.assertNotIn('optical_isomers', fresh.as_dict())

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


class TestArkaneScanLog(unittest.TestCase):
    """Tests for the scan Arkane reads a hindered rotor from."""

    def setUp(self):
        """Create a fresh scratch directory for each test."""
        self.tmpdir = tempfile.mkdtemp(prefix='test_Arkane_scan_log_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.qchem_scan = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'QChem_methanol', 'scan_nosym.out')

    def render(self, scan_path: str) -> str:
        """
        Generate the Arkane file of a methanol with one hindered rotor that was scanned in ``scan_path``.

        Args:
            scan_path (str): The path to the scan output file.

        Returns:
            str: The content of the generated file.
        """
        spc = ARCSpecies(label='CH3OH', smiles='CO')
        spc.rotors_dict = {0: {'success': True, 'scan_path': scan_path, 'pivots': [1, 2], 'top': [3, 4, 5],
                               'symmetry': 3}}
        output_dict = {'CH3OH': {'paths': {'freq': '/path/freq.out', 'sp': '/path/sp.out', 'composite': ''}}}
        adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir,
                                output_dict=output_dict, species=[spc])
        adapter.generate_species_files(statmech_dir=self.tmpdir, skip_rotors=False)
        with open(os.path.join(self.tmpdir, 'species', 'CH3OH.py'), 'r', encoding='utf-8') as f:
            return f.read()

    def read_scan_file(self) -> tuple[list[float], list[float]]:
        """
        Read the scan file ARC wrote for Arkane.

        Returns:
            tuple[list[float], list[float]]: The angles in degrees and the energies in kJ/mol.
        """
        path = os.path.join(self.tmpdir, 'species', 'CH3OH_rotor_0_scan.txt')
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[0].split(), ['Angle', '(degrees)', 'Energy', '(kJ/mol)'])
        rows = [[float(token) for token in line.split()] for line in lines[1:]]
        return [row[0] for row in rows], [row[1] for row in rows]

    def test_a_qchem_rotor_is_given_to_arkane_as_a_scan_file_that_starts_at_the_minimum(self):
        """A Q-Chem scan is handed to Arkane as the closed scan ARC parsed, not as the raw log."""
        content = self.render(self.qchem_scan)
        scan_file = os.path.join(self.tmpdir, 'species', 'CH3OH_rotor_0_scan.txt')
        self.assertIn(f"scanLog=ScanLog('{scan_file}'),", content)
        self.assertNotIn('scan_nosym.out', content)
        angles, energies = self.read_scan_file()
        self.assertEqual(angles, [30.0 * i for i in range(13)])
        self.assertEqual(energies[0], 0.0)
        self.assertEqual(energies[-1], 0.0)
        self.assertEqual(min(energies), 0.0)
        self.assertAlmostEqual(energies[6], (-115.6290350045 + 115.6311991954) * E_h_kJmol, places=3)

    def test_the_scan_file_of_a_qchem_rotor_starts_at_the_optimized_conformer(self):
        """The first row of the scan file is the grid point nearest to the optimized conformer, which is not at
        -180 degrees, and the scan turns a full rotation from it."""
        reference = parser.parse_1d_scan_energies_hartree(log_file_path=self.qchem_scan)[0]
        by_value = {30.0 * i - 180.0: reference[i] for i in range(13)}
        scan = QChemParser(self.qchem_scan)._read_scan_points()
        with unittest.mock.patch.object(QChemParser, '_read_scan_points', return_value={**scan, 'd0': -88.0}):
            content = self.render(self.qchem_scan)
        self.assertIn('ScanLog(', content)
        angles, energies = self.read_scan_file()
        self.assertEqual(angles, [30.0 * i for i in range(13)])
        values = [-90.0 + 30.0 * i for i in range(12)]
        values = [value - 360.0 if value > 150.0 else value for value in values]
        expected = [(by_value[value] - min(reference)) * E_h_kJmol for value in values + [-90.0]]
        for found, wanted in zip(energies, expected):
            self.assertAlmostEqual(found, wanted, places=3)
        self.assertEqual(energies[0], energies[-1])
        self.assertNotAlmostEqual(energies[0], 0.0, places=1)

    def test_a_qchem_rotor_scanned_as_a_chain_of_optimizations_is_given_to_arkane_as_the_same_scan_file(self):
        """A Q-Chem scan that ran as a chain of constrained optimizations is handed to Arkane as the scan file of the
        pes_scan job of the same points."""
        with open(self.qchem_scan, 'r', encoding='utf-8') as f:
            lines = f.read().splitlines()
        chain_path = os.path.join(self.tmpdir, 'chain.out')
        with open(chain_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(qchem_scan_as_chain(lines)) + '\n')
        self.render(self.qchem_scan)
        expected = self.read_scan_file()
        content = self.render(chain_path)
        self.assertIn('ScanLog(', content)
        self.assertNotIn('chain.out', content)
        self.assertEqual(self.read_scan_file(), expected)

    def test_a_gaussian_rotor_is_given_to_arkane_as_its_log(self):
        """A Gaussian scan log is read by Arkane as it is, and no scan file is written."""
        path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'sBuOH.out')
        content = self.render(path)
        self.assertIn(f"scanLog=Log('{path}'),", content)
        self.assertNotIn('ScanLog', content)
        self.assertFalse(os.path.isfile(os.path.join(self.tmpdir, 'species', 'CH3OH_rotor_0_scan.txt')))

    def test_an_unparsable_qchem_scan_falls_back_to_the_log_with_a_warning(self):
        """A Q-Chem scan ARC cannot parse is given to Arkane as its log, and the fallback is logged."""
        with unittest.mock.patch.object(QChemParser, '_read_scan_points', return_value=None):
            with self.assertLogs('arc', level='WARNING') as cm:
                content = self.render(self.qchem_scan)
        self.assertIn(f"scanLog=Log('{self.qchem_scan}'),", content)
        self.assertTrue(any('Could not parse the Q-Chem scan' in line for line in cm.output))

    def test_an_orca_rotor_is_given_to_arkane_as_a_scan_file(self):
        """An ORCA scan is handed to Arkane as a text file that holds the scan ARC parsed, in degrees and kJ/mol."""
        orca_scan = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'orca', 'dft.txt')
        scan_file = os.path.join(self.tmpdir, 'species', 'CH3OH_rotor_0_scan.txt')
        content = self.render(orca_scan)
        self.assertIn(f"scanLog=ScanLog('{scan_file}'),", content)
        self.assertNotIn('dft.txt', content)
        with open(scan_file, 'r', encoding='utf-8') as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[0].split(), ['Angle', '(degrees)', 'Energy', '(kJ/mol)'])
        rows = [[float(token) for token in line.split()] for line in lines[1:]]
        energies, angles = parser.parse_1d_scan_energies(log_file_path=orca_scan)
        self.assertEqual(len(rows), 40)
        self.assertEqual(rows[0][0], 0.0)
        self.assertEqual(rows[-1][0], 360.0)
        self.assertAlmostEqual(rows[1][1] - rows[0][1], (-205.56304415 + 205.56412863) * E_h_kJmol, places=2)
        for row, angle, energy in zip(rows, angles, energies):
            self.assertAlmostEqual(row[0], angle, delta=0.0051)
            self.assertAlmostEqual(row[1], energy, delta=0.00051)

    def test_an_orca_log_without_a_scan_surface_falls_back_to_the_log_with_a_warning(self):
        """An ORCA log that holds no scan surface is given to Arkane as its log, and the fallback is logged."""
        scan_file = os.path.join(self.tmpdir, 'species', 'CH3OH_rotor_0_scan.txt')
        path = os.path.join(self.tmpdir, 'input.log')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('                                 * O   R   C   A *\n\n.... aborting the run\n')
        with self.assertLogs('arc', level='WARNING') as cm:
            content = self.render(path)
        self.assertIn(f"scanLog=Log('{path}'),", content)
        self.assertFalse(os.path.isfile(scan_file))
        self.assertTrue(any('Could not parse the ORCA scan' in line for line in cm.output))

    def test_a_missing_scan_file_is_given_to_arkane_as_its_path(self):
        """The path of a scan log that does not exist is written as it is."""
        path = os.path.join(self.tmpdir, 'missing.log')
        self.assertIn(f"scanLog=Log('{path}'),", self.render(path))


class TestArkaneFreqLog(unittest.TestCase):
    """Tests for the log Arkane reads the geometry and the force constants of a species with rotors from."""

    def setUp(self):
        """Create a fresh scratch directory for each test."""
        self.tmpdir = tempfile.mkdtemp(prefix='test_Arkane_freq_log_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.qchem_freq = os.path.join(ARC_TESTING_PATH, 'freq', 'QChem_hessian', 'freq_v4.out')
        self.copy_path = os.path.join(self.tmpdir, 'species', 'CH3OH_freq_hessian.out')

    def render(self, freq_path: str, skip_rotors: bool = False) -> str:
        """
        Generate the Arkane file of a methanol with one hindered rotor.

        Args:
            freq_path (str): The path to the frequency log.
            skip_rotors (bool, optional): Whether to skip the rotors.

        Returns:
            str: The content of the generated file.
        """
        spc = ARCSpecies(label='CH3OH', smiles='CO')
        spc.rotors_dict = {0: {'success': True, 'scan_path': os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'sBuOH.out'),
                               'pivots': [1, 2], 'top': [3, 4, 5], 'symmetry': 3}}
        output_dict = {'CH3OH': {'paths': {'freq': freq_path, 'sp': '/path/sp.out', 'composite': ''}}}
        adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir,
                                output_dict=output_dict, species=[spc])
        adapter.generate_species_files(statmech_dir=self.tmpdir, skip_rotors=skip_rotors)
        with open(os.path.join(self.tmpdir, 'species', 'CH3OH.py'), 'r', encoding='utf-8') as f:
            return f.read()

    def test_a_qchem_6_log_is_given_to_arkane_with_the_hessian_block_it_reads(self):
        """The geometry and the force constants are read from a copy of the log with the Hessian below
        ``Hessian of the SCF Energy``, and the copy holds the Hessian of the log and the log as it was."""
        content = self.render(self.qchem_freq)
        self.assertIn(f"geometry = Log('{self.copy_path}')\n", content)
        self.assertIn(f"frequencies = Log('{self.copy_path}')\n", content)
        self.assertIn("energy = Log('/path/sp.out')\n", content)
        with open(self.qchem_freq) as f:
            original = f.read()
        with open(self.copy_path) as f:
            copy = f.read()
        self.assertTrue(copy.startswith(original.rstrip('\n') + '\n'))
        self.assertEqual(copy.count('Hessian of the SCF Energy'), 1)
        lines = copy.splitlines()
        title = lines.index(' Hessian of the SCF Energy')
        self.assertEqual(lines[title + 1], ''.join(f'{column:>12d}' for column in range(1, 7)))
        self.assertEqual(lines[title + 2].split()[0], '1')
        self.assertEqual(len(lines[title + 2].split()), 7)
        self.assertEqual(lines[title + 1 + 3 * 22].split(), ['19', '20', '21'])
        self.assertEqual(len(lines[title + 2 + 3 * 22].split()), 4)
        reference = QChemParser(self.qchem_freq).parse_cartesian_hessian_lower_triangle()
        written = QChemParser(self.copy_path).parse_cartesian_hessian_lower_triangle()
        np.testing.assert_allclose(written, reference, atol=1e-7)
        self.assertEqual(QChemParser(self.copy_path).parse_geometry(), QChemParser(self.qchem_freq).parse_geometry())

    def test_other_logs_and_species_without_rotors_are_given_to_arkane_as_they_are(self):
        """A Gaussian log, a log that is not there, a Q-Chem log that has the block, and any log of a species whose
        rotors are skipped are not copied."""
        gaussian = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'sBuOH.out')
        content = self.render(gaussian)
        self.assertIn(f"frequencies = Log('{gaussian}')\n", content)
        self.assertIn(f"geometry = Log('{gaussian}')\n", content)
        self.assertIn("frequencies = Log('/path/freq.out')\n", self.render('/path/freq.out'))
        content = self.render(self.qchem_freq, skip_rotors=True)
        self.assertNotIn('rotors', content)
        self.assertIn(f"frequencies = Log('{self.qchem_freq}')\n", content)
        self.assertFalse(os.path.isfile(self.copy_path))
        qchem_5 = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        self.assertEqual(get_arkane_freq_log(path=qchem_5, label='C2H6', directory=self.tmpdir), qchem_5)
        self.assertFalse(os.path.isfile(os.path.join(self.tmpdir, 'C2H6_freq_hessian.out')))
        copy = get_arkane_freq_log(path=self.qchem_freq, label='first', directory=self.tmpdir)
        self.assertEqual(get_arkane_freq_log(path=copy, label='second', directory=self.tmpdir), copy)
        self.assertFalse(os.path.isfile(os.path.join(self.tmpdir, 'second_freq_hessian.out')))

    def test_a_qchem_log_without_a_hessian_in_the_frame_of_its_geometry_is_not_copied(self):
        """A log without the printed Hessian, and one with a geometry after the Hessian, are given to Arkane as they
        are, with a warning, since Arkane would pair the Hessian with another frame"""
        plain = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'QChem_freq', 'output.out')
        with self.assertLogs('arc', level='WARNING') as cm:
            self.assertEqual(get_arkane_freq_log(path=plain, label='plain', directory=self.tmpdir), plain)
        self.assertIn('VIBMAN_PRINT 4', cm.output[0])
        with open(self.qchem_freq) as f:
            lines = f.read().splitlines()
        last = max(i for i, line in enumerate(lines) if 'Standard Nuclear Orientation' in line)
        table = lines[last:last + 11]
        shifted = [line if i < 3 or i > 9 else line.replace(line.split()[2], f'{float(line.split()[2]) + 1.0:.10f}')
                   for i, line in enumerate(table)]
        later = os.path.join(self.tmpdir, 'later_geometry.out')
        with open(later, 'w') as f:
            f.write('\n'.join(lines + [''] + shifted) + '\n')
        with self.assertLogs('arc', level='WARNING'):
            self.assertEqual(get_arkane_freq_log(path=later, label='later', directory=self.tmpdir), later)
        self.assertFalse(os.path.isfile(os.path.join(self.tmpdir, 'later_freq_hessian.out')))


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

    def test_the_error_on_missing_corrections_names_what_can_be_done(self):
        """Both checks raise an error that names the input arguments that resolve it."""
        path = self._make_data_file()
        level = Level(method='fake-method', basis='fake-basis')
        with unittest.mock.patch('arc.statmech.arkane.get_qm_corrections_files', return_value=[path]):
            for check in (check_arkane_aec, check_arkane_bacs):
                with self.assertRaises(ValueError) as cm:
                    check(sp_level=level, raise_error=True)
                for argument in ('sp_level', 'arkane_level_of_theory', 'compute_thermo'):
                    self.assertIn(argument, str(cm.exception))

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


class TestRunArkaneOutputPySignal(unittest.TestCase):
    """``run_arkane``'s pass/fail signal is whether ``output.py`` was
    produced — NOT whether stderr is empty. The stderr classification
    is now advisory (logged) but doesn't gate the return value.

    Pre-fix bug: complete Arkane runs were discarded because cosmetic
    stderr noise (git rev-parse failure, OpenBabel warnings) tripped
    a false-failure gate. Both the thermo and kinetics callers now
    use the same authoritative output.py-existence signal.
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


class TestHarmonicFallbackTorsions(unittest.TestCase):
    """
    Contains unit tests for listing the torsions that are not treated as hindered rotors.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.tmpdir = tempfile.mkdtemp(prefix='test_Arkane_fallback_')
        cls.addClassCleanup(shutil.rmtree, cls.tmpdir, ignore_errors=True)
        cls.ethanol_xyz = ARCSpecies(label='EtOH_xyz', smiles='CCO').get_xyz()

    def _ethanol(self, label: str = 'EtOH') -> ARCSpecies:
        """
        Make an ethanol species with one failed rotor and one rotor stopped by a lower conformer.

        Args:
            label (str): The species label.

        Returns:
            ARCSpecies: The species.
        """
        spc = ARCSpecies(label=label, smiles='CCO')
        spc.determine_rotors()
        spc.rotors_dict[0]['success'] = False
        spc.rotors_dict[0]['invalidation_reason'] = 'Bond (1, 2) broke during the scan.'
        spc.rotors_dict[1]['success'] = None
        spc.rotors_dict[1]['invalidation_reason'] = 'Another conformer for EtOH exists which is 4.20 kJ/mol lower.'
        spc.rotors_dict[1]['trsh_methods'] = [{'change conformer': self.ethanol_xyz}]
        return spc

    def _ts(self) -> ARCSpecies:
        """
        Make a TS whose rotors all failed: one blocked by the reaction zone, one with a failed scan.

        Returns:
            ARCSpecies: The TS species.
        """
        ts = ARCSpecies(label='TS_all_failed', is_ts=True, xyz=self.ethanol_xyz)
        ts.determine_rotors()
        ts.rotors_dict[0]['success'] = False
        ts.rotors_dict[0]['invalidation_reason'] = 'Pivots participate in the TS reaction zone (code: pivTS). '
        ts.rotors_dict[1]['success'] = False
        ts.rotors_dict[1]['invalidation_reason'] = 'Could not read energies'
        return ts

    def _adapter(self, species: list[ARCSpecies], name: str) -> ArkaneAdapter:
        """
        Make an Arkane adapter whose output dict points every species at existing ESS logs.

        Args:
            species (list[ARCSpecies]): The species.
            name (str): A unique subdirectory name.

        Returns:
            ArkaneAdapter: The adapter.
        """
        opt_path = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out')
        output_dict = {spc.label: {'paths': {'freq': freq_path, 'sp': opt_path, 'opt': opt_path, 'composite': ''}}
                       for spc in species}
        return ArkaneAdapter(output_directory=os.path.join(self.tmpdir, name, 'output'),
                             calcs_directory=os.path.join(self.tmpdir, name, 'calcs'),
                             output_dict=output_dict, bac_type=None, species=species, sp_level=Level('gfn2'))

    def _write_status(self, species: list[ARCSpecies], name: str, warnings: str = '') -> dict:
        """
        Record the fallback warnings into a status dict, save it as status.yml, and read it back.

        Args:
            species (list[ARCSpecies]): The species.
            name (str): A unique file name.
            warnings (str): Pre-existing warnings for every species.

        Returns:
            dict: The status.yml content as read back from disk.
        """
        output = {spc.label: {'convergence': True, 'warnings': warnings} for spc in species}
        record_harmonic_fallback_warnings(output, {spc.label: spc for spc in species})
        path = os.path.join(self.tmpdir, f'{name}_status.yml')
        save_yaml_file(path=path, content=output)
        return read_yaml_file(path)

    def test_all_rotors_treated(self):
        """Test that a species whose rotors all succeeded has no fallback torsions."""
        spc = ARCSpecies(label='EtOH_ok', smiles='CCO')
        spc.determine_rotors()
        for rotor in spc.rotors_dict.values():
            rotor['success'] = True
        self.assertEqual(get_harmonic_fallback_torsions(spc), [])
        self.assertEqual(get_harmonic_fallback_torsions(ARCSpecies(label='H2O', smiles='O')), [])

    def test_failed_and_stopped_rotors_are_classified(self):
        """Test that a failed and a stopped rotor are listed with their pivots, cause and reason."""
        fallback = get_harmonic_fallback_torsions(self._ethanol())
        self.assertEqual(fallback, [
            {'pivots': [1, 2], 'scan': [4, 1, 2, 3], 'cause': ROTOR_FALLBACK_SCAN_FAILED,
             'reason': 'Bond (1, 2) broke during the scan.'},
            {'pivots': [2, 3], 'scan': [1, 2, 3, 9], 'cause': ROTOR_FALLBACK_SCAN_STOPPED,
             'reason': 'Another conformer for EtOH exists which is 4.20 kJ/mol lower.'},
        ])
        self.assertEqual(ROTOR_FALLBACK_SCAN_FAILED, 'scan failed')
        self.assertEqual(ROTOR_FALLBACK_SCAN_STOPPED, 'scan stopped (lower conformer found)')

    def test_pending_rotor_is_not_completed(self):
        """Test that a rotor still pending without a conformer change is listed as not completed."""
        spc = ARCSpecies(label='EtOH_pending', smiles='CCO')
        spc.determine_rotors()
        spc.rotors_dict[0]['success'] = True
        self.assertEqual(get_harmonic_fallback_torsions(spc),
                         [{'pivots': [2, 3], 'scan': [1, 2, 3, 9], 'cause': ROTOR_FALLBACK_SCAN_INCOMPLETE, 'reason': ''}])

    def test_ts_reaction_zone_and_failed_scan(self):
        """Test that a TS whose rotors all failed lists each one, telling the reaction zone apart from a failed scan."""
        causes = [(entry['pivots'], entry['cause']) for entry in get_harmonic_fallback_torsions(self._ts())]
        self.assertEqual(causes, [([1, 2], ROTOR_FALLBACK_TS_REACTION_ZONE), ([2, 3], ROTOR_FALLBACK_SCAN_FAILED)])

    def test_reactive_ring(self):
        """Test that a TS rotor marked as lying in the reactive ring is a ring torsion, not a failed scan."""
        ts = self._ts()
        ts.rotors_dict[1]['invalidation_reason'] = \
            'Could not read energies; Torsion lies in the TS reactive ring (code: reactive ring). '
        fallback = get_harmonic_fallback_torsions(ts)
        self.assertEqual([(e['pivots'], e['cause']) for e in fallback],
                         [([1, 2], ROTOR_FALLBACK_TS_REACTION_ZONE), ([2, 3], ROTOR_FALLBACK_REACTIVE_RING)])
        self.assertEqual(count_harmonic_fallback_torsions(fallback), (1, 1))

    def test_ts_graph_contradiction(self):
        """Test that a TS rotor whose TS graph contradicts the geometry is a fallback that could have been a rotor."""
        ts = self._ts()
        ts.rotors_dict[1]['invalidation_reason'] = 'TS graph contradicts the geometry (code: ts graph). '
        fallback = get_harmonic_fallback_torsions(ts)
        self.assertEqual([(e['pivots'], e['cause']) for e in fallback],
                         [([1, 2], ROTOR_FALLBACK_TS_REACTION_ZONE), ([2, 3], ROTOR_FALLBACK_TS_GRAPH)])
        self.assertEqual(count_harmonic_fallback_torsions(fallback), (2, 0))

    def test_ring_torsion_of_a_stored_rotor_is_listed_once(self):
        """Test that a ring bond of the TS graph that a restored rotor already covers keeps the rotor's treatment:
        a reactive-ring rejection is listed once, under reactive ring, and a treated multidimensional rotor not at all."""
        ts = ARCSpecies(label='TS_ring', is_ts=True, xyz=ARCSpecies(label='cC6H12', smiles='C1CCCCC1').get_xyz())
        ts.rotors_dict = {0: {'pivots': [2, 1], 'scan': [3, 2, 1, 6], 'success': False, 'dimensions': 1,
                              'invalidation_reason': 'Torsion lies in the TS reactive ring (code: reactive ring). '},
                          1: {'pivots': [[2, 3], [4, 3]], 'scan': [[1, 2, 3, 4], [5, 4, 3, 2]], 'success': True,
                              'dimensions': 2, 'invalidation_reason': ''}}
        fallback = get_harmonic_fallback_torsions(ts)
        self.assertEqual([(e['pivots'], e['cause']) for e in fallback],
                         [([2, 1], ROTOR_FALLBACK_REACTIVE_RING), ([1, 6], ROTOR_FALLBACK_RING),
                          ([4, 5], ROTOR_FALLBACK_RING), ([5, 6], ROTOR_FALLBACK_RING)])
        self.assertEqual(count_harmonic_fallback_torsions(fallback), (0, 4))

    def test_user_choice(self):
        """Test that torsions are listed as a user choice when rotor scans were turned off."""
        for rotors_dict in [None, dict()]:
            spc = ARCSpecies(label='EtOH_off', smiles='CCO')
            spc.rotors_dict = rotors_dict
            self.assertEqual([(e['pivots'], e['cause']) for e in get_harmonic_fallback_torsions(spc)],
                             [([1, 2], ROTOR_FALLBACK_USER_CHOICE), ([2, 3], ROTOR_FALLBACK_USER_CHOICE)])
        spc = self._ethanol()
        self.assertEqual({e['cause'] for e in get_harmonic_fallback_torsions(spc, skip_rotors=True)},
                         {ROTOR_FALLBACK_USER_CHOICE})

    def test_bde_fragment(self):
        """Test that the torsions of a bond-dissociation fragment, which ARC does not scan, are not a user choice."""
        spc = ARCSpecies(label='EtO', smiles='CC[O]', compute_thermo=False, e0_only=True)
        spc.rotors_dict = None
        self.assertEqual([(e['pivots'], e['cause']) for e in get_harmonic_fallback_torsions(spc)],
                         [([1, 2], ROTOR_FALLBACK_BDE_FRAGMENT)])
        self.assertEqual(ROTOR_FALLBACK_BDE_FRAGMENT, 'not scanned (BDE fragment)')
        spc = ARCSpecies(label='EtO', smiles='CC[O]', e0_only=True)
        spc.rotors_dict = None
        self.assertEqual({e['cause'] for e in get_harmonic_fallback_torsions(spc)}, {ROTOR_FALLBACK_USER_CHOICE})

    def test_ring_torsions(self):
        """Test that every rotatable ring bond of cyclohexane is listed as a ring torsion."""
        fallback = get_harmonic_fallback_torsions(ARCSpecies(label='cC6H12', smiles='C1CCCCC1'))
        self.assertEqual(len(fallback), 6)
        self.assertEqual({entry['cause'] for entry in fallback}, {ROTOR_FALLBACK_RING})
        self.assertEqual(ROTOR_FALLBACK_REACTIVE_RING, 'reactive ring')
        self.assertEqual(count_harmonic_fallback_torsions(fallback), (0, 6))

    def test_aromatic_ring_bonds_are_not_ring_torsions(self):
        """Test that the ring torsions of a species do not depend on the Kekulé structure of its aromatic rings."""
        for smiles, expected in [('c1ccccc1', 0), ('Cc1ccccc1', 0), ('Oc1ccccc1', 0), ('c1ccncc1', 0),
                                 ('c1ccoc1', 0), ('c1ccc2ccccc2c1', 0), ('C1=CCCCC1', 5), ('C1=CC=CC=CC=C1', 4),
                                 ('c1ccc(cc1)C1CC1', 3)]:
            spc = ARCSpecies(label='aromatic', smiles=smiles)
            for structure in spc.mol_list:
                spc.mol = structure
                ring = [e for e in get_harmonic_fallback_torsions(spc) if e['cause'] == ROTOR_FALLBACK_RING]
                self.assertEqual(len(ring), expected, msg=f'{smiles}: {structure.to_smiles()}')

    def test_delocalized_radical_ring_bonds_are_not_ring_torsions(self):
        """Test that the ring torsions of a delocalized radical do not depend on the resonance structure it is
        entered as, from SMILES or from a geometry."""
        for label, smiles_list, expected in [('benzyl', ['[CH2]c1ccccc1', 'C=C1C=CC=C[CH]1'], 0),
                                             ('phenoxy', ['[O]c1ccccc1', 'O=C1C=CC=C[CH]1'], 0),
                                             ('indenyl', ['[CH]1C=Cc2ccccc21', 'C1=CC2=CC=CC=C2[CH]1'], 0),
                                             ('C5H5', ['[CH]1C=CC=C1'], 0),
                                             ('cyclohexenyl', ['[CH]1C=CCCC1', 'C1=C[CH]CCC1'], 4)]:
            for smiles in smiles_list:
                spc = ARCSpecies(label=label, smiles=smiles)
                from_xyz = ARCSpecies(label=label, smiles=smiles, xyz=spc.get_xyz())
                for source, entry in [('smiles', spc), ('xyz', from_xyz)]:
                    with self.subTest(smiles=smiles, source=source):
                        ring = [e for e in get_harmonic_fallback_torsions(entry) if e['cause'] == ROTOR_FALLBACK_RING]
                        self.assertEqual(len(ring), expected, msg=entry.mol.to_smiles())

    def test_heterocycle_ring_torsions_ignore_lone_pair_resonance(self):
        """Lone-pair donation does not remove a saturated heterocycle's ring torsions."""
        for label, smiles, expected in [('pyrrolidinone', 'O=C1CCCN1', 5),
                                        ('caprolactam', 'O=C1CCCCCN1', 7),
                                        ('valerolactam', 'O=C1CCCCN1', 6),
                                        ('thiobutyrolactone', 'O=C1CCCS1', 5),
                                        ('butyrolactone', 'O=C1CCCO1', 5),
                                        ('thio_radical', '[CH]1CCCS1', 5),
                                        ('oxy_radical', '[CH]1CCCO1', 5),
                                        ('amino_radical', '[CH]1CCCN1', 5)]:
            with self.subTest(label=label):
                spc = ARCSpecies(label=label, smiles=smiles)
                fallback = get_harmonic_fallback_torsions(spc)
                self.assertEqual(count_harmonic_fallback_torsions(fallback), (0, expected))

    def test_lactam_ring_torsions_are_independent_of_stored_form(self):
        """Neutral and charge-separated lactam forms retain the same five ring torsions."""
        for smiles in ['O=C1CCCN1', '[O-]C1=[NH+]CCC1']:
            spc = ARCSpecies(label='lactam', smiles=smiles)
            for structure in [spc.mol] + spc.mol_list:
                with self.subTest(smiles=smiles, stored=structure.to_smiles()):
                    spc.mol = structure
                    fallback = get_harmonic_fallback_torsions(spc)
                    self.assertEqual(count_harmonic_fallback_torsions(fallback), (0, 5))
                    self.assertEqual([entry['pivots'] for entry in fallback],
                                     [[2, 3], [2, 6], [3, 4], [4, 5], [5, 6]])

    def test_lactam_file_comments_are_independent_of_stored_form(self):
        """Arkane lists five harmonic ring modes for either lactam input form."""
        for label, smiles in [('lactam_neutral', 'O=C1CCCN1'), ('lactam_zwitterion', '[O-]C1=[NH+]CCC1')]:
            with self.subTest(smiles=smiles):
                spc = ARCSpecies(label=label, smiles=smiles)
                adapter = self._adapter([spc], label)
                species_dir = os.path.join(self.tmpdir, label, 'species')
                os.makedirs(species_dir, exist_ok=True)
                adapter.generate_species_file(spc, species_dir, skip_rotors=False)
                with open(os.path.join(species_dir, f'{label}.py')) as f:
                    lines = [line for line in f if line.startswith('# Harmonic fallback:')]
                self.assertEqual(len(lines), 5)
                self.assertTrue(all(line.rstrip().endswith(': ring') for line in lines))

    def test_thio_radical_ring_torsions_are_independent_of_stored_form(self):
        """An expanded-octet sulfur form retains the five torsions of the carbon radical form."""
        for smiles in ['[CH]1CCCS1', 'C1CCC=[S]1']:
            spc = ARCSpecies(label='thio_radical', smiles=smiles)
            for structure in [spc.mol] + spc.mol_list:
                with self.subTest(smiles=smiles, stored=structure.to_smiles()):
                    spc.mol = structure
                    fallback = get_harmonic_fallback_torsions(spc)
                    self.assertEqual(count_harmonic_fallback_torsions(fallback), (0, 5))
                    self.assertEqual([entry['pivots'] for entry in fallback],
                                     [[1, 2], [1, 5], [2, 3], [3, 4], [4, 5]])

    def test_lactam_status_warnings_are_independent_of_stored_form(self):
        """Saved status warnings list five ring torsions for either lactam input form."""
        for label, smiles in [('lactam_neutral', 'O=C1CCCN1'), ('lactam_zwitterion', '[O-]C1=[NH+]CCC1')]:
            with self.subTest(smiles=smiles):
                spc = ARCSpecies(label=label, smiles=smiles)
                status = self._write_status([spc], label)
                self.assertEqual(status[label]['warnings'].count(': ring'), 5)

    def test_ring_torsions_without_resonance_structures_use_the_stored_structure(self):
        """Test that the ring torsions are counted on the structure ``species.mol`` holds when resonance generation
        fails or gives no structure."""
        for result in [None, list()]:
            with self.subTest(result=result), \
                    unittest.mock.patch('arc.statmech.arkane.generate_resonance_structures_safely',
                                        return_value=result):
                for smiles, expected in [('C=C1C=CC=C[CH]1', 4), ('c1ccccc1', 0), ('C1CCCCC1', 6), ('C1=CCCCC1', 5)]:
                    spc = ARCSpecies(label='no_resonance', smiles=smiles)
                    ring = [e for e in get_harmonic_fallback_torsions(spc) if e['cause'] == ROTOR_FALLBACK_RING]
                    self.assertEqual(len(ring), expected, msg=smiles)

    def test_ring_scan_has_four_distinct_atoms(self):
        """Test that every ring torsion's dihedral names four different atoms, also in a three-membered ring."""
        for smiles in ['C1CC1', 'C1CCCCC1', 'C1CC2CCC1C2']:
            for entry in get_harmonic_fallback_torsions(ARCSpecies(label='ring_scan', smiles=smiles)):
                self.assertEqual(len(set(entry['scan'])), 4, msg=f'{smiles}: {entry}')
                self.assertEqual(entry['scan'][1:3], entry['pivots'])

    def test_ring_scan_retries_the_first_end_atom(self):
        """Test that a ring dihedral moves its first end atom on rather than repeat an atom, and is None if it must."""
        oxirane = {tuple(e['pivots']): e['scan']
                   for e in get_harmonic_fallback_torsions(ARCSpecies(label='oxirane', smiles='C1CO1'))}
        self.assertEqual(sorted(oxirane), [(1, 2), (1, 3), (2, 3)])
        for pivots, scan in oxirane.items():
            self.assertEqual(len(set(scan)), 4, msg=f'{pivots}: {scan}')
            self.assertEqual(tuple(scan[1:3]), pivots)
        dioxirane = {tuple(e['pivots']): e['scan']
                     for e in get_harmonic_fallback_torsions(ARCSpecies(label='dioxirane', smiles='C1OO1'))}
        self.assertEqual(sorted(dioxirane), [(1, 2), (1, 3), (2, 3)])
        self.assertIsNone(dioxirane[(2, 3)])
        for pivots in [(1, 2), (1, 3)]:
            self.assertEqual(len(set(dioxirane[pivots])), 4, msg=f'{pivots}: {dioxirane[pivots]}')
            self.assertEqual(tuple(dioxirane[pivots][1:3]), pivots)

    def test_user_choice_covers_every_resonance_structure(self):
        """Test that the torsions of a species with rotor scans off are those determine_rotors() would find."""
        spc = ARCSpecies(label='methylallyl', smiles='CC=C[CH2]')
        self.assertEqual(len(spc.mol_list), 2)
        spc.rotors_dict = None
        twin = ARCSpecies(label='methylallyl', smiles='CC=C[CH2]')
        twin.determine_rotors()
        expected = [rotor['pivots'] for rotor in twin.rotors_dict.values()]
        self.assertEqual(expected, [[1, 2], [3, 4], [2, 3]])
        self.assertEqual([e['pivots'] for e in get_harmonic_fallback_torsions(spc)
                          if e['cause'] == ROTOR_FALLBACK_USER_CHOICE], expected)

    def test_ring_set_matches_find_internal_rotors_complement(self):
        """Test that the ring torsions are exactly the rotatable bonds that find_internal_rotors leaves out."""
        for smiles in ['C1CCCCC1', 'CCO', 'CC1CCCCC1', 'C1CC2CCC1C2', 'C1=CCCCC1']:
            spc = ARCSpecies(label='ring_drift', smiles=smiles)
            mol = spc.mol
            rotatable = set()
            for bond in mol.get_all_edges():
                atom1, atom2 = bond.atom1, bond.atom2
                if atom1.is_non_hydrogen() and atom2.is_non_hydrogen() and bond.is_rotatable() \
                        and len(atom1.edges) > 1 and len(atom2.edges) > 1:
                    rotatable.add(tuple(sorted([mol.atoms.index(atom1) + 1, mol.atoms.index(atom2) + 1])))
            rotors = {tuple(sorted(rotor['pivots'])) for rotor in find_internal_rotors(mol)}
            spc.determine_rotors()
            for rotor in spc.rotors_dict.values():
                rotor['success'] = True
            ring = {tuple(sorted(e['pivots'])) for e in get_harmonic_fallback_torsions(spc)
                    if e['cause'] == ROTOR_FALLBACK_RING}
            self.assertEqual(ring, rotatable - rotors, msg=smiles)

    def test_yml_and_irc_species_are_not_listed(self):
        """Test that species ARC never scans, from an Arkane YAML file or an IRC endpoint, are not listed."""
        spc = ARCSpecies(label='EtOH_yml', smiles='CCO')
        spc.yml_path = os.path.join(self.tmpdir, 'EtOH_yml.yml')
        self.assertEqual(get_harmonic_fallback_torsions(spc), [])
        irc_spc = ARCSpecies(label='IRC_TS0_1', xyz=self.ethanol_xyz, irc_label='TS0', compute_thermo=False)
        self.assertEqual(get_harmonic_fallback_torsions(irc_spc), [])
        ts = self._ts()
        ts.irc_label = 'IRC_TS_all_failed_1 IRC_TS_all_failed_2'
        self.assertEqual(len(get_harmonic_fallback_torsions(ts)), 2)

    def test_legacy_rotor_dict(self):
        """Test that a rotor dict from an old restart file, missing the newer keys, is classified without error."""
        spc = ARCSpecies(label='EtOH_old', smiles='CCO')
        spc.rotors_dict = {0: {'pivots': [1, 2], 'scan': [4, 1, 2, 3], 'success': None},
                           1: {'pivots': [2, 3], 'scan': [1, 2, 3, 9], 'success': False,
                               'trsh_methods': ['not a dict']}}
        self.assertEqual([(e['cause'], e['reason']) for e in get_harmonic_fallback_torsions(spc)],
                         [(ROTOR_FALLBACK_SCAN_INCOMPLETE, ''), (ROTOR_FALLBACK_SCAN_FAILED, '')])

    def test_species_file_comments(self):
        """Test that the Arkane species file names each fallback torsion and keeps it out of the rotors list."""
        spc = self._ethanol(label='EtOH_file')
        adapter = self._adapter([spc], 'file')
        species_dir = os.path.join(self.tmpdir, 'file', 'species')
        os.makedirs(species_dir, exist_ok=True)
        with self.assertLogs('arc', level='INFO') as logs:
            adapter.generate_species_file(spc, species_dir, skip_rotors=False)
        with open(os.path.join(species_dir, 'EtOH_file.py')) as f:
            content = f.read()
        self.assertIn('# Harmonic fallback: pivots [1, 2], scan [4, 1, 2, 3]: scan failed '
                      '(Bond (1, 2) broke during the scan.)', content)
        self.assertIn('# Harmonic fallback: pivots [2, 3], scan [1, 2, 3, 9]: scan stopped (lower conformer found) '
                      '(Another conformer for EtOH exists which is 4.20 kJ/mol lower.)', content)
        self.assertNotIn('HinderedRotor', content)
        self.assertTrue(any('EtOH_file' in line and 'pivots [1, 2]' in line and 'pivots [2, 3]' in line
                            for line in logs.output))
        with self.assertLogs('arc', level='INFO') as logs:
            adapter.generate_species_file(spc, species_dir, skip_rotors=True)
        self.assertFalse(any(HARMONIC_FALLBACK_MESSAGE_PREFIX in line for line in logs.output))
        with open(os.path.join(species_dir, 'EtOH_file.py')) as f:
            self.assertEqual(f.read().count(': user choice'), 2)

    def test_ts_file_comments(self):
        """Test that the Arkane TS file names each of its failed torsions."""
        ts = self._ts()
        adapter = self._adapter([ts], 'ts_file')
        ts_dir = os.path.join(self.tmpdir, 'ts_file', 'TSs')
        os.makedirs(ts_dir, exist_ok=True)
        adapter.generate_species_file(ts, ts_dir, skip_rotors=False)
        with open(os.path.join(ts_dir, 'TS_all_failed.py')) as f:
            content = f.read()
        self.assertIn('# Harmonic fallback: pivots [1, 2], scan [4, 1, 2, 3]: TS reaction zone', content)
        self.assertIn('# Harmonic fallback: pivots [2, 3], scan [1, 2, 3, 9]: scan failed (Could not read energies)',
                      content)
        self.assertNotIn('HinderedRotor', content)

    def test_species_file_without_fallback_has_no_comment(self):
        """Test that a species with every rotor treated gets no fallback comment, and one with a failed scan does."""
        spc = ARCSpecies(label='EtOH_clean', smiles='CCO')
        spc.determine_rotors()
        for rotor in spc.rotors_dict.values():
            rotor['success'] = True
            rotor['scan_path'] = 'scan.out'
            rotor['symmetry'] = 1
        adapter = self._adapter([spc], 'clean')
        species_dir = os.path.join(self.tmpdir, 'clean', 'species')
        os.makedirs(species_dir, exist_ok=True)
        adapter.generate_species_file(spc, species_dir, skip_rotors=False)
        with open(os.path.join(species_dir, 'EtOH_clean.py')) as f:
            content = f.read()
        self.assertNotIn('Harmonic fallback', content)
        self.assertEqual(content.count('HinderedRotor('), 2)
        spc.rotors_dict[0]['success'] = False
        adapter.generate_species_file(spc, species_dir, skip_rotors=False)
        with open(os.path.join(species_dir, 'EtOH_clean.py')) as f:
            content = f.read()
        self.assertIn('# Harmonic fallback:', content)
        self.assertEqual(content.count('HinderedRotor('), 1)

    def test_status_yml_warnings(self):
        """Test that status.yml names each fallback torsion of a species and of a TS, with its cause."""
        status = self._write_status([self._ethanol(label='EtOH_status'), self._ts()], 'mixed')
        warnings = status['EtOH_status']['warnings']
        self.assertIn('pivots [1, 2]: scan failed (Bond (1, 2) broke during the scan.)', warnings)
        self.assertIn('pivots [2, 3]: scan stopped (lower conformer found)', warnings)
        ts_warnings = status['TS_all_failed']['warnings']
        self.assertIn('pivots [1, 2]: TS reaction zone', ts_warnings)
        self.assertIn('pivots [2, 3]: scan failed (Could not read energies)', ts_warnings)

    def test_status_yml_warnings_are_idempotent(self):
        """Test that recording twice replaces the fallback warning and keeps unrelated warnings."""
        spc = self._ethanol(label='EtOH_twice')
        output = {'EtOH_twice': {'convergence': True, 'warnings': 'Warning: unrelated; '}}
        record_harmonic_fallback_warnings(output, {'EtOH_twice': spc})
        first = output['EtOH_twice']['warnings']
        record_harmonic_fallback_warnings(output, {'EtOH_twice': spc})
        self.assertEqual(output['EtOH_twice']['warnings'], first)
        self.assertTrue(first.startswith('Warning: unrelated; '))
        for rotor in spc.rotors_dict.values():
            rotor['success'] = True
        record_harmonic_fallback_warnings(output, {'EtOH_twice': spc})
        self.assertEqual(output['EtOH_twice']['warnings'], 'Warning: unrelated; ')

    def test_status_yml_skips_unconverged_and_unknown_labels(self):
        """Test that unconverged species and labels without a species object get no fallback warning."""
        output = {'EtOH_unconv': {'convergence': False, 'warnings': ''}, 'ghost': {'convergence': True, 'warnings': ''}}
        record_harmonic_fallback_warnings(output, {'EtOH_unconv': self._ethanol(label='EtOH_unconv')})
        self.assertEqual(output['EtOH_unconv']['warnings'], '')
        self.assertEqual(output['ghost']['warnings'], '')

class TestArkaneOpticalIsomers(unittest.TestCase):
    """
    Contains unit tests for writing the number of optical isomers, and its cause, into Arkane species and TS files.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.tmpdir = tempfile.mkdtemp(prefix='test_Arkane_optical_isomers_')
        cls.addClassCleanup(shutil.rmtree, cls.tmpdir, ignore_errors=True)
        cls.freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'nC3H7.out')
        cls.sp_path = os.path.join(ARC_TESTING_PATH, 'opt', 'nC3H7.out')
        cls.paths = {'paths': {'freq': cls.freq_path, 'sp': cls.sp_path, 'opt': cls.sp_path, 'composite': ''}}
        h2o2_dir = os.path.join(ARC_TESTING_PATH, 'restart', '1_restart_thermo', 'calcs')
        cls.h2o2_freq = os.path.join(h2o2_dir, 'freq_a19031.out')
        cls.h2o2_paths = {'paths': {'freq': cls.h2o2_freq, 'sp': os.path.join(h2o2_dir, 'sp_a19032.out'),
                                    'opt': cls.h2o2_freq, 'composite': ''}}
        cls.h2o2_scan = os.path.join(h2o2_dir, 'scan_a19034.out')

    def make_nc3h7(self, rotor_success: bool | None = None, **kwargs) -> ARCSpecies:
        """
        Make an n-propyl species with the C1 geometry of its frequency log, whose CH2 radical top is twisted 25 deg
        out of the mirror plane (Arkane's point group guess is 2), optionally with that C1-C2 rotor.

        Args:
            rotor_success (bool | None, optional): The ``success`` of the C1-C2 rotor, no rotor if ``None``.
            **kwargs: Further ``ARCSpecies`` arguments.

        Returns:
            ARCSpecies: The species.
        """
        spc = ARCSpecies(label='nC3H7', smiles='[CH2]CC', xyz=parse_geometry(self.freq_path), **kwargs)
        if rotor_success is not None:
            spc.rotors_dict = {0: {'pivots': [1, 2], 'torsion': [3, 0, 1, 2], 'scan': [4, 1, 2, 3], 'top': [1, 4, 5],
                                   'success': rotor_success, 'symmetry': 2, 'scan_path': self.freq_path,
                                   'invalidation_reason': '' if rotor_success else 'scan has a barrier larger than 40',
                                   'dimensions': 1}}
        return spc

    def make_h2o2(self, rotor: bool) -> ARCSpecies:
        """
        Make H2O2 (C2: Arkane's point group guess is 2), optionally with its converged O-O rotor scan.

        Args:
            rotor (bool): Whether to add the O-O rotor.

        Returns:
            ARCSpecies: The species.
        """
        spc = ARCSpecies(label='H2O2', smiles='OO', xyz=parse_geometry(self.h2o2_freq))
        if rotor:
            spc.rotors_dict = {0: {'pivots': [1, 2], 'torsion': [2, 0, 1, 3], 'scan': [3, 1, 2, 4], 'top': [1, 3],
                                   'success': True, 'symmetry': 1, 'scan_path': self.h2o2_scan,
                                   'invalidation_reason': '', 'dimensions': 1}}
        return spc

    def generate(self, species: ARCSpecies, reactions: list | None = None, ts: bool = False,
                 skip_rotors: bool = True) -> str:
        """
        Generate the Arkane species (or TS) file for a species.

        Args:
            species (ARCSpecies): The species or TS.
            reactions (list, optional): The reactions of the adapter.
            ts (bool, optional): Whether ``species`` is a TS.
            skip_rotors (bool, optional): Whether to skip the rotors.

        Returns:
            str: The content of the file.
        """
        statmech_dir = tempfile.mkdtemp(dir=self.tmpdir)
        adapter = ArkaneAdapter(output_directory=statmech_dir, calcs_directory=statmech_dir,
                                output_dict={species.label: self.paths}, bac_type=None, sp_level=Level('gfn2'),
                                species=[species], reactions=reactions)
        if ts:
            adapter.generate_ts_files(statmech_dir=statmech_dir, skip_rotors=skip_rotors)
            path = os.path.join(statmech_dir, 'TSs', f'{species.label}.py')
        else:
            adapter.generate_species_files(statmech_dir=statmech_dir, skip_rotors=skip_rotors)
            path = os.path.join(statmech_dir, 'species', f'{species.label}.py')
        with open(path, 'r') as f:
            return f.read()

    @staticmethod
    def arkane_local_context(content: str) -> dict:
        """
        Execute a species file the way Arkane's StatMechJob.load() does.

        Args:
            content (str): The content of the species file.

        Returns:
            dict: The resulting local context.
        """
        local_context = {'__builtins__': None, 'True': True, 'False': False, 'Log': lambda path: path,
                         'HinderedRotor': lambda **kwargs: kwargs}
        exec(content, {'__builtins__': None}, local_context)
        return local_context

    def test_species_file_rotor_decides(self):
        """
        Test that a chiral C1 geometry gets opticalIsomers = 1 when its treated rotor reaches the mirror image, and 2
        when the rotor is skipped or its scan failed, with the cause on a comment line above the key.
        """
        with_rotor = self.generate(self.make_nc3h7(rotor_success=True), skip_rotors=False)
        self.assertEqual(self.arkane_local_context(with_rotor)['opticalIsomers'], 1)
        self.assertRegex(with_rotor, r'# opticalIsomers: mirror well reached by the C1-C2 rotor \(D = \d+\.\d deg\)\n'
                                     r'opticalIsomers = 1\n')
        for spc, skip in [(self.make_nc3h7(rotor_success=True), True), (self.make_nc3h7(rotor_success=False), False)]:
            content = self.generate(spc, skip_rotors=skip)
            self.assertEqual(self.arkane_local_context(content)['opticalIsomers'], 2)
            self.assertIn('C1-C2 torsion harmonic', content)

    def test_species_file_keeps_a_user_value(self):
        """Test that a user-given optical_isomers value is written even if it disagrees with ARC, with a warning"""
        with self.assertLogs('arc', level='WARNING') as cm:
            content = self.generate(self.make_nc3h7(rotor_success=True, optical_isomers=2), skip_rotors=False)
        self.assertEqual(self.arkane_local_context(content)['opticalIsomers'], 2)
        self.assertIn('# opticalIsomers: given by the user', content)
        self.assertTrue(any('nC3H7' in line and 'optical' in line for line in cm.output))

    def test_parsed_value_is_not_taken_for_a_user_value(self):
        """
        Test that the Arkane value parsed back into species.optical_isomers after one statmech run (e.g., kinetics)
        is not taken for a user value by the next one (e.g., thermo), which re-decides it. The value set here is
        what _parse_conformer_statmech() stores.
        """
        spc = self.make_nc3h7(rotor_success=True)
        self.generate(spc, skip_rotors=False)
        spc.optical_isomers = 1
        content = self.generate(spc, skip_rotors=True)
        self.assertEqual(self.arkane_local_context(content)['opticalIsomers'], 2)

    def test_a_new_decision_replaces_the_stored_value(self):
        """Test that each decision is stored with its cause, so a rerun that skips the rotors stores 2, not a stale 1"""
        spc = self.make_nc3h7(rotor_success=True)
        self.generate(spc, skip_rotors=False)
        self.assertEqual(spc.optical_isomers, 1)
        self.generate(spc, skip_rotors=True)
        self.assertEqual(spc.optical_isomers, 2)
        self.assertIn('C1-C2 torsion harmonic: user choice', spc.optical_isomers_cause)

    def test_a_copy_does_not_freeze_a_decided_value(self):
        """
        Test that a copied or restored species re-decides ARC's own value (as_dict() keeps only a user value), so a
        count decided without the rotor (2) does not override the next decision with it (1).
        """
        spc = self.make_nc3h7(rotor_success=True)
        self.generate(spc, skip_rotors=True)
        self.assertEqual(spc.optical_isomers, 2)
        self.assertNotIn('optical_isomers', spc.as_dict())
        content = self.generate(spc.copy(), skip_rotors=False)
        self.assertEqual(self.arkane_local_context(content)['opticalIsomers'], 1)
        user = self.make_nc3h7(rotor_success=True, optical_isomers=2)
        self.generate(user, skip_rotors=False)
        self.assertEqual(user.copy().optical_isomers, 2)

    def test_species_file_fallback_is_loud(self):
        """Test that when ARC cannot decide, it omits the key, warns, and says so in the file"""
        spc = self.make_nc3h7()
        spc.mol = None
        with self.assertLogs('arc', level='WARNING') as cm:
            content = self.generate(spc)
        self.assertNotIn('opticalIsomers', self.arkane_local_context(content))
        self.assertIn('# opticalIsomers not set by ARC (not determined: no 2D graph); Arkane estimates it from the '
                      'point group', content)
        self.assertTrue(any('nC3H7' in line and 'point group' in line for line in cm.output))

    def test_warn_of_yml_optical_isomers(self):
        """Test that a reaction mixing YAML-loaded species with species ARC decides n for is warned about, only then"""
        def species(label: str, yml_path: str | None) -> SimpleNamespace:
            """
            Make a stand-in species.

            Args:
                label (str): The label.
                yml_path (str | None): The Arkane YAML path.

            Returns:
                SimpleNamespace: The species.
            """
            return SimpleNamespace(label=label, yml_path=yml_path, optical_isomers=2)

        mixed = SimpleNamespace(label='R1', r_species=[species('A', 'A.yml')], p_species=[species('B', None)],
                                ts_species=species('TS', None))
        with self.assertLogs('arc', level='WARNING') as cm:
            warn_of_yml_optical_isomers(mixed)
        self.assertTrue(any('R1' in line and 'A: 2' in line for line in cm.output))
        for yml_path in (None, 'X.yml'):
            uniform = SimpleNamespace(label='R2', r_species=[species('A', yml_path)],
                                      p_species=[species('B', yml_path)], ts_species=species('TS', yml_path))
            with self.assertNoLogs('arc', level='WARNING'):
                warn_of_yml_optical_isomers(uniform)

    def test_ts_file_has_optical_isomers(self):
        """Test that the TS file of the nC3H7OO <=> QOOH 1,5 H-shift gets opticalIsomers = 2 (reactive ring twist)"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='nC3H7OO', smiles='CCCO[O]', xyz=NC3H7OO_XYZ)],
                          p_species=[ARCSpecies(label='QOOH_1_5', smiles='[CH2]CCOO', xyz=QOOH_XYZ)])
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True, xyz=TS0_XYZ)
        content = self.generate(rxn.ts_species, reactions=[rxn], ts=True)
        self.assertEqual(self.arkane_local_context(content)['opticalIsomers'], 2)
        self.assertIn('# opticalIsomers: ring twist about', content)

    def test_cause_reaches_all_three_sinks(self):
        """
        Drift test: the log and the Arkane file comment carry the identical cause string that species.optical_isomers_cause
        holds; arc/output_test.py::TestStatmechToDict ties that attribute to output.yml.
        """
        spc = self.make_nc3h7(rotor_success=True)
        with self.assertLogs('arc', level='INFO') as cm:
            content = self.generate(spc, skip_rotors=False)
        cause = spc.optical_isomers_cause
        self.assertTrue(cause.startswith('mirror well reached by'))
        self.assertIn(f'# opticalIsomers: {cause}\n', content)
        self.assertTrue(any(f'Optical isomers of nC3H7: 1 ({cause})' in line for line in cm.output))

    def test_arkane_reads_the_optical_isomers(self):
        """
        Test that Arkane itself uses the written value: H2O2 (C2, chiral) gets optical_isomers = 1 in Arkane's
        output.py when its converged O-O rotor is treated, and 2 when the rotors are skipped.
        """
        for rotor, skip_rotors, expected in [(True, False, 1), (False, True, 2)]:
            spc = self.make_h2o2(rotor=rotor)
            spc.e_elect = 150.1
            calcs_dir = os.path.join(self.tmpdir, f'calcs_arkane_{expected}')
            adapter = ArkaneAdapter(output_directory=os.path.join(self.tmpdir, f'output_arkane_{expected}'),
                                    calcs_directory=calcs_dir, output_dict={'H2O2': self.h2o2_paths}, bac_type=None,
                                    species=[spc], sp_level=Level('gfn2'))
            adapter.compute_thermo(skip_rotors=skip_rotors)
            output_path = os.path.join(calcs_dir, 'statmech', 'thermo', 'output.py')
            self.assertTrue(os.path.isfile(output_path), f'Arkane did not generate {output_path}')
            with open(output_path, 'r') as f:
                output = f.read()
            self.assertIsNotNone(re.search(rf'optical_isomers = {expected},', output), output)
            self.assertEqual(spc.optical_isomers, expected)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
