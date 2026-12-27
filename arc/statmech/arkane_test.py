#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for ARC's statmech.arkane module
"""

import logging
import math
import os
import re
import shlex
import shutil
import tempfile
import unittest
import unittest.mock
from types import SimpleNamespace
from unittest.mock import patch

from arc.checks.common import TS_IRC_FAILED_MARKER
from arc.common import ARC_TESTING_PATH, read_yaml_file, save_yaml_file
from arc.exceptions import InputError
from arc.level import Level
from arc.output import write_output_yml
from arc.parser.parser import parse_geometry
from arc.reaction import ARCReaction
from arc.species import ARCSpecies
from arc.species.conformers import find_internal_rotors
from arc.species.conformers_test import NC3H7OO_XYZ, QOOH_XYZ, TS0_XYZ
from arc.species.species import USER_OPTICAL_ISOMERS_CAUSE
from arc.statmech.adapter import StatmechEnum
from arc.statmech.arkane import ArkaneAdapter
from arc.statmech.arkane import (
    AEC_SECTION_END,
    AEC_SECTION_START,
    STATMECH_FAILURE_CAUSE_MAX_LENGTH,
    STATMECH_FAILURE_KEY,
    arkane_output_has_result,
    format_statmech_failure_cause,
    normalize_statmech_failure,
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
    _extract_section,
    find_best_across_files,
    find_unphysical_frequencies,
    _find_best_level_key_for_sp_level,
    get_qm_corrections_files,
    _iter_level_keys_from_section,
    _level_to_str,
    _normalize_name,
    _parse_lot_params,
    _split_method_year,
    _warn_no_match,
    check_arkane_aec,
    check_arkane_bacs,
    count_harmonic_fallback_torsions,
    get_arkane_model_chemistry,
    get_harmonic_fallback_torsions,
    parse_e0,
    parse_reaction_kinetics,
    parse_thermo_data_block,
    read_arkane_output,
    record_harmonic_fallback_warnings,
    run_arkane,
    warn_of_yml_optical_isomers,
    _classify_arkane_stderr,
    _extract_conformer_block,
    _parse_conformer_statmech,
    _summarize_arkane_stderr,
)

GFN2_KEY = "LevelOfTheory(method='gfn2-xTB',software='xtb')"


def write_arkane_data(path: str,
                      aec_keys: list[str] | None = None,
                      pbac_keys: list[str] | None = None,
                      mbac_keys: list[str] | None = None,
                      ) -> None:
    """
    Write a small data file with the sections of Arkane's quantum corrections file. Each key has an empty entry.

    Args:
        path (str): The path of the file to write.
        aec_keys (list[str], optional): The keys of its atom energies section.
        pbac_keys (list[str], optional): The keys of its Petersson bond corrections section.
        mbac_keys (list[str], optional): The keys of its Melius bond corrections section.
    """
    lines = list()
    for section, keys in (('atom_energies', aec_keys), ('pbac', pbac_keys), ('mbac', mbac_keys), ('freq_dict', None)):
        lines.extend([f'{section} = {{'] + [f'    "{key}": {{}},' for key in keys or list()] + ['}'])
    with open(path, 'w') as f:
        f.write('\n'.join(lines))


def patch_arkane_data(directory: str, aec_keys: list[str]):
    """
    Patch ARC's lookup to read a small data file in place of the installed RMG database.

    Args:
        directory (str): The folder to write the data file in.
        aec_keys (list[str]): The keys of its atom energies section, the only section with entries.

    Returns:
        The patch, to be used as a context manager.
    """
    path = os.path.join(directory, 'data.py')
    write_arkane_data(path, aec_keys=aec_keys)
    return unittest.mock.patch('arc.statmech.arkane.get_qm_corrections_files', return_value=[path])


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
        """
        Test running statmech using molecular properties.

        The expected E0 is by hand from the two logs: the last SCF Done of opt/iC3H7.out, -116.986089069 hartree
        = -307146.9 kJ/mol, plus the zero-point correction of freq/iC3H7.out, 0.094453 hartree = 247.99 kJ/mol,
        over 1.014 = 244.6 kJ/mol. Together -306902.4 kJ/mol; Arkane writes E0 with six digits.
        The run has no atom corrections, since the data file that ARC reads here has no entry for the level.
        """
        with patch_arkane_data(self.tmpdir, []):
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
        self.assertAlmostEqual(self.ic3h7.e0, -306902.0)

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

    def test_get_arkane_model_chemistry_gfn2(self):
        """A ``gfn2`` level finds the GFN2-xTB atom energies in Arkane's data that has them."""
        with patch_arkane_data(self.tmpdir, [f'{GFN2_KEY} ']):
            self.assertEqual(get_arkane_model_chemistry(sp_level=Level('gfn2'), freq_scale_factor=1.0), GFN2_KEY)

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

    def test_level_unknown_to_arkane_disables_atom_corrections(self):
        """A level that Arkane has no atom energies for must be rendered with the atom corrections off and
        without an ``atomEnergies`` dictionary, and the user must be warned. The warning has the level and what ARC did
        not find for it."""
        adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir, output_dict={},
                                species=[ARCSpecies(label='H2O', smiles='O')], sp_level=Level('torchani'))
        with self.assertLogs('arc', level='WARNING') as cm:
            content = adapter.render_arkane_input_template(statmech_dir=self.tmpdir)
        self.assertNotIn('atomEnergies', content)
        self.assertIn('useAtomCorrections = False', content.splitlines())
        warnings = [record.getMessage() for record in cm.records
                    if record.levelno == logging.WARNING and 'will be DISABLED' in record.getMessage()]
        self.assertEqual(len(warnings), 1)
        self.assertIn("ARC found no complete entry for SP level torchani, software: torchani in Arkane's data: "
                      "atom energies, and a frequency scale factor when none is given.", warnings[0])
        self.assertNotRegex(warnings[0].lower(), 'thermo|kinetics')

    def test_gfn2_level_is_rendered_with_arkane_atom_corrections(self):
        """A ``gfn2`` level is rendered with the GFN2-xTB model chemistry of Arkane and with the atom corrections on,
        without an ``atomEnergies`` dictionary and without a warning."""
        adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir, output_dict={},
                                species=[ARCSpecies(label='H2O', smiles='O')], sp_level=Level('gfn2'))
        with patch_arkane_data(self.tmpdir, [f'{GFN2_KEY} ']), self.assertNoLogs('arc', level='WARNING'):
            content = adapter.render_arkane_input_template(statmech_dir=self.tmpdir)
        self.assertIn(f'modelChemistry = {GFN2_KEY}', content.splitlines())
        self.assertIn('useAtomCorrections = True', content.splitlines())
        self.assertNotIn('atomEnergies', content)

    def test_gfn2_level_without_an_entry_disables_atom_corrections(self):
        """A ``gfn2`` level is rendered with the atom corrections off when Arkane's data has no entry for it, and one
        warning names the level."""
        adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir, output_dict={},
                                species=[ARCSpecies(label='H2O', smiles='O')], sp_level=Level('gfn2'))
        with patch_arkane_data(self.tmpdir, []), self.assertLogs('arc', level='WARNING') as cm:
            content = adapter.render_arkane_input_template(statmech_dir=self.tmpdir)
        self.assertIn('useAtomCorrections = False', content.splitlines())
        warnings = [record.getMessage() for record in cm.records
                    if record.levelno == logging.WARNING and 'will be DISABLED' in record.getMessage()]
        self.assertEqual(len(warnings), 1)
        self.assertIn('SP level gfn2, software: xtb in', warnings[0])

    def test_level_unknown_to_arkane_disables_bond_corrections(self):
        """A level that Arkane has no atom energies for is rendered with the bond corrections off, also when a BAC
        type is given."""
        adapter = ArkaneAdapter(output_directory=self.tmpdir, calcs_directory=self.tmpdir, output_dict={},
                                bac_type='p', species=[ARCSpecies(label='H2O', smiles='O')],
                                sp_level=Level('torchani'))
        content = adapter.render_arkane_input_template(statmech_dir=self.tmpdir)
        self.assertIn('useBondCorrections = False', content.splitlines())
        self.assertNotIn('bondCorrectionType', content)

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
                    "geometry = Log('/path/freq.out')\nfrequencies = Log('/path/freq.out')\n\n\n")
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
        with patch_arkane_data(self.tmpdir, []):
            adapter.compute_thermo()
        output_path = os.path.join(calcs_directory, 'statmech', 'thermo', 'output.py')
        with open(output_path, 'r', encoding='utf-8') as f:
            block = _extract_conformer_block('iC3H7', f.read())
        self.assertIsNotNone(block)
        self.assertIn('symmetry = 2,', block)
        self.assertEqual(spc.external_symmetry, 2)
        self.assertEqual(spc.optical_isomers, 1)
        self.assertEqual(spc.statmech_derived, {'optical_isomers'})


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
        f = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.py')
        f.close()
        self._temp_files.append(f.name)
        write_arkane_data(f.name, aec_keys=aec_entries, pbac_keys=pbac_entries, mbac_keys=mbac_entries)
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

    def test_key_with_white_space_inside_its_quotes(self):
        """A key with white space inside its quotes is read without it, and a level with no entry finds nothing."""
        path = self._make_data_file(aec_entries=[f'{GFN2_KEY} ', f' {GFN2_KEY}'])
        self.assertEqual(_iter_level_keys_from_section(path, AEC_SECTION_START, AEC_SECTION_END),
                         [GFN2_KEY, GFN2_KEY])
        level = Level(method='B3LYP', basis='6-31G(d)', software='gaussian')
        self.assertIsNone(_find_best_level_key_for_sp_level(level, path, AEC_SECTION_START, AEC_SECTION_END))

    def test_gfn2_method_names(self):
        """The names ``gfn2``, ``gfn2-xtb``, ``GFN2-xTB`` and ``xtb``, which ARC runs with ``--gfn2``, all find the
        GFN2-xTB entry of Arkane, in the lookup of the key and of the years; ``gfn1`` and ``gfnff`` find nothing."""
        path = self._make_data_file(aec_entries=[f'{GFN2_KEY} '])
        for method, key, years in (('gfn2', GFN2_KEY, [None]), ('gfn2-xtb', GFN2_KEY, [None]),
                                   ('GFN2-xTB', GFN2_KEY, [None]), ('xtb', GFN2_KEY, [None]),
                                   ('gfn1', None, []), ('gfnff', None, [])):
            with self.subTest(method=method):
                args = (Level(method=method, software='xtb'), path, AEC_SECTION_START, AEC_SECTION_END)
                self.assertEqual(_find_best_level_key_for_sp_level(*args), key)
                self.assertEqual(_available_years_for_level(*args), years)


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

    # ---- output.py present but holding no result: failure ----

    def _run_with_output(self, content, kind=None, stderr_lines=None):
        fake = FakeArkaneRun([content], stderr=stderr_lines or list())
        with patch('arc.statmech.arkane.execute_command', side_effect=fake):
            with self.assertLogs('arc', level='DEBUG') as logs:
                result = self._run_arkane(self.tmp, kind=kind)
        return result, logs.output

    def test_empty_output_py_returns_false_without_proceeding(self):
        """An empty output.py (Arkane failed after opening it) is a failure, not a run to proceed with."""
        result, logs = self._run_with_output('', stderr_lines=ARKANE_FAILURE_STDERR)
        self.assertFalse(result)
        self.assertFalse(any('(proceeding)' in line for line in logs), logs)
        self.assertTrue(any('is empty' in line and 'UnboundLocalError' in line for line in logs), logs)

    def test_output_py_without_a_result_of_the_kind_returns_false(self):
        conformer = arkane_conformer_block('A', 1.0)
        self.assertFalse(self._run_with_output(conformer, kind='thermo')[0])
        self.assertTrue(self._run_with_output(conformer, kind='e0')[0])
        self.assertFalse(self._run_with_output(conformer, kind='kinetics')[0])
        self.assertTrue(self._run_with_output(conformer + arkane_thermo_block('A'), kind='thermo')[0])
        self.assertTrue(self._run_with_output(conformer + arkane_kinetics_block('R <=> P'), kind='kinetics')[0])

    def test_unknown_kind_raises(self):
        with self.assertRaises(ValueError):
            run_arkane(self.tmp, kind='rates')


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
                    patch('arc.statmech.arkane.generate_resonance_structures_safely', return_value=result):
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


# Arkane's stderr when its `symmetry` call fails and it writes an empty output.py, as in the reproduction.
ARKANE_FAILURE_STDERR = ['Traceback (most recent call last):',
                         '  File "/opt/envs/rmg_env/lib/arkane/statmech.py", line 410, in load',
                         "UnboundLocalError: local variable 'optical_isomers' referenced before assignment"]
IC3H7_OPT_PATH = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
IC3H7_FREQ_PATH = os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out')


def arkane_conformer_block(label: str, e0: float) -> str:
    """Return an Arkane output.py ``conformer`` block for ``label`` with the given E0 in kJ/mol."""
    return f"conformer(\n    label = '{label}',\n    E0 = ({e0}, 'kJ/mol'),\n    spin_multiplicity = 2,\n" \
           f"    optical_isomers = 1,\n)\n\n"


def arkane_thermo_block(label: str) -> str:
    """Return an Arkane output.py ``thermo`` block for ``label``, in the NASA form Arkane writes."""
    return f"thermo(\n    label = '{label}',\n    thermo = NASA(\n        polynomials = [\n" \
           f"            NASAPolynomial(coeffs=[3.5, 0.0002, -1e-06, 1.6e-09, -6.4e-13, 2675.7, 1.48], " \
           f"Tmin=(10, 'K'), Tmax=(974, 'K')),\n        ],\n        Tmin = (10, 'K'), Tmax = (3000, 'K'),\n" \
           f"        E0 = (22.2, 'kJ/mol'), Cp0 = (29.1, 'J/(mol*K)'), CpInf = (37.4, 'J/(mol*K)'),\n    ),\n)\n\n"


def arkane_kinetics_block(label: str) -> str:
    """Return an Arkane output.py ``kinetics`` block for the reaction ``label``."""
    return f"kinetics(\n    label = '{label}',\n    kinetics = Arrhenius(A=(1e+10, 'cm^3/(mol*s)'), n=0.5, " \
           f"Ea=(40.0, 'kJ/mol'), T0=(1, 'K')),\n)\n\n"


class FakeArkaneRun:
    """
    A replacement for ``arc.statmech.arkane.execute_command`` that stands in for the Arkane subprocess:
    each Arkane call writes the next entry of ``outputs`` as output.py (``None``: no file) and ``stderr`` as
    stderr.log in the step directory. Any other command (e.g., the thermo-saving script) does nothing.
    """

    def __init__(self, outputs: list, stderr: list | None = None):
        self.outputs = list(outputs)
        self.stderr = stderr if stderr is not None else list()
        self.arkane_dirs = list()

    def __call__(self, command, **kwargs):
        if 'arkane input.py' not in command:
            return list(), list()
        statmech_dir = next(shlex.split(line)[1] for line in command.splitlines() if line.startswith('cd '))
        self.arkane_dirs.append(statmech_dir)
        content = self.outputs.pop(0)
        if content is not None:
            with open(os.path.join(statmech_dir, 'output.py'), 'w') as f:
                f.write(content)
        with open(os.path.join(statmech_dir, 'stderr.log'), 'w') as f:
            f.write('\n'.join(self.stderr) + ('\n' if self.stderr else ''))
        return list(), list(self.stderr)


def ic3h7_output_entry() -> dict:
    """Return a Scheduler output dictionary entry for iC3H7 with ARC's test logs."""
    return {'convergence': True,
            'paths': {'freq': IC3H7_FREQ_PATH, 'sp': IC3H7_OPT_PATH, 'opt': IC3H7_OPT_PATH, 'composite': ''},
            'job_types': {'opt': True, 'freq': True, 'sp': True}}


def make_ic3h7(label: str = 'iC3H7', e0: float | None = None) -> ARCSpecies:
    """Return an iC3H7 species; with an E0, it is rebuilt from a dictionary as a restart restores it."""
    spc = ARCSpecies(label=label, smiles='C[CH]C')
    spc.e_elect = 150.1
    if e0 is not None:
        spc.e0 = e0
        spc = ARCSpecies(species_dict=spc.as_dict())
        assert spc.e0 == e0
    return spc


def add_old_thermo(spc: ARCSpecies) -> ARCSpecies:
    """Give ``spc`` the thermo of an earlier step (H298 of 7777.0 kJ/mol), and return it."""
    spc.thermo.H298, spc.thermo.S298, spc.thermo.data = 7777.0, 777.0, 'OLD'
    return spc


# The rate coefficient of an earlier kinetics step.
OLD_RATE = {'A': (7.0e+07, 's^-1'), 'n': 0.7, 'Ea': (77.0, 'kJ/mol'), 'T0': (1, 'K'),
            'Tmin': (300, 'K'), 'Tmax': (3000, 'K')}


def make_ic3h7_reaction(index: int, kinetics: dict | None = None) -> ARCReaction:
    """Return reaction R<index> <=> P<index> whose TS TS<index> is built from ARC's test logs."""
    rxn = ARCReaction(r_species=[make_ic3h7(f'R{index}')], p_species=[make_ic3h7(f'P{index}')], kinetics=kinetics)
    rxn.ts_species = ARCSpecies(label=f'TS{index}', is_ts=True, xyz=parse_geometry(IC3H7_FREQ_PATH))
    rxn.ts_species.e_elect = 200.0
    rxn.ts_label = f'TS{index}'
    return rxn


def get_mark_steps(output_dict: dict, labels: list) -> list:
    """Return the step of the ``statmech_failure`` mark of each label, ``None`` for a label without a mark."""
    return [(output_dict[label].get(STATMECH_FAILURE_KEY) or dict()).get('step') for label in labels]


class TestArkaneFailedStep(unittest.TestCase):
    """
    A failed Arkane step must leave no older E0 on the records it ran for, and must mark them.
    Arkane is made to fail as in the reproduction: it writes an empty output.py and a traceback on stderr.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='arkane-failed-step-')
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def make_adapter(self, species: list, output_dict: dict, reactions: list | None = None) -> ArkaneAdapter:
        return ArkaneAdapter(output_directory=os.path.join(self.tmp, 'output'),
                             calcs_directory=os.path.join(self.tmp, 'calcs'),
                             output_dict=output_dict, bac_type=None, species=species, reactions=reactions,
                             sp_level=Level('gfn2'), freq_level=Level('gfn2'), freq_scale_factor=1.0)

    def run_thermo(self, species: list, output_dict: dict, outputs: list, e0_only: bool = False):
        fake = FakeArkaneRun(outputs, stderr=ARKANE_FAILURE_STDERR)
        with patch('arc.statmech.arkane.execute_command', side_effect=fake):
            with self.assertLogs('arc', level='DEBUG') as cm:
                self.make_adapter(species, output_dict).compute_thermo(e0_only=e0_only)
        return cm.records

    def test_fresh_failure_case_b(self):
        """Case B: a fresh species whose thermo step fails gets no E0 and a thermo failure mark."""
        spc = make_ic3h7()
        output_dict = {'iC3H7': ic3h7_output_entry()}
        records = self.run_thermo([spc], output_dict, outputs=[''])
        self.assertIsNone(spc.e0)
        self.assertIsNone(spc.thermo.H298)
        mark = output_dict['iC3H7'][STATMECH_FAILURE_KEY]
        self.assertEqual(mark['step'], 'thermo')
        self.assertIn('output.py is empty', mark['cause'])
        self.assertIn('UnboundLocalError', mark['cause'])
        self.assertFalse(any('(proceeding)' in record.getMessage() for record in records), records)

    def test_restart_failure_case_c(self):
        """Case C: a species restored with an E0 whose thermo step fails does not keep the restored E0."""
        spc = make_ic3h7(e0=67556500.0)
        output_dict = {'iC3H7': ic3h7_output_entry()}
        self.run_thermo([spc], output_dict, outputs=[''])
        self.assertIsNone(spc.e0)
        self.assertEqual(output_dict['iC3H7'][STATMECH_FAILURE_KEY]['step'], 'thermo')

    def test_success_sets_e0_from_the_parse_and_clears_an_old_mark(self):
        """A successful step sets E0 from its own output.py and clears a mark left by an earlier step."""
        spc = make_ic3h7(e0=67556500.0)
        output_dict = {'iC3H7': ic3h7_output_entry()}
        output_dict['iC3H7'][STATMECH_FAILURE_KEY] = {'step': 'e0', 'cause': 'an earlier failure'}
        self.run_thermo([spc], output_dict,
                        outputs=[arkane_conformer_block('iC3H7', 12.5) + arkane_thermo_block('iC3H7')])
        self.assertAlmostEqual(spc.e0, 12.5)
        self.assertIsNone(output_dict['iC3H7'][STATMECH_FAILURE_KEY])

    def test_partial_output_marks_only_the_missing_record(self):
        """T7: in one step, a record with a result gets its E0; a record without one gets None and a mark."""
        spc_x, spc_y = make_ic3h7('X', e0=10.0), make_ic3h7('Y', e0=20.0)
        output_dict = {'X': ic3h7_output_entry(), 'Y': ic3h7_output_entry()}
        self.run_thermo([spc_x, spc_y], output_dict,
                        outputs=[arkane_conformer_block('X', 11.0) + arkane_thermo_block('X')])
        self.assertAlmostEqual(spc_x.e0, 11.0)
        self.assertIsNone(output_dict['X'][STATMECH_FAILURE_KEY])
        self.assertIsNone(spc_y.e0)
        self.assertEqual(output_dict['Y'][STATMECH_FAILURE_KEY],
                         {'step': 'thermo', 'cause': 'Arkane output.py has no thermo result for Y'})

    def test_record_in_no_step_keeps_its_restored_e0(self):
        """Point 2: a restored record that no step runs for keeps its E0, and gets no mark."""
        spc_run, spc_kept = make_ic3h7('X', e0=10.0), make_ic3h7('Y', e0=20.0)
        output_dict = {'X': ic3h7_output_entry(), 'Y': ic3h7_output_entry()}
        self.run_thermo([spc_run], output_dict, outputs=[''])
        self.assertIsNone(spc_run.e0)
        self.assertEqual(spc_kept.e0, 20.0)
        self.assertNotIn(STATMECH_FAILURE_KEY, output_dict['Y'])

    def test_e0_only_step_needs_no_thermo_block(self):
        """An E0-only step succeeds on conformer blocks alone, and fails on an empty output.py."""
        spc = make_ic3h7()
        output_dict = {'iC3H7': ic3h7_output_entry()}
        self.run_thermo([spc], output_dict, outputs=[arkane_conformer_block('iC3H7', 7.0)], e0_only=True)
        self.assertAlmostEqual(spc.e0, 7.0)
        self.assertIsNone(output_dict['iC3H7'][STATMECH_FAILURE_KEY])
        self.run_thermo([spc], output_dict, outputs=[''], e0_only=True)
        self.assertIsNone(spc.e0)
        self.assertEqual(output_dict['iC3H7'][STATMECH_FAILURE_KEY]['step'], 'e0')

    def test_a_failed_thermo_step_leaves_no_old_thermo(self):
        """
        One thermo step of a good and a cut species fails as with real Arkane: with the good species first, output.py
        holds only its conformer block; with the cut species first, it is empty. Neither keeps an older E0 or thermo.
        """
        for labels, output in [(('good', 'cut'), arkane_conformer_block('good', 11.0)), (('cut', 'good'), '')]:
            with self.subTest(labels=labels):
                species = [add_old_thermo(make_ic3h7(label, e0=9999.0)) for label in labels]
                output_dict = {label: ic3h7_output_entry() for label in labels}
                self.run_thermo(species, output_dict, outputs=[output])
                for spc in species:
                    self.assertEqual(output_dict[spc.label][STATMECH_FAILURE_KEY]['step'], 'thermo')
                    self.assertIsNone(spc.e0)
                    self.assertEqual((spc.thermo.H298, spc.thermo.S298, spc.thermo.data), (None, None, None))

    def test_a_record_missing_from_a_thermo_step_keeps_no_old_thermo(self):
        """A thermo step with a result for X only marks Y, which does not keep its older thermo."""
        species = [add_old_thermo(make_ic3h7(label)) for label in ('X', 'Y')]
        output_dict = {'X': ic3h7_output_entry(), 'Y': ic3h7_output_entry()}
        self.run_thermo(species, output_dict, outputs=[arkane_conformer_block('X', 11.0) + arkane_thermo_block('X')])
        self.assertIsNone(output_dict['X'][STATMECH_FAILURE_KEY])
        self.assertEqual(output_dict['Y'][STATMECH_FAILURE_KEY]['step'], 'thermo')
        self.assertIsNone(species[1].thermo.H298)

    def test_a_thermo_step_that_works_replaces_the_old_thermo_with_real_arkane(self):
        """Real Arkane, no stub: after a thermo step that works, the species has the thermo of this step."""
        spc = add_old_thermo(ARCSpecies(yml_path=os.path.join(ARC_TESTING_PATH, 'yml_testing', 'N4H6.yml')))
        output_dict = {'N4H6': {'convergence': True, 'paths': dict(), 'job_types': dict()}}
        self.make_adapter([spc], output_dict).compute_thermo()
        self.assertIsNone(output_dict['N4H6'][STATMECH_FAILURE_KEY])
        self.assertAlmostEqual(spc.thermo.H298, 288.9, delta=1.0)
        self.assertLess(spc.thermo.S298, 500.0)
        self.assertIn('NASA', spc.thermo.data)

    def write_after_a_real_thermo_step(self, species: list, output_dict: dict, level: Level, bac_type: str) -> dict:
        """
        Run a thermo step with real Arkane, write output.yml, no stub in both, and return its species by label.
        Each species has a ``final_xyz``, as after an optimization: ARC computes no correction without a geometry.
        """
        self.maxDiff = None
        for spc in species:
            spc.final_xyz = spc.conformers[0]
        adapter = self.make_adapter(species, output_dict)
        adapter.sp_level, adapter.bac_type = level, bac_type
        adapter.compute_thermo()
        write_output_yml(project='real_arkane', project_directory=self.tmp, reactions=[], output_dict=output_dict,
                         species_dict={spc.label: spc for spc in species}, sp_level=level,
                         arkane_level_of_theory=level, freq_scale_factor=1.0, bac_type=bac_type)
        doc = read_yaml_file(os.path.join(self.tmp, 'output', 'output.yml'))
        return {entry['label']: entry for entry in doc['species']}

    def write_ic3h7_at_cbs_qb3(self, bac_type: str) -> dict:
        """Return the output.yml record of iC3H7 after a thermo step with real Arkane at CBS-QB3."""
        spc = ARCSpecies(label='iC3H7', smiles='C[CH]C', xyz=parse_geometry(IC3H7_FREQ_PATH))
        return self.write_after_a_real_thermo_step([spc], {'iC3H7': ic3h7_output_entry()},
                                                   level=Level(method='cbs-qb3'), bac_type=bac_type)['iC3H7']

    def test_no_correction_is_listed_if_real_arkane_stops_at_the_bond_correction(self):
        """Arkane has no Melius parameters at CBS-QB3: it gives no E0, so also the atom correction is not listed."""
        entry = self.write_ic3h7_at_cbs_qb3(bac_type='m')
        rows = {row['correction_type']: row['error'] for row in entry.get('energy_correction_failures', [])}
        self.assertIsNone(entry['statmech']['e0_kj_mol'])
        self.assertEqual(entry['statmech_failure']['step'], 'thermo')
        self.assertEqual(entry['energy_corrections'], [], rows)
        self.assertEqual(sorted(rows), ['atom_energy', 'bond_additivity'])
        self.assertEqual(rows['atom_energy'], 'not applied: the Arkane thermo step gave no E0 for this record')
        self.assertIn('BondAdditivityCorrectionError', rows['bond_additivity'])

    def test_both_corrections_are_listed_beside_the_e0_of_real_arkane(self):
        """The control of the Melius case: with Petersson corrections Arkane gives the E0 at CBS-QB3."""
        entry = self.write_ic3h7_at_cbs_qb3(bac_type='p')
        self.assertIsNotNone(entry['statmech']['e0_kj_mol'], entry['statmech_failure'])
        self.assertEqual([correction['correction_type'] for correction in entry['energy_corrections']],
                         ['atom_energy', 'bond_additivity'])
        self.assertNotIn('energy_correction_failures', entry)

    def test_no_correction_is_listed_if_real_arkane_stops_at_another_species(self):
        """Arkane has no atom energy of nitrogen at this level: it stops at NH2, and nC3H7 after it has no E0."""
        nh2_log = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species', 'NH2')
        species, output_dict = list(), dict()
        for label, smiles, freq, sp in [
                ('NH2', '[NH2]', f'{nh2_log}_freq.out', f'{nh2_log}_opt.out'),
                ('nC3H7', '[CH2]CC', os.path.join(ARC_TESTING_PATH, 'freq', 'nC3H7.out'),
                 os.path.join(ARC_TESTING_PATH, 'opt', 'nC3H7.out'))]:
            species.append(ARCSpecies(label=label, smiles=smiles, xyz=parse_geometry(freq)))
            output_dict[label] = {'convergence': True, 'paths': {'freq': freq, 'sp': sp, 'composite': ''}}
        entry = self.write_after_a_real_thermo_step(species, output_dict, level=Level(repr='b3lyp/6-31g(d,p)'),
                                                    bac_type='p')['nC3H7']
        rows = entry.get('energy_correction_failures', [])
        self.assertIsNone(entry['statmech']['e0_kj_mol'])
        self.assertEqual(entry['energy_corrections'], [], rows)
        self.assertEqual(rows, [{'correction_type': correction_type, 'scope': 'species',
                                 'error': 'not applied: the Arkane thermo step gave no E0 for this record'}
                                for correction_type in ('atom_energy', 'bond_additivity')])

    def test_an_e0_only_or_a_kinetics_step_keeps_the_old_thermo(self):
        """An E0-only step, one that fails and one that works, and a failed kinetics step do not touch the thermo."""
        for output, mark_step in [('', 'e0'), (arkane_conformer_block('X', 7.0), None)]:
            with self.subTest(mark_step=mark_step):
                spc = add_old_thermo(make_ic3h7('X'))
                output_dict = {'X': ic3h7_output_entry()}
                self.run_thermo([spc], output_dict, outputs=[output], e0_only=True)
                self.assertEqual((output_dict['X'][STATMECH_FAILURE_KEY] or dict()).get('step'), mark_step)
                self.assertEqual((spc.thermo.H298, spc.thermo.S298, spc.thermo.data), (7777.0, 777.0, 'OLD'))
        rxn = self.make_reaction(0)
        wells = [add_old_thermo(spc) for spc in rxn.r_species + rxn.p_species]
        self.run_kinetics([rxn], {label: ic3h7_output_entry() for label in ['R0', 'P0', 'TS0']}, outputs=[''])
        self.assertEqual([spc.thermo.H298 for spc in wells], [7777.0, 7777.0])

    def test_ts_e0_on_a_failed_kinetics_step(self):
        """T4: a TS with an older E0 whose kinetics step fails gets no E0, a kinetics mark, and no rate."""
        rxn = ARCReaction(r_species=[make_ic3h7('R')], p_species=[make_ic3h7('P')])
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True, xyz=parse_geometry(IC3H7_FREQ_PATH))
        rxn.ts_species.e_elect = 200.0
        rxn.ts_species.e0 = 555.0
        rxn.ts_label = 'TS0'
        output_dict = {label: ic3h7_output_entry() for label in ['R', 'P', 'TS0']}
        adapter = self.make_adapter(rxn.r_species + rxn.p_species, output_dict, reactions=[rxn])
        fake = FakeArkaneRun([''], stderr=ARKANE_FAILURE_STDERR)
        with patch('arc.statmech.arkane.execute_command', side_effect=fake), \
                patch('arc.statmech.arkane.get_ts_validation_comment', return_value=None):
            with self.assertLogs('arc', level='DEBUG') as cm:
                adapter.compute_high_p_rate_coefficient(require_ts_convergence=False)
        self.assertEqual(len(fake.arkane_dirs), 1)
        self.assertIsNone(rxn.ts_species.e0)
        self.assertIsNone(rxn.kinetics)
        self.assertEqual(output_dict['TS0'][STATMECH_FAILURE_KEY]['step'], 'kinetics')
        self.assertEqual(get_mark_steps(output_dict, ['R', 'P']), ['kinetics', 'kinetics'])
        self.assertFalse(any('(proceeding)' in line for line in cm.output), cm.output)

    make_reaction = staticmethod(make_ic3h7_reaction)

    def run_kinetics(self, reactions: list, output_dict: dict, outputs: list,
                     require_ts_convergence: bool = False) -> list:
        species = [spc for rxn in reactions for spc in rxn.r_species + rxn.p_species]
        adapter = self.make_adapter(species, output_dict, reactions=reactions)
        fake = FakeArkaneRun(outputs, stderr=ARKANE_FAILURE_STDERR)
        with patch('arc.statmech.arkane.execute_command', side_effect=fake), \
                patch('arc.statmech.arkane.get_ts_validation_comment', return_value=None), \
                patch('arc.statmech.arkane.plotter.log_kinetics'):
            with self.assertLogs('arc', level='DEBUG') as cm:
                adapter.compute_high_p_rate_coefficient(require_ts_convergence=require_ts_convergence)
        self.assertEqual(len(fake.arkane_dirs), 1)
        return cm.records

    def test_a_thermo_step_leaves_a_species_without_compute_thermo_alone(self):
        """A species with ``compute_thermo=False`` is not in the step: it keeps its E0 and thermo and gets no mark."""
        for output, step, e0 in [(arkane_conformer_block('X', 11.0) + arkane_thermo_block('X'), None, 11.0),
                                 ('', 'thermo', None)]:
            spc_x, spc_y = [add_old_thermo(make_ic3h7(label, e0=20.0)) for label in ('X', 'Y')]
            spc_y.compute_thermo = False
            output_dict = {'X': ic3h7_output_entry(), 'Y': ic3h7_output_entry()}
            self.run_thermo([spc_x, spc_y], output_dict, outputs=[output])
            self.assertEqual((spc_x.e0, spc_x.thermo.H298), (e0, None))
            with self.subTest(check='E0 and thermo', step=step):
                self.assertEqual((spc_y.e0, spc_y.thermo.H298, spc_y.thermo.S298, spc_y.thermo.data),
                                 (20.0, 7777.0, 777.0, 'OLD'))
            with self.subTest(check='mark', step=step):
                self.assertEqual(get_mark_steps(output_dict, ['X', 'Y']), [step, None])
        with self.subTest(check='an E0-only step has all species'):
            self.run_thermo([spc_y], output_dict, outputs=[''], e0_only=True)
            self.assertEqual((spc_y.e0, spc_y.thermo.H298), (None, 7777.0))
            self.assertEqual(get_mark_steps(output_dict, ['Y']), ['e0'])

    def test_a_failed_kinetics_step_leaves_no_old_rate(self):
        """A kinetics step that fails as a whole leaves no older rate on the reaction."""
        rxn = self.make_reaction(0, kinetics=dict(OLD_RATE))
        self.run_kinetics([rxn], {label: ic3h7_output_entry() for label in ['R0', 'P0', 'TS0']}, outputs=[''])
        self.assertIsNone(rxn.kinetics)

    def test_a_reaction_missing_from_a_kinetics_step_keeps_no_old_rate(self):
        """A step with a rate for one of two reactions, the other in the step or left out for its unconverged TS."""
        for converged in (True, False):
            with self.subTest(converged=converged):
                rxn_0, rxn_1 = [self.make_reaction(index, kinetics=dict(OLD_RATE)) for index in (0, 1)]
                output_dict = {label: ic3h7_output_entry() for label in ['R0', 'P0', 'TS0', 'R1', 'P1', 'TS1']}
                output_dict['TS1']['convergence'] = converged
                self.run_kinetics([rxn_0, rxn_1], output_dict, require_ts_convergence=True,
                                  outputs=[arkane_conformer_block('TS0', 300.0) + arkane_conformer_block('TS1', 310.0)
                                           + arkane_kinetics_block(rxn_0.label)])
                self.assertEqual(rxn_0.kinetics['A'], (1e+10, 'cm^3/(mol*s)'))
                self.assertIsNone(rxn_1.kinetics)

    def test_a_cut_thermo_block_is_no_result(self):
        """Real Arkane text that ends inside its last thermo block: P1 has no result, R1 and R2 have one."""
        with open(os.path.join(ARC_TESTING_PATH, 'statmech', 'thermo_aa', 'output.py')) as f:
            content = f.read().rstrip()
        first, last = content.index('\nthermo('), content.rindex('\nthermo(')
        for end in (content.index('NASA(', last) + 5, content.rindex('NASAPolynomial(') + 30, len(content) - 1):
            with self.subTest(check='whole run', end=content[end - 20:end]):
                self.assertFalse(arkane_output_has_result(content[:first] + content[last:end], kind='thermo'))
            with self.subTest(check='per record', end=content[end - 20:end]):
                species = [ARCSpecies(label=label, smiles=smiles)
                           for label, smiles in [('R1', '[OH]'), ('R2', '[OH]'), ('P1', 'O')]]
                output_dict = {spc.label: ic3h7_output_entry() for spc in species}
                self.run_thermo(species, output_dict, outputs=[content[:end]])
                self.assertEqual(get_mark_steps(output_dict, ['R1', 'R2', 'P1']), [None, None, 'thermo'])

    def test_a_cut_kinetics_block_is_no_result(self):
        """
        Text that ends inside its last kinetics block: TS1 is marked and its reaction has no rate, TS0 has its result.
        A parenthesis in the comment string neither closes a cut block nor keeps a whole one open.
        The text is written like Arkane's output; it is not from a real run.
        """
        text = TestArkaneOutputParsing.kinetics_output_content
        text = text[text.index('kinetics('):].rstrip()
        conformers = arkane_conformer_block('TS0', 300.0) + arkane_conformer_block('TS1', 310.0)
        rxns = [self.make_reaction(index) for index in (0, 1)]
        block_0, block_1 = [text.replace('nitroethane <=> ethyl_nitrite', rxn.label) for rxn in rxns]
        closing = block_1.replace('Fitted to', 'Fitted :)) to')
        for cut in (block_1[:block_1.index('Arrhenius(') + 10], closing[:closing.index(':))') + 6],
                    closing[:closing.rindex("',") + 2], block_1[:-1]):
            with self.subTest(check='whole run', cut=cut[-20:]):
                self.assertFalse(arkane_output_has_result(conformers + cut, kind='kinetics'))
            rxns = [self.make_reaction(index) for index in (0, 1)]
            output_dict = {label: ic3h7_output_entry() for label in ['R0', 'P0', 'TS0', 'R1', 'P1', 'TS1']}
            self.run_kinetics(rxns, output_dict, outputs=[f'{conformers}{block_0}\n\n{cut}'])
            self.assertEqual(rxns[0].kinetics['A'], (5.0, 's^-1'))
            with self.subTest(check='per record', cut=cut[-20:]):
                self.assertEqual(get_mark_steps(output_dict, ['TS0', 'TS1']), [None, 'kinetics'])
            with self.subTest(check='rate', cut=cut[-20:]):
                self.assertIsNone(rxns[1].kinetics)
        for comment in ('Fitted :)) to', 'Fitted :(( to'):
            with self.subTest(check='whole block', comment=comment):
                whole, rxn = conformers + block_1.replace('Fitted to', comment), self.make_reaction(1)
                self.assertTrue(arkane_output_has_result(whole, kind='kinetics', label='TS1', reaction_label=rxn.label))
                parse_reaction_kinetics(rxn, whole)
                self.assertEqual((rxn.kinetics or dict()).get('A'), (5.0, 's^-1'))

    def test_a_reaction_without_its_kinetics_block_is_marked_and_keeps_its_ts_e0(self):
        """In a two-reaction kinetics run, only the TS of a reaction without a kinetics block is marked; all E0 stay."""
        rxn_0, rxn_1 = self.make_reaction(0), self.make_reaction(1)
        output_dict = {label: ic3h7_output_entry() for label in ['R0', 'P0', 'TS0', 'R1', 'P1', 'TS1']}
        content = ''.join(arkane_conformer_block(label, e0) for label, e0 in
                          [('R0', 9.0), ('P0', 10.0), ('TS0', 300.0), ('R1', 11.0), ('P1', 12.0), ('TS1', 310.0)]) \
            + arkane_kinetics_block(rxn_0.label)
        self.run_kinetics([rxn_0, rxn_1], output_dict, outputs=[content])
        self.assertAlmostEqual(rxn_0.ts_species.e0, 300.0)
        self.assertIsNone(output_dict['TS0'][STATMECH_FAILURE_KEY])
        self.assertAlmostEqual(rxn_1.ts_species.e0, 310.0)
        self.assertEqual(output_dict['TS1'][STATMECH_FAILURE_KEY],
                         {'step': 'kinetics', 'cause': f'Arkane output.py has no kinetics block for reaction {rxn_1.label}'})
        self.assertEqual((rxn_1.r_species[0].e0, rxn_1.p_species[0].e0), (11.0, 12.0))
        self.assertEqual(get_mark_steps(output_dict, ['R0', 'P0', 'R1', 'P1']), [None] * 4)

    def test_a_failed_step_logs_one_line_naming_its_records(self):
        """A whole-run failure logs one ERROR naming each marked record once, for thermo, E0-only and kinetics steps."""
        for e0_only, kind in [(False, 'thermo'), (True, 'e0')]:
            spc_x, spc_y = make_ic3h7('X'), make_ic3h7('Y')
            records = self.run_thermo([spc_x, spc_y], {'X': ic3h7_output_entry(), 'Y': ic3h7_output_entry()},
                                      outputs=[''], e0_only=e0_only)
            matches = [r for r in records if f'The Arkane {kind} step produced no result' in r.getMessage()]
            self.assertEqual(len(matches), 1, records)
            self.assertEqual(matches[0].levelno, logging.ERROR)
            self.assertTrue(matches[0].getMessage().endswith('no E0 is set for: X, Y.'), matches[0].getMessage())
        rxn_0, rxn_1 = self.make_reaction(0), self.make_reaction(1)
        rxn_1.r_species = rxn_0.r_species
        output_dict = {label: ic3h7_output_entry() for label in ['R0', 'P0', 'TS0', 'P1', 'TS1']}
        records = self.run_kinetics([rxn_0, rxn_1], output_dict, outputs=[''])
        matches = [r for r in records if 'produced no result' in r.getMessage()]
        self.assertEqual(len(matches), 1, records)
        self.assertEqual(matches[0].levelno, logging.ERROR)
        self.assertTrue(matches[0].getMessage().endswith(
            'The Arkane kinetics step produced no result; no E0 is set for: R0, P0, TS0, P1, TS1.'),
            matches[0].getMessage())

    def test_a_species_loaded_from_an_arkane_yml_file_keeps_its_e0_with_real_arkane(self):
        """
        Real Arkane, no stub: a species with a ``yml_path`` gets no ARC species file, Arkane loads it from the YAML
        file and writes its conformer block, so the thermo and E0-only steps set its E0 and do not mark it.
        """
        for e0_only in (False, True):
            spc = ARCSpecies(yml_path=os.path.join(ARC_TESTING_PATH, 'yml_testing', 'N4H6.yml'))
            self.assertAlmostEqual(spc.e0, 273.2465, places=3)
            output_dict = {'N4H6': {'convergence': True, 'paths': dict(), 'job_types': dict()}}
            calcs = os.path.join(self.tmp, f'yml_{e0_only}')
            ArkaneAdapter(output_directory=os.path.join(calcs, 'output'), calcs_directory=calcs,
                          output_dict=output_dict, bac_type=None, species=[spc], sp_level=Level('gfn2'),
                          freq_scale_factor=1.0).compute_thermo(e0_only=e0_only, skip_rotors=e0_only)
            self.assertAlmostEqual(spc.e0, 273.247, places=3)
            self.assertIsNone(output_dict['N4H6'][STATMECH_FAILURE_KEY])

    def test_a_kinetics_step_sets_the_e0_of_its_wells_with_real_arkane(self):
        """
        Real Arkane, no stub. NH2 + N2H3 <=> NH + N2H4: an E0-only step without rotors, as in the TS check, and the
        kinetics step with a rotor of N2H3 give the same E0. The wells of the second reaction have a ``yml_path`` and
        keep the E0 of their file; its TS has the logs of the first one.
        """
        restart, yml = os.path.join(ARC_TESTING_PATH, 'restart'), os.path.join(ARC_TESTING_PATH, 'yml_testing')
        n2h3_calcs = os.path.join(restart, '1_restart_thermo', 'calcs')
        records, output_dict = dict(), dict()
        for label, smiles, multiplicity in [('NH2', '[NH2]', 2), ('N2H3', 'N[NH]', 2), ('NH', '[NH]', 3),
                                            ('N2H4', 'NN', 1), ('TS', None, 3), ('TS_yml', None, 3)]:
            log = os.path.join(restart, '2_restart_rate', 'calcs', f'Species/{label}' if smiles else 'TSs/TS')
            freq = os.path.join(n2h3_calcs, 'freq_a19038.out') if label == 'N2H3' else f'{log}_freq.out'
            records[label] = ARCSpecies(label=label, smiles=smiles, multiplicity=multiplicity, is_ts=smiles is None,
                                        xyz=parse_geometry(freq))
            output_dict[label] = {'convergence': True, 'paths': {'freq': freq, 'sp': f'{log}_opt.out', 'composite': ''}}
        records['N2H3'].rotors_dict = {0: {
            'pivots': [1, 2], 'torsion': [2, 0, 1, 4], 'scan': [3, 1, 2, 5], 'top': [2, 5], 'success': True,
            'symmetry': 1, 'scan_path': os.path.join(n2h3_calcs, 'scan_a19040.out'), 'dimensions': 1}}
        check = self.make_adapter(list(records.values()), output_dict)
        for label in ('HNNO', 'NH3O', 'H2NO', 'NH2NO'):
            records[label] = ARCSpecies(yml_path=os.path.join(yml, 'HNNO+NH3O=H2NO+NH2NO', f'{label}.yml'))
            output_dict[label] = {'convergence': True, 'paths': dict()}
        rxns = [ARCReaction(r_species=[records[label] for label in labels[:2]],
                            p_species=[records[label] for label in labels[2:]])
                for labels in (['NH2', 'N2H3', 'NH', 'N2H4'], ['HNNO', 'NH3O', 'H2NO', 'NH2NO'])]
        rxns[0].ts_species, rxns[1].ts_species = records['TS'], records['TS_yml']
        step = self.make_adapter([spc for spc in records.values() if not spc.is_ts], output_dict, reactions=rxns)
        check.sp_level = step.sp_level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        check.compute_thermo(e0_only=True, skip_rotors=True)
        wanted = {label: spc.e0 for label, spc in records.items()}
        for spc in records.values():
            spc.e0 = 9999.0
        step.compute_high_p_rate_coefficient()
        self.assertNotIn(None, [rxn.kinetics for rxn in rxns])
        for subdir, has_rotor in [('thermo', False), ('kinetics', True)]:
            content = read_arkane_output(os.path.join(self.tmp, 'calcs', 'statmech', subdir))
            self.assertIs('HinderedRotor' in _extract_conformer_block('N2H3', content), has_rotor)
        for label, spc in records.items():
            self.assertAlmostEqual(spc.e0, wanted[label], delta=0.01, msg=label)
        self.assertEqual(get_mark_steps(output_dict, list(records)), [None] * len(records))

    def test_mark_is_skipped_for_a_label_without_an_output_entry(self):
        """A record with no Scheduler output entry is not given a partial entry."""
        spc = make_ic3h7()
        output_dict = {'iC3H7': ic3h7_output_entry()}
        adapter = self.make_adapter([spc], output_dict)
        adapter.set_statmech_failure('other', {'step': 'thermo', 'cause': 'x'})
        self.assertNotIn('other', output_dict)


class TestArkaneOutputHasResult(unittest.TestCase):
    """The one definition of a parsed Arkane result, per step kind (point 5)."""

    def test_kinds(self):
        conformer = arkane_conformer_block('A', 1.0)
        thermo = conformer + arkane_thermo_block('A')
        kinetics = conformer + arkane_kinetics_block('R <=> P')
        for content, kind, label, expected in [
                ('', 'e0', None, False), ('  \n', 'thermo', None, False),
                (conformer, 'e0', None, True), (conformer, 'e0', 'A', True), (conformer, 'e0', 'B', False),
                (conformer, 'thermo', None, False), (thermo, 'thermo', None, True), (thermo, 'thermo', 'A', True),
                (thermo, 'thermo', 'B', False), (conformer, 'kinetics', None, False),
                (kinetics, 'kinetics', None, True), (kinetics, 'kinetics', 'A', True)]:
            self.assertEqual(arkane_output_has_result(content, kind=kind, label=label), expected,
                             (kind, label, content[:30]))
        for label, reaction_label, expected in [('A', 'R <=> P', True), ('A', 'R2 <=> P2', False),
                                                ('B', 'R <=> P', False), (None, 'R <=> P', True)]:
            self.assertEqual(arkane_output_has_result(kinetics, kind='kinetics', label=label,
                                                      reaction_label=reaction_label), expected, (label, reaction_label))

    def test_a_real_arkane_thermo_output(self):
        """Arkane writes its thermo as NASA polynomials, not ThermoData; that is a thermo result."""
        with open(os.path.join(ARC_TESTING_PATH, 'statmech', 'thermo_aa', 'output.py')) as f:
            content = f.read()
        self.assertTrue(arkane_output_has_result(content, kind='thermo'))
        self.assertTrue(arkane_output_has_result(content, kind='thermo', label='P1'))
        self.assertTrue(arkane_output_has_result(content, kind='e0', label='R2'))
        self.assertFalse(arkane_output_has_result(content, kind='thermo', label='X'))
        self.assertFalse(arkane_output_has_result(content, kind='kinetics'))

    def test_unknown_kind_raises(self):
        with self.assertRaises(ValueError):
            arkane_output_has_result('x', kind='rates')


class TestStatmechFailureMark(unittest.TestCase):
    """The mark that output.yml carries: a closed set of steps and a bounded, path-free cause."""

    def test_cause_is_one_bounded_line_without_paths(self):
        cause = format_statmech_failure_cause('File "/home/user/envs/rmg_env/lib/arkane/statmech.py", line 4\n'
                                              "in ~/runs/x/input.py: H298 in kJ/mol " + 'x' * 400)
        self.assertNotIn('\n', cause)
        self.assertNotIn('/home', cause)
        self.assertNotIn('~/', cause)
        self.assertIn('"statmech.py"', cause)
        self.assertIn('input.py', cause)
        self.assertIn('kJ/mol', cause)
        self.assertEqual(len(cause), STATMECH_FAILURE_CAUSE_MAX_LENGTH)

    def test_normalize(self):
        self.assertIsNone(normalize_statmech_failure(None))
        self.assertEqual(normalize_statmech_failure({'step': 'e0', 'cause': 'a\nb'}), {'step': 'e0', 'cause': 'a b'})
        with self.assertLogs('arc', level='WARNING'):
            self.assertIsNone(normalize_statmech_failure({'step': 'rates', 'cause': 'x'}))
        with self.assertLogs('arc', level='WARNING'):
            self.assertIsNone(normalize_statmech_failure('failed'))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
