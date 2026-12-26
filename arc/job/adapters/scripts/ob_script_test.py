#!/usr/bin/env python3
# encoding: utf-8

"""
Unit tests for arc/job/adapters/scripts/ob_script.py

``arc.settings.settings`` is imported because it sets BABEL_LIBDIR and BABEL_DATADIR, before openbabel loads.
"""

import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import arc.settings.settings
from openbabel import openbabel

from arc.common import read_yaml_file, save_yaml_file
from arc.job.adapters.scripts.ob_script import energy_in_kj_mol, main, run_sp, xyz_to_OBMol

ETHANOL_XYZ = """9

C      -0.92978    0.08283    0.02093
C       0.51232   -0.38563    0.00576
O       1.35210    0.74578   -0.03049
H      -1.57990   -0.78833    0.06119
H      -1.15938    0.68226   -0.86275
H      -1.11389    0.69116    0.90921
H       0.72102   -0.99626    0.88780
H       0.68890   -0.97890   -0.89601
H       2.27015    0.42340   -0.04112
"""


class TestObScript(unittest.TestCase):
    """Tests for the OpenBabel single point."""

    def test_run_sp_returns_kj_mol_for_each_force_field_unit(self):
        """run_sp converts kcal/mol force fields (MMFF94) and leaves kJ/mol force fields (UFF) unscaled."""
        for ff_method, unit, factor in (('MMFF94', 'kcal/mol', 4.184), ('UFF', 'kJ/mol', 1.0)):
            ff = openbabel.OBForceField.FindForceField(ff_method)
            ff.Setup(xyz_to_OBMol(ETHANOL_XYZ))
            self.assertEqual(ff.GetUnit(), unit)
            native = ff.Energy()
            self.assertNotAlmostEqual(native, 0.0, places=2)
            self.assertAlmostEqual(run_sp(mol=xyz_to_OBMol(ETHANOL_XYZ), ff_method=ff_method), native * factor, places=6)

    def test_main_writes_sp_in_kj_mol(self):
        """main() writes sp as MMFF94's kcal/mol energy times 4.184, and UFF's kJ/mol energy unscaled."""
        for ff_method, factor in (('MMFF94', 4.184), ('UFF', 1.0)):
            work_dir = tempfile.mkdtemp(prefix='arc_test_ob_script_')
            self.addCleanup(shutil.rmtree, work_dir, ignore_errors=True)
            save_yaml_file(path=os.path.join(work_dir, 'input.yml'),
                           content={'xyz': ETHANOL_XYZ, 'job_type': 'sp', 'constraints': None, 'FF': ff_method})
            with patch.object(sys, 'argv', ['ob_script.py', '--yml_path', work_dir]):
                main()
            ff = openbabel.OBForceField.FindForceField(ff_method)
            ff.Setup(xyz_to_OBMol(ETHANOL_XYZ))
            sp = read_yaml_file(os.path.join(work_dir, 'output.yml'))['sp']
            self.assertAlmostEqual(sp, ff.Energy() * factor, places=6, msg=ff_method)

    def test_unknown_unit_raises(self):
        """A force field that reports neither kcal/mol nor kJ/mol raises, naming the force field and the unit."""
        class StandIn:
            def GetID(self):
                return 'NewFF'

            def GetUnit(self):
                return 'eV'

            def Energy(self):
                return 1.0

        with self.assertRaises(ValueError) as cm:
            energy_in_kj_mol(StandIn())
        self.assertIn('NewFF', str(cm.exception))
        self.assertIn("'eV'", str(cm.exception))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
