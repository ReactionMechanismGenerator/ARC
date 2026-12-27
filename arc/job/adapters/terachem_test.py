"""
This module contains unit tests of the arc.job.adapters.terachem module, and of what all adapters do with the level
"""

import glob
import os
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

from arc.common import ARC_PATH
from arc.job.factory import job_factory
from arc.level import Level
from arc.settings.settings import input_filenames
from arc.species import ARCSpecies


class TestInputFilesAndTheLevel(unittest.TestCase):
    """Contains unit tests for the input files of TeraChem, and for the level of a job that wrote its input file."""

    LEVELS = (('gaussian', 'cbs-qb3-paraskevas', None), ('gaussian', 'wb97xd', 'def2-tzvp'), ('ase', 'uma', None),
              ('terachem', 'b97d2', 'def2-svp'), ('terachem', 'wb97xd3', 'def2-svp'), ('xtb', 'gfn2', None),
              ('terachem', 'wb97xd', 'def2-svp'), ('orca', 'wb97x-d3', 'def2-tzvp'), ('torchani', 'ani2x', None),
              ('cfour', 'ccsd(t)', 'cc-pvtz'), ('pyscf', 'wb97m-v', 'def2-tzvp'), ('mockter', 'mock', 'def2-tzvp'),
              ('qchem', 'wb97x-d3', 'def2-tzvp'), ('molpro', 'ccsd(t)', 'cc-pvtz'), ('openbabel', 'mmff94s', None))

    def make_job(self, adapter, level):
        """Make a single point job of water with this adapter at this level. The job writes its input file."""
        project_directory = tempfile.mkdtemp(prefix='arc_test_input_files_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        water = ARCSpecies(label='water', smiles='O', xyz='O 0.0 0.0 0.0\nH 0.0 0.75 0.58\nH 0.0 -0.75 0.58')
        return job_factory(job_adapter=adapter, execution_type='incore', job_type='sp', level=level, project='test',
                           project_directory=project_directory, species=[water], cpu_cores=8, testing=True)

    def test_whole_terachem_input_file(self):
        """The dispersion of a ``d2``, a ``d3`` and a ``d`` method is written, and the method is written whole."""
        for method, dispersion in (('b97d2', 'd2'), ('wb97xd3', 'd3'), ('wb97xd', 'yes')):
            with self.subTest(method=method):
                job = self.make_job('terachem', Level(method=method, basis='def2-svp', software='terachem'))
                with open(os.path.join(job.local_path, input_filenames['terachem'])) as f:
                    self.assertEqual(f.read(), 'chkfile teracheck.chk\njobname output\nrun energy\n\n'
                                               'coordinates coords.xyz\ngpumem 224\n\ncharge 0\nspinmult 1\n\n'
                                               f'basis def2-svp\nmethod r{method}\ndispersion {dispersion}\n\n'
                                               'dftgrid \n\nscrdir scr\n\nend\n\n')

    def test_writing_an_input_file_keeps_the_energy_key(self):
        """The level of a job has the energy key of the level that the job was given, once its input file is written."""
        for adapter, method, basis in self.LEVELS:
            with self.subTest(adapter=adapter, method=method), \
                    patch.dict('arc.job.adapters.obabel.ob_default_settings'):
                level = Level(method=method, basis=basis, software=adapter)
                job = self.make_job(adapter, Level(repr=level))
                job.write_input_file(**{'settings': dict()} if adapter in ('torchani', 'openbabel') else dict())
                self.assertEqual((job.level.energy_key(), job.level.method), (level.energy_key(), level.method))

    def test_no_adapter_changes_its_level(self):
        """No adapter, also none that searches for a TS, changes its level, but for the basis in Gaussian."""
        changes = set()
        for path in glob.glob(os.path.join(ARC_PATH, 'arc', 'job', 'adapters', '**', '*.py'), recursive=True):
            with open(path) as f:
                changes.update((os.path.basename(path), name)
                               for name in re.findall(r'self\.level\.(\w+) *=[^=]', f.read()))
        self.assertEqual(changes, {('gaussian.py', 'basis')})
