#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.adapters.cfour module
"""

import math
import os
import re
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from arc.job.adapters.cfour import CFourAdapter
from arc.level import Level
from arc.settings.settings import input_filenames, output_filenames
from arc.species import ARCSpecies
from arc.species.converter import modify_coords


class TestCFourAdapter(unittest.TestCase):
    """
    Contains unit tests for the CFourAdapter class.
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.scratch_dir = tempfile.mkdtemp(prefix='arc_test_cfour_')
        cls.addClassCleanup(shutil.rmtree, cls.scratch_dir, ignore_errors=True)
        xyz = {'symbols': ('O', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
               'isotopes': (16, 12, 12, 12, 1, 1, 1, 1, 1, 1, 1, 1),
               'coords': ((2.094965350070438, -0.6820312883655302, 0.41738812543556636),
                          (-0.17540789, 0.11818414, 0.5118097600000001),
                          (0.9251116997351838, -0.4681034307777509, -0.36086827472356287),
                          (-1.45486974, 0.34772573, -0.27221056),
                          (-0.37104416020111164, -0.5529098320998265, 1.3566465677436679),
                          (0.1653809158507713, 1.063511209038263, 0.9506975804596753),
                          (0.6185466335892884, -1.4314060698728557, -0.7802315547182584),
                          (1.176986440026325, 0.20190992061504034, -1.1892406328211544),
                          (-2.22790196, 0.76917222, 0.37791757),
                          (-1.8347639, -0.59150616, -0.68674647),
                          (-1.28838516, 1.04591267, -1.0987324),
                          (2.371381703321999, 0.17954058897321318, 0.7735703496393789))}
        cls.job_1 = CFourAdapter(execution_type='queue',
                                 job_type='sp',
                                 level=Level(method='CCSD(T)', basis='cc-pVTZ'),
                                 project='test',
                                 project_directory=os.path.join(cls.scratch_dir, 'test_CFourAdapter'),
                                 species=[ARCSpecies(label='spc1', xyz=xyz)],
                                 testing=True,
                                 )
        cls.job_1.cpu_cores = 48
        cls.job_1.submit_script_memory = None

    def test_set_cpu_and_mem(self):
        """Test assigning number of cpu's and memory"""
        self.job_1.set_cpu_and_mem()
        self.assertEqual(self.job_1.cpu_cores, 48)

    def test_set_input_file_memory(self):
        """Test setting the input_file_memory argument"""
        self.job_1.set_cpu_and_mem()
        expected_memory = math.ceil(14 * 128 * 1e6 / 48)
        self.assertEqual(self.job_1.input_file_memory, expected_memory)

    def test_write_input_file(self):
        """Test writing Gaussian input files"""
        self.job_1.write_input_file()
        with open(os.path.join(self.job_1.local_path, input_filenames[self.job_1.job_adapter]), 'r') as f:
            content_1 = f.read()
        job_1_expected_input_file = f"""spc1
  O
  C       1      R1
  C       2      R2       1      A1
  C       3      R3       2      A2       1      D1
  H       3      R4       2      A3       1      D2
  H       3      R4       2      A4       1      D3
  H       2      R5       1      A5       6      D4
  H       2      R6       1      A6       7      D5
  H       4      R5       3      A7       2      D6
  H       4      R7       3      A8       2      D7
  H       4      R7       3      A9       2      D8
  H       1      R8       2     A10      11      D9

A10=107.5288
A1=109.8271
A2=111.8117
A3=109.5737
A4=109.6858
A5=107.9325
A6=108.4861
A7=110.2883
A8=110.9984
A9=110.9906
D1=180.7705
D2=302.8492
D3=58.7520
D4=214.7896
D5=242.9170
D6=180.0149
D7=60.2689
D8=299.7638
D9=341.0522
R1=1.4213
R2=1.5220
R3=1.5180
R4=1.0965
R5=1.0945
R6=1.0948
R7=1.0947
R8=0.9724

*CFOUR(CALC=ccsd(t),BASIS=cc-pvtz,CHARGE=0,MULTIPLICITY=1,MEMORY_SIZE={self.job_1.input_file_memory}
)


"""
        self.assertEqual(content_1, job_1_expected_input_file)

    def test_a_scan_point_without_optimization_is_a_single_point(self):
        """The input of a scan point is that of a single point at the geometry of the job, not of the species."""
        species = ARCSpecies(label='HOOH', xyz="""H       0.86000   -0.03000    0.62000
                                                  O       0.10000    0.00000    0.00000
                                                  O      -1.10000    0.00000    0.00000
                                                  H      -1.30000    0.94000    0.00000""")
        xyz = modify_coords(coords=species.get_xyz(), indices=[0, 1, 2, 3], new_value=60.0,
                            modification_type='groups', mol=species.mol)
        contents = list()
        for job_type in ('directed_scan', 'sp'):
            job = CFourAdapter(execution_type='queue', job_type=job_type, project='test', testing=True,
                               level=Level(method='CCSD(T)', basis='cc-pVTZ'),
                               project_directory=os.path.join(self.scratch_dir, f'test_scan_point_{job_type}'),
                               directed_scan_type='brute_force_sp', torsions=[[0, 1, 2, 3]], dihedrals=[60.0],
                               species=[species], xyz=xyz)
            job.write_input_file()
            with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
                contents.append(f.read())
        dihedrals = [float(value) for value in re.findall(r'^D\d+=(.+)$', contents[0], flags=re.MULTILINE)]
        self.assertEqual(len(dihedrals), 1)
        self.assertAlmostEqual(dihedrals[0], 60.0, delta=0.1)
        self.assertNotIn('METHOD=', contents[0])
        self.assertEqual(contents[0], contents[1])

    def test_set_files(self):
        """Test setting files"""
        job_1_files_to_upload = [{'file_name': 'submit.sub',
                                  'local': os.path.join(self.job_1.local_path, 'submit.sub'),
                                  'remote': os.path.join(self.job_1.remote_path, 'submit.sub'),
                                  'source': 'path',
                                  'make_x': False},
                                 {'file_name': 'ZMAT',
                                  'local': os.path.join(self.job_1.local_path, input_filenames[self.job_1.job_adapter]),
                                  'remote': os.path.join(self.job_1.remote_path, input_filenames[self.job_1.job_adapter]),
                                  'source': 'path',
                                  'make_x': False},
                                 ]
        job_1_files_to_download = [{'file_name': 'output.out',
                                    'local': os.path.join(self.job_1.local_path, output_filenames[self.job_1.job_adapter]),
                                    'remote': os.path.join(self.job_1.remote_path, output_filenames[self.job_1.job_adapter]),
                                    'source': 'path',
                                    'make_x': False}]
        self.assertEqual(self.job_1.files_to_upload, job_1_files_to_upload)
        self.assertEqual(self.job_1.files_to_download, job_1_files_to_download)


class TestCFourQueueSubmissionSharesAConnection(unittest.TestCase):
    """CFour overrides execute_queue(), so it needs the shared borrow path of its own accord."""

    @staticmethod
    def _adapter(server):
        """
        A stand-in carrying only what ``execute_queue()`` reads, with the borrow path mocked.

        A real adapter is not built here because constructing one runs the whole adapter
        initialization for a test about which connection the submission uses. Naming the
        attributes explicitly also states what ``execute_queue()`` is allowed to touch, so a
        method that starts reading something else fails here rather than passing on a mock
        that answers to anything.
        """
        return SimpleNamespace(server=server,
                               remote_path='/remote/job',
                               local_path='/local/job',
                               job_status=['initializing', {'status': 'initializing'}],
                               job_id=0,
                               _log_job_execution=lambda: None,
                               _open_or_borrow_ssh=MagicMock())

    def test_a_remote_submission_borrows_its_connection(self):
        """Submitting used to open a second connection right after the upload used one."""
        adapter = self._adapter('zeus')
        ssh = MagicMock()
        ssh.submit_job.return_value = ('running', 4242)
        adapter._open_or_borrow_ssh.return_value.__enter__.return_value = ssh
        CFourAdapter.execute_queue(adapter)
        adapter._open_or_borrow_ssh.assert_called_once()
        ssh.submit_job.assert_called_once_with(remote_path='/remote/job')
        self.assertEqual((adapter.job_status[0], adapter.job_id), ('running', 4242))

    def test_the_borrowed_connection_is_released(self):
        adapter = self._adapter('zeus')
        adapter._open_or_borrow_ssh.return_value.__enter__.return_value.submit_job.return_value = \
            ('running', 1)
        CFourAdapter.execute_queue(adapter)
        adapter._open_or_borrow_ssh.return_value.__exit__.assert_called_once()

    def test_a_local_submission_opens_no_connection(self):
        """A local queue job is submitted with a local command and must not touch SSH."""
        adapter = self._adapter('local')
        with patch('arc.job.adapters.cfour.submit_job', return_value=('running', 9)) as submitted:
            CFourAdapter.execute_queue(adapter)
        adapter._open_or_borrow_ssh.assert_not_called()
        submitted.assert_called_once_with(path='/local/job')

    def test_a_restarted_retry_ignores_its_deleted_copy(self):
        for server in ('local', 'server2'):
            with self.subTest(server=server):
                adapter = self._adapter(server)
                adapter._submission_ignored_job_ids = ('90',)
                if server == 'local':
                    with patch('arc.job.adapters.cfour.submit_job', return_value=('running', '101')) as submit:
                        CFourAdapter.execute_queue(adapter)
                    submit.assert_called_once_with(path='/local/job', ignored_job_ids=('90',))
                else:
                    submit = adapter._open_or_borrow_ssh.return_value.__enter__.return_value.submit_job
                    submit.return_value = ('running', '101')
                    CFourAdapter.execute_queue(adapter)
                    submit.assert_called_once_with(remote_path='/remote/job', ignored_job_ids=('90',))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
