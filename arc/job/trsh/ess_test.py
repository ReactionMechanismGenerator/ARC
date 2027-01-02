#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.trsh.ess module
"""

import os
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

import arc.job.trsh as trsh
from arc.common import ARC_TESTING_PATH, save_yaml_file
from arc.exceptions import TrshError
from arc.imports import settings
from arc.job.adapters.gaussian import GaussianAdapter
from arc.level import Level
from arc.species import ARCSpecies

supported_ess = settings["supported_ess"]


def get_remedies(trsh_keyword):
    """
    Read the structured Gaussian remedies of a troubleshooting pass.
    """
    return trsh.GaussianRemedies.from_dict(trsh_keyword[trsh.REMEDIES_KEY])


class TestTrsh(unittest.TestCase):
    """
    Contains unit tests for the arc.job.trsh.ess module
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        path = os.path.join(ARC_TESTING_PATH, 'trsh')
        cls.base_path = {ess: os.path.join(path, ess) for ess in supported_ess}
        cls.server = "test_server"
        cls.job_name = "test_job"
        cls.job_id = "123"
        cls.servers = {
            "test_server": {
                "queue": {"short_queue": "1:00:00", "long_queue": "100:00:00"},
                " cluster_soft": "pbs",
            }
        }

    def test_determine_ess_status_orca_irc(self):
        """Test the status of ORCA IRC outputs"""
        def status_of(name, job_type='irc'):
            return trsh.determine_ess_status(output_path=os.path.join(ARC_TESTING_PATH, 'irc', name, 'input.log'),
                                             species_label='TS0', job_type=job_type, software='orca')

        for name in ['orca_hcn_irc_f', 'orca_hcn_irc_b', 'orca_ohh2_irc_f', 'orca_ohh2_irc_b',
                     'orca_hcn_irc_mp2_f', 'orca_hcn_irc_smd_f']:
            self.assertEqual(status_of(name)[0], 'done', msg=name)
        for job_type in ['irc', 'opt']:
            status, keywords, error, _ = status_of('orca_hcn_irc_maxiter', job_type=job_type)
            self.assertEqual(status, 'errored')
            self.assertEqual(keywords, ['IRC', 'MaxIter'])
            self.assertIn('maximum number of IRC iterations', error)
        status, keywords, _, _ = trsh.determine_ess_status(
            output_path=os.path.join(self.base_path['orca'], 'orca_successful_sp.log'),
            species_label='TS0', job_type='irc', software='orca')
        self.assertEqual((status, keywords), ('errored', ['IRC', 'NoPath']))
        status, keywords, _, _ = status_of('orca_hcn_irc_scf_failed')
        self.assertEqual(status, 'errored')
        self.assertNotIn('MaxIter', keywords)

    def test_determine_ess_status(self):
        """Test the determine_ess_status() function"""

        # Gaussian

        path = os.path.join(self.base_path["gaussian"], "converged.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="OH", job_type="opt"
        )
        self.assertEqual(status, "done")
        self.assertEqual(keywords, list())
        self.assertEqual(error, "")
        self.assertEqual(line, "")

        path = os.path.join(self.base_path["gaussian"], "l913.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="tst", job_type="composite"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["CCMaxCycles", "GL913"])
        self.assertIn("coupled-cluster amplitude equations did not converge", error)
        self.assertIn("Error termination via Lnk1e", line)
        self.assertIn("g09/l913.exe", line)

        path = os.path.join(self.base_path["gaussian"], "l301_checkfile.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="Zr2O4H", job_type="opt"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["CheckFile"])
        self.assertEqual(error, "No data on chk file.")
        self.assertIn("Error termination via Lnk1e", line)
        self.assertIn("g09/l301.exe", line)

        path = os.path.join(self.base_path["gaussian"], "l301.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="Zr2O4H", job_type="opt"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["GL301", "BasisSet"])
        self.assertEqual(
            error, "The basis set 6-311G is not appropriate for the this chemistry."
        )
        self.assertIn("Error termination via Lnk1e", line)
        self.assertIn("g16/l301.exe", line)

        path = os.path.join(self.base_path["gaussian"], "l401.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="Zr2O4H", job_type="opt"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["CheckFile"])
        self.assertEqual(error, "Basis set data is not on the checkpoint file.")
        self.assertIn("Error termination via Lnk1e", line)
        self.assertIn("g09/l401.exe", line)

        path = os.path.join(self.base_path["gaussian"], "l401_projection.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="Zr2O4H", job_type="opt"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["CheckFile"])
        self.assertNotIn("BasisSet", keywords)
        self.assertIn("projection from the old to the new basis set", error)
        self.assertIn("removing the checkfile", error)
        self.assertIn("g09/l401.exe", line)

        path = os.path.join(self.base_path["gaussian"], "l506_rohf_diagonalization.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="H2O", job_type="composite", software="gaussian"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["no_xqc", "GL506"])
        self.assertIn("link 506", error)
        self.assertIn("g16/l506.exe", line)

        path = os.path.join(self.base_path["gaussian"], "l9999.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="Zr2O4H", job_type="opt"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["Unconverged", "GL9999"])
        self.assertEqual(error, "Unconverged")
        self.assertIn("Error termination via Lnk1e", line)
        self.assertIn("g16/l9999.exe", line)

        path = os.path.join(self.base_path["gaussian"], "syntax.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="Zr2O4H", job_type="opt"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["Syntax"])
        self.assertEqual(
            error,
            "There was a syntax error in the Gaussian input file. Check your Gaussian input file "
            "template under arc/job/inputs.py. Alternatively, perhaps the level of theory is not "
            "supported by Gaussian in the specific format it was given.",
        )
        self.assertFalse(line)

        path = os.path.join(self.base_path["gaussian"], "maxsteps.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="Zr2O4H", job_type="opt"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["MaxOptCycles", "GL9999",])
        self.assertEqual(error, "Maximum optimization cycles reached.")
        self.assertIn("Number of steps exceeded", line)
        
        path = os.path.join(self.base_path["gaussian"], "inaccurate_quadrature.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="Zr2O4H", job_type="opt"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["InaccurateQuadrature", "GL502"])
        self.assertEqual(error, "Inaccurate quadrature in CalDSu")
        self.assertIn("Inaccurate quadrature in CalDSu", line)
        
        path = os.path.join(self.base_path["gaussian"], "l123_deltax.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="Zr2O4H", job_type="irc"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["DeltaX", "GL123"])
        self.assertEqual(error, 'Delta-x Convergence NOT Met')
        self.assertIn("Delta-x Convergence NOT Met", line)


        # QChem

        path = os.path.join(self.base_path["qchem"], "H2_opt.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="H2", job_type="opt"
        )
        self.assertEqual(status, "done")
        self.assertEqual(keywords, list())
        self.assertEqual(error, "")
        self.assertEqual(line, "")

        # Molpro

        path = os.path.join(self.base_path["molpro"], "unrecognized_basis_set.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="I", job_type="sp"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["BasisSet"])
        self.assertEqual(error, "Unrecognized basis set 6-311G**")
        self.assertIn(" ? Basis library exhausted", line)  # line includes '\n'

        # Orca

        # test detection of a successful job
        path = os.path.join(self.base_path["orca"], "orca_successful_sp.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "done")
        self.assertEqual(keywords, list())
        self.assertEqual(error, "")
        self.assertEqual(line, "")
        path = os.path.join(self.base_path["orca"], "O2_MRCI.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "done")
        self.assertEqual(keywords, list())
        self.assertEqual(error, "")
        self.assertEqual(line, "")

        # test detection of a successful job
        # notice that the log file in this example has a different format under the line
        # ***  Starting incremental Fock matrix formation  ***
        # compared to the above example. It is important to make sure that ARC's Orca trsh algorithm parse this
        # log file successfully
        path = os.path.join(self.base_path["orca"], "orca_successful_sp_scf.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "done")
        self.assertEqual(keywords, list())
        self.assertEqual(error, "")
        self.assertEqual(line, "")

        # test detection of a normally terminated Orca NEB-TS job.
        # NEB logs switch to SOSCF right after the
        # ***  Starting incremental Fock matrix formation  ***
        # line, so the first SCF iteration energy is several lines further down, past a separator line
        # that holds a single token. The SCF parser must skip such lines rather than fail on them.
        path = os.path.join(ARC_TESTING_PATH, "neb", "neb_res.out")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="tsg", software="orca"
        )
        self.assertEqual(status, "done")
        self.assertEqual(keywords, list())
        self.assertEqual(error, "")
        self.assertEqual(line, "")

        # test detection of SCF energy diverge issue
        path = os.path.join(self.base_path["orca"], "orca_scf_blow_up_error.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["SCF"])
        expected_error_msg = (
            "The SCF energy seems diverged during iterations. "
            "SCF energy after initial iteration is -1076.6615662471. "
            "SCF energy after final iteration is -20006124.68383977. "
            "The ratio between final and initial SCF energy is 18581.627979509627. "
            "This ratio is greater than the default threshold of 2. "
            "Please consider using alternative methods or larger basis sets."
        )
        self.assertEqual(error, expected_error_msg)
        self.assertIn("", line)

        # test detection of insufficient memory causes SCF failure
        path = os.path.join(self.base_path["orca"], "orca_scf_memory_error.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["SCF", "Memory"])
        expected_error_msg = (
            "Orca suggests to increase per cpu core memory to 789.0 MB."
        )
        self.assertEqual(error, expected_error_msg)
        self.assertEqual(" Error  (ORCA_SCF): Not enough memory available!", line)

        # test detection of insufficient memory causes MDCI failure
        path = os.path.join(self.base_path["orca"], "orca_mdci_memory_error.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["MDCI", "Memory"])
        expected_error_msg = (
            "Orca suggests to increase per cpu core memory to 10218 MB."
        )
        self.assertEqual(error, expected_error_msg)
        self.assertIn("Please increase MaxCore", line)

        # test detection of too many cpu cores causes MDCI failure
        path = os.path.join(self.base_path["orca"], "orca_too_many_cores.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["MDCI", "cpu"])
        expected_error_msg = (
            "Orca cannot utilize cpu cores more than electron pairs in a molecule. "
            "The maximum number of cpu cores can be used for this job is 10."
        )
        self.assertEqual(error, expected_error_msg)
        self.assertIn("parallel calculation exceeds", line)

        # test detection of generic GTOInt failure
        path = os.path.join(self.base_path["orca"], "orca_GTOInt_error.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["GTOInt", "Memory"])
        expected_error_msg = "GTOInt error in Orca. Assuming memory allocation error."
        self.assertEqual(error, expected_error_msg)
        self.assertIn("ORCA finished by error termination in GTOInt", line)

        # test detection of generic MDCI failure
        path = os.path.join(self.base_path["orca"], "orca_mdci_error.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["MDCI", "Memory"])
        expected_error_msg = "MDCI error in Orca. Assuming memory allocation error."
        self.assertEqual(error, expected_error_msg)
        self.assertIn("ORCA finished by error termination in MDCI", line)

        # test detection of generic MDCI failure in Orca version 4.2.x log files
        path = os.path.join(self.base_path["orca"], "orca_mdci_error_2.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["MDCI", "Memory"])
        expected_error_msg = "MDCI error in Orca. Assuming memory allocation error."
        self.assertEqual(error, expected_error_msg)
        self.assertIn("ORCA finished by error termination in MDCI", line)

        # test detection of MDCI failure in Orca version 4.1.x log files (no memory/cpu suggestions compared to 4.2.x)
        path = os.path.join(self.base_path["orca"], "orca_mdci_error_3.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["MDCI", "cpu"])
        expected_error_msg = (
            "Orca cannot utilize cpu cores more than electron pairs in a molecule. ARC will "
            "estimate the number of cpu cores needed based on the number of heavy atoms in the "
            "molecule."
        )
        self.assertEqual(error, expected_error_msg)
        self.assertIn(
            "Number of processes in parallel calculation exceeds number of pairs", line
        )

        # test detection of multiplicty and charge combination error
        path = os.path.join(self.base_path["orca"], "orca_multiplicity_error.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["Input"])
        expected_error_msg = (
            "The multiplicity and charge combination for species test are wrong."
        )
        self.assertEqual(error, expected_error_msg)
        self.assertIn("Error : multiplicity", line)

        # test detection of input keyword error
        path = os.path.join(self.base_path["orca"], "orca_input_error.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["Syntax"])
        expected_error_msg = (
            "There was keyword syntax error in the Orca input file. In particular, keywords "
            "XTB1 can either be duplicated or illegal. Please check your Orca "
            "input file template under arc/job/inputs.py. Alternatively, perhaps the level of "
            "theory or the job option is not supported by Orca in the format it was given."
        )
        self.assertEqual(error, expected_error_msg)
        self.assertIn("XTB1", line)

        # test detection of basis set error (e.g., input contains elements not supported by specified basis)
        path = os.path.join(self.base_path["orca"], "orca_basis_error.log")
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["Basis"])
        expected_error_msg = (
            "There was a basis set error in the Orca input file. In particular, basis for atom type "
            "Br is missing. Please check if specified basis set supports this atom."
        )
        self.assertEqual(error, expected_error_msg)
        self.assertIn("There are no CABS", line)

        # test detection of wavefunction convergence failure
        path = os.path.join(
            self.base_path["orca"], "orca_wavefunction_not_converge_error.log"
        )
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="test", job_type="sp", software="orca"
        )
        self.assertEqual(status, "errored")
        self.assertEqual(keywords, ["Convergence"])
        expected_error_msg = (
            "Specified wavefunction method is not converged. Please restart calculation with larger "
            "max iterations or with different convergence flags."
        )
        self.assertEqual(error, expected_error_msg)
        self.assertIn("This wavefunction IS NOT FULLY CONVERGED!", line)

    def test_determine_ess_status_orca_scf_energies_unavailable(self):
        """
        Test that determine_ess_status() reports 'done' for a normally terminated Orca job whose SCF
        block cannot be mined for the initial/final energy pair used by the divergence heuristic.

        The heuristic needs BOTH energies; whenever either is missing there is nothing to compare and
        a normally terminated job must simply be reported as done (never raise).

        Both fixtures are real Orca NEB output (arc/testing/neb/neb_res.out) truncated at a point that
        leaves the SCF block incomplete, so they carry genuine Orca formatting rather than a
        hand-written approximation. Each pins a different half of the fix:

        - neb_scf_no_iteration_line.out keeps the incremental-Fock marker, the SOSCF header and the
          column header but no numeric iteration row. It exercises the forward scan, which must run
          off the end of the file without ever assigning an initial energy instead of indexing past
          a one-token separator line.
        - neb_scf_no_total_energy.out keeps a parseable iteration row but stops before the
          'TOTAL SCF ENERGY' block, so the initial energy is assigned while the final one is not.
          Before the guard required both energies this read an unassigned local and raised
          UnboundLocalError out of determine_ess_status, which no caller catches.
        """
        for file_name in ('neb_scf_no_iteration_line.out', 'neb_scf_no_total_energy.out'):
            path = os.path.join(ARC_TESTING_PATH, 'neb', file_name)
            status, keywords, error, line = trsh.determine_ess_status(
                output_path=path, species_label="test", job_type="sp", software="orca"
            )
            self.assertEqual(status, "done", msg=f'for {file_name}')
            self.assertEqual(keywords, list(), msg=f'for {file_name}')
            self.assertEqual(error, "", msg=f'for {file_name}')
            self.assertEqual(line, "", msg=f'for {file_name}')

    def test_determine_ess_status_of_a_missing_output_file(self):
        """Test that an output file that does not exist is errored with the NoOutput keyword"""
        path = os.path.join(ARC_TESTING_PATH, 'trsh', 'no_such_output_file.log')
        self.assertFalse(os.path.isfile(path))
        status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='test',
                                                                  job_type='opt', software='gaussian')
        self.assertEqual((status, keywords, error, line), ('errored', ['NoOutput'], 'Log file is missing', ''))

    def test_determine_ess_status_orca_f12_uhf(self):
        """Test that Orca's rejection of a non-RI F12-CC method on a UHF reference is classified as F12_UHF"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        path = os.path.join(tmp_dir, 'orca_f12_uhf.log')
        with open(path, 'w') as f:
            f.write(''.join(f' line {i}\n' for i in range(10)))
            f.write(' F12-CC method not implemented for UHF references\n')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='test',
                                                                  job_type='sp', software='orca')
        self.assertEqual(status, 'errored')
        self.assertEqual(keywords, ['F12_UHF'])
        self.assertIn('/RI', error)

    def test_trsh_ess_job_orca_f12_uhf_appends_ri_once(self):
        """Test that an F12_UHF failure retries with /RI appended to the method, and is refused when it recurs"""
        job_status = {'keywords': ['F12_UHF'], 'error': 'ORCA does not support non-RI F12-CC methods on UHF '
                                                         'references. Retrying with /RI appended to the method.'}
        level = Level(method='ccsd(t)-f12', basis='cc-pvdz-f12', auxiliary_basis='aug-cc-pvtz/c',
                      cabs='cc-pvdz-f12-cabs')
        output = trsh.trsh_ess_job(label='OH', level_of_theory=level, server='server1', job_status=job_status,
                                   job_type='sp', software='orca', fine=False, memory_gb=16, num_heavy_atoms=1,
                                   cpu_cores=8, ess_trsh_methods=list())
        ess_trsh_methods, level_of_theory, couldnt_trsh = output[1], output[3], output[11]
        self.assertFalse(couldnt_trsh)
        self.assertIn('f12_ri', ess_trsh_methods)
        self.assertEqual(level_of_theory.method, 'ccsd(t)-f12/ri')
        self.assertEqual(level.method, 'ccsd(t)-f12')
        output = trsh.trsh_ess_job(label='OH', level_of_theory=level_of_theory, server='server1',
                                   job_status=job_status, job_type='sp', software='orca', fine=False, memory_gb=16,
                                   num_heavy_atoms=1, cpu_cores=8, ess_trsh_methods=ess_trsh_methods)
        self.assertTrue(output[11])

    def test_trsh_ess_job(self):
        """Test the trsh_ess_job() function"""

        # Test Gaussian
        label = 'ethanol'
        level_of_theory = {'method': 'ccsd', 'basis': 'vdz'}
        server = 'server1'
        job_type = 'opt'
        software = 'gaussian'
        fine = False
        memory_gb = 16
        num_heavy_atoms = 2
        ess_trsh_methods = ['change_node', 'int=(Acc2E=14)']
        cpu_cores = 8

        # Gaussian: test 1
        job_status = {'keywords': ['CheckFile']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)

        self.assertTrue(remove_checkfile)
        self.assertEqual(software, 'gaussian')
        self.assertEqual(memory, 16)
        self.assertFalse(couldnt_trsh)

        # Gaussian: test 2
        job_status = {'keywords': ['InternalCoordinateError', 'NoSymm']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)

        self.assertTrue(remove_checkfile)
        self.assertEqual(ess_trsh_methods, ['change_node', 'int=(Acc2E=14)', 'checkfile=None', 'cartesian', 'NoSymm'])
        self.assertEqual(get_remedies(trsh_keyword),
                         trsh.GaussianRemedies(opt=('cartesian',), two_electron_accuracy=14, nosymm=True))

        # Gaussian: test 3
        job_status = {'keywords': ['SCF', 'GL502', 'NoSymm']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)

        self.assertTrue(remove_checkfile)
        self.assertIn('scf=(qc)', ess_trsh_methods)
        self.assertEqual(get_remedies(trsh_keyword).scf, ('qc',))
        self.assertFalse(any('MaxCycle' in method for method in ess_trsh_methods))
        self.assertFalse(any('MaxCycle' in option for option in get_remedies(trsh_keyword).scf))
        self.assertFalse(couldnt_trsh)

        # Gaussian: test 5
        job_status = {'keywords': ['DiskSpace']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)

        self.assertTrue(couldnt_trsh)
        self.assertIn('Error: Could not troubleshoot opt for ethanol! The job ran out of disc space on server1; ', output_errors)

        # Gaussian: test 6
        job_status = {'keywords': ['Memory', 'max_total_job_memory'],
                      'error': 'Memory allocation failed (did you ask for too much?)'}
        capped_memory_gb = settings['default_job_settings']['job_max_server_node_memory_allocation'] * \
            settings['servers']['server2']['memory']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, 'server2', job_status,
                                                                       job_type, software, fine, capped_memory_gb,
                                                                       num_heavy_atoms, cpu_cores, [])

        self.assertTrue(couldnt_trsh)
        self.assertEqual(memory, capped_memory_gb)
        self.assertIn('Use a higher-memory node or lower the job cost', output_errors[0])

        # Gaussian: test 7 - part 1
        job_status = {'keywords': ['SCF', 'GL502', 'NoSymm']}
        ess_trsh_methods = ['scf=(NoDIIS)', 'int=(Acc2E=14)', 'checkfile=None', 'scf=(qc)', 'NoSymm',
                            'scf=(CDIIS,NDamp=30)', 'guess=INDO', 'scf=(Fermi)', 'scf=(Noincfock)', 'scf=(NoVarAcc)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertTrue(couldnt_trsh)
        self.assertTrue(any('Tried troubleshooting' in e for e in output_errors))
        self.assertTrue(any('with the following methods' in e for e in output_errors))
        self.assertTrue(any('all_attempted' in e for e in output_errors))
        self.assertTrue(all('trsh_attempt' not in e for e in output_errors))

        # Gaussian: test 7 - part 2
        job_status = {'keywords': ['MaxOptCycles', 'GL9999']}
        ess_trsh_methods = ['trsh_attempt',
                            'int=(Acc2E=14)', 'opt=(maxcycle=200)',
                            'trsh_attempt', 'opt=(recalcfc=5)',
                            'trsh_attempt', 'opt=(calcall)',
                            'trsh_attempt']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertTrue(couldnt_trsh)
        e = output_errors[-1]
        self.assertIn('Tried troubleshooting 4 time(s)', e)
        self.assertNotIn('trsh_attempt', e)
        for opt in ("opt=(maxcycle=200)", "opt=(recalcfc=5)", "opt=(calcall)"):
            self.assertIn(opt, e)
        self.assertIn('all_attempted', e)

        # Gaussian: test 8
        job_status = {'keywords': ['MaxOptCycles', 'GL9999','SCF']}
        ess_trsh_methods = ['int=(Acc2E=14)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('opt=(maxcycle=200)', ess_trsh_methods)

        # Gaussian: test 9 - part 1
        # 'InaccurateQuadrature', 'GL502'
        job_status = {'keywords': ['InaccurateQuadrature', 'GL502']}
        ess_trsh_methods = ['int=(Acc2E=14)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('int=(Acc2E=14)', ess_trsh_methods)
        self.assertIn('int=grid=300590', ess_trsh_methods)
        
        # Gaussian: test 9 - part 2
        # 'InaccurateQuadrature', 'GL502'
        job_status = {'keywords': ['InaccurateQuadrature', 'GL502']}
        ess_trsh_methods = ['int=(Acc2E=14)', 'int=grid=300590']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('int=(Acc2E=14)', ess_trsh_methods)
        self.assertIn('int=grid=300590', ess_trsh_methods)
        self.assertIn('scf=(NoVarAcc)', ess_trsh_methods)
        
        # Gaussian: test 9 - part 3
        # 'InaccurateQuadrature', 'GL502'
        job_status = {'keywords': ['InaccurateQuadrature', 'GL502']}
        ess_trsh_methods = ['int=(Acc2E=14)', 'int=grid=300590', 'scf=(NoVarAcc)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('int=(Acc2E=14)', ess_trsh_methods)
        self.assertIn('int=grid=300590', ess_trsh_methods)
        self.assertIn('scf=(NoVarAcc)', ess_trsh_methods)
        self.assertIn('guess=INDO', ess_trsh_methods)
        
        level_of_theory = {'method': 'ccsd', 'basis': 'vdz'}
        job_status = {'keywords': ['MaxOptCycles', 'GL9999']}
        ess_trsh_methods = ['int=(Acc2E=14)', 'opt=(maxcycle=200)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    'opt', software, False, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertTrue(couldnt_trsh)
        self.assertIn('all_attempted', ess_trsh_methods)
        self.assertNotIn('opt=(recalcfc=5)', ess_trsh_methods)
        self.assertNotIn('opt=(calcall)', ess_trsh_methods)
        remedies = trsh.GaussianRemedies.from_dict(trsh_keyword[trsh.REMEDIES_KEY])
        self.assertFalse(any('recalcfc' in option or 'calcall' in option for option in remedies.opt))
        ess_trsh_methods = ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(recalcfc=5)', 'opt=(calcall)']
        trsh_keyword = trsh.trsh_ess_job(label, {'method': 'ccsd', 'basis': 'vdz'}, server, job_status, 'opt', software,
                                         False, memory_gb, num_heavy_atoms, cpu_cores, ess_trsh_methods)[7]
        remedies = trsh.GaussianRemedies.from_dict(trsh_keyword[trsh.REMEDIES_KEY])
        self.assertFalse(any('recalcfc' in option or 'calcall' in option for option in remedies.opt))

        level_of_theory = {'method': 'wb97xd', 'basis': 'def2tzvp'}

        # Gaussian: test 10 - part 1
        # 'MaxOptCycles', 'GL9999'
        # Adding maxcycle=200 to opt
        job_status = {'keywords': ['MaxOptCycles', 'GL9999']}
        ess_trsh_methods = ['int=(Acc2E=14)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('opt=(maxcycle=200)', ess_trsh_methods)
        
        # Gaussian: test 10 - part 2
        job_status = {'keywords': ['MaxOptCycles', 'GL9999']}
        ess_trsh_methods = ['int=(Acc2E=14)', 'opt=(maxcycle=200)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('opt=(recalcfc=5)', ess_trsh_methods)
        self.assertNotIn('opt=(RFO)', ess_trsh_methods)
        self.assertEqual(get_remedies(trsh_keyword).opt, ('maxcycle=200', 'recalcfc=5'))

        # Gaussian: test 10 - part 3
        job_status = {'keywords': ['MaxOptCycles', 'GL9999']}
        ess_trsh_methods = ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(recalcfc=5)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('opt=(calcall)', ess_trsh_methods)
        self.assertEqual(get_remedies(trsh_keyword).opt, ('calcall', 'maxcycle=200'))

        # Gaussian: test 10 - part 4
        job_status = {'keywords': ['MaxOptCycles', 'GL9999']}
        ess_trsh_methods = ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(recalcfc=5)', 'opt=(calcall)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertIn('all_attempted', ess_trsh_methods)
        self.assertTrue(couldnt_trsh)

        # Gaussian: test 10 - part 1
        # 'GL123', 'DeltaX'
        # Adding maxcycle=200 to irc
        job_status = {'keywords': ['GL123', 'DeltaX']}
        ess_trsh_methods = ['int=(Acc2E=14)']
        job_type = 'irc'
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('irc=(maxcycle=200)', ess_trsh_methods)
        self.assertEqual(get_remedies(trsh_keyword).irc, ('maxcycle=200',))
        
        # Gaussian: test 10 - part 2
        # 'GL123', 'DeltaX'
        # Changing algorithm
        job_status = {'keywords': ['GL123', 'DeltaX']}
        ess_trsh_methods = ['int=(Acc2E=14)', 'irc=(maxcycle=200)']
        job_type = 'irc'
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('irc=(maxcycle=200)', ess_trsh_methods)
        self.assertIn('irc=(LQA)', ess_trsh_methods)
        self.assertEqual(get_remedies(trsh_keyword).irc, ('LQA', 'maxcycle=200'))
        
        # Gaussian: test 11
        job_status = {'keywords': ['NegEigenvalues', 'GL9999'], 'error': 'Wrong number of Negative eigenvalues'}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    'opt', software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ['int=(Acc2E=14)'])
        self.assertTrue(couldnt_trsh)
        self.assertNotIn('opt=(noeigen)', ess_trsh_methods)
        self.assertTrue(any('non-retryable "NegEigenvalues"' in e for e in output_errors))

        level_of_theory = {'method': 'ccsd', 'basis': 'vdz'}

        # Test Q-Chem
        software = "qchem"
        ess_trsh_methods = ["change_node"]
        job_status = {"keywords": ["MaxOptCycles", "Unconverged"]}
        # Q-Chem: test 1
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertIn('geom_opt_max_cycles=200', ess_trsh_methods)
        self.assertEqual(trsh_keyword, {trsh.REMEDIES_KEY: {'software': 'qchem', 'geom_opt_max_cycles': 200}})
        self.assertEqual(shift, '')

        # Q-Chem: test 2
        job_status = {'keywords': ['SCF']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertIn('scf_algorithm=DIIS_GDM', ess_trsh_methods)
        self.assertEqual(trsh_keyword, {trsh.REMEDIES_KEY: {'software': 'qchem', 'geom_opt_max_cycles': 200,
                                                            'scf_algorithm': 'DIIS_GDM', 'max_scf_cycles': 200}})
        self.assertEqual(shift, '')

        job_status = {'keywords': ['MaxOptCycles']}
        output_errors, ess_trsh_methods_3, *_, trsh_keyword, memory, shift, cpu_cores, couldnt_trsh = \
            trsh.trsh_ess_job(label, level_of_theory, server, job_status, 'opt', software, fine, memory_gb,
                              num_heavy_atoms, cpu_cores, list(), job_args={'keyword': {'a': 'GEOM_OPT_MAX_CYCLES 80'}},
                              has_constraints=True)
        self.assertTrue(couldnt_trsh)
        self.assertEqual(ess_trsh_methods_3, list())
        output_errors, ess_trsh_methods_3, *_, trsh_keyword, memory, shift, cpu_cores, couldnt_trsh = \
            trsh.trsh_ess_job(label, level_of_theory, server, job_status, 'opt', software, fine, memory_gb,
                              num_heavy_atoms, cpu_cores, list())
        self.assertFalse(couldnt_trsh)
        self.assertEqual(ess_trsh_methods_3, ['geom_opt_max_cycles=200'])

        # Test Molpro
        software = "molpro"

        # Molpro: test
        path = os.path.join(self.base_path["molpro"], "insufficient_memory.out")
        label = "TS"
        level_of_theory = {"method": "mrci", "basis": "aug-cc-pV(T+d)Z"}
        server = "server1"
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label="TS", job_type="sp"
        )
        job_status = {"keywords": keywords, "error": error}
        job_type = "sp"
        fine = True
        memory_gb = 32.0
        cpu_cores = 8
        ess_trsh_methods = ['change_node']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertTrue(couldnt_trsh)
        self.assertEqual(ess_trsh_methods, ['change_node'])
        self.assertEqual(trsh_keyword, '')
        self.assertEqual(memory, 32.0)

        path = os.path.join(self.base_path['molpro'], 'insufficient_memory_2.out')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='TS', job_type='sp')
        job_status = {'keywords': keywords, 'error': error}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, 8, ess_trsh_methods)
        self.assertIn('molpro_stack_mw=400', ess_trsh_methods)
        self.assertEqual(trsh_keyword, {trsh.REMEDIES_KEY: {'software': 'molpro', 'memory_mw_per_process': 400}})
        self.assertEqual(cpu_cores, 6)
        self.assertEqual(memory, 32.0)
        self.assertLessEqual(trsh.molpro_job_memory_gb(400, 6), memory)

        path = os.path.join(self.base_path['molpro'], 'insufficient_memory_3.out')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path,
                                                                  species_label='TS',
                                                                  job_type='sp')
        job_status = {'keywords': keywords, 'error': error}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, 8, ess_trsh_methods)
        self.assertIn('molpro_stack_mw=1200', ess_trsh_methods)
        self.assertEqual(trsh_keyword, {trsh.REMEDIES_KEY: {'software': 'molpro', 'memory_mw_per_process': 1200}})
        self.assertEqual(cpu_cores, 2)
        self.assertEqual(memory, 32.0)
        self.assertLessEqual(trsh.molpro_job_memory_gb(1200, 2), memory)

        job_status = {'keywords': ['HFUnconverged'], 'error': 'Unconverged in rhf'}
        ess_trsh_methods = list()
        trsh_keyword, trsh_memory, shift = trsh.trsh_ess_job(label, level_of_theory, server, job_status, job_type,
                                                             software, fine, memory_gb, num_heavy_atoms, cpu_cores,
                                                             ess_trsh_methods)[7:10]
        self.assertEqual(ess_trsh_methods, ['hf_shift'])
        self.assertEqual(trsh_keyword, {trsh.REMEDIES_KEY: {'software': 'molpro', 'shift_closed': -1.0,
                                                            'shift_open': -0.5}})
        self.assertEqual(trsh_memory, memory_gb)
        self.assertEqual(shift, '')

        # Test Orca
        # Orca: test 1
        # Test troubleshooting insufficient memory issue
        # Keep total memory fixed and reduce cpu cores so %%maxcore increases
        label = 'test'
        level_of_theory = {'method': 'dlpno-ccsd(T)'}
        server = 'server1'
        job_type = 'sp'
        software = 'orca'
        fine = True
        memory_gb = 250
        cpu_cores = 32
        num_heavy_atoms = 20
        ess_trsh_methods = ['memory']
        path = os.path.join(self.base_path['orca'], 'orca_mdci_memory_error.log')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='TS', job_type='sp',
                                                                  software=software)
        job_status = {'keywords': keywords, 'error': error}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertIn('memory', ess_trsh_methods)
        self.assertEqual(cpu_cores, 24)
        self.assertAlmostEqual(memory, 250)

        # Orca: test 2
        # Test troubleshooting insufficient memory issue
        # Automatically reduce cpu cores to ensure enough memory per core when maximum available memory is limited
        label = 'test'
        level_of_theory = {'method': 'dlpno-ccsd(T)'}
        server = 'server1'
        job_type = 'sp'
        software = 'orca'
        fine = True
        memory_gb = 250
        cpu_cores = 32
        num_heavy_atoms = 20
        ess_trsh_methods = ['memory']
        path = os.path.join(self.base_path['orca'], 'orca_mdci_memory_error.log')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='TS', job_type='sp',
                                                                  software=software)
        keywords.append('max_total_job_memory')
        job_status = {'keywords': keywords, 'error': error}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertIn('memory', ess_trsh_methods)
        self.assertEqual(cpu_cores, 24)
        self.assertAlmostEqual(memory, 250)

        # Orca: test 3
        # Test troubleshooting insufficient memory issue
        # Stop troubleshooting when ARC determined there is not enough computational resource to accomplish the job
        label = 'test'
        level_of_theory = {'method': 'dlpno-ccsd(T)'}
        server = 'server1'
        job_type = 'sp'
        software = 'orca'
        fine = True
        memory_gb = 1
        cpu_cores = 32
        num_heavy_atoms = 20
        ess_trsh_methods = ['memory']
        path = os.path.join(self.base_path['orca'], 'orca_mdci_memory_error.log')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='TS', job_type='sp',
                                                                  software=software)
        keywords.append('max_total_job_memory')
        job_status = {'keywords': keywords, 'error': error}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertIn('memory', ess_trsh_methods)
        self.assertEqual(couldnt_trsh, True)
        self.assertLess(cpu_cores, 1)  # can't really run job with less than 1 cpu ^o^

        # Orca: test 4
        # Test troubleshooting a capped-memory boundary where 1 cpu core is still viable
        label = 'test'
        level_of_theory = {'method': 'dlpno-ccsd(T)'}
        server = 'server1'
        job_type = 'sp'
        software = 'orca'
        fine = True
        memory_gb = 10
        cpu_cores = 2
        num_heavy_atoms = 2
        ess_trsh_methods = ['memory']
        job_status = {'keywords': ['MDCI', 'Memory', 'max_total_job_memory'],
                      'error': 'Orca suggests to increase per cpu core memory to 10000 MB.'}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertEqual(couldnt_trsh, False)
        self.assertEqual(cpu_cores, 1)
        self.assertEqual(memory, 10)

        # Orca: test 5
        # Test troubleshooting too many cpu cores
        # Automatically reduce cpu cores
        label = 'test'
        level_of_theory = {'method': 'dlpno-ccsd(T)'}
        server = 'server1'
        job_type = 'sp'
        software = 'orca'
        fine = True
        memory_gb = 16
        cpu_cores = 16
        num_heavy_atoms = 1
        ess_trsh_methods = ['cpu']
        path = os.path.join(self.base_path['orca'], 'orca_too_many_cores.log')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='TS', job_type='sp',
                                                                  software=software)
        job_status = {'keywords': keywords, 'error': error}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertIn('cpu', ess_trsh_methods)
        self.assertEqual(cpu_cores, 10)

        # Orca: test 6
        # Test troubleshooting old Orca memory message without a numeric MaxCore suggestion
        label = 'test'
        level_of_theory = {'method': 'dlpno-ccsd(T)'}
        server = 'server1'
        job_type = 'sp'
        software = 'orca'
        fine = True
        memory_gb = 16
        cpu_cores = 8
        num_heavy_atoms = 2
        ess_trsh_methods = ['memory']
        job_status = {'keywords': ['MDCI', 'Memory'],
                      'error': 'Insufficient job memory.'}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertEqual(couldnt_trsh, False)
        self.assertEqual(cpu_cores, 6)
        self.assertEqual(memory, 16)

        # Orca: test 7
        # Test troubleshooting generic Orca memory errors without resubmitting identical resources
        label = 'test'
        level_of_theory = {'method': 'dlpno-ccsd(T)'}
        server = 'server1'
        job_type = 'sp'
        software = 'orca'
        fine = True
        memory_gb = 25
        cpu_cores = 8
        num_heavy_atoms = 2
        ess_trsh_methods = ['memory']
        job_status = {'keywords': ['MDCI', 'Memory'],
                      'error': 'Insufficient job memory.'}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertEqual(couldnt_trsh, False)
        self.assertEqual(cpu_cores, 6)
        self.assertEqual(memory, 25)

        # Orca: test 8
        # Test stepping from 2 cpu cores down to 1 for generic Orca memory errors
        label = 'test'
        level_of_theory = {'method': 'dlpno-ccsd(T)'}
        server = 'server1'
        job_type = 'sp'
        software = 'orca'
        fine = True
        memory_gb = 25
        cpu_cores = 2
        num_heavy_atoms = 2
        ess_trsh_methods = ['memory']
        job_status = {'keywords': ['MDCI', 'Memory'],
                      'error': 'Insufficient job memory.'}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertEqual(couldnt_trsh, False)
        self.assertEqual(cpu_cores, 1)
        self.assertEqual(memory, 25)

        # Orca: test 9
        # Test troubleshooting old Orca cpu-limit message without a numeric pair count
        label = 'test'
        level_of_theory = {'method': 'dlpno-ccsd(T)'}
        server = 'server1'
        job_type = 'sp'
        software = 'orca'
        fine = True
        memory_gb = 16
        cpu_cores = 16
        num_heavy_atoms = 2
        ess_trsh_methods = ['cpu']
        job_status = {'keywords': ['MDCI', 'cpu'],
                      'error': 'Orca cannot utilize cpu cores more than electron pairs in a molecule. ARC will '
                               'estimate the number of cpu cores needed based on the number of heavy atoms in the '
                               'molecule.'}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertEqual(cpu_cores, 10)

        # Orca: test 10
        # Test that DLPNO + monoatomic species raises TrshError
        label = 'H'
        level_of_theory = {'method': 'dlpno-ccsd(T)'}
        server = 'server1'
        job_type = 'sp'
        software = 'orca'
        fine = True
        memory_gb = 16
        cpu_cores = 12
        num_heavy_atoms = 0
        ess_trsh_methods = []
        job_status = {'keywords': ['MDCI', 'Memory'],
                      'error': 'MDCI error in Orca. Assuming memory allocation error.'}
        with self.assertRaises(TrshError):
            trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                              job_type, software, fine, memory_gb,
                              num_heavy_atoms, cpu_cores, ess_trsh_methods,
                              is_h=True, is_monoatomic=True)

    def test_a_job_that_finished_without_an_error_is_not_troubleshot(self):
        """Test that no remedy applies to a finished job without error keywords, whichever the ESS, with no error
        recorded and nothing resubmitted"""
        job_status = {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}
        for software, level in (('qchem', Level(method='b3lyp', basis='def2tzvp')),
                                ('orca', Level(method='b3lyp', basis='def2tzvp')),
                                ('molpro', Level(method='hf', basis='cc-pvdz')),
                                ('terachem', Level(method='b3lyp', basis='def2tzvp')),
                                ('gaussian', Level(method='b3lyp', basis='def2tzvp'))):
            with self.subTest(software=software):
                output_errors, ess_trsh_methods, _, _, _, _, _, trsh_keyword, memory, _, _, couldnt_trsh = \
                    trsh.trsh_ess_job(label='R1', level_of_theory=level, server='server1', job_status=job_status,
                                      job_type='freq', software=software, fine=False, memory_gb=14,
                                      num_heavy_atoms=9, cpu_cores=8, ess_trsh_methods=list())
                self.assertTrue(couldnt_trsh)
                self.assertEqual(output_errors, list())
                self.assertEqual(ess_trsh_methods, list())
                self.assertEqual(trsh_keyword, '')

    def test_the_orca_memory_remedy_keeps_the_job_memory_whatever_the_node_memory(self):
        """Test that the Orca memory remedy without a per-core requirement keeps the job memory and reduces the cpu
        cores, for a server with or without a memory key, without changing the servers dictionary"""
        job_status = {'status': 'errored', 'keywords': ['Memory'], 'error': 'ORCA memory error', 'line': ''}
        for node_memory in (None, 64, 128):
            server = {'cpus': 48, 'cluster_soft': 'PBS', 'un': 'user'}
            if node_memory is not None:
                server['memory'] = node_memory
            with self.subTest(node_memory=node_memory), patch.dict(settings['servers'], {'orca_test_server': server}):
                output = trsh.trsh_ess_job(label='R1', level_of_theory=Level(method='b3lyp', basis='def2tzvp'),
                                           server='orca_test_server', job_status=job_status, job_type='opt',
                                           software='orca', fine=False, memory_gb=40, num_heavy_atoms=20,
                                           cpu_cores=8, ess_trsh_methods=list())
                self.assertEqual(output[8], 40)
                self.assertEqual(output[10], 6)
                self.assertEqual('memory' in settings['servers']['orca_test_server'], node_memory is not None)

    def test_trsh_ess_job_terachem_trsh_attempt_only(self):
        """Isolate the terachem trsh_attempt-only case from Gaussian stateful flow."""
        label = 'ethanol'
        level_of_theory = {'method': 'ccsd', 'basis': 'vdz'}
        server = 'server1'
        job_type = 'opt'
        software = 'terachem'
        fine = False
        memory_gb = 16
        num_heavy_atoms = 2
        cpu_cores = 8
        job_status = {'keywords': []}
        ess_trsh_methods = ['trsh_attempt']

        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)

        self.assertTrue(couldnt_trsh)
        self.assertTrue(any('No applicable troubleshooting methods found' in out for out in output_errors))

    def test_determine_job_log_memory_issues(self):
        """Test the determine_job_log_memory_issues() function."""
        job_log_path_1 = os.path.join(ARC_TESTING_PATH, 'job_log', 'no_issues.log')
        keywords, error, line = trsh.determine_job_log_memory_issues(job_log=job_log_path_1)
        self.assertEqual(keywords, [])
        self.assertEqual(error, '')
        self.assertEqual(line, '')

        job_log_path_2 = os.path.join(ARC_TESTING_PATH, 'job_log', 'memory_exceeded.log')
        keywords, error, line = trsh.determine_job_log_memory_issues(job_log=job_log_path_2)
        self.assertEqual(keywords, ['Memory'])
        self.assertEqual(error, 'Insufficient job memory.')
        self.assertEqual(line, '\tMEMORY EXCEEDED\n')

        job_log_path_3 = os.path.join(ARC_TESTING_PATH, 'job_log', 'using_to_few.log')
        keywords, error, line = trsh.determine_job_log_memory_issues(job_log=job_log_path_3)
        self.assertEqual(keywords, ['Memory'])
        self.assertIn('Memory requested is too high, used only', error)
        self.assertEqual(line, '\tJob Is Wasting Memory using less than 20 percent of requested Memory\n')

        with open(job_log_path_3, 'r') as f:
            job_log_content = f.read()
        keywords, error, line = trsh.determine_job_log_memory_issues(job_log=job_log_content)
        self.assertEqual(keywords, ['Memory'])
        self.assertIn('Memory requested is too high, used only', error)
        self.assertEqual(line, '\tJob Is Wasting Memory using less than 20 percent of requested Memory')

    def test_determine_ess_status_of_a_yaml_output(self):
        """Test determining the status of an in-core adapter that reports results via YAML.

        These adapters write ARC's internal schema rather than a text log, so the per-software
        textual error signatures do not apply and the job's own ``success`` key is authoritative.
        """
        tmp_dir = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp_dir, 'output.yml')

            save_yaml_file(path=path, content={'schema_version': 1, 'adapter': 'pyscf',
                                               'success': True, 'sp': -397940.79})
            status, keywords, error, line = trsh.determine_ess_status(
                output_path=path, species_label='H2O2', job_type='opt', software='pyscf')
            self.assertEqual(status, 'done')
            self.assertEqual(keywords, list())
            self.assertEqual(error, '')

            save_yaml_file(path=path, content={'schema_version': 1, 'adapter': 'pyscf',
                                               'success': False, 'error': 'SCF did not converge'})
            status, keywords, error, line = trsh.determine_ess_status(
                output_path=path, species_label='H2O2', job_type='opt', software='pyscf')
            self.assertEqual(status, 'errored')
            self.assertEqual(error, 'SCF did not converge')

            # Adapters predating the ``success`` key (ase, torchani, openbabel) write an ``error``
            # key only on failure, so a missing ``success`` must not be read as a failure.
            save_yaml_file(path=path, content={'xyz': {'symbols': ('O', 'O')}, 'energy': -1.5})
            status, keywords, error, line = trsh.determine_ess_status(
                output_path=path, species_label='H2O2', job_type='opt', software='ase')
            self.assertEqual(status, 'done')
            self.assertEqual(error, '')

            save_yaml_file(path=path, content={'error': 'Optimization failed: boom'})
            status, keywords, error, line = trsh.determine_ess_status(
                output_path=path, species_label='H2O2', job_type='opt', software='ase')
            self.assertEqual(status, 'errored')
            self.assertEqual(error, 'Optimization failed: boom')
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_troubleshoot_ess_job_returns_the_result_trsh_ess_job_unpacks(self):
        """Test that troubleshoot_ess_job() and trsh_ess_job() give the same outcome"""
        job_status = {'keywords': ['MaxOptCycles', 'GL9999'], 'error': ''}
        kwargs = dict(label='ethanol', server=None, job_status=job_status, job_type='opt', software='gaussian',
                      fine=False, memory_gb=16, num_heavy_atoms=2, cpu_cores=8)
        level = {'method': 'wb97xd', 'basis': 'def2tzvp'}
        context = trsh.TrshContext(level_of_theory=Level(repr=level), ess_trsh_methods=['trsh_attempt'], **kwargs)
        result = trsh.troubleshoot_ess_job(context)
        legacy = trsh.trsh_ess_job(level_of_theory=level, ess_trsh_methods=['trsh_attempt'], **kwargs)
        self.assertIsInstance(result, trsh.TrshResult)
        self.assertIs(type(legacy), tuple)
        expected_methods = ['trsh_attempt', 'int=(Acc2E=14)', 'opt=(maxcycle=200)']
        for outcome in (tuple(result), legacy):
            self.assertEqual(len(outcome), 12)
            self.assertEqual(outcome[0], list())
            self.assertEqual(outcome[1], expected_methods)
            self.assertFalse(outcome[2])
            self.assertEqual(outcome[3].method, 'wb97xd')
            self.assertEqual(outcome[4:7], ('gaussian', 'opt', False))
            self.assertEqual(outcome[7], {trsh.REMEDIES_KEY: {'software': 'gaussian',
                                                              'opt': ['maxcycle=200'],
                                                              'opt_max_cycles': 200,
                                                              'two_electron_accuracy': 14}})
            self.assertEqual(outcome[8:12], (16, '', 8, False))
        self.assertEqual(result.ess_trsh_methods, expected_methods)
        self.assertIs(result.ess_trsh_methods, context.ess_trsh_methods)

    def test_trsh_conformer_isomorphism(self):
        """Test the trsh_conformer_isomorphism() function"""
        methods = list()
        self.assertEqual(trsh.trsh_conformer_isomorphism(software='gaussian', ess_trsh_methods=methods),
                         'wb97xd/def2TZVP')
        self.assertEqual(methods, ['conformer wb97xd/def2TZVP'])
        self.assertEqual(trsh.trsh_conformer_isomorphism(software='gaussian', ess_trsh_methods=methods),
                         'apfd/def2TZVP')
        self.assertEqual(methods, ['conformer wb97xd/def2TZVP', 'conformer apfd/def2TZVP'])
        self.assertIsNone(trsh.trsh_conformer_isomorphism(software='gaussian', ess_trsh_methods=methods))
        self.assertEqual(trsh.trsh_conformer_isomorphism(software='qchem'), 'wb97x-d3/def2-TZVP')
        self.assertEqual(trsh.trsh_conformer_isomorphism(software='orca', ess_trsh_methods=['memory']),
                         'wB97X-D3/def2-TZVP')
        self.assertEqual(trsh.trsh_conformer_isomorphism(software='terachem'), 'wb97xd3/def2-TZVP')
        for software in ['molpro', 'orca_neb', 'unknown']:
            with self.assertLogs('arc', level='WARNING'):
                self.assertIsNone(trsh.trsh_conformer_isomorphism(software=software))

    def test_orca_neb_is_troubleshot_as_orca_but_has_no_status(self):
        """Test that orca_neb gets the Orca remedies while its output status is not parsed"""
        job_status = {'keywords': ['SCF', 'Memory'], 'error': 'Orca suggests to increase per cpu core memory to '
                                                               '789.0 MB.'}
        output_errors, ess_trsh_methods, _, _, software, _, _, _, memory, _, cpu_cores, couldnt_trsh = \
            trsh.trsh_ess_job(label='ethanol', level_of_theory={'method': 'wb97xd', 'basis': 'def2tzvp'},
                              server=None, job_status=job_status, job_type='opt', software='orca_neb', fine=False,
                              memory_gb=16, num_heavy_atoms=2, cpu_cores=8, ess_trsh_methods=list())
        self.assertEqual(software, 'orca_neb')
        self.assertEqual(ess_trsh_methods, ['memory', 'cpu'])
        self.assertEqual(memory, 16)
        self.assertEqual(cpu_cores, 6)
        self.assertFalse(couldnt_trsh)
        self.assertEqual(output_errors, list())
        path = os.path.join(self.base_path['orca'], 'orca_mdci_error.log')
        self.assertEqual(trsh.determine_ess_status(output_path=path, species_label='ethanol', job_type='opt',
                                                   software='orca_neb'), ('', list(), '', ''))
        self.assertEqual(trsh.determine_ess_status(output_path=path, species_label='ethanol', job_type='opt',
                                                   software='orca')[0], 'errored')


class TestGaussianCartesianTrshRoute(unittest.TestCase):
    """The Gaussian input written after troubleshooting carries opt=cartesian exactly when troubleshooting added it."""

    @classmethod
    def setUpClass(cls):
        """Create a scratch project directory."""
        cls.project_directory = tempfile.mkdtemp(prefix='test_GaussianCartesianTrshRoute_')
        cls.addClassCleanup(shutil.rmtree, cls.project_directory, ignore_errors=True)

    def troubleshoot_and_write_route(self, name: str, keywords: list[str], ess_trsh_methods: list[str],
                                     job_type: str = 'opt') -> tuple[list, list, bool, str, str]:
        """
        Troubleshoot a failed Gaussian job of the given type and write the input for its rerun.

        Args:
            name (str): A unique name for the job directory.
            keywords (list[str]): The error keywords of the failed job.
            ess_trsh_methods (list[str]): The troubleshooting methods used so far.
            job_type (str, optional): The job type of the failed job.

        Returns:
            tuple[list, list, bool, str, str]: The troubleshooting methods after this round, the ``opt=`` keywords of
                the troubleshooting remedies, whether troubleshooting failed, the route line of the written input,
                and the troubleshooting log text.
        """
        method = 'cbs-qb3' if job_type == 'composite' else 'wb97xd'
        basis = None if job_type == 'composite' else 'def2-TZVP'
        level_dict = {'method': method, 'basis': basis} if basis else {'method': method}
        with self.assertLogs('arc', level='INFO') as captured:
            trsh.gaussian.logger.info('troubleshooting log start')
            result = trsh.trsh_ess_job(label='ethanol', level_of_theory=level_dict,
                                       server='server1', job_status={'keywords': keywords}, job_type=job_type,
                                       software='gaussian', fine=False, memory_gb=16, num_heavy_atoms=3, cpu_cores=8,
                                       ess_trsh_methods=ess_trsh_methods)
        ess_trsh_methods, trsh_keyword, couldnt_trsh = result[1], result[7], result[11]
        species = ARCSpecies(label='ethanol', smiles='CCO')
        rotor_index = None
        if job_type == 'scan':
            species.determine_rotors()
            rotor_index = 0
        job = GaussianAdapter(execution_type='incore',
                              job_type=job_type,
                              level=Level(method=method, basis=basis),
                              ess_trsh_methods=ess_trsh_methods,
                              args={'keyword': {}, 'block': {}, 'trsh': trsh_keyword},
                              project='test',
                              project_directory=os.path.join(self.project_directory, name),
                              species=[species],
                              rotor_index=rotor_index,
                              testing=True,
                              )
        job.write_input_file()
        with open(os.path.join(job.local_path, 'input.gjf'), 'r') as f:
            route = next(line for line in f if line.startswith('#'))
        opt_keywords = [f'opt=({option})' for option in get_remedies(trsh_keyword).opt]
        return ess_trsh_methods, opt_keywords, couldnt_trsh, route, '\n'.join(captured.output)

    def troubleshoot_and_write(self, name: str, keywords: list[str],
                               ess_trsh_methods: list[str]) -> tuple[list, list[str]]:
        """
        Troubleshoot a failed Gaussian opt job and return the opt options of the route the adapter writes for the rerun.

        Args:
            name (str): A unique name for the job directory.
            keywords (list[str]): The error keywords of the failed job.
            ess_trsh_methods (list[str]): The troubleshooting methods used so far.

        Returns:
            tuple[list, list[str]]: The troubleshooting methods after this round, and the options of ``opt=(...)``.
        """
        ess_trsh_methods, _, _, route, _ = self.troubleshoot_and_write_route(name, keywords, ess_trsh_methods)
        return ess_trsh_methods, opt_options(route)

    def test_cartesian_added_after_earlier_opt_methods_reaches_the_route(self):
        """An internal coordinate error after maxcycle=200 and RFO gives a route with cartesian and both options."""
        methods, options = self.troubleshoot_and_write('first', ['InternalCoordinateError'],
                                                       ['opt=(maxcycle=200)', 'opt=(RFO)'])
        self.assertIn('cartesian', methods)
        for option in ['cartesian', 'maxcycle=200', 'rfo']:
            self.assertIn(option, options)

    def test_cartesian_kept_when_a_later_opt_method_is_added(self):
        """A MaxOptCycles round after cartesian was added keeps cartesian next to the new recalcfc=5 option."""
        methods, options = self.troubleshoot_and_write('later', ['MaxOptCycles'],
                                                       ['cartesian', 'opt=(maxcycle=200)', 'opt=(RFO)'])
        self.assertIn('opt=(recalcfc=5)', methods)
        self.assertIn('cartesian', options)
        self.assertIn('recalcfc=5', options)

    def test_no_cartesian_without_an_internal_coordinate_error(self):
        """Opt troubleshooting that never added cartesian does not write it."""
        for name, ess_trsh_methods in [('none', []), ('maxcycle', ['opt=(maxcycle=200)']),
                                       ('rfo', ['opt=(maxcycle=200)', 'opt=(RFO)'])]:
            methods, options = self.troubleshoot_and_write(name, ['MaxOptCycles'], list(ess_trsh_methods))
            self.assertNotIn('cartesian', methods)
            self.assertNotIn('cartesian', options)


    def test_cartesian_kept_for_every_optimising_job_type(self):
        """
        A MaxOptCycles round after cartesian was added keeps cartesian in the route and the log of each optimising
        job type.
        """
        for job_type in ['conf_opt', 'optfreq', 'composite']:
            with self.subTest(job_type=job_type):
                methods, trsh_keyword, _, route, log = self.troubleshoot_and_write_route(
                    f'kept_{job_type}', ['MaxOptCycles'],
                    ['cartesian', 'opt=(maxcycle=200)', 'int=(Acc2E=14)'], job_type=job_type)
                self.assertIn('opt=(recalcfc=5)', methods)
                self.assertIn('cartesian', opt_options(route), msg=route)
                self.assertIn('recalcfc=5', opt_options(route), msg=route)
                self.assertIn('using opt=cartesian', log)

    def test_scan_never_gets_cartesian_after_a_maxcycle_round(self):
        """A scan that fails in l103 after a MaxOptCycles round keeps modredundant and gets no cartesian."""
        methods, trsh_keyword, _, route, log = self.troubleshoot_and_write_route(
            'scan_after_maxcycle', ['InternalCoordinateError'], ['opt=(maxcycle=200)'], job_type='scan')
        options = opt_options(route)
        self.assertIn('maxcycle=200', options, msg=route)
        self.assertEqual(sorted(options), ['calcfc', 'maxcycle=200', 'maxstep=5', 'modredundant', 'noeigentest'],
                         msg=route)
        self.assertFalse(any('cartesian' in keyword for keyword in trsh_keyword), msg=trsh_keyword)
        self.assertNotIn('cartesian', methods)
        self.assertNotIn('opt=cartesian', log)

    def test_opt_scf_failure_keeps_an_earlier_maxcycle(self):
        """An opt job that fails on SCF after a MaxOptCycles round keeps maxcycle=200 in its route."""
        methods, _, _, route, _ = self.troubleshoot_and_write_route(
            'opt_scf_after_maxcycle', ['SCF'], ['opt=(maxcycle=200)'], job_type='opt')
        self.assertIn('scf=(qc)', methods)
        self.assertIn('maxcycle=200', opt_options(route), msg=route)

    def test_non_optimising_job_types_get_no_opt_keyword_after_an_scf_round(self):
        """A freq or sp job that fails on SCF after a MaxOptCycles round is not given an opt keyword."""
        for job_type in ['freq', 'sp']:
            with self.subTest(job_type=job_type):
                methods, trsh_keyword, _, route, _ = self.troubleshoot_and_write_route(
                    f'no_opt_{job_type}', ['SCF'], ['opt=(maxcycle=200)'], job_type=job_type)
                self.assertIn('scf=(qc)', methods)
                self.assertFalse(any(keyword.startswith('opt') for keyword in trsh_keyword), msg=trsh_keyword)
                self.assertNotIn('opt=', route.lower(), msg=route)

    def test_opt_keyword_job_types(self):
        """Earlier opt remedies are appended only for job types whose route carries an opt keyword."""
        self.assertEqual(set(trsh.gaussian.GAUSSIAN_OPT_JOB_TYPES), {'opt', 'conf_opt', 'optfreq', 'composite', 'scan'})

    def test_scan_internal_coordinate_error_adds_no_cartesian(self):
        """A scan whose first failure is an internal coordinate error is not given cartesian."""
        methods, trsh_keyword, _, route, log = self.troubleshoot_and_write_route(
            'scan_first', ['InternalCoordinateError'], [], job_type='scan')
        self.assertFalse(any('cartesian' in keyword for keyword in trsh_keyword), msg=trsh_keyword)
        self.assertNotIn('cartesian', methods)
        self.assertIn('modredundant', opt_options(route), msg=route)
        self.assertNotIn('cartesian', opt_options(route), msg=route)
        self.assertNotIn('opt=cartesian', log)

    def test_scan_with_a_recorded_cartesian_gets_no_cartesian(self):
        """
        A scan whose recorded methods already hold cartesian (e.g., from an older restart) neither writes nor logs it.
        """
        methods, trsh_keyword, _, route, log = self.troubleshoot_and_write_route(
            'scan_recorded', ['MaxOptCycles'], ['cartesian', 'opt=(maxcycle=200)'], job_type='scan')
        self.assertIn('opt=(recalcfc=5)', methods)
        self.assertFalse(any('cartesian' in keyword for keyword in trsh_keyword), msg=trsh_keyword)
        self.assertIn('modredundant', opt_options(route), msg=route)
        self.assertNotIn('cartesian', opt_options(route), msg=route)
        self.assertNotIn('opt=cartesian', log)

    def test_cartesian_job_types(self):
        """Only the optimising job types the Gaussian adapter writes a plain opt keyword for get cartesian."""
        self.assertEqual(set(trsh.GAUSSIAN_CARTESIAN_JOB_TYPES), {'opt', 'conf_opt', 'optfreq', 'composite'})


def opt_options(route: str) -> list[str]:
    """
    Get the options of the ``opt=(...)`` keyword of a Gaussian route line.

    Args:
        route (str): The route line.

    Returns:
        list[str]: The lowercased options.
    """
    options = re.search(r'opt=\(([^)]*)\)', route).group(1)
    return [option.strip().lower() for option in options.split(',')]


if __name__ == "__main__":
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
