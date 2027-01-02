#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.trsh module
"""

import numpy as np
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
from arc.parser.parser import parse_1d_scan_energies, parse_geometry, parse_normal_mode_displacement
from arc.species import ARCSpecies
from arc.species.conformers import determine_smallest_atom_index_in_scan
from arc.species.vectors import calculate_dihedral_angle

supported_ess = settings["supported_ess"]


class TestTrsh(unittest.TestCase):
    """
    Contains unit tests for the job.trsh module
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
        self.assertEqual(keywords, ["MaxOptCycles", "GL913"])
        self.assertEqual(error, "Maximum optimization cycles reached.")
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
        self.assertEqual(trsh_keyword, ['opt=(cartesian)', 'int=(Acc2E=14)', 'nosymm'] )

        # Gaussian: test 3
        job_status = {'keywords': ['SCF', 'GL502', 'NoSymm']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)

        self.assertTrue(remove_checkfile)
        self.assertIn('scf=(qc)', ess_trsh_methods)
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
        ess_trsh_methods = ['scf=(NoDIIS)', 'int=(Acc2E=14)', 'checkfile=None', 'scf=(qc)', 'NoSymm','scf=(NDamp=30)', 'guess=INDO', 'scf=(Fermi)',
                            'scf=(Noincfock)', 'scf=(NoVarAcc)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertTrue(couldnt_trsh)
        # assert the output contains the expected troubleshooting summary and final marker
        self.assertTrue(any('Tried troubleshooting' in e for e in output_errors))
        self.assertTrue(any('with the following methods' in e for e in output_errors))
        self.assertTrue(any('all_attempted' in e for e in output_errors))
        self.assertTrue(all('trsh_attempt' not in e for e in output_errors))

        # Gaussian: test 7 - part 2
        # verify troubleshoot attempts counting (consolidated)
        job_status = {'keywords': ['MaxOptCycles', 'GL9999']}
        ess_trsh_methods = ['trsh_attempt',
                            'int=(Acc2E=14)', 'opt=(maxcycle=200)',
                            'trsh_attempt', 'opt=(RFO)',
                            'trsh_attempt', 'opt=(GDIIS)',
                            'trsh_attempt', 'opt=(GEDIIS)',
                            'trsh_attempt']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertTrue(couldnt_trsh)
        e = output_errors[-1]
        self.assertIn('Tried troubleshooting 5 time(s)', e)
        self.assertNotIn('trsh_attempt', e)
        for opt in ("opt=(maxcycle=200)", "opt=(RFO)", "opt=(GDIIS)", "opt=(GEDIIS)"):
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
        # 'MaxOptCycles', 'GL9999'
        # Adding RFO to opt
        job_status = {'keywords': ['MaxOptCycles', 'GL9999']}
        ess_trsh_methods = ['int=(Acc2E=14)', 'opt=(maxcycle=200)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('opt=(maxcycle=200)', ess_trsh_methods)
        self.assertIn('opt=(RFO)', ess_trsh_methods)
        self.assertIn('opt=(maxcycle=200,RFO)', trsh_keyword)
        
        # Gaussian: test 10 - part 3
        # 'MaxOptCycles', 'GL9999'
        # Adding GDIIS to opt
        # Removing RFO from opt
        job_status = {'keywords': ['MaxOptCycles', 'GL9999']}
        ess_trsh_methods = ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(RFO)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('opt=(maxcycle=200)', ess_trsh_methods)
        self.assertIn('opt=(RFO)', ess_trsh_methods)
        self.assertIn('opt=(GDIIS)', ess_trsh_methods)
        self.assertIn('opt=(maxcycle=200,GDIIS)', trsh_keyword)
        
        # Gaussian: test 10 - part 4
        # 'MaxOptCycles', 'GL9999'
        # Adding GEDIIS to opt
        # Removing RFO from opt
        # Removing GDIIS from opt
        job_status = {'keywords': ['MaxOptCycles', 'GL9999']}
        ess_trsh_methods = ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(RFO)', 'opt=(GDIIS)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('opt=(maxcycle=200)', ess_trsh_methods)
        self.assertIn('opt=(RFO)', ess_trsh_methods)
        self.assertIn('opt=(GDIIS)', ess_trsh_methods)
        self.assertIn('opt=(GEDIIS)', ess_trsh_methods)
        self.assertIn('opt=(maxcycle=200,GEDIIS)', trsh_keyword)
        
        # Gaussian: test 10 - part 5
        # 'MaxOptCycles', 'GL9999'
        # Final test to ensure that it cannot troubleshoot the job further
        job_status = {'keywords': ['MaxOptCycles', 'GL9999']}
        ess_trsh_methods = ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(RFO)', 'opt=(GDIIS)', 'opt=(GEDIIS)']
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
        self.assertIn('irc=(maxcycle=200)', trsh_keyword)
        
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
        self.assertIn('irc=(maxcycle=200,LQA)', trsh_keyword)
        
        # Gaussian: test 11
        # 'NegEigenvalues', 'GL9999'
        # Adding noeigen to opt
        job_status = {'keywords': ['NegEigenvalues', 'GL9999']}
        ess_trsh_methods = ['int=(Acc2E=14)']
        job_type = 'opt'
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('opt=(noeigen)', ess_trsh_methods)


        # Test Q-Chem
        software = "qchem"
        ess_trsh_methods = ["change_node"]
        job_status = {"keywords": ["MaxOptCycles", "Unconverged"]}
        # Q-Chem: test 1
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertIn('max_cycles', ess_trsh_methods)

        # Q-Chem: test 2
        job_status = {'keywords': ['SCF']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertIn('DIIS_GDM', ess_trsh_methods)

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
        ess_trsh_methods = ['change_node']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertIn('memory', ess_trsh_methods)
        self.assertAlmostEqual(memory, 222.15625)

        path = os.path.join(self.base_path['molpro'], 'insufficient_memory_2.out')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='TS', job_type='sp')
        job_status = {'keywords': keywords, 'error': error}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertIn('memory', ess_trsh_methods)
        self.assertEqual(memory, 96.0)

        # Molpro: Insuffienct Memory 3 Test
        path = os.path.join(self.base_path['molpro'], 'insufficient_memory_3.out')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path,
                                                                  species_label='TS',
                                                                  job_type='sp')
        job_status = {'keywords': keywords, 'error': error}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertIn('memory', ess_trsh_methods)
        self.assertEqual(memory, 62.0)

        # Test Orca
        # Orca: test 1
        # Test troubleshooting insufficient memory issue
        # Automatically increase memory provided not exceeding maximum available memory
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
        self.assertEqual(cpu_cores, 32)
        self.assertAlmostEqual(memory, 327)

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
        self.assertEqual(cpu_cores, 22)
        self.assertAlmostEqual(memory, 227)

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

        # Orca: test 5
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

    def test_determine_ess_status_memory_overallocation(self):
        """
        Test that a Gaussian galloc/malloc failure (a malloc failure inside an already-granted queue
        allocation) is classified as 'GaussianMemoryAllocation'.
        """
        path = os.path.join(self.base_path['gaussian'], 'galloc.out')
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label='CH3CHO', job_type='opt', software='gaussian')
        self.assertEqual(status, 'errored')
        self.assertEqual(keywords, ['GaussianMemoryAllocation'])
        self.assertIn('could not allocate memory', error)

    def test_trsh_ess_job_memory_overallocation(self):
        """
        Test that a 'GaussianMemoryAllocation' keyword holds the memory request constant and instead
        steps down the %mem headroom ladder, giving up with a clear, actionable message once the
        ladder is exhausted.
        """
        label, level_of_theory, server = 'ethanol', {'method': 'wb97xd', 'basis': 'def2tzvp'}, 'server1'
        job_type, software, fine, num_heavy_atoms, cpu_cores = 'opt', 'gaussian', False, 2, 8
        job_status = {'keywords': ['GaussianMemoryAllocation'],
                      'error': 'Gaussian could not allocate memory within its allocation.'}

        # First galloc: memory is unchanged, and the ladder steps to its second rung. No other
        # memory-related marker (e.g. 'memory', from the separate increase-memory branch) is added.
        output_errors, ess_trsh_methods, *_, memory, shift, cpu_cores_out, couldnt_trsh = trsh.trsh_ess_job(
            label, level_of_theory, server, job_status, job_type, software, fine, 32,
            num_heavy_atoms, cpu_cores, [])
        self.assertFalse(couldnt_trsh)
        self.assertEqual(memory, 32)
        memory_markers = [m for m in ess_trsh_methods if m.startswith('memory')]
        self.assertEqual(memory_markers, ['memory_headroom_0.75'])

        # Repeated galloc: feed the previous ess_trsh_methods back in; the ladder steps once more.
        output_errors, ess_trsh_methods, *_, memory, shift, cpu_cores_out, couldnt_trsh = trsh.trsh_ess_job(
            label, level_of_theory, server, job_status, job_type, software, fine, memory,
            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertEqual(memory, 32)
        memory_markers = [m for m in ess_trsh_methods if m.startswith('memory')]
        self.assertEqual(memory_markers, ['memory_headroom_0.75', 'memory_headroom_0.6'])

        # Ladder exhausted: couldnt_trsh with an actionable message, terminated by the '; ' separator
        # used throughout output_errors (entries are concatenated into output[label]['errors']).
        output_errors, ess_trsh_methods, *_, memory, shift, cpu_cores_out, couldnt_trsh = trsh.trsh_ess_job(
            label, level_of_theory, server, job_status, job_type, software, fine, memory,
            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertTrue(couldnt_trsh)
        self.assertEqual(memory, 32)
        ladder_exhausted_messages = [out for out in output_errors if 'job_total_memory_gb' in out]
        self.assertEqual(len(ladder_exhausted_messages), 1)
        self.assertTrue(ladder_exhausted_messages[0].endswith('; '))

    def test_trsh_ess_job_gaussian_memory_alternation_terminates(self):
        """
        Test that alternating 'GaussianMemoryAllocation' and 'Memory' troubleshooting statuses
        terminates within a bounded number of rounds rather than oscillating forever, since the
        headroom-ladder marker ('memory_headroom_<fraction>') is distinct from the increase-memory
        marker ('memory').
        """
        label, level_of_theory, server = 'ethanol', {'method': 'wb97xd', 'basis': 'def2tzvp'}, 'server1'
        job_type, software, fine, num_heavy_atoms, cpu_cores = 'opt', 'gaussian', False, 2, 8
        memory_status = {'keywords': ['GaussianMemoryAllocation'],
                         'error': 'Gaussian could not allocate memory within its allocation.'}
        increase_status = {'keywords': ['Memory'],
                           'error': 'Insufficient job memory.'}
        memory, ess_trsh_methods, couldnt_trsh = 32, [], False
        for round_num in range(12):
            job_status = memory_status if round_num % 2 == 0 else increase_status
            result = trsh.trsh_ess_job(label, level_of_theory, server, job_status, job_type, software, fine,
                                       memory, num_heavy_atoms, cpu_cores, ess_trsh_methods)
            output_errors, ess_trsh_methods, memory, couldnt_trsh = result[0], result[1], result[8], result[-1]
            if couldnt_trsh:
                break
        self.assertTrue(couldnt_trsh)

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

    def test_trsh_negative_freq(self):
        """Test troubleshooting a negative frequency"""
        gaussian_neg_freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'Gaussian_neg_freq.out')
        current_neg_freqs_trshed, conformers, output_errors, output_warnings = \
            trsh.trsh_negative_freq(label='2-methoxy_n-methylaniline', log_file=gaussian_neg_freq_path)
        expected_current_neg_freqs_trshed = [-18.07]
        self.assertEqual(current_neg_freqs_trshed, expected_current_neg_freqs_trshed)

        xyz = parse_geometry(log_file_path=gaussian_neg_freq_path)
        freqs, modes = parse_normal_mode_displacement(log_file_path=gaussian_neg_freq_path)
        largest_neg_freq_idx = min(range(len(freqs)), key=lambda i: freqs[i])
        self.assertAlmostEqual(float(freqs[largest_neg_freq_idx]), -18.0696, places=4)
        coords = np.array(xyz['coords'], np.float64)
        mode = np.array(modes[largest_neg_freq_idx], np.float64)

        self.assertEqual(len(conformers), 2)
        steps = list()
        for conformer in conformers:
            self.assertEqual(conformer['symbols'], xyz['symbols'])
            self.assertEqual(conformer['isotopes'], xyz['isotopes'])
            steps.append(np.array(conformer['coords'], np.float64) - coords)
        np.testing.assert_allclose(steps[0], 0.25 * mode, atol=1e-10)
        np.testing.assert_allclose(steps[1], -0.25 * mode, atol=1e-10)

        self.assertEqual(output_errors, list())
        self.assertEqual(output_warnings, list())

    def test_trsh_negative_freq_orca(self):
        """Test troubleshooting a negative frequency using Orca normal-mode displacements."""
        log_file = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out')
        current_neg_freqs_trshed, conformers, output_errors, output_warnings = \
            trsh.trsh_negative_freq(label='orca_ts', log_file=log_file)

        self.assertEqual(current_neg_freqs_trshed, [-1271.62])
        self.assertEqual(len(conformers), 2)
        xyz = parse_geometry(log_file_path=log_file)
        freqs, modes = parse_normal_mode_displacement(log_file_path=log_file)
        mode_index = int(np.argmin(freqs))
        coords = np.array(xyz['coords'], np.float64)
        mode = np.array(modes[mode_index], np.float64)
        np.testing.assert_allclose(np.array(conformers[0]['coords']) - coords, 0.25 * mode, atol=1e-10)
        np.testing.assert_allclose(np.array(conformers[1]['coords']) - coords, -0.25 * mode, atol=1e-10)
        self.assertEqual(output_errors, list())
        self.assertEqual(output_warnings, list())

    def test_trsh_negative_freq_for_an_ess_without_normal_mode_displacements(self):
        """Test that an ESS output file reporting no normal mode displacements is reported, not indexed."""
        for file_name in ['orca6_example.out', 'CH2O_freq_molpro.out', 'C2H6_freq_QChem.out',
                          'CH2O_freq_terachem.dat']:
            log_file = os.path.join(ARC_TESTING_PATH, 'freq', file_name)
            self.assertEqual(parse_normal_mode_displacement(log_file_path=log_file), (None, None))
            current_neg_freqs_trshed, conformers, output_errors, output_warnings = \
                trsh.trsh_negative_freq(label='spc', log_file=log_file)
            self.assertEqual(current_neg_freqs_trshed, list())
            self.assertEqual(conformers, list())
            self.assertEqual(output_errors, list())
            self.assertEqual(output_warnings, list())

    def test_scan_quality_check(self):
        """Test scan quality check for 1D rotor"""
        log_file = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'CH2OOH.out')
        # Case 1: non-smooth scan which troubleshot once
        case1 = {'label': 'CH2OOH',
                 'pivots': [1, 2],
                 'energies': parse_1d_scan_energies(log_file_path=log_file)[0],
                 'scan_res': 4.0,
                 'used_methods': None,
                 'log_file': log_file,
                 }
        invalidate, invalidation_reason, message, actions = trsh.scan_quality_check(**case1)
        self.assertTrue(invalidate)
        self.assertEqual(
            invalidation_reason, 'Significant difference observed between consecutive conformers')
        expect_message = 'Rotor scan of CH2OOH between pivots [1, 2] is inconsistent between ' \
                         'two consecutive conformers.\nInconsistent consecutive conformers and ' \
                         'problematic internal coordinates:\nconformer # 80 / # 81        D3, D2\n' \
                         'ARC will attempt to troubleshoot this rotor scan.'
        self.assertEqual(message, expect_message)
        self.assertEqual(len(actions.keys()), 1)
        self.assertIn('freeze', actions)
        self.assertIn([5, 1, 2, 3], actions['freeze'])
        self.assertIn([2, 1, 4, 5], actions['freeze'])

        # Case 2: Lower conformer
        log_file = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'COCCOO.out')
        case2 = {'label': 'COCCOO',
                 'pivots': [2, 5],
                 'energies': parse_1d_scan_energies(log_file_path=log_file)[0],
                 'scan_res': 8.0,
                 'used_methods': None,
                 'log_file': log_file,
                 }
        invalidate, invalidation_reason, message, actions = trsh.scan_quality_check(**case2)
        self.assertTrue(invalidate)
        self.assertEqual(
            invalidation_reason, 'Another conformer for COCCOO exists which is 4.60 kJ/mol lower.')
        expect_message = 'Species COCCOO is not oriented correctly around pivots [2, 5], ' \
                         'searching for a better conformation...'
        self.assertEqual(message, expect_message)
        xyz = {'symbols': ('O', 'O', 'O', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
               'isotopes': (16, 16, 16, 12, 12, 12, 1, 1, 1, 1, 1, 1, 1, 1),
               'coords': ((-1.639663, -0.368391, -0.311199), (1.930494, -0.414242, 0.395362),
                          (2.336326, 0.860359, -0.182795), (-0.455544, 0.118546, 0.291877),
                          (0.685253, -0.766654, -0.191387), (-2.786077, 0.380303, 0.038396),
                          (-0.519751, 0.071124, 1.38908), (-0.265861, 1.161629, 0.004955),
                          (0.524003, -1.798434, 0.134335), (0.752145, -0.745698, -1.283946),
                          (-3.635246, -0.06902, -0.477369), (-2.971297, 0.353777, 1.121854),
                          (-2.692729, 1.430409, -0.273456), (3.12969, 0.581231, -0.659714))}
        self.assertEqual(actions, {'change conformer': xyz})

    @staticmethod
    def _hooh_xyz(oo: float = 1.45, phi: float = 115.0) -> dict:
        """
        Build an HOOH xyz with a given O-O distance and H-O-O-H dihedral angle.

        Args:
            oo (float, optional): The O-O distance in Angstroms.
            phi (float, optional): The H-O-O-H dihedral angle in degrees.

        Returns:
            dict: The xyz dict.
        """
        rad = np.radians(phi)
        return {'symbols': ('O', 'O', 'H', 'H'),
                'isotopes': (16, 16, 1, 1),
                'coords': ((0.0, 0.0, 0.0),
                           (oo, 0.0, 0.0),
                           (-0.3, 0.92, 0.0),
                           (oo + 0.3, 0.92 * np.cos(rad), 0.92 * np.sin(rad)))}

    def _run_preserved_scan_check(self, trajectory: list | None) -> tuple:
        """
        Run scan_quality_check on a smooth HOOH scan, preserving the O-O bond.

        Args:
            trajectory (list): The xyz dicts along the scan, or ``None``. Its first frame is the original geometry.

        Returns:
            tuple: The output of scan_quality_check.
        """
        energies = [5.0 * (1.0 - np.cos(np.radians(3 * 8.0 * i))) for i in range(46)]
        original_xyz = trajectory[0] if trajectory else self._hooh_xyz()
        species = ARCSpecies(label='HOOH', xyz=original_xyz)
        return trsh.scan_quality_check(label='HOOH',
                                       pivots=[1, 2],
                                       energies=energies,
                                       species=species,
                                       preserve_params=[[1, 2]],
                                       trajectory=trajectory,
                                       original_xyz=original_xyz)

    def test_scan_quality_check_preserved_bond_kept(self):
        """A scan that keeps the preserved bond and dihedral is valid"""
        trajectory = [self._hooh_xyz(oo=oo) for oo in (1.45, 1.47, 1.50, 1.46)]
        invalidate, reason, _, _ = self._run_preserved_scan_check(trajectory)
        self.assertFalse(invalidate, reason)

    def test_scan_quality_check_preserved_bond_broken(self):
        """A scan that stretches the preserved bond by 20% per frame is invalid"""
        trajectory = [self._hooh_xyz(oo=1.45 * 1.2 ** i) for i in range(4)]
        invalidate, reason, message, actions = self._run_preserved_scan_check(trajectory)
        self.assertTrue(invalidate)
        self.assertEqual(actions, dict())
        self.assertIn('bond', reason)
        self.assertIn('[[1, 2]]', message)

    def test_scan_quality_check_preserved_dihedral_kept(self):
        """A scan that moves the preserved dihedral by less than 30 degrees is valid, including across 0/360"""
        trajectory = [self._hooh_xyz(phi=phi) for phi in (355.0, 5.0, 15.0, 0.0)]
        invalidate, reason, _, _ = self._run_preserved_scan_check(trajectory)
        self.assertFalse(invalidate, reason)

    def test_scan_quality_check_preserved_dihedral_rotated(self):
        """A scan that rotates the preserved dihedral past 30 degrees is invalid"""
        trajectory = [self._hooh_xyz(phi=phi) for phi in (115.0, 125.0, 175.0)]
        invalidate, reason, _, actions = self._run_preserved_scan_check(trajectory)
        self.assertTrue(invalidate)
        self.assertEqual(actions, dict())
        self.assertIn('dihedral', reason)

    def test_scan_quality_check_preserved_bond_drift(self):
        """A scan that stretches the preserved bond by 4% per frame is invalid once it is 10% from the original"""
        trajectory = [self._hooh_xyz(oo=1.45 * 1.04 ** i) for i in range(5)]
        invalidate, reason, message, actions = self._run_preserved_scan_check(trajectory)
        self.assertTrue(invalidate)
        self.assertEqual(actions, dict())
        self.assertIn('bond', reason)
        self.assertIn('[[1, 2]]', message)
        self.assertIn('In trajectory 3,', message)

    def test_scan_quality_check_preserved_dihedral_drift(self):
        """A scan that turns the preserved dihedral by 11 degrees per frame is invalid once it is 30 degrees away"""
        trajectory = [self._hooh_xyz(phi=115.0 + 11.0 * i) for i in range(5)]
        invalidate, reason, message, actions = self._run_preserved_scan_check(trajectory)
        self.assertTrue(invalidate)
        self.assertEqual(actions, dict())
        self.assertIn('dihedral', reason)
        self.assertIn('In trajectory 3,', message)

    def test_scan_quality_check_preserved_ring_torsion(self):
        """A preserved ring bond whose smallest-index neighbours coincide still gets its dihedral checked"""
        xyz = {'symbols': ('C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
               'isotopes': (12, 12, 12, 12, 1, 1, 1, 1, 1, 1, 1, 1),
               'coords': ((1.00041121, 0.78421290, -0.10991244), (1.05162639, -0.71911817, -0.06960664),
                          (-0.12379823, 0.00983605, 0.52418368), (-1.45887307, -0.05332953, -0.13536640),
                          (0.82994953, 1.26011571, -1.06894125), (1.66981279, 1.33269910, 0.54320108),
                          (1.75558768, -1.18506621, 0.61070491), (0.91567385, -1.25615666, -1.00147765),
                          (-0.20890457, 0.03591062, 1.60486391), (-1.37874094, -0.07986939, -1.22710596),
                          (-2.05653786, 0.82084399, 0.14098884), (-1.99620679, -0.95007839, 0.18846793))}
        species = ARCSpecies(label='methylcyclopropane', xyz=xyz)
        mol = species.mol
        self.assertEqual(determine_smallest_atom_index_in_scan(atom1=mol.atoms[0], atom2=mol.atoms[2], mol=mol), 2)
        self.assertEqual(determine_smallest_atom_index_in_scan(atom1=mol.atoms[2], atom2=mol.atoms[0], mol=mol), 2)
        coords = np.array(xyz['coords'])
        axis = (coords[0] - coords[2]) / np.linalg.norm(coords[0] - coords[2])
        trajectory = list()
        for angle in (0.0, 20.0, 40.0):
            rad = np.radians(angle)
            new_coords = coords.copy()
            for i in (3, 9, 10, 11):
                v = coords[i] - coords[2]
                v = v * np.cos(rad) + np.cross(axis, v) * np.sin(rad) + axis * np.dot(axis, v) * (1 - np.cos(rad))
                new_coords[i] = coords[2] + v
            trajectory.append({'symbols': xyz['symbols'], 'isotopes': xyz['isotopes'],
                               'coords': tuple(tuple(c) for c in new_coords)})
        energies = [5.0 * (1.0 - np.cos(np.radians(3 * 8.0 * i))) for i in range(46)]
        invalidate, reason, message, actions = trsh.scan_quality_check(label='methylcyclopropane',
                                                                       pivots=[3, 4],
                                                                       energies=energies,
                                                                       species=species,
                                                                       preserve_params=[[1, 3]],
                                                                       trajectory=trajectory,
                                                                       original_xyz=xyz)
        self.assertTrue(invalidate)
        self.assertEqual(actions, dict())
        self.assertIn('dihedral angle [2, 1, 3, 4]', reason)
        self.assertIn('In trajectory 2,', message)

    def test_scan_quality_check_preserved_ring_no_torsion(self):
        """A preserved pair with no four distinct atoms around it falls back to checking only its distance"""
        xyz = {'symbols': ('O', 'O', 'O'), 'isotopes': (16, 16, 16),
               'coords': ((-0.514478, -0.655800, 0.0), (-0.310701, 0.773451, 0.0), (0.825179, -0.117651, 0.0))}
        species = ARCSpecies(label='cyclic_O3', smiles='O1OO1', xyz=xyz)
        energies = [5.0 * (1.0 - np.cos(np.radians(3 * 8.0 * i))) for i in range(46)]
        with self.assertLogs('arc', level='WARNING') as logs:
            invalidate, reason, _, _ = trsh.scan_quality_check(label='cyclic_O3',
                                                               pivots=[1, 2],
                                                               energies=energies,
                                                               species=species,
                                                               preserve_params=[[1, 2]],
                                                               trajectory=[xyz, xyz],
                                                               original_xyz=xyz)
        self.assertFalse(invalidate, reason)
        self.assertTrue(any('Cannot define a dihedral angle around the preserved atoms [1, 2]' in line
                            for line in logs.output))

    @staticmethod
    def _abstraction_ts_xyz(phi: float = 0.0) -> dict:
        """
        Build a CH3-H...OH H-abstraction TS xyz with a linear C-H-O, the OH turned by ``phi`` about the C-O axis.

        Args:
            phi (float, optional): The rotation of the O-H bond about the C-O axis in degrees.

        Returns:
            dict: The xyz dict.
        """
        rad = np.radians(phi)
        return {'symbols': ('C', 'O', 'H', 'H', 'H', 'H', 'H'),
                'isotopes': (12, 16, 1, 1, 1, 1, 1),
                'coords': ((0.0, 0.0, 0.0),
                           (2.6, 0.0, 0.0),
                           (1.3, 0.0, 0.0),
                           (-0.36, 1.03, 0.0),
                           (-0.36, -0.51, 0.89),
                           (-0.36, -0.51, -0.89),
                           (2.9, 0.92 * np.cos(rad), 0.92 * np.sin(rad)))}

    def test_scan_quality_check_preserved_linear_c_h_o(self):
        """A preserved C...O pair across a linear C-H-O is checked with a torsion that is finite in the original"""
        adj = """multiplicity 2
1 C u0 p0 c0 {3,S} {4,S} {5,S} {6,S}
2 O u1 p2 c0 {7,S}
3 H u0 p0 c0 {1,S}
4 H u0 p0 c0 {1,S}
5 H u0 p0 c0 {1,S}
6 H u0 p0 c0 {1,S}
7 H u0 p0 c0 {2,S}
"""
        original_xyz = self._abstraction_ts_xyz()
        species = ARCSpecies(label='TS_CH4_OH', adjlist=adj, xyz=original_xyz, multiplicity=2)
        mol = species.mol
        self.assertEqual(determine_smallest_atom_index_in_scan(atom1=mol.atoms[0], atom2=mol.atoms[1], mol=mol), 3)
        self.assertTrue(np.isnan(calculate_dihedral_angle(coords=original_xyz, torsion=[3, 1, 2, 7], index=1)))
        self.assertFalse(np.isnan(calculate_dihedral_angle(coords=original_xyz, torsion=[4, 1, 2, 7], index=1)))
        trajectory = [self._abstraction_ts_xyz(phi=phi) for phi in (0.0, 20.0, 40.0)]
        energies = [5.0 * (1.0 - np.cos(np.radians(3 * 8.0 * i))) for i in range(46)]
        invalidate, reason, message, actions = trsh.scan_quality_check(label='TS_CH4_OH',
                                                                       pivots=[1, 2],
                                                                       energies=energies,
                                                                       species=species,
                                                                       preserve_params=[[1, 2]],
                                                                       trajectory=trajectory,
                                                                       original_xyz=original_xyz)
        self.assertTrue(invalidate)
        self.assertEqual(actions, dict())
        self.assertIn('dihedral angle [4, 1, 2, 7]', reason)
        self.assertIn('In trajectory 2,', message)

    def test_scan_quality_check_preserved_dihedral_becomes_undefined(self):
        """A frame whose preserved dihedral turns collinear against a finite reference is invalid"""
        collinear = self._hooh_xyz()
        collinear['coords'] = collinear['coords'][:3] + ((1.45 + 0.92, 0.0, 0.0),)
        self.assertTrue(np.isnan(calculate_dihedral_angle(coords=collinear, torsion=[3, 1, 2, 4], index=1)))
        trajectory = [self._hooh_xyz(), self._hooh_xyz(phi=120.0), collinear]
        invalidate, reason, message, actions = self._run_preserved_scan_check(trajectory)
        self.assertTrue(invalidate)
        self.assertEqual(actions, dict())
        self.assertIn('became undefined', reason)
        self.assertIn('In trajectory 2,', message)

    def test_scan_quality_check_preserved_no_finite_reference(self):
        """A preserved pair whose every torsion is collinear in the original geometry checks only the distance"""
        linear = {'symbols': ('O', 'O', 'H', 'H'), 'isotopes': (16, 16, 1, 1),
                  'coords': ((0.0, 0.0, 0.0), (1.45, 0.0, 0.0), (-0.92, 0.0, 0.0), (2.37, 0.0, 0.0))}
        species = ARCSpecies(label='HOOH', smiles='OO', xyz=linear)
        energies = [5.0 * (1.0 - np.cos(np.radians(3 * 8.0 * i))) for i in range(46)]
        with self.assertLogs('arc', level='WARNING') as logs:
            invalidate, reason, _, _ = trsh.scan_quality_check(label='HOOH',
                                                               pivots=[1, 2],
                                                               energies=energies,
                                                               species=species,
                                                               preserve_params=[[1, 2]],
                                                               trajectory=[linear, self._hooh_xyz(phi=90.0)],
                                                               original_xyz=linear)
        self.assertFalse(invalidate, reason)
        self.assertTrue(any('Cannot define a dihedral angle around the preserved atoms [1, 2]' in line
                            and 'in the original geometry' in line for line in logs.output))
        trajectory = [linear, {'symbols': linear['symbols'], 'isotopes': linear['isotopes'],
                               'coords': ((0.0, 0.0, 0.0), (1.8, 0.0, 0.0), (-0.92, 0.0, 0.0), (2.72, 0.0, 0.0))}]
        invalidate, reason, _, _ = trsh.scan_quality_check(label='HOOH',
                                                           pivots=[1, 2],
                                                           energies=energies,
                                                           species=species,
                                                           preserve_params=[[1, 2]],
                                                           trajectory=trajectory,
                                                           original_xyz=linear)
        self.assertTrue(invalidate)
        self.assertIn('bond', reason)

    def test_scan_quality_check_preserved_no_trajectory(self):
        """Without a trajectory (a non-TS species) the preserved-parameter check is skipped, not crashed"""
        invalidate, reason, _, _ = self._run_preserved_scan_check(None)
        self.assertFalse(invalidate, reason)

    def test_trsh_scan_job(self):
        """Test troubleshooting problematic 1D rotor scan"""
        case = {
            "label": "CH2OOH",
            "scan_res": 4.0,
            "scan": [4, 1, 2, 3],
            "scan_list": [[4, 1, 2, 3], [1, 2, 3, 6]],
            "methods": {"freeze": [[5, 1, 2, 3], [2, 1, 4, 5]]},
            "log_file": os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'CH2OOH.out'),
        }
        scan_trsh, scan_res = trsh.trsh_scan_job(**case)
        self.assertEqual(scan_trsh, "D 5 4 1 2 F\nD 1 2 3 6 F\nB 2 3 F\n")
        self.assertEqual(scan_res, 4.0)

    @patch(
        "arc.job.trsh.servers",
        {
            "test_server": {
                "cluster_soft": "PBS",
                "un": "test_user",
                "queues": {"short_queue": "24:00:0","middle_queue": "48:00:00", "long_queue": "3600:00:00"},
            }
        },
    )  
    @patch(
        "arc.job.trsh.execute_command"
    )
    def test_user_queue_setting_trsh(self, mock_execute_command):
        """ Test the trsh_job_queue function with user specified queue """
        # Mocking the groups and qstat command outputs
        mock_execute_command.side_effect = [
            (["users group1"], []),  # Simulates 'groups' command output
            (
                ["Queue Memory CPU Time Walltime Node Run Que Lm State"],
                [],
            ),  # Simulates 'qstat' command output
        ]

        # Call the trsh_job_queue function with test data
        result, success = trsh.trsh_job_queue("test_server", "test_job", 24)

        # Assertions
        self.assertIn("short_queue", result)
        self.assertIn("long_queue", result)
        self.assertTrue(success)

        # Now put in 'short_queue' in attempted_queues
        result, success = trsh.trsh_job_queue(
            "test_server", "test_job", 24, attempted_queues=["short_queue"]
        )

        # Assertions
        self.assertNotIn("short_queue", result)
        self.assertIn("long_queue", result)
        self.assertTrue(success)

        # Now put in 'long_queue' in attempted_queues
        result, success = trsh.trsh_job_queue(
            "test_server", "test_job", 24, attempted_queues=["long_queue"]
        )

        # Assertions
        self.assertIn("short_queue", result)
        self.assertNotIn("long_queue", result)
        self.assertTrue(success)

    @patch('arc.job.trsh.servers', {
        'test_server': {
            'cluster_soft': 'PBS',
            'un': 'test_user',
            'queue': {},
        }
    })
    @patch('arc.job.trsh.execute_command')
    def test_query_pbs_trsh_job_queue(self, mock_execute_command):
        """ Test the trsh_job_queue function with PBS queue """
        # Setting up the mock responses for execute_command
        mock_execute_command.side_effect = [
            (["users group1"], []),
            (["Queue Memory CPU Time Walltime Node Run Que Lm State",
              "---------------- ------ -------- -------- ---- ----- ----- ----  -----",
              "workq -- -- -- -- 0 0 -- D S",
              "maytal_q -- -- -- -- 7 0 -- E R",
              # ... add other queue lines as needed
              ], []),  # Simulates 'qstat -q' command output
            # Simulate 'qstat -Qf {queue_name}' for each queue
            (["Queue: maytal_q", "other info", "resources_default.walltime = 48:00:00", "acl_groups = group1"], []),  # For maytal_q
        ]

        # Call the trsh_job_queue function with test data
        result, success = trsh.trsh_job_queue("test_server", "test_job", 24, attempted_queues=None)

        # Assertions to verify function behavior
        self.assertIsNotNone(result)
        self.assertIn('maytal_q', result.keys())
        self.assertIn('48:00:00', result.values())
        self.assertTrue(success)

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
            tuple[list, list, bool, str, str]: The troubleshooting methods after this round, the troubleshooting
                keywords, whether troubleshooting failed, the route line of the written input, and the
                troubleshooting log text.
        """
        method = 'cbs-qb3' if job_type == 'composite' else 'wb97xd'
        basis = None if job_type == 'composite' else 'def2-TZVP'
        level_dict = {'method': method, 'basis': basis} if basis else {'method': method}
        with self.assertLogs('arc', level='INFO') as captured:
            trsh.logger.info('troubleshooting log start')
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
                              args={'keyword': {}, 'block': {}, 'trsh': {'trsh': trsh_keyword}},
                              project='test',
                              project_directory=os.path.join(self.project_directory, name),
                              species=[species],
                              rotor_index=rotor_index,
                              testing=True,
                              )
        job.write_input_file()
        with open(os.path.join(job.local_path, 'input.gjf'), 'r') as f:
            route = next(line for line in f if line.startswith('#'))
        return ess_trsh_methods, trsh_keyword, couldnt_trsh, route, '\n'.join(captured.output)

    def troubleshoot_and_write(self, name: str, keywords: list[str], ess_trsh_methods: list[str]) -> tuple[list, list[str]]:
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
        """A MaxOptCycles round after cartesian was added keeps cartesian next to the new GDIIS option."""
        methods, options = self.troubleshoot_and_write('later', ['MaxOptCycles'],
                                                       ['cartesian', 'opt=(maxcycle=200)', 'opt=(RFO)'])
        self.assertIn('opt=(GDIIS)', methods)
        self.assertIn('cartesian', options)
        self.assertIn('gdiis', options)

    def test_no_cartesian_without_an_internal_coordinate_error(self):
        """Opt troubleshooting that never added cartesian does not write it."""
        for name, ess_trsh_methods in [('none', []), ('maxcycle', ['opt=(maxcycle=200)']),
                                       ('rfo', ['opt=(maxcycle=200)', 'opt=(RFO)'])]:
            methods, options = self.troubleshoot_and_write(name, ['MaxOptCycles'], list(ess_trsh_methods))
            self.assertNotIn('cartesian', methods)
            self.assertNotIn('cartesian', options)


    def test_cartesian_kept_for_every_optimising_job_type(self):
        """A MaxOptCycles round after cartesian was added keeps cartesian in the route and the log of each optimising job type."""
        for job_type in ['conf_opt', 'optfreq', 'composite']:
            with self.subTest(job_type=job_type):
                methods, trsh_keyword, _, route, log = self.troubleshoot_and_write_route(
                    f'kept_{job_type}', ['MaxOptCycles'],
                    ['cartesian', 'opt=(maxcycle=200)', 'int=(Acc2E=14)'], job_type=job_type)
                self.assertIn('opt=(RFO)', methods)
                self.assertIn('cartesian', opt_options(route), msg=route)
                self.assertIn('rfo', opt_options(route), msg=route)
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
        self.assertEqual(trsh.GAUSSIAN_OPT_KEYWORD_JOB_TYPES, {'opt', 'conf_opt', 'optfreq', 'composite', 'scan'})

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
        """A scan whose recorded methods already hold cartesian (e.g., from an older restart) neither writes nor logs it."""
        methods, trsh_keyword, _, route, log = self.troubleshoot_and_write_route(
            'scan_recorded', ['MaxOptCycles'], ['cartesian', 'opt=(maxcycle=200)'], job_type='scan')
        self.assertIn('opt=(RFO)', methods)
        self.assertFalse(any('cartesian' in keyword for keyword in trsh_keyword), msg=trsh_keyword)
        self.assertIn('modredundant', opt_options(route), msg=route)
        self.assertNotIn('cartesian', opt_options(route), msg=route)
        self.assertNotIn('opt=cartesian', log)

    def test_cartesian_job_types(self):
        """Only the optimising job types the Gaussian adapter writes a plain opt keyword for get cartesian."""
        self.assertEqual(trsh.GAUSSIAN_CARTESIAN_JOB_TYPES, {'opt', 'conf_opt', 'optfreq', 'composite'})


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

class TestTrshJobOnServerConnections(unittest.TestCase):
    """Troubleshooting a server must not leave an SSH connection open behind it."""

    def _trsh(self, nodes=None):
        """Troubleshoot a job on a remote server, and return the borrow mock and the result."""
        client = patch.object(trsh, 'borrow_ssh_client')
        borrow = client.start()
        self.addCleanup(client.stop)
        ssh = borrow.return_value.__enter__.return_value
        ssh.list_available_nodes.return_value = nodes if nodes is not None else ['node01']
        ssh.read_remote_file.return_value = ['#!/bin/bash\n'] * 10
        result = trsh.trsh_job_on_server(server='server1',
                                         job_name='opt_a103',
                                         job_id=123,
                                         job_server_status='errored',
                                         remote_path='/home/u/runs/job',
                                         server_nodes=list())
        return borrow, ssh, result

    def test_every_connection_is_borrowed_and_released(self):
        """The node lookup used to open a client with no context manager, and never close it."""
        borrow, _, _ = self._trsh()
        self.assertEqual(borrow.call_count, 4)
        self.assertEqual(borrow.return_value.__exit__.call_count, borrow.call_count)

    def test_every_connection_is_for_the_troubleshooted_server(self):
        borrow, _, _ = self._trsh()
        self.assertEqual({call.args[0] for call in borrow.call_args_list}, {'server1'})

    def test_the_node_lookup_still_picks_a_node(self):
        """The leak fix must not change what troubleshooting decides."""
        _, ssh, result = self._trsh(nodes=['node01', 'node02'])
        ssh.list_available_nodes.assert_called_once()
        self.assertEqual(result, ('node01', True))

    def test_an_unknown_cluster_software_is_reported_rather_than_raising(self):
        """
        The report of an unknown cluster software was spelled ``logger.denug``, so reaching this
        branch raised AttributeError instead of declining to troubleshoot.
        """
        client = patch.object(trsh, 'borrow_ssh_client')
        borrow = client.start()
        self.addCleanup(client.stop)
        ssh = borrow.return_value.__enter__.return_value
        ssh.list_available_nodes.return_value = ['node01']
        ssh.read_remote_file.return_value = ['#!/bin/bash\n'] * 10
        server = dict(trsh.servers['server1'], cluster_soft='Cobalt')
        with patch.dict(trsh.servers, {'server1': server}), \
                patch.dict(trsh.submit_filenames, {'Cobalt': 'submit.sh'}), \
                self.assertLogs(trsh.logger, level='DEBUG') as captured:
            result = trsh.trsh_job_on_server(server='server1',
                                             job_name='opt_a103',
                                             job_id=123,
                                             job_server_status='errored',
                                             remote_path='/home/u/runs/job',
                                             server_nodes=list())
        self.assertEqual(result, (None, False))
        self.assertIn('Unknown cluster software Cobalt', '\n'.join(captured.output))

    def test_the_node_directive_is_inserted_when_the_submit_file_has_none(self):
        """
        The loop that looks for an existing node directive broke on its first iteration
        regardless of what that line held, so a submit file without one was uploaded unchanged.
        """
        borrow, ssh, result = self._trsh()
        uploaded = ssh.upload_file.call_args.kwargs['file_string']
        self.assertIn('#$ -l h=node01', uploaded)
        self.assertEqual(result, ('node01', True))

    def test_an_existing_node_directive_is_replaced_rather_than_added(self):
        """A submit file that already names a node must come back naming the new one, once."""
        client = patch.object(trsh, 'borrow_ssh_client')
        borrow = client.start()
        self.addCleanup(client.stop)
        ssh = borrow.return_value.__enter__.return_value
        ssh.list_available_nodes.return_value = ['node02']
        ssh.read_remote_file.return_value = ['#!/bin/bash\n'] * 4 + ['#$ -l h=node01\n'] + ['#!/bin/bash\n'] * 5
        trsh.trsh_job_on_server(server='server1',
                                job_name='opt_a103',
                                job_id=123,
                                job_server_status='errored',
                                remote_path='/home/u/runs/job',
                                server_nodes=list())
        uploaded = ssh.upload_file.call_args.kwargs['file_string']
        self.assertEqual(uploaded.count('#$ -l h='), 1)
        self.assertIn('#$ -l h=node02', uploaded)

    def test_no_node_available_gives_up_without_uploading(self):
        """With nothing to switch to there is nothing to resubmit, and no third connection."""
        borrow, ssh, result = self._trsh(nodes=list())
        self.assertEqual(result, (None, False))
        ssh.upload_file.assert_not_called()
        self.assertEqual(borrow.return_value.__exit__.call_count, borrow.call_count)


if __name__ == "__main__":
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
