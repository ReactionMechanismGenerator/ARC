#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.trsh module
"""

import math
import numpy as np
import re
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import arc.job.trsh as trsh
from arc.common import ARC_TESTING_PATH, save_yaml_file
from arc.exceptions import TrshError
from arc.imports import settings
from arc.job.adapter import DEFAULT_JOB_MEMORY_OVERHEAD, MEMORY_GB_TO_MIB
from arc.job.adapters.gaussian import GaussianAdapter
from arc.level import Level
from arc.parser.parser import parse_1d_scan_energies, parse_geometry, parse_normal_mode_displacement
from arc.species import ARCSpecies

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
        self.assertIn('scf=(qc)', trsh_keyword)
        self.assertFalse(any('MaxCycle' in method for method in ess_trsh_methods))
        self.assertFalse(any('MaxCycle' in keyword for keyword in trsh_keyword))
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
        self.assertIn('opt=(maxcycle=200,recalcfc=5)', trsh_keyword)

        # Gaussian: test 10 - part 3
        job_status = {'keywords': ['MaxOptCycles', 'GL9999']}
        ess_trsh_methods = ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(recalcfc=5)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    job_type, software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertIn('opt=(calcall)', ess_trsh_methods)
        self.assertIn('opt=(maxcycle=200,calcall)', trsh_keyword)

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
        job_status = {'keywords': ['NegEigenvalues', 'GL9999'], 'error': 'Wrong number of Negative eigenvalues'}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                    'opt', software, fine, memory_gb,
                                                                    num_heavy_atoms, cpu_cores, ['int=(Acc2E=14)'])
        self.assertTrue(couldnt_trsh)
        self.assertNotIn('opt=(noeigen)', ess_trsh_methods)
        self.assertTrue(any('non-retryable "NegEigenvalues"' in e for e in output_errors))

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

    def test_determine_ess_status_gaussian_error_classes(self):
        """
        Classification of Gaussian failures. The logs of the overlapping-atoms, out-of-memory and disk
        failures are minimal synthetic logs: the head of a real g09 log (l401.out), ended with the message
        Gaussian prints for each failure.
        """
        gaussian = self.base_path['gaussian']

        status, keywords, error, line = trsh.determine_ess_status(
            output_path=os.path.join(gaussian, 'l202_distance_matrix.out'), species_label='X', job_type='opt')
        self.assertEqual((status, keywords), ('errored', ['CloseAtoms', 'GL202']))
        self.assertIn('Small interatomic distances', line)

        status, keywords, error, line = trsh.determine_ess_status(
            output_path=os.path.join(gaussian, 'memory_request.out'), species_label='X', job_type='opt')
        self.assertEqual((status, keywords), ('errored', ['Memory']))
        self.assertIn('%mem=2000MW', error)
        self.assertIn('Use %mem=2000MW', line)

        status, keywords, error, line = trsh.determine_ess_status(
            output_path=os.path.join(gaussian, 'disk_ntrerr.out'), species_label='X', job_type='opt')
        self.assertEqual((status, keywords), ('errored', ['DiskSpace']))
        self.assertEqual(error, 'Ran out of disk space.')

        status, keywords, error, line = trsh.determine_ess_status(
            output_path=os.path.join(gaussian, 'ntrerr_checkfile.out'), species_label='X', job_type='opt')
        self.assertEqual((status, keywords), ('errored', ['CheckFile']))

    def write_l401_log(self, message):
        """Write l401.out with the message of its link 401 failure replaced, and return the path."""
        with open(os.path.join(self.base_path['gaussian'], 'l401.out'), 'r') as f:
            content = f.read()
        self.assertIn('Basis set data is not on the checkpoint file.', content)
        directory = tempfile.mkdtemp(prefix='test_trsh_l401_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        path = os.path.join(directory, 'l401_other.out')
        with open(path, 'w') as f:
            f.write(content.replace('Basis set data is not on the checkpoint file.', message))
        return path

    def test_determine_ess_status_gaussian_l401_projection_failures_drop_the_checkfile(self):
        """
        Both phrasings of a failed projection of the checkpoint guess are classified as CheckFile:
        ``Unable to project read-in occupied orbitals`` and ``The projection from the old to the new basis set has
        failed``. The log l401_projection.out is a g09 log that carries the first one.
        """
        for message in ('Unable to project read-in occupied orbitals.',
                        'The projection from the old to the new basis set has failed.'):
            path = self.write_l401_log(message)
            status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='X',
                                                                     job_type='opt')
            self.assertEqual((status, keywords), ('errored', ['CheckFile']), message)
            self.assertIn('removing the checkfile', error)

    def test_determine_ess_status_gaussian_l401_not_a_projection_failure(self):
        """
        A link 401 failure that is neither a missing checkfile entry nor a failed projection keeps its own
        classification and does not remove the checkfile. The message is a placeholder written for this test,
        not one of Gaussian's: the knowledge base documents no other link 401 failure to quote.
        """
        path = self.write_l401_log('Placeholder message of an unrelated link 401 failure.')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='X', job_type='opt')
        self.assertEqual((status, keywords), ('errored', ['GL401', 'InitialGuess']))
        self.assertNotIn('CheckFile', keywords)
        self.assertNotIn('BasisSet', keywords)
        self.assertNotIn('projection', error)

    def test_determine_ess_status_gaussian_disp_unconverged(self):
        """An opt that ran out of steps with converged forces and unmet displacements is tagged DispUnconverged."""
        with open(os.path.join(ARC_TESTING_PATH, 'trsh', 'gaussian', 'opt_disp_unconverged_a2354.out'), 'r') as f:
            tables = f.read()
        directory = tempfile.mkdtemp(prefix='test_trsh_disp_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        path = os.path.join(directory, 'output.out')
        with open(path, 'w') as f:
            f.write(' Entering Gaussian System, Link 0=g16\n' + tables + ' -- Number of steps exceeded,  NStep=  27\n'
                             ' Error termination via Lnk1e in /usr/local/g16/l9999.exe at Mon Apr 24 20:17:17 2023.\n')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='X', job_type='opt')
        self.assertEqual((status, keywords), ('errored', ['MaxOptCycles', 'GL9999', 'DispUnconverged']))
        maxsteps = os.path.join(self.base_path['gaussian'], 'maxsteps.out')
        self.assertEqual(trsh.determine_ess_status(output_path=maxsteps, species_label='X', job_type='opt')[1],
                         ['MaxOptCycles', 'GL9999'])

    @staticmethod
    def convergence_lines(cycles):
        """Render (max force, rms force, max displacement, rms displacement) threshold ratios as a Gaussian table."""
        thresholds = (1.5e-5, 1.0e-5, 6.0e-5, 4.0e-5)
        names = ('Maximum Force', 'RMS     Force', 'Maximum Displacement', 'RMS     Displacement')
        lines = list()
        for ratios in cycles:
            lines.append('         Item               Value     Threshold  Converged?\n')
            for name, ratio, threshold in zip(names, ratios, thresholds):
                value = ratio * threshold
                lines.append(f' {name}            {value:.6f}     {threshold:.6f}     '
                             f'{"YES" if value <= threshold else "NO "}\n')
        return lines

    def test_disp_only_unconverged(self):
        """The flat-surface signature needs forces near threshold and displacements that stay away from it."""
        flat = [(1.0, 0.5, 37.0, 17.0), (2.3, 0.9, 28.0, 12.0), (4.5, 1.8, 25.0, 10.0),
                (4.6, 1.7, 15.0, 10.0), (1.7, 0.8, 40.0, 21.0)]
        self.assertTrue(trsh._disp_only_unconverged(self.convergence_lines(flat)))
        converging = [(1.5, 0.6, 80.0, 35.0), (1.4, 0.6, 40.0, 18.0), (1.2, 0.5, 20.0, 9.0),
                      (1.1, 0.4, 10.0, 5.0), (0.9, 0.3, 4.0, 2.0)]
        self.assertFalse(trsh._disp_only_unconverged(self.convergence_lines(converging)))
        large_forces = [(20.0, 8.0, 30.0, 12.0), (50.0, 22.0, 28.0, 11.0), (100.0, 40.0, 25.0, 10.0),
                        (60.0, 25.0, 18.0, 8.0), (40.0, 18.0, 35.0, 15.0)]
        self.assertFalse(trsh._disp_only_unconverged(self.convergence_lines(large_forces)))
        self.assertFalse(trsh._disp_only_unconverged(self.convergence_lines(flat[:4])))
        self.assertFalse(trsh._disp_only_unconverged([]))
        self.assertFalse(trsh._disp_only_unconverged(['not a log line\n'] * 50))
        with open(os.path.join(ARC_TESTING_PATH, 'trsh', 'gaussian', 'opt_disp_unconverged_a2354.out'), 'r') as f:
            self.assertTrue(trsh._disp_only_unconverged(f.readlines()))

    def test_trsh_ess_job_gaussian_non_retryable_refusal(self):
        """
        Gaussian errors that a resubmit cannot fix refuse immediately (couldnt_trsh=True) without adding
        int=(Acc2E=14) or any other remedy: input and method errors, overlapping atoms (l202), a wrong
        number of Hessian eigenvalues, and a z-matrix error (l716) of a job that cannot switch to Cartesian
        coordinates.
        """
        def call(job_status, job_type='opt'):
            return trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None, job_status,
                                     job_type, 'gaussian', False, 16, 2, 8, [])
        non_retryable_cases = [
            (['Syntax'], 'There was a syntax error in the Gaussian input file.'),
            (['InputError', 'GL101'], 'The blank line after the coordinate section is missing.'),
            (['MP2', 'GL906'], 'The MP2 calculation has failed.'),
            (['Scratch'], 'Wrongly specified the scratch directory.'),
            (['CloseAtoms', 'GL202'], 'Atoms are too close to each other, or the distance matrix is degenerate.'),
            (['NegEigenvalues', 'GL9999'], 'Wrong number of Negative eigenvalues'),
            (['GL401', 'InitialGuess'], 'Gaussian terminated while generating the initial guess (link 401).'),
        ]
        for keywords, error in non_retryable_cases:
            out = call({'keywords': keywords, 'error': error})
            output_errors, ess_trsh_methods, couldnt_trsh = out[0], out[1], out[11]
            self.assertTrue(couldnt_trsh, f'{keywords} should refuse (couldnt_trsh=True)')
            self.assertEqual(ess_trsh_methods, [], f'{keywords} must not append any remedy')
            self.assertTrue(any('non-retryable' in e for e in output_errors),
                            f'{keywords} should report a non-retryable error: {output_errors}')

        zmat_status = {'keywords': ['ZMat', 'GL716'], 'error': 'Angle in z-matrix outside the allowed range 0 < x < 180.'}
        for job_type in ('opt', 'conf_opt', 'optfreq', 'composite'):
            out = call(zmat_status, job_type)
            self.assertFalse(out[11], f'ZMat of a {job_type} job must be troubleshot')
            self.assertIn('cartesian', out[1])
            self.assertIn('opt=(cartesian)', out[7])
        for job_type in ('freq', 'sp', 'conf_sp', 'scan', 'irc'):
            out = call(zmat_status, job_type)
            self.assertTrue(out[11], f'ZMat of a {job_type} job must be refused')
            self.assertEqual(out[1], [], f'ZMat of a {job_type} job must not append any remedy')
            self.assertTrue(any('non-retryable "ZMat"' in e and job_type in e for e in out[0]), out[0])

        self.assertNotIn('BasisSet', trsh.GAUSSIAN_NON_RETRYABLE_KEYWORDS)
        bad_basis = call({'keywords': ['GL301', 'BasisSet'],
                          'error': 'The basis set 6-311G is not appropriate for the this chemistry.'})
        self.assertTrue(bad_basis[11], 'genuine BasisSet dead-end must still be refused')
        self.assertEqual(bad_basis[1], [], 'refused BasisSet must not append any remedy')

        scf = call({'keywords': ['SCF', 'GL502', 'NoSymm'], 'error': 'Unconverged SCF'})
        self.assertFalse(scf[11])
        self.assertIn('scf=(qc)', scf[1])
        self.assertFalse(any('MaxCycle' in method for method in scf[1]))
        opt = call({'keywords': ['MaxOptCycles', 'GL9999'], 'error': 'steps exceeded'})
        self.assertFalse(opt[11])
        self.assertIn('opt=(maxcycle=200)', opt[1])

    def test_trsh_ess_job_gaussian_zmat_cartesian_then_terminates(self):
        """
        A ZMat (L716) error - the optimizer drove atoms collinear - must be troubleshot with
        opt=(cartesian) on the first retry (same remedy L103 uses) and must terminate (not loop)
        if it recurs after Cartesian has already been tried. Verified for both opt and conf_opt.
        """
        for job_type in ('opt', 'conf_opt'):
            ess_trsh_methods = list()
            history = list()
            for _ in range(5):
                out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                        {'keywords': ['ZMat', 'GL716'],
                                         'error': 'Angle in z-matrix outside the allowed range 0 < x < 180.'},
                                        job_type, 'gaussian', False, 16, 2, 8, ess_trsh_methods)
                ess_trsh_methods, trsh_keyword, couldnt_trsh = out[1], out[7], out[11]
                history.append((list(ess_trsh_methods), list(trsh_keyword), couldnt_trsh))
                if couldnt_trsh or 'all_attempted' in ess_trsh_methods:
                    break
            self.assertIn('cartesian', history[0][0], f'{job_type}: first ZMat retry must record cartesian')
            self.assertIn('opt=(cartesian)', history[0][1], f'{job_type}: first ZMat retry must emit opt=(cartesian)')
            self.assertFalse(history[0][2], f'{job_type}: first ZMat retry must resubmit, not give up')
            self.assertTrue(history[-1][2], f'{job_type}: recurring ZMat after cartesian must terminate')
            self.assertIn('all_attempted', history[-1][0], f'{job_type}: must reach all_attempted')
            self.assertLessEqual(len(history), 2, f'{job_type}: cartesian tried once then terminate: {history}')

    def test_trsh_ess_job_gaussian_optorientation_nosymm_then_terminates(self):
        """
        An l202 "OptOrientation" error (the standard orientation / point group changed mid-opt) is a
        symmetry glitch that nosymm cures - the same remedy l101/l103 use - so it must be troubleshot
        with nosymm on the first retry, NOT refused as a non-retryable dead-end, and must terminate
        (not loop) if it recurs after nosymm has already been applied.
        """
        self.assertNotIn('OptOrientation', trsh.GAUSSIAN_NON_RETRYABLE_KEYWORDS)
        ess_trsh_methods, history = list(), list()
        for _ in range(5):
            out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                    {'keywords': ['OptOrientation', 'GL202', 'NoSymm'],
                                     'error': 'During the optimization process, either the standard '
                                              'orientation or the point group of the molecule has changed.'},
                                    'opt', 'gaussian', False, 16, 2, 8, ess_trsh_methods)
            output_errors, ess_trsh_methods, trsh_keyword, couldnt_trsh = out[0], out[1], out[7], out[11]
            history.append((list(ess_trsh_methods), list(trsh_keyword), couldnt_trsh,
                            any('non-retryable' in e for e in output_errors)))
            if couldnt_trsh or 'all_attempted' in ess_trsh_methods:
                break
        self.assertIn('NoSymm', history[0][0], 'first OptOrientation retry must record NoSymm')
        self.assertEqual(history[0][1].count('nosymm'), 1, 'nosymm must be emitted exactly once')
        self.assertFalse(history[0][2], 'first OptOrientation retry must resubmit, not give up')
        self.assertFalse(history[0][3], 'OptOrientation must not be reported non-retryable')
        self.assertTrue(history[-1][2], 'recurring OptOrientation after nosymm must terminate')
        self.assertIn('all_attempted', history[-1][0])
        self.assertLessEqual(len(history), 2, f'nosymm tried once then terminate: {history}')

    def test_trsh_ess_job_gaussian_gl401_projection_checkfile_then_terminates(self):
        """
        A GL401 "projection from the old to the new basis set has failed" error is reclassified as
        CheckFile (see determine_ess_status), so trsh_ess_job must remove the checkfile (drop
        guess=read) and resubmit - NOT refuse it as a dead-end BasisSet error - and must terminate
        (not loop) if it recurs after the checkfile was already removed.
        """
        error = ('The projection from the old to the new basis set has failed; '
                 'removing the checkfile to restart from a fresh SCF guess.')
        ess_trsh_methods, history = list(), list()
        for _ in range(5):
            out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                    {'keywords': ['CheckFile'], 'error': error},
                                    'opt', 'gaussian', False, 16, 2, 8, ess_trsh_methods)
            output_errors, ess_trsh_methods, remove_checkfile, couldnt_trsh = out[0], out[1], out[2], out[11]
            history.append((list(ess_trsh_methods), remove_checkfile, couldnt_trsh,
                            any('non-retryable' in e for e in output_errors)))
            if couldnt_trsh or 'all_attempted' in ess_trsh_methods:
                break
        self.assertTrue(history[0][1], 'first pass must remove the checkfile')
        self.assertIn('checkfile=None', history[0][0])
        self.assertFalse(history[0][2], 'first pass must resubmit, not give up')
        self.assertFalse(history[0][3], 'GL401 projection must not be reported non-retryable')
        self.assertTrue(history[-1][2], 'recurring GL401 after checkfile removal must terminate')
        self.assertIn('all_attempted', history[-1][0])
        self.assertLessEqual(len(history), 2, f'checkfile removed once then terminate: {history}')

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

    def render_gaussian_scf_route(self, trsh_keyword, ess_trsh_methods):
        """
        Render the route of an optimization with the given troubleshooting state, as the Gaussian adapter
        composes it, and return the ``scf=(...)`` parameters it carries.
        """
        project_directory = tempfile.mkdtemp(prefix='test_trsh_scf_route_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        job = GaussianAdapter(execution_type='incore', job_type='opt',
                              level=Level(method='wb97xd', basis='def2tzvp'), project='test',
                              project_directory=project_directory,
                              species=[ARCSpecies(label='H2O', xyz=['O 0.0 0.0 0.0\nH 0.0 0.0 0.97\nH 0.94 0.0 -0.24'])],
                              testing=True, fine=False, ess_trsh_methods=list(ess_trsh_methods),
                              args={'trsh': {'trsh': list(trsh_keyword)}})
        job.write_input_file()
        with open(os.path.join(job.local_path, settings['input_filenames']['gaussian']), 'r') as f:
            route = next(line for line in f if line.startswith('#'))
        return [parameter for group in re.findall(r'scf=\((.*?)\)', route) for parameter in group.split(',')]

    def test_trsh_ess_job_gaussian_scf_qc_progression(self):
        """
        Simulate a Gaussian job that persistently fails SCF convergence, feeding the returned
        ess_trsh_methods back into trsh_ess_job() as the scheduler does on each retry. Gaussian's failure is
        decided from the route the adapter renders for the retry: it fails in l508 when the route carries
        qc or xqc, and in l502 otherwise.

        The ladder must reach its remaining rungs after the quadratically convergent step failed in l508, with
        no qc or xqc in any later route, and 'no_xqc' recorded exactly once.
        """
        scf_status = {'keywords': ['SCF', 'GL502', 'NoSymm'], 'error': 'Unconverged SCF'}
        xqc_status = {'keywords': ['no_xqc', 'GL508'], 'error': 'Unconverged'}
        ess_trsh_methods, trsh_keyword, routes = list(), list(), list()
        job_status = scf_status
        for _ in range(30):
            output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, \
                trsh_keyword, memory, shift, cpu_cores, couldnt_trsh = \
                trsh.trsh_ess_job('ethanol', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None, job_status,
                                  'opt', 'gaussian', False, 16, 2, 8, ess_trsh_methods)
            if couldnt_trsh or 'all_attempted' in ess_trsh_methods:
                break
            route_scf = self.render_gaussian_scf_route(trsh_keyword, ess_trsh_methods)
            routes.append(route_scf)
            job_status = xqc_status if any('qc' in parameter.lower() for parameter in route_scf) else scf_status
            self.assertLessEqual(ess_trsh_methods.count('no_xqc'), 1, f'no_xqc re-appended: {ess_trsh_methods}')
        else:
            self.fail(f'Gaussian SCF troubleshooting cycle did not terminate: {ess_trsh_methods}')
        self.assertIn('no_xqc', ess_trsh_methods)
        qc_index = next(i for i, parameters in enumerate(routes) if any('qc' in p.lower() for p in parameters))
        for parameters in routes[qc_index + 1:]:
            self.assertFalse(any('qc' in parameter.lower() for parameter in parameters),
                             f'qc or xqc is still on the route after it failed in l508: {parameters}')
        for method in ('scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)', 'guess=INDO',
                       'scf=(Fermi)', 'scf=(Noincfock)', 'scf=(NoVarAcc)'):
            self.assertIn(method, ess_trsh_methods, f'the SCF ladder never reached {method}: {ess_trsh_methods}')

    def test_trsh_ess_job_gaussian_l508_without_a_recorded_qc(self):
        """
        A link 508 failure of a job that never asked for qc (Gaussian ran the quadratically convergent step on its
        own after a failed link 502) records no_xqc, adds no qc, and continues down the ladder.
        """
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['no_xqc', 'GL508'], 'error': 'Unconverged'},
                                'opt', 'gaussian', False, 16, 2, 8, [])
        self.assertFalse(out[11])
        self.assertIn('no_xqc', out[1])
        self.assertNotIn('scf=(qc)', out[1])
        self.assertIn('scf=(CDIIS,NDamp=30)', out[1])

    def test_scf_ladder_final_rung_is_self_consistent(self):
        """The final SCF rung adds Fermi broadening, which needs DIIS, so NoDIIS is not part of its route."""
        ess_trsh_methods = ['no_xqc', 'scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)', 'guess=INDO']
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'},
                                'opt', 'gaussian', False, 16, 2, 8, ess_trsh_methods)
        self.assertIn('scf=(Fermi)', out[1])
        route_scf = [kw for kw in out[7] if kw.startswith('scf=')][-1]
        self.assertIn('Fermi', route_scf)
        self.assertNotIn('NoDIIS', route_scf)
        self.assertIn('CDIIS,NDamp=30', route_scf)

    def _run_gaussian_ladder(self, keywords, error, n=10, is_ts=False, fine=False, job_type='opt',
                             method='wb97xd'):
        """
        Drive trsh_ess_job() repeatedly for a Gaussian job that keeps failing with the same
        (keywords, error), feeding ess_trsh_methods back in as the scheduler does. Returns the
        list of (ess_trsh_methods snapshot, couldnt_trsh) tuples, one per retry, stopping once
        the cycle gives up or emits 'all_attempted'.
        """
        job_status = {'keywords': keywords, 'error': error}
        ess_trsh_methods, history = list(), list()
        for _ in range(n):
            out = trsh.trsh_ess_job('lbl', {'method': method, 'basis': 'def2tzvp'}, None, job_status,
                                    job_type, 'gaussian', fine, 16, 2, 8, ess_trsh_methods, is_ts=is_ts)
            ess_trsh_methods, fine, couldnt_trsh = out[1], out[6], out[11]
            history.append((list(ess_trsh_methods), couldnt_trsh))
            if couldnt_trsh or 'all_attempted' in ess_trsh_methods:
                break
        return history

    @staticmethod
    def _distinct_opts(history):
        """Distinct opt=(...) remedies in first-seen (escalation) order across a ladder history."""
        distinct = []
        for snap, _ in history:
            for m in snap:
                if m.startswith('opt=') and m not in distinct:
                    distinct.append(m)
        return distinct

    def test_trsh_ess_job_gaussian_inaccurate_quadrature_ladder(self):
        """
        Pin the InaccurateQuadrature (Gaussian l502 CalDSu) remedy ladder so the removal of the
        dead 'int=ultrafine' branch in trsh_keyword_inaccurate_quadrature is provably behavior
        preserving. Expected escalation, one remedy per retry, then termination:
            int=grid=300590 -> scf=(NoVarAcc) -> guess=INDO -> all_attempted.
        """
        history = self._run_gaussian_ladder(['InaccurateQuadrature', 'GL502'], 'Inaccurate quadrature in CalDSu')
        ess_snapshots = [snap for snap, _ in history]
        self.assertEqual(ess_snapshots, [
            ['int=(Acc2E=14)', 'int=grid=300590'],
            ['int=(Acc2E=14)', 'int=grid=300590', 'scf=(NoVarAcc)'],
            ['int=(Acc2E=14)', 'int=grid=300590', 'scf=(NoVarAcc)', 'guess=INDO'],
            ['int=(Acc2E=14)', 'int=grid=300590', 'scf=(NoVarAcc)', 'guess=INDO', 'all_attempted'],
        ])
        self.assertTrue(history[-1][1])

    def test_trsh_ess_job_gaussian_maxoptcycles_ladder_minimization(self):
        """
        MaxOptCycles ladder for a minimization (is_ts=False):
            maxcycle=200 -> recalcfc=5 -> calcall -> all_attempted.
        """
        history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'], 'Maximum optimization cycles reached.')
        self.assertEqual([snap for snap, _ in history][0], ['int=(Acc2E=14)', 'opt=(maxcycle=200)'])
        self.assertEqual(self._distinct_opts(history),
                         ['opt=(maxcycle=200)', 'opt=(recalcfc=5)', 'opt=(calcall)'])
        self.assertIn('all_attempted', history[-1][0])
        self.assertFalse(any('GDIIS' in method or 'GEDIIS' in method or 'RFO' in method
                             for snapshot, _ in history for method in snapshot))

    def test_trsh_ess_job_gaussian_maxoptcycles_ladder_ts(self):
        """
        MaxOptCycles ladder for a TS (is_ts=True):
            maxcycle=200 -> recalcfc=5 -> calcall -> all_attempted.
        """
        history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'],
                                            'Maximum optimization cycles reached.', is_ts=True)
        distinct = self._distinct_opts(history)
        self.assertEqual(distinct, ['opt=(maxcycle=200)', 'opt=(recalcfc=5)', 'opt=(calcall)'])
        self.assertIn('all_attempted', history[-1][0])

    def test_trsh_ess_job_gaussian_maxoptcycles_ladder_without_analytic_hessian(self):
        """A method without analytic second derivatives (rocbs-qb3) gets no Hessian-recompute rung."""
        history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'], 'Maximum optimization cycles reached.',
                                            method='rocbs-qb3', job_type='composite')
        self.assertEqual(self._distinct_opts(history), ['opt=(maxcycle=200)'])
        self.assertIn('all_attempted', history[-1][0])
        ts_history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'], 'Maximum optimization cycles reached.',
                                               method='rocbs-qb3', job_type='composite', is_ts=True)
        self.assertEqual(self._distinct_opts(ts_history), ['opt=(maxcycle=200)'])

    def test_trsh_ess_job_gaussian_opt_ladder_is_gated_by_job_type(self):
        """
        An opt ladder remedy never reaches a job that does not optimize, and a relaxed scan, which uses
        modredundant coordinates, never gets Cartesian coordinates.
        """
        for job_type in ('sp', 'conf_sp', 'freq', 'irc'):
            for keywords in (['MaxOptCycles', 'GL9999'], ['Unconverged', 'GL9999'], ['InternalCoordinateError', 'GL103']):
                history = self._run_gaussian_ladder(keywords, 'error', job_type=job_type, is_ts=True, fine=True)
                for snapshot, _ in history:
                    self.assertFalse(any('opt=' in m or m == 'cartesian' for m in snapshot),
                                     f'{job_type} {keywords} gained an optimization remedy: {snapshot}')
        for keywords in (['MaxOptCycles', 'GL9999'], ['InternalCoordinateError', 'GL103'], ['ZMat', 'GL716']):
            history = self._run_gaussian_ladder(keywords, 'error', job_type='scan', is_ts=True, fine=True)
            for snapshot, _ in history:
                self.assertNotIn('cartesian', snapshot)
        scan_history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'], 'error', job_type='scan')
        self.assertEqual(self._distinct_opts(scan_history),
                         ['opt=(maxcycle=200)', 'opt=(recalcfc=5)', 'opt=(calcall)'])

    def test_trsh_ess_job_gaussian_cc_maxcycles_is_not_an_optimization_remedy(self):
        """
        Coupled-cluster amplitudes that fail to converge (link 913) get a higher iteration limit for any job
        type, and never an opt= keyword, even for a single point.
        """
        for job_type in ('sp', 'opt'):
            history = self._run_gaussian_ladder(['CCMaxCycles', 'GL913'], 'cc did not converge', job_type=job_type,
                                                method='ccsd(t)')
            self.assertEqual([snap for snap, _ in history],
                             [['int=(Acc2E=14)', 'cc_maxcyc=100'],
                              ['int=(Acc2E=14)', 'cc_maxcyc=100', 'cc_maxcyc=200'],
                              ['int=(Acc2E=14)', 'cc_maxcyc=100', 'cc_maxcyc=200', 'all_attempted']])
            self.assertFalse(any('opt=' in m for snap, _ in history for m in snap))

    def test_trsh_ess_job_gaussian_unconverged_recomputes_the_hessian(self):
        """
        A generic l9999 failure gets a better Hessian rather than a tightened convergence: no fine grid is
        switched on, and the cycle limit is not blamed.
        """
        history = self._run_gaussian_ladder(['Unconverged', 'GL9999'], 'Unconverged', fine=False)
        self.assertEqual(self._distinct_opts(history), ['opt=(recalcfc=5)', 'opt=(calcall)'])
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['Unconverged', 'GL9999'], 'error': 'Unconverged'},
                                'opt', 'gaussian', False, 16, 2, 8, [])
        self.assertFalse(out[6])
        self.assertNotIn('fine', out[1])

    def test_trsh_ess_job_gaussian_disp_unconverged_drops_tight(self):
        """A displacement-only MaxOptCycles failure records no_tight, and the maxcycle rung still applies."""
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['MaxOptCycles', 'GL9999', 'DispUnconverged'], 'error': 'e'},
                                'opt', 'gaussian', True, 16, 2, 8, [])
        self.assertFalse(out[11])
        self.assertIn('no_tight', out[1])
        self.assertIn('opt=(maxcycle=200)', out[1])

    def test_trsh_ess_job_gaussian_memory_request(self):
        """
        An out-of-memory failure that names the memory it needs (%mem=N MW, 8 MB per word) raises the queue
        memory to cover it through the %mem headroom, refuses when the node cannot hold it, and falls back to
        doubling when the request is already covered.
        """
        label, level = 'lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}
        cap = settings['default_job_settings']['job_max_server_node_memory_allocation'] * \
            settings['servers']['server2']['memory']
        status = {'keywords': ['Memory'], 'error': 'Gaussian requires at least %mem=2000MW to complete this step.'}
        out = trsh.trsh_ess_job(label, level, 'server2', status, 'opt', 'gaussian', False, 4, 2, 8, [])
        headroom = settings['gaussian_memory_headroom_fractions'][0]
        self.assertFalse(out[11])
        self.assertIn('memory', out[1])
        input_mib = math.floor(math.ceil(out[8] * MEMORY_GB_TO_MIB * DEFAULT_JOB_MEMORY_OVERHEAD) * headroom)
        self.assertGreaterEqual(input_mib, 2000 * 8)
        below_mib = math.floor(math.ceil((out[8] - 1) * MEMORY_GB_TO_MIB * DEFAULT_JOB_MEMORY_OVERHEAD) * headroom)
        self.assertLess(below_mib, 2000 * 8)

        huge = {'keywords': ['Memory'], 'error': f'Gaussian requires at least %mem={int(cap * 1024)}MW to complete this step.'}
        out = trsh.trsh_ess_job(label, level, 'server2', huge, 'opt', 'gaussian', False, 4, 2, 8, [])
        self.assertTrue(out[11])
        self.assertTrue(any('requires about' in e and 'above the configured node-memory cap' in e for e in out[0]))

        covered = {'keywords': ['Memory'], 'error': 'Gaussian requires at least %mem=10MW to complete this step.'}
        out = trsh.trsh_ess_job(label, level, 'server2', covered, 'opt', 'gaussian', False, 4, 2, 8, [])
        self.assertFalse(out[11])
        self.assertEqual(out[8], 8)

    def test_gaussian_method_has_analytic_hessian(self):
        """Only the methods without analytic second derivatives are reported as such, whatever their case."""
        self.assertFalse(trsh.gaussian_method_has_analytic_hessian('rocbs-qb3'))
        self.assertFalse(trsh.gaussian_method_has_analytic_hessian('ROCBS-QB3'))
        for method in ('wb97xd', 'cbs-qb3', 'ccsd(t)', 'mp2'):
            self.assertTrue(trsh.gaussian_method_has_analytic_hessian(method))

    def test_get_scf_route_parameters(self):
        """The merged SCF parameters keep their order, appear once, and are self-consistent."""
        self.assertEqual(trsh.get_scf_route_parameters(['x', 'scf=(qc)', 'scf=(NoDIIS)', 'scf=(qc)']),
                         ['qc', 'NoDIIS'])
        self.assertEqual(trsh.get_scf_route_parameters(['scf=(NoDIIS)', 'scf=(Fermi)', 'scf=(Noincfock)']),
                         ['Fermi', 'Noincfock'])
        self.assertEqual(trsh.get_scf_route_parameters(['scf=(CDIIS,NDamp=30)']), ['CDIIS', 'NDamp=30'])
        self.assertEqual(trsh.get_scf_route_parameters(['scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)']),
                         ['NDamp=30', 'NoDIIS', 'Damp'])
        self.assertEqual(trsh.get_scf_route_parameters(['scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)', 'scf=(Fermi)']),
                         ['CDIIS', 'NDamp=30', 'Fermi'])
        self.assertEqual(trsh.get_scf_route_parameters(['int=(Acc2E=14)']), [])

    def test_scf_ladder_first_rung_is_qc(self):
        """The first retry of a link 502 failure asks for qc, and no rung raises the SCF cycle limit."""
        level = {'method': 'wb97xd', 'basis': 'def2tzvp'}
        status = {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'}
        methods = []
        for expected in ('scf=(qc)', 'scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)', 'guess=INDO', 'scf=(Fermi)'):
            out = trsh.trsh_ess_job('lbl', level, None, status, 'opt', 'gaussian', False, 16, 2, 8, methods)
            self.assertFalse(out[11])
            methods = out[1]
            self.assertIn(expected, methods)
            self.assertFalse(any('MaxCycle' in keyword for keyword in out[7]), out[7])
        self.assertEqual({kw for kw in out[7] if kw.startswith('scf=')},
                         {'scf=(qc,CDIIS,NDamp=30,Fermi,Noincfock,NoVarAcc)'})

    def test_scf_ladder_accepts_a_legacy_maxcycle_remedy(self):
        """A recorded scf=(MaxCycle=512) remedy is merged into the route and the ladder carries on from qc."""
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'},
                                'opt', 'gaussian', False, 16, 2, 8, ['scf=(MaxCycle=512)'])
        self.assertFalse(out[11])
        self.assertIn('scf=(qc)', out[1])
        self.assertEqual({kw for kw in out[7] if kw.startswith('scf=')}, {'scf=(MaxCycle=512,qc)'})

    def test_the_damping_rung_uses_cdiis(self):
        """The damping rung asks for CDIIS with damping, and the NoDIIS rung that follows keeps damping without CDIIS."""
        methods = ['no_xqc']
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'},
                                'opt', 'gaussian', False, 16, 2, 8, methods)
        self.assertIn('scf=(CDIIS,NDamp=30)', out[1])
        self.assertEqual({kw for kw in out[7] if kw.startswith('scf=')}, {'scf=(CDIIS,NDamp=30)'})
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'},
                                'opt', 'gaussian', False, 16, 2, 8, out[1])
        self.assertEqual({kw for kw in out[7] if kw.startswith('scf=')}, {'scf=(NDamp=30,NoDIIS,Damp)'})

    def test_guess_indo_stays_in_the_route_of_later_scf_rungs(self):
        """The INDO guess applied by one rung is still in the route of the Fermi rung and of any later retry."""
        methods = ['no_xqc', 'scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)']
        status = {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'}
        level = {'method': 'wb97xd', 'basis': 'def2tzvp'}
        out = trsh.trsh_ess_job('lbl', level, None, status, 'opt', 'gaussian', False, 16, 2, 8, methods)
        self.assertIn('guess=INDO', out[7])
        out = trsh.trsh_ess_job('lbl', level, None, status, 'opt', 'gaussian', False, 16, 2, 8, out[1])
        self.assertIn('scf=(Fermi)', out[1])
        self.assertEqual(out[7].count('guess=INDO'), 1)
        out = trsh.trsh_ess_job('lbl', level, None, {'keywords': ['MaxOptCycles', 'GL9999'], 'error': 'e'},
                                'opt', 'gaussian', False, 16, 2, 8, out[1])
        self.assertEqual(out[7].count('guess=INDO'), 1)

    def test_get_gaussian_cc_maxcyc_target(self):
        """The iteration limit is an option of a CC, QCI, BD or CI method and a route keyword of a composite one."""
        for method in ('ccsd', 'CCSD(T)', 'uccsd(t)', 'roccsd(t)', 'qcisd(t)', 'ccd', 'bd(t)', 'cisd', 'cid',
                       'ccsd(t,maxcyc=100)'):
            self.assertEqual(trsh.get_gaussian_cc_maxcyc_target(method), 'method', method)
        for method in ('cbs-qb3', 'rocbs-qb3', 'G4', 'g4mp2'):
            self.assertEqual(trsh.get_gaussian_cc_maxcyc_target(method), 'ccsd', method)
        for method in ('cbs-apno', 'g1', 'g2', 'g2mp2', 'g3', 'g3mp2b3'):
            self.assertEqual(trsh.get_gaussian_cc_maxcyc_target(method), 'qcisd', method)
        for method in ('wb97xd', 'mp2', 'cbs-4m', 'w1u', 'w1ro', 'w1bd', 'ccsd(t)-f12', 'ccsdt', ''):
            self.assertIsNone(trsh.get_gaussian_cc_maxcyc_target(method), method)

    def test_cc_maxcycles_of_a_method_without_an_iteration_limit_is_refused(self):
        """A coupled-cluster failure of a method that takes no iteration limit is refused, with no remedy recorded."""
        status = {'keywords': ['CCMaxCycles', 'GL913'], 'error': 'cc did not converge'}
        for method in ('ccsd(t)-f12', 'cbs-4m', 'w1u'):
            out = trsh.trsh_ess_job('lbl', {'method': method, 'basis': 'cc-pvdz'}, None, status,
                                    'sp', 'gaussian', False, 16, 2, 8, [])
            self.assertTrue(out[11], method)
            self.assertEqual(out[1], [], method)
            self.assertTrue(any('non-retryable "CCMaxCycles"' in e for e in out[0]), method)
        for method in ('cbs-qb3', 'g4', 'cbs-apno', 'ccsd(t)'):
            out = trsh.trsh_ess_job('lbl', {'method': method, 'basis': 'cc-pvdz'}, None, status,
                                    'composite' if 'cbs' in method or method == 'g4' else 'sp',
                                    'gaussian', False, 16, 2, 8, [])
            self.assertFalse(out[11], method)
            self.assertIn('cc_maxcyc=100', out[1], method)

    @staticmethod
    def gaussian_log_lines(steps):
        """
        Render the lines of a minimal Gaussian optimization log with one geometry step per ``(x, energy)``
        tuple. A ``None`` energy is a step whose SCF did not converge. The geometry is two atoms, the second at
        ``(x, 2x, -x)`` Angstrom, so that a wrong table column is noticed.
        """
        lines = [' Entering Gaussian System, Link 0=g16\n']
        for x, energy in steps:
            lines += ['                         Standard orientation:                         \n',
                      ' ---------------------------------------------------------------------\n',
                      ' Center     Atomic      Atomic             Coordinates (Angstroms)\n',
                      ' Number     Number       Type             X           Y           Z\n',
                      ' ---------------------------------------------------------------------\n',
                      '      1          1           0        0.000000    0.000000    0.000000\n',
                      f'      2          1           0        {x:.6f}    {2 * x:.6f}    {-x:.6f}\n',
                      ' ---------------------------------------------------------------------\n']
            if energy is not None:
                lines.append(f' SCF Done:  E(RB3LYP) =  {energy:.9f}     A.U. after   10 cycles\n')
        return lines

    def write_gaussian_log(self, steps):
        directory = tempfile.mkdtemp(prefix='test_trsh_restart_step_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        path = os.path.join(directory, 'output.out')
        with open(path, 'w') as f:
            f.writelines(self.gaussian_log_lines(steps))
        return path

    def test_get_gaussian_opt_steps(self):
        """The steps of a log carry their SCF energy, and a failed SCF has no energy."""
        steps = trsh.get_gaussian_opt_steps(self.gaussian_log_lines([(0.8, -1.10), (0.7, -1.12), (0.6, None)]))
        self.assertEqual([step['energy'] for step in steps], [-1.10, -1.12, None])
        self.assertEqual(sorted(steps[0]), ['energy', 'line'])
        self.assertEqual(trsh.get_gaussian_opt_steps(['nothing here\n']), [])

    def test_the_restart_step_follows_the_kind_of_failure(self):
        """
        An SCF failure restarts from the last step whose SCF converged, an Unconverged failure of a minimum from
        the lowest-energy step, and a MaxOptCycles failure from the last step.
        """
        steps = [(0.80, -1.10), (0.70, -1.15), (0.60, -1.12), (0.50, None)]
        path = self.write_gaussian_log(steps)
        for keywords in (['SCF', 'GL502', 'NoSymm'], ['no_xqc', 'GL508']):
            xyz = trsh.get_gaussian_restart_xyz(path, keywords=keywords, is_ts=False)
            self.assertEqual(xyz['coords'][1], (0.60, 1.20, -0.60), str(keywords))
        xyz = trsh.get_gaussian_restart_xyz(path, keywords=['Unconverged', 'GL9999'], is_ts=False)
        self.assertEqual(xyz['coords'][1], (0.70, 1.40, -0.70))
        xyz = trsh.get_gaussian_restart_xyz(path, keywords=['MaxOptCycles', 'GL9999'], is_ts=False)
        self.assertEqual(xyz['coords'][1], (0.50, 1.00, -0.50))
        xyz = trsh.get_gaussian_restart_xyz(path, keywords=['ZMat', 'GL716'], is_ts=False)
        self.assertEqual(xyz['coords'][1], (0.50, 1.00, -0.50))

    def test_the_lowest_energy_step_is_used_only_when_the_scf_energy_is_the_optimized_energy(self):
        """
        The lowest ``SCF Done`` energy picks the restart step after an Unconverged failure only when that energy
        is the one being optimized. For a correlated wavefunction method it is the Hartree-Fock reference energy,
        so the last step is used.
        """
        path = self.write_gaussian_log([(0.80, -1.10), (0.70, -1.15), (0.60, -1.12)])
        keywords = ['Unconverged', 'GL9999']
        self.assertEqual(trsh.get_gaussian_restart_xyz(path, keywords=keywords, is_ts=False,
                                                      energy_is_scf_energy=True)['coords'][1][0], 0.70)
        self.assertEqual(trsh.get_gaussian_restart_xyz(path, keywords=keywords, is_ts=False,
                                                      energy_is_scf_energy=False)['coords'][1][0], 0.60)
        self.assertEqual(trsh.get_gaussian_restart_xyz(path, keywords=['SCF', 'GL502'], is_ts=False,
                                                      energy_is_scf_energy=False)['coords'][1][0], 0.60)

    def test_the_restart_geometry_is_the_table_of_the_chosen_step(self):
        """
        On real Gaussian logs the geometry read from the chosen step equals what ``parse_geometry`` reads from
        the log cut just before the next step, so a table read with the wrong columns or at the wrong step is
        caught.
        """
        for name in ('converged', 'maxsteps', 'inaccurate_quadrature', 'l123_deltax', 'l913', 'l9999'):
            path = os.path.join(ARC_TESTING_PATH, 'trsh', 'gaussian', f'{name}.out')
            with open(path, 'r') as f:
                lines = f.readlines()
            steps = trsh.get_gaussian_opt_steps(lines)
            if not steps:
                continue
            for keywords in (['MaxOptCycles'], ['SCF'], ['Unconverged']):
                index = trsh.select_gaussian_restart_step(steps, keywords=keywords, is_ts=False)
                if index is None:
                    continue
                end = steps[index + 1]['line'] if index + 1 < len(steps) else len(lines)
                directory = tempfile.mkdtemp(prefix='test_trsh_restart_table_')
                self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
                truncated = os.path.join(directory, 'truncated.out')
                with open(truncated, 'w') as f:
                    f.writelines(lines[:end])
                self.assertEqual(trsh.get_gaussian_restart_xyz(path, keywords=keywords, is_ts=False),
                                 parse_geometry(log_file_path=truncated), f'{name} {keywords}')
        path = os.path.join(ARC_TESTING_PATH, 'trsh', 'gaussian', 'maxsteps.out')
        with open(path, 'r') as f:
            self.assertGreater(len(trsh.get_gaussian_opt_steps(f.readlines())), 1)

    def test_an_unusable_table_of_the_chosen_step_falls_back_to_the_previous_complete_table(self):
        """
        If the orientation table of the chosen step is cut by the end of the log, or has a malformed row, the
        restart geometry is the last complete table before it.
        """
        lines = self.gaussian_log_lines([(0.80, -1.10), (0.70, -1.15), (0.60, None)])
        last_header = max(index for index, line in enumerate(lines) if 'Standard orientation:' in line)
        cut = lines[:last_header + 7]
        malformed = list(lines)
        malformed[last_header + 6] = '      2          1           0        abc    def    ghi\n'
        directory = tempfile.mkdtemp(prefix='test_trsh_restart_fallback_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        for name, content in (('cut', cut), ('malformed', malformed)):
            path = os.path.join(directory, f'{name}.out')
            with open(path, 'w') as f:
                f.writelines(content)
            self.assertEqual(len(trsh.get_gaussian_opt_steps(content)), 3, name)
            xyz = trsh.get_gaussian_restart_xyz(path, keywords=['MaxOptCycles', 'GL9999'], is_ts=False)
            self.assertEqual(xyz['coords'][1], (0.70, 1.40, -0.70), name)

    def test_a_ts_restarts_from_its_last_geometry_only_after_running_out_of_cycles(self):
        """Any other failure of a TS restarts from its input geometry."""
        path = self.write_gaussian_log([(0.80, -1.10), (0.70, -1.15), (0.60, None)])
        xyz = trsh.get_gaussian_restart_xyz(path, keywords=['MaxOptCycles', 'GL9999'], is_ts=True)
        self.assertAlmostEqual(xyz['coords'][1][0], 0.60, places=5)
        for keywords in (['SCF', 'GL502'], ['no_xqc', 'GL508'], ['Unconverged', 'GL9999'],
                         ['InternalCoordinateError', 'GL103'], ['ZMat', 'GL716']):
            self.assertIsNone(trsh.get_gaussian_restart_xyz(path, keywords=keywords, is_ts=True), str(keywords))

    def test_no_restart_step_without_a_converged_step_or_any_step(self):
        """A log whose first SCF failed, or that has no geometry step, restarts from the input geometry."""
        path = self.write_gaussian_log([(0.80, None)])
        self.assertIsNone(trsh.get_gaussian_restart_xyz(path, keywords=['SCF', 'GL502'], is_ts=False))
        self.assertIsNone(trsh.select_gaussian_restart_step([], keywords=['MaxOptCycles'], is_ts=False))
        steps = [{'line': 0, 'energy': None}]
        self.assertIsNone(trsh.select_gaussian_restart_step(steps, keywords=['Unconverged'], is_ts=False))

    def test_the_dropped_tight_criterion_is_reported(self):
        """Dropping opt=tight is logged as a warning that names the consequence for the frequencies."""
        with self.assertLogs('arc', level='WARNING') as captured:
            trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                              {'keywords': ['MaxOptCycles', 'GL9999', 'DispUnconverged'], 'error': 'e'},
                              'opt', 'gaussian', True, 16, 2, 8, [])
        self.assertTrue(any('opt=tight' in message and 'not tight' in message for message in captured.output))

    @staticmethod
    def _maxoptcycles_trsh(ess_trsh_methods, is_ts, fine):
        """One trsh_ess_job() retry for a MaxOptCycles (l9999) Gaussian opt; returns
        (ess_trsh_methods, trsh_keyword, couldnt_trsh)."""
        job_status = {'keywords': ['MaxOptCycles', 'GL9999'],
                      'error': 'Maximum optimization cycles reached.'}
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None, job_status,
                                'opt', 'gaussian', fine, 16, 2, 8, ess_trsh_methods, is_ts=is_ts)
        return out[1], out[7], out[11]

    def test_trsh_ess_job_gaussian_maxoptcycles_ladder_ts_fine_cartesian(self):
        """
        A FINE TS opt (is_ts=True, fine=True) that dead-ends on the l9999 "Optimization stopped"
        MaxOptCycles oscillation must switch to Cartesian coordinates EARLY - after the cheap
        maxcycle bump but before the expensive Hessian/algorithm escalation:
            maxcycle=200 -> cartesian -> recalcfc=5 -> calcall -> all_attempted.
        Cartesian is tried exactly once and is carried through (merged into) the rest of the route.
        """
        history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'],
                                            'Maximum optimization cycles reached.',
                                            is_ts=True, fine=True)
        snapshots = [snap for snap, _ in history]
        final_methods = snapshots[-1]
        self.assertIn('cartesian', final_methods,
                      f'cartesian was never tried for the fine TS opt oscillation: {final_methods}')
        self.assertEqual(final_methods.count('cartesian'), 1,
                         f'cartesian must be recorded exactly once: {final_methods}')
        self.assertLess(final_methods.index('opt=(maxcycle=200)'), final_methods.index('cartesian'))
        self.assertLess(final_methods.index('cartesian'), final_methods.index('opt=(recalcfc=5)'))
        ess, trsh_keyword, couldnt = self._maxoptcycles_trsh(
            ['int=(Acc2E=14)', 'opt=(maxcycle=200)'], is_ts=True, fine=True)
        self.assertIn('cartesian', ess)
        self.assertFalse(couldnt)
        self.assertIn('opt=(cartesian,maxcycle=200)', trsh_keyword)
        self.assertIn('all_attempted', final_methods)
        self.assertTrue(history[-1][1])
        self.assertFalse(any('GDIIS' in m for m in final_methods))

    def test_trsh_ess_job_gaussian_maxoptcycles_cartesian_gated(self):
        """
        The fine-TS-opt Cartesian remedy must NOT leak into the ground-state opt ladder
        (is_ts=False) nor the coarse TS opt ladder (fine=False) - both are unchanged. The
        recalcfc Hessian recompute (not cartesian) must be the second rung in those cases.
        """
        for is_ts, fine, tag in [(False, True, 'ground-state fine opt'),
                                 (True, False, 'coarse TS opt'),
                                 (False, False, 'ground-state coarse opt')]:
            ess, trsh_keyword, couldnt = self._maxoptcycles_trsh(
                ['int=(Acc2E=14)', 'opt=(maxcycle=200)'], is_ts=is_ts, fine=fine)
            self.assertNotIn('cartesian', ess, f'cartesian must not fire for a {tag}: {ess}')
            self.assertNotIn('opt=(cartesian)', trsh_keyword,
                             f'cartesian route must not appear for a {tag}: {trsh_keyword}')
            self.assertIn('opt=(recalcfc=5)', ess, f'{tag} must escalate to recalcfc: {ess}')

    def test_prioritize_opt_methods(self):
        """Only the most aggressive Hessian directive is kept, and the other parameters are untouched."""
        self.assertEqual(trsh.prioritize_opt_methods(['maxcycle=200', 'recalcfc=5', 'calcall', 'calcfc']),
                         ['maxcycle=200', 'calcall'])
        self.assertEqual(trsh.prioritize_opt_methods(['maxcycle=200', 'recalcfc=5', 'calcfc', 'cartesian']),
                         ['maxcycle=200', 'recalcfc=5', 'cartesian'])
        self.assertEqual(trsh.prioritize_opt_methods(['calcfc', 'maxcycle=200']), ['calcfc', 'maxcycle=200'])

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
