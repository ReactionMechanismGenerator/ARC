#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.adapters.gaussian module
"""

import copy
import logging
import math
import os
import re
import shutil
import tempfile
import unittest

from arc.common import read_yaml_file, save_yaml_file
from arc.job.adapters.gaussian import (STABILITY_KEYWORD,
                                       GaussianAdapter,
                                       fold_integral_options,
                                       get_integral_option_name,
                                       get_memory_headroom_fraction,
                                       needs_broken_symmetry_guess,
                                       pop_integral_options,
                                       set_cc_maxcyc,
                                       split_quadratic_scf_options,
                                       upgrade_legacy_gaussian_trsh_args)
from arc.job.factory import job_factory
from arc.level import Level
from arc.settings.settings import input_filenames, output_filenames, servers, submit_filenames
from arc.species import ARCSpecies
import arc.job.trsh as trsh


class TestGaussianAdapter(unittest.TestCase):
    """
    Contains unit tests for the GaussianAdapter class.
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapter_')
        cls.addClassCleanup(shutil.rmtree, cls.project_directory, ignore_errors=True)
        cls.job_1 = GaussianAdapter(execution_type='incore',
                                    job_type='composite',
                                    level=Level(method='cbs-qb3-paraskevas'),
                                    project='test',
                                    project_directory=cls.project_directory,
                                    species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                                    testing=True,
                                    args={'keyword': {'general': 'IOp(1/12=5,3/44=0)'}},
                                    )
        cls.job_2 = GaussianAdapter(execution_type='queue',
                                    job_type='opt',
                                    level=Level(method='wb97xd',
                                                basis='def2-TZVP',
                                                solvation_method='SMD',
                                                solvent='Water'),
                                    project='test',
                                    project_directory=cls.project_directory,
                                    species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3),
                                             ARCSpecies(label='spc2', xyz=['O 0 0 2'], multiplicity=3)],
                                    testing=True,
                                    )
        cls.job_3 = GaussianAdapter(execution_type='queue',
                                    job_type='opt',
                                    level=Level(method='wb97xd',
                                                basis='def2-TZVP',
                                                solvation_method='SMD',
                                                solvent='Water'),
                                    project='test',
                                    project_directory=cls.project_directory,
                                    species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                                    testing=True,
                                    )
        spc_4 = ARCSpecies(label='ethanol', xyz=["""C	1.1658210	-0.4043550	0.0000000
                                                    C	0.0000000	0.5518050	0.0000000
                                                    O	-1.1894600	-0.2141940	0.0000000
                                                    H	-1.9412580	0.3751850	0.0000000
                                                    H	2.1054020	0.1451160	0.0000000
                                                    H	1.1306240	-1.0387850	0.8830320
                                                    H	1.1306240	-1.0387850	-0.8830320
                                                    H	0.0476820	1.1930570	0.8835910
                                                    H	0.0476820	1.1930570	-0.8835910"""],
                           directed_rotors={'brute_force_sp': [[1, 2], [2, 3]]})
        spc_4.determine_rotors()  # also calls initialize_directed_rotors()
        cls.job_4 = GaussianAdapter(execution_type='queue',
                                    job_type='scan',
                                    level=Level(method='wb97xd',
                                                basis='def2-TZVP'),
                                    project='test',
                                    project_directory=cls.project_directory,
                                    species=[spc_4],
                                    rotor_index=0,
                                    testing=True,
                                    args={'block': {'general': 'additional\ngaussian\nblock'}},
                                    )
        cls.job_5 = GaussianAdapter(execution_type='queue',
                                    job_type='freq',
                                    level=Level(method='wb97xd',
                                                basis='def2-TZVP'),
                                    project='test',
                                    project_directory=cls.project_directory,
                                    species=[ARCSpecies(label='birad singlet',
                                                        xyz=['O 0 0 1'],
                                                        multiplicity=1,
                                                        number_of_radicals=2)],
                                    testing=True,
                                    )
        cls.job_6 = GaussianAdapter(execution_type='queue',
                                    job_type='optfreq',
                                    level=Level(method='wb97xd',
                                                basis='def2-TZVP'),
                                    project='test',
                                    project_directory=cls.project_directory,
                                    species=[ARCSpecies(label='anion', xyz=['O 0 0 1'], charge=-1, is_ts=False)],
                                    testing=True,
                                    )
        cls.job_7 = GaussianAdapter(execution_type='queue',
                                    job_type='irc',
                                    level=Level(method='wb97xd',
                                                basis='def2-TZVP'),
                                    project='test',
                                    project_directory=cls.project_directory,
                                    species=[ARCSpecies(label='IRC', xyz=['O 0 0 1'], is_ts=True, multiplicity=3)],
                                    irc_direction='reverse',
                                    testing=True,
                                    )
        cls.job_8 = GaussianAdapter(execution_type='queue',
                                    job_type='composite',
                                    level=Level(method='cbs-qb3-paraskevas'),
                                    project='test',
                                    project_directory=cls.project_directory,
                                    species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                                    testing=True,
                                    args={'keyword': {'general': 'IOp(1/12=5,3/44=0)'}},
                                    )
        cls.job_9 = GaussianAdapter(execution_type='local',
                            job_type='optfreq',
                            level=Level(method='wb97xd',
                                        basis='def2-TZVP'),
                            project='test',
                            project_directory=cls.project_directory,
                            species=[ARCSpecies(label='anion', xyz=['O 0 0 1'], charge=-1, is_ts=False)],
                            testing=True,
                            )
        cls.job_10 = GaussianAdapter(execution_type='local',
                            job_type='optfreq',
                            level=Level(method='wb97xd'),
                            fine=True,
                            project='test',
                            project_directory=cls.project_directory,
                            species=[ARCSpecies(label='anion', xyz=['O 0 0 1'], charge=-1, is_ts=False)],
                            testing=True,
                            args={'trsh': {'trsh': ['int=(Acc2E=14)']}},
                            )
        cls.job_opt_uff = GaussianAdapter(execution_type='incore',
                            job_type='opt',
                            level=Level(method='uff'),
                            project='test',
                            project_directory=cls.project_directory,
                            species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                            testing=True,
                            )
        cls.job_multi = GaussianAdapter(execution_type='incore',
                            job_type='opt',
                            level=Level(method='wb97xd',
                                        basis='def2-TZVP',
                                        solvation_method='SMD',
                                        solvent='Water'),
                            project='test',
                            project_directory=cls.project_directory,
                            species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multi_species='mltspc1', multiplicity=3),
                                    ARCSpecies(label='spc2', xyz=['O 0 0 2'], multi_species='mltspc1', multiplicity=3),
                                    ARCSpecies(label='ethanol', xyz=["""C	1.1658210	-0.4043550	0.0000000
                                                    C	0.0000000	0.5518050	0.0000000
                                                    O	-1.1894600	-0.2141940	0.0000000
                                                    H	-1.9412580	0.3751850	0.0000000
                                                    H	2.1054020	0.1451160	0.0000000
                                                    H	1.1306240	-1.0387850	0.8830320
                                                    H	1.1306240	-1.0387850	-0.8830320
                                                    H	0.0476820	1.1930570	0.8835910
                                                    H	0.0476820	1.1930570	-0.8835910"""],
                                                directed_rotors={'brute_force_sp': [[1, 2], [2, 3]]},multi_species='mltspc1'),
                                    ],
                            run_multi_species = True,
                            testing=True,
                            )

        # Setting up for ESS troubleshooting input file writing

        label = 'anion'
        level_of_theory = {'method': 'wb97xd'}
        server = 'server1'
        job_type = 'optfreq'
        software = 'gaussian'
        fine = True
        memory_gb = 16
        num_heavy_atoms = 2
        ess_trsh_methods = ['int=(Acc2E=14)']
        cpu_cores = 8

        # Gaussian: Checkfile error
        job_status = {'keywords': ['CheckFile']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        spc_11 = ARCSpecies(label='ethanol', xyz=["""C	1.1658210	-0.4043550	0.0000000
                                                    C	0.0000000	0.5518050	0.0000000
                                                    O	-1.1894600	-0.2141940	0.0000000
                                                    H	-1.9412580	0.3751850	0.0000000
                                                    H	2.1054020	0.1451160	0.0000000
                                                    H	1.1306240	-1.0387850	0.8830320
                                                    H	1.1306240	-1.0387850	-0.8830320
                                                    H	0.0476820	1.1930570	0.8835910
                                                    H	0.0476820	1.1930570	-0.8835910"""],
                           directed_rotors={'brute_force_sp': [[1, 2], [2, 3]]})
        cls.job_11 = GaussianAdapter(execution_type='local',
                            job_type='optfreq',
                            level=Level(method='wb97xd'),
                            fine=True,
                            ess_trsh_methods=ess_trsh_methods,
                            project='test',
                            project_directory=cls.project_directory,
                            species=[spc_11],
                            testing=True,
                            args=args
                            )
        
        # Gaussian: Checkfile error and SCF error
        # First SCF error - xqc,nosymm
        job_status = {'keywords': ['SCF', 'NoSymm']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_12 = GaussianAdapter(execution_type='local',
                                          job_type='optfreq',
                                          level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )
        
        # Gaussian: Additional SCF error
        # Second SCF error - Includes previous SCF error and NDamp=30
        job_status = {'keywords': ['SCF']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_13 = GaussianAdapter(execution_type='local',
                                          job_type='optfreq',
                                          level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )
        
        # Gaussian: Additional SCF error
        # Third SCF error - Includes previous SCF errors and NoDIIS
        job_status = {'keywords': ['SCF']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_14 = GaussianAdapter(execution_type='local',
                                          job_type='optfreq',
                                          level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )

        # Gaussian: Internal coordinate error including a checkfile error and SCF errors
        #           Job type is switched to opt
        job_status = {'keywords': ['InternalCoordinateError']}
        job_type_15 = 'opt' # Need to switch job types for this error
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                          job_type_15, software, fine, memory_gb,  
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_15 = GaussianAdapter(execution_type='local',
                                            job_type='opt',
                                            level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )

        # Gaussian: Checkfile error and SCF error
        # Fourth SCF error - Includes previous SCF errors and guess=INDO
        job_status = {'keywords': ['SCF', 'NoSymm', 'GL301']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_16 = GaussianAdapter(execution_type='local',
                                          job_type='opt',
                                          level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )
        
        # Gaussian: L9999 error, including MaxOptCycles and SCF error
        # Occures when max steps have exceeded during optimization
        job_status = {'keywords': ['L9999', 'MaxOptCycles', 'SCF']}
        ess_trsh_methods = ['']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                          job_type, software, fine, memory_gb,
                                                                          num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_17 = GaussianAdapter(execution_type='local',
                                            job_type='opt',
                                            level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )
        
        # Gaussian L502 error, including InaccurateQuadrature
        job_status = {'keywords': ['L502', 'InaccurateQuadrature']}
        ess_trsh_methods = ['']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                            job_type, software, fine, memory_gb,
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_18 = GaussianAdapter(execution_type='local',
                                            job_type='opt',
                                            level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )

        # Gaussian L502 Error (already troubleshooted with L502 error), excluding InaccurateQuadrature
        job_status = {'keywords': ['SCF', 'GL502', 'NoSymm']}
        ess_trsh_methods = ['scf=(qc)', 'scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)', 'guess=INDO', 'nosymm']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                            job_type, software, fine, memory_gb,
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_19 = GaussianAdapter(execution_type='local',
                                            job_type='opt',
                                            level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )

        # Gaussian L502 Error (already troubleshooted with L502 error), including InaccurateQuadrature
        job_status = {'keywords': ['GL502', 'InaccurateQuadrature']}
        ess_trsh_methods = ['scf=(qc)', 'scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)', 'guess=INDO', 'nosymm', 'int=grid=300590']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                            job_type, software, fine, memory_gb,
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_20 = GaussianAdapter(execution_type='local',
                                            job_type='opt',
                                            level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )
        
        # Gaussian L502 Error (already troubleshooted with L502 error), including InaccurateQuadrature
        job_status = {'keywords': ['GL502', 'InaccurateQuadrature']}
        ess_trsh_methods = ['scf=(qc)', 'scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)', 'guess=INDO', 'nosymm', 'int=grid=300590', 'scf=(NoVarAcc)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                            job_type, software, fine, memory_gb,
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_21 = GaussianAdapter(execution_type='local',
                                            job_type='opt',
                                            level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )
        
        # Gaussian MaxOptCycles error - Part 1
        # Intend to troubleshoot a MaxOptCycles error by adding opt=(maxcycle=200) to the input file
        job_status = {'keywords': ['MaxOptCycles']}
        ess_trsh_methods = ['']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                            job_type, software, fine, memory_gb,
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_22 = GaussianAdapter(execution_type='local',
                                            job_type='opt',
                                            level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )
        
        # Gaussian MaxOptCycles error - Part 2
        job_status = {'keywords': ['MaxOptCycles']}
        ess_trsh_methods = ['opt=(maxcycle=200)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                            job_type, software, fine, memory_gb,
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_23 = GaussianAdapter(execution_type='local',
                                            job_type='opt',
                                            level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )
        
        # Gaussian MaxOptCycles error - Part 3
        job_status = {'keywords': ['MaxOptCycles']}
        ess_trsh_methods = ['opt=(maxcycle=200)', 'opt=(recalcfc=5)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                            job_type, software, fine, memory_gb,
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
            
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = trsh_keyword
        cls.job_24 = GaussianAdapter(execution_type='local',
                                            job_type='opt',
                                            level=Level(method='wb97xd'),
                                            fine=True,
                                            ess_trsh_methods=ess_trsh_methods,
                                            project='test',
                                            project_directory=cls.project_directory,
                                            species=[spc_11],
                                            testing=True,
                                            args=args
                                            )
        

    def test_set_cpu_and_mem(self):
        """Test assigning number of cpu's and memory"""
        self.job_8.input_file_memory = None
        self.job_8.submit_script_memory = None
        self.job_8.submit_script_memory_mib = None
        self.job_8.server = 'server2'
        self.job_8.set_cpu_and_mem()
        self.assertEqual(self.job_8.cpu_cores, 8)
        self.assertEqual(self.job_8.submit_script_memory_mib, math.ceil(14 * 1024 * 1.1))
        self.assertLess(self.job_8.input_file_memory, self.job_8.submit_script_memory_mib)

    def test_set_input_file_memory(self):
        """Test setting the input_file_memory argument"""
        expected_memory = math.floor(math.ceil(14 * 1024 * 1.1) * 0.9)
        self.assertEqual(self.job_1.input_file_memory, expected_memory)
        self.assertEqual(self.job_2.input_file_memory, expected_memory)

    def test_set_input_file_memory_with_headroom_marker(self):
        """
        Test that a 'memory_headroom_<fraction>' marker in ess_trsh_methods lowers %mem
        while leaving the queue reservation (submit_script_memory_mib) unchanged.
        """
        jobs = [GaussianAdapter(execution_type='incore',
                                job_type='opt',
                                level=Level(method='wb97xd', basis='def2tzvp'),
                                project='test',
                                project_directory=self.project_directory,
                                species=[ARCSpecies(label='spc_headroom', xyz=['O 0 0 1'], multiplicity=3)],
                                testing=True,
                                ess_trsh_methods=ess_trsh_methods,
                                ) for ess_trsh_methods in (None, ['memory_headroom_0.6'])]
        self.assertEqual(jobs[0].submit_script_memory_mib, jobs[1].submit_script_memory_mib)
        self.assertEqual(jobs[1].input_file_memory, math.floor(jobs[1].submit_script_memory_mib * 0.6))
        self.assertLess(jobs[1].input_file_memory, jobs[0].input_file_memory)

    def test_memory_headroom_marker_not_in_trsh_keyword(self):
        """Test that a 'memory_headroom_<fraction>' marker never leaks into trsh_keyword / the
        rendered Gaussian input file, since it is only used to compute %mem."""
        job = GaussianAdapter(execution_type='incore',
                              job_type='opt',
                              level=Level(method='wb97xd', basis='def2tzvp'),
                              project='test',
                              project_directory=self.project_directory,
                              species=[ARCSpecies(label='spc_headroom_marker', xyz=['O 0 0 1'], multiplicity=3)],
                              testing=True,
                              ess_trsh_methods=['memory_headroom_0.6'],
                              )
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            content = f.read()
        self.assertNotIn('memory_headroom', content)
        shutil.rmtree(job.local_path, ignore_errors=True)

    def test_write_input_file_multi(self):
        """Test writing Gaussian input files"""
        self.job_multi.write_input_file()
        with open(os.path.join(self.job_multi.local_path, input_filenames[self.job_multi.job_adapter]), 'r') as f:
            content_multi = f.read()
        job_multi_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc) SCRF=(smd, Solvent=water) uwb97xd/def2tzvp   IOp(2/9=2000)   

spc1

0 3
O       0.00000000    0.00000000    1.00000000



--link1--
%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc) SCRF=(smd, Solvent=water) uwb97xd/def2tzvp   IOp(2/9=2000)   

spc2

0 3
O       0.00000000    0.00000000    2.00000000



--link1--
%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc) SCRF=(smd, Solvent=water) wb97xd/def2tzvp   IOp(2/9=2000)   

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""
        self.assertEqual(content_multi, job_multi_expected_input_file)

    def test_input_options_of_a_multi_species_deck(self):
        """Each species of a --Link1-- deck records the route of its own step"""
        self.job_multi.write_input_file()
        self.assertEqual(self.job_multi.input_options,
                         {'spc1': '#P opt=(calcfc) SCRF=(smd, Solvent=water) uwb97xd/def2tzvp   IOp(2/9=2000)',
                          'spc2': '#P opt=(calcfc) SCRF=(smd, Solvent=water) uwb97xd/def2tzvp   IOp(2/9=2000)',
                          'ethanol': '#P opt=(calcfc) SCRF=(smd, Solvent=water) wb97xd/def2tzvp   IOp(2/9=2000)'})

    def test_input_options_keep_the_basis_and_ecp_sections_after_the_geometry(self):
        """A gen or genecp level's basis and ECP sections are recorded after the route, the geometry is not"""
        gen = 'O 0\ncc-pvtz\n****\nH 0\ncc-pvdz\n****'
        genecp = 'I 0\nLANL2DZ\n****\nH 0\n6-31G(d)\n****\n\nI 0\nLANL2DZ'
        cases = (('opt', Level(method='b3lyp', basis='gen', args={'block': {'1': gen}}),
                  ARCSpecies(label='H2O', smiles='O'),
                  '#P opt=(calcfc)  b3lyp/gen   IOp(2/9=2000)\n\no 0\ncc-pvtz\n****\nh 0\ncc-pvdz\n****'),
                 ('sp', Level(method='b3lyp', basis='genecp', args={'block': {'1': genecp}}),
                  ARCSpecies(label='HI', smiles='I', xyz='H 0 0 0\nI 0 0 1.6'),
                  '#P integral=(grid=ultrafine, Acc2E=12) b3lyp/genecp   IOp(2/9=2000)    scf=(direct,tight)'
                  '\n\ni 0\nlanl2dz\n****\nh 0\n6-31g(d)\n****\n\ni 0\nlanl2dz'))
        for job_type, level, species, expected in cases:
            with self.subTest(basis=level.basis):
                job = GaussianAdapter(execution_type='queue',
                                      job_type=job_type,
                                      level=level,
                                      project='test',
                                      project_directory=tempfile.mkdtemp(prefix='input_options_gen_',
                                                                         dir=self.project_directory),
                                      species=[species],
                                      testing=True,
                                      )
                with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
                    deck = f.read()
                options = job.input_options[species.label]
                self.assertEqual(options, expected)
                self.assertIn('\n\n'.join(expected.split('\n\n')[1:]), deck)
                self.assertNotIn('%mem', options)
                self.assertNotIn(species.label, options)
                self.assertNotIn('0 1', options)

    def test_input_options_are_the_route_as_written(self):
        """The recorded options are the route of the deck, with ARC's defaults, the level's args and the remedies"""
        level = Level(method='wb97xd', basis='def2-TZVP', args={'keyword': {'general': 'Int=DKH2'}})
        for job_type, args in (('freq', None), ('sp', None), ('opt', {'keyword': {'scf': 'scf=(qc)'}})):
            with self.subTest(job_type=job_type):
                job = GaussianAdapter(execution_type='queue',
                                      job_type=job_type,
                                      level=level,
                                      args=args,
                                      project='test',
                                      project_directory=tempfile.mkdtemp(prefix='input_options_',
                                                                         dir=self.project_directory),
                                      species=[ARCSpecies(label='H2O', smiles='O')],
                                      testing=True,
                                      )
                with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
                    route = [line.strip() for line in f.read().splitlines() if line.startswith('#P')][0]
                options = job.input_options['H2O']
                self.assertEqual(options, route)
                self.assertEqual(options.lower().count('int'), 1)
                self.assertIn('dkh2', options)
                if args is not None:
                    self.assertIn('scf=(qc)', options)


    def test_write_input_file(self):
        """Test writing Gaussian input files"""
        self.job_1.write_input_file()
        with open(os.path.join(self.job_1.local_path, input_filenames[self.job_1.job_adapter]), 'r') as f:
            content_1 = f.read()
        job_1_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc)  cbs-qb3   IOp(2/9=2000) IOp(1/12=5,3/44=0)  

spc1

0 3
O       0.00000000    0.00000000    1.00000000


"""
        self.assertEqual(content_1, job_1_expected_input_file)

        self.job_3.write_input_file()
        with open(os.path.join(self.job_3.local_path, input_filenames[self.job_3.job_adapter]), 'r') as f:
            content_3 = f.read()
        job_3_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc) SCRF=(smd, Solvent=water) uwb97xd/def2tzvp   IOp(2/9=2000)   

spc1

0 3
O       0.00000000    0.00000000    1.00000000


"""
        self.assertEqual(content_3, job_3_expected_input_file)

        self.job_4.write_input_file()
        with open(os.path.join(self.job_4.local_path, input_filenames[self.job_4.job_adapter]), 'r') as f:
            content_4 = f.read()
        job_4_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,maxStep=5,modredundant,noeigentest) integral=(grid=ultrafine, Acc2E=12) wb97xd/def2tzvp   IOp(2/9=2000)    scf=(direct,tight)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100

D 5 1 2 3 S 45 8.0


additional
gaussian
block


"""
        self.assertEqual(content_4, job_4_expected_input_file)

        self.job_5.write_input_file()
        with open(os.path.join(self.job_5.local_path, input_filenames[self.job_5.job_adapter]), 'r') as f:
            content_5 = f.read()
        job_5_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P  uwb97xd/def2tzvp freq IOp(7/33=1)  integral=(grid=ultrafine, Acc2E=12)  IOp(2/9=2000)    scf=(direct,tight)

birad_singlet

0 1
O       0.00000000    0.00000000    1.00000000


"""
        self.assertEqual(content_5, job_5_expected_input_file)

        self.job_6.write_input_file()
        with open(os.path.join(self.job_6.local_path, input_filenames[self.job_6.job_adapter]), 'r') as f:
            content_6 = f.read()
        job_6_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc)  uwb97xd/def2tzvp   IOp(2/9=2000)   

anion

-1 2
O       0.00000000    0.00000000    1.00000000


"""
        self.assertEqual(content_6, job_6_expected_input_file)

        self.job_7.write_input_file()
        with open(os.path.join(self.job_7.local_path, input_filenames[self.job_7.job_adapter]), 'r') as f:
            content_7 = f.read()
        job_7_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P irc=(CalcAll,maxpoints=50,reverse,stepsize=7)  uwb97xd/def2tzvp   IOp(2/9=2000)   

IRC

0 3
O       0.00000000    0.00000000    1.00000000


"""
        self.assertEqual(content_7, job_7_expected_input_file)

        self.job_opt_uff.write_input_file()
        with open(os.path.join(self.job_opt_uff.local_path, input_filenames[self.job_opt_uff.job_adapter]), 'r') as f:
            content_opt_uff = f.read()
        job_opt_uff_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt uff   IOp(2/9=2000)   

spc1

0 3
O       0.00000000    0.00000000    1.00000000


"""
        self.assertEqual(content_opt_uff, job_opt_uff_expected_input_file)

    def test_set_files(self):
        """Test setting files"""
        job_3_files_to_upload = [{'file_name': 'submit.sub',
                                  'local': os.path.join(self.job_3.local_path, submit_filenames[servers[self.job_3.server]['cluster_soft']]),
                                  'remote': os.path.join(self.job_3.remote_path, submit_filenames[servers[self.job_3.server]['cluster_soft']]),
                                  'make_x': False,
                                  'source': 'path'},
                                 {'file_name': 'input.gjf',
                                  'local': os.path.join(self.job_3.local_path, input_filenames[self.job_3.job_adapter]),
                                  'remote': os.path.join(self.job_3.remote_path, input_filenames[self.job_3.job_adapter]),
                                  'source': 'path',
                                  'make_x': False}]
        job_3_files_to_download = [{'file_name': 'input.log',
                                    'local': os.path.join(self.job_3.local_path, output_filenames[self.job_3.job_adapter]),
                                    'remote': os.path.join(self.job_3.remote_path, output_filenames[self.job_3.job_adapter]),
                                    'source': 'path',
                                    'make_x': False},
                                   {'file_name': 'check.chk',
                                    'local': os.path.join(self.job_3.local_path, 'check.chk'),
                                    'remote': os.path.join(self.job_3.remote_path, 'check.chk'),
                                    'source': 'path',
                                    'make_x': False}]
        self.assertEqual(self.job_3.files_to_upload, job_3_files_to_upload)
        self.assertEqual(self.job_3.files_to_download, job_3_files_to_download)

    def test_gaussian_def2tzvp(self):
        """Test that a Gaussian job using def2-tzvp keeps its level and writes the Gaussian spelling"""
        self.assertEqual(self.job_9.level.basis.lower(), 'def2-tzvp')
        self.job_9.write_input_file()
        with open(os.path.join(self.job_9.local_path, input_filenames[self.job_9.job_adapter]), 'r') as f:
            content = f.read()
        self.assertIn('/def2tzvp', content)
        self.assertNotIn('def2-tzvp', content.lower())
        self.assertEqual(self.job_9.level.basis.lower(), 'def2-tzvp')

    def test_the_paraskevas_method_is_written_as_cbs_qb3_and_the_level_is_kept(self):
        """Test that the input deck names cbs-qb3 while the job's level still states the requested method"""
        self.job_1.write_input_file()
        with open(os.path.join(self.job_1.local_path, input_filenames[self.job_1.job_adapter]), 'r') as f:
            content = f.read()
        self.assertIn('cbs-qb3', content)
        self.assertNotIn('paraskevas', content)
        self.assertEqual(self.job_1.level.method, 'cbs-qb3-paraskevas')

    def test_a_respawned_job_and_a_restored_job_record_the_same_basis_spelling(self):
        """Test that a level passed back to a new job, or restored from a job's dictionary, is unchanged"""
        first = GaussianAdapter(execution_type='incore', job_type='opt',
                                level=Level(method='wb97xd', basis='def2-tzvp'), project='test',
                                project_directory=self.project_directory,
                                species=[ARCSpecies(label='spc_respawn', xyz=['O 0 0 1'], multiplicity=3)],
                                testing=True)
        second = GaussianAdapter(execution_type='incore', job_type='opt', level=Level(repr=first.level),
                                 project='test', project_directory=self.project_directory,
                                 species=[ARCSpecies(label='spc_respawn', xyz=['O 0 0 1'], multiplicity=3)],
                                 testing=True)
        restored = Level(repr=first.as_dict()['level'])
        self.assertEqual({first.level.basis, second.level.basis, restored.basis}, {'def2-tzvp'})
    
    def test_trsh_write_input_file(self):
        """Test writing a trsh input file
        10. Create an input file for a job with int=(Acc2E=14) included
        11. Create an input file for a job after checkfile removal via ess_trsh_methods (no guess keyword: closed-shell)
        12. Create an input file for a job with nosymm included, and also the first pass of SCF error troubleshooting
        13. Create an input file for a job with NDamp=30 included, and also the previous pass of SCF error troubleshooting
        14. Create an input file for a job with NoDIIS included, and also previous passes of SCF error troubleshooting
        15. Create an input file for an opt job that has an internal coordinate error and so includes 'cartesian' in the input file and also includes all previous passes of SCF error troubleshooting 
        16. Create an input file for a job with all SCF troubleshooting methods included
        17. Create an input file for a job with MaxOptCycles error and SCF error
        18. Create an input file for a job with L502 error and InaccurateQuadrature
        19. Create an input file for a job with L502 error but had already been troubleshooted with L502 error
        20. Create an input file for a job with L502 error but had already been troubleshooted with L502 error and InaccurateQuadrature
        21. Create an input file for a job with L502 error but had already been troubleshooted with L502 error and InaccurateQuadrature
        22. Create an input file for a job with MaxOptCycles error - changes maxcycle to 200 from 100
        23. Create an input file for a job with MaxOptCycles error - recompute the Hessian (recalcfc=5), superseding calcfc
        24. Create an input file for a job with MaxOptCycles error - calcall, superseding recalcfc
        """
        self.job_10.write_input_file()
        with open(os.path.join(self.job_10.local_path, input_filenames[self.job_10.job_adapter]), 'r') as f:
            content_10 = f.read()
        job_10_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  uwb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)    scf=(direct,tight)

anion

-1 2
O       0.00000000    0.00000000    1.00000000


"""
        self.assertEqual(content_10, job_10_expected_input_file)

        self.job_11.write_input_file()
        with open(os.path.join(self.job_11.local_path, input_filenames[self.job_11.job_adapter]), 'r') as f:
            content_11 = f.read()
        job_11_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)    scf=(direct,tight)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""
        self.assertEqual(content_11, job_11_expected_input_file)

        self.job_12.write_input_file()
        with open(os.path.join(self.job_12.local_path, input_filenames[self.job_12.job_adapter]), 'r') as f:
            content_12 = f.read()
        job_12_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)   nosymm scf=(direct,tight,xqc)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""
        self.assertEqual(content_12, job_12_expected_input_file)

        self.job_13.write_input_file()
        with open(os.path.join(self.job_13.local_path, input_filenames[self.job_13.job_adapter]), 'r') as f:
            content_13 = f.read()
        job_13_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)   nosymm scf=(CDIIS,NDamp=30,direct,tight,xqc)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""
        self.assertEqual(content_13, job_13_expected_input_file)

        self.job_14.write_input_file()
        with open(os.path.join(self.job_14.local_path, input_filenames[self.job_14.job_adapter]), 'r') as f:
            content_14 = f.read()
        job_14_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)   nosymm scf=(Damp,NDamp=30,NoDIIS,direct,tight,xqc)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""
        self.assertEqual(content_14, job_14_expected_input_file)

        self.job_15.write_input_file()
        with open(os.path.join(self.job_15.local_path, input_filenames[self.job_15.job_adapter]), 'r') as f:
            content_15 = f.read()
        job_15_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,cartesian,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)   nosymm scf=(Damp,NDamp=30,NoDIIS,direct,tight,xqc)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""
        self.assertEqual(content_15, job_15_expected_input_file)

        self.job_16.write_input_file()
        with open(os.path.join(self.job_16.local_path, input_filenames[self.job_16.job_adapter]), 'r') as f:
            content_16 = f.read()

        job_16_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,cartesian,maxcycle=100,maxstep=5,tight) guess=INDO wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)   nosymm scf=(Damp,NDamp=30,NoDIIS,direct,tight,xqc)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""

        self.assertEqual(content_16, job_16_expected_input_file)

        self.job_17.write_input_file()
        with open(os.path.join(self.job_17.local_path, input_filenames[self.job_17.job_adapter]), 'r') as f:
            content_17 = f.read()
        job_17_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,maxcycle=200,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)    scf=(direct,tight,xqc)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""
        self.assertEqual(content_17, job_17_expected_input_file)
        
        self.job_18.write_input_file()
        with open(os.path.join(self.job_18.local_path, input_filenames[self.job_18.job_adapter]), 'r') as f:
            content_18 = f.read()
        job_18_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=300590, Acc2E=14) IOp(2/9=2000)    scf=(direct,tight)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""
        self.assertEqual(content_18, job_18_expected_input_file)

        self.job_19.write_input_file()
        with open(os.path.join(self.job_19.local_path, input_filenames[self.job_19.job_adapter]), 'r') as f:
            content_19 = f.read()
        job_19_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,maxcycle=100,maxstep=5,tight) guess=INDO wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)   nosymm scf=(CDIIS,Fermi,NDamp=30,NoVarAcc,Noincfock,direct,tight,xqc)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""
        self.assertEqual(content_19, job_19_expected_input_file)

        self.job_20.write_input_file()
        with open(os.path.join(self.job_20.local_path, input_filenames[self.job_20.job_adapter]), 'r') as f:
            content_20 = f.read()
        job_20_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,maxcycle=100,maxstep=5,tight) guess=INDO wb97xd  integral=(grid=300590, Acc2E=14) IOp(2/9=2000)    scf=(Damp,NDamp=30,NoDIIS,NoVarAcc,direct,tight,xqc)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""

        self.assertEqual(content_20, job_20_expected_input_file)
        
        self.job_21.write_input_file()
        with open(os.path.join(self.job_21.local_path, input_filenames[self.job_21.job_adapter]), 'r') as f:
            content_21 = f.read()
        job_21_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,maxcycle=100,maxstep=5,tight) guess=INDO wb97xd  integral=(grid=300590, Acc2E=14) IOp(2/9=2000)    scf=(Damp,NDamp=30,NoDIIS,NoVarAcc,direct,tight,xqc)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""

        self.assertEqual(content_21, job_21_expected_input_file)

        self.job_22.write_input_file()
        with open(os.path.join(self.job_22.local_path, input_filenames[self.job_22.job_adapter]), 'r') as f:
            content_22 = f.read()
        job_22_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcfc,maxcycle=200,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)    scf=(direct,tight)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""

        self.assertEqual(content_22, job_22_expected_input_file)

        self.job_23.write_input_file()
        with open(os.path.join(self.job_23.local_path, input_filenames[self.job_23.job_adapter]), 'r') as f:
            content_23 = f.read()
        job_23_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(maxcycle=200,maxstep=5,recalcfc=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)    scf=(direct,tight)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""

        self.assertEqual(content_23, job_23_expected_input_file)
        
        self.job_24.write_input_file()
        with open(os.path.join(self.job_24.local_path, input_filenames[self.job_24.job_adapter]), 'r') as f:
            content_24 = f.read()
        job_24_expected_input_file = """%chk=check.chk
%mem=14193mb
%NProcShared=8

#P opt=(calcall,maxcycle=200,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)    scf=(direct,tight)

ethanol

0 1
C       1.16582100   -0.40435500    0.00000000
C       0.00000000    0.55180500    0.00000000
O      -1.18946000   -0.21419400    0.00000000
H      -1.94125800    0.37518500    0.00000000
H       2.10540200    0.14511600    0.00000000
H       1.13062400   -1.03878500    0.88303200
H       1.13062400   -1.03878500   -0.88303200
H       0.04768200    1.19305700    0.88359100
H       0.04768200    1.19305700   -0.88359100


"""

        self.assertEqual(content_24, job_24_expected_input_file)

    def test_user_requested_verytight(self):
        """Detection only fires for word-bounded ``verytight`` in the keyword channel."""
        cases = [
            ({'keyword': {'opt': 'opt=(verytight)'}, 'block': {}, 'trsh': {}}, True),
            ({'keyword': {'opt': 'opt=(VeryTight)'}, 'block': {}, 'trsh': {}}, True),
            ({'keyword': {'general': 'opt=(calcfc)'}, 'block': {}, 'trsh': {}}, False),
            ({'keyword': {'opt': 'opt=(tight)'}, 'block': {}, 'trsh': {}}, False),
            ({'keyword': {'general': 'verytightscf'}, 'block': {}, 'trsh': {}}, False),
            ({'keyword': {}, 'block': {}, 'trsh': {}}, False),
            # verytight smuggled in via block/trsh must not count
            ({'keyword': {}, 'block': {'1': 'opt=(verytight)'}, 'trsh': {}}, False),
            ({'keyword': {}, 'block': {}, 'trsh': {'opt': 'opt=(verytight)'}}, False),
        ]
        original_args = self.job_3.args
        try:
            for args, expected in cases:
                with self.subTest(args=args):
                    self.job_3.args = args
                    self.assertEqual(self.job_3._user_requested_verytight(), expected)
        finally:
            self.job_3.args = original_args

    def test_user_keyword_args_survive_a_level_round_trip(self):
        """
        Test that user-specified keyword args reach the route section after a Level round-trip.

        The scheduler rebuilds the level via ``Level(repr=level)`` when re-running a job during
        troubleshooting, so a level which lost its args would drop the user's keywords.
        """
        level = Level(method='wb97xd', basis='def2tzvp', args={'keyword': {'opt': 'opt=(verytight)'}})
        rebuilt_level = Level(repr=level)
        self.assertEqual(rebuilt_level.args['keyword']['opt'], 'opt=(verytight)')
        job = GaussianAdapter(execution_type='queue',
                              job_type='opt',
                              level=rebuilt_level,
                              project='test',
                              project_directory=self.project_directory,
                              species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                              testing=True,
                              )
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            content = f.read()
        route_section = [line for line in content.splitlines() if line.startswith('#')]
        self.assertEqual(len(route_section), 1)
        self.assertIn('verytight', route_section[0])

    def _route_for_job_type(self, job_type: str) -> str:
        """Write a Gaussian input file for a TS job of the given type and return its route line."""
        job = GaussianAdapter(execution_type='queue',
                              job_type=job_type,
                              level=Level(method='wb97xd', basis='def2-TZVP'),
                              project='test',
                              project_directory=self.project_directory,
                              species=[ARCSpecies(label='TS0', is_ts=True, xyz=['O 0 0 1\nH 0 0 2'])],
                              testing=True,
                              )
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            content = f.read()
        return [line for line in content.splitlines() if line.startswith('#P')][0]

    def _route_with_level_args(self,
                               job_type: str,
                               level_args: dict,
                               trsh: list | None = None,
                               ess_trsh_methods: list | None = None,
                               checkfile: str | None = None,
                               fine: bool = False,
                               torsions: list | None = None,
                               ) -> str:
        """Write a Gaussian input file for a level carrying args and return its route line."""
        job = GaussianAdapter(execution_type='queue',
                              job_type=job_type,
                              level=Level(method='wb97xd', basis='def2-TZVP', args=level_args),
                              args={'trsh': {'trsh': trsh}} if trsh else None,
                              ess_trsh_methods=ess_trsh_methods,
                              checkfile=checkfile,
                              fine=fine,
                              irc_direction='forward' if job_type == 'irc' else None,
                              torsions=torsions,
                              project='test',
                              project_directory=self.project_directory,
                              species=[ARCSpecies(label='TS0', is_ts=True,
                                                  xyz=['O 0 0 1\nH 0 0 2'] if torsions is None else
                                                  ['O 0 0 0\nO 0 0 1.45\nH 0.9 0 -0.3\nH -0.9 0.5 1.75'])],
                              testing=True,
                              )
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            content = f.read()
        return [line for line in content.splitlines() if line.startswith('#P')][0]

    def test_a_user_integral_option_is_folded_into_the_single_integral_keyword(self):
        """Test that a freq route carries one Integral keyword holding ARC's and the user's options."""
        for user_keyword in ['int=dkh2', 'integral=(dkh2)', 'Int(DKH2)']:
            route = self._route_with_level_args('freq', {'keyword': {'general': user_keyword}})
            self.assertEqual(len(re.findall(r'\bint(?:egral)?\b', route, flags=re.IGNORECASE)), 1, route)
            self.assertIn('integral=(grid=ultrafine, Acc2E=12, dkh2)', route)

    def test_a_user_integral_grid_wins_over_the_default_grid(self):
        """Test that a user's grid replaces ARC's ultrafine grid and a user's Acc2E replaces ARC's."""
        route = self._route_with_level_args('sp', {'keyword': {'general': 'int=(grid=superfine, acc2e=11) scf=(qc)'}})
        self.assertIn('integral=(grid=superfine, acc2e=11)', route)
        self.assertEqual(len(re.findall(r'\bint(?:egral)?\b', route, flags=re.IGNORECASE)), 1, route)
        self.assertIn('scf=', route)

    def test_a_troubleshooting_grid_and_a_user_option_share_the_integral_keyword(self):
        """Test that the grid remedy of a retry and a user's option end up in one Integral keyword."""
        route = self._route_with_level_args('freq', {'keyword': {'general': 'int=dkh2'}},
                                            trsh=['int=grid=300590', 'int=(Acc2E=14)'])
        self.assertIn('integral=(grid=300590, Acc2E=14, dkh2)', route)
        self.assertEqual(len(re.findall(r'\bint(?:egral)?\b', route, flags=re.IGNORECASE)), 1, route)

    def test_a_user_integral_option_survives_on_a_job_without_an_arc_integral_keyword(self):
        """Test that a user's Integral option is kept, once, on a job type for which ARC adds none."""
        route = self._route_with_level_args('optfreq', {'keyword': {'general': 'int=dkh2'}})
        self.assertEqual(len(re.findall(r'\bint(?:egral)?\b', route, flags=re.IGNORECASE)), 1, route)
        self.assertIn('dkh2', route)

    def test_integral_grid_and_relativistic_options_compete_by_group(self):
        """Test that named grids, pruned-grid integers and relativistic Hamiltonians each survive once."""
        for user_keyword, expected in [('int=SG1Grid', 'integral=(sg1grid, Acc2E=12)'),
                                       ('int=UltraFineGrid', 'integral=(ultrafinegrid, Acc2E=12)'),
                                       ('int=-96032', 'integral=(-96032, Acc2E=12)'),
                                       ('int=(grid=superfine, DKH0)', 'integral=(grid=superfine, Acc2E=12, dkh0)')]:
            route = self._route_with_level_args('sp', {'keyword': {'general': user_keyword}})
            self.assertIn(expected, route)
        route = self._route_with_level_args('freq', {'keyword': {'general': 'int=dkh0'}}, trsh=['int=dkh2'])
        self.assertIn('integral=(grid=ultrafine, Acc2E=12, dkh2)', route)
        self.assertNotIn('dkh0', route.lower())

    def test_the_grid_remedy_persists_when_the_current_trsh_does_not_repeat_it(self):
        """Test that int=grid=300590 in ess_trsh_methods is written although the trsh string lacks it."""
        route = self._route_with_level_args('freq', {'keyword': {'general': 'int=dkh2'}},
                                            trsh=['scf=(NoVarAcc)'],
                                            ess_trsh_methods=['int=grid=300590', 'scf=(NoVarAcc)'])
        self.assertIn('integral=(grid=300590, Acc2E=12, dkh2)', route)
        self.assertEqual(len(re.findall(r'\bint(?:egral)?\b', route, flags=re.IGNORECASE)), 1, route)
        route = self._route_with_level_args('optfreq', {'keyword': {'general': 'scf=(tight)'}},
                                            ess_trsh_methods=['int=grid=300590'])
        self.assertIn('integral=(grid=300590, Acc2E=12)', route)

    def test_no_xqc_remedy_removes_a_level_xqc(self):
        """Test that the no_xqc remedy removes the xqc a level's keywords ask for, and its absence keeps it."""
        route = self._route_with_level_args('sp', {'keyword': {'general': 'scf=(xqc, maxcycle=64)'}})
        self.assertIn('xqc', route)
        route = self._route_with_level_args('sp', {'keyword': {'general': 'scf=(xqc, maxcycle=64)'}},
                                            ess_trsh_methods=['no_xqc'])
        self.assertNotIn('qc', route)
        self.assertIn('maxcycle=64', route)

    def test_a_trsh_guess_replaces_a_level_guess(self):
        """Test that exactly one guess option is written: the level's over ARC's, the remedy's over both."""
        route = self._route_with_level_args('opt', {'keyword': {'general': 'guess=core'}})
        self.assertEqual(len(re.findall(r'guess', route)), 1, route)
        self.assertIn('guess=core', route)
        route = self._route_with_level_args('opt', {'keyword': {'general': 'guess=core'}}, trsh=['guess=INDO'])
        self.assertEqual(len(re.findall(r'guess', route)), 1, route)
        self.assertIn('guess=INDO', route)
        self.assertNotIn('core', route)

    def test_a_trsh_opt_option_replaces_the_same_option_of_the_level(self):
        """Test that the trsh value of an opt option wins over the level's and ARC's, and the level's over ARC's."""
        route = self._route_with_level_args('opt', {'keyword': {'general': 'opt=(maxcycle=50, verytight)'}})
        self.assertEqual(route.count('maxcycle='), 1, route)
        self.assertIn('maxcycle=50', route)
        self.assertIn('verytight', route)
        self.assertNotIn(',tight', route)
        route = self._route_with_level_args('opt', {'keyword': {'general': 'opt=(maxcycle=50)'}},
                                            trsh=['opt=(maxcycle=200)'])
        self.assertEqual(route.count('maxcycle='), 1, route)
        self.assertIn('maxcycle=200', route)

    def test_guess_modifiers_do_not_compete_with_guess_sources(self):
        """Test that only guess sources compete, and that ARC's own read is kept beside a modifier-only level guess."""
        checkfile = os.path.join(self._scratch_for_guess(), 'check.chk')
        with open(checkfile, 'w') as handle:
            handle.write('chk')
        for level_guess, expected in [('guess=(read,mix)', 'guess=(read,mix)'),
                                      ('guess=(read,alter)', 'guess=(read,alter)'),
                                      ('guess=(mix,always)', 'guess=(mix,always)'),
                                      ('guess=(read,always)', 'guess=(read,always)'),
                                      ('guess=(alter)', 'guess=(read,alter)')]:
            route = self._route_with_level_args('opt', {'keyword': {'general': level_guess}}, checkfile=checkfile)
            self.assertIn(expected, route)
            self.assertEqual(route.count('guess'), 1, route)
        route = self._route_with_level_args('opt', {'keyword': {'general': 'guess=(mix,always)'}})
        self.assertIn('guess=(mix,always)', route)
        route = self._route_with_level_args('opt', {'keyword': {'general': 'guess=(core,always)'}},
                                            trsh=['guess=INDO'])
        self.assertIn('guess=(INDO,always)', route)

    def _scratch_for_guess(self) -> str:
        """Return a scratch directory which is removed when the test ends."""
        scratch_dir = tempfile.mkdtemp(prefix='arc_test_gaussian_guess_')
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        return scratch_dir

    def test_arc_job_defaults_yield_to_the_level_and_the_level_to_the_remedy(self):
        """Test that a level scf=(verytight) survives every job type and that a trsh scf remedy still wins."""
        for job_type, fine in [('sp', False), ('stability', False), ('scan', False), ('opt', True), ('freq', False),
                               ('irc', True)]:
            route = self._route_with_level_args(job_type, {'keyword': {'general': 'scf=(verytight)'}}, fine=fine,
                                                torsions=[[0, 1, 2, 3]] if job_type == 'scan' else None)
            self.assertEqual(route.count('scf='), 1, (job_type, route))
            scf_options = re.search(r'scf=\(([^)]*)\)', route).group(1).split(',')
            self.assertIn('verytight', scf_options, (job_type, route))
            self.assertNotIn('tight', scf_options, (job_type, route))
        route = self._route_with_level_args('sp', {'keyword': {'general': 'scf=(verytight)'}}, trsh=['scf=(tight)'])
        self.assertNotIn('verytight', route)
        route = self._route_with_level_args('opt', {'keyword': {'general': 'opt=(loose)'}}, fine=True)
        opt_options = re.search(r'opt=\(([^)]*)\)', route).group(1).split(',')
        self.assertIn('loose', opt_options)
        self.assertNotIn('tight', opt_options)

    def test_integral_option_helpers(self):
        """Test the Integral keyword helpers."""
        self.assertEqual(get_integral_option_name('grid=ultrafine'), 'grid')
        self.assertEqual(get_integral_option_name('UltraFine'), 'grid')
        self.assertEqual(get_integral_option_name('99590'), 'grid')
        self.assertEqual(get_integral_option_name('Acc2E=12'), 'acc2e')
        self.assertEqual(get_integral_option_name('DKH2'), 'relativistic')
        self.assertEqual(get_integral_option_name('SG1Grid'), 'grid')
        self.assertEqual(get_integral_option_name('UltraFineGrid'), 'grid')
        self.assertEqual(get_integral_option_name('-96032'), 'grid')
        self.assertEqual(pop_integral_options('print=1 int=dkh2 scf=(tight)'), ('print=1  scf=(tight)', ['dkh2']))
        self.assertEqual(pop_integral_options('Integral(grid=fine, acc2e=10)')[1], ['grid=fine', 'acc2e=10'])
        self.assertEqual(pop_integral_options('scf=(tight)'), ('scf=(tight)', []))
        self.assertEqual(fold_integral_options(['grid=ultrafine', 'Acc2E=12'], ['dkh2'], ['grid=300590']),
                         'integral=(grid=300590, Acc2E=12, dkh2)')
        self.assertEqual(fold_integral_options(list(), list()), '')

    def test_stability_keyword_in_route(self):
        """Test that the wavefunction stability keyword is written for a stability job only"""
        stability_route = self._route_for_job_type('stability')
        self.assertIn('stable=(rext,noopt)', stability_route)
        for job_type in ['opt', 'freq', 'sp', 'composite']:
            self.assertNotIn('stable', self._route_for_job_type(job_type))

    def test_stability_keyword_never_reoptimizes(self):
        """Test that the stability route asks for no reoptimization and no complex orbitals"""
        route = self._route_for_job_type('stability').lower()
        options = re.search(r'stable=\(([^)]*)\)', route)
        self.assertIsNotNone(options, msg=f'no stable=(...) group in route {route!r}')
        options = [option.strip() for option in options.group(1).split(',')]
        self.assertIn('noopt', options)
        self.assertIn('rext', options)
        for option in options:
            self.assertNotIn(option, ['opt', 'repopt', '1opt', 'crhf', 'cuhf', 'int'],
                             msg=f'route {route!r} carries the {option!r} stability option')
        self.assertNotIn('stable=opt', route)
        self.assertEqual(STABILITY_KEYWORD.lower(), f"stable=({','.join(options)})")

    def test_a_checkfile_written_by_another_ess_is_refused(self):
        """Test that an ORCA input.gbw offered to Gaussian is not read as a checkpoint file"""
        scratch_dir = tempfile.mkdtemp(prefix='arc_test_gaussian_foreign_checkfile_')
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        foreign = os.path.join(scratch_dir, 'input.gbw')
        with open(foreign, 'w') as f:
            f.write('orbitals')
        spc = ARCSpecies(label='TS0', is_ts=True, xyz=['O 0 0 1\nH 0 0 2'])
        spc.checkfile = foreign
        job = GaussianAdapter(execution_type='queue',
                              job_type='sp',
                              level=Level(method='wb97xd', basis='def2-TZVP'),
                              project='test',
                              project_directory=os.path.join(scratch_dir, 'test_GaussianAdapter'),
                              checkfile=foreign,
                              species=[spc],
                              testing=True,
                              )
        self.assertIsNone(job.checkfile)
        self.assertNotIn(foreign, [up_file['local'] for up_file in job.files_to_upload])
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            content = f.read()
        self.assertNotIn('guess=read', content)

    def _checkfile_job(self,
                       scratch_dir: str,
                       checkfile: str | None = None,
                       species: ARCSpecies | None = None,
                       **kwargs,
                       ) -> GaussianAdapter:
        """Build a testing Gaussian job under a scratch directory of its own."""
        return GaussianAdapter(execution_type='queue',
                               job_type='sp',
                               level=Level(method='wb97xd', basis='def2-TZVP'),
                               project='test',
                               project_directory=os.path.join(scratch_dir, 'test_GaussianCheckfile'),
                               checkfile=checkfile,
                               species=[species if species is not None
                                        else ARCSpecies(label='TS0', is_ts=True, xyz=['O 0 0 1\nH 0 0 2'])],
                               testing=True,
                               **kwargs,
                               )

    def test_an_empty_checkfile_is_refused(self):
        """Test that the zero-byte file a failed download leaves behind is not read as a guess"""
        scratch_dir = tempfile.mkdtemp(prefix='arc_test_gaussian_empty_checkfile_')
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        empty = os.path.join(scratch_dir, 'check.chk')
        with open(empty, 'w'):
            pass
        job = self._checkfile_job(scratch_dir, checkfile=empty)
        self.assertIsNone(job.checkfile)
        self.assertNotIn(empty, [up_file['local'] for up_file in job.files_to_upload])
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            self.assertNotIn('guess=read', f.read())

    def test_orbitals_dropped_for_an_adopted_verdict_are_not_re_adopted(self):
        """Test that a species holding no checkpoint of its adopted reference reads none from its directory"""
        scratch_dir = tempfile.mkdtemp(prefix='arc_test_gaussian_reused_directory_')
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        spc = ARCSpecies(label='TS0', is_ts=True, xyz=['O 0 0 1\nH 0 0 2\nH 0 0 3'], multiplicity=1)
        spc.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True,
                                         'relaxations': ['RHF -> UHF']}
        first = self._checkfile_job(scratch_dir, species=spc)
        with open(os.path.join(first.local_path, 'check.chk'), 'w') as f:
            f.write('orbitals')
        second = self._checkfile_job(scratch_dir, species=spc,
                                     job_name=first.job_name, job_num=first.job_num)
        self.assertEqual(second.local_path, first.local_path)
        self.assertIsNone(second.checkfile)
        second.write_input_file()
        with open(os.path.join(second.local_path, input_filenames[second.job_adapter]), 'r') as f:
            content = f.read()
        self.assertNotIn('guess=read', content)
        self.assertIn('guess=mix', content)

    def test_a_species_holding_orbitals_reads_them_from_its_job_directory(self):
        """Test that the job directory remains a source of orbitals for a species holding none"""
        scratch_dir = tempfile.mkdtemp(prefix='arc_test_gaussian_own_directory_')
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        first = self._checkfile_job(scratch_dir)
        planted = os.path.join(first.local_path, 'check.chk')
        with open(planted, 'w') as f:
            f.write('orbitals')
        second = self._checkfile_job(scratch_dir, job_name=first.job_name, job_num=first.job_num)
        self.assertEqual(second.checkfile, planted)

    def test_stability_keyword_absent_from_other_job_types(self):
        """Test that no other job type emits any form of the stability keyword"""
        for job_type in ['opt', 'freq', 'sp', 'composite']:
            self.assertNotIn('stable', self._route_for_job_type(job_type).lower())


class TestGaussianAcc2ERoute(unittest.TestCase):
    """
    Contains unit tests showing that a troubleshooting int=(Acc2E=14) reaches the Gaussian route.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.project_directory = tempfile.mkdtemp(prefix='test_GaussianAcc2ERoute_')
        cls.addClassCleanup(shutil.rmtree, cls.project_directory, ignore_errors=True)

    def _ts_opt_route(self, fine: bool) -> str:
        """
        Write a TS opt input whose troubleshooting keywords hold int=(Acc2E=14) and return its route line.

        Args:
            fine (bool): Whether the job uses the fine grid.

        Returns:
            str: The route line of the written input file.
        """
        ts = ARCSpecies(label='TS', is_ts=True, multiplicity=2,
                        xyz="""O       1.29503100   -0.10783400    0.00000100
H       1.38087500    0.85868300   -0.00000100
C      -1.20395400    0.00755100    0.00000100
H       0.00766600   -0.17858500   -0.00002000
H      -1.38410100    1.08884500    0.00008300
H      -1.57048400   -0.47571900   -0.91306300
H      -1.57047900   -0.47585800    0.91299300""")
        job = GaussianAdapter(execution_type='incore',
                              job_type='opt',
                              level=Level(method='wb97xd', basis='def2-TZVP'),
                              fine=fine,
                              ess_trsh_methods=['int=(Acc2E=14)'],
                              args={'keyword': {}, 'block': {}, 'trsh': {'trsh': ['int=(Acc2E=14)']}},
                              project='test',
                              project_directory=os.path.join(self.project_directory, f'fine_{fine}'),
                              species=[ts],
                              testing=True,
                              )
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return next(line for line in f if line.startswith('#'))

    def test_acc2e_reaches_the_route_without_the_fine_grid(self):
        """A TS opt without the fine grid writes the Acc2E=14 that troubleshooting asked for"""
        route = self._ts_opt_route(fine=False)
        self.assertEqual(route.count('Acc2E=14'), 1, msg=route)
        self.assertNotIn('Acc2E=12', route)

    def test_acc2e_written_once_with_the_fine_grid(self):
        """A fine TS opt writes Acc2E=14 once, inside the ultrafine integral keyword"""
        route = self._ts_opt_route(fine=True)
        self.assertEqual(route.count('Acc2E=14'), 1, msg=route)
        self.assertEqual(route.count('integral=(grid=ultrafine, Acc2E=14)'), 1, msg=route)


class TestGaussianConstraintBlock(unittest.TestCase):
    """
    Contains unit tests for the ModRedundant constraint block the Gaussian adapter writes.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.project_directory = tempfile.mkdtemp(prefix='test_GaussianConstraintBlock_')
        cls.addClassCleanup(shutil.rmtree, cls.project_directory, ignore_errors=True)

    def _written_deck(self, constraints: list) -> str:
        """Return the text of a deck the Gaussian adapter wrote for ``constraints``."""
        job = GaussianAdapter(execution_type='incore',
                              job_type='opt',
                              level=Level(method='wb97xd', basis='def2-TZVP'),
                              project='test',
                              project_directory=os.path.join(self.project_directory, str(len(constraints))),
                              species=[ARCSpecies(label='spc', smiles='CCO')],
                              constraints=constraints,
                              testing=True,
                              )
        job.write_input_file()
        with open(os.path.join(job.local_path, 'input.gjf'), 'r') as f:
            return f.read()

    def test_two_constraints_each_get_their_own_line(self):
        """Test that a deck holding two constraints writes all four directives on separate lines"""
        deck = self._written_deck([([1, 2], 1.45), ([1, 2, 3], 104.5)])
        self.assertIn('\nB 1 2 =1.45 B\n', deck)
        self.assertIn('\nB 1 2 F\n', deck)
        self.assertIn('\nA 1 2 3 =104.50 B\n', deck)
        self.assertIn('\nA 1 2 3 F\n', deck)
        self.assertNotIn('FA', deck)
        directives = [line for line in deck.splitlines() if re.fullmatch(r'[BAD] [\d ]+(=[\d.]+ B|F)', line)]
        self.assertEqual(directives, ['B 1 2 =1.45 B', 'B 1 2 F', 'A 1 2 3 =104.50 B', 'A 1 2 3 F'])

    def test_the_constraint_block_is_terminated_by_a_blank_line(self):
        """Test that the last constraint is newline-terminated, closing the ModRedundant block"""
        for constraints in ([([1, 2], 1.45)], [([1, 2], 1.45), ([1, 2, 3], 104.5)]):
            with self.subTest(constraints=constraints):
                deck = self._written_deck(constraints)
                last_directive = f'{"A" if len(constraints[-1][0]) == 3 else "B"} ' \
                                 f'{" ".join(str(i) for i in constraints[-1][0])} F\n'
                tail = deck.split(last_directive)[-1]
                self.assertTrue(tail.startswith('\n'))
                self.assertEqual(tail.strip(), '')


class TestGetMemoryHeadroomFraction(unittest.TestCase):
    """
    Contains unit tests for the get_memory_headroom_fraction() function.
    """

    def test_no_markers(self):
        """Test that with no markers present, the default fraction is returned."""
        self.assertEqual(get_memory_headroom_fraction(None), 0.9)
        self.assertEqual(get_memory_headroom_fraction([]), 0.9)
        self.assertEqual(get_memory_headroom_fraction(['int=(Acc2E=14)']), 0.9)

    def test_single_marker(self):
        """Test that a single marker is used."""
        self.assertEqual(get_memory_headroom_fraction(['memory_headroom_0.75']), 0.75)

    def test_multiple_markers_lowest_wins(self):
        """Test that with several markers present, the lowest one wins."""
        self.assertEqual(get_memory_headroom_fraction(['memory_headroom_0.75', 'memory_headroom_0.6']), 0.6)
        self.assertEqual(get_memory_headroom_fraction(['memory_headroom_0.6', 'memory_headroom_0.75']), 0.6)

    def test_malformed_marker_is_ignored(self):
        """Test that a malformed marker is ignored rather than raising."""
        self.assertEqual(get_memory_headroom_fraction(['memory_headroom_notanumber']), 0.9)
        self.assertEqual(get_memory_headroom_fraction(['memory_headroom_notanumber', 'memory_headroom_0.75']), 0.75)


class TestGaussianAdapterNoXqc(unittest.TestCase):
    """
    Contains unit tests for the GaussianAdapter qc -> xqc upgrade and its 'no_xqc' opt-out.

    Self-contained (does not depend on the server settings used by TestGaussianAdapter's fixtures).
    """

    def write_input(self, ess_trsh_methods: list) -> str:
        """Render a Gaussian input with scf=(qc) requested via trsh args and return its content."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterNoXqc_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        job = GaussianAdapter(execution_type='incore',
                              job_type='opt',
                              level=Level(method='wb97xd', basis='def2tzvp'),
                              project='test',
                              project_directory=project_directory,
                              species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                              testing=True,
                              ess_trsh_methods=ess_trsh_methods,
                              args={'trsh': {'trsh': ['scf=(qc)']}},
                              )
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return f.read()

    def test_write_input_file_upgrades_qc_to_xqc_by_default(self):
        """By default, a requested scf=(qc) is upgraded to scf=(xqc)."""
        content = self.write_input(ess_trsh_methods=['scf=(qc)'])
        self.assertIn('scf=(xqc)', content)
        self.assertNotIn('scf=(qc)', content)

    def test_write_input_file_no_xqc_blocks_qc_upgrade(self):
        """Once 'no_xqc' is recorded (Gaussian l508 failed), qc must not be upgraded to xqc."""
        content = self.write_input(ess_trsh_methods=['no_xqc'])
        self.assertIn('scf=(qc)', content)
        self.assertNotIn('xqc', content)


class TestGaussianAdapterAcc2E(unittest.TestCase):
    """
    P2: int=(Acc2E=14) must take effect on non-fine opt/IRC jobs (self-contained).
    """

    def render(self, fine, trsh_list, job_type='opt'):
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterAcc2E_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        kwargs = dict(execution_type='incore', job_type=job_type,
                      level=Level(method='wb97xd', basis='def2tzvp'), project='test',
                      project_directory=project_directory,
                      species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                      testing=True, fine=fine, args={'trsh': {'trsh': trsh_list}})
        if job_type == 'irc':
            kwargs['irc_direction'] = 'forward'
        job = GaussianAdapter(**kwargs)
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return next(line for line in f if line.startswith('#'))

    def test_non_fine_opt_emits_acc2e(self):
        """A non-fine opt with int=(Acc2E=14) in trsh must actually emit the integral setting."""
        route = self.render(fine=False, trsh_list=['int=(Acc2E=14)'])
        self.assertIn('integral=(Acc2E=14)', route)
        self.assertIn('Acc2E=14', route)

    def test_non_fine_opt_without_acc2e_unchanged(self):
        """A normal non-fine opt (no Acc2E trsh) must not gain any integral= setting."""
        route = self.render(fine=False, trsh_list=[])
        self.assertNotIn('integral=', route)
        self.assertNotIn('Acc2E', route)

    def test_fine_opt_still_folds_acc2e_into_ultrafine(self):
        """A fine opt keeps folding Acc2E=14 into the ultrafine integral grid (unchanged)."""
        route = self.render(fine=True, trsh_list=['int=(Acc2E=14)'])
        self.assertIn('integral=(grid=ultrafine, Acc2E=14)', route)

    def test_non_fine_irc_emits_acc2e(self):
        """A non-fine IRC with int=(Acc2E=14) in trsh must emit the integral setting too."""
        route = self.render(fine=False, trsh_list=['int=(Acc2E=14)'], job_type='irc')
        self.assertIn('integral=(Acc2E=14)', route)

    def test_fine_hartree_fock_opt_emits_acc2e(self):
        """A fine optimization at a method type that has no ultrafine grid still emits the requested Acc2E=14."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterAcc2E_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        routes = list()
        for trsh_list in ([], ['int=(Acc2E=14)']):
            job = GaussianAdapter(execution_type='incore', job_type='opt',
                                  level=Level(method='hf', basis='def2tzvp'), project='test',
                                  project_directory=project_directory,
                                  species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                                  testing=True, fine=True, args={'trsh': {'trsh': trsh_list}})
            job.write_input_file()
            with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
                routes.append(next(line for line in f if line.startswith('#')))
        self.assertNotIn('Acc2E', routes[0])
        self.assertIn('integral=(Acc2E=14)', routes[1])
        self.assertNotIn('ultrafine', routes[1])


class TestGaussianAdapterGridRemedy(unittest.TestCase):
    """
    Contains unit tests showing that a recorded int=grid=300590 remedy is written in the route of every job type.
    """

    def render(self, job_type, fine, trsh_methods, keyword=None):
        """
        Write the input of a job whose troubleshooting recorded the given methods, and return its route line.

        Args:
            job_type (str): The job type.
            fine (bool): Whether the job uses the fine grid.
            trsh_methods (list[str]): The troubleshooting methods, also given as the troubleshooting keywords.
            keyword (str, optional): A route keyword given by the user.

        Returns:
            str: The route line of the written input file.
        """
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterGridRemedy_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        level = Level(method='cbs-qb3') if job_type == 'composite' else Level(method='wb97xd', basis='def2tzvp')
        species = ARCSpecies(label='ethanol', smiles='CCO')
        kwargs = dict()
        if job_type == 'scan':
            species.determine_rotors()
            kwargs['rotor_index'] = 0
        elif job_type == 'directed_scan':
            kwargs.update(torsions=[[0, 1, 2, 8]], dihedrals=[60.0], directed_scan_type='brute_force_opt')
        elif job_type == 'irc':
            kwargs['irc_direction'] = 'forward'
        job = GaussianAdapter(execution_type='incore', job_type=job_type, level=level, project='test',
                              project_directory=project_directory, species=[species], testing=True, fine=fine,
                              ess_trsh_methods=list(trsh_methods),
                              args={'trsh': {'trsh': list(trsh_methods)},
                                    'keyword': {'general': keyword} if keyword else dict()}, **kwargs)
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return next(line for line in f if line.startswith('#'))

    def test_the_grid_remedy_is_written_once_for_every_job_type(self):
        """The remedy grid, and the Acc2E=14 remedy if there is one, are written once, in one integral keyword."""
        for job_type in ('opt', 'conf_opt', 'optfreq', 'composite', 'freq', 'sp', 'conf_sp', 'stability', 'scan',
                         'directed_scan', 'irc'):
            for fine in (False, True):
                for trsh_methods in (['int=grid=300590'], ['int=(Acc2E=14)', 'int=grid=300590']):
                    with self.subTest(job_type=job_type, fine=fine, trsh_methods=trsh_methods):
                        route = self.render(job_type=job_type, fine=fine, trsh_methods=trsh_methods)
                        self.assertEqual(route.count('grid='), 1, msg=route)
                        self.assertEqual(route.count('grid=300590'), 1, msg=route)
                        self.assertEqual(len(re.findall(r'\bint(?:egral)?=', route)), 1, msg=route)
                        self.assertEqual(route.count('Acc2E='), 1, msg=route)
                        self.assertEqual(route.count('Acc2E=14'), len(trsh_methods) - 1, msg=route)

    def test_a_directed_scan_without_an_integral_remedy_has_no_integral_keyword(self):
        """A directed scan writes an integral keyword only for a remedy."""
        self.assertNotIn('int', self.render(job_type='directed_scan', fine=False, trsh_methods=[]))
        route = self.render(job_type='directed_scan', fine=False, trsh_methods=['int=(Acc2E=14)'])
        self.assertIn('integral=(Acc2E=14)', route)
        self.assertNotIn('grid=', route)

    def test_the_remedies_of_a_directed_scan_are_merged_into_the_integral_keyword_of_the_user(self):
        """
        The route of a directed scan has one integral keyword. A remedy replaces the grid or the accuracy the user gave,
        and the other options of the user are kept. Without a remedy the keyword of the user is written as given.
        """
        grid, acc2e = 'int=grid=300590', 'int=(Acc2E=14)'
        for keyword, trsh_methods, expected in [
                ('integral=(grid=superfinegrid)', [grid], {'grid=300590', 'Acc2E=12'}),
                ('integral=(grid=superfinegrid)', [acc2e, grid], {'grid=300590', 'Acc2E=14'}),
                ('int=superfine', [grid], {'grid=300590', 'Acc2E=12'}),
                ('int=grid=99590', [grid], {'grid=300590', 'Acc2E=12'}),
                ('int=grid=-96032', [grid], {'grid=300590', 'Acc2E=12'}),
                ('Int(Grid=UltraFine, Acc2E=11)', [grid], {'grid=300590', 'Acc2E=11'}),
                ('Integral=(SG1Grid,Acc2E=11,DKH2)', [acc2e, grid], {'grid=300590', 'Acc2E=14', 'DKH2'}),
                ('integral=(grid=superfinegrid)', [acc2e], {'grid=superfinegrid', 'Acc2E=14'}),
                ('integral=(grid=superfinegrid)', [], {'grid=superfinegrid'})]:
            with self.subTest(keyword=keyword, trsh_methods=trsh_methods):
                route = self.render(job_type='directed_scan', fine=False, trsh_methods=trsh_methods,
                                    keyword=f'{keyword} pop=full')
                clauses = re.findall(r'(?i)\bint(?:egral)?=?\((.*?)\)', route)
                self.assertEqual(len(re.findall(r'(?i)\bint(?:egral)?[=(]', route)), 1, msg=route)
                self.assertEqual(len(clauses), 1, msg=route)
                self.assertEqual(sorted(option.strip() for option in clauses[0].split(',')), sorted(expected))
                self.assertIn('pop=full', route)


class TestGaussianAdapterOptLadder(unittest.TestCase):
    """
    P3: the opt=() clause the adapter renders from the MaxOptCycles remedy ladder must carry a
    single, non-conflicting force-constant directive, and a TS route must never receive GDIIS.
    """

    def render(self, trsh_list, is_ts):
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterOptLadder_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        if is_ts:
            spc = ARCSpecies(label='TS0', is_ts=True,
                             xyz=['O 0.0 0.0 0.0', 'H 0.0 0.0 0.97', 'H 0.94 0.0 -0.24'])
        else:
            spc = ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)
        job = GaussianAdapter(execution_type='incore', job_type='opt',
                              level=Level(method='wb97xd', basis='def2tzvp'), project='test',
                              project_directory=project_directory, species=[spc], testing=True,
                              fine=False, args={'trsh': {'trsh': trsh_list}})
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return next(line for line in f if line.startswith('#'))

    def test_recalcfc_supersedes_base_calcfc(self):
        """When the ladder adds recalcfc, the base calcfc must be dropped (no conflicting FC opts)."""
        route = self.render(['opt=(maxcycle=200)', 'opt=(recalcfc=5)'], is_ts=False)
        self.assertIn('recalcfc=5', route)
        self.assertNotIn('calcfc,', route.replace('recalcfc', ''))

    def test_calcall_supersedes_recalcfc_and_calcfc(self):
        """calcall is most aggressive: it must drop both recalcfc and calcfc."""
        route = self.render(['opt=(recalcfc=5)', 'opt=(calcall)'], is_ts=False)
        self.assertIn('calcall', route)
        self.assertNotIn('recalcfc', route)
        self.assertNotIn('calcfc', route)

    def test_ts_route_renders_hessian_ladder(self):
        """
        A TS opt route built from the TS ladder renders ts, the maxcycle of the base route and the recomputed
        Hessian, with the base calcfc superseded by recalcfc and no GDIIS.
        """
        route = self.render(['opt=(maxcycle=200)', 'opt=(recalcfc=5)'], is_ts=True)
        opt_keywords = re.search(r'opt=\((.*?)\)', route).group(1).split(',')
        self.assertIn('ts', opt_keywords)
        self.assertIn('recalcfc=5', opt_keywords)
        self.assertIn('noeigentest', opt_keywords)
        self.assertIn('maxcycle=200', route)
        self.assertNotIn('calcfc,', route.replace('recalcfc', ''))
        self.assertNotIn('GDIIS', route)

    def test_method_without_analytic_hessian_gets_no_force_constants(self):
        """A method with no analytic second derivatives never renders calcfc, recalcfc or calcall."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterOptLadder_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        job = GaussianAdapter(execution_type='incore', job_type='composite',
                              level=Level(method='rocbs-qb3'), project='test',
                              project_directory=project_directory,
                              species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)], testing=True,
                              fine=False, args={'trsh': {'trsh': ['opt=(maxcycle=200)']}})
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            route = next(line for line in f if line.startswith('#'))
        self.assertIn('maxcycle=200', route)
        self.assertNotIn('calcfc', route)
        self.assertNotIn('calcall', route)

    def render_ro_route(self, method, species, remedies, ess_trsh_methods=None):
        """Render the route of a composite job of one species with the given troubleshooting remedies."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterROMethod_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        job = GaussianAdapter(execution_type='incore', job_type='composite', level=Level(method=method),
                              project='test', project_directory=project_directory, species=[species],
                              testing=True, args={'trsh': remedies if isinstance(remedies, dict) else {'trsh': remedies}},
                              ess_trsh_methods=ess_trsh_methods)
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return next(line for line in f if line.startswith('#')).lower()

    def test_a_route_without_opt_options_renders_a_bare_opt(self):
        """A non-TS job of a method without an analytic Hessian renders a bare opt, never an empty opt=()."""
        water = ARCSpecies(label='H2O', xyz=['O 0.0 0.0 0.12\nH 0.0 0.76 -0.48\nH 0.0 -0.76 -0.48'])
        route = self.render_ro_route('rocbs-qb3', water, [])
        self.assertEqual(len(re.findall(r'\bopt\b', route)), 1)
        self.assertNotIn('opt=', route)
        self.assertIn('#p opt rocbs-qb3', route)

    def test_an_opt_remedy_replaces_the_bare_opt_instead_of_adding_a_second_keyword(self):
        """An opt remedy merged into a route without opt options leaves exactly one opt keyword."""
        water = ARCSpecies(label='H2O', xyz=['O 0.0 0.0 0.12\nH 0.0 0.76 -0.48\nH 0.0 -0.76 -0.48'])
        route = self.render_ro_route('rocbs-qb3', water, ['opt=(maxcycle=200)'])
        self.assertEqual(len(re.findall(r'\bopt\b', route)), 1)
        self.assertIn('opt=(maxcycle=200)', route)
        self.assertNotIn('opt=()', route)

    def test_a_quadratic_scf_remedy_of_an_ro_method(self):
        """
        An RO method is never given ``use=L506`` by default. Gaussian has no SCF=QC for a restricted open-shell
        wavefunction, so for an open-shell species a ``qc`` remedy is rendered as ``use=L506`` with no ``qc`` or
        ``xqc`` left in the route. For a closed-shell species, whose SCF is restricted closed-shell and for which
        ``use=L506`` fails in link 506, the ``qc`` is kept as is. A method without the RO prefix upgrades ``qc``
        to ``xqc``.
        """
        water = ARCSpecies(label='H2O', xyz=['O 0.0 0.0 0.12\nH 0.0 0.76 -0.48\nH 0.0 -0.76 -0.48'])
        hydroxyl = ARCSpecies(label='OH', xyz=['O 0.0 0.0 0.0\nH 0.0 0.0 0.97'], multiplicity=2)
        route = self.render_ro_route('rocbs-qb3', hydroxyl, ['scf=(qc)'])
        self.assertIn('use=l506', route)
        self.assertNotIn('qc', route)
        self.assertNotIn('scf=()', route)
        route = self.render_ro_route('rocbs-qb3', hydroxyl, ['scf=(MaxCycle=512,qc)'])
        self.assertIn('use=l506', route)
        self.assertNotIn('qc', route)
        self.assertIn('scf=(maxcycle=512)', route)
        route = self.render_ro_route('rocbs-qb3', water, ['scf=(qc)'])
        self.assertNotIn('l506', route)
        self.assertNotIn('xqc', route)
        self.assertIn('scf=(qc)', route)
        for spc in (water, hydroxyl):
            route = self.render_ro_route('cbs-qb3', spc, ['scf=(qc)'])
            self.assertNotIn('l506', route)
            self.assertIn('scf=(xqc)', route)
        for remedies in ([], ['scf=(MaxCycle=512)']):
            for spc in (water, hydroxyl):
                self.assertNotIn('l506', self.render_ro_route('rocbs-qb3', spc, remedies))

    def test_a_legacy_use_l506_keyword_is_not_added_twice(self):
        """A route text that already carries use=L506 keeps one use=L506 when its qc option is removed."""
        hydroxyl = ARCSpecies(label='OH', xyz=['O 0.0 0.0 0.0\nH 0.0 0.0 0.97'], multiplicity=2)
        route = self.render_ro_route('rocbs-qb3', hydroxyl, ['scf=(qc)', 'use=L506'])
        self.assertEqual(route.count('use=l506'), 1)
        self.assertNotIn('qc', route)

    def test_a_quadratic_scf_remedy_is_decided_per_species_in_a_multi_species_ro_input(self):
        """
        In a multi-species input of an RO method, a ``qc`` remedy is rendered as ``use=L506`` for the open-shell
        species only, and the closed-shell species keeps ``qc``.
        """
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterROMultiSpecies_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        species = [ARCSpecies(label='OH', xyz=['O 0.0 0.0 0.0\nH 0.0 0.0 0.97'], multiplicity=2),
                   ARCSpecies(label='H2O', xyz=['O 0.0 0.0 0.12\nH 0.0 0.76 -0.48\nH 0.0 -0.76 -0.48'])]
        for spc in species:
            spc.multi_species = 'pair'
        job = GaussianAdapter(execution_type='incore', job_type='composite', level=Level(method='rocbs-qb3'),
                              project='test', project_directory=project_directory, species=species,
                              testing=True, run_multi_species=True, args={'trsh': {'trsh': ['scf=(qc)']}})
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            routes = [line.lower() for line in f if line.startswith('#')]
        self.assertEqual(len(routes), 2)
        self.assertIn('use=l506', routes[0])
        self.assertNotIn('qc', routes[0])
        self.assertNotIn('l506', routes[1])
        self.assertIn('scf=(qc)', routes[1])
        self.assertNotIn('xqc', routes[1])

    def test_a_structured_quadratic_scf_remedy_is_decided_per_species_in_a_multi_species_ro_input(self):
        """
        Structured remedies with the quadratic SCF rung give ``use=L506`` for the open-shell species of a
        multi-species RO input, and the closed-shell species keeps ``qc``.
        """
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterROStructured_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        species = [ARCSpecies(label='OH', xyz=['O 0.0 0.0 0.0\nH 0.0 0.0 0.97'], multiplicity=2),
                   ARCSpecies(label='H2O', xyz=['O 0.0 0.0 0.12\nH 0.0 0.76 -0.48\nH 0.0 -0.76 -0.48'])]
        for spc in species:
            spc.multi_species = 'pair'
        remedies = trsh.GaussianRemedies(scf=('qc',))
        job = GaussianAdapter(execution_type='incore', job_type='composite', level=Level(method='rocbs-qb3'),
                              project='test', project_directory=project_directory, species=species,
                              testing=True, run_multi_species=True,
                              args={'trsh': {trsh.REMEDIES_KEY: remedies.as_dict()}})
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            routes = [line.lower() for line in f if line.startswith('#')]
        self.assertEqual(len(routes), 2)
        self.assertIn('use=l506', routes[0])
        self.assertNotIn('qc', routes[0])
        self.assertNotIn('l506', routes[1])
        self.assertIn('scf=(qc)', routes[1])
        self.assertNotIn('xqc', routes[1])

    def test_an_l506_failure_advances_the_scf_ladder_of_an_open_shell_ro_job(self):
        """
        After the use=L506 rung of an open-shell RO job fails in link 506, the next rung is rendered with its own
        options and with neither use=L506 nor qc or xqc, and so are the rungs after it.
        """
        hydroxyl = ARCSpecies(label='OH', xyz=['O 0.0 0.0 0.0\nH 0.0 0.0 0.97'], multiplicity=2)
        level = {'method': 'rocbs-qb3', 'basis': ''}
        scf_status = {'keywords': ['SCF', 'GL502', 'NoSymm'], 'error': 'Unconverged SCF'}
        l506_status = {'keywords': ['no_xqc', 'GL506'], 'error': 'The restricted open-shell SCF (link 506) failed.'}
        methods, routes = list(), list()
        for status in (scf_status, l506_status, scf_status, scf_status):
            out = trsh.trsh_ess_job('OH', level, None, status, 'composite', 'gaussian', False, 16, 2, 8, methods)
            methods = out[1]
            self.assertFalse(out[11], str(status))
            routes.append(self.render_ro_route('rocbs-qb3', hydroxyl, out[7], ess_trsh_methods=methods))
        self.assertIn('use=l506', routes[0])
        self.assertNotIn('qc', routes[0])
        self.assertNotIn('maxcycle', routes[0])
        self.assertNotIn('scf=(qc)', methods)
        self.assertIn('no_xqc', methods)
        for route, option in zip(routes[1:], ('cdiis', 'nodiis', 'guess=indo')):
            self.assertNotIn('l506', route)
            self.assertNotIn('qc', route)
            self.assertIn('ndamp=30', route)
            self.assertIn(option, route)

    def test_split_quadratic_scf_options(self):
        """The quadratic options are removed in any letter case, the others stay in order, and removal is reported."""
        self.assertEqual(split_quadratic_scf_options(['qc']), ([], True))
        self.assertEqual(split_quadratic_scf_options(['xqc', 'NDamp=30']), (['NDamp=30'], True))
        self.assertEqual(split_quadratic_scf_options(['NDamp=30']), (['NDamp=30'], False))
        self.assertEqual(split_quadratic_scf_options([]), ([], False))
        self.assertEqual(split_quadratic_scf_options(['QC']), ([], True))
        self.assertEqual(split_quadratic_scf_options(['XQC', 'NDamp=30', 'qc']), (['NDamp=30'], True))

    def test_no_tight_drops_the_tight_criterion_from_a_fine_opt(self):
        """A recorded no_tight removes tight from the opt keywords of a fine optimization and keeps the rest."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterOptLadder_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        routes = dict()
        for methods in ([], ['no_tight']):
            job = GaussianAdapter(execution_type='incore', job_type='opt',
                                  level=Level(method='wb97xd', basis='def2tzvp'), project='test',
                                  project_directory=project_directory,
                                  species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)], testing=True,
                                  fine=True, ess_trsh_methods=methods, args={'trsh': {'trsh': ['opt=(maxcycle=200)']}})
            job.write_input_file()
            with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
                routes[bool(methods)] = next(line for line in f if line.startswith('#'))
        self.assertRegex(routes[False], r'opt=\([^)]*\btight\b[^)]*\)')
        self.assertNotRegex(routes[True], r'opt=\([^)]*\btight\b[^)]*\)')
        self.assertIn('maxstep=5', routes[True])
        self.assertIn('scf=(direct,tight)', routes[True])


class TestSetCCMaxcyc(unittest.TestCase):
    """
    Contains unit tests for the coupled-cluster iteration limit written into a Gaussian method.
    """

    def test_methods_gain_the_limit(self):
        """Iterative coupled-cluster, QCI and Brueckner methods carry the limit among their options."""
        self.assertEqual(set_cc_maxcyc('ccsd(t)', 100), 'ccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('ccsd', 200), 'ccsd(maxcyc=200)')
        self.assertEqual(set_cc_maxcyc('uccsd(t)', 100), 'uccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('roccsd(t)', 100), 'roccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('QCISD(T)', 100), 'QCISD(T,maxcyc=100)')

    def test_other_methods_are_unchanged(self):
        """A method without an amplitude iteration is returned as it came."""
        for method in ('wb97xd', 'cbs-qb3', 'mp2', 'hf', 'b3lyp'):
            self.assertEqual(set_cc_maxcyc(method, 100), method)

    def test_cisd_gains_the_limit(self):
        """A CISD or CID method carries the limit among its options."""
        self.assertEqual(set_cc_maxcyc('cisd', 100), 'cisd(maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('cid', 100), 'cid(maxcyc=100)')

    def test_an_existing_limit_is_replaced_by_one_option(self):
        """A method that already has a MaxCyc option ends with a single one, the larger of the two limits."""
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc=30)', 100), 'ccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc=300)', 100), 'ccsd(t,maxcyc=300)')
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc=100)', 100), 'ccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('ccsd(maxcyc=300)', 200), 'ccsd(maxcyc=300)')

    def test_an_existing_limit_is_found_in_any_letter_case(self):
        """The option name is matched without regard to case, and the method name keeps its case."""
        self.assertEqual(set_cc_maxcyc('CCSD(T,MaxCyc=300)', 100), 'CCSD(T,maxcyc=300)')
        self.assertEqual(set_cc_maxcyc('uccsd(t,MAXCYC=20)', 100), 'uccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('QCISD(MaxCyc=150,T)', 100), 'QCISD(T,maxcyc=150)')

    def test_other_options_are_kept_in_order(self):
        """The options other than MaxCyc keep their order when the limit is replaced."""
        self.assertEqual(set_cc_maxcyc('ccsd(full,maxcyc=300,t,conver=8)', 100), 'ccsd(full,t,conver=8,maxcyc=300)')
        self.assertEqual(set_cc_maxcyc('ccsd(full,t,conver=8)', 100), 'ccsd(full,t,conver=8,maxcyc=100)')

    def test_a_malformed_existing_limit_is_replaced(self):
        """A MaxCyc option without a numeric value is dropped, and the requested limit is written."""
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc=abc)', 100), 'ccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc)', 100), 'ccsd(t,maxcyc=100)')

    def test_the_spellings_of_the_limit_are_one_option(self):
        """The option names maxcyc, maxcycle and maxcycles are the same option, so a second one is never written."""
        self.assertEqual(set_cc_maxcyc('uccsd(t,maxcycle=300)', 100), 'uccsd(t,maxcyc=300)')
        self.assertEqual(set_cc_maxcyc('ccsd(t,MaxCycles=30)', 100), 'ccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('ccsd(maxcyc=20,t,maxcycle=250)', 100), 'ccsd(t,maxcyc=250)')

    def test_only_ascii_digits_are_read_as_a_limit(self):
        """A limit of ASCII digits is read, with a leading plus or zeros; any other value is dropped, not raised."""
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc=+300)', 100), 'ccsd(t,maxcyc=300)')
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc=0300)', 100), 'ccsd(t,maxcyc=300)')
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc=+030)', 100), 'ccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc=0)', 100), 'ccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc=abc)', 100), 'ccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc=\u00b2)', 100), 'ccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc=\u0663\u0660\u0660)', 100), 'ccsd(t,maxcyc=100)')
        self.assertEqual(set_cc_maxcyc('ccsd(t,maxcyc=-5)', 100), 'ccsd(t,maxcyc=100)')

    def test_a_user_limit_renders_once_in_the_route(self):
        """A job whose level carries a MaxCyc option renders one MaxCyc, never lower than the user's."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterUserMaxcyc_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        for user_limit, expected in ((300, 300), (30, 100)):
            job = GaussianAdapter(execution_type='incore', job_type='sp',
                                  level=Level(method=f'CCSD(T,MaxCyc={user_limit})', basis='cc-pvdz'),
                                  project='test', project_directory=project_directory,
                                  species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                                  testing=True, ess_trsh_methods=['cc_maxcyc=100'])
            job.write_input_file()
            with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
                route = next(line for line in f if line.startswith('#'))
            self.assertEqual(route.lower().count('maxcyc'), 1, route)
            self.assertIn(f'maxcyc={expected}', route.lower())

    def test_a_composite_job_renders_the_limit_as_a_route_keyword(self):
        """A composite method takes the limit as a separate keyword of its coupled-cluster or QCI step."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterCCMaxcyc_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        expected = {'cbs-qb3': 'ccsd=(maxcyc=200)', 'g4': 'ccsd=(maxcyc=200)', 'cbs-apno': 'qcisd=(maxcyc=200)',
                    'g2': 'qcisd=(maxcyc=200)'}
        for method, keyword in expected.items():
            routes = list()
            for methods in ([], ['cc_maxcyc=100', 'cc_maxcyc=200']):
                job = GaussianAdapter(execution_type='incore', job_type='composite',
                                      level=Level(method=method), project='test',
                                      project_directory=project_directory,
                                      species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                                      testing=True, ess_trsh_methods=methods)
                job.write_input_file()
                with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
                    routes.append(next(line for line in f if line.startswith('#')))
            self.assertNotIn('maxcyc', routes[0], method)
            self.assertIn(keyword, routes[1], method)
            self.assertNotIn('xqcisd', routes[1], method)

    def test_a_g2_job_renders_the_limit_of_its_qcisd_step(self):
        """G2 takes the iteration limit as ``qcisd=(maxcyc=N)``, which follows the attempted limits 100 then 200."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterG2Maxcyc_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        for methods, limit in ((['cc_maxcyc=100'], 100), (['cc_maxcyc=100', 'cc_maxcyc=200'], 200)):
            job = GaussianAdapter(execution_type='incore', job_type='composite', level=Level(method='g2'),
                                  project='test', project_directory=project_directory,
                                  species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                                  testing=True, ess_trsh_methods=methods)
            job.write_input_file()
            with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
                route = next(line for line in f if line.startswith('#'))
            self.assertIn(f'qcisd=(maxcyc={limit})', route)
            self.assertEqual(route.count('maxcyc'), 1)

    def test_a_cc_job_renders_the_limit(self):
        """A single point with the cc_maxcyc marker writes the limit into its method."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterCCMaxcyc_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        routes = list()
        for methods in ([], ['cc_maxcyc=100', 'cc_maxcyc=200']):
            job = GaussianAdapter(execution_type='incore', job_type='sp',
                                  level=Level(method='ccsd(t)', basis='cc-pvdz'), project='test',
                                  project_directory=project_directory,
                                  species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)], testing=True,
                                  ess_trsh_methods=methods)
            job.write_input_file()
            with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
                routes.append(next(line for line in f if line.startswith('#')))
        self.assertNotIn('maxcyc', routes[0])
        self.assertIn('ccsd(t,maxcyc=200)', routes[1])
        self.assertNotIn('opt=', routes[1])


class TestGaussianAdapterGuessMixGating(unittest.TestCase):
    """
    Contains unit tests for the guess keyword rendered into the Gaussian route.

    guess=mix is rendered only for a species with multiplicity 1 and more than one radical.
    guess=read (checkfile present) and guess=INDO (troubleshooting) take precedence over it.
    """

    OH_XYZ = ['O 0.0 0.0 0.0\nH 0.0 0.0 0.97']
    C2H4_XYZ = ["""C -0.6 0.0 0.0
                   C 0.6 0.0 0.0
                   H -1.2 0.9 0.0
                   H -1.2 -0.9 0.0
                   H 1.2 0.9 0.0
                   H 1.2 -0.9 0.0"""]
    O2_XYZ = ['O 0.0 0.0 0.0\nO 0.0 0.0 1.2']
    TS_XYZ = ['O 0.0 0.0 0.0\nH 0.0 0.0 0.97\nH 0.94 0.0 -0.24']
    TS_DOUBLET_XYZ = ['H 0.0 0.0 0.0\nH 0.0 0.0 0.93\nH 0.0 0.0 1.86']

    def render(self, species, checkfile=None, args=None, level=None):
        """Render the Gaussian route line for ``species`` and return it."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterGuessMixGating_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        level = level if level is not None else Level(method='wb97xd', basis='def2tzvp')
        job = GaussianAdapter(execution_type='incore', job_type='opt',
                              level=level, project='test',
                              project_directory=project_directory, species=[species], testing=True,
                              checkfile=checkfile, args=args)
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return next(line for line in f if line.startswith('#'))

    def test_singlet_biradical_gets_guess_mix(self):
        """A multiplicity 1 species with two radicals gets guess=mix."""
        route = self.render(ARCSpecies(label='O2_singlet', xyz=self.O2_XYZ,
                                       multiplicity=1, number_of_radicals=2))
        self.assertIn('guess=mix', route)
        self.assertIn('uwb97xd', route)

    def test_closed_shell_singlet_has_no_guess_mix(self):
        """A multiplicity 1 species with no declared radicals gets no guess keyword."""
        route = self.render(ARCSpecies(label='C2H4', xyz=self.C2H4_XYZ, multiplicity=1))
        self.assertNotIn('guess=', route)
        self.assertIn(' wb97xd', route)

    def test_doublet_radical_has_no_guess_mix(self):
        """A multiplicity 2 species gets no guess keyword."""
        route = self.render(ARCSpecies(label='OH', xyz=self.OH_XYZ, multiplicity=2))
        self.assertNotIn('guess=', route)
        self.assertIn('uwb97xd', route)

    def test_triplet_has_no_guess_mix(self):
        """A multiplicity 3 species gets no guess keyword."""
        route = self.render(ARCSpecies(label='O2', xyz=self.O2_XYZ, multiplicity=3))
        self.assertNotIn('guess=', route)
        self.assertIn('uwb97xd', route)

    def test_singlet_ts_without_number_of_radicals_has_no_guess_mix(self):
        """A multiplicity 1 TS with an undeclared number_of_radicals gets no guess keyword."""
        ts = ARCSpecies(label='TS0', is_ts=True, multiplicity=1, xyz=self.TS_XYZ)
        self.assertIsNone(ts.number_of_radicals)
        route = self.render(ts)
        self.assertNotIn('guess=', route)
        self.assertIn('ts', route)

    def test_doublet_ts_has_no_guess_mix(self):
        """A multiplicity 2 TS gets no guess keyword.

        Uses the H + H2 abstraction TS (three electrons), since a doublet requires
        an odd electron count.
        """
        route = self.render(ARCSpecies(label='TS0', is_ts=True, multiplicity=2, xyz=self.TS_DOUBLET_XYZ))
        self.assertNotIn('guess=', route)
        self.assertIn('ts', route)

    def test_singlet_biradical_ts_gets_guess_mix(self):
        """A multiplicity 1 TS with two declared radicals gets guess=mix."""
        route = self.render(ARCSpecies(label='TS0', is_ts=True, multiplicity=1,
                                       number_of_radicals=2, xyz=self.TS_XYZ))
        self.assertIn('guess=mix', route)

    def test_composite_route_of_a_doublet_has_no_prefix_and_no_guess(self):
        """The route written for a doublet at a composite method has no ``u`` prefix and no guess keyword."""
        route = self.render(ARCSpecies(label='OH', xyz=self.OH_XYZ, multiplicity=2), level=Level(method='cbs-qb3'))
        self.assertNotIn('guess=', route)
        self.assertIn('cbs-qb3', route)
        self.assertNotIn('ucbs-qb3', route)

    def test_a_restricted_route_never_carries_guess_mix(self):
        """A species that would take guess=mix on an unrestricted route takes none on a restricted one."""
        biradical = ARCSpecies(label='O2_singlet', xyz=self.O2_XYZ, multiplicity=1, number_of_radicals=2)
        self.assertTrue(needs_broken_symmetry_guess(biradical, restricted=False))
        self.assertFalse(needs_broken_symmetry_guess(biradical, restricted=True))

    def test_guess_mix_is_decided_per_species_in_a_multi_species_input(self):
        """Each species of a multi-species input carries guess=mix only if its own route is unrestricted."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterGuessMixGating_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        species = [ARCSpecies(label='O2_singlet', xyz=self.O2_XYZ, multiplicity=1, number_of_radicals=2),
                   ARCSpecies(label='C2H4', xyz=self.C2H4_XYZ, multiplicity=1)]
        for spc in species:
            spc.multi_species = 'pair'
        job = GaussianAdapter(execution_type='incore', job_type='opt',
                              level=Level(method='wb97xd', basis='def2tzvp'), project='test',
                              project_directory=project_directory, testing=True, run_multi_species=True,
                              species=species)
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            routes = [line for line in f if line.startswith('#')]
        self.assertEqual(len(routes), 2)
        self.assertIn('guess=mix', routes[0])
        self.assertIn('uwb97xd', routes[0])
        self.assertNotIn('guess=', routes[1])
        self.assertNotIn('uwb97xd', routes[1])

    def test_several_species_without_run_multi_species_write_the_input_of_the_first(self):
        """
        A job with several species and ``run_multi_species=False`` writes the input of its first species, with a
        route and a geometry that equal those of the same job holding only that species.
        """
        inputs = list()
        for count in (3, 1):
            project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterSeveralSpecies_')
            self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
            species = [ARCSpecies(label='O2_singlet', xyz=self.O2_XYZ, multiplicity=1, number_of_radicals=2),
                       ARCSpecies(label='C2H4', xyz=self.C2H4_XYZ, multiplicity=1),
                       ARCSpecies(label='OH', xyz=self.OH_XYZ, multiplicity=2)][:count]
            job = GaussianAdapter(execution_type='incore', job_type='opt',
                                  level=Level(method='wb97xd', basis='def2tzvp'), project='test',
                                  project_directory=project_directory, testing=True, run_multi_species=False,
                                  species=species)
            job.write_input_file()
            with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
                inputs.append(f.read())
        routes = [next(line for line in text.splitlines() if line.startswith('#')) for text in inputs]
        self.assertIn('guess=mix', routes[1])
        self.assertEqual(routes[0], routes[1])
        self.assertEqual(inputs[0].split('\n\n', 3)[3], inputs[1].split('\n\n', 3)[3])

    def test_checkfile_guess_read_takes_precedence(self):
        """With a checkfile present, guess=read is rendered instead of guess=mix."""
        checkfile_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, checkfile_dir, ignore_errors=True)
        checkfile = os.path.join(checkfile_dir, 'check.chk')
        with open(checkfile, 'w') as f:
            f.write('dummy')
        for spc in [ARCSpecies(label='O2_singlet', xyz=self.O2_XYZ, multiplicity=1, number_of_radicals=2),
                    ARCSpecies(label='OH', xyz=self.OH_XYZ, multiplicity=2)]:
            route = self.render(spc, checkfile=checkfile)
            self.assertIn('guess=read', route)
            self.assertNotIn('guess=mix', route)

    def test_trsh_guess_indo_takes_precedence(self):
        """guess=INDO requested via troubleshooting is rendered instead of guess=mix."""
        route = self.render(ARCSpecies(label='O2_singlet', xyz=self.O2_XYZ,
                                       multiplicity=1, number_of_radicals=2),
                            args={'trsh': {'trsh': ['guess=INDO']}})
        self.assertIn('guess=INDO', route)
        self.assertNotIn('guess=mix', route)
        self.assertNotIn('guess=read', route)

    def test_adopted_verdict_naming_no_relaxation_gets_guess_mix(self):
        """A singlet TS whose adopted stability verdict names no relaxation gets guess=mix."""
        ts = ARCSpecies(label='TS0', is_ts=True, multiplicity=1, xyz=self.TS_XYZ)
        ts.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        route = self.render(ts)
        self.assertIn('guess=mix', route)
        self.assertIn('uwb97xd', route)

    def test_complex_relaxation_verdict_has_no_guess_mix(self):
        """A singlet TS whose verdict relaxes only the reality of the orbitals (RHF -> CRHF) gets no guess=mix."""
        ts = ARCSpecies(label='TS0', is_ts=True, multiplicity=1, xyz=self.TS_XYZ)
        ts.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True,
                                        'relaxations': ['RHF -> CRHF']}
        route = self.render(ts)
        self.assertNotIn('guess=mix', route)

    def test_adopted_verdict_on_a_well_has_no_guess_mix(self):
        """A singlet well carrying an RHF -> UHF verdict, which ARC reports and does not act on, gets no guess=mix."""
        spc = ARCSpecies(label='C2H4', xyz=self.C2H4_XYZ, multiplicity=1)
        spc.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True,
                                         'relaxations': ['RHF -> UHF']}
        route = self.render(spc)
        self.assertNotIn('guess=mix', route)


class TestGaussianAdapterAnalyticHessianGate(unittest.TestCase):
    """
    Contains unit tests of the Hessian options the Gaussian adapter renders for methods with and without an
    analytic Hessian.
    """

    water = 'O 0.0 0.0 0.12\nH 0.0 0.76 -0.48\nH 0.0 -0.76 -0.48'
    ethanol = """C 1.1658210 -0.4043550 0.0000000
                 C 0.0000000 0.5518050 0.0000000
                 O -1.1894600 -0.2141940 0.0000000
                 H -1.9412580 0.3751850 0.0000000
                 H 2.1054020 0.1451160 0.0000000
                 H 1.1306240 -1.0387850 0.8830320
                 H 1.1306240 -1.0387850 -0.8830320
                 H 0.0476820 1.1930570 0.8835910
                 H 0.0476820 1.1930570 -0.8835910"""

    def render(self, method, job_type='opt', is_ts=False, fine=False, trsh=None, keyword=None, basis=None,
               multiplicity=1, irc_direction='forward', species=None, rewrite=True):
        """Render the route of one job, whose input file is written on construction and again if ``rewrite``."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterAnalyticHessian_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        scan = job_type == 'scan'
        if species is None:
            if scan:
                species = ARCSpecies(label='ethanol', xyz=[self.ethanol],
                                     directed_rotors={'brute_force_sp': [[1, 2], [2, 3]]})
                species.determine_rotors()
            elif is_ts:
                species = ARCSpecies(label='TS0', is_ts=True, xyz=[self.water])
            elif multiplicity > 1:
                species = ARCSpecies(label='OH', xyz=['O 0.0 0.0 0.0\nH 0.0 0.0 0.97'], multiplicity=multiplicity)
            else:
                species = ARCSpecies(label='H2O', xyz=[self.water])
        args = dict()
        if trsh is not None:
            args['trsh'] = {'trsh': trsh}
        if keyword is not None:
            args['keyword'] = keyword
        kwargs = {'irc_direction': irc_direction} if job_type == 'irc' else dict()
        job = GaussianAdapter(execution_type='incore', job_type=job_type, level=Level(method=method, basis=basis),
                              project='test', project_directory=project_directory, species=[species], testing=True,
                              fine=fine, args=args, rotor_index=0 if scan else None, **kwargs)
        if rewrite:
            job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return next(line for line in f if line.startswith('#')).strip()

    def opt_options(self, route):
        """The comma-separated options of the opt keyword of a route."""
        match = re.search(r'opt=\((.*?)\)', route)
        return match.group(1).split(',') if match else []

    def test_a_minimum_without_an_analytic_hessian_requests_no_force_constants(self):
        """A minimum of a gradient-only method is optimized from the estimated Hessian."""
        route = self.render('ccsd(t)', basis='cc-pvdz')
        self.assertTrue(route.startswith('#P opt ccsd(t)/cc-pvdz'), route)
        self.assertEqual(len(re.findall(r'\bopt\b', route)), 1)
        route = self.render('ccsd(t)', basis='cc-pvdz', fine=True)
        self.assertEqual(self.opt_options(route), ['maxcycle=100', 'maxstep=5', 'tight'])

    def test_a_ts_without_an_analytic_hessian_requests_no_force_constants(self):
        """A TS of a gradient-only method keeps ts and noeigentest, and takes the cycle limit of the remedies."""
        route = self.render('ccsd(t)', basis='cc-pvdz', is_ts=True)
        self.assertEqual(self.opt_options(route), ['maxcycle=100', 'noeigentest', 'ts'])
        route = self.render('ccsd(t)', basis='cc-pvdz', is_ts=True, fine=True)
        self.assertEqual(self.opt_options(route), ['maxcycle=100', 'maxstep=5', 'noeigentest', 'tight', 'ts'])
        route = self.render('ccsd(t)', basis='cc-pvdz', is_ts=True, trsh=['opt=(maxcycle=200)'])
        self.assertEqual(self.opt_options(route), ['maxcycle=200', 'noeigentest', 'ts'])

    def test_a_ts_optimization_without_an_analytic_hessian_logs_one_warning(self):
        """The estimated starting Hessian of a TS optimization is reported once per written input."""
        with self.assertLogs('arc', level='WARNING') as logs:
            self.render('ccsd(t)', basis='cc-pvdz', is_ts=True, rewrite=False)
        warnings = [record for record in logs.records if 'no analytic Hessian' in record.getMessage()]
        self.assertEqual(len(warnings), 1)
        self.assertIn('estimated Hessian', warnings[0].getMessage())
        with self.assertNoLogs('arc', level='WARNING'):
            self.render('ccsd(t)', basis='cc-pvdz')
            self.render('wb97xd', basis='def2tzvp', is_ts=True)

    def test_stale_hessian_remedies_are_not_rendered_for_a_method_without_an_analytic_hessian(self):
        """Hessian remedies of an earlier run, restored from the saved args, are dropped from the route."""
        route = self.render('ccsd(t)', basis='cc-pvdz', trsh=['opt=(maxcycle=200,recalcfc=5)'])
        self.assertEqual(self.opt_options(route), ['maxcycle=200'])
        route = self.render('ccsd(t)', basis='cc-pvdz', trsh=['opt=(maxcycle=200)', 'opt=(calcall)'])
        self.assertEqual(self.opt_options(route), ['maxcycle=200'])
        route = self.render('pm7', trsh=['opt=(maxcycle=200,recalcfc=5)'])
        self.assertEqual(self.opt_options(route), ['maxcycle=200'])

    def test_dropping_every_opt_option_renders_one_bare_opt(self):
        """When the filter leaves no opt option, the route has exactly one opt keyword and never opt=()."""
        route = self.render('ccsd(t)', basis='cc-pvdz', trsh=['opt=(recalcfc=5)'])
        self.assertEqual(len(re.findall(r'\bopt\b', route)), 1)
        self.assertNotIn('opt=', route)
        self.assertTrue(route.startswith('#P opt ccsd(t)/cc-pvdz'), route)
        route = self.render('ccsd(t)', basis='cc-pvdz', trsh=['opt=(calcfc)', 'opt=(calcall)'])
        self.assertEqual(len(re.findall(r'\bopt\b', route)), 1)
        self.assertNotIn('opt=', route)

    def test_an_optfreq_job_without_an_analytic_hessian_requests_no_force_constants(self):
        """The optimization of an optfreq job of a method without an analytic Hessian has no calcfc."""
        route = self.render('ccsd(t)', basis='cc-pvdz', job_type='optfreq')
        self.assertTrue(route.startswith('#P opt ccsd(t)/cc-pvdz'), route)
        self.assertNotIn('calcfc', route)

    def test_a_scan_without_an_analytic_hessian_requests_no_force_constants(self):
        """A relaxed scan keeps its modredundant coordinates and drops calcfc, for an analytic method it keeps it."""
        route = self.render('ccsd(t)', basis='cc-pvdz', job_type='scan')
        self.assertEqual(self.opt_options(route), ['maxStep=5', 'modredundant', 'noeigentest'])
        self.assertIn('integral=(grid=ultrafine', route)
        route = self.render('wb97xd', basis='def2tzvp', job_type='scan')
        self.assertEqual(self.opt_options(route), ['calcfc', 'maxStep=5', 'modredundant', 'noeigentest'])

    def test_an_irc_without_an_analytic_hessian_uses_calcfc_and_gradientonly(self):
        """An IRC of a method without analytic second derivatives asks for a first-point Hessian and GradientOnly."""
        route = self.render('ccsd', basis='cc-pvdz', job_type='irc', is_ts=True, irc_direction='reverse')
        self.assertIn('irc=(CalcFC,GradientOnly,maxpoints=50,reverse,stepsize=7)', route)
        self.assertNotIn('CalcAll', route)
        route = self.render('wb97xd', basis='def2tzvp', job_type='irc', is_ts=True, irc_direction='reverse')
        self.assertIn('irc=(CalcAll,maxpoints=50,reverse,stepsize=7)', route)
        self.assertNotIn('GradientOnly', route)

    def test_methods_with_an_analytic_hessian_are_unchanged(self):
        """The routes of DFT, composite and semi-empirical methods with an analytic Hessian keep their options."""
        self.assertEqual(self.opt_options(self.render('wb97xd', basis='def2tzvp')), ['calcfc'])
        self.assertEqual(self.opt_options(self.render('wb97xd', basis='def2tzvp', is_ts=True)),
                         ['calcfc', 'maxcycle=100', 'noeigentest', 'ts'])
        self.assertEqual(self.opt_options(self.render('cbs-qb3', job_type='composite')), ['calcfc'])
        self.assertEqual(self.opt_options(self.render('cbs-qb3', job_type='composite',
                                                      trsh=['opt=(maxcycle=200,calcall)'])),
                         ['calcall', 'maxcycle=200'])
        self.assertEqual(self.opt_options(self.render('wb97xd', basis='def2tzvp',
                                                      trsh=['opt=(maxcycle=200,recalcfc=5)'])),
                         ['maxcycle=200', 'recalcfc=5'])
        self.assertTrue(self.render('am1').startswith('#P opt am1'))
        self.assertEqual(self.opt_options(self.render('am1', trsh=['opt=(maxcycle=200,recalcfc=5)'])),
                         ['maxcycle=200', 'recalcfc=5'])

    def test_a_composite_method_without_an_analytic_hessian_renders_a_bare_opt(self):
        """The composite methods whose optimization step has no analytic Hessian get no calcfc."""
        route = self.render('cbs-apno', job_type='composite')
        self.assertTrue(route.startswith('#P opt cbs-apno'), route)
        self.assertEqual(len(re.findall(r'\bopt\b', route)), 1)

    def test_a_restricted_open_shell_method_requests_no_force_constants(self):
        """An RO method has only numerical frequencies, so its optimization requests no calcfc."""
        route = self.render('rob3lyp', basis='def2tzvp', multiplicity=2)
        self.assertTrue(route.startswith('#P opt '), route)
        self.assertNotIn('calcfc', route)
        route = self.render('rohf', basis='def2tzvp')
        self.assertTrue(route.startswith('#P opt rohf/def2tzvp'), route)

    def test_user_keywords_are_never_filtered(self):
        """An opt keyword the user supplies is rendered, while the same keyword among the remedies is dropped."""
        route = self.render('ccsd', basis='cc-pvdz', keyword={'opt': 'opt=(calcfc)'})
        self.assertEqual(self.opt_options(route), ['calcfc'])
        route = self.render('ccsd', basis='cc-pvdz', trsh=['opt=(calcfc)'])
        self.assertEqual(self.opt_options(route), [])
        route = self.render('ccsd', basis='cc-pvdz', keyword={'opt': 'opt=(calcfc)'},
                            trsh=['opt=(maxcycle=200,recalcfc=5)'])
        self.assertEqual(self.opt_options(route), ['calcfc', 'maxcycle=200'])
        route = self.render('ccsd(t)', basis='cc-pvdz', is_ts=True, keyword={'opt': 'opt=(readfc)'})
        self.assertEqual(self.opt_options(route), ['maxcycle=100', 'noeigentest', 'readfc', 'ts'])

    def test_a_stale_hessian_remedy_of_a_method_without_an_analytic_hessian_adds_no_opt_to_a_non_opt_job(self):
        """
        An sp or irc job of a method without an analytic Hessian, whose remedies hold only a Hessian option, renders
        no opt keyword.
        """
        route = self.render('ccsd(t)', basis='cc-pvdz', job_type='sp', trsh=['opt=(recalcfc=5)'])
        self.assertNotRegex(route, r'\bopt\b')
        route = self.render('ccsd', basis='cc-pvdz', job_type='irc', is_ts=True, trsh=['opt=(recalcfc=5)'])
        self.assertNotRegex(route, r'\bopt\b')
        self.assertIn('irc=(CalcFC,GradientOnly', route)

    def test_a_stale_lqa_is_dropped_from_the_irc_options_of_a_method_without_an_analytic_hessian(self):
        """The LQA remedy is not combined with GradientOnly, while the other IRC remedies and user keywords stay."""
        route = self.render('ccsd', basis='cc-pvdz', job_type='irc', is_ts=True, irc_direction='reverse',
                            trsh=['irc=(maxcycle=200,LQA)'])
        self.assertIn('irc=(CalcFC,GradientOnly,maxcycle=200,maxpoints=50,reverse,stepsize=7)', route)
        self.assertNotIn('LQA', route)
        route = self.render('ccsd', basis='cc-pvdz', job_type='irc', is_ts=True, irc_direction='reverse',
                            trsh=['irc=(maxcycle=200)'], keyword={'irc': 'irc=(LQA)'})
        self.assertIn('LQA', route)
        route = self.render('wb97xd', basis='def2tzvp', job_type='irc', is_ts=True, irc_direction='reverse',
                            trsh=['irc=(maxcycle=200,LQA)'])
        self.assertIn('irc=(CalcAll,LQA,maxcycle=200,maxpoints=50,reverse,stepsize=7)', route)

    def test_the_dropped_hessian_options_are_logged_only_for_a_method_without_an_analytic_hessian(self):
        """
        A superseded Hessian option of a method with an analytic Hessian is not reported as dropped for lack of an
        analytic Hessian.
        """
        with self.assertLogs('arc', level='DEBUG') as logs:
            self.render('ccsd(t)', basis='cc-pvdz', trsh=['opt=(maxcycle=200,recalcfc=5)'])
        self.assertTrue(any('Dropped the Hessian options' in message and 'no analytic Hessian' in message
                            for message in logs.output))
        with self.assertLogs('arc', level='DEBUG') as logs:
            logging.getLogger('arc').debug('render start')
            route = self.render('wb97xd', basis='def2tzvp', trsh=['opt=(calcfc)', 'opt=(recalcfc=5)'])
        self.assertEqual(self.opt_options(route), ['recalcfc=5'])
        self.assertFalse(any('Dropped the Hessian options' in message or 'no analytic Hessian' in message
                             for message in logs.output))


class TestGaussianAdapterStructuredRemedies(unittest.TestCase):
    """
    Contains unit tests of the structured remedies a Gaussian job takes from ``args['trsh']`` (self-contained).
    """

    WATER = ['O 0.0 0.0 0.12\nH 0.0 0.76 -0.48\nH 0.0 -0.76 -0.48']

    def make_job(self, trsh_args, job_type='opt', method='wb97xd', fine=False, ess_trsh_methods=None,
                 multiplicity=1, xyz=None, is_ts=False, **kwargs):
        """Make a job of one species with the given ``args['trsh']``."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianAdapterStructured_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        args = {'trsh': trsh_args} if trsh_args is not None else None
        return GaussianAdapter(execution_type='incore', job_type=job_type,
                               level=Level(method=method, basis='def2tzvp' if method != 'rocbs-qb3' else ''),
                               project='test', project_directory=project_directory,
                               species=[ARCSpecies(label='spc1', xyz=xyz or self.WATER, multiplicity=multiplicity,
                                                   is_ts=is_ts)],
                               testing=True, fine=fine, ess_trsh_methods=ess_trsh_methods, args=args, **kwargs)

    @staticmethod
    def read_route(job):
        """Write the input file of a job and return its route line."""
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return next(line for line in f if line.startswith('#'))

    def render(self, trsh_args, **kwargs):
        """Render the route of a job with the given ``args['trsh']``."""
        return self.read_route(self.make_job(trsh_args, **kwargs))

    def test_structured_and_legacy_remedies_render_the_same_route(self):
        """Remedies given as a dictionary and as the route text they stand for give the same route."""
        pairs = [
            ({'trsh': ['opt=(cartesian)', 'int=(Acc2E=14)', 'nosymm']},
             trsh.GaussianRemedies(opt=('cartesian',), two_electron_accuracy=14, nosymm=True)),
            ({'trsh': ['scf=(qc)', 'nosymm']}, trsh.GaussianRemedies(scf=('qc',), nosymm=True)),
            ({'trsh': ['scf=(CDIIS,NDamp=30)', 'guess=INDO']},
             trsh.GaussianRemedies(scf=('CDIIS', 'NDamp=30'), guess='INDO')),
            ({'trsh': ['opt=(maxcycle=200,recalcfc=5)', 'int=(Acc2E=14)']},
             trsh.GaussianRemedies(opt=('maxcycle=200', 'recalcfc=5'), opt_max_cycles=200, two_electron_accuracy=14)),
        ]
        for fine in (False, True):
            for legacy, remedies in pairs:
                structured = {trsh.REMEDIES_KEY: remedies.as_dict()}
                self.assertEqual(self.render(legacy, fine=fine), self.render(structured, fine=fine), str(legacy))

    def test_every_remedy_field_is_rendered(self):
        """Each field of the remedies shows up in the route, and the groups are merged into one keyword each."""
        remedies = trsh.GaussianRemedies(opt=('maxcycle=200', 'recalcfc=5'), opt_max_cycles=200, scf=('CDIIS', 'NDamp=30'),
                                         two_electron_accuracy=14, nosymm=True, guess='INDO')
        route = self.render({trsh.REMEDIES_KEY: remedies.as_dict()}, is_ts=True)
        self.assertEqual(len(re.findall(r'\bopt=', route)), 1)
        self.assertIn('maxcycle=200', route)
        self.assertIn('recalcfc=5', route)
        self.assertNotIn('maxcycle=100', route)
        self.assertEqual(len(re.findall(r'\bscf=', route)), 1)
        self.assertIn('CDIIS', route)
        self.assertIn('NDamp=30', route)
        self.assertIn('Acc2E=14', route)
        self.assertIn('nosymm', route)
        self.assertIn('guess=INDO', route)

    def test_an_opt_remedy_stays_in_the_route_of_a_later_scf_pass(self):
        """The opt options of the remedies are rendered on every pass, also one that is about the SCF."""
        remedies = trsh.GaussianRemedies(opt=('maxcycle=200', 'recalcfc=5'), opt_max_cycles=200, scf=('qc',))
        route = self.render({trsh.REMEDIES_KEY: remedies.as_dict()})
        self.assertIn('maxcycle=200', route)
        self.assertIn('recalcfc=5', route)
        self.assertIn('scf=(', route)
        self.assertIn('xqc', route)

    def test_an_scf_cycle_limit_does_not_set_the_opt_cycle_limit(self):
        """A maxcycle carried by the scf group of structured remedies is not the cycle limit of the optimization."""
        remedies = trsh.GaussianRemedies(scf=('MaxCycle=128',), two_electron_accuracy=14)
        route = self.render({trsh.REMEDIES_KEY: remedies.as_dict()}, is_ts=True)
        self.assertIn('maxcycle=100', route)
        self.assertIn('MaxCycle=128', route)
        self.assertNotIn('maxcycle=128', route)

    def test_a_legacy_scf_or_irc_cycle_limit_does_not_set_the_opt_cycle_limit(self):
        """In route text, only a maxcycle option of an opt keyword is the cycle limit of the optimization."""
        for text in (['scf=(maxcycle=128)', 'int=(Acc2E=14)'], ['irc=(maxcycle=128)', 'int=(Acc2E=14)']):
            route = self.render({'trsh': text}, is_ts=True)
            self.assertIn('opt=(calcfc,maxcycle=100,', route)
            self.assertNotIn('maxcycle=128,', route.split('wb97xd')[0])
        route = self.render({'trsh': ['scf=(maxcycle=128)', 'opt=(maxcycle=200)']}, is_ts=True)
        self.assertIn('opt=(calcfc,maxcycle=200,', route)

    def test_the_trsh_slot_is_single_spaced(self):
        """The troubleshooting keywords are separated by one space each, and an empty slot adds none."""
        remedies = trsh.GaussianRemedies(nosymm=True, two_electron_accuracy=14, scf=('qc',))
        route = self.render({trsh.REMEDIES_KEY: remedies.as_dict()})
        self.assertIn('nosymm scf=(', route)
        self.assertNotIn('nosymm  scf', route)

    def test_no_xqc_keeps_the_quadratic_option_as_qc(self):
        """With xqc disallowed the qc option is rendered unchanged, and with it allowed it becomes xqc."""
        allowed = trsh.GaussianRemedies(scf=('qc',))
        route = self.render({trsh.REMEDIES_KEY: allowed.as_dict()})
        self.assertIn('xqc', route)
        refused = trsh.GaussianRemedies(scf=('qc',), xqc_allowed=False)
        route = self.render({trsh.REMEDIES_KEY: refused.as_dict()})
        self.assertIn('qc', route)
        self.assertNotIn('xqc', route)

    def test_a_cc_iteration_limit_is_rendered_from_the_remedies(self):
        """The coupled-cluster iteration limit of the remedies is added to the method of a CC job."""
        remedies = trsh.GaussianRemedies(cc_max_cycles=100)
        route = self.render({trsh.REMEDIES_KEY: remedies.as_dict()}, method='ccsd(t)', job_type='sp')
        self.assertIn('maxcyc=100', route.lower())

    def test_write_input_file_leaves_the_args_unchanged(self):
        """Rendering an input file does not modify ``args`` of the job, whatever form the remedies have."""
        remedies = trsh.GaussianRemedies(opt=('maxcycle=200',), opt_max_cycles=200, scf=('qc',), nosymm=True)
        for trsh_args in ({trsh.REMEDIES_KEY: remedies.as_dict()}, {'trsh': ['scf=(qc)', 'opt=(maxcycle=200)']}):
            job = self.make_job(copy.deepcopy(trsh_args))
            before = copy.deepcopy(job.args)
            first = self.read_route(job)
            self.assertEqual(job.args, before)
            self.assertEqual(self.read_route(job), first)

    def test_remedies_survive_a_restart_round_trip(self):
        """A job saved through ``as_dict`` to a YAML file and rebuilt by ``job_factory`` writes the same input."""
        directory = tempfile.mkdtemp(prefix='test_GaussianAdapterRestart_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        remedies = trsh.GaussianRemedies(opt=('cartesian', 'maxcycle=200'), opt_max_cycles=200, scf=('qc',),
                                         two_electron_accuracy=14, nosymm=True)
        job = self.make_job({trsh.REMEDIES_KEY: remedies.as_dict()}, is_ts=True)
        job.write_input_file()
        input_path = os.path.join(job.local_path, input_filenames[job.job_adapter])
        with open(input_path, 'rb') as f:
            original = f.read()
        route = next(line for line in original.decode().splitlines() if line.startswith('#'))
        for rendered in ('cartesian', 'maxcycle=200', 'nosymm', 'Acc2E=14', 'xqc'):
            self.assertIn(rendered, route)
        path = os.path.join(directory, 'restart.yml')
        save_yaml_file(path, job.as_dict())
        restored = read_yaml_file(path)
        self.assertEqual(restored['args']['trsh'], job.args['trsh'])
        restored['species'] = job.species
        for key in ('species_labels', 'reaction_indices', 'restricted_used', 'input_options'):
            restored.pop(key, None)
        restored['reactions'] = None
        rebuilt = job_factory(**restored)
        rebuilt.write_input_file()
        with open(os.path.join(rebuilt.local_path, input_filenames[rebuilt.job_adapter]), 'rb') as f:
            self.assertEqual(f.read(), original)

    def test_a_malformed_remedies_dictionary_is_an_error(self):
        """A job given remedies that are not Gaussian remedies refuses to write an input."""
        for content in ({'software': 'orca'}, {'software': 'gaussian', 'bogus': 1}):
            with self.assertRaises(ValueError):
                self.make_job({trsh.REMEDIES_KEY: content})

    def test_the_legacy_text_is_upgraded_to_remedies(self):
        """Route text under the trsh key is read into the remedies that stand for it."""
        remedies = upgrade_legacy_gaussian_trsh_args(
            {'trsh': ['opt=(cartesian)', 'int=(Acc2E=14)', 'nosymm', 'scf=(qc)', 'guess=INDO', 'irc=(LQA)']}, [])
        self.assertEqual(remedies.opt, ('cartesian',))
        self.assertEqual(remedies.two_electron_accuracy, 14)
        self.assertTrue(remedies.nosymm)
        self.assertEqual(remedies.scf, ('qc',))
        self.assertEqual(remedies.guess, 'INDO')
        self.assertEqual(remedies.irc, ('LQA',))
        self.assertEqual(remedies.extra_keywords, ())

    def test_the_legacy_opt_cycle_limit_is_the_first_one(self):
        """The first maxcycle option of opt is the cycle limit, later ones are dropped, and scf and irc have none."""
        remedies = upgrade_legacy_gaussian_trsh_args({'trsh': ['opt=(maxcycle=200)', 'opt=(maxcycle=300)']}, [])
        self.assertEqual(remedies.opt_max_cycles, 200)
        self.assertEqual(remedies.opt, ('maxcycle=200',))
        remedies = upgrade_legacy_gaussian_trsh_args({'trsh': 'opt=(maxcycle=200)'}, [])
        self.assertEqual(remedies.opt_max_cycles, 200)
        remedies = upgrade_legacy_gaussian_trsh_args(
            {'trsh': ['scf=(maxcycle=128)', 'irc=(maxcycle=128)', 'opt=(cartesian,maxcycle=200)']}, [])
        self.assertEqual(remedies.opt_max_cycles, 200)
        self.assertEqual(remedies.scf, ('maxcycle=128',))
        self.assertEqual(remedies.irc, ('maxcycle=128',))
        remedies = upgrade_legacy_gaussian_trsh_args({'trsh': ['scf=(maxcycle=128)', 'irc=(maxcycle=128)']}, [])
        self.assertIsNone(remedies.opt_max_cycles)
        remedies = upgrade_legacy_gaussian_trsh_args({'trsh': ['opt=(maxcycle=abc,recalcfc=5)']}, [])
        self.assertIsNone(remedies.opt_max_cycles)
        self.assertEqual(remedies.opt, ('recalcfc=5',))
        remedies = upgrade_legacy_gaussian_trsh_args({'trsh': ['opt=(MaxCycle=200)', 'opt=(maxcycle=300)']}, [])
        self.assertEqual(remedies.opt_max_cycles, 200)
        self.assertEqual(remedies.opt, ('MaxCycle=200',))
        for spelling in ('+200', '2_00', '0200', '20.0', ' 200x'):
            remedies = upgrade_legacy_gaussian_trsh_args({'trsh': [f'opt=(maxcycle={spelling},recalcfc=5)']}, [])
            self.assertIsNone(remedies.opt_max_cycles, spelling)
            self.assertEqual(remedies.opt, ('recalcfc=5',), spelling)

    def test_a_legacy_ts_cycle_limit_is_read_only_from_the_opt_option(self):
        """The maxcycle of a TS optimization is that of the opt option, and never one of an scf option."""
        route = self.render({'trsh': ['scf=(maxcycle=128)']}, is_ts=True, multiplicity=1)
        self.assertIn('maxcycle=100', route)
        self.assertNotIn('maxcycle=128', route.replace('scf=(maxcycle=128)', ''))
        route = self.render({'trsh': ['scf=(maxcycle=128)', 'opt=(maxcycle=200)']}, is_ts=True, multiplicity=1)
        self.assertIn('maxcycle=200', route)
        self.assertNotIn('maxcycle=100', route)

    def test_the_legacy_upgrade_reads_the_history(self):
        """The grid, the CC limit, no_tight and no_xqc come from the history, and a no_xqc value counts too."""
        history = ['int=grid=300590', 'cc_maxcyc=100', 'no_tight', 'no_xqc']
        remedies = upgrade_legacy_gaussian_trsh_args({'trsh': ['int=grid=300590']}, history)
        self.assertEqual(remedies.integration_grid, '300590')
        self.assertEqual(remedies.cc_max_cycles, 100)
        self.assertFalse(remedies.opt_tight)
        self.assertFalse(remedies.xqc_allowed)
        self.assertEqual(remedies.extra_keywords, ())
        remedies = upgrade_legacy_gaussian_trsh_args({'trsh': ['scf=(qc)'], 'no_xqc': 'no_xqc'}, [])
        self.assertFalse(remedies.xqc_allowed)

    def test_the_legacy_upgrade_keeps_the_order_of_other_keywords(self):
        """Keywords the remedies have no field for, and nosymm among them, keep the order they had."""
        remedies = upgrade_legacy_gaussian_trsh_args({'trsh': ['foo=bar', 'nosymm', 'baz']}, [])
        self.assertEqual(remedies.extra_keywords, ('foo=bar', 'nosymm', 'baz'))
        self.assertFalse(remedies.nosymm)
        remedies = upgrade_legacy_gaussian_trsh_args({'trsh': ['nosymm']}, [])
        self.assertTrue(remedies.nosymm)
        self.assertEqual(remedies.extra_keywords, ())

    def test_the_legacy_upgrade_does_not_modify_its_arguments(self):
        """The arguments of the job and its history are left as they are."""
        trsh_args = {'trsh': ['scf=(qc)', 'opt=(maxcycle=200)', 'nosymm']}
        history = ['no_xqc']
        before = copy.deepcopy((trsh_args, history))
        upgrade_legacy_gaussian_trsh_args(trsh_args, history)
        self.assertEqual((trsh_args, history), before)

    def test_structured_hessian_options_are_dropped_for_a_method_without_an_analytic_hessian(self):
        """The opt remedies of a method without an analytic Hessian keep maxcycle and lose the Hessian options."""
        remedies = trsh.GaussianRemedies(opt=('maxcycle=200', 'recalcfc=5', 'calcall'), opt_max_cycles=200)
        trsh_args = {trsh.REMEDIES_KEY: remedies.as_dict()}
        route = self.render(trsh_args, method='ccsd(t)')
        self.assertIn('maxcycle=200', route)
        for hessian_option in ('calcall', 'recalcfc', 'calcfc'):
            self.assertNotIn(hessian_option, route.lower())
        route = self.render(trsh_args, method='wb97xd')
        self.assertIn('calcall', route)
        self.assertNotIn('recalcfc', route)

    def test_structured_hessian_options_alone_leave_a_bare_opt_for_an_optimization(self):
        """A method without an analytic Hessian whose only opt remedy is a Hessian option renders a bare opt."""
        remedies = trsh.GaussianRemedies(opt=('calcall',))
        route = self.render({trsh.REMEDIES_KEY: remedies.as_dict()}, method='ccsd(t)')
        self.assertRegex(route, r'#P opt\s')
        self.assertNotIn('opt=(', route)
        route = self.render({trsh.REMEDIES_KEY: remedies.as_dict()}, method='ccsd(t)', job_type='sp')
        self.assertNotRegex(route, r'(?<![\w-])opt(?![\w-])')

    def test_structured_lqa_is_dropped_for_an_irc_of_a_method_without_an_analytic_hessian(self):
        """The irc remedies of a method without an analytic Hessian lose LQA, whose route uses GradientOnly."""
        remedies = trsh.GaussianRemedies(irc=('LQA', 'maxcycle=200'))
        trsh_args = {trsh.REMEDIES_KEY: remedies.as_dict()}
        route = self.render(trsh_args, method='ccsd(t)', job_type='irc', irc_direction='forward')
        self.assertIn('GradientOnly', route)
        self.assertIn('maxcycle=200', route)
        self.assertNotIn('LQA', route)
        route = self.render(trsh_args, method='wb97xd', job_type='irc', irc_direction='forward')
        self.assertIn('LQA', route)

    def test_read_remedies_prefers_the_structured_form(self):
        """Structured remedies are read as given, and arguments without a trsh entry give no remedies."""
        remedies = trsh.GaussianRemedies(opt=('cartesian',))

        def upgrade(trsh_args):
            return upgrade_legacy_gaussian_trsh_args(trsh_args, [])

        self.assertEqual(trsh.read_remedies({trsh.REMEDIES_KEY: remedies.as_dict()}, trsh.GaussianRemedies, upgrade),
                         remedies)
        self.assertEqual(trsh.read_remedies(None, trsh.GaussianRemedies, upgrade), trsh.GaussianRemedies())
        self.assertEqual(trsh.read_remedies({}, trsh.GaussianRemedies, upgrade), trsh.GaussianRemedies())


class TestGaussianMethodSpelling(unittest.TestCase):
    """
    Contains unit tests for writing a method that another program spells differently in the Gaussian spelling.
    """

    def render(self, level: Level) -> tuple[GaussianAdapter, str]:
        """Write the input of an opt job of a triplet oxygen atom at a level, and return the job and its route."""
        project_directory = tempfile.mkdtemp(prefix='test_GaussianMethodSpelling_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        job = GaussianAdapter(execution_type='queue', job_type='opt', level=level, project='test',
                              project_directory=project_directory,
                              species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)], testing=True)
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            content = f.read()
        return job, next(line for line in content.splitlines() if line.startswith('#'))

    def test_a_level_given_in_the_qchem_spelling_is_written_in_the_gaussian_spelling(self):
        """Test that a Gaussian level written with the Q-Chem spelling stores and writes the Gaussian spelling"""
        for method, expected in (('m06-2x', 'm062x'), ('wb97x-d', 'wb97xd'), ('pbe0', 'pbe1pbe')):
            with self.subTest(method=method):
                job, route = self.render(Level(method=method, basis='def2tzvp', software='gaussian'))
                self.assertIn(f' u{expected}/def2tzvp ', route)
                self.assertEqual(job.level.method, expected)

    def test_a_level_whose_software_is_set_afterwards_is_written_in_the_gaussian_spelling(self):
        """Test that a level deduced to Q-Chem whose software is then set to Gaussian, as the scheduler does when it
        cannot deduce the software, is written in the Gaussian spelling and keeps its method"""
        level = Level(repr='m06-2x/def2tzvp')
        self.assertEqual(level.software, 'qchem')
        level.software = 'gaussian'
        job, route = self.render(level)
        self.assertIn(' um062x/def2tzvp ', route)
        self.assertEqual(job.level.method, 'm06-2x')


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
