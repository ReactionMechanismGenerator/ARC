#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.adapters.gaussian module
"""

import math
import os
import re
import shutil
import tempfile
import unittest

from arc.common import ARC_TESTING_PATH
from arc.job.adapters.gaussian import (STABILITY_KEYWORD, GaussianAdapter, fold_integral_options,
                                       get_integral_option_name, get_memory_headroom_fraction,
                                       pop_integral_options)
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
            args['trsh'] = {'trsh': trsh_keyword}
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
        # First SCF error - maxcycle=128,nosymm
        job_status = {'keywords': ['SCF', 'NoSymm']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = {'trsh': trsh_keyword}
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
        # Second SCF error - Includes previous SCF error and xqc
        job_status = {'keywords': ['SCF']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = {'trsh': trsh_keyword}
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
        # Third SCF error - Includes previous SCF errors and NDamp=30
        job_status = {'keywords': ['SCF']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = {'trsh': trsh_keyword}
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
            args['trsh'] = {'trsh': trsh_keyword}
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
        # First SCF error - qc,nosymm
        job_status = {'keywords': ['SCF', 'NoSymm', 'GL301']}
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                       job_type, software, fine, memory_gb,
                                                                       num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = {'trsh': trsh_keyword}
        cls.job_16 = GaussianAdapter(execution_type='local',
                                          job_type='sp',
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
            args['trsh'] = {'trsh': trsh_keyword}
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
            args['trsh'] = {'trsh': trsh_keyword}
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
        ess_trsh_methods = ['scf=(qc)', 'scf=(NDamp=30)', 'scf=(NoDIIS)', 'guess=INDO', 'nosymm']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                            job_type, software, fine, memory_gb,
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = {'trsh': trsh_keyword}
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
        ess_trsh_methods = ['scf=(qc)', 'scf=(NDamp=30)', 'scf=(NoDIIS)', 'guess=INDO', 'nosymm', 'int=grid=300590']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                            job_type, software, fine, memory_gb,
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = {'trsh': trsh_keyword}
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
        ess_trsh_methods = ['scf=(qc)', 'scf=(NDamp=30)', 'scf=(NoDIIS)', 'guess=INDO', 'nosymm', 'int=grid=300590', 'scf=(NoVarAcc)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                            job_type, software, fine, memory_gb,
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = {'trsh': trsh_keyword}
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
            args['trsh'] = {'trsh': trsh_keyword}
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
        # Intend to troubleshoot a MaxOptCycles error by recomputing the Hessian (opt=(recalcfc=5),
        # which supersedes the base calcfc) before any step-algorithm flip.
        job_status = {'keywords': ['MaxOptCycles']}
        ess_trsh_methods = ['opt=(maxcycle=200)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                            job_type, software, fine, memory_gb,
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = {'trsh': trsh_keyword}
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
        # With maxcycle+RFO already tried, the next remedy is the Hessian recompute opt=(recalcfc=5)
        # (it precedes the DIIS accelerators); RFO is retained as the single step algorithm.
        job_status = {'keywords': ['MaxOptCycles']}
        ess_trsh_methods = ['opt=(maxcycle=200)', 'opt=(RFO)']
        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, trsh_keyword, \
            memory, shift, cpu_cores, couldnt_trsh = trsh.trsh_ess_job(label, level_of_theory, server, job_status,
                                                                            job_type, software, fine, memory_gb,
                                                                            num_heavy_atoms, cpu_cores, ess_trsh_methods)
            
        args = {'keyword': {}, 'block': {}}
        if trsh_keyword:
            args['trsh'] = {'trsh': trsh_keyword}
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
        24. Create an input file for a job with MaxOptCycles error - recalcfc=5 with RFO retained as the step algorithm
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

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)      nosymm scf=(direct,tight,xqc)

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

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)      nosymm scf=(NDamp=30,direct,tight,xqc)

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

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)      nosymm scf=(NDamp=30,NoDIIS,direct,tight,xqc)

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

#P opt=(calcfc,cartesian,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)       nosymm scf=(NDamp=30,NoDIIS,direct,tight,xqc)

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

#P opt=(cartesian) integral=(grid=ultrafine, Acc2E=14) guess=INDO wb97xd   IOp(2/9=2000)        nosymm scf=(Fermi,NDamp=30,NoDIIS,NoVarAcc,Noincfock,direct,tight,xqc)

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

#P opt=(calcfc,maxcycle=200,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)       scf=(direct,tight,xqc)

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

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=300590, Acc2E=14) IOp(2/9=2000)     scf=(direct,tight)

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

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)      nosymm scf=(Fermi,NDamp=30,NoDIIS,NoVarAcc,Noincfock,direct,tight,xqc)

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

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=300590, Acc2E=14) IOp(2/9=2000)      scf=(NDamp=30,NoDIIS,NoVarAcc,direct,tight,xqc)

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

#P opt=(calcfc,maxcycle=100,maxstep=5,tight)  wb97xd  integral=(grid=300590, Acc2E=14) IOp(2/9=2000)      scf=(NDamp=30,NoDIIS,NoVarAcc,direct,tight,xqc)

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

#P opt=(calcfc,maxcycle=200,maxstep=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)     scf=(direct,tight)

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

#P opt=(maxcycle=200,maxstep=5,recalcfc=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)     scf=(direct,tight)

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

#P opt=(RFO,maxcycle=200,maxstep=5,recalcfc=5,tight)  wb97xd  integral=(grid=ultrafine, Acc2E=14) IOp(2/9=2000)     scf=(direct,tight)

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
        self.assertIn('integral=(grid=300590)', route)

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


class TestGaussianAdapterNoXqc(unittest.TestCase):
    """
    Contains unit tests for the GaussianAdapter qc -> xqc upgrade and its 'no_xqc' opt-out.

    Self-contained (does not depend on the server settings used by TestGaussianAdapter's fixtures).
    """

    def write_input(self, ess_trsh_methods: list) -> str:
        """Render a Gaussian input with scf=(qc) requested via trsh args and return its content."""
        project_directory = os.path.join(ARC_TESTING_PATH, 'test_GaussianAdapterNoXqc')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        job = GaussianAdapter(execution_type='incore',
                              job_type='opt',
                              level=Level(method='wb97xd', basis='def2tzvp'),
                              project='test',
                              project_directory=project_directory,
                              species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                              testing=True,
                              ess_trsh_methods=ess_trsh_methods,
                              # the scheduler passes the trsh keywords as a list under args['trsh']['trsh']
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
        """Once 'no_xqc' is recorded (Gaussian l508 failed), qc is neither upgraded to xqc nor written."""
        content = self.write_input(ess_trsh_methods=['no_xqc'])
        self.assertNotIn('scf=(qc)', content)
        self.assertNotIn('xqc', content)


class TestGaussianAdapterAcc2E(unittest.TestCase):
    """
    P2: int=(Acc2E=14) must take effect on non-fine opt/IRC jobs (self-contained).
    """

    def render(self, fine, trsh_list, job_type='opt'):
        project_directory = os.path.join(ARC_TESTING_PATH, 'test_GaussianAdapterAcc2E')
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


class TestGaussianAdapterOptLadder(unittest.TestCase):
    """
    P3: the opt=() clause the adapter renders from the MaxOptCycles remedy ladder must carry a
    single, non-conflicting force-constant directive, and a TS route must never receive GDIIS.
    """

    def render(self, trsh_list, is_ts):
        project_directory = os.path.join(ARC_TESTING_PATH, 'test_GaussianAdapterOptLadder')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        # GaussianAdapter derives self.is_ts from species[0].is_ts.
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
        self.assertNotIn('calcfc,', route.replace('recalcfc', ''))  # no standalone calcfc token

    def test_calcall_supersedes_recalcfc_and_calcfc(self):
        """calcall is most aggressive: it must drop both recalcfc and calcfc."""
        route = self.render(['opt=(recalcfc=5)', 'opt=(calcall)'], is_ts=False)
        self.assertIn('calcall', route)
        self.assertNotIn('recalcfc', route)
        self.assertNotIn('calcfc', route)

    def test_ts_route_renders_rfo_ladder(self):
        """
        A TS opt route built from the (TS-aware) ladder renders with ts + RFO + Hessian recompute,
        with the base calcfc superseded by recalcfc. (GDIIS is never produced for a TS - that guard
        lives in arc.job.trsh.prioritize_opt_methods, covered by the trsh tests.)
        """
        route = self.render(['opt=(maxcycle=200)', 'opt=(recalcfc=5)', 'opt=(RFO)'], is_ts=True)
        self.assertIn('ts', route)
        self.assertIn('RFO', route)
        self.assertIn('recalcfc=5', route)
        self.assertNotIn('GDIIS', route)


class TestGaussianAdapterGuessMixGating(unittest.TestCase):
    """
    guess=mix seeds a broken-symmetry initial guess and must only be rendered where such a guess
    is wanted: open-shell (biradical) singlets and TSs. Restricted closed-shell singlets and simple
    high-spin radicals (doublets/triplets) must not carry it. guess=read (checkfile present) and
    guess=INDO (troubleshooting) take precedence.
    """

    OH_XYZ = ['O 0.0 0.0 0.0\nH 0.0 0.0 0.97']
    C2H4_XYZ = ["""C -0.6 0.0 0.0
                   C 0.6 0.0 0.0
                   H -1.2 0.9 0.0
                   H -1.2 -0.9 0.0
                   H 1.2 0.9 0.0
                   H 1.2 -0.9 0.0"""]
    O2_XYZ = ['O 0.0 0.0 0.0\nO 0.0 0.0 1.2']
    TS_XYZ = ['O 0.0 0.0 0.0\nH 0.0 0.0 0.97\nH 1.25 0.0 -0.30\nH 1.98 0.0 -0.48']

    def make_directory(self):
        """Make a scratch directory that is removed after the test."""
        directory = tempfile.mkdtemp(prefix='test_GaussianAdapterGuessMixGating_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        return directory

    def render(self, species, checkfile=None, args=None):
        project_directory = self.make_directory()
        job = GaussianAdapter(execution_type='incore', job_type='opt',
                              level=Level(method='wb97xd', basis='def2tzvp'), project='test',
                              project_directory=project_directory, species=[species], testing=True,
                              checkfile=checkfile, args=args)
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return next(line for line in f if line.startswith('#'))

    def test_closed_shell_singlet_has_no_guess_mix(self):
        """A restricted closed-shell singlet must not carry guess=mix (it cannot break spin symmetry)."""
        route = self.render(ARCSpecies(label='C2H4', xyz=self.C2H4_XYZ, multiplicity=1))
        self.assertNotIn('guess=', route)
        self.assertIn(' wb97xd', route)  # restricted

    def test_doublet_radical_has_no_guess_mix(self):
        """A simple doublet radical converges to a clean <S**2> from the default guess; no mix."""
        route = self.render(ARCSpecies(label='OH', xyz=self.OH_XYZ, multiplicity=2))
        self.assertNotIn('guess=', route)
        self.assertIn('uwb97xd', route)  # unrestricted

    def test_singlet_biradical_keeps_guess_mix(self):
        """An open-shell singlet needs the broken-symmetry guess."""
        route = self.render(ARCSpecies(label='O2_singlet', xyz=self.O2_XYZ,
                                       multiplicity=1, number_of_radicals=2))
        self.assertIn('guess=mix', route)
        self.assertIn('uwb97xd', route)

    def test_ts_keeps_guess_mix(self):
        """A TS opt keeps guess=mix (partial diradical character along the breaking bonds)."""
        route = self.render(ARCSpecies(label='TS0', is_ts=True, multiplicity=2, xyz=self.TS_XYZ))
        self.assertIn('guess=mix', route)
        self.assertIn('ts', route)

    def test_checkfile_guess_read_takes_precedence(self):
        """With a checkfile present, guess=read is rendered for any species, including a TS."""
        checkfile = os.path.join(self.make_directory(), 'check.chk')
        with open(checkfile, 'w') as f:
            f.write('dummy')
        for spc in [ARCSpecies(label='TS0', is_ts=True, multiplicity=2, xyz=self.TS_XYZ),
                    ARCSpecies(label='OH', xyz=self.OH_XYZ, multiplicity=2)]:
            route = self.render(spc, checkfile=checkfile)
            self.assertIn('guess=read', route)
            self.assertNotIn('guess=mix', route)

    def test_trsh_guess_indo_takes_precedence(self):
        """guess=INDO requested via troubleshooting overrides everything, even for a TS."""
        route = self.render(ARCSpecies(label='TS0', is_ts=True, multiplicity=2, xyz=self.TS_XYZ),
                            args={'trsh': {'trsh': ['guess=INDO']}})
        self.assertIn('guess=INDO', route)
        self.assertNotIn('guess=mix', route)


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


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
