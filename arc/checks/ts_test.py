#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.checks.ts module
"""

import copy
import unittest
import os
import shutil
import tempfile
from unittest.mock import Mock, patch

import numpy as np

import arc.checks.ts as ts
from arc.common import ARC_PATH, ARC_TESTING_PATH, almost_equal_lists, read_yaml_file, save_yaml_file
from arc.exceptions import ReactionError
from arc.job.factory import job_factory
from arc.level import Level
from arc.parser.parser import parse_normal_mode_displacement, parse_geometry
from arc.reaction import ARCReaction
from arc.species.converter import xyz_from_data
from arc.species.species import ARCSpecies, TSGuess
from arc.checks.common import NMD_ACCEPTED_ON_IRC_WARNING, NMD_NEAR_MISS_KEY
from arc.checks.nmd_test import make_c2h5cl_rxn
from arc.output import write_output_yml
from arc.statmech.arkane import STATMECH_FAILURE_KEY, ArkaneAdapter
from arc.statmech.arkane_test import ARKANE_FAILURE_STDERR, FakeArkaneRun, arkane_conformer_block


class TestTSChecks(unittest.TestCase):
    """
    Contains unit tests for the check module.
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.scratch_dir = tempfile.mkdtemp(prefix='arc_test_ts_checks_')
        cls.addClassCleanup(shutil.rmtree, cls.scratch_dir, ignore_errors=True)

        cls.rms_list_1 = [0.01414213562373095, 0.05, 0.04, 0.5632938842203065, 0.7993122043357026, 0.08944271909999159,
                          0.10677078252031312, 0.09000000000000001, 0.05, 0.09433981132056604]
        path_1 = os.path.join(ARC_TESTING_PATH, 'freq', 'C3H7_intra_h_TS.out')
        cls.freqs_1, cls.normal_modes_disp_1 = parse_normal_mode_displacement(path_1)
        cls.ts_1 = ARCSpecies(label='TS', is_ts=True)
        cls.ts_1.ts_guesses = [TSGuess(family='intra_H_migration', xyz='C 0 0 0'),
                               TSGuess(family='intra_H_migration', xyz='C 0 0 0'),
                               ]
        cls.ts_xyz_1 = """O      -0.63023600    0.92494700    0.43958200
                          C       0.14513500   -0.07880000   -0.04196400
                          C      -0.97050300   -1.02992900   -1.65916600
                          N      -0.75664700   -2.16458700   -1.81286400
                          H      -1.25079800    0.57954500    1.08412300
                          H       0.98208300    0.28882200   -0.62114100
                          H       0.30969500   -0.94370100    0.59100600
                          H      -1.47626400   -0.10694600   -1.88883800"""  # 'N#[CH].[CH2][OH]'

        cls.ts_xyz_2 = """C        1.279906   -0.191149   -0.024558
                          C       -0.040637    0.517073    0.025028
                          C       -1.318249   -0.255157   -0.038482
                          H       -0.091811    1.556222   -0.280736
                          H        2.096169    0.442456    0.330967
                          H        1.269507   -1.096591    0.591664
                          H       -0.823137    0.291596    1.036018
                          H        1.524901   -0.510401   -1.049451
                          H       -2.222433    0.228641   -0.382279
                          H       -1.279319   -1.336527   -0.018107"""  # C[CH]C <=> [CH2]CC
        cls.r_xyz_2a = """C                  0.50180491   -0.93942231   -0.57086745
                          C                  0.01278145    0.13148427    0.42191407
                          C                 -0.86874485    1.29377369   -0.07163907
                          H                  0.28549447    0.06799101    1.45462711
                          H                  1.44553946   -1.32386345   -0.24456986
                          H                  0.61096295   -0.50262210   -1.54153222
                          H                 -0.24653265    2.11136864   -0.37045418
                          H                 -0.21131163   -1.73585284   -0.61629002
                          H                 -1.51770930    1.60958621    0.71830245
                          H                 -1.45448167    0.96793094   -0.90568876"""
        cls.r_xyz_2b = """C                  0.50180491   -0.93942231   -0.57086745
                          C                  0.01278145    0.13148427    0.42191407
                          H                  0.28549447    0.06799101    1.45462711
                          H                  1.44553946   -1.32386345   -0.24456986
                          H                  0.61096295   -0.50262210   -1.54153222
                          H                 -0.24653265    2.11136864   -0.37045418
                          C                 -0.86874485    1.29377369   -0.07163907
                          H                 -0.21131163   -1.73585284   -0.61629002
                          H                 -1.51770930    1.60958621    0.71830245
                          H                 -1.45448167    0.96793094   -0.90568876"""
        cls.p_xyz_2 = """C                  0.48818717   -0.94549701   -0.55196729
                         C                  0.35993708    0.29146456    0.35637075
                         C                 -0.91834764    1.06777042   -0.01096751
                         H                  0.30640232   -0.02058840    1.37845537
                         H                  1.37634603   -1.48487836   -0.29673876
                         H                  0.54172192   -0.63344406   -1.57405191
                         H                  1.21252186    0.92358349    0.22063264
                         H                 -0.36439762   -1.57761595   -0.41622918
                         H                 -1.43807526    1.62776079    0.73816131
                         H                 -1.28677889    1.04716138   -1.01532486"""
        cls.ts_spc_2 = ARCSpecies(label='TS', is_ts=True, xyz=cls.ts_xyz_2)
        cls.ts_spc_2.mol_from_xyz()
        cls.reactant_2a = ARCSpecies(label='C[CH]C', smiles='C[CH]C', xyz=cls.r_xyz_2a)
        cls.reactant_2b = ARCSpecies(label='C[CH]C', smiles='C[CH]C', xyz=cls.r_xyz_2b)  # Shuffled order, != ts_xyz_2
        cls.product_2 = ARCSpecies(label='[CH2]CC', smiles='[CH2]CC', xyz=cls.p_xyz_2)
        cls.rxn_2a = ARCReaction(r_species=[cls.reactant_2a], p_species=[cls.product_2])
        cls.rxn_2a.ts_species = cls.ts_spc_2
        cls.rxn_2b = ARCReaction(r_species=[cls.reactant_2b], p_species=[cls.product_2])
        cls.rxn_2b.ts_species = cls.ts_spc_2
        cls.job1 = job_factory(job_adapter='gaussian',
                               species=[ARCSpecies(label='SPC', smiles='C')],
                               job_type='composite',
                               level=Level(method='CBS-QB3'),
                               project='test_project',
                               project_directory=os.path.join(cls.scratch_dir, 'job1_project'),
                               )

        cls.rxn_3 = ARCReaction(r_species=[ARCSpecies(label='NH3', smiles='N'), ARCSpecies(label='H', smiles='[H]')],
                                p_species=[ARCSpecies(label='NH2', smiles='[NH2]'), ARCSpecies(label='H2', smiles='[H][H]')])
        cls.rxn_3.ts_species = ARCSpecies(label='TS3', is_ts=True,
                                          xyz=os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH3+H=NH2+H2.out'))

        ccooj_xyz = {'symbols': ('C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H'),
                     'isotopes': (12, 12, 16, 16, 1, 1, 1, 1, 1),
                     'coords': ((-1.10653, -0.06552, 0.042602),
                                (0.385508, 0.205048, 0.049674),
                                (0.759622, 1.114927, -1.032928),
                                (0.675395, 0.525342, -2.208593),
                                (-1.671503, 0.860958, 0.166273),
                                (-1.396764, -0.534277, -0.898851),
                                (-1.36544, -0.740942, 0.862152),
                                (0.97386, -0.704577, -0.082293),
                                (0.712813, 0.732272, 0.947293),
                                )}
        ccooj = ARCSpecies(label='CCOOj', smiles='CCO[O]', xyz=ccooj_xyz)
        cls.rxn_4 = ARCReaction(r_species=[ccooj, ARCSpecies(label='CC', smiles='CC')],
                                p_species=[ARCSpecies(label='CCOOH', smiles='CCOO'), ARCSpecies(label='CCj', smiles='[CH2]C')])
        cls.rxn_4.ts_species = ARCSpecies(label='TS4', is_ts=True,
                                          xyz=os.path.join(ARC_TESTING_PATH, 'composite', 'TS0_composite_2043.out'))

        ea_xyz = """N                  1.27511929   -0.21413688   -0.09829069
                    C                  0.04568411    0.51479456    0.24529057
                    C                 -1.17314611   -0.39875221    0.01838707
                    H                  1.35437220   -1.02559828    0.48071654
                    H                  1.24076865   -0.49175940   -1.05836661
                    H                 -0.03911651    1.38305825   -0.37424716
                    H                  0.08243929    0.81185065    1.27257181
                    H                 -1.08834550   -1.26701591    0.63792481
                    H                 -2.06804111    0.13183054    0.26847684
                    H                 -1.20990129   -0.69580830   -1.00889416"""
        ch3chnh2_xyz = {'symbols': ('C', 'C', 'N', 'H', 'H', 'H', 'H', 'H', 'H'), 'isotopes': (12, 12, 14, 1, 1, 1, 1, 1, 1),
                        'coords': ((-1.126885721359211, 0.0525078449047029, 0.16096122288992248),
                                   (0.3110254709748632, 0.43198882113724923, 0.25317384633324647),
                                   (0.8353039548590167, 1.612144179849946, -0.43980881000393546),
                                   (-1.2280793873408098, -0.9063788436936245, -0.3556390245681601),
                                   (-1.5506369749373963, -0.04972561706616586, 1.1642482560565997),
                                   (-1.7098257757667992, 0.801238249703059, -0.3836181889319467),
                                   (0.9893789736981147, -0.22608070229597396, 0.7909844523882721),
                                   (1.6782473720416846, 1.9880253918558228, -0.007820540824533973),
                                   (0.15476721028478654, 2.3655991320212193, -0.527262390251838))}
        ea = ARCSpecies(label='EA', smiles='NCC', xyz=ea_xyz)
        ch3chnh2 = ARCSpecies(label='CH3CHNH2', smiles='C[CH]N', xyz=ch3chnh2_xyz)
        cls.rxn_5 = ARCReaction(r_species=[ea, ARCSpecies(label='H', smiles='[H]')],
                                p_species=[ch3chnh2, ARCSpecies(label='H2', smiles='[H][H]')])
        cls.rxn_5.ts_species = ARCSpecies(label='TS5', is_ts=True,
                                          xyz=os.path.join(ARC_TESTING_PATH, 'composite', 'TS0_composite_2044.out'))
        cls.rxn_6 = ARCReaction(r_species=[ea, ARCSpecies(label='H', smiles='[H]')],
                                p_species=[ARCSpecies(label='CH2CH2NH2', smiles='[CH2]CN'), ARCSpecies(label='H2', smiles='[H][H]')])
        cls.rxn_6.ts_species = ARCSpecies(label='TS6', is_ts=True,
                                          xyz=os.path.join(ARC_TESTING_PATH, 'composite', 'TS1_composite_695.out'))

        cls.c2h5no2_xyz = """O                  0.62193295    1.59121319   -0.58381518
                             N                  0.43574593    0.41740669    0.07732982
                             O                  1.34135576   -0.35713755    0.18815532
                             C                 -0.87783860    0.10001361    0.65582554
                             C                 -1.73002357   -0.64880063   -0.38564362
                             H                 -1.37248469    1.00642547    0.93625873
                             H                 -0.74723653   -0.51714586    1.52009245
                             H                 -1.23537748   -1.55521250   -0.66607681
                             H                 -2.68617014   -0.87982825    0.03543830
                             H                 -1.86062564   -0.03164117   -1.24991054"""
        cls.rxn_7 = ARCReaction(r_species=[ARCSpecies(label='C2H5NO2', smiles='[O-][N+](=O)CC', xyz=cls.c2h5no2_xyz)],
                                p_species=[ARCSpecies(label='C2H5ONO', smiles='CCON=O')])
        xyz_7 = """O        0.520045    1.026544   -0.223307
                   N        0.818877   -0.207900   -0.075436
                   O        1.964221   -0.523711   -0.014266
                   C       -0.968581    0.050866    0.695117
                   C       -1.903603   -0.321292   -0.395596
                   H       -1.145584    1.019535    1.170709
                   H       -0.740906   -0.730110    1.427000
                   H       -1.628826   -1.274421   -0.863423
                   H       -2.906412   -0.425097    0.055493
                   H       -1.951439    0.465285   -1.158262"""
        cls.rxn_7.ts_species = ARCSpecies(label='TS7', is_ts=True, xyz=xyz_7)
        cls.rxn_8 = ARCReaction(r_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC')],
                                p_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C')])
        cls.rxn_8.ts_species = ARCSpecies(label='TS8', is_ts=True,
                                          xyz=os.path.join(ARC_TESTING_PATH, 'freq', 'TS_nC3H7-iC3H7.out'))
        cls.rxn_8.ts_label = cls.rxn_8.ts_species.label

        cls.ccooj_xyz = {'symbols': ('C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H'),
                         'isotopes': (12, 12, 16, 16, 1, 1, 1, 1, 1),
                         'coords': ((-1.0558210286905791, -0.033295741345331475, -0.10080257427276477),
                                    (0.4179269451258209, 0.1783120494760899, 0.21035514057712598),
                                    (1.192340198620975, -0.6538968331819118, -0.6111144272932062),
                                    (2.447496844713327, -0.41401220066030225, -0.2838136270165004),
                                    (-1.3361400206798786, -1.0915178337292122, 0.0871488160949016),
                                    (-1.2595361812141086, 0.21489046050976668, -1.164118972112424),
                                    (-1.674103962566004, 0.6234141912977972, 0.5469951414070585),
                                    (0.5956635031421627, -0.06437685811832683, 1.2825664049784615),
                                    (0.6725467605584472, 1.2467632926898817, 0.02676370288619609))}
        cls.c2h6_xyz = {'symbols': ('C', 'C', 'H', 'H', 'H', 'H', 'H', 'H'), 'isotopes': (12, 12, 1, 1, 1, 1, 1, 1),
                        'coords': ((0.7556043653036945, 0.024826347908153884, 0.005052054400891163),
                                   (-0.7556043714831743, -0.02482635425984135, -0.005052060396341506),
                                   (1.1738008157989488, -0.9310955032458506, -0.32410611474882567),
                                   (1.118910949297216, 0.8090395514407392, -0.6657965895380061),
                                   (1.1265685376671182, 0.23440078247573526, 1.0127643787045777),
                                   (-1.1738008745316266, 0.9310955099502647, 0.3241060408257655),
                                   (-1.1189110146736851, -0.8090395034382198, 0.6657966599789673),
                                   (-1.1265684046717404, -0.2344009055503307, -1.0127644068816903))}

        cls.species_dict_8 = {spc.label: spc for spc in cls.rxn_8.r_species + cls.rxn_8.p_species + [cls.rxn_8.ts_species]}
        cls.project_directory_8 = os.path.join(cls.scratch_dir, 'rxn_8_project')
        cls.output_dict_8 = {'iC3H7': {'paths': {'freq': os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out'),
                                                 'sp': os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out'),
                                                 'opt': os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out'),
                                                 'composite': ''},
                                       'convergence': True},
                             'nC3H7': {'paths': {'freq': os.path.join(ARC_TESTING_PATH, 'freq', 'nC3H7.out'),
                                                 'sp': os.path.join(ARC_TESTING_PATH, 'opt', 'nC3H7.out'),
                                                 'opt': os.path.join(ARC_TESTING_PATH, 'opt', 'nC3H7.out'),
                                                 'composite': ''},
                                       'convergence': True},
                             'TS8': {'paths': {'freq': os.path.join(ARC_TESTING_PATH, 'freq', 'TS_nC3H7-iC3H7.out'),
                                               'sp': os.path.join(ARC_TESTING_PATH, 'opt', 'TS_nC3H7-iC3H7.out'),
                                               'opt': os.path.join(ARC_TESTING_PATH, 'opt', 'TS_nC3H7-iC3H7.out'),
                                               'composite': ''},
                                     'convergence': True}}

    def test_analyze_ts_normal_mode_displacement(self):
        """Test checking for NMD."""
        # iC3H7 <=> nC3H7
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C3_intraH_8.out')
        self.rxn_2a.ts_species.populate_ts_checks()
        self.rxn_2a.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.assertFalse(self.rxn_2a.ts_species.ts_checks['NMD'])
        ts.check_ts(reaction=self.rxn_2a, job=self.job1, checks=['NMD'])
        self.assertTrue(self.rxn_2a.ts_species.ts_checks['NMD'])

        # C2H5NO2 <=> C2H5ONO
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'C2H5NO2__C2H5ONO.out')
        self.rxn_7.ts_species.populate_ts_checks()
        self.assertFalse(self.rxn_7.ts_species.ts_checks['NMD'])
        ts.check_ts(reaction=self.rxn_7, job=self.job1, checks=['NMD'])
        self.assertTrue(self.rxn_7.ts_species.ts_checks['NMD'])

        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_nC3H7-iC3H7.out')
        self.rxn_8.ts_species.populate_ts_checks()
        self.assertFalse(self.rxn_8.ts_species.ts_checks['NMD'])
        ts.check_ts(reaction=self.rxn_8, job=self.job1, checks=['NMD'])
        self.assertTrue(self.rxn_8.ts_species.ts_checks['NMD'])

    def test_did_ts_pass_all_checks(self):
        """Test the did_ts_pass_all_checks() function."""
        spc = ARCSpecies(label='TS', is_ts=True)
        spc.populate_ts_checks()
        self.assertFalse(ts.ts_passed_checks(spc))

        self.ts_checks = {'E0': False,
                          'e_elect': False,
                          'IRC': False,
                          'freq': False,
                          'NMD': False,
                          'warnings': '',
                          }
        for key in ['E0', 'e_elect', 'IRC', 'freq']:
            spc.ts_checks[key] = True
        self.assertFalse(ts.ts_passed_checks(spc))
        self.assertTrue(ts.ts_passed_checks(spc, exemptions=['NMD', 'warnings']))
        spc.ts_checks['e_elect'] = False

    def test_ts_passed_checks_irc(self):
        """Test that ts_passed_checks() treats the three-valued IRC check correctly."""
        spc = ARCSpecies(label='TS', is_ts=True)
        spc.populate_ts_checks()
        for key in ['E0', 'e_elect', 'freq', 'NMD']:
            spc.ts_checks[key] = True

        spc.ts_checks['IRC'] = True
        self.assertTrue(ts.ts_passed_checks(spc, exemptions=['warnings']))

        spc.ts_checks['IRC'] = None
        self.assertTrue(ts.ts_passed_checks(spc, exemptions=['warnings']))

        spc.ts_checks['IRC'] = False
        self.assertFalse(ts.ts_passed_checks(spc, exemptions=['warnings']))
        self.assertTrue(ts.ts_passed_checks(spc, exemptions=['warnings', 'IRC']))

    def test_check_rxn_e_elect(self):
        """Test the check_rxn_e_elect() function."""
        rxn1 = ARCReaction(r_species=[ARCSpecies(label='s1', smiles='C')], p_species=[ARCSpecies(label='s2', smiles='C')])
        rxn1.ts_species = ARCSpecies(label='TS', is_ts=True)
        # no data
        rxn1.ts_species.populate_ts_checks()
        ts.check_rxn_e_elect(reaction=rxn1)
        self.assertIsNone(rxn1.ts_species.ts_checks['e_elect'])
        # only E0 (incorrect)
        rxn1.r_species[0].e0 = 2
        rxn1.p_species[0].e0 = 50
        rxn1.ts_species.e0 = -100
        rxn1.ts_species.populate_ts_checks()
        ts.check_rxn_e_elect(reaction=rxn1)
        self.assertFalse(rxn1.ts_species.ts_checks['E0'])
        # only E0 (partial data)
        rxn1.r_species[0].e0 = 2
        rxn1.p_species[0].e0 = None
        rxn1.ts_species.e0 = -100
        rxn1.ts_species.populate_ts_checks()
        ts.check_rxn_e_elect(reaction=rxn1)
        self.assertIsNone(rxn1.ts_species.ts_checks['e_elect'])
        # check e_elect (correct)
        rxn1.r_species[0].e_elect = 2
        rxn1.p_species[0].e_elect = 50
        rxn1.ts_species.e_elect = 100
        rxn1.ts_species.populate_ts_checks()
        ts.check_rxn_e_elect(reaction=rxn1)
        self.assertTrue(rxn1.ts_species.ts_checks['e_elect'])
        # incorrect e_elect
        rxn1.r_species[0].e_elect = 2
        rxn1.p_species[0].e_elect = 50
        rxn1.ts_species.e_elect = -100
        rxn1.ts_species.populate_ts_checks()
        ts.check_rxn_e_elect(reaction=rxn1)
        self.assertFalse(rxn1.ts_species.ts_checks['e_elect'])

    def test_determine_changing_bond(self):
        """Test the determine_changing_bond() function."""
        dmat_2 = np.array([[0, 1, 2],
                           [1, 0, 5],
                           [2, 5, 0]])
        dmat_bonds_1 = ts.get_bonds_from_dmat(dmat=dmat_2, elements=['C', 'C', 'H'], tolerance=1.5)
        dmat_bonds_2 = ts.get_bonds_from_dmat(dmat=dmat_2, elements=['C', 'C', 'H'], tolerance=1.5)
        change = ts.determine_changing_bond(bond=(0, 1), dmat_bonds_1=dmat_bonds_1, dmat_bonds_2=dmat_bonds_2)
        self.assertIsNone(change)
        dmat_1 = np.array([[0, 5, 2],
                           [5, 0, 5],
                           [2, 5, 0]])
        dmat_bonds_1 = ts.get_bonds_from_dmat(dmat=dmat_1, elements=['C', 'C', 'H'], tolerance=1.5)
        change = ts.determine_changing_bond(bond=(0, 1), dmat_bonds_1=dmat_bonds_1, dmat_bonds_2=dmat_bonds_2)
        self.assertEqual(change, 'forming')
        change = ts.determine_changing_bond(bond=(0, 1), dmat_bonds_1=dmat_bonds_2, dmat_bonds_2=dmat_bonds_1)
        self.assertEqual(change, 'breaking')

    def test_compute_rxn_e0(self):
        """Test the compute_rxn_e0() function."""
        for spc_label in self.rxn_8.reactants + self.rxn_8.products + [self.rxn_8.ts_label]:
            folder = 'rxns' if self.species_dict_8[spc_label].is_ts else 'Species'
            base_path = os.path.join(self.project_directory_8, 'output', folder, spc_label, 'geometry')
            os.makedirs(base_path, exist_ok=True)
            freq_path = os.path.join(self.project_directory_8, 'output', folder, spc_label, 'geometry', 'freq.out')
            shutil.copy(src=self.output_dict_8[spc_label]['paths']['freq'], dst=freq_path)

        self.assertIsNone(self.rxn_8.r_species[0].e0)
        self.assertIsNone(self.rxn_8.p_species[0].e0)
        self.assertIsNone(self.rxn_8.ts_species.e0)

        rxn_copy = ts.compute_rxn_e0(reaction=self.rxn_8,
                                     species_dict=self.species_dict_8,
                                     project_directory=self.project_directory_8,
                                     kinetics_adapter='arkane',
                                     output=self.output_dict_8,
                                     sp_level=Level(repr='cbs-qb3'),
                                     freq_scale_factor=1.0,
                                     )
        self.assertAlmostEqual(rxn_copy.r_species[0].e0, 3523.18, places=1)
        self.assertAlmostEqual(rxn_copy.p_species[0].e0, 3514.12, places=1)
        self.assertAlmostEqual(rxn_copy.ts_species.e0, 3760.7, places=1)

    def test_check_rxn_e0(self):
        """Test the check_rxn_e0() function."""
        for spc_label in self.rxn_8.reactants + self.rxn_8.products + [self.rxn_8.ts_label]:
            folder = 'rxns' if self.species_dict_8[spc_label].is_ts else 'Species'
            base_path = os.path.join(self.project_directory_8, 'output', folder, spc_label, 'geometry')
            os.makedirs(base_path, exist_ok=True)
            freq_path = os.path.join(self.project_directory_8, 'output', folder, spc_label, 'geometry', 'freq.out')
            shutil.copy(src=self.output_dict_8[spc_label]['paths']['freq'], dst=freq_path)
        rxn_copy = ts.compute_rxn_e0(reaction=self.rxn_8,
                                     species_dict=self.species_dict_8,
                                     project_directory=self.project_directory_8,
                                     kinetics_adapter='arkane',
                                     output=self.output_dict_8,
                                     sp_level=Level(repr='CBS-QB3'),
                                     freq_scale_factor=1.0,
                                     )
        self.assertIsNone(rxn_copy.ts_species.ts_checks['E0'])
        ts.check_rxn_e0(reaction=rxn_copy, verbose=True)
        self.assertTrue(rxn_copy.ts_species.ts_checks['E0'])

    def _make_project_with_freq_files(self, labels, species_dict, output_dict, copy_files=True):
        """Create a temporary project directory that holds a real freq.out for each of ``labels``."""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        if copy_files:
            for label in labels:
                folder = 'rxns' if species_dict[label].is_ts else 'Species'
                base_path = os.path.join(project_directory, 'output', folder, label, 'geometry')
                os.makedirs(base_path)
                shutil.copy(src=next(iter(output_dict.values()))['paths']['freq'],
                            dst=os.path.join(base_path, 'freq.out'))
        return project_directory

    def _fake_statmech_factory(self, e0_by_label, calls):
        """Return a ``statmech_factory`` replacement whose ``compute_thermo()`` sets E0 values by species label."""
        def factory(**kwargs):
            calls.append(kwargs)
            adapter = Mock()
            def compute_thermo(e0_only=False, skip_rotors=False):
                for spc in kwargs['species']:
                    if spc.label in e0_by_label:
                        spc.e0 = e0_by_label[spc.label]
            adapter.compute_thermo.side_effect = compute_thermo
            return adapter
        return factory

    def _rxn_8_with_preset_e0(self, well_e0=500.0, ts_e0=None):
        """Return a copy of rxn_8 whose wells (and optionally TS) carry preset E0 values."""
        rxn = self.rxn_8.copy()
        rxn.ts_species.populate_ts_checks()
        for spc in rxn.r_species + rxn.p_species:
            spc.e0 = well_e0
        rxn.ts_species.e0 = ts_e0
        return rxn

    def _compute_rxn_8_e0(self, rxn, e0_by_label, calls, project_directory):
        with patch.object(ts, 'statmech_factory', side_effect=self._fake_statmech_factory(e0_by_label, calls)):
            return ts.compute_rxn_e0(reaction=rxn,
                                     species_dict=self.species_dict_8,
                                     project_directory=project_directory,
                                     kinetics_adapter='arkane',
                                     output=self.output_dict_8,
                                     sp_level=Level(repr='cbs-qb3'),
                                     freq_scale_factor=1.0,
                                     )

    def test_compute_rxn_e0_ignores_preset_e0_values(self):
        """Test that compute_rxn_e0() computes E0 for all participants and leaves the given reaction untouched."""
        rxn = self._rxn_8_with_preset_e0()
        project_directory = self._make_project_with_freq_files(['nC3H7', 'iC3H7', 'TS8'],
                                                               self.species_dict_8, self.output_dict_8)
        calls = list()
        rxn_copy = self._compute_rxn_8_e0(rxn, {'nC3H7': 100.0, 'iC3H7': 90.0, 'TS8': 200.0}, calls,
                                          project_directory)
        self.assertEqual(len(calls), 1)
        self.assertEqual(sorted(spc.label for spc in calls[0]['species']), ['TS8', 'iC3H7', 'nC3H7'])
        self.assertIsNone(calls[0]['bac_type'])
        self.assertAlmostEqual(rxn_copy.r_species[0].e0, 100.0)
        self.assertAlmostEqual(rxn_copy.p_species[0].e0, 90.0)
        self.assertAlmostEqual(rxn_copy.ts_species.e0, 200.0)
        self.assertAlmostEqual(rxn.r_species[0].e0, 500.0)
        self.assertAlmostEqual(rxn.p_species[0].e0, 500.0)
        self.assertIsNone(rxn.ts_species.e0)

    def test_compute_rxn_e0_does_not_keep_a_preset_e0_the_statmech_run_did_not_produce(self):
        """Test that a preset well E0 is dropped, not kept, when the statmech run yields no E0 for that well."""
        rxn = self._rxn_8_with_preset_e0()
        project_directory = self._make_project_with_freq_files(['nC3H7', 'iC3H7', 'TS8'],
                                                               self.species_dict_8, self.output_dict_8)
        rxn_copy = self._compute_rxn_8_e0(rxn, {'iC3H7': 90.0, 'TS8': 200.0}, list(), project_directory)
        self.assertIsNone(rxn_copy.r_species[0].e0)
        self.assertAlmostEqual(rxn_copy.p_species[0].e0, 90.0)
        self.assertAlmostEqual(rxn.r_species[0].e0, 500.0)

    def test_compute_rxn_e0_passes_each_label_once(self):
        """Test that compute_rxn_e0() gives the statmech run one object per label for an identity reaction."""
        ch3, ch4, ts_spc = (ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='CH4', smiles='C'),
                            ARCSpecies(label='TS_id', is_ts=True))
        rxn = ARCReaction(r_species=[ch3, ch4],
                          p_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='CH3', smiles='[CH3]')])
        rxn.ts_species = ts_spc
        rxn.ts_label = 'TS_id'
        species_dict = {'CH3': ch3, 'CH4': ch4, 'TS_id': ts_spc}
        output_dict = {label: {'paths': {'freq': self.output_dict_8['nC3H7']['paths']['freq']}}
                       for label in species_dict}
        project_directory = self._make_project_with_freq_files(list(species_dict), species_dict, output_dict)
        calls = list()
        with patch.object(ts, 'statmech_factory',
                          side_effect=self._fake_statmech_factory({'CH3': 10.0, 'CH4': 20.0, 'TS_id': 30.0}, calls)):
            rxn_copy = ts.compute_rxn_e0(reaction=rxn, species_dict=species_dict,
                                         project_directory=project_directory, kinetics_adapter='arkane',
                                         output=output_dict, sp_level=Level(repr='cbs-qb3'), freq_scale_factor=1.0)
        self.assertEqual(sorted(spc.label for spc in calls[0]['species']), ['CH3', 'CH4', 'TS_id'])
        self.assertEqual([spc.e0 for spc in rxn_copy.r_species + rxn_copy.p_species], [10.0, 20.0, 20.0, 10.0])

    def test_check_ts_energy_compares_e0_values_computed_with_the_same_settings(self):
        """Test that the E0 check ignores well and TS E0 values that came from a run with different corrections."""
        rxn = self._rxn_8_with_preset_e0(ts_e0=999.0)
        project_directory = self._make_project_with_freq_files(['nC3H7', 'iC3H7', 'TS8'],
                                                               self.species_dict_8, self.output_dict_8)
        with patch.object(ts, 'statmech_factory',
                          side_effect=self._fake_statmech_factory({'nC3H7': 100.0, 'iC3H7': 90.0, 'TS8': 200.0},
                                                                  list())):
            ts.check_ts(reaction=rxn,
                        checks=['energy'],
                        species_dict=self.species_dict_8,
                        project_directory=project_directory,
                        kinetics_adapter='arkane',
                        output=self.output_dict_8,
                        sp_level=Level(repr='cbs-qb3'),
                        freq_scale_factor=1.0,
                        verbose=False,
                        )
        self.assertIs(rxn.ts_species.ts_checks['E0'], True)
        self.assertAlmostEqual(rxn.r_species[0].e0, 100.0)
        self.assertAlmostEqual(rxn.p_species[0].e0, 90.0)
        self.assertAlmostEqual(rxn.ts_species.e0, 200.0)

    def test_check_ts_energy_replaces_the_e0_of_wells_restored_by_a_restart(self):
        """Wells restored with the E0 of an earlier session take, as the TS does, the E0 of the one new run."""
        rxn = self._rxn_8_with_preset_e0(well_e0=500.0)
        rxn.r_species = [ARCSpecies(species_dict=spc.as_dict()) for spc in rxn.r_species]
        rxn.p_species = [ARCSpecies(species_dict=spc.as_dict()) for spc in rxn.p_species]
        records = rxn.r_species + rxn.p_species + [rxn.ts_species]
        self.assertEqual([spc.e0 for spc in records], [500.0, 500.0, None])
        project_directory = self._make_project_with_freq_files(['nC3H7', 'iC3H7', 'TS8'],
                                                               self.species_dict_8, self.output_dict_8)
        factory = self._fake_statmech_factory({'nC3H7': 100.0, 'iC3H7': 90.0, 'TS8': 200.0}, list())
        with patch.object(ts, 'statmech_factory', side_effect=factory):
            ts.check_ts(reaction=rxn, checks=['energy'], species_dict={spc.label: spc for spc in records},
                        project_directory=project_directory, kinetics_adapter='arkane', output=self.output_dict_8,
                        sp_level=Level(repr='cbs-qb3'), freq_scale_factor=1.0, verbose=False)
        self.assertEqual([spc.e0 for spc in records], [100.0, 90.0, 200.0])
        self.assertIs(rxn.ts_species.ts_checks['E0'], True)

    def test_copy_e0_values_replaces_the_older_values(self):
        """An E0 of the other reaction replaces the older one, also an E0 of 0.0 and one that is missing."""
        rxn, other_rxn = self._rxn_8_with_preset_e0(ts_e0=999.0), self._rxn_8_with_preset_e0(ts_e0=200.0)
        other_rxn.r_species[0].e0, other_rxn.p_species[0].e0 = 0.0, None
        rxn.copy_e0_values(other_rxn)
        self.assertEqual([spc.e0 for spc in rxn.r_species + rxn.p_species + [rxn.ts_species]], [0.0, None, 200.0])

    def test_check_ts_energy_does_not_compare_preset_e0_values_when_they_cannot_be_recomputed(self):
        """Test that preset E0 values are never compared if the consistent E0 values cannot be computed."""
        rxn = self._rxn_8_with_preset_e0(ts_e0=200.0)
        project_directory = self._make_project_with_freq_files(['nC3H7', 'iC3H7', 'TS8'],
                                                               self.species_dict_8, self.output_dict_8,
                                                               copy_files=False)
        with patch.object(ts, 'statmech_factory') as factory, patch.object(ts.logger, 'warning') as warning:
            ts.check_ts(reaction=rxn,
                        checks=['energy'],
                        species_dict=self.species_dict_8,
                        project_directory=project_directory,
                        kinetics_adapter='arkane',
                        output=self.output_dict_8,
                        sp_level=Level(repr='cbs-qb3'),
                        freq_scale_factor=1.0,
                        verbose=False,
                        )
        factory.assert_not_called()
        self.assertIsNone(rxn.ts_species.ts_checks['E0'])
        self.assertTrue(any('left undetermined' in str(call.args[0]) for call in warning.call_args_list))

    def _check_rxn_8_energy_with_arkane(self, rxn, outputs, output_dict):
        """Run the TS energy check of ``rxn`` with ARC's Arkane adapter, Arkane itself replaced by ``outputs``."""
        project_directory = self._make_project_with_freq_files(['nC3H7', 'iC3H7', 'TS8'],
                                                               self.species_dict_8, self.output_dict_8)
        species_dict = {spc.label: spc for spc in rxn.r_species + rxn.p_species + [rxn.ts_species]}
        fake = FakeArkaneRun(outputs, stderr=ARKANE_FAILURE_STDERR)
        with patch('arc.statmech.arkane.execute_command', side_effect=fake):
            ts.check_ts(reaction=rxn, checks=['energy'], species_dict=species_dict,
                        project_directory=project_directory, kinetics_adapter='arkane', output=output_dict,
                        sp_level=Level(repr='cbs-qb3'), freq_scale_factor=1.0, verbose=False)
        self.assertEqual(len(fake.arkane_dirs), 1)
        return project_directory

    def test_check_ts_energy_clears_older_e0_values_when_the_e0_run_fails(self):
        """A failed E0-only run of the TS check leaves no older E0 on the real records, and marks them."""
        rxn = self._rxn_8_with_preset_e0(well_e0=500.0, ts_e0=999.0)
        output_dict = copy.deepcopy(self.output_dict_8)
        self._check_rxn_8_energy_with_arkane(rxn, outputs=[''], output_dict=output_dict)
        self.assertIsNone(rxn.r_species[0].e0)
        self.assertIsNone(rxn.p_species[0].e0)
        self.assertIsNone(rxn.ts_species.e0)
        self.assertIsNone(rxn.ts_species.ts_checks['E0'])
        for label in ['nC3H7', 'iC3H7', 'TS8']:
            self.assertEqual(output_dict[label][STATMECH_FAILURE_KEY]['step'], 'e0')

    def test_a_ts_check_mark_survives_restart_yml(self):
        """
        The TS check runs during the Scheduler run, so its mark is in the output dictionary the Scheduler saves to
        restart.yml: a restarted session with no step for these records still publishes the mark and no E0.
        """
        rxn = self._rxn_8_with_preset_e0(well_e0=500.0, ts_e0=999.0)
        output_dict = copy.deepcopy(self.output_dict_8)
        project_directory = self._check_rxn_8_energy_with_arkane(rxn, outputs=[''], output_dict=output_dict)
        records = rxn.r_species + rxn.p_species + [rxn.ts_species]
        restart_path = os.path.join(project_directory, 'restart.yml')
        save_yaml_file(path=restart_path, content={'output': output_dict,
                                                   'species': [spc.as_dict() for spc in records]})
        restart = read_yaml_file(restart_path)
        restored = {spc_dict['label']: ARCSpecies(species_dict=spc_dict) for spc_dict in restart['species']}
        with patch('arc.output._compute_point_groups', return_value={}), \
                patch('arc.output._get_arkane_provenance', return_value=(None, None)), \
                patch('arc.output.get_git_commit', return_value=('', '')):
            write_output_yml(project='restart', project_directory=project_directory, species_dict=restored,
                             reactions=[], output_dict=restart['output'], sp_level=Level(repr='cbs-qb3'),
                             freq_scale_factor=1.0, bac_type=None, compute_thermo=False, irc_requested=False)
        doc = read_yaml_file(os.path.join(project_directory, 'output', 'output.yml'))
        entries = {entry['label']: entry for entry in doc['species'] + doc['transition_states']}
        self.assertEqual(sorted(entries), ['TS8', 'iC3H7', 'nC3H7'])
        for label, entry in entries.items():
            self.assertEqual(entry['statmech_failure']['step'], 'e0', label)
            self.assertIsNone(entry['statmech']['e0_kj_mol'], label)

    def test_ts_check_e0_then_a_failed_thermo_step_leaves_no_e0(self):
        """In one session: the TS check sets the wells' E0, then a failed thermo step for the wells clears it."""
        rxn = self._rxn_8_with_preset_e0(well_e0=None, ts_e0=None)
        output_dict = copy.deepcopy(self.output_dict_8)
        e0_output = ''.join(arkane_conformer_block(label, e0)
                            for label, e0 in [('nC3H7', 100.0), ('iC3H7', 90.0), ('TS8', 200.0)])
        project_directory = self._check_rxn_8_energy_with_arkane(rxn, outputs=[e0_output], output_dict=output_dict)
        self.assertAlmostEqual(rxn.r_species[0].e0, 100.0)
        self.assertAlmostEqual(rxn.p_species[0].e0, 90.0)
        self.assertIs(rxn.ts_species.ts_checks['E0'], True)
        wells = rxn.r_species + rxn.p_species
        adapter = ArkaneAdapter(output_directory=os.path.join(project_directory, 'output'),
                                calcs_directory=os.path.join(project_directory, 'calcs'),
                                output_dict=output_dict, bac_type=None, species=wells,
                                sp_level=Level(repr='cbs-qb3'), freq_scale_factor=1.0)
        with patch('arc.statmech.arkane.execute_command',
                   side_effect=FakeArkaneRun([''], stderr=ARKANE_FAILURE_STDERR)):
            adapter.compute_thermo()
        for well in wells:
            self.assertIsNone(well.e0)
            self.assertEqual(output_dict[well.label][STATMECH_FAILURE_KEY]['step'], 'thermo')

    def test_check_ts_energy_does_not_compare_preset_e0_values_when_statmech_yields_nothing(self):
        """Test that an empty statmech result leaves the E0 check undetermined instead of failing it."""
        rxn = self._rxn_8_with_preset_e0(ts_e0=200.0)
        project_directory = self._make_project_with_freq_files(['nC3H7', 'iC3H7', 'TS8'],
                                                               self.species_dict_8, self.output_dict_8)
        with patch.object(ts, 'statmech_factory', side_effect=self._fake_statmech_factory(dict(), list())):
            ts.check_ts(reaction=rxn,
                        checks=['energy'],
                        species_dict=self.species_dict_8,
                        project_directory=project_directory,
                        kinetics_adapter='arkane',
                        output=self.output_dict_8,
                        sp_level=Level(repr='cbs-qb3'),
                        freq_scale_factor=1.0,
                        verbose=False,
                        )
        self.assertIsNone(rxn.ts_species.ts_checks['E0'])

    def test_check_ts_energy_names_the_species_whose_e0_is_missing(self):
        """Test that an E0 check left undetermined by a partial statmech result names the species lacking an E0."""
        rxn = self._rxn_8_with_preset_e0(ts_e0=200.0)
        rxn_copy = rxn.copy()
        rxn_copy.r_species[0].e0 = None
        rxn_copy.p_species[0].e0 = 90.0
        rxn_copy.ts_species.e0 = 200.0
        with patch.object(ts, 'compute_rxn_e0', return_value=rxn_copy), \
                self.assertLogs(ts.logger, level='WARNING') as logs:
            ts.check_ts(reaction=rxn, checks=['energy'], verbose=False)
        self.assertIsNone(rxn.ts_species.ts_checks['E0'])
        undetermined = [line for line in logs.output if 'E0 check of TS TS8 is left undetermined' in line]
        self.assertEqual(len(undetermined), 1)
        self.assertIn('E0 is missing for: nC3H7.', undetermined[0])

    def test_check_normal_mode_displacement(self):
        """Test the check_normal_mode_displacement() function."""
        self.rxn_2a.ts_species.populate_ts_checks()
        self.assertFalse(self.rxn_2a.ts_species.ts_checks['NMD'])
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'TS_intra_H_migration_CBS-QB3.out')
        self.rxn_2a.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        ts.check_normal_mode_displacement(reaction=self.rxn_2a, job=self.job1)
        self.assertTrue(self.rxn_2a.ts_species.ts_checks['NMD'])
        self.rxn_2a.ts_species.populate_ts_checks()

        # like rxn_2a, shuffled reactant atom order, expect this to return False for the same TS as in self.job1
        self.rxn_2b.ts_species.populate_ts_checks()
        self.assertFalse(self.rxn_2b.ts_species.ts_checks['NMD'])
        ts.check_normal_mode_displacement(reaction=self.rxn_2b, job=self.job1)
        self.assertFalse(self.rxn_2b.ts_species.ts_checks['NMD'])

        # Wrong TS for intra H migration [CH2]CC <=> C[CH]C
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'TS1.log')  # A wrong TS.
        self.rxn_2a.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.rxn_2a.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=self.rxn_2a, job=self.job1)
        self.assertFalse(self.rxn_2a.ts_species.ts_checks['NMD'])

        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'TS2.log')  # A wrong TS.
        self.rxn_2a.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.rxn_2a.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=self.rxn_2a, job=self.job1)
        self.assertFalse(self.rxn_2a.ts_species.ts_checks['NMD'])

        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'TS3.log')  # ** The correct TS. **
        self.rxn_2a.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.rxn_2a.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=self.rxn_2a, job=self.job1)
        self.assertTrue(self.rxn_2a.ts_species.ts_checks['NMD'])

        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'TS4.log')  # A wrong TS.
        self.rxn_2a.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.rxn_2a.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=self.rxn_2a, job=self.job1)
        self.assertFalse(self.rxn_2a.ts_species.ts_checks['NMD'])

        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'TS5.log')  # A wrong TS.
        self.rxn_2a.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.rxn_2a.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=self.rxn_2a, job=self.job1)
        self.assertFalse(self.rxn_2a.ts_species.ts_checks['NMD'])

        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'TS6.log')  # A wrong TS.
        self.rxn_2a.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.rxn_2a.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=self.rxn_2a, job=self.job1)
        self.assertFalse(self.rxn_2a.ts_species.ts_checks['NMD'])

        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'TS7.log')  # A wrong TS.
        self.rxn_2a.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.rxn_2a.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=self.rxn_2a, job=self.job1)
        self.assertFalse(self.rxn_2a.ts_species.ts_checks['NMD'])

        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C3_intraH_8.out')  # Correct TS (freq run, not composite).
        self.rxn_2a.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.rxn_2a.ts_species.populate_ts_checks()
        self.assertFalse(self.rxn_2a.ts_species.ts_checks['NMD'])
        ts.check_normal_mode_displacement(reaction=self.rxn_2a, job=self.job1)
        self.assertTrue(self.rxn_2a.ts_species.ts_checks['NMD'])

        # CCO[O] + CC <=> CCOO + [CH2]C, incorrect TS:
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'TS0_composite_2043.out')
        self.rxn_4.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.rxn_4.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=self.rxn_4, job=self.job1)
        self.assertFalse(self.rxn_4.ts_species.ts_checks['NMD'])

        # CCO[O] + CC <=> CCOO + [CH2]C, correct TS:
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'TS0_composite_2102.out')
        self.rxn_4.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.rxn_4.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=self.rxn_4, job=self.job1)
        self.assertTrue(self.rxn_4.ts_species.ts_checks['NMD'])

        # NCC + H <=> CH3CHNH2 + H2, correct TS:
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'TS0_composite_2044.out')
        self.rxn_5.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.rxn_5.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=self.rxn_5, job=self.job1)
        self.assertTrue(self.rxn_5.ts_species.ts_checks['NMD'])

        # NH2 + N2H3 <=> NH + N2H4:
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH2+N2H3.out')
        rxn_6 = ARCReaction(r_species=[ARCSpecies(label='NH2', xyz="""N       0.00000000   -0.00000000    0.14115400
                                                                      H      -0.80516800    0.00000000   -0.49355600
                                                                      H       0.80516800   -0.00000000   -0.49355600"""),
                                       ARCSpecies(label='N2H3', xyz="""N       0.59115400    0.02582600   -0.07080800
                                                                       H       1.01637000    0.90287000    0.19448100
                                                                       H       1.13108000   -0.79351700    0.15181600
                                                                       N      -0.73445800   -0.15245400    0.02565700
                                                                       H      -1.14969800    0.77790100   -0.02540800""")],
                            p_species=[ARCSpecies(label='NH', xyz="""N       0.00000000    0.00000000    0.13025700
                                                                     H       0.00000000    0.00000000   -0.90825700"""),
                                       ARCSpecies(label='N2H4', xyz="""N       0.70348300    0.09755100   -0.07212500
                                                                       N      -0.70348300   -0.09755100   -0.07212500
                                                                       H       1.05603900    0.38865300    0.83168200
                                                                       H      -1.05603900   -0.38865300    0.83168200
                                                                       H       1.14245100   -0.77661300   -0.32127200
                                                                       H      -1.14245100    0.77661300   -0.32127200""")])
        rxn_6.ts_species = ARCSpecies(label='TS6', is_ts=True, xyz="""N      -0.44734500    0.68033000   -0.09191900
                                                                      H      -0.45257300    1.14463200    0.81251500
                                                                      H       0.67532500    0.38185200   -0.23044400
                                                                      N      -1.22777700   -0.47121500   -0.00284000
                                                                      H      -1.81516400   -0.50310400    0.81640600
                                                                      H      -1.78119500   -0.57249600   -0.84071000
                                                                      N       1.91083300   -0.14543600   -0.06636000
                                                                      H       1.73701100   -0.85419700    0.66460600""")
        rxn_6.ts_species.mol_from_xyz()
        rxn_6.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=rxn_6, job=self.job1)
        self.assertTrue(rxn_6.ts_species.ts_checks['NMD'])

        # [CH2]CC=C <=> CCC=[CH] butylene intra H migration:
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'TS_butylene_intra_H_migration.out')
        rxn_7 = ARCReaction(r_species=[
            ARCSpecies(label='butylene',
                       xyz={'symbols': ('C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                            'isotopes': (12, 12, 12, 12, 1, 1, 1, 1, 1, 1, 1),
                            'coords': ((-1.5025309111564664, -0.534274223668814, -0.8036222996901808),
                                       (-0.7174177387201146, -0.023936112728414158, 0.35370258735369786),
                                       (-1.5230462996626752, -0.05695435961481443, 1.6163349692848272),
                                       (-1.8634470313869078, 1.0277715224421244, 2.324841919574016),
                                       (-0.984024423978003, -0.9539130636653048, -1.6577859414775906),
                                       (-2.550807526086091, -0.2789561000296545, -0.9131030981780086),
                                       (-0.3724512697624012, 0.9914237465990766, 0.12894489304781925),
                                       (0.1738420368001901, -0.6466414881716757, 0.48830614688365104),
                                       (-1.8352343593831375, -1.0368501719961523, 1.9724902744574715),
                                       (-1.57401834878684, 2.026695960278519, 2.0137658090390858),
                                       (-2.446426657980167, 0.9347672870076474, 3.235948559430434))})],
                            p_species=[ARCSpecies(label='CCC=[CH]', smiles='CCC=[CH]')])
        rxn_7.ts_species = ARCSpecies(label='TS7', is_ts=True,
                                      xyz="""C                 -1.21222600   -0.64083500    0.00000300
                                             C                 -0.63380200    0.77863500   -0.00000300
                                             C                  0.87097000    0.58302100    0.00000400
                                             C                  1.24629100   -0.68545200   -0.00000300
                                             H                 -1.72740700   -0.95796100    0.90446200
                                             H                 -1.72743700   -0.95796100   -0.90443900
                                             H                 -0.95478600    1.35296500    0.87649200
                                             H                 -0.95477600    1.35295100   -0.87651200
                                             H                  1.55506600    1.42902600    0.00001400
                                             H                  2.20977700   -1.17852900   -0.00000300
                                             H                 -0.02783300   -1.25271100   -0.00001000""")
        rxn_7.ts_species.mol_from_xyz()
        rxn_7.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=rxn_7, job=self.job1)
        self.assertTrue(rxn_7.ts_species.ts_checks['NMD'])

        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH3+H=NH2+H2.out')  # NH3 + H <=> NH2 + H2
        self.rxn_3.ts_species.populate_ts_checks()
        self.rxn_3.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.assertFalse(self.rxn_3.ts_species.ts_checks['NMD'])
        ts.check_normal_mode_displacement(reaction=self.rxn_3, job=self.job1)
        self.assertTrue(self.rxn_3.ts_species.ts_checks['NMD'])

    def make_c3h7_intra_h_rxn(self):
        """A helper for building the C[CH]C <=> [CH2]CC reaction with a fresh TS species."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='C[CH]C', smiles='C[CH]C', xyz=self.r_xyz_2a)],
                          p_species=[ARCSpecies(label='[CH2]CC', smiles='[CH2]CC', xyz=self.p_xyz_2)])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=self.ts_xyz_2)
        rxn.ts_species.mol_from_xyz()
        return rxn

    def test_check_normal_mode_displacement_only_defaults_a_none_amplitude(self):
        """Test that only ``None`` selects the default amplitude, while other values reach the analysis as given."""
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite',
                                                           'TS_intra_H_migration_CBS-QB3.out')
        requested_amplitudes = [None, 0, 0.0, [], [0.25, 0.5]]
        forwarded = list()

        def record_amplitude(reaction, job, amplitude):
            forwarded.append(amplitude)
            return None, None

        with patch('arc.checks.ts.evaluate_ts_normal_mode_displacement', side_effect=record_amplitude):
            for requested in requested_amplitudes:
                rxn = self.make_c3h7_intra_h_rxn()
                rxn.ts_species.populate_ts_checks()
                ts.check_normal_mode_displacement(reaction=rxn, job=self.job1, amplitude=requested)
        self.assertEqual(forwarded, [ts.DEFAULT_AMPLITUDE, 0, 0.0, [], [0.25, 0.5]])

    def test_check_normal_mode_displacement_with_an_amplitude_that_probes_nothing(self):
        """Test that an amplitude leaving no displacement to probe does not fall through to the default."""
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite',
                                                           'TS_intra_H_migration_CBS-QB3.out')
        rxn = self.make_c3h7_intra_h_rxn()
        rxn.ts_species.final_xyz = parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        rxn.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=rxn, job=self.job1)
        self.assertIs(rxn.ts_species.ts_checks['NMD'], True)
        for amplitude in [0, []]:
            rxn.ts_species.populate_ts_checks()
            ts.check_normal_mode_displacement(reaction=rxn, job=self.job1, amplitude=amplitude)
            self.assertIs(rxn.ts_species.ts_checks['NMD'], False, msg=f'amplitude {amplitude}')

    def test_check_ts_does_not_promote_an_unknown_nmd_verdict_when_skipping(self):
        """Test that skip_nmd promotes a failed NMD check and leaves an unperformed one unknown."""
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out')
        rxn = self.make_c3h7_intra_h_rxn()
        rxn.ts_species.populate_ts_checks()
        ts.check_ts(reaction=rxn, job=self.job1, checks=['NMD'], skip_nmd=True)
        self.assertIsNone(rxn.ts_species.ts_checks['NMD'])

        def fail_the_check(reaction, job, amplitude):
            return False, None

        rxn = self.make_c3h7_intra_h_rxn()
        rxn.ts_species.populate_ts_checks()
        with patch('arc.checks.ts.evaluate_ts_normal_mode_displacement', side_effect=fail_the_check):
            ts.check_ts(reaction=rxn, job=self.job1, checks=['NMD'], skip_nmd=True)
        self.assertIs(rxn.ts_species.ts_checks['NMD'], True)

    def test_check_ts_reaches_the_rotor_block_for_an_ess_reporting_no_normal_modes(self):
        """Test that a TS whose ESS reports no normal mode displacements does not end the run."""
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out')
        for skip_nmd in [True, False]:
            rxn = self.make_c3h7_intra_h_rxn()
            rxn.ts_species.populate_ts_checks()
            for check in ['E0', 'e_elect', 'freq']:
                rxn.ts_species.ts_checks[check] = True
            ts.check_ts(reaction=rxn, job=self.job1, checks=['NMD'], skip_nmd=skip_nmd)
            self.assertIsNone(rxn.ts_species.ts_checks['NMD'], msg=f'skip_nmd={skip_nmd}')
            self.assertTrue(ts.ts_passed_checks(species=rxn.ts_species, exemptions=['E0', 'warnings']))

    def test_get_rxn_zone_atom_indices_for_an_ess_reporting_no_normal_modes(self):
        """Test that a log file yielding no normal mode displacements yields an empty reaction zone."""
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out')
        rxn = self.make_c3h7_intra_h_rxn()
        with patch.object(ts.parser, 'get_normal_mode_displacement', return_value=None):
            self.assertEqual(ts.get_rxn_zone_atom_indices(reaction=rxn, job=self.job1), list())
            ts.invalidate_rotors_with_both_pivots_in_a_reactive_zone(rxn, self.job1)
        self.assertEqual([key for key, rotor in rxn.ts_species.rotors_dict.items()
                          if 'pivTS' in rotor['invalidation_reason']], list())

    def test_check_normal_mode_displacement_stores_a_near_miss_record_beside_a_false_verdict(self):
        """Test that a near-miss NMD failure keeps NMD False and stores the record, and that a re-check clears it."""
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq',
                                                           'TS_C2H5Cl_guess7_near_miss.log')
        rxn = make_c2h5cl_rxn()
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=self.job1.local_path_to_output_file)
        rxn.ts_species.populate_ts_checks()
        ts.check_normal_mode_displacement(reaction=rxn, job=self.job1)
        self.assertIs(rxn.ts_species.ts_checks['NMD'], False)
        record = rxn.ts_species.ts_checks[NMD_NEAR_MISS_KEY]
        self.assertEqual([bond['symbols'] for bond in record['sub_gate_bonds']], ['C-Cl'])

        with patch('arc.checks.ts.evaluate_ts_normal_mode_displacement', return_value=(False, None)):
            ts.check_normal_mode_displacement(reaction=rxn, job=self.job1)
        self.assertIs(rxn.ts_species.ts_checks['NMD'], False)
        self.assertNotIn(NMD_NEAR_MISS_KEY, rxn.ts_species.ts_checks)

    def test_check_normal_mode_displacement_drops_a_previous_irc_acceptance_warning(self):
        """Test that re-evaluating NMD drops the IRC acceptance warning of the previous evaluation and keeps the
        other warnings, whatever the new verdict."""
        rxn = make_c2h5cl_rxn()
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=os.path.join(ARC_TESTING_PATH, 'freq',
                                                                             'TS_C2H5Cl_four_centre_near_miss.log'))
        record = {'amplitude': 0.9, 'sub_gate_bonds': [{'atoms': [1, 2], 'symbols': 'C-Cl', 'percent': 4.55}]}
        for result in [(True, None), (False, None), (False, record)]:
            rxn.ts_species.populate_ts_checks()
            rxn.ts_species.ts_checks['warnings'] = f'Other; {NMD_ACCEPTED_ON_IRC_WARNING}C-Cl (1, 2) 4.55%; '
            with patch('arc.checks.ts.evaluate_ts_normal_mode_displacement', return_value=result):
                ts.check_normal_mode_displacement(reaction=rxn, job=self.job1)
            self.assertEqual(rxn.ts_species.ts_checks['warnings'], 'Other; ', msg=f'{result}')

    def test_ts_passed_checks_ignores_the_near_miss_record(self):
        """Test that the near-miss record is not treated as a TS check by ts_passed_checks()."""
        spc = ARCSpecies(label='TS', is_ts=True)
        spc.populate_ts_checks()
        for key in ['E0', 'e_elect', 'IRC', 'freq', 'NMD']:
            spc.ts_checks[key] = True
        for record in [None, {}, {'sub_gate_bonds': []}]:
            spc.ts_checks[NMD_NEAR_MISS_KEY] = record
            self.assertTrue(ts.ts_passed_checks(spc, exemptions=['warnings']), msg=f'record {record}')

    def test_ts_passed_checks_nmd(self):
        """Test that ts_passed_checks() treats the three-valued NMD check correctly."""
        spc = ARCSpecies(label='TS', is_ts=True)
        spc.populate_ts_checks()
        for key in ['E0', 'e_elect', 'IRC', 'freq']:
            spc.ts_checks[key] = True

        spc.ts_checks['NMD'] = True
        self.assertTrue(ts.ts_passed_checks(spc, exemptions=['warnings']))

        spc.ts_checks['NMD'] = None
        self.assertTrue(ts.ts_passed_checks(spc, exemptions=['warnings']))

        spc.ts_checks['NMD'] = False
        self.assertFalse(ts.ts_passed_checks(spc, exemptions=['warnings']))

    def test_invalidate_rotors_with_both_pivots_in_a_reactive_zone(self):
        """
        Test the invalidate_rotors_with_both_pivots_in_a_reactive_zone() function. In the 1,2 H-shift TS the
        migrating H bridges the pivots of rotor [2, 3], so it lies in the reactive ring.
        """
        ts_spc_1 = ARCSpecies(label='TS', is_ts=True, xyz=self.ts_xyz_1, multiplicity=2)
        ts_spc_1.mol_from_xyz()
        ts_spc_1.determine_rotors()
        # Manually add the rotor that breaks the TS, it is not identified automatically:
        ts_spc_1.rotors_dict[1] = {'pivots': [2, 3],
                                   'top': [4, 8],
                                   'scan': [1, 2, 3, 4],
                                   'torsion': [0, 1, 2, 3],
                                   'success': None,
                                   'invalidation_reason': '',
                                   'dimensions': 1}
        rxn = ARCReaction(r_species=[ARCSpecies(label='N#[CH]', smiles='N#C'), ARCSpecies(label='[CH2][OH]', smiles='[CH2]O')],
                          p_species=[ARCSpecies(label='N=CCO', smiles='[N]=CCO')])
        rxn.ts_species = ts_spc_1
        rxn_zone_atom_indices = [1, 2]
        ts.invalidate_rotors_with_both_pivots_in_a_reactive_zone(reaction=rxn,
                                                                 job=self.job1,
                                                                 rxn_zone_atom_indices=rxn_zone_atom_indices)
        self.assertEqual(ts_spc_1.rotors_dict[0]['pivots'], [1, 2])
        self.assertEqual(ts_spc_1.rotors_dict[0]['invalidation_reason'], '')
        self.assertIsNone(ts_spc_1.rotors_dict[0]['success'])
        self.assertEqual(ts_spc_1.rotors_dict[1]['pivots'], [2, 3])
        self.assertEqual(ts_spc_1.rotors_dict[1]['scan'], [1, 2, 3, 4])
        self.assertEqual(ts_spc_1.rotors_dict[1]['invalidation_reason'],
                         'Pivots participate in the TS reaction zone (code: pivTS). ')
        self.assertEqual(ts_spc_1.rotors_dict[1]['success'], False)

        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'TS_intra_H_migration_CBS-QB3.out')
        self.rxn_2a.ts_species.populate_ts_checks()
        ts.invalidate_rotors_with_both_pivots_in_a_reactive_zone(reaction=self.rxn_2a,
                                                                 job=self.job1)
        self.assertEqual(self.rxn_2a.ts_species.rotors_dict[0]['pivots'], [1, 2])
        self.assertEqual(self.rxn_2a.ts_species.rotors_dict[0]['scan'], [5, 1, 2, 3])
        self.assertEqual(self.rxn_2a.ts_species.rotors_dict[0]['invalidation_reason'], '')
        self.assertIsNone(self.rxn_2a.ts_species.rotors_dict[0]['success'])
        self.assertEqual(self.rxn_2a.ts_species.rotors_dict[1]['pivots'], [2, 3])
        self.assertEqual(self.rxn_2a.ts_species.rotors_dict[1]['scan'], [1, 2, 3, 9])
        self.assertEqual(self.rxn_2a.ts_species.rotors_dict[1]['invalidation_reason'],
                         'Torsion lies in the TS reactive ring (code: reactive ring). '
                         'Pivots participate in the TS reaction zone (code: pivTS). ')
        self.assertEqual(self.rxn_2a.ts_species.rotors_dict[1]['success'], False)

    def test_get_rxn_zone_atom_indices(self):
        """Test the get_rxn_zone_atom_indices() function."""
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'TS0_composite_2102.out')
        rxn_zone_atom_indices = ts.get_rxn_zone_atom_indices(reaction=self.rxn_4, job=self.job1)
        self.assertEqual(rxn_zone_atom_indices, [14, 10, 3, 2, 16])

        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'TS0_composite_2044.out')
        rxn_zone_atom_indices = ts.get_rxn_zone_atom_indices(reaction=self.rxn_5, job=self.job1)
        self.assertEqual(rxn_zone_atom_indices, [5, 10, 1, 3, 0])

        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'TS1_composite_695.out')
        rxn_zone_atom_indices = ts.get_rxn_zone_atom_indices(reaction=self.rxn_6, job=self.job1)
        self.assertEqual(rxn_zone_atom_indices, [7, 2, 9, 8, 1])  # Atom 10, the abstractor, is not moving

    def test_get_rms_from_normal_modes_disp(self):
        """Test the get_rms_from_normal_modes_disp() function."""
        rms = ts.get_rms_from_normal_mode_disp(normal_mode_disp=self.normal_modes_disp_1,
                                               freqs=np.array([-1000.3, 320.5], np.float64))
        self.assertEqual(rms, [0.07874007874011811, 0.07280109889280519, 0.0, 0.9914635646356349, 0.03605551275463989,
                               0.034641016151377546, 0.0, 0.033166247903554, 0.01414213562373095, 0.0])

        freqs_2, normal_modes_disp_2 = parse_normal_mode_displacement(
            os.path.join(ARC_TESTING_PATH, 'composite', 'TS0_composite_2102.out'))
        rms = ts.get_rms_from_normal_mode_disp(normal_mode_disp=normal_modes_disp_2,
                                               freqs=freqs_2,
                                               reaction=ARCReaction(r_species=[ARCSpecies(label='CCOOj', xyz=self.ccooj_xyz),
                                                                               ARCSpecies(label='C2H6', xyz=self.c2h6_xyz)],
                                                                    p_species=[ARCSpecies(label='CCOOH', smiles='CCOO'),
                                                                               ARCSpecies(label='C2H5', smiles='C[CH2]')])
                                               )
        self.assertTrue(almost_equal_lists(rms, [0.0,                    # 0
                                                 0.039223801763523365,   # 1
                                                 0.15236541607924428,    # 2
                                                 0.20024738798047312,    # 3 * (the abstracting O)
                                                 0.0,                    # 4
                                                 0.0,                    # 5
                                                 0.010042962189013961,   # 6
                                                 0.0,                    # 7
                                                 0.010042962189013961,   # 8
                                                 0.039223801763523365,   # 9
                                                 0.33968808760216107,    # 10 * (the abstracting C)
                                                 0.010042962189013961,   # 11
                                                 0.0,                    # 12
                                                 0.010042962189013961,   # 13
                                                 0.9804112316882941,     # 14 * (the abstracted H)
                                                 0.12176444538905733,    # 15
                                                 0.12462988320468919]))  # 16

    def test_get_expected_num_atoms_with_largest_normal_mode_disp(self):
        """Test the get_expected_num_atoms_with_largest_normal_mode_disp() function"""
        normal_disp_mode_rms = [0.01414213562373095, 0.05, 0.04, 0.5632938842203065, 0.7993122043357026,
                                0.08944271909999159, 0.10677078252031312, 0.09000000000000001, 0.05, 0.09433981132056604]
        num_of_atoms = ts.get_expected_num_atoms_with_largest_normal_mode_disp(normal_mode_disp_rms=normal_disp_mode_rms,
                                                                               ts_guesses=self.ts_1.ts_guesses)
        self.assertEqual(num_of_atoms, 4)

    def test_get_rxn_normal_mode_disp_atom_number(self):
        """Test the get_rxn_normal_mode_disp_atom_number() function."""
        with self.assertRaises(TypeError):
            ts.get_rxn_normal_mode_disp_atom_number('family', rms_list='family')
        with self.assertRaises(TypeError):
            ts.get_rxn_normal_mode_disp_atom_number('family', rms_list=['family'])
        with self.assertRaises(TypeError):
            ts.get_rxn_normal_mode_disp_atom_number('family', rms_list=15.215)
        with self.assertRaises(ValueError):
            self.assertEqual(ts.get_rxn_normal_mode_disp_atom_number(), 3)
        self.assertEqual(ts.get_rxn_normal_mode_disp_atom_number('default'), 3)
        self.assertEqual(ts.get_rxn_normal_mode_disp_atom_number('intra_H_migration'), 3)
        self.assertEqual(ts.get_rxn_normal_mode_disp_atom_number('intra_H_migration', rms_list=self.rms_list_1), 4)

    def test_check_irc_species_and_rxn(self):
        """Test the check_irc_species_and_rxn() function."""
        xyz_1 = """ O                 -0.41278100    1.32451200    1.69341300
                    C                 -0.36012400    0.71815900    0.68711000
                    C                  0.07168300   -0.73373200    0.45498600
                    O                 -0.09882100   -1.07908500   -0.89888400
                    O                  0.69058000   -0.12998800   -1.65496000
                    H                  0.05586000    0.59945600   -1.74796200
                    H                  1.11467600   -0.83984800    0.77895200
                    H                 -0.57663000   -1.40626900    1.02593400"""
        xyz_2 = """ O                 -0.43783600    1.29437500    1.69860500
                    C                 -0.27875600    0.77603900    0.63081800
                    C                  0.05866100   -0.70395300    0.45930700
                    O                 -0.05939300   -1.06149500   -0.93456800
                    O                  0.65685500   -0.22958000   -1.67443200
                    H                 -0.35607400    1.32805100   -0.32564200
                    H                  1.08243900   -0.89713600    0.79060300
                    H                 -0.63911300   -1.34159000    1.00373600"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='O=[C]COO', xyz=xyz_1)],
                          p_species=[ARCSpecies(label='P', smiles='O=CCO[O]', xyz=xyz_2)])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True)
        self.assertIsNone(rxn.ts_species.ts_checks['IRC'])
        ts.check_irc_species_and_rxn(xyz_1=parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out')),
                                     xyz_2=parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_2.out')),
                                     rxn=rxn,
                                     )
        self.assertTrue(rxn.ts_species.ts_checks['IRC'])

    def test_check_equal_bonds_list(self):
        """Test the _check_equal_bonds_list() function."""
        bonds_1 = [(0, 1), (0, 2), (0, 3), (0, 4), (5, 6)]
        bonds_2 = [(0, 1), (0, 2), (0, 3), (4, 5), (4, 6)]
        self.assertTrue(ts._check_equal_bonds_list(bonds_1, bonds_1))
        self.assertTrue(ts._check_equal_bonds_list(bonds_2, bonds_2))
        self.assertFalse(ts._check_equal_bonds_list(bonds_1, bonds_2))
        self.assertFalse(ts._check_equal_bonds_list(bonds_2, bonds_1))

        dmat_bonds_1 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (2, 6), (2, 7)]
        dmat_bonds_2 = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (2, 6), (2, 7)]
        r_bonds = [(0, 1), (1, 2), (2, 3), (2, 6), (2, 7), (3, 4), (4, 5)]
        p_bonds = [(0, 1), (1, 2), (1, 5), (2, 3), (2, 6), (2, 7), (3, 4)]
        self.assertTrue(ts._check_equal_bonds_list(dmat_bonds_1, dmat_bonds_1))
        self.assertFalse(ts._check_equal_bonds_list(dmat_bonds_1, dmat_bonds_2))
        self.assertTrue(ts._check_equal_bonds_list(dmat_bonds_1, r_bonds))
        self.assertTrue(ts._check_equal_bonds_list(dmat_bonds_2, p_bonds))

    def test_check_imaginary_frequencies(self):
        """Test the check_imaginary_frequencies() function."""
        imaginary_freqs = None
        self.assertTrue(ts.check_imaginary_frequencies(imaginary_freqs))
        imaginary_freqs = list()
        self.assertFalse(ts.check_imaginary_frequencies(imaginary_freqs))
        imaginary_freqs = [-300.14]
        self.assertTrue(ts.check_imaginary_frequencies(imaginary_freqs))
        imaginary_freqs = [-3.14]
        self.assertFalse(ts.check_imaginary_frequencies(imaginary_freqs))
        imaginary_freqs = [-500.80, -3.14]
        self.assertTrue(ts.check_imaginary_frequencies(imaginary_freqs))

    def test_perceive_irc_fragments_single_fragment(self):
        """Test _perceive_irc_fragments for a single connected molecule (O=[C]COO)."""
        xyz_1 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'))
        frags = ts._perceive_irc_fragments(xyz_1, charge=0)
        self.assertIsNotNone(frags)
        self.assertEqual(len(frags), 1)
        self.assertTrue(frags[0].is_isomorphic(ARCSpecies(label='R', smiles='O=[C]COO').mol))

    def test_perceive_irc_fragments_two_fragments(self):
        """Test _perceive_irc_fragments for well-separated water + methane."""
        coords = (
            (0.0000, 0.0000, 0.1173),     # O
            (0.0000, 0.7572, -0.4692),     # H
            (0.0000, -0.7572, -0.4692),    # H
            (10.0000, 0.0000, 0.0000),     # C
            (10.6276, 0.6276, 0.6276),     # H
            (10.6276, -0.6276, -0.6276),   # H
            (9.3724, 0.6276, -0.6276),     # H
            (9.3724, -0.6276, 0.6276),     # H
        )
        symbols = ('O', 'H', 'H', 'C', 'H', 'H', 'H', 'H')
        xyz = xyz_from_data(coords=coords, symbols=symbols)
        frags = ts._perceive_irc_fragments(xyz, charge=0)
        self.assertIsNotNone(frags)
        self.assertEqual(len(frags), 2)
        water_mol = ARCSpecies(label='water', smiles='O').mol
        methane_mol = ARCSpecies(label='methane', smiles='C').mol
        # Fragment order follows atom indices: water (atoms 0-2) then methane (atoms 3-7)
        self.assertTrue(frags[0].is_isomorphic(water_mol))
        self.assertTrue(frags[1].is_isomorphic(methane_mol))

    def test_perceive_irc_fragments_charge_handling(self):
        """Test that charge is correctly handled for both single and multi-fragment systems."""
        # 1. Single fragment case: Ensure the +1 charge is passed through
        # Using the same XYZ but pretending it's a cation
        xyz_1 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'))
        frags_single = ts._perceive_irc_fragments(xyz_1, charge=1)

        self.assertIsNotNone(frags_single)
        self.assertEqual(len(frags_single), 1)
        # Verify the perceived molecule actually inherited the +1 charge
        self.assertEqual(frags_single[0].get_net_charge(), 1)

        # 2. Multi-fragment case: charge is distributed across fragments
        # H2 + H2O with total charge=0 should give two neutral fragments
        xyz_multi = {
            'symbols': ('H', 'H', 'O', 'H', 'H'),
            'coords': ((0, 0, 0), (0, 0, 0.74),  # H2
                       (5, 0, 0), (5.7, 0.7, 0), (5.7, -0.7, 0)) # H2O
        }
        frags_multi = ts._perceive_irc_fragments(xyz_multi, charge=0)

        self.assertIsNotNone(frags_multi)
        self.assertEqual(len(frags_multi), 2)
        for frag in frags_multi:
            self.assertEqual(frag.get_net_charge(), 0)

    def test_match_fragments_to_species_single(self):
        """Test _match_fragments_to_species with a single fragment."""
        r_spc = ARCSpecies(label='R', smiles='O=[C]COO')
        p_spc = ARCSpecies(label='P', smiles='O=CCO[O]')
        xyz_1 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'))
        frags = ts._perceive_irc_fragments(xyz_1, charge=0)
        self.assertIsNotNone(frags)
        self.assertTrue(ts._match_fragments_to_species(frags, [r_spc.mol]))
        self.assertFalse(ts._match_fragments_to_species(frags, [p_spc.mol]))

    def test_match_fragments_to_species_multi(self):
        """Test _match_fragments_to_species with two well-separated fragments."""
        coords = (
            (0.0000, 0.0000, 0.1173),
            (0.0000, 0.7572, -0.4692),
            (0.0000, -0.7572, -0.4692),
            (10.0000, 0.0000, 0.0000),
            (10.6276, 0.6276, 0.6276),
            (10.6276, -0.6276, -0.6276),
            (9.3724, 0.6276, -0.6276),
            (9.3724, -0.6276, 0.6276),
        )
        symbols = ('O', 'H', 'H', 'C', 'H', 'H', 'H', 'H')
        xyz = xyz_from_data(coords=coords, symbols=symbols)
        frags = ts._perceive_irc_fragments(xyz, charge=0)
        self.assertIsNotNone(frags)

        water_mol = ARCSpecies(label='water', smiles='O').mol
        methane_mol = ARCSpecies(label='methane', smiles='C').mol
        nh3_mol = ARCSpecies(label='NH3', smiles='N').mol

        # Correct match (either order of expected species should work due to permutations)
        self.assertTrue(ts._match_fragments_to_species(frags, [water_mol, methane_mol]))
        self.assertTrue(ts._match_fragments_to_species(frags, [methane_mol, water_mol]))
        # Wrong species
        self.assertFalse(ts._match_fragments_to_species(frags, [water_mol, nh3_mol]))
        # Wrong count
        self.assertFalse(ts._match_fragments_to_species(frags, [water_mol]))
        self.assertFalse(ts._match_fragments_to_species(frags, [water_mol, methane_mol, nh3_mol]))

    def test_match_fragments_to_species_empty(self):
        """Test _match_fragments_to_species edge cases."""
        self.assertTrue(ts._match_fragments_to_species([], []))
        water_mol = ARCSpecies(label='water', smiles='O').mol
        self.assertFalse(ts._match_fragments_to_species([], [water_mol]))

    def test_check_irc_isomorphism_path(self):
        """Test that the full check_irc_species_and_rxn uses isomorphism when mol objects are available."""
        xyz_1 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'))
        xyz_2 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_2.out'))
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='O=[C]COO', xyz=xyz_1)],
                          p_species=[ARCSpecies(label='P', smiles='O=CCO[O]', xyz=xyz_2)])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True)
        # Both species have mol objects, so isomorphism path should be used
        self.assertIsNotNone(rxn.r_species[0].mol)
        self.assertIsNotNone(rxn.p_species[0].mol)
        ts.check_irc_species_and_rxn(xyz_1=xyz_1, xyz_2=xyz_2, rxn=rxn)
        self.assertTrue(rxn.ts_species.ts_checks['IRC'])

    def test_check_irc_swapped_endpoints(self):
        """Test that check_irc_species_and_rxn works when IRC endpoints are swapped."""
        xyz_1 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'))
        xyz_2 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_2.out'))
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='O=[C]COO', xyz=xyz_1)],
                          p_species=[ARCSpecies(label='P', smiles='O=CCO[O]', xyz=xyz_2)])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True)
        # Pass endpoints in reverse order (xyz_2 as first, xyz_1 as second)
        ts.check_irc_species_and_rxn(xyz_1=xyz_2, xyz_2=xyz_1, rxn=rxn)
        self.assertTrue(rxn.ts_species.ts_checks['IRC'])

    def test_check_irc_wrong_species(self):
        """Test that check_irc_species_and_rxn returns False for mismatched species."""
        xyz_1 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'))
        xyz_2 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_2.out'))
        # Use wrong product species
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='O=[C]COO', xyz=xyz_1)],
                          p_species=[ARCSpecies(label='P_wrong', smiles='O=C(O)C[O]', multiplicity=2)])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True)
        ts.check_irc_species_and_rxn(xyz_1=xyz_1, xyz_2=xyz_2, rxn=rxn)
        self.assertIs(rxn.ts_species.ts_checks['IRC'], False)

    def test_check_irc_bond_list_tier_does_not_bond_a_dissociated_atom(self):
        """
        Test that the bond-list tier does not bond a dissociated fragment to its nearest neighbor.

        The bond-list tier is the only tier allowed to reject a TS, so it must perceive bonds
        without assuming a single connected molecule. Otherwise a bare H in an endpoint is bonded
        to whatever atom happens to be closest, no matter how far away, and correct IRC endpoints
        are rejected. Both reactions below reach the bond-list tier because the triplet atom is
        not perceived as a triplet, so the isomorphism tier cannot match it.
        """
        for r_smiles, r_multiplicity, p_smiles, symbols, coords_r, coords_p in [
                ('[O]', 3, '[OH]', ('O', 'H', 'H'),
                 ((0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (5.0, 0.0, 0.74)),
                 ((0.0, 0.0, 0.0), (3.2, 0.0, 0.0), (0.0, 0.0, 0.97))),
                ('[S]', 3, '[SH]', ('S', 'H', 'H'),
                 ((0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (5.0, 0.0, 0.74)),
                 ((0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (0.0, 0.0, 1.34)))]:
            with self.subTest(r_smiles=r_smiles):
                rxn = ARCReaction(r_species=[ARCSpecies(label='X', smiles=r_smiles, multiplicity=r_multiplicity),
                                             ARCSpecies(label='H2', smiles='[H][H]')],
                                  p_species=[ARCSpecies(label='XH', smiles=p_smiles),
                                             ARCSpecies(label='H', smiles='[H]')])
                rxn.ts_species = ARCSpecies(label='TS', is_ts=True)
                xyz_1 = xyz_from_data(coords=coords_r, symbols=symbols)
                xyz_2 = xyz_from_data(coords=coords_p, symbols=symbols)
                ts.check_irc_species_and_rxn(xyz_1=xyz_1, xyz_2=xyz_2, rxn=rxn)
                self.assertIs(rxn.ts_species.ts_checks['IRC'], True)

    def test_check_irc_identical_endpoints(self):
        """
        Test that two identical IRC endpoints are a positive IRC failure (False, not None).

        Both endpoints re-perceive as the product, i.e., the "TS" connects P <=> P.
        """
        xyz_1 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'))
        xyz_2 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_2.out'))
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='O=[C]COO', xyz=xyz_1)],
                          p_species=[ARCSpecies(label='P', smiles='O=CCO[O]', xyz=xyz_2)])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True)
        ts.check_irc_species_and_rxn(xyz_1=xyz_2, xyz_2=xyz_2, rxn=rxn)
        self.assertIs(rxn.ts_species.ts_checks['IRC'], False)

    def test_check_irc_unknown_if_no_comparison_was_performed(self):
        """
        Test that the IRC check is None (unknown), not False, if no comparison could be performed.

        Neither the isomorphism check nor the bond-list fallback can be carried out here.
        """
        xyz_1 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'))
        xyz_2 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_2.out'))
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='O=[C]COO', xyz=xyz_1)],
                          p_species=[ARCSpecies(label='P', smiles='O=CCO[O]', xyz=xyz_2)])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True)
        with patch.object(ts, '_perceive_irc_fragments', return_value=None), \
                patch.object(rxn, 'get_bonds', side_effect=ReactionError('Cannot get bonds without an atom map.')):
            ts.check_irc_species_and_rxn(xyz_1=xyz_1, xyz_2=xyz_2, rxn=rxn)
        self.assertIsNone(rxn.ts_species.ts_checks['IRC'])

    def test_check_irc_isomorphism_mismatch_alone_is_not_a_failure(self):
        """
        Test that a negative isomorphism result alone leaves the IRC check undetermined.

        The isomorphism check is only the first tier, and the code falls back to the bond-list
        comparison whenever it does not match. If that fallback cannot run, nothing was
        conclusively compared, so the verdict must stay None rather than reject the TS.
        """
        xyz_1 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'))
        xyz_2 = parse_geometry(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_2.out'))
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='O=[C]COO', xyz=xyz_1)],
                          p_species=[ARCSpecies(label='P', smiles='O=CCO[O]', xyz=xyz_2)])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True)
        with patch.object(rxn, 'get_bonds', side_effect=ReactionError('Cannot get bonds without an atom map.')):
            ts.check_irc_species_and_rxn(xyz_1=xyz_2, xyz_2=xyz_2, rxn=rxn)
        self.assertIsNone(rxn.ts_species.ts_checks['IRC'])

    @classmethod
    def tearDownClass(cls):
        """
        A function that is run ONCE after all unit tests in this class.
        Delete files created during these unit tests
        """
        file_paths = [os.path.join(ARC_PATH, 'arc', 'checks', 'nul'), os.path.join(ARC_PATH, 'arc', 'checks', 'run.out')]
        for file_path in file_paths:
            if os.path.isfile(file_path):
                os.remove(file_path)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
