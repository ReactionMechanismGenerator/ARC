#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.checks.nmd module
"""

import unittest
import math
import os
import shutil
import tempfile
from unittest.mock import patch

import numpy as np
from ase import Atoms

import arc.checks.nmd as nmd
from arc.checks.common import NMD_NEAR_MISS_KEY
from arc.checks.ts import check_normal_mode_displacement, check_ts
from arc.common import ARC_PATH, ARC_TESTING_PATH, get_element_mass, save_yaml_file
from arc.constants import bohr_to_angstrom
from arc.job.adapters.scripts.ase_script import HARTREE_TO_EV, numpy_vibrational_analysis
from arc.job.factory import job_factory
from arc.level import Level
from arc.molecule import Molecule
from arc.parser.adapters.gaussian import GaussianParser
from arc.parser.parser import parse_geometry, parse_normal_mode_displacement
from arc.reaction import ARCReaction
from arc.scheduler import Scheduler
from arc.species.species import ARCSpecies
from arc.species.converter import check_xyz_dict, xyz_to_np_array
from arc.species.vectors import get_vector_length, rotate_vector


C2H5CL_XYZ = """C      -1.60806700   -0.35450900    0.00000700
C      -0.47885600    0.65358100    0.00000600
Cl      1.13159900   -0.15086600   -0.00000100
H      -1.56320100   -0.99682200    0.89093200
H      -2.57517400    0.17202800    0.00032400
H      -1.56358800   -0.99632000   -0.89130300
H      -0.50684300    1.29572900    0.89010200
H      -0.50684000    1.29568100   -0.89012500"""
C2H4_XYZ = """C       0.00000000    0.00000000    0.66496000
C       0.00000000    0.00000000   -0.66496000
H       0.00000000    0.93095500    1.23885200
H      -0.00000000   -0.93095500    1.23885200
H       0.00000000    0.93095500   -1.23885200
H      -0.00000000   -0.93095500   -1.23885200"""
HCL_XYZ = """Cl      0.00000000    0.00000000    0.07138300
H       0.00000000    0.00000000   -1.21350700"""
HEPTA16DIENE_XYZ = """C       3.34521400   -0.39769500   -0.26251900
C       2.23557200   -0.23075200    0.45652800
C       0.83446300   -0.30149200   -0.07462500
C       0.06776200    1.01341000    0.09528800
C      -1.38053500    0.94560800   -0.40554300
C      -2.23814900    0.00086200    0.38561400
C      -2.86030600   -1.07342000   -0.09939800
H       4.33716200   -0.32639700    0.19061200
H       3.30239100   -0.61721700   -1.33442300
H       2.32916700   -0.00892500    1.52787500
H       0.28593800   -1.10398400    0.44958900
H       0.85203600   -0.58348900   -1.14109700
H       0.60115100    1.81402000   -0.44272200
H       0.07259000    1.30643800    1.16053000
H      -1.39345200    0.65698900   -1.47013100
H      -1.81847600    1.95703800   -0.34804200
H      -2.33649600    0.23048800    1.45504100
H      -2.78707400   -1.34484100   -1.15762500
H      -3.46906900   -1.71924300    0.53832300"""
C3H6_XYZ = """C       1.28228000   -0.22047500    0.00000000
C       0.13224000    0.45288700   -0.00000000
C      -1.23350000   -0.16258800    0.00000000
H       1.30396600   -1.31497300   -0.00000000
H       2.24557000    0.29531800    0.00000000
H       0.16627600    1.54928300    0.00000000
H      -1.80903100    0.15633100    0.88389100
H      -1.80903100    0.15633300   -0.88389000
H      -1.18387300   -1.26123700   -0.00000100"""
BUTADIENE_XYZ = """C       0.60502200    1.74848200   -0.00000000
C       0.60502200    0.41084800   -0.00000000
C      -0.60502200   -0.41084800    0.00000000
C      -0.60502200   -1.74848200   -0.00000000
H      -0.33017200    2.31698300   -0.00000000
H       1.53553200    2.32029300   -0.00000000
H       1.55999700   -0.12791800   -0.00000000
H      -1.55999700    0.12791800    0.00000000
H      -1.53553200   -2.32029300   -0.00000000
H       0.33017200   -2.31698300   -0.00000000"""


def make_c2h5cl_rxn() -> ARCReaction:
    """
    Make the C2H5Cl <=> C2H4 + HCl reaction whose TS freq logs ship as near-miss fixtures.

    Returns:
        ARCReaction: The reaction, with species geometries in the atom order of the TS fixtures.
    """
    return ARCReaction(r_species=[ARCSpecies(label='C2H5Cl', smiles='CCCl', xyz=C2H5CL_XYZ)],
                       p_species=[ARCSpecies(label='C2H4', smiles='C=C', xyz=C2H4_XYZ),
                                  ARCSpecies(label='HCl', smiles='Cl', xyz=HCL_XYZ)])


def make_retroene_rxn() -> ARCReaction:
    """
    Make the hepta-1,6-diene <=> C3H6 + butadiene reaction whose wrong-saddle TS freq log ships as a fixture.

    Returns:
        ARCReaction: The reaction, with species geometries in the atom order of the TS fixtures.
    """
    return ARCReaction(r_species=[ARCSpecies(label='hepta16diene', smiles='C=CCCCC=C', xyz=HEPTA16DIENE_XYZ)],
                       p_species=[ARCSpecies(label='C3H6', smiles='C=CC', xyz=C3H6_XYZ),
                                  ARCSpecies(label='butadiene', smiles='C=CC=C', xyz=BUTADIENE_XYZ)])


class TestNMD(unittest.TestCase):
    """
    Contains unit tests for the nmd module.
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.scratch_dir = tempfile.mkdtemp(prefix='arc_test_nmd_')
        cls.addClassCleanup(shutil.rmtree, cls.scratch_dir, ignore_errors=True)
        cls.generic_job = job_factory(job_adapter='gaussian',
                                      species=[ARCSpecies(label='SPC', smiles='C')],
                                      job_type='composite',
                                      level=Level(method='CBS-QB3'),
                                      project='test_project',
                                      project_directory=os.path.join(cls.scratch_dir, 'tmp_nmd_project'),
                                      )
        cls.xyz_1 = {'symbols': ('C', 'N', 'H', 'H', 'H', 'H'),
                     'isotopes': (13, 14, 1, 1, 1, 1),
                     'coords': ((0.6616514836, 0.4027481525, -0.4847382281),
                                (-0.6039793084, 0.6637270105, 0.0671637135),
                                (-1.4226865648, -0.4973210697, -0.2238712255),
                                (-0.4993010635, 0.6531020442, 1.0853092315),
                                (-2.2115796924, -0.4529256762, 0.4144516252),
                                (-1.8113671395, -0.3268900681, -1.1468957003))}
        cls.weights_1 = np.array([[3.46410162], [3.74206815], [1.00390489], [1.00390489], [1.00390489], [1.00390489]])
        cls.nmd_1 = np.array([[-0.5, 0.0, -0.09], [-0.0, 0.0, -0.1], [0.0, 0.0, -0.01],
                              [0.0, 0.0, -0.07], [0.0, 0.0, -0.2], [-0.0, -0.0, 0.28]], np.float64)

        cls.ch4_xyz = """C      -0.00000000    0.00000000    0.00000000
                         H      -0.65055201   -0.77428020   -0.41251879
                         H      -0.34927558    0.98159583   -0.32768232
                         H      -0.02233792   -0.04887375    1.09087665
                         H       1.02216551   -0.15844188   -0.35067554"""
        cls.oh_xyz = """O       0.48890387    0.00000000    0.00000000
                        H      -0.48890387    0.00000000    0.00000000"""
        cls.ch3_xyz = """C       0.00000000    0.00000001   -0.00000000
                         H       1.06690511   -0.17519582    0.05416493
                         H      -0.68531716   -0.83753536   -0.02808565
                         H      -0.38158795    1.01273118   -0.02607927"""
        cls.h2o_xyz = """O      -0.00032832    0.39781490    0.00000000
                         H      -0.76330345   -0.19953755    0.00000000
                         H       0.76363177   -0.19827735    0.00000000"""
        cls.rxn_1 = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C', xyz=cls.ch4_xyz),
                                           ARCSpecies(label='OH', smiles='[OH]', xyz=cls.oh_xyz)],
                                p_species=[ARCSpecies(label='CH3', smiles='[CH3]', xyz=cls.ch3_xyz),
                                           ARCSpecies(label='H2O', smiles='O', xyz=cls.h2o_xyz)])
        cls.ts_1_xyz = check_xyz_dict("""C                    -1.212192   -0.010161    0.000000
                                         H                     0.010122    0.150115    0.000001
                                         H                    -1.460491   -0.555461   -0.907884
                                         H                    -1.460499   -0.555391    0.907924
                                         H                    -1.600535    1.006984   -0.000041
                                         O                     1.295714    0.108618   -0.000000
                                         H                     1.418838   -0.854225    0.000000""")
        cls.rxn_1.ts_species = ARCSpecies(label='TS1', is_ts=True, xyz=cls.ts_1_xyz)

        cls.ho2_xyz = """O       1.00509800   -0.18331500   -0.00000000
                         O      -0.16548400    0.44416100    0.00000000
                         H      -0.83961400   -0.26084600    0.00000000"""
        cls.n2h4_xyz = """N      -0.66510800   -0.10671700   -0.25444200
                          N       0.63033400    0.04211900    0.34557500
                          H      -1.16070500    0.76768900   -0.12511600
                          H      -1.21272700   -0.83945300    0.19196500
                          H       1.26568700   -0.57247200   -0.14993500
                          H       0.63393800   -0.23649100    1.32457000"""
        cls.h2o2_xyz = """O       0.60045000   -0.40342400    0.24724100
                          O      -0.59754500    0.41963800    0.22641300
                          H       1.20401100    0.16350100   -0.25009400
                          H      -1.20691600   -0.17971500   -0.22356000"""
        cls.n2h3_xyz = """N       0.74263400   -0.29604200    0.40916100
                          N      -0.39213800   -0.13735700   -0.31177100
                          H       1.49348100    0.07315400   -0.18245700
                          H      -1.18274100   -0.63578900    0.07132400
                          H      -0.36438800   -0.12591900   -1.32684600"""
        cls.rxn_2 = ARCReaction(r_species=[ARCSpecies(label='HO2', smiles='O[O]', xyz=cls.ho2_xyz),
                                           ARCSpecies(label='N2H4', smiles='NN', xyz=cls.n2h4_xyz)],
                                p_species=[ARCSpecies(label='H2O2', smiles='OO', xyz=cls.h2o2_xyz),
                                           ARCSpecies(label='N2H3', smiles='N[NH]', xyz=cls.n2h3_xyz)])
        cls.ts_2_xyz = check_xyz_dict("""O      -1.275006   -0.656458   -0.217271
                                         O      -1.463976    0.650010    0.244741
                                         H      -1.239724    1.193859   -0.524436
                                         N       1.456296    0.587219   -0.119103
                                         N       1.134258   -0.749491    0.081665
                                         H       1.953072    0.715591   -0.992228
                                         H       1.926641    1.040462    0.653661
                                         H      -0.004455   -0.848273   -0.183117
                                         H       1.142454   -0.914148    1.088425""")
        cls.rxn_2.ts_species = ARCSpecies(label='TS2', is_ts=True, xyz=cls.ts_2_xyz)
        cls.freq_log_path_2 = os.path.join(ARC_TESTING_PATH, 'freq', 'HO2+N2H4_H2O2+N2H3_freq.out')

        cls.ts_xyz_2 = """C       -1.278012   -0.190724   -0.025183
                          C        0.041522    0.515907    0.026225
                          C        1.316457   -0.254613   -0.035061
                          H        0.091907    1.563260   -0.285810
                          H       -2.097896    0.442595    0.343854
                          H       -1.263271   -1.109504    0.583429
                          H        0.818808    0.292397    1.041458
                          H       -1.528388   -0.498101   -1.058573
                          H        2.225721    0.232255   -0.392262
                          H        1.273321   -1.346321   -0.027982"""  # C[CH]C <=> [CH2]CC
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
        cls.r_xyz_2c = """C                  1.09338094    0.27531747   -0.57096575
                          C                 -0.04640070    0.39437846    0.45778217
                          C                 -1.28106359   -0.51952520    0.34829392
                          H                  1.14957877   -0.73250497   -0.92598088
                          H                  2.02052140    0.54282736   -0.10863577
                          H                  0.01952328    1.11208766    1.24863458
                          H                  0.90196885    0.93290581   -1.39306002
                          H                 -1.11162616   -1.41634994    0.90677072
                          H                 -2.13694812   -0.01127740    0.74078066
                          H                 -1.45246666   -0.76593325   -0.67874262"""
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
        cls.ts_spc_2 = ARCSpecies(label='TS2', is_ts=True, xyz=cls.ts_xyz_2)
        cls.ts_spc_2.mol_from_xyz()
        cls.reactant_2a = ARCSpecies(label='C[CH]C', smiles='C[CH]C', xyz=cls.r_xyz_2a)
        cls.reactant_2b = ARCSpecies(label='C[CH]C', smiles='C[CH]C', xyz=cls.r_xyz_2b)  # Shuffled order, != ts_xyz_2
        cls.product_2 = ARCSpecies(label='[CH2]CC', smiles='[CH2]CC', xyz=cls.p_xyz_2)
        cls.rxn_2a = ARCReaction(r_species=[cls.reactant_2a], p_species=[cls.product_2])
        cls.rxn_2a.ts_species = cls.ts_spc_2
        cls.rxn_2b = ARCReaction(r_species=[cls.reactant_2b], p_species=[cls.product_2])
        cls.rxn_2b.ts_species = cls.ts_spc_2

        c2h5no2_xyz = {'coords': ((1.8953828083622057, 0.8695975650550358, 0.6461465212661076),
                                  (1.3601473931706598, -0.04212583715410005, 0.0034200061443233247),
                                  (1.8529583069008781, -0.6310931351538215, -0.9666668585141432),
                                  (-0.010154355673379136, -0.4652844276756663, 0.43320585211058743),
                                  (-1.0281604639422022, 0.36855062612122236, -0.3158851121891869),
                                  (-0.11071296591935365, -1.5314728469286516, 0.20909234121344752),
                                  (-0.07635985361458197, -0.31625218083177237, 1.5151037167736001),
                                  (-2.042322710601489, 0.08102183703582924, -0.021667016484293297),
                                  (-0.9033569412063314, 1.436005790671757, -0.10388682333330314),
                                  (-0.937421217476434, 0.23105260886017234, -1.3988626269871478)),
                       'isotopes': (16, 14, 16, 12, 12, 1, 1, 1, 1, 1),
                       'symbols': ('O', 'N', 'O', 'C', 'C', 'H', 'H', 'H', 'H', 'H')}
        c2h5ono_xyz = {'coords': ((-1.3334725178745668, 0.2849178019354427, 0.4149005134933577),
                                  (-0.08765353373275289, 0.24941420749682627, -0.4497882845360618),
                                  (1.0488580188184402, 0.3986394744609146, 0.39515448276833964),
                                  (2.2292240798482883, 0.36629637181188207, -0.4124684043339001),
                                  (3.2413605054484185, 0.4928521621538312, 0.283008378837631),
                                  (-1.3088339518827734, -0.5173661350567303, 1.1597967522753032),
                                  (-2.23462275856269, 0.17332354052924734, -0.19455307765792382),
                                  (-1.393828440234405, 1.2294860794610234, 0.9656140588162426),
                                  (-0.12370667081323389, 1.0672740524773998, -1.1795070012935482),
                                  (-0.037324731014725374, -0.7080479312151163, -0.9821574183694773)),
                       'isotopes': (12, 12, 16, 14, 16, 1, 1, 1, 1, 1),
                       'symbols': ('C', 'C', 'O', 'N', 'O', 'H', 'H', 'H', 'H', 'H')}
        cls.rxn_3 = ARCReaction(r_species=[ARCSpecies(label='C2H5NO2', smiles='[O-][N+](=O)CC', xyz=c2h5no2_xyz)],
                                p_species=[ARCSpecies(label='C2H5ONO', smiles='CCON=O', xyz=c2h5ono_xyz)], )
        cls.ts_3_xyz = check_xyz_dict("""O        0.520045    1.026544   -0.223307
                                         N        0.818877   -0.207900   -0.075436
                                         O        1.964221   -0.523711   -0.014266
                                         C       -0.968581    0.050866    0.695117
                                         C       -1.903603   -0.321292   -0.395596
                                         H       -1.145584    1.019535    1.170709
                                         H       -0.740906   -0.730110    1.427000
                                         H       -1.628826   -1.274421   -0.863423
                                         H       -2.906412   -0.425097    0.055493
                                         H       -1.951439    0.465285   -1.158262""")
        cls.rxn_3.ts_species = ARCSpecies(label='TS3', is_ts=True, xyz=cls.ts_3_xyz)

        cls.ts_oh_oh_xyz = check_xyz_dict("""O      -1.10000000    0.00000000    0.00000000
                                             H      -0.15000000    0.00000000    0.00000000
                                             O       1.20000000    0.00000000    0.00000000
                                             H       1.55000000    0.85000000    0.00000000""")

    def test_get_repeated_species_atom_equivalences(self):
        """Repeated identical reactants (e.g. OH + OH) must yield cross-copy atom-equivalence groups
        (the two O's, the two H's) so NMD can try the alternative mapping when the atom map picks one
        copy's atom but the TS uses the other's. Non-repeated reactions must yield none."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='OH', smiles='[OH]'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='H2O', smiles='O'),
                                     ARCSpecies(label='O', smiles='[O]', multiplicity=3)],
                          reactants=['OH', 'OH'], products=['H2O', 'O'])
        groups = nmd.get_repeated_species_atom_equivalences(rxn, well=0)
        self.assertEqual(sorted(sorted(g) for g in groups), [[0, 2], [1, 3]])
        self.assertEqual(nmd.get_repeated_species_atom_equivalences(self.rxn_1, well=0), [])

    def test_analyze_ts_normal_mode_displacement_repeated_reactant(self):
        """Test that a TS of an A + A reaction is not reported as inconsistent with the reaction."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='OH', smiles='[OH]', xyz=self.oh_xyz),
                                     ARCSpecies(label='OH', smiles='[OH]', xyz=self.oh_xyz)],
                          p_species=[ARCSpecies(label='H2O', smiles='O', xyz=self.h2o_xyz),
                                     ARCSpecies(label='O', smiles='[O]', multiplicity=3,
                                                xyz='O 0.00000000 0.00000000 0.00000000')])
        rxn.ts_species = ARCSpecies(label='TS_OH_OH', is_ts=True, xyz=self.ts_oh_oh_xyz)
        self.assertEqual(len(rxn.r_species), 1)
        reactants, _ = rxn.get_reactants_and_products(return_copies=False)
        self.assertEqual(sum(spc.number_of_atoms for spc in reactants), 4)
        self.assertEqual(len(rxn.ts_species.get_xyz()['symbols']), 4)
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq',
                                                                  'ethylamine_freq_terachem_output.out')
        self.assertIsNone(parse_geometry(log_file_path=self.generic_job.local_path_to_output_file))
        with patch.object(nmd.parser, 'parse_normal_mode_displacement', side_effect=NotImplementedError):
            valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=0.25)
        self.assertIsNone(valid)
        self.assertNotIn(nmd.ATOM_COUNT_MISMATCH_WARNING, rxn.ts_species.ts_checks['warnings'])

    def test_analyze_ts_normal_mode_displacement_atom_count_mismatch(self):
        """Test that a TS spanning a different set of atoms than the reactants is not reported as consistent."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C', xyz=self.ch4_xyz),
                                     ARCSpecies(label='OH', smiles='[OH]', xyz=self.oh_xyz)],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]', xyz=self.ch3_xyz),
                                     ARCSpecies(label='H2O', smiles='O', xyz=self.h2o_xyz)])
        rxn.ts_species = ARCSpecies(label='TS_short', is_ts=True, xyz=self.ch4_xyz)
        rxn.ts_species.populate_ts_checks()
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq',
                                                                  'ethylamine_freq_terachem_output.out')
        self.assertIsNone(parse_geometry(log_file_path=self.generic_job.local_path_to_output_file))
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=0.25)
        self.assertIsNot(valid, True)
        self.assertIsNone(valid)
        self.assertIn(nmd.ATOM_COUNT_MISMATCH_WARNING, rxn.ts_species.ts_checks['warnings'])

    def test_get_bond_change_candidates(self):
        """The family-recipe-derived reactive bonds must be the first candidate when a family is identified.
        For HO2 elimination from ethylperoxy the atom map is valid but permutes the spectator H atoms among
        the chemically equivalent H positions of the ethylene product, inflating the map-derived bond sets,
        so the family recipe is the only reliable derivation."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='C2H5O2', smiles='CCO[O]', multiplicity=2)],
                          p_species=[ARCSpecies(label='C2H4', smiles='C=C'),
                                     ARCSpecies(label='HO2', smiles='[O]O', multiplicity=2)])
        self.assertEqual(rxn.family, 'HO2_Elimination_from_PeroxyRadical')
        candidates = nmd.get_bond_change_candidates(reaction=rxn)
        self.assertGreaterEqual(len(candidates), 1)
        formed, broken, changed = candidates[0]
        self.assertEqual(sorted(formed), [(3, 4)], msg='the O-H the beta-H transfers to on the terminal O')
        self.assertEqual(sorted(broken), [(0, 4), (1, 2)], msg='the beta C-H and the C_alpha-O')
        self.assertEqual(sorted(changed), [(0, 1)], msg='the C-C that becomes a C=C')

    def test_get_bond_change_candidates_reverse_discovered_family(self):
        """
        A family match discovered in reverse cannot supply reactant-space bonds, so it must not
        become a candidate. Without an atom map there is then no candidate at all, and the
        map-derived derivation must be skipped rather than raise for a missing atom map.
        """
        rxn = ARCReaction(r_species=[ARCSpecies(label='ethene', smiles='C=C'),
                                     ARCSpecies(label='propene', smiles='C=CC')],
                          p_species=[ARCSpecies(label='pentene', smiles='C=CCCC')])
        self.assertEqual(rxn.family, 'Retroene')
        self.assertTrue(all(product_dict['discovered_in_reverse'] for product_dict in rxn.product_dicts))
        self.assertIsNone(rxn.get_reactive_bonds_from_family())

        original_atom_map = ARCReaction.atom_map
        try:
            ARCReaction.atom_map = property(lambda self: None, lambda self, value: None)
            self.assertEqual(nmd.get_bond_change_candidates(reaction=rxn), list())
        finally:
            ARCReaction.atom_map = original_atom_map

    def test_analyze_ts_normal_mode_displacement_ho2_elimination(self):
        """
        HO2 elimination from ethylperoxy: CCO[O] <=> C=C + [O]O (benchmark reaction 04 regression).

        The atom map for this reaction maps the heavy atoms and the transferring beta-H correctly, but
        crosses the four spectator H atoms between the two carbons (all four ethylene H positions are
        chemically equivalent, so the map is valid-but-permuted). The map-derived bond changes are
        therefore inflated to 5 formed + 6 broken bonds, which no genuine reactive mode can satisfy.
        NMD must validate the real concerted elimination saddle (imag ~-1074 cm-1, dominated by the
        beta-H transfer) via the family-recipe-derived bonds, and must still reject a wrong saddle
        found on the same PES (imag ~-2144 cm-1). Both are probed at the shipped DEFAULT_AMPLITUDE:
        the genuine saddle's acceptance floor is between 0.25 and 0.5 once the normal mode is added
        as the Cartesian displacement the ESS reports, and the wrong saddle is rejected throughout.
        """
        good_saddle = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C2H5O2_HO2_elimination.log')
        wrong_saddle = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C2H5O2_HO2_elimination_wrong_saddle.log')
        rxn = ARCReaction(r_species=[ARCSpecies(label='C2H5O2', smiles='CCO[O]', multiplicity=2)],
                          p_species=[ARCSpecies(label='C2H4', smiles='C=C'),
                                     ARCSpecies(label='HO2', smiles='[O]O', multiplicity=2)])

        self.generic_job.local_path_to_output_file = good_saddle
        rxn.ts_species = ARCSpecies(label='TS_HO2_elim', is_ts=True, xyz=good_saddle)
        rxn.ts_species.populate_ts_checks()
        self.assertTrue(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job,
                                                                amplitude=nmd.DEFAULT_AMPLITUDE))

        self.generic_job.local_path_to_output_file = wrong_saddle
        rxn.ts_species = ARCSpecies(label='TS_HO2_elim_wrong', is_ts=True, xyz=wrong_saddle)
        rxn.ts_species.populate_ts_checks()
        self.assertFalse(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job,
                                                                 amplitude=nmd.DEFAULT_AMPLITUDE))

    def test_analyze_ts_normal_mode_displacement_simple_rxns(self):
        """Test the analyze_ts_normal_mode_displacement() function with simple reactions."""
        # CH4 + OH <=> CH3 + H2O
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=self.rxn_1,
                                                        job=self.generic_job,
                                                        amplitude=0.25,
                                                        weights=True)
        self.assertTrue(valid)
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=self.rxn_1,
                                                        job=self.generic_job,
                                                        amplitude=[0, 0.001, 0.5],
                                                        weights=True)
        self.assertTrue(valid)

        # N2H4 + HO2 <=> N2H3 + H2O2
        self.generic_job.local_path_to_output_file = self.freq_log_path_2
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=self.rxn_2, job=self.generic_job, amplitude=0.25)
        self.assertTrue(valid)

        # NH2 + N2H3 <=> NH + N2H4:
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH2+N2H3.out')
        rxn_3 = ARCReaction(r_species=[ARCSpecies(label='NH2', xyz="""N       0.00000000   -0.00000000    0.14115400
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
        rxn_3.ts_species = ARCSpecies(label='TS3', is_ts=True, xyz="""N      -0.44734500    0.68033000   -0.09191900
                                                                      H      -0.45257300    1.14463200    0.81251500
                                                                      H       0.67532500    0.38185200   -0.23044400
                                                                      N      -1.22777700   -0.47121500   -0.00284000
                                                                      H      -1.81516400   -0.50310400    0.81640600
                                                                      H      -1.78119500   -0.57249600   -0.84071000
                                                                      N       1.91083300   -0.14543600   -0.06636000
                                                                      H       1.73701100   -0.85419700    0.66460600""")
        rxn_3.ts_species.mol_from_xyz()
        rxn_3.ts_species.populate_ts_checks()
        self.assertIsNotNone(rxn_3.atom_map)
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn_3, job=self.generic_job, amplitude=0.25)
        self.assertTrue(valid)

        # [CH2]CC=C <=> CCC=[CH] butylene intra H migration:
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite',
                                                                  'TS_butylene_intra_H_migration.out')
        rxn_4 = ARCReaction(r_species=[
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
        rxn_4.ts_species = ARCSpecies(label='TS4', is_ts=True,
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
        rxn_4.ts_species.mol_from_xyz()
        rxn_4.ts_species.populate_ts_checks()
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn_4, job=self.generic_job, amplitude=0.25)
        self.assertTrue(valid)

        # NCC + H <=> CH3CHNH2 + H2:
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'TS0_composite_2044.out')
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
        rxn_5 = ARCReaction(r_species=[ea, ARCSpecies(label='H', smiles='[H]')],
                                p_species=[ch3chnh2, ARCSpecies(label='H2', smiles='[H][H]')])
        rxn_5.ts_species = ARCSpecies(label='TS5', is_ts=True, xyz=self.generic_job.local_path_to_output_file)
        rxn_5.ts_species.populate_ts_checks()
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn_5, job=self.generic_job, amplitude=0.25)
        self.assertTrue(valid)

        # NH3 + H <=> NH2 + H2
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH3+H=NH2+H2.out')

        rxn_6 = ARCReaction(r_species=[ARCSpecies(label='NH3', smiles='N'), ARCSpecies(label='H', smiles='[H]')],
                            p_species=[ARCSpecies(label='NH2', smiles='[NH2]'), ARCSpecies(label='H2', smiles='[H][H]')])
        rxn_6.ts_species = ARCSpecies(label='TS3', is_ts=True, xyz=self.generic_job.local_path_to_output_file)
        rxn_6.ts_species.populate_ts_checks()
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn_6, job=self.generic_job, amplitude=1)
        self.assertTrue(valid)

    def make_ch4_oh_rxn(self, ts_xyz):
        """A helper for building the CH4 + OH <=> CH3 + H2O reaction with a given TS geometry."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C', xyz=self.ch4_xyz),
                                     ARCSpecies(label='OH', smiles='[OH]', xyz=self.oh_xyz)],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]', xyz=self.ch3_xyz),
                                     ARCSpecies(label='H2O', smiles='O', xyz=self.h2o_xyz)])
        rxn.ts_species = ARCSpecies(label='TS1', is_ts=True, xyz=ts_xyz)
        return rxn

    def permuted_ts_1_xyz(self):
        """A helper returning the TS1 geometry reordered so that it no longer follows the reactant order."""
        order = (5, 6, 0, 1, 2, 3, 4)
        return {'symbols': tuple(self.ts_1_xyz['symbols'][i] for i in order),
                'isotopes': tuple(self.ts_1_xyz['isotopes'][i] for i in order),
                'coords': tuple(self.ts_1_xyz['coords'][i] for i in order)}

    def test_analyze_ts_nmd_uses_the_frame_of_the_freq_log(self):
        """Test that the NMD analysis uses the geometry of the frequency log rather than the species geometry."""
        freq_log = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        self.generic_job.local_path_to_output_file = freq_log
        rotated_coords = tuple(tuple(rotate_vector(point_a=[0.0, 0.0, 0.0],
                                                   point_b=list(coord),
                                                   normal=[1.0, 1.0, 1.0],
                                                   theta=math.pi))
                               for coord in self.ts_1_xyz['coords'])
        rotated_xyz = {'symbols': self.ts_1_xyz['symbols'],
                       'isotopes': self.ts_1_xyz['isotopes'],
                       'coords': rotated_coords}
        rxn = self.make_ch4_oh_rxn(ts_xyz=rotated_xyz)
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=0.25)
        self.assertTrue(valid)
        frame_xyz = nmd.get_ts_xyz_in_normal_mode_frame(reaction=rxn, job=self.generic_job)
        self.assertEqual(frame_xyz['symbols'], self.ts_1_xyz['symbols'])
        np.testing.assert_allclose(np.array(frame_xyz['coords']),
                                   np.array(self.ts_1_xyz['coords']), atol=1e-4)

    def test_get_ts_xyz_in_normal_mode_frame_is_a_no_op_when_the_frames_agree(self):
        """Test that the NMD analysis is unchanged when the species and the frequency log share a frame."""
        freq_log = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        self.generic_job.local_path_to_output_file = freq_log
        rxn = self.make_ch4_oh_rxn(ts_xyz=self.ts_1_xyz)
        frame_xyz = nmd.get_ts_xyz_in_normal_mode_frame(reaction=rxn, job=self.generic_job)
        self.assertEqual(frame_xyz['symbols'], self.ts_1_xyz['symbols'])
        np.testing.assert_allclose(np.array(frame_xyz['coords']),
                                   np.array(self.ts_1_xyz['coords']), atol=1e-4)
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=0.25)
        self.assertTrue(valid)

    def test_get_ts_xyz_in_normal_mode_frame_returns_none_on_a_symbol_mismatch(self):
        """Test that a symbol sequence mismatch yields no geometry rather than the species geometry.

        The normal mode displacements are indexed by the atom order of the log file, so a species
        geometry whose symbol sequence differs from the log's is in a different atom order, and
        displacing its atom i along the mode of log atom i would mix two different atoms.
        """
        freq_log = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        self.generic_job.local_path_to_output_file = freq_log
        permuted_xyz = self.permuted_ts_1_xyz()
        rxn = self.make_ch4_oh_rxn(ts_xyz=permuted_xyz)
        log_xyz = parse_geometry(log_file_path=freq_log)
        self.assertNotEqual(tuple(log_xyz['symbols']), tuple(permuted_xyz['symbols']))
        with self.assertLogs('arc', level='WARNING') as captured:
            frame_xyz = nmd.get_ts_xyz_in_normal_mode_frame(reaction=rxn, job=self.generic_job)
        self.assertIsNone(frame_xyz)
        self.assertIn('no coordinates to displace', '\n'.join(captured.output))

    def test_analyze_ts_nmd_returns_none_when_the_helper_yields_no_geometry(self):
        """Test that a TS with no geometry in the frame of the normal modes is skipped rather than raising."""
        freq_log = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        self.generic_job.local_path_to_output_file = freq_log
        rxn = self.make_ch4_oh_rxn(ts_xyz=self.permuted_ts_1_xyz())
        rxn.ts_species.populate_ts_checks()
        self.assertIsNone(nmd.get_ts_xyz_in_normal_mode_frame(reaction=rxn, job=self.generic_job))
        self.assertIsNone(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job))
        self.assertIn(nmd.NO_GEOMETRY_WARNING, rxn.ts_species.ts_checks['warnings'])
        self.assertIsNone(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job))
        self.assertEqual(rxn.ts_species.ts_checks['warnings'].count(nmd.NO_GEOMETRY_WARNING), 1)

    def test_analyze_ts_nmd_records_why_it_could_not_reach_a_verdict(self):
        """Test that each path that cannot reach a verdict is distinguishable in the TS check warnings."""
        rxn = self.make_ch4_oh_rxn(ts_xyz=self.ts_1_xyz)
        rxn.ts_species = ARCSpecies(label='TS1', is_ts=True, xyz=self.permuted_ts_1_xyz())
        rxn.ts_species.populate_ts_checks()
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq',
                                                                  'ethylamine_freq_terachem_output.out')
        self.assertIsNone(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job))
        self.assertIn(nmd.INCONSISTENT_ATOM_ORDER_WARNING, rxn.ts_species.ts_checks['warnings'])

        log_path = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out')
        rxn = ARCReaction(r_species=[ARCSpecies(label='OH', smiles='[OH]', xyz=self.oh_xyz),
                                     ARCSpecies(label='CH4', smiles='C', xyz=self.ch4_xyz)],
                          p_species=[ARCSpecies(label='H2O', smiles='O', xyz=self.h2o_xyz),
                                     ARCSpecies(label='CH3', smiles='[CH3]', xyz=self.ch3_xyz)])
        rxn.ts_species = ARCSpecies(label='TS1', is_ts=True, xyz=parse_geometry(log_file_path=log_path))
        rxn.ts_species.populate_ts_checks()
        self.generic_job.local_path_to_output_file = log_path
        self.assertEqual(tuple(rxn.ts_species.get_xyz()['symbols']),
                         tuple(rxn.get_reactants_xyz(return_format='dict')['symbols']))
        with patch.object(nmd.parser, 'get_normal_mode_displacement', return_value=None):
            self.assertIsNone(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job))
        self.assertIn(nmd.NO_NORMAL_MODES_WARNING, rxn.ts_species.ts_checks['warnings'])

    def test_analyze_ts_nmd_returns_none_when_the_ts_atom_order_differs_from_the_reactants(self):
        """Test that a TS ordered differently to the reactants yields None rather than a confident verdict."""
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        rxn = self.make_ch4_oh_rxn(ts_xyz=self.permuted_ts_1_xyz())
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=0.25)
        self.assertIsNone(valid)
        self.assertFalse(nmd.is_ts_atom_order_consistent_with_reactants(reaction=rxn,
                                                                        ts_xyz=self.permuted_ts_1_xyz()))

    def test_is_ts_atom_order_consistent_with_reactants(self):
        """Test that a TS ordered as the concatenated reactants is reported as consistent."""
        rxn = self.make_ch4_oh_rxn(ts_xyz=self.ts_1_xyz)
        self.assertEqual(rxn.get_reactants_xyz(return_format='dict')['symbols'], self.ts_1_xyz['symbols'])
        self.assertTrue(nmd.is_ts_atom_order_consistent_with_reactants(reaction=rxn, ts_xyz=self.ts_1_xyz))
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=0.25)
        self.assertTrue(valid)

    def test_an_unknown_nmd_verdict_does_not_trigger_a_ts_switch(self):
        """Test that an unknown NMD verdict does not meet the Scheduler condition for switching a TS guess."""
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        rxn = self.make_ch4_oh_rxn(ts_xyz=self.permuted_ts_1_xyz())
        rxn.ts_species.populate_ts_checks()
        check_ts(reaction=rxn, job=self.generic_job, checks=['NMD'])
        self.assertIsNone(rxn.ts_species.ts_checks['NMD'])
        self.assertIsNot(rxn.ts_species.ts_checks['NMD'], False)

    def test_get_ts_xyz_in_normal_mode_frame_uses_the_log_when_the_species_has_no_geometry(self):
        """Test that the parsed geometry is used when the TS species has none to compare it against."""
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        rxn = self.make_ch4_oh_rxn(ts_xyz=self.ts_1_xyz)
        rxn.ts_species = ARCSpecies(label='TS1', is_ts=True)
        self.assertIsNone(rxn.ts_species.get_xyz())
        frame_xyz = nmd.get_ts_xyz_in_normal_mode_frame(reaction=rxn, job=self.generic_job)
        self.assertIsNotNone(frame_xyz)
        self.assertEqual(frame_xyz['symbols'], self.ts_1_xyz['symbols'])
        np.testing.assert_allclose(np.array(frame_xyz['coords']),
                                   np.array(self.ts_1_xyz['coords']), atol=1e-4)
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=0.25)
        self.assertTrue(valid)

    def test_get_ts_xyz_in_normal_mode_frame_falls_back_when_the_log_has_no_geometry(self):
        """Test that a log file with no parsable geometry falls back to the species geometry."""
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq',
                                                                  'ethylamine_freq_terachem_output.out')
        rxn = self.make_ch4_oh_rxn(ts_xyz=self.ts_1_xyz)
        frame_xyz = nmd.get_ts_xyz_in_normal_mode_frame(reaction=rxn, job=self.generic_job)
        self.assertEqual(frame_xyz['symbols'], self.ts_1_xyz['symbols'])
        np.testing.assert_allclose(np.array(frame_xyz['coords']),
                                   np.array(self.ts_1_xyz['coords']), atol=1e-8)

    def test_get_ts_xyz_in_normal_mode_frame_warns_when_the_log_has_no_geometry(self):
        """Test that a log yielding no geometry without raising reports the fallback to the species geometry."""
        log_path = os.path.join(ARC_TESTING_PATH, 'freq', 'ethylamine_freq_terachem_output.out')
        self.generic_job.local_path_to_output_file = log_path
        rxn = self.make_ch4_oh_rxn(ts_xyz=self.ts_1_xyz)
        self.assertIsNone(parse_geometry(log_file_path=log_path))
        with self.assertLogs('arc', level='WARNING') as captured:
            frame_xyz = nmd.get_ts_xyz_in_normal_mode_frame(reaction=rxn, job=self.generic_job)
        self.assertEqual(frame_xyz['symbols'], self.ts_1_xyz['symbols'])
        np.testing.assert_allclose(np.array(frame_xyz['coords']),
                                   np.array(self.ts_1_xyz['coords']), atol=1e-8)
        warning = '\n'.join(captured.output)
        self.assertIn(log_path, warning)
        self.assertIn('TS1', warning)
        self.assertIn('frame of the normal modes', warning)

    def test_get_ts_xyz_in_normal_mode_frame_warns_when_neither_source_has_a_geometry(self):
        """Test that having no geometry to fall back on is reported as such rather than as a fallback."""
        log_path = os.path.join(ARC_TESTING_PATH, 'freq', 'ethylamine_freq_terachem_output.out')
        self.generic_job.local_path_to_output_file = log_path
        rxn = self.make_ch4_oh_rxn(ts_xyz=self.ts_1_xyz)
        rxn.ts_species = ARCSpecies(label='TS1', is_ts=True)
        self.assertIsNone(rxn.ts_species.get_xyz())
        with self.assertLogs('arc', level='WARNING') as captured:
            frame_xyz = nmd.get_ts_xyz_in_normal_mode_frame(reaction=rxn, job=self.generic_job)
        self.assertIsNone(frame_xyz)
        warning = '\n'.join(captured.output)
        self.assertIn(log_path, warning)
        self.assertIn('no coordinates to displace', warning)
        self.assertNotIn('frame of the normal modes', warning)

    def test_get_ts_xyz_in_normal_mode_frame_falls_back_when_parsing_raises(self):
        """Test that a log file whose geometry parser raises falls back to the species geometry."""
        log_path = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        self.generic_job.local_path_to_output_file = log_path
        rxn = self.make_ch4_oh_rxn(ts_xyz=self.ts_1_xyz)
        with self.assertLogs('arc', level='WARNING') as captured, \
                patch('arc.checks.nmd.parser.parse_geometry_in_normal_mode_frame',
                      side_effect=IndexError('list index out of range')):
            frame_xyz = nmd.get_ts_xyz_in_normal_mode_frame(reaction=rxn, job=self.generic_job)
        self.assertEqual(frame_xyz['symbols'], self.ts_1_xyz['symbols'])
        np.testing.assert_allclose(np.array(frame_xyz['coords']),
                                   np.array(self.ts_1_xyz['coords']), atol=1e-8)
        warning = '\n'.join(captured.output)
        self.assertIn(log_path, warning)
        self.assertIn('raised', warning)
        self.assertIn('frame of the normal modes', warning)

    def test_get_ts_xyz_in_normal_mode_frame_uses_the_file_the_modes_are_reported_in(self):
        """Test that an ESS reporting its modes in a sibling file supplies the geometry from that file."""
        xtb_path = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'TS_0')
        self.generic_job.local_path_to_output_file = os.path.join(xtb_path, 'output.out')
        self.assertIsNone(parse_geometry(log_file_path=self.generic_job.local_path_to_output_file))
        g98_xyz = parse_geometry(log_file_path=os.path.join(xtb_path, 'g98.out'))
        shifted_xyz = {'symbols': g98_xyz['symbols'],
                       'isotopes': g98_xyz['isotopes'],
                       'coords': tuple((x + 5.0, y, z) for x, y, z in g98_xyz['coords'])}
        rxn = ARCReaction(r_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C',
                                                xyz=os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'iC3H7.gjf'))],
                          p_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC',
                                                xyz=os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'nC3H7.gjf'))])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=shifted_xyz)
        frame_xyz = nmd.get_ts_xyz_in_normal_mode_frame(reaction=rxn, job=self.generic_job)
        self.assertEqual(frame_xyz['symbols'], g98_xyz['symbols'])
        np.testing.assert_allclose(np.array(frame_xyz['coords']), np.array(g98_xyz['coords']), atol=1e-8)

    def test_analyze_ts_nmd_returns_none_when_no_frequency_is_imaginary(self):
        """Test that a structure with only real frequencies yields None rather than a verdict on its lowest mode."""
        g98_path = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'HO2', 'g98.out')
        rxn = ARCReaction(r_species=[ARCSpecies(label='O2', smiles='[O][O]', multiplicity=3,
                                                xyz='O 0.0 0.0 0.6\nO 0.0 0.0 -0.6'),
                                     ARCSpecies(label='H', smiles='[H]')],
                          p_species=[ARCSpecies(label='HO2', smiles='[O]O', multiplicity=2, xyz=g98_path)])
        rxn.ts_species = ARCSpecies(label='TS_HO2', is_ts=True, xyz=g98_path)
        rxn.ts_species.populate_ts_checks()
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'HO2', 'output.out')
        freqs, _ = parse_normal_mode_displacement(log_file_path=self.generic_job.local_path_to_output_file)
        self.assertGreater(min(freqs), 0)
        self.assertEqual(nmd.get_bond_change_candidates(reaction=rxn), [([(0, 2)], [], [])])
        self.assertIsNone(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job))
        self.assertIn(nmd.NO_IMAGINARY_FREQUENCY_WARNING, rxn.ts_species.ts_checks['warnings'])
        self.assertIsNone(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job))
        self.assertEqual(rxn.ts_species.ts_checks['warnings'].count(nmd.NO_IMAGINARY_FREQUENCY_WARNING), 1)

    def test_analyze_ts_normal_mode_displacement_correct_and_incorrect_data(self):
        """Test the analyze_ts_normal_mode_displacement() function with correct and incorrect TSs for iC3H7 <=> nC3H7."""
        base_path = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7')
        log_file_paths = {'iC3H7': os.path.join(base_path, 'iC3H7.gjf'),
                          'nC3H7': os.path.join(base_path, 'nC3H7.gjf'),
                          'TS1': os.path.join(base_path, 'TS1.log'),  # an iC3H7-like saddle point
                          'TS2': os.path.join(base_path, 'TS2.log'),  # an nC3H7-like saddle point
                          'TS3': os.path.join(base_path, 'TS3.log'),  # the correct TS for iC3H7 <=> nC3H7
                          'TS4': os.path.join(base_path, 'TS4.log'),  # a structure with one H far away
                          'TS5': os.path.join(base_path, 'TS5.log'),  # a TS for a wrong reaction of nC3H7 <=> nC3H7 (shifting sides in a 4 member ring TS)
                          'TS6': os.path.join(base_path, 'TS6.log'),  # a TS for another rxn on this PES: CH3CH=CH2 + H <=> CH3CH=CH + H2
                          'TS7': os.path.join(base_path, 'TS7.log'),  # a strange zwitterion saddle point with 4 H's on one side
        }

        amplitude = 0.25

        rxn = ARCReaction(r_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C', xyz=log_file_paths['iC3H7'])],
                          p_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC', xyz=log_file_paths['nC3H7'])])

        self.generic_job.local_path_to_output_file = log_file_paths['TS1']
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_file_paths['TS1'])
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=amplitude)
        self.assertFalse(valid)

        self.generic_job.local_path_to_output_file = log_file_paths['TS2']
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_file_paths['TS2'])
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=amplitude)
        self.assertFalse(valid)

        self.generic_job.local_path_to_output_file = log_file_paths['TS3']
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_file_paths['TS3'])
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=amplitude)
        self.assertTrue(valid)  # the correct TS

        self.generic_job.local_path_to_output_file = log_file_paths['TS4']
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_file_paths['TS4'])
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=amplitude)
        self.assertFalse(valid)

        self.generic_job.local_path_to_output_file = log_file_paths['TS5']
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_file_paths['TS5'])
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=amplitude)
        self.assertFalse(valid)

        self.generic_job.local_path_to_output_file = log_file_paths['TS6']
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_file_paths['TS6'])
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=amplitude)
        self.assertFalse(valid)

        self.generic_job.local_path_to_output_file = log_file_paths['TS7']
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_file_paths['TS7'])
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=amplitude)
        self.assertFalse(valid)

    def test_analyze_ts_normal_mode_displacement_for_hypervalence_nitrogen(self):
        """Test the analyze_ts_normal_mode_displacement() function for a hypervalence nitrogen."""
        # C2H5NO2 <=> C2H5ONO
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'C2H5NO2__C2H5ONO.out')
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=self.rxn_3,
                                                        job=self.generic_job,
                                                        amplitude=0.25,
                                                        weights=True)
        self.assertTrue(valid)

    def test_analyze_ts_normal_mode_displacement_skips_an_unsupported_ess(self):
        """Test that an ESS ARC cannot parse normal mode displacements from is skipped rather than raising."""
        for file_name in ['CH2O_freq_molpro.out', 'C2H6_freq_QChem.out', 'CH2O_freq_terachem.dat']:
            log_file_path = os.path.join(ARC_TESTING_PATH, 'freq', file_name)
            self.assertEqual(parse_normal_mode_displacement(log_file_path=log_file_path), (None, None))
            self.generic_job.local_path_to_output_file = log_file_path
            valid = nmd.analyze_ts_normal_mode_displacement(reaction=self.rxn_1,
                                                            job=self.generic_job,
                                                            amplitude=0.25)
            self.assertIsNone(valid)

    def test_analyze_ts_normal_mode_displacement_skips_a_log_without_normal_modes(self):
        """Test that a supported ESS log file that holds no normal modes is skipped rather than raising."""
        for file_name in ['orca6_example.out', 'yml_no_freqs.yml']:
            log_file_path = os.path.join(ARC_TESTING_PATH, 'freq', file_name)
            self.assertEqual(parse_normal_mode_displacement(log_file_path=log_file_path), (None, None))
            self.generic_job.local_path_to_output_file = log_file_path
            valid = nmd.analyze_ts_normal_mode_displacement(reaction=self.rxn_1,
                                                            job=self.generic_job,
                                                            amplitude=0.25)
            self.assertIsNone(valid)

    def test_analyze_ts_normal_mode_displacement_reaches_a_verdict_for_an_xtb_log(self):
        """Test that an ESS whose normal mode displacements do parse still reaches a verdict."""
        base_path = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7')
        rxn = ARCReaction(r_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C',
                                                xyz=os.path.join(base_path, 'iC3H7.gjf'))],
                          p_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC',
                                                xyz=os.path.join(base_path, 'nC3H7.gjf'))])
        xtb_path = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'TS_0')
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=os.path.join(xtb_path, 'g98.out'))
        self.generic_job.local_path_to_output_file = os.path.join(xtb_path, 'output.out')
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=0.25)
        self.assertIsInstance(valid, bool)

    def test_the_scheduler_does_not_switch_a_ts_for_an_unsupported_ess(self):
        """Test that a TS is not discarded when its ESS reports no normal mode displacements."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C', xyz=self.ch4_xyz),
                                     ARCSpecies(label='OH', smiles='[OH]', xyz="""O 0.48890387 0.0 0.0
                                                                                 H -0.48890387 0.0 0.0""")],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]', xyz="""C 0.0 0.0 0.0
                                                                                    H 1.06690511 -0.17519582 0.05416493
                                                                                    H -0.68531716 -0.83753536 -0.02808565
                                                                                    H -0.38158795 1.01273118 -0.02607927"""),
                                     ARCSpecies(label='H2O', smiles='O', xyz="""O -0.00032832 0.39781490 0.0
                                                                                H -0.76330345 -0.19953755 0.0
                                                                                H 0.76363177 -0.19827735 0.0""")])
        rxn.index = 0
        rxn.ts_label = 'TS_unsupported_ess'
        rxn.ts_species = ARCSpecies(label='TS_unsupported_ess', is_ts=True, xyz=self.ts_1_xyz)
        rxn.ts_species.rxn_index = 0
        project_directory = tempfile.mkdtemp(prefix='arc_test_nmd_unsupported_ess_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='tmp_nmd_unsupported_ess_project',
                          ess_settings={'gaussian': ['local']},
                          species_list=[rxn.ts_species] + rxn.r_species + rxn.p_species,
                          rxn_list=[rxn],
                          opt_level=Level(repr='b3lyp/6-31g'),
                          freq_level=Level(repr='b3lyp/6-31g'),
                          sp_level=Level(repr='b3lyp/6-31g'),
                          project_directory=project_directory,
                          testing=True,
                          )
        job = job_factory(job_adapter='gaussian',
                          species=[rxn.ts_species],
                          job_type='freq',
                          level=Level(method='b3lyp', basis='6-31g'),
                          project='tmp_nmd_unsupported_ess_project',
                          project_directory=project_directory,
                          )
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out')
        job.job_status = ['done', {'status': 'done', 'keywords': [], 'error': '', 'line': ''}]
        with patch.object(Scheduler, 'switch_ts') as mock_switch_ts:
            freq_ok, switched = sched.post_freq_actions(label='TS_unsupported_ess',
                                                        job=job,
                                                        vibfreqs=[-1200.0, 500.0, 900.0])
        self.assertTrue(freq_ok)
        self.assertFalse(switched)
        self.assertFalse(mock_switch_ts.called)
        self.assertIsNone(sched.species_dict['TS_unsupported_ess'].ts_checks['NMD'])

    def test_translate_all_tuples_simultaneously(self):
        """Test the translate_all_tuples_simultaneously() function."""
        translated_tuples = nmd.translate_all_tuples_simultaneously(list_1=[(0, 1)],
                                                                    list_2=[],
                                                                    list_3=[],
                                                                    equivalences=[])
        self.assertEqual(translated_tuples, [([(0, 1)], [], [])])

        translated_tuples = nmd.translate_all_tuples_simultaneously(list_1=[(0, 1)],
                                                                    list_2=[],
                                                                    list_3=[],
                                                                    equivalences=[[0, 3, 4]])
        self.assertEqual(translated_tuples, [([(0, 1)], [], []), ([(3, 1)], [], []), ([(4, 1)], [], [])])

        translated_tuples = nmd.translate_all_tuples_simultaneously(list_1=[(0, 1)],
                                                                    list_2=[(1, 5)],
                                                                    list_3=[],
                                                                    equivalences=[[1, 2, 3, 4]])
        self.assertEqual(translated_tuples, [([(0, 1)], [(1, 5)], []),
                                             ([(0, 2)], [(2, 5)], []),
                                             ([(0, 3)], [(3, 5)], []),
                                             ([(0, 4)], [(4, 5)], [])])

        translated_tuples = nmd.translate_all_tuples_simultaneously(list_1=[(0, 1)],
                                                                    list_2=[(1, 5)],
                                                                    list_3=[(2, 7)],
                                                                    equivalences=[[1, 2, 3, 4], [5, 6]])
        self.assertEqual(translated_tuples, [([(0, 1)], [(1, 5)], [(1, 7)]),
                                             ([(0, 1)], [(1, 6)], [(1, 7)]),
                                             ([(0, 1)], [(1, 5)], [(2, 7)]),
                                             ([(0, 1)], [(1, 6)], [(2, 7)]),
                                             ([(0, 1)], [(1, 5)], [(3, 7)]),
                                             ([(0, 1)], [(1, 6)], [(3, 7)]),
                                             ([(0, 1)], [(1, 5)], [(4, 7)]),
                                             ([(0, 1)], [(1, 6)], [(4, 7)]),
                                             ([(0, 2)], [(2, 5)], [(1, 7)]),
                                             ([(0, 2)], [(2, 6)], [(1, 7)]),
                                             ([(0, 2)], [(2, 5)], [(2, 7)]),
                                             ([(0, 2)], [(2, 6)], [(2, 7)]),
                                             ([(0, 2)], [(2, 5)], [(3, 7)]),
                                             ([(0, 2)], [(2, 6)], [(3, 7)]),
                                             ([(0, 2)], [(2, 5)], [(4, 7)]),
                                             ([(0, 2)], [(2, 6)], [(4, 7)]),
                                             ([(0, 3)], [(3, 5)], [(1, 7)]),
                                             ([(0, 3)], [(3, 6)], [(1, 7)]),
                                             ([(0, 3)], [(3, 5)], [(2, 7)]),
                                             ([(0, 3)], [(3, 6)], [(2, 7)]),
                                             ([(0, 3)], [(3, 5)], [(3, 7)]),
                                             ([(0, 3)], [(3, 6)], [(3, 7)]),
                                             ([(0, 3)], [(3, 5)], [(4, 7)]),
                                             ([(0, 3)], [(3, 6)], [(4, 7)]),
                                             ([(0, 4)], [(4, 5)], [(1, 7)]),
                                             ([(0, 4)], [(4, 6)], [(1, 7)]),
                                             ([(0, 4)], [(4, 5)], [(2, 7)]),
                                             ([(0, 4)], [(4, 6)], [(2, 7)]),
                                             ([(0, 4)], [(4, 5)], [(3, 7)]),
                                             ([(0, 4)], [(4, 6)], [(3, 7)]),
                                             ([(0, 4)], [(4, 5)], [(4, 7)]),
                                             ([(0, 4)], [(4, 6)], [(4, 7)])])

        translated_tuples = nmd.translate_all_tuples_simultaneously(list_1=[(0, 1), (0, 2)],
                                                                    list_2=[(1, 5)],
                                                                    list_3=[(2, 7)],
                                                                    equivalences=[[1, 2, 3, 4], [5, 6]])
        self.assertEqual(translated_tuples, [([(0, 1), (0, 2)], [(1, 5)], [(2, 7)]),
                                             ([(0, 1), (0, 2)], [(1, 6)], [(2, 7)]),
                                             ([(0, 1), (0, 3)], [(1, 5)], [(3, 7)]),
                                             ([(0, 1), (0, 3)], [(1, 6)], [(3, 7)]),
                                             ([(0, 1), (0, 4)], [(1, 5)], [(4, 7)]),
                                             ([(0, 1), (0, 4)], [(1, 6)], [(4, 7)]),
                                             ([(0, 2), (0, 1)], [(2, 5)], [(1, 7)]),
                                             ([(0, 2), (0, 1)], [(2, 6)], [(1, 7)]),
                                             ([(0, 2), (0, 3)], [(2, 5)], [(3, 7)]),
                                             ([(0, 2), (0, 3)], [(2, 6)], [(3, 7)]),
                                             ([(0, 2), (0, 4)], [(2, 5)], [(4, 7)]),
                                             ([(0, 2), (0, 4)], [(2, 6)], [(4, 7)]),
                                             ([(0, 3), (0, 1)], [(3, 5)], [(1, 7)]),
                                             ([(0, 3), (0, 1)], [(3, 6)], [(1, 7)]),
                                             ([(0, 3), (0, 2)], [(3, 5)], [(2, 7)]),
                                             ([(0, 3), (0, 2)], [(3, 6)], [(2, 7)]),
                                             ([(0, 3), (0, 4)], [(3, 5)], [(4, 7)]),
                                             ([(0, 3), (0, 4)], [(3, 6)], [(4, 7)]),
                                             ([(0, 4), (0, 1)], [(4, 5)], [(1, 7)]),
                                             ([(0, 4), (0, 1)], [(4, 6)], [(1, 7)]),
                                             ([(0, 4), (0, 2)], [(4, 5)], [(2, 7)]),
                                             ([(0, 4), (0, 2)], [(4, 6)], [(2, 7)]),
                                             ([(0, 4), (0, 3)], [(4, 5)], [(3, 7)]),
                                             ([(0, 4), (0, 3)], [(4, 6)], [(3, 7)])])

    def test_create_equivalence_mapping(self):
        """Test the create_equivalence_mapping() function."""
        mapping = nmd.create_equivalence_mapping(equivalences=[[1, 2, 3, 4]])
        self.assertEqual(mapping, {1: [1, 2, 3, 4], 2: [1, 2, 3, 4], 3: [1, 2, 3, 4], 4: [1, 2, 3, 4]})
        mapping = nmd.create_equivalence_mapping(equivalences=[[1, 2, 3, 4], [5, 6]])
        self.assertEqual(mapping, {1: [1, 2, 3, 4],
                                   2: [1, 2, 3, 4],
                                   3: [1, 2, 3, 4],
                                   4: [1, 2, 3, 4],
                                   5: [5, 6],
                                   6: [5, 6]})

    def test_get_weights_from_xyz(self):
        """Test the get_weights_from_xyz() function.

        The weights it returns are applied to the compared bond lengths, not to the normal mode
        displacement, which is Cartesian.
        """
        weights = nmd.get_weights_from_xyz(xyz=self.xyz_1, weights=False)
        np.testing.assert_array_equal(weights, np.array([[1], [1], [1], [1], [1], [1]]))

        weights = nmd.get_weights_from_xyz(xyz=self.xyz_1, weights=True)
        np.testing.assert_almost_equal(weights, self.weights_1)

        weights = nmd.get_weights_from_xyz(xyz=self.ts_2_xyz, weights=True)
        expected_w = np.array([[3.99936428], [3.99936428], [1.00390489], [3.74206815], [3.74206815],
                               [1.00390489], [1.00390489], [1.00390489], [1.00390489]])
        np.testing.assert_almost_equal(weights, expected_w, decimal=7)

        w_array = np.array([[10], [1], [1], [3], [1], [1]])
        weights = nmd.get_weights_from_xyz(xyz=self.xyz_1, weights=w_array)
        np.testing.assert_equal(weights, w_array)

    def test_get_bond_length_changes_baseline_and_std(self):
        """Test the get_bond_length_changes_baseline_and_std() function."""
        weights = nmd.get_weights_from_xyz(xyz=self.ts_2_xyz, weights=False)
        freqs, normal_mode_disp = parse_normal_mode_displacement(log_file_path=self.freq_log_path_2)
        np.testing.assert_array_almost_equal(freqs[0], -1350.1119)
        xyzs = nmd.get_displaced_xyzs(xyz=self.ts_2_xyz,
                                      amplitude=0.25,
                                      normal_mode_disp=normal_mode_disp[0],

                                      )
        baseline, std = nmd.get_bond_length_changes_baseline_and_std(
            non_reactive_bonds=[(0, 1), (1, 2), (4, 7), (4, 8), (3, 6), (3, 4)],
            xyzs=xyzs)
        self.assertAlmostEqual(baseline, 0.0204022, 4)
        self.assertAlmostEqual(std, 0.0254036, 4)

    def test_get_bond_length_in_reaction(self):
        """Test the get_bond_length_in_reaction() function."""
        bond_length = nmd.get_bond_length_in_reaction(bond=(0, 1), xyz=self.rxn_1.r_species[0].get_xyz())
        self.assertAlmostEqual(bond_length, 1.0922, 4)
        bond_length = nmd.get_bond_length_in_reaction(bond=(0, 1), xyz=self.rxn_1.r_species[1].get_xyz())
        self.assertAlmostEqual(bond_length, 0.9778, 4)

    def test_classic_intra_h_migration_through_all_major_functions(self):
        """Test the intermediate stages the nmd module takes for processing the classic intra H migration reaction.

        The reactive bond lengths change by more than an Angstrom while the spectator bonds move by
        about a hundredth of one, so the resulting sigma clears SIGMA_THRESHOLD by over an order of
        magnitude.
        """
        xyz_path = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'TS3.log')
        standard_ts_orientation_xyz = check_xyz_dict(xyz_path)
        freqs, nmd_array = parse_normal_mode_displacement(xyz_path)
        self.assertAlmostEqual(float(freqs[0]), -1927.862, 2)
        self.assertTrue(np.allclose(nmd_array[0], np.array([[0., 0., -0.],
                                                            [-0.04, 0.01, -0.06],
                                                            [-0.02, 0.03, 0.07],
                                                            [-0.01, 0.03, 0.03],
                                                            [0., -0., 0.01],
                                                            [-0.02, -0.02, -0.],
                                                            [0.85, -0.51, -0.06],
                                                            [-0., -0., -0.],
                                                            [-0.02, 0.02, -0.03],
                                                            [-0.03, -0., -0.03]])))
        weights = nmd.get_weights_from_xyz(standard_ts_orientation_xyz)
        self.assertTrue(np.allclose(weights, np.array([[3.46410162],
                                                       [3.46410162],
                                                       [3.46410162],
                                                       [1.00390489],
                                                       [1.00390489],
                                                       [1.00390489],
                                                       [1.00390489],
                                                       [1.00390489],
                                                       [1.00390489],
                                                       [1.00390489]])))
        xyzs = nmd.get_displaced_xyzs(xyz=standard_ts_orientation_xyz,
                                      amplitude=0.50,
                                      normal_mode_disp=nmd_array[0],
                                      )
        base = xyz_to_np_array(standard_ts_orientation_xyz)
        np.testing.assert_allclose(xyz_to_np_array(xyzs[0]), base - 0.50 * nmd_array[0], atol=1e-10)
        np.testing.assert_allclose(xyz_to_np_array(xyzs[1]), base + 0.50 * nmd_array[0], atol=1e-10)
        reactive_bonds = [(1, 6), (2, 6)]
        reactive_bonds_diffs, report = nmd.get_bond_length_changes(bonds=reactive_bonds,
                                                                   xyzs=xyzs,
                                                                   weights=weights,
                                                                   amplitude=0.50,
                                                                   return_none_if_change_is_insignificant=True,
                                                                   considered_reactive=True,
                                                                   )
        self.assertAlmostEqual(reactive_bonds_diffs[0], 1.11199838, places=5)
        self.assertAlmostEqual(reactive_bonds_diffs[1], 1.18227294, places=5)

        rxn = ARCReaction(r_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C',
                                                xyz=os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'iC3H7.gjf'))],
                          p_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC',
                                                xyz=os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'nC3H7.gjf'))])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=xyz_path)
        r_bonds, _ = rxn.get_bonds(r_bonds_only=True)
        non_reactive_bonds = list()
        for bond in r_bonds:
            if bond not in reactive_bonds:
                non_reactive_bonds.append(bond)
        baseline, std = nmd.get_bond_length_changes_baseline_and_std(non_reactive_bonds=non_reactive_bonds,
                                                                     xyzs=xyzs,
                                                                     weights=weights,
                                                                     )
        self.assertAlmostEqual(baseline, 0.0127989, 4)
        self.assertAlmostEqual(std, 0.0090099, 4)
        min_reactive_bond_diff = np.min(reactive_bonds_diffs)
        sigma = (min_reactive_bond_diff - baseline) / std
        self.assertGreater(float(sigma), 10 * nmd.SIGMA_THRESHOLD)

    def test_get_displaced_xyzs(self):
        """Test the get_displaced_xyzs() function."""
        xyzs = nmd.get_displaced_xyzs(xyz=self.xyz_1,
                                      amplitude=0.25,
                                      normal_mode_disp=self.nmd_1,
                                      )
        base = xyz_to_np_array(self.xyz_1)
        np.testing.assert_allclose(xyz_to_np_array(xyzs[0]), base - 0.25 * self.nmd_1, atol=1e-10)
        np.testing.assert_allclose(xyz_to_np_array(xyzs[1]), base + 0.25 * self.nmd_1, atol=1e-10)

        normal_mode_disp = np.array([[-0.06, 0.04, 0.01], [-0., -0.03, -0.01], [0.08, 0., 0.02],
                                     [-0.02, 0.04, -0.02], [-0., -0.03, 0.01], [0.14, -0.05, 0.06],
                                     [0.04, -0.07, 0.01], [0.96, -0.16, 0.02], [0.04, -0.06, -0.01]])
        xyzs = nmd.get_displaced_xyzs(xyz=self.ts_2_xyz,
                                      amplitude=0.3,
                                      normal_mode_disp=normal_mode_disp,
                                      )
        expected_xyzs = ({'symbols': ('O', 'O', 'H', 'N', 'N', 'H', 'H', 'H', 'H'),
                          'isotopes': (16, 16, 1, 14, 14, 1, 1, 1, 1),
                          'coords': ((-1.257006, -0.668458, -0.220271), (-1.463976, 0.65901, 0.247741),
                                     (-1.263724, 1.193859, -0.530436), (1.462296, 0.575219, -0.113103),
                                     (1.134258, -0.740491, 0.078665), (1.9110719999999999, 0.730591, -1.010228),
                                     (1.914641, 1.061462, 0.650661), (-0.29245499999999996, -0.800273, -0.189117),
                                     (1.130454, -0.896148, 1.0914249999999999))},
                         {'symbols': ('O', 'O', 'H', 'N', 'N', 'H', 'H', 'H', 'H'),
                          'isotopes': (16, 16, 1, 14, 14, 1, 1, 1, 1),
                          'coords': ((-1.293006, -0.644458, -0.214271), (-1.463976, 0.64101, 0.24174099999999998),
                                     (-1.215724, 1.193859, -0.518436), (1.450296, 0.5992190000000001, -0.125103),
                                     (1.134258, -0.758491, 0.084665), (1.995072, 0.700591, -0.974228),
                                     (1.938641, 1.019462, 0.656661), (0.283545, -0.8962730000000001, -0.177117),
                                     (1.154454, -0.932148, 1.085425))})
        self.assertEqual(xyzs[0], expected_xyzs[0])
        self.assertEqual(xyzs[1], expected_xyzs[1])

    def test_shipped_amplitude_separates_the_correct_ts_from_wrong_saddle_points(self):
        """Test that the shipped amplitude accepts the correct C3H7 TS and rejects wrong saddle points.

        The amplitude sets the size of the probe step, and the reactive bond change is compared against
        a fixed fraction of the bond length, so too small a step reports a real reactive mode as
        insignificant and too large a step admits saddle points that are not the reaction's TS.
        """
        base_path = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7')
        rxn = ARCReaction(r_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C',
                                                xyz=os.path.join(base_path, 'iC3H7.gjf'))],
                          p_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC',
                                                xyz=os.path.join(base_path, 'nC3H7.gjf'))])
        for label, expected in [('TS3', True), ('TS4', False), ('TS7', False)]:
            log_path = os.path.join(base_path, f'{label}.log')
            self.generic_job.local_path_to_output_file = log_path
            rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
            valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn,
                                                            job=self.generic_job,
                                                            amplitude=nmd.DEFAULT_AMPLITUDE)
            self.assertEqual(valid, expected, msg=f'{label} at amplitude {nmd.DEFAULT_AMPLITUDE}')

    def test_the_shipped_amplitudes_sit_inside_the_band_that_separates_these_structures(self):
        """Test that every default amplitude lies inside (0.5, 1.5), and that the C3H7 verdicts hold across it.

        C3H7 TS3 is accepted and the wrong saddles TS4 and TS7 are rejected at 0.5, at the default list,
        and at 1.5.
        """
        base_path = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7')
        rxn = ARCReaction(r_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C',
                                                xyz=os.path.join(base_path, 'iC3H7.gjf'))],
                          p_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC',
                                                xyz=os.path.join(base_path, 'nC3H7.gjf'))])
        band = (0.5, 1.5)
        self.assertGreater(min(nmd.DEFAULT_AMPLITUDE), band[0])
        self.assertLess(max(nmd.DEFAULT_AMPLITUDE), band[1])
        for amplitude in [band[0], nmd.DEFAULT_AMPLITUDE, band[1]]:
            for label, expected in [('TS3', True), ('TS4', False), ('TS7', False)]:
                log_path = os.path.join(base_path, f'{label}.log')
                self.generic_job.local_path_to_output_file = log_path
                rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
                valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn,
                                                                job=self.generic_job,
                                                                amplitude=amplitude)
                self.assertEqual(valid, expected, msg=f'{label} at amplitude {amplitude}')

    def test_an_explicit_amplitude_reaches_the_displacement_unscaled(self):
        """Test that an explicit amplitude is used as given, and the wrong C3H7 saddles keep their verdict at it.

        C3H7 TS4 and TS7 are saddle points of a different reaction. At the explicit amplitude 1.5 they are
        rejected, and only 1.5 is used to displace the TS, so a default list never widens an explicit request.
        """
        base_path = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7')
        rxn = ARCReaction(r_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C',
                                                xyz=os.path.join(base_path, 'iC3H7.gjf'))],
                          p_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC',
                                                xyz=os.path.join(base_path, 'nC3H7.gjf'))])
        for label in ['TS4', 'TS7']:
            log_path = os.path.join(base_path, f'{label}.log')
            self.generic_job.local_path_to_output_file = log_path
            rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
            with patch('arc.checks.nmd.get_displaced_xyzs', wraps=nmd.get_displaced_xyzs) as displace:
                valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn,
                                                                job=self.generic_job,
                                                                amplitude=1.5)
            self.assertIs(valid, False, msg=f'{label} at the explicit amplitude 1.5')
            self.assertEqual({call.kwargs['amplitude'] for call in displace.call_args_list}, {1.5})

    def test_the_default_amplitudes_try_0_9_first_and_pass_on_it(self):
        """Test that the default amplitudes start with 0.9 and that a pass at 0.9 alone passes the check.

        The per-amplitude check is mocked to pass only at 0.9, so the result is True only when 0.9 is
        tried and a pass at any one amplitude passes the TS.
        """
        rxn = self.get_c2h5cl_hcl_elimination_reaction()
        log_path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C2H5Cl_HCl_elimination.log')
        self.generic_job.local_path_to_output_file = log_path
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
        with patch('arc.checks.nmd.is_nmd_correct_for_any_mapping',
                   side_effect=lambda **kwargs: kwargs['amplitude'] == 0.9) as check:
            valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job)
        self.assertIs(valid, True)
        self.assertEqual(check.call_args_list[0].kwargs['amplitude'], 0.9)

    def test_the_default_amplitudes_accept_the_irc_verified_c2h5cl_hcl_elimination_saddle(self):
        """Test that the default amplitudes accept the IRC-verified four-center saddle of C2H5Cl <=> C2H4 + HCl.

        The saddle (-1703 cm^-1) has a C-Cl bond that is already long at the TS, so it changes by 4.55% at
        amplitude 0.9, below the 5% reactive-bond gate. An IRC with optimized ends connects it to C2H5Cl and
        to C2H4 + HCl.
        """
        rxn = self.get_c2h5cl_hcl_elimination_reaction()
        log_path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C2H5Cl_HCl_elimination.log')
        self.generic_job.local_path_to_output_file = log_path
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
        self.assertTrue(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job))

    def test_the_imaginary_mode_of_a_file_that_holds_the_vibrations_only(self):
        """Test that the check takes the reactive mode of a file written by ``numpy_vibrational_analysis()``.

        The Hessian is the one of the IRC-verified saddle of C2H5Cl <=> C2H4 + HCl. The other rows of the file
        are the control: with the modes shifted by one row, the same check does not pass.
        """
        log = GaussianParser(os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C2H5Cl_HCl_elimination.log'))
        xyz, _ = log.parse_cartesian_hessian_geometry()
        size = 3 * len(xyz['symbols'])
        hessian = np.zeros((size, size))
        hessian[np.tril_indices(size)] = log.parse_cartesian_hessian_lower_triangle()
        hessian = (hessian + np.tril(hessian, -1).T) * HARTREE_TO_EV / bohr_to_angstrom ** 2
        content = dict(numpy_vibrational_analysis(Atoms(xyz['symbols']).get_masses(), hessian, np.array(xyz['coords'])), xyz=xyz)
        self.assertEqual(len(content['freqs']), size - 6)
        self.assertAlmostEqual(content['freqs'][0], -1703, delta=1)
        self.assertGreater(content['freqs'][1], 0)

        scratch_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        path = os.path.join(scratch_dir, 'output.yml')
        self.addCleanup(setattr, self.generic_job, 'local_path_to_output_file', self.generic_job.local_path_to_output_file)
        self.generic_job.local_path_to_output_file = path
        rxn = self.get_c2h5cl_hcl_elimination_reaction()
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=xyz)
        for modes, passes in ((content['modes'], True), (content['modes'][1:] + content['modes'][:1], False)):
            save_yaml_file(path=path, content=dict(content, modes=modes))
            self.assertIs(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job), passes)

    def test_the_default_amplitudes_reject_the_second_c2h5cl_saddle_whose_reactive_c_cl_bond_is_already_broken(self):
        """Test that the default amplitudes reject a higher, weak saddle of C2H5Cl <=> C2H4 + HCl.

        This saddle lies about 94 kJ/mol above the four-center saddle, and its reactive C-Cl bond is already
        2.96 A long at the TS. Its normal mode changes that bond by too little for the default amplitudes,
        and it passes only at an amplitude of 1.2 or more.
        """
        rxn = self.get_c2h5cl_hcl_elimination_reaction()
        log_path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C2H5Cl_HCl_elimination_second_saddle.log')
        self.generic_job.local_path_to_output_file = log_path
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
        self.assertIs(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job), False)
        self.assertIs(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=1.2),
                      True)

    def test_the_default_amplitudes_reject_a_heptadiene_saddle_whose_irc_reaches_methylcyclohexene(self):
        """Test that the default amplitudes reject a saddle point that belongs to a different reaction.

        The reaction is hepta-1,6-diene <=> C3H6 + butadiene, but the IRC of this saddle point connects
        hepta-1,6-diene to 4-methylcyclohexene. It is a wrong TS and is rejected at every amplitude up to 2.5,
        so it does not bound the amplitude from above.
        """
        rxn = self.get_heptadiene_retro_ene_reaction()
        log_path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_heptadiene_wrong_saddle_to_methylcyclohexene.log')
        self.generic_job.local_path_to_output_file = log_path
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
        self.assertIs(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job), False)

    @staticmethod
    def get_c2h5cl_hcl_elimination_reaction() -> ARCReaction:
        """
        Build the C2H5Cl <=> C2H4 + HCl reaction with optimized reactant and product geometries.

        Returns:
            ARCReaction: The reaction, without a TS species.
        """
        c2h5cl_xyz = """C      -1.60806700   -0.35450900    0.00000700
C      -0.47885600    0.65358100    0.00000600
Cl      1.13159900   -0.15086600   -0.00000100
H      -1.56320100   -0.99682200    0.89093200
H      -2.57517400    0.17202800    0.00032400
H      -1.56358800   -0.99632000   -0.89130300
H      -0.50684300    1.29572900    0.89010200
H      -0.50684000    1.29568100   -0.89012500"""
        c2h4_xyz = """C       0.00000000    0.00000000    0.66496000
C       0.00000000    0.00000000   -0.66496000
H       0.00000000    0.93095500    1.23885200
H      -0.00000000   -0.93095500    1.23885200
H       0.00000000    0.93095500   -1.23885200
H      -0.00000000   -0.93095500   -1.23885200"""
        hcl_xyz = """Cl      0.00000000    0.00000000    0.07138300
H       0.00000000    0.00000000   -1.21350700"""
        return ARCReaction(r_species=[ARCSpecies(label='C2H5Cl', smiles='CCCl', xyz=c2h5cl_xyz)],
                           p_species=[ARCSpecies(label='C2H4', smiles='C=C', xyz=c2h4_xyz),
                                      ARCSpecies(label='HCl', smiles='Cl', xyz=hcl_xyz)])

    @staticmethod
    def get_heptadiene_retro_ene_reaction() -> ARCReaction:
        """
        Build the hepta-1,6-diene <=> C3H6 + butadiene reaction with optimized reactant and product geometries.

        Returns:
            ARCReaction: The reaction, without a TS species.
        """
        heptadiene_xyz = """C       3.34521400   -0.39769500   -0.26251900
C       2.23557200   -0.23075200    0.45652800
C       0.83446300   -0.30149200   -0.07462500
C       0.06776200    1.01341000    0.09528800
C      -1.38053500    0.94560800   -0.40554300
C      -2.23814900    0.00086200    0.38561400
C      -2.86030600   -1.07342000   -0.09939800
H       4.33716200   -0.32639700    0.19061200
H       3.30239100   -0.61721700   -1.33442300
H       2.32916700   -0.00892500    1.52787500
H       0.28593800   -1.10398400    0.44958900
H       0.85203600   -0.58348900   -1.14109700
H       0.60115100    1.81402000   -0.44272200
H       0.07259000    1.30643800    1.16053000
H      -1.39345200    0.65698900   -1.47013100
H      -1.81847600    1.95703800   -0.34804200
H      -2.33649600    0.23048800    1.45504100
H      -2.78707400   -1.34484100   -1.15762500
H      -3.46906900   -1.71924300    0.53832300"""
        c3h6_xyz = """C       1.28228000   -0.22047500    0.00000000
C       0.13224000    0.45288700   -0.00000000
C      -1.23350000   -0.16258800    0.00000000
H       1.30396600   -1.31497300   -0.00000000
H       2.24557000    0.29531800    0.00000000
H       0.16627600    1.54928300    0.00000000
H      -1.80903100    0.15633100    0.88389100
H      -1.80903100    0.15633300   -0.88389000
H      -1.18387300   -1.26123700   -0.00000100"""
        butadiene_xyz = """C       0.60502200    1.74848200   -0.00000000
C       0.60502200    0.41084800   -0.00000000
C      -0.60502200   -0.41084800    0.00000000
C      -0.60502200   -1.74848200   -0.00000000
H      -0.33017200    2.31698300   -0.00000000
H       1.53553200    2.32029300   -0.00000000
H       1.55999700   -0.12791800   -0.00000000
H      -1.55999700    0.12791800    0.00000000
H      -1.53553200   -2.32029300   -0.00000000
H       0.33017200   -2.31698300   -0.00000000"""
        return ARCReaction(r_species=[ARCSpecies(label='hepta16diene', smiles='C=CCCCC=C', xyz=heptadiene_xyz)],
                           p_species=[ARCSpecies(label='C3H6', smiles='C=CC', xyz=c3h6_xyz),
                                      ARCSpecies(label='butadiene', smiles='C=CC=C', xyz=butadiene_xyz)])

    def test_the_shipped_amplitude_accepts_saddle_points_of_third_row_reaction_coordinates(self):
        """Test that the shipped amplitude accepts an S-H abstraction and a Cl abstraction TS.

        Both saddle points are accepted across a band of amplitudes that contains the shipped one,
        and both are rejected below that band.
        """
        base_path = os.path.join(ARC_TESTING_PATH, 'freq')
        s_rxn = ARCReaction(r_species=[ARCSpecies(label='CH3SH', smiles='CS',
                                                  xyz=os.path.join(base_path, 'CH3SH.gjf')),
                                       ARCSpecies(label='OH', smiles='[OH]',
                                                  xyz=os.path.join(base_path, 'OH.gjf'))],
                            p_species=[ARCSpecies(label='CH3S', smiles='C[S]'),
                                       ARCSpecies(label='H2O', smiles='O')])
        cl_rxn = ARCReaction(r_species=[ARCSpecies(label='CH3Cl', smiles='CCl',
                                                   xyz=os.path.join(base_path, 'CH3Cl.gjf')),
                                        ARCSpecies(label='H', smiles='[H]')],
                             p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                        ARCSpecies(label='HCl', smiles='Cl')])
        cl_rxn.product_dicts = cl_rxn.get_product_dicts(rmg_family_set=['Cl_Abstraction'])
        cl_rxn.family, cl_rxn.family_own_reverse = cl_rxn.determine_family(rmg_family_set=['Cl_Abstraction'])
        self.assertEqual(s_rxn.family, 'H_Abstraction')
        self.assertEqual(cl_rxn.family, 'Cl_Abstraction')

        band, below_band = (0.3, 3.0), 0.1
        self.assertGreater(min(nmd.DEFAULT_AMPLITUDE), band[0])
        self.assertLess(max(nmd.DEFAULT_AMPLITUDE), band[1])
        for label, rxn, log_name in [('CH3SH + OH', s_rxn, 'TS_CH3SH_OH.log'),
                                     ('CH3Cl + H', cl_rxn, 'TS_CH3Cl_H.log')]:
            log_path = os.path.join(base_path, log_name)
            self.generic_job.local_path_to_output_file = log_path
            rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
            for amplitude, expected in [(below_band, False), (band[0], True),
                                        (nmd.DEFAULT_AMPLITUDE, True), (band[1], True)]:
                valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn,
                                                                job=self.generic_job,
                                                                amplitude=amplitude)
                self.assertEqual(valid, expected, msg=f'{label} at amplitude {amplitude}')

    def test_get_displaced_xyzs_conserves_the_center_of_mass(self):
        """Test that get_displaced_xyzs() does not translate the center of mass of a real TS."""
        freq_log = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        freqs, normal_mode_disp = parse_normal_mode_displacement(log_file_path=freq_log)
        self.assertLess(freqs[0], 0)
        xyz = parse_geometry(log_file_path=freq_log)
        masses = np.array([get_element_mass(symbol)[0] for symbol in xyz['symbols']]).reshape(-1, 1)

        def center_of_mass(coords):
            return (masses * coords).sum(axis=0) / masses.sum()

        xyzs = nmd.get_displaced_xyzs(xyz=xyz, amplitude=0.25, normal_mode_disp=normal_mode_disp[0])
        com_0 = center_of_mass(xyz_to_np_array(xyz))
        for displaced in xyzs:
            shift = get_vector_length(center_of_mass(xyz_to_np_array(displaced)) - com_0)
            self.assertLess(shift, 5e-3)

    def test_get_displaced_xyzs_moves_heavy_atoms_less_than_hydrogens(self):
        """Test that get_displaced_xyzs() reproduces the per-atom amplitudes of an H-transfer mode."""
        freq_log = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        freqs, normal_mode_disp = parse_normal_mode_displacement(log_file_path=freq_log)
        xyz = parse_geometry(log_file_path=freq_log)
        xyzs = nmd.get_displaced_xyzs(xyz=xyz, amplitude=0.25, normal_mode_disp=normal_mode_disp[0])
        shifts = [get_vector_length(v) for v in xyz_to_np_array(xyzs[1]) - xyz_to_np_array(xyz)]
        symbols = xyz['symbols']
        carbon_index = symbols.index('C')
        carbon_shift = shifts[carbon_index]
        max_h_shift = max(shift for shift, symbol in zip(shifts, symbols) if symbol == 'H')
        self.assertLess(carbon_shift, max_h_shift)
        self.assertAlmostEqual(carbon_shift, 0.25 * get_vector_length(normal_mode_disp[0][carbon_index]), places=10)

    def test_find_equivalent_atoms(self):
        """Test the find_equivalent_atoms() function."""
        r_eq_atoms, p_eq_atoms = nmd.find_equivalent_atoms(reaction=self.rxn_1, reactant_only=False)
        self.assertEqual(r_eq_atoms, [[1, 2, 3, 4]])
        self.assertEqual(p_eq_atoms, [[2, 3, 4], [6, 1]])

        r_eq_atoms, p_eq_atoms = nmd.find_equivalent_atoms(reaction=self.rxn_1, reactant_only=True)
        self.assertEqual(r_eq_atoms, [[1, 2, 3, 4]])
        self.assertEqual(p_eq_atoms, [])

        r_eq_atoms, _ = nmd.find_equivalent_atoms(reaction=self.rxn_2, reactant_only=True)
        self.assertEqual(r_eq_atoms, [[3, 4], [5, 6, 7, 8]])

    def test_identify_equivalent_atoms_in_molecule(self):
        """Test the identify_equivalent_atoms_in_molecule() function."""
        equivalent_atoms = nmd.identify_equivalent_atoms_in_molecule(molecule=Molecule(smiles='C'))
        self.assertEqual(equivalent_atoms, [[1, 2, 3, 4]])

        equivalent_atoms = nmd.identify_equivalent_atoms_in_molecule(molecule=Molecule(smiles='OO'))
        self.assertEqual(equivalent_atoms, [[0, 1], [2, 3]])

        equivalent_atoms = nmd.identify_equivalent_atoms_in_molecule(molecule=Molecule(smiles='CC'))
        self.assertEqual(equivalent_atoms, [[0, 1], [2, 3, 4, 5, 6, 7]])

        equivalent_atoms = nmd.identify_equivalent_atoms_in_molecule(molecule=Molecule(smiles='NCC(CN)CN'))
        self.assertEqual(equivalent_atoms, [[0, 4, 6], [1, 3, 5], [7, 8, 14, 15, 18, 19], [9, 10, 12, 13, 16, 17]])

        equivalent_atoms = nmd.identify_equivalent_atoms_in_molecule(molecule=Molecule(smiles='OO'), atom_map=[3, 2, 1, 0])
        self.assertEqual(equivalent_atoms, [[3, 2], [1, 0]])

    def test_fingerprint_atom(self):
        """Test the fingerprint_atom() function."""
        fp = nmd.fingerprint_atom(atom_index=0, molecule=Molecule(smiles='[H]'))
        self.assertEqual(fp, [1])

        fp = nmd.fingerprint_atom(atom_index=0, molecule=Molecule(smiles='[H][H]'))
        self.assertEqual(fp, [1, [1]])

        fp = nmd.fingerprint_atom(atom_index=0, molecule=ARCSpecies(label='CH4', smiles='C', xyz=self.ch4_xyz).mol)
        self.assertEqual(fp, [6, [1], [1], [1], [1]])

        fp = nmd.fingerprint_atom(atom_index=1, molecule=ARCSpecies(label='CH4', smiles='C', xyz=self.ch4_xyz).mol)
        self.assertEqual(fp, [1, [6, [1], [1], [1]]])

        fp = nmd.fingerprint_atom(atom_index=0, molecule=ARCSpecies(label='H2O2', smiles='OO', xyz=self.h2o2_xyz).mol)
        self.assertEqual(fp, [8, [1], [8, [1]]])

        fp = nmd.fingerprint_atom(atom_index=0, molecule=Molecule(smiles='CCCCCCCCCCCC'))
        self.assertEqual(fp, [6, [1], [1], [1], [6, [1], [1], [6, [1], [1], [6]]]])

        fp = nmd.fingerprint_atom(atom_index=1, molecule=Molecule(smiles='CCCCCCCCCCCC'))
        self.assertEqual(fp, [6, [1], [1], [6, [1], [1], [1]], [6, [1], [1], [6, [1], [1], [6]]]])

        fp = nmd.fingerprint_atom(atom_index=15, molecule=Molecule(smiles='CCCCCCCCCCCC'))
        self.assertEqual(fp, [1, [6, [1], [6, [1], [1], [1]], [6, [1], [1], [6]]]])

        c2h5no2_xyz = """O                  0.62193295    1.59121319   -0.58381518
                         N                  0.43574593    0.41740669    0.07732982
                         O                  1.34135576   -0.35713755    0.18815532
                         C                 -0.87783860    0.10001361    0.65582554
                         C                 -1.73002357   -0.64880063   -0.38564362
                         H                 -1.37248469    1.00642547    0.93625873
                         H                 -0.74723653   -0.51714586    1.52009245
                         H                 -1.23537748   -1.55521250   -0.66607681
                         H                 -2.68617014   -0.87982825    0.03543830
                         H                 -1.86062564   -0.03164117   -1.24991054"""
        c2h5no2_mol = ARCSpecies(label='S', smiles='CC[N+](=O)[O-]', xyz=c2h5no2_xyz).mol
        fp = nmd.fingerprint_atom(atom_index=0, molecule=c2h5no2_mol)
        self.assertEqual(fp, [8, [7, [6, [1], [1], [6]], [8]]])
        fp = nmd.fingerprint_atom(atom_index=2, molecule=c2h5no2_mol)
        self.assertEqual(fp, [8, [7, [6, [1], [1], [6]], [8]]])
        fp = nmd.fingerprint_atom(atom_index=2, molecule=c2h5no2_mol, depth=0)
        self.assertEqual(fp, [8])
        fp = nmd.fingerprint_atom(atom_index=2, molecule=c2h5no2_mol, depth=1)
        self.assertEqual(fp, [8, [7]])
        fp = nmd.fingerprint_atom(atom_index=2, molecule=c2h5no2_mol, depth=5)
        self.assertEqual(fp, [8, [7, [6, [1], [1], [6, [1], [1], [1]]], [8]]])

    def test_check_bond_directionality_valid_h_abstraction(self):
        """Test check_bond_directionality() with a real H-abstraction TS (CH4 + OH -> CH3 + H2O)."""
        freq_log = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        freqs, normal_mode_disp = parse_normal_mode_displacement(log_file_path=freq_log)
        weights = nmd.get_weights_from_xyz(xyz=self.ts_1_xyz, weights=True)
        xyzs = nmd.get_displaced_xyzs(xyz=self.ts_1_xyz, amplitude=0.25,
                                       normal_mode_disp=normal_mode_disp[0])
        formed_bonds, broken_bonds = self.rxn_1.get_formed_and_broken_bonds()
        # Valid TS: formed and broken bonds move in opposite directions
        self.assertTrue(nmd.check_bond_directionality(
            formed_bonds=formed_bonds, broken_bonds=broken_bonds, xyzs=xyzs))
        # Swapping xyzs reverses all signs but keeps them opposite -> still valid
        self.assertTrue(nmd.check_bond_directionality(
            formed_bonds=formed_bonds, broken_bonds=broken_bonds, xyzs=(xyzs[1], xyzs[0])))

    def test_check_bond_directionality_invalid_same_sign(self):
        """Test check_bond_directionality() fails when formed and broken bonds move in the same direction."""
        freq_log = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        freqs, normal_mode_disp = parse_normal_mode_displacement(log_file_path=freq_log)
        weights = nmd.get_weights_from_xyz(xyz=self.ts_1_xyz, weights=True)
        xyzs = nmd.get_displaced_xyzs(xyz=self.ts_1_xyz, amplitude=0.25,
                                       normal_mode_disp=normal_mode_disp[0])
        formed_bonds, broken_bonds = self.rxn_1.get_formed_and_broken_bonds()
        # Trick: swap formed and broken labels so they now have the same sign
        # (what was a "formed" bond with positive delta is now labeled "broken" -> both positive)
        self.assertFalse(nmd.check_bond_directionality(
            formed_bonds=formed_bonds, broken_bonds=formed_bonds, xyzs=xyzs))

    def test_check_bond_directionality_edge_cases(self):
        """Test check_bond_directionality() edge cases."""
        freq_log = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        freqs, normal_mode_disp = parse_normal_mode_displacement(log_file_path=freq_log)
        weights = nmd.get_weights_from_xyz(xyz=self.ts_1_xyz, weights=True)
        xyzs = nmd.get_displaced_xyzs(xyz=self.ts_1_xyz, amplitude=0.25,
                                       normal_mode_disp=normal_mode_disp[0])
        formed_bonds, broken_bonds = self.rxn_1.get_formed_and_broken_bonds()
        # Empty bonds -> True (no check needed)
        self.assertTrue(nmd.check_bond_directionality(
            formed_bonds=[], broken_bonds=[], xyzs=xyzs))
        # Only formed bonds -> True (internal consistency only)
        self.assertTrue(nmd.check_bond_directionality(
            formed_bonds=formed_bonds, broken_bonds=[], xyzs=xyzs))
        # Only broken bonds -> True (internal consistency only)
        self.assertTrue(nmd.check_bond_directionality(
            formed_bonds=[], broken_bonds=broken_bonds, xyzs=xyzs))
        # Large min_delta that excludes all bonds -> True (nothing significant to check)
        self.assertTrue(nmd.check_bond_directionality(
            formed_bonds=formed_bonds, broken_bonds=broken_bonds, xyzs=xyzs,
            min_delta=1e6))

    def test_check_bond_directionality_h_migration(self):
        """Test check_bond_directionality() with a real intra-H-migration TS (iC3H7 -> nC3H7)."""
        xyz_path = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'TS3.log')
        standard_ts_orientation_xyz = check_xyz_dict(xyz_path)
        freqs, nmd_array = parse_normal_mode_displacement(xyz_path)
        weights = nmd.get_weights_from_xyz(standard_ts_orientation_xyz)
        xyzs = nmd.get_displaced_xyzs(xyz=standard_ts_orientation_xyz, amplitude=0.25,
                                       normal_mode_disp=nmd_array[0])
        rxn = ARCReaction(r_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C',
                                                xyz=os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'iC3H7.gjf'))],
                          p_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC',
                                                xyz=os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'nC3H7.gjf'))])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=xyz_path)
        formed_bonds, broken_bonds = rxn.get_formed_and_broken_bonds()
        self.assertTrue(nmd.check_bond_directionality(
            formed_bonds=formed_bonds, broken_bonds=broken_bonds, xyzs=xyzs))

    def test_baseline_and_std_uses_median_and_mad(self):
        """Test that get_bond_length_changes_baseline_and_std() uses median + MAD*1.4826."""
        # Construct synthetic displaced xyzs with known bond length differences
        # Use the existing HO2+N2H4 data and verify the computation is median-based
        weights = nmd.get_weights_from_xyz(xyz=self.ts_2_xyz, weights=False)
        freqs, normal_mode_disp = parse_normal_mode_displacement(log_file_path=self.freq_log_path_2)
        xyzs = nmd.get_displaced_xyzs(xyz=self.ts_2_xyz, amplitude=0.25,
                                       normal_mode_disp=normal_mode_disp[0])
        # Get the raw diffs for the non-reactive bonds
        non_reactive_bonds = [(0, 1), (1, 2), (4, 7), (4, 8), (3, 6), (3, 4)]
        diffs, _ = nmd.get_bond_length_changes(bonds=non_reactive_bonds, xyzs=xyzs, weights=None)
        # Manually compute expected median and MAD
        expected_baseline = float(np.median(diffs))
        expected_mad = float(np.median(np.abs(diffs - expected_baseline)))
        expected_std = expected_mad * 1.4826
        baseline, std = nmd.get_bond_length_changes_baseline_and_std(
            non_reactive_bonds=non_reactive_bonds, xyzs=xyzs)
        self.assertAlmostEqual(baseline, expected_baseline, 10)
        self.assertAlmostEqual(std, expected_std, 10)

    def test_baseline_and_std_empty_bonds(self):
        """Test that get_bond_length_changes_baseline_and_std() returns None for empty bonds."""
        weights = nmd.get_weights_from_xyz(xyz=self.ts_2_xyz, weights=False)
        freqs, normal_mode_disp = parse_normal_mode_displacement(log_file_path=self.freq_log_path_2)
        xyzs = nmd.get_displaced_xyzs(xyz=self.ts_2_xyz, amplitude=0.25,
                                       normal_mode_disp=normal_mode_disp[0])
        baseline, std = nmd.get_bond_length_changes_baseline_and_std(
            non_reactive_bonds=[], xyzs=xyzs)
        self.assertIsNone(baseline)
        self.assertIsNone(std)

    def test_module_constants(self):
        """Test that the NMD module-level constants are properly defined."""
        self.assertEqual(nmd.SIGMA_THRESHOLD, 3.0)
        self.assertEqual(nmd.STD_FLOOR, 1e-4)
        self.assertEqual(nmd.DIRECTIONALITY_MIN_DELTA, 0.005)

    def test_sigma_threshold_separates_correct_from_incorrect_ts(self):
        """Test that the 3.0 sigma threshold correctly separates valid and invalid TSs for iC3H7 <=> nC3H7."""
        base_path = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7')
        rxn = ARCReaction(r_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C',
                                                xyz=os.path.join(base_path, 'iC3H7.gjf'))],
                          p_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC',
                                                xyz=os.path.join(base_path, 'nC3H7.gjf'))])
        # Correct TS (TS3): sigma should be well above SIGMA_THRESHOLD
        self.generic_job.local_path_to_output_file = os.path.join(base_path, 'TS3.log')
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=os.path.join(base_path, 'TS3.log'))
        self.assertTrue(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=0.25))
        # Wrong TS (TS1, iC3H7-like saddle point): should fail
        self.generic_job.local_path_to_output_file = os.path.join(base_path, 'TS1.log')
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=os.path.join(base_path, 'TS1.log'))
        self.assertFalse(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=0.25))

    def test_isomerization_uses_changed_bonds_as_primary(self):
        """Test that the NMD check handles isomerization (only changed-order bonds) via the C2H5NO2 <=> C2H5ONO case."""
        # This reaction has formed and broken bonds too, but tests the full pipeline including changed bonds
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'composite', 'C2H5NO2__C2H5ONO.out')
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=self.rxn_3,
                                                        job=self.generic_job,
                                                        amplitude=0.25,
                                                        weights=True)
        self.assertTrue(valid)

    def test_analyze_ts_nmd_urea_rad_furazan(self):
        """Test the NMD check for NC(=O)[NH] + N=C1ON=NO1 <=> NC(=O)N + [N]=C1ON=NO1 (H abstraction by furazan oxide)."""
        rxn = ARCReaction(
            r_species=[ARCSpecies(label='urea_rad', smiles='NC(=O)[NH]'),
                       ARCSpecies(label='furazan_ox', smiles='N=C1ON=NO1')],
            p_species=[ARCSpecies(label='urea_ene', smiles='NC(=O)N'),
                       ARCSpecies(label='furazan_ox_rad', smiles='[N]=C1ON=NO1')])
        rxn.ts_species = ARCSpecies(label='TS_1', is_ts=True, xyz=check_xyz_dict(
            """N       1.76136700    0.43616300   -1.05594000
               C       2.35916600   -0.16344800    0.05308500
               O       3.02161500   -1.17353200   -0.07044200
               N       2.19063500    0.49852200    1.22495400
               H       1.57577700   -0.27664700   -1.75553300
               H       2.73351100    0.19117400    2.01049900
               H       1.77338900    1.41123500    1.24758300
               N      -0.34078300    1.50547700   -0.42830900
               C      -1.14965600    0.58792300   -0.19749200
               O      -2.41751300    0.76810800    0.26728800
               N      -2.98339500   -0.48075000    0.39341200
               N      -2.18902800   -1.34291700    0.05442600
               O      -0.99996400   -0.76117400   -0.33805800
               H       0.75558200    1.14471800   -0.82621300"""))
        self.assertIsNotNone(rxn.atom_map)
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'TS_1', 'output.log')
        valid = nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=0.25, weights=True)
        self.assertTrue(valid)

    def test_analyze_ts_normal_mode_displacement_unmapped_reaction(self):
        """
        A reaction ARC cannot atom-map (e.g. CH3 + CS <=> CCS, R_Addition_MultipleBond with a charged
        CS) must not crash the run with a ReactionError. Its family recipe still supplies the reactive
        bonds in reactant index space, so the analysis is carried out on those rather than skipped for
        the missing map.
        """
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                     ARCSpecies(label='CS', smiles='[C-]#[S+]')],
                          p_species=[ARCSpecies(label='CCS', smiles='C[C]=S')])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True,
                                    xyz=ARCSpecies(label='CCS', smiles='C[C]=S').get_xyz())
        rxn.ts_species.populate_ts_checks()
        self.assertIsNone(rxn.atom_map)
        self.assertEqual(nmd.get_bond_change_candidates(reaction=rxn), [([(0, 4)], [], [(4, 5)])])
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        self.assertIsNone(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job))
        self.assertNotIn(nmd.NO_REACTIVE_BONDS_WARNING, rxn.ts_species.ts_checks['warnings'])

    def test_analyze_ts_normal_mode_displacement_without_any_reactive_bonds(self):
        """
        A reaction that yields neither family-derived nor map-derived reactive bonds has nothing to
        validate the normal mode against, so the analysis reports that it could not run.
        """
        rxn = ARCReaction(r_species=[ARCSpecies(label='ethene', smiles='C=C'),
                                     ARCSpecies(label='propene', smiles='C=CC')],
                          p_species=[ARCSpecies(label='pentene', smiles='C=CCCC')])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True,
                                    xyz=ARCSpecies(label='pentene', smiles='C=CCCC').get_xyz())
        rxn.ts_species.populate_ts_checks()
        self.generic_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq',
                                                                  'ethylamine_freq_terachem_output.out')
        self.assertIsNone(parse_geometry(log_file_path=self.generic_job.local_path_to_output_file))
        original_atom_map = ARCReaction.atom_map
        try:
            ARCReaction.atom_map = property(lambda self: None, lambda self, value: None)
            self.assertEqual(nmd.get_bond_change_candidates(reaction=rxn), list())
            self.assertIsNone(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job))
            self.assertIsNone(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job))
        finally:
            ARCReaction.atom_map = original_atom_map
        self.assertEqual(rxn.ts_species.ts_checks['warnings'].count(nmd.NO_REACTIVE_BONDS_WARNING), 1)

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

    def test_evaluate_sets_the_near_miss_record_for_saddles_that_fail_only_on_the_5_percent_gate(self):
        """Test that a TS whose NMD fails only by reactive bonds under the 5% gate carries a near-miss record."""
        cases = [('TS_C2H5Cl_four_centre_near_miss.log', make_c2h5cl_rxn(), 0.9, 'C-Cl', 4.55),
                 ('TS_C2H5Cl_guess7_near_miss.log', make_c2h5cl_rxn(), nmd.DEFAULT_AMPLITUDE, None, None)]
        for log_name, rxn, amplitude, weakest_symbols, weakest_percent in cases:
            with self.subTest(log=log_name):
                log_path = os.path.join(ARC_TESTING_PATH, 'freq', log_name)
                self.generic_job.local_path_to_output_file = log_path
                rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
                rxn.ts_species.populate_ts_checks()
                verdict, near_miss = nmd.evaluate_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job,
                                                                              amplitude=amplitude)
                self.assertFalse(verdict)
                self.assertIsInstance(near_miss, dict)
                self.assertEqual(near_miss['amplitude'], 0.9)
                self.assertTrue(near_miss['sub_gate_bonds'])
                for bond in near_miss['sub_gate_bonds']:
                    self.assertLess(bond['percent'], 5.0)
                    self.assertEqual(len(bond['atoms']), 2)
                    self.assertTrue(all(isinstance(i, int) for i in bond['atoms']))
                if weakest_symbols is not None:
                    self.assertEqual([bond['symbols'] for bond in near_miss['sub_gate_bonds']], [weakest_symbols])
                    self.assertAlmostEqual(near_miss['sub_gate_bonds'][0]['percent'], weakest_percent, places=2)
                self.assertFalse(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job,
                                                                         amplitude=amplitude))

    def test_evaluate_gives_a_pass_and_no_near_miss_record_when_another_amplitude_passes(self):
        """Test that a TS that is a near miss at 0.9 but passes at 1.1 passes the default check with no near-miss
        record."""
        log_path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C2H5Cl_four_centre_near_miss.log')
        self.generic_job.local_path_to_output_file = log_path
        rxn = make_c2h5cl_rxn()
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
        rxn.ts_species.populate_ts_checks()
        verdict, near_miss = nmd.evaluate_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job, amplitude=0.9)
        self.assertFalse(verdict)
        self.assertIsInstance(near_miss, dict)
        self.assertEqual(nmd.DEFAULT_AMPLITUDE, [0.9, 1.1])
        self.assertEqual(nmd.evaluate_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job), (True, None))
        check_normal_mode_displacement(reaction=rxn, job=self.generic_job)
        self.assertIs(rxn.ts_species.ts_checks['NMD'], True)
        self.assertNotIn(NMD_NEAR_MISS_KEY, rxn.ts_species.ts_checks)

    def test_evaluate_sets_no_near_miss_record_for_shipped_passing_or_wrong_saddles(self):
        """Test that a TS that passes the NMD check, or fails it as a wrong saddle, carries no near-miss record."""
        ho2_rxn = ARCReaction(r_species=[ARCSpecies(label='C2H5O2', smiles='CCO[O]', multiplicity=2)],
                              p_species=[ARCSpecies(label='C2H4', smiles='C=C'),
                                         ARCSpecies(label='HO2', smiles='[O]O', multiplicity=2)])
        c3h7_path = os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7')
        c3h7_rxn = ARCReaction(r_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C',
                                                     xyz=os.path.join(c3h7_path, 'iC3H7.gjf'))],
                               p_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC',
                                                     xyz=os.path.join(c3h7_path, 'nC3H7.gjf'))])
        cases = [(os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C2H5O2_HO2_elimination.log'), ho2_rxn, True),
                 (os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C2H5O2_HO2_elimination_wrong_saddle.log'), ho2_rxn, False),
                 (os.path.join(c3h7_path, 'TS4.log'), c3h7_rxn, False),
                 (os.path.join(c3h7_path, 'TS7.log'), c3h7_rxn, False),
                 (os.path.join(ARC_TESTING_PATH, 'freq', 'TS_retroene_wrong_a1577.log'), make_retroene_rxn(), False)]
        for log_path, rxn, expected in cases:
            with self.subTest(log=os.path.basename(log_path)):
                self.generic_job.local_path_to_output_file = log_path
                rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
                rxn.ts_species.populate_ts_checks()
                verdict, near_miss = nmd.evaluate_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job)
                self.assertEqual(verdict, expected)
                self.assertIsNone(near_miss)
                self.assertEqual(nmd.analyze_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job), expected)

    def test_evaluate_sets_no_near_miss_record_when_the_bonds_that_clear_the_gate_do_not_stand_out(self):
        """Test that a near miss also needs its bonds that clear the 5% gate to stand out of the background."""
        log_path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C2H5Cl_four_centre_near_miss.log')
        self.generic_job.local_path_to_output_file = log_path
        rxn = make_c2h5cl_rxn()
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
        rxn.ts_species.populate_ts_checks()
        with patch('arc.checks.nmd.do_reactive_bonds_stand_out', return_value=False):
            self.assertEqual(nmd.evaluate_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job,
                                                                      amplitude=0.9),
                             (False, None))

    def test_evaluate_sets_no_near_miss_record_when_a_sub_gate_bond_does_not_stand_out(self):
        """Test that a near miss needs its sub-gate bonds, not only the bonds that clear the gate, to stand out."""
        log_path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C2H5Cl_four_centre_near_miss.log')
        self.generic_job.local_path_to_output_file = log_path
        rxn = make_c2h5cl_rxn()
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=log_path)
        rxn.ts_species.populate_ts_checks()
        stand_out = nmd.do_reactive_bonds_stand_out

        def sub_gate_bond_below_baseline(**kwargs) -> bool:
            """
            Fail the standout test for any bond set holding the sub-gate C-Cl bond, and run it otherwise.

            Args:
                **kwargs: The arguments of ``do_reactive_bonds_stand_out()``.

            Returns:
                bool: Whether the bonds stand out.
            """
            if (1, 2) in kwargs['check_bonds'] or (2, 1) in kwargs['check_bonds']:
                return False
            return stand_out(**kwargs)

        with patch('arc.checks.nmd.do_reactive_bonds_stand_out', side_effect=sub_gate_bond_below_baseline):
            self.assertEqual(nmd.evaluate_ts_normal_mode_displacement(reaction=rxn, job=self.generic_job,
                                                                      amplitude=0.9),
                             (False, None))

    def test_evaluate_returns_no_near_miss_record_when_the_analysis_cannot_run(self):
        """Test that an NMD analysis that cannot run returns neither a verdict nor a near-miss record."""
        rxn = make_c2h5cl_rxn()
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, smiles='CCCl')
        rxn.ts_species.populate_ts_checks()
        self.assertEqual(nmd.evaluate_ts_normal_mode_displacement(reaction=rxn, job=None), (None, None))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
