#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.reaction.reaction module
"""

from itertools import permutations
import logging
import os
import shutil
import tempfile
import time
import tracemalloc
import unittest
import unittest.mock as mock

import numpy as np
from scipy.spatial.transform import Rotation

from arc.common import ARC_PATH, ARC_TESTING_PATH, almost_equal_lists, calc_rmsd, read_yaml_file
from arc.exceptions import InputError, ReactionError
from arc.family.family import get_all_families, get_rmg_recommended_family_sets
from arc.imports import settings
from arc.main import ARC
from arc.molecule.molecule import Molecule
from arc.molecule.resonance import generate_resonance_structures_safely
from arc.reaction.reaction import (ARCReaction, _get_atom_balance_entry, get_resonance_bond_orders, get_stereo_geometry,
                                   remove_dup_species)
from arc.scheduler import Scheduler
from arc.species import ARCSpecies
from arc.species.converter import xyz_to_str
from arc.mapping.engine import check_atom_map


class TestARCReaction(unittest.TestCase):
    """
    Contains unit tests for the ARCSpecies class
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None

        cls.h2_xyz = {'coords': ((0, 0, 0.3736550), (0, 0, -0.3736550)), 'isotopes': (1, 1), 'symbols': ('H', 'H')}
        cls.ho2_xyz = {'coords': ((0.0558910, -0.6204870, 0.0000000),
                                  (0.0558910, 0.7272050, 0.0000000),
                                  (-0.8942590, -0.8537420, 0.0000000)),
                       'isotopes': (16, 16, 1), 'symbols': ('O', 'O', 'H')}
        cls.nh_xyz = {'coords': ((0.509499983131626, 0.0, 0.0), (-0.509499983131626, 0.0, 0.0)),
                      'isotopes': (14, 1), 'symbols': ('N', 'H')}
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
        cls.ch3chch3_xyz = """C                  0.50180491   -0.93942231   -0.57086745
                              C                  0.01278145    0.13148427    0.42191407
                              C                 -0.86874485    1.29377369   -0.07163907
                              H                  0.28549447    0.06799101    1.45462711
                              H                  1.44553946   -1.32386345   -0.24456986
                              H                  0.61096295   -0.50262210   -1.54153222
                              H                 -0.24653265    2.11136864   -0.37045418
                              H                 -0.21131163   -1.73585284   -0.61629002
                              H                 -1.51770930    1.60958621    0.71830245
                              H                 -1.45448167    0.96793094   -0.90568876"""
        cls.ch3ch2ch2_xyz = """C                  0.48818717   -0.94549701   -0.55196729
                               C                  0.35993708    0.29146456    0.35637075
                               C                 -0.91834764    1.06777042   -0.01096751
                               H                  0.30640232   -0.02058840    1.37845537
                               H                  1.37634603   -1.48487836   -0.29673876
                               H                  0.54172192   -0.63344406   -1.57405191
                               H                  1.21252186    0.92358349    0.22063264
                               H                 -0.36439762   -1.57761595   -0.41622918
                               H                 -1.43807526    1.62776079    0.73816131
                               H                 -1.28677889    1.04716138   -1.01532486"""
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
        cls.ch2choh_xyz = """C      -0.80601307   -0.11773769    0.32792128
                             C       0.23096883    0.47536513   -0.26437348
                             O       1.44620485   -0.11266560   -0.46339257
                             H      -1.74308628    0.41660480    0.45016601
                             H      -0.75733964   -1.13345488    0.70278513
                             H       0.21145717    1.48838416   -0.64841675
                             H       1.41780836   -1.01649567   -0.10468897"""
        cls.ch3cho_xyz = """C      -0.64851652   -0.03628781   -0.04007233
                            C       0.84413281    0.04088405    0.05352862
                            O       1.47323666   -0.23917853    1.06850992
                            H      -1.06033881    0.94648764   -0.28238370
                            H      -0.92134271   -0.74783968   -0.82281679
                            H      -1.04996634   -0.37234114    0.91874740
                            H       1.36260637    0.37153887   -0.86221771"""
        cls.rxn1 = ARCReaction(reactants=['CH4', 'OH'], products=['CH3', 'H2O'],
                               r_species=[ARCSpecies(label='CH4', smiles='C'),
                                          ARCSpecies(label='OH', smiles='[OH]')],
                               p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                          ARCSpecies(label='H2O', smiles='O')])
        cls.rxn_1_w_xyz = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C', xyz=cls.ch4_xyz),
                                                 ARCSpecies(label='OH', smiles='[OH]', xyz=cls.oh_xyz)],
                                      p_species=[ARCSpecies(label='CH3', smiles='[CH3]', xyz=cls.ch3_xyz),
                                                 ARCSpecies(label='H2O', smiles='O', xyz=cls.h2o_xyz)])
        cls.rxn2 = ARCReaction(reactants=['C2H5', 'OH'], products=['C2H4', 'H2O'],
                               r_species=[ARCSpecies(label='C2H5', smiles='C[CH2]'),
                                          ARCSpecies(label='OH', smiles='[OH]')],
                               p_species=[ARCSpecies(label='C2H4', smiles='C=C'),
                                          ARCSpecies(label='H2O', smiles='O')])
        cls.rxn3 = ARCReaction(reactants=['CH3CH2NH'], products=['CH2CH2NH2'],
                               r_species=[ARCSpecies(label='CH3CH2NH', smiles='CC[NH]')],
                               p_species=[ARCSpecies(label='CH2CH2NH2', smiles='[CH2]CN')])
        cls.rxn4 = ARCReaction(reactants=['NH2', 'NH2NH'], products=['N', 'NH2N'],
                               r_species=[ARCSpecies(label='NH2', smiles='[NH2]'),
                                          ARCSpecies(label='NH2NH', smiles='N[NH]')],
                               p_species=[ARCSpecies(label='N', smiles='N'),
                                          ARCSpecies(label='NH2N', smiles='N[N]')])
        cls.rxn5 = ARCReaction(reactants=['NH2', 'NH2'], products=['NH', 'NH3'],
                               r_species=[ARCSpecies(label='NH2', smiles='[NH2]')],
                               p_species=[ARCSpecies(label='NH', smiles='[NH]'),
                                          ARCSpecies(label='NH3', smiles='N')])
        cls.rxn6 = ARCReaction(reactants=['NH2', 'N2H3'], products=['NH3', 'H2NN(S)'],
                               r_species=[ARCSpecies(label='NH2', smiles='[NH2]'),
                                          ARCSpecies(label='N2H3', smiles='N[NH]')],
                               p_species=[ARCSpecies(label='NH3', smiles='N'),
                                          ARCSpecies(label='H2NN(S)', adjlist="""multiplicity 1
                                                                                 1 N u0 p0 c+1 {2,D} {3,S} {4,S}
                                                                                 2 N u0 p2 c-1 {1,D}
                                                                                 3 H u0 p0 c0 {1,S}
                                                                                 4 H u0 p0 c0 {1,S}""")])
        cls.rxn7 = ARCReaction(reactants=['NH2', 'N2H3'], products=['NH3', 'H2NN(T)'],
                               r_species=[ARCSpecies(label='NH2', smiles='[NH2]'),
                                          ARCSpecies(label='N2H3', smiles='N[NH]')],
                               p_species=[ARCSpecies(label='NH3', smiles='N'),
                                          ARCSpecies(label='H2NN(T)', adjlist="""multiplicity 3
                                                                                 1 N u0 p1 c0 {2,S} {3,S} {4,S}
                                                                                 2 N u2 p1 c0 {1,S}
                                                                                 3 H u0 p0 c0 {1,S}
                                                                                 4 H u0 p0 c0 {1,S}""")])
        cls.rxn8 = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C', xyz=cls.ch4_xyz),
                                          ARCSpecies(label='OH', smiles='[OH]', xyz=cls.oh_xyz)],
                               p_species=[ARCSpecies(label='CH3', smiles='[CH3]', xyz=cls.ch3_xyz),
                                          ARCSpecies(label='H2O', smiles='O', xyz=cls.h2o_xyz)])
        cls.rxn9 = ARCReaction(r_species=[ARCSpecies(label='NCOO', smiles='NCO[O]')],
                               p_species=[ARCSpecies(label='NHCH2', smiles='N=C'),
                                          ARCSpecies(label='HO2', smiles='O[O]')])
        cls.rxn10 = ARCReaction(r_species=[ARCSpecies(label='HNO', smiles='N=O'),
                                           ARCSpecies(label='NO2', smiles='O=[N+][O-]')],
                                p_species=[ARCSpecies(label='HNO2', smiles='[O-][NH+]=O'),
                                           ARCSpecies(label='NO', smiles='[N]=O')])
        cls.rxn11 = ARCReaction(r_species=[ARCSpecies(label='C[CH]C', smiles='C[CH]C', xyz=cls.ch3chch3_xyz)],
                                p_species=[ARCSpecies(label='[CH2]CC', smiles='[CH2]CC', xyz=cls.ch3ch2ch2_xyz)])
        cls.rxn12 = ARCReaction(r_species=[ARCSpecies(label='NH', smiles='[NH]'), ARCSpecies(label='N2H3', smiles='N[NH]')],
                                p_species=[ARCSpecies(label='NH2', smiles='[NH2]'), ARCSpecies(label='N2H2(T)', smiles='[NH][NH]')])
        cls.rxn_13_w_xyz = ARCReaction(r_species=[ARCSpecies(label='HO2', smiles='O[O]', xyz=cls.ho2_xyz),
                                                  ARCSpecies(label='N2H4', smiles='NN', xyz=cls.n2h4_xyz)],
                                       p_species=[ARCSpecies(label='H2O2', smiles='OO', xyz=cls.h2o2_xyz),
                                                  ARCSpecies(label='N2H3', smiles='N[NH]', xyz=cls.n2h3_xyz)])
        cls.rxn14 = ARCReaction(r_species=[ARCSpecies(label='CH3CH2NH2', smiles='CCN')],
                                p_species=[ARCSpecies(label='C2H4', smiles='C=C'),
                                           ARCSpecies(label='NH3', smiles='N')])

    def test_str(self):
        """Test the string representation of the object"""
        str_representation = str(self.rxn1)
        self.assertEqual(self.rxn1.charge, 0)
        expected_representation = 'ARCReaction(label="CH4 + OH <=> CH3 + H2O", multiplicity=2, charge=0)'
        self.assertEqual(str_representation, expected_representation)

    def test_as_dict(self):
        """Test ARCReaction.as_dict()"""
        rxn_dict_1 = self.rxn1.as_dict()
        # mol.atoms are not tested since all id's (including connectivity) changes depending on how the test is run.
        expected_dict_1 = {'family': 'H_Abstraction',
                           'family_candidates': [{'family': 'H_Abstraction', 'dropped_by': None}],
                           'family_own_reverse': True,
                           'family_source': 'rule',
                           'n_family_candidates': 1,
                           'label': 'CH4 + OH <=> CH3 + H2O',
                           'multiplicity': 2,
                           'p_species': [{'bond_corrections': {'C-H': 3},
                                          'label': 'CH3',
                                          'long_thermo_description': "Bond corrections: {'C-H': 3}\n",
                                          'mol': {'atom_order': rxn_dict_1['p_species'][0]['mol']['atom_order'],
                                                  'atoms': rxn_dict_1['p_species'][0]['mol']['atoms'],
                                                  'multiplicity': 2,
                                                  'props': {}},
                                          'multiplicity': 2,
                                          'number_of_rotors': 0},
                                         {'bond_corrections': {'H-O': 2},
                                          'label': 'H2O',
                                          'long_thermo_description': "Bond corrections: {'H-O': 2}\n",
                                          'mol': {'atom_order': rxn_dict_1['p_species'][1]['mol']['atom_order'],
                                                  'atoms': rxn_dict_1['p_species'][1]['mol']['atoms'],
                                                  'multiplicity': 1,
                                                  'props': {}},
                                          'multiplicity': 1,
                                          'number_of_rotors': 0}],
                           'products': ['CH3', 'H2O'],
                           'r_species': [{'bond_corrections': {'C-H': 4},
                                          'label': 'CH4',
                                          'long_thermo_description': "Bond corrections: {'C-H': 4}\n",
                                          'mol': {'atom_order': rxn_dict_1['r_species'][0]['mol']['atom_order'],
                                                  'atoms': rxn_dict_1['r_species'][0]['mol']['atoms'],
                                                  'multiplicity': 1,
                                                  'props': {}},
                                          'multiplicity': 1,
                                          'number_of_rotors': 0},
                                         {'bond_corrections': {'H-O': 1},
                                          'label': 'OH',
                                          'long_thermo_description': "Bond corrections: {'H-O': 1}\n",
                                          'mol': {'atom_order': rxn_dict_1['r_species'][1]['mol']['atom_order'],
                                                  'atoms': rxn_dict_1['r_species'][1]['mol']['atoms'],
                                                  'multiplicity': 2,
                                                  'props': {}},
                                          'multiplicity': 2,
                                          'number_of_rotors': 0}],
                           'reactants': ['CH4', 'OH'],
                           }
        self.assertEqual(rxn_dict_1, expected_dict_1)

        rxn_dict_6 = self.rxn6.as_dict()
        # The ``long_thermo_description`` attribute isn't deterministic (order could change)
        expected_dict_6 = {'label': 'NH2 + N2H3 <=> NH3 + H2NN[S]',
                           'family': 'Disproportionation',
                           'family_candidates': [{'family': 'Disproportionation', 'dropped_by': None}],
                           'family_source': 'rule',
                           'n_family_candidates': 1,
                           'multiplicity': 1,
                           'p_species': [{'bond_corrections': {'H-N': 3},
                                          'label': 'NH3',
                                          'long_thermo_description': "Bond corrections: {'H-N': 3}\n",
                                          'mol': {'atom_order': rxn_dict_6['p_species'][0]['mol']['atom_order'],
                                                  'atoms': rxn_dict_6['p_species'][0]['mol']['atoms'],
                                                  'multiplicity': 1,
                                                  'props': {}},
                                          'multiplicity': 1,
                                          'number_of_rotors': 0},
                                         {'adjlist': """multiplicity 1
1 N u0 p0 c+1 {2,D} {3,S} {4,S}
2 N u0 p2 c-1 {1,D}
3 H u0 p0 c0 {1,S}
4 H u0 p0 c0 {1,S}""",
                                          'bond_corrections': {'H-N': 2, 'N=N': 1},
                                          'label': 'H2NN[S]',
                                          'long_thermo_description': rxn_dict_6['p_species'][1]['long_thermo_description'],
                                          'mol': {'atom_order': rxn_dict_6['p_species'][1]['mol']['atom_order'],
                                                  'atoms': rxn_dict_6['p_species'][1]['mol']['atoms'],
                                                  'multiplicity': 1,
                                                  'props': {}},
                                          'multiplicity': 1,
                                          'number_of_rotors': 0,
                                          'original_label': 'H2NN(S)'}],
                           'products': ['H2NN[S]', 'NH3'],
                           'r_species': [{'bond_corrections': {'H-N': 2},
                                          'label': 'NH2',
                                          'long_thermo_description': "Bond corrections: {'H-N': 2}\n",
                                          'mol': {'atom_order': rxn_dict_6['r_species'][0]['mol']['atom_order'],
                                                  'atoms': rxn_dict_6['r_species'][0]['mol']['atoms'],
                                                  'multiplicity': 2,
                                                  'props': {}},
                                          'multiplicity': 2,
                                          'number_of_rotors': 0},
                                         {'bond_corrections': {'H-N': 3, 'N-N': 1},
                                          'label': 'N2H3',
                                          'long_thermo_description': rxn_dict_6['r_species'][1]['long_thermo_description'],
                                          'mol': {'atom_order': rxn_dict_6['r_species'][1]['mol']['atom_order'],
                                                  'atoms': rxn_dict_6['r_species'][1]['mol']['atoms'],
                                                  'multiplicity': 2,
                                                  'props': {}},
                                          'multiplicity': 2,
                                          'mol_list': ['[NH]N', '[NH-][NH2+]'],
                                          'number_of_rotors': 0}],
                           'reactants': ['N2H3', 'NH2'],
                           }
        self.assertEqual(rxn_dict_6, expected_dict_6)

    def test_from_dict(self):
        """Test ARCReaction.from_dict()"""
        rxn_dict = self.rxn1.as_dict()
        rxn = ARCReaction(reaction_dict=rxn_dict)
        self.assertEqual(rxn.label, 'CH4 + OH <=> CH3 + H2O')
        self.assertEqual(rxn.multiplicity, 2)
        self.assertEqual(rxn.charge, 0)
        self.assertEqual(rxn.family, 'H_Abstraction')
        self.assertEqual(rxn.family_own_reverse, True)
        self.assertEqual(rxn.reactants, ['CH4', 'OH'])
        self.assertEqual(rxn.products, ['CH3', 'H2O'])
        self.assertIsNone(rxn.index)

    def test_from_dict_charge(self):
        """Test that ARCReaction.from_dict() derives, preserves and round-trips the charge."""
        rxn = ARCReaction(label='HO- + CH3OH <=> H2O + CH3O-',
                          r_species=[ARCSpecies(label='HO-', smiles='[OH-]', charge=-1),
                                     ARCSpecies(label='CH3OH', smiles='CO')],
                          p_species=[ARCSpecies(label='H2O', smiles='O'),
                                     ARCSpecies(label='CH3O-', smiles='C[O-]', charge=-1)])
        self.assertEqual(rxn.charge, -1)
        rxn_dict = rxn.as_dict()
        self.assertEqual(rxn_dict['charge'], -1)

        round_trip = ARCReaction(reaction_dict=rxn_dict)
        self.assertEqual(round_trip.charge, -1)
        self.assertEqual(ARCReaction(reaction_dict=round_trip.as_dict()).charge, -1)

        rxn_dict.pop('charge')
        restored = ARCReaction(reaction_dict=rxn_dict)
        self.assertEqual(restored.charge, -1)

        rxn_dict['charge'] = 0
        with self.assertRaises(ReactionError):
            ARCReaction(reaction_dict=rxn_dict)

        neutral_dict = self.rxn1.as_dict()
        self.assertNotIn('charge', neutral_dict)
        self.assertEqual(ARCReaction(reaction_dict=neutral_dict).charge, 0)

    def test_extensions_round_trip(self):
        """Test that a reaction's extensions block is kept verbatim through as_dict(), from_dict() and copy()"""
        extensions = {'t3': {'t3_index': 3, 'reactant_keys': [1, 2], 'is_pressure_dependent': False}}
        rxn = ARCReaction(r_species=[ARCSpecies(label='H', smiles='[H]'), ARCSpecies(label='O2', smiles='[O][O]')],
                          p_species=[ARCSpecies(label='HO2', smiles='O[O]')], extensions=extensions)
        reaction_dict = rxn.as_dict()
        self.assertEqual(reaction_dict['extensions'], extensions)
        self.assertEqual(ARCReaction(reaction_dict=reaction_dict).extensions, extensions)
        self.assertEqual(rxn.copy().extensions, extensions)
        self.assertNotIn('extensions', ARCReaction(label='H + O2 <=> HO2').as_dict())

    def test_malformed_extensions_raise_input_error(self):
        """Test that a malformed reaction extensions block raises InputError from the constructor and from a dict"""
        for bad in (5, 'abc', ['t3'], {'t3': 5}):
            with self.assertRaises(InputError):
                ARCReaction(label='H + O2 <=> HO2', extensions=bad)
            with self.assertRaises(InputError):
                ARCReaction(reaction_dict={'label': 'H + O2 <=> HO2', 'extensions': bad})

    def test_copy_of_a_subclass_is_a_plain_arc_reaction(self):
        """Test that copy() of an ARCReaction subclass returns a plain ARCReaction without the subclass's keys.
        T3 relies on this: it hands ARC reaction.copy(), so T3Reaction's flat keys never reach restart.yml"""
        class DownstreamReaction(ARCReaction):
            """A subclass that adds a flat key to its dictionary representation"""
            def as_dict(self, *args, **kwargs) -> dict:
                """Return the ARCReaction dictionary plus a flat downstream key"""
                reaction_dict = super().as_dict(*args, **kwargs)
                reaction_dict['t3_index'] = 3
                return reaction_dict

        rxn = DownstreamReaction(r_species=[ARCSpecies(label='H', smiles='[H]'),
                                            ARCSpecies(label='O2', smiles='[O][O]')],
                                 p_species=[ARCSpecies(label='HO2', smiles='O[O]')])
        self.assertIn('t3_index', rxn.as_dict())
        rxn_copy = rxn.copy()
        self.assertIs(type(rxn_copy), ARCReaction)
        self.assertNotIn('t3_index', rxn_copy.as_dict())

    def test_copy(self):
        """Test the copy() method."""
        rxn_copy = self.rxn1.copy()
        self.assertIsNot(self.rxn1, rxn_copy)
        self.assertEqual(rxn_copy.multiplicity, self.rxn1.multiplicity)
        self.assertEqual(rxn_copy.label, self.rxn1.label)

        rxn_copy = self.rxn8.copy()
        self.assertIsNot(self.rxn8, rxn_copy)
        self.assertEqual(self.rxn8.label, rxn_copy.label)
        self.assertEqual(self.rxn8.multiplicity, rxn_copy.multiplicity)
        self.assertEqual(self.rxn8.charge, rxn_copy.charge)
        self.assertTrue(check_atom_map(self.rxn8))
        self.assertTrue(check_atom_map(rxn_copy))
        self.assertEqual(self.rxn8.atom_map, rxn_copy.atom_map)
        self.assertEqual(tuple(spc.label for spc in self.rxn8.r_species),
                         tuple(spc.label for spc in rxn_copy.r_species))
        self.assertEqual(tuple(spc.label for spc in self.rxn8.p_species),
                         tuple(spc.label for spc in rxn_copy.p_species))
        self.assertNotIn(self.rxn8.r_species[0].mol.atoms[0].id, [atom.id for atom in rxn_copy.r_species[0].mol.atoms
                                                                  + rxn_copy.p_species[0].mol.atoms])

    @staticmethod
    def _make_h2o_isomorphic_rxn():
        h2o_xyz_1 = """O      -0.00032832    0.39781490    0.00000000
                       H      -0.76330345   -0.19953755    0.00000000
                       H       0.76363177   -0.19827735    0.00000000"""
        h2o_xyz_2 = """H      -0.76330345   -0.19953755    0.00000000
                       H       0.76363177   -0.19827735    0.00000000
                       O      -0.00032832    0.39781490    0.00000000"""
        return ARCReaction(reactants=['H2O'], products=['H2O'],
                           r_species=[ARCSpecies(label='H2O', smiles='O', xyz=h2o_xyz_1)],
                           p_species=[ARCSpecies(label='H2O', smiles='O', xyz=h2o_xyz_2)])

    def test_atom_map_source_is_inferred_when_arc_computes_the_map(self):
        """Test that a computed atom map is inferred with its method, and that reading them never computes one."""
        rxn = self._make_h2o_isomorphic_rxn()
        with mock.patch('arc.reaction.reaction.map_reaction') as map_reaction:
            self.assertIsNone(rxn.atom_map_source)
            self.assertIsNone(rxn.atom_map_method)
            self.assertIsNone(rxn._atom_map)
            map_reaction.assert_not_called()
        self.assertEqual(rxn.atom_map, [2, 0, 1])
        self.assertEqual(rxn.atom_map_source, 'inferred')
        self.assertTrue(rxn.atom_map_method.startswith('arc.mapping.driver.map_reaction'))
        self.assertEqual(rxn.as_dict()['atom_map_source'], 'inferred')
        self.assertEqual(rxn.as_dict()['atom_map_method'], rxn.atom_map_method)

    def test_atom_map_source_is_declared_only_when_declared(self):
        """Test that only an explicit declaration makes a map declared, and that an unstated origin stays unknown."""
        rxn = self._make_h2o_isomorphic_rxn()
        rxn.atom_map = [2, 0, 1]
        self.assertIsNone(rxn.atom_map_source)
        self.assertNotIn('atom_map_source', rxn.as_dict())
        rxn._set_atom_map([2, 0, 1], 'declared')
        self.assertEqual(rxn.atom_map_source, 'declared')
        self.assertIsNone(rxn.atom_map_method)
        self.assertEqual(rxn.as_dict()['atom_map_source'], 'declared')
        reaction_dict = self._make_h2o_isomorphic_rxn().as_dict()
        reaction_dict['atom_map'] = [2, 0, 1]
        self.assertIsNone(ARCReaction(reaction_dict=reaction_dict).atom_map_source)
        for source, expected in (('declared', 'declared'), ('inferred', 'inferred'), ('guessed', None)):
            with self.subTest(source=source):
                reaction_dict['atom_map_source'] = source
                self.assertEqual(ARCReaction(reaction_dict=reaction_dict).atom_map_source, expected)
        rxn.atom_map = None
        self.assertIsNone(rxn.atom_map_source)
        self.assertNotIn('atom_map_source', rxn.as_dict())

    def test_atom_map_source_survives_a_restart_round_trip(self):
        """Test that a restart keeps an inferred map inferred, with its method, and a declared map declared."""
        inferred = self._make_h2o_isomorphic_rxn()
        self.assertEqual(inferred.atom_map, [2, 0, 1])
        declared = self._make_h2o_isomorphic_rxn()
        declared._set_atom_map([2, 0, 1], 'declared')
        for rxn, source in ((inferred, 'inferred'), (declared, 'declared')):
            with self.subTest(source=source):
                with mock.patch('arc.reaction.reaction.map_reaction') as map_reaction:
                    restored = ARCReaction(reaction_dict=rxn.as_dict())
                    self.assertEqual(restored.atom_map_source, source)
                    self.assertEqual(restored.atom_map_method, rxn.atom_map_method)
                    self.assertEqual(restored._atom_map, [2, 0, 1])
                    self.assertEqual(restored.copy().atom_map_source, source)
                    map_reaction.assert_not_called()

    def test_write_atom_map_to_dict_replaces_the_atom_map_entries_without_computing(self):
        """Test that the stored map, source and method replace those of a reaction dict, and no map is computed."""
        rxn = self._make_h2o_isomorphic_rxn()
        stale = {'label': 'x', 'atom_map': [0, 1, 2], 'atom_map_source': 'declared', 'atom_map_method': 'old'}
        with mock.patch('arc.reaction.reaction.map_reaction') as map_reaction:
            self.assertEqual(rxn.write_atom_map_to_dict(dict(stale)), {'label': 'x'})
            map_reaction.assert_not_called()
        rxn._set_atom_map([2, 0, 1], 'inferred', 'some method')
        written = rxn.write_atom_map_to_dict(dict(stale))
        self.assertEqual(written, {'label': 'x', 'atom_map': [2, 0, 1], 'atom_map_source': 'inferred',
                                   'atom_map_method': 'some method'})
        rxn._set_atom_map([2, 0, 1], 'declared')
        self.assertEqual(rxn.write_atom_map_to_dict(dict(stale)),
                         {'label': 'x', 'atom_map': [2, 0, 1], 'atom_map_source': 'declared'})
        self.assertEqual({key: value for key, value in rxn.as_dict().items() if key.startswith('atom_map')},
                         {'atom_map': [2, 0, 1], 'atom_map_source': 'declared'})

    def test_atom_map_source_is_dropped_when_the_map_is_reset(self):
        """Test that a flipped reaction does not carry the source of a map it does not carry."""
        rxn = self._make_h2o_isomorphic_rxn()
        self.assertEqual(rxn.atom_map, [2, 0, 1])
        flipped = rxn.flip_reaction()
        self.assertIsNone(flipped._atom_map)
        self.assertIsNone(flipped.atom_map_source)
        self.assertIsNone(flipped.atom_map_method)
        self.assertNotIn('atom_map_source', flipped.as_dict())

    def test_atom_map_state_round_trips_without_computing(self):
        """Test that the atom map state is read and restored as a unit."""
        rxn = self._make_h2o_isomorphic_rxn()
        rxn._set_atom_map([2, 0, 1], 'inferred', 'method')
        state = rxn._get_atom_map_state()
        rxn._set_atom_map([0, 1, 2], None)
        self.assertEqual(rxn._get_atom_map_state(), ([0, 1, 2], None, None))
        rxn._restore_atom_map_state(state)
        self.assertEqual(rxn._get_atom_map_state(), ([2, 0, 1], 'inferred', 'method'))
        rxn._set_atom_map(None, 'inferred', 'method')
        self.assertEqual(rxn._get_atom_map_state(), (None, None, None))

    def test_atom_map_of_a_repeated_species_counts_each_occurrence(self):
        """Test that the atom map of CH3 + CH3 <=> C2H6 spans the 8 atoms of the expanded reactants."""
        ch3_xyz = """C   0.00000000    0.00000000    0.00000000
                     H   1.07900000    0.00000000    0.00000000
                     H  -0.53950000    0.93443000    0.00000000
                     H  -0.53950000   -0.93443000    0.00000000"""
        c2h6_xyz = """C   0.00000000    0.00000000    0.00000000
                      H  -0.36000000    1.02800000    0.00000000
                      H  -0.36000000   -0.51400000    0.89000000
                      H  -0.36000000   -0.51400000   -0.89000000
                      C   1.54000000    0.00000000    0.00000000
                      H   1.90000000    1.02800000    0.00000000
                      H   1.90000000   -0.51400000    0.89000000
                      H   1.90000000   -0.51400000   -0.89000000"""
        rxn = ARCReaction(label='CH3 + CH3 <=> C2H6',
                          r_species=[ARCSpecies(label='CH3', smiles='[CH3]', xyz=ch3_xyz)],
                          p_species=[ARCSpecies(label='C2H6', smiles='CC', xyz=c2h6_xyz)])
        reactant_xyz = rxn.get_reactants_xyz(return_format='dict')
        product_symbols = ('C', 'H', 'H', 'H', 'C', 'H', 'H', 'H')
        self.assertEqual(len(reactant_xyz['symbols']), 8)
        self.assertEqual(sorted(rxn.atom_map), list(range(8)))
        self.assertEqual(rxn.atom_map_source, 'inferred')
        for i, j in enumerate(rxn.atom_map):
            self.assertEqual(reactant_xyz['symbols'][i], product_symbols[j])
        self.assertEqual(sorted([rxn.atom_map[0], rxn.atom_map[4]]), [0, 4])

    def test_flip_reaction(self):
        """Test the flip_reaction() method."""
        flipped_rxn = self.rxn1.flip_reaction()
        self.assertIsNot(self.rxn1, flipped_rxn)
        self.assertEqual(flipped_rxn.multiplicity, self.rxn1.multiplicity)
        self.assertNotEqual(flipped_rxn.label, self.rxn1.label)
        for s1, s2 in zip(self.rxn1.r_species, flipped_rxn.p_species):
            self.assertEqual(s1.label, s2.label)
            self.assertTrue(s1.mol.is_isomorphic(s2.mol))
        for s1, s2 in zip(self.rxn1.p_species, flipped_rxn.r_species):
            self.assertEqual(s1.label, s2.label)
            self.assertTrue(s1.mol.is_isomorphic(s2.mol))

        flipped_rxn = self.rxn8.flip_reaction()
        self.assertIsNot(self.rxn8, flipped_rxn)
        self.assertNotEqual(self.rxn8.label, flipped_rxn.label)
        self.assertEqual(self.rxn8.label.split('<=>')[0].strip(), flipped_rxn.label.split('<=>')[1].strip())
        self.assertEqual(self.rxn8.label.split('<=>')[1].strip(), flipped_rxn.label.split('<=>')[0].strip())
        self.assertEqual(self.rxn8.multiplicity, flipped_rxn.multiplicity)
        self.assertEqual(self.rxn8.charge, flipped_rxn.charge)
        self.assertTrue(check_atom_map(flipped_rxn))
        self.assertEqual(self.rxn8.atom_map[0], 0)
        self.assertEqual(self.rxn8.atom_map[5], 4)
        self.assertEqual(flipped_rxn.atom_map[0], 0)
        self.assertEqual(flipped_rxn.atom_map[4], 5)
        self.assertEqual(tuple(spc.label for spc in self.rxn8.r_species),
                         tuple(spc.label for spc in flipped_rxn.p_species))
        self.assertEqual(tuple(spc.label for spc in self.rxn8.p_species),
                         tuple(spc.label for spc in flipped_rxn.r_species))
        self.assertNotIn(self.rxn8.r_species[0].mol.atoms[0].id, [atom.id for atom in flipped_rxn.r_species[0].mol.atoms
                                                                  + flipped_rxn.p_species[0].mol.atoms])

    def test_is_isomerization(self):
        """Test the is_isomerization() method"""
        self.assertFalse(self.rxn1.is_isomerization())
        self.assertFalse(self.rxn2.is_isomerization())
        self.assertTrue(self.rxn3.is_isomerization())
        self.assertFalse(self.rxn4.is_isomerization())
        self.assertFalse(self.rxn5.is_isomerization())
        self.assertFalse(self.rxn6.is_isomerization())
        self.assertFalse(self.rxn7.is_isomerization())
        self.assertFalse(self.rxn8.is_isomerization())
        self.assertFalse(self.rxn9.is_isomerization())
        self.assertTrue(self.rxn11.is_isomerization())
        self.assertFalse(self.rxn12.is_isomerization())
        self.assertFalse(self.rxn_13_w_xyz.is_isomerization())
        self.assertFalse(self.rxn14.is_isomerization())

    def test_is_unimolecular(self):
        """Test the is_unimolecular() method"""
        self.assertFalse(self.rxn1.is_unimolecular())
        self.assertFalse(self.rxn2.is_unimolecular())
        self.assertTrue(self.rxn3.is_unimolecular())
        self.assertFalse(self.rxn4.is_unimolecular())
        self.assertFalse(self.rxn5.is_unimolecular())
        self.assertFalse(self.rxn6.is_unimolecular())
        self.assertFalse(self.rxn7.is_unimolecular())
        self.assertFalse(self.rxn8.is_unimolecular())
        self.assertTrue(self.rxn9.is_unimolecular())
        self.assertTrue(self.rxn11.is_unimolecular())
        self.assertFalse(self.rxn12.is_unimolecular())
        self.assertFalse(self.rxn_13_w_xyz.is_unimolecular())
        self.assertTrue(self.rxn14.is_unimolecular())

    def test_rxn_family(self):
        """Test that ARC gets the correct RMG family for different reactions"""
        n2h3_xyz = {'coords': ((-0.470579649119187, 0.04999660847282449, 0.3054306465848634),
                               (0.7822241718336367, -0.48270144244781193, -0.23341826421899858),
                               (1.5677258653370059, 0.10203349472372605, 0.08145841384293159),
                               (-0.6670140616222734, 0.9245291856920813, -0.1819911659528955),
                               (-1.212356326429186, -0.5938578464408176, 0.028520369744099196)),
                    'isotopes': (14, 14, 1, 1, 1),
                    'symbols': ('N', 'N', 'H', 'H', 'H')}
        nh2_xyz = {'coords': ((0.0001637451536497341, 0.4005949879135532, 0.0),
                              (-0.8317092208339203, -0.19995756341639623, 0.0),
                              (0.8315454756802706, -0.20063742449715688, 0.0)),
                   'isotopes': (14, 1, 1),
                   'symbols': ('N', 'H', 'H')}
        n2h2_t_xyz = {'coords': ((0.5974274138372041, -0.41113104979405946, 0.08609839663782763),
                                 (-0.5974274348582206, 0.41113108883884353, -0.08609846602622732),
                                 (1.421955422639823, 0.19737093442024492, 0.02508578507394823),
                                 (-1.4219554016188147, -0.19737097346502322, -0.02508571568554942)),
                      'isotopes': (14, 1, 14, 1),
                      'symbols': ('N', 'N', 'H', 'H')}
        r_1 = ARCSpecies(label='NH', smiles='[NH]', xyz=self.nh_xyz)
        r_2 = ARCSpecies(label='N2H3', smiles='N[NH]', xyz=n2h3_xyz)
        p_1 = ARCSpecies(label='NH2', smiles='[NH2]', xyz=nh2_xyz)
        p_2 = ARCSpecies(label='N2H2(T)', smiles='[NH][NH]', xyz=n2h2_t_xyz, multiplicity=3)
        rxn = ARCReaction(reactants=['NH', 'N2H3'], products=['NH2', 'N2H2(T)'],
                          r_species=[r_1, r_2], p_species=[p_1, p_2])

        self.assertEqual(rxn.family, 'H_Abstraction')
        self.assertEqual(self.rxn1.family, 'H_Abstraction')
        self.assertTrue(self.rxn1.family_own_reverse)
        self.assertEqual(self.rxn2.family, 'Disproportionation')
        self.assertFalse(self.rxn2.family_own_reverse)
        self.assertEqual(self.rxn3.family, 'intra_H_migration')
        self.assertTrue(self.rxn3.family_own_reverse)
        self.assertEqual(self.rxn4.family, 'H_Abstraction')
        self.rxn5.check_attributes()
        self.assertEqual(self.rxn5.family, 'H_Abstraction')
        self.rxn9.check_attributes()
        self.assertEqual(self.rxn9.family, 'HO2_Elimination_from_PeroxyRadical')
        rxn_9_flipped = self.rxn9.flip_reaction()
        rxn_9_flipped.check_attributes()
        self.assertEqual(rxn_9_flipped.family, 'HO2_Elimination_from_PeroxyRadical')
        self.assertEqual(self.rxn10.family, 'H_Abstraction')
        rxn_1 = ARCReaction(r_species=[ARCSpecies(label='C2H6', smiles='CC'),
                                       ARCSpecies(label='CCOOj', smiles='CCO[O]')],
                            p_species=[ARCSpecies(label='CCOOH', smiles='CCOO'),
                                       ARCSpecies(label='C2H5', smiles='C[CH2]')])
        rxn_1.check_attributes()
        self.assertEqual(rxn_1.family, 'H_Abstraction')

        # Test identifying the reaction family for a zwitterions read from an Arkane YAML files
        base_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'HNNO+NH3O=H2NO+NH2NO')
        rxn2 = ARCReaction(r_species=[ARCSpecies(label='HNNO', smiles='[O-][N+]=N', yml_path=os.path.join(base_path, 'HNNO.yml')),
                                      ARCSpecies(label='NH3O', smiles='[O-][NH3+]', yml_path=os.path.join(base_path, 'NH3O.yml'))],
                           p_species=[ARCSpecies(label='H2NO', smiles='N[O]', yml_path=os.path.join(base_path, 'H2NO.yml')),
                                      ARCSpecies(label='NH2NO', smiles='NN=O', yml_path=os.path.join(base_path, 'NH2NO.yml'))])
        self.assertEqual(rxn2.family, 'H_Abstraction')
        self.assertEqual(self.rxn12.family, 'H_Abstraction')

    def test_bare_calls_honour_the_rmg_family_set_setting(self):
        """determine_family() and get_product_dicts() consider the configured family set when no
        set is named at the call site, rather than a hard-coded 'default'."""
        def build_rxn():
            return ARCReaction(r_species=[ARCSpecies(label='H', smiles='[H]'),
                                          ARCSpecies(label='CH3Br', smiles='CBr')],
                               p_species=[ARCSpecies(label='HBr', smiles='Br'),
                                          ARCSpecies(label='CH3', smiles='[CH3]')])
        with mock.patch.dict(settings, {'rmg_family_set': 'default'}):
            self.assertEqual(build_rxn().determine_family(), (None, None))
            self.assertEqual(build_rxn().get_product_dicts(), list())
            self.assertEqual(self.rxn1.determine_family()[0], 'H_Abstraction')
        with mock.patch.dict(settings, {'rmg_family_set': 'all'}):
            self.assertEqual(build_rxn().determine_family(), ('Br_Abstraction', True))
            product_dicts = build_rxn().get_product_dicts()
            self.assertTrue(len(product_dicts))
            self.assertTrue(all(product_dict['family'] == 'Br_Abstraction' for product_dict in product_dicts))
            self.assertEqual(build_rxn().determine_family(rmg_family_set='default'), (None, None))
            self.assertEqual(build_rxn().get_product_dicts(rmg_family_set='default'), list())

    def test_determine_family_reaches_a_directory_only_family(self):
        """2-methyl-1-butene <=> 1,1-dimethylcyclopropane belongs to Intra_RH_Add_Exocyclic, which
        exists only as an RMG database directory. It is discoverable under rmg_family_set 'all'
        and remains undiscoverable under 'default'."""
        def build_rxn():
            return ARCReaction(r_species=[ARCSpecies(label='2-methyl-1-butene', smiles='C=C(C)CC')],
                               p_species=[ARCSpecies(label='1,1-dimethylcyclopropane', smiles='CC1(C)CC1')])
        with mock.patch.dict(settings, {'rmg_family_set': 'default'}):
            self.assertEqual(build_rxn().determine_family(), (None, None))
        with mock.patch.dict(settings, {'rmg_family_set': 'all'}):
            self.assertEqual(build_rxn().determine_family()[0], 'Intra_RH_Add_Exocyclic')
            self.assertEqual(build_rxn().determine_family(rmg_family_set='default'), (None, None))

    def test_widening_keeps_the_recommended_family_when_both_match(self):
        """OH + HO2 <=> H2O2 + O matches the recommended H_Abstraction and the directory-only
        Substitution_O, each on its own. Under 'all' both are discovered, the recommended one comes
        first, and the family resolves to H_Abstraction, as it does under 'default'."""
        def build_rxn():
            return ARCReaction(r_species=[ARCSpecies(label='OH', smiles='[OH]'),
                                          ARCSpecies(label='HO2', smiles='[O]O')],
                               p_species=[ARCSpecies(label='H2O2', smiles='OO'),
                                          ARCSpecies(label='O', smiles='[O]')])
        for family in ['H_Abstraction', 'Substitution_O']:
            self.assertEqual(len(build_rxn().get_product_dicts(rmg_family_set=[family],
                                                               consider_arc_families=False)), 1)
        all_families = get_all_families(rmg_family_set='all', consider_arc_families=False)
        recommended = set()
        for family_set_label, families in get_rmg_recommended_family_sets().items():
            if 'surface' not in family_set_label:
                recommended.update(families)
        self.assertIn('H_Abstraction', recommended)
        self.assertNotIn('Substitution_O', recommended)
        self.assertLess(max(i for i, fam in enumerate(all_families) if fam in recommended),
                        all_families.index('Substitution_O'))
        with mock.patch.dict(settings, {'rmg_family_set': 'default'}):
            self.assertEqual([pd['family'] for pd in build_rxn().get_product_dicts()], ['H_Abstraction'])
            self.assertEqual(build_rxn().determine_family(), ('H_Abstraction', True))
        with mock.patch.dict(settings, {'rmg_family_set': 'all'}):
            self.assertEqual([pd['family'] for pd in build_rxn().get_product_dicts()],
                             ['H_Abstraction', 'Substitution_O'])
            self.assertEqual(build_rxn().determine_family(), ('H_Abstraction', True))

    def test_wider_family_set_scan_used_by_the_linear_ts_adapter(self):
        """The Linear TS adapter retries with rmg_family_set='all' whenever the configured set
        yields no product dicts, so what 'all' means reaches an installation that never changes the
        setting. 1,4-cyclohexadiene <=> benzene + H2 has no family under the shipped default and
        resolves to H2_Loss, an RMG database directory family, under that retry."""
        def build_rxn():
            return ARCReaction(r_species=[ARCSpecies(label='1,4-cyclohexadiene', smiles='C1=CCC=CC1')],
                               p_species=[ARCSpecies(label='benzene', smiles='c1ccccc1'),
                                          ARCSpecies(label='H2', smiles='[H][H]')])
        with mock.patch.dict(settings, {'rmg_family_set': 'default'}):
            self.assertEqual(build_rxn().product_dicts, list())
            self.assertIsNone(build_rxn().family)
            wider_product_dicts = build_rxn().get_product_dicts(rmg_family_set='all',
                                                                consider_rmg_families=True,
                                                                consider_arc_families=True,
                                                                discover_own_reverse_rxns_in_reverse=True)
            self.assertTrue(len(wider_product_dicts))
            self.assertEqual({pd['family'] for pd in wider_product_dicts}, {'H2_Loss'})

    def test_a_pinned_family_outside_the_family_set_is_searched(self):
        """Test that a family set on the reaction is searched with the configured family set when that set does not
        include it. OH + HO2 <=> H2O2 + O matches the directory-only Substitution_O, which is outside 'default'."""
        def build_rxn():
            return ARCReaction(r_species=[ARCSpecies(label='OH', smiles='[OH]'),
                                          ARCSpecies(label='HO2', smiles='[O]O')],
                               p_species=[ARCSpecies(label='H2O2', smiles='OO'),
                                          ARCSpecies(label='O', smiles='[O]')])
        with mock.patch.dict(settings, {'rmg_family_set': 'default'}):
            pinned = build_rxn()
            pinned.family = 'Substitution_O'
            self.assertEqual(pinned.family_set_with_pinned_family(), get_all_families() + ['Substitution_O'])
            self.assertEqual([pd['family'] for pd in pinned.product_dicts], ['Substitution_O'])
            self.assertTrue({'H_Abstraction', 'Substitution_O'}.issubset(
                {candidate['family'] for candidate in pinned.family_candidates}))
            unpinned = build_rxn()
            self.assertIsNone(unpinned.family_set_with_pinned_family())
            self.assertEqual({pd['family'] for pd in unpinned.product_dicts}, {'H_Abstraction'})
            recommended = build_rxn()
            recommended.family = 'H_Abstraction'
            self.assertIsNone(recommended.family_set_with_pinned_family())

    def test_the_constructor_accepts_a_family_outside_the_family_set(self):
        """Test that the constructor's family argument accepts a family outside the configured family set, which is
        then searched, and still rejects an undefined name."""
        with mock.patch.dict(settings, {'rmg_family_set': 'default'}):
            rxn = ARCReaction(r_species=[ARCSpecies(label='OH', smiles='[OH]'), ARCSpecies(label='HO2', smiles='[O]O')],
                              p_species=[ARCSpecies(label='H2O2', smiles='OO'), ARCSpecies(label='O', smiles='[O]')],
                              family='Substitution_O')
            self.assertEqual(rxn.family_source, 'input')
            self.assertEqual([pd['family'] for pd in rxn.product_dicts], ['Substitution_O'])
            with self.assertRaises(ValueError):
                ARCReaction(r_species=[ARCSpecies(label='OH', smiles='[OH]')],
                            p_species=[ARCSpecies(label='OH', smiles='[OH]')], family='Not_A_Family')

    def test_an_input_file_reaction_with_a_family_outside_the_family_set(self):
        """Test the route of an input file, ``ARCReaction(reaction_dict=..., species_list=...)`` as main.py builds it,
        with a family outside the configured family set."""
        species = [ARCSpecies(label='OH', smiles='[OH]'), ARCSpecies(label='HO2', smiles='[O]O'),
                   ARCSpecies(label='H2O2', smiles='OO'), ARCSpecies(label='O', smiles='[O]')]
        with mock.patch.dict(settings, {'rmg_family_set': 'default'}):
            rxn = ARCReaction(reaction_dict={'label': 'OH + HO2 <=> H2O2 + O', 'family': 'Substitution_O'},
                              species_list=species)
            self.assertEqual(rxn.family_source, 'input')
            self.assertEqual([pd['family'] for pd in rxn.product_dicts], ['Substitution_O'])

    def test_a_restarted_reaction_keeps_a_family_outside_the_family_set(self):
        """Test that a reaction restored from a restart file searches a family outside the configured family set,
        both when the file records the family's source and when it predates that record ('restart_legacy')."""
        with mock.patch.dict(settings, {'rmg_family_set': 'default'}):
            rxn = ARCReaction(r_species=[ARCSpecies(label='OH', smiles='[OH]'), ARCSpecies(label='HO2', smiles='[O]O')],
                              p_species=[ARCSpecies(label='H2O2', smiles='OO'), ARCSpecies(label='O', smiles='[O]')],
                              family='Substitution_O')
            restart_dict = rxn.as_dict()
            restored = ARCReaction(reaction_dict=restart_dict)
            self.assertEqual(restored.family_source, 'input')
            self.assertEqual([pd['family'] for pd in restored.product_dicts], ['Substitution_O'])
            del restart_dict['family_source']
            legacy = ARCReaction(reaction_dict=restart_dict)
            self.assertEqual(legacy.family_source, 'restart_legacy')
            self.assertEqual([pd['family'] for pd in legacy.product_dicts], ['Substitution_O'])

    def test_product_dicts_all_belong_to_the_reaction_family(self):
        """Test that the product dicts of a reaction that matches several families are restricted to one family"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH]1C=Cc2ccccc21')],
                          p_species=[ARCSpecies(label='P', smiles='[CH]1C=CC2C3=C1C=CC32')])
        self.assertEqual(rxn.family, 'Intra_R_Add_Endocyclic')
        self.assertTrue(len(rxn.product_dicts))
        self.assertEqual({product_dict['family'] for product_dict in rxn.product_dicts}, {rxn.family})

    def test_pinned_family_restricts_the_product_dicts(self):
        """Test that pinning a family restricts the product dicts to that family's atom label maps.
        The reactant atoms are C0 C1 C2 C3 O4 S5, and the breaking bond is one of its bonds."""
        r_species = [ARCSpecies(label='R', smiles='[CH2]C(C=C)OS')]
        p_species = [ARCSpecies(label='P', smiles='[O]C(C=C)CS')]
        rxn = ARCReaction(r_species=r_species, p_species=p_species)
        self.assertEqual({product_dict['family'] for product_dict in rxn.product_dicts}, {'intra_OH_migration'})
        pinned = ARCReaction(r_species=r_species, p_species=p_species, family='intra_substitutionS_isomerization')
        self.assertEqual(pinned.family, 'intra_substitutionS_isomerization')
        self.assertEqual({product_dict['family'] for product_dict in pinned.product_dicts},
                         {'intra_substitutionS_isomerization'})
        breaking_bonds, forming_bonds = rxn.get_expected_changing_bonds(
            r_label_dict=rxn.product_dicts[0]['r_label_map'])
        self.assertEqual(breaking_bonds, [(4, 5)])
        self.assertEqual(forming_bonds, [(0, 5)])

    def test_setting_a_family_restricts_already_generated_product_dicts(self):
        """Test that assigning a family restricts product dicts that were already set to that family,
        and discards them only if none of them belong to it"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='OH', smiles='[OH]'),
                                     ARCSpecies(label='HO2', smiles='[O]O')],
                          p_species=[ARCSpecies(label='H2O2', smiles='OO'),
                                     ARCSpecies(label='O', smiles='[O]')])
        rxn.product_dicts = rxn.get_product_dicts(rmg_family_set='all')
        self.assertEqual({product_dict['family'] for product_dict in rxn.product_dicts},
                         {'H_Abstraction', 'Substitution_O'})
        rxn.family = 'Substitution_O'
        self.assertEqual({product_dict['family'] for product_dict in rxn.product_dicts}, {'Substitution_O'})
        rxn.family = 'intra_H_migration'
        with self.assertRaises(ReactionError):
            _ = rxn.product_dicts

    def test_pinning_a_family_that_does_not_match_raises(self):
        """Test that pinning a family which the reaction does not match raises an error"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]C(C=C)OS')],
                          p_species=[ARCSpecies(label='P', smiles='[O]C(C=C)CS')],
                          family='intra_H_migration')
        with self.assertRaises(ReactionError):
            _ = rxn.product_dicts

    def test_the_cope_rearrangement_records_both_families_and_the_rule_choice(self):
        """3-methyl-1,5-hexadiene <=> 1,5-heptadiene matches the [1,3] and the [3,3] shift families;
        the [3,3] one is used, and its atom label map breaks C2-C3 and bonds C0 to C6"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C=CCC(C)C=C')],
                          p_species=[ARCSpecies(label='P', smiles='CC=CCCC=C')])
        with self.assertLogs('arc', level='WARNING') as captured:
            self.assertEqual(rxn.family, '6_membered_central_C-C_shift')
        self.assertIn("['6_membered_central_C-C_shift', '1,3_sigmatropic_rearrangement']", '\n'.join(captured.output))
        self.assertIn('Using 6_membered_central_C-C_shift', '\n'.join(captured.output))
        self.assertEqual(rxn.family_source, 'rule')
        self.assertEqual(rxn.family_candidates, [{'family': '6_membered_central_C-C_shift', 'dropped_by': None},
                                                 {'family': '1,3_sigmatropic_rearrangement', 'dropped_by': None}])
        self.assertEqual(rxn.n_family_candidates, 2)
        breaking_bonds, forming_bonds = rxn.get_expected_changing_bonds(
            r_label_dict=rxn.product_dicts[0]['r_label_map'])
        self.assertEqual([tuple(sorted(bond)) for bond in breaking_bonds], [(2, 3)])
        self.assertEqual([tuple(sorted(bond)) for bond in forming_bonds], [(0, 6)])

    def test_a_single_family_reaction_records_one_candidate(self):
        """A reaction that matches one family keeps it, and the record lists only that family"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
        self.assertEqual(rxn.family, 'H_Abstraction')
        self.assertEqual(rxn.family_source, 'rule')
        self.assertEqual(rxn.family_candidates, [{'family': 'H_Abstraction', 'dropped_by': None}])
        self.assertEqual(rxn.n_family_candidates, 1)

    def test_a_family_dropped_by_the_radical_gate_is_recorded(self):
        """The pentadienyl cyclization also matches a concerted cycloaddition and an intramolecular R-H addition,
        which the radical gate drops"""
        with mock.patch.dict(settings, {'rmg_family_set': 'all'}):
            rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]C=CC=C')],
                              p_species=[ARCSpecies(label='P', smiles='[CH2]C1C=CC1')])
            self.assertEqual(rxn.family, 'Intra_R_Add_Exocyclic')
        self.assertEqual(rxn.family_candidates, [{'family': 'Intra_R_Add_Exocyclic', 'dropped_by': None},
                                                 {'family': 'Intra_2+2_cycloaddition_Cd', 'dropped_by': 'radical gate'},
                                                 {'family': 'Intra_RH_Add_Endocyclic', 'dropped_by': 'radical gate'}])
        self.assertEqual(rxn.n_family_candidates, 1)

    def test_an_overlap_tie_is_recorded_with_the_channel_not_searched(self):
        """The degenerate 1,4-H shift of n-butyl also matches a 1,2 carbon shift that the most specific family
        rule cannot order against it. Both families are recorded, the tie is warned about, and the record names
        the channel that was searched and the one that was not"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')])
        with self.assertLogs('arc', level='WARNING') as captured:
            family = rxn.family
        self.assertIn('overlap tie', '\n'.join(captured.output))
        self.assertEqual({candidate['family'] for candidate in rxn.family_candidates}, {'intra_H_migration', '1,2_shiftC'})
        self.assertEqual(rxn.n_family_candidates, 2)
        self.assertEqual(rxn.family_source, 'rule')
        other = ({'intra_H_migration', '1,2_shiftC'} - {family}).pop()
        self.assertEqual(rxn.family_tie, {'families': [family, other], 'searched': family, 'not_searched': [other]})
        self.assertEqual(ARCReaction(reaction_dict=rxn.as_dict()).family_tie, rxn.family_tie)
        pinned = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                             p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')], family='intra_H_migration')
        self.assertEqual(pinned.family, 'intra_H_migration')
        self.assertIsNone(pinned.family_tie)

    def test_is_identity_reaction(self):
        """Reactants and products that are the same species, counted with stoichiometry, make an identity reaction"""
        n_butyl = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                              p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')])
        self.assertTrue(n_butyl.is_identity_reaction())
        self.assertIsNotNone(n_butyl.family_tie)
        n_nonyl = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCCCCCCC')],
                              p_species=[ARCSpecies(label='P', smiles='[CH2]CCCCCCCC')])
        self.assertTrue(n_nonyl.is_identity_reaction())
        self.assertEqual(n_nonyl.family, '1,2_shiftC')
        self.assertEqual(n_nonyl.n_family_candidates, 1)
        swap = ARCReaction(r_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='CH4', smiles='C')],
                           p_species=[ARCSpecies(label='CH4_b', smiles='C'), ARCSpecies(label='CH3_b', smiles='[CH3]')])
        self.assertTrue(swap.is_identity_reaction())
        isomerization = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCCC')],
                                    p_species=[ARCSpecies(label='P', smiles='C[CH]CCC')])
        self.assertFalse(isomerization.is_identity_reaction())
        abstraction = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'),
                                             ARCSpecies(label='OH', smiles='[OH]')],
                                  p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                             ARCSpecies(label='H2O', smiles='O')])
        self.assertFalse(abstraction.is_identity_reaction())
        unknown = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                              p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')])
        unknown.p_species[0].mol = None
        self.assertFalse(unknown.is_identity_reaction())

    def test_an_identity_reaction_requires_the_same_stereochemistry(self):
        """Wells that differ only in stereochemistry are not the same species, and a well whose stereochemistry
        cannot be read from a geometry is not declared the same as another"""
        cis_xyz = """C    1.5644   -0.4769    0.1209
                     C    0.7126    0.7144   -0.1762
                     C   -0.6277    0.7853   -0.1960
                     C   -1.6088   -0.3090    0.0740
                     H    2.2055   -0.2651    0.9824
                     H    2.2084   -0.6920   -0.7375
                     H    0.9910   -1.3787    0.3439
                     H    1.2676    1.6248   -0.4012
                     H   -1.0768    1.7488   -0.4359
                     H   -1.1406   -1.2659    0.3124
                     H   -2.2492   -0.0294    0.9165
                     H   -2.2463   -0.4563   -0.8034"""
        trans_xyz = """C    1.9453    0.0776   -0.1114
                       C    0.4915    0.0438   -0.4545
                       C   -0.4915   -0.0438    0.4545
                       C   -1.9453   -0.0776    0.1114
                       H    2.4588   -0.7661   -0.5824
                       H    2.1176    0.0228    0.9681
                       H    2.3939    1.0043   -0.4821
                       H    0.2468    0.0948   -1.5133
                       H   -0.2468   -0.0948    1.5133
                       H   -2.4588    0.7661    0.5824
                       H   -2.3939   -1.0043    0.4821
                       H   -2.1176   -0.0228   -0.9681"""
        cis_to_trans = ARCReaction(r_species=[ARCSpecies(label='cis', xyz=cis_xyz)],
                                   p_species=[ARCSpecies(label='trans', xyz=trans_xyz)])
        self.assertTrue(cis_to_trans.r_species[0].is_isomorphic(cis_to_trans.p_species[0]))
        self.assertFalse(cis_to_trans.is_identity_reaction())
        same_well = ARCReaction(r_species=[ARCSpecies(label='cis', xyz=cis_xyz)],
                                p_species=[ARCSpecies(label='cis_b', xyz=cis_xyz)])
        self.assertTrue(same_well.is_identity_reaction())
        no_xyz = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C/C=C\\C')],
                             p_species=[ARCSpecies(label='P', smiles='C/C=C\\C')])
        self.assertFalse(no_xyz.is_identity_reaction())

    def test_n_butyl_from_smiles_is_flagged_at_family_selection(self):
        """The 1,4-H shift of n-butyl, given as SMILES with no geometry, has no possible stereo element, so it is an
        identity reaction by isomorphism alone, and the early WARNING is logged when its family is chosen"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')], family='intra_H_migration')
        self.assertIsNone(get_stereo_geometry(rxn.r_species[0]))
        self.assertIsNone(get_stereo_geometry(rxn.p_species[0]))
        with self.assertLogs('arc', level='WARNING') as captured:
            _ = rxn.product_dicts
        warnings = [record.getMessage() for record in captured.records if 'identity reaction' in record.getMessage()]
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn('The intra_H_migration family will be searched', warnings[0])

    def test_a_2_eicosanol_sized_identity_check_is_bounded(self):
        """The identity check of a well with a stereo center and many equivalent hydrogens finishes fast,
        with bounded memory"""
        reactant = ARCSpecies(label='R', smiles='CCCCCCCCCCCCCCCCCCC(C)O')
        xyz = reactant.get_xyz()
        reactant.initial_xyz = xyz
        product = ARCSpecies(label='P', smiles='CCCCCCCCCCCCCCCCCCC(C)O', xyz=xyz)
        rxn = ARCReaction(r_species=[reactant], p_species=[product])
        tracemalloc.start()
        t0 = time.time()
        try:
            is_identity = rxn.is_identity_reaction()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertTrue(is_identity)
        self.assertLess(time.time() - t0, 10)
        self.assertLess(peak, 50 * 1024 ** 2)

    def test_an_identity_reaction_is_warned_about_once_when_its_family_is_chosen(self):
        """One WARNING per identity reaction, logged when the family is chosen, names the family searched, and is
        not repeated by a flipped copy, a copy, or a reset of the product dicts"""
        for smiles, expected_family in (('[CH2]CCC', None), ('[CH2]CCCCCCCC', '1,2_shiftC')):
            rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles=smiles)],
                              p_species=[ARCSpecies(label='P', smiles=smiles)])
            with self.assertLogs('arc', level='DEBUG') as captured:
                family = rxn.family
                _ = rxn.product_dicts
                flipped = rxn.flip_reaction()
                _ = flipped.family, flipped.product_dicts
                copied = rxn.copy()
                _ = copied.family, copied.product_dicts
                rxn.product_dicts = None
                _ = rxn.product_dicts
            warnings = [record.getMessage() for record in captured.records
                        if record.levelno == logging.WARNING and 'identity reaction' in record.getMessage()]
            self.assertEqual(len(warnings), 1, warnings)
            self.assertIn(rxn.label, warnings[0])
            self.assertIn('do not discriminate the channel', warnings[0])
            self.assertIn(f'The {family} family will be searched', warnings[0])
            if expected_family is not None:
                self.assertEqual(family, expected_family)
        control = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCCC')],
                              p_species=[ARCSpecies(label='P', smiles='C[CH]CCC')])
        with self.assertLogs('arc', level='DEBUG') as captured:
            _ = control.family, control.product_dicts
        self.assertFalse(any('identity reaction' in record.getMessage() for record in captured.records))

    def test_the_identity_warning_of_an_unavailable_family_says_it_is_not_searched(self):
        """The early WARNING of an identity reaction pinned to an unavailable family names the cause"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')], family='intra_H_migration')
        rxn.unavailable_families['intra_H_migration'] = 'Malformed recipe action, line 17'
        with mock.patch.object(rxn, 'get_reaction_family_object', return_value=None), \
                self.assertLogs('arc', level='WARNING') as captured:
            rxn.warn_if_identity_reaction(family='intra_H_migration')
        self.assertEqual(len(captured.records), 1)
        self.assertIn('The intra_H_migration family is unavailable, not searched: Malformed recipe action, line 17',
                      captured.records[0].getMessage())
        self.assertNotIn('will be searched', captured.records[0].getMessage())

    def test_a_restored_rule_choice_recomputes_its_tie(self):
        """A rule choice restored from a restart file keeps its family, and its tie is recomputed from the
        families that match now: dropped when the other channel no longer matches, restored when it does"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')])
        family, tie = rxn.family, rxn.family_tie
        self.assertIsNotNone(tie)
        with mock.patch.dict(settings, {'rmg_family_set': [family]}):
            narrowed = ARCReaction(reaction_dict=rxn.as_dict())
            self.assertEqual(len(narrowed.product_dicts), len(rxn.product_dicts))
        self.assertEqual(narrowed.family, family)
        self.assertEqual(narrowed.n_family_candidates, 1)
        self.assertIsNone(narrowed.family_tie)
        untied_dict = rxn.as_dict()
        untied_dict['family_tie'] = None
        restored = ARCReaction(reaction_dict=untied_dict)
        _ = restored.product_dicts
        self.assertEqual(restored.family_source, 'rule')
        self.assertEqual(restored.family_tie, tie)
        with mock.patch.dict(settings, {'rmg_family_set': ['H_Abstraction']}):
            unmatched = ARCReaction(reaction_dict=rxn.as_dict())
            self.assertEqual(unmatched.product_dicts, list())
        self.assertEqual(unmatched.n_family_candidates, 0)
        self.assertIsNone(unmatched.family_tie)

    def test_a_restored_rule_choice_the_rule_now_ranks_lower_is_not_a_tie(self):
        """A restart file whose rule choice was the [1,3] shift, made before the Cope family was in the set, keeps
        it; the Cope family that the rule now ranks first is not reported as an undecided tie"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C=CCC(C)C=C')],
                          p_species=[ARCSpecies(label='P', smiles='CC=CCCC=C')])
        _ = rxn.family
        reaction_dict = rxn.as_dict()
        reaction_dict.update({'family': '1,3_sigmatropic_rearrangement', 'family_tie': None})
        restored = ARCReaction(reaction_dict=reaction_dict)
        _ = restored.product_dicts
        self.assertEqual(restored.family, '1,3_sigmatropic_rearrangement')
        self.assertEqual(restored.family_source, 'rule')
        self.assertEqual(restored.n_family_candidates, 2)
        self.assertIsNone(restored.family_tie)

    def test_a_restored_rule_choice_behind_only_by_family_order_keeps_its_tie(self):
        """When the restored rule choice is not ranked first only because of the family order, the two families
        are still an overlap tie, now with the other one not searched"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')])
        first = rxn.family
        other = rxn.family_tie['not_searched'][0]
        reaction_dict = rxn.as_dict()
        reaction_dict.update({'family': other, 'family_tie': None})
        restored = ARCReaction(reaction_dict=reaction_dict)
        _ = restored.product_dicts
        self.assertEqual(restored.family, other)
        self.assertEqual(restored.family_tie, {'families': [other, first], 'searched': other, 'not_searched': [first]})

    def test_a_legacy_restart_family_from_an_overlap_tie_gets_the_caveat(self):
        """A restart file from before the record existed may hold a family that the old ranking took from an
        overlap tie, so the caveat is recomputed for it; a family set in the input is the user's choice of channel"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')])
        family, tie = rxn.family, rxn.family_tie
        legacy_dict = {key: val for key, val in rxn.as_dict().items()
                       if key not in ('family_source', 'family_candidates', 'n_family_candidates', 'family_tie')}
        legacy = ARCReaction(reaction_dict=legacy_dict)
        _ = legacy.product_dicts
        self.assertEqual(legacy.family_source, 'restart_legacy')
        self.assertEqual(legacy.family, family)
        self.assertEqual(legacy.family_tie, tie)
        pinned = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                             p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')], family=family)
        _ = pinned.product_dicts
        self.assertIsNone(pinned.family_tie)

    def test_the_korcek_step1_family_keeps_its_place_against_a_ring_path_family(self):
        """Intra_RH_Add_Exocyclic labels more atoms than Korcek_step1, but only on a ring path its recipe
        does not act on, so it is not more specific, and the two make the same bond changes"""
        with mock.patch.dict(settings, {'rmg_family_set': 'all'}):
            rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='CC(OO)CC(C)=O')],
                              p_species=[ARCSpecies(label='P', smiles='CC1CC(C)(O)OO1')])
            self.assertEqual(rxn.family, 'Korcek_step1')
        self.assertEqual(rxn.n_family_candidates, 2)
        self.assertIsNone(rxn.family_tie)

    def test_a_user_family_wins_and_is_recorded_as_input(self):
        """A family set by the user is kept over the rule's choice, and the record says so"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C=CCC(C)C=C')],
                          p_species=[ARCSpecies(label='P', smiles='CC=CCCC=C')],
                          family='1,3_sigmatropic_rearrangement')
        self.assertEqual(rxn.family, '1,3_sigmatropic_rearrangement')
        self.assertEqual({product_dict['family'] for product_dict in rxn.product_dicts}, {'1,3_sigmatropic_rearrangement'})
        self.assertEqual(rxn.family_source, 'input')
        self.assertEqual([candidate['family'] for candidate in rxn.family_candidates],
                         ['6_membered_central_C-C_shift', '1,3_sigmatropic_rearrangement'])
        from_input = ARCReaction(reaction_dict={'label': 'R <=> P', 'family': '1,3_sigmatropic_rearrangement'},
                                 species_list=rxn.r_species + rxn.p_species)
        self.assertEqual(from_input.family_source, 'input')

    def test_the_family_record_survives_a_restart(self):
        """as_dict() and from_dict() keep the family source and candidates, and a restart dict
        written before the record existed is marked as legacy rather than as user input"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C=CCC(C)C=C')],
                          p_species=[ARCSpecies(label='P', smiles='CC=CCCC=C')])
        _ = rxn.family
        reaction_dict = rxn.as_dict()
        self.assertEqual(reaction_dict['family_source'], 'rule')
        restored = ARCReaction(reaction_dict=reaction_dict)
        self.assertEqual(restored.family, '6_membered_central_C-C_shift')
        self.assertEqual(restored.family_source, 'rule')
        self.assertEqual(restored.family_candidates, rxn.family_candidates)
        self.assertEqual(restored.n_family_candidates, 2)
        legacy_dict = {key: val for key, val in reaction_dict.items()
                       if key not in ('family_source', 'family_candidates', 'n_family_candidates')}
        legacy_dict['family'] = '1,3_sigmatropic_rearrangement'
        legacy = ARCReaction(reaction_dict=legacy_dict)
        self.assertEqual(legacy.family, '1,3_sigmatropic_rearrangement')
        self.assertEqual(legacy.family_source, 'restart_legacy')

    def test_replacing_the_product_dicts_clears_the_family_candidates(self):
        """Product dicts set from elsewhere leave the candidate record unknown rather than stale"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C=CCC(C)C=C')],
                          p_species=[ARCSpecies(label='P', smiles='CC=CCCC=C')])
        self.assertEqual(rxn.n_family_candidates, 2)
        rxn.product_dicts = rxn.product_dicts[:1]
        self.assertIsNone(rxn.family_candidates)
        self.assertIsNone(rxn.n_family_candidates)

    def test_setting_a_family_in_code_clears_its_source(self):
        """A family assigned after the rule chose one has no known source"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C=CCC(C)C=C')],
                          p_species=[ARCSpecies(label='P', smiles='CC=CCCC=C')])
        self.assertEqual(rxn.family_source, 'rule')
        rxn.family = '1,3_sigmatropic_rearrangement'
        self.assertIsNone(rxn.family_source)
        self.assertEqual({product_dict['family'] for product_dict in rxn.product_dicts}, {'1,3_sigmatropic_rearrangement'})

    def test_family_own_reverse_is_derived_from_a_pinned_family(self):
        """Test that pinning a family also determines whether that family is its own reverse"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='C2H6', smiles='CC'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='C2H5', smiles='C[CH2]'),
                                     ARCSpecies(label='H2O', smiles='O')],
                          family='H_Abstraction')
        self.assertTrue(rxn.family_own_reverse)
        rxn_2 = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]C(C=C)OS')],
                            p_species=[ARCSpecies(label='P', smiles='[O]C(C=C)CS')],
                            family='intra_OH_migration')
        self.assertFalse(rxn_2.family_own_reverse)
        rxn_3 = ARCReaction(reaction_dict={'label': 'C2H6 + OH <=> C2H5 + H2O',
                                           'r_species': [spc.as_dict() for spc in rxn.r_species],
                                           'p_species': [spc.as_dict() for spc in rxn.p_species],
                                           'family': 'H_Abstraction'})
        self.assertTrue(rxn_3.family_own_reverse)

    def test_charge_property(self):
        """Test determining charge"""
        self.assertEqual(self.rxn1.charge, 0)

    def test_charge_of_a_repeated_charged_reactant_counts_every_occurrence(self):
        """Test that A + A states the charge of both reactant molecules, which the reactant xyz holds"""
        anion = ARCSpecies(label='R1', smiles='[OH-]', charge=-1, multiplicity=1)
        peroxide = ARCSpecies(label='P1', smiles='[O-][O-]', charge=-2, multiplicity=1)
        rxn = ARCReaction(label='R1 + R1 <=> P1 + P2', r_species=[anion],
                          p_species=[peroxide, ARCSpecies(label='P2', smiles='[H][H]')])
        self.assertEqual(rxn.charge, -2)
        mixed = ARCReaction(label='R1 + R2 <=> P3 + P2', r_species=[anion, ARCSpecies(label='R2', smiles='O')],
                            p_species=[ARCSpecies(label='P3', smiles='O[O-]', charge=-1, multiplicity=1),
                                       ARCSpecies(label='P2', smiles='[H][H]')])
        self.assertEqual(mixed.charge, -1)

    def test_multiplicity_property(self):
        """Test determining multiplicity"""
        self.assertEqual(self.rxn1.multiplicity, 2)
        self.assertEqual(self.rxn2.multiplicity, 1)
        self.assertEqual(self.rxn3.multiplicity, 2)
        self.assertEqual(self.rxn4.multiplicity, 3)
        self.assertEqual(self.rxn5.multiplicity, 3)
        self.assertEqual(self.rxn6.multiplicity, 1)
        self.assertEqual(self.rxn7.multiplicity, 3)

        # isomerization
        rxn_1 = ARCReaction(reactants=['nC3H7'], products=['iC3H7'],
                            r_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC')],
                            p_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C')])
        self.assertEqual(rxn_1.multiplicity, 2)
        rxn_2 = ARCReaction(reactants=['CC=O'], products=['C=COH'],
                            r_species=[ARCSpecies(label='CC=O', smiles='CC=O')],
                            p_species=[ARCSpecies(label='C=COH', smiles='C=CO')])
        self.assertEqual(rxn_2.multiplicity, 1)

        # unimolecular
        rxn_3 = ARCReaction(reactants=['H', 'OH'], products=['H2O'],
                            r_species=[ARCSpecies(label='H', smiles='[H]'), ARCSpecies(label='OH', smiles='[OH]')],
                            p_species=[ARCSpecies(label='H2O', smiles='O')])
        self.assertEqual(rxn_3.multiplicity, 1)

        # Reactions for which the multiplicity was wrongly determined before code fixes:
        rxn_4 = ARCReaction(reactants=['H', 'HO2'], products=['OH', 'OH'],
                            r_species=[ARCSpecies(label='H', smiles='[H]'), ARCSpecies(label='HO2', smiles='O[O]')],
                            p_species=[ARCSpecies(label='OH', smiles='[OH]'), ARCSpecies(label='OH', smiles='[OH]')])
        self.assertEqual(rxn_4.multiplicity, 1)

        rxn_5 = ARCReaction(r_species=[ARCSpecies(label='N', smiles='[N]'), ARCSpecies(label='HNO', smiles='N=O')],
                            p_species=[ARCSpecies(label='NO', smiles='[N]=O'),
                                       ARCSpecies(label='NH', smiles='[NH]')])
        self.assertEqual(rxn_5.multiplicity, 4)
        rxn_5 = ARCReaction(r_species=[ARCSpecies(label='N', smiles='[N]'), ARCSpecies(label='HNO', smiles='N=O')],
                            p_species=[ARCSpecies(label='NO', smiles='[N]=O'), ARCSpecies(label='NH', smiles='[NH]')])
        self.assertEqual(rxn_5.multiplicity, 4)

    def test_a_reaction_with_a_well_that_has_no_species_yet_has_no_multiplicity(self):
        """Test that the multiplicity stays unknown, with no error, while a well has no species"""
        label = 'H + OH <=> H2O'
        reactants = {'r_species': [ARCSpecies(label='H', smiles='[H]'), ARCSpecies(label='OH', smiles='[OH]')]}
        products = {'p_species': [ARCSpecies(label='H2O', smiles='O')]}
        for well in (products, reactants):
            with self.subTest(given=list(well)):
                self.assertIsNone(ARCReaction(label=label, **well).get_rxn_multiplicity())
        for well in (dict(), reactants):
            with self.subTest('no error', given=list(well)), self.assertNoLogs('arc', level='ERROR'):
                self.assertIsNone(ARCReaction(label=label, **well).multiplicity)

    def test_a_multiplicity_that_the_species_leave_open_is_reported_as_an_error(self):
        """Test that a reaction whose species allow several multiplicities has none, and that the log names it"""
        label = 'O+ + O2 <=> O2+ + O'
        species = [ARCSpecies(label=spc_label, smiles=smiles, charge=charge, multiplicity=multiplicity)
                   for spc_label, smiles, charge, multiplicity in (('O+', '[O+]', 1, 4), ('O2', '[O][O]', 0, 3),
                                                                   ('O2+', '[O][O+]', 1, 2), ('O', '[O]', 0, 3))]
        rxn = ARCReaction(label=label, r_species=species[:2], p_species=species[2:])
        self.assertEqual([len(well) for well in rxn.get_reactants_and_products()], [2, 2])
        with self.assertLogs('arc', level='INFO') as logs:
            self.assertIsNone(rxn.multiplicity)
        errors = [record.getMessage() for record in logs.records if record.levelno == logging.ERROR]
        self.assertTrue(errors)
        for error in errors:
            self.assertIn(label, error)

    def test_check_charge_balance(self):
        """Test the Reaction check_charge_balance method and the stoichiometric reaction charge"""
        ho = ARCSpecies(label='HO-', smiles='[OH-]', charge=-1)
        ch3oh = ARCSpecies(label='CH3OH', smiles='CO')
        h2o = ARCSpecies(label='H2O', smiles='O')
        ch3o_anion = ARCSpecies(label='CH3O-', smiles='C[O-]', charge=-1)
        ch3o_radical = ARCSpecies(label='CH3O.', smiles='C[O]')

        rxn = ARCReaction(label='HO- + CH3OH <=> H2O + CH3O-', r_species=[ho, ch3oh], p_species=[h2o, ch3o_anion])
        self.assertEqual(rxn.charge, -1)
        self.assertIsNone(rxn.check_charge_balance())

        with self.assertRaises(ReactionError):
            ARCReaction(label='HO- + CH3OH <=> H2O + CH3O.', r_species=[ho, ch3oh], p_species=[h2o, ch3o_radical])

        with self.assertRaises(ReactionError):
            ARCReaction(label='HO- + CH3OH <=> H2O + CH3O-', r_species=[ho, ch3oh], p_species=[h2o, ch3o_anion],
                        charge=0)

        dimerization = ARCReaction(label='NH4+ + NH4+ <=> H2 + N2H62+',
                                   r_species=[ARCSpecies(label='NH4+', smiles='[NH4+]', charge=1)],
                                   p_species=[ARCSpecies(label='H2', smiles='[H][H]'),
                                              ARCSpecies(label='N2H62+', smiles='[NH3+][NH3+]', charge=2)])
        self.assertEqual(len(dimerization.r_species), 1)
        self.assertEqual(dimerization.get_rxn_charge(), 2)
        self.assertEqual(dimerization.charge, 2)

    def test_check_atom_balance(self):
        """Test the Reaction check_atom_balance method"""
        # A normal reaction
        rxn1 = ARCReaction(reactants=['CH4', 'OH'], products=['CH3', 'H2O'],
                           r_species=[ARCSpecies(label='CH4', smiles='C'),
                                      ARCSpecies(label='OH', smiles='[OH]')],
                           p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                      ARCSpecies(label='H2O', smiles='O')])
        self.assertTrue(rxn1.check_atom_balance())

        # A reaction with the same species twice on one side
        rxn3 = ARCReaction(reactants=['CH4', 'OH', 'H2O'], products=['CH3', 'H2O', 'H2O'],
                           r_species=[ARCSpecies(label='CH4', smiles='C'),
                                      ARCSpecies(label='OH', smiles='[OH]'),
                                      ARCSpecies(label='H2O', smiles='O')],
                           p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                      ARCSpecies(label='H2O', smiles='O')])
        self.assertTrue(rxn3.check_atom_balance())

        # Another reaction with the same species twice on one side
        rxn4 = ARCReaction(reactants=['OH', 'OH'], products=['O', 'H2O'],
                           r_species=[ARCSpecies(label='OH', smiles='[OH]')],
                           p_species=[ARCSpecies(label='O', smiles='[O]'),
                                      ARCSpecies(label='H2O', smiles='O')])
        self.assertTrue(rxn4.check_atom_balance())

        # Another reaction with the same species twice on one side, reading from the reaction label
        nh2 = ARCSpecies(label='NH2', smiles='[NH2]')
        h = ARCSpecies(label='H', smiles='[H]')
        n2h3 = ARCSpecies(label='N2H3', smiles='[NH]N')
        rxn_label = 'NH2 + NH2 <=> H + N2H3'
        rxn5 = ARCReaction(reaction_dict={'label': rxn_label}, species_list=[nh2, h, n2h3])
        self.assertTrue(rxn5.check_atom_balance())
        rxn5_flipped = rxn5.flip_reaction()
        self.assertTrue(rxn5_flipped.check_atom_balance())

        # Legitimate reactions that previously failed in the atom balance test
        rxn6 = ARCReaction(reactants=['NH', '[O-][N+](=N)N'], products=['NH2', '[N-]=[N+]([O])N'],
                           r_species=[ARCSpecies(label='NH', smiles='[NH]'),
                                      ARCSpecies(label='[O-][N+](=N)N', smiles='[O-][N+](=N)N')],
                           p_species=[ARCSpecies(label='NH2', smiles='[NH2]'),
                                      ARCSpecies(label='[N-]=[N+]([O])N', smiles='[N-]=[N+]([O])N')])
        self.assertTrue(rxn6.check_atom_balance())

        rxn7 = ARCReaction(reactants=['N3O2', 'HON'], products=['NO', 'HN3O2'],
                           r_species=[ARCSpecies(label='N3O2', smiles='[N-]=[N+](N=O)[O]'),
                                      ARCSpecies(label='HON', smiles='[OH+]=[N-]')],
                           p_species=[ARCSpecies(label='NO', smiles='[N]=O'),
                                      ARCSpecies(label='HN3O2', smiles='[O-][N+](=N)N=O')])
        self.assertTrue(rxn7.check_atom_balance())

        # A reaction that involves charged species
        rxn8 = ARCReaction(reactants=['C6CNC3', 'OH'], products=['C6COH', 'NC3'],
                           r_species=[ARCSpecies(label='C6CNC3', smiles='c1ccccc1C[N+](C)(C)C', charge=1, multiplicity=1),
                                      ARCSpecies(label='OH', smiles='[OH-]', charge=-1, multiplicity=1)],
                           p_species=[ARCSpecies(label='C6COH', smiles='c1ccccc1CO'),
                                      ARCSpecies(label='NC3', smiles='CN(C)C')])
        self.assertTrue(rxn8.check_atom_balance())

        # A *non*-balanced reaction
        with self.assertRaises(ReactionError):
            ARCReaction(reactants=['CH4', 'OH'], products=['CH4', 'H2O'],
                        r_species=[ARCSpecies(label='CH4', smiles='C'),
                                   ARCSpecies(label='OH', smiles='[OH]')],
                        p_species=[ARCSpecies(label='CH4', smiles='C'),
                                   ARCSpecies(label='H2O', smiles='O')])

    def test_check_atom_balance_does_not_generate_conformers(self):
        """Test that the Reaction check_atom_balance method does not generate a 3D conformer"""
        def explode(*args, **kwargs):
            raise AssertionError('check_atom_balance generated a 3D conformer')

        original_get_cheap_conformer = ARCSpecies.get_cheap_conformer
        original_generate_conformers = ARCSpecies.generate_conformers
        ARCSpecies.get_cheap_conformer, ARCSpecies.generate_conformers = explode, explode
        try:
            ch4 = ARCSpecies(label='CH4', smiles='C')
            oh = ARCSpecies(label='OH', smiles='[OH]')
            ch3 = ARCSpecies(label='CH3', smiles='[CH3]')
            h2o = ARCSpecies(label='H2O', smiles='O')
            rxn = ARCReaction(r_species=[ch4, oh], p_species=[ch3, h2o])
            self.assertTrue(rxn.check_atom_balance())
            # None of the species were given coordinates, and none were generated either.
            for spc in [ch4, oh, ch3, h2o]:
                self.assertIsNone(spc.cheap_conformer)
                self.assertIsNone(spc.get_xyz(generate=False))
            # An imbalance is still detected without any coordinates.
            with self.assertRaises(ReactionError):
                ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                            p_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='H2O', smiles='O')])
        finally:
            ARCSpecies.get_cheap_conformer = original_get_cheap_conformer
            ARCSpecies.generate_conformers = original_generate_conformers

    def test_check_atom_balance_when_conformer_generation_fails(self):
        """Test that an imbalance is caught even for a species no conformer can be generated for.

        A species whose graph is valid but which the force field cannot embed, e.g. a strained cage,
        leaves get_xyz(generate=True) returning None. The check used to empty the well and pass such
        a reaction silently; it now reads the element symbols off the 2D graph, which is what they
        were going to be counted from anyway, and catches the imbalance.
        """
        def fail_to_generate(*args, **kwargs):
            return None

        original_get_cheap_conformer = ARCSpecies.get_cheap_conformer
        original_generate_conformers = ARCSpecies.generate_conformers
        ARCSpecies.get_cheap_conformer, ARCSpecies.generate_conformers = fail_to_generate, fail_to_generate
        try:
            unembeddable = ARCSpecies(label='CH4', smiles='C')
            self.assertIsNone(unembeddable.get_xyz(generate=True))
            with self.assertRaises(ReactionError):
                ARCReaction(r_species=[unembeddable, ARCSpecies(label='OH', smiles='[OH]')],
                            p_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='H2O', smiles='O')])
            # A balanced reaction built from the same unembeddable species is still accepted.
            rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                              p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
            self.assertTrue(rxn.check_atom_balance())
        finally:
            ARCSpecies.get_cheap_conformer = original_get_cheap_conformer
            ARCSpecies.generate_conformers = original_generate_conformers

    def test_check_atom_balance_species_shapes(self):
        """Test the Reaction check_atom_balance method for all species shapes that reach it"""
        h2o_xyz = {'symbols': ('O', 'H', 'H'), 'isotopes': (16, 1, 1),
                   'coords': ((0.0, 0.0, 0.1), (0.0, 0.8, -0.5), (0.0, -0.8, -0.5))}
        ch4_adjlist = """1 C u0 p0 c0 {2,S} {3,S} {4,S} {5,S}
2 H u0 p0 c0 {1,S}
3 H u0 p0 c0 {1,S}
4 H u0 p0 c0 {1,S}
5 H u0 p0 c0 {1,S}"""

        # 1. Species with a 2D graph and no coordinates (the common case, e.g., from SMILES).
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
        self.assertTrue(rxn.check_atom_balance())

        # 2. Species defined by an adjacency list.
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', adjlist=ch4_adjlist),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
        self.assertTrue(rxn.check_atom_balance())

        # 3. A species defined only by coordinates, with no 2D graph at all.
        h2o_no_mol = ARCSpecies(label='H2O', xyz=h2o_xyz)
        h2o_no_mol.mol, h2o_no_mol.mol_list = None, None
        self.assertIsNone(h2o_no_mol.mol)
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), h2o_no_mol])
        self.assertTrue(rxn.check_atom_balance())
        h2o_no_mol_2 = ARCSpecies(label='H2O', xyz=h2o_xyz)
        h2o_no_mol_2.mol, h2o_no_mol_2.mol_list = None, None
        with self.assertRaises(ReactionError):
            ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                        p_species=[ARCSpecies(label='CH4', smiles='C'), h2o_no_mol_2])

        # 4. A species with neither coordinates nor a 2D graph: the check is skipped, as before.
        empty = ARCSpecies(label='H2O', xyz=h2o_xyz)
        empty.mol, empty.mol_list, empty.final_xyz, empty.initial_xyz, empty.conformers = None, None, None, None, list()
        empty.most_stable_conformer, empty.cheap_conformer = None, None
        self.assertEqual(empty.get_xyz(generate=False), None)
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH4', smiles='C'), empty])
        self.assertTrue(rxn.check_atom_balance())

        # 5. A species with resonance structures: element counts are invariant under resonance.
        c4h7 = ARCSpecies(label='C4H7', smiles='[CH2]C=CC')
        self.assertGreater(len(c4h7.mol_list), 1)
        for mol in c4h7.mol_list:
            self.assertEqual(len(mol.atoms), len(c4h7.mol.atoms))
        rxn = ARCReaction(r_species=[c4h7, ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='C4H6', smiles='C=CC=C'),
                                     ARCSpecies(label='H2O', smiles='O')])
        self.assertTrue(rxn.check_atom_balance())

        # 6. A TS species, both with and without coordinates.
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
        ts_xyz = {'symbols': ('C', 'H', 'H', 'H', 'H', 'O', 'H'), 'isotopes': (12, 1, 1, 1, 1, 16, 1),
                  'coords': ((0.0, 0.0, 0.0), (1.09, 0.0, 0.0), (-0.36, 1.03, 0.0), (-0.36, -0.51, 0.89),
                             (-0.36, -0.51, -0.89), (0.0, 0.0, 2.5), (0.0, 0.0, 3.5))}
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, xyz=ts_xyz)
        self.assertTrue(rxn.check_atom_balance())
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True)
        self.assertTrue(rxn.check_atom_balance())

        # 7. A TS species in a well: it reports no coordinates, and its graph is not used as a
        #    fallback, so the well is empty and the check is skipped even though the graph would
        #    have made the reaction unbalanced. This mirrors ARCSpecies.get_xyz(generate=True).
        ts_in_well = ARCSpecies(label='ts_in_well', is_ts=True, smiles='CC')
        self.assertIsNone(ts_in_well.get_xyz(generate=False))
        rxn = ARCReaction(r_species=[ts_in_well, ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='H2O', smiles='O')])
        self.assertTrue(rxn.check_atom_balance())

        # 8. Species carrying coordinates use them, not the graph.
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C', xyz=self.ch4_xyz),
                                     ARCSpecies(label='OH', smiles='[OH]', xyz=self.oh_xyz)],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]', xyz=self.ch3_xyz),
                                     ARCSpecies(label='H2O', xyz=h2o_xyz)])
        self.assertTrue(rxn.check_atom_balance())

    def test_get_atom_balance_entry(self):
        """Test the _get_atom_balance_entry() function"""
        # From a 2D graph, without generating a conformer.
        ch4 = ARCSpecies(label='CH4', smiles='C')
        entry = _get_atom_balance_entry(species=ch4)
        self.assertEqual(sorted(line.split()[0] for line in entry.splitlines()), ['C', 'H', 'H', 'H', 'H'])
        self.assertIsNone(ch4.cheap_conformer)

        # From available coordinates.
        ch4_with_xyz = ARCSpecies(label='CH4', smiles='C', xyz=self.ch4_xyz)
        self.assertEqual(_get_atom_balance_entry(species=ch4_with_xyz),
                         xyz_to_str(ch4_with_xyz.get_xyz(generate=False)))

        # From ``mol_list`` when ``mol`` was cleared, mirroring the
        # ``self.mol is not None or self.mol_list is not None`` guard of ARCSpecies.get_xyz().
        mol_list_only = ARCSpecies(label='CH4', smiles='C')
        mol_list_only.mol = None
        self.assertIsNotNone(mol_list_only.mol_list)
        self.assertEqual(sorted(line.split()[0] for line in
                                _get_atom_balance_entry(species=mol_list_only).splitlines()),
                         ['C', 'H', 'H', 'H', 'H'])
        # The same state on a monoatomic, which reaches check_atom_balance() through a whole
        # reaction. A monoatomic is served from its coordinates rather than from its graph, since
        # ARCSpecies populates final_xyz for one on construction, so only the element is asserted.
        h_mol_list_only = ARCSpecies(label='H', smiles='[H]')
        h_mol_list_only.mol = None
        self.assertEqual([line.split()[0] for line in
                          _get_atom_balance_entry(species=h_mol_list_only).splitlines()], ['H'])
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), h_mol_list_only],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                     ARCSpecies(label='H2', smiles='[H][H]')])
        self.assertTrue(rxn.check_atom_balance())

        # Neither coordinates nor a graph.
        empty = ARCSpecies(label='CH4', smiles='C')
        empty.mol, empty.mol_list = None, None
        self.assertEqual(_get_atom_balance_entry(species=empty), '')

        # A TS without coordinates never falls back to its graph.
        ts = ARCSpecies(label='ts_no_xyz', is_ts=True, smiles='C')
        self.assertEqual(_get_atom_balance_entry(species=ts), '')

    def test_check_atom_balance_does_not_seed_coordinates(self):
        """Test that constructing a reaction leaves its graph-only species without coordinates.

        check_atom_balance() used to call get_xyz(generate=True) on every species, so every
        reaction species silently acquired a force field geometry on construction. The scheduler
        reads exactly that state through get_xyz(generate=False) when deciding whether to run
        conformer jobs or to go straight to freq/sp, so the absence of the side effect is a
        contract rather than an implementation detail.
        """
        r_species = [ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')]
        p_species = [ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')]
        rxn = ARCReaction(r_species=r_species, p_species=p_species)
        self.assertTrue(rxn.check_atom_balance())
        for species in r_species + p_species:
            self.assertIsNone(species.get_xyz(generate=False), msg=f'{species.label} got coordinates')
            self.assertIsNone(species.cheap_conformer, msg=f'{species.label} got a cheap conformer')
            self.assertEqual(species.conformers, list(), msg=f'{species.label} got conformers')

        # A monoatomic is the documented exception: ARCSpecies populates its final_xyz on
        # construction, before any reaction exists, since an atom has nothing to optimize.
        h = ARCSpecies(label='H', smiles='[H]')
        self.assertIsNotNone(h.get_xyz(generate=False))

    def test_get_species_count(self):
        """Test the get_species_count() method"""
        rxn1 = ARCReaction(reactants=['CH4', 'OH', 'H2O'], products=['CH3', 'H2O', 'H2O'])
        spc1 = ARCSpecies(label='OH', smiles='[OH]')
        spc2 = ARCSpecies(label='H2O', smiles='O')
        # check by species
        self.assertEqual(rxn1.get_species_count(species=spc1, well=0), 1)
        self.assertEqual(rxn1.get_species_count(species=spc1, well=1), 0)
        self.assertEqual(rxn1.get_species_count(species=spc2, well=0), 1)
        self.assertEqual(rxn1.get_species_count(species=spc2, well=1), 2)
        # check by label
        self.assertEqual(rxn1.get_species_count(label=spc1.label, well=0), 1)
        self.assertEqual(rxn1.get_species_count(label=spc1.label, well=1), 0)
        self.assertEqual(rxn1.get_species_count(label=spc2.label, well=0), 1)
        self.assertEqual(rxn1.get_species_count(label=spc2.label, well=1), 2)

        h2nn = ARCSpecies(label='H2NN(T)', smiles='[N]N')
        n2h2 = ARCSpecies(label='N2H4', smiles='NN')
        n2h3 = ARCSpecies(label='N2H3', smiles='[NH]N')
        rxn2 = ARCReaction(r_species=[h2nn, n2h2], p_species=[n2h3, n2h3])
        self.assertEqual(rxn2.get_species_count(label=n2h3.label, well=1), 2)

    def test_get_reactants_xyz_repeated_species(self):
        """Test that a reactant appearing twice (e.g. OH + OH) contributes all of its atoms,
        even though r_species holds a single deduplicated entry for it."""
        oh = ARCSpecies(label='R1', smiles='[OH]',
                        xyz={'coords': ((0.0, 0.0, 0.109), (0.0, 0.0, -0.868)),
                             'isotopes': (16, 1), 'symbols': ('O', 'H')})
        h2o = ARCSpecies(label='P1', smiles='O')
        o = ARCSpecies(label='P2', smiles='[O]')
        rxn = ARCReaction(r_species=[oh, oh], p_species=[h2o, o])
        self.assertEqual(len(rxn.r_species), 1)
        self.assertEqual(rxn.get_species_count(species=oh, well=0), 2)
        reactants_xyz = rxn.get_reactants_xyz(return_format='dict')
        self.assertEqual(len(reactants_xyz['symbols']), 4)
        self.assertEqual(sorted(reactants_xyz['symbols']), ['H', 'H', 'O', 'O'])

    def test_get_products_xyz_align_to_reactants(self):
        """Test superimposing (Kabsch) each product fragment onto the reactant atoms it maps to.

        Uses a Retroene reaction, 1-nonene <=> propene + 1-hexene, with geometries optimized at
        b3lyp/def2tzvp (benchmark reaction 15, where the unaligned side-by-side product placement
        made the NEB TS search fail).
        """
        r1_xyz = """C      -3.83139100    1.58621200    0.02329400
                    C      -3.43540600    0.41614000   -0.46259900
                    C      -2.93481400   -0.74415900    0.34478600
                    C      -1.52816700   -1.22052800   -0.05645000
                    C      -0.41588500   -0.21779800    0.24986900
                    C       0.97390000   -0.71215800   -0.15234900
                    C       2.09258900    0.28184200    0.16032500
                    C       3.48292800   -0.20952200   -0.24386500
                    C       4.59394000    0.78979900    0.07307100
                    H      -4.19058800    2.37805600   -0.62203000
                    H      -3.81427900    1.79422800    1.08767700
                    H      -3.47002700    0.25827600   -1.53921100
                    H      -2.94968700   -0.48608600    1.40816900
                    H      -3.62866600   -1.58322100    0.21677300
                    H      -1.31819900   -2.16138000    0.46232100
                    H      -1.52205200   -1.45660300   -1.12673500
                    H      -0.42318700    0.00802100    1.32278000
                    H      -0.62642100    0.72857300   -0.25799900
                    H       0.98055200   -0.93637100   -1.22542800
                    H       1.18263100   -1.66132200    0.35509100
                    H       1.88474900    1.23142400   -0.34645000
                    H       2.08801000    0.50583500    1.23351600
                    H       3.69078500   -1.15820200    0.26261000
                    H       3.48816900   -0.43218700   -1.31627900
                    H       4.63714600    1.00580500    1.14363500
                    H       4.43288500    1.73740200   -0.44722900
                    H       5.57201700    0.40878200   -0.22770000"""
        p1_xyz = """C      -1.27817900    0.21971600    0.00000000
                    C      -0.13370800   -0.45221200    0.00000000
                    C       1.23091500    0.16223300   -0.00000000
                    H      -1.30042200    1.30417000   -0.00000000
                    H      -2.23454000   -0.28763900    0.00000000
                    H      -0.16601400   -1.53908400    0.00000000
                    H       1.80352500   -0.15394700    0.87705300
                    H       1.80352500   -0.15394800   -0.87705300
                    H       1.17975600    1.25202200   -0.00000000"""
        p2_xyz = """C      -2.28281200   -0.96753000   -0.08325200
                    C      -1.68350800    0.20738700   -0.23396200
                    C      -0.62778500    0.77443700    0.66729800
                    C       0.67283300    1.14948200   -0.06668000
                    C       1.43771100   -0.02576000   -0.68551200
                    C       2.01501300   -1.00793000    0.33384800
                    H      -3.04564500   -1.30958000   -0.77140800
                    H      -2.03565900   -1.63020700    0.73913100
                    H      -1.96704100    0.83397800   -1.07787300
                    H      -1.02048300    1.68349000    1.13763000
                    H      -0.42171600    0.07318200    1.47994900
                    H       1.32888900    1.67513800    0.63503000
                    H       0.43103400    1.87025800   -0.85483600
                    H       2.25455500    0.37723600   -1.29174700
                    H       0.78168900   -0.56283200   -1.37689900
                    H       1.23248100   -1.50203400    0.91261600
                    H       2.59491900   -1.78939300   -0.16121100
                    H       2.67826400   -0.49975800    1.03917900"""
        r_1 = ARCSpecies(label='C9H18', smiles='C=CCCCCCCC', xyz=r1_xyz)
        p_1 = ARCSpecies(label='C3H6', smiles='C=CC', xyz=p1_xyz)
        p_2 = ARCSpecies(label='C6H12', smiles='C=CCCCC', xyz=p2_xyz)
        rxn = ARCReaction(r_species=[r_1], p_species=[p_1, p_2])
        # Pin the atom map (as computed by ARC's mapping driver for these geometries) so this test
        # does not depend on the mapping backend.
        atom_map = [2, 1, 0, 9, 10, 11, 12, 13, 14, 8, 6, 5, 4, 3, 15, 16, 7, 17, 19, 18, 20, 21,
                    22, 23, 25, 24, 26]
        rxn.atom_map = atom_map
        reactants_xyz = rxn.get_reactants_xyz(return_format='dict')
        default_xyz = rxn.get_products_xyz(return_format='dict')
        aligned_xyz = rxn.get_products_xyz(return_format='dict', align_to_reactants=True)
        # Both placements are ordered as the reactants via the atom map.
        self.assertEqual(default_xyz['symbols'], reactants_xyz['symbols'])
        self.assertEqual(aligned_xyz['symbols'], reactants_xyz['symbols'])
        # The aligned placement is substantially closer to the reactant geometry
        # (2.47 vs. 1.86 Angstrom for these geometries).
        r_coords = np.array(reactants_xyz['coords'])
        default_rmsd = calc_rmsd(np.array(default_xyz['coords']), r_coords)
        aligned_rmsd = calc_rmsd(np.array(aligned_xyz['coords']), r_coords)
        self.assertGreater(default_rmsd, 2.3)
        self.assertLess(aligned_rmsd, 2.0)
        self.assertLess(aligned_rmsd, default_rmsd - 0.4)

        # The aligned placement has no inter-fragment atomic clash, while the default side-by-side
        # placement puts two atoms of different fragments 0.26 Angstrom apart for this reaction.
        p1_indices = [r_i for r_i in range(27) if atom_map[r_i] < 9]
        p2_indices = [r_i for r_i in range(27) if atom_map[r_i] >= 9]

        def min_inter_fragment_distance(xyz_dict):
            coords = np.array(xyz_dict['coords'])
            diffs = coords[p1_indices][:, None, :] - coords[p2_indices][None, :, :]
            return float(np.linalg.norm(diffs, axis=2).min())

        self.assertLess(min_inter_fragment_distance(default_xyz), 0.5)
        self.assertGreater(min_inter_fragment_distance(aligned_xyz), 1.5)

        # Identity sanity check: product fragments cut out of the reactant geometry itself
        # (then arbitrarily rotated and translated) must be placed back exactly onto the reactant.
        inverse_map = [0] * len(atom_map)
        for r_i, p_i in enumerate(atom_map):
            inverse_map[p_i] = r_i
        rotation = Rotation.from_euler('zyx', [113, -40, 62], degrees=True)
        cut_species = list()
        for label, smiles, start, size in [('C3H6_cut', 'C=CC', 0, 9), ('C6H12_cut', 'C=CCCCC', 9, 18)]:
            coords = np.array([reactants_xyz['coords'][inverse_map[p_i]] for p_i in range(start, start + size)])
            coords = rotation.apply(coords) + np.array([5.0, -3.0, 1.0])
            spc = ARCSpecies(label=label, smiles=smiles)
            spc.final_xyz = {'symbols': tuple(reactants_xyz['symbols'][inverse_map[p_i]]
                                              for p_i in range(start, start + size)),
                             'isotopes': tuple(reactants_xyz['isotopes'][inverse_map[p_i]]
                                               for p_i in range(start, start + size)),
                             'coords': tuple(tuple(coord) for coord in coords)}
            cut_species.append(spc)
        rxn_identity = ARCReaction(r_species=[r_1], p_species=cut_species)
        rxn_identity.atom_map = atom_map
        identity_xyz = rxn_identity.get_products_xyz(return_format='dict', align_to_reactants=True)
        identity_rmsd = calc_rmsd(np.array(identity_xyz['coords']), r_coords)
        self.assertAlmostEqual(identity_rmsd, 0.0, places=5)

        # An invalid atom map cannot be used for alignment (the helper falls back to ``None``).
        rxn.atom_map = list(range(26))
        self.assertIsNone(rxn._get_products_xyz_aligned_to_reactants(products=[p_1, p_2]))

    def test_reverse_reaction_of_repeated_species(self):
        """Test that the reverse of a reaction with a repeated species (OH + OH <=> H2O + O) stays
        atom-balanced when its label lists are expanded by get_species_count, as consumers building
        the reverse reaction from the deduplicated reactants/products lists do."""
        oh = ARCSpecies(label='R1', smiles='[OH]', multiplicity=2)
        h2o = ARCSpecies(label='P1', smiles='O', multiplicity=1)
        o = ARCSpecies(label='P2', smiles='[O]', multiplicity=3)
        fwd = ARCReaction(label='R1 + R1 <=> P1 + P2', r_species=[oh, oh], p_species=[h2o, o])
        rev_reactants = [lbl for lbl in fwd.products for _ in range(fwd.get_species_count(label=lbl, well=1))]
        rev_products = [lbl for lbl in fwd.reactants for _ in range(fwd.get_species_count(label=lbl, well=0))]
        self.assertEqual(rev_products, ['R1', 'R1'])
        rev = ARCReaction(r_species=fwd.p_species, p_species=fwd.r_species,
                          reactants=rev_reactants, products=rev_products)
        self.assertEqual(rev.label, 'P1 + P2 <=> R1 + R1')

    def test_get_reactants_and_products(self):
        """Test getting reactants and products"""
        self.rxn1.remove_dup_species()
        reactants, products = self.rxn1.get_reactants_and_products()
        for spc in reactants + products:
            self.assertIsInstance(spc, ARCSpecies)
        self.assertEqual(len(reactants), 2)
        self.assertEqual(len(products), 2)

        reactants, products = self.rxn5.get_reactants_and_products()
        for spc in reactants + products:
            self.assertIsInstance(spc, ARCSpecies)
        self.assertEqual(len(reactants), 2)
        self.assertEqual(len(products), 2)
        self.assertEqual(reactants[0].label, reactants[1].label)

        h2nn = ARCSpecies(label='H2NN(T)', smiles='[N]N')
        n2h2 = ARCSpecies(label='N2H4', smiles='NN')
        n2h3 = ARCSpecies(label='N2H3', smiles='[NH]N')
        rxn1 = ARCReaction(r_species=[h2nn, n2h2], p_species=[n2h3, n2h3])
        reactants, products = rxn1.get_reactants_and_products(return_copies=False)
        self.assertEqual(len(reactants), 2)
        self.assertEqual(len(products), 2)
        self.assertIs(products[0], products[1])
        reactants, products = rxn1.get_reactants_and_products(return_copies=True)
        self.assertEqual(len(reactants), 2)
        self.assertEqual(len(products), 2)
        self.assertIsNot(products[0], products[1])

    def test_get_expected_changing_bonds(self):
        """Test the get_expected_changing_bonds() method."""
        expected_breaking_bonds, expected_forming_bonds = self.rxn11.get_expected_changing_bonds(
            r_label_dict={'*1': 1, '*2': 2, '*3': 6})
        self.assertEqual(expected_breaking_bonds, [(2, 6)])
        self.assertEqual(expected_forming_bonds, [(1, 6)])
        # Passing the reaction's own family explicitly should give identical results.
        expected_breaking_bonds, expected_forming_bonds = self.rxn11.get_expected_changing_bonds(
            r_label_dict={'*1': 1, '*2': 2, '*3': 6}, family='intra_H_migration')
        self.assertEqual(expected_breaking_bonds, [(2, 6)])
        self.assertEqual(expected_forming_bonds, [(1, 6)])
        # Passing a different family should use that family's recipe.
        expected_breaking_bonds, expected_forming_bonds = self.rxn11.get_expected_changing_bonds(
            r_label_dict={'*1': 1, '*2': 2, '*3': 6}, family='H_Abstraction')
        self.assertEqual(expected_breaking_bonds, [(1, 2)])
        self.assertEqual(expected_forming_bonds, [(2, 6)])
        # A recipe label missing from r_label_dict raises a KeyError (callers guard against this).
        with self.assertRaises(KeyError):
            self.rxn11.get_expected_changing_bonds(r_label_dict={'*1': 1, '*2': 2}, family='H_Abstraction')

    def test_get_number_of_atoms_in_reaction_zone(self):
        """Test the get_number_of_atoms_in_reaction_zone() method."""
        self.assertEqual(self.rxn1.get_number_of_atoms_in_reaction_zone(), 3)  # H_Abstraction
        self.assertEqual(self.rxn2.get_number_of_atoms_in_reaction_zone(), 4)  # Disprop
        self.assertEqual(self.rxn3.get_number_of_atoms_in_reaction_zone(), 3)
        self.assertEqual(self.rxn4.get_number_of_atoms_in_reaction_zone(), 3)
        self.assertEqual(self.rxn5.get_number_of_atoms_in_reaction_zone(), 3)
        self.assertEqual(self.rxn6.get_number_of_atoms_in_reaction_zone(), 4)  # Disprop
        self.assertEqual(self.rxn7.get_number_of_atoms_in_reaction_zone(), 3)
        self.assertEqual(self.rxn8.get_number_of_atoms_in_reaction_zone(), 3)
        self.assertEqual(self.rxn9.get_number_of_atoms_in_reaction_zone(), 5)  # HO2_Elimination_from_PeroxyRadical
        self.assertEqual(self.rxn10.get_number_of_atoms_in_reaction_zone(), 3)
        self.assertEqual(self.rxn11.get_number_of_atoms_in_reaction_zone(), 3)

    def test_get_reactants_xyz(self):
        """Test getting a combined string/dict representation of the cartesian coordinates of all reactant species"""
        ch3nh2_xyz = {'coords': ((-0.5734111454228507, 0.0203516083213337, 0.03088703933770556),
                                 (0.8105595891860601, 0.00017446498908627427, -0.4077728757313545),
                                 (-1.1234549667791063, -0.8123899006368857, -0.41607711106038836),
                                 (-0.6332220120842996, -0.06381791823047896, 1.1196983583774054),
                                 (-1.053200912106195, 0.9539501896695028, -0.27567270246542575),
                                 (1.3186422395164141, 0.7623906284020254, 0.038976118645639976),
                                 (1.2540872076899663, -0.8606590725145833, -0.09003882710357966)),
                      'isotopes': (12, 14, 1, 1, 1, 1, 1),
                      'symbols': ('C', 'N', 'H', 'H', 'H', 'H', 'H')}
        ch2nh2_xyz = {'coords': ((0.6919493009211066, 0.054389375309083846, 0.02065422596281878),
                                 (1.3094508022837807, -0.830934909576592, 0.14456347719459348),
                                 (1.1649142139806816, 1.030396183273415, 0.08526955368597328),
                                 (-0.7278194451655412, -0.06628299353512612, -0.30657582460750543),
                                 (-1.2832757211903472, 0.7307667658607352, 0.00177732009031573),
                                 (-1.155219150829674, -0.9183344213315149, 0.05431124767380799)),
                      'isotopes': (12, 1, 1, 14, 1, 1),
                      'symbols': ('C', 'H', 'H', 'N', 'H', 'H')}
        r_1 = ARCSpecies(label='H', smiles='[H]', xyz={'coords': ((0, 0, 0),), 'isotopes': (1,), 'symbols': ('H',)})
        r_2 = ARCSpecies(label='CH3NH2', smiles='CN', xyz=ch3nh2_xyz)
        p_1 = ARCSpecies(label='H2', smiles='[H][H]', xyz=self.h2_xyz)
        p_2 = ARCSpecies(label='CH2NH2', smiles='[CH2]N', xyz=ch2nh2_xyz)
        rxn_1 = ARCReaction(reactants=['H', 'CH3NH2'], products=['H2', 'CH2NH2'],
                            r_species=[r_1, r_2], p_species=[p_1, p_2])
        reactants_xyz_str = rxn_1.get_reactants_xyz()
        reactants_xyz_dict = rxn_1.get_reactants_xyz(return_format='dict')
        expected_reactants_xyz_str = """H      -0.33027713    0.00000000    0.00000000
C      -0.69896689    0.01307198    0.19065646
N       0.68500384   -0.00710516   -0.24800345
H      -1.24901071   -0.81966953   -0.25630769
H      -0.75877776   -0.07109755    1.27946778
H      -1.17875666    0.94667056   -0.11590328
H       1.19308649    0.75511100    0.19874554
H       1.12853146   -0.86793870    0.06973060"""
        expected_reactants_xyz_dict = {'symbols': ('H', 'C', 'N', 'H', 'H', 'H', 'H', 'H'),
                                       'isotopes': (1, 12, 14, 1, 1, 1, 1, 1),
                                       'coords': ((-0.33027712709756135, 0.0, 0.0),
                                                  (-0.6989668914012912, 0.013071980537625375, 0.19065646408548478),
                                                  (0.6850038432076195, -0.00710516279462205, -0.2480034509835753),
                                                  (-1.249010712757547, -0.8196695284205939, -0.25630768631260914),
                                                  (-0.7587777580627402, -0.07109754601418727, 1.2794677831251846),
                                                  (-1.1787566580846356, 0.9466705618857946, -0.11590327771764654),
                                                  (1.1930864935379737, 0.7551110006183172, 0.19874554339341918),
                                                  (1.1285314617115256, -0.8679387002982916, 0.06973059764419955))}
        self.assertEqual(reactants_xyz_str, expected_reactants_xyz_str)
        self.assertEqual(reactants_xyz_dict, expected_reactants_xyz_dict)

        c2h5o3_xyz = {'coords': ((-1.3476727508427788, -0.49923624257482285, -0.3366372557370102),
                                 (-0.11626816111736853, 0.3110915299407186, 0.018860985632263887),
                                 (0.7531175607750088, 0.3366822240291409, -1.1050387236863213),
                                 (0.5228736844989644, -0.3049881931104616, 1.1366016759286774),
                                 (1.8270658637404131, 0.34102014147584997, 1.2684162942337813),
                                 (-2.039181700362481, -0.5535509846570477, 0.5100031541057821),
                                 (-1.865025875161301, -0.06806929272376178, -1.1994046923960628),
                                 (-1.0711960095793496, -1.5264629385419055, -0.6002175107608478),
                                 (-0.40133538695862053, 1.3357900487643664, 0.28224155088545305),
                                 (1.3942569570346546, 1.035594500292526, -0.8890721851777293)),
                      'isotopes': (12, 12, 16, 16, 16, 1, 1, 1, 1, 1),
                      'symbols': ('C', 'C', 'O', 'O', 'O', 'H', 'H', 'H', 'H', 'H')}
        c2h4o_xyz = {'coords': ((-0.6485165220711699, -0.036287809639473964, -0.040072327958319325),
                                (0.8441328059817381, 0.04088405476411104, 0.05352861712992162),
                                (1.4799812732494606, 1.0748679945888888, -0.1224478071645769),
                                (-1.0603388058764294, 0.9464876376852732, -0.28238370478893315),
                                (-0.9213427138232859, -0.7478396768473443, -0.8228167900899559),
                                (-1.0499663443190728, -0.37234114306362315, 0.9187474043028493),
                                (1.3560503068587568, -0.9057710574878411, 0.29544460856901716)),
                     'isotopes': (12, 12, 16, 1, 1, 1, 1),
                     'symbols': ('C', 'C', 'O', 'H', 'H', 'H', 'H')}
        ho2_xyz = {'coords': ((0.0558910, -0.6204870, 0.0000000),
                              (0.0558910, 0.7272050, 0.0000000),
                              (-0.8942590, -0.8537420, 0.0000000)),
                   'isotopes': (16, 16, 1),
                   'symbols': ('O', 'O', 'H')}
        r_1 = ARCSpecies(label='C2H5O3', smiles='CC(O)O[O]', xyz=c2h5o3_xyz)
        p_1 = ARCSpecies(label='C2H4O', smiles='CC=O', xyz=c2h4o_xyz)
        p_2 = ARCSpecies(label='HO2', smiles='O[O]', xyz=ho2_xyz)
        rxn = ARCReaction(r_species=[r_1], p_species=[p_1, p_2])
        self.assertIn(rxn.atom_map[0:5], [[0, 1, 2, 8, 7], [0, 1, 2, 7, 8]])
        for index in [5, 6, 7]:
            self.assertIn(rxn.atom_map[index], [3, 4, 5])
        self.assertEqual(rxn.atom_map[8], 6)
        self.assertEqual(rxn.atom_map[9], 9)
        self.assertTrue(check_atom_map(rxn))

    def test_get_single_mapped_product_xyz(self):
        """Test the Reaction get_single_mapped_product_xyz() method"""
        # Trivial unimolecular with an intentional mixed atom order: H2O <=> H2O
        h2o_xyz_1 = """O      -0.00032832    0.39781490    0.00000000
                       H      -0.76330345   -0.19953755    0.00000000
                       H       0.76363177   -0.19827735    0.00000000"""
        r_1 = ARCSpecies(label='H2O', smiles='O', xyz=h2o_xyz_1)
        h2o_xyz_2 = """H      -0.76330345   -0.19953755    0.00000000
                       H       0.76363177   -0.19827735    0.00000000
                       O      -0.00032832    0.39781490    0.00000000"""
        p_1 = ARCSpecies(label='H2O', smiles='O', xyz=h2o_xyz_2)
        rxn_1 = ARCReaction(reactants=['H2O'], products=['H2O'],
                            r_species=[r_1], p_species=[p_1])
        mapped_product = rxn_1.get_single_mapped_product_xyz()
        self.assertEqual(rxn_1.atom_map, [2, 0, 1])
        self.assertTrue(check_atom_map(rxn_1))
        expected_xyz = {'symbols': ('O', 'H', 'H'), 'isotopes': (16, 1, 1),
                        'coords': ((-0.00032832, 0.3978149, 0.0), (-0.76330345, -0.19953755, 0.0),
                                   (0.76363177, -0.19827735, 0.0))}
        self.assertEqual(mapped_product.get_xyz(), expected_xyz)

        reactant_xyz = """C  -1.3087    0.0068    0.0318
                          C   0.1715   -0.0344    0.0210
                          N   0.9054   -0.9001    0.6395
                          O   2.1683   -0.5483    0.3437
                          N   2.1499    0.5449   -0.4631
                          N   0.9613    0.8655   -0.6660
                          H  -1.6558    0.9505    0.4530
                          H  -1.6934   -0.0680   -0.9854
                          H  -1.6986   -0.8169    0.6255"""
        reactant = ARCSpecies(label='reactant', smiles='C([C]1=[N]O[N]=[N]1)', xyz=reactant_xyz)
        product_xyz = """C  -1.0108   -0.0114   -0.0610
                         C   0.4780    0.0191    0.0139
                         N   1.2974   -0.9930    0.4693
                         O   0.6928   -1.9845    0.8337
                         N   1.7456    1.9701   -0.6976
                         N   1.1642    1.0763   -0.3716
                         H  -1.4020    0.9134   -0.4821
                         H  -1.3327   -0.8499   -0.6803
                         H  -1.4329   -0.1554    0.9349"""
        product = ARCSpecies(label='product', smiles='[N-]=[N+]=C(N=O)C', xyz=product_xyz)
        rxn_2 = ARCReaction(r_species=[reactant], p_species=[product])
        self.assertTrue(check_atom_map(rxn_2))
        mapped_product = rxn_2.get_single_mapped_product_xyz()
        self.assertEqual(rxn_2.atom_map[:6], [0, 1, 2, 3, 4, 5])
        self.assertIn(rxn_2.atom_map[6], [6, 8])
        self.assertIn(rxn_2.atom_map[7], [6, 7])
        self.assertIn(rxn_2.atom_map[8], [7, 8])
        expected_xyz = {'symbols': ('C', 'C', 'N', 'O', 'N', 'N', 'H', 'H', 'H'),
                        'isotopes': (12, 12, 14, 16, 14, 14, 1, 1, 1),
                        'coords': ((-1.0108, -0.0114, -0.061), (0.478, 0.0191, 0.0139), (1.2974, -0.993, 0.4693),
                                   (0.6928, -1.9845, 0.8337), (1.7456, 1.9701, -0.6976), (1.1642, 1.0763, -0.3716),
                                   (-1.4329, -0.1554, 0.9349), (-1.402, 0.9134, -0.4821), (-1.3327, -0.8499, -0.6803))}
        self.assertEqual(mapped_product.get_xyz(), expected_xyz)

        reactant_xyz = """C  -1.3087    0.0068    0.0318
                          C   0.1715   -0.0344    0.0210
                          N   0.9054   -0.9001    0.6395
                          O   2.1683   -0.5483    0.3437
                          N   2.1499    0.5449   -0.4631
                          N   0.9613    0.8655   -0.6660
                          H  -1.6558    0.9505    0.4530
                          H  -1.6934   -0.0680   -0.9854
                          H  -1.6986   -0.8169    0.6255"""
        reactant = ARCSpecies(label='reactant', smiles='C([C]1=[N]O[N]=[N]1)', xyz=reactant_xyz)
        product_xyz = """C  -1.0108   -0.0114   -0.0610
                         C   0.4780    0.0191    0.0139
                         N   1.2974   -0.9930    0.4693
                         O   0.6928   -1.9845    0.8337
                         N   1.7456    1.9701   -0.6976
                         N   1.1642    1.0763   -0.3716
                         H  -1.4020    0.9134   -0.4821
                         H  -1.3327   -0.8499   -0.6803
                         H  -1.4329   -0.1554    0.9349"""
        product = ARCSpecies(label='product', smiles='[N-]=[N+]=C(N=O)C', xyz=product_xyz)
        rxn_2 = ARCReaction(r_species=[reactant], p_species=[product])
        self.assertTrue(check_atom_map(rxn_2))
        mapped_product = rxn_2.get_single_mapped_product_xyz()
        self.assertEqual(rxn_2.atom_map[:6], [0, 1, 2, 3, 4, 5])
        self.assertIn(rxn_2.atom_map[6], [6, 8])
        self.assertIn(rxn_2.atom_map[7], [6, 7])
        self.assertIn(rxn_2.atom_map[8], [7, 8])
        expected_xyz = {'symbols': ('C', 'C', 'N', 'O', 'N', 'N', 'H', 'H', 'H'),
                        'isotopes': (12, 12, 14, 16, 14, 14, 1, 1, 1),
                        'coords': ((-1.0108, -0.0114, -0.061), (0.478, 0.0191, 0.0139), (1.2974, -0.993, 0.4693),
                                   (0.6928, -1.9845, 0.8337), (1.7456, 1.9701, -0.6976), (1.1642, 1.0763, -0.3716),
                                   (-1.4329, -0.1554, 0.9349), (-1.402, 0.9134, -0.4821), (-1.3327, -0.8499, -0.6803))}
        self.assertEqual(mapped_product.get_xyz(), expected_xyz)

    def test_check_attributes(self):
        """Test checking the reaction attributes"""
        rxn_1 = ARCReaction(label='H + [O-][N+](=N)N=O <=> [N-]=[N+](N=O)[O] + H2',
                            r_species=[ARCSpecies(label='H', smiles='[H]'),
                                       ARCSpecies(label='[O-][N+](=N)N=O', smiles='[O-][N+](=N)N=O')],
                            p_species=[ARCSpecies(label='H2', smiles='[H][H]'),
                                       ARCSpecies(label='[N-]=[N+](N=O)[O]', smiles='[N-]=[N+](N=O)[O]')])
        rxn_1.check_attributes()
        self.assertEqual(rxn_1.reactants, ['H', '[O-][Np][=N]N=O'])
        self.assertEqual(rxn_1.products, ['H2', '[N-]=[Np][N=O][O]'])
        self.assertEqual(rxn_1.r_species[1].label, '[O-][Np][=N]N=O')

    def test_remove_dup_species(self):
        """Test the remove_dup_species function"""
        species_list = [ARCSpecies(label='OH', smiles='[OH]'),
                        ARCSpecies(label='OH', smiles='[OH]'),
                        ARCSpecies(label='H', smiles='[H]'),
                        ARCSpecies(label='H', smiles='[H]'),
                        ARCSpecies(label='H2O', smiles='O')]
        new_species_list = remove_dup_species(species_list=species_list)
        self.assertEqual(len(new_species_list), 3)

    def test_check_done_opt_r_n_p(self):
        """Test the check_done_opt_r_n_p() method"""
        c3_1_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'C3_1.yml')  # 1-propyl
        c3_2_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'C3_2.yml')  # 2-propyl
        c3_1_spc = ARCSpecies(yml_path=c3_1_path)
        c3_2_spc = ARCSpecies(yml_path=c3_2_path)
        rxn_1 = ARCReaction(r_species=[c3_1_spc], p_species=[c3_2_spc])
        self.assertIsNone(rxn_1.done_opt_r_n_p)
        rxn_1.check_done_opt_r_n_p()
        self.assertEqual(rxn_1.done_opt_r_n_p, True)

        rxn_2 = ARCReaction(r_species=[ARCSpecies(label='C1_3', smiles='[CH2]CC')],
                            p_species=[ARCSpecies(label='C3_2', smiles='C[CH]C')])
        rxn_2.check_done_opt_r_n_p()
        self.assertEqual(rxn_2.done_opt_r_n_p, False)

    def test_check_done_opt_r_n_p_with_monoatomic_reactant(self):
        """Atoms skip opt entirely, so before the species-init synthesis fix,
        an H_Abstraction reaction with [H] as reactant or product would never
        flip ``done_opt_r_n_p`` to True — silently blocking TS-search dispatch
        in scheduler.py (see ``spawn_ts_jobs``)."""
        ethane_xyz = """C      0.64340000     0.33900000    -0.16980000
                        C     -0.66730000    -0.31410000     0.16730000
                        H      1.40700000    -0.43230000    -0.09610000
                        H      0.75020000     0.67440000    -1.19910000
                        H      0.99460000     1.08270000     0.54210000
                        H     -0.65730000    -0.72540000     1.17790000
                        H     -0.89640000    -1.12500000    -0.52580000
                        H     -1.48860000     0.40690000     0.11350000"""
        ethyl_xyz = """C     -0.62010000     0.01890000    -0.00170000
                       C      0.85890000    -0.05530000     0.05000000
                       H     -1.07380000    -0.97300000    -0.05590000
                       H     -0.96800000     0.57060000    -0.88720000
                       H     -1.03030000     0.53690000     0.86780000
                       H      1.39390000    -0.83860000    -0.46950000
                       H      1.43940000     0.74040000     0.49650000"""
        h2_xyz = """H     -0.18030000     0.20060000    -0.02170000
                    H      0.31280000    -0.34800000     0.03770000"""
        ethane = ARCSpecies(label='ethane', smiles='CC', xyz=ethane_xyz)
        ethyl = ARCSpecies(label='ethyl', smiles='C[CH2]', xyz=ethyl_xyz)
        h2 = ARCSpecies(label='H2', smiles='[H][H]', xyz=h2_xyz)
        h_atom = ARCSpecies(label='H_atom', smiles='[H]')
        # Polyatomic species need an opt to populate final_xyz; emulate that
        # post-opt state by promoting their conformer here.
        ethane.final_xyz = ethane.conformers[0]
        ethyl.final_xyz = ethyl.conformers[0]
        h2.final_xyz = h2.conformers[0]
        # Sanity: the atom never received an opt result, but the species init
        # synthesized its trivial geometry so the reaction gate can pass.
        self.assertIsNotNone(h_atom.final_xyz)
        rxn = ARCReaction(r_species=[ethane, h_atom], p_species=[ethyl, h2])
        rxn.check_done_opt_r_n_p()
        self.assertTrue(rxn.done_opt_r_n_p)

    def test_check_done_opt_r_n_p_with_atomic_species_given_xyz(self):
        """
        Test that an atomic reactant given an explicit geometry does not block TS search.

        Replays the Scheduler.__init__ sequence: rebind r_species/p_species to the run's own
        ARCSpecies objects, then check_atom_balance() and check_done_opt_r_n_p().
        """
        xyz = {'symbols': ('H',), 'isotopes': (1,), 'coords': ((0.0, 0.0, 0.0),)}
        rxn = ARCReaction(reactants=['CH4', 'H'], products=['CH3', 'H2'],
                          r_species=[ARCSpecies(label='CH4', smiles='C'),
                                     ARCSpecies(label='H', smiles='[H]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                     ARCSpecies(label='H2', smiles='[H][H]')])
        species_list = [ARCSpecies(label='CH4', smiles='C'),
                        ARCSpecies(label='H', smiles='[H]', xyz=xyz),
                        ARCSpecies(label='CH3', smiles='[CH3]'),
                        ARCSpecies(label='H2', smiles='[H][H]')]
        rxn.r_species, rxn.p_species = list(), list()
        for spc in species_list:
            if spc.label in rxn.reactants:
                rxn.r_species.append(spc)
            if spc.label in rxn.products:
                rxn.p_species.append(spc)
        rxn.check_atom_balance()
        rxn.check_done_opt_r_n_p()
        self.assertFalse(rxn.done_opt_r_n_p)
        for spc in species_list:
            if not spc.is_monoatomic():
                spc.final_xyz = spc.get_xyz(generate=True)
        rxn.check_done_opt_r_n_p()
        self.assertTrue(rxn.done_opt_r_n_p)

    def tests_white_space_in_reaction_label(self):
        """Test that an extra white space in the reaction label does not confuse ARC."""
        hno = ARCSpecies(label='HNO', smiles='N=O')
        h2no = ARCSpecies(label='H2NO', smiles='N[O]')
        no = ARCSpecies(label='NO', smiles='[N]=O')
        nh2oh = ARCSpecies(label='NH2OH', smiles='NO')
        rxn_1 = ARCReaction(label='HNO + H2NO <=> NO + NH2OH ',
                            r_species=[hno, h2no], p_species=[no, nh2oh])
        self.assertEqual(rxn_1.reactants, ['H2NO', 'HNO'])
        self.assertEqual(rxn_1.products, ['NH2OH', 'NO'])

        rxn_2 = ARCReaction(reaction_dict={'label': 'HNO + H2NO <=> NO + NH2OH '},
                            species_list=[hno, h2no, no, nh2oh])
        self.assertEqual(rxn_2.reactants, ['H2NO', 'HNO'])
        self.assertEqual(rxn_2.products, ['NH2OH', 'NO'])

    def tests_special_characters_in_reaction_label(self):
        """Test that the respective species objects can be identified from a reaction label with a special character."""
        no2 = ARCSpecies(label='NO2', smiles='[O]N=O')
        nh3o = ARCSpecies(label='[O-][NH3+]', smiles='[O-][NH3+]')
        hono = ARCSpecies(label='HONO', smiles='ON=O')
        h2no = ARCSpecies(label='H2NO', smiles='N[O]')
        rxn_1 = ARCReaction(label='NO2 + [O-][NH3+] <=> HONO + H2NO',
                            r_species=[no2, nh3o], p_species=[hono, h2no])
        self.assertEqual(rxn_1.reactants, ['NO2', '[O-][NH3p]'])
        self.assertEqual(rxn_1.products, ['H2NO', 'HONO'])

        rxn_2 = ARCReaction(reaction_dict={'label': 'NO2 + [O-][NH3+] <=> HONO + H2NO'},
                            species_list=[no2, nh3o, hono, h2no])
        self.assertEqual(rxn_2.reactants, ['NO2', '[O-][NH3p]'])
        self.assertEqual(rxn_2.products, ['H2NO', 'HONO'])

    def test_get_element_masses(self):
        """Test the get_element_masses() method."""
        self.assertTrue(almost_equal_lists(self.rxn1.get_element_mass(),
                                           [12.0, 1.00782503224, 1.00782503224, 1.00782503224,
                                            1.00782503224, 15.99491461957, 1.00782503224]))
        self.assertTrue(almost_equal_lists(self.rxn2.get_element_mass(),
                                           [12.0, 12.0, 1.00782503224, 1.00782503224, 1.00782503224, 1.00782503224,
                                            1.00782503224, 15.99491461957, 1.00782503224]))
        self.assertTrue(almost_equal_lists(self.rxn3.get_element_mass(),
                                           [12.0, 12.0, 14.00307400443, 1.00782503224, 1.00782503224, 1.00782503224,
                                            1.00782503224, 1.00782503224, 1.00782503224]))
        self.assertTrue(almost_equal_lists(self.rxn5.get_element_mass(),
                                           [14.00307400443, 1.00782503224, 1.00782503224,
                                            14.00307400443, 1.00782503224, 1.00782503224]))

    def test_get_bonds(self):
        """Test the get_bonds() method."""
        r_bonds, p_bonds = self.rxn_1_w_xyz.get_bonds()
        self.assertEqual(r_bonds, [(0, 1), (0, 2), (0, 3), (0, 4), (5, 6)])  # CH4 + OH
        self.assertEqual(p_bonds, [(0, 2), (0, 3), (0, 4), (5, 6), (1, 5)])  # CH3 + H2O

        r_bonds, p_bonds = self.rxn_13_w_xyz.get_bonds()
        self.assertEqual(r_bonds, [(0, 1), (1, 2), (3, 4), (3, 5), (3, 6), (4, 7), (4, 8)])  # HO2 + N2H4
        self.assertEqual(p_bonds, [(0, 1), (1, 2), (0, 5), (3, 4), (3, 6), (4, 7), (4, 8)])  # H2O2 + N2H3

        r_bonds, p_bonds = self.rxn_13_w_xyz.get_bonds(r_bonds_only=True)
        self.assertEqual(r_bonds, [(0, 1), (1, 2), (3, 4), (3, 5), (3, 6), (4, 7), (4, 8)])
        self.assertEqual(p_bonds, [])

    def test_get_formed_and_broken_bonds(self):
        """Test the get_formed_and_broken_bonds() function."""
        formed_bonds, broken_bonds = self.rxn_1_w_xyz.get_formed_and_broken_bonds()
        self.assertEqual(formed_bonds, [(1, 5)])
        self.assertEqual(broken_bonds, [(0, 1)])

        formed_bonds, broken_bonds = self.rxn_13_w_xyz.get_formed_and_broken_bonds()
        self.assertEqual(formed_bonds, [(0, 5)])
        self.assertEqual(broken_bonds, [(3, 5)])

    def test_get_bonds_and_reactive_bonds_without_atom_map(self):
        """
        When atom_map cannot be built (e.g. fingerprint-based pair superposition
        fails on positional-isomer radicals), get_bonds(r_bonds_only=True) must
        still work, and get_formed_and_broken_bonds / get_changed_bonds must fall
        back to the RMG family recipe + r_label_map instead of raising.
        """
        # Intermolecular H-abstraction between α- and β-radical of pentyl ether.
        # map_two_species cannot superimpose the two radical cuts, so atom_map is None.
        r1 = ARCSpecies(label='r1', smiles='CC[CH]OCC')
        r2 = ARCSpecies(label='r2', smiles='CCCOCC')
        p1 = ARCSpecies(label='p1', smiles='C[CH]OCCC')
        p2 = ARCSpecies(label='p2', smiles='CCCOCC')
        rxn = ARCReaction(r_species=[r1, r2], p_species=[p1, p2])
        self.assertEqual(rxn.family, 'H_Abstraction')
        self.assertTrue(rxn.product_dicts)
        rxn.atom_map = None

        r_bonds, p_bonds = rxn.get_bonds(r_bonds_only=True)
        self.assertGreater(len(r_bonds), 0)
        self.assertEqual(p_bonds, [])

        r_label_map = rxn.product_dicts[0]['r_label_map']
        star1, star2, star3 = r_label_map['*1'], r_label_map['*2'], r_label_map['*3']

        formed, broken = rxn.get_formed_and_broken_bonds()
        self.assertEqual(formed, [tuple(sorted((star2, star3)))])
        self.assertEqual(broken, [tuple(sorted((star1, star2)))])
        self.assertEqual(rxn.get_changed_bonds(), [])

    def test_get_reactive_bonds_from_family_reverse_discovery(self):
        """
        A product dict discovered in reverse holds its r_label_map in product index space,
        so get_reactive_bonds_from_family() must not derive reactant-space bonds from it.
        """
        # Ene reaction of ethene + propene, matched by Retroene only in the reverse direction.
        rxn = ARCReaction(r_species=[ARCSpecies(label='ethene', smiles='C=C'),
                                     ARCSpecies(label='propene', smiles='C=CC')],
                          p_species=[ARCSpecies(label='pentene', smiles='C=CCCC')])
        self.assertEqual(rxn.family, 'Retroene')
        self.assertTrue(all(product_dict['discovered_in_reverse'] for product_dict in rxn.product_dicts))
        self.assertIsNone(rxn.get_reactive_bonds_from_family())

        r1 = ARCSpecies(label='r1', smiles='CC[CH]OCC')
        r2 = ARCSpecies(label='r2', smiles='CCCOCC')
        p1 = ARCSpecies(label='p1', smiles='C[CH]OCCC')
        p2 = ARCSpecies(label='p2', smiles='CCCOCC')
        fwd_rxn = ARCReaction(r_species=[r1, r2], p_species=[p1, p2])
        self.assertEqual(fwd_rxn.family, 'H_Abstraction')
        self.assertFalse(fwd_rxn.product_dicts[0]['discovered_in_reverse'])
        forward_bonds = fwd_rxn.get_reactive_bonds_from_family()
        self.assertIsNotNone(forward_bonds)

        reverse_dict = dict(fwd_rxn.product_dicts[0])
        reverse_dict['discovered_in_reverse'] = True
        reverse_dict['r_label_map'] = {label: index + 1 for label, index in reverse_dict['r_label_map'].items()}
        foreign_dict = dict(fwd_rxn.product_dicts[0])
        foreign_dict['family'] = 'Disproportionation'
        fwd_rxn.product_dicts = [reverse_dict, foreign_dict] + fwd_rxn.product_dicts
        self.assertEqual(fwd_rxn.get_reactive_bonds_from_family(), forward_bonds)
        self.assertIsNone(fwd_rxn.get_reactive_bonds_from_family(product_dict=reverse_dict))
        self.assertIsNone(fwd_rxn.get_reactive_bonds_from_family(product_dict=foreign_dict))

    def test_get_reactive_bonds_from_family_of_a_given_product_dict(self):
        """Test that the reactive bonds are those of the given product dict"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='H2O', smiles='O'), ARCSpecies(label='nC3H7', smiles='[CH2]CC')],
                          p_species=[ARCSpecies(label='OH', smiles='[OH]'), ARCSpecies(label='C3H8', smiles='CCC')])
        bonds = [rxn.get_reactive_bonds_from_family(product_dict=product_dict) for product_dict in rxn.product_dicts]
        self.assertCountEqual(bonds, [([(1, 3)], [(0, 1)], []), ([(2, 3)], [(0, 2)], [])])
        self.assertEqual(rxn.get_reactive_bonds_from_family(), bonds[0])

    def test_get_changed_bonds(self):
        """Test the get_changed_bonds() function."""
        rxn_7 = ARCReaction(r_species=[ARCSpecies(label='C2H5NO2', smiles='[O-][N+](=O)CC',
                                                  xyz=""" O                  0.62193295    1.59121319   -0.58381518
                                                          N                  0.43574593    0.41740669    0.07732982
                                                          O                  1.34135576   -0.35713755    0.18815532
                                                          C                 -0.87783860    0.10001361    0.65582554
                                                          C                 -1.73002357   -0.64880063   -0.38564362
                                                          H                 -1.37248469    1.00642547    0.93625873
                                                          H                 -0.74723653   -0.51714586    1.52009245
                                                          H                 -1.23537748   -1.55521250   -0.66607681
                                                          H                 -2.68617014   -0.87982825    0.03543830
                                                          H                 -1.86062564   -0.03164117   -1.24991054""")],
                            p_species=[ARCSpecies(label='C2H5ONO', smiles='CCON=O',
                                                  xyz=""" O                  0.17295033    0.86074746   -0.26735563
                                                          N                  0.91672790   -0.24436868   -0.54142357
                                                          O                  1.79483464   -0.57413163    0.20189010
                                                          C                 -0.95986462    0.48910558    0.52227250
                                                          C                 -1.81700256   -0.52654731   -0.25577875
                                                          H                 -1.54504256    1.35857196    0.73789948
                                                          H                 -0.62677356    0.04723842    1.43808021
                                                          H                 -1.23182462   -1.39601368   -0.47140573
                                                          H                 -2.66463333   -0.80462899    0.33506188
                                                          H                 -2.15009363   -0.08468014   -1.17158646""")])
        changed_bonds = rxn_7.get_changed_bonds()
        self.assertEqual(changed_bonds, [(0, 1), (1, 2)])
        changed_bonds = self.rxn_1_w_xyz.get_changed_bonds()
        self.assertEqual(changed_bonds, [])

    def test_get_changed_bonds_of_a_polycyclic_aromatic(self):
        """
        Test get_changed_bonds() for a reaction whose species have reordered resonance structures.
        H abstraction from an aromatic C-H leaves the pi system unperturbed; the bonds that are
        reported are confined to the ring bearing the abstraction site and reflect which Kekule
        alternant of that ring is selected on each side of the reaction.
        """
        rxn = ARCReaction(r_species=[ARCSpecies(label='ethynylnaphthalene', smiles='C#Cc1ccc2ccccc2c1'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='ethynylnaphthalenyl', smiles='C#Cc1[c]c2ccccc2cc1'),
                                     ARCSpecies(label='H2O', smiles='O')])
        self.assertEqual(rxn.get_formed_and_broken_bonds(), ([(19, 20)], [(11, 19)]))
        changed_bonds = set(rxn.get_changed_bonds())
        abstraction_site_ring = {(2, 3), (3, 4), (4, 5), (5, 10), (10, 11), (2, 11)}
        ethynyl_bonds = {(0, 1), (1, 2), (0, 12)}
        distal_ring_only = {(5, 6), (6, 7), (7, 8), (8, 9), (9, 10)}
        self.assertTrue(changed_bonds.issubset(abstraction_site_ring))
        self.assertFalse(changed_bonds.intersection(ethynyl_bonds))
        self.assertFalse(changed_bonds.intersection(distal_ring_only))

    def test_get_resonance_bond_orders(self):
        """Test the get_resonance_bond_orders() function."""
        spc = ARCSpecies(label='ethynylnaphthalene', smiles='C#Cc1ccc2ccccc2c1')
        mol_list = generate_resonance_structures_safely(spc.mol, keep_isomorphic=True,
                                                        filter_structures=True, save_order=True)
        self.assertEqual(len(mol_list), 4)
        self.assertEqual(get_resonance_bond_orders(spc.mol, 0, 1), [3.0] * 4)
        self.assertEqual(get_resonance_bond_orders(spc.mol, 0, 12), [1.0] * 4)
        self.assertEqual(get_resonance_bond_orders(spc.mol, 2, 3), [1.5, 1.0, 1.5, 1.0])
        self.assertEqual(get_resonance_bond_orders(spc.mol, 3, 4), [1.5, 2.0, 1.5, 2.0])
        self.assertEqual(get_resonance_bond_orders(spc.mol, 0, 5), list())

    def test_get_resonance_bond_orders_without_atom_ids(self):
        """Test get_resonance_bond_orders() for a molecule that carries no valid atom IDs."""
        mol = Molecule(smiles='C#Cc1ccc2ccccc2c1')
        self.assertFalse(mol.atom_ids_valid())
        self.assertEqual(get_resonance_bond_orders(mol, 0, 1), [3.0] * 4)
        self.assertEqual(get_resonance_bond_orders(mol, 0, 12), [1.0] * 4)
        self.assertFalse(mol.atom_ids_valid())

    def test_multi_reactants(self):
        """Test that a reaction can be defined with many (>3) reactants or products given ts_xyz_guess."""
        with self.assertRaises(ReactionError):
            ARCReaction(r_species=[ARCSpecies(label='C2H6', smiles='CC'),
                                   ARCSpecies(label='OH', smiles='[OH]'),
                                   ARCSpecies(label='H2O', smiles='O'),
                                   ARCSpecies(label='H2O', smiles='O')],
                        p_species=[ARCSpecies(label='C2H5', smiles='C[CH2]'),
                                   ARCSpecies(label='H2O', smiles='O'),
                                   ARCSpecies(label='H2O', smiles='O'),
                                   ARCSpecies(label='H2O', smiles='O')])

        ARCReaction(r_species=[ARCSpecies(label='C2H6', smiles='CC'),
                               ARCSpecies(label='OH', smiles='[OH]'),
                               ARCSpecies(label='H2O', smiles='O'),
                               ARCSpecies(label='H2O', smiles='O')],
                    p_species=[ARCSpecies(label='C2H5', smiles='C[CH2]'),
                               ARCSpecies(label='H2O', smiles='O'),
                               ARCSpecies(label='H2O', smiles='O'),
                               ARCSpecies(label='H2O', smiles='O')],
                    ts_xyz_guess=["""C      -3.61598200   -0.14868700   -0.24629000
                                    C      -2.87249000   -0.46501800   -1.37357200
                                    H      -1.49356900   -0.33047800   -1.35181200
                                    H      -0.84385200    0.11582900   -0.20370300
                                    H      -1.59912100    0.44823500    0.91958000
                                    H      -2.97672300    0.31399300    0.89602200
                                    H      -4.69390100   -0.24965500   -0.26210800
                                    H      -3.36776700   -0.80869200   -2.27293600
                                    O      -0.91216500   -0.55783000   -2.23774700
                                    H      -1.09587000    0.85059200    1.79098900
                                    O      -3.55685000    0.58245300    1.76982000
                                    H       0.61957500    0.23804900   -0.17583200
                                    H       1.21746400   -1.55405900    0.34558600
                                    O       2.65817800   -1.34488900    0.51012400
                                    H       3.16323600   -2.29177100    0.72530400
                                    H       3.06938800   -0.89699200   -0.39503300"""])

    def test_load_ts_xyz_user_guess_from_files(self):
        """Test various loading a reaction and populating the TS ARCSpecies with user xyz guesses from files"""
        project_directory = os.path.join(tempfile.mkdtemp(prefix='arc_test_reaction_'), 'methanoate_hydrolysis')
        self.addCleanup(shutil.rmtree, os.path.dirname(project_directory), ignore_errors=True)
        shutil.copytree(os.path.join(ARC_TESTING_PATH, 'reactions', 'methanoate_hydrolysis'), project_directory)
        input_dict = read_yaml_file(path=os.path.join(project_directory, 'input_1.yml'))
        input_dict['project_directory'] = project_directory
        arc_object = ARC(**input_dict)
        Scheduler(project=arc_object.project,
                  species_list=arc_object.species,
                  rxn_list=arc_object.reactions,
                  conformer_opt_level=arc_object.conformer_opt_level,
                  opt_level=arc_object.opt_level,
                  freq_level=arc_object.freq_level,
                  sp_level=arc_object.sp_level,
                  scan_level=arc_object.scan_level,
                  ts_guess_level=arc_object.ts_guess_level,
                  ess_settings=arc_object.ess_settings,
                  job_types=arc_object.job_types,
                  project_directory=arc_object.project_directory,
                  ts_adapters=arc_object.ts_adapters,
                  testing=True,
                  )
        self.assertEqual(len(arc_object.reactions[0].ts_species.ts_guesses[0].initial_xyz['symbols']), 19)
        self.assertEqual(len(arc_object.reactions[0].ts_species.ts_guesses[1].initial_xyz['symbols']), 19)

        input_dict = read_yaml_file(path=os.path.join(project_directory, 'input_2.yml'))
        input_dict['project_directory'] = project_directory
        arc_object = ARC(**input_dict)
        Scheduler(project=arc_object.project,
                  species_list=arc_object.species,
                  rxn_list=arc_object.reactions,
                  conformer_opt_level=arc_object.conformer_opt_level,
                  opt_level=arc_object.opt_level,
                  freq_level=arc_object.freq_level,
                  sp_level=arc_object.sp_level,
                  scan_level=arc_object.scan_level,
                  ts_guess_level=arc_object.ts_guess_level,
                  ess_settings=arc_object.ess_settings,
                  job_types=arc_object.job_types,
                  project_directory=arc_object.project_directory,
                  ts_adapters=arc_object.ts_adapters,
                  testing=True,
                  )
        self.assertEqual(len(arc_object.reactions[0].ts_species.ts_guesses), 2)
        self.assertEqual(len(arc_object.reactions[0].ts_species.ts_guesses[1].initial_xyz['symbols']), 19)

    def test_get_rxn_smiles(self):
        """Tests the get_rxn_smiles method"""
        self.assertEqual(self.rxn1.get_rxn_smiles(), "C.[OH]>>[CH3].O")
        self.assertEqual(self.rxn2.get_rxn_smiles(), "C[CH2].[OH]>>C=C.O")
        self.assertEqual(self.rxn3.get_rxn_smiles(), "CC[NH]>>[CH2]CN")
        self.assertEqual(self.rxn4.get_rxn_smiles(), "[NH2].[NH]N>>N.[N]N")
        self.assertEqual(self.rxn5.get_rxn_smiles(), "[NH2].[NH2]>>[NH].N")
        self.assertEqual(self.rxn6.get_rxn_smiles(), "[NH2].[NH]N>>N.[N-]=[NH2+]")
        self.assertEqual(self.rxn7.get_rxn_smiles(), "[NH2].[NH]N>>N.[N]N")
        self.assertEqual(self.rxn8.get_rxn_smiles(), "C.[OH]>>[CH3].O")
        self.assertEqual(self.rxn9.get_rxn_smiles(), "NCO[O]>>C=N.[O]O")
        self.assertEqual(self.rxn10.get_rxn_smiles(), "N=O.[O-][N+]=O>>[O-][NH+]=O.[N]=O")
        self.assertEqual(self.rxn11.get_rxn_smiles(), "C[CH]C>>[CH2]CC")

    def test_copy_e0_values_copies_the_correction_switches_of_the_run_that_wrote_them(self):
        """Test that copy_e0_values() takes the E0 of a TS or a well together with the atom and bond correction
        switches of its Arkane run, and leaves a species that already has an E0 alone."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH2CHOH', smiles='C=CO')],
                          p_species=[ARCSpecies(label='CH3CHO', smiles='CC=O')])
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True)
        other = rxn.copy()
        other.ts_species.e0, other.ts_species.e0_atom_corrections_applied = 50.0, True
        other.ts_species.e0_bond_corrections_applied = False
        other.ts_species.e0_aec_yml_sha256 = 'a' * 64
        other.r_species[0].e0, other.r_species[0].e0_atom_corrections_applied = -10.0, False
        other.r_species[0].e0_bond_corrections_applied = False
        other.r_species[0].e0_aec_yml_sha256 = 'a' * 64
        other.p_species[0].e0, other.p_species[0].e0_atom_corrections_applied = -20.0, True
        other.p_species[0].e0_bond_corrections_applied = True
        rxn.p_species[0].e0, rxn.p_species[0].e0_atom_corrections_applied = -30.0, True
        rxn.p_species[0].e0_bond_corrections_applied = False
        rxn.copy_e0_values(other)
        self.assertEqual((rxn.ts_species.e0, rxn.ts_species.e0_atom_corrections_applied,
                          rxn.ts_species.e0_bond_corrections_applied), (50.0, True, False))
        self.assertEqual(rxn.ts_species.e0_aec_yml_sha256, 'a' * 64)
        self.assertEqual((rxn.r_species[0].e0, rxn.r_species[0].e0_atom_corrections_applied,
                          rxn.r_species[0].e0_bond_corrections_applied), (-10.0, False, False))
        self.assertEqual(rxn.r_species[0].e0_aec_yml_sha256, 'a' * 64)
        self.assertIsNone(rxn.p_species[0].e0_aec_yml_sha256)
        self.assertEqual((rxn.p_species[0].e0, rxn.p_species[0].e0_atom_corrections_applied,
                          rxn.p_species[0].e0_bond_corrections_applied), (-30.0, True, False))
        rxn.copy_e0_values(None)
        self.assertEqual((rxn.ts_species.e0, rxn.r_species[0].e0, rxn.p_species[0].e0), (50.0, -10.0, -30.0))

    def test_atom_map_property(self):
        """Test that the atom map is saved in the reaction object, and that it is quick to restore it."""
        r_1 = ARCSpecies(label='CH2CHOH', smiles='C=CO', xyz=self.ch2choh_xyz)
        p_1 = ARCSpecies(label='CH3CHO', smiles='CC=O', xyz=self.ch3cho_xyz)
        rxn = ARCReaction(r_species=[r_1], p_species=[p_1])
        atom_map = rxn.atom_map
        self.assertTrue(check_atom_map(rxn))
        self.assertTrue(atom_map[:3], [0, 1, 2])
        self.assertIn(tuple(atom_map[3:5]+[atom_map[-1]]), permutations([3, 4, 5]))
        self.assertEqual(atom_map[5], 6)
        t0 = time.time()
        atom_map = rxn.atom_map
        t1 = time.time() - t0
        self.assertLess(t1, 0.1)
        self.assertTrue(atom_map[:3], [0, 1, 2])

    @classmethod
    def tearDownClass(cls):
        """A function that is run ONCE after all unit tests in this class."""
        file_paths = [os.path.join(ARC_PATH, 'arc', 'reaction', 'nul'), os.path.join(ARC_PATH, 'arc', 'reaction', 'run.out')]
        for file_path in file_paths:
            if os.path.isfile(file_path):
                os.remove(file_path)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
