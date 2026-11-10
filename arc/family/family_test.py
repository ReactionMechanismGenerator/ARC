#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.reaction.family module
"""

import ast
import logging
import os
import unittest
import unittest.mock as mock
import warnings

from arc.common import is_equal_family_product_dicts
from arc.exceptions import ReactionError, RecipeError, SpeciesError
from arc.family.family import (ReactionFamily,
                               REACTION_FAMILY_CACHE,
                               ARC_FAMILIES_PATH,
                               RMG_DB_PATH,
                               get_rmg_db_subpath,
                               _get_inchi,
                               add_labels_to_molecule,
                               check_product_isomorphism,
                               descent_complex_group,
                               determine_possible_reaction_products_from_family,
                               filter_products_by_reaction,
                               get_reaction_family_products,
                               get_all_families,
                               get_labeled_bonds,
                               get_rmg_family_directories,
                               get_entries,
                               split_entries,
                               get_group_adjlist,
                               get_initial_reactant_labels_from_template,
                               get_isomorphic_subgraph,
                               get_product_num,
                               get_reactant_groups_from_template,
                               get_reaction_family,
                               get_recipe_actions,
                               get_rmg_recommended_family_sets,
                               get_recipe_bond_changes,
                               get_recipe_center,
                               get_subsumed_families,
                               get_undecided_family_ties,
                               count_recipe_bond_changes,
                               has_radical_recipe_action,
                               prioritize_family_product_dicts,
                               is_own_reverse,
                               is_reversible,
                               check_family_name,
                               read_groups_file_lines,
                               )
from arc.imports import settings
from arc.mapping.engine import find_all_breaking_bonds
from arc.molecule import Group, Molecule
from arc.molecule.resonance import generate_resonance_structures_safely
from arc.reaction.reaction import ARCReaction
from arc.settings.settings import rmg_family_set as shipped_rmg_family_set
from arc.species.species import ARCSpecies


class TestReactionFamily(unittest.TestCase):
    """
    Contains unit tests for the arc reaction family module
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None

    def test_rmgdb_path(self):
        """Test finding the RMG-database path"""
        self.assertTrue(os.path.isdir(RMG_DB_PATH))
        self.assertTrue(any(token in RMG_DB_PATH for token in ('RMG-database', 'rmgdatabase', 'rmg_database')))
        self.assertTrue(os.path.isdir(os.path.join(RMG_DB_PATH, 'input'))
                        or os.path.isdir(os.path.join(RMG_DB_PATH, 'kinetics')))

    def test_arc_families_path(self):
        """Test finding the ARC families folder path"""
        self.assertIn('ARC', ARC_FAMILIES_PATH)
        self.assertIn('data', ARC_FAMILIES_PATH)
        self.assertIn('families', ARC_FAMILIES_PATH)
        self.assertTrue(os.path.isdir(ARC_FAMILIES_PATH))

    def test_get_reaction_family_products_abstraction(self):
        """Test determining the reaction family using product dicts"""
        rxn_0a = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='O2', smiles='[O][O]')],
                             p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='HO2', smiles='O[O]')])
        products = get_reaction_family_products(rxn_0a)
        # Sort by family name to ensure deterministic order
        products.sort(key=lambda d: (d['family'], tuple(sorted(d['r_label_map'].items()))))
        expected_products = [{'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('X_H', 'Y_rad'),
                              'r_label_map': {'*1': 0, '*2': 1, '*3': 5},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 1},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")]},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('X_H', 'Y_rad'),
                              'r_label_map': {'*1': 0, '*2': 1, '*3': 6},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 0},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")]},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('X_H', 'Y_rad'),
                              'r_label_map': {'*1': 0, '*2': 2, '*3': 5},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 1},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")]},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('X_H', 'Y_rad'),
                              'r_label_map': {'*1': 0, '*2': 2, '*3': 6},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 0},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")]},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('X_H', 'Y_rad'),
                              'r_label_map': {'*1': 0, '*2': 3, '*3': 5},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 1},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")]},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('X_H', 'Y_rad'),
                              'r_label_map': {'*1': 0, '*2': 3, '*3': 6},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 0},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")]},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('X_H', 'Y_rad'),
                              'r_label_map': {'*1': 0, '*2': 4, '*3': 5},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 1},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")]},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('X_H', 'Y_rad'),
                              'r_label_map': {'*1': 0, '*2': 4, '*3': 6},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 0},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")]}]
        self.assertEqual(products, expected_products)

        ch4_xyz = """C      -0.00000000   -0.00000000    0.00000000
H      -0.87497771   -0.55943190   -0.33815595
H      -0.04050904    1.01567250   -0.39958464
H       0.00816153    0.03824434    1.09149909
H       0.90732523   -0.49448494   -0.35375850"""
        o2_xyz = {'symbols': ('O', 'O'), 'isotopes': (16, 16), 'coords': ((0.0, 0.0, 0.6029), (0.0, 0.0, -0.6029))}
        ch3_xyz = """C      -0.00000000   -0.00000000   -0.00000001
H       1.04110758   -0.29553525    0.02584268
H      -0.77665903   -0.75407986   -0.00884379
H      -0.26444854    1.04961512   -0.01699888"""
        ho2_xyz = """O      -0.15635718    0.45208323    0.00000000
O       0.99456866   -0.18605915    0.00000000
H      -0.83821148   -0.26602407    0.00000000"""

        rxn_0b = ARCReaction(r_species=[ARCSpecies(label='CH4', xyz=ch4_xyz), ARCSpecies(label='O2', xyz=o2_xyz, multiplicity=3)],
                             p_species=[ARCSpecies(label='CH3', xyz=ch3_xyz), ARCSpecies(label='HO2', xyz=ho2_xyz)])
        products = get_reaction_family_products(rxn_0b, rmg_family_set=['H_Abstraction'])
        expected_products = [{'family': 'H_Abstraction', 'group_labels': ('X_H', 'Y_rad'),
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")],
                              'r_label_map': {'*1': 0, '*2': 1, '*3': 5},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 1},
                              'own_reverse': True, 'discovered_in_reverse': False},
                             {'family': 'H_Abstraction', 'group_labels': ('X_H', 'Y_rad'),
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")],
                              'r_label_map': {'*1': 0, '*2': 1, '*3': 6},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 0},
                              'own_reverse': True, 'discovered_in_reverse': False},
                             {'family': 'H_Abstraction', 'group_labels': ('X_H', 'Y_rad'),
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")],
                              'r_label_map': {'*1': 0, '*2': 2, '*3': 5},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 1},
                              'own_reverse': True, 'discovered_in_reverse': False},
                             {'family': 'H_Abstraction', 'group_labels': ('X_H', 'Y_rad'),
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")],
                              'r_label_map': {'*1': 0, '*2': 2, '*3': 6},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 0},
                              'own_reverse': True, 'discovered_in_reverse': False},
                             {'family': 'H_Abstraction', 'group_labels': ('X_H', 'Y_rad'),
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")],
                              'r_label_map': {'*1': 0, '*2': 3, '*3': 5},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 1},
                              'own_reverse': True, 'discovered_in_reverse': False},
                             {'family': 'H_Abstraction', 'group_labels': ('X_H', 'Y_rad'),
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")],
                              'r_label_map': {'*1': 0, '*2': 3, '*3': 6},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 0},
                              'own_reverse': True, 'discovered_in_reverse': False},
                             {'family': 'H_Abstraction', 'group_labels': ('X_H', 'Y_rad'),
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")],
                              'r_label_map': {'*1': 0, '*2': 4, '*3': 5},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 1},
                              'own_reverse': True, 'discovered_in_reverse': False},
                             {'family': 'H_Abstraction', 'group_labels': ('X_H', 'Y_rad'),
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="[CH3]")],
                              'r_label_map': {'*1': 0, '*2': 4, '*3': 6},
                              'p_label_map': {'*1': 3, '*2': 2, '*3': 0},
                              'own_reverse': True, 'discovered_in_reverse': False}]
        self.assertEqual(products, expected_products)

        rxn_1 = ARCReaction(reactants=['NH2', 'NH2'], products=['NH', 'NH3'],
                            r_species=[ARCSpecies(label='NH2', smiles='[NH2]')],
                            p_species=[ARCSpecies(label='NH', smiles='[NH]'), ARCSpecies(label='NH3', smiles='N')])
        products = get_reaction_family_products(rxn_1, rmg_family_set=['H_Abstraction'])
        expected_products = [{'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('Xrad_H', 'Y_rad'),
                              'r_label_map': {'*1': 0, '*2': 1, '*3': 3},
                              'p_label_map': {'*1': 4, '*2': 3, '*3': 1},
                              'own_reverse': True,
                              'products': [Molecule(smiles="N"), Molecule(smiles="[NH]")]},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('Xrad_H', 'Y_rad'),
                              'r_label_map': {'*1': 0, '*2': 2, '*3': 3},
                              'p_label_map': {'*1': 4, '*2': 3, '*3': 1},
                              'own_reverse': True,
                              'products': [Molecule(smiles="N"), Molecule(smiles="[NH]")]},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('Y_rad', 'Xrad_H'),
                              'r_label_map': {'*1': 3, '*2': 4, '*3': 0},
                              'p_label_map': {'*1': 1, '*2': 5, '*3': 2},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[NH]"), Molecule(smiles="N")]},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('Y_rad', 'Xrad_H'),
                              'r_label_map': {'*1': 3, '*2': 5, '*3': 0},
                              'p_label_map': {'*1': 4, '*2': 0, '*3': 1},
                              'own_reverse': True,
                              'products': [Molecule(smiles="N"), Molecule(smiles="[NH]")]}]
        self.assertEqual(products, expected_products)

        # H2NN(T) + N2H4 <=> N2H3 + N2H3
        rxn_2 = ARCReaction(reactants=['H2NN(T)', 'N2H4'], products=['N2H3', 'N2H3'],
                            r_species=[ARCSpecies(label='H2NN(T)', smiles='[N]N'),
                                       ARCSpecies(label='N2H4', smiles='NN')],
                            p_species=[ARCSpecies(label='N2H3', smiles='[NH]N')])
        products = get_reaction_family_products(rxn_2, rmg_family_set=['H_Abstraction'])
        expected_products = [{'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('Y_1centerbirad', 'X_H'),
                              'own_reverse': True,
                              'p_label_map': {'*1': 2, '*2': 9, '*3': 5},
                              'products': [Molecule(smiles="[NH]N"), Molecule(smiles="[NH]N")],
                              'r_label_map': {'*1': 4, '*2': 6, '*3': 0}},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('Y_1centerbirad', 'X_H'),
                              'own_reverse': True,
                              'p_label_map': {'*1': 2, '*2': 9, '*3': 5},
                              'products': [Molecule(smiles="[NH]N"), Molecule(smiles="[NH]N")],
                              'r_label_map': {'*1': 4, '*2': 7, '*3': 0}},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('Y_1centerbirad', 'X_H'),
                              'own_reverse': True,
                              'p_label_map': {'*1': 1, '*2': 9, '*3': 5},
                              'products': [Molecule(smiles="[NH]N"), Molecule(smiles="[NH]N")],
                              'r_label_map': {'*1': 5, '*2': 8, '*3': 0}},
                             {'discovered_in_reverse': False,
                              'family': 'H_Abstraction',
                              'group_labels': ('Y_1centerbirad', 'X_H'),
                              'own_reverse': True,
                              'p_label_map': {'*1': 6, '*2': 0, '*3': 1},
                              'products': [Molecule(smiles="[NH]N"), Molecule(smiles="[NH]N")],
                              'r_label_map': {'*1': 5, '*2': 9, '*3': 0}}, ]
        self.assertEqual(products, expected_products)

        # NH + N2H3 <=> NH2 + H2NN(T)
        rxn_3 = ARCReaction(r_species=[ARCSpecies(label='NH', smiles='[NH]'), ARCSpecies(label='N2H3', smiles='N[NH]')],
                             p_species=[ARCSpecies(label='NH2', smiles='[NH2]'), ARCSpecies(label='N2H2(T)', smiles='[NH][NH]')])
        products = get_reaction_family_products(rxn_3)
        products.sort(key=lambda d: (d['family'], tuple(sorted(d['r_label_map'].items()))))
        expected_products = [{'family': 'H_Abstraction',
                              'group_labels': ('Y_1centerbirad', 'Xrad_H'),
                              'products': [Molecule(smiles="[NH-][NH+]"), Molecule(smiles="[NH2]")],
                              'r_label_map': {'*3': 0, '*1': 2, '*2': 4},
                              'p_label_map': {'*1': 2, '*3': 4, '*2': 6},
                              'own_reverse': True,
                              'discovered_in_reverse': False},
                             {'family': 'H_Abstraction',
                              'group_labels': ('Y_1centerbirad', 'Xrad_H'),
                              'products': [Molecule(smiles="[NH-][NH+]"), Molecule(smiles="[NH2]")],
                              'r_label_map': {'*3': 0, '*1': 2, '*2': 5},
                              'p_label_map': {'*1': 2, '*3': 4, '*2': 6},
                              'own_reverse': True,
                              'discovered_in_reverse': False}]
        self.assertEqual(products, expected_products)

    def test_get_reaction_family_products_cyclic_ether_formation(self):
        """Test determining the reaction family using product dicts"""
        rxn_2f = ARCReaction(r_species=[ARCSpecies(label='C2H3O3', smiles='[CH2]C(=O)OO')],
                             p_species=[ARCSpecies(label='C2H2O2', smiles='O=C1CO1'),
                                        ARCSpecies(label='OH', smiles='[OH]')])
        products = get_reaction_family_products(rxn_2f)
        expected_products = [{'family': 'Cyclic_Ether_Formation',
                              'group_labels': 'R2OO',
                              'products': [Molecule(smiles="[OH]"), Molecule(smiles="O=C1CO1")],
                              'r_label_map': {'*4': 1, '*2': 3, '*1': 0, '*3': 4},
                              'p_label_map': {'*3': 1, '*1': 2, '*4': 3, '*2': 5},
                              'own_reverse': False,
                              'discovered_in_reverse': False}]
        self.assertEqual(products, expected_products)

        rxn_2_r = ARCReaction(p_species=[ARCSpecies(label='C2H3O3', smiles='[CH2]C(=O)OO')],
                              r_species=[ARCSpecies(label='C2H2O2', smiles='O=C1CO1'),
                                         ARCSpecies(label='OH', smiles='[OH]')])
        products = get_reaction_family_products(rxn_2_r, rmg_family_set=['Cyclic_Ether_Formation'])
        expected_products = [{'family': 'Cyclic_Ether_Formation',
                              'group_labels': 'R2OO',
                              'products': [Molecule(smiles="[OH]"), Molecule(smiles="O=C1CO1")],
                              'r_label_map': {'*4': 1, '*2': 3, '*1': 0, '*3': 4},
                              'p_label_map': {'*3': 1, '*1': 2, '*4': 3, '*2': 5},
                              'own_reverse': False,
                              'discovered_in_reverse': True}]
        self.assertEqual(products, expected_products)

    def test_get_reaction_family_migration(self):
        """Test determining the reaction family using product dicts"""
        rxn_3 = ARCReaction(r_species=[ARCSpecies(label='CCC[O]', smiles='CCC[O]')],
                            p_species=[ARCSpecies(label='C[CH]CO', smiles='C[CH]CO')])
        products = get_reaction_family_products(rxn_3, rmg_family_set=['intra_H_migration'])
        expected_products = [{'discovered_in_reverse': False,
                              'family': 'intra_H_migration',
                              'group_labels': 'R3Hall',
                              'r_label_map': {'*1': 3, '*2': 1, '*3': 7, '*4': 2},
                              'p_label_map': {'*1': 3, '*2': 1, '*3': 7, '*4': 2},
                              'own_reverse': True,
                              'products': [Molecule(smiles="C[CH]CO")]},
                             {'discovered_in_reverse': False,
                              'family': 'intra_H_migration',
                              'group_labels': 'R3Hall',
                              'r_label_map': {'*1': 3, '*2': 1, '*3': 8, '*4': 2},
                              'p_label_map': {'*1': 3, '*2': 1, '*3': 8, '*4': 2},
                              'own_reverse': True,
                              'products': [Molecule(smiles="C[CH]CO")]}]
        self.assertEqual(products, expected_products)

        rxn_8 = ARCReaction(r_species=[ARCSpecies(label='C3H7O2a', smiles='C[CH]COO')],
                            p_species=[ARCSpecies(label='C3H7O2b', smiles='CC(O)C[O]')])
        products = get_reaction_family_products(rxn_8, rmg_family_set=['intra_OH_migration'])
        expected_products = [{'discovered_in_reverse': False,
                              'family': 'intra_OH_migration',
                              'group_labels': 'R2OOH',
                              'r_label_map': {'*1': 1, '*2': 3, '*3': 4, '*4': 2},
                              'p_label_map': {'*1': 1, '*2': 3, '*3': 4, '*4': 2},
                              'own_reverse': False,
                              'products': [Molecule(smiles="CC(O)C[O]")]}]
        self.assertEqual(products, expected_products)

        rxn_9 = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C[CH]CCCC')],  # iso-teleological paths
                            p_species=[ARCSpecies(label='P', smiles='[CH2]CCCCC')])
        products = get_reaction_family_products(rxn_9, rmg_family_set=['intra_H_migration'])
        expected_products = [{'discovered_in_reverse': False,
                              'family': 'intra_H_migration',
                              'group_labels': 'R5Hall',
                              'r_label_map': {'*1': 1, '*2': 5, '*3': 16, '*4': 2, '*5': 4, '*6': 3},
                              'p_label_map': {'*1': 1, '*2': 5, '*3': 16, '*4': 2, '*5': 4, '*6': 3},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[CH2]CCCCC")]},
                             {'discovered_in_reverse': False,
                              'family': 'intra_H_migration',
                              'group_labels': 'R5Hall',
                              'r_label_map': {'*1': 1, '*2': 5, '*3': 17, '*4': 2, '*5': 4, '*6': 3},
                              'p_label_map': {'*1': 1, '*2': 5, '*3': 17, '*4': 2, '*5': 4, '*6': 3},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[CH2]CCCCC")]},
                             {'discovered_in_reverse': False,
                              'family': 'intra_H_migration',
                              'group_labels': 'R5Hall',
                              'r_label_map': {'*1': 1, '*2': 5, '*3': 18, '*4': 2, '*5': 4, '*6': 3},
                              'p_label_map': {'*1': 1, '*2': 5, '*3': 18, '*4': 2, '*5': 4, '*6': 3},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[CH2]CCCCC")]},
                             {'discovered_in_reverse': False,
                              'family': 'intra_H_migration',
                              'group_labels': 'R2H',
                              'r_label_map': {'*1': 1, '*2': 0, '*3': 6},
                              'p_label_map': {'*1': 1, '*2': 0, '*3': 6},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[CH2]CCCCC")]},
                             {'discovered_in_reverse': False,
                              'family': 'intra_H_migration',
                              'group_labels': 'R2H',
                              'r_label_map': {'*1': 1, '*2': 0, '*3': 7},
                              'p_label_map': {'*1': 1, '*2': 0, '*3': 7},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[CH2]CCCCC")]},
                             {'discovered_in_reverse': False,
                              'family': 'intra_H_migration',
                              'group_labels': 'R2H',
                              'r_label_map': {'*1': 1, '*2': 0, '*3': 8},
                              'p_label_map': {'*1': 1, '*2': 0, '*3': 8},
                              'own_reverse': True,
                              'products': [Molecule(smiles="[CH2]CCCCC")]}]
        self.assertEqual(products, expected_products)

    def test_get_reaction_family_ketoenol(self):
        """Test determining the reaction family using product dicts"""
        rxn_4f = ARCReaction(r_species=[ARCSpecies(label='HOCCOH', smiles='OC=CO')],
                             p_species=[ARCSpecies(label='HOCCO', smiles='OCC=O')])
        products = get_reaction_family_products(rxn_4f, rmg_family_set=['Ketoenol'])
        expected_products = [{'discovered_in_reverse': False,
                              'family': 'Ketoenol',
                              'group_labels': 'Root',
                              'r_label_map': {'*1': 2, '*2': 1, '*3': 0, '*4': 4},
                              'p_label_map': {'*1': 2, '*2': 1, '*3': 0, '*4': 4},
                              'own_reverse': False,
                              'products': [Molecule(smiles="O=CCO")]},
                             {'discovered_in_reverse': False,
                              'family': 'Ketoenol',
                              'group_labels': 'Root',
                              'r_label_map': {'*1': 1, '*2': 2, '*3': 3, '*4': 7},
                              'p_label_map': {'*1': 1, '*2': 2, '*3': 3, '*4': 7},
                              'own_reverse': False,
                              'products': [Molecule(smiles="O=CCO")]}]
        self.assertEqual(products, expected_products)

        rxn_4r = ARCReaction(r_species=[ARCSpecies(label='HOCCO', smiles='OCC=O')],
                             p_species=[ARCSpecies(label='HOCCOH', smiles='OC=CO')])
        products = get_reaction_family_products(rxn_4r, rmg_family_set=['Ketoenol'])
        expected_products = [{'discovered_in_reverse': True,
                              'family': 'Ketoenol',
                              'group_labels': 'Root',
                              'r_label_map': {'*1': 2, '*2': 1, '*3': 0, '*4': 4},
                              'p_label_map': {'*1': 2, '*2': 1, '*3': 0, '*4': 4},
                              'own_reverse': False,
                              'products': [Molecule(smiles="O=CCO")]},
                             {'discovered_in_reverse': True,
                              'family': 'Ketoenol',
                              'group_labels': 'Root',
                              'r_label_map': {'*1': 1, '*2': 2, '*3': 3, '*4': 7},
                              'p_label_map': {'*1': 1, '*2': 2, '*3': 3, '*4': 7},
                              'own_reverse': False,
                              'products': [Molecule(smiles="O=CCO")]}]
        self.assertEqual(products, expected_products)

    def test_get_reaction_family_insertion(self):
        """Test determining the reaction family using product dicts"""
        # Test a family that is bimolecular, but the two reactants are defined as a single group in the recipe:
        rxn_5f = ARCReaction(r_species=[ARCSpecies(label='CO2', smiles='O=C=O'),
                                        ARCSpecies(label='H2', smiles='[H][H]')],
                             p_species=[ARCSpecies(label='CHOOH', smiles='O=CO')])
        products = get_reaction_family_products(rxn_5f, rmg_family_set=['1,3_Insertion_CO2'])
        expected_products = [{'discovered_in_reverse': False,
                              'family': '1,3_Insertion_CO2',
                              'group_labels': 'Root',
                              'r_label_map': {'*1': 1, '*2': 0, '*3': 4, '*4': 3},
                              'p_label_map': {'*1': 1, '*2': 0, '*3': 4, '*4': 3},
                              'own_reverse': False,
                              'products': [Molecule(smiles="O=CO")]},
                             {'discovered_in_reverse': False,
                              'family': '1,3_Insertion_CO2',
                              'group_labels': 'Root',
                              'r_label_map': {'*1': 1, '*2': 0, '*3': 3, '*4': 4},
                              'p_label_map': {'*1': 1, '*2': 0, '*3': 3, '*4': 4},
                              'own_reverse': False,
                              'products': [Molecule(smiles="O=CO")]},
                             {'discovered_in_reverse': False,
                              'family': '1,3_Insertion_CO2',
                              'group_labels': 'Root',
                              'r_label_map': {'*1': 1, '*2': 2, '*3': 4, '*4': 3},
                              'p_label_map': {'*1': 1, '*2': 2, '*3': 4, '*4': 3},
                              'own_reverse': False,
                              'products': [Molecule(smiles="O=CO")]},
                             {'discovered_in_reverse': False,
                              'family': '1,3_Insertion_CO2',
                              'group_labels': 'Root',
                              'r_label_map': {'*1': 1, '*2': 2, '*3': 3, '*4': 4},
                              'p_label_map': {'*1': 1, '*2': 2, '*3': 3, '*4': 4},
                              'own_reverse': False,
                              'products': [Molecule(smiles="O=CO")]}]
        self.assertEqual(products, expected_products)

        rxn_5r = ARCReaction(r_species=[ARCSpecies(label='CHOOH', smiles='O=CO')],
                             p_species=[ARCSpecies(label='CO2', smiles='O=C=O'),
                                        ARCSpecies(label='H2', smiles='[H][H]')])
        products = get_reaction_family_products(rxn_5r, rmg_family_set=['1,3_Insertion_CO2'])
        expected_products = [{'discovered_in_reverse': True,
                              'family': '1,3_Insertion_CO2',
                              'group_labels': 'Root',
                              'r_label_map': {'*1': 1, '*2': 0, '*3': 4, '*4': 3},
                              'p_label_map': {'*1': 1, '*2': 0, '*3': 4, '*4': 3},
                              'own_reverse': False,
                              'products': [Molecule(smiles="O=CO")]},
                             {'discovered_in_reverse': True,
                              'family': '1,3_Insertion_CO2',
                              'group_labels': 'Root',
                              'r_label_map': {'*1': 1, '*2': 0, '*3': 3, '*4': 4},
                              'p_label_map': {'*1': 1, '*2': 0, '*3': 3, '*4': 4},
                              'own_reverse': False,
                              'products': [Molecule(smiles="O=CO")]},
                             {'discovered_in_reverse': True,
                              'family': '1,3_Insertion_CO2',
                              'group_labels': 'Root',
                              'r_label_map': {'*1': 1, '*2': 2, '*3': 4, '*4': 3},
                              'p_label_map': {'*1': 1, '*2': 2, '*3': 4, '*4': 3},
                              'own_reverse': False,
                              'products': [Molecule(smiles="O=CO")]},
                             {'discovered_in_reverse': True,
                              'family': '1,3_Insertion_CO2',
                              'group_labels': 'Root',
                              'r_label_map': {'*1': 1, '*2': 2, '*3': 3, '*4': 4},
                              'p_label_map': {'*1': 1, '*2': 2, '*3': 3, '*4': 4},
                              'own_reverse': False,
                              'products': [Molecule(smiles="O=CO")]}]
        self.assertEqual(products, expected_products)

    def test_get_reaction_family_elimination(self):
        """Test determining the reaction family using product dicts"""
        ho2_xyz = {'coords': ((0.0558910, -0.6204870, 0.0000000),
                              (0.0558910, 0.7272050, 0.0000000),
                              (-0.8942590, -0.8537420, 0.0000000)),
                   'isotopes': (16, 16, 1), 'symbols': ('O', 'O', 'H')}
        r_xyz = """N      -0.82151000   -0.98211000   -0.58727000
                   C      -0.60348000    0.16392000    0.30629000
                   C       0.85739000    0.41515000    0.58956000
                   C       1.91892000   -0.27446000    0.14220000
                   O      -1.16415000    1.38916000   -0.20784000
                   O      -2.39497344    1.57487672    0.46214548
                   H      -0.50088000   -0.69919000   -1.51181000
                   H      -1.83926000   -1.03148000   -0.69340000
                   H      -1.09049000   -0.04790000    1.26633000
                   H       1.04975000    1.25531000    1.25575000
                   H       2.92700000    0.00462000    0.43370000
                   H       1.81273000   -1.13911000   -0.50660000"""  # NC(C=C)O[O]
        p_2_xyz = """N      -1.60333711   -0.23049987   -0.35673484
                     C      -0.63074775    0.59837442    0.08043329
                     C       0.59441219    0.18489797    0.16411656
                     C       1.81978128   -0.23541908    0.24564488
                     H      -2.56057110    0.09083582   -0.42266843
                     H      -1.37296018   -1.18147301   -0.62077856
                     H      -0.92437032    1.60768040    0.35200716
                     H       2.49347824   -0.13648710   -0.59717108
                     H       2.18431385   -0.69791121    1.15515621"""  # NC=C=C
        rxn_1 = ARCReaction(r_species=[ARCSpecies(label='R', smiles='NC(C=C)O[O]', xyz=r_xyz)],
                            p_species=[ARCSpecies(label='HO2', smiles='O[O]', xyz=ho2_xyz),
                                       ARCSpecies(label='P2', smiles='NC=C=C', xyz=p_2_xyz)])
        products = get_reaction_family_products(rxn_1, rmg_family_set=['HO2_Elimination_from_PeroxyRadical'])
        expected_products = [{'family': 'HO2_Elimination_from_PeroxyRadical',
                              'group_labels': 'R2OO',
                              'products': [Molecule(smiles="NC=C=C"), Molecule(smiles="[O]O")],
                              'r_label_map': {'*2': 1, '*1': 2, '*3': 4, '*4': 5, '*5': 9},
                              'p_label_map': {'*1': 2, '*2': 4, '*3': 9, '*4': 10, '*5': 11},
                              'own_reverse': False, 'discovered_in_reverse': False}]
        self.assertEqual(products, expected_products)

        rxn_6 = ARCReaction(r_species=[ARCSpecies(label='C2H3O3', smiles='CC(=O)O[O]')],
                            p_species=[ARCSpecies(label='C2H2O', smiles='C=C=O'),
                                       ARCSpecies(label='HO2', smiles='O[O]')])
        products = get_reaction_family_products(rxn_6, rmg_family_set=['HO2_Elimination_from_PeroxyRadical'])
        expected_products = [{'discovered_in_reverse': False,
                              'family': 'HO2_Elimination_from_PeroxyRadical',
                              'group_labels': 'R2OO',
                              'r_label_map': {'*1': 0, '*2': 1, '*3': 3, '*4': 4, '*5': 5},
                              'p_label_map': {'*1': 1, '*2': 2, '*3': 5, '*4': 6, '*5': 7},
                              'own_reverse': False,
                              'products': [Molecule(smiles="C=C=O"), Molecule(smiles="[O]O")]},
                             {'discovered_in_reverse': False,
                              'family': 'HO2_Elimination_from_PeroxyRadical',
                              'group_labels': 'R2OO',
                              'r_label_map': {'*1': 0, '*2': 1, '*3': 3, '*4': 4, '*5': 6},
                              'p_label_map': {'*1': 1, '*2': 2, '*3': 5, '*4': 6, '*5': 7},
                              'own_reverse': False,
                              'products': [Molecule(smiles="C=C=O"), Molecule(smiles="[O]O")]},
                             {'discovered_in_reverse': False,
                              'family': 'HO2_Elimination_from_PeroxyRadical',
                              'group_labels': 'R2OO',
                              'r_label_map': {'*1': 0, '*2': 1, '*3': 3, '*4': 4, '*5': 7},
                              'p_label_map': {'*1': 3, '*2': 4, '*3': 2, '*4': 1, '*5': 0},
                              'own_reverse': False,
                              'products': [Molecule(smiles="[O]O"), Molecule(smiles="C=C=O")]}]
        self.assertEqual(products, expected_products)

    def test_get_reaction_family_r_add_mult_bond(self):
        """Test determining the reaction family using product dicts"""
        spc_1 = ARCSpecies(label='C2H3O3', smiles='[CH2]C(=O)OO')
        spc_1.mol_list = generate_resonance_structures_safely(spc_1.mol, keep_isomorphic=True)
        rxn_7 = ARCReaction(r_species=[spc_1],
                            p_species=[ARCSpecies(label='C2H2O', smiles='C=C=O'),
                                       ARCSpecies(label='HO2', smiles='O[O]')])
        products = get_reaction_family_products(rxn_7, rmg_family_set=['R_Addition_MultipleBond'])
        expected_products = [{'discovered_in_reverse': True,
                              'family': 'R_Addition_MultipleBond',
                              'group_labels': ('R_R', 'OJ_sec'),
                              'r_label_map': {'*1': 1, '*2': 0, '*3': 6},
                              'p_label_map': {'*1': 1, '*2': 0, '*3': 6},
                              'own_reverse': False,
                              'products': [Molecule(smiles="[CH2]C(=O)OO")]},
                             {'discovered_in_reverse': True,
                              'family': 'R_Addition_MultipleBond',
                              'group_labels': ('R_R', 'OJ_sec'),
                              'r_label_map': {'*1': 1, '*2': 2, '*3': 6},
                              'p_label_map': {'*1': 1, '*2': 2, '*3': 6},
                              'own_reverse': False,
                              'products': [Molecule(smiles="C=C([O])OO")]}]
        self.assertEqual(products, expected_products)

    def test_get_reaction_family_products_considering_resonance(self):
        """Test determining the reaction family using product dicts for the non-trivial resonance structure"""
        rxn_0a = ARCReaction(r_species=[ARCSpecies(label='R1', smiles='CC(C=S)S'),
                                        ARCSpecies(label='R2', smiles='C=C[CH]C')],
                             p_species=[ARCSpecies(label='P1', smiles='[S]C=C(S)C'),
                                        ARCSpecies(label='P2', smiles='C=CCC')])
        products = get_reaction_family_products(rxn_0a,rmg_family_set=['H_Abstraction'])
        expected_products = [{'family': 'H_Abstraction', 'group_labels': ('X_H', 'Y_rad'),
                              'products': [Molecule(smiles="C=CCC"), Molecule(smiles="C[C](C=S)S")],
                              'r_label_map': {'*1': 1, '*2': 8, '*3': 13},
                              'p_label_map': {'*3': 2, '*2': 7, '*1': 13},
                              'own_reverse': True, 'discovered_in_reverse': False}]
        self.assertEqual(products, expected_products)

    def test_determine_possible_reaction_products_from_family(self):
        """Test determining the possible reaction products from a family"""
        rxn_1 = ARCReaction(r_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC')],
                            p_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C')])
        product_dicts = determine_possible_reaction_products_from_family(rxn_1, family_label='intra_H_migration')
        expected_product_dicts = [{'family': 'intra_H_migration',
                                   'group_labels': 'R2H',
                                   'products': [Molecule(smiles="C[CH]C")],
                                   'r_label_map': {'*2': 1, '*1': 0, '*3': 5},
                                   'p_label_map': {'*1': 0, '*2': 1, '*3': 5},
                                   'own_reverse': True, 'discovered_in_reverse': False},
                                  {'family': 'intra_H_migration',
                                   'group_labels': 'R2H',
                                   'products': [Molecule(smiles="C[CH]C")],
                                   'r_label_map': {'*2': 1, '*1': 0, '*3': 6},
                                   'p_label_map': {'*1': 0, '*2': 1, '*3': 6},
                                   'own_reverse': True, 'discovered_in_reverse': False}]
        self.assertTrue(is_equal_family_product_dicts(product_dicts, expected_product_dicts))

        rxn_2 = ARCReaction(r_species=[ARCSpecies(label='2_butyl', smiles='C[CH]CC')],
                            p_species=[ARCSpecies(label='1_butyl', smiles='[CH2]CCC')])
        product_dicts = determine_possible_reaction_products_from_family(rxn_2, family_label='intra_H_migration')
        expected_product_dicts = [{'family': 'intra_H_migration',
                                   'group_labels': 'R3Hall',
                                   'products': [Molecule(smiles="[CH2]CCC")],
                                   'r_label_map': {'*4': 2, '*2': 3, '*1': 1, '*3': 10},
                                   'p_label_map': {'*1': 1, '*4': 2, '*2': 3, '*3': 10},
                                   'own_reverse': True, 'discovered_in_reverse': False},
                                  {'family': 'intra_H_migration',
                                   'group_labels': 'R3Hall',
                                   'products': [Molecule(smiles="[CH2]CCC")],
                                   'r_label_map': {'*4': 2, '*2': 3, '*1': 1, '*3': 11},
                                   'p_label_map': {'*1': 1, '*4': 2, '*2': 3, '*3': 11},
                                   'own_reverse': True, 'discovered_in_reverse': False},
                                  {'family': 'intra_H_migration',
                                   'group_labels': 'R3Hall',
                                   'products': [Molecule(smiles="[CH2]CCC")],
                                   'r_label_map': {'*4': 2, '*2': 3, '*1': 1, '*3': 12},
                                   'p_label_map': {'*1': 1, '*4': 2, '*2': 3, '*3': 12},
                                   'own_reverse': True, 'discovered_in_reverse': False},
                                  {'family': 'intra_H_migration',
                                   'group_labels': 'R2H',
                                   'products': [Molecule(smiles="[CH2]CCC")],
                                   'r_label_map': {'*2': 0, '*1': 1, '*3': 4},
                                   'p_label_map': {'*2': 0, '*1': 1, '*3': 4},
                                   'own_reverse': True, 'discovered_in_reverse': False},
                                  {'family': 'intra_H_migration',
                                   'group_labels': 'R2H',
                                   'products': [Molecule(smiles="[CH2]CCC")],
                                   'r_label_map': {'*2': 0, '*1': 1, '*3': 5},
                                   'p_label_map': {'*2': 0, '*1': 1, '*3': 5},
                                   'own_reverse': True, 'discovered_in_reverse': False},
                                  {'family': 'intra_H_migration',
                                   'group_labels': 'R2H',
                                   'products': [Molecule(smiles="[CH2]CCC")],
                                   'r_label_map': {'*2': 0, '*1': 1, '*3': 6},
                                   'p_label_map': {'*2': 0, '*1': 1, '*3': 6},
                                   'own_reverse': True, 'discovered_in_reverse': False}]
        self.assertTrue(is_equal_family_product_dicts(product_dicts, expected_product_dicts))

    def test_check_product_isomorphism(self):
        """Test checking product isomorphism"""
        product_1 = Molecule(smiles='C[CH]C')
        product_2 = ARCSpecies(label='S1', mol=Molecule(smiles='C[CH]C'))
        self.assertTrue(check_product_isomorphism([product_1], [product_2]))
        product_2 = ARCSpecies(label='S1', mol=Molecule(smiles='[CH2]CC'))
        self.assertFalse(check_product_isomorphism([product_1], [product_2]))

        product_1 = Molecule(smiles='C=C[O]')
        product_2 = ARCSpecies(label='S1', mol=Molecule(smiles='[CH2]C=O'))
        self.assertTrue(check_product_isomorphism([product_1], [product_2]))

        product_1 = Molecule(smiles='C[C](C=S)S')
        product_2 = ARCSpecies(label='S1', mol=Molecule(smiles='[S]C=C(S)C'))
        self.assertTrue(check_product_isomorphism([product_1], [product_2]))

        product_1 = Molecule(smiles='[CH2]C(C=S)S')
        self.assertFalse(check_product_isomorphism([product_1], [product_2]))

        products = [Molecule(smiles="[CH2]C(C=S)S")]
        p_species = [ARCSpecies(label="P1", smiles="[S]C=C(S)C", is_ts=False, multiplicity=2, charge=0),]
        self.assertFalse(check_product_isomorphism(products, p_species))

        products = [Molecule(smiles="C=CCC"), Molecule(smiles="[CH2]C(C=S)S")]
        p_species = [ARCSpecies(label="P1", smiles="[S]C=C(S)C", is_ts=False, multiplicity=2, charge=0),
                     ARCSpecies(label="P2", smiles="C=CCC", is_ts=False, multiplicity=1, charge=0)]
        self.assertFalse(check_product_isomorphism(products, p_species))

        products = [Molecule(smiles="[NH]N"), Molecule(smiles="[NH-][NH2+]")]  # a non-trivial resonance structure of N2H3
        p_species = [ARCSpecies(label="P1", smiles="N[NH]", is_ts=False, multiplicity=2, charge=0),
                     ARCSpecies(label="P2", smiles="N[NH]", is_ts=False, multiplicity=2, charge=0)]
        self.assertTrue(check_product_isomorphism(products, p_species))

    def test_check_product_isomorphism_keeps_species_atom_order(self):
        """check_product_isomorphism keeps the atom order of the species' mol and of its mol_list."""
        xyz = """H 0.0 0.0 0.0
O 0.96 0.0 0.0
C 1.4 1.35 0.0
H 1.0 1.85 0.89
H 1.0 1.85 -0.89
C 2.9 1.35 0.0
H 3.3 0.35 0.0
H 3.3 1.85 0.89
H 3.3 1.85 -0.89"""
        for own_mol_in_list in (False, True):
            spc = ARCSpecies(label='EtOH', xyz=xyz)
            if own_mol_in_list:
                spc.mol_list = [spc.mol]
            mol_order = list(spc.mol.atoms)
            list_orders = [list(mol.atoms) for mol in spc.mol_list]
            self.assertTrue(check_product_isomorphism([Molecule(smiles='CCO')], [spc]))
            self.assertEqual(spc.mol.atoms, mol_order, msg=f'own_mol_in_list={own_mol_in_list}')
            self.assertEqual([mol.atoms for mol in spc.mol_list], list_orders, msg=f'own_mol_in_list={own_mol_in_list}')

    def test_get_all_families(self):
        """Test getting all families from RMG and/or ARC"""
        families = get_all_families(consider_arc_families=False)
        self.assertIsInstance(families, list)
        self.assertIn('1,3_Insertion_ROR', families)
        self.assertIn('6_membered_central_C-C_shift', families)
        self.assertIn('H_Abstraction', families)
        self.assertIn('intra_H_migration', families)
        self.assertIn('Retroene', families)
        self.assertIn('Ketoenol', families)
        self.assertIn('intra_NO2_ONO_conversion', families)
        self.assertIn('intra_OH_migration', families)
        families = get_all_families(consider_rmg_families=False)
        self.assertIsInstance(families, list)
        self.assertIn('carbonyl_based_hydrolysis', families)
        self.assertIn('ether_hydrolysis', families)
        self.assertIn('nitrile_hydrolysis', families)
        families = get_all_families(rmg_family_set=['H_Abstraction'])
        self.assertEqual(families, ['H_Abstraction'])

    def test_get_all_families_is_deterministically_ordered(self):
        """Test that the family order within each tier does not depend on set or file system iteration order"""
        rmg_families = get_all_families(consider_arc_families=False)
        arc_families = get_all_families(consider_rmg_families=False)
        self.assertEqual(rmg_families, sorted(rmg_families))
        self.assertEqual(arc_families, sorted(arc_families))
        self.assertEqual(get_all_families(), rmg_families + arc_families)
        recommended = set()
        for family_set_label, families in get_rmg_recommended_family_sets().items():
            if 'surface' not in family_set_label:
                recommended.update(families)
        all_families = get_all_families(rmg_family_set='all', consider_arc_families=False)
        self.assertEqual(len(all_families), len(set(all_families)))
        recommended_tier = [family for family in all_families if family in recommended]
        directory_tier = [family for family in all_families if family not in recommended]
        self.assertEqual(recommended_tier, sorted(recommended_tier))
        self.assertEqual(directory_tier, sorted(directory_tier))
        self.assertLess(all_families.index('Intra_Diels_alder_monocyclic'), all_families.index('Intra_R_Add_Exocyclic'))

    def test_get_all_families_rejects_unknown_set_name(self):
        """An unknown family-set string should raise ValueError, not fall through to KeyError."""
        with self.assertRaises(ValueError):
            get_all_families(rmg_family_set='not_a_real_family_set', consider_arc_families=False)

    def test_rmg_family_set_setting_ships_as_default(self):
        """ARC ships with the 'default' family set, so an untouched installation considers
        only RMG's recommended families."""
        self.assertEqual(shipped_rmg_family_set, 'default')
        with mock.patch.dict(settings, {'rmg_family_set': 'default'}):
            self.assertEqual(get_all_families(consider_arc_families=False),
                             get_all_families(rmg_family_set='default', consider_arc_families=False))
            self.assertIn('H_Abstraction', get_all_families(consider_arc_families=False))

    def test_bare_calls_honour_the_rmg_family_set_setting(self):
        """get_all_families() and check_family_name() consider the configured family set when no
        set is named at the call site, rather than a hard-coded 'default'."""
        with mock.patch.dict(settings, {'rmg_family_set': 'default'}):
            default_families = get_all_families(consider_arc_families=False)
            self.assertNotIn('Br_Abstraction', default_families)
            self.assertFalse(check_family_name('Br_Abstraction'))
        with mock.patch.dict(settings, {'rmg_family_set': 'all'}):
            all_families = get_all_families(consider_arc_families=False)
            self.assertIn('Br_Abstraction', all_families)
            self.assertTrue(check_family_name('Br_Abstraction'))
            self.assertEqual(get_all_families(rmg_family_set='default', consider_arc_families=False),
                             default_families)
        with mock.patch.dict(settings, {'rmg_family_set': 'default'}):
            self.assertEqual(get_all_families(consider_arc_families=False), default_families)
            self.assertFalse(check_family_name('Br_Abstraction'))

    def test_all_includes_database_directory_families(self):
        """'all' includes families that exist in the RMG database as directories but belong to no
        recommended family set, e.g. Intra_RH_Add_Exocyclic, without introducing duplicates."""
        directory_families = get_rmg_family_directories()
        self.assertIsInstance(directory_families, list)
        self.assertIn('Intra_RH_Add_Exocyclic', directory_families)
        self.assertIn('Intra_RH_Add_Endocyclic', directory_families)
        all_families = get_all_families(rmg_family_set='all', consider_arc_families=False)
        default_families = get_all_families(rmg_family_set='default', consider_arc_families=False)
        self.assertTrue(set(default_families).issubset(set(all_families)))
        for family in directory_families:
            self.assertIn(family, all_families)
        self.assertEqual(len(all_families), len(set(all_families)))
        self.assertNotIn('Intra_RH_Add_Exocyclic', default_families)
        self.assertIn('Surface_Proton_Electron_Reduction_Alpha', all_families)

    def test_directory_only_families_are_ordered_last(self):
        """Under 'all', every family reachable only as an RMG database directory is positioned after
        every family a recommended family set contributes, and the result is not alphabetically
        sorted. Sorting the result or de-duplicating it through a set would break this."""
        all_families = get_all_families(rmg_family_set='all', consider_arc_families=False)
        recommended = set()
        for family_set_label, families in get_rmg_recommended_family_sets().items():
            if 'surface' not in family_set_label:
                recommended.update(families)
        recommended_positions = [i for i, fam in enumerate(all_families) if fam in recommended]
        directory_only_positions = [i for i, fam in enumerate(all_families) if fam not in recommended]
        self.assertTrue(len(recommended_positions))
        self.assertTrue(len(directory_only_positions))
        self.assertLess(max(recommended_positions), min(directory_only_positions))
        self.assertLess(all_families.index('Intra_R_Add_Exocyclic'),
                        all_families.index('Intra_RH_Add_Endocyclic'))
        self.assertLess(all_families.index('Intra_R_Add_Exocyclic'),
                        all_families.index('Intra_RH_Add_Exocyclic'))
        self.assertNotEqual(all_families, sorted(all_families))

    def test_rmg_family_set_setting_reaches_a_directory_only_family(self):
        """Setting rmg_family_set to 'all' makes a family that exists only as a database directory
        reachable through the bare call and through check_family_name()."""
        with mock.patch.dict(settings, {'rmg_family_set': 'default'}):
            self.assertNotIn('Intra_RH_Add_Exocyclic', get_all_families(consider_arc_families=False))
            self.assertFalse(check_family_name('Intra_RH_Add_Exocyclic'))
        with mock.patch.dict(settings, {'rmg_family_set': 'all'}):
            self.assertIn('Intra_RH_Add_Exocyclic', get_all_families(consider_arc_families=False))
            self.assertTrue(check_family_name('Intra_RH_Add_Exocyclic'))

    def test_get_rmg_recommended_family_sets(self):
        """Test getting RMG recommended family sets"""
        recommended_families = get_rmg_recommended_family_sets()
        self.assertIn('default', recommended_families)
        self.assertIn('ch_pyrolysis', recommended_families)
        self.assertIn('liquid_peroxide', recommended_families)
        for family_set in recommended_families.values():
            self.assertIsInstance(family_set, tuple)
        self.assertIn('H_Abstraction', recommended_families['default'])

    def test_load(self):
        """Test loading a reaction family from the RMG database"""
        fam_1 = ReactionFamily('1,3_NH3_elimination')
        self.assertEqual(fam_1.label, '1,3_NH3_elimination')
        self.assertTrue(fam_1.reversible)
        self.assertFalse(fam_1.own_reverse)
        self.assertEqual(fam_1.reactants, [['Root']])
        self.assertEqual(fam_1.product_num, 2)
        self.assertEqual(fam_1.entries, {'Root': """1 *1 N   u0 p1 c0 {2,S} {4,S} {5,S}
2 *2 R!H u0 c0 {1,S} {3,[S,D]}
3 *3 R!H u0 c0 {2,[S,D]} {6,S}
4    H   u0 p0 c0 {1,S}
5    H   u0 p0 c0 {1,S}
6 *4 H   u0 p0 c0 {3,S}"""})
        self.assertEqual(fam_1.actions, [['FORM_BOND', '*1', 1, '*4'],
                                         ['BREAK_BOND', '*1', 1, '*2'],
                                         ['BREAK_BOND', '*3', 1, '*4'],
                                         ['CHANGE_BOND', '*2', 1, '*3']])

        fam_2 = ReactionFamily('Retroene')
        self.assertEqual(fam_2.label, 'Retroene')
        self.assertTrue(fam_2.reversible)
        self.assertFalse(fam_2.own_reverse)
        self.assertEqual(fam_2.reactants, [['Root']])
        self.assertEqual(fam_2.product_num, 2)
        self.assertEqual(fam_2.entries, {'Root': """1 *3 R!H    u0 {2,S} {3,[S,D]}
2 *4 R!H    u0 {1,S} {4,[S,D]}
3 *2 R!H    u0 {1,[S,D]} {5,[D,T,B]}
4 *5 R!H    u0 {2,[S,D]} {6,S}
5 *1 R!H    u0 {3,[D,T,B]}
6 *6 [H,Li] u0 {4,S}"""})
        self.assertEqual(fam_2.actions, [['CHANGE_BOND', '*1', -1, '*2'],
                                         ['BREAK_BOND', '*5', 1, '*6'],
                                         ['BREAK_BOND', '*3', 1, '*4'],
                                         ['FORM_BOND', '*1', 1, '*6'],
                                         ['CHANGE_BOND', '*2', 1, '*3'],
                                         ['CHANGE_BOND', '*4', 1, '*5']])

        fam_3 = ReactionFamily('H_Abstraction')
        self.assertEqual(fam_3.label, 'H_Abstraction')
        self.assertTrue(fam_3.reversible)
        self.assertTrue(fam_3.own_reverse)
        self.assertEqual(fam_3.reactants, [['Xrad_H', 'X_H', 'C_quartet_H', 'C_doublet_H', 'CH2_triplet_H',
                                            'CH2_singlet_H', 'NH_triplet_H', 'NH_singlet_H'],
                                           ['Y_rad', 'Y_1centerbirad', 'N_atom_quartet', 'N_atom_doublet',
                                            'CH_quartet', 'CH_doublet', 'C_quintet', 'C_triplet']])
        self.assertEqual(fam_3.product_num, 2)
        self.assertEqual(fam_3.entries, {'CH2_singlet_H': '1 *1 C u0 p1 {2,S} {3,S}\n2 *2 H u0 {1,S}\n3    H u0 {1,S}',
                                         'CH2_triplet_H': '1 *1 Cs u2 {2,S} {3,S}\n2 *2 H  u0 {1,S}\n3    H  u0 {1,S}',
                                         'CH_doublet': '1 *3 C u1 p1 {2,S}\n2    H u0 {1,S}',
                                         'CH_quartet': '1 *3 C u3 p0 {2,S}\n2    H u0 p0 {1,S}',
                                         'C_doublet_H': '1 *1 C u1 p1 {2,S}\n2 *2 H u0 p0 {1,S}',
                                         'C_quartet_H': '1 *1 C u3 p0 {2,S}\n2 *2 H u0 p0 {1,S}',
                                         'C_quintet': '1 *3 C u4 p0',
                                         'C_triplet': '1 *3 C u2 p1',
                                         'NH_singlet_H': '1 *1 N u0 p2 {2,S}\n2 *2 H u0 {1,S}',
                                         'NH_triplet_H': '1 *1 N u2 p1 {2,S}\n2 *2 H u0 {1,S}',
                                         'N_atom_doublet': '1 *3 N u1 p2',
                                         'N_atom_quartet': '1 *3 N u3 p1',
                                         'X_H': '1 *1 R u0 {2,S}\n2 *2 H u0 {1,S}',
                                         'Xrad_H': '1 *1 R!H u1 {2,S}\n2 *2 H   u0 {1,S}',
                                         'Y_1centerbirad': '1 *3 [Cs,Cd,CO,CS,O,S,N] u2',
                                         'Y_rad': '1 *3 R u1'})
        self.assertEqual(fam_3.actions, [['BREAK_BOND', '*1', 1, '*2'],
                                         ['FORM_BOND', '*2', 1, '*3'],
                                         ['GAIN_RADICAL', '*1', 1],
                                         ['LOSE_RADICAL', '*3', 1]])

    def test_reaction_family_cache_returns_same_instance(self):
        """Test that ReactionFamily instances are cached per (label, consider_arc_families) key."""
        fam_1 = ReactionFamily('intra_H_migration')
        fam_2 = ReactionFamily('intra_H_migration')
        self.assertIs(fam_1, fam_2)
        fam_3 = ReactionFamily('H_Abstraction')
        self.assertIsNot(fam_1, fam_3)
        fam_4 = ReactionFamily('intra_H_migration', consider_arc_families=False)
        self.assertIsNot(fam_1, fam_4)
        self.assertEqual(fam_4.label, 'intra_H_migration')

    def test_reaction_family_none_label_raises(self):
        """Test that constructing a ReactionFamily without a label raises a ValueError."""
        with self.assertRaises(ValueError):
            ReactionFamily(None)

    def test_reaction_family_not_reinitialized_on_second_construction(self):
        """Test that a second construction of a cached ReactionFamily skips re-initialization."""
        fam = ReactionFamily('1,2_Insertion_CO', consider_arc_families=False)
        original_label = fam.label
        try:
            fam.label = 'sentinel'
            fam_again = ReactionFamily('1,2_Insertion_CO', consider_arc_families=False)
            self.assertIs(fam_again, fam)
            self.assertEqual(fam_again.label, 'sentinel')
        finally:
            fam.label = original_label

    def test_generate_products(self):
        """Test generating products from a family reaction"""
        nc3h7_xyz = """C       1.37804814    0.27791806   -0.19510872
C       0.17556863   -0.34036372    0.43264370
C      -0.83187347    0.70417963    0.88324345
H       2.32472321   -0.25030138   -0.17788282
H       1.28333786    1.14668473   -0.83693739
H      -0.29365347   -1.02041871   -0.28598479
H       0.48921065   -0.93758132    1.29559484
H      -1.19281046    1.29833383    0.03681883
H      -1.69637465    0.21982206    1.34848803
H      -0.39179140    1.38837612    1.61666966"""  # C_0 is the radical site that is labeled *1 in intra_H_migration
        reactants = [ARCSpecies(label='nC3H7', smiles='[CH2]CC', xyz=nc3h7_xyz)]
        fam_1 = ReactionFamily('intra_H_migration')
        products = fam_1.generate_products(reactants=reactants)
        # {'R2H': [[Molecule(smiles="C[CH]C")], [Molecule(smiles="C[CH]C")]],
        #  'R3Hall': [[Molecule(smiles="[CH2]CC")], [Molecule(smiles="[CH2]CC")], [Molecule(smiles="[CH2]CC")]]}
        self.assertEqual(list(products.keys()), ['R3Hall', 'R2H'])
        self.assertEqual(len(products['R2H']), 2)
        self.assertEqual(len(products['R3Hall']), 3)
        mol_2 = Molecule(smiles='C[CH]C')
        mol_3 = Molecule(smiles='CC[CH2]')
        for i, (mol, isomorphic_subgraph) in enumerate(products['R2H']):
            self.assertTrue(mol[0].is_isomorphic(mol_2))
            self.assertEqual(isomorphic_subgraph, {1: '*2', 0: '*1', 5 + i: '*3'})
        for i, (mol, isomorphic_subgraph) in enumerate(products['R3Hall']):
            self.assertTrue(mol[0].is_isomorphic(mol_3))
            self.assertEqual(isomorphic_subgraph, {1: '*4', 2: '*2', 0: '*1', 7 + i: '*3'})

        reactants = [ARCSpecies(label='OH', smiles='[OH]'), ARCSpecies(label='NCC', smiles='NCC')]
        fam_2 = ReactionFamily('H_Abstraction')
        products = fam_2.generate_products(reactants=reactants)
        # {('Y_rad', 'X_H'): [[Molecule(smiles="CC[NH]"), Molecule(smiles="O")],
        #                     [Molecule(smiles="CC[NH]"), Molecule(smiles="O")],
        #                     [Molecule(smiles="C[CH]N"), Molecule(smiles="O")],
        #                     [Molecule(smiles="C[CH]N"), Molecule(smiles="O")],
        #                     [Molecule(smiles="[CH2]CN"), Molecule(smiles="O")],
        #                     [Molecule(smiles="[CH2]CN"), Molecule(smiles="O")],
        #                     [Molecule(smiles="O"), Molecule(smiles="[CH2]CN")]]}
        self.assertEqual(list(products.keys()), [('Y_rad', 'X_H')])
        self.assertEqual(len(products[('Y_rad', 'X_H')]), 7)
        water = Molecule(smiles='O')
        mol_1 = Molecule(smiles='CC[NH]')
        mol_2 = Molecule(smiles='C[CH]N')
        mol_3 = Molecule(smiles='[CH2]CN')
        isomorphism_count = {1: 0, 2: 0, 3: 0}
        for i, prod_list in enumerate(products[('Y_rad', 'X_H')]):
            self.assertEqual(len(prod_list), 2)
            self.assertEqual(len(prod_list[0]), 2)
            self.assertTrue(any([mol.is_isomorphic(water) for mol in prod_list[0]]))
            if any([mol.is_isomorphic(mol_1) for mol in prod_list[0]]):
                isomorphism_count[1] += 1
            if any([mol.is_isomorphic(mol_2) for mol in prod_list[0]]):
                isomorphism_count[2] += 1
            if any([mol.is_isomorphic(mol_3) for mol in prod_list[0]]):
                isomorphism_count[3] += 1
            self.assertEqual(prod_list[1][5 + i], '*2')
        self.assertEqual(isomorphism_count, {1: 2, 2: 2, 3: 3})

        reactants = [ARCSpecies(label='CCNO2', smiles='CC[N+](=O)[O-]')]
        fam_3 = ReactionFamily('intra_NO2_ONO_conversion')
        products = fam_3.generate_products(reactants=reactants)
        self.assertEqual(list(products.keys()), ['RNO2'])
        self.assertEqual(len(products['RNO2']), 1)

    def test_apply_recipe(self):
        """Test applying a recipe to a reaction"""
        enol_xyz = """N      -1.08230641   -0.01219735   -0.71533019
C      -0.39232442   -0.36252334    0.40095597
C       0.86960167   -0.07311243    0.72761693
O       1.72832531    0.66102764   -0.04056470
H      -0.67544356    0.53998289   -1.45605881
H      -2.04604227   -0.31325832   -0.81723278
H      -0.98464818   -0.95797120    1.09502934
H       1.34031259   -0.39779001    1.64713425
H       1.24252625    0.91583948   -0.84155142"""
        fam_1 = ReactionFamily('Ketoenol')
        reactant = ARCSpecies(label='enol', smiles='NC=CO', xyz=enol_xyz).mol
        isomorphic_subgraph = {2: '*2', 3: '*3', 1: '*1', 8: '*4'}
        updated_structures = fam_1.apply_recipe(mols=[reactant], isomorphic_subgraph=isomorphic_subgraph)
        self.assertEqual(len(updated_structures), 1)
        product = Molecule(smiles='NCC=O')
        self.assertTrue(updated_structures[0][0].is_isomorphic(product))

    def test_get_reactant_num(self):
        """Test getting the number of reactants from a family"""
        fam_1 = ReactionFamily('intra_H_migration')
        self.assertEqual(fam_1.get_reactant_num(), 1)
        fam_2 = ReactionFamily('1,3_Insertion_CO2')
        self.assertEqual(fam_2.get_reactant_num(), 2)
        fam_3 = ReactionFamily('H_Abstraction')
        self.assertEqual(fam_3.get_reactant_num(), 2)

    def test_add_labels_to_molecule(self):
        """Test adding labels to a molecule"""
        mol = Molecule().from_smiles('C')
        labels = {0: '*1', 2: '*2'}
        mol = add_labels_to_molecule(mol, labels)
        self.assertEqual(mol.to_adjacency_list(), """1 *1 C u0 p0 c0 {2,S} {3,S} {4,S} {5,S}
2    H u0 p0 c0 {1,S}
3 *2 H u0 p0 c0 {1,S}
4    H u0 p0 c0 {1,S}
5    H u0 p0 c0 {1,S}
""")

    def test_is_reversible(self):
        """Test checking if a reaction family is reversible"""
        groups_as_lines = ['template(reactants=["Root"], products=["ketone"], ownReverse=False)',
                           'reverse = "Ketone_To_Enol"', 'reversible = True']
        self.assertTrue(is_reversible(groups_as_lines))
        groups_as_lines = ['Template(reactants=["singlet"], products=["triplet"], ownReverse=False)',
                           'reverse = "None"', 'reversible = False']
        self.assertFalse(is_reversible(groups_as_lines))

    def test_is_own_reverse(self):
        """Test checking if a reaction family is its own reverse"""
        groups_as_lines = ['template(reactants=["Root"], products=["ketone"], ownReverse=False)',
                           'reverse = "Ketone_To_Enol"', 'reversible = True']
        self.assertFalse(is_own_reverse(groups_as_lines))
        groups_as_lines = ['template(reactants=["X_H_or_Xrad_H_Xbirad_H_Xtrirad_H", "Y_rad_birad_trirad_quadrad"], ' +
                           'products=["X_H_or_Xrad_H_Xbirad_H_Xtrirad_H", "Y_rad_birad_trirad_quadrad"], ' +
                           'ownReverse=True)', 'reversible = True']
        self.assertTrue(is_own_reverse(groups_as_lines))

    def test_get_labeled_bonds(self):
        """Test parsing the labeled bonds that must not be (non_ring_bonds) or must be (ring_bonds) in a ring."""
        lines = ["productNum = 3\n", "non_ring_bonds = [('*1', '*2')]\n", "ring_bonds = [('*1', '*3')]\n"]
        self.assertEqual(get_labeled_bonds(lines, 'non_ring_bonds', 'test'), [('*1', '*2')])
        self.assertEqual(get_labeled_bonds(lines, 'ring_bonds', 'test'), [('*1', '*3')])
        self.assertEqual(get_labeled_bonds(["productNum = 3\n"], 'non_ring_bonds', 'test'), list())
        self.assertEqual(get_labeled_bonds(["non_ring_bonds = [('*1', '*2')]\n"], 'ring_bonds', 'test'), list())
        multi_line = ["ring_bonds = [\n", "    ('*1', '*2'),\n", "    ('*2', '*3'),\n", "]\n"]
        self.assertEqual(get_labeled_bonds(multi_line, 'ring_bonds', 'test'), [('*1', '*2'), ('*2', '*3')])
        for bad_lines in (["ring_bonds = [('*1', '*2')\n"], ["ring_bonds = [('*1',)]\n"], ["ring_bonds = '*1'\n"]):
            with self.assertRaises(RecipeError):
                get_labeled_bonds(bad_lines, 'ring_bonds', 'test')
        qa_sn2_lines = read_groups_file_lines('qa_sn2')
        mistyped = [line.replace("non_ring_bonds = [('*1', '*2')]", "non_ring_bonds = [('*1', '*9')]")
                    for line in qa_sn2_lines]
        self.assertNotEqual(mistyped, list(qa_sn2_lines))
        with mock.patch('arc.family.family.read_groups_file_lines', return_value=tuple(mistyped)):
            with self.assertRaisesRegex(RecipeError, r"\*9"):
                ReactionFamily('qa_sn2_mistyped_label')
        self.assertEqual(ReactionFamily('H_Abstraction').non_ring_bonds, list())
        self.assertEqual(ReactionFamily('H_Abstraction').ring_bonds, list())

    def test_get_product_num(self):
        """Test getting the number of products from a family"""
        groups_as_lines = ['template(reactants=["Root"], products=["ketone"], ownReverse=False)',
                           'reverse = "Ketone_To_Enol"', 'reversible = True']
        self.assertEqual(get_product_num(groups_as_lines), 1)
        groups_as_lines = ['template(reactants=["X_H_or_Xrad_H_Xbirad_H_Xtrirad_H", "Y_rad_birad_trirad_quadrad"], ' +
                           'products=["X_H_or_Xrad_H_Xbirad_H_Xtrirad_H", "Y_rad_birad_trirad_quadrad"], ' +
                           'ownReverse=True)', 'reversible = True']
        self.assertEqual(get_product_num(groups_as_lines), 2)

    def test_get_reactant_groups_from_template(self):
        """Test getting reactant groups from a template"""
        fam_1 = ReactionFamily('6_membered_central_C-C_shift')
        groups_path = get_rmg_db_subpath('kinetics', 'families', fam_1.label, 'groups.py', must_exist=True)
        with open(groups_path, 'r') as f:
            groups = f.readlines()
        reactants_1 = get_reactant_groups_from_template(groups)
        self.assertEqual(reactants_1, [['1_5_unsaturated_hexane']])

        fam_2 = ReactionFamily('H_Abstraction')
        groups_path = get_rmg_db_subpath('kinetics', 'families', fam_2.label, 'groups.py', must_exist=True)
        with open(groups_path, 'r') as f:
            groups = f.readlines()
        reactants_2 = get_reactant_groups_from_template(groups)
        expected_reactants = [['Xrad_H', 'X_H', 'C_quartet_H', 'C_doublet_H', 'CH2_triplet_H', 'CH2_singlet_H', 'NH_triplet_H', 'NH_singlet_H'],
                              ['Y_rad', 'Y_1centerbirad', 'N_atom_quartet', 'N_atom_doublet', 'CH_quartet', 'CH_doublet', 'C_quintet', 'C_triplet']]
        self.assertEqual(reactants_2, expected_reactants)

        fam_3 = ReactionFamily('1,2-Birad_to_alkene')
        groups_path = get_rmg_db_subpath('kinetics', 'families', fam_3.label, 'groups.py', must_exist=True)
        with open(groups_path, 'r') as f:
            groups = f.readlines()
        reactants_3 = get_reactant_groups_from_template(groups)
        expected_reactants = [['Y_12_13', 'Y_12_31', 'NOS', 'Y_12_00', 'Y_12_10', 'Y_12_20a', 'Y_12_20b', 'Y_12_30',
                               'Y_12_40', 'Y_12_01', 'Y_12_02a', 'Y_12_02b', 'Y_12_03', 'Y_12_04', 'Y_12_11a',
                               'Y_12_11b', 'Y_12_12a', 'Y_12_12b', 'Y_12_21a', 'Y_12_21b', 'Y_12_22a', 'Y_12_22b']]
        self.assertEqual(reactants_3, expected_reactants)

    def test_descent_complex_group(self):
        """Test getting the specific groups of a complex group"""
        self.assertEqual(descent_complex_group('N5c'), ['N5c'])
        self.assertEqual(descent_complex_group("OR{Xtrirad_H, Xbirad_H, Xrad_H, X_H}"),
                         ['Xtrirad_H', 'Xbirad_H', 'Xrad_H', 'X_H'])

    def test_get_initial_reactant_labels_from_template(self):
        """Test getting initial reactant labels from a template"""
        content = ['template(reactants=["RnH"], products=["RnH"], ownReverse=True)']
        reactants = get_initial_reactant_labels_from_template(content)
        self.assertEqual(reactants, ['RnH'])
        products = get_initial_reactant_labels_from_template(content, products=True)
        self.assertEqual(products, ['RnH'])

        content = ['template(reactants=["Root"], products=["RR", "NH3"], ownReverse=False)']
        reactants = get_initial_reactant_labels_from_template(content)
        self.assertEqual(reactants, ['Root'])
        products = get_initial_reactant_labels_from_template(content, products=True)
        self.assertEqual(products, ['RR', 'NH3'])

        content = ['template(reactants=["X_H_or_Xrad_H_Xbirad_H_Xtrirad_H", "Y_rad_birad_trirad_quadrad"], '
                   'products=["X_H_or_Xrad_H_Xbirad_H_Xtrirad_H", "Y_rad_birad_trirad_quadrad"], ownReverse=True)']
        reactants = get_initial_reactant_labels_from_template(content)
        self.assertEqual(reactants, ['X_H_or_Xrad_H_Xbirad_H_Xtrirad_H', 'Y_rad_birad_trirad_quadrad'])
        products = get_initial_reactant_labels_from_template(content, products=True)
        self.assertEqual(products, ['X_H_or_Xrad_H_Xbirad_H_Xtrirad_H', 'Y_rad_birad_trirad_quadrad'])

    def test_get_recipe_actions(self):
        """Test getting recipe actions"""
        recipe_lines = [
            "recipe(actions=[",
            "['BREAK_BOND', '*1', 1, '*2'],",
            "['FORM_BOND', '*2', 1, '*3'],",
            "['GAIN_RADICAL', '*1', '1'],",
            "['LOSE_RADICAL', '*3', '1'],",
            "])"]
        actions = get_recipe_actions(recipe_lines, 'test_family')
        self.assertEqual(actions, [['BREAK_BOND', '*1', 1, '*2'],
                                   ['FORM_BOND', '*2', 1, '*3'],
                                   ['GAIN_RADICAL', '*1', 1],
                                   ['LOSE_RADICAL', '*3', 1]])

        fam_1 = ReactionFamily('6_membered_central_C-C_shift')
        groups_path = get_rmg_db_subpath('kinetics', 'families', fam_1.label, 'groups.py', must_exist=True)
        with open(groups_path, 'r') as f:
            groups = f.readlines()
        actions = get_recipe_actions(groups, fam_1.label)
        self.assertEqual(actions, [['BREAK_BOND', '*3', 1, '*4'],
                                   ['CHANGE_BOND', '*1', -1, '*2'],
                                   ['CHANGE_BOND', '*5', -1, '*6'],
                                   ['CHANGE_BOND', '*2', 1, '*3'],
                                   ['CHANGE_BOND', '*4', 1, '*5'],
                                   ['FORM_BOND', '*1', 1, '*6']])

    def test_get_recipe_actions_comma_less_last_line(self):
        """Test that a last recipe action without a trailing comma is read as a whole action"""
        recipe_lines = ["recipe(actions=[",
                        "    ['LOSE_PAIR', '*1', '1'],",
                        "    ['LOSE_PAIR', '*2', '1'],",
                        "    ['FORM_BOND', '*1', 1, '*2'],",
                        "    ['CHANGE_BOND', '*1', 1, '*2']",
                        "])"]
        self.assertEqual(get_recipe_actions(recipe_lines, 'test_family'),
                         [['LOSE_PAIR', '*1', 1], ['LOSE_PAIR', '*2', 1],
                          ['FORM_BOND', '*1', 1, '*2'], ['CHANGE_BOND', '*1', 1, '*2']])
        self.assertEqual(get_recipe_actions(["recipe(actions=[['BREAK_BOND', '*1', 1, '*2']])"], 'test_family'),
                         [['BREAK_BOND', '*1', 1, '*2']])
        self.assertEqual(get_recipe_actions(["recipe(actions=[", "    ['BREAK_BOND', '*1', 1, '*2'],",
                                             "    ['FORM_BOND',", "     '*1', 1, '*3']])"], 'test_family'),
                         [['BREAK_BOND', '*1', 1, '*2'], ['FORM_BOND', '*1', 1, '*3']])
        actions = get_recipe_actions(read_groups_file_lines('halocarbene_recombination_double'),
                                     'halocarbene_recombination_double')
        self.assertEqual(actions, [['LOSE_PAIR', '*1', 1], ['LOSE_PAIR', '*2', 1],
                                   ['FORM_BOND', '*1', 1, '*2'], ['CHANGE_BOND', '*1', 1, '*2']])

    def test_get_recipe_actions_finds_the_recipe_call(self):
        """Test that only the one top-level recipe() call is read, however it is spelled"""
        lines = ['longDesc = u"""', "recipe(actions=[])", '"""', "recipe (actions=[['BREAK_BOND', '*1', 1, '*2']]); x = 1"]
        self.assertEqual(get_recipe_actions(lines, 'fam'), [['BREAK_BOND', '*1', 1, '*2']])
        self.assertEqual(get_recipe_actions(["recipe([['break_bond', '*1', 1, '*2']])"], 'fam'),
                         [['BREAK_BOND', '*1', 1, '*2']])
        with self.assertRaises(RecipeError) as cm:
            get_recipe_actions(["recipe(actions=[['BREAK_BOND', '*1', 1, '*2']])"] * 2, 'fam')
        self.assertIn('2 recipe() calls', str(cm.exception))
        for bad_call in ["recipe(actions=('BREAK_BOND', '*1', 1, '*2'))",
                         "recipe([], actions=[['LOSE_PAIR', '*1', 1]])",
                         "recipe(actions=[], actions=[['LOSE_PAIR', '*1', 1]])",
                         "recipe(steps=[['LOSE_PAIR', '*1', 1]])"]:
            with self.subTest(bad_call=bad_call):
                with self.assertRaises(RecipeError) as cm:
                    get_recipe_actions([bad_call], 'fam')
                self.assertIn('line 1', str(cm.exception))

    def test_get_recipe_actions_string_bond_order(self):
        """Test that a bond-order change written as a string is read as an int change, not an absolute order"""
        recipe_lines = ["recipe(actions=[", "    ['CHANGE_BOND', '*2', '-1', '*3'],",
                        "    ['CHANGE_BOND', '*1', '+1', '*2'],", "])"]
        self.assertEqual(get_recipe_actions(recipe_lines, 'test_family'),
                         [['CHANGE_BOND', '*2', -1, '*3'], ['CHANGE_BOND', '*1', 1, '*2']])
        family = ReactionFamily('Intra_RH_Add_Endocyclic')
        self.assertIn(['CHANGE_BOND', '*2', -1, '*3'], family.actions)
        products = family.generate_products(reactants=[ARCSpecies(label='butene', smiles='C=CCC')])
        product_mols = [mol for paths in products.values() for mols, _ in paths for mol in mols]
        self.assertTrue(len(product_mols))
        for mol in product_mols:
            self.assertTrue(all(bond.order > 0 for bond in mol.get_all_edges()))
            self.assertTrue(all(atom.charge == 0 for atom in mol.atoms))

    def test_get_recipe_actions_malformed(self):
        """Test that a malformed recipe raises a RecipeError naming the family and the line"""
        self.assertEqual(get_recipe_actions(["recipe(actions=[", "    ['GAIN_RADICAL', '*1', 1],", "])"], 'fam'),
                         [['GAIN_RADICAL', '*1', 1]])
        self.assertFalse(issubclass(RecipeError, (ValueError, KeyError)))
        header = ['name = "fam"', '', 'recipe(actions=[', "    ['BREAK_BOND', '*1', 1, '*2'],"]
        bad_lines = {"    ['CHANGE_BOND', '*1', 'S', '*2'],": 'S',
                     "    ['CHANGE_BOND', '*1', 1.5, '*2'],": '1.5',
                     "    ['CHANGE_BOND', '*1', True, '*2'],": 'True',
                     "    ['CHANGE_BOND', '*1', '-x', '*2'],": '-x',
                     "    ['MOVE_BOND', '*1', 1, '*2'],": 'MOVE_BOND',
                     "    ['CHANGE_BOND', '*1', 1],": 'CHANGE_BOND',
                     "    ['GAIN_RADICAL', '*1', 1, '*2'],": 'GAIN_RADICAL',
                     "    ['BREAK_BOND', 1, 1, '*2'],": 'BREAK_BOND',
                     "    'CHANGE_BOND',": 'CHANGE_BOND',
                     "    [],": '[]',
                     "    some_name,": 'some_name',
                     }
        for bad_line, token in bad_lines.items():
            with self.subTest(bad_line=bad_line):
                with self.assertRaises(RecipeError) as cm:
                    get_recipe_actions(header + [bad_line, '])'], 'fam')
                msg = str(cm.exception)
                self.assertIn('fam', msg)
                self.assertIn('line 5', msg)
                self.assertIn(bad_line.strip(), msg)
                self.assertIn(token, msg)
        trailing_entries = ['', 'entry(', '    index = 1,', '    label = "X",', ')'] * 2000
        for bad_line in ["    ['BREAK_BOND', '*1', 1 '*2'],", "    ['BREAK_BOND', '*1', 1, '*2')],"]:
            with self.subTest(bad_line=bad_line):
                with self.assertRaises(RecipeError) as cm:
                    get_recipe_actions(header + [bad_line, '])'] + trailing_entries, 'fam')
                self.assertIn('fam', str(cm.exception))
                self.assertIn('line 5', str(cm.exception))
                self.assertIn(bad_line.strip(), str(cm.exception))
        with self.assertRaises(RecipeError) as cm:
            get_recipe_actions(header, 'fam')
        self.assertIn('fam', str(cm.exception))
        self.assertIn('line 3', str(cm.exception))
        with self.assertRaises(RecipeError) as cm:
            get_recipe_actions(['name = "fam"', 'entry(label="X")'], 'fam')
        self.assertIn('fam', str(cm.exception))

    def test_all_recipes_parse_completely(self):
        """Test that every RMG and ARC family recipe is parsed into exactly the actions the file declares"""
        family_dir = get_rmg_db_subpath('kinetics', 'families', must_exist=True)
        paths = {label: os.path.join(family_dir, label, 'groups.py') for label in sorted(os.listdir(family_dir))
                 if os.path.isfile(os.path.join(family_dir, label, 'groups.py'))}
        paths.update({os.path.splitext(f)[0]: os.path.join(ARC_FAMILIES_PATH, f)
                      for f in sorted(os.listdir(ARC_FAMILIES_PATH)) if f.endswith('.py') and not f.startswith('_')})
        self.assertGreater(len(paths), 100)
        for label, path in paths.items():
            with self.subTest(family=label):
                with open(path, 'r') as f:
                    lines = f.readlines()
                expected = [[int(x) if i == 2 else x for i, x in enumerate(action)]
                            for action in exec_recipe_actions(''.join(lines))]
                self.assertTrue(len(expected))
                self.assertEqual(get_recipe_actions(lines, label), expected)

    def test_get_entries(self):
        """Test getting entries from a family"""
        fam_1 = ReactionFamily('1,3_Insertion_ROR')
        groups_as_lines = read_groups_file_lines(fam_1.label)
        entries = get_entries(groups_as_lines=groups_as_lines, entry_labels=['doublebond', 'cco_2H'])
        self.assertEqual(entries, {'doublebond': 'OR{Cd_Cdd, Cdd_Cd, Cd_Cd, Sd_Cd, N1dc_N5ddc, N3d_Cd}',
                                   'cco_2H': """1 *1 Cd        u0 {2,D} {3,S} {4,S}
2 *2 Cdd       u0 {1,D} {5,D}
3    H         u0 {1,S}
4    H         u0 {1,S}
5    [O2d,S2d] u0 {2,D}"""})

    def test_get_entries_label_with_parentheses(self):
        """
        Korcek_step1 / Korcek_step2 declare top-level entries whose
        ``label = "..."`` strings contain ``)`` characters (e.g.
        ``"RCH(OOH)CH2C(O)R'"`` and ``"C1(R)(H)(O(OC3(OH)(R'))C2)"``).
        Before the parser was hardened the entry-splitting regex stopped
        at the first ``)`` it saw, which landed inside the label and
        truncated every entry, so the entry could never be looked up by
        name.  This regression-tests both families.
        """
        # Korcek_step1: single entry, label contains '(' and ')' and "'"
        fam_step1 = ReactionFamily('Korcek_step1')
        step1_lines = read_groups_file_lines(fam_step1.label)
        step1_entries = get_entries(groups_as_lines=step1_lines, entry_labels=["RCH(OOH)CH2C(O)R'"])
        self.assertIn("RCH(OOH)CH2C(O)R'", step1_entries)
        adjlist = step1_entries["RCH(OOH)CH2C(O)R'"]
        self.assertIn('*1', adjlist)
        self.assertIn('*2', adjlist)
        self.assertIn('*3', adjlist)
        self.assertIn('*4', adjlist)

        # Korcek_step2: single entry with deeply nested parens
        fam_step2 = ReactionFamily('Korcek_step2')
        step2_lines = read_groups_file_lines(fam_step2.label)
        step2_entries = get_entries(groups_as_lines=step2_lines, entry_labels=["C1(R)(H)(O(OC3(OH)(R'))C2)"])
        self.assertIn("C1(R)(H)(O(OC3(OH)(R'))C2)", step2_entries)
        adjlist2 = step2_entries["C1(R)(H)(O(OC3(OH)(R'))C2)"]
        for label in ('*1', '*2', '*3', '*4', '*5', '*6'):
            self.assertIn(label, adjlist2, f'Korcek_step2 group adjlist is missing {label!r}')

    def test_korcek_step2_recipe_includes_h_migration(self):
        """
        The Korcek_step2 recipe must round-trip through ARC's family
        loader with all six recipe actions, including the C-to-C
        hydrogen migration (``BREAK_BOND *1-*6`` followed by
        ``FORM_BOND *2-*6``).  Without this, ARC can never see the H
        migration that the family explicitly prescribes for trioxolane
        decomposition.
        """
        fam = ReactionFamily('Korcek_step2')
        # The reactant adjlist should be parseable (was previously a
        # KeyError because the entry was truncated by the splitter).
        self.assertEqual(fam.reactants, [["C1(R)(H)(O(OC3(OH)(R'))C2)"]])
        # The recipe must contain all six actions in order.
        expected = [
            ['BREAK_BOND',  '*1', 1, '*6'],
            ['BREAK_BOND',  '*4', 1, '*5'],
            ['BREAK_BOND',  '*2', 1, '*3'],
            ['CHANGE_BOND', '*3', 1, '*4'],
            ['CHANGE_BOND', '*1', 1, '*5'],
            ['FORM_BOND',   '*2', 1, '*6'],
        ]
        self.assertEqual(fam.actions, expected)
        # Sanity: the C-to-C H migration is the BREAK_BOND/FORM_BOND
        # pair sharing the *6 (H) label.
        h_breaks = [a for a in fam.actions if a[0] == 'BREAK_BOND' and '*6' in (a[1], a[3])]
        h_forms  = [a for a in fam.actions if a[0] == 'FORM_BOND'  and '*6' in (a[1], a[3])]
        self.assertEqual(len(h_breaks), 1)
        self.assertEqual(len(h_forms), 1)
        # Donor (the C losing H) is *1; acceptor (the C gaining it) is *2.
        self.assertEqual(h_breaks[0][1], '*1')
        self.assertEqual(h_breaks[0][3], '*6')
        self.assertEqual(h_forms[0][1], '*2')
        self.assertEqual(h_forms[0][3], '*6')

    def test_get_isomorphic_subgraph(self):
        """Test getting the isomorphic subgraph"""
        oh_xyz = {'symbols': ('O', 'H'), 'isotopes': (16, 1), 'coords': ((0.0, 0.0, 0.6131), (0.0, 0.0, -0.6131))}
        ncc_xyz = {'symbols': ('N', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                   'isotopes': (14, 12, 12, 1, 1, 1, 1, 1, 1, 1),
                   'coords': ((1.2562343261659277, 0.055282951474465256, -0.5803566480287667),
                              (0.2433806820538858, -0.2998022593250662, 0.4048026179081362),
                              (-1.1419715208061372, 0.05031794898903049, -0.10936163768735493),
                              (0.30010122891852403, -1.3732777777516794, 0.6116620393221122),
                              (0.4378838143353429, 0.23284176746008836, 1.3415344409291001),
                              (-1.3668225970409684, -0.4847381186432614, -1.0382269930378532),
                              (-1.2346536276957667, 1.1246102699428049, -0.30155738107540364),
                              (-1.899948780117477, -0.22595560919578353, 0.6306294743856438),
                              (1.224390390624704, 1.0579934139157359, -0.7603389078698333),
                              (2.1814060835619262, -0.13727258686634466, -0.1987870048457775))}
        spc_1 = ARCSpecies(label='OH', smiles='[OH]', xyz=oh_xyz)
        spc_2 = ARCSpecies(label='NCC', smiles='NCC', xyz=ncc_xyz)
        groups_as_lines = ReactionFamily('H_Abstraction').groups_as_lines
        group_1 = Group().from_adjacency_list(get_group_adjlist(groups_as_lines=groups_as_lines, entry_label='Y_rad'))
        group_2 = Group().from_adjacency_list(get_group_adjlist(groups_as_lines=groups_as_lines, entry_label='X_H'))
        isomorphic_subgraphs_1 = spc_1.mol.find_subgraph_isomorphisms(other=group_1, save_order=True)
        isomorphic_subgraphs_2 = spc_2.mol.find_subgraph_isomorphisms(other=group_2, save_order=True)
        self.assertEqual(len(isomorphic_subgraphs_1), 1)
        self.assertEqual(len(isomorphic_subgraphs_2), 7)
        for key, val in isomorphic_subgraphs_1[0].items():  # [{<Atom 'O.'>: <GroupAtom [*3 'R']>}]
            self.assertEqual(key.atomtype.label, 'O2s')
            self.assertEqual(val.label, '*3')
        for isomorphic_subgraph in isomorphic_subgraphs_2:
            # [{<Atom 'C'>: <GroupAtom [*1 'R']>, <Atom 'H'>: <GroupAtom [*2 'H']>}, {<Atom 'C'>: <GroupAtom [*1 'R']>,
            # <Atom 'H'>: <GroupAtom [*2 'H']>}, {<Atom 'C'>: <GroupAtom [*1 'R']>, <Atom 'H'>: <GroupAtom [*2 'H']>},
            # {<Atom 'C'>: <GroupAtom [*1 'R']>, <Atom 'H'>: <GroupAtom [*2 'H']>}, {<Atom 'C'>: <GroupAtom [*1 'R']>,
            # <Atom 'H'>: <GroupAtom [*2 'H']>}, {<Atom 'N'>: <GroupAtom [*1 'R']>, <Atom 'H'>: <GroupAtom [*2 'H']>},
            # {<Atom 'N'>: <GroupAtom [*1 'R']>, <Atom 'H'>: <GroupAtom [*2 'H']>}]
            for key, val in isomorphic_subgraph.items():
                if key.is_hydrogen():
                    self.assertEqual(val.label, '*2')
                else:
                    self.assertEqual(val.label, '*1')
        isomorphic_subgraph = get_isomorphic_subgraph(isomorphic_subgraph_1=isomorphic_subgraphs_1[0],
                                                      isomorphic_subgraph_2=isomorphic_subgraphs_2[0],
                                                      mol_1=spc_1.mol,
                                                      mol_2=spc_2.mol,
                                                      )
        self.assertEqual(isomorphic_subgraph, {0: '*3', 3: '*1', 5: '*2'})
        isomorphic_subgraph = get_isomorphic_subgraph(isomorphic_subgraph_1=isomorphic_subgraphs_1[0],
                                                      isomorphic_subgraph_2=isomorphic_subgraphs_2[2],
                                                      mol_1=spc_1.mol,
                                                      mol_2=spc_2.mol,
                                                      )
        self.assertEqual(isomorphic_subgraph, {0: '*3', 4: '*1', 7: '*2'})

    def test_get_reaction_family_products_h_abstraction_nitrogen(self):
        """Test determining the H_Abstraction family for nitrogen-containing reactions.
        These reactions are marked forbidden in the RMG-database but should still be identifiable."""
        reactions = [
            ('[NH][NH]', 'N', '[NH2]', '[NH]N', 'H2N2_116 + ammonia_5 <=> NH2_3 + H3N2_4'),
            ('[NH][NH]', 'NN', '[NH]N', '[NH]N', 'H2N2_116 + H4N2_1 <=> H3N2_4 + H3N2_4'),
            ('N=N', '[NH][NH]', '[N]=N', '[NH]N', 'N2H2_19 + H2N2_116 <=> HN2_6 + H3N2_4'),
            ('[H]', '[NH]N', '[H][H]', '[NH][NH]', 'H_8 + H3N2_4 <=> H2_2 + H2N2_116'),
        ]
        for r1_smi, r2_smi, p1_smi, p2_smi, label in reactions:
            rxn = ARCReaction(r_species=[ARCSpecies(label='R1', smiles=r1_smi),
                                         ARCSpecies(label='R2', smiles=r2_smi)],
                              p_species=[ARCSpecies(label='P1', smiles=p1_smi),
                                         ARCSpecies(label='P2', smiles=p2_smi)])
            products = get_reaction_family_products(rxn, rmg_family_set=['H_Abstraction'])
            self.assertGreater(len(products), 0, f'No H_Abstraction match for {label}')
            self.assertTrue(all(p['family'] == 'H_Abstraction' for p in products))

    def test_get_reaction_family_products_1_2_cycloaddition(self):
        """Test determining the 1+2_Cycloaddition family for singlet CH2 + C=C => cyclopropane"""
        carbene = ARCSpecies(label='CH2', adjlist="""multiplicity 1
1 C u0 p1 c0 {2,S} {3,S}
2 H u0 p0 c0 {1,S}
3 H u0 p0 c0 {1,S}
""")
        rxn = ARCReaction(r_species=[carbene, ARCSpecies(label='C2H4', smiles='C=C')],
                          p_species=[ARCSpecies(label='cC3H6', smiles='C1CC1')])
        products = get_reaction_family_products(rxn, rmg_family_set=['1+2_Cycloaddition'])
        self.assertGreater(len(products), 0)
        self.assertTrue(all(p['family'] == '1+2_Cycloaddition' for p in products))
        self.assertFalse(products[0]['own_reverse'])

    def test_get_reaction_family_products_1_2_cycloaddition_o_atom(self):
        """Test determining the 1+2_Cycloaddition family for O atom + alkene => epoxide"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='C3H6', smiles='CC=C'),
                                     ARCSpecies(label='O', smiles='[O]', multiplicity=1)],
                          p_species=[ARCSpecies(label='C3H6O', smiles='CC1OC1')])
        products = get_reaction_family_products(rxn, rmg_family_set=['1+2_Cycloaddition'])
        self.assertGreater(len(products), 0)
        self.assertTrue(all(p['family'] == '1+2_Cycloaddition' for p in products))
        # Also verify with the default family set (was crashing before due to unsupported atom types)
        products_default = get_reaction_family_products(rxn)
        self.assertTrue(any(p['family'] == '1+2_Cycloaddition' for p in products_default))

        for r_smi, p_smi in [('C=C(C)C', 'CC1(C)CO1'), ('CC=CC', 'CC1OC1C'), ('CC(C)=C(C)C', 'CC1(C)OC1(C)C')]:
            rxn_i = ARCReaction(r_species=[ARCSpecies(label='R', smiles=r_smi),
                                           ARCSpecies(label='O', smiles='[O]', multiplicity=1)],
                                p_species=[ARCSpecies(label='P', smiles=p_smi)])
            products_i = get_reaction_family_products(rxn_i, rmg_family_set=['1+2_Cycloaddition'])
            self.assertGreater(len(products_i), 0, f'No 1+2_Cycloaddition match for {r_smi} + O => {p_smi}')
            self.assertTrue(all(p['family'] == '1+2_Cycloaddition' for p in products_i))

    def test_get_reaction_family_products_no_crash_on_unsupported_groups(self):
        """Test that scanning all families doesn't crash on families with unsupported atom types (e.g., Na)"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='r1', smiles='[CH2]'),
                                     ARCSpecies(label='r2', smiles='C=C')],
                          p_species=[ARCSpecies(label='p1', smiles='C1CC1')])
        # This should not raise an exception even though some families have unsupported atom types
        products = get_reaction_family_products(rxn)
        self.assertIsInstance(products, list)

    def test_get_reaction_family_products_h_abstraction_2(self):
        """Test determining the H_Abstraction family for [O]C(=C=O)C=O + C1CO1 <=> O=C=C(O)C=O + [CH]1CO1"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R1', smiles='[O]C(=C=O)C=O'),
                                     ARCSpecies(label='R2', smiles='C1CO1')],
                          p_species=[ARCSpecies(label='P1', smiles='O=C=C(O)C=O'),
                                     ARCSpecies(label='P2', smiles='[CH]1CO1')])
        products = get_reaction_family_products(rxn, rmg_family_set=['H_Abstraction'])
        self.assertGreater(len(products), 0)
        self.assertTrue(all(p['family'] == 'H_Abstraction' for p in products))
        self.assertTrue(products[0]['own_reverse'])

    def test_get_reaction_family_products_h_abstraction_from_xyz(self):
        """Test determining H_Abstraction when species are defined with XYZ only (no SMILES).
        Regression test: XYZ perception of O=C=C(O)C=O gives O=C[C-](O)C#[O+] which has
        different Lewis structure but same InChI. Family recognition must still work."""
        r1 = ARCSpecies(label='R1', multiplicity=2, charge=0,
                        xyz={'symbols': ('O', 'C', 'C', 'O', 'C', 'O', 'H'),
                             'isotopes': (16, 12, 12, 16, 12, 16, 1),
                             'coords': ((0.2957, 1.7744, -0.2652),
                                        (0.1775, 0.5509, -0.0655),
                                        (1.3133, -0.2016, 0.2938),
                                        (2.2819, -0.7248, 0.5787),
                                        (-1.0599, -0.2683, -0.1587),
                                        (-1.0578, -1.4528, 0.0574),
                                        (-1.9632, 0.3007, -0.4391))})
        r2 = ARCSpecies(label='R2', multiplicity=1, charge=0,
                        xyz={'symbols': ('C', 'C', 'O', 'H', 'H', 'H', 'H'),
                             'isotopes': (12, 12, 16, 1, 1, 1, 1),
                             'coords': ((0.0962, -0.6686, 0.4416),
                                        (0.0324, -0.0447, -0.8663),
                                        (-0.1504, 0.6716, 0.3839),
                                        (1.1107, -0.8545, 0.788),
                                        (-0.6217, -1.3284, 0.9242),
                                        (0.9608, 0.1789, -1.378),
                                        (-0.87, -0.1102, -1.4639))})
        p1 = ARCSpecies(label='P1', multiplicity=1, charge=0,
                        xyz={'symbols': ('O', 'C', 'C', 'O', 'C', 'O', 'H', 'H'),
                             'isotopes': (16, 12, 12, 16, 12, 16, 1, 1),
                             'coords': ((-0.435, -1.5213, -0.12),
                                        (-0.0438, -0.2523, 0.0186),
                                        (-0.0254, 0.2851, 1.2551),
                                        (0.0263, 0.7305, 2.3095),
                                        (0.3338, 0.6205, -1.0876),
                                        (0.2619, 0.2956, -2.2471),
                                        (0.6902, 1.6267, -0.7884),
                                        (-1.3368, -1.5428, -0.4486))})
        p2 = ARCSpecies(label='P2', multiplicity=2, charge=0,
                        xyz={'symbols': ('C', 'C', 'O', 'H', 'H', 'H'),
                             'isotopes': (12, 12, 16, 1, 1, 1),
                             'coords': ((0.8244, -0.2363, -0.2765),
                                        (-0.5734, 0.0492, -0.0604),
                                        (0.2695, -0.6651, 0.8832),
                                        (1.7087, 0.3935, -0.2928),
                                        (-0.9043, 1.0205, 0.2951),
                                        (-1.3249, -0.5618, -0.5486))})
        rxn = ARCReaction(r_species=[r1, r2], p_species=[p1, p2])
        products = get_reaction_family_products(rxn, rmg_family_set=['H_Abstraction'])
        self.assertGreater(len(products), 0)
        self.assertTrue(all(p['family'] == 'H_Abstraction' for p in products))
        self.assertTrue(products[0]['own_reverse'])

    def test_get_reaction_family_products_intra_disproportionation(self):
        """Test determining the Intra_Disproportionation family for a singlet biradical reaction"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C=C1[CH]C[C]2C=CC=CC21', multiplicity=1)],
                          p_species=[ARCSpecies(label='P', smiles='C=C1CCC2=C1C=CC=C2')])
        products = get_reaction_family_products(rxn, rmg_family_set=['Intra_Disproportionation'])
        self.assertGreater(len(products), 0)
        self.assertTrue(all(p['family'] == 'Intra_Disproportionation' for p in products))
        self.assertTrue(all(not p['own_reverse'] for p in products))
        self.assertTrue(all(not p['discovered_in_reverse'] for p in products))
        # Check that at least one product matches the expected product
        self.assertTrue(any(any(mol.is_isomorphic(Molecule(smiles='C=C1CCC2=C1C=CC=C2'))
                                for mol in p['products']) for p in products))
        self.assertFalse(products[0]['own_reverse'])

    def test_get_reaction_family_products_bimolec_hydroperoxide_decomposition(self):
        """Test determining the Bimolec_Hydroperoxide_Decomposition family for HOOH + HOOH => HOO. + HO. + H2O"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='HOOH_1', smiles='OO'), ARCSpecies(label='HOOH_2', smiles='OO')],
                          p_species=[ARCSpecies(label='HOOrad', smiles='O[O]'),
                                     ARCSpecies(label='HOrad', smiles='[OH]'),
                                     ARCSpecies(label='H2O', smiles='O')])
        products = get_reaction_family_products(rxn, rmg_family_set=['Bimolec_Hydroperoxide_Decomposition'])
        self.assertGreater(len(products), 0)
        self.assertTrue(all(p['family'] == 'Bimolec_Hydroperoxide_Decomposition' for p in products))
        self.assertFalse(products[0]['own_reverse'])
        # Me3COOH + Me3COOH => Me3COO. + Me3CO. + H2O
        rxn_2 = ARCReaction(r_species=[ARCSpecies(label='R1', smiles='CC(C)(C)OO'),
                                       ARCSpecies(label='R2', smiles='CC(C)(C)OO')],
                            p_species=[ARCSpecies(label='P1', smiles='CC(C)(C)O[O]'),
                                       ARCSpecies(label='P2', smiles='CC(C)(C)[O]'),
                                       ARCSpecies(label='P3', smiles='O')])
        products_2 = get_reaction_family_products(rxn_2, rmg_family_set=['Bimolec_Hydroperoxide_Decomposition'])
        self.assertGreater(len(products_2), 0)
        self.assertTrue(all(p['family'] == 'Bimolec_Hydroperoxide_Decomposition' for p in products_2))

    def test_get_reaction_family_products_birad_r_recombination(self):
        """Test determining the Birad_R_Recombination family for H + O(triplet) => OH"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='H', smiles='[H]'),
                                     ARCSpecies(label='O', smiles='[O]', multiplicity=3)],
                          p_species=[ARCSpecies(label='OH', smiles='[OH]')])
        products = get_reaction_family_products(rxn, rmg_family_set=['Birad_R_Recombination'])
        self.assertGreater(len(products), 0)
        self.assertTrue(all(p['family'] == 'Birad_R_Recombination' for p in products))
        self.assertFalse(products[0]['own_reverse'])
        # S(triplet) + NO => SNO
        rxn_2 = ARCReaction(r_species=[ARCSpecies(label='S', smiles='[S]', multiplicity=3),
                                       ARCSpecies(label='NO', smiles='[N]=O')],
                            p_species=[ARCSpecies(label='SNO', smiles='S=N[O]')])
        products_2 = get_reaction_family_products(rxn_2, rmg_family_set=['Birad_R_Recombination'])
        self.assertGreater(len(products_2), 0)
        self.assertTrue(all(p['family'] == 'Birad_R_Recombination' for p in products_2))

    def test_get_reaction_family_products_birad_recombination(self):
        """Test determining the Birad_recombination family for [CH2]CC[CH2] => cyclobutane"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='C4H8', smiles='[CH2]CC[CH2]')],
                          p_species=[ARCSpecies(label='cC4H8', smiles='C1CCC1')])
        products = get_reaction_family_products(rxn, rmg_family_set=['Birad_recombination'])
        self.assertGreater(len(products), 0)
        self.assertTrue(all(p['family'] == 'Birad_recombination' for p in products))
        self.assertFalse(products[0]['own_reverse'])
        # [CH2]CCC[CH2] => cyclopentane
        rxn_2 = ARCReaction(r_species=[ARCSpecies(label='C5H10', smiles='[CH2]CCC[CH2]')],
                            p_species=[ARCSpecies(label='cC5H10', smiles='C1CCCC1')])
        products_2 = get_reaction_family_products(rxn_2, rmg_family_set=['Birad_recombination'])
        self.assertGreater(len(products_2), 0)
        self.assertTrue(all(p['family'] == 'Birad_recombination' for p in products_2))

    def test_get_reaction_family_products_br_abstraction(self):
        """Test determining the Br_Abstraction family for H + CH3Br => HBr + CH3"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='H', smiles='[H]'),
                                     ARCSpecies(label='CH3Br', smiles='CBr')],
                          p_species=[ARCSpecies(label='HBr', smiles='Br'),
                                     ARCSpecies(label='CH3', smiles='[CH3]')])
        products = get_reaction_family_products(rxn, rmg_family_set=['Br_Abstraction'])
        self.assertGreater(len(products), 0)
        self.assertTrue(all(p['family'] == 'Br_Abstraction' for p in products))
        self.assertTrue(products[0]['own_reverse'])
        # CH3 + C=C(C)Br => C=[C]C + CH3Br
        rxn_2 = ARCReaction(r_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                       ARCSpecies(label='C3H5Br', smiles='C=C(C)Br')],
                            p_species=[ARCSpecies(label='C3H5', smiles='C=[C]C'),
                                       ARCSpecies(label='CH3Br', smiles='CBr')])
        products_2 = get_reaction_family_products(rxn_2, rmg_family_set=['Br_Abstraction'])
        self.assertGreater(len(products_2), 0)
        self.assertTrue(all(p['family'] == 'Br_Abstraction' for p in products_2))

    def test_get_reaction_family_products_r_recombination(self):
        """Test determining the R_Recombination family for CH3 + CH3 => C2H6.
        Only one r_species is provided since both reactants are identical;
        ARC should duplicate it based on the reaction label.

        R_Recombination uses the same label '*' for both radical atoms in its
        template group. This tests that:
        1. apply_recipe correctly handles FORM_BOND with duplicate labels
        2. apply_recipe applies LOSE_RADICAL to all atoms with the same label
        3. r_label_map and p_label_map disambiguate duplicates with suffixed keys
        """
        rxn = ARCReaction(label='CH3 + CH3 <=> C2H6',
                          r_species=[ARCSpecies(label='CH3', smiles='[CH3]')],
                          p_species=[ARCSpecies(label='C2H6', smiles='CC')])
        products = get_reaction_family_products(rxn, rmg_family_set=['R_Recombination'])
        self.assertGreater(len(products), 0)
        self.assertTrue(all(p['family'] == 'R_Recombination' for p in products))
        self.assertEqual(rxn.family, 'R_Recombination')
        # Verify that label maps preserve both atoms with the same label.
        # The raw template uses '*' for both; the maps should have '*' and '*_2'.
        pd = products[0]
        r_labels = set(pd['r_label_map'].keys())
        self.assertIn('*', r_labels)
        self.assertIn('*_2', r_labels)
        self.assertNotEqual(pd['r_label_map']['*'], pd['r_label_map']['*_2'])
        p_labels = set(pd['p_label_map'].keys())
        self.assertIn('*', p_labels)
        self.assertIn('*_2', p_labels)
        self.assertNotEqual(pd['p_label_map']['*'], pd['p_label_map']['*_2'])

    def test_r_recombination_other_radicals(self):
        """Test R_Recombination for H + OH => H2O and H + H => H2."""
        # H + OH => H2O
        rxn1 = ARCReaction(r_species=[ARCSpecies(label='H', smiles='[H]'),
                                      ARCSpecies(label='OH', smiles='[OH]')],
                           p_species=[ARCSpecies(label='H2O', smiles='O')])
        products1 = get_reaction_family_products(rxn1, rmg_family_set=['R_Recombination'])
        self.assertGreater(len(products1), 0)
        self.assertTrue(all(p['family'] == 'R_Recombination' for p in products1))
        # H + H => H2 (identical reactants)
        rxn2 = ARCReaction(label='H + H <=> H2',
                           r_species=[ARCSpecies(label='H', smiles='[H]')],
                           p_species=[ARCSpecies(label='H2', smiles='[H][H]')])
        products2 = get_reaction_family_products(rxn2, rmg_family_set=['R_Recombination'])
        self.assertGreater(len(products2), 0)
        self.assertTrue(all(p['family'] == 'R_Recombination' for p in products2))

    def test_label_map_no_duplicate_for_normal_families(self):
        """Verify that normal families (unique labels like *1, *2, *3) are unaffected
        by the duplicate-label handling."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                     ARCSpecies(label='H2O', smiles='O')])
        products = get_reaction_family_products(rxn, rmg_family_set=['H_Abstraction'])
        self.assertGreater(len(products), 0)
        pd = products[0]
        # H_Abstraction uses unique labels *1, *2, *3 — no suffixing should occur
        for label in pd['r_label_map']:
            self.assertNotIn('_2', label, f'Unexpected suffix in r_label_map key: {label}')
        for label in pd['p_label_map']:
            self.assertNotIn('_2', label, f'Unexpected suffix in p_label_map key: {label}')

    def test_check_product_isomorphism_inchi_fallback_rejects_different_multiplicity(self):
        """Test that the InChI fallback in check_product_isomorphism rejects
        molecules with same InChI but different multiplicity.
        [CH2][CH2] (triplet biradical) vs C=C (singlet ethylene) have
        identical InChIs but are structurally different species."""
        biradical = Molecule(smiles='[CH2][CH2]')
        ethylene = Molecule(smiles='C=C')
        ethylene_species = ARCSpecies(label='C2H4', smiles='C=C')
        # Biradical should NOT match ethylene
        self.assertFalse(check_product_isomorphism([biradical], [ethylene_species]))
        # Ethylene should match itself
        self.assertTrue(check_product_isomorphism([ethylene], [ethylene_species]))

    def test_check_product_isomorphism_inchi_fallback_accepts_same_multiplicity(self):
        """Test that the InChI fallback correctly matches molecules with
        same InChI AND same multiplicity but different Lewis structures.
        O=C=C(O)C=O and O=C[C-](O)C#[O+] are different Lewis structures
        of the same molecule."""
        mol_a = Molecule(smiles='O=C=C(O)C=O')
        spc_b = ARCSpecies(label='test', smiles='O=C=C(O)C=O')
        self.assertTrue(check_product_isomorphism([mol_a], [spc_b]))

    def test_check_product_isomorphism_inchi_fallback_accepts_different_lewis_structures(self):
        """Test that the InChI fallback still matches two Lewis structures of the same molecule.
        O=C[C-](O)C#[O+] and O=C=C(O)C=O share a standard InChI and place every hydrogen on the
        same heavy atom. No resonance structure of either is graph-isomorphic to the other, so
        the fallback is the only path that admits this pair."""
        mol_a = Molecule(smiles='O=C[C-](O)C#[O+]')
        spc_b = ARCSpecies(label='test', smiles='O=C=C(O)C=O')
        self.assertEqual(mol_a.to_inchi(), spc_b.mol.to_inchi())
        res_a = generate_resonance_structures_safely(mol_a) or [mol_a]
        res_b = spc_b.mol_list or [spc_b.mol]
        self.assertFalse(any(mol_b.is_isomorphic(res) for res in res_a for mol_b in res_b))
        self.assertTrue(check_product_isomorphism([mol_a], [spc_b]))

    def test_check_product_isomorphism_inchi_fallback_rejects_tautomers(self):
        """Test that the InChI fallback rejects N-H and O-H tautomers.
        The mobile-H layer of the standard InChI collapses tautomers onto a single string,
        while they are distinct molecules that place their hydrogens on different heavy atoms."""
        for smiles_a, smiles_b in [('NNNN=NN', 'NNNNN=N'),
                                   ('NN=NN', 'NNN=N'),
                                   ('NC=O', 'N=CO')]:
            mol_a = Molecule(smiles=smiles_a)
            spc_b = ARCSpecies(label='test', smiles=smiles_b)
            self.assertEqual(mol_a.to_inchi(), spc_b.mol.to_inchi())
            self.assertEqual(mol_a.multiplicity, spc_b.mol.multiplicity)
            self.assertFalse(check_product_isomorphism([mol_a], [spc_b]),
                             f'{smiles_a} must not match the tautomer {smiles_b}')

    def test_check_product_isomorphism_inchi_fallback_rejects_tautomers_with_equal_h_counts(self):
        """Test that the InChI fallback rejects tautomers that carry the same number of hydrogens
        on every heavy atom.
        H2N-NH-N=N-NH-NH2 and H2N-NH-NH-N=N-NH2 share a standard InChI and both place two
        hydrogens on each terminal nitrogen, one on two of the internal nitrogens and none on the
        remaining two, yet they are different molecules."""
        mol_a = Molecule(smiles='NNN=NNN')
        spc_b = ARCSpecies(label='test', smiles='NNNN=NN')
        self.assertEqual(mol_a.to_inchi(), spc_b.mol.to_inchi())
        h_counts_a = sorted(sum(1 for nb in atom.edges if nb.is_hydrogen())
                            for atom in mol_a.atoms if not atom.is_hydrogen())
        h_counts_b = sorted(sum(1 for nb in atom.edges if nb.is_hydrogen())
                            for atom in spc_b.mol.atoms if not atom.is_hydrogen())
        self.assertEqual(h_counts_a, h_counts_b)
        self.assertFalse(check_product_isomorphism([mol_a], [spc_b]))

    def test_check_product_isomorphism_does_not_generate_inchi_for_rejected_candidates(self):
        """Test that a candidate the connectivity comparison rejects never reaches InChI generation.
        [N-]1O[NH+]=C=C1 is a template-generated tautomer of the oxadiazole c1cnon1: the two share a
        molecular formula and a multiplicity, but one places a hydrogen on a nitrogen where the other
        places it on a carbon, so the connectivity comparison rejects the pair on its own. The
        cumulated C=C=N in a five-membered ring is valence-legal yet geometrically impossible, and
        neither RDKit nor OpenBabel can convert it, so generating its InChI only logs an error and a
        traceback for a candidate that is rejected either way."""
        mol_a = Molecule(smiles='[N-]1O[NH+]=C=C1')
        spc_b = ARCSpecies(label='test', smiles='c1cnon1')
        self.assertEqual(mol_a.fingerprint, spc_b.mol.fingerprint)
        self.assertEqual(mol_a.multiplicity, spc_b.mol.multiplicity)
        with mock.patch('arc.molecule.translator.to_inchi') as mock_to_inchi:
            self.assertFalse(check_product_isomorphism([mol_a], [spc_b]))
            self.assertEqual(mock_to_inchi.call_count, 0)

    def test_check_product_isomorphism_inchi_fallback_rejects_charge_isomers(self):
        """Test that the InChI fallback rejects a cation matched against the corresponding anion.
        The connectivity comparison ignores Atom.charge and the fingerprint counts elements only, so
        the two carry the same connectivity and the same multiplicity and differ only in the /q layer
        of the standard InChI, which the fallback must therefore keep comparing."""
        for smiles_a, smiles_b in [('[CH3+]', '[CH3-]'),
                                   ('C=[CH+]', 'C=[CH-]')]:
            mol_a = Molecule(smiles=smiles_a)
            spc_b = ARCSpecies(label='test', smiles=smiles_b)
            self.assertTrue(mol_a.is_isomorphic(spc_b.mol, save_order=True, strict=False))
            self.assertEqual(mol_a.multiplicity, spc_b.mol.multiplicity)
            self.assertNotEqual(mol_a.copy(deep=True).to_inchi(), spc_b.mol.copy(deep=True).to_inchi())
            self.assertFalse(check_product_isomorphism([mol_a], [spc_b]),
                             f'{smiles_a} must not match {smiles_b}')

    def test_get_inchi_caches_per_molecule(self):
        """Test that _get_inchi gives each molecule its own cache entry.
        Two molecules that share a cache entry would be reported as having the same InChI, so a
        cached InChI must belong to the molecule it was generated from and to no other."""
        cache = dict()
        mol_a, mol_b = Molecule(smiles='C'), Molecule(smiles='CC')
        inchi_a, inchi_b = _get_inchi(mol_a, cache), _get_inchi(mol_b, cache)
        self.assertEqual(len(cache), 2)
        self.assertEqual(inchi_a, Molecule(smiles='C').copy(deep=True).to_inchi())
        self.assertEqual(inchi_b, Molecule(smiles='CC').copy(deep=True).to_inchi())
        self.assertNotEqual(inchi_a, inchi_b)
        self.assertEqual(_get_inchi(mol_a, cache), inchi_a)
        self.assertEqual(_get_inchi(mol_b, cache), inchi_b)

    def test_check_product_isomorphism_does_not_reorder_the_given_molecules(self):
        """Test that check_product_isomorphism leaves the atom order of both the given products and
        the molecules of the given species untouched, including on a pair the InChI fallback admits.
        Molecule.to_inchi reorders the molecule it is given, and the caller of this function goes on
        to use these molecules to build an atom map and a TS guess."""
        products = [Molecule(smiles='O=C[C-](O)C#[O+]')]
        p_species = [ARCSpecies(label='test', smiles='O=C=C(O)C=O')]
        order_before = ([[atom.element.symbol for atom in mol.atoms] for mol in products],
                        [[atom.element.symbol for atom in spc.mol.atoms] for spc in p_species])
        self.assertTrue(check_product_isomorphism(products, p_species))
        order_after = ([[atom.element.symbol for atom in mol.atoms] for mol in products],
                       [[atom.element.symbol for atom in spc.mol.atoms] for spc in p_species])
        self.assertEqual(order_before, order_after)

    def test_check_product_isomorphism_length_mismatch(self):
        """Test that check_product_isomorphism returns False for length mismatch."""
        mol = Molecule(smiles='C')
        spc = ARCSpecies(label='CH4', smiles='C')
        self.assertFalse(check_product_isomorphism([mol, mol], [spc]))
        self.assertFalse(check_product_isomorphism([], [spc]))

    def test_check_product_isomorphism_singlet_biradical_augmentation_negative(self):
        """The singlet-biradical augmentation in check_product_isomorphism adds a
        high-spin copy of each singlet biradical species so RMG's high-spin
        template products can match.  Verify the augmentation does NOT cause a
        spurious match when the candidate product is a different biradical.
        """
        singlet_birad = ARCSpecies(label='1CH2CH2', smiles='[CH2][CH2]', multiplicity=1)
        self.assertEqual(singlet_birad.multiplicity, 1)
        self.assertEqual(singlet_birad.mol.get_radical_count(), 2)
        wrong_birad = Molecule(smiles='[CH][CH3]')
        self.assertFalse(check_product_isomorphism([wrong_birad], [singlet_birad]))
        correct_birad = Molecule(smiles='[CH2][CH2]')
        self.assertTrue(check_product_isomorphism([correct_birad], [singlet_birad]))

    def test_disproportionation_not_matched_for_triplet_products(self):
        """Test that Disproportionation is NOT matched when the template generates
        a singlet product but the actual species is triplet.
        C2H5 + OH → C2H4 + H2O: Disproportionation template generates O=O (singlet)
        but actual O2 is [O][O] (triplet). Only H_Abstraction should NOT match either
        since [CH2][CH2] (biradical) != C=C (ethylene)."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='C2H5', smiles='C[CH2]'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='C2H4', smiles='C=C'),
                                     ARCSpecies(label='H2O', smiles='O')])
        self.assertEqual(rxn.family, 'Disproportionation')
        self.assertFalse(rxn.family_own_reverse)

    def test_h_abstraction_not_confused_with_disproportionation(self):
        """Test that a true H_Abstraction (CH4 + OH → CH3 + H2O) is correctly
        identified and NOT classified as Disproportionation."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                     ARCSpecies(label='H2O', smiles='O')])
        self.assertEqual(rxn.family, 'H_Abstraction')
        self.assertTrue(rxn.family_own_reverse)

    def test_apply_recipe_rejects_extra_fragments(self):
        """
        Test that a recipe leaving more fragments than the family's product number gives no product set,
        unless a reactant of the family is a disconnected species.
        """
        family = ReactionFamily('H_Abstraction')
        self.assertFalse(family.has_a_disconnected_reactant)
        self.assertFalse(ReactionFamily('R_Recombination').has_a_disconnected_reactant)
        self.assertFalse(ReactionFamily('Surface_Proton_Electron_Reduction_Beta_vdW').has_a_disconnected_reactant)
        methane_water, hydroxyl = Molecule(smiles='C.O'), Molecule(smiles='[OH]')
        h_index = next(i for i, atom in enumerate(methane_water.atoms)
                       if atom.is_hydrogen() and methane_water.atoms[0] in atom.edges)
        product_sets = family.apply_recipe(mols=[methane_water, hydroxyl],
                                           isomorphic_subgraph={0: '*1', h_index: '*2', len(methane_water.atoms): '*3'})
        self.assertIsNone(product_sets)

    def test_apply_recipe_form_bond_duplicate_labels(self):
        """Test that apply_recipe handles FORM_BOND with duplicate labels (*,*).
        R_Recombination uses ['FORM_BOND', '*', 1, '*'] where both atoms
        share the same label."""
        fam = ReactionFamily(label='R_Recombination')
        ch3 = ARCSpecies(label='CH3', smiles='[CH3]')
        r_species = [ch3, ARCSpecies(label='CH3_2', smiles='[CH3]')]
        products = fam.generate_products(reactants=r_species)
        self.assertGreater(len(products), 0)
        for group_labels, product_lists in products.items():
            for product_list in product_lists:
                template_mols = product_list[0]
                # Should produce ethane (CC), not crash
                self.assertEqual(len(template_mols), 1)
                self.assertTrue(template_mols[0].is_isomorphic(Molecule(smiles='CC')))

    def test_apply_recipe_lose_radical_all_labeled_atoms(self):
        """Test that LOSE_RADICAL is applied to ALL atoms with the same label,
        not just the first one. R_Recombination's recipe ['LOSE_RADICAL', '*', '1']
        should remove radicals from both * atoms."""
        fam = ReactionFamily(label='R_Recombination')
        h1 = ARCSpecies(label='H1', smiles='[H]')
        h2 = ARCSpecies(label='H2', smiles='[H]')
        products = fam.generate_products(reactants=[h1, h2])
        self.assertGreater(len(products), 0)
        for group_labels, product_lists in products.items():
            for product_list in product_lists:
                template_mols = product_list[0]
                # H + H → H2, no radicals remaining
                self.assertEqual(template_mols[0].get_radical_count(), 0)

    def test_filter_products_by_reaction(self):
        """Test filter_products_by_reaction with matching and non-matching products."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                     ARCSpecies(label='H2O', smiles='O')])
        # Get unfiltered products
        all_prods = determine_possible_reaction_products_from_family(rxn, 'H_Abstraction')
        self.assertGreater(len(all_prods), 0)
        # Filter should keep only those matching rxn products
        filtered = filter_products_by_reaction(rxn=rxn, product_dicts=all_prods)
        self.assertGreater(len(filtered), 0)
        for pd in filtered:
            self.assertEqual(pd['family'], 'H_Abstraction')

    def test_filter_products_rejects_wrong_product_count(self):
        """Test that filter_products_by_reaction rejects templates with wrong product count."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                     ARCSpecies(label='H2O', smiles='O')])
        # Fabricate a product_dict with 1 product (should need 2)
        fake = [{'family': 'H_Abstraction', 'group_labels': ('X_H', 'Y_rad'),
                 'products': [Molecule(smiles='C')],
                 'r_label_map': {'*1': 0}, 'p_label_map': {'*1': 0},
                 'own_reverse': True, 'discovered_in_reverse': False}]
        filtered = filter_products_by_reaction(rxn=rxn, product_dicts=fake)
        self.assertEqual(len(filtered), 0)

    def test_get_reaction_family_products_skips_unsupported_groups(self):
        """Test that get_reaction_family_products gracefully skips families
        with unsupported atom types rather than crashing."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                     ARCSpecies(label='H2O', smiles='O')])
        # Using 'all' families includes some with unsupported atom types (e.g., Na)
        products = get_reaction_family_products(rxn, rmg_family_set='all')
        self.assertIsInstance(products, list)
        # Should still find H_Abstraction despite some families failing
        families = set(p['family'] for p in products)
        self.assertIn('H_Abstraction', families)

    def test_determine_family_for_various_reactions(self):
        """Test family identification for a range of reaction types."""
        test_cases = [
            # (r_smiles_list, p_smiles_list, expected_family)
            (['C', '[OH]'], ['[CH3]', 'O'], 'H_Abstraction'),
            (['C[CH2]', '[OH]'], ['C=C', 'O'], 'Disproportionation'),
            (['[CH2]CC[CH2]'], ['C1CCC1'], 'Birad_recombination'),
        ]
        for r_smiles, p_smiles, expected in test_cases:
            r_species = [ARCSpecies(label=f'R{i}', smiles=s) for i, s in enumerate(r_smiles)]
            p_species = [ARCSpecies(label=f'P{i}', smiles=s) for i, s in enumerate(p_smiles)]
            rxn = ARCReaction(r_species=r_species, p_species=p_species)
            self.assertEqual(rxn.family, expected,
                             f'Expected {expected} for {" + ".join(r_smiles)} => {" + ".join(p_smiles)}, '
                             f'got {rxn.family}')

    def test_check_family_name(self):
        """Test check family name function"""
        self.assertTrue(check_family_name('H_Abstraction'))
        self.assertTrue(check_family_name('ether_hydrolysis'))
        self.assertFalse(check_family_name('etherhydrolysis'))
        self.assertFalse(check_family_name('amine_hydrolysis'))
        self.assertTrue(check_family_name(None))
        with self.assertRaises(TypeError):
            check_family_name(123)


class TestFamilyChoiceGates(unittest.TestCase):
    """Unit tests for the non-lexical gates that choose between co-matching families"""

    @classmethod
    def setUpClass(cls):
        cls.maxDiff = None
        cls.radical_rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]C=CC=C')],
                                      p_species=[ARCSpecies(label='P', smiles='[CH2]C1C=CC1')])
        cls.closed_shell_rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C=CC(=C)N')],
                                           p_species=[ARCSpecies(label='P', smiles='NC1=CCC1')])
        cls.abstraction_rxn = ARCReaction(r_species=[ARCSpecies(label='C2H5', smiles='C[CH2]'),
                                                     ARCSpecies(label='C2H3', smiles='[CH]=C')],
                                          p_species=[ARCSpecies(label='C2H4', smiles='C=C'),
                                                     ARCSpecies(label='C2H4b', smiles='[CH]C')])

    @staticmethod
    def make_product_dicts(*entries) -> list[dict]:
        """Build minimal product dicts, each entry being a (family, discovered_in_reverse) tuple
        or a (family, discovered_in_reverse, group_labels) tuple."""
        product_dicts = list()
        for entry in entries:
            family, reverse = entry[0], entry[1]
            product_dicts.append({'family': family,
                                  'group_labels': entry[2] if len(entry) > 2 else ('a', 'b'),
                                  'products': list(),
                                  'r_label_map': dict(),
                                  'p_label_map': dict(),
                                  'own_reverse': False,
                                  'discovered_in_reverse': reverse,
                                  })
        return product_dicts

    def test_has_radical_recipe_action(self):
        """Test identifying the recipes that change an unpaired electron count"""
        self.assertTrue(has_radical_recipe_action(get_reaction_family(label='Intra_R_Add_Exocyclic').actions))
        self.assertTrue(has_radical_recipe_action(get_reaction_family(label='H_Abstraction').actions))
        self.assertFalse(has_radical_recipe_action(get_reaction_family(label='Intra_RH_Add_Endocyclic').actions))
        self.assertFalse(has_radical_recipe_action(get_reaction_family(label='Intra_2+2_cycloaddition_Cd').actions))
        self.assertFalse(has_radical_recipe_action(list()))

    def test_count_recipe_bond_changes(self):
        """Test counting the bond changes a recipe prescribes"""
        self.assertEqual(count_recipe_bond_changes(get_reaction_family(label='H_Abstraction').actions), (2, 0))
        self.assertEqual(count_recipe_bond_changes(get_reaction_family(label='Disproportionation').actions), (2, 1))
        self.assertEqual(count_recipe_bond_changes(get_reaction_family(label='Intra_R_Add_Exocyclic').actions), (1, 1))
        self.assertEqual(count_recipe_bond_changes(get_reaction_family(label='Intra_RH_Add_Endocyclic').actions), (3, 1))
        self.assertEqual(count_recipe_bond_changes(list()), (0, 0))

    def test_forward_matches_are_preferred_over_reverse_discovered_matches(self):
        """A match discovered in reverse carries a label map of the flipped reaction,
        so it is dropped whenever a forward match exists"""
        product_dicts = self.make_product_dicts(('R_Addition_MultipleBond', True), ('Retroene', False))
        prioritized = prioritize_family_product_dicts(rxn=self.radical_rxn, product_dicts=product_dicts)
        self.assertEqual([product_dict['family'] for product_dict in prioritized], ['Retroene'])

    def test_reverse_discovered_matches_are_kept_when_no_forward_match_exists(self):
        """Nothing is dropped when every match was discovered in reverse"""
        product_dicts = self.make_product_dicts(('Intra_2+2_cycloaddition_Cd', True), ('Intra_R_Add_Exocyclic', True))
        prioritized = prioritize_family_product_dicts(rxn=self.closed_shell_rxn, product_dicts=product_dicts)
        self.assertEqual([product_dict['family'] for product_dict in prioritized],
                         ['Intra_R_Add_Exocyclic', 'Intra_2+2_cycloaddition_Cd'])

    def test_a_radical_reactant_requires_a_recipe_that_accounts_for_the_radical(self):
        """A family whose recipe leaves the unpaired electron untouched is dropped
        when the reactants carry one and a family that accounts for it also matches"""
        product_dicts = self.make_product_dicts(('Intra_2+2_cycloaddition_Cd', False), ('Intra_R_Add_Exocyclic', False))
        prioritized = prioritize_family_product_dicts(rxn=self.radical_rxn, product_dicts=product_dicts)
        self.assertEqual([product_dict['family'] for product_dict in prioritized], ['Intra_R_Add_Exocyclic'])

    def test_the_radical_gate_keeps_all_matches_when_no_recipe_accounts_for_the_radical(self):
        """The radical gate does not empty the candidates when no recipe changes a radical count"""
        product_dicts = self.make_product_dicts(('Intra_2+2_cycloaddition_Cd', False),
                                                ('Intra_RH_Add_Endocyclic', False))
        prioritized = prioritize_family_product_dicts(rxn=self.radical_rxn, product_dicts=product_dicts)
        self.assertEqual({product_dict['family'] for product_dict in prioritized},
                         {'Intra_2+2_cycloaddition_Cd', 'Intra_RH_Add_Endocyclic'})

    def test_the_radical_gate_is_silent_for_closed_shell_reactants(self):
        """Closed-shell reactants keep every family match, whatever its recipe does to radicals"""
        product_dicts = self.make_product_dicts(('Intra_2+2_cycloaddition_Cd', False), ('Intra_R_Add_Exocyclic', False))
        prioritized = prioritize_family_product_dicts(rxn=self.closed_shell_rxn, product_dicts=product_dicts)
        self.assertEqual({product_dict['family'] for product_dict in prioritized},
                         {'Intra_2+2_cycloaddition_Cd', 'Intra_R_Add_Exocyclic'})

    def test_the_fewest_bond_changes_win_the_tie_break(self):
        """Two families that both account for the radical are ordered by the bond changes
        their recipes prescribe, before any lexical consideration"""
        product_dicts = self.make_product_dicts(('Disproportionation', False), ('H_Abstraction', False))
        prioritized = prioritize_family_product_dicts(rxn=self.abstraction_rxn, product_dicts=product_dicts)
        self.assertEqual([product_dict['family'] for product_dict in prioritized],
                         ['H_Abstraction', 'Disproportionation'])

    def test_matches_of_the_same_family_keep_their_relative_order(self):
        """Ordering the families does not reorder the label maps within a family"""
        product_dicts = self.make_product_dicts(('Intra_2+2_cycloaddition_Cd', False, ('c1', 'c2')),
                                                ('Intra_R_Add_Exocyclic', False, ('r1', 'r2')),
                                                ('Intra_2+2_cycloaddition_Cd', False, ('c3', 'c4')),
                                                ('Intra_R_Add_Exocyclic', False, ('r3', 'r4')))
        prioritized = prioritize_family_product_dicts(rxn=self.closed_shell_rxn, product_dicts=product_dicts)
        self.assertEqual([product_dict['group_labels'] for product_dict in prioritized],
                         [('r1', 'r2'), ('r3', 'r4'), ('c1', 'c2'), ('c3', 'c4')])

    def test_a_single_match_is_returned_as_is(self):
        """A single match is returned unchanged, radical reactants notwithstanding"""
        product_dicts = self.make_product_dicts(('Intra_2+2_cycloaddition_Cd', True))
        self.assertEqual(prioritize_family_product_dicts(rxn=self.radical_rxn, product_dicts=product_dicts),
                         product_dicts)
        self.assertEqual(prioritize_family_product_dicts(rxn=self.radical_rxn, product_dicts=list()), list())

    def test_a_radical_cyclization_is_not_labeled_as_a_cycloaddition(self):
        """The pentadienyl radical cyclization matches both a concerted cycloaddition and a radical
        addition, and resolves to the radical addition although the cycloaddition sorts first"""
        with mock.patch.dict(settings, {'rmg_family_set': 'all'}):
            concerted = determine_possible_reaction_products_from_family(
                rxn=self.radical_rxn, family_label='Intra_2+2_cycloaddition_Cd')
            self.assertTrue(len(concerted))
            all_families = get_all_families(rmg_family_set='all')
            self.assertLess(all_families.index('Intra_2+2_cycloaddition_Cd'),
                            all_families.index('Intra_R_Add_Exocyclic'))
            product_dicts = get_reaction_family_products(rxn=self.radical_rxn, rmg_family_set='all')
            self.assertEqual({product_dict['family'] for product_dict in product_dicts}, {'Intra_R_Add_Exocyclic'})

    def test_the_direction_gate_holds_when_a_recipe_cannot_be_read(self):
        """The direction gate reads only 'discovered_in_reverse', so an unreadable recipe must not
        resurrect a reverse-discovered match, and only the recipe-based gates degrade"""
        product_dicts = self.make_product_dicts(('Intra_R_Add_Exocyclic', True),
                                                ('Intra_2+2_cycloaddition_Cd', False),
                                                ('Intra_RH_Add_Endocyclic', False))
        with mock.patch('arc.family.family.get_reaction_family',
                        side_effect=FileNotFoundError('groups.py')):
            prioritized = prioritize_family_product_dicts(rxn=self.radical_rxn, product_dicts=product_dicts)
        self.assertEqual([product_dict['family'] for product_dict in prioritized],
                         ['Intra_2+2_cycloaddition_Cd', 'Intra_RH_Add_Endocyclic'])

    def test_an_unreadable_recipe_is_reported_as_a_warning(self):
        """Losing the radical gate and the bond-change ordering degrades the family choice,
        so it is reported above the debug level"""
        product_dicts = self.make_product_dicts(('Intra_2+2_cycloaddition_Cd', False),
                                                ('Intra_R_Add_Exocyclic', False))
        with mock.patch('arc.family.family.get_reaction_family',
                        side_effect=FileNotFoundError('groups.py')):
            with self.assertLogs('arc', level='WARNING') as captured:
                prioritize_family_product_dicts(rxn=self.radical_rxn, product_dicts=product_dicts)
        self.assertIn('Could not read the recipe', '\n'.join(captured.output))

    def test_a_recipe_is_not_read_for_a_reverse_discovered_match(self):
        """The direction gate runs first, so a match it drops cannot disable the remaining gates"""
        product_dicts = self.make_product_dicts(('Intra_R_Add_Exocyclic', True),
                                                ('Intra_2+2_cycloaddition_Cd', False),
                                                ('Intra_RH_Add_Endocyclic', False))
        with mock.patch('arc.family.family.get_reaction_family',
                        wraps=get_reaction_family) as mocked_get_reaction_family:
            prioritize_family_product_dicts(rxn=self.radical_rxn, product_dicts=product_dicts)
        self.assertEqual({call.kwargs['label'] for call in mocked_get_reaction_family.call_args_list},
                         {'Intra_2+2_cycloaddition_Cd', 'Intra_RH_Add_Endocyclic'})

    def test_the_direction_gate_holds_for_a_caller_that_did_not_ask_for_reverse_discovery(self):
        """The allyl + propene addition matches R_Addition_MultipleBond in the forward direction and
        Retroene in the reverse one. Retroene's label map indexes the product, so it is dropped even
        though 'discover_own_reverse_rxns_in_reverse' never admitted it in the first place"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='allyl', smiles='C=C[CH2]'),
                                     ARCSpecies(label='propene', smiles='CC=C')],
                          p_species=[ARCSpecies(label='P', smiles='C=CCC(C)[CH2]')])
        product_dicts = get_reaction_family_products(rxn=rxn, rmg_family_set='all',
                                                     discover_own_reverse_rxns_in_reverse=False)
        self.assertEqual({product_dict['family'] for product_dict in product_dicts},
                         {'R_Addition_MultipleBond'})
        self.assertFalse(any(product_dict['discovered_in_reverse'] for product_dict in product_dicts))

    def test_asking_for_reverse_discovery_does_not_defeat_the_direction_gate(self):
        """'discover_own_reverse_rxns_in_reverse' widens the search, it does not license a label map of
        the flipped reaction, so a forward match still wins. H_Abstraction is its own reverse, so the
        flag admits two reverse-discovered matches that the gate then drops"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                     ARCSpecies(label='H2O', smiles='O')])
        product_dicts = get_reaction_family_products(rxn=rxn, rmg_family_set='all',
                                                     discover_own_reverse_rxns_in_reverse=True)
        self.assertTrue(len(product_dicts))
        self.assertEqual({product_dict['family'] for product_dict in product_dicts}, {'H_Abstraction'})
        self.assertFalse(any(product_dict['discovered_in_reverse'] for product_dict in product_dicts))


class TestMostSpecificFamily(unittest.TestCase):
    """Unit tests for preferring the family whose reaction center contains another matched family's"""

    @classmethod
    def setUpClass(cls):
        cls.maxDiff = None
        cls.cope_rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C=CCC(C)C=C')],
                                   p_species=[ARCSpecies(label='P', smiles='CC=CCCC=C')])
        cls.radical_rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]C=CC=C')],
                                      p_species=[ARCSpecies(label='P', smiles='[CH2]C1C=CC1')])

    @staticmethod
    def make_product_dicts(*entries) -> list[dict]:
        """Build minimal product dicts, each entry being a (family, reaction center indices) tuple."""
        return [{'family': family,
                 'group_labels': ('a', 'b'),
                 'products': list(),
                 'r_label_map': {f'*{i + 1}': index for i, index in enumerate(center)},
                 'p_label_map': dict(),
                 'own_reverse': True,
                 'discovered_in_reverse': False,
                 } for family, center in entries]

    @staticmethod
    def every_label_acts(product_dicts: list[dict]) -> dict[str, list[list]]:
        """A recipe for every family in product_dicts that acts on all of the labels *1 to *8."""
        recipe = [['CHANGE_BOND', f'*{i}', 1, f'*{i + 1}'] for i in range(1, 8)]
        return {product_dict['family']: recipe for product_dict in product_dicts}

    def test_get_subsumed_families_of_no_matches(self):
        """No matches subsume nothing"""
        self.assertEqual(get_subsumed_families(list(), dict()), set())

    def test_the_reaction_center_holds_only_the_atoms_the_recipe_acts_on(self):
        """Template labels that no recipe action names, like a ring path, are not part of the center"""
        actions = get_reaction_family(label='Intra_RH_Add_Exocyclic').actions
        product_dict = self.make_product_dicts(('Intra_RH_Add_Exocyclic', (3, 5, 7, 12, 2, 1, 4)))[0]
        self.assertEqual(get_recipe_center(product_dict, actions), frozenset({3, 5, 7, 12}))
        self.assertEqual(get_recipe_center(self.make_product_dicts(('Intra_RH_Add_Exocyclic', ()))[0], actions), frozenset())

    def test_get_recipe_bond_changes(self):
        """The bond changes of a match are its recipe actions in reactant atom indices"""
        actions = get_reaction_family(label='1,2_shiftC').actions
        product_dict = self.make_product_dicts(('1,2_shiftC', (0, 1, 2)))[0]
        self.assertEqual(get_recipe_bond_changes(product_dict, actions),
                         frozenset({('BREAK_BOND', frozenset({0, 1}), None), ('FORM_BOND', frozenset({0, 2}), None)}))
        self.assertEqual(get_recipe_bond_changes(self.make_product_dicts(('1,2_shiftC', (0,)))[0], actions), frozenset())

    def test_a_contained_reaction_center_is_subsumed(self):
        """The [1,3] shift's center is a strict subset of the Cope center"""
        product_dicts = self.make_product_dicts(('1,3_sigmatropic_rearrangement', (2, 3, 5, 6)),
                                                ('6_membered_central_C-C_shift', (0, 1, 2, 3, 5, 6)),
                                                ('6_membered_central_C-C_shift', (6, 5, 3, 2, 1, 0)))
        self.assertEqual(get_subsumed_families(product_dicts, self.every_label_acts(product_dicts)),
                         {'1,3_sigmatropic_rearrangement'})

    def test_overlapping_or_equal_reaction_centers_are_not_subsumed(self):
        """Centers that overlap without nesting, or that are equal, leave the ranking to the other keys"""
        overlapping = self.make_product_dicts(('H_Abstraction', (1, 5, 7)), ('Disproportionation', (0, 1, 2, 7)))
        self.assertEqual(get_subsumed_families(overlapping, self.every_label_acts(overlapping)), set())
        equal = self.make_product_dicts(('R_Addition_COm', (4, 0, 5)), ('R_Addition_MultipleBond', (4, 5, 0)))
        self.assertEqual(get_subsumed_families(equal, self.every_label_acts(equal)), set())

    def test_mutual_subsumption_and_empty_centers(self):
        """Two families that each contain the other through different matches are tied, so neither is
        subsumed, and an empty label map is never compared"""
        mutual = self.make_product_dicts(('A', (0, 1)), ('B', (0, 1, 2)), ('B', (3, 4)), ('A', (3, 4, 5)))
        self.assertEqual(get_subsumed_families(mutual, self.every_label_acts(mutual)), set())
        empty = self.make_product_dicts(('A', ()), ('B', (0, 1, 2)))
        self.assertEqual(get_subsumed_families(empty, self.every_label_acts(empty)), set())

    def test_a_containment_cycle_of_three_families_subsumes_none_of_them(self):
        """B contains A, C contains B, and A contains C, each through a different match, so the three are tied"""
        cycle = self.make_product_dicts(('A', (0, 1)), ('A', (6, 7, 8)), ('B', (0, 1, 2)), ('B', (3, 4)),
                                        ('C', (3, 4, 5)), ('C', (6, 7)))
        self.assertEqual(get_subsumed_families(cycle, self.every_label_acts(cycle)), set())
        chain = self.make_product_dicts(('A', (0, 1)), ('B', (0, 1, 2)), ('C', (0, 1, 2, 3)))
        self.assertEqual(get_subsumed_families(chain, self.every_label_acts(chain)), {'A', 'B'})

    def test_a_mutually_subsuming_pair_does_not_promote_an_unrelated_family(self):
        """A family that nests with nothing does not jump ahead of two families that merely contain each other,
        so the bond-change ordering still decides: H_Abstraction (2, 0) ranks before Disproportionation (2, 1)
        and before 1,3_sigmatropic_rearrangement (2, 2)"""
        product_dicts = self.make_product_dicts(('1,3_sigmatropic_rearrangement', (9, 10, 11, 12)),
                                                ('H_Abstraction', (0, 1)), ('Disproportionation', (0, 1, 2)),
                                                ('Disproportionation', (3, 4)), ('H_Abstraction', (3, 4, 5)))
        prioritized = prioritize_family_product_dicts(rxn=self.cope_rxn, product_dicts=product_dicts)
        self.assertEqual(list(dict.fromkeys(product_dict['family'] for product_dict in prioritized)),
                         ['H_Abstraction', 'Disproportionation', '1,3_sigmatropic_rearrangement'])

    def test_the_most_specific_family_ranks_first(self):
        """A subsumed family ranks below the family that contains it, even with fewer bond-order changes,
        and matches of one family keep their relative order"""
        product_dicts = self.make_product_dicts(('1,3_sigmatropic_rearrangement', (2, 3, 5, 6)),
                                                ('6_membered_central_C-C_shift', (0, 1, 2, 3, 5, 6)),
                                                ('6_membered_central_C-C_shift', (6, 5, 3, 2, 1, 0)))
        prioritized = prioritize_family_product_dicts(rxn=self.cope_rxn, product_dicts=product_dicts)
        self.assertEqual([product_dict['family'] for product_dict in prioritized],
                         ['6_membered_central_C-C_shift', '6_membered_central_C-C_shift',
                          '1,3_sigmatropic_rearrangement'])
        self.assertEqual(prioritized[0]['r_label_map']['*1'], 0)

    def test_the_cope_rearrangement_is_assigned_the_cope_family(self):
        """3-methyl-1,5-hexadiene <=> 1,5-heptadiene matches both families, and the [3,3] family heads the list"""
        product_dicts = get_reaction_family_products(rxn=self.cope_rxn)
        self.assertEqual(product_dicts[0]['family'], '6_membered_central_C-C_shift')
        self.assertEqual({product_dict['family'] for product_dict in product_dicts},
                         {'6_membered_central_C-C_shift', '1,3_sigmatropic_rearrangement'})

    def test_a_degenerate_hydrogen_shift_is_an_undecided_overlap_tie(self):
        """The 1,4-H shift of n-butyl gives n-butyl again, and so does a 1,2 carbon shift. The atoms the two
        recipes act on overlap without nesting, so the most specific family rule does not decide, and the
        two families are reported as tied"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')])
        product_dicts = get_reaction_family_products(rxn=rxn)
        families = list(dict.fromkeys(product_dict['family'] for product_dict in product_dicts))
        self.assertEqual(set(families), {'intra_H_migration', '1,2_shiftC'})
        self.assertEqual(get_undecided_family_ties(product_dicts), [families[1]])

    def test_a_ring_path_does_not_make_a_family_more_specific(self):
        """Under the 'all' set, Korcek_step1 and Intra_RH_Add_Exocyclic act on the same four atoms and make the
        same bond changes; the latter's extra ring-path labels neither subsume Korcek_step1 nor make a tie"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='CC(OO)CC(C)=O')],
                          p_species=[ARCSpecies(label='P', smiles='CC1CC(C)(O)OO1')])
        product_dicts = get_reaction_family_products(rxn=rxn, rmg_family_set='all')
        self.assertEqual(list(dict.fromkeys(product_dict['family'] for product_dict in product_dicts)),
                         ['Korcek_step1', 'Intra_RH_Add_Exocyclic'])
        self.assertEqual(get_undecided_family_ties(product_dicts), list())

    def test_a_label_the_recipe_names_twice_counts_both_atoms(self):
        """R_Recombination labels both radical sites '*', which ARC stores as '*' and '*_2'; its center has both
        atoms, so the biradical recombination of CN with NCN, which acts on the same two atoms, does not subsume it"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CN', smiles='[C]#N'), ARCSpecies(label='NCN', smiles='[N]=C=[N]')],
                          p_species=[ARCSpecies(label='NCNCN', smiles='[N]=C=NC#N')])
        product_dicts = get_reaction_family_products(rxn=rxn, rmg_family_set=['Birad_R_Recombination', 'R_Recombination'])
        recombination = [product_dict for product_dict in product_dicts if product_dict['family'] == 'R_Recombination']
        actions = get_reaction_family(label='R_Recombination').actions
        self.assertTrue(recombination)
        for product_dict in recombination:
            atoms = frozenset(product_dict['r_label_map'].values())
            self.assertEqual(len(atoms), 2)
            self.assertEqual(get_recipe_center(product_dict, actions), atoms)
            self.assertEqual(get_recipe_bond_changes(product_dict, actions), frozenset({('FORM_BOND', atoms, None)}))
        actions_by_family = {family: get_reaction_family(label=family).actions
                             for family in ('R_Recombination', 'Birad_R_Recombination')}
        self.assertEqual(get_subsumed_families(product_dicts, actions_by_family), set())
        self.assertEqual(list(dict.fromkeys(product_dict['family'] for product_dict in product_dicts)),
                         ['Birad_R_Recombination', 'R_Recombination'])
        self.assertEqual(get_undecided_family_ties(product_dicts), list())

    def test_the_cope_rearrangement_is_not_a_tie(self):
        """The rule decides the Cope rearrangement, so nothing is reported as tied"""
        self.assertEqual(get_undecided_family_ties(get_reaction_family_products(rxn=self.cope_rxn)), list())
        self.assertEqual(get_undecided_family_ties(list()), list())

    def test_the_families_dropped_by_the_radical_gate_are_reported(self):
        """A caller-supplied dict collects the families the radical gate dropped, and nothing else"""
        dropped = dict()
        product_dicts = get_reaction_family_products(rxn=self.radical_rxn, rmg_family_set='all',
                                                     dropped_families=dropped)
        self.assertEqual({product_dict['family'] for product_dict in product_dicts}, {'Intra_R_Add_Exocyclic'})
        self.assertEqual(dropped, {'Intra_2+2_cycloaddition_Cd': 'radical gate',
                                   'Intra_RH_Add_Endocyclic': 'radical gate'})
        dropped = dict()
        get_reaction_family_products(rxn=self.cope_rxn, dropped_families=dropped)
        self.assertEqual(dropped, dict())


class TestSplitEntries(unittest.TestCase):
    """Unit tests for :func:`arc.family.family.split_entries` parser."""

    def test_empty_input(self):
        """Empty string yields no entries."""
        self.assertEqual(split_entries(''), [])

    def test_no_entry_markers(self):
        """Input without any ``entry(`` marker yields no entries."""
        self.assertEqual(split_entries('some text\nwithout markers\n'), [])

    def test_empty_body(self):
        """An ``entry()`` with no content yields one empty body."""
        self.assertEqual(split_entries('entry()'), [''])

    def test_multiple_sequential_entries(self):
        """Two entries in sequence are both returned."""
        text = 'entry(label="a") entry(label="b")'
        self.assertEqual(split_entries(text), ['label="a"', 'label="b"'])

    def test_paren_in_single_quoted_string(self):
        """A ``)`` inside a single-quoted literal does not terminate the entry."""
        text = "entry(label='foo)bar', group='adj')"
        self.assertEqual(split_entries(text), ["label='foo)bar', group='adj'"])

    def test_paren_in_triple_quoted_string(self):
        """A ``)`` inside a triple-quoted string does not terminate the entry."""
        text = 'entry(label="a", group="""1 C u0 {2,S})not-end""")'
        self.assertEqual(split_entries(text),
                         ['label="a", group="""1 C u0 {2,S})not-end"""'])

    def test_backslash_escaped_quote_in_string(self):
        """A backslash-escaped closing quote does not prematurely end the string,
        so a ``)`` following the escaped quote stays inside the literal."""
        text = r'entry(label="a\")b", group="x")'
        self.assertEqual(split_entries(text),
                         [r'label="a\")b", group="x"'])

    def test_unmatched_entry_open(self):
        """``entry(`` with no closing ``)`` is dropped rather than mis-parsed."""
        text = 'entry(label="a", group="x"'
        self.assertEqual(split_entries(text), [])

    def test_mixed_quote_types(self):
        """A single-quoted literal inside a double-quoted string is not
        tracked as its own string, and vice versa."""
        text = """entry(label="he said 'hi)' today")"""
        self.assertEqual(split_entries(text),
                         ["""label="he said 'hi)' today\""""])


# (cause, a fragment of the outcome every training reaction of the family must show for that cause)
TERMOLECULAR_CAUSE = ('termolecular training reactions; family matching supports 1 or 2 reactants', 'no match')
CATION_CAUSE = ('ARCReaction rejects the training reactions as not charge balanced; apply_recipe lacks LOSE_CHARGE',
                'not charge balanced')
PROTON_ELECTRON_CAUSE = ('ARCSpecies rejects the electron/surface species multiplicity; apply_recipe lacks LOSE_CHARGE',
                         'Impossible multiplicity')


class TestRecipeErrorIsolation(unittest.TestCase):
    """
    Contains unit tests for isolating a family whose groups file has a malformed recipe.
    """

    broken_label = 'H_Abstraction'

    def setUp(self):
        """Corrupt one recipe action of the broken family"""
        self.corrupted: dict[str, tuple[str, ...]] = dict()

        def fake_read(label, consider_arc_families=True):
            return self.corrupted.get(label) or read_groups_file_lines(label, consider_arc_families)

        patcher = mock.patch('arc.family.family.read_groups_file_lines', side_effect=fake_read)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.evict)
        self.break_family(self.broken_label)

    def break_family(self, label: str):
        """
        Make the line-17 GAIN_RADICAL action of a family's recipe malformed, and evict the family from both caches.

        Args:
            label (str): The family label.
        """
        real_lines = read_groups_file_lines(label)
        corrupted = tuple(line.replace("'1'],", "'x'],") if line.lstrip().startswith("['GAIN_RADICAL'") else line
                          for line in real_lines)
        self.assertNotEqual(corrupted, real_lines)
        self.corrupted[label] = corrupted
        self.evict()

    def evict(self):
        """Drop every cached object of the broken families"""
        for cache in (REACTION_FAMILY_CACHE, ReactionFamily._cache):
            for key in [key for key in cache if key[0] in self.corrupted]:
                del cache[key]

    @staticmethod
    def errors(cm) -> list[str]:
        """Return the ERROR messages captured by assertLogs"""
        return [record.getMessage() for record in cm.records if record.levelno == logging.ERROR]

    def test_broken_family_isolated_over_two_reactions(self):
        """Test that a broken family is reported once and other reactions still get their family"""
        family_set = [self.broken_label, 'intra_H_migration']
        rxn_a = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                            p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
        rxn_b = ARCReaction(r_species=[ARCSpecies(label='CCC[O]', smiles='CCC[O]')],
                            p_species=[ARCSpecies(label='C[CH]CO', smiles='C[CH]CO')])
        with self.assertLogs('arc', level='DEBUG') as cm:
            family_a = rxn_a.determine_family(rmg_family_set=family_set)[0]
            family_b = rxn_b.determine_family(rmg_family_set=family_set)[0]
        self.assertIsNone(family_a)
        self.assertEqual(family_b, 'intra_H_migration')
        self.assertIn(self.broken_label, rxn_a.unavailable_families)
        self.assertIn('line 17', rxn_a.unavailable_families[self.broken_label])
        errors = self.errors(cm)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn(self.broken_label, errors[0])
        self.assertIn('line 17', errors[0])

    def test_cached_failure_not_relogged(self):
        """Test that every lookup of a broken family raises, and that it is logged once"""
        with self.assertLogs('arc', level='DEBUG') as cm:
            for _ in range(2):
                with self.assertRaises(RecipeError):
                    get_reaction_family(label=self.broken_label)
            with self.assertRaises(RecipeError):
                ReactionFamily(label=self.broken_label)
        self.assertEqual(len(self.errors(cm)), 1)
        self.assertNotIn((self.broken_label, True), ReactionFamily._cache)

    def test_preset_broken_family_fails_alone(self):
        """Test that a reaction preset to a broken family fails alone, naming the cause"""
        rxn_c = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                            p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')],
                            family=self.broken_label)
        rxn_d = ARCReaction(r_species=[ARCSpecies(label='CCC[O]', smiles='CCC[O]')],
                            p_species=[ARCSpecies(label='C[CH]CO', smiles='C[CH]CO')])
        with self.assertLogs('arc', level='DEBUG') as cm:
            self.assertFalse(rxn_c.family_own_reverse)
            self.assertIsNone(rxn_c.get_number_of_atoms_in_reaction_zone())
            self.assertEqual(rxn_c.get_expected_changing_bonds(r_label_dict={}), (None, None))
            rxn_c.product_dicts = [{'family': self.broken_label, 'r_label_map': {'*1': 0}}]
            self.assertIsNone(find_all_breaking_bonds(rxn_c, r_direction=True))
            self.assertEqual(rxn_c.as_dict()['family'], self.broken_label)
            family_d = rxn_d.determine_family(rmg_family_set=[self.broken_label, 'intra_H_migration'])[0]
        self.assertEqual(family_d, 'intra_H_migration')
        self.assertIn(self.broken_label, rxn_c.unavailable_families)
        self.assertIn('line 17', rxn_c.unavailable_families[self.broken_label])
        self.assertEqual(len(self.errors(cm)), 1, self.errors(cm))

    def test_preset_broken_family_with_other_matches(self):
        """Test that a reaction preset to a broken family keeps no product dicts when another family matches"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CCC[O]', smiles='CCC[O]')],
                          p_species=[ARCSpecies(label='C[CH]CO', smiles='C[CH]CO')],
                          family=self.broken_label)
        other_match = [{'family': 'intra_H_migration', 'discovered_in_reverse': False}]
        with self.assertLogs('arc', level='DEBUG'):
            self.assertEqual(rxn.restrict_product_dicts_to_family(other_match), [])
        self.assertIn(self.broken_label, rxn.unavailable_families)

    def test_preset_broken_family_with_no_match_leaves_record_unknown(self):
        """Test that a reaction preset to a broken family that no other family matches leaves its record unknown"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')],
                          family=self.broken_label)
        self.assertEqual(rxn.restrict_product_dicts_to_family(list()), list())
        self.assertIsNone(rxn.family_candidates)
        self.assertIsNone(rxn.n_family_candidates)
        self.assertIsNone(rxn.family_tie)
        self.assertIn('line 17', rxn.unavailable_families[self.broken_label])

    def test_wider_retry_warns_once_per_lost_family(self):
        """Test that a default-set search followed by the wider-set retry warns once about a lost family"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
        with self.assertLogs('arc', level='DEBUG') as cm:
            rxn.get_product_dicts()
            rxn.get_product_dicts(rmg_family_set='all')
        warnings_ = [record.getMessage() for record in cm.records
                     if record.levelno == logging.WARNING and self.broken_label in record.getMessage()]
        self.assertEqual(len(warnings_), 1, warnings_)
        self.assertEqual(list(rxn.unavailable_families), [self.broken_label])

    def test_lost_family_warned_when_another_matches(self):
        """Test that a reaction whose candidate set lost a family is warned about even when another family matches"""
        self.break_family('intra_H_migration')
        rxn = ARCReaction(r_species=[ARCSpecies(label='iC4H9', smiles='[CH2]C(C)C')],
                          p_species=[ARCSpecies(label='sC4H9', smiles='C[CH]CC')])
        with self.assertLogs('arc', level='DEBUG') as cm:
            family = rxn.determine_family(rmg_family_set=['intra_H_migration', '1,2_shiftC'])[0]
        self.assertEqual(family, '1,2_shiftC')
        self.assertIn('intra_H_migration', rxn.unavailable_families)
        warnings_ = [record.getMessage() for record in cm.records if record.levelno == logging.WARNING]
        self.assertTrue(any(rxn.label in w and 'intra_H_migration' in w and 'line 17' in w for w in warnings_),
                        warnings_)

    def test_a_broken_family_of_an_overlap_tie_is_unavailable_and_not_tied(self):
        """Test that when one family of an overlap tie is broken, the other is used with no tie, and the lost
        family is recorded as unavailable and warned about once"""
        self.break_family('intra_H_migration')
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')])
        with self.assertLogs('arc', level='DEBUG') as cm:
            family = rxn.family
        self.assertEqual(family, '1,2_shiftC')
        self.assertEqual(rxn.family_source, 'rule')
        self.assertEqual(rxn.family_candidates, [{'family': '1,2_shiftC', 'dropped_by': None}])
        self.assertEqual(rxn.n_family_candidates, 1)
        self.assertIsNone(rxn.family_tie)
        self.assertIn('line 17', rxn.unavailable_families['intra_H_migration'])
        warnings_ = [record.getMessage() for record in cm.records if record.levelno == logging.WARNING]
        self.assertEqual(len([w for w in warnings_ if rxn.label in w and 'intra_H_migration' in w]), 1, warnings_)
        self.assertFalse(any('overlap tie' in w for w in warnings_), warnings_)
        reaction_dict = rxn.as_dict()
        self.assertNotIn('unavailable_families', reaction_dict)
        restored = ARCReaction(reaction_dict=reaction_dict)
        self.assertEqual(restored.family, '1,2_shiftC')
        self.assertEqual(restored.family_source, 'rule')
        self.assertEqual(restored.family_candidates, rxn.family_candidates)

    def test_a_restored_family_that_is_now_broken_leaves_its_record_unknown(self):
        """Test that a reaction restored with a tied family whose recipe is now broken does not keep the saved
        candidates and tie, which describe a search that no longer happens"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')])
        _ = rxn.family
        self.assertIsNotNone(rxn.family_tie)
        reaction_dict = rxn.as_dict()
        reaction_dict['family'] = 'intra_H_migration'
        self.break_family('intra_H_migration')
        restored = ARCReaction(reaction_dict=reaction_dict)
        with self.assertLogs('arc', level='DEBUG'):
            self.assertEqual(restored.product_dicts, list())
        self.assertIn('intra_H_migration', restored.unavailable_families)
        self.assertIsNone(restored.family_candidates)
        self.assertIsNone(restored.n_family_candidates)
        self.assertIsNone(restored.family_tie)
        for key in ('family_candidates', 'n_family_candidates', 'family_tie'):
            self.assertIsNone(restored.as_dict().get(key))


class TestFamiliesReproduceTrainingReactions(unittest.TestCase):
    """
    Every RMG family under ``rmg_family_set='all'`` must reproduce at least one of its own training reactions
    (or, for a rules-only family, its reaction in RULES_ONLY_REACTIONS) when searched alone.
    """
    # Families whose training reactions ARC cannot reproduce for a reason other than its recipe parser.
    # Each one is asserted to still fail, so a fixed family cannot hide here.
    EXCEPTIONS = {
        'Baeyer-Villiger_step1_cat': TERMOLECULAR_CAUSE,
        'Cation_Addition_MultipleBond': CATION_CAUSE,
        'Cation_Addition_MultipleBond_Disprop': CATION_CAUSE,
        'Cation_Li_Abstraction': CATION_CAUSE,
        'Cation_NO_Ring_Opening': CATION_CAUSE,
        'Cation_NO_Substitution': CATION_CAUSE,
        'Cation_R_Recombination': CATION_CAUSE,
        'Surface_Proton_Electron_Reduction_Alpha': PROTON_ELECTRON_CAUSE,
        'Surface_Proton_Electron_Reduction_Alpha_vdW': PROTON_ELECTRON_CAUSE,
        'Surface_Proton_Electron_Reduction_Beta_vdW': PROTON_ELECTRON_CAUSE,
    }
    # Rules-only families checked against one reaction that matches a node of their rules.py.
    RULES_ONLY_REACTIONS = {
        'Intra_RH_Add_Endocyclic': (['C=CCC'], ['C1CCC1']),  # rules node R4 H-C-C-C=C
    }
    # Rules-only families with no reaction to check.
    NO_TRAINING = {'1,2_XY_interchange', '1,2_shiftS', 'Cyclic_Thioether_Formation', 'Intra_RH_Add_Exocyclic',
                   'Intra_R_Add_ExoTetCyclic', 'Intra_Retro_Diels_alder_bicyclic', 'Korcek_step1',
                   'Korcek_step1_cat', 'Korcek_step2', 'Surface_Proton_Electron_Reduction_Beta',
                   'Surface_Proton_Electron_Reduction_Beta_Dissociation', 'intra_substitutionCS_cyclization',
                   'lone_electron_pair_bond'}
    MAX_CANDIDATES = 8

    def test_recipe_fix_families_reproduce(self):
        """Test the two families whose recipes ARC used to misread"""
        self.assertIn('match', [match_outcome('halocarbene_recombination_double', r, p)
                                for r, p in read_training_reactions('halocarbene_recombination_double')])
        rxn = ARCReaction(r_species=[ARCSpecies(label='R0', smiles='C=CCC')],
                          p_species=[ARCSpecies(label='P0', smiles='C1CCC1')])
        product_dicts = get_reaction_family_products(rxn, rmg_family_set=['Intra_RH_Add_Endocyclic'])
        self.assertIn('Intra_RH_Add_Endocyclic', [pd['family'] for pd in product_dicts])

    def test_families_reproduce_own_training_reactions(self):
        """Test that every family in the 'all' set reproduces one of its own training reactions"""
        families = get_all_families(rmg_family_set='all', consider_arc_families=False)
        self.assertGreater(len(families), 90)
        named = set(self.EXCEPTIONS) | set(self.RULES_ONLY_REACTIONS) | self.NO_TRAINING
        self.assertEqual(named - set(families), set(), 'Named families that are not in the "all" set')
        failed, untested = list(), list()
        for family in families:
            if family in self.RULES_ONLY_REACTIONS:
                rs, ps = self.RULES_ONLY_REACTIONS[family]
                candidates = [([Molecule(smiles=smi) for smi in rs], [Molecule(smiles=smi) for smi in ps])]
            else:
                candidates = read_training_reactions(family)[:self.MAX_CANDIDATES]
            if not candidates:
                if family not in self.NO_TRAINING:
                    untested.append(family)
                continue
            self.assertNotIn(family, self.NO_TRAINING)
            outcomes = [match_outcome(family, r, p) for r, p in candidates]
            if family in self.EXCEPTIONS:
                fragment = self.EXCEPTIONS[family][1]
                self.assertTrue(all(fragment in outcome for outcome in outcomes),
                                f'{family} no longer fails only for its stated cause: {outcomes}')
            elif 'match' not in outcomes:
                failed.append((family, outcomes))
        self.assertEqual(untested, [], 'families with no training reactions; add a reaction or name them')
        self.assertEqual(failed, [], 'families that reproduce none of their own training reactions')


class StubNamespace(dict):
    """A namespace in which every undefined name is a callable that does nothing."""

    def __missing__(self, key: str):
        """
        Return a do-nothing callable for an undefined name.

        Args:
            key (str): The undefined name.

        Returns:
            Callable: A function that accepts anything and returns None.
        """
        return lambda *args, **kwargs: None


def exec_recipe_actions(groups_text: str) -> list[list]:
    """
    Read a family's recipe actions the way RMG does, by executing its groups file. Independent of get_recipe_actions.

    Args:
        groups_text (str): The content of a family groups file.

    Returns:
        list[list]: The recipe actions, as written in the file.
    """
    captured = list()
    namespace = StubNamespace(recipe=lambda actions, **kwargs: captured.extend(actions))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        exec(groups_text, {'__builtins__': {}}, namespace)
    return captured


def read_training_reactions(family: str) -> list[tuple[list[Molecule], list[Molecule]]]:
    """
    Read the distinct training reactions of an RMG family, smallest reactant atom count first.

    Args:
        family (str): The family label.

    Returns:
        list[tuple[list[Molecule], list[Molecule]]]: (reactants, products) per reaction, atom labels removed.
    """
    path = os.path.join(get_rmg_db_subpath('kinetics', 'families', family, must_exist=True), 'training', 'reactions.py')
    if not os.path.isfile(path):
        return list()
    with open(path, 'r') as f, warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        tree = ast.parse(f.read())
    labels = list()
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) \
                and getattr(node.value.func, 'id', '') == 'entry':
            for kw in node.value.keywords:
                if kw.arg == 'label' and kw.value.value not in labels:
                    labels.append(kw.value.value)
    if not labels:
        return list()
    adjlists = dict()
    with open(os.path.join(os.path.dirname(path), 'dictionary.txt'), 'r') as f:
        for block in f.read().strip().split('\n\n'):
            lines = [line for line in block.strip().splitlines() if line.strip()]
            if lines:
                adjlists[lines[0].strip()] = '\n'.join(lines[1:])

    reactions = list()
    for label in labels:
        arrow = next(a for a in ('<=>', '=>', '=') if a in label)
        reactions.append(tuple([unlabeled_molecule(adjlists[name.strip()]) for name in side.split('+')]
                               for side in label.split(arrow)))
    return sorted(reactions, key=lambda rxn: sum(len(mol.atoms) for mol in rxn[0]))


def unlabeled_molecule(adjlist: str) -> Molecule:
    """
    Build a molecule from an adjacency list and remove its atom labels.

    Args:
        adjlist (str): The adjacency list.

    Returns:
        Molecule: The molecule.
    """
    mol = Molecule().from_adjacency_list(adjlist)
    for atom in mol.atoms:
        atom.label = ''
    return mol


def match_outcome(family: str, reactants: list[Molecule], products: list[Molecule]) -> str:
    """
    Whether a family, searched alone, matches a reaction.

    Args:
        family (str): The family label.
        reactants (list[Molecule]): The reactants.
        products (list[Molecule]): The products.

    Returns:
        str: 'match', 'no match', or the error raised while ARC builds the reaction.
    """
    try:
        rxn = ARCReaction(r_species=[ARCSpecies(label=f'R{i}', adjlist=mol.to_adjacency_list(),
                                                multiplicity=mol.multiplicity) for i, mol in enumerate(reactants)],
                          p_species=[ARCSpecies(label=f'P{i}', adjlist=mol.to_adjacency_list(),
                                                multiplicity=mol.multiplicity) for i, mol in enumerate(products)])
    except (ReactionError, SpeciesError) as e:
        return f'{type(e).__name__}: {e}'
    product_dicts = get_reaction_family_products(rxn, rmg_family_set=[family])
    return 'match' if any(pd['family'] == family for pd in product_dicts) else 'no match'


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
