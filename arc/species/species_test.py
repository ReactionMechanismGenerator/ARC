#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.species.species module
"""

import datetime
import math
import os
import shutil
import tempfile
import unittest
import unittest.mock

import numpy as np

from arc.common import (ARC_PATH,
                        ARC_TESTING_PATH,
                        almost_equal_coords,
                        almost_equal_coords_lists,
                        check_that_all_entries_are_in_list,
                        read_yaml_file,
                        save_yaml_file,
                        )
from arc.species.conformers import find_internal_rotors
from arc.species.converter import check_xyz_dict
from arc.exceptions import InputError, SpeciesError
from arc.level import Level
from arc.molecule.molecule import Molecule
from arc.parser.parser import parse_e_elect, parse_geometry
from arc.plotter import save_conformers_file
from arc.reaction import ARCReaction
from arc.species.conformers_test import (C2H5_XYZ, C2H6_XYZ, CH3_XYZ, CH4_XYZ, NC3H7OO_XYZ, QOOH_XYZ, TS0_XYZ,
                                         TS1_XYZ, load_ts_graph_case)
from arc.species.converter import (check_isomorphism,
                                   sort_xyz_using_indices,
                                   str_to_xyz,
                                   xyz_from_data,
                                   xyz_to_str,
                                   xyz_to_x_y_z,
                                   )
from arc.species.perceive_test import perceive_molecule_from_xyz
from arc.statmech.arkane import ROTOR_FALLBACK_TS_GRAPH, get_harmonic_fallback_torsions
from arc.species.species import (REACTIVE_RING_INVALIDATION_REASON,
                                 TS_GRAPH_INVALIDATION_REASON,
                                 ARCSpecies,
                                 TSGuess,
                                 are_coords_compliant_with_graph,
                                 check_atom_balance,
                                 check_extensions,
                                 check_label,
                                 check_xyz,
                                 colliding_atoms,
                                 get_widest_gap,
                                 is_held_together,
                                 cyclic_index_i_minus_1,
                                 cyclic_index_i_plus_1,
                                 cyclic_prominence,
                                 determine_rotor_symmetry,
                                 determine_rotor_type,
                                 dict_repr_is_authoritative,
                                 lift_legacy_extension_keys,
                                 has_equivalent_xh3_top,
                                 process_run_time,
                                 rmg_mol_from_dict_repr,
                                 rmg_mol_to_dict_repr,
                                 split_mol,
                                 )
from arc.species.vectors import calculate_distance, set_vector_length, unit_vector


T3_EXTENSION = {'key': 12, 'qm_label': 's12_CH3', 'rmg_label': {0: '[CH3](15)'}, 'thermo_method': 'GAV',
                'thermo_source': None, 'thermo_comment': '', 't3_status': 'pending', 'created_at_iteration': 1,
                'reasons': ['(i 1) the 2nd most sensitive species thermo for OH(3)']}


class TestARCSpecies(unittest.TestCase):
    """
    Contains unit tests for the ARCSpecies class
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        mol = Molecule(smiles='C=C[O]')
        cls.spc1 = ARCSpecies(label='vinoxy', mol=mol,
                              xyz="""C      -0.68324480   -0.04685539   -0.10883672
                                     C       0.63642204    0.05717653    0.10011041
                                     O       1.50082619   -0.82476680    0.32598015
                                     H      -1.27691852    0.84199331   -0.29048852
                                     H      -1.17606821   -1.00974165   -0.10030145
                                     H       0.99232452    1.08896899    0.06242974""")

        # Method 2: ARCSpecies object by XYZ (also give SMILES for thermo BAC)
        oh_xyz = """O       0.00000000    0.00000000   -0.12002167
                    H       0.00000000    0.00000000    0.85098324"""
        cls.spc2 = ARCSpecies(label='OH', xyz=oh_xyz, smiles='[OH]', multiplicity=2, charge=0)

        # Method 3: ARCSpecies object by SMILES
        cls.spc3 = ARCSpecies(label='methylamine', smiles='CN', multiplicity=1, charge=0)

        # Method 4: ARCSpecies object by RMG Molecule object
        mol4 = Molecule().from_smiles('C=CC')
        cls.spc4 = ARCSpecies(label='propene', mol=mol4, multiplicity=1, charge=0)

        # Method 5: ARCSpecies by AdjacencyList (to generate AdjLists, see https://rmg.mit.edu/molecule_search)
        n2h4_adj = """1 N u0 p1 c0 {2,S} {3,S} {4,S}
        2 N u0 p1 c0 {1,S} {5,S} {6,S}
        3 H u0 p0 c0 {1,S}
        4 H u0 p0 c0 {1,S}
        5 H u0 p0 c0 {2,S}
        6 H u0 p0 c0 {2,S}"""
        cls.spc5 = ARCSpecies(label='N2H4', adjlist=n2h4_adj, multiplicity=1, charge=0)

        cls.n3_xyz = """N      -1.1997440839    -0.1610052059     0.0274738287
        H      -1.4016624407    -0.6229695533    -0.8487034080
        H      -0.0000018759     1.2861082773     0.5926077870
        N       0.0000008520     0.5651072858    -0.1124621525
        H      -1.1294692206    -0.8709078271     0.7537518889
        N       1.1997613019    -0.1609980472     0.0274604887
        H       1.1294795781    -0.8708998550     0.7537444446
        H       1.4015274689    -0.6230592706    -0.8487058662"""
        cls.spc6 = ARCSpecies(label='N3', xyz=cls.n3_xyz, multiplicity=1, smiles='NNN')

        xyz1 = os.path.join(ARC_TESTING_PATH, 'xyz', 'AIBN.gjf')
        cls.spc7 = ARCSpecies(label='AIBN', smiles='N#CC(C)(C)N=NC(C)(C)C#N', xyz=xyz1)

        hso3_xyz = """S      -0.12383700    0.10918200   -0.21334200
        O       0.97332200   -0.98800100    0.31790100
        O      -1.41608500   -0.43976300    0.14487300
        O       0.32370100    1.42850400    0.21585900
        H       1.84477700   -0.57224200    0.35517700"""
        cls.spc8 = ARCSpecies(label='HSO3', xyz=hso3_xyz, multiplicity=2, charge=0, smiles='O[S](=O)=O')

        nh_s_adj = """1 N u0 p2 c0 {2,S}
                      2 H u0 p0 c0 {1,S}"""
        nh_s_xyz = """N       0.50949998    0.00000000    0.00000000
                      H      -0.50949998    0.00000000    0.00000000"""
        cls.spc9 = ARCSpecies(label='NH2_S_', adjlist=nh_s_adj, xyz=nh_s_xyz, multiplicity=1, charge=0)

        cls.spc10 = ARCSpecies(label='CCCCC', smiles='CCCCC')
        cls.spc11 = ARCSpecies(label='CCCNO', smiles='CCCNO')  # has chiral N
        cls.spc12 = ARCSpecies(label='[CH](CC[CH]c1ccccc1)c1ccccc1', smiles='[CH](CC[CH]c1ccccc1)c1ccccc1')
        cls.spc13 = ARCSpecies(label='CH3CHCH3', smiles='C[CH]C')
        cls.spc14 = ARCSpecies(label='HNO2', smiles='[O-][NH+]=O',
                               xyz={'symbols': ('O', 'N', 'O', 'H'), 'isotopes': (16, 14, 16, 1),
                                    'coords': ((1.082465, -0.311042, 0.517009), (-0.000538, 0.002628, 0.064162),
                                               (-0.872035, -0.717142, -0.381683), (-0.209893, 1.025557, 0.057233))})

        cls.n2h2_t_xyz = {'coords': ((0.5974274138372041, -0.41113104979405946, 0.08609839663782763),
                                     (-0.5974274348582206, 0.41113108883884353, -0.08609846602622732),
                                     (1.421955422639823, 0.19737093442024492, 0.02508578507394823),
                                     (-1.4219554016188147, -0.19737097346502322, -0.02508571568554942)),
                          'isotopes': (14, 1, 14, 1),
                          'symbols': ('N', 'N', 'H', 'H')}

        cls.water = ARCSpecies(label='H2O', smiles='O', xyz="""O      -0.00032700    0.39565700    0.00000000
        H      -0.75690800   -0.19845300    0.00000000
        H       0.75723500   -0.19720400    0.00000000""")

        cls.ethanol = ARCSpecies(label='alcohol', smiles='OCC', xyz="""O       1.19051468    0.74721872    0.55745278
                C       0.42396685   -0.33421819    0.04897215
                C      -0.98542075    0.14578863   -0.22414249
                H       2.08706846    0.40878057    0.72232827
                H       0.41841326   -1.14061638    0.78839856
                H       0.89171403   -0.69551584   -0.87175392
                H      -0.97955985    0.96896352   -0.94625607
                H      -1.44657152    0.52976777    0.69182626
                H      -1.60463449   -0.66494303   -0.61804700""")

    def test_from_yml_file(self):
        """Test that an ARCSpecies object can successfully be loaded from an Arkane YAML file"""
        n4h6_adj_list = """1  N u0 p1 c0 {2,S} {3,S} {4,S}
2  H u0 p0 c0 {1,S}
3  H u0 p0 c0 {1,S}
4  N u0 p1 c0 {1,S} {5,S} {6,S}
5  H u0 p0 c0 {4,S}
6  N u0 p1 c0 {4,S} {7,S} {8,S}
7  H u0 p0 c0 {6,S}
8  N u0 p1 c0 {6,S} {9,S} {10,S}
9  H u0 p0 c0 {8,S}
10 H u0 p0 c0 {8,S}
"""
        n4h6_xyz = {'symbols': ('N', 'H', 'H', 'N', 'H', 'N', 'H', 'N', 'H', 'H'),
                    'isotopes': (14, 1, 1, 14, 1, 14, 1, 14, 1, 1),
                    'coords': ((1.359965, -0.537228, -0.184462), (2.339584, -0.30093, -0.289911),
                               (1.2713739999999998, -1.27116, 0.51544), (0.669838, 0.659561, 0.217548),
                               (0.61618, 0.715758, 1.2316809999999998), (-0.669836, 0.659561, -0.217548),
                               (-0.616179, 0.715757, -1.231682), (-1.3599669999999997, -0.537227, 0.184463),
                               (-2.339586, -0.300928, 0.289904), (-1.2713739999999998, -1.271158, -0.51544))}

        n4h6_yml_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'N4H6.yml')
        n4h6 = ARCSpecies(yml_path=n4h6_yml_path)
        self.assertEqual(n4h6.mol.to_adjacency_list(), n4h6_adj_list)
        self.assertEqual(n4h6.charge, 0)
        self.assertEqual(n4h6.multiplicity, 1)
        self.assertEqual(n4h6.external_symmetry, 2)
        self.assertEqual(n4h6.mol.to_smiles(), 'NNNN')
        self.assertEqual(n4h6.optical_isomers, 2)
        self.assertEqual(n4h6.get_xyz(), n4h6_xyz)
        self.assertAlmostEqual(n4h6.e0, 273.2465365710362)

        c3_1_yml_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'C3_1.yml')
        c3_1 = ARCSpecies(yml_path=c3_1_yml_path)
        self.assertAlmostEqual(c3_1.e0, 86.34867237178679)

        c3_2_yml_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'C3_2.yml')
        c3_2 = ARCSpecies(yml_path=c3_2_yml_path)
        self.assertAlmostEqual(c3_2.e0, 72.98479932780415)

        nh3o_yml_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'HNNO+NH3O=H2NO+NH2NO', 'NH3O.yml')
        nh3o = ARCSpecies(yml_path=nh3o_yml_path)
        self.assertEqual([atom.element.symbol for atom in nh3o.mol.atoms], ['O', 'N', 'H', 'H', 'H'])

        s1, s2 = ARCSpecies(label='S1', smiles='[NH3+][O-]'), ARCSpecies(label='S2', smiles='NNNN')
        s1.yml_path = nh3o_yml_path
        s2.yml_path = n4h6_yml_path
        regen_mol_1, regen_mol_2 = s1.from_yml_file(nh3o_yml_path), s2.from_yml_file(n4h6_yml_path)
        self.assertFalse(regen_mol_1)
        self.assertTrue(regen_mol_2)

    def test_str(self):
        """Test the string representation of the object"""
        str_representation = str(self.spc9)
        expected_representation = 'ARCSpecies(label="NH2_S_", smiles="[NH]", is_ts=False, multiplicity=1, charge=0)'
        self.assertEqual(str_representation, expected_representation)

    def test_set_mol_list(self):
        """Test the set_mol_list() method."""
        spc_1 = ARCSpecies(label='C=C', smiles='C=C')
        self.assertEqual(len(spc_1.mol_list), 1)
        spc_2 = ARCSpecies(label='C=C[O]', smiles='C=C[O]')
        self.assertEqual(len(spc_2.mol_list), 2)

        spc_3 = ARCSpecies(label='N2H2(T)', smiles='[N][N]', multiplicity=3)
        self.assertEqual(len(spc_3.mol_list), 1)
        spc_4 = ARCSpecies(label='N2H2(T)', smiles='[N][N]')
        self.assertEqual(len(spc_4.mol_list), 1)

        spc_5 = ARCSpecies(label='N2H2(T)', smiles='[NH][NH]', xyz=self.n2h2_t_xyz)
        self.assertEqual(len(spc_5.mol_list), 1)

    def test_reconcile_mol_multiplicity(self):
        """An explicit multiplicity conflicting with the SMILES/InChI-perceived spin state is honored."""
        carbene = ARCSpecies(label='carbene', smiles='[CH2]', multiplicity=1)
        self.assertEqual(carbene.mol.multiplicity, 1)
        self.assertEqual(carbene.multiplicity, 1)
        self.assertEqual([atom.radical_electrons for atom in carbene.mol.atoms], [0, 0, 0])
        self.assertEqual([atom.lone_pairs for atom in carbene.mol.atoms], [1, 0, 0])
        self.assertTrue(carbene.mol.is_isomorphic(ARCSpecies(
            label='ref', adjlist='1 C u0 p1 c0 {2,S} {3,S}\n2 H u0 p0 c0 {1,S}\n3 H u0 p0 c0 {1,S}').mol))

        triplet = ARCSpecies(label='triplet', smiles='[CH2]')
        self.assertEqual(triplet.mol.multiplicity, 3)

        singlet_adj = ARCSpecies(label='adj', adjlist='1 C u0 p1 c0 {2,S} {3,S}\n'
                                                       '2 H u0 p0 c0 {1,S}\n3 H u0 p0 c0 {1,S}')
        self.assertEqual(singlet_adj.mol.multiplicity, 1)

        biradical = ARCSpecies(label='biradical', smiles='[CH2][CH2]',
                               multiplicity=1, number_of_radicals=2)
        self.assertEqual(sum(atom.radical_electrons for atom in biradical.mol.atoms), 2)

    def test_preserving_atom_order_in_mol_list(self):
        """Test preserving atom order in the .mol_list attribute"""
        bond_dict = dict()
        for index1, atom1 in enumerate(self.spc12.mol.atoms):
            for atom2 in atom1.edges.keys():
                index2 = self.spc12.mol.atoms.index(atom2)
                if index1 < index2:
                    if index1 not in bond_dict:
                        bond_dict[index1] = [index2]
                    else:
                        bond_dict[index1].append(index2)
        for mol in self.spc12.mol_list:
            for index1, atom1 in enumerate(mol.atoms):
                for atom2 in atom1.edges.keys():
                    index2 = mol.atoms.index(atom2)
                    if index1 < index2:
                        self.assertIn(index2, bond_dict[index1])  # check that these atoms are connected in all mols

    def test_preserving_atom_order_in_mol_list_2(self):
        c4h9o_xyz = {'symbols': ('C', 'H', 'H', 'C', 'C', 'C', 'O', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                     'isotopes': (12, 1, 1, 12, 12, 12, 16, 1, 1, 1, 1, 1, 1, 1),
                     'coords': ((0.025711531222639566, 1.5002469234994276, -0.018809721320361607),
                                (-0.2501237905589279, 2.283276320160058, 0.6795778782867752),
                                (0.21710649528235348, 1.7701501165266882, -1.0518607878262018),
                                (-0.1296127183749531, 0.05931626777072968, 0.3829802045651552),
                                (-1.5215969202773243, -0.4341372833972907, -0.0024458040153687616),
                                (0.954275466146204, -0.8261822387409435, -0.2512878552942834),
                                (2.238645869558612, -0.5229077195628998, 0.2868843893740711),
                                (-0.022719509344805086, 0.012299638536749403, 1.47391586262432),
                                (-1.6734988982808552, -1.4656213151526711, 0.3333615031669381),
                                (-1.6708084550075688, -0.40804497485420527, -1.0879383468423085),
                                (-2.3005261427143897, 0.18308085969254126, 0.45923715033920876),
                                (0.7583076310662862, -1.882720433150506, -0.04089782108496264),
                                (0.9972006722528377, -0.7025586995487184, -1.3391950754631268),
                                (2.377638769033351, 0.43380253822255727, 0.17647842348371048))}
        c4h9o = ARCSpecies(label='[CH2]C(C)CO', smiles='[CH2]C(C)CO', xyz=c4h9o_xyz)
        for mol in c4h9o.mol_list:
            for atom_1, atom_2 in zip(c4h9o.mol.atoms, mol.atoms):
                self.assertEqual(atom_1.element.symbol, atom_2.element.symbol)
            for symbol, atom_2 in zip(c4h9o_xyz['symbols'], mol.atoms):
                self.assertEqual(symbol, atom_2.element.symbol)


    def test_is_monoatomic(self):
        """Test the is_monoatomic() method."""
        self.assertFalse(self.spc1.is_monoatomic())
        self.assertFalse(self.spc2.is_monoatomic())
        self.assertFalse(self.spc3.is_monoatomic())
        n_rad = ARCSpecies(label='N', smiles='[N]')
        self.assertTrue(n_rad.is_monoatomic())

    def test_set_final_xyz_for_monoatomic_generates_a_geometry(self):
        """Test that a monoatomic species gets a final_xyz at initialization."""
        for label, smiles in [('H', '[H]'), ('O', '[O]'), ('Cl', '[Cl]')]:
            spc = ARCSpecies(label=label, smiles=smiles)
            self.assertIsNotNone(spc.final_xyz)
            self.assertEqual(spc.final_xyz['symbols'], (label,))
            self.assertEqual(spc.final_xyz['coords'], ((0.0, 0.0, 0.0),))
            self.assertEqual(spc.initial_xyz, spc.final_xyz)
            self.assertEqual(spc.cheap_conformer, spc.final_xyz)

    def test_set_final_xyz_for_monoatomic_preserves_user_xyz(self):
        """Test that a user-supplied monoatomic geometry is used as-is, from any input route."""
        xyz = {'symbols': ('O',), 'isotopes': (16,), 'coords': ((1.5, -2.5, 3.5),)}
        adjlist = """multiplicity 3
1 O u2 p2 c0"""
        for kwargs in [{'smiles': '[O]', 'xyz': xyz}, {'adjlist': adjlist, 'xyz': xyz}, {'xyz': xyz}]:
            spc = ARCSpecies(label='O', **kwargs)
            self.assertEqual(spc.final_xyz['coords'], ((1.5, -2.5, 3.5),))
            self.assertIsNone(spc.initial_xyz)

    def test_set_final_xyz_for_monoatomic_from_adjlist(self):
        """Test that a monoatomic species given only an adjlist gets a final_xyz."""
        adjlist = """multiplicity 3
1 O u2 p2 c0"""
        spc = ARCSpecies(label='O', adjlist=adjlist)
        self.assertEqual(spc.final_xyz, {'symbols': ('O',), 'isotopes': (16,), 'coords': ((0.0, 0.0, 0.0),)})

    def test_set_final_xyz_for_monoatomic_from_species_dict(self):
        """Test that a monoatomic species restored from a dictionary gets a final_xyz."""
        xyz_dict = {'label': 'tst_atom_1', 'xyz': 'C 0.1 0.5 0.0'}
        initial_xyz_dict = {'label': 'tst_atom_2', 'initial_xyz': 'C 0.2 0.5 0.0'}
        final_xyz_dict = {'label': 'tst_atom_3', 'final_xyz': 'C 0.3 0.5 0.0'}
        conformers_dict = {'label': 'tst_atom_4', 'xyz': ['C 0.4 0.5 0.0', 'C 0.5 0.5 0.0']}
        smiles_dict = {'label': 'tst_atom_5', 'smiles': '[H]'}

        spc1 = ARCSpecies(species_dict=xyz_dict)
        spc2 = ARCSpecies(species_dict=initial_xyz_dict)
        spc3 = ARCSpecies(species_dict=final_xyz_dict)
        spc4 = ARCSpecies(species_dict=conformers_dict)
        spc5 = ARCSpecies(species_dict=smiles_dict)

        self.assertEqual(spc1.final_xyz, {'coords': ((0.1, 0.5, 0.0),), 'isotopes': (12,), 'symbols': ('C',)})
        self.assertIsNone(spc1.initial_xyz)
        self.assertEqual(spc2.final_xyz, {'coords': ((0.2, 0.5, 0.0),), 'isotopes': (12,), 'symbols': ('C',)})
        self.assertEqual(spc3.final_xyz, {'coords': ((0.3, 0.5, 0.0),), 'isotopes': (12,), 'symbols': ('C',)})
        self.assertEqual(spc4.final_xyz, {'coords': ((0.4, 0.5, 0.0),), 'isotopes': (12,), 'symbols': ('C',)})
        self.assertEqual(spc5.final_xyz, {'coords': ((0.0, 0.0, 0.0),), 'isotopes': (1,), 'symbols': ('H',)})

    def test_set_final_xyz_for_monoatomic_feeds_get_xyz_without_generating(self):
        """Test that run_sp_job's get_xyz(generate=False) call returns a geometry for a standalone atom."""
        self.assertEqual(ARCSpecies(label='H', smiles='[H]').get_xyz(generate=False),
                         {'symbols': ('H',), 'isotopes': (1,), 'coords': ((0.0, 0.0, 0.0),)})
        xyz = {'symbols': ('O',), 'isotopes': (16,), 'coords': ((1.5, -2.5, 3.5),)}
        self.assertEqual(ARCSpecies(label='O', smiles='[O]', xyz=xyz).get_xyz(generate=False), xyz)

    def test_set_final_xyz_for_monoatomic_skips_ts(self):
        """Test that a TS is not assigned a monoatomic final_xyz."""
        ts = ARCSpecies(label='TS0', is_ts=True, smiles='[H]')
        self.assertIsNone(ts.final_xyz)

    def test_set_final_xyz_for_monoatomic_ignores_polyatomic(self):
        """Test that a polyatomic species is unaffected."""
        for smiles in ['C', '[H][H]', 'O']:
            self.assertIsNone(ARCSpecies(label='spc', smiles=smiles).final_xyz)

    def test_is_diatomic(self):
        """Test the is_diatomic() method."""
        self.assertFalse(self.spc1.is_diatomic())
        self.assertTrue(self.spc2.is_diatomic())
        self.assertFalse(self.spc3.is_diatomic())
        self.assertFalse(self.spc4.is_diatomic())
        n_rad = ARCSpecies(label='N', smiles='[N]')
        self.assertFalse(n_rad.is_diatomic())
        n2 = ARCSpecies(label='N2', smiles='N#N')
        self.assertTrue(n2.is_diatomic())

    def test_is_isomorphic(self):
        """Test the is_isomorphic() method."""
        rmg_mol = Molecule(smiles='C=C[O]')
        arc_spc = ARCSpecies(label='vinoxy', smiles='C=C[O]')
        self.assertTrue(self.spc1.is_isomorphic(rmg_mol))
        self.assertTrue(self.spc1.is_isomorphic(arc_spc))
        self.assertFalse(self.spc1.is_isomorphic(self.spc2))

    def test_get_xyz(self):
        """Test the get_xyz() method."""
        n3 = ARCSpecies(label='N3', smiles='NNN', xyz=self.n3_xyz, multiplicity=1)
        xyz = n3.get_xyz()
        self.assertIsInstance(xyz, dict)
        expected_xyz = {'symbols': ('N', 'H', 'H', 'N', 'H', 'N', 'H', 'H'), 'isotopes': (14, 1, 1, 14, 1, 14, 1, 1),
                        'coords': ((-1.1997440839, -0.1610052059, 0.0274738287), (-1.4016624407, -0.6229695533, -0.848703408),
                                   (-1.8759e-06, 1.2861082773, 0.592607787), (8.52e-07, 0.5651072858, -0.1124621525),
                                   (-1.1294692206, -0.8709078271, 0.7537518889), (1.1997613019, -0.1609980472, 0.0274604887),
                                   (1.1294795781, -0.870899855, 0.7537444446), (1.4015274689, -0.6230592706, -0.8487058662))}
        self.assertTrue(almost_equal_coords_lists(xyz, expected_xyz))

        xyz = n3.get_xyz(return_format='str')
        self.assertIsInstance(xyz, str)
        self.assertEqual(xyz, xyz_to_str(expected_xyz))

    def test_set_dihedral_linear_segment(self):
        """Test that set_dihedral() no-ops (returns None) without a WARNING when the torsion spans a linear segment."""
        # Methylketene (CC=C=O) has a collinear C=C=O cumulene segment, so the torsion [0, 1, 2, 3]
        # contains a linear segment (the [1, 2, 3] triplet is ~180 degrees).
        spc = ARCSpecies(label='methylketene', smiles='CC=C=O')
        xyz = spc.get_xyz()
        with self.assertNoLogs(logger='arc', level='WARNING'):
            result = spc.set_dihedral(scan=[0, 1, 2, 3], index=0, deg_abs=90.0,
                                      count=False, chk_rotor_list=False, xyz=xyz)
        self.assertIsNone(result)

    def test_conformers(self):
        """Test conformer generation"""
        self.spc1.conformers = list()
        self.spc1.conformer_energies = list()
        self.assertEqual(len(self.spc1.conformers), len(self.spc1.conformer_energies))
        self.spc1.generate_conformers()
        self.assertEqual(len(self.spc1.conformers), 1)
        self.assertEqual(len(self.spc1.conformers), len(self.spc1.conformer_energies))

        self.spc2.conformers = list()
        self.spc2.generate_conformers()
        self.assertEqual(len(self.spc2.conformers), 1)

        self.spc3.conformers = list()
        self.spc3.generate_conformers()
        self.assertEqual(len(self.spc3.conformers), 1)

        self.spc4.conformers = list()
        self.spc4.generate_conformers()
        self.assertEqual(len(self.spc4.conformers), 1)

        self.spc5.conformers = list()
        self.spc5.generate_conformers()
        self.assertEqual(len(self.spc5.conformers), 3)

        self.spc6.conformers = list()
        self.spc6.generate_conformers()
        self.assertEqual(len(self.spc6.conformers), 8)

        self.spc8.conformers = list()
        self.spc8.generate_conformers()
        self.assertEqual(len(self.spc8.conformers), 1)

        self.spc8.conformers = list()
        self.spc8.generate_conformers(e_confs=10)
        self.assertEqual(len(self.spc8.conformers), 2)

        self.spc9.conformers = list()
        self.spc9.generate_conformers()
        self.assertEqual(len(self.spc9.conformers), 1)

        self.spc10.conformers = list()
        self.spc10.generate_conformers(n_confs=1)
        self.assertEqual(len(self.spc10.conformers), 1)

        self.spc10.conformers = list()
        self.spc10.generate_conformers(n_confs=2)
        self.assertEqual(len(self.spc10.conformers), 2)

        self.spc10.conformers = list()
        self.spc10.generate_conformers(n_confs=3)
        self.assertEqual(len(self.spc10.conformers), 3)

        self.spc11.conformers = list()
        self.spc11.generate_conformers(n_confs=1)
        self.assertEqual(len(self.spc11.conformers), 1)

        self.spc11.conformers = list()
        self.spc11.generate_conformers(n_confs=2)
        self.assertEqual(len(self.spc11.conformers), 2)

        self.spc11.conformers = list()
        self.spc11.generate_conformers(n_confs=3)
        self.assertEqual(len(self.spc11.conformers), 3)

        xyz12 = """C       0.00000000    0.00000000    0.00000000
                   H       1.07008000   -0.14173100    0.00385900
                   H      -0.65776100   -0.85584100   -0.00777700
                   H      -0.41231900    0.99757300    0.00391900"""
        spc12 = ARCSpecies(label='CH3', smiles='[CH3]', xyz=xyz12)
        spc12.generate_conformers()
        self.assertEqual(len(spc12.conformers), 2)
        self.assertEqual(len(spc12.conformer_energies), 2)

    def _ts0_rxn(self) -> ARCReaction:
        """
        Build the nC3H7OO <=> QOOH (1,5 H-shift) reaction.

        Returns:
            ARCReaction: The reaction.
        """
        return ARCReaction(r_species=[ARCSpecies(label='nC3H7OO', smiles='CCCO[O]', xyz=NC3H7OO_XYZ)],
                           p_species=[ARCSpecies(label='QOOH', smiles='[CH2]CCOO', xyz=QOOH_XYZ)])

    def assert_reactive_ring_rotors_not_scanned(self, ts: ARCSpecies):
        """
        Assert that each rotor of TS0 lies in its reactive ring and is invalidated with the reactive ring cause.

        Args:
            ts (ARCSpecies): The TS0 species.
        """
        self.assertEqual(sorted(rotor['pivots'] for rotor in ts.rotors_dict.values()), [[1, 2], [2, 3], [3, 4]])
        for rotor in ts.rotors_dict.values():
            self.assertIs(rotor['success'], False, rotor['pivots'])
            self.assertIn('Torsion lies in the TS reactive ring (code: reactive ring). ', rotor['invalidation_reason'])

    def test_reactive_ring_invalidation_reason_code(self):
        """Test that the reactive ring invalidation reason carries its code and is the only reason the check records"""
        self.assertIn('(code: reactive ring)', REACTIVE_RING_INVALIDATION_REASON)
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=TS0_XYZ)
        ts.determine_rotors()
        self.assertTrue(all(rotor['invalidation_reason'] == REACTIVE_RING_INVALIDATION_REASON
                            for rotor in ts.rotors_dict.values()))

    def test_determine_rotors_ts_reactive_ring(self):
        """Test that the torsions of a TS reactive ring are not listed as rotors to scan"""
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=TS0_XYZ)
        ts.determine_rotors()
        self.assert_reactive_ring_rotors_not_scanned(ts)
        self.assertTrue(all(rotor['ring_check'] == 'geometry (no reaction)' for rotor in ts.rotors_dict.values()))
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=TS0_XYZ)
        ts.determine_rotors(reaction=self._ts0_rxn())
        self.assert_reactive_ring_rotors_not_scanned(ts)
        self.assertTrue(all(rotor['ring_check'] == 'reaction, geometry' for rotor in ts.rotors_dict.values()))
        ts.determine_rotors()
        self.assertEqual(ts.rotors_dict[0]['invalidation_reason'].count('reactive ring)'), 1)

    def test_determine_rotors_ts_reactive_ring_without_a_reason(self):
        """
        Test that TS rotors restored from a restart file of another ARC version, with a missing or null
        invalidation reason, are judged without raising
        """
        for reason in ['missing', None]:
            ts = ARCSpecies(label='TS0', is_ts=True, xyz=TS0_XYZ)
            ts.determine_rotors()
            for rotor in ts.rotors_dict.values():
                rotor['success'] = None
                if reason == 'missing':
                    del rotor['invalidation_reason']
                else:
                    rotor['invalidation_reason'] = None
            ts.check_reactive_ring_rotors()
            for rotor in ts.rotors_dict.values():
                self.assertIs(rotor['success'], False, msg=reason)
                self.assertEqual(rotor['invalidation_reason'], REACTIVE_RING_INVALIDATION_REASON, msg=reason)

    def test_check_reactive_ring_rotors_records_dropped_graph_bonds(self):
        """Test that a TS graph bond the geometry contradicts is logged once, recorded, and does not reject a rotor"""
        mol, xyz, reaction, _ = load_ts_graph_case('TS5')
        ts = ARCSpecies(label='TS5', is_ts=True, xyz=xyz)
        ts.mol = mol
        ts.rotors_dict = {0: {'pivots': [6, 7], 'success': None, 'invalidation_reason': '', 'scan_path': ''},
                          1: {'pivots': [3, 4], 'success': None, 'invalidation_reason': '', 'scan_path': ''}}
        with self.assertLogs('arc', level='WARNING') as logs:
            ts.check_reactive_ring_rotors(reaction=reaction)
        self.assertEqual(len([line for line in logs.output if 'C7-H12 (2.925 A, 2.68 times' in line]), 1)
        self.assertIsNone(ts.rotors_dict[0]['success'])
        self.assertIs(ts.rotors_dict[1]['success'], False)
        for rotor in ts.rotors_dict.values():
            self.assertEqual(rotor['ring_check_dropped_bonds'],
                             [{'atoms': [7, 12], 'distance_angstrom': 2.925, 'ratio': 2.684}])
        with self.assertNoLogs('arc', level='WARNING'):
            ts.check_reactive_ring_rotors(reaction=reaction)

    @staticmethod
    def _ts_with_graph_rotors(label: str, mol: Molecule, xyz: dict) -> ARCSpecies:
        """
        Make a TS with a given 2D graph and the rotors found from that graph, as ARC finds them for a TS.

        Args:
            label (str): The TS label.
            mol (Molecule): The TS 2D graph.
            xyz (dict): The TS geometry.

        Returns:
            ARCSpecies: The TS.
        """
        ts = ARCSpecies(label=label, is_ts=True, xyz=xyz)
        ts.mol = mol
        ts.rotors_dict = dict(enumerate(find_internal_rotors(mol.copy(deep=True))))
        return ts

    def _assert_ts_graph_rejection(self, ts: ARCSpecies, pivots: list[int]) -> None:
        """
        Assert that a TS rotor is rejected because the TS graph contradicts the TS geometry, and stays harmonic.

        Args:
            ts (ARCSpecies): The TS.
            pivots (list[int]): The 1-indexed rotor pivots.
        """
        rotor = [rotor for rotor in ts.rotors_dict.values() if rotor['pivots'] == pivots][0]
        self.assertIs(rotor['success'], False)
        self.assertEqual(rotor['invalidation_reason'], TS_GRAPH_INVALIDATION_REASON)
        self.assertIn((pivots, ROTOR_FALLBACK_TS_GRAPH),
                      [(entry['pivots'], entry['cause']) for entry in get_harmonic_fallback_torsions(ts)])

    def test_ts_rotor_with_a_contradicted_top_is_not_scanned(self):
        """Test that TS5 rotor [6, 7], whose graph top holds H12 that the geometry bonds to C3, stays harmonic"""
        mol, xyz, reaction, _ = load_ts_graph_case('TS5')
        ts = self._ts_with_graph_rotors('TS5', mol, xyz)
        self.assertEqual({tuple(rotor['pivots']): rotor['top'] for rotor in ts.rotors_dict.values()}[(6, 7)],
                         [7, 12, 18, 19])
        with self.assertLogs('arc', level='INFO') as logs:
            ts.check_reactive_ring_rotors(reaction=reaction)
        self.assertTrue(any('[6, 7]' in line and '[7, 12, 18, 19] vs. [7, 18, 19]' in line for line in logs.output))
        self._assert_ts_graph_rejection(ts, [6, 7])
        for rotor in ts.rotors_dict.values():
            if rotor['pivots'] != [6, 7]:
                self.assertEqual(rotor['invalidation_reason'], REACTIVE_RING_INVALIDATION_REASON, rotor['pivots'])
        ts.check_reactive_ring_rotors(reaction=reaction)
        self._assert_ts_graph_rejection(ts, [6, 7])

    def test_ts_rotor_top_is_compared_as_an_atom_set(self):
        """
        Test that a TS rotor whose graph top has the right size but the wrong atoms stays harmonic.
        The TS8 graph here is synthetic: H3 and H5 are swapped between C1 and C2, so the graph top of [1, 2] is
        [2, 3, 6] and its geometry top is [2, 5, 6].
        """
        _, xyz, reaction, _ = load_ts_graph_case('TS8')
        mol = Molecule().from_adjacency_list("""multiplicity 2
1 C u0 p0 c0 {2,S} {4,S} {5,S} {7,S}
2 C u1 p0 c0 {1,S} {3,S} {6,S}
3 H u0 p0 c0 {2,S}
4 H u0 p0 c0 {1,S}
5 H u0 p0 c0 {1,S}
6 H u0 p0 c0 {2,S}
7 H u0 p0 c0 {1,S}
""", raise_atomtype_exception=False)
        ts = self._ts_with_graph_rotors('TS8', mol, xyz)
        self.assertEqual([(rotor['pivots'], sorted(rotor['top'])) for rotor in ts.rotors_dict.values()],
                         [([1, 2], [2, 3, 6])])
        ts.check_reactive_ring_rotors(reaction=reaction)
        self.assertEqual([bond['atoms'] for bond in ts.rotors_dict[0]['ring_check_dropped_bonds']], [[1, 5], [2, 3]])
        self._assert_ts_graph_rejection(ts, [1, 2])

    def test_ts_rotor_without_a_dropped_bond_is_unchanged(self):
        """Test that a TS with no dropped graph bond (TS8) keeps its rotor [1, 2] to scan"""
        mol, xyz, reaction, _ = load_ts_graph_case('TS8')
        ts = self._ts_with_graph_rotors('TS8', mol, xyz)
        ts.check_reactive_ring_rotors(reaction=reaction)
        self.assertEqual(ts.rotors_dict[0]['pivots'], [1, 2])
        self.assertIsNone(ts.rotors_dict[0]['success'])
        self.assertEqual(ts.rotors_dict[0]['invalidation_reason'], '')
        self.assertEqual(ts.rotors_dict[0]['ring_check_dropped_bonds'], [])

    def test_ts_graph_in_another_atom_order_scans_no_rotor(self):
        """Test that a TS whose 2D graph (TS4, C H H H C O) and geometry (C C O H H H) differ in atom order scans no
        rotor, also one that an earlier check rejected for another reason"""
        mol, xyz, _, _ = load_ts_graph_case('TS4')
        ts = self._ts_with_graph_rotors('TS4', mol, xyz)
        self.assertEqual([(rotor['pivots'], rotor['top']) for rotor in ts.rotors_dict.values()], [([1, 5], [5, 6])])
        with self.assertLogs('arc', level='WARNING') as logs:
            ts.check_reactive_ring_rotors()
        self.assertTrue(any('TS4' in line and 'atom order' in line for line in logs.output))
        self._assert_ts_graph_rejection(ts, [1, 5])
        ts.rotors_dict[0]['invalidation_reason'] = REACTIVE_RING_INVALIDATION_REASON
        ts.check_reactive_ring_rotors()
        self._assert_ts_graph_rejection(ts, [1, 5])

    def test_determine_rotors_ts_keeps_non_ring_rotor(self):
        """Test that a TS rotor outside any ring is still listed as a rotor to scan"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH3', smiles='[CH3]', xyz=CH3_XYZ),
                                     ARCSpecies(label='C2H6', smiles='CC', xyz=C2H6_XYZ)],
                          p_species=[ARCSpecies(label='CH4', smiles='C', xyz=CH4_XYZ),
                                     ARCSpecies(label='C2H5', smiles='C[CH2]', xyz=C2H5_XYZ)])
        for reaction in [None, rxn]:
            ts = ARCSpecies(label='TS1', is_ts=True, xyz=TS1_XYZ)
            ts.determine_rotors(reaction=reaction)
            self.assertEqual([rotor['pivots'] for rotor in ts.rotors_dict.values()], [[5, 6]])
            self.assertIsNone(ts.rotors_dict[0]['success'])
            self.assertEqual(ts.rotors_dict[0]['invalidation_reason'], '')

    def test_determine_rotors_ts_neither_source(self):
        """Test that a TS rotor without a reaction or a TS geometry is loudly recorded as unverified, then re-judged"""
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=TS0_XYZ)
        mol = ts.mol
        ts = ARCSpecies(label='TS0', is_ts=True)
        ts.mol = mol
        with self.assertLogs('arc', level='WARNING') as logs:
            ts.determine_rotors()
        self.assertTrue(any('TS0' in line and 'reactive ring' in line for line in logs.output))
        self.assertEqual(len(ts.rotors_dict), 3)
        for rotor in ts.rotors_dict.values():
            self.assertTrue(rotor['ring_check'].startswith('unverified: '))
            self.assertIsNone(rotor['success'])
            self.assertEqual(rotor['invalidation_reason'], '')
        ts.final_xyz = str_to_xyz(TS0_XYZ)
        ts.determine_rotors()
        self.assert_reactive_ring_rotors_not_scanned(ts)

    def test_determine_rotors_ts_rejects_a_restored_successful_ring_rotor(self):
        """
        Test that a TS rotor restored with a successful scan of a reactive-ring torsion is rejected with one warning
        naming it, while a rotor whose scan failed is not re-judged. Rotor 1 has no ``ring_check``, as written
        before the check existed.
        """
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=TS0_XYZ)
        mol = ts.mol
        ts = ARCSpecies(label='TS0', is_ts=True)
        ts.mol = mol
        ts.determine_rotors()
        ts.rotors_dict[0]['success'] = True
        del ts.rotors_dict[1]['ring_check']
        ts.rotors_dict[2].update({'success': False, 'invalidation_reason': 'Could not read energies. ',
                                  'scan_path': 'scan.out'})
        ts.final_xyz = str_to_xyz(TS0_XYZ)
        with self.assertLogs('arc', level='WARNING') as logs:
            ts.determine_rotors()
        warnings = [line for line in logs.output if 'restored with a successful scan' in line]
        self.assertEqual(len(warnings), 1)
        self.assertIn('pivots [1, 2]', warnings[0])
        self.assertIn('(code: reactive ring)', warnings[0])
        self.assertIs(ts.rotors_dict[0]['success'], False)
        self.assertEqual(ts.rotors_dict[0]['invalidation_reason'], REACTIVE_RING_INVALIDATION_REASON)
        self.assertIs(ts.rotors_dict[1]['success'], False)
        self.assertEqual(ts.rotors_dict[2]['invalidation_reason'], 'Could not read energies. ')

    def test_determine_rotors_ts_restores_stale_ring_rejection(self):
        """Test that a TS rotor rejected only by the reactive ring check is restored once it is no longer in a ring"""
        ts = ARCSpecies(label='TS1', is_ts=True, xyz=TS1_XYZ)
        ts.determine_rotors()
        rotor = ts.rotors_dict[0]
        rotor['success'], rotor['invalidation_reason'] = False, REACTIVE_RING_INVALIDATION_REASON
        ts.determine_rotors()
        self.assertIsNone(rotor['success'])
        self.assertEqual(rotor['invalidation_reason'], '')
        rotor['success'] = False
        rotor['invalidation_reason'] = REACTIVE_RING_INVALIDATION_REASON + 'Pivots participate in the TS reaction ' \
                                                                           'zone (code: pivTS). '
        ts.determine_rotors()
        self.assertIs(rotor['success'], False)

    def test_determine_rotors_ts_records_unused_reaction(self):
        """Test that a reaction that cannot be used for the reactive ring check is logged and recorded"""
        xyz = str_to_xyz(TS0_XYZ)
        order = [4, 1, 2, 3, 0] + list(range(5, 12))
        permuted = {'symbols': tuple(xyz['symbols'][i] for i in order),
                    'isotopes': tuple(xyz['isotopes'][i] for i in order),
                    'coords': tuple(xyz['coords'][i] for i in order)}
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=permuted)
        with self.assertLogs('arc', level='WARNING') as logs:
            ts.determine_rotors(reaction=self._ts0_rxn())
        self.assertTrue(any('geometry alone' in line and 'atom order' in line for line in logs.output))
        self.assertEqual(len(ts.rotors_dict), 3)
        for rotor in ts.rotors_dict.values():
            self.assertTrue(rotor['ring_check'].startswith('geometry (the TS is not in the atom order'))
            self.assertIs(rotor['success'], False)

    def test_determine_rotors(self):
        """Test determination of rotors in ARCSpecies"""
        self.spc1.determine_rotors()
        self.spc2.determine_rotors()
        self.spc3.determine_rotors()
        self.spc4.determine_rotors()
        self.spc5.determine_rotors()
        self.spc6.determine_rotors()

        self.assertEqual(len(self.spc1.rotors_dict), 1)
        self.assertEqual(len(self.spc2.rotors_dict), 0)
        self.assertEqual(len(self.spc3.rotors_dict), 1)
        self.assertEqual(len(self.spc4.rotors_dict), 1)
        self.assertEqual(len(self.spc5.rotors_dict), 1)
        self.assertEqual(len(self.spc6.rotors_dict), 2)

        self.assertEqual(self.spc1.rotors_dict[0]['pivots'], [1, 2])
        self.assertEqual(self.spc1.rotors_dict[0]['scan'], [4, 1, 2, 3])
        self.assertTrue(all([t in [1, 4, 5] for t in self.spc1.rotors_dict[0]['top']]))
        self.assertEqual(self.spc1.rotors_dict[0]['times_dihedral_set'], 0)
        self.assertEqual(self.spc3.rotors_dict[0]['pivots'], [1, 2])
        self.assertEqual(self.spc4.rotors_dict[0]['pivots'], [2, 3])
        self.assertEqual(self.spc5.rotors_dict[0]['pivots'], [1, 2])
        self.assertEqual(self.spc6.rotors_dict[0]['pivots'], [1, 4])
        self.assertEqual(self.spc6.rotors_dict[0]['scan'], [2, 1, 4, 6])
        self.assertEqual(len(self.spc6.rotors_dict[0]['top']), 3)
        self.assertTrue(all([t in [1, 5, 2] for t in self.spc6.rotors_dict[0]['top']]))
        self.assertEqual(self.spc6.rotors_dict[1]['pivots'], [4, 6])
        self.assertEqual(self.spc6.rotors_dict[1]['scan'], [1, 4, 6, 7])
        self.assertEqual(len(self.spc6.rotors_dict[1]['top']), 3)
        self.assertTrue(all([t in [6, 7, 8] for t in self.spc6.rotors_dict[1]['top']]))

        xyz_0 = """ C                 -0.55523587   -0.05171225   -0.10207502
                    O                 -1.97915424   -0.11085934    0.01564540
                    H                 -2.30049134   -0.91933285   -0.39020316
                    O                  0.21054322   -1.25903252   -0.13140363
                    O                  0.02392670    1.06277903   -0.17985981
                    O                  0.34507064   -1.66451868   -1.38035653
                    H                  0.85915943   -2.47502781   -1.40004560"""
        spc_0 = ARCSpecies(label='OHCOOOH', smiles='OC(=O)OO', xyz=xyz_0)
        spc_0.determine_rotors()
        self.assertEqual(spc_0.rotors_dict[0]['pivots'], [1, 2])
        self.assertEqual(spc_0.rotors_dict[1]['scan'], [2, 1, 4, 6])
        self.assertEqual(spc_0.rotors_dict[1]['top'], [4, 6, 7])
        self.assertEqual(spc_0.rotors_dict[2]['scan'], [1, 4, 6, 7])
        self.assertEqual(spc_0.rotors_dict[2]['torsion'], [0, 3, 5, 6])

        ts_xyz1 = {'symbols': ('O', 'C', 'N', 'C', 'H', 'H', 'H', 'H'),
                   'isotopes': (16, 12, 14, 12, 1, 1, 1, 1),
                   'coords': ((-1.46891188, 0.4782021, -0.74907357), (-0.77981513, -0.5067346, 0.0024359),
                              (0.86369081, 0.1484285, 0.8912832), (1.78225246, 0.27014716, 0.17691),
                              (2.61878546, 0.38607062, -0.47459418), (-1.62732717, 1.19177937, -0.10791543),
                              (-1.40237804, -0.74595759, 0.87143836), (-0.39285462, -1.26299471, -0.69270021))}
        spc7 = ARCSpecies(label='TS1', xyz=ts_xyz1, is_ts=True)
        spc7.determine_rotors()
        self.assertEqual(len(spc7.rotors_dict), 2)
        self.assertEqual(spc7.rotors_dict[0]['pivots'], [1, 2])
        self.assertEqual(spc7.rotors_dict[1]['pivots'], [2, 3])

        ts_xyz2 = {'symbols': ('N', 'C', 'C', 'C', 'H', 'H', 'C', 'C', 'C', 'C', 'H', 'H', 'C', 'C', 'C', 'H', 'C',
                               'C', 'N', 'H', 'H', 'C', 'H', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'C', 'C', 'C', 'H',
                               'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'O', 'O', 'C', 'H', 'H', 'H'),
                   'isotopes': (14, 12, 12, 12, 1, 1, 12, 12, 12, 12, 1, 1, 12, 12, 12, 1, 12, 12, 14, 1, 1, 12, 1, 12,
                                12, 12, 1, 1, 1, 1, 12, 12, 12, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 16, 16, 12, 1, 1,
                                1),
                   'coords': ((0.172994, 0.023999, -0.057725), (1.623343, 0.008256, -0.050587),
                              (-0.436897, 1.293199, -0.199903), (2.215336, -1.118676, -0.852764),
                              (1.964199, 0.961552, -0.490082), (2.050636, -0.010449, 0.97411),
                              (-0.507086, -1.061033, 0.546055), (0.095881, 2.419891, 0.442226),
                              (-1.538625, 1.444158, -1.059615), (3.589515, -1.56886, -0.426249),
                              (1.50829, -1.903881, -1.154574), (2.487071, -0.520945, -2.076727),
                              (0.211549, -1.876423, 1.446456), (-1.860548, -1.388722, 0.279489),
                              (-0.449507, 3.684447, 0.22785), (0.942862, 2.303356, 1.12196),
                              (-2.101046, 0.228199, -1.723519), (-2.086935, 2.71489, -1.248249),
                              (3.573457, -2.277274, 0.845492), (4.221519, -0.672818, -0.309381),
                              (4.065649, -2.176083, -1.227842), (-0.376908, -2.96072, 2.087481),
                              (1.264831, -1.671103, 1.64345), (-2.773075, -0.686025, -0.702983),
                              (-2.426791, -2.477745, 0.957426), (-1.546572, 3.837073, -0.619888),
                              (-0.019933, 4.552027, 0.736196), (-2.833211, 0.523007, -2.490838),
                              (-1.29597, -0.328211, -2.23538), (-2.943449, 2.82556, -1.920552),
                              (4.841766, -2.220868, 1.531231), (3.090796, -3.632265, 0.715735),
                              (-1.715824, -3.265496, 1.856119), (0.221986, -3.563668, 2.775908),
                              (-3.3472, -1.463634, -1.23465), (-3.520842, -0.093098, -0.145563),
                              (-3.473406, -2.720774, 0.746466), (-1.980665, 4.825631, -0.790906),
                              (4.757108, -2.706464, 2.515664), (5.664566, -2.726167, 0.976822),
                              (5.140202, -1.17481, 1.698765), (2.989906, -4.094171, 1.709796),
                              (3.768404, -4.273274, 0.107669), (2.096249, -3.645583, 0.248617),
                              (-2.196951, -4.110638, 2.354751), (2.839195, 0.106683, -2.975438),
                              (2.533432, 1.405371, -2.628984), (1.274047, 1.739318, -3.167728),
                              (1.054829, 2.755858, -2.812066), (0.496295, 1.05356, -2.797583),
                              (1.298699, 1.715159, -4.269555))}
        spc8 = ARCSpecies(label='TS2', xyz=ts_xyz2, is_ts=True)
        spc8.determine_rotors()
        self.assertEqual(len(spc8.rotors_dict), 8)
        self.assertEqual(spc8.rotors_dict[0]['pivots'], [1, 2])
        self.assertEqual(spc8.rotors_dict[1]['pivots'], [2, 4])
        self.assertEqual(spc8.rotors_dict[2]['pivots'], [4, 10])
        self.assertEqual(spc8.rotors_dict[3]['pivots'], [10, 19])
        self.assertIn(spc8.rotors_dict[4]['pivots'], [[19, 31], [19, 32]])
        self.assertIn(spc8.rotors_dict[5]['pivots'], [[19, 31], [19, 32]])
        self.assertEqual(spc8.rotors_dict[6]['pivots'], [46, 47])
        self.assertEqual(spc8.rotors_dict[7]['pivots'], [47, 48])

    def test_initialize_directed_rotors(self):
        """Test the initialize_directed_rotors() method"""
        xyz1 = """C       0.56128965    0.34357304    0.38495536
C      -0.56128955   -0.34357303   -0.38993306
C       1.92143728   -0.23016746    0.02127176
C      -1.92143731    0.23016755   -0.02625006
H       0.39721807    0.22480962    1.46233923
H       0.55622819    1.41911534    0.17290968
H      -0.55622807   -1.41911525   -0.17788706
H      -0.39721778   -0.22481004   -1.46731694
H       2.13051816   -0.09814896   -1.04512584
H       1.97060552   -1.29922203    0.25160298
H       2.70987905    0.27583092    0.58717473
H      -2.13051778    0.09815130    1.04014792
H      -2.70987907   -0.27583253   -0.59215160
H      -1.97060638    1.29922153   -0.25658392"""
        directed_rotors1 = {'cont_opt': ['all'],
                            'brute_force_sp': [['all'], [1, 2]],
                            'brute_force_opt': [[1, 2], [1, 3], [2, 4], [[1, 2], [1, 3]]]
                            }
        spc1 = ARCSpecies(label='spc1', smiles='CCCC', xyz=xyz1, directed_rotors=directed_rotors1)
        spc1.determine_rotors()  # also initializes directed_rotors
        self.assertIn([[3, 1, 2, 4]], spc1.directed_rotors['cont_opt'])
        self.assertIn([[2, 1, 3, 9]], spc1.directed_rotors['cont_opt'])
        self.assertIn([[1, 2, 4, 12]], spc1.directed_rotors['cont_opt'])
        self.assertIn([3, 1, 2, 4], spc1.directed_rotors['brute_force_sp'][0])
        self.assertIn([[3, 1, 2, 4], [2, 1, 3, 9]], spc1.directed_rotors['brute_force_opt'])
        self.assertEqual(len(spc1.rotors_dict.keys()), 9)
        self.assertEqual(spc1.rotors_dict[3]['dimensions'], 3)
        self.assertIn([1, 3], spc1.rotors_dict[3]['pivots'])
        self.assertIn([1, 2], spc1.rotors_dict[3]['pivots'])
        self.assertIn([2, 4], spc1.rotors_dict[3]['pivots'])
        self.assertEqual(spc1.rotors_dict[3]['cont_indices'], [])

        spc2 = ARCSpecies(label='propanol', smiles='CCO', directed_rotors={'brute_force_sp': [['all']]})
        spc2.determine_rotors()  # also initializes directed_rotors
        self.assertEqual(spc2.directed_rotors, {'brute_force_sp': [[[4, 1, 2, 3], [1, 2, 3, 9]]]})
        self.assertEqual(len(spc2.rotors_dict), 1)
        self.assertEqual(spc2.rotors_dict[0]['dimensions'], 2)

    def test_xyz_format_conversion(self):
        """Test conversions from string to dict xyz formats"""
        xyz_str0 = """N       2.24690600   -0.00006500    0.11597700
C      -1.05654800    1.29155000   -0.02642500
C      -1.05661400   -1.29150400   -0.02650600
C      -0.30514100    0.00000200    0.00533200
C       1.08358900   -0.00003400    0.06558000
H      -0.39168300    2.15448600   -0.00132500
H      -1.67242600    1.35091400   -0.93175000
H      -1.74185400    1.35367700    0.82742800
H      -0.39187100   -2.15447800    0.00045500
H      -1.74341400   -1.35278100    0.82619100
H      -1.67091600   -1.35164600   -0.93286400"""

        xyz_dict = str_to_xyz(xyz_str0)
        xyz_str1 = xyz_to_str(xyz_dict)
        b_mol = perceive_molecule_from_xyz(xyz_dict)
        x, y, z = xyz_to_x_y_z(xyz_dict)

        self.assertEqual(xyz_str0, xyz_str1)
        self.assertEqual(xyz_dict['symbols'], ('N', 'C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H'))
        self.assertEqual(xyz_dict['symbols'], tuple(atom.symbol for atom in b_mol.atoms))
        self.assertEqual(x, (2.246906, -1.056548, -1.056614, -0.305141, 1.083589, -0.391683, -1.672426, -1.741854,
                             -0.391871, -1.743414, -1.670916))
        self.assertEqual(y[1], 1.29155)
        self.assertEqual(z[-1], -0.932864)

    def test_charge_and_multiplicity(self):
        """Test determination of molecule charge and multiplicity"""
        spc1 = ARCSpecies(label='spc1', mol=Molecule(smiles='C[CH]C'), compute_thermo=False)
        spc2 = ARCSpecies(label='spc2', mol=Molecule(smiles='CCC'), compute_thermo=False)
        spc3 = ARCSpecies(label='spc3', smiles='N[NH]', compute_thermo=False)
        spc4 = ARCSpecies(label='spc4', smiles='NNN', compute_thermo=False)
        adj1 = """multiplicity 2
                  1 O u1 p2 c0 {2,S}
                  2 H u0 p0 c0 {1,S}
               """
        adj2 = """1 C u0 p0 c0 {2,S} {4,S} {5,S} {6,S}
                  2 N u0 p1 c0 {1,S} {3,S} {7,S}
                  3 O u0 p2 c0 {2,S} {8,S}
                  4 H u0 p0 c0 {1,S}
                  5 H u0 p0 c0 {1,S}
                  6 H u0 p0 c0 {1,S}
                  7 H u0 p0 c0 {2,S}
                  8 H u0 p0 c0 {3,S}
               """
        spc5 = ARCSpecies(label='spc5', adjlist=adj1, compute_thermo=False)
        spc6 = ARCSpecies(label='spc6', adjlist=adj2, compute_thermo=False)
        xyz1 = """O       0.00000000    0.00000000   -0.10796235
                  H       0.00000000    0.00000000    0.86318839"""
        xyz2 = """N      -0.74678912   -0.11808620    0.00000000
                  C       0.70509190    0.01713703    0.00000000
                  H       1.11547042   -0.48545356    0.87928385
                  H       1.11547042   -0.48545356   -0.87928385
                  H       1.07725194    1.05216961    0.00000000
                  H      -1.15564250    0.32084669    0.81500594
                  H      -1.15564250    0.32084669   -0.81500594"""
        spc7 = ARCSpecies(label='spc7', xyz=xyz1, compute_thermo=False)
        spc8 = ARCSpecies(label='spc8', xyz=xyz2, compute_thermo=False)

        self.assertEqual(spc1.charge, 0)
        self.assertEqual(spc2.charge, 0)
        self.assertEqual(spc3.charge, 0)
        self.assertEqual(spc4.charge, 0)
        self.assertEqual(spc5.charge, 0)
        self.assertEqual(spc6.charge, 0)
        self.assertEqual(spc7.charge, 0)
        self.assertEqual(spc8.charge, 0)

        self.assertEqual(spc1.multiplicity, 2)
        self.assertEqual(spc2.multiplicity, 1)
        self.assertEqual(spc3.multiplicity, 2)
        self.assertEqual(spc4.multiplicity, 1)
        self.assertEqual(spc5.multiplicity, 2)
        self.assertEqual(spc6.multiplicity, 1)
        self.assertEqual(spc7.multiplicity, 2)
        self.assertEqual(spc8.multiplicity, 1)

    def test_non_str_smiles_raises_named_error(self):
        """Test that a non-string SMILES raises a SpeciesError naming the species, not a RecursionError."""
        for smiles in [False, True, 5]:
            with self.assertRaises(SpeciesError) as cm:
                ARCSpecies(label='hydroxylamine', smiles=smiles, compute_thermo=False)
            self.assertIn('hydroxylamine', str(cm.exception))
            self.assertIn('SMILES', str(cm.exception))
            self.assertIn(str(type(smiles)), str(cm.exception))
            with self.assertRaises(SpeciesError) as cm:
                ARCSpecies(species_dict={'label': 'hydroxylamine', 'smiles': smiles, 'compute_thermo': False})
            self.assertIn('hydroxylamine', str(cm.exception))
        # A SMILES that is a string but chemically invalid must not recurse either.
        with self.assertRaises((SpeciesError, ValueError)):
            ARCSpecies(label='junk', smiles='this is not a SMILES', compute_thermo=False)

    def test_is_diatomic_does_not_generate_conformers(self):
        """Test that is_diatomic() queries existing coordinates only and never triggers conformer generation."""
        spc = ARCSpecies(label='NO', smiles='[N]=O', compute_thermo=False)
        self.assertTrue(spc.is_diatomic())
        spc_no_structure = ARCSpecies(label='no_structure', smiles='C', compute_thermo=False)
        spc_no_structure.mol = None
        spc_no_structure.mol_list = None
        spc_no_structure.conformers = list()
        spc_no_structure.final_xyz, spc_no_structure.initial_xyz = None, None
        spc_no_structure.most_stable_conformer, spc_no_structure.cheap_conformer = None, None
        self.assertIsNone(spc_no_structure.is_diatomic())

    def test_has_single_electron(self):
        """Test that has_single_electron follows the electron count, so the net charge is accounted for."""
        h_atom = ARCSpecies(label='H', smiles='[H]', compute_thermo=False)
        h2_cation = ARCSpecies(label='H2_cation', xyz='H 0.0 0.0 0.0\nH 0.0 0.0 1.06', charge=1, multiplicity=2,
                               compute_thermo=False)
        he_cation = ARCSpecies(label='He_cation', xyz='He 0.0 0.0 0.0', charge=1, multiplicity=2,
                               compute_thermo=False)
        h_anion = ARCSpecies(label='H_anion', xyz='H 0.0 0.0 0.0', charge=-1, multiplicity=1, compute_thermo=False)
        h2 = ARCSpecies(label='H2', smiles='[H][H]', compute_thermo=False)
        o_atom = ARCSpecies(label='O', smiles='[O]', compute_thermo=False)
        for spc in (h_atom, h2_cation, he_cation):
            self.assertTrue(spc.has_single_electron(), spc.label)
        for spc in (h_anion, h2, o_atom):
            self.assertFalse(spc.has_single_electron(), spc.label)
        no_structure = ARCSpecies(label='no_structure', smiles='C', compute_thermo=False)
        no_structure.mol, no_structure.mol_list = None, None
        no_structure.conformers = list()
        no_structure.final_xyz, no_structure.initial_xyz = None, None
        no_structure.most_stable_conformer, no_structure.cheap_conformer = None, None
        self.assertFalse(no_structure.has_single_electron())

    def test_check_multiplicity_parity_neutral(self):
        """Test that an impossible electron-count/multiplicity parity of a neutral species raises SpeciesError."""
        spc_even = ARCSpecies(label='ethylene', smiles='C=C', multiplicity=1, compute_thermo=False)
        self.assertEqual(spc_even.get_number_of_electrons(), 16)
        self.assertEqual(spc_even.multiplicity, 1)
        spc_odd = ARCSpecies(label='HO2', smiles='[O]O', multiplicity=2, compute_thermo=False)
        self.assertEqual(spc_odd.get_number_of_electrons(), 17)
        self.assertEqual(spc_odd.multiplicity, 2)

        with self.assertRaises(SpeciesError) as cm:
            ARCSpecies(label='ethylene_bad', smiles='C=C', multiplicity=2, compute_thermo=False)
        self.assertIn('Impossible multiplicity for species ethylene_bad', str(cm.exception))
        self.assertIn('has 16 electrons', str(cm.exception))
        self.assertIn('requires an odd multiplicity', str(cm.exception))
        self.assertIn('nearest valid multiplicities are [1, 3]', str(cm.exception))

        with self.assertRaises(SpeciesError) as cm:
            ARCSpecies(label='HO2_bad', smiles='[O]O', multiplicity=1, compute_thermo=False)
        self.assertIn('Impossible multiplicity', str(cm.exception))
        self.assertIn('requires an even multiplicity', str(cm.exception))
        self.assertIn('nearest valid multiplicities are [2]', str(cm.exception))

    def test_check_multiplicity_parity_ions(self):
        """Test the electron-count/multiplicity parity check for cations and anions, radicals and non-radicals."""
        oh_anion = ARCSpecies(label='OH_anion', smiles='[OH-]', multiplicity=1, compute_thermo=False)
        self.assertEqual((oh_anion.charge, oh_anion.get_number_of_electrons()), (-1, 10))
        o2_anion = ARCSpecies(label='O2_anion', smiles='[O-][O]', multiplicity=2, compute_thermo=False)
        self.assertEqual((o2_anion.charge, o2_anion.get_number_of_electrons()), (-1, 17))
        nh4_cation = ARCSpecies(label='NH4_cation', smiles='[NH4+]', multiplicity=1, compute_thermo=False)
        self.assertEqual((nh4_cation.charge, nh4_cation.get_number_of_electrons()), (1, 10))
        ch4_cation = ARCSpecies(label='CH4_cation', smiles='C', charge=1, multiplicity=2, compute_thermo=False)
        self.assertEqual((ch4_cation.charge, ch4_cation.get_number_of_electrons()), (1, 9))

        with self.assertRaises(SpeciesError) as cm:
            ARCSpecies(label='OH_anion_bad', smiles='[OH-]', multiplicity=2, compute_thermo=False)
        self.assertIn('Impossible multiplicity', str(cm.exception))
        self.assertIn('has 10 electrons (9 in its neutral composition, at a net charge of -1)', str(cm.exception))

        with self.assertRaises(SpeciesError) as cm:
            ARCSpecies(label='O2_anion_bad', smiles='[O-][O]', multiplicity=1, compute_thermo=False)
        self.assertIn('has 17 electrons (16 in its neutral composition, at a net charge of -1)', str(cm.exception))

        with self.assertRaises(SpeciesError) as cm:
            ARCSpecies(label='NH4_cation_bad', smiles='[NH4+]', multiplicity=2, compute_thermo=False)
        self.assertIn('has 10 electrons (11 in its neutral composition, at a net charge of 1)', str(cm.exception))

        with self.assertRaises(SpeciesError) as cm:
            ARCSpecies(label='CH4_cation_bad', smiles='C', charge=1, multiplicity=1, compute_thermo=False)
        self.assertIn('has 9 electrons (10 in its neutral composition, at a net charge of 1)', str(cm.exception))

    def test_check_multiplicity_parity_high_multiplicity(self):
        """Test the electron-count/multiplicity parity check for a high spin multiplicity."""
        n_xyz = {'symbols': ('N',), 'isotopes': (14,), 'coords': ((0.0, 0.0, 0.0),)}
        n_quartet = ARCSpecies(label='N_quartet', xyz=n_xyz, multiplicity=4, compute_thermo=False)
        self.assertEqual(n_quartet.multiplicity, 4)
        self.assertEqual(n_quartet.get_number_of_electrons(), 7)
        with self.assertRaises(SpeciesError) as cm:
            ARCSpecies(label='N_bad', xyz=n_xyz, multiplicity=3, compute_thermo=False)
        self.assertIn('Impossible multiplicity for species N_bad', str(cm.exception))
        self.assertIn('nearest valid multiplicities are [2, 4]', str(cm.exception))

    def test_check_multiplicity_parity_xyz_only(self):
        """Test that the parity check runs at init for a species defined by coordinates only."""
        h2o_xyz = {'symbols': ('O', 'H', 'H'), 'isotopes': (16, 1, 1),
                   'coords': ((0.0, 0.0, 0.12), (0.0, 0.76, -0.48), (0.0, -0.76, -0.48))}
        self.assertEqual(ARCSpecies(label='water', xyz=h2o_xyz, multiplicity=1,
                                    compute_thermo=False).get_number_of_electrons(), 10)
        with self.assertRaises(SpeciesError) as cm:
            ARCSpecies(label='xyz_bad', xyz=h2o_xyz, multiplicity=2, compute_thermo=False)
        self.assertIn('Impossible multiplicity for species xyz_bad', str(cm.exception))

    def test_check_multiplicity_parity_species_dict(self):
        """Test that the parity check also guards the restart (species_dict) path."""
        ethane_adjlist = '1 C u0 p0 c0 {2,S} {3,S} {4,S} {5,S}\n2 C u0 p0 c0 {1,S} {6,S} {7,S} {8,S}\n' \
                         '3 H u0 p0 c0 {1,S}\n4 H u0 p0 c0 {1,S}\n5 H u0 p0 c0 {1,S}\n6 H u0 p0 c0 {2,S}\n' \
                         '7 H u0 p0 c0 {2,S}\n8 H u0 p0 c0 {2,S}\n'
        species_dict = {'label': 'restart_spc', 'multiplicity': 1, 'charge': 0, 'mol': ethane_adjlist,
                        'is_ts': False, 'compute_thermo': False, 'number_of_rotors': 0, 'rotors_dict': {}}
        self.assertEqual(ARCSpecies(species_dict=species_dict).get_number_of_electrons(), 18)
        with self.assertRaises(SpeciesError) as cm:
            ARCSpecies(species_dict={**species_dict, 'multiplicity': 2})
        self.assertIn('Impossible multiplicity for species restart_spc', str(cm.exception))

    def test_check_multiplicity_parity_ts_with_a_stated_charge(self):
        """Test that the constructor alone refuses a TS whose multiplicity does not fit its stated charge"""
        xyz = 'C 0.0 0.0 0.0\nH 1.3 0.0 0.0\nO 2.5 0.0 0.0\nH 2.8 0.9 0.0\n' \
              'H -0.4 1.0 0.0\nH -0.4 -0.5 0.87\nH -0.4 -0.5 -0.87'
        with self.assertRaisesRegex(SpeciesError, 'Impossible multiplicity for species TS0'):
            ARCSpecies(species_dict={'label': 'TS0', 'is_ts': True, 'xyz': xyz, 'charge': 0, 'multiplicity': 1})

    def test_get_number_of_electrons(self):
        """Test the get_number_of_electrons() method (atomic number sum less the net charge)."""
        self.assertEqual(ARCSpecies(label='eth', smiles='C=C', compute_thermo=False).get_number_of_electrons(), 16)
        self.assertEqual(ARCSpecies(label='OH', smiles='[OH]', compute_thermo=False).get_number_of_electrons(), 9)
        self.assertEqual(ARCSpecies(label='water', smiles='O', compute_thermo=False).get_number_of_electrons(), 10)

        cation = ARCSpecies(label='CH4_cation', smiles='C', charge=1, multiplicity=2, compute_thermo=False)
        self.assertEqual(cation.get_number_of_electrons(), 9)
        anion = ARCSpecies(label='OH_anion', smiles='[OH-]', compute_thermo=False)
        self.assertEqual(anion.get_number_of_electrons(), 10)

        xyz_spc = ARCSpecies(label='xyz_only', is_ts=True, multiplicity=1,
                             xyz={'symbols': ('O', 'H', 'H'), 'isotopes': (16, 1, 1),
                                  'coords': ((0.0, 0.0, 0.12), (0.0, 0.76, -0.48), (0.0, -0.76, -0.48))})
        xyz_spc.mol = None
        self.assertEqual(xyz_spc.get_number_of_electrons(), 10)

        self.assertIsNone(ARCSpecies(label='TS0', is_ts=True).get_number_of_electrons())
        self.assertIsNone(ARCSpecies(label='TS1', is_ts=True, multiplicity=2).get_number_of_electrons())

        bad = ARCSpecies(label='bad_symbol', smiles='O', compute_thermo=False)
        bad.mol = None
        bad.final_xyz = {'symbols': ('O', 'Xx'), 'isotopes': (16, 1),
                         'coords': ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))}
        with self.assertRaises(SpeciesError) as cm:
            bad.get_number_of_electrons()
        self.assertIn('Could not identify atom symbol Xx of species bad_symbol', str(cm.exception))

    def test_get_number_of_electrons_does_not_generate_a_conformer(self):
        """Test that counting electrons never triggers force-field conformer generation.

        The ``mol is None`` / ``mol_list is not None`` state below is the only one in which
        ``get_xyz()`` would try to generate a conformer from within this method.
        """
        spc = ARCSpecies(label='propane', smiles='CCC', compute_thermo=False)
        spc.mol_list = spc.mol_list or [spc.mol]
        spc.mol = None
        self.assertIsNone(spc.get_number_of_electrons())
        self.assertIsNone(spc.cheap_conformer)
        self.assertEqual(spc.conformers, list())

    def test_the_nmd_record_survives_a_restart_and_is_reset_with_the_ts_checks(self):
        """Test that a TS's nmd_record is saved, restored, absent from an old dict, and cleared on a TS switch."""
        ts = ARCSpecies(label='TS0', is_ts=True, smiles='[H]')
        self.assertEqual(ts.nmd_record, dict())
        self.assertNotIn('nmd_record', ts.as_dict())
        ts.ts_checks['NMD'] = True
        record = {'mode_index': 1, 'n_modes': 12, 'freq_log_path': '/runs/TS0/freq_a1/output.out', 'forced': True}
        ts.nmd_record = dict(record)
        ts_dict = ts.as_dict()
        self.assertEqual(ts_dict['nmd_record'], record)
        self.assertEqual(ARCSpecies(species_dict=ts_dict).nmd_record, record)
        ts_dict['nmd_record'] = None
        self.assertEqual(ARCSpecies(species_dict=ts_dict).nmd_record, dict())
        del ts_dict['nmd_record']
        self.assertEqual(ARCSpecies(species_dict=ts_dict).nmd_record, dict())
        ts.populate_ts_checks()
        self.assertEqual(ts.nmd_record, dict())

    def test_the_irc_participant_mapping_survives_a_restart_and_is_reset_with_the_ts_checks(self):
        """Test that a TS's irc_participant_mapping is saved, restored, absent from an old dict, and cleared."""
        ts = ARCSpecies(label='TS0', is_ts=True, smiles='[H]')
        mapping = {'reactants': {'endpoint': 1, 'endpoint_label': 'IRC_TS0_1',
                                 'participants': [{'label': 'H', 'position': 1, 'occurrence': 1,
                                                   'atom_indices': [0]}]},
                   'products': {'endpoint': 2, 'endpoint_label': 'IRC_TS0_2',
                                'participants': [{'label': 'H', 'position': 1, 'occurrence': 1,
                                                  'atom_indices': [0]}]}}
        self.assertIsNone(ts.irc_participant_mapping)
        self.assertNotIn('irc_participant_mapping', ts.as_dict())
        ts.ts_checks['IRC'] = True
        ts.irc_participant_mapping = mapping
        ts_dict = ts.as_dict()
        self.assertEqual(ts_dict['irc_participant_mapping'], mapping)
        self.assertEqual(ARCSpecies(species_dict=ts_dict).irc_participant_mapping, mapping)
        ts_dict['irc_participant_mapping'] = 'garbage'
        self.assertIsNone(ARCSpecies(species_dict=ts_dict).irc_participant_mapping)
        del ts_dict['irc_participant_mapping']
        self.assertIsNone(ARCSpecies(species_dict=ts_dict).irc_participant_mapping)
        ts.populate_ts_checks()
        self.assertIsNone(ts.irc_participant_mapping)

    def test_the_ts_atom_map_and_its_reason_survive_a_restart_and_are_reset_with_the_ts_checks(self):
        """Test that a TS's ts_atom_map and ts_atom_map_unavailable_reason are saved, restored, absent from an old
        dict, ignored when malformed, and cleared."""
        ts = ARCSpecies(label='TS0', is_ts=True, smiles='[H]')
        ts_atom_map = {'ts_label': 'TS0', 'reactants': [1, 0], 'products': [1, 0],
                       'method': 'irc_endpoint_cgr_isomorphism', 'ts_atom_order_follows_reactants': False}
        self.assertIsNone(ts.ts_atom_map)
        self.assertIsNone(ts.ts_atom_map_unavailable_reason)
        self.assertNotIn('ts_atom_map', ts.as_dict())
        self.assertNotIn('ts_atom_map_unavailable_reason', ts.as_dict())
        ts.ts_checks['IRC'] = True
        ts.ts_atom_map = ts_atom_map
        ts_dict = ts.as_dict()
        self.assertEqual(ts_dict['ts_atom_map'], ts_atom_map)
        self.assertEqual(ARCSpecies(species_dict=ts_dict).ts_atom_map, ts_atom_map)
        ts_dict['ts_atom_map'] = 'garbage'
        self.assertIsNone(ARCSpecies(species_dict=ts_dict).ts_atom_map)
        del ts_dict['ts_atom_map']
        self.assertIsNone(ARCSpecies(species_dict=ts_dict).ts_atom_map)
        ts.ts_atom_map, ts.ts_atom_map_unavailable_reason = None, 'irc_start_geometry_differs'
        ts_dict = ts.as_dict()
        self.assertEqual(ts_dict['ts_atom_map_unavailable_reason'], 'irc_start_geometry_differs')
        self.assertEqual(ARCSpecies(species_dict=ts_dict).ts_atom_map_unavailable_reason, 'irc_start_geometry_differs')
        ts_dict['ts_atom_map_unavailable_reason'] = 7
        self.assertIsNone(ARCSpecies(species_dict=ts_dict).ts_atom_map_unavailable_reason)
        ts.ts_atom_map, ts.ts_atom_map_unavailable_reason = ts_atom_map, 'no_atom_map'
        ts.populate_ts_checks()
        self.assertIsNone(ts.ts_atom_map)
        self.assertIsNone(ts.ts_atom_map_unavailable_reason)

    def test_get_cheap_conformer_from_mol_list_only(self):
        """Test that a polyatomic species holding only a ``mol_list`` still gets a cheap conformer.

        ``is_monoatomic()``, ``is_diatomic()`` and the ``generate`` branch of ``get_xyz()`` all
        accept this state, so the polyatomic branch must accept it too rather than raise.
        """
        spc = ARCSpecies(label='propane', smiles='CCC', compute_thermo=False)
        spc.mol_list = spc.mol_list or [spc.mol]
        spc.mol = None
        xyz = spc.get_xyz(generate=True)
        self.assertIsNotNone(xyz)
        self.assertEqual(sorted(xyz['symbols']), sorted(('C', 'C', 'C') + ('H',) * 8))

        # Neither a graph nor coordinates: a warning, not an exception.
        no_structure = ARCSpecies(label='propane', smiles='CCC', compute_thermo=False)
        no_structure.mol, no_structure.mol_list = None, None
        no_structure.get_cheap_conformer()
        self.assertIsNone(no_structure.cheap_conformer)

    def test_as_dict(self):
        """Test Species.as_dict()"""
        spc_dict = self.spc3.as_dict()
        expected_dict = {'number_of_rotors': 0,
                         'multiplicity': 1,
                         'mol': {'atom_order': spc_dict['mol']['atom_order'],
                                 'atoms': spc_dict['mol']['atoms'],
                                 'multiplicity': 1, 'props': {}},
                         'label': 'methylamine',
                         'long_thermo_description': spc_dict['long_thermo_description'],
                         'bond_corrections': {'C-H': 3, 'C-N': 1, 'H-N': 2}}
        self.assertEqual(spc_dict, expected_dict)
        self.assertEqual(len(set([spc_dict['mol']['atoms'][i]['id'] for i in range(len(spc_dict['mol']['atoms']))])),
                         len(spc_dict['mol']['atoms']))
        self.assertEqual(spc_dict['mol']['atoms'][0]['radical_electrons'], 0)
        self.assertEqual(spc_dict['mol']['atoms'][0]['charge'], 0)
        self.assertEqual(spc_dict['mol']['atoms'][0]['lone_pairs'], 0)
        self.assertEqual(spc_dict['mol']['atoms'][0]['props'], {'inRing': False})
        self.assertEqual(spc_dict['mol']['atoms'][0]['element']['number'], 6)
        self.assertEqual(spc_dict['mol']['atoms'][0]['element']['isotope'], -1)
        self.assertEqual(spc_dict['mol']['atoms'][0]['atomtype'], 'Cs')

    def test_thermo_at_own_level_round_trip(self):
        """Test that thermo_at_own_level and adaptive_lot_n_heavy round-trip through as_dict/from_dict"""
        # Defaults: not serialized, restored to False / None.
        default_spc = ARCSpecies(label='ethane', smiles='CC')
        default_dict = default_spc.as_dict()
        self.assertNotIn('thermo_at_own_level', default_dict)
        self.assertNotIn('adaptive_lot_n_heavy', default_dict)
        restored_default = ARCSpecies(species_dict=default_dict)
        self.assertFalse(restored_default.thermo_at_own_level)
        self.assertIsNone(restored_default.adaptive_lot_n_heavy)

        # Non-default values: serialized and restored.
        spc = ARCSpecies(label='ethane', smiles='CC', thermo_at_own_level=True, adaptive_lot_n_heavy=8)
        spc_dict = spc.as_dict()
        self.assertTrue(spc_dict['thermo_at_own_level'])
        self.assertEqual(spc_dict['adaptive_lot_n_heavy'], 8)
        restored = ARCSpecies(species_dict=spc_dict)
        self.assertTrue(restored.thermo_at_own_level)
        self.assertEqual(restored.adaptive_lot_n_heavy, 8)

    def test_run_time_coercion(self):
        """Test that run_time is coerced to a timedelta at construction and round-trips."""
        # None stays None.
        spc_none = ARCSpecies(label='x', smiles='C')
        self.assertIsNone(spc_none.run_time)

        # A plain number is interpreted as seconds and coerced to a timedelta.
        spc = ARCSpecies(label='x', smiles='C', run_time=12.5)
        self.assertEqual(spc.run_time, datetime.timedelta(seconds=12.5))
        restored = ARCSpecies(species_dict=spc.as_dict())
        self.assertEqual(restored.run_time, datetime.timedelta(seconds=12.5))

        # An int is likewise seconds.
        self.assertEqual(ARCSpecies(label='x', smiles='C', run_time=90).run_time,
                         datetime.timedelta(seconds=90))

        # A timedelta is stored unchanged.
        td = datetime.timedelta(hours=1, seconds=5)
        self.assertEqual(ARCSpecies(label='x', smiles='C', run_time=td).run_time, td)

        # An unacceptable type raises immediately at construction.
        with self.assertRaises(SpeciesError) as cm:
            ARCSpecies(label='x', smiles='C', run_time='12.5')
        self.assertIn('run_time', str(cm.exception))
        self.assertIn('str', str(cm.exception))

        # A boolean is a caller mistake, not 1 second.
        with self.assertRaises(SpeciesError):
            ARCSpecies(label='x', smiles='C', run_time=True)

        # A non-finite number cannot be a duration.
        with self.assertRaises(SpeciesError) as cm:
            ARCSpecies(label='x', smiles='C', run_time=float('inf'))
        self.assertIn('finite', str(cm.exception))

    def test_process_run_time(self):
        """Test the process_run_time() coercion helper directly."""
        self.assertIsNone(process_run_time(None))
        self.assertEqual(process_run_time(12.5), datetime.timedelta(seconds=12.5))
        self.assertEqual(process_run_time(90), datetime.timedelta(seconds=90))
        td = datetime.timedelta(minutes=3)
        self.assertIs(process_run_time(td), td)
        with self.assertRaises(SpeciesError):
            process_run_time('12.5')
        with self.assertRaises(SpeciesError):
            process_run_time(True)
        for non_finite in [float('inf'), float('-inf'), float('nan')]:
            with self.assertRaises(SpeciesError):
                process_run_time(non_finite)

    def test_derived_stability_verdict_round_trip(self):
        """Test that a measured stability verdict and the SCF references used round-trip through a restart"""
        default_spc = ARCSpecies(label='ozone', smiles='[O-][O+]=O')
        default_dict = default_spc.as_dict()
        self.assertNotIn('derived_stability_verdict', default_dict)
        self.assertNotIn('scf_references', default_dict)
        restored_default = ARCSpecies(species_dict=default_dict)
        self.assertIsNone(restored_default.derived_stability_verdict)
        self.assertEqual(restored_default.scf_references, dict())

        spc = ARCSpecies(label='ozone', smiles='[O-][O+]=O')
        spc.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True,
                                         'negative_eigenvectors': [{'label': 'Triplet-A', 'eigenvalue': -0.0642}]}
        spc.scf_references = {'freq': 'restricted', 'sp': 'unrestricted'}
        spc_dict = spc.as_dict()
        restored = ARCSpecies(species_dict=spc_dict)
        self.assertEqual(restored.derived_stability_verdict['verdict'], 'external_instability')
        self.assertIs(restored.derived_stability_verdict['restricted'], True)
        self.assertEqual(restored.derived_stability_verdict['negative_eigenvectors'],
                         [{'label': 'Triplet-A', 'eigenvalue': -0.0642}])
        self.assertEqual(restored.scf_references, {'freq': 'restricted', 'sp': 'unrestricted'})
        self.assertIsNone(restored.number_of_radicals)

    def test_stability_sequencing_state_round_trip(self):
        """Test that the stability analysis sequencing state round-trips through a restart"""
        default_spc = ARCSpecies(label='ozone', smiles='[O-][O+]=O')
        default_dict = default_spc.as_dict()
        for key in ['stability_analysis_ran', 'stability_pending_opt_job', 'stability_reoptimized']:
            self.assertNotIn(key, default_dict)
        restored_default = ARCSpecies(species_dict=default_dict)
        self.assertFalse(restored_default.stability_analysis_ran)
        self.assertIsNone(restored_default.stability_pending_opt_job)
        self.assertFalse(restored_default.stability_reoptimized)

        spc = ARCSpecies(label='ozone', smiles='[O-][O+]=O')
        spc.stability_analysis_ran = True
        spc.stability_pending_opt_job = 'opt_a7'
        spc.stability_reoptimized = True
        restored = ARCSpecies(species_dict=spc.as_dict())
        self.assertTrue(restored.stability_analysis_ran)
        self.assertEqual(restored.stability_pending_opt_job, 'opt_a7')
        self.assertTrue(restored.stability_reoptimized)

    def test_restoring_a_ts_keeps_its_ts_check_warnings(self):
        """Test that restoring a TS whose verdicts are all None keeps its warnings, while a reset clears them"""
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=self.spc2.get_xyz(), multiplicity=2)
        warning = 'IRC not verified: IRC job irc_a1 (forward) failed: Log file could not be read; '
        ts.ts_checks['warnings'] = warning
        restored = ARCSpecies(species_dict=ts.as_dict())
        self.assertEqual(restored.ts_checks['warnings'], warning)
        self.assertTrue(all(value is None for key, value in restored.ts_checks.items() if key != 'warnings'))
        restored.populate_ts_checks()
        self.assertEqual(restored.ts_checks['warnings'], '')
        species_dict = ts.as_dict()
        species_dict['ts_checks'] = {'IRC': None}
        self.assertEqual(ARCSpecies(species_dict=species_dict).ts_checks['warnings'], '')

    def test_restoring_a_ts_keeps_its_irc_and_nmd_records(self):
        """Test that restoring a TS whose verdicts are all None keeps its IRC and NMD records, while a reset clears them"""
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=self.spc2.get_xyz(), multiplicity=2)
        nmd_record = {'mode_index': 0, 'forced': False}
        irc_participant_mapping = {'reactants': {'endpoint_label': 'IRC_TS0_1', 'participants': list()},
                                   'products': {'endpoint_label': 'IRC_TS0_2', 'participants': list()},
                                   'sides_distinguishable': True, 'atom_order_matches_ts': True}
        ts_atom_map = {'ts_label': 'TS0', 'reactants': [0, 1], 'products': [1, 0]}
        ts.nmd_record = nmd_record
        ts.irc_participant_mapping = irc_participant_mapping
        ts.ts_atom_map = ts_atom_map
        ts.ts_atom_map_unavailable_reason = 'irc_not_passed'
        restored = ARCSpecies(species_dict=ts.as_dict())
        self.assertTrue(all(value is None for key, value in restored.ts_checks.items() if key != 'warnings'))
        self.assertEqual(restored.nmd_record, nmd_record)
        self.assertEqual(restored.irc_participant_mapping, irc_participant_mapping)
        self.assertEqual(restored.ts_atom_map, ts_atom_map)
        self.assertEqual(restored.ts_atom_map_unavailable_reason, 'irc_not_passed')
        restored.populate_ts_checks()
        self.assertEqual(restored.nmd_record, dict())
        self.assertIsNone(restored.irc_participant_mapping)
        self.assertIsNone(restored.ts_atom_map)
        self.assertIsNone(restored.ts_atom_map_unavailable_reason)

    def test_deduced_state_of_a_ts(self):
        """Test which of the charge and multiplicity of a TS are recorded as not stated by the user"""
        ts_dict = {'label': 'TS0', 'is_ts': True, 'xyz': 'O 0 0 0\nH 0 0 1\nH 0 1 0'}
        both = ['charge', 'multiplicity']
        for stated, deduced_state in ((dict(), both), ({'charge': 0}, ['multiplicity']),
                                      ({'multiplicity': 1}, ['charge']), ({'charge': 0, 'multiplicity': 1}, list()),
                                      ({'charge': None, 'multiplicity': None}, both)):
            with self.subTest(stated=stated):
                self.assertEqual(ARCSpecies(**ts_dict, **stated).deduced_state, deduced_state)
                ts = ARCSpecies(species_dict={**ts_dict, **stated})
                self.assertEqual(ts.deduced_state, deduced_state)
                self.assertEqual(ts.as_dict().get('deduced_state', dict()),
                                 {name: {'charge': 0, 'multiplicity': 1}[name] for name in deduced_state})
                self.assertEqual(ts.as_dict().get('charge'), stated.get('charge'))
                self.assertEqual(ts.copy().deduced_state, deduced_state)
        with self.subTest('values that the dictionary marks as deduced'):
            ts = ARCSpecies(species_dict={**ts_dict, 'charge': 0, 'multiplicity': 1,
                                          'deduced_state': {'charge': 0, 'multiplicity': 1}})
            self.assertEqual(ts.deduced_state, both)
            ts.take_state_of_reaction(charge=None, multiplicity=None, rxn_label='A <=> B')
            self.assertEqual((ts.charge, ts.multiplicity), (0, 1))
        with self.subTest('values that differ from those that the dictionary marks as deduced'):
            ts = ARCSpecies(species_dict={**ts_dict, 'charge': 0, 'multiplicity': 3,
                                          'deduced_state': {'charge': 0, 'multiplicity': 1}})
            self.assertEqual(ts.deduced_state, ['charge'])
            self.assertEqual(ts.as_dict()['deduced_state'], {'charge': 0})
        with self.subTest('a list of names, which says nothing about values'):
            ts = ARCSpecies(species_dict={**ts_dict, 'charge': 0, 'multiplicity': 1, 'deduced_state': both})
            self.assertEqual(ts.deduced_state, list())
            self.assertNotIn('deduced_state', ts.as_dict())
        with self.subTest('an Arkane YAML file'):
            yml_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'N4H6.yml')
            self.assertEqual(ARCSpecies(label='TS0', is_ts=True, yml_path=yml_path).deduced_state, list())

    def test_a_ts_takes_each_missing_value_once(self):
        """Test that a second reaction may repeat a charge or multiplicity that a first one gave, but not change it"""
        def get_ts(**stated):
            """Get a TS with the given stated values that has the state of the reaction A <=> B"""
            ts = ARCSpecies(label='TS0', is_ts=True, xyz='O 0 0 0\nH 0 0 1\nH 0 1 0', **stated)
            ts.take_state_of_reaction(charge=0, multiplicity=1, rxn_label='A <=> B')
            return ts

        for stated, name, second_state, values in (({'multiplicity': 1}, 'charge', (2, 1), (0, 2)),
                                                   ({'charge': 0}, 'multiplicity', (0, 3), (1, 3))):
            with self.subTest(differs=name):
                ts = get_ts(**stated)
                with self.assertRaises(SpeciesError) as cm:
                    ts.take_state_of_reaction(*second_state, rxn_label='C <=> D')
                self.assertRegex(str(cm.exception), rf'TS0.*A <=> B.*{name} of {values[0]}\b.*'
                                                    rf'C <=> D.*{name} of {values[1]}\b')
                self.assertEqual((ts.charge, ts.multiplicity), (0, 1))
        with self.subTest(differs=None):
            ts = get_ts()
            ts.take_state_of_reaction(charge=0, multiplicity=1, rxn_label='C <=> D')
            self.assertEqual((ts.charge, ts.multiplicity), (0, 1))

    def test_the_dictionary_of_a_species_that_is_no_ts_has_no_deduced_state(self):
        """Test that neither ``deduced_state`` nor a charge of 0 is written for a species that is not a TS"""
        for species in (ARCSpecies(label='OH', smiles='[OH]'),
                        ARCSpecies(species_dict={'label': 'OH', 'smiles': '[OH]', 'charge': 0})):
            self.assertNotIn('deduced_state', species.as_dict())
            self.assertNotIn('charge', species.as_dict())

    def test_from_dict(self):
        """Test Species.from_dict()"""
        species_dict = self.spc2.as_dict()
        spc = ARCSpecies(species_dict=species_dict)
        self.assertEqual(spc.multiplicity, 2)
        self.assertEqual(spc.charge, 0)
        self.assertEqual(spc.label, 'OH')
        self.assertEqual(spc.mol.to_smiles(), '[OH]')
        self.assertFalse(spc.is_ts)

        species_dict = self.spc13.as_dict()
        spc = ARCSpecies(species_dict=species_dict)
        self.assertEqual(spc.multiplicity, 2)
        self.assertEqual(spc.charge, 0)
        self.assertEqual(spc.label, 'CH3CHCH3')
        self.assertEqual(spc.mol.to_smiles(), 'C[CH]C')
        self.assertFalse(spc.is_ts)

        species_dict = {
            'bond_corrections': {'C-C': 2, 'C-H': 7},
            'cheap_conformer': """C      -1.28873024    0.06292844    0.10889819
    C       0.01096161   -0.45756396   -0.39342150
    C       1.28410310    0.11324608    0.12206177
    H      -1.49844465    1.04581965   -0.32238736
    H      -1.28247249    0.14649430    1.19953628
    H      -2.09838469   -0.61664655   -0.17318515
    H       0.02736023   -1.06013834   -1.29522253
    H       2.12255117   -0.53409831   -0.15158596
    H       1.26342625    0.19628892    1.21256167
    H       1.45962973    1.10366979   -0.30725541""",
            'conf_is_isomorphic': True,
            'conformer_energies': {-310736.67239208287, -310736.6722398039},
            'conformers': ["""C       1.29970500    0.14644400    0.33188600
    C      -0.03768600   -0.16670600    0.90640300
    C      -1.27231500    0.46087300    0.35997600
    H       1.44120400    1.23441200    0.20525800
    H       2.11937800   -0.23320300    0.95927900
    H       1.43056000   -0.29786500   -0.67654600
    H      -0.13536400   -1.02567100    1.57749500
    H      -1.52797900    0.06385600   -0.64425600
    H      -2.14561400    0.28815000    1.00583400
    H      -1.15029500    1.55122700    0.23360600""",
                           """C       1.30103900    0.16393300    0.34879900
                           C      -0.04152900   -0.19847900    0.88071100
                           C      -1.28197500    0.35864300    0.27435100
                           H       1.56963800    1.21419300    0.58585100
                           H       2.09641900   -0.47262500    0.76327200
                           H       1.33590500    0.08223900   -0.75201500
                           H      -0.10685900   -0.69364300    1.85448600
                           H      -1.26682800    0.27562700   -0.82682700
                           H      -2.18634800   -0.14787200    0.64197300
                           H      -1.40179300    1.43901800    0.49754100"""],
            'conformers_before_opt': ["""C       1.29196387    0.15815210    0.32047503
    C      -0.03887789   -0.17543467    0.89494533
    C      -1.26222918    0.47039644    0.34836510
    H       1.40933232    1.23955428    0.20511486
    H       2.08593721   -0.19903577    0.98301313
    H       1.41699441   -0.31973461   -0.65525752
    H      -0.13933823   -1.05339936    1.52398873
    H      -1.51964710    0.03926484   -0.62319221
    H      -2.10441807    0.31322346    1.02876738
    H      -1.11812298    1.54852996    0.23271515""",
                                      """C       1.29310340    0.17362129    0.33579983
                                      C      -0.04076055   -0.18590306    0.88714873
                                      C      -1.27189499    0.36735010    0.26212474
                                      H       1.55592178    1.19894970    0.61091750
                                      H       2.05776887   -0.49750870    0.73805031
                                      H       1.30408843    0.08336402   -0.75426781
                                      H      -0.10304141   -0.63591124    1.87214802
                                      H      -1.23406042    0.27508450   -0.82717286
                                      H      -2.15031563   -0.17969330    0.61716567
                                      H      -1.39313889    1.42168001    0.52622776"""],
            'consider_all_diastereomers': True,
            'e_elect': -310565.27164853434,
            'final_xyz': """C       1.30187300    0.14621800    0.33152500
    C      -0.03806200   -0.16945500    0.90272000
    C      -1.27448200    0.46117100    0.35965700
    H       1.44177100    1.22731000    0.20493900
    H       2.11385600   -0.22881400    0.95955100
    H       1.43997500   -0.29695900   -0.66977600
    H      -0.13482800   -1.02046600    1.56833500
    H      -1.53677300    0.06694200   -0.63727300
    H      -2.13918500    0.29111100    1.00599100
    H      -1.15255100    1.54445900    0.23326700""",
            'force_field': 'MMFF94s',
            'initial_xyz': """C       1.29970500    0.14644400    0.33188600
    C      -0.03768600   -0.16670600    0.90640300
    C      -1.27231500    0.46087300    0.35997600
    H       1.44120400    1.23441200    0.20525800
    H       2.11937800   -0.23320300    0.95927900
    H       1.43056000   -0.29786500   -0.67654600
    H      -0.13536400   -1.02567100    1.57749500
    H      -1.52797900    0.06385600   -0.64425600
    H      -2.14561400    0.28815000    1.00583400
    H      -1.15029500    1.55122700    0.23360600""",
            'label': 'C3_2',
            'long_thermo_description': "Bond corrections: {'C-H': 7, 'C-C': 2}",
            'mol': {
                'atom_order': [-32758, -32757, -32756, -32755, -32754, -32753, -32752, -32751, -32750, -32749],
                'atoms': [
                    {'charge': 0, 'edges': {-32757: 1.0, -32755: 1.0, -32754: 1.0, -32753: 1.0},
                     'element': {'isotope': -1, 'number': 6}, 'atomtype': 'Cs',
                     'id': -32758, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}, 'radical_electrons': 0},
                    {'charge': 0, 'edges': {-32758: 1.0, -32756: 1.0, -32752: 1.0},
                     'element': {'isotope': -1, 'number': 6}, 'atomtype': 'Cs',
                     'id': -32757, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}, 'radical_electrons': 1},
                    {'charge': 0, 'edges': {-32757: 1.0, -32751: 1.0, -32750: 1.0, -32749: 1.0},
                     'element': {'isotope': -1, 'number': 6}, 'atomtype': 'Cs',
                     'id': -32756, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}, 'radical_electrons': 0},
                    {'charge': 0, 'edges': {-32758: 1.0},
                     'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                     'id': -32755, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}, 'radical_electrons': 0},
                    {'charge': 0, 'edges': {-32758: 1.0},
                     'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                     'id': -32754, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}, 'radical_electrons': 0},
                    {'charge': 0, 'edges': {-32758: 1.0},
                     'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                     'id': -32753, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}, 'radical_electrons': 0},
                    {'charge': 0, 'edges': {-32757: 1.0},
                     'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                     'id': -32752, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}, 'radical_electrons': 0},
                    {'charge': 0, 'edges': {-32756: 1.0},
                     'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                     'id': -32751, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}, 'radical_electrons': 0},
                    {'charge': 0, 'edges': {-32756: 1.0},
                     'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                     'id': -32750, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}, 'radical_electrons': 0},
                    {'charge': 0, 'edges': {-32756: 1.0},
                     'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                     'id': -32749, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}, 'radical_electrons': 0}],
                'multiplicity': 2,
                'props': {}},
        }
        spc = ARCSpecies(species_dict=species_dict)
        self.assertEqual(spc.mol.copy(deep=True).to_smiles(), 'C[CH]C')
        self.assertEqual(spc.force_field, 'MMFF94s')
        for index in [0, 1, 2]:
            self.assertEqual(spc.mol.atoms[index].element.symbol, 'C')
        for index in [3, 4, 5, 6, 7, 8, 9]:
            self.assertEqual(spc.mol.atoms[index].element.symbol, 'H')
        self.assertFalse(spc.mol.is_aromatic())

        species_dict = {'arkane_file': None, 'bond_corrections': {}, 'charge': 0,
                        'chosen_ts': 12, 'chosen_ts_list': [15, 14, 12], 'chosen_ts_method': 'gcn',
                        'compute_thermo': False, 'consider_all_diastereomers': True, 'e_elect': -310382.39770689985,
                        'final_xyz': """C       1.24308800   -0.63728100   -0.83084500
                                     C       0.47242200   -0.00167700    0.28034600
                                     C      -0.97840400   -0.32227800    0.48081000
                                     H       2.31900300   -0.72163700   -0.75942700
                                     H       0.71709200   -1.25228600   -1.54944600
                                     H       0.82531600    0.59717200   -0.81605600
                                     H       1.05269200    0.35819200    1.12279600
                                     H      -1.10906700   -1.30741000    0.95493200
                                     H      -1.47674600    0.41900300    1.11033300
                                     H      -1.51333600   -0.36069700   -0.47419600""",
                        'initial_xyz': """C       1.24048800   -0.62930500   -0.83486000
                                       C       0.47277300   -0.00261400    0.27886600
                                       C      -0.97665700   -0.32246100    0.47924600
                                       H       2.32489500   -0.72600100   -0.75707500
                                       H       0.70824900   -1.25659800   -1.55384200
                                       H       0.82237000    0.60748600   -0.81298600
                                       H       1.05824200    0.35217700    1.13233100
                                       H      -1.10589600   -1.30876200    0.96446300
                                       H      -1.48016200    0.42782200    1.10607600
                                       H      -1.51224100   -0.37064400   -0.48297200""",
                        'is_ts': True, 'label': 'TS0', 'long_thermo_description': '', 'force_field': 'MMFF94s',
                        'mol': {'atom_order': [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                                'atoms': [{'charge': 0, 'edges': {-1: 1.0}, 'radical_electrons': 0,
                                           'element': {'isotope': -1, 'number': 6}, 'atomtype': 'Cs',
                                           'id': -1, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}},
                                          {'charge': 0, 'edges': {-1: 1.0}, 'radical_electrons': 1,
                                           'element': {'isotope': -1, 'number': 6}, 'atomtype': 'Cs',
                                           'id': -1, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}},
                                          {'charge': 0, 'edges': {-1: 1.0}, 'radical_electrons': 0,
                                           'element': {'isotope': -1, 'number': 6}, 'atomtype': 'Cs',
                                           'id': -1, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}},
                                          {'charge': 0, 'edges': {-1: 1.0}, 'radical_electrons': 0,
                                           'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                                           'id': -1, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}},
                                          {'charge': 0, 'edges': {-1: 1.0}, 'radical_electrons': 0,
                                           'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                                           'id': -1, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}},
                                          {'charge': 0, 'edges': {-1: 1.0}, 'radical_electrons': 0,
                                           'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                                           'id': -1, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}},
                                          {'charge': 0, 'edges': {-1: 1.0}, 'radical_electrons': 0,
                                           'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                                           'id': -1, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}},
                                          {'charge': 0, 'edges': {-1: 1.0}, 'radical_electrons': 0,
                                           'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                                           'id': -1, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}},
                                          {'charge': 0, 'edges': {-1: 1.0}, 'radical_electrons': 0,
                                           'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                                           'id': -1, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}},
                                          {'charge': 0, 'edges': {-1: 1.0}, 'radical_electrons': 0,
                                           'element': {'isotope': -1, 'number': 1}, 'atomtype': 'H',
                                           'id': -1, 'label': '', 'lone_pairs': 0, 'props': {'inRing': False}}],
                                'multiplicity': 2, 'props': {}},
                        'multiplicity': 2, 'number_of_rotors': 2, 'opt_level': 'cbs-qb3',
                        'rotors_dict': {0: {'cont_indices': [], 'dimensions': 1, 'directed_scan': {},
                                            'directed_scan_type': 'ess',
                                            'invalidation_reason': 'Pivots participate in the TS reaction zone (code: pivTS). ',
                                            'number_of_running_jobs': 0, 'original_dihedrals': [], 'pivots': [1, 2],
                                            'scan': [4, 1, 2, 3], 'scan_path': '', 'success': False,
                                            'times_dihedral_set': 0, 'top': [1, 4, 5, 6], 'torsion': [3, 0, 1, 2],
                                            'trsh_counter': 0, 'trsh_methods': []},
                                        1: {'cont_indices': [], 'dimensions': 1, 'directed_scan': {},
                                            'directed_scan_type': 'ess', 'invalidation_reason': '',
                                            'number_of_running_jobs': 0, 'original_dihedrals': [], 'pivots': [2, 3],
                                            'scan': [1, 2, 3, 8], 'scan_path': '', 'success': None,
                                            'times_dihedral_set': 0, 'top': [3, 8, 9, 10], 'torsion': [0, 1, 2, 7],
                                            'trsh_counter': 0, 'trsh_methods': []}},
                        'run_time': 1238.0, 'rxn_index': 0,
                        'rxn_label': 'C3_1 <=> C3_2',
                        'successful_methods': ['autotst', 'autotst', 'autotst', 'autotst',
                                               'gcn', 'gcn', 'gcn', 'gcn', 'gcn', 'gcn', 'gcn', 'gcn', 'gcn', 'gcn',
                                               'kinbot', 'kinbot'],
                        'ts_checks': {'E0': False, 'IRC': False, 'e_elect': True, 'freq': True, 'NMD': True, 'warnings': ''},
                        'ts_conf_spawned': True,
                        'ts_guesses': [{'conformer_index': 0, 'energy': 455.24421061505564,
                                        'execution_time': '0:00:25.483065',
                                        'imaginary_freqs': None, 'index': 0,
                                        'initial_xyz': """C       0.06870000   -0.52310000   -0.65000000
                                                          C       1.32690000   -0.17800000    0.12310000
                                                          C      -1.61580000    0.23640000    0.43190000
                                                          H      -0.94590000   -0.88470000    0.05810000
                                                          H       0.00080000   -0.05630000   -1.65490000
                                                          H       1.36660000   -0.77570000    1.05730000
                                                          H       2.21840000   -0.40920000   -0.49590000
                                                          H       1.32650000    0.90240000    0.37660000
                                                          H      -1.31000000    1.13360000    1.01690000
                                                          H      -2.43630000    0.55470000   -0.26310000""",
                                        'method': 'autotst', 'method_direction': 'F', 'method_index': 0,
                                        'opt_xyz': """C       0.47274600   -0.76452100   -0.88459200
                                                      C       1.44656200   -0.23763200    0.09307300
                                                      C      -1.72938800    0.32911600    0.28782700
                                                      H      -1.69734300   -0.70598100    0.63266200
                                                      H      -0.10051300    0.01283500   -1.43240400
                                                      H       1.69764900   -0.96652300    0.88086600
                                                      H       2.37671100   -0.12775000   -0.50513500
                                                      H       1.24091800    0.74738900    0.54623600
                                                      H      -1.30693200    1.11824100    0.91137000
                                                      H      -2.40051000    0.59492500   -0.52990300""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:40:04.565352'},
                                       {'conformer_index': 1, 'energy': 485.01425728958566, 'execution_time': '0:00:25.483065',
                                        'imaginary_freqs': None, 'index': 1,
                                        'initial_xyz': """C       1.27140000   -0.19880000    0.27060000
                                                          C      -1.52300000    0.74650000   -0.35470000
                                                          C       0.02370000   -0.73290000   -0.41700000
                                                          H      -0.96230000   -0.12240000   -1.12430000
                                                          H       1.61070000    0.72270000   -0.24570000
                                                          H       1.04290000    0.03790000    1.33060000
                                                          H       2.07780000   -0.96010000    0.22660000
                                                          H      -1.03890000    1.73950000   -0.25260000
                                                          H      -2.20860000    0.44390000    0.46320000
                                                          H      -0.29360000   -1.67630000    0.10330000""",
                                        'method': 'autotst', 'method_direction': 'F', 'method_index': 1,
                                        'opt_xyz': """C       1.66858400   -0.47894800    0.18483000
                                                      C      -2.24898800    1.37779300   -0.16738600
                                                      C       0.19196200   -0.39189200    0.04997800
                                                      H      -0.30502700    0.59228700    0.04964900
                                                      H       2.17438800   -0.42762500   -0.80039200
                                                      H       2.07468500    0.34685900    0.78841600
                                                      H       1.98194700   -1.42970200    0.64501700
                                                      H      -2.70375200    0.74656200    0.62073400
                                                      H      -2.42994200    0.93691500   -1.16726700
                                                      H      -0.40375800   -1.27225000   -0.20358000""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:40:04.565352'},
                                       {'conformer_index': 2, 'energy': None, 'execution_time': '0:00:21.880109',
                                        'imaginary_freqs': None, 'index': 2,
                                        'initial_xyz': """C       1.71270000   -0.29390000    0.04290000
                                                          C      -1.29740000   -0.16230000   -0.10640000
                                                          C      -0.10790000    0.76300000   -0.32970000
                                                          H       1.08610000    0.51490000   -0.81510000
                                                          H       1.48670000   -1.37900000   -0.00500000
                                                          H       2.09490000    0.08260000    1.01380000
                                                          H      -2.24090000    0.38520000   -0.31090000
                                                          H      -1.29900000   -0.52400000    0.94300000
                                                          H      -1.22320000   -1.03060000   -0.79300000
                                                          H      -0.21210000    1.64410000    0.36030000""",
                                        'method': 'autotst', 'method_direction': 'R', 'method_index': 2,
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:40:30.067177'},
                                       {'conformer_index': 3, 'energy': None, 'execution_time': '0:00:21.880109',
                                        'imaginary_freqs': None, 'index': 3,
                                        'initial_xyz': """C       0.14170000    0.77420000   -0.31580000
                                                          C       1.33000000   -0.02950000    0.17580000
                                                          C      -1.64460000   -0.24370000    0.27000000
                                                          H      -0.90890000    0.81700000    0.50710000
                                                          H       0.07300000    0.86010000   -1.42040000
                                                          H       1.38540000    0.02680000    1.28260000
                                                          H       2.26370000    0.38470000   -0.25780000
                                                          H       1.22000000   -1.08930000   -0.13430000
                                                          H      -2.43100000   -0.17220000   -0.52760000
                                                          H      -1.42930000   -1.32810000    0.42060000""",
                                        'method': 'autotst', 'method_direction': 'R', 'method_index': 3,
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:40:30.067177'},
                                       {'conformer_index': 4, 'energy': None, 'execution_time': '0:00:06.423237',
                                        'imaginary_freqs': None, 'index': 4,
                                        'initial_xyz': """C      -0.50205731    0.69866323    0.68881840
                                                          C       0.86601830   -0.07523254    0.81684917
                                                          C       1.79938066   -0.06883909   -0.47658044
                                                          H      -1.20263302    0.73346782    1.43291938
                                                          H      -0.66235149    1.47553778   -0.12268760
                                                          H      -0.09058958    0.58470058    0.54704428
                                                          H       0.80732340   -0.87154227    1.32850742
                                                          H       2.17241597    0.87013972   -0.69461155
                                                          H       2.53096390   -0.75815833   -0.33109212
                                                          H       1.31342387   -0.25284114   -1.40562236""",
                                        'method': 'gcn', 'method_direction': 'F', 'method_index': None,
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:40:56.929027'},
                                       {'conformer_index': 5, 'energy': 179.82936736522242,
                                        'execution_time': '0:00:03.044867', 'imaginary_freqs': None, 'index': 5,
                                        'initial_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                          C       0.10447983   -0.01884642    1.04805517
                                                          C       0.97251391   -1.07929420    0.99123168
                                                          H      -1.48476017    1.27402782   -0.17248495
                                                          H      -0.35744023    0.41111273   -0.96343821
                                                          H      -1.22865522    0.02419715    0.87522262
                                                          H      -0.07661759    0.46040890    2.08498836
                                                          H       1.43652236   -1.30764163    0.05607589
                                                          H       1.61815691   -1.20334327    1.70499873
                                                          H       0.39542824   -1.93504274    0.76601362""",
                                        'method': 'gcn', 'method_direction': 'F', 'method_index': None,
                                        'opt_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                      C       0.10447983   -0.01884642    1.04805517
                                                      C       0.97251391   -1.07929420    0.99123168
                                                      H      -1.48476017    1.27402782   -0.17248495
                                                      H      -0.35744023    0.41111273   -0.96343821
                                                      H      -1.22865522    0.02419715    0.87522262
                                                      H      -0.07661759    0.46040890    2.08498836
                                                      H       1.43652236   -1.30764163    0.05607589
                                                      H       1.61815691   -1.20334327    1.70499873
                                                      H       0.39542824   -1.93504274    0.76601362""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:41:06.893439'},
                                       {'conformer_index': 6, 'energy': 179.8294986402616,
                                        'execution_time': '0:00:02.757137', 'imaginary_freqs': None, 'index': 6,
                                        'initial_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                          C       0.10447983   -0.01884642    1.04805517
                                                          C       0.97251391   -1.07929420    0.99123168
                                                          H      -1.48476017    1.27402782   -0.17248495
                                                          H      -0.35744023    0.41111273   -0.96343821
                                                          H      -1.22865522    0.02419715    0.87522262
                                                          H      -0.07661759    0.46040890    2.08498836
                                                          H       1.43652236   -1.30764163    0.05607589
                                                          H       1.61815691   -1.20334327    1.70499873
                                                          H       0.39542824   -1.93504274    0.76601362""",
                                        'method': 'gcn', 'method_direction': 'F', 'method_index': None,
                                        'opt_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                      C       0.10447983   -0.01884642    1.04805517
                                                      C       0.97251391   -1.07929420    0.99123168
                                                      H      -1.48476017    1.27402782   -0.17248495
                                                      H      -0.35744023    0.41111273   -0.96343821
                                                      H      -1.22865522    0.02419715    0.87522262
                                                      H      -0.07661759    0.46040890    2.08498836
                                                      H       1.43652236   -1.30764163    0.05607589
                                                      H       1.61815691   -1.20334327    1.70499873
                                                      H       0.39542824   -1.93504274    0.76601362""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:41:13.388827'},
                                       {'conformer_index': 7, 'energy': 179.8292282137554,
                                        'execution_time': '0:00:02.840379', 'imaginary_freqs': None, 'index': 7,
                                        'initial_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                          C       0.10447983   -0.01884642    1.04805517
                                                          C       0.97251391   -1.07929420    0.99123168
                                                          H      -1.48476017    1.27402782   -0.17248495
                                                          H      -0.35744023    0.41111273   -0.96343821
                                                          H      -1.22865522    0.02419715    0.87522262
                                                          H      -0.07661759    0.46040890    2.08498836
                                                          H       1.43652236   -1.30764163    0.05607589
                                                          H       1.61815691   -1.20334327    1.70499873
                                                          H       0.39542824   -1.93504274    0.76601362""",
                                        'method': 'gcn', 'method_direction': 'F', 'method_index': None,
                                        'opt_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                      C       0.10447983   -0.01884642    1.04805517
                                                      C       0.97251391   -1.07929420    0.99123168
                                                      H      -1.48476017    1.27402782   -0.17248495
                                                      H      -0.35744023    0.41111273   -0.96343821
                                                      H      -1.22865522    0.02419715    0.87522262
                                                      H      -0.07661759    0.46040890    2.08498836
                                                      H       1.43652236   -1.30764163    0.05607589
                                                      H       1.61815691   -1.20334327    1.70499873
                                                      H       0.39542824   -1.93504274    0.76601362""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:41:19.049270'},
                                       {'conformer_index': 8, 'energy': 179.82915207423503,
                                        'execution_time': '0:00:03.363040', 'imaginary_freqs': None, 'index': 8,
                                        'initial_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                          C       0.10447983   -0.01884642    1.04805517
                                                          C       0.97251391   -1.07929420    0.99123168
                                                          H      -1.48476017    1.27402782   -0.17248495
                                                          H      -0.35744023    0.41111273   -0.96343821
                                                          H      -1.22865522    0.02419715    0.87522262
                                                          H      -0.07661759    0.46040890    2.08498836
                                                          H       1.43652236   -1.30764163    0.05607589
                                                          H       1.61815691   -1.20334327    1.70499873
                                                          H       0.39542824   -1.93504274    0.76601362""",
                                        'method': 'gcn', 'method_direction': 'F', 'method_index': None,
                                        'opt_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                      C       0.10447983   -0.01884642    1.04805517
                                                      C       0.97251391   -1.07929420    0.99123168
                                                      H      -1.48476017    1.27402782   -0.17248495
                                                      H      -0.35744023    0.41111273   -0.96343821
                                                      H      -1.22865522    0.02419715    0.87522262
                                                      H      -0.07661759    0.46040890    2.08498836
                                                      H       1.43652236   -1.30764163    0.05607589
                                                      H       1.61815691   -1.20334327    1.70499873
                                                      H       0.39542824   -1.93504274    0.76601362""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:41:24.792257'},
                                       {'conformer_index': 9, 'energy': 179.82950651680585,
                                        'execution_time': '0:00:03.128026', 'imaginary_freqs': None, 'index': 9,
                                        'initial_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                          C       0.10447983   -0.01884642    1.04805517
                                                          C       0.97251391   -1.07929420    0.99123168
                                                          H      -1.48476017    1.27402782   -0.17248495
                                                          H      -0.35744023    0.41111273   -0.96343821
                                                          H      -1.22865522    0.02419715    0.87522262
                                                          H      -0.07661759    0.46040890    2.08498836
                                                          H       1.43652236   -1.30764163    0.05607589
                                                          H       1.61815691   -1.20334327    1.70499873
                                                          H       0.39542824   -1.93504274    0.76601362""",
                                        'method': 'gcn', 'method_direction': 'F', 'method_index': None,
                                        'opt_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                      C       0.10447983   -0.01884642    1.04805517
                                                      C       0.97251391   -1.07929420    0.99123168
                                                      H      -1.48476017    1.27402782   -0.17248495
                                                      H      -0.35744023    0.41111273   -0.96343821
                                                      H      -1.22865522    0.02419715    0.87522262
                                                      H      -0.07661759    0.46040890    2.08498836
                                                      H       1.43652236   -1.30764163    0.05607589
                                                      H       1.61815691   -1.20334327    1.70499873
                                                      H       0.39542824   -1.93504274    0.76601362""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:41:31.062516'},
                                       {'conformer_index': 10, 'energy': 179.82957740523852,
                                        'execution_time': '0:00:02.815705', 'imaginary_freqs': None, 'index': 10,
                                        'initial_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                          C       0.10447983   -0.01884642    1.04805517
                                                          C       0.97251391   -1.07929420    0.99123168
                                                          H      -1.48476017    1.27402782   -0.17248495
                                                          H      -0.35744023    0.41111273   -0.96343821
                                                          H      -1.22865522    0.02419715    0.87522262
                                                          H      -0.07661759    0.46040890    2.08498836
                                                          H       1.43652236   -1.30764163    0.05607589
                                                          H       1.61815691   -1.20334327    1.70499873
                                                          H       0.39542824   -1.93504274    0.76601362""",
                                        'method': 'gcn', 'method_direction': 'F', 'method_index': None,
                                        'opt_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                      C       0.10447983   -0.01884642    1.04805517
                                                      C       0.97251391   -1.07929420    0.99123168
                                                      H      -1.48476017    1.27402782   -0.17248495
                                                      H      -0.35744023    0.41111273   -0.96343821
                                                      H      -1.22865522    0.02419715    0.87522262
                                                      H      -0.07661759    0.46040890    2.08498836
                                                      H       1.43652236   -1.30764163    0.05607589
                                                      H       1.61815691   -1.20334327    1.70499873
                                                      H       0.39542824   -1.93504274    0.76601362""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:41:37.126828'},
                                       {'conformer_index': 11, 'energy': 179.8292675963021,
                                        'execution_time': '0:00:03.054725', 'imaginary_freqs': None, 'index': 11,
                                        'initial_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                          C       0.10447983   -0.01884642    1.04805517
                                                          C       0.97251391   -1.07929420    0.99123168
                                                          H      -1.48476017    1.27402782   -0.17248495
                                                          H      -0.35744023    0.41111273   -0.96343821
                                                          H      -1.22865522    0.02419715    0.87522262
                                                          H      -0.07661759    0.46040890    2.08498836
                                                          H       1.43652236   -1.30764163    0.05607589
                                                          H       1.61815691   -1.20334327    1.70499873
                                                          H       0.39542824   -1.93504274    0.76601362""",
                                        'method': 'gcn', 'method_direction': 'F', 'method_index': None,
                                        'opt_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                      C       0.10447983   -0.01884642    1.04805517
                                                      C       0.97251391   -1.07929420    0.99123168
                                                      H      -1.48476017    1.27402782   -0.17248495
                                                      H      -0.35744023    0.41111273   -0.96343821
                                                      H      -1.22865522    0.02419715    0.87522262
                                                      H      -0.07661759    0.46040890    2.08498836
                                                      H       1.43652236   -1.30764163    0.05607589
                                                      H       1.61815691   -1.20334327    1.70499873
                                                      H       0.39542824   -1.93504274    0.76601362""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:41:42.887084'},
                                       {'conformer_index': 12, 'energy': 179.82911269180477,
                                        'execution_time': '0:00:03.280951', 'imaginary_freqs': [-1927.8631], 'index': 12,
                                        'initial_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                          C       0.10447983   -0.01884642    1.04805517
                                                          C       0.97251391   -1.07929420    0.99123168
                                                          H      -1.48476017    1.27402782   -0.17248495
                                                          H      -0.35744023    0.41111273   -0.96343821
                                                          H      -1.22865522    0.02419715    0.87522262
                                                          H      -0.07661759    0.46040890    2.08498836
                                                          H       1.43652236   -1.30764163    0.05607589
                                                          H       1.61815691   -1.20334327    1.70499873
                                                          H       0.39542824   -1.93504274    0.76601362""",
                                        'method': 'gcn', 'method_direction': 'F', 'method_index': None,
                                        'opt_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                      C       0.10447983   -0.01884642    1.04805517
                                                      C       0.97251391   -1.07929420    0.99123168
                                                      H      -1.48476017    1.27402782   -0.17248495
                                                      H      -0.35744023    0.41111273   -0.96343821
                                                      H      -1.22865522    0.02419715    0.87522262
                                                      H      -0.07661759    0.46040890    2.08498836
                                                      H       1.43652236   -1.30764163    0.05607589
                                                      H       1.61815691   -1.20334327    1.70499873
                                                      H       0.39542824   -1.93504274    0.76601362""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:41:48.895399'},
                                       {'conformer_index': 13, 'energy': 179.82924134132918,
                                        'execution_time': '0:00:02.906303', 'imaginary_freqs': None, 'index': 13,
                                        'initial_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                          C       0.10447983   -0.01884642    1.04805517
                                                          C       0.97251391   -1.07929420    0.99123168
                                                          H      -1.48476017    1.27402782   -0.17248495
                                                          H      -0.35744023    0.41111273   -0.96343821
                                                          H      -1.22865522    0.02419715    0.87522262
                                                          H      -0.07661759    0.46040890    2.08498836
                                                          H       1.43652236   -1.30764163    0.05607589
                                                          H       1.61815691   -1.20334327    1.70499873
                                                          H       0.39542824   -1.93504274    0.76601362""",
                                        'method': 'gcn', 'method_direction': 'F', 'method_index': None,
                                        'opt_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                      C       0.10447983   -0.01884642    1.04805517
                                                      C       0.97251391   -1.07929420    0.99123168
                                                      H      -1.48476017    1.27402782   -0.17248495
                                                      H      -0.35744023    0.41111273   -0.96343821
                                                      H      -1.22865522    0.02419715    0.87522262
                                                      H      -0.07661759    0.46040890    2.08498836
                                                      H       1.43652236   -1.30764163    0.05607589
                                                      H       1.61815691   -1.20334327    1.70499873
                                                      H       0.39542824   -1.93504274    0.76601362""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:41:55.030683'},
                                       {'conformer_index': 14, 'energy': 16.056782611296512,
                                        'execution_time': '0:00:00.009075', 'imaginary_freqs': [-76.0137], 'index': 14,
                                        'initial_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                          C       0.10447983   -0.01884642    1.04805517
                                                          C       0.97251391   -1.07929420    0.99123168
                                                          H      -1.48476017    1.27402782   -0.17248495
                                                          H      -0.35744023    0.41111273   -0.96343821
                                                          H      -1.22865522    0.02419715    0.87522262
                                                          H      -0.07661759    0.46040890    2.08498836
                                                          H       1.43652236   -1.30764163    0.05607589
                                                          H       1.61815691   -1.20334327    1.70499873
                                                          H       0.39542824   -1.93504274    0.76601362""",
                                        'method': 'kinbot', 'method_direction': 'F', 'method_index': 0,
                                        'opt_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                      C       0.10447983   -0.01884642    1.04805517
                                                      C       0.97251391   -1.07929420    0.99123168
                                                      H      -1.48476017    1.27402782   -0.17248495
                                                      H      -0.35744023    0.41111273   -0.96343821
                                                      H      -1.22865522    0.02419715    0.87522262
                                                      H      -0.07661759    0.46040890    2.08498836
                                                      H       1.43652236   -1.30764163    0.05607589
                                                      H       1.61815691   -1.20334327    1.70499873
                                                      H       0.39542824   -1.93504274    0.76601362""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:42:00.994920'},
                                       {'conformer_index': 15, 'energy': 0.0,
                                        'execution_time': '0:00:00.008971', 'imaginary_freqs': [-117.6316], 'index': 15,
                                        'initial_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                          C       0.10447983   -0.01884642    1.04805517
                                                          C       0.97251391   -1.07929420    0.99123168
                                                          H      -1.48476017    1.27402782   -0.17248495
                                                          H      -0.35744023    0.41111273   -0.96343821
                                                          H      -1.22865522    0.02419715    0.87522262
                                                          H      -0.07661759    0.46040890    2.08498836
                                                          H       1.43652236   -1.30764163    0.05607589
                                                          H       1.61815691   -1.20334327    1.70499873
                                                          H       0.39542824   -1.93504274    0.76601362""",
                                        'method': 'kinbot', 'method_direction': 'R', 'method_index': 1,
                                        'opt_xyz': """C      -0.79042125    0.52490389   -0.05857688
                                                      C       0.10447983   -0.01884642    1.04805517
                                                      C       0.97251391   -1.07929420    0.99123168
                                                      H      -1.48476017    1.27402782   -0.17248495
                                                      H      -0.35744023    0.41111273   -0.96343821
                                                      H      -1.22865522    0.02419715    0.87522262
                                                      H      -0.07661759    0.46040890    2.08498836
                                                      H       1.43652236   -1.30764163    0.05607589
                                                      H       1.61815691   -1.20334327    1.70499873
                                                      H       0.39542824   -1.93504274    0.76601362""",
                                        'success': True, 'successful_irc': None, 'successful_normal_mode': None,
                                        't0': '2021-08-22T07:42:01.052311'}],
                        'ts_guesses_exhausted': False, 'ts_number': 0,
                        'ts_report': 'TS method summary for TS0 in C3_1 <=> C3_2:\n'
                                     'Methods that successfully generated a TS guess:\n'
                                     'autotst,autotst,autotst,autotst,gcn,gcn,gcn,gcn,gcn,gcn,gcn,gcn,gcn,gcn,kinbot,kinbot,\n'
                                     'The method that generated the best TS guess and its output used '
                                     'for the optimization: gcn\n',
                        'tsg_spawned': True, 'unsuccessful_methods': []}
        spc = ARCSpecies(species_dict=species_dict)
        self.assertTrue(spc.is_ts)

    def test_from_dict_reconciles_spin_ambiguous_multiplicity(self):
        """from_dict() must reconcile a SMILES-perceived mol to the declared multiplicity, so a
        singlet carbene [CH2] (multiplicity 1) becomes u0 p1 rather than the perceived triplet u2.
        Without this, graph-based logic (RMG family determination) sees a triplet and fails to
        classify the reaction (see BENCHMARK_ERRORS.md reaction_01)."""
        singlet = ARCSpecies(species_dict={'label': 'R2', 'smiles': '[CH2]', 'multiplicity': 1})
        self.assertEqual(singlet.multiplicity, 1)
        self.assertEqual(singlet.mol.multiplicity, 1)
        self.assertIn('C u0 p1', singlet.mol.to_adjacency_list())
        # The triplet carbene and ordinary spin-ambiguous species must be untouched.
        triplet = ARCSpecies(species_dict={'label': 'T', 'smiles': '[CH2]', 'multiplicity': 3})
        self.assertEqual(triplet.mol.multiplicity, 3)
        o2 = ARCSpecies(species_dict={'label': 'O2', 'smiles': '[O][O]', 'multiplicity': 3})
        self.assertEqual(o2.mol.multiplicity, 3)

    def test_from_dict_gives_the_structure_of_the_stated_multiplicity(self):
        """Test that a species read from a dictionary has the structure that the same keywords give"""
        singlet_adjlist = '1 C u0 p1 c0 {2,S} {3,S}\n2 H u0 p0 c0 {1,S}\n3 H u0 p0 c0 {1,S}'
        xyz = 'C 0.0 0.0 0.173\nH 0.0 0.862 -0.518\nH 0.0 -0.862 -0.518'
        for keywords, multiplicity in (({'smiles': '[CH2]', 'multiplicity': 1}, 1),
                                       ({'smiles': '[O]', 'multiplicity': 1}, 1),
                                       ({'smiles': '[NH]', 'multiplicity': 1}, 1),
                                       ({'inchi': 'InChI=1S/CH2/h1H2', 'multiplicity': 1}, 1),
                                       ({'smiles': '[CH2]', 'multiplicity': 1, 'xyz': xyz}, 1),
                                       ({'adjlist': singlet_adjlist, 'multiplicity': 1}, 1),
                                       ({'smiles': '[CH2]', 'multiplicity': 3}, 3),
                                       ({'smiles': '[CH2]'}, 3),
                                       ({'smiles': '[O][O]', 'multiplicity': 1}, 3),
                                       ({'smiles': '[CH2]', 'multiplicity': 1, 'number_of_radicals': 2}, 3)):
            with self.subTest(**keywords):
                spc = ARCSpecies(species_dict={'label': 'A', **keywords})
                self.assertEqual((spc.mol.multiplicity, spc.mol_list[0].multiplicity), (multiplicity, multiplicity))
                self.assertTrue(spc.mol.is_isomorphic(ARCSpecies(label='A', **keywords).mol))
                self.assertEqual(spc.copy().mol.multiplicity, multiplicity)

    def test_from_dict_keeps_a_saved_structure_and_that_of_a_ts(self):
        """Test that a stated multiplicity changes neither a structure under the 'mol' key nor that of a TS"""
        saved_dict = {**ARCSpecies(label='A', smiles='[CH2]').as_dict(), 'smiles': '[CH2]', 'multiplicity': 1}
        ts_dict = {'label': 'TS0', 'is_ts': True, 'smiles': '[CH2]', 'multiplicity': 1}
        for name, species_dict in (('saved', saved_dict), ('TS', ts_dict)):
            with self.subTest(name):
                self.assertEqual(ARCSpecies(species_dict=species_dict).mol.multiplicity, 3)

    def test_from_dict_takes_the_charge_of_the_structure(self):
        """Test that a species read from a dictionary with no charge has the net charge of its structure"""
        xyz = 'O 0.0 0.0 0.0\nH 0.0 0.0 0.96'
        for keywords, charge, multiplicity in (({'smiles': '[O-][O-]'}, -2, 1),
                                               ({'smiles': '[NH3+]CC[NH3+]'}, 2, 1),
                                               ({'smiles': '[OH-]'}, -1, 1),
                                               ({'smiles': '[OH-]', 'xyz': xyz}, -1, 1),
                                               ({'smiles': '[O-][O-]', 'charge': -2}, -2, 1),
                                               ({'smiles': '[NH3+]CC(=O)[O-]'}, 0, 1),
                                               ({'smiles': 'C'}, 0, 1),
                                               ({'xyz': xyz}, 0, 2),
                                               ({'smiles': '[OH-]', 'charge': None}, -1, 1),
                                               ({'smiles': '[OH-]', 'charge': None, 'xyz': xyz}, -1, 1)):
            with self.subTest(**keywords):
                spc = ARCSpecies(species_dict={'label': 'A', **keywords})
                for species in (spc, spc.copy()):
                    self.assertEqual((species.charge, species.multiplicity), (charge, multiplicity))

    def test_from_dict_keeps_the_charge_of_a_saved_structure_and_of_a_ts(self):
        """Test that a missing charge is 0 beside a 'mol' key and for a TS, and that an empty one is not"""
        saved_dict = ARCSpecies(label='A', smiles='[O-][O-]').as_dict()
        self.assertEqual(saved_dict.pop('charge'), -2)
        ts_dict = {'label': 'TS0', 'is_ts': True, 'smiles': '[O-][O-]'}
        for name, species_dict in (('saved', saved_dict), ('TS', ts_dict)):
            with self.subTest(name, charge='missing'):
                spc = ARCSpecies(species_dict=species_dict)
                self.assertEqual(spc.charge, 0)
                self.assertEqual('charge' in spc.deduced_state, spc.is_ts)
            with self.subTest(name, charge='empty'):
                self.assertEqual(ARCSpecies(species_dict={**species_dict, 'charge': None}).charge, -2)

    def test_label_atoms(self):
        """Test the label_atoms method"""
        spc_copy = self.spc6.copy()
        spc_copy.label_atoms()
        for index, atom in enumerate(spc_copy.mol.atoms):
            self.assertEqual(str(index), atom.label)

    def test_as_dict_saves_only_user_statmech_values(self):
        """A user-given external symmetry or optical isomer count is saved, one adopted from Arkane is not."""
        spc = ARCSpecies(label='NH3', smiles='N', external_symmetry=3)
        spc.optical_isomers = 1
        spc.statmech_derived.add('optical_isomers')
        species_dict = spc.as_dict()
        self.assertEqual(species_dict['external_symmetry'], 3)
        self.assertNotIn('optical_isomers', species_dict)
        self.assertNotIn('statmech_derived', species_dict)
        restarted = ARCSpecies(species_dict=species_dict)
        self.assertEqual(restarted.external_symmetry, 3)
        self.assertIsNone(restarted.optical_isomers)
        self.assertEqual(restarted.statmech_derived, set())
        spc_copy = spc.copy()
        self.assertEqual(spc_copy.external_symmetry, 3)
        self.assertIsNone(spc_copy.optical_isomers)

    def test_yml_statmech_values_are_derived(self):
        """Values read from an Arkane YAML file are recorded as derived and are not saved by as_dict()."""
        n4h6 = ARCSpecies(yml_path=os.path.join(ARC_TESTING_PATH, 'yml_testing', 'N4H6.yml'))
        self.assertEqual(n4h6.external_symmetry, 2)
        self.assertEqual(n4h6.optical_isomers, 2)
        self.assertEqual(n4h6.statmech_derived, {'external_symmetry', 'optical_isomers'})
        species_dict = n4h6.as_dict()
        self.assertNotIn('external_symmetry', species_dict)
        self.assertNotIn('optical_isomers', species_dict)

    def test_yml_keeps_a_user_statmech_value(self):
        """A value the user gives together with a yml_path is kept, and a differing YAML value is warned about."""
        with self.assertLogs('arc', level='WARNING') as cm:
            n4h6 = ARCSpecies(yml_path=os.path.join(ARC_TESTING_PATH, 'yml_testing', 'N4H6.yml'), external_symmetry=1)
        self.assertEqual(len([line for line in cm.output if 'external_symmetry of 1' in line]), 1)
        self.assertEqual(n4h6.external_symmetry, 1)
        self.assertEqual(n4h6.optical_isomers, 2)
        self.assertEqual(n4h6.statmech_derived, {'optical_isomers'})

    def test_yml_external_symmetry_is_read_from_the_external_rotor_only(self):
        """A hindered rotor's symmetry in an Arkane YAML file is never taken as the external symmetry."""
        yml_dir = tempfile.mkdtemp(prefix='test_yml_symmetry_')
        self.addCleanup(shutil.rmtree, yml_dir, ignore_errors=True)
        content = read_yaml_file(os.path.join(ARC_TESTING_PATH, 'yml_testing', 'HNNO+NH3O=H2NO+NH2NO', 'HNNO.yml'))
        content['conformer']['modes'] = [mode for mode in content['conformer']['modes']
                                         if mode['class'] != 'NonlinearRotor']
        self.assertIn('HinderedRotor', [mode['class'] for mode in content['conformer']['modes']])
        yml_path = os.path.join(yml_dir, 'HNNO.yml')
        save_yaml_file(path=yml_path, content=content)
        hnno = ARCSpecies(yml_path=yml_path)
        self.assertIsNone(hnno.external_symmetry)
        self.assertEqual(hnno.statmech_derived, {'optical_isomers'})

    def test_copy(self):
        """Test the copy() method."""
        spc_copy = self.spc6.copy()
        self.assertIsNot(self.spc6, spc_copy)
        self.assertEqual(len(self.spc6.mol.get_all_edges()), len(spc_copy.mol.get_all_edges()))
        self.assertEqual(spc_copy.multiplicity, self.spc6.multiplicity)
        self.assertEqual(spc_copy.get_xyz()['symbols'], self.spc6.get_xyz()['symbols'])
        self.assertNotEqual(spc_copy.mol.atoms[0].id, self.spc6.mol.atoms[0].id)
        self.assertEqual(spc_copy.mol.to_smiles(), self.spc6.mol.to_smiles())

        adj_list = """multiplicity 2
                      1  *3 O u0 p2 c0 {2,S} {4,S}
                      2  *4 O u1 p2 c0 {1,S}
                      3  *1 N u0 p1 c0 {4,S} {9,S} {10,S}
                      4  *2 C u0 p0 c0 {1,S} {3,S} {5,S} {7,S}
                      5     C u0 p0 c0 {4,S} {6,D} {8,S}
                      6     C u0 p0 c0 {5,D} {11,S} {12,S}
                      7     H u0 p0 c0 {4,S}
                      8     H u0 p0 c0 {5,S}
                      9     H u0 p0 c0 {3,S}
                      10 *5 H u0 p0 c0 {3,S}
                      11    H u0 p0 c0 {6,S}
                      12    H u0 p0 c0 {6,S}"""
        spc_1 = ARCSpecies(label='labeled_mol', adjlist=adj_list)
        spc_1_copy = spc_1.copy()
        self.assertIsNot(spc_1, spc_1_copy)
        self.assertEqual(len(spc_1.mol.get_all_edges()), len(spc_1_copy.mol.get_all_edges()))
        self.assertEqual(spc_1_copy.multiplicity, spc_1.multiplicity)
        self.assertEqual(spc_1_copy.get_xyz()['symbols'], spc_1.get_xyz()['symbols'])
        self.assertEqual(spc_1_copy.mol.to_smiles(), spc_1.mol.to_smiles())
        atom_labels = [atom.label for atom in spc_1_copy.mol.atoms]

    def test_copy_preserves_the_declared_lewis_structure(self):
        """Test that copy() does not replace a declared graph with a charge-separated perception of the coordinates."""
        isoxazole_xyz = """C      -1.09437451   -0.03845088    0.00235099
                           C       0.00327326    0.77917425   -0.06526477
                           C       1.08963190   -0.10993209    0.01007451
                           N       0.69216257   -1.38022824    0.11616468
                           O      -0.69387336   -1.33034168    0.11088427
                           H      -2.16236830    0.11977522   -0.01175166
                           H       0.01690055    1.85420986   -0.15530407
                           H       2.14864790    0.10579356   -0.00715396"""
        zwitterion_adjlist = """1 C u0 p0 c0 {2,S} {5,D} {6,S}
                                2 C u0 p0 c0 {1,S} {3,D} {7,S}
                                3 C u0 p0 c0 {2,D} {4,S} {8,S}
                                4 N u0 p2 c-1 {3,S} {5,S}
                                5 O u0 p1 c+1 {1,D} {4,S}
                                6 H u0 p0 c0 {1,S}
                                7 H u0 p0 c0 {2,S}
                                8 H u0 p0 c0 {3,S}"""
        spc = ARCSpecies(label='isoxazole', smiles='c1ccno1')
        spc.final_xyz = str_to_xyz(isoxazole_xyz)
        self.assertEqual(spc.mol.copy(deep=True).to_smiles(), 'c1ccno1')
        with unittest.mock.patch('arc.species.species.perceive_molecule_from_xyz',
                                 side_effect=lambda *args, **kwargs: Molecule().from_adjacency_list(
                                     zwitterion_adjlist, raise_atomtype_exception=False,
                                     raise_charge_exception=False)) as perceive:
            spc_copy = spc.copy()
        perceive.assert_not_called()
        self.assertEqual(spc_copy.mol.copy(deep=True).to_smiles(), 'c1ccno1')
        self.assertTrue(check_isomorphism(spc.mol, spc_copy.mol))
        self.assertEqual([atom.charge for atom in spc_copy.mol.atoms], [0] * 8)

    def test_copy_preserves_the_declared_connectivity(self):
        """
        Test that copy() does not replace a declared graph with a differently bonded perception of the coordinates.

        The injected ring closure stands in for the one measured in benchmark reaction_018, where a 1.476 A
        contact in the product geometry closed a fourth ring. It is not a claim about butadiene: the C1...C4
        distance of the s-trans geometry below is ~3.7 A, and no perception closes that ring.
        """
        butadiene_xyz = """C      -1.81799082   -0.22530589   -0.06165892
                           C      -0.60325740    0.30083878   -0.25569759
                           C       0.60325739   -0.30083877    0.25569760
                           C       1.81799082    0.22530592    0.06165897
                           H      -1.96812252   -1.14370732    0.49678746
                           H      -2.69975248    0.26231344   -0.46539902
                           H      -0.51116237    1.22426578   -0.82376453
                           H       0.51116237   -1.22426580    0.82376450
                           H       2.69975247   -0.26231341    0.46539906
                           H       1.96812251    1.14370738   -0.49678738"""
        cyclobutene_adjlist = """1  C u0 p0 c0 {2,S} {4,S} {5,S} {6,S}
                                 2  C u0 p0 c0 {1,S} {3,D} {7,S}
                                 3  C u0 p0 c0 {2,D} {4,S} {8,S}
                                 4  C u0 p0 c0 {1,S} {3,S} {9,S} {10,S}
                                 5  H u0 p0 c0 {1,S}
                                 6  H u0 p0 c0 {1,S}
                                 7  H u0 p0 c0 {2,S}
                                 8  H u0 p0 c0 {3,S}
                                 9  H u0 p0 c0 {4,S}
                                 10 H u0 p0 c0 {4,S}"""
        spc = ARCSpecies(label='butadiene', smiles='C=CC=C')
        spc.final_xyz = str_to_xyz(butadiene_xyz)
        self.assertEqual(len(spc.mol.get_all_edges()), 9)
        with unittest.mock.patch('arc.species.species.perceive_molecule_from_xyz',
                                 side_effect=lambda *args, **kwargs: Molecule().from_adjacency_list(
                                     cyclobutene_adjlist, raise_atomtype_exception=False,
                                     raise_charge_exception=False)) as perceive:
            spc_copy = spc.copy()
        perceive.assert_not_called()
        self.assertEqual(len(spc_copy.mol.get_all_edges()), 9)
        self.assertEqual(spc_copy.mol.copy(deep=True).to_smiles(), 'C=CC=C')
        self.assertTrue(check_isomorphism(spc.mol, spc_copy.mol))

    def test_from_dict_perceives_the_graph_of_a_user_specified_structure(self):
        """Test that from_dict() still perceives the graph when the structure is given as SMILES alongside xyz."""
        scrambled_ethanol_xyz = """H      -1.42607526    0.68990357   -0.87225712
                                   C      -0.98261300   -0.04502183    0.00436374
                                   H      -1.39610270   -1.05737434   -0.02205278
                                   H      -1.28565463    0.40890627    0.94943929
                                   C       0.54008765    0.06694671   -0.10188014
                                   H       0.85567615   -0.38455771   -1.04688865
                                   H       0.95870245   -0.46330826    0.75955514
                                   O       0.96361397    1.42484824   -0.03556676
                                   H       1.91807512    1.45143902   -0.11029272"""
        species_dict = {'label': 'ethanol', 'smiles': 'CCO', 'multiplicity': 1,
                        'xyz': scrambled_ethanol_xyz}
        spc = ARCSpecies(species_dict=species_dict)
        self.assertEqual([atom.element.symbol for atom in spc.mol.atoms],
                         list(spc.get_xyz()['symbols']))
        self.assertTrue(check_isomorphism(spc.mol, Molecule(smiles='CCO')))

    def test_from_dict_perceives_the_graph_without_a_declared_structure(self):
        """Test that from_dict() still perceives the graph when only coordinates are given."""
        species_dict = {'label': 'ethanol', 'multiplicity': 1,
                        'xyz': """C      -0.97459464    0.29181710    0.10303882
                                  C       0.39565894   -0.35143697    0.10221676
                                  O       0.30253309   -1.63748590   -0.49196889
                                  H      -1.68942501   -0.24618907   -0.51173648
                                  H      -0.93861751    1.30890182   -0.28407958
                                  H      -1.35943743    0.34098805    1.12546267
                                  H       0.76858330   -0.46867535    1.12508303
                                  H       1.10530896    0.26674355   -0.44244914
                                  H       1.19023282   -2.03119348   -0.44235175"""}
        spc = ARCSpecies(species_dict=species_dict)
        self.assertTrue(check_isomorphism(spc.mol, Molecule(smiles='CCO')))

    def test_is_water(self):
        """Test the ARCSpecies.is_water() method."""
        water = self.water
        self.assertTrue(water.is_water())
        methane_species = ARCSpecies(label='methane', smiles='C')
        self.assertFalse(methane_species.is_water())
        ethanol = self.ethanol
        self.assertFalse(ethanol.is_water())

    def test_mol_dict_repr_round_trip(self):
        """Test that a Molecule object survives the as_dict() and from_dict() round trip with emphasis on atom IDs."""
        mol = Molecule(smiles='NCC')
        mol.assign_atom_ids()
        original_symbols = [atom.element.symbol for atom in mol.atoms]
        original_ids = [atom.id for atom in mol.atoms]
        original_adjlist = mol.to_adjacency_list()
        spc = ARCSpecies(label='EA', mol=mol)
        species_dict = spc.as_dict()
        new_spc = ARCSpecies(species_dict=species_dict)
        new_symbols = [atom.element.symbol for atom in new_spc.mol.atoms]
        new_ids = [atom.id for atom in new_spc.mol.atoms]
        new_adjlist = new_spc.mol.to_adjacency_list()
        self.assertEqual(original_symbols, new_symbols)
        self.assertEqual(original_ids, new_ids)
        self.assertEqual(original_adjlist, new_adjlist)

    def test_determine_rotor_type(self):
        """Test that we correctly determine whether a rotor is FreeRotor or HinderedRotor"""
        free_path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'CH3C(O)O_FreeRotor.out')
        hindered_path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'H2O2.out')
        self.assertEqual(determine_rotor_type(free_path), 'FreeRotor')
        self.assertEqual(determine_rotor_type(hindered_path), 'HinderedRotor')

    def test_rotor_symmetry(self):
        """Test that ARC automatically determines a correct rotor symmetry"""
        path1 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'OOC1CCOCO1.out')  # symmetry = 1; min at -10 o
        path2 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'H2O2.out')  # symmetry = 1
        path3 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'N2O3.out')  # symmetry = 2
        path4 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'sBuOH.out')  # symmetry = 3
        path5 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'CH3C(O)O_FreeRotor.out')  # symmetry = 6

        sym1, e1, _ = determine_rotor_symmetry(label='label', pivots=[3, 4], rotor_path=path1)
        sym2, e2, _ = determine_rotor_symmetry(label='label', pivots=[3, 4], rotor_path=path2)
        sym3, e3, n3 = determine_rotor_symmetry(label='label', pivots=[3, 4], rotor_path=path3, return_num_wells=True)
        sym4, e4, _ = determine_rotor_symmetry(label='label', pivots=[3, 4], rotor_path=path4)
        sym5, e5, n5 = determine_rotor_symmetry(label='label', pivots=[3, 4], rotor_path=path5, return_num_wells=True)

        self.assertEqual(sym1, 1)
        self.assertAlmostEqual(e1, 20.87723711)
        self.assertEqual(sym2, 1)
        self.assertAlmostEqual(e2, 35.40014232)
        self.assertEqual(sym3, 2)
        self.assertAlmostEqual(e3, 18.26215261)
        self.assertEqual(n3, 2)
        self.assertEqual(sym4, 3)
        self.assertAlmostEqual(e4, 11.14737880)
        self.assertEqual(sym5, 6)
        self.assertAlmostEqual(e5, 0.099359417)
        self.assertEqual(n5, 6)

    def test_rotor_symmetry_second_criterion_applies_in_kj_mol(self):
        """Test that the 10%-of-the-highest-peak criterion fires, and fires on kJ/mol energies.

        The gate used to be the bare literal ``2000`` -- 2 kJ/mol written in J/mol -- while
        ``parse_1d_scan_energies`` returns kJ/mol, so ``max_e > 2000`` was false for every
        realistic torsional barrier and the criterion never ran at all.
        """
        # Two peaks at 10 and 12 kJ/mol. The spread of 2 is INSIDE the worst peak-to-neighbour
        # step (6), so the resolution criterion cannot decide this rotor -- only the 10% criterion
        # can, and 2 > 0.1 * 12. A scan shaped like this must come back asymmetric.
        energies = [0.0, 5.0, 10.0, 5.0, 0.0, 6.0, 12.0, 6.0]
        symmetry, max_e, num_wells = determine_rotor_symmetry(label='label', pivots=[1, 2],
                                                              energies=energies,
                                                              return_num_wells=True, log=False)
        self.assertEqual(symmetry, 1)
        self.assertAlmostEqual(max_e, 12.0)
        self.assertEqual(num_wells, 2)

        # The same shape scaled below the 2 kJ/mol floor: the criterion does not apply there, and
        # a shallow scan's peak spread must not be allowed to decide the symmetry.
        shallow = [0.1 * e for e in energies]
        symmetry, max_e, _ = determine_rotor_symmetry(label='label', pivots=[1, 2],
                                                      energies=shallow, log=False)
        self.assertEqual(symmetry, 2)
        self.assertAlmostEqual(max_e, 1.2)

    def test_rotor_symmetry_ignores_ripples(self):
        """Test that ripples of a relaxed scan far smaller than its barriers do not count as peaks.

        The methyl rotor of i-C3H7 (UMA-S 1.2, 8 degree relaxed scan): three barriers of 2.34-2.36 kJ/mol, but the
        radical center flips its pyramidalization near the bottom of a well, leaving a ripple of about 0.01 kJ/mol
        there. Counted as a peak, the ripple (at about 0.02 kJ/mol) and the real barriers failed the first criterion
        together, and the rotor got a symmetry number of 1.
        """
        energies = [0.0, 0.0091, 0.0254, 0.2148, 0.5867, 1.0864, 1.622, 2.0822, 2.3443, 2.3071, 1.9866, 1.4955,
                    0.9394, 0.4531, 0.127, 0.0024, 0.0126, 0.0199, 0.2117, 0.6037, 1.1275, 1.6747, 2.1268, 2.3571,
                    2.2821, 1.9367, 1.4453, 0.9044, 0.4427, 0.1324, 0.0048, 0.0154, 0.0086, 0.1605, 0.5215, 1.0384,
                    1.6028, 2.0876, 2.3499, 2.2906, 1.937, 1.42, 0.8538, 0.3799, 0.0884, 0.0]
        symmetry, max_e, num_wells = determine_rotor_symmetry(label='iC3H7', pivots=[1, 2], energies=energies,
                                                              return_num_wells=True, log=False)
        self.assertEqual(symmetry, 3)
        self.assertAlmostEqual(max_e, 2.3571)
        self.assertEqual(num_wells, 3)

        asymmetric = list(energies)
        asymmetric[23] += 0.5
        symmetry, _, _ = determine_rotor_symmetry(label='iC3H7', pivots=[1, 2], energies=asymmetric, log=False)
        self.assertEqual(symmetry, 1)

    def test_rotor_symmetry_flat_wells(self):
        """Test that equivalent flat wells count as equivalent although adjacent scan points differ by very little.

        The CH2 rotor of n-C3H7 (ORCA, 8 degree relaxed scan) has two equivalent wells 180 degrees apart, which the scan
        gives at 0.00 and 0.14 kJ/mol, while the largest step from either of them to an adjacent point is 0.08 kJ/mol.
        """
        energies = [0.0, 0.06, 0.13, 0.06, 0.2, 0.45, 0.7, 1.1, 1.4, 1.66, 1.79, 1.78, 1.81, 1.77, 1.79, 1.77,
                    1.7, 1.37, 0.9, 0.51, 0.25, 0.15, 0.14, 0.21, 0.22, 0.2, 0.16, 0.19, 0.31, 0.6, 0.92, 1.42,
                    1.74, 1.74, 1.74, 1.77, 1.8, 1.77, 1.72, 1.61, 1.34, 0.97, 0.71, 0.37, 0.16, 0.08]
        symmetry, max_e, num_wells = determine_rotor_symmetry(label='nC3H7', pivots=[1, 2], energies=energies,
                                                              return_num_wells=True, log=False)
        self.assertEqual(symmetry, 2)
        self.assertAlmostEqual(max_e, 1.81)
        self.assertEqual(num_wells, 2)

        raised = [e + 0.3 if 18 <= i <= 30 else e for i, e in enumerate(energies)]
        symmetry, _, num_wells = determine_rotor_symmetry(label='nC3H7', pivots=[1, 2], energies=raised,
                                                          return_num_wells=True, log=False)
        self.assertEqual(symmetry, 1)
        self.assertEqual(num_wells, 2)

    def test_rotor_symmetry_min_resolution(self):
        """Test the smallest difference between wells, and between peaks, that makes a rotor asymmetric.

        Twofold potentials on a 2 degree grid, where the steps next to the wells and peaks are negligible.
        """
        angles = np.radians(np.arange(0, 361, 2))
        for barrier, difference, expected_symmetry in [(3.0, 0.15, 2),
                                                       (3.0, 0.3, 1),
                                                       (12.0, 0.15, 2),
                                                       (12.0, 0.3, 1),
                                                       (1.0, 0.05, 2),
                                                       (1.0, 0.15, 1)]:
            twofold = barrier / 2 * (1 - np.cos(2 * angles))
            different_wells = twofold + difference * (1 - np.cos(angles)) / 2
            different_peaks = twofold + difference * (1 + np.sin(angles)) / 2
            for name, energies in [('wells', different_wells), ('peaks', different_peaks)]:
                with self.subTest(differ=name, barrier=barrier, difference=difference):
                    symmetry, _, num_wells = determine_rotor_symmetry(label='label', pivots=[1, 2],
                                                                      energies=energies - min(energies),
                                                                      return_num_wells=True, log=False)
                    self.assertEqual(symmetry, expected_symmetry)
                    self.assertEqual(num_wells, 2)

    def test_rotor_symmetry_xh3_top(self):
        """Test that a rotating XH3 group with equivalent hydrogen atoms gets a symmetry number that is a multiple of 3.

        The scan is of the CH3 rotor of the OH + C3H8 H abstraction TS, where the OH group moved to another conformer
        during the first 120 degrees and did not return, so the wells and the peaks differ.
        """
        energies = [0.0, 0.49, 1.88, 4.0, 6.53, 9.1, 11.24, 12.55, 12.74, 11.78, 9.85, 7.32, 4.74, 2.6, 1.26, 0.89,
                    1.57, 3.19, 5.52, 8.2, 10.78, 12.79, 13.84, 13.72, 12.45, 9.91, 7.38, 4.79, 2.64, 1.27, 0.89, 1.56,
                    3.17, 5.49, 8.16, 10.73, 12.75, 13.83, 13.73, 12.48, 10.33, 7.32, 4.73, 2.58, 1.23, 0.9]
        ts_xyz = """O      -2.13113400   -0.46851000   -0.19707100
H      -1.09401300    0.44702500   -0.01068300
H      -2.05472800   -0.92212100    0.65428900
C      -0.14350900    1.08731700    0.27760400
C       1.07352900    0.45340800   -0.35433800
C       1.33486500   -0.96036500    0.14734800
H      -0.37843900    2.08120600   -0.10312100
H      -0.10852300    1.09761200    1.36819100
H       1.94341400    1.08605800   -0.14436500
H       0.95569400    0.44476300   -1.44043200
H       0.49177500   -1.61130000   -0.09236800
H       1.47534200   -0.97181400    1.23113200
H       2.22924200   -1.38551700   -0.30976000"""
        ts = ARCSpecies(label='TS0', is_ts=True, multiplicity=2, xyz=ts_xyz)
        ts.final_xyz = str_to_xyz(ts_xyz)
        ts.mol_from_xyz(xyz=ts.final_xyz)
        for species, pivots, expected_symmetry in [(None, [5, 6], 1),
                                                   (ts, [5, 6], 3),
                                                   (ts, [6, 5], 3),
                                                   (ts, [4, 5], 1)]:
            with self.subTest(species=species, pivots=pivots):
                symmetry, max_e, num_wells = determine_rotor_symmetry(label='TS0', pivots=pivots, energies=energies,
                                                                      return_num_wells=True, log=False, species=species)
                self.assertEqual(symmetry, expected_symmetry)
                self.assertAlmostEqual(max_e, 13.84)
                self.assertEqual(num_wells, 3)

        with self.assertLogs('arc', level='WARNING') as logs:
            determine_rotor_symmetry(label='TS0', pivots=[5, 6], energies=energies, species=ts)
        self.assertEqual(len(logs.output), 1)
        self.assertIn('TS TS0 in pivots [5, 6]', logs.output[0])
        self.assertIn('The scan alone gives 1.', logs.output[0])

        angles = np.radians(np.arange(0, 361, 5))
        ethane, ethanol = ARCSpecies(label='C2H6', smiles='CC'), ARCSpecies(label='ethanol', smiles='CCO')
        toluene = ARCSpecies(label='toluene', smiles='Cc1ccccc1')
        pivots = next(rotor['pivots'] for rotor in find_internal_rotors(toluene.mol))
        for species, pivots, fold, expected_symmetry in [(ethane, [1, 2], 3, 3),
                                                         (ethane, [1, 2], 9, 3),
                                                         (ethanol, [1, 2], 2, 3),
                                                         (toluene, pivots, 6, 6),
                                                         (toluene, pivots, 12, 12)]:
            with self.subTest(species=species.label, fold=fold):
                energies = 5 * (1 - np.cos(fold * angles))
                self.assertEqual(determine_rotor_symmetry(label=species.label, pivots=pivots, log=False,
                                                          energies=energies)[0], fold)
                self.assertEqual(determine_rotor_symmetry(label=species.label, pivots=pivots, log=False,
                                                          energies=energies, species=species)[0], expected_symmetry)

        uneven = [0.0, 5.0, 5.0, 0.0, 6.0, 0.0, 4.0]
        self.assertEqual(determine_rotor_symmetry(label='C2H6', pivots=[1, 2], energies=uneven, log=False)[0], 2)
        with self.assertLogs('arc', level='INFO') as logs:
            self.assertEqual(determine_rotor_symmetry(label='C2H6', pivots=[1, 2], energies=uneven,
                                                      species=ethane)[0], 3)
        self.assertIn('INFO:arc:Using a symmetry number of 3 for the rotor of species C2H6 in pivots [1, 2], based on '
                      'the three equivalent hydrogen atoms of its XH3 group. The scan alone gives 2.', logs.output)

    def test_has_equivalent_xh3_top(self):
        """Test identifying an XH3 group with three equivalent hydrogen atoms at either end of a rotor."""
        for smiles, expected in [('CC', True), ('CO', True), ('C[NH3+]', True), ('FCCF', False), ('FCO', False),
                                 ('C[CH2]', True), ('[CH2]CO', False)]:
            species = ARCSpecies(label='spc', smiles=smiles, charge=1 if '+' in smiles else 0)
            pivots = [1, 2]
            with self.subTest(smiles=smiles):
                self.assertEqual(has_equivalent_xh3_top(species=species, pivots=pivots), expected)
                self.assertEqual(has_equivalent_xh3_top(species=species, pivots=pivots[::-1]), expected)

        ethanol = ARCSpecies(label='ethanol', smiles='CCO')
        self.assertTrue(has_equivalent_xh3_top(species=ethanol, pivots=[1, 2]))
        self.assertTrue(has_equivalent_xh3_top(species=ethanol, pivots=list(np.array([1, 2]))))
        self.assertFalse(has_equivalent_xh3_top(species=ethanol, pivots=[2, 3]))
        self.assertFalse(has_equivalent_xh3_top(species=ethanol, pivots=[1, 3]))
        self.assertFalse(has_equivalent_xh3_top(species=ethanol, pivots=[[1, 2], [2, 3]]))
        xyz = ethanol.get_xyz()
        h_index = next(i for i, atom in enumerate(ethanol.mol.atoms)
                       if atom.is_hydrogen() and ethanol.mol.atoms[0] in atom.edges)
        ethanol.final_xyz = dict(xyz, isotopes=tuple(2 if i == h_index else isotope
                                                     for i, isotope in enumerate(xyz['isotopes'])))
        self.assertFalse(has_equivalent_xh3_top(species=ethanol, pivots=[1, 2]))
        incomplete_xyzs = [{key: value for key, value in xyz.items() if key != 'isotopes'},
                           {**xyz, 'isotopes': None},
                           {**xyz, 'coords': xyz['coords'][:-1]},
                           {**xyz, 'coords': tuple(coord[:2] for coord in xyz['coords'])}]
        for is_ts in [False, True]:
            ethanol.is_ts = is_ts
            ethanol.final_xyz = xyz
            self.assertTrue(has_equivalent_xh3_top(species=ethanol, pivots=[1, 2]))
            for incomplete_xyz in incomplete_xyzs:
                ethanol.final_xyz = incomplete_xyz
                with self.subTest(is_ts=is_ts, xyz=incomplete_xyz):
                    self.assertFalse(has_equivalent_xh3_top(species=ethanol, pivots=[1, 2]))
        ethanol.final_xyz, ethanol.mol = xyz, None
        self.assertFalse(has_equivalent_xh3_top(species=ethanol, pivots=[1, 2]))

    def test_has_equivalent_xh3_top_in_a_ts(self):
        """Test that an XH3 group of a TS is not considered to be equivalent if one of its hydrogen atoms is reacting.

        The 2D graph is that of the reactants, in which the reacting hydrogen atom is an ordinary methyl hydrogen.
        An attacking atom is placed on the extension of a C-H bond of fluoroethane, which is stretched or not.
        """
        fluoroethane = ARCSpecies(label='C2H5F', smiles='CCF')
        xyz = fluoroethane.get_xyz()
        coords = np.array(xyz['coords'])
        h_index = next(i for i, atom in enumerate(fluoroethane.mol.atoms)
                       if atom.is_hydrogen() and fluoroethane.mol.atoms[0] in atom.edges)
        direction = np.array(unit_vector(coords[h_index] - coords[0]))
        adjlist = f'multiplicity 2\n{fluoroethane.mol.to_adjacency_list().strip()}\n9 X u1 p3 c0\n'
        for symbol, distance, c_h_stretch, expected in [('F', 1.80, 0.010, False),
                                                        ('F', 1.90, 0.015, False),
                                                        ('F', 1.79, 0.029, False),
                                                        ('F', 2.18, 0.0, False),
                                                        ('F', 2.28, 0.0, True),
                                                        ('Cl', 1.45, 0.3, False),
                                                        ('Cl', 2.25, 0.025, False),
                                                        ('Cl', 2.63, 0.0, False),
                                                        ('Cl', 2.73, 0.0, True),
                                                        ('Cl', 4.0, 0.015, True),
                                                        ('Cl', 4.0, 0.025, False)]:
            with self.subTest(symbol=symbol, distance=distance, c_h_stretch=c_h_stretch):
                new_coords = coords.copy()
                new_coords[h_index] += c_h_stretch * direction
                attacker = new_coords[h_index] + distance * direction
                ts = ARCSpecies(label='TS', is_ts=True, multiplicity=2)
                ts.mol = Molecule().from_adjacency_list(adjlist.replace('X', symbol))
                self.assertFalse(has_equivalent_xh3_top(species=ts, pivots=[1, 2]))
                ts.final_xyz = xyz_from_data(coords=np.vstack([new_coords, attacker]),
                                             symbols=xyz['symbols'] + (symbol,))
                self.assertEqual(has_equivalent_xh3_top(species=ts, pivots=[1, 2]), expected)

        axis = np.array(unit_vector(coords[1] - coords[0]))
        perpendicular = np.array(unit_vector(direction - np.dot(direction, axis) * axis))
        c_h_length = calculate_distance(coords=xyz, atoms=[0, h_index])
        fluoroethane.is_ts = True
        for h_c_c_angle, expected in [(90, False), (103, True)]:
            with self.subTest(h_c_c_angle=h_c_c_angle):
                angle = np.radians(h_c_c_angle)
                new_coords = coords.copy()
                new_coords[h_index] = coords[0] + c_h_length * (np.cos(angle) * axis + np.sin(angle) * perpendicular)
                fluoroethane.final_xyz = xyz_from_data(coords=new_coords, symbols=xyz['symbols'])
                self.assertEqual(has_equivalent_xh3_top(species=fluoroethane, pivots=[1, 2]), expected)

    def test_cyclic_prominence(self):
        """Test the topographic prominence of the local maxima of a cyclic sequence."""
        values = [0.0, 5.0, 1.0, 1.2, 1.0, 10.0, 2.0, 4.0]
        self.assertAlmostEqual(cyclic_prominence(values, 5), 10.0)
        self.assertAlmostEqual(cyclic_prominence(values, 1), 4.0)
        self.assertAlmostEqual(cyclic_prominence(values, 3), 0.2)
        self.assertAlmostEqual(cyclic_prominence(values, 7), 2.0)
        self.assertAlmostEqual(cyclic_prominence([-v for v in values], 0), 10.0)
        self.assertAlmostEqual(cyclic_prominence([1.0, 3.0, 1.0, 3.0], 1), 2.0)

    def test_cyclic_index_i_minus_1(self):
        """Test that the cyclic predecessor is correct at the start of a scan.

        The former ``i - 1 if i - 1 > 0 else -1`` used a strict ``>``, so index 1 also returned
        ``-1`` and was compared against the LAST scan point instead of index 0 -- which can invent
        a spurious peak or valley at the start of a scan and trip the "peaks != valleys" guard.
        """
        self.assertEqual(cyclic_index_i_minus_1(0), -1)  # wraps to the last point, as intended
        self.assertEqual(cyclic_index_i_minus_1(1), 0)
        self.assertEqual(cyclic_index_i_minus_1(2), 1)
        self.assertEqual(cyclic_index_i_plus_1(2, 8), 3)
        self.assertEqual(cyclic_index_i_plus_1(7, 8), 0)  # wraps to the first point

    def test_xyz_from_file(self):
        """Test parsing xyz from a file and saving it in the .initial_xyz attribute"""
        expected_xyz = {'symbols': ('N', 'N', 'N', 'N', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C',
                                    'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                        'isotopes': (14, 14, 14, 14, 12, 12, 12, 12, 12, 12, 12, 12,
                                     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
                        'coords': ((0.342697, 0.256671, -0.178208),
                                   (-0.433495, -0.657695, 0.054512), (2.41731872, -1.07916417, 2.08039935),
                                   (-2.362769, 2.145284, -0.769175), (1.770075, -0.169463, -0.293983),
                                   (-1.853044, -0.247836, 0.17823), (2.55942025, 1.11530153, -0.58321611),
                                   (2.04300531, -1.25673666, -1.33341538), (-2.184306, -0.295998, 1.676229),
                                   (-2.679947, -1.265, -0.615282), (2.12217963, -0.66843078, 1.04808732),
                                   (-2.10138, 1.108101, -0.348404), (3.63048242, 0.90778556, -0.5731045),
                                   (2.33388242, 1.88038907, 0.16008174), (2.28038909, 1.48886093, -1.57118254),
                                   (1.4720186, -2.16169122, -1.12648223), (3.10742908, -1.49794218, -1.3260035),
                                   (1.7671938, -0.89392348, -2.32499076), (-1.967535, -1.295127, 2.059502),
                                   (-3.242229, -0.077235, 1.830058), (-1.586982, 0.433821, 2.22524),
                                   (-2.479993, -2.265879, -0.228516), (-3.743773, -1.046138, -0.509693),
                                   (-2.420253, -1.234761, -1.674964))}
        self.assertTrue(almost_equal_coords_lists(self.spc7.conformers[0], expected_xyz))

    def test_process_xyz(self):
        """Test the process_xyz() function"""
        # the last four H's in xyz hve a leading TAB character which is removed when processing
        xyz = """
        
        
        
        O   3.1024  0.1216  1.0455
   O    1.4602   -3.3145   -0.2099
C   -2.2924    0.2555   -0.8205
   C   -2.3929   -0.1455   -2.3013
   C   -3.2177   -0.6103    0.0500
                    C    3.7529    1.2995    1.5066
   C   -0.8566    0.2292   -0.3220
      C    1.2086   -0.9791    0.1635
       C    1.8156    0.2120    0.6120
       C   -0.1097   -0.9444   -0.2920
   C   -0.2294    1.3920    0.1279
   C    1.0837    1.3976    0.5896
   

   C,    1.9403,   -2.2644,    0.1662
    H   -2.6363    1.2898   -0.7367
H   -2.0724   -1.1772   -2.4533
        H   -1.7687    0.4927   -2.9270
   H   -3.4228   -0.0630   -2.6520
   H   -4.2511   -0.5298   -0.2908
   H   -3.1797   -0.3025    1.0951
   H   -2.9338   -1.6626    0.0021
H    3.8200    2.0502    0.7167
   H    4.7525    0.9900    1.7960
                                                                           H    3.2393    1.7229    2.3720
	H   -0.5302   -1.8837   -0.6253
H,-0.7777,2.3260,0.1202
	H    1.5203    2.3247    0.9261
	H    2.9757   -2.2266    0.5368
 
     
   
   
 
 
 """
        expected_xyz2 = """O    3.1024    0.1216    1.0455
O    1.4602   -3.3145   -0.2099
C   -2.2924    0.2555   -0.8205
C   -2.3929   -0.1455   -2.3013
C   -3.2177   -0.6103    0.0500
C    3.7529    1.2995    1.5066
C   -0.8566    0.2292   -0.3220
C    1.2086   -0.9791    0.1635
C    1.8156    0.2120    0.6120
C   -0.1097   -0.9444   -0.2920
C   -0.2294    1.3920    0.1279
C    1.0837    1.3976    0.5896
C    1.9403   -2.2644    0.1662
H   -2.6363    1.2898   -0.7367
H   -2.0724   -1.1772   -2.4533
H   -1.7687    0.4927   -2.9270
H   -3.4228   -0.0630   -2.6520
H   -4.2511   -0.5298   -0.2908
H   -3.1797   -0.3025    1.0951
H   -2.9338   -1.6626    0.0021
H    3.8200    2.0502    0.7167
H    4.7525    0.9900    1.7960
H    3.2393    1.7229    2.3720
H   -0.5302   -1.8837   -0.6253
H   -0.7777    2.3260    0.1202
H    1.5203    2.3247    0.9261
H    2.9757   -2.2266    0.5368"""

        spc1 = ARCSpecies(label='test_spc1', xyz=[xyz, xyz])
        self.assertIsNone(spc1.initial_xyz)
        self.assertIsNone(spc1.final_xyz)
        self.assertEqual(len(spc1.conformers), 2)
        self.assertEqual(len(spc1.conformer_energies), 2)
        self.assertEqual(spc1.multiplicity, 1)

        spc2 = ARCSpecies(label='test_spc2', xyz=xyz)
        self.assertIsNone(spc1.initial_xyz)
        self.assertIsNone(spc1.final_xyz)
        self.assertEqual(spc2.conformers[0], str_to_xyz(expected_xyz2))
        self.assertIsNone(spc2.final_xyz)
        self.assertEqual(len(spc2.conformers), 1)
        self.assertEqual(len(spc2.conformer_energies), 1)
        self.assertEqual(spc2.multiplicity, 1)

        xyz_path = os.path.join(ARC_TESTING_PATH, 'xyz', 'CH3C(O)O.xyz')
        expected_xyz3 = """O      -0.53466300   -1.24850800   -0.02156300
O      -0.79314200    1.04818800    0.18134200
C      -0.02397300    0.01171700   -0.37827400
C       1.40511900    0.21728200    0.07675200
H      -0.09294500    0.02877800   -1.47163200
H       2.04132100   -0.57108600   -0.32806800
H       1.45535600    0.19295200    1.16972300
H       1.77484100    1.18704300   -0.25986700
H      -0.43701200   -1.34990600    0.92900600
H      -1.69944700    0.93441600   -0.11271200"""

        spc3 = ARCSpecies(label='test_spc3', xyz=xyz_path)
        self.assertIsNone(spc1.initial_xyz)
        self.assertIsNone(spc1.final_xyz)
        self.assertEqual(spc3.conformers[0], str_to_xyz(expected_xyz3))
        self.assertEqual(len(spc3.conformers), 1)
        self.assertEqual(len(spc3.conformer_energies), 1)
        self.assertEqual(spc3.multiplicity, 1)

        conformers_path = os.path.join(ARC_TESTING_PATH, 'xyz', 'conformers_file.txt')
        spc4 = ARCSpecies(label='test_spc3', xyz=conformers_path)
        self.assertEqual(len(spc4.conformers), 4)
        self.assertEqual(len(spc4.conformer_energies), 4)
        self.assertIsNotNone(spc4.conformer_energies[0])
        self.assertIsNotNone(spc4.conformer_energies[1])
        self.assertIsNone(spc4.conformer_energies[2])
        self.assertIsNotNone(spc4.conformer_energies[3])
        self.assertEqual(spc4.multiplicity, 2)

    def test_mol_from_xyz_atom_id_1(self):
        """Test that atom ids are saved properly when loading both xyz and smiles (1)."""
        mol = self.spc6.mol
        mol_list = self.spc6.mol_list
        atoms = list(mol.atoms)

        self.assertEqual(len(mol_list), 1)
        res = mol_list[0]

        self.assertTrue(mol.atom_ids_valid())
        self.assertTrue(res.atom_ids_valid())

        mol_copy, res_copy = mol.copy(deep=True), res.copy(deep=True)
        self.assertTrue(mol_copy.is_isomorphic(res_copy))
        self.assertTrue(mol_copy.is_identical(res_copy))

        self.assertEqual(len(self.spc6.mol.atoms), len(atoms))
        self.assertTrue(all(atom is original for atom, original in zip(self.spc6.mol.atoms, atoms)))

    def test_mol_from_xyz_atom_id_2(self):
        """Test that atom ids are saved properly when loading both xyz and smiles (2)."""
        mol = self.spc8.mol
        mol_list = self.spc8.mol_list

        self.assertGreaterEqual(len(mol_list), 2)
        res1 = mol_list[0]
        res2 = mol_list[1]

        self.assertTrue(mol.atom_ids_valid())
        self.assertTrue(res1.atom_ids_valid())
        self.assertTrue(res2.atom_ids_valid())

        self.assertTrue(mol.is_isomorphic(res1))
        self.assertTrue(mol.is_identical(res1))

        # Check that atom ordering is consistent, ignoring specific oxygen ordering
        mol_ids = [(a.element.symbol, a.id) if a.element.symbol != 'O' else (a.element.symbol,) for a in mol.atoms]
        res1_ids = [(a.element.symbol, a.id) if a.element.symbol != 'O' else (a.element.symbol,) for a in res1.atoms]
        res2_ids = [(a.element.symbol, a.id) if a.element.symbol != 'O' else (a.element.symbol,) for a in res2.atoms]
        self.assertEqual(mol_ids, res1_ids)
        self.assertEqual(mol_ids, res2_ids)

    def test_preserving_singlet_biradical_from_adjlist_with_xyz(self):
        """Test that a singlet biradical defined via adjlist + xyz preserves its radical sites."""
        xyz = """C      -1.71276869   -2.14835263   -0.29600082
C      -1.30379477   -0.91506552    0.02297736
C       0.02166928   -0.61873233    0.53428358
C       0.12717819    0.82647389    0.91669270
C      -1.28264593    1.32277593    0.84036811
C      -1.85754229    2.26155916    1.60812418
C      -3.29934285    2.39956966    1.60188376
C      -4.08920980    1.47079635    1.03722857
C      -3.52758183    0.33798706    0.32703925
C      -2.07314208    0.38964129   -0.05559628
H      -2.71169105   -2.33428156   -0.67752001
H      -1.05967066   -3.00703332   -0.18456792
H       0.81708685   -1.33998293    0.63942836
H       0.76667301    1.35549222    0.20321493
H       0.54320924    0.92870099    1.92345007
H      -1.28510222    2.85939041    2.30922346
H      -3.72854139    3.24346240    2.13325690
H      -5.17022073    1.55123850    1.09315776
H      -4.19994276   -0.36461812   -0.14850570
H      -1.99779884    0.76292039   -1.08682170"""
        spc = ARCSpecies(label='birad', adjlist="""multiplicity 1
1  C u0 p0 c0 {2,D} {11,S} {12,S}
2  C u0 p0 c0 {1,D} {3,S} {10,S}
3  C u1 p0 c0 {2,S} {4,S} {13,S}
4  C u0 p0 c0 {3,S} {5,S} {14,S} {15,S}
5  C u1 p0 c0 {4,S} {6,S} {10,S}
6  C u0 p0 c0 {5,S} {7,D} {16,S}
7  C u0 p0 c0 {6,D} {8,S} {17,S}
8  C u0 p0 c0 {7,S} {9,D} {18,S}
9  C u0 p0 c0 {8,D} {10,S} {19,S}
10 C u0 p0 c0 {2,S} {5,S} {9,S} {20,S}
11 H u0 p0 c0 {1,S}
12 H u0 p0 c0 {1,S}
13 H u0 p0 c0 {3,S}
14 H u0 p0 c0 {4,S}
15 H u0 p0 c0 {4,S}
16 H u0 p0 c0 {6,S}
17 H u0 p0 c0 {7,S}
18 H u0 p0 c0 {8,S}
19 H u0 p0 c0 {9,S}
20 H u0 p0 c0 {10,S}
""", xyz=xyz, multiplicity=1)
        self.assertEqual(spc.multiplicity, 1)
        self.assertEqual(spc.mol.multiplicity, 1)
        radical_atoms = [i for i, a in enumerate(spc.mol.atoms) if a.radical_electrons > 0]
        self.assertEqual(len(radical_atoms), 2, 'Expected two radical centers in singlet biradical')
        self.assertTrue(all(spc.mol.atoms[i].element.symbol == 'C' for i in radical_atoms))
        # Verify atom ordering matches xyz (first heavy atom is C at xyz index 0).
        self.assertEqual(spc.mol.atoms[0].element.symbol, 'C')
        self.assertEqual(spc.mol.atoms[10].element.symbol, 'H')

    def test_radical_perception_hint_skipped_on_multiplicity_mismatch(self):
        """Test that the mol radical-count perception hint is not applied when mol and species multiplicities differ."""
        # The adjlist mol is a triplet O atom (2 radicals), but the user specifies a singlet species.
        # The radical count of self.mol must not be forced on perception (mol_from_xyz),
        # so the perceived singlet O atom carries no radicals.
        spc = ARCSpecies(label='O_singlet', adjlist='multiplicity 3\n1 O u2 p2 c0',
                         xyz='O 0.0 0.0 0.0', multiplicity=1)
        self.assertEqual(spc.multiplicity, 1)
        self.assertIsNotNone(spc.mol)
        self.assertEqual(spc.mol.multiplicity, 1)
        self.assertEqual(sum(atom.radical_electrons for atom in spc.mol.atoms), 0)

    def test_preserving_multiplicity(self):
        """Test that multiplicity is being preserved, especially when it is guessed differently from xyz"""
        multiplicity_list = [2, 2, 1, 1, 1, 1, 1, 2, 1, 1, 1, 3, 2, 1]
        for i, spc in enumerate([self.spc1, self.spc2, self.spc3, self.spc4, self.spc5, self.spc6, self.spc7,
                                 self.spc8, self.spc9, self.spc10, self.spc11, self.spc12, self.spc13, self.spc14]):
            self.assertEqual(spc.multiplicity, multiplicity_list[i])
            self.assertEqual(spc.mol.multiplicity, multiplicity_list[i])
            self.assertTrue(all([structure.multiplicity == spc.multiplicity for structure in spc.mol_list]))

    def test_append_conformers(self):
        """Test that ARC correctly parses its own conformer files"""
        project_directory = tempfile.mkdtemp(prefix='arc_test_species_conformers_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        xyzs = [{'symbols': ('O', 'C', 'C', 'H', 'H', 'H'), 'isotopes': (16, 12, 12, 1, 1, 1),
                 'coords': ((1.090687, 0.265168, -0.167063), (2.922041, -1.183357, -0.388849),
                            (2.276555, -0.003739, 0.085435), (2.365448, -1.88781, -0.999146),
                            (3.96112, -1.388545, -0.149588), (2.878135, 0.688284, 0.703994))},
                {'symbols': ('O', 'C', 'C', 'H', 'H', 'H'), 'isotopes': (16, 12, 12, 1, 1, 1),
                 'coords': ((1.193961, -0.060037, 0.038901), (3.18797, 0.770613, -0.873527),
                            (2.435912, -0.044393, 0.021716), (4.2737, 0.760902, -0.862861),
                            (2.666417, 1.411557, -1.577573), (3.00398, -0.683368, 0.723598))},
                {'symbols': ('O', 'C', 'C', 'H', 'H', 'H'), 'isotopes': (16, 12, 12, 1, 1, 1),
                 'coords': ((1.352411, -1.02956, -0.240562), (-0.720843, 0.013082, 0.09573),
                            (0.692177, 0.011851, -0.090443), (-1.258038, -0.930181, 0.109268),
                            (-1.268612, 0.941771, 0.224201), (1.202904, 0.993037, -0.098194))},
                {'symbols': ('O', 'C', 'C', 'H', 'H', 'H'), 'isotopes': (16, 12, 12, 1, 1, 1),
                 'coords': ((-1.401029, -0.985751, -0.115885), (0.72457, -0.010767, 0.064488),
                            (-0.694946, 0.0345, -0.062063), (1.22539, -0.97248, 0.117412),
                            (1.312774, 0.900871, 0.108784), (-1.166758, 1.033626, -0.112737))}]
        energies = [0, 5, 5, 5]  # J/mol

        # test w/o energies
        save_conformers_file(project_directory=project_directory, label='vinoxy', xyzs=xyzs,
                             level_of_theory=Level(repr='level1'), multiplicity=2, charge=0,
                             before_optimization=True,)
        self.assertTrue(os.path.isfile(os.path.join(project_directory, 'output', 'Species', 'vinoxy', 'geometry',
                                                    'conformers', 'conformers_before_optimization.txt')))

        # test with energies
        save_conformers_file(project_directory=project_directory, label='vinoxy', xyzs=xyzs,
                             level_of_theory=Level(repr='level1'), multiplicity=2, charge=0, 
                             energies=energies, before_optimization=False,)
        self.assertTrue(os.path.isfile(os.path.join(project_directory, 'output', 'Species', 'vinoxy', 'geometry',
                                                    'conformers', 'conformers_after_optimization.txt')))

        spc2 = ARCSpecies(label='vinoxy', smiles='C=C[O]', xyz=os.path.join(
            project_directory, 'output', 'Species', 'vinoxy', 'geometry', 'conformers',
            'conformers_before_optimization.txt'))

        spc3 = ARCSpecies(label='vinoxy', smiles='C=C[O]', xyz=os.path.join(
            project_directory, 'output', 'Species', 'vinoxy', 'geometry', 'conformers',
            'conformers_after_optimization.txt'))

        self.assertEqual(spc2.conformers[2], xyzs[2])
        self.assertEqual(spc3.conformers[2], xyzs[2])
        self.assertEqual(spc3.conformer_energies[2], energies[2])

    def test_number_of_atoms_property(self):
        """Test that the number_of_atoms property functions correctly"""
        self.assertEqual(self.spc1.number_of_atoms, 6)
        self.assertEqual(self.spc2.number_of_atoms, 2)
        self.assertEqual(self.spc3.number_of_atoms, 7)
        self.assertEqual(self.spc4.number_of_atoms, 9)
        self.assertEqual(self.spc5.number_of_atoms, 6)
        self.assertEqual(self.spc6.number_of_atoms, 8)
        self.assertEqual(self.spc7.number_of_atoms, 24)
        self.assertEqual(self.spc8.number_of_atoms, 5)
        self.assertEqual(self.spc9.number_of_atoms, 2)

        xyz10 = """N       0.82269400    0.19834500   -0.33588000
C      -0.57469800   -0.02442800    0.04618900
H      -1.08412400   -0.56416500   -0.75831900
H      -0.72300600   -0.58965300    0.98098100
H      -1.07482500    0.94314300    0.15455500
H       1.31266200   -0.68161600   -0.46770200
H       1.32129900    0.71837500    0.38017700

"""
        spc10 = ARCSpecies(label='spc10', xyz=xyz10)
        self.assertEqual(spc10.number_of_atoms, 7)

        spc11 = ARCSpecies(label='C--H', xyz='C 0 0 0\nH 1 2 5')  # test using mol_s instead of mol_b
        self.assertEqual(spc11.number_of_atoms, 2)

        spc12 = ARCSpecies(label='C--H-TS', xyz='C 0 0 0\nH 1 2 5', is_ts=True)
        self.assertEqual(spc12.number_of_atoms, 2)

    def test_number_of_heavy_atoms_property(self):
        """Test that the number_of_heavy_atoms property functions correctly"""
        self.assertEqual(self.spc1.number_of_heavy_atoms, 3)
        self.assertEqual(self.spc2.number_of_heavy_atoms, 1)
        self.assertEqual(self.spc3.number_of_heavy_atoms, 2)
        self.assertEqual(self.spc4.number_of_heavy_atoms, 3)
        self.assertEqual(self.spc5.number_of_heavy_atoms, 2)
        self.assertEqual(self.spc6.number_of_heavy_atoms, 3)
        self.assertEqual(self.spc7.number_of_heavy_atoms, 12)
        self.assertEqual(self.spc8.number_of_heavy_atoms, 4)
        self.assertEqual(self.spc9.number_of_heavy_atoms, 1)

        xyz10 = """N       0.82269400    0.19834500   -0.33588000
C      -0.57469800   -0.02442800    0.04618900
H      -1.08412400   -0.56416500   -0.75831900
H      -0.72300600   -0.58965300    0.98098100
H      -1.07482500    0.94314300    0.15455500
H       1.31266200   -0.68161600   -0.46770200
H       1.32129900    0.71837500    0.38017700

"""
        spc10 = ARCSpecies(label='spc10', xyz=xyz10)
        self.assertEqual(spc10.number_of_heavy_atoms, 2)

    def test_set_transport_data(self):
        """Test the set_transport_data method"""
        lj_path = os.path.join(ARC_TESTING_PATH, 'NH3_oneDMin.dat')
        opt_path = os.path.join(ARC_TESTING_PATH, 'composite', 'SO2OO_CBS-QB3.log')
        bath_gas = 'N2'
        opt_level = Level(repr='CBS-QB3')
        freq_path = os.path.join(ARC_TESTING_PATH, 'composite', 'SO2OO_CBS-QB3.log')
        freq_level = Level(repr='CBS-QB3')
        self.spc1.set_transport_data(lj_path, opt_path, bath_gas, opt_level, freq_path, freq_level)
        self.assertEqual(self.spc1.transport_data.shapeIndex, 2)
        self.assertAlmostEqual(self.spc1.transport_data.epsilon[0], 1420.75, 2)
        self.assertAlmostEqual(self.spc1.transport_data.sigma[0], 3.57813e-10, 4)
        self.assertAlmostEqual(self.spc1.transport_data.dipoleMoment[0], 0.63, 4)
        self.assertAlmostEqual(self.spc1.transport_data.polarizability[0], 3.9950550446, 4)
        self.assertEqual(self.spc1.transport_data.rotrelaxcollnum, 2)
        self.assertEqual(self.spc1.transport_data.comment, 'L-J coefficients calculated by OneDMin using a '
                                                           'DF-MP2/aug-cc-pVDZ potential energy surface with N2 as '
                                                           'the bath gas; Dipole moment was calculated at the cbs-qb3 '
                                                           'level of theory; Polarizability was calculated at the '
                                                           'cbs-qb3 level of theory; Rotational Relaxation Collision '
                                                           'Number was not determined, default value is 2')

    def test_xyz_from_dict(self):
        """Test correctly assigning xyz from a dictionary for a polyatomic species"""
        species_dict1 = {'label': 'tst_spc_1', 'xyz': 'C 0.1 0.5 0.0\nH 1.2 0.5 0.0'}
        species_dict2 = {'label': 'tst_spc_2', 'initial_xyz': 'C 0.2 0.5 0.0\nH 1.3 0.5 0.0'}
        species_dict3 = {'label': 'tst_spc_3', 'final_xyz': 'C 0.3 0.5 0.0\nH 1.4 0.5 0.0'}
        species_dict4 = {'label': 'tst_spc_4', 'xyz': ['C 0.4 0.5 0.0\nH 1.5 0.5 0.0',
                                                       'C 0.5 0.5 0.0\nH 1.6 0.5 0.0']}

        spc1 = ARCSpecies(species_dict=species_dict1)
        spc2 = ARCSpecies(species_dict=species_dict2)
        spc3 = ARCSpecies(species_dict=species_dict3)
        spc4 = ARCSpecies(species_dict=species_dict4)

        self.assertIsNone(spc1.initial_xyz)
        self.assertIsNone(spc1.final_xyz)
        self.assertEqual(spc1.conformers, [{'coords': ((0.1, 0.5, 0.0), (1.2, 0.5, 0.0)),
                                            'isotopes': (12, 1), 'symbols': ('C', 'H')}])
        self.assertEqual(spc1.conformer_energies, [None])

        self.assertEqual(spc2.initial_xyz, {'coords': ((0.2, 0.5, 0.0), (1.3, 0.5, 0.0)),
                                            'isotopes': (12, 1), 'symbols': ('C', 'H')})
        self.assertIsNone(spc2.final_xyz)
        self.assertEqual(spc2.conformers, [])
        self.assertEqual(spc2.conformer_energies, [])

        self.assertIsNone(spc3.initial_xyz)
        self.assertEqual(spc3.final_xyz, {'coords': ((0.3, 0.5, 0.0), (1.4, 0.5, 0.0)),
                                          'isotopes': (12, 1), 'symbols': ('C', 'H')})
        self.assertEqual(spc3.conformers, [])
        self.assertEqual(spc3.conformer_energies, [])

        self.assertIsNone(spc4.initial_xyz)
        self.assertIsNone(spc4.final_xyz)
        self.assertEqual(spc4.conformers, [{'coords': ((0.4, 0.5, 0.0), (1.5, 0.5, 0.0)),
                                            'isotopes': (12, 1), 'symbols': ('C', 'H')},
                                           {'coords': ((0.5, 0.5, 0.0), (1.6, 0.5, 0.0)),
                                            'isotopes': (12, 1), 'symbols': ('C', 'H')}])
        self.assertEqual(spc4.conformer_energies, [None, None])

    def test_mol_from_xyz(self):
        """Test the mol_from_xyz() method."""
        # SO2
        so2_t_xyz = {'coords': ((0.02724478716956233, 0.6093829407458188, 0.0),
                                (-1.3946381818031768, -0.24294788636871906, 0.0),
                                (1.3673933946336125, -0.36643505437710233, 0.0)),
                     'isotopes': (32, 16, 16), 'symbols': ('S', 'O', 'O')}
        so2 = ARCSpecies(label='SO2', smiles='[O][S]=O')
        self.assertEqual(so2.multiplicity, 3)
        self.assertEqual(so2.charge, 0)
        so2.mol_from_xyz(xyz=so2_t_xyz, get_cheap=False)
        self.assertEqual([atom.element.symbol for atom in so2.mol.atoms], ['S', 'O', 'O'])

        # S2
        s2_xyz = """S    0.0000000    0.0000000    0.9547220
                    S    0.0000000    0.0000000   -0.9547220"""
        s2 = ARCSpecies(label='S2', smiles='[S][S]')
        self.assertEqual(s2.multiplicity, 3)
        self.assertEqual(s2.charge, 0)
        s2.mol_from_xyz(xyz=str_to_xyz(s2_xyz), get_cheap=False)
        self.assertEqual([atom.element.symbol for atom in s2.mol.atoms], ['S', 'S'])
        self.assertEqual(s2.mol.to_smiles(), '[S][S]')
        self.assertEqual(s2.mol.multiplicity, 3)

        # O2
        o2_xyz = {'symbols': ('O', 'O'), 'isotopes': (16, 16), 'coords': ((0.0, 0.0, 0.6029), (0.0, 0.0, -0.6029))}
        o2 = ARCSpecies(label='O2aa', xyz=o2_xyz, multiplicity=3)
        self.assertEqual(o2.multiplicity, 3)
        self.assertEqual(o2.mol.multiplicity, 3)
        self.assertEqual(o2.mol.to_smiles(), '[O][O]')

        # N2H2(T), test assigning radicals
        spc_5 = ARCSpecies(label='N2H2(T)', smiles='[NH][NH]', xyz=self.n2h2_t_xyz)
        radical_count = 0
        for atom in spc_5.mol.atoms:
            radical_count += atom.radical_electrons
        self.assertEqual(radical_count, 2)

    @staticmethod
    def _symbols_of(spc):
        """Element symbols of a species' mol, in atom order."""
        return tuple(atom.element.symbol for atom in spc.mol.atoms)

    def test_xyz_that_contradicts_the_smiles_is_rejected(self):
        """Test that an xyz with different connectivity than the given SMILES raises, with and without keep_mol."""
        dme_xyz = ARCSpecies(label='dme', smiles='COC').get_xyz()
        with self.assertRaises(SpeciesError):
            ARCSpecies(label='etoh', smiles='CCO', xyz=dme_xyz)
        for keep_mol in (False, True):
            spc = ARCSpecies(label='etoh', smiles='CCO', keep_mol=keep_mol)
            with self.assertRaises(SpeciesError):
                spc.mol_from_xyz(xyz=dme_xyz)
            self.assertEqual(spc.mol.to_smiles(), 'CCO')

    def test_xyz_that_contradicts_a_charged_or_triplet_graph_is_rejected(self):
        """Test that the nonisomorphic-2D tolerance for charged and triplet species does not cover connectivity."""
        dme_xyz = ARCSpecies(label='dme', smiles='COC').get_xyz()
        h_index = dme_xyz['symbols'].index('H')
        keep = [i for i in range(len(dme_xyz['symbols'])) if i != h_index]
        methoxymethanide_xyz = {key: tuple(dme_xyz[key][i] for i in keep) for key in ('symbols', 'isotopes', 'coords')}
        cyclopropane_xyz = ARCSpecies(label='cyclopropane', smiles='C1CC1').get_xyz()
        with self.assertRaises(SpeciesError):
            ARCSpecies(label='ethoxide', smiles='CC[O-]', charge=-1, xyz=methoxymethanide_xyz)
        with self.assertRaises(SpeciesError):
            ARCSpecies(label='propanediyl', smiles='[CH2]C[CH2]', multiplicity=3, xyz=cyclopropane_xyz)
        for keep_mol in (False, True):
            ethoxide = ARCSpecies(label='ethoxide', smiles='CC[O-]', charge=-1, keep_mol=keep_mol)
            with self.assertRaises(SpeciesError):
                ethoxide.mol_from_xyz(xyz=methoxymethanide_xyz)
            propanediyl = ARCSpecies(label='propanediyl', smiles='[CH2]C[CH2]', multiplicity=3, keep_mol=keep_mol)
            with self.assertRaises(SpeciesError):
                propanediyl.mol_from_xyz(xyz=cyclopropane_xyz)

    def test_xyz_that_matches_the_smiles_is_accepted_in_xyz_order(self):
        """Test that a matching xyz is accepted and the mol atom order follows the xyz, with and without keep_mol."""
        etoh_xyz = ARCSpecies(label='etoh_ref', smiles='CCO').get_xyz()
        reordered_xyz = ARCSpecies(label='oet', smiles='OCC').get_xyz()
        for xyz in (etoh_xyz, reordered_xyz):
            spc = ARCSpecies(label='etoh', smiles='CCO', xyz=xyz)
            self.assertEqual(spc.mol.to_smiles(), 'CCO')
            self.assertEqual(self._symbols_of(spc), tuple(xyz['symbols']))
            self.assertTrue(are_coords_compliant_with_graph(xyz, spc.mol))
            spc = ARCSpecies(label='etoh', smiles='CCO', keep_mol=True)
            spc.mol_from_xyz(xyz=xyz)
            self.assertEqual(spc.mol.to_smiles(), 'CCO')
            self.assertEqual(self._symbols_of(spc), tuple(xyz['symbols']))
            self.assertTrue(are_coords_compliant_with_graph(xyz, spc.mol))

    def test_keep_mol_reorders_the_given_mol_to_the_xyz_order(self):
        """Test that keep_mol keeps the user's graph but reorders its atoms to follow a differently ordered xyz."""
        reordered_xyz = ARCSpecies(label='oet', smiles='OCC').get_xyz()
        mol = Molecule(smiles='CCO')
        self.assertNotEqual(tuple(atom.element.symbol for atom in mol.atoms), tuple(reordered_xyz['symbols']))
        spc = ARCSpecies(label='etoh', mol=mol, keep_mol=True)
        spc.mol_from_xyz(xyz=reordered_xyz)
        self.assertEqual(self._symbols_of(spc), tuple(reordered_xyz['symbols']))
        self.assertTrue(are_coords_compliant_with_graph(reordered_xyz, spc.mol))
        self.assertEqual(spc.mol.to_smiles(), 'CCO')

    def test_xyz_with_other_bond_orders_but_same_connectivity_is_accepted(self):
        """Test that charge placement and bond order differences do not reject an xyz with matching connectivity."""
        nitro_xyz = ARCSpecies(label='nitromethane', smiles='C[N+](=O)[O-]').get_xyz()
        zwitterion_xyz = ARCSpecies(label='glycine_zwitterion', smiles='[NH3+]CC([O-])=O').get_xyz()
        for label, smiles, xyz in (('nitro', 'C[N+](=O)[O-]', nitro_xyz), ('gly', '[NH3+]CC([O-])=O', zwitterion_xyz)):
            spc = ARCSpecies(label=label, smiles=smiles, xyz=xyz)
            self.assertEqual(self._symbols_of(spc), tuple(xyz['symbols']))
            self.assertTrue(are_coords_compliant_with_graph(xyz, spc.mol))
            kept = ARCSpecies(label=label, smiles=smiles, keep_mol=True)
            kept.mol_from_xyz(xyz=xyz)
            self.assertEqual(self._symbols_of(kept), tuple(xyz['symbols']))
            self.assertTrue(are_coords_compliant_with_graph(xyz, kept.mol))

    def test_xyz_with_other_bond_orders_is_accepted_for_a_ylide(self):
        """Test that a ylide graph is accepted against the xyz of its ylene form, which has other bond orders."""
        ylene_xyz = ARCSpecies(label='ylene', smiles='CP(C)(C)=C').get_xyz()
        spc = ARCSpecies(label='ylide', smiles='[CH2-][P+](C)(C)C', xyz=ylene_xyz)
        self.assertEqual(self._symbols_of(spc), tuple(ylene_xyz['symbols']))
        self.assertTrue(are_coords_compliant_with_graph(ylene_xyz, spc.mol))
        kept = ARCSpecies(label='ylide', smiles='[CH2-][P+](C)(C)C', keep_mol=True)
        kept.mol_from_xyz(xyz=ylene_xyz)
        self.assertEqual(self._symbols_of(kept), tuple(ylene_xyz['symbols']))
        self.assertTrue(are_coords_compliant_with_graph(ylene_xyz, kept.mol))

    def test_van_der_waals_complex_with_declared_fragments_is_accepted(self):
        """Test that bonds the perception adds between declared fragments do not reject a correct complex."""
        water_dimer_xyz = {'symbols': ('O', 'H', 'H', 'O', 'H', 'H'),
                           'isotopes': (16, 1, 1, 16, 1, 1),
                           'coords': ((-1.4639, 0.0, 0.1146), (-1.8109, 0.7640, -0.3668), (-0.4949, 0.0, 0.0731),
                                      (1.4296, 0.0, -0.1074), (1.7937, -0.7590, 0.3720), (1.7937, 0.7590, 0.3720))}
        spc = ARCSpecies(label='water_dimer', smiles='O.O', xyz=water_dimer_xyz, fragments=[[0, 1, 2], [3, 4, 5]])
        self.assertEqual(self._symbols_of(spc), tuple(water_dimer_xyz['symbols']))
        with self.assertRaises(SpeciesError):
            ARCSpecies(label='water_dimer', smiles='OO', xyz=water_dimer_xyz, fragments=[[0, 1, 2], [3, 4, 5]])

    def test_species_state_with_a_drifted_xyz_survives_serialization_and_copy(self):
        """Test that ARC's own saved state keeps its graph when its xyz has other connectivity."""
        dme_xyz = ARCSpecies(label='dme', smiles='COC').get_xyz()
        spc = ARCSpecies(label='etoh', smiles='CCO')
        spc.final_xyz = dme_xyz
        species_dict = spc.as_dict()
        self.assertIn('mol', species_dict)
        loaded = ARCSpecies(species_dict=species_dict)
        copied = spc.copy()
        for other in (loaded, copied):
            self.assertEqual(other.mol.to_smiles(), 'CCO')
            self.assertEqual(self._symbols_of(other), self._symbols_of(spc))
        with self.assertRaises(SpeciesError):
            ARCSpecies(label='etoh', smiles='CCO', xyz=dme_xyz)

    def test_cyclic_scissors_fragment_copy_keeps_its_graph(self):
        """Test that copying a cyclic BDE scissors fragment, whose xyz is the parent ring, keeps its graph."""
        ring = ARCSpecies(label='cyclohexane', smiles='C1CCCCC1')
        ring.final_xyz = ring.get_xyz()
        ring.bdes = [(1, 2)]
        fragments = ring.scissors(skip_conformers=True)
        cyclic = [fragment for fragment in fragments if fragment.label.endswith('_cyclic')]
        self.assertEqual(len(cyclic), 1)
        cyclic[0].initial_xyz = ring.final_xyz
        smiles = cyclic[0].mol.to_smiles()
        copied = cyclic[0].copy()
        self.assertEqual(copied.mol.to_smiles(), smiles)

    def test_triplet_xyz_that_matches_the_smiles_is_accepted(self):
        """Test that triplet and radical species with a matching xyz are still accepted."""
        o2_xyz = {'symbols': ('O', 'O'), 'isotopes': (16, 16), 'coords': ((0.0, 0.0, 0.6029), (0.0, 0.0, -0.6029))}
        ethyl_xyz = ARCSpecies(label='ethyl_ref', smiles='[CH2]C').get_xyz()
        o2 = ARCSpecies(label='O2', smiles='[O][O]', multiplicity=3, xyz=o2_xyz)
        self.assertEqual(o2.mol.multiplicity, 3)
        ethyl = ARCSpecies(label='ethyl', smiles='[CH2]C', xyz=ethyl_xyz)
        self.assertEqual(self._symbols_of(ethyl), tuple(ethyl_xyz['symbols']))
        for label, smiles, multiplicity, xyz in (('O2', '[O][O]', 3, o2_xyz), ('ethyl', '[CH2]C', 2, ethyl_xyz)):
            kept = ARCSpecies(label=label, smiles=smiles, multiplicity=multiplicity, keep_mol=True)
            kept.mol_from_xyz(xyz=xyz)
            self.assertEqual(self._symbols_of(kept), tuple(xyz['symbols']))

    def test_ts_mol_from_xyz_skips_isomorphism_enforcement(self):
        """Test that a TS accepts the perceived xyz-derived molecule even if a stored 2D graph disagrees."""
        xyz = {'symbols': ('O', 'O', 'H', 'C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
               'isotopes': (16, 16, 1, 12, 12, 12, 12, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
               'coords': ((1.570004, 0.919237, -0.063628), (2.346384, -0.215837, 0.116826),
                          (2.578713, -0.467096, -0.784756), (-0.673058, -1.117816, -1.045216),
                          (-0.76037, -0.036132, 0.001231), (-0.850886, -0.54288, 1.418092),
                          (-1.694638, 1.099253, -0.333714), (-1.612555, -1.681809, -1.088997),
                          (-0.491563, -0.700452, -2.03735), (0.122945, -1.827698, -0.811666),
                          (0.427835, 0.508898, -0.034066), (-0.034676, -1.231859, 1.641118),
                          (-1.795224, -1.080235, 1.568607), (-0.814118, 0.27711, 2.136337),
                          (-2.733958, 0.749029, -0.320335), (-1.610541, 1.910407, 0.391085),
                          (-1.494252, 1.501954, -1.327915))}
        adj = """multiplicity 2
1  O u0 p2 c0 {2,S} {17,S}
2  O u1 p2 c0 {1,S}
3  C u0 p0 c0 {4,S} {5,S} {6,S} {7,S}
4  C u0 p0 c0 {3,S} {8,S} {9,S} {10,S}
5  C u0 p0 c0 {3,S} {11,S} {12,S} {13,S}
6  C u0 p0 c0 {3,S} {14,S} {15,S} {16,S}
7  H u0 p0 c0 {3,S}
8  H u0 p0 c0 {4,S}
9  H u0 p0 c0 {4,S}
10 H u0 p0 c0 {4,S}
11 H u0 p0 c0 {5,S}
12 H u0 p0 c0 {5,S} {17,vdW}
13 H u0 p0 c0 {5,S}
14 H u0 p0 c0 {6,S}
15 H u0 p0 c0 {6,S}
16 H u0 p0 c0 {6,S}
17 H u0 p0 c0 {1,S} {12,vdW}"""

        mol_from_adj = Molecule().from_adjacency_list(adj)
        self.assertTrue(any(bond.is_van_der_waals() for bond in mol_from_adj.get_all_edges()),
                        'Expected the test adjlist to contain at least one vdW bond.')

        spc = ARCSpecies(label='TS0', adjlist=adj, xyz=xyz, is_ts=True, multiplicity=2, charge=0)
        self.assertFalse(any(bond.is_van_der_waals() for bond in spc.mol.get_all_edges()),
                         'TS ARCSpecies.mol should not retain vdW bonds from the input adjlist.')

    def test_consistent_atom_order(self):
        """Test that the atom order is preserved whether starting from SMILES or from xyz"""
        xyz9 = """O      -1.17310019   -0.30822930    0.16269772
                  N      -0.01862708    0.27606468   -0.23594145
                  O       0.88082996    0.08047613    0.75697323
                  O       1.92325833   -0.45682027    0.15869847
                  H      -1.40804717   -0.92667676   -0.57492397
                  H      -0.20145306    1.30427256   -0.27748999"""
        spc9 = ARCSpecies(label='S9', smiles='ONO[O]', xyz=xyz9)
        for atom, symbol in zip(spc9.mol.atoms, spc9.get_xyz()['symbols']):
            self.assertEqual(atom.symbol, symbol)
        for atom, symbol in zip(spc9.mol.atoms, ['O', 'N', 'O', 'O', 'H', 'H']):
            self.assertEqual(atom.symbol, symbol)
        h_index = 0
        for atom in spc9.mol.atoms:
            if atom.is_hydrogen():
                if not h_index:
                    self.assertEqual(list(atom.edges.keys())[0].element.symbol, 'O')
                    h_index += 1
                else:
                    self.assertEqual(list(atom.edges.keys())[0].element.symbol, 'N')

        spc1 = ARCSpecies(label='spc1', smiles='CCCO')
        xyz1 = spc1.get_xyz()
        for atom, symbol in zip(spc1.mol.atoms, xyz1['symbols']):
            self.assertEqual(atom.symbol, symbol)

        xyz2 = """C      -0.37147383   -0.54225753    0.07779977
                  C       0.99011397    0.11006088   -0.10715587
                  H      -0.33990169   -1.22256017    0.93731544
                  H      -0.60100180   -1.16814809   -0.79292035
                  H       1.26213386    0.70273091    0.77209458
                  O       1.96607463   -0.90691160   -0.28642183
                  H       0.99631715    0.75813344   -0.98936747
                  H      -1.27803075    1.09840370    1.16400304
                  C      -1.46891192    0.48768649    0.27579733
                  H      -2.43580767   -0.00829320    0.40610628
                  H      -1.54270451    1.15356356   -0.58992943
                  H       2.82319256   -0.46240839   -0.40178723"""
        spc2 = ARCSpecies(label='spc2', xyz=xyz2)
        for i, atom in enumerate(spc2.mol.atoms):
            self.assertEqual(atom.symbol, spc2.get_xyz()['symbols'][i])

        n3_xyz = """N      -1.1997440839    -0.1610052059     0.0274738287
                    H      -1.4016624407    -0.6229695533    -0.8487034080
                    H      -0.0000018759     1.2861082773     0.5926077870
                    N       0.0000008520     0.5651072858    -0.1124621525
                    H      -1.1294692206    -0.8709078271     0.7537518889
                    N       1.1997613019    -0.1609980472     0.0274604887
                    H       1.1294795781    -0.8708998550     0.7537444446
                    H       1.4015274689    -0.6230592706    -0.8487058662"""
        spc3 = ARCSpecies(label='N3', xyz=n3_xyz, multiplicity=1, smiles='NNN')
        for i, atom in enumerate(spc3.mol.atoms):
            self.assertEqual(atom.symbol, spc3.get_xyz()['symbols'][i])
        spc3.generate_conformers()
        self.assertEqual(len(spc3.conformers), 9)

        xyz4 = """O      -1.48027320    0.36597456    0.41386552
                  C      -0.49770656   -0.40253648   -0.26500019
                  C       0.86215119    0.24734211   -0.11510338
                  H      -0.77970114   -0.46128090   -1.32025907
                  H      -0.49643724   -1.41548311    0.14879346
                  H       0.84619526    1.26924854   -0.50799415
                  H       1.14377239    0.31659216    0.94076336
                  H       1.62810781   -0.32407050   -0.64676910
                  H      -1.22610851    0.40421362    1.35170355"""
        spc4 = ARCSpecies(label='CCO', smiles='CCO', xyz=xyz4)  # define from xyz for consistent atom order
        for atom1, atom2 in zip(spc4.mol.atoms, spc4.mol_list[0].atoms):
            self.assertEqual(atom1.symbol, atom2.symbol)
        for i, atom in enumerate(spc4.mol.atoms):
            self.assertEqual(atom.symbol, spc4.get_xyz()['symbols'][i])

        xyz5 = {'symbols': ('S', 'O', 'O', 'O', 'C', 'C', 'H', 'H', 'H', 'H'),
                'isotopes': (32, 16, 16, 16, 12, 12, 1, 1, 1, 1),
                'coords': ((0.35915171, 1.99254721, 1.1849049),
                           (0.40385373, -0.65769862, 1.03431374),
                           (-1.23178399, -0.59559801, -1.39114493),
                           (0.6901556, -1.65712867, 0.01239391),
                           (-0.0426136, 0.49595776, 0.40364219),
                           (-0.80103934, 0.51314044, -0.70610325),
                           (-1.17387862, 1.41490429, -1.17716515),
                           (0.95726719, 1.46882836, 2.26423536),
                           (-0.83008868, -1.36939497, -0.94170868),
                           (1.65888059, -1.54205855, 0.02674995))}
        spc5 = ARCSpecies(label='chiral1', smiles='SC(OO)=CO', xyz=xyz5)
        for atom, symbol in zip(spc5.mol.atoms, xyz5['symbols']):
            self.assertEqual(atom.symbol, symbol)

        xyz6 = """C                  0.50180491   -0.93942231   -0.57086745
        C                  0.01278145    0.13148427    0.42191407
        H                  0.28549447    0.06799101    1.45462711
        H                  1.44553946   -1.32386345   -0.24456986
        H                  0.61096295   -0.50262210   -1.54153222
        H                 -0.24653265    2.11136864   -0.37045418
        C                 -0.86874485    1.29377369   -0.07163907
        H                 -0.21131163   -1.73585284   -0.61629002
        H                 -1.51770930    1.60958621    0.71830245
        H                 -1.45448167    0.96793094   -0.90568876"""
        spc6 = ARCSpecies(label='C[CH]C', smiles='C[CH]C', xyz=xyz6)
        for atom, symbol in zip(spc6.mol.atoms, spc6.get_xyz()['symbols']):
            self.assertEqual(atom.symbol, symbol)
        for atom, symbol in zip(spc6.mol.atoms, ['C', 'C', 'H', 'H', 'H', 'H', 'C', 'H', 'H', 'H']):
            self.assertEqual(atom.symbol, symbol)

        xyz7 = """C                  0.42854493    1.37396218   -0.06378771
                  H                  0.92258324    0.49575491   -0.42375735
                  C                  1.14683468    2.48797667    0.21834452
                  H                  0.65279661    3.36618328    0.57831609
                  C                  2.67411846    2.48994130    0.02085939
                  H                  3.00074251    3.47886113   -0.22460814
                  O                  3.01854194    1.59675339   -1.04144368
                  H                  3.97061495    1.59797810   -1.16455130
                  N                  3.32919606    2.05137935    1.26159979
                  H                  3.08834048    2.67598628    2.00446907
                  O                 -0.98964750    1.37213874    0.11958876
                  H                 -1.39314061    0.77169906   -0.51149404
                  O                  4.67796616    2.05311435    1.08719734
                  H                  5.10577193    1.76670654    1.89747679"""
        spc7 = ARCSpecies(label='spc7', smiles='OC=CC(O)NO', xyz=xyz7)
        for atom, symbol in zip(spc7.mol.atoms, spc7.get_xyz()['symbols']):
            self.assertEqual(atom.symbol, symbol)
        for atom, symbol in zip(spc7.mol.atoms, ['C', 'H', 'C', 'H', 'C', 'H', 'O', 'H', 'N', 'H', 'O', 'H', 'O', 'H']):
            self.assertEqual(atom.symbol, symbol)

        xyz8 = {'coords': ((0.02724478716956233, 0.6093829407458188, 0.0),
                           (-1.3946381818031768, -0.24294788636871906, 0.0),
                           (1.3673933946336125, -0.36643505437710233, 0.0)),
                'isotopes': (32, 16, 16), 'symbols': ('S', 'O', 'O')}
        spc8 = ARCSpecies(label='SO2', smiles='[O][S]=O', xyz=xyz8)
        for atom, symbol in zip(spc8.mol.atoms, spc8.get_xyz()['symbols']):
            self.assertEqual(atom.symbol, symbol)
        for atom, symbol in zip(spc8.mol.atoms, ['S', 'O', 'O']):
            self.assertEqual(atom.symbol, symbol)

    def test_get_radius(self):
        """Test determining the species radius"""
        spc1 = ARCSpecies(label='r1', smiles='O=C=O')
        self.assertAlmostEqual(spc1.radius, 2.065000, 5)

        spc2 = ARCSpecies(label='r2', smiles='CCCCC')
        self.assertAlmostEqual(spc2.radius, 3.734040, 5)

        spc3 = ARCSpecies(label='r3', smiles='CCO')
        self.assertAlmostEqual(spc3.radius, 2.495184, 5)

        xyz = """
        C       0.05984800   -0.62319600    0.00000000
        H      -0.46898100   -1.02444400    0.87886100
        H      -0.46898100   -1.02444400   -0.87886100
        H       1.08093800   -1.00826200    0.00000000
        N       0.05980600    0.81236000    0.00000000
        H      -0.92102100    1.10943400    0.00000000
        """
        spc4 = ARCSpecies(label='r4', xyz=xyz)
        self.assertAlmostEqual(spc4.radius, 1.81471201, 5)

    def test_check_xyz(self):
        """Test the check_xyz() function"""
        xyz1 = """C       0.62797113   -0.03193934   -0.15151370
C       1.35170118   -1.00275231   -0.48283333
O      -0.67437022    0.01989281    0.16029161
H      -1.14812497    0.95492850    0.42742905
H      -1.27300665   -0.88397696    0.14797321
H       1.11582953    0.94384729   -0.10134685"""
        xyz_dict1 = str_to_xyz(xyz1)
        self.assertTrue(check_xyz(xyz_dict1, multiplicity=2, charge=0))
        self.assertFalse(check_xyz(xyz_dict1, multiplicity=1, charge=0))
        self.assertFalse(check_xyz(xyz_dict1, multiplicity=2, charge=1))
        self.assertTrue(check_xyz(xyz_dict1, multiplicity=1, charge=-1))

        bad_xyz = {'symbols': ('O', 'Xx'), 'isotopes': (16, 1),
                   'coords': ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))}
        with self.assertRaises(SpeciesError):
            check_xyz(bad_xyz, multiplicity=1, charge=0)

    def test_check_xyz_isomorphism(self):
        """Test the check_xyz_isomorphism() method"""
        xyz1 = """C  -1.9681540   0.0333440  -0.0059220
                  C  -0.6684360  -0.7562450   0.0092140
                  C   0.5595480   0.1456260  -0.0036480
                  O   0.4958540   1.3585920   0.0068500
                  N   1.7440770  -0.5331650  -0.0224050
                  H  -2.8220500  -0.6418490   0.0045680
                  H  -2.0324190   0.6893210   0.8584580
                  H  -2.0300690   0.6574940  -0.8939330
                  H  -0.6121640  -1.4252590  -0.8518010
                  H  -0.6152180  -1.3931710   0.8949150
                  H   1.7901420  -1.5328370   0.0516350
                  H   2.6086580  -0.0266360   0.0403330"""
        spc1 = ARCSpecies(label='propanamide1', smiles='CCC(=O)N', xyz=xyz1)
        spc1.final_xyz = spc1.conformers[0]
        is_isomorphic1 = spc1.check_xyz_isomorphism()
        self.assertTrue(is_isomorphic1)

        xyz2 = """C   0.6937910  -0.8316510   0.0000000
                  O   0.2043990  -1.9431180   0.0000000
                  N   0.0000000   0.3473430   0.0000000
                  C  -1.4529360   0.3420060   0.0000000
                  C   0.6724520   1.6302410   0.0000000
                  H   1.7967050  -0.6569720   0.0000000
                  H  -1.7909050  -0.7040620   0.0000000
                  H  -1.8465330   0.8552430   0.8979440
                  H  -1.8465330   0.8552430  -0.8979440
                  H   1.7641260   1.4761740   0.0000000
                  H   0.4040540   2.2221690  -0.8962980
                  H   0.4040540   2.2221690   0.8962980"""  # dimethylformamide, O=CN(C)C
        spc2 = ARCSpecies(label='propanamide2', smiles='CCC(=O)N', xyz=xyz1)  # define w/ the correct xyz
        spc2.final_xyz = str_to_xyz(xyz2)  # set .final_xyz to the incorrect isomer

        spc2.conf_is_isomorphic = True  # set to True so that isomorphism is strictly enforced
        is_isomorphic2 = spc2.check_xyz_isomorphism()
        self.assertFalse(is_isomorphic2)

        is_isomorphic3 = spc2.check_xyz_isomorphism(allow_nonisomorphic_2d=True)
        self.assertTrue(is_isomorphic3)

        xyz4 = """N       2.25402700    0.45886100    0.16098200
                  C       0.96879200    0.14668800    0.06929300
                  C       0.01740100    1.20875600   -0.00119800
                  H       0.40464100    2.21851400    0.02457300
                  C      -1.33137900    0.96373600   -0.09758800
                  C      -1.81578100   -0.35215900   -0.12971800
                  C      -0.87660400   -1.35782200   -0.06021800
                  C       0.46214300   -1.20057200    0.03562800
                  H       2.81718400   -0.39044400    0.20315600
                  H      -2.03062400    1.78920300   -0.14948800
                  H      -2.87588800   -0.55598400   -0.20545500
                  H       1.15316700   -2.03432300    0.08695500"""
        spc4 = ARCSpecies(label='anilino_radical_BDE_7_12_A', smiles='N=C1[CH]C=C[C]=C1', xyz=xyz4)
        spc4.final_xyz = check_xyz_dict(xyz4)
        is_isomorphic4 = spc4.check_xyz_isomorphism()
        self.assertTrue(is_isomorphic4)

        xyz5 = """C       0.08059628    1.32037195   -0.29800610
                  C      -1.28794158    1.26062641   -0.03029704
                  C      -1.89642539    0.02969442    0.21332426
                  C      -1.13859198   -1.14110023    0.18344613
                  C       0.23092154   -1.08214781   -0.08393383
                  C       0.84282867    0.15119681   -0.31285027
                  O       2.17997981    0.29916802   -0.59736431
                  O       2.90066125   -0.82056323   -0.00921949
                  H       0.55201906    2.27952184   -0.49410221
                  H      -1.87925130    2.17240519   -0.01581738
                  H      -2.96278939   -0.01860646    0.41888241
                  H      -1.61463364   -2.10195688    0.36125669
                  H       0.80478689   -2.00346200   -0.12519327"""
        with self.assertRaises(SpeciesError):
            ARCSpecies(label='c1ccccc1OO', smiles='c1ccccc1OO', xyz=xyz5)

    def test_bdes_accepts_the_bare_all_h_string(self):
        """Test that bdes='all_h' is normalized to ['all_h'] and survives a dict round trip"""
        spc = ARCSpecies(label='ethane', smiles='CC', bdes='all_h')
        self.assertEqual(spc.bdes, ['all_h'])
        restored = ARCSpecies(species_dict=spc.as_dict())
        self.assertEqual(restored.bdes, ['all_h'])
        self.assertEqual(ARCSpecies(species_dict={**spc.as_dict(), 'bdes': 'all_h'}).bdes, ['all_h'])
        self.assertEqual(ARCSpecies(label='ethane', smiles='CC', bdes=[(1, 2)]).bdes, [(1, 2)])
        with self.assertRaises(SpeciesError):
            ARCSpecies(label='ethane', smiles='CC', bdes='all')

    def test_scissors(self):
        """Test the scissors method in Species"""
        ch3oc2h5_xyz = """C  1.3324310  1.2375310  0.0000000
                          O  0.0018390  0.7261240  0.0000000
                          C  0.0000000 -0.7039850  0.0000000
                          C -1.4484340 -1.1822370  0.0000000
                          H  1.2595400  2.3362390  0.0000000
                          H  1.8883830  0.9070030  0.9017920
                          H  1.8883830  0.9070030 -0.9017920
                          H  0.5387190 -1.0786510 -0.8972750
                          H  0.5387190 -1.0786510  0.8972750
                          H -1.4840700 -2.2862140  0.0000000
                          H -1.9741850 -0.8117890  0.8963760
                          H -1.9741850 -0.8117890 -0.8963760"""
        ch3oc2h5 = ARCSpecies(label='ch3oc2h5', smiles='COCC', xyz=ch3oc2h5_xyz, bdes=[(1, 2)])
        ch3oc2h5.final_xyz = ch3oc2h5.conformers[0]

        resulting_species = ch3oc2h5.scissors()
        self.assertEqual(len(resulting_species), 2)
        for spc in resulting_species:
            self.assertIn(spc.label, ['ch3oc2h5_BDE_1_2_A', 'ch3oc2h5_BDE_1_2_B'])
            self.assertIn(spc.mol.to_smiles(), ['CC[O]', '[CH3]'])

        ch3oc2h5.bdes = ['all_h']
        resulting_species = ch3oc2h5.scissors()
        self.assertEqual(len(resulting_species), 9)  # inc. H
        self.assertIn('H', [spc.label for spc in resulting_species])
        xyz1 = """C       1.37610855    1.22086621   -0.01539125
                  O       0.04551655    0.70945921   -0.01539125
                  C       0.04367755   -0.72064979   -0.01539125
                  C      -1.40475645   -1.19890179   -0.01539125
                  H       1.30321755    2.31957421   -0.01539125
                  H       1.93206055    0.89033821    0.88640075
                  H       0.58239655   -1.09531579   -0.91266625
                  H       0.58239655   -1.09531579    0.88188375
                  H      -1.44039245   -2.30287879   -0.01539125
                  H      -1.93050745   -0.82845379    0.88098475
                  H      -1.93050745   -0.82845379   -0.91176725"""
        self.assertTrue(any([almost_equal_coords_lists(str_to_xyz(xyz1), spc.conformers) for spc in resulting_species]))
        self.assertEqual(resulting_species[0].multiplicity, 2)
        self.assertEqual(resulting_species[0].multiplicity, 2)

        ch3ch2o_xyz = """C  1.0591720 -0.5840990  0.0000000
                         C  0.0000000  0.5217430  0.0000000
                         O -1.3168640  0.0704390  0.0000000
                         H  2.0740310 -0.1467690  0.0000000
                         H  0.9492620 -1.2195690  0.8952700
                         H  0.9492620 -1.2195690 -0.8952700
                         H  0.1036620  1.1982630  0.8800660
                         H  0.1036620  1.1982630 -0.8800660"""
        ch3ch2o = ARCSpecies(label='ch3ch2o', smiles='CC[O]', xyz=ch3ch2o_xyz, multiplicity=2, bdes=[(1, 2)])
        ch3ch2o.final_xyz = ch3ch2o.conformers[0]
        spc1, spc2 = ch3ch2o.scissors()
        self.assertEqual(spc1.mol.to_smiles(), '[CH3]')
        expected_conformer0 = {'symbols': ('C', 'O', 'H', 'H'), 'isotopes': (12, 16, 1, 1),
                               'coords': ((0.6948946528715227, 0.1950960079388373, 0.0),
                                          (-0.6219693471284773, -0.2562079920611626, 0.0),
                                          (0.7985566528715228, 0.8716160079388374, 0.880066),
                                          (0.7985566528715228, 0.8716160079388374, -0.880066))}
        self.assertTrue(almost_equal_coords_lists(spc2.conformers[0], expected_conformer0))
        self.assertEqual(spc2.multiplicity, 3)
        self.assertEqual(spc1.multiplicity, 2)

        xyz0 = """ C                  2.66919769   -3.26620310   -0.74374716
                   H                  2.75753007   -4.15036595   -1.33567513
                   H                  1.77787951   -3.31806642   -0.15056757
                   H                  3.52403140   -3.18425165   -0.10554699
                   O                  2.58649229   -2.11402779   -1.57991769
                   N                  1.53746313   -2.25602697   -2.43070981
                   H                  1.84309991   -2.72880952   -3.25551907
                   S                  0.92376743   -0.70765861   -2.81176827
                   C                  0.24515773   -0.06442163   -1.29416377
                   H                  0.49440635   -0.20089032   -0.26642534
                   C                  0.91953671    1.90163977   -2.36604187
                   H                  1.60635907    2.48833509   -2.94076293
                   H                  1.05606550    1.06933422   -3.02405448
                   C                 -0.52564195    1.78158435   -2.66011055
                   H                 -0.65465370    1.24680889   -3.58012497
                   H                 -1.05821524    2.70904379   -2.74109386
                   C                 -0.94377584    0.94856998   -1.47293837
                   H                 -1.88836228    0.48072549   -1.65625619
                   H                 -1.02428550    1.53977616   -0.58246004
                   O                  1.32323842    0.95413994   -1.37785658"""
        spc0 = ARCSpecies(label='0', smiles='CONSC1OCCC1', xyz=xyz0, bdes=[(6, 8), 'all_h'])
        spc0.final_xyz = spc0.conformers[0]
        spc_list = spc0.scissors()
        self.assertEqual(len(spc_list), 14)  # 11 H's, one H species, two non-H cut fragments
        for spc in spc_list:
            self.assertTrue(check_isomorphism(mol1=spc.mol,
                                              mol2=perceive_molecule_from_xyz(xyz=spc.conformers[0],
                                                                      multiplicity=spc.multiplicity,
                                                                      charge=spc.charge)))
        self.assertTrue(any(spc.mol.to_smiles() == 'CO[NH]' for spc in spc_list))

        cycle = ARCSpecies(label="cycle", smiles="C1CC1")
        cycle.bdes = [(1, 2)]
        cycle.final_xyz = cycle.get_xyz()
        cycle_scissors = cycle.scissors()
        cycle_scissors[0].mol.update(sort_atoms=False)
        self.assertTrue(cycle_scissors[0].mol.is_isomorphic(ARCSpecies(label="check",smiles ="[CH2]C[CH2]").mol))
        self.assertEqual(len(cycle_scissors), 1)

        benzyl_alcohol = ARCSpecies(label='benzyl_alcohol', smiles='c1ccccc1CO',
                                    xyz="""O       2.64838903    0.03033680    1.02963866
                                           C       2.08223673   -0.09327854   -0.26813441
                                           C       0.58011672   -0.03951284   -0.19914397
                                           C      -0.09047623    1.18918897   -0.26985124
                                           C      -0.16442536   -1.21163631   -0.00891767
                                           C      -1.48186739    1.24136671   -0.17379396
                                           C      -2.21381021    0.06846364    0.00253129
                                           C      -1.55574847   -1.15724814    0.08689917
                                           H       2.47222737    0.71379644   -0.89724902
                                           H       2.41824638   -1.03876722   -0.70676479
                                           H       0.46950724    2.11319745   -0.39919154
                                           H      -1.99496868    2.19776599   -0.23432175
                                           H      -3.29735459    0.10998171    0.07745660
                                           H      -2.12646340   -2.07132623    0.22966400
                                           H       0.33744916   -2.17418164    0.06678265
                                           H       1.91694170    0.12185320    1.66439598""")
        benzyl_alcohol.bdes = [(7, 13)]
        benzyl_alcohol.final_xyz = benzyl_alcohol.get_xyz()
        species = benzyl_alcohol.scissors(sort_atom_labels=True)
        for spc in species:
            if spc.label != 'H':
                for i, atom in enumerate(spc.mol.atoms):
                    if atom.radical_electrons:
                        self.assertEqual(i, 6)

        dioxane = ARCSpecies(label="1_4_dioxane",
                             smiles="O1CCOCC1",
                             bdes=['all_h', (1, 2), (2, 3)],
                             xyz="""C       0.76422800    1.11776800    0.30323800
                                    C       1.35370300   -0.27043400    0.14047400
                                    O       0.40406000   -1.25943500    0.47642000
                                    C      -0.76422800   -1.11776800   -0.30323800
                                    C      -1.35370300    0.27043300   -0.14047400
                                    O      -0.40406000    1.25943500   -0.47642000
                                    H       1.46830100    1.87912700   -0.03427600
                                    H       0.53133100    1.29562500    1.36278900
                                    H       1.68661400   -0.40822800   -0.89814000
                                    H       2.20781000   -0.40849000    0.80435700
                                    H      -1.46830100   -1.87912700    0.03427600
                                    H      -0.53133100   -1.29562500   -1.36278900
                                    H      -2.20781000    0.40849000   -0.80435700
                                    H      -1.68661400    0.40822800    0.89814000""")
        dioxane.final_xyz = dioxane.get_xyz()
        species = dioxane.scissors()
        self.assertEqual(sorted([spc.label for spc in species]),
                         ['1_4_dioxane_BDE_1_2_cyclic',
                          '1_4_dioxane_BDE_1_7_A',
                          '1_4_dioxane_BDE_1_8_A',
                          '1_4_dioxane_BDE_2_10_A',
                          '1_4_dioxane_BDE_2_3_cyclic',
                          '1_4_dioxane_BDE_2_9_A',
                          '1_4_dioxane_BDE_4_11_A',
                          '1_4_dioxane_BDE_4_12_A',
                          '1_4_dioxane_BDE_5_13_A',
                          '1_4_dioxane_BDE_5_14_A',
                          'H'])

        oh = ARCSpecies(label='OH', smiles='[OH]',
                        xyz="""O       0.00000000    0.00000000    0.61310000
                               H       0.00000000    0.00000000   -0.61310000""")
        oh.bdes = [(1, 2)]
        oh.final_xyz = oh.get_xyz()
        species = oh.scissors(sort_atom_labels=True)
        for spc in species:
            if spc.label != 'H':
                self.assertEqual(len(spc.mol.atoms), 1)
                self.assertEqual(spc.mol.atoms[0].element.symbol, 'O')
                self.assertEqual(spc.get_xyz()['symbols'][0], 'O')

        p_1_xyz = {'symbols': ('O', 'Cl'), 'isotopes': (16, 35),
                   'coords': ((0.8407400963991551, 0.0, 0.0), (-0.8407400963991551, 0.0, 0.0))}
        spc1 = ARCSpecies(label="R3-X2", smiles="[O]Cl", xyz=p_1_xyz, bdes=[(1, 2)])
        spc1.final_xyz = spc1.get_xyz()
        cuts = spc1.scissors()
        self.assertEqual(len(cuts), 2)
        for cut in cuts:
            self.assertEqual(cut.mol.atoms[0].element.symbol, cut.get_xyz()['symbols'][0])

    def test_keeping_atomic_order_in_scissors(self):
        """Test that the atomic order in a species mol and xyz is consistent after calling scissors()."""
        spc_1 = ARCSpecies(label='S1', smiles='CCC#C',
                           xyz={'symbols': ('C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H'),
                                'isotopes': (12, 12, 12, 12, 1, 1, 1, 1, 1, 1),
                                'coords': ((-0.22032194786403442, -0.6081536542645684, -0.3243969736484967),
                                           (-1.2271950358465793, 0.46040917059722275, 0.06619944696246732),
                                           (1.1462964548265038, -0.21366678532056899, 0.04350224050830066),
                                           (2.2645741718668058, 0.10557490883133323, 0.3428144021119964),
                                           (-0.4797991147421434, -1.5506603495373987, 0.17036425020095783),
                                           (-0.2771570589284261, -0.7841142464365669, -1.4043245574184129),
                                           (-0.9980289759435756, 1.4026910109837285, -0.4414666851988214),
                                           (-1.2115740302172682, 0.6430020722518816, 1.1462571145214786),
                                           (-2.245373007873077, 0.1642726986342582, -0.20898323044004946),
                                           (3.256912447879436, 0.3890546132622597, 0.6085111133972021))})
        for atom, symbol in zip(spc_1.mol.atoms, spc_1.get_xyz()['symbols']):
            self.assertEqual(atom.element.symbol, symbol)
        spc_1.final_xyz = spc_1.get_xyz()
        spc_1.bdes = [(1, 5)]
        frags = spc_1.scissors()
        for frag in frags:
            for atom, symbol in zip(frag.mol.atoms, frag.get_xyz()['symbols']):
                self.assertEqual(atom.element.symbol, symbol)

    def test_net_charged_species(self):
        """Test that we can define, process, and manipulate ions"""
        nh4 = ARCSpecies(label='NH4', smiles='[NH4+]', charge=1)
        nh4.determine_multiplicity(smiles='', adjlist='', mol=None)
        self.assertEqual(nh4.multiplicity, 1)

        cation1 = ARCSpecies(label='OCCCOH2', smiles='OCCC[OH2+]', charge=1)
        cation1.determine_multiplicity(smiles='', adjlist='', mol=None)
        self.assertEqual(cation1.multiplicity, 1)
        self.assertEqual(cation1.charge, 1)
        cation1.generate_conformers()
        self.assertTrue(len(cation1.conformers))

        cation2 = ARCSpecies(label='C(C)(C)C[NH2+]CO', smiles='C(C)(C)C[NH2+]CO', charge=1)
        cation2.determine_multiplicity(smiles='', adjlist='', mol=None)
        self.assertEqual(cation2.multiplicity, 1)
        self.assertEqual(cation2.charge, 1)
        cation2.generate_conformers()
        self.assertEqual(len(cation2.conformers), 10)

        anion = ARCSpecies(label='CCC(=O)[O-]', smiles='CCC(=O)[O-]', charge=-1)
        anion.determine_multiplicity(smiles='', adjlist='', mol=None)
        self.assertEqual(anion.multiplicity, 1)
        self.assertEqual(anion.charge, -1)
        anion.generate_conformers()
        self.assertTrue(len(anion.conformers))

        anion_rad = ARCSpecies(label='[CH2]CC(=O)[O-]', smiles='[CH2]CC(=O)[O-]', charge=-1)
        anion_rad.determine_multiplicity(smiles='', adjlist='', mol=None)
        self.assertEqual(anion_rad.multiplicity, 2)
        self.assertEqual(anion_rad.charge, -1)
        anion_rad.generate_conformers()
        self.assertTrue(len(anion_rad.conformers))

        cation_rad = ARCSpecies(label='C1=[C]C=C([NH3])C=C1', smiles='C1=[C]C=C([NH3+])C=C1', charge=1)
        cation_rad.determine_multiplicity(smiles='', adjlist='', mol=None)
        self.assertEqual(cation_rad.multiplicity, 2)
        self.assertEqual(cation_rad.charge, 1)
        cation_rad.generate_conformers()
        self.assertTrue(len(cation_rad.conformers))

    def test_determine_multiplicity(self):
        """Test determining a species multiplicity"""
        h_rad = ARCSpecies(label='H', smiles='[H]')
        self.assertEqual(h_rad.multiplicity, 2)

        n2 = ARCSpecies(label='N#N', smiles='N#N')
        self.assertEqual(n2.multiplicity, 1)

        methyl_peroxyl = ARCSpecies(label='CH3OO', smiles='CO[O]')
        self.assertEqual(methyl_peroxyl.multiplicity, 2)

        ch_ts = ARCSpecies(label='C--H-TS', xyz='C 0 0 0\nH 1 2 5', is_ts=True)
        self.assertEqual(ch_ts.multiplicity, 2)

        ts_1_xyz = """H -2.99394700  1.00970200  0.09451400
                      O -4.10192200  0.13578500 -0.05953100
                      H -4.43761000 -0.35213100  0.70859500
                      C -2.22272000  0.16048700 -0.01004900
                      O -1.59892700 -0.79618100  0.08758500"""
        ts_1_spc = ARCSpecies(label='TS1', is_ts=True, xyz=ts_1_xyz)
        self.assertEqual(ts_1_spc.multiplicity, 1)

        ts_1_spc_from_dict = ARCSpecies(species_dict={'label': 'TS1', 'is_ts': True, 'xyz': ts_1_xyz})
        self.assertEqual(ts_1_spc_from_dict.multiplicity, 1)

        # Test a known doublet TS from a Gaussian output file (NH3 + H = NH2 + H2).
        # Verify that xyz-based electron counting (11 electrons → mult 2) wins over mol.multiplicity.
        ts_doublet_path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH3+H=NH2+H2.out')
        ts_doublet = ARCSpecies(label='TS_NH3+H', is_ts=True, xyz=ts_doublet_path)
        self.assertIsNotNone(ts_doublet.mol)
        self.assertEqual(ts_doublet.multiplicity, 2)
        # Simulate a mol that incorrectly perceives multiplicity as 1, and verify xyz detection still gives 2.
        ts_doublet.multiplicity = None
        ts_doublet.mol.multiplicity = 1
        ts_doublet.determine_multiplicity_from_xyz()
        self.assertEqual(ts_doublet.multiplicity, 2)

    def test_process_completed_tsg_queue_jobs_attributes_method(self):
        """A queue TS-guess job that emits a .log must attribute its guess to the adapter that ran it
        (e.g. 'qst2'), not a hard-coded 'orca_neb' — several queue adapters (orca_neb, qst2) emit a
        .log, so the method label must be passed through, not assumed."""
        ts = ARCSpecies(label='TS0', is_ts=True)
        log = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        ts.process_completed_tsg_queue_jobs(path=log, method='qst2')
        self.assertTrue(any(tsg.method == 'qst2' for tsg in ts.ts_guesses))
        self.assertFalse(any(tsg.method == 'orca_neb' for tsg in ts.ts_guesses))
        self.assertEqual([tsg.success for tsg in ts.ts_guesses], [True])
        self.assertIsNotNone(ts.ts_guesses[0].opt_xyz or ts.ts_guesses[0].initial_xyz)

    def test_cluster_tsgs(self):
        """Test the cluster_tsgs() method."""
        xyz_1 = """N       0.9177905887     0.5194617797     0.0000000000
                   H       1.8140204898     1.0381941417     0.0000000000
                   H      -0.4763167868     0.7509348722     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000000
                   N      -1.4430010939     0.0274543367     0.0000000000
                   H      -0.6371484821    -0.7497769134     0.0000000000
                   H      -2.0093636431     0.0331190314    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""
        xyz_2 = """N       0.9177905899     0.5194617794     0.0000000010
                   H       1.8140204898     1.0381941417     0.0000000055
                   H      -0.4763167868     0.7509348792     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000010
                   N      -1.4430010939     0.0274543357     0.0000000055
                   H      -0.6371484821    -0.7497769124     0.0000000020
                   H      -2.0093636433     0.0331190312    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""  # Similar but not identical to xyz_1.
        xyz_3 = """N       9.9177905887     0.5194617797     0.0000000000
                   H       1.8140204898     1.0381941417     0.0000000000
                   H      -0.4763167868     0.7509348722     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000000
                   N      -1.4430010939     0.0274543367     0.0000000000
                   H      -0.6371484821    -0.7497769134     0.0000000000
                   H      -2.0093636431     0.0331190314    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""  # Different from xyz_1 and xyz_2.
        spc_1 = ARCSpecies(label='TS_1', is_ts=True)
        spc_1.ts_guesses = [TSGuess(index=0, method='user guess 0', xyz=xyz_1),
                            TSGuess(index=1, method='KinBot', success=True, xyz=xyz_2),
                            TSGuess(index=2, method='KinBot', success=True, xyz=xyz_2),
                            TSGuess(index=3, method='GCN', success=True, xyz=xyz_3),
                            ]
        for tsg in spc_1.ts_guesses:
            tsg.execution_time = '00:00:02'
        self.assertEqual(len(spc_1.ts_guesses), 4)
        spc_1.cluster_tsgs()
        self.assertEqual(len(spc_1.ts_guesses), 2)
        self.assertEqual(spc_1.ts_guesses[0].method, 'user guess 0')
        self.assertEqual(spc_1.ts_guesses[0].execution_time, '00:00:02')
        self.assertEqual(spc_1.ts_guesses[0].index, 0)
        self.assertEqual(spc_1.ts_guesses[1].method, 'gcn')
        self.assertEqual(spc_1.ts_guesses[1].execution_time, '00:00:02')
        self.assertEqual(spc_1.ts_guesses[1].index, 3)
        spc_2 = ARCSpecies(label='TS_2', is_ts=True)
        for i in range(12):
            path = os.path.join(ARC_TESTING_PATH, 'TS_confs', f'TS0_conf_{i}_input.gjf')  # input geometry
            spc_2.ts_guesses.append(TSGuess(index=i,
                                            method='heuristics',
                                            method_index=i,
                                            xyz=str_to_xyz(path),
                                            ))
            spc_2.ts_guesses[-1].execution_time = '00:00:01'
        self.assertEqual(len(spc_2.ts_guesses), 12)
        spc_2.cluster_tsgs()
        self.assertEqual(len(spc_2.ts_guesses), 12)  # Expect input geometries to be distinct.

        spc_3 = ARCSpecies(label='TS_3', is_ts=True)
        for i in range(12):
            path = os.path.join(ARC_TESTING_PATH, 'TS_confs', f'TS0_conf_{i}.out')
            spc_3.ts_guesses.append(TSGuess(index=i,
                                            method='heuristics',
                                            method_index=i,
                                            xyz=str_to_xyz(path),
                                            ))
            spc_3.ts_guesses[-1].execution_time = '00:00:01'
        self.assertEqual(len(spc_3.ts_guesses), 12)
        spc_3.cluster_tsgs()
        self.assertEqual(len(spc_3.ts_guesses), 6)
        indices = [cluster.index for cluster in spc_3.ts_guesses]
        self.assertEqual(indices, [0, 1, 2, 4, 7, 9])

        spc_3 = ARCSpecies(label='TS_3', is_ts=True)
        for i in range(12):
            path = os.path.join(ARC_TESTING_PATH, 'TS_confs', f'TS0_conf_{i}.out')
            spc_3.ts_guesses.append(TSGuess(index=i,
                                            method='heuristics',
                                            method_index=i,
                                            energy=parse_e_elect(path),
                                            xyz=str_to_xyz(path),
                                            ))
            spc_3.ts_guesses[-1].execution_time = '00:00:01'
        self.assertEqual(len(spc_3.ts_guesses), 12)
        spc_3.cluster_tsgs()
        self.assertEqual(len(spc_3.ts_guesses), 6)

    def test_cluster_tsgs_preserves_path_search_source_log(self):
        """A geometry-only guess (GCN) that wins dedup must retain a merged
        path-search source's log path in ``method_source_paths`` so
        path-search provenance survives clustering (benchmark reaction_06).
        Selection is unchanged: the winner is still GCN."""
        xyz_a = """N       0.9177905887     0.5194617797     0.0000000000
                   H       1.8140204898     1.0381941417     0.0000000000
                   H      -0.4763167868     0.7509348722     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000000
                   N      -1.4430010939     0.0274543367     0.0000000000
                   H      -0.6371484821    -0.7497769134     0.0000000000
                   H      -2.0093636431     0.0331190314    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""
        xyz_b = """N       0.9177905899     0.5194617794     0.0000000010
                   H       1.8140204898     1.0381941417     0.0000000055
                   H      -0.4763167868     0.7509348792     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000010
                   N      -1.4430010939     0.0274543357     0.0000000055
                   H      -0.6371484821    -0.7497769124     0.0000000020
                   H      -2.0093636433     0.0331190312    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""  # ~equal to xyz_a
        gsm_log = '/tmp/arc_test/TS0/xtb_gsm/stringfile.xyz0000'
        # Use the exact string the xtb_gsm adapter sets (method='xTB-GSM').
        gsm_guess = TSGuess(index=1, method='xTB-GSM', success=True, xyz=xyz_b)
        # Production shape: the xtb_gsm/orca_neb/qst2 adapters assign log_path
        # *after* construction, so method_source_paths is empty until cluster_tsgs
        # seeds it from the live attributes.
        gsm_guess.log_path = gsm_log
        self.assertEqual(gsm_guess.method_source_paths, {})
        spc = ARCSpecies(label='TS_ms', is_ts=True)
        spc.ts_guesses = [TSGuess(index=0, method='GCN', success=True, xyz=xyz_a),
                          gsm_guess]
        for tsg in spc.ts_guesses:
            tsg.execution_time = '00:00:02'
        spc.cluster_tsgs()
        self.assertEqual(len(spc.ts_guesses), 1)
        winner = spc.ts_guesses[0]
        self.assertEqual(winner.method, 'gcn')  # selection unchanged
        self.assertIn('xtb-gsm', winner.method_sources)
        self.assertEqual(winner.method_source_paths.get('xtb-gsm'), gsm_log)
        # Round-trips through as_dict/from_dict (restart persistence).
        restored = TSGuess(ts_dict=winner.as_dict())
        self.assertEqual(restored.method_source_paths.get('xtb-gsm'), gsm_log)

    def test_cluster_tsgs_representative_is_order_independent(self):
        """The surviving representative of a cluster must be its lowest-index member, regardless of
        the order in which the guesses were appended. Queue TS-search jobs (orca_neb / qst2 / GCN)
        complete in whatever order PBS returns them, and the survivor's geometry is what gets
        DFT-optimized, so a first-seen rule made the optimized geometry queue-order dependent."""
        xyz_a = """N       0.9177905887     0.5194617797     0.0000000000
                   H       1.8140204898     1.0381941417     0.0000000000
                   H      -0.4763167868     0.7509348722     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000000
                   N      -1.4430010939     0.0274543367     0.0000000000
                   H      -0.6371484821    -0.7497769134     0.0000000000
                   H      -2.0093636431     0.0331190314    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""
        xyz_b = """N       0.9177905899     0.5194617794     0.0000000010
                   H       1.8140204898     1.0381941417     0.0000000055
                   H      -0.4763167868     0.7509348792     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000010
                   N      -1.4430010939     0.0274543357     0.0000000055
                   H      -0.6371484821    -0.7497769124     0.0000000020
                   H      -2.0093636433     0.0331190312    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""  # Near-duplicate of xyz_a.
        xyz_c = """N       9.9177905887     0.5194617797     0.0000000000
                   H       1.8140204898     1.0381941417     0.0000000000
                   H      -0.4763167868     0.7509348722     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000000
                   N      -1.4430010939     0.0274543367     0.0000000000
                   H      -0.6371484821    -0.7497769134     0.0000000000
                   H      -2.0093636431     0.0331190314    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""  # Distinct from xyz_a / xyz_b.

        def make_guesses():
            """The same four guesses (same indices, same geometries) on every call."""
            return {0: TSGuess(index=0, method='gcn', success=True, xyz=xyz_a),
                    1: TSGuess(index=1, method='kinbot', success=True, xyz=xyz_b),
                    2: TSGuess(index=2, method='autotst', success=True, xyz=xyz_b),
                    3: TSGuess(index=3, method='heuristics', success=True, xyz=xyz_c),
                    }

        results = list()
        for arrival_order in ([0, 1, 2, 3], [2, 1, 3, 0], [3, 2, 1, 0], [1, 3, 0, 2]):
            guesses = make_guesses()
            spc = ARCSpecies(label='TS_order', is_ts=True)
            spc.ts_guesses = [guesses[index] for index in arrival_order]
            for tsg in spc.ts_guesses:
                tsg.execution_time = '00:00:01'
            spc.cluster_tsgs()
            results.append(([tsg.index for tsg in spc.ts_guesses],
                            [tsg.method for tsg in spc.ts_guesses],
                            [sorted(tsg.cluster) for tsg in spc.ts_guesses],
                            ))
        # Two clusters: {0, 1, 2} represented by index 0, and {3} represented by index 3.
        self.assertEqual(results[0], ([0, 3], ['gcn', 'heuristics'], [[0, 1, 2], [3]]))
        # Every arrival order gives the identical outcome.
        for result in results[1:]:
            self.assertEqual(result, results[0])

    def test_cluster_tsgs_logs_absorbed_duplicates(self):
        """The clustering log message must name which guesses were absorbed into which survivor."""
        xyz_a = """N       0.9177905887     0.5194617797     0.0000000000
                   H       1.8140204898     1.0381941417     0.0000000000
                   H      -0.4763167868     0.7509348722     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000000
                   N      -1.4430010939     0.0274543367     0.0000000000
                   H      -0.6371484821    -0.7497769134     0.0000000000
                   H      -2.0093636431     0.0331190314    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""
        xyz_b = """N       0.9177905899     0.5194617794     0.0000000010
                   H       1.8140204898     1.0381941417     0.0000000055
                   H      -0.4763167868     0.7509348792     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000010
                   N      -1.4430010939     0.0274543357     0.0000000055
                   H      -0.6371484821    -0.7497769124     0.0000000020
                   H      -2.0093636433     0.0331190312    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""  # Near-duplicate of xyz_a.
        spc = ARCSpecies(label='TS_log', is_ts=True)
        spc.ts_guesses = [TSGuess(index=2, method='autotst', success=True, xyz=xyz_b),
                          TSGuess(index=0, method='gcn', success=True, xyz=xyz_a),
                          TSGuess(index=1, method='kinbot', success=True, xyz=xyz_b),
                          ]
        for tsg in spc.ts_guesses:
            tsg.execution_time = '00:00:01'
        with self.assertLogs('arc', level='INFO') as captured:
            spc.cluster_tsgs()
        message = '\n'.join(captured.output)
        self.assertIn('Clustered 3 TS guesses for TS_log into 1 unique conformers', message)
        self.assertIn('absorbed duplicates: 1, 2 into 0', message)
        self.assertEqual(spc.ts_guesses[0].index, 0)
        self.assertEqual(spc.ts_guesses[0].cluster, [0, 1, 2])

    def test_cluster_tsgs_accumulates_absorbed_indices_over_passes(self):
        """cluster_tsgs() runs once per arriving queue TS-guess job, so a survivor's absorbed
        indices must accumulate rather than reset on every pass."""
        xyz_a = """N       0.9177905887     0.5194617797     0.0000000000
                   H       1.8140204898     1.0381941417     0.0000000000
                   H      -0.4763167868     0.7509348722     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000000
                   N      -1.4430010939     0.0274543367     0.0000000000
                   H      -0.6371484821    -0.7497769134     0.0000000000
                   H      -2.0093636431     0.0331190314    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""
        xyz_b = """N       0.9177905899     0.5194617794     0.0000000010
                   H       1.8140204898     1.0381941417     0.0000000055
                   H      -0.4763167868     0.7509348792     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000010
                   N      -1.4430010939     0.0274543357     0.0000000055
                   H      -0.6371484821    -0.7497769124     0.0000000020
                   H      -2.0093636433     0.0331190312    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""  # Near-duplicate of xyz_a.
        spc = ARCSpecies(label='TS_passes', is_ts=True)
        spc.ts_guesses = [TSGuess(index=0, method='gcn', success=True, xyz=xyz_a),
                          TSGuess(index=1, method='kinbot', success=True, xyz=xyz_b),
                          ]
        for tsg in spc.ts_guesses:
            tsg.execution_time = '00:00:01'
        spc.cluster_tsgs()
        self.assertEqual([tsg.index for tsg in spc.ts_guesses], [0])
        self.assertEqual(spc.ts_guesses[0].cluster, [0, 1])
        # A later queue job reports back, and clustering runs again.
        late = TSGuess(index=spc.next_ts_guess_index(), method='orca_neb', success=True, xyz=xyz_b)
        late.execution_time = '00:00:01'
        self.assertEqual(late.index, 2)
        spc.ts_guesses.append(late)
        spc.cluster_tsgs()
        self.assertEqual([tsg.index for tsg in spc.ts_guesses], [0])
        self.assertEqual(spc.ts_guesses[0].cluster, [0, 1, 2])

    def test_cluster_tsgs_with_coordinate_less_guesses(self):
        """Clustering must tolerate coordinate-less TS guesses (e.g. failed kinbot/queue guesses
        whose job produced no parseable geometry). Reaction_08 benchmark crash: two such guesses
        reached almost_equal_coords(None, None) -> TypeError, aborting the whole scheduler."""
        xyz = """N       0.9177905887     0.5194617797     0.0000000000
                 H       1.8140204898     1.0381941417     0.0000000000
                 H      -0.4763167868     0.7509348722     0.0000000000
                 N       0.9992350860    -0.7048575683     0.0000000000
                 N      -1.4430010939     0.0274543367     0.0000000000
                 H      -0.6371484821    -0.7497769134     0.0000000000
                 H      -2.0093636431     0.0331190314    -0.8327683174
                 H      -2.0093636431     0.0331190314     0.8327683174"""
        failed_1 = TSGuess(index=0, method='kinbot', success=False)
        failed_2 = TSGuess(index=1, method='kinbot', success=False)
        good = TSGuess(index=2, method='gcn', success=True, xyz=xyz)
        # A coordinate-less "successful" guess: same success as ``good`` so the first (success) filter
        # passes and the None-xyz guard is the sole reason the comparison returns False.
        xyz_less_success = TSGuess(index=3, method='gcn', success=True)
        # A coordinate-less guess yields no xyz.
        self.assertIsNone(failed_1.get_xyz())
        self.assertIsNone(xyz_less_success.get_xyz())
        # almost_equal_tsgs must not raise and must never treat a coordinate-less guess as a duplicate.
        self.assertFalse(failed_1.almost_equal_tsgs(failed_2))  # both None (the reaction_08 crash)
        self.assertFalse(good.almost_equal_tsgs(xyz_less_success))  # one None, equal success -> guard only
        self.assertFalse(xyz_less_success.almost_equal_tsgs(good))
        self.assertFalse(failed_1.almost_equal_tsgs(good))
        self.assertFalse(good.almost_equal_tsgs(failed_1))
        # cluster_tsgs over a mix of coordinate-less and real guesses must not raise and must keep them distinct.
        spc = ARCSpecies(label='TS_none_xyz', is_ts=True)
        spc.ts_guesses = [failed_1, failed_2, good]
        for tsg in spc.ts_guesses:
            tsg.execution_time = '00:00:01'
        spc.cluster_tsgs()  # must not raise
        self.assertEqual(len(spc.ts_guesses), 3)

    def test_process_completed_tsg_queue_jobs_no_geometry(self):
        """A queue TS-guess job whose .log has no parseable geometry must not be added as a
        clusterable 'successful' guess, must be marked failed, and must not crash the subsequent
        cluster_tsgs() call (reaction_08: an orca_neb queue job whose NEB geometry was cleaned
        from scratch)."""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        empty_log = os.path.join(tmp_dir, 'input.log')
        with open(empty_log, 'w') as f:
            f.write('ORCA TERMINATED NORMALLY\nno coordinates were retrieved from scratch\n')
        spc = ARCSpecies(label='TS_no_geo', is_ts=True)
        # Pre-seed with a coordinate-less failed guess so cluster_tsgs would exercise the None path.
        spc.ts_guesses = [TSGuess(index=0, method='kinbot', success=False)]
        spc.process_completed_tsg_queue_jobs(path=empty_log)  # must not raise
        # No coordinate-less guess was added as a successful clusterable guess.
        self.assertTrue(all(tsg.get_xyz() is not None or not tsg.success for tsg in spc.ts_guesses))
        self.assertFalse(any(tsg.success and tsg.get_xyz() is None for tsg in spc.ts_guesses))
        orca_neb_guesses = [tsg for tsg in spc.ts_guesses if tsg.method == 'orca_neb']
        self.assertEqual(len(orca_neb_guesses), 1)
        self.assertIs(orca_neb_guesses[0].success, False)
        self.assertIsNone(orca_neb_guesses[0].get_xyz())

    def test_process_completed_tsg_queue_jobs_killed_orca_neb(self):
        """Pre-NEB kills fail; post-NEB kills retain a usable guess and the interruption cause."""
        cases = {'neb_killed_preopt_reactant.log': 'before the NEB iterations',
                 'neb_killed_preopt_product.log': 'before the NEB iterations',
                 'neb_killed_neb_iterations.log': 'during the NEB iterations',
                 'neb_killed_ts_opt.log': 'during the TS optimization',
                 'neb_killed_after_ts_opt.log': 'after the TS optimization',
                 }
        for file_name, phase in cases.items():
            with self.subTest(file_name=file_name):
                spc = ARCSpecies(label='TS_neb_killed', is_ts=True)
                path = os.path.join(ARC_TESTING_PATH, 'neb', 'killed', file_name)
                spc.process_completed_tsg_queue_jobs(path=path)
                self.assertEqual(len(spc.ts_guesses), 1)
                tsg = spc.ts_guesses[0]
                self.assertEqual(tsg.method, 'orca_neb')
                usable = file_name in ('neb_killed_ts_opt.log', 'neb_killed_after_ts_opt.log')
                self.assertIs(tsg.success, usable)
                if usable:
                    self.assertIsNotNone(tsg.initial_xyz)
                    expected_first_atom = ((0.834661, 1.084279, 0.041290)
                                           if file_name == 'neb_killed_ts_opt.log'
                                           else (0.827642, 1.091217, 0.088192))
                    self.assertEqual(tsg.initial_xyz['coords'][0], expected_first_atom)
                    self.assertEqual(len(tsg.initial_xyz['symbols']), 14)
                else:
                    self.assertIsNone(tsg.initial_xyz)
                    self.assertIsNone(tsg.get_xyz())
                self.assertEqual(tsg.log_path, path)
                self.assertIn(phase, tsg.errors)
                if not usable:
                    self.assertIsNone(spc.get_xyz(generate=False))
                restored = TSGuess(ts_dict=tsg.as_dict())
                self.assertIs(restored.success, usable)
                self.assertEqual(restored.errors, tsg.errors)

    def test_neb_queue_interruption_before_first_ts_cycle(self):
        """The neb_res.out line-2140 cut retains the climbing image instead of the product."""
        path = os.path.join(ARC_TESTING_PATH, 'neb', 'killed', 'neb_killed_before_ts_cycle.log')
        spc = ARCSpecies(label='TS_neb_before_cycle', is_ts=True)
        spc.process_completed_tsg_queue_jobs(path)
        tsg, = spc.ts_guesses
        expected = str_to_xyz("""C -1.418476 -0.060465 0.002272
                                 C -0.021913 0.550356 -0.045914
                                 C 1.243473 -0.318881 -0.019816
                                 H -0.842487 0.646685 0.981788
                                 H -1.502985 -1.119285 0.256347
                                 H -2.222036 0.406717 -0.573499
                                 H 0.041176 1.524310 -0.543710
                                 H 1.439351 -0.747827 0.977821
                                 H 2.122621 0.278796 -0.304938
                                 H 1.161276 -1.160406 -0.730350""")
        self.assertTrue(tsg.success)
        self.assertTrue(almost_equal_coords(tsg.initial_xyz, expected))
        coords = tsg.initial_xyz['coords']
        self.assertAlmostEqual(math.dist(coords[0], coords[3]), 1.338, places=2)
        self.assertAlmostEqual(math.dist(coords[1], coords[3]), 1.319, places=2)
        self.assertGreater(abs(math.dist(coords[0], coords[3]) - 2.16), 0.5)
        self.assertNotEqual(tsg.initial_xyz, parse_geometry(path))
        self.assertIn('during the TS optimization', tsg.errors)
        restored = TSGuess(ts_dict=tsg.as_dict())
        self.assertTrue(restored.success)
        self.assertTrue(almost_equal_coords(restored.initial_xyz, expected))
        self.assertEqual(restored.errors, tsg.errors)

    def test_neb_queue_without_post_convergence_geometry(self):
        """Missing, truncated and previous-run geometries yield a recorded failed guess."""
        path = os.path.join(ARC_TESTING_PATH, 'neb', 'killed', 'neb_killed_before_ts_cycle.log')
        with open(path) as f:
            log = f.read()
        before_saddle = log.split('  SADDLE POINT (ANGSTROEM)')[0]
        partial_saddle = before_saddle + '  SADDLE POINT (ANGSTROEM)\n-----\nC -1.418476 -0.060465 0.002272\n'
        no_coordinates = '* O   R   C   A *\nTHE NEB OPTIMIZATION HAS CONVERGED\n'
        for content in (before_saddle, partial_saddle, partial_saddle + '\n', log + before_saddle, no_coordinates):
            with self.subTest(tail=content[-80:]), tempfile.TemporaryDirectory() as directory:
                truncated = os.path.join(directory, 'input.log')
                with open(truncated, 'w') as f:
                    f.write(content)
                spc = ARCSpecies(label='TS_neb_missing_geometry', is_ts=True)
                spc.process_completed_tsg_queue_jobs(truncated)
                tsg, = spc.ts_guesses
                self.assertFalse(tsg.success)
                self.assertIsNone(tsg.initial_xyz)
                self.assertIsNone(spc.get_xyz(generate=False))
                self.assertIn('geometry', tsg.errors)
                self.assertIn('during the TS optimization', tsg.errors)

    def test_killed_neb_guess_stays_apart_from_successful_guess(self):
        """A killed pre-NEB guess cannot replace a successful guess in either insertion order."""
        path = os.path.join(ARC_TESTING_PATH, 'neb', 'killed', 'neb_killed_neb_iterations.log')
        for failed_first in (False, True):
            with self.subTest(failed_first=failed_first):
                spc = ARCSpecies(label='TS_mixed_neb', is_ts=True)
                good = TSGuess(method='heuristics', success=True, xyz=parse_geometry(path))
                if not failed_first:
                    spc.append_ts_guess(good)
                spc.process_completed_tsg_queue_jobs(path)
                failed = next(tsg for tsg in spc.ts_guesses if not tsg.success)
                if failed_first:
                    spc.append_ts_guess(good)
                spc.cluster_tsgs()
                self.assertEqual(len(spc.ts_guesses), 2)
                self.assertIn(good, spc.ts_guesses)
                self.assertIn(failed, spc.ts_guesses)
                self.assertEqual(good.initial_xyz, parse_geometry(path))
                self.assertIsNone(failed.initial_xyz)
                failed.initial_xyz = good.initial_xyz
                self.assertFalse(good.almost_equal_tsgs(failed))
                self.assertFalse(failed.almost_equal_tsgs(good))

    def test_process_completed_tsg_queue_jobs_finished_orca_neb(self):
        """A finished orca_neb log still gives one successful guess at the converged TS geometry."""
        ts_xyz = str_to_xyz("""C       0.827642    1.091217    0.088192
                               C       1.170850   -0.369911    0.204307
                               C      -0.022957   -1.228334   -0.303762
                               C      -1.220350   -0.516629    0.234891
                               C      -1.368843    0.773643   -0.184568
                               H       0.904955    1.717127    0.968478
                               H       1.063932    1.597148   -0.841716
                               H       1.360301   -0.622452    1.250089
                               H       2.080546   -0.612238   -0.352099
                               H      -0.030875   -1.225858   -1.398254
                               H       0.060229   -2.264688    0.024987
                               H      -1.648810   -0.842078    1.177244
                               H      -2.018418    1.461368    0.345938
                               H      -1.158201    1.041685   -1.213726""")
        spc = ARCSpecies(label='TS_neb_finished', is_ts=True)
        spc.process_completed_tsg_queue_jobs(path=os.path.join(ARC_TESTING_PATH, 'neb', 'killed', 'neb_finished.log'))
        self.assertEqual(len(spc.ts_guesses), 1)
        tsg = spc.ts_guesses[0]
        self.assertEqual(tsg.method, 'orca_neb')
        self.assertIs(tsg.success, True)
        self.assertEqual(tsg.errors, '')
        self.assertTrue(almost_equal_coords(tsg.initial_xyz, ts_xyz))

    def test_next_ts_guess_index_survives_clustering(self):
        """A TSGuess identity must never be reused after clustering shrank the ts_guesses list."""
        xyz_1 = """N       0.9177905887     0.5194617797     0.0000000000
                   H       1.8140204898     1.0381941417     0.0000000000
                   H      -0.4763167868     0.7509348722     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000000
                   N      -1.4430010939     0.0274543367     0.0000000000
                   H      -0.6371484821    -0.7497769134     0.0000000000
                   H      -2.0093636431     0.0331190314    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""
        xyz_2 = xyz_1.replace('0.8327683174', '1.8327683174')
        spc = ARCSpecies(label='TS_identity', is_ts=True)
        for i, xyz in enumerate([xyz_1, xyz_1, xyz_2, xyz_2]):
            spc.ts_guesses.append(TSGuess(index=i, method=f'gcn {i}', xyz=xyz, success=True,
                                          execution_time='00:00:01'))
        spc.cluster_tsgs()
        # Clustering keeps the first guess of each cluster, so the surviving indices are sparse
        # and len(ts_guesses) is an index that is still in use.
        surviving = [tsg.index for tsg in spc.ts_guesses]
        self.assertEqual(surviving, [0, 2])
        self.assertIn(len(spc.ts_guesses), surviving)
        self.assertNotIn(spc.next_ts_guess_index(), surviving)
        spc.ts_guesses.append(TSGuess(index=spc.next_ts_guess_index(), method='orca_neb', xyz=xyz_2,
                                      success=True, execution_time='00:00:01'))
        indices = [tsg.index for tsg in spc.ts_guesses]
        self.assertEqual(len(indices), len(set(indices)))

    def test_append_ts_guess_assigns_an_identity_to_an_index_less_guess(self):
        """A guess appended without an index must be given one: this is the path every TS adapter uses.

        The TS adapters construct a TSGuess without an index and let append_ts_guess() allocate it,
        so a guess that keeps ``index=None`` can never be referred to by ``chosen_ts``.
        """
        xyz_1 = """N       0.9177905887     0.5194617797     0.0000000000
                   H       1.8140204898     1.0381941417     0.0000000000
                   H      -0.4763167868     0.7509348722     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000000
                   N      -1.4430010939     0.0274543367     0.0000000000
                   H      -0.6371484821    -0.7497769134     0.0000000000
                   H      -2.0093636431     0.0331190314    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""
        xyz_2 = xyz_1.replace('0.9177905887', '9.9177905887')
        spc = ARCSpecies(label='TS_append', is_ts=True)
        first = spc.append_ts_guess(TSGuess(method='gcn', success=True, xyz=xyz_1, execution_time='00:00:01'))
        second = spc.append_ts_guess(TSGuess(method='autotst', success=True, xyz=xyz_2, execution_time='00:00:01'))
        self.assertEqual([first.index, second.index], [0, 1])
        self.assertNotIn(None, [tsg.index for tsg in spc.ts_guesses])
        # An index already taken is reallocated; a free one is left alone.
        collide = spc.append_ts_guess(TSGuess(index=0, method='kinbot', success=True, xyz=xyz_1,
                                              execution_time='00:00:01'))
        self.assertEqual(collide.index, 2)
        free = spc.append_ts_guess(TSGuess(index=9, method='qst2', success=True, xyz=xyz_2,
                                           execution_time='00:00:01'))
        self.assertEqual(free.index, 9)
        indices = [tsg.index for tsg in spc.ts_guesses]
        self.assertEqual(len(indices), len(set(indices)))

    def test_next_ts_guess_index_skips_indices_recorded_in_a_cluster(self):
        """An index absorbed by clustering is still spoken for and must not be handed out again."""
        xyz = """N       0.9177905887     0.5194617797     0.0000000000
                 H       1.8140204898     1.0381941417     0.0000000000
                 H      -0.4763167868     0.7509348722     0.0000000000
                 N       0.9992350860    -0.7048575683     0.0000000000
                 N      -1.4430010939     0.0274543367     0.0000000000
                 H      -0.6371484821    -0.7497769134     0.0000000000
                 H      -2.0093636431     0.0331190314    -0.8327683174
                 H      -2.0093636431     0.0331190314     0.8327683174"""
        spc = ARCSpecies(label='TS_cluster_idx', is_ts=True)
        tsg = TSGuess(index=0, method='gcn', success=True, xyz=xyz, execution_time='00:00:01')
        tsg.cluster = [0, 1, 5]
        spc.ts_guesses = [tsg]
        self.assertEqual(spc.next_ts_guess_index(), 6)

    def test_process_completed_tsg_queue_jobs_keeps_indices_unique(self):
        """A TS guess ingested from a queue job must not reuse an index that is already taken."""
        xyz = """N       0.9177905887     0.5194617797     0.0000000000
                 H       1.8140204898     1.0381941417     0.0000000000
                 H      -0.4763167868     0.7509348722     0.0000000000
                 N       0.9992350860    -0.7048575683     0.0000000000
                 N      -1.4430010939     0.0274543367     0.0000000000
                 H      -0.6371484821    -0.7497769134     0.0000000000
                 H      -2.0093636431     0.0331190314    -0.8327683174
                 H      -2.0093636431     0.0331190314     0.8327683174"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        yml_path = os.path.join(tmp_dir, 'tsgs.yml')
        save_yaml_file(path=yml_path, content=[{'index': 4,
                                                'method': 'orca_neb',
                                                'success': True,
                                                'initial_xyz': str_to_xyz(xyz.replace('0.8327683174',
                                                                                      '1.8327683174')),
                                                'execution_time': '00:00:01'}])
        spc = ARCSpecies(label='TS_queue_identity', is_ts=True)
        spc.ts_guesses = [TSGuess(index=4, method='gcn', xyz=xyz, success=True, execution_time='00:00:01')]
        spc.process_completed_tsg_queue_jobs(path=yml_path)
        indices = [tsg.index for tsg in spc.ts_guesses]
        self.assertEqual(len(spc.ts_guesses), 2)
        self.assertEqual(len(indices), len(set(indices)))

    def test_renumber_ambiguous_ts_guesses_on_restart(self):
        """A restart file holding duplicated TSGuess indices is repaired, and an ambiguous chosen_ts is reset."""
        xyz = """N       0.9177905887     0.5194617797     0.0000000000
                 H       1.8140204898     1.0381941417     0.0000000000
                 H      -0.4763167868     0.7509348722     0.0000000000
                 N       0.9992350860    -0.7048575683     0.0000000000
                 N      -1.4430010939     0.0274543367     0.0000000000
                 H      -0.6371484821    -0.7497769134     0.0000000000
                 H      -2.0093636431     0.0331190314    -0.8327683174
                 H      -2.0093636431     0.0331190314     0.8327683174"""
        spc = ARCSpecies(label='TS_restart_identity', is_ts=True)
        spc.ts_guesses = [TSGuess(index=0, method='gcn', xyz=xyz, success=True, execution_time='00:00:01'),
                          TSGuess(index=2, method='heuristics', xyz=xyz, success=True, execution_time='00:00:01'),
                          TSGuess(index=2, method='kinbot', xyz=xyz, success=True, execution_time='00:00:01'),
                          TSGuess(method='autotst', xyz=xyz, success=True, execution_time='00:00:01')]
        spc.chosen_ts = 2
        spc.chosen_ts_list = [0, 2]
        spc_dict = spc.as_dict()
        restored = ARCSpecies(species_dict=spc_dict)
        indices = [tsg.index for tsg in restored.ts_guesses]
        self.assertEqual(len(indices), len(set(indices)))
        self.assertNotIn(None, indices)
        # An unambiguous identity is preserved, and the first holder of a duplicated index keeps it.
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[1], 2)
        self.assertIsNone(restored.chosen_ts)
        # The ambiguous index is dropped from chosen_ts_list so that neither the guess that kept it
        # nor the guess that was re-indexed is barred from selection; unambiguous entries remain.
        self.assertEqual(restored.chosen_ts_list, [0])

    def test_process_xyz_assigns_ts_guess_indices(self):
        """User TS guesses must get an explicit TSGuess.index, continuing past the indices in use.

        A surviving guess keeps its index when clustering shrinks the list, so the next index must
        come from the indices in use, not from the list length.
        """
        xyz_1 = """N       0.9177905887     0.5194617797     0.0000000000
                   H       1.8140204898     1.0381941417     0.0000000000
                   H      -0.4763167868     0.7509348722     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000000
                   N      -1.4430010939     0.0274543367     0.0000000000
                   H      -0.6371484821    -0.7497769134     0.0000000000
                   H      -2.0093636431     0.0331190314    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""
        xyz_2 = xyz_1.replace('0.9177905887', '9.9177905887')
        spc = ARCSpecies(label='TS_user_guesses', is_ts=True, xyz=[xyz_1, xyz_2])
        self.assertEqual([tsg.index for tsg in spc.ts_guesses], [0, 1])
        self.assertEqual([tsg.method for tsg in spc.ts_guesses], ['user guess 0', 'user guess 1'])
        self.assertTrue(all(tsg.success for tsg in spc.ts_guesses))
        spc_2 = ARCSpecies(label='TS_gapped', is_ts=True)
        spc_2.ts_guesses = [TSGuess(index=0, method='gcn', success=True, xyz=xyz_1),
                            TSGuess(index=4, method='qst2', success=True, xyz=xyz_2),
                            ]
        spc_2.process_xyz([xyz_1])
        self.assertEqual(spc_2.ts_guesses[-1].index, 5)
        self.assertEqual(spc_2.ts_guesses[-1].method, 'user guess 5')

    def test_are_coords_compliant_with_graph(self):
        """Test coordinates compliant with 2D graph connectivity"""
        self.assertTrue(are_coords_compliant_with_graph(xyz=self.spc6.get_xyz(), mol=self.spc6.mol))

        xyz_non_split = str_to_xyz(""" O                 -1.77782500    0.16383000   -1.00470900
 O                  2.82634100   -0.49758800   -0.22053900
 O                 -3.00549000    0.30995600   -0.63994200
 O                  3.40372500    0.73816600   -0.00411700
 N                  1.58283100   -0.44410100   -0.22685100
 C                 -0.87680000   -0.04688100    0.15263000
 C                 -0.91300400    1.19079300    1.04397100
 C                 -1.28190800   -1.33133800    0.86726200
 C                  0.45671000   -0.17198800   -0.46072100
 H                 -0.57829200    2.08105700    0.49410300
 H                 -1.94993600    1.34102100    1.37594600
 H                 -0.26515400    1.04703000    1.91910800
 H                 -0.63490800   -1.49884100    1.73900500
 H                 -2.32291100   -1.22406700    1.20286200
 H                 -1.21261900   -2.19592900    0.19252600""")
        xyz_split = str_to_xyz(""" O                  0.07716500   -0.35216600   -0.85343400
 O                  2.62355500    1.10632700    0.00977500
 O                  0.76150400   -1.46024200   -0.66136400
 O                  3.11333100   -0.00414700    0.06703600
 N                 -2.16062200    2.08015200   -0.47197200
 C                 -1.01293500   -0.20025800    0.17009400
 C                 -1.99168200   -1.36471200    0.01039700
 C                 -0.37657800   -0.11697600    1.55811500
 C                 -1.64082800    1.07802900   -0.20550900
 H                 -2.40531700   -1.38599900   -1.00008100
 H                 -1.45900400   -2.29793500    0.20302000
 H                 -2.81142200   -1.26290200    0.72553300
 H                 -1.15306500    0.01609000    2.31512700
 H                  0.16104500   -1.04691100    1.75262900
 H                  0.31981100    0.72190400    1.61289000""")
        adj_list = """multiplicity 2
    1  O u0 p2 c0 {3,S} {6,S}
    2  O u0 p2 c0 {4,S} {5,S}
    3  O u1 p2 c0 {1,S}
    4  O u0 p3 c-1 {2,S}
    5  N u0 p0 c+1 {2,S} {9,T}
    6  C u0 p0 c0 {1,S} {7,S} {8,S} {9,S}
    7  C u0 p0 c0 {6,S} {10,S} {11,S} {12,S}
    8  C u0 p0 c0 {6,S} {13,S} {14,S} {15,S}
    9  C u0 p0 c0 {5,T} {6,S}
    10 H u0 p0 c0 {7,S}
    11 H u0 p0 c0 {7,S}
    12 H u0 p0 c0 {7,S}
    13 H u0 p0 c0 {8,S}
    14 H u0 p0 c0 {8,S}
    15 H u0 p0 c0 {8,S}"""
        mol = Molecule().from_adjacency_list(adj_list)
        self.assertTrue(are_coords_compliant_with_graph(xyz=xyz_non_split, mol=mol))
        self.assertFalse(are_coords_compliant_with_graph(xyz=xyz_split, mol=mol))

    def test_original_label_survives_a_round_trip_through_as_dict(self):
        """Test that a restored, already sanitized label does not erase the original label"""
        spc = ARCSpecies(label='rxn_30_CC(C)C=O', smiles='CC(C)C=O')
        self.assertEqual(spc.label, 'rxn_30_CC[C]C=O')
        self.assertEqual(spc.original_label, 'rxn_30_CC(C)C=O')
        species_dict = spc.as_dict()
        self.assertEqual(species_dict['label'], 'rxn_30_CC[C]C=O')
        self.assertEqual(species_dict['original_label'], 'rxn_30_CC(C)C=O')
        restored = ARCSpecies(species_dict=species_dict)
        self.assertEqual(restored.label, 'rxn_30_CC[C]C=O')
        self.assertEqual(restored.original_label, 'rxn_30_CC(C)C=O')
        again = ARCSpecies(species_dict=restored.as_dict())
        self.assertEqual(again.original_label, 'rxn_30_CC(C)C=O')

    def test_original_label_of_a_clean_label_stays_none(self):
        """Test that a species whose label needs no sanitizing has no original label, also after a restart"""
        spc = ARCSpecies(label='isobutanal', smiles='CC(C)C=O')
        self.assertIsNone(spc.original_label)
        self.assertNotIn('original_label', spc.as_dict())
        self.assertIsNone(ARCSpecies(species_dict=spc.as_dict()).original_label)

    def test_a_label_that_needs_sanitizing_in_a_restart_dict_sets_the_original_label(self):
        """Test that a dict holding an unsanitized label and no original label records the label it was given"""
        restored = ARCSpecies(species_dict={'label': 'C#N', 'smiles': 'C#N'})
        self.assertEqual(restored.label, 'CtN')
        self.assertEqual(restored.original_label, 'C#N')

    def test_check_label(self):
        """Test the species check_label() method"""
        label, original_label = check_label('HCN')
        self.assertEqual(label, 'HCN')
        self.assertIsNone(original_label)

        label, original_label = check_label('H-N')
        self.assertEqual(label, 'H-N')
        self.assertIsNone(original_label)

        label, original_label = check_label('C#N')
        self.assertEqual(label, 'CtN')
        self.assertEqual(original_label, 'C#N')

        label, original_label = check_label('C+N')
        self.assertEqual(label, 'CpN')
        self.assertEqual(original_label, 'C+N')

        label, original_label = check_label('C?N')
        self.assertEqual(label, 'C_N')
        self.assertEqual(original_label, 'C?N')

        label, original_label = check_label('TS343', is_ts=True)
        self.assertEqual(label, 'TS343')
        self.assertIsNone(original_label)

        h2o = 15
        with self.assertRaises(TypeError):
            check_label(h2o)

        with self.assertRaises(SpeciesError):
            check_label('TS343')

    def test_check_atom_balance(self):
        """Test the check_atom_balance function"""
        entry_mol = Molecule(smiles='C')
        entry_str = """C  0.0000000  0.0000000  0.0000000
                     H  0.6325850  0.6325850  0.6325850
                     H -0.6325850 -0.6325850  0.6325850
                     H -0.6325850  0.6325850 -0.6325850
                     H  0.6325850 -0.6325850 -0.6325850"""
        entry_dict = {'symbols': ('C', 'H', 'H', 'H', 'H'),
                      'isotopes': (12, 1, 1, 1, 1),
                      'coords': ((0.0, 0.0, 0.0),
                                 (0.6300326, 0.6300326, 0.6300326),
                                 (-0.6300326, -0.6300326, 0.6300326),
                                 (-0.6300326, 0.6300326, -0.6300326),
                                 (0.6300326, -0.6300326, -0.6300326))}
        entry_wrong = Molecule(smiles='N')

        self.assertTrue(check_atom_balance(entry_mol, entry_str))
        self.assertTrue(check_atom_balance(entry_str, entry_dict))
        self.assertTrue(check_atom_balance(entry_dict, entry_dict))
        self.assertFalse(check_atom_balance(entry_wrong, entry_dict))
        self.assertFalse(check_atom_balance(entry_mol, entry_wrong))

    def test_ts_mol_attribute(self):
        """Test that a TS species has a .mol attribute generated from xyz"""
        ts_xyz = """O      -0.63023600    0.92494700    0.43958200
C       0.14513500   -0.07880000   -0.04196400
C      -0.97050300   -1.02992900   -1.65916600
N      -0.75664700   -2.16458700   -1.81286400
H      -1.25079800    0.57954500    1.08412300
H       0.98208300    0.28882200   -0.62114100
H       0.30969500   -0.94370100    0.59100600
H      -1.47626400   -0.10694600   -1.88883800"""
        ts_spc = ARCSpecies(label='TS', is_ts=True, xyz=ts_xyz)
        ts_spc.mol_from_xyz()
        self.assertEqual(ts_spc.mol.to_smiles(), 'C#N.[CH2]O')
        self.assertEqual(len(ts_spc.mol.atoms), 8)

    def test_colliding_atoms(self):
        """Check that we correctly determine when atoms collide in xyz"""
        xyz_no_0 = """C	0.0000000	0.0000000	0.6505570"""  # Monoatomic
        xyz_no_1 = """C      -0.84339557   -0.03079260   -0.13110478
                      N       0.53015060    0.44534713   -0.25006000
                      O       1.33245258   -0.55134720    0.44204567
                      H      -1.12632103   -0.17824612    0.91628291
                      H      -1.52529493    0.70480833   -0.56787044
                      H      -0.97406455   -0.97317212   -0.67214713
                      H       0.64789210    1.26863944    0.34677470
                      H       1.98414750   -0.79355889   -0.24492049"""  # No colliding atoms.
        xyz_no_2 = """C      0.0 0.0 0.0
                      H       0.0 0.0 1.09"""  # No colliding atoms.
        xyz_no_3 = """N      -0.29070308    0.26322835    0.48770927
                      N       0.29070351   -0.26323281   -0.48771096
                      N      -2.61741263    1.38275080    2.63428181
                      N       2.61742270   -1.38276006   -2.63427425
                      C      -1.77086206    0.18100754    0.43957605
                      C       1.77086254   -0.18101028   -0.43957552
                      C      -2.22486176   -1.28143567    0.45202312
                      C      -2.30707039    0.92407663   -0.78734681
                      C       2.30707074   -0.92407071    0.78735246
                      C       2.22485929    1.28143406   -0.45203080
                      C      -2.23868798    0.85547218    1.67084736
                      C       2.23869247   -0.85548109   -1.67084185
                      H      -1.90398693   -1.81060764   -0.45229645
                      H      -3.31681639   -1.35858536    0.51240600
                      H      -1.80714051   -1.81980551    1.31137107
                      H      -3.40300863    0.95379538   -0.78701415
                      H      -1.98806037    0.44494681   -1.71978670
                      H      -1.94802915    1.96005927   -0.81269573
                      H       1.98805486   -0.44493850    1.71978893
                      H       1.94803425   -1.96005464    0.81270509
                      H       3.40300902   -0.95378386    0.78702431
                      H       1.90398036    1.81061002    0.45228426
                      H       3.31681405    1.35858667   -0.51241516
                      H       1.80713611    1.81979843   -1.31138136"""  # Check that N=N and C#N do not collide.
        xyz_no_4 = """C      -1.33285177    0.30272690   -2.83811851
                      C      -1.33285177    1.50627688   -3.54494783
                      C      -1.32845119    2.71920095   -2.85862837
                      C      -1.32234713    2.73004576   -1.46505859
                      C      -1.32231954    1.52762830   -0.75637284
                      C      -1.33285177    0.30272690   -1.43685068
                      C      -1.31312206   -0.99764423   -0.67121404
                      C       0.11690866   -1.47784322   -0.40640250
                      C       0.12987915   -2.78199406    0.34160671
                      C       0.66174761   -2.94316897    1.55972735
                      H      -1.33264187   -0.63592930   -3.38748277
                      H      -1.33515167    1.49722919   -4.63168080
                      H      -1.32825370    3.65579521   -3.40966787
                      H      -1.31648537    3.67551631   -0.92922749
                      H      -1.31376930    1.55151899    0.33101393
                      H      -1.87364153   -1.75646869   -1.23312193
                      H      -1.85321213   -0.86924064    0.27615721
                      H       0.78333694   -0.55673605    0.25844147
                      H       0.64816845   -1.61976732   -1.35587312
                      H      -0.31460521   -3.64071363   -0.15781584
                      H       1.12279222   -2.11920392    2.09567728
                      H       0.64740116   -3.91271098    2.04834754
                      C       2.18921590   -0.43919208    4.34098460
                      C       1.87571447    0.35085963    3.08717896
                      O       1.66949109   -0.56359341    2.01183519
                      O       1.37483207    0.26080190    0.84853043
                      H       3.08302153   -1.05485636    4.19553888
                      H       1.36799933   -1.12234572    4.58180000
                      H       2.35454842    0.22787988    5.19160950
                      H       2.70974870    1.01655203    2.84107717
                      H       0.96938754    0.94803086    3.23320843"""  # Check a valid TS.

        self.assertFalse(colliding_atoms(str_to_xyz(xyz_no_0)))
        self.assertFalse(colliding_atoms(str_to_xyz(xyz_no_1)))
        self.assertFalse(colliding_atoms(str_to_xyz(xyz_no_2)))
        self.assertFalse(colliding_atoms(str_to_xyz(xyz_no_3)))

        xyz_0 = """C      0.0 0.0 0.0
                   H       0.0 0.0 0.5"""  # colliding atoms
        xyz_1 = """C      -0.84339557   -0.03079260   -0.13110478
                   N       0.53015060    0.44534713   -0.25006000
                   O       1.33245258   -0.55134720    0.44204567
                   H      -1.12632103   -0.17824612    0.91628291
                   H      -1.52529493    0.70480833   -0.56787044
                   H      -0.97406455   -0.97317212   -0.67214713
                   H       1.33245258   -0.55134720    0.48204567
                   H       1.98414750   -0.79355889   -0.24492049"""  # colliding atoms
        xyz_2 = """N                 -0.29070308    0.26322835    0.48770927
                   N                  0.29070351   -0.26323281   -0.48771096
                   N                 -2.48318439    1.19587180    2.29281971
                   N                  2.61742270   -1.38276006   -2.63427425
                   C                 -1.77086206    0.18100754    0.43957605
                   C                  1.77086254   -0.18101028   -0.43957552
                   C                 -2.22486176   -1.28143567    0.45202312
                   C                 -2.30707039    0.92407663   -0.78734681
                   C                  2.30707074   -0.92407071    0.78735246
                   C                  2.22485929    1.28143406   -0.45203080
                   C                 -2.23868798    0.85547218    1.67084736
                   C                  2.23869247   -0.85548109   -1.67084185
                   H                 -1.90398693   -1.81060764   -0.45229645
                   H                 -3.31681639   -1.35858536    0.51240600
                   H                 -1.80714051   -1.81980551    1.31137107
                   H                 -3.40300863    0.95379538   -0.78701415
                   H                 -1.98806037    0.44494681   -1.71978670
                   H                 -1.94802915    1.96005927   -0.81269573
                   H                  1.98805486   -0.44493850    1.71978893
                   H                  1.94803425   -1.96005464    0.81270509
                   H                  3.40300902   -0.95378386    0.78702431
                   H                  1.90398036    1.81061002    0.45228426
                   H                  3.31681405    1.35858667   -0.51241516
                   H                  1.80713611    1.81979843   -1.31138136"""  # check that C-N collide
        xyz_3 = """N                 -0.29070308    0.26322835    0.48770927
                   N                  0.29070351   -0.26323281   -0.48771096
                   N                 -2.61741263    1.38275080    2.63428181
                   N                  2.61742270   -1.38276006   -2.63427425
                   C                 -1.77086206    0.18100754    0.43957605
                   C                  1.77086254   -0.18101028   -0.43957552
                   C                 -2.22486176   -1.28143567    0.45202312
                   C                 -2.30707039    0.92407663   -0.78734681
                   C                  2.30707074   -0.92407071    0.78735246
                   C                  2.22485929    1.28143406   -0.45203080
                   C                 -2.23868798    0.85547218    1.67084736
                   C                  2.23869247   -0.85548109   -1.67084185
                   H                 -1.90398693   -1.81060764   -0.45229645
                   H                 -2.77266137   -1.32013927    0.48231533
                   H                 -1.80714051   -1.81980551    1.31137107
                   H                 -3.40300863    0.95379538   -0.78701415
                   H                 -1.98806037    0.44494681   -1.71978670
                   H                 -1.94802915    1.96005927   -0.81269573
                   H                  1.98805486   -0.44493850    1.71978893
                   H                  1.94803425   -1.96005464    0.81270509
                   H                  3.40300902   -0.95378386    0.78702431
                   H                  1.90398036    1.81061002    0.45228426
                   H                  3.31681405    1.35858667   -0.51241516
                   H                  1.80713611    1.81979843   -1.31138136"""  # check that C-H collide
        xyz_4 = """C                 -0.50291748    0.30789571   -1.58840193
                   C                 -0.50291748    1.51144570   -2.29523125
                   C                 -0.49851690    2.72436977   -1.60891178
                   C                 -0.49241284    2.73521458   -0.21534200
                   C                 -0.49238525    1.53279712    0.49334375
                   C                 -0.50291748    0.30789571   -0.18713410
                   C                 -0.48318777   -0.99247541    0.57850254
                   C                  0.94684295   -1.47267440    0.84331408
                   C                  0.95981345   -2.77682525    1.59132329
                   C                  1.49168190   -2.93800015    2.80944393
                   H                 -0.50270758   -0.63076048   -2.13776618
                   H                 -0.50521738    1.50239800   -3.38196422
                   H                 -0.49831941    3.66096402   -2.15995128
                   H                 -0.48655108    3.68068513    0.32048909
                   H                 -0.48383501    1.55668781    1.58073051
                   H                 -1.04370724   -1.75129988    0.01659465
                   H                 -1.02327784   -0.86407182    1.52587380
                   H                  1.61327123   -0.55156723    1.50815806
                   H                  1.47810274   -1.61459850   -0.10615653
                   H                  0.51532908   -3.63554481    1.09190074
                   H                  1.95272651   -2.11403510    3.34539387
                   H                  1.47733545   -3.90754216    3.29806413
                   C                 -1.77154392    0.32434223   -0.71017644
                   C                 -0.51618806   -0.49816092   -0.50508209
                   O                  0.44688790    0.30258121    0.17786256
                   O                  1.61812416   -0.54706350    0.33922867
                   H                 -1.55163746    1.22502635   -1.29283820
                   H                 -2.17532536    0.65812254    0.25140501
                   H                 -2.53737957   -0.25582137   -1.23246804
                   H                 -0.10675560   -0.81091180   -1.47145547
                   H                 -0.73982217   -1.38616269    0.09559021"""

        self.assertTrue(colliding_atoms(str_to_xyz(xyz_0)))
        self.assertTrue(colliding_atoms(str_to_xyz(xyz_1)))
        self.assertTrue(colliding_atoms(str_to_xyz(xyz_2)))
        self.assertTrue(colliding_atoms(str_to_xyz(xyz_3)))
        self.assertTrue(colliding_atoms(str_to_xyz(xyz_4)))

    def test_correct_representation_of_o2_and_s2(self):
        """Test that ARC represents O2 and S2 correctly."""
        o2 = ARCSpecies(label='O2', smiles='[O][O]', xyz="""O   0.0000000   0.0000000   0.6029240
                                                            O   0.0000000   0.0000000  -0.6029240""")
        self.assertEqual(o2.multiplicity, 3)
        self.assertEqual(o2.mol.to_smiles(), '[O][O]')
        self.assertEqual(o2.mol.to_adjacency_list(), """multiplicity 3
1 O u1 p2 c0 {2,S}
2 O u1 p2 c0 {1,S}
""")

        s2 = ARCSpecies(label='S2', smiles='[S][S]', xyz="""S   0.0000000   0.0000000   0.9496880
                                                            S   0.0000000   0.0000000  -0.9496880""")
        self.assertEqual(s2.multiplicity, 3)
        self.assertEqual(s2.mol.to_smiles(), '[S][S]')
        self.assertEqual(s2.mol.to_adjacency_list(), """multiplicity 3
1 S u1 p2 c0 {2,S}
2 S u1 p2 c0 {1,S}
""")

    def test_split_mol(self):
        """Test the split_mol() function."""
        mol = Molecule(smiles='[H]')
        molecules, fragments = split_mol(mol)
        self.assertEqual(len(molecules), 1)
        self.assertEqual(len(fragments), 1)

        mol = Molecule(smiles='CC([O])C(C#N)Cc1ccccc1O')
        molecules, fragments = split_mol(mol)
        self.assertEqual(len(molecules), 1)
        self.assertEqual(len(fragments), 1)

        mol = Molecule(smiles='O.O')
        molecules, fragments = split_mol(mol)
        self.assertEqual(len(molecules), 2)
        self.assertEqual(len(fragments), 2)

        mol = Molecule(smiles='O.O.O')
        molecules, fragments = split_mol(mol)
        self.assertEqual(len(molecules), 3)
        self.assertEqual(len(fragments), 3)
        for m in molecules:
            self.assertEqual(m.to_smiles(), 'O')
        self.assertEqual(fragments, [[0, 3, 4], [1, 5, 6], [2, 7, 8]])

    def test_rmg_mol_from_dict_repr(self):
        """Test the rmg_mol_from_dict_repr() function."""
        representation = {'atoms':
                          [{'element': {'number': 7, 'isotope': -1}, 'atomtype': 'N3s',
                            'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 1, 'id': -32768,
                            'props': {'inRing': False}, 'edges': {-32767: 1.0, -32765: 1.0, -32764: 1.0}},
                           {'element': {'number': 6, 'isotope': -1}, 'atomtype': 'Cs',
                            'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': -32767,
                            'props': {'inRing': False}, 'edges': {-32768: 1.0, -32766: 1.0, -32763: 1.0, -32762: 1.0}},
                           {'element': {'number': 6, 'isotope': -1}, 'atomtype': 'Cs',
                            'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': -32766,
                            'props': {'inRing': False}, 'edges': {-32767: 1.0, -32761: 1.0, -32760: 1.0, -32759: 1.0}},
                           {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                            'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': -32765,
                            'props': {'inRing': False}, 'edges': {-32768: 1.0}},
                           {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                            'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': -32764,
                            'props': {'inRing': False}, 'edges': {-32768: 1.0}},
                           {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                            'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': -32763,
                            'props': {'inRing': False}, 'edges': {-32767: 1.0}},
                           {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                            'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': -32762,
                            'props': {'inRing': False}, 'edges': {-32767: 1.0}},
                           {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                            'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': -32761,
                            'props': {'inRing': False}, 'edges': {-32766: 1.0}},
                           {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                            'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': -32760,
                            'props': {'inRing': False}, 'edges': {-32766: 1.0}},
                           {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                            'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': -32759,
                            'props': {'inRing': False}, 'edges': {-32766: 1.0}}],
                          'multiplicity': 1, 'props': {},
                          'atom_order': [-32768, -32767, -32766, -32765, -32764, -32763, -32762, -32761, -32760, -32759],
                          }
        mol = rmg_mol_from_dict_repr(representation=representation, is_ts=False)
        smiles = mol.to_smiles()
        self.assertEqual(len(smiles), 3)
        self.assertEqual(smiles.count('C'), 2)
        self.assertEqual(smiles.count('N'), 1)

        # Test round trip:
        mol = Molecule(smiles='CC')
        representation = rmg_mol_to_dict_repr(mol)
        new_mol = rmg_mol_from_dict_repr(representation, is_ts=False)
        self.assertEqual(new_mol.to_smiles(), 'CC')

    def test_dict_repr_is_authoritative(self):
        """Test the dict_repr_is_authoritative() function.

        The ``mol`` argument is the graph decoded from the dictionary, as ``from_dict()`` passes it.
        """
        mol = Molecule(smiles='CC')
        representation = rmg_mol_to_dict_repr(mol)
        self.assertTrue(dict_repr_is_authoritative({'mol': representation},
                                                   mol=rmg_mol_from_dict_repr(representation)))
        self.assertFalse(dict_repr_is_authoritative({'mol': mol.to_adjacency_list()}, mol=mol))
        self.assertFalse(dict_repr_is_authoritative({'smiles': 'CC'}, mol=mol))
        self.assertFalse(dict_repr_is_authoritative({'adjlist': mol.to_adjacency_list()}, mol=mol))
        self.assertFalse(dict_repr_is_authoritative({'mol': representation}, mol=None))

        colliding_mol = Molecule(smiles='CCO')
        colliding_mol.assign_atom_ids()
        colliding_mol.atoms[-1].id = colliding_mol.atoms[0].id
        colliding_repr = rmg_mol_to_dict_repr(colliding_mol)
        self.assertEqual(colliding_repr['atom_order'][-1], colliding_repr['atom_order'][0])
        decoded = rmg_mol_from_dict_repr(colliding_repr)
        self.assertEqual(len(decoded.atoms), 9)
        self.assertEqual(len(set(id(atom) for atom in decoded.atoms)), 8)
        self.assertFalse(dict_repr_is_authoritative({'mol': colliding_repr}, mol=decoded))

        degenerate_repr = rmg_mol_to_dict_repr(mol)
        for atom_dict in degenerate_repr['atoms']:
            atom_dict['id'] = -1
            atom_dict['edges'] = {-1: 1.0}
        degenerate_repr['atom_order'] = [-1] * len(degenerate_repr['atom_order'])
        degenerate_mol = rmg_mol_from_dict_repr(degenerate_repr, is_ts=True)
        self.assertEqual(len(set(id(atom) for atom in degenerate_mol.atoms)), 1)
        self.assertFalse(dict_repr_is_authoritative({'mol': degenerate_repr}, mol=degenerate_mol))

    def test_rmg_mol_to_dict_repr(self):
        """Test the rmg_mol_to_dict_repr() function."""
        mol = Molecule(smiles='CC')
        for atom in mol.atoms:
            atom.id = -1
        representation = rmg_mol_to_dict_repr(mol, testing=True)
        expected_repr = {'atoms': [{'element': {'number': 6, 'isotope': -1}, 'atomtype': 'Cs',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 0,
                                    'props': {'inRing': False}, 'edges': {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}},
                                   {'element': {'number': 6, 'isotope': -1}, 'atomtype': 'Cs',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 1,
                                    'props': {'inRing': False}, 'edges': {0: 1.0, 5: 1.0, 6: 1.0, 7: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 2,
                                    'props': {'inRing': False}, 'edges': {0: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 3,
                                    'props': {'inRing': False}, 'edges': {0: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 4,
                                    'props': {'inRing': False}, 'edges': {0: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 5,
                                    'props': {'inRing': False}, 'edges': {1: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 6,
                                    'props': {'inRing': False}, 'edges': {1: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 7,
                                    'props': {'inRing': False}, 'edges': {1: 1.0}}],
                         'multiplicity': 1, 'props': {},
                         'atom_order': [0, 1, 2, 3, 4, 5, 6, 7]}
        self.assertEqual(representation, expected_repr)

        mol = Molecule(smiles='NCC')
        representation = rmg_mol_to_dict_repr(mol, testing=True)
        expected_repr = {'atoms': [{'element': {'number': 7, 'isotope': -1}, 'atomtype': 'N3s',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 1, 'id': 0,
                                    'props': {'inRing': False}, 'edges': {1: 1.0, 3: 1.0, 4: 1.0}},
                                   {'element': {'number': 6, 'isotope': -1}, 'atomtype': 'Cs',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 1,
                                    'props': {'inRing': False}, 'edges': {0: 1.0, 2: 1.0, 5: 1.0, 6: 1.0}},
                                   {'element': {'number': 6, 'isotope': -1}, 'atomtype': 'Cs',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 2,
                                    'props': {'inRing': False}, 'edges': {1: 1.0, 7: 1.0, 8: 1.0, 9: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 3,
                                    'props': {'inRing': False}, 'edges': {0: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 4,
                                    'props': {'inRing': False}, 'edges': {0: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 5,
                                    'props': {'inRing': False}, 'edges': {1: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 6,
                                    'props': {'inRing': False}, 'edges': {1: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 7,
                                    'props': {'inRing': False}, 'edges': {2: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 8,
                                    'props': {'inRing': False}, 'edges': {2: 1.0}},
                                   {'element': {'number': 1, 'isotope': -1}, 'atomtype': 'H0',
                                    'radical_electrons': 0, 'charge': 0, 'label': '', 'lone_pairs': 0, 'id': 9,
                                    'props': {'inRing': False}, 'edges': {2: 1.0}}],
                         'multiplicity': 1, 'props': {},
                         'atom_order': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                         }
        self.assertEqual(representation, expected_repr)


    def test_mol_from_xyz_failed_perception_is_a_warning(self):
        """Test that a failed 2D graph perception is reported as a recoverable warning, not as an error."""
        spc = ARCSpecies(label='IRC_TS0_1', smiles='CO')
        xyz = spc.get_xyz()
        spc.mol = None
        with unittest.mock.patch('arc.species.species.perceive_molecule_from_xyz', return_value=None):
            with self.assertLogs('arc', level='WARNING') as cm:
                spc.mol_from_xyz(xyz=xyz, get_cheap=False)
        self.assertTrue(all(record.levelname == 'WARNING' for record in cm.records))
        message = '\n'.join(cm.output)
        self.assertIn('IRC_TS0_1', message)
        self.assertIn('Could not perceive a 2D graph', message)
        self.assertIn('may still succeed', message)
        self.assertIsNone(spc.mol)

    @classmethod
    def tearDownClass(cls):
        """
        A function that is run ONCE after all unit tests in this class.
        Delete files created during these unit tests
        """
        file_paths = [os.path.join(ARC_PATH, 'nul'), os.path.join(ARC_PATH, 'run.out'),
                      os.path.join(ARC_PATH, 'arc', 'species', 'nul'), os.path.join(ARC_PATH, 'arc', 'species', 'run.out')]
        for file_path in file_paths:
            if os.path.isfile(file_path):
                os.remove(file_path)

    def test_get_bonds(self):
        """Test the get_bonds() function."""
        bonds = self.spc1.get_bonds()
        self.assertTrue(check_that_all_entries_are_in_list(bonds, [(0, 1), (1, 2), (0, 4), (1, 5), (0, 3)]))

        bonds = self.spc2.get_bonds()
        self.assertEqual(bonds, [(0, 1)])

        bonds = self.spc12.get_bonds()
        self.assertTrue(check_that_all_entries_are_in_list(bonds,
            [(9, 26), (10, 11), (14, 30), (5, 6), (1, 17), (15, 31), (3, 21), (8, 9),(10, 15), (0, 16), (0, 10), (1, 2),
             (2, 19), (4, 9), (6, 7), (12, 13), (7, 24), (11, 27), (13, 29), (5, 22), (3, 4), (12, 28), (8, 25), (4, 5),
             (2, 20), (2, 3), (6, 23), (14, 15), (11, 12), (0, 1), (13, 14), (1, 18), (7, 8)]))

    def test_eq(self):
        """Species equality is based on label."""
        vinoxy = ARCSpecies(label='vinoxy', smiles='C=C[O]')
        self.assertEqual(self.spc1, vinoxy)
        self.assertNotEqual(self.spc1, self.spc2)
        self.assertFalse(self.spc1 == object())
        self.assertTrue(self.spc1 != object())

    def test_hash(self):
        """Species.__hash__ is consistent with __eq__ and allows using Species in sets/dicts."""
        vinoxy = ARCSpecies(label='vinoxy', smiles='C=C[O]')
        self.assertEqual(hash(self.spc1), hash(vinoxy))
        self.assertNotEqual(hash(self.spc1), hash(self.spc2))

        # using Species as dict keys
        d = {self.spc1: 'vinoxy'}
        self.assertIn(self.spc1, d)
        self.assertEqual(d[self.spc1], 'vinoxy')

        # using Species in a set
        s = {self.spc1, self.spc2}
        # adding s1b should not increase size
        s.add(self.spc1)
        self.assertEqual(len(s), 2)
        self.assertIn(self.spc1, s)

    def test_species_indexing(self):
        """Test species indexing in ARCSpecies."""
        spc_a = ARCSpecies(label='spc_a', smiles='C')
        spc_b = ARCSpecies(label='spc_b', smiles='CC')
        spc_c = ARCSpecies(label='spc_c', smiles='CCC')

        species_list = [spc_a, spc_b, spc_c]
        for index, spc in enumerate(species_list):
            spc.index = index

        self.assertEqual(spc_a.index, 0)
        self.assertEqual(spc_b.index, 1)
        self.assertEqual(spc_c.index, 2)

    def test_kabsch(self):
        """Test the kabsch() method."""
        # Test with self (RMSD should be 0)
        rmsd = self.spc1.kabsch(self.spc1, [0, 1, 2, 3, 4, 5])
        self.assertAlmostEqual(rmsd, 0.0, delta=1e-5)

        # Test with a copy (RMSD should be 0)
        spc1_copy = self.spc1.copy()
        rmsd = self.spc1.kabsch(spc1_copy, [0, 1, 2, 3, 4, 5])
        self.assertAlmostEqual(rmsd, 0.0, delta=1e-5)

        # Test with shuffled atoms
        # Create a shuffled version of spc1: swap first two C atoms
        # spc1: C, C, O, H, H, H
        # shuffled: C(1), C(0), O(2), H(3), H(4), H(5)
        # xyz of spc1
        xyz = self.spc1.get_xyz()
        new_coords = (xyz['coords'][1], xyz['coords'][0]) + xyz['coords'][2:]
        new_symbols = (xyz['symbols'][1], xyz['symbols'][0]) + xyz['symbols'][2:]
        new_isotopes = (xyz['isotopes'][1], xyz['isotopes'][0]) + xyz['isotopes'][2:]
        shuffled_xyz = {'symbols': new_symbols, 'isotopes': new_isotopes, 'coords': new_coords}
        spc_shuffled = ARCSpecies(label='shuffled', xyz=shuffled_xyz, smiles='C=C[O]')
        
        # Map: we want to pull atoms from spc_shuffled to match spc1
        # spc1[0] is C(0). In spc_shuffled, C(0) is at index 1.
        # spc1[1] is C(1). In spc_shuffled, C(1) is at index 0.
        # Rest are same.
        map_indices = [1, 0, 2, 3, 4, 5]
        rmsd = self.spc1.kabsch(spc_shuffled, map_indices)
        self.assertAlmostEqual(rmsd, 0.0, delta=1e-5)

        # Test exception
        with self.assertRaises(SpeciesError):
            self.spc1.kabsch("not a species", [])

        # Test incorrect map_ length
        with self.assertRaises(SpeciesError):
            self.spc1.kabsch(self.spc1, [0, 1, 2])


    def test_assign_radicals_after_scission_cyclic(self):
        """
        Test radical assignment for a cyclic scission (single molecule result).
        Using Cyclopropane to represent a true ring opening.
        """
        mol = Molecule().from_smiles('C1CC1')
        
        # Find a C-C bond to remove to simulate a ring opening
        for bond in mol.get_all_edges():
            if bond.atom1.is_carbon() and bond.atom2.is_carbon():
                c1, c2 = bond.atom1, bond.atom2
                mol.remove_bond(bond)
                break
        
        self.assertEqual(c1.radical_electrons, 0)
        self.assertEqual(c2.radical_electrons, 0)
        
        spc = ARCSpecies(label='cyclopropane', mol=Molecule().from_smiles('C1CC1'))
        spc._assign_radicals_after_scission(mol=mol)
        
        self.assertEqual(c1.radical_electrons, 1)
        self.assertEqual(c2.radical_electrons, 1)

    def test_assign_radicals_after_scission_with_added_radical_list(self):
        """
        Test radical assignment using the added_radical tracking list (non-cyclic scission).
        """
        mol1 = Molecule().from_smiles('[CH3]')
        mol1.atoms[0].radical_electrons = 0
        
        spc = ARCSpecies(label='parent', mol=Molecule().from_smiles('CC'))
        added_radical = []
        
        spc._assign_radicals_after_scission(mol=mol1, label='fragment_A', added_radical=added_radical)
        self.assertEqual(mol1.atoms[0].radical_electrons, 1)
        self.assertEqual(added_radical, ['fragment_A'])
        
        # Reset the radical electron to simulate another atom in the same fragment needing one
        mol1.atoms[0].radical_electrons = 0
        with self.assertRaises(SpeciesError):
            spc._assign_radicals_after_scission(mol=mol1, label='fragment_A', added_radical=added_radical)


    def test_extensions_round_trip(self):
        """Test that a downstream extensions block is kept verbatim through as_dict(), from_dict() and copy()"""
        self.assertNotIn('extensions', ARCSpecies(label='CH4', smiles='C').as_dict())
        spc = ARCSpecies(label='CH3', smiles='[CH3]', extensions={'t3': T3_EXTENSION})
        species_dict = spc.as_dict()
        self.assertEqual(species_dict['extensions'], {'t3': T3_EXTENSION})
        self.assertEqual(ARCSpecies(species_dict=species_dict).extensions, {'t3': T3_EXTENSION})
        self.assertEqual(spc.copy().extensions, {'t3': T3_EXTENSION})
        species_dict['extensions']['t3']['key'] = 99
        self.assertEqual(spc.extensions['t3']['key'], 12)

    def test_from_dict_lifts_legacy_flat_t3_keys(self):
        """Test that the frozen list of flat T3 keys is moved into extensions['t3'] when a species is loaded"""
        species_dict = {'label': 'CH3', 'smiles': '[CH3]', **T3_EXTENSION}
        spc = ARCSpecies(species_dict=species_dict)
        self.assertEqual(spc.extensions, {'t3': T3_EXTENSION})
        written = spc.as_dict()
        self.assertEqual(written['extensions'], {'t3': T3_EXTENSION})
        for key in T3_EXTENSION:
            self.assertNotIn(key, written)
        self.assertIn('qm_label', species_dict)

    def test_lift_legacy_extension_keys(self):
        """Test lifting flat legacy keys: no-op, merge with an existing block, equal duplicates, and a conflict"""
        self.assertEqual(lift_legacy_extension_keys({'label': 'H2'}), {'label': 'H2'})
        lifted = lift_legacy_extension_keys({'label': 'CH3', 'qm_label': 's12_CH3',
                                             'extensions': {'t3': {'key': 12}, 'other': {'x': 1}}})
        self.assertEqual(lifted, {'label': 'CH3', 'extensions': {'t3': {'key': 12, 'qm_label': 's12_CH3'},
                                                                 'other': {'x': 1}}})
        lifted = lift_legacy_extension_keys({'label': 'CH3', 'key': 12, 'extensions': {'t3': {'key': 12}}})
        self.assertEqual(lifted, {'label': 'CH3', 'extensions': {'t3': {'key': 12}}})
        with self.assertRaises(InputError):
            lift_legacy_extension_keys({'label': 'CH3', 'key': 12, 'extensions': {'t3': {'key': 13}}})

    def test_malformed_extensions_raise_input_error(self):
        """Test that a malformed extensions block raises InputError on every path, with or without a flat legacy key"""
        self.assertIsNone(check_extensions(None))
        self.assertEqual(check_extensions({'t3': {'key': 12}}), {'t3': {'key': 12}})
        for bad in (5, 'abc', ['t3'], {'t3': 5}, {'t3': ['key']}, {1: {'key': 12}}):
            with self.assertRaises(InputError):
                check_extensions(bad)
            with self.assertRaises(InputError):
                ARCSpecies(label='H', smiles='[H]', extensions=bad)
            with self.assertRaises(InputError):
                ARCSpecies(species_dict={'label': 'H', 'smiles': '[H]', 'extensions': bad})
            with self.assertRaises(InputError):
                ARCSpecies(species_dict={'label': 'H', 'smiles': '[H]', 'qm_label': 'a', 'extensions': bad})
            with self.assertRaises(InputError):
                lift_legacy_extension_keys({'label': 'H', 'qm_label': 'a', 'extensions': bad})


class TestRotorSearch(unittest.TestCase):
    """Test the rotor search of a species' 2D graph and the bonds that are multiple in its resonance structures."""

    def test_search_rotors_finds_the_rotors_determine_rotors_records(self):
        """search_rotors() returns what determine_rotors() records, and records nothing itself"""
        for label, smiles in (('ethanol', 'CCO'), ('allyl', '[CH2]C=C'), ('pentenyl', '[CH2]C=CCC'),
                              ('N2H3', '[NH]N'), ('water', 'O')):
            with self.subTest(label=label):
                spc = ARCSpecies(label=label, smiles=smiles)
                rotors = spc.search_rotors()
                self.assertEqual(spc.rotors_dict, dict())
                self.assertEqual(spc.number_of_rotors, 0)
                spc.determine_rotors()
                self.assertEqual(list(spc.rotors_dict.values()), rotors)
                self.assertEqual(spc.number_of_rotors, len(rotors))

    def test_search_rotors_searches_every_localized_structure(self):
        """Pent-2-enyl: the rotor about the bond that is double in its first structure is found in its second"""
        spc = ARCSpecies(label='pentenyl', smiles='[CH2]C=CCC')
        self.assertEqual(len(spc.mol_list), 2)
        self.assertEqual([rotor['pivots'] for rotor in spc.search_rotors()], [[1, 2], [3, 4], [4, 5], [2, 3]])

    def test_search_rotors_without_a_graph(self):
        """No 2D graph, nothing to search"""
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        spc.mol, spc.mol_list = None, None
        self.assertIsNone(spc.search_rotors())

    def test_a_species_marked_to_skip_rotor_scans_keeps_its_mark_and_its_graph_is_searched(self):
        """determine_rotors() leaves a None rotors_dict alone; search_rotors() still searches the graph"""
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        spc.rotors_dict = None
        spc.determine_rotors()
        self.assertIsNone(spc.rotors_dict)
        self.assertEqual(len(spc.search_rotors()), 2)

    def test_resonance_multiple_bonds(self):
        """The bonds whose order exceeds 1 in some resonance structure, isomorphic structures included"""
        expected = {'ethane': ('CC', set()),
                    'butadiene': ('C=CC=C', {(1, 2), (3, 4)}),
                    'allyl': ('[CH2]C=C', {(1, 2), (2, 3)}),
                    'vinoxy': ('[CH2]C=O', {(1, 2), (2, 3)}),
                    'methyl': ('[CH3]', set())}
        for label, (smiles, bonds) in expected.items():
            with self.subTest(label=label):
                self.assertEqual(ARCSpecies(label=label, smiles=smiles).get_resonance_multiple_bonds(), bonds)

    def test_resonance_multiple_bonds_of_benzyl_include_its_exocyclic_bond(self):
        """Benzyl's ring-CH2 bond is double in the structures with the radical on the ring"""
        spc = ARCSpecies(label='benzyl', smiles='[CH2]c1ccccc1')
        self.assertIn((1, 2), spc.get_resonance_multiple_bonds())

    def test_resonance_multiple_bonds_are_unknown_without_resonance_structures(self):
        """A TS and a species without a graph"""
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=ARCSpecies(label='x', smiles='C=C').get_xyz())
        self.assertIsNotNone(ts.mol)
        self.assertIsNone(ts.get_resonance_multiple_bonds())
        no_graph = ARCSpecies(label='ethanol', smiles='CCO')
        no_graph.mol = None
        self.assertIsNone(no_graph.get_resonance_multiple_bonds())

    def test_resonance_multiple_bonds_of_an_ion_are_unknown(self):
        """Ions have no answer; a zwitterion, with a zero net charge, has one"""
        for label, smiles in (('allyl_cation', '[CH2+]C=C'), ('benzyl_anion', '[CH2-]c1ccccc1'),
                              ('acetaldehyde_enolate', '[CH2-]C=O')):
            with self.subTest(label=label):
                spc = ARCSpecies(label=label, smiles=smiles)
                self.assertNotEqual(spc.charge, 0)
                self.assertIsNone(spc.get_resonance_multiple_bonds())
        glycine = ARCSpecies(label='glycine_zwitterion', smiles='[NH3+]CC(=O)[O-]')
        self.assertEqual(glycine.charge, 0)
        self.assertEqual(glycine.get_resonance_multiple_bonds(), {(3, 4), (3, 5)})

    def test_has_net_charge(self):
        """By the charge, or by the graph"""
        for label, smiles, charged in (('hydroxide', '[OH-]', True), ('ammonium', '[NH4+]', True),
                                       ('glycine_zwitterion', '[NH3+]CC(=O)[O-]', False), ('water', 'O', False)):
            with self.subTest(label=label):
                self.assertIs(ARCSpecies(label=label, smiles=smiles).has_net_charge(), charged)
        water = ARCSpecies(label='water', smiles='O')
        water.charge = -1
        self.assertIs(water.has_net_charge(), True)
        no_graph = ARCSpecies(label='water', smiles='O')
        no_graph.mol = None
        self.assertIs(no_graph.has_net_charge(), False)

    def test_resonance_multiple_bonds_of_an_ion_whose_charge_was_given_are_unknown(self):
        """A charge given for a neutral graph"""
        spc = ARCSpecies(label='butadiene', smiles='C=CC=C')
        spc.charge = 1
        self.assertIsNone(spc.get_resonance_multiple_bonds())

    def test_resonance_multiple_bonds_are_unknown_when_generation_fails(self):
        """No resonance structures, no answer"""
        spc = ARCSpecies(label='butadiene', smiles='C=CC=C')
        with unittest.mock.patch('arc.species.species.generate_resonance_structures_safely', return_value=None):
            self.assertIsNone(spc.get_resonance_multiple_bonds())

    def test_determine_rotors_records_these_rotors(self):
        """The pivots, top and scan of the rotors determine_rotors() records, in order"""
        expected = {
            'ethane': ('CC', dict(), [([1, 2], [1, 3, 4, 5], [3, 1, 2, 6])]),
            'pentenyl': ('[CH2]C=CCC', dict(), [([1, 2], [1, 6, 7], [6, 1, 2, 3]),
                                                ([3, 4], [3, 9, 2, 8, 1, 6, 7], [2, 3, 4, 5]),
                                                ([4, 5], [5, 12, 13, 14], [3, 4, 5, 12]),
                                                ([2, 3], [2, 8, 1, 6, 7], [1, 2, 3, 4])]),
            'ethanol_brute_force': ('CCO', {'directed_rotors': {'brute_force_sp': [['all']]}},
                                    [([[1, 2], [2, 3]], [[1, 4, 5, 6], [3, 9]], [[4, 1, 2, 3], [1, 2, 3, 9]])]),
        }
        for label, (smiles, kwargs, rotors) in expected.items():
            with self.subTest(label=label):
                spc = ARCSpecies(label=label, smiles=smiles, **kwargs)
                spc.determine_rotors()
                self.assertEqual([(rotor['pivots'], rotor['top'], rotor['scan']) for rotor in spc.rotors_dict.values()],
                                 rotors)


class TestConformerProvenance(unittest.TestCase):
    """Test the per-conformer level and energy-source records that stay in lockstep with ``conformers``."""

    def test_force_field_conformers_are_recorded_as_never_optimized_force_field_energies(self):
        """Test that generate_conformers() records null levels and the kcal/mol force-field kind"""
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        spc.generate_conformers(n_confs=3)
        self.assertGreater(len(spc.conformers), 1)
        self.assertEqual(spc.conformer_levels, [None] * len(spc.conformers))
        self.assertEqual(spc.conformer_energy_sources,
                         [{'kind': 'force_field_kcal_mol', 'level': None, 'force_field': 'MMFF94s (rdkit)'}]
                         * len(spc.conformers))

    def test_a_force_field_energy_in_an_unknown_unit_is_named_without_a_kind(self):
        """Test that an energy that is not known to be kcal/mol records the force field but no kind"""
        confs = [{'xyz': ARCSpecies(label='ethanol', smiles='CCO').get_xyz(), 'FF energy': 1.0,
                  'force_field': 'UFF (openbabel)', 'force_field_unit': 'kJ/mol'}]
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        with unittest.mock.patch('arc.species.species.conformers.generate_conformers', return_value=confs):
            spc.generate_conformers(n_confs=1)
        self.assertEqual(spc.conformer_energy_sources, [{'kind': None, 'level': None,
                                                         'force_field': 'UFF (openbabel)'}])

    def test_placeholder_conformer_energies_have_no_recorded_source(self):
        """Test that the cheat sheet, monoatomic and diatomic conformers, whose 0 is no force-field energy, have none"""
        for label, smiles in (('H2', '[H][H]'), ('CH2', '[CH2]'), ('C2H3', '[CH]=C'), ('H', '[H]'), ('OH', '[OH]')):
            with self.subTest(label=label):
                spc = ARCSpecies(label=label, smiles=smiles)
                spc.generate_conformers(n_confs=1)
                self.assertEqual(len(spc.conformers), 1)
                self.assertEqual(spc.conformer_energy_sources, [None])

    def test_conformers_added_after_others_keep_the_lists_in_lockstep(self):
        """Test that a second generation appends records for the appended conformers only"""
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        spc.generate_conformers(n_confs=2)
        spc.record_conformer_geometry_level(0, Level(method='b3lyp', basis='6-31g'))
        n_before = len(spc.conformers)
        spc.generate_conformers(n_confs=2)
        self.assertEqual(len(spc.conformer_levels), len(spc.conformers))
        self.assertEqual(len(spc.conformer_energy_sources), len(spc.conformers))
        self.assertEqual(spc.conformer_levels[0]['method'], 'b3lyp')
        self.assertGreater(len(spc.conformers), n_before)
        self.assertTrue(all(level is None for level in spc.conformer_levels[n_before:]))

    def test_user_supplied_conformers_have_no_recorded_provenance(self):
        """Test that xyz given by the user carry null levels and energies of unknown origin"""
        xyz = ARCSpecies(label='ethanol', smiles='CCO').get_xyz()
        spc = ARCSpecies(label='ethanol', smiles='CCO', xyz=[xyz, xyz])
        self.assertEqual(len(spc.conformers), 2)
        self.assertEqual(spc.conformer_levels, [None, None])
        self.assertEqual(spc.conformer_energy_sources, [None, None])

    def test_recording_is_ignored_for_an_index_without_a_conformer(self):
        """Test that an out of range index changes nothing and does not raise"""
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        spc.generate_conformers(n_confs=2)
        levels, sources = list(spc.conformer_levels), list(spc.conformer_energy_sources)
        spc.record_conformer_geometry_level(len(spc.conformers), Level(method='b3lyp', basis='6-31g'))
        spc.record_conformer_energy_source(len(spc.conformers), 'electronic_kj_mol')
        self.assertEqual(spc.conformer_levels, levels)
        self.assertEqual(spc.conformer_energy_sources, sources)

    def test_sync_fits_the_lists_to_the_conformers(self):
        """Test that sync_conformer_provenance() pads short lists with None and drops surplus entries"""
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        xyz = spc.get_xyz()
        spc.conformers = [xyz, xyz, xyz]
        spc.conformer_levels = [{'method': 'b3lyp'}]
        spc.conformer_energy_sources = [None] * 5
        spc.sync_conformer_provenance()
        self.assertEqual(spc.conformer_levels, [{'method': 'b3lyp'}, None, None])
        self.assertEqual(spc.conformer_energy_sources, [None, None, None])

    def test_as_dict_round_trips_the_records_and_an_old_dict_loads_as_nulls(self):
        """Test the restart round trip, and that a dict without the new keys gets null lists of the right length"""
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        spc.generate_conformers(n_confs=2)
        spc.record_conformer_geometry_level(1, Level(method='b3lyp', basis='6-31g'))
        spc.record_conformer_energy_source(1, 'electronic_kj_mol', Level(method='b3lyp', basis='6-31g'))
        restored = ARCSpecies(species_dict=spc.as_dict())
        self.assertEqual(restored.conformer_levels, spc.conformer_levels)
        self.assertEqual(restored.conformer_energy_sources, spc.conformer_energy_sources)
        old = spc.as_dict()
        del old['conformer_levels']
        del old['conformer_energy_sources']
        self.assertEqual(ARCSpecies(species_dict=old).conformer_levels, [None] * len(spc.conformers))

    def test_the_conformer_log_is_recorded_with_the_level_and_stays_in_lockstep(self):
        """Test that a log is recorded beside the level, padded for old restarts, and dropped by a reset"""
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        spc.generate_conformers(n_confs=3)
        self.assertEqual(spc.conformer_logs, [None] * len(spc.conformers))
        spc.record_conformer_geometry_level(1, Level(method='b3lyp', basis='6-31g'),
                                            log_path='/runs/conf_opt_1/output.out')
        self.assertEqual(spc.conformer_logs[1], '/runs/conf_opt_1/output.out')
        self.assertIsNone(spc.conformer_logs[0])
        spc.record_conformer_geometry_level(0, None)
        self.assertIsNone(spc.conformer_logs[0])
        restored = ARCSpecies(species_dict=spc.as_dict())
        self.assertEqual(restored.conformer_logs, spc.conformer_logs)
        old = spc.as_dict()
        del old['conformer_logs']
        self.assertEqual(ARCSpecies(species_dict=old).conformer_logs, [None] * len(spc.conformers))
        n_before = len(spc.conformers)
        spc.generate_conformers(n_confs=2)
        self.assertEqual(len(spc.conformer_logs), len(spc.conformers))
        self.assertGreater(len(spc.conformers), n_before)
        self.assertEqual(spc.conformer_logs[1], '/runs/conf_opt_1/output.out')
        spc.reset_conformer_provenance()
        self.assertEqual(spc.conformer_logs, [None] * len(spc.conformers))

    def test_the_conformer_input_options_are_recorded_and_stay_in_lockstep(self):
        """Test that each conformer's geometry and energy options are recorded, survive a restart and keep lockstep"""
        opt = '#P opt=(calcfc) wb97xd/def2svp IOp(2/9=2000)'
        sp = '!uKS wb97x-d3 def2-tzvp tightscf\n!sp\n%scf\nMaxIter 999\nend'
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        spc.generate_conformers(n_confs=3)
        self.assertEqual(spc.conformer_input_options, [None] * len(spc.conformers))
        level = Level(method='wb97xd', basis='def2svp')
        spc.record_conformer_geometry_level(1, level, log_path='/runs/conf_opt_1/output.out', input_options=opt)
        spc.record_conformer_energy_source(1, 'electronic_kj_mol', Level(method='wb97x-d3', basis='def2-tzvp'),
                                           input_options=sp)
        self.assertEqual(spc.conformer_input_options[1], opt)
        self.assertEqual(spc.conformer_energy_sources[1]['input_options'], sp)
        spc.record_conformer_geometry_level(2, level, input_options='')
        spc.record_conformer_energy_source(2, 'electronic_kj_mol', level)
        self.assertIsNone(spc.conformer_input_options[2])
        self.assertNotIn('input_options', spc.conformer_energy_sources[2])
        spc.record_conformer_geometry_level(len(spc.conformers), level, input_options=opt)
        self.assertEqual(len(spc.conformer_input_options), len(spc.conformers))
        restored = ARCSpecies(species_dict=spc.as_dict())
        self.assertEqual(restored.conformer_input_options, spc.conformer_input_options)
        self.assertEqual(restored.conformer_energy_sources[1]['input_options'], sp)
        old = spc.as_dict()
        del old['conformer_input_options']
        self.assertEqual(ARCSpecies(species_dict=old).conformer_input_options, [None] * len(spc.conformers))
        n_before = len(spc.conformers)
        spc.generate_conformers(n_confs=2)
        self.assertGreater(len(spc.conformers), n_before)
        self.assertEqual(len(spc.conformer_input_options), len(spc.conformers))
        self.assertEqual(spc.conformer_input_options[1], opt)
        spc.conformers = spc.conformers[:2]
        spc.sync_conformer_provenance()
        self.assertEqual(spc.conformer_input_options, [None, opt])
        spc.reset_conformer_provenance()
        self.assertEqual(spc.conformer_input_options, [None] * len(spc.conformers))

    def test_the_conformer_arc_releases_are_recorded_and_stay_in_lockstep(self):
        """Test that the ARC that ran each conformer's optimization survives a restart, and an old dict has none"""
        release = {'arc_version': '1.1.0', 'arc_git_commit': 'a' * 40}
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        spc.generate_conformers(n_confs=3)
        n_confs = len(spc.conformers)
        spc.record_conformer_geometry_level(1, Level(method='wb97xd', basis='def2svp'), arc_release=release)
        self.assertEqual(spc.conformer_arc_releases, [None, release] + [None] * (n_confs - 2))
        restart = spc.as_dict()
        self.assertEqual(ARCSpecies(species_dict=restart).conformer_arc_releases, spc.conformer_arc_releases)
        del restart['conformer_arc_releases']
        self.assertEqual(ARCSpecies(species_dict=restart).conformer_arc_releases, [None] * n_confs)
        spc.generate_conformers(n_confs=2)
        self.assertEqual(len(spc.conformer_arc_releases), len(spc.conformers))
        spc.record_conformer_geometry_level(1, Level(method='wb97xd', basis='def2svp'))
        self.assertIsNone(spc.conformer_arc_releases[1])
        spc.record_conformer_geometry_level(1, Level(method='wb97xd', basis='def2svp'), arc_release=release)
        spc.reset_conformer_provenance()
        self.assertEqual(spc.conformer_arc_releases, [None] * len(spc.conformers))

    def test_the_e0_switches_and_arkane_rotor_modes_round_trip_and_default_to_null(self):
        """Test that the record of the Arkane run that wrote e0 survives a restart, and an old dict has none"""
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        self.assertIsNone(spc.e0_atom_corrections_applied)
        self.assertIsNone(spc.e0_bond_corrections_applied)
        self.assertIsNone(spc.arkane_rotor_modes)
        self.assertNotIn('arkane_rotor_modes', spc.as_dict())
        self.assertIsNone(spc.e0_aec_yml_sha256)
        self.assertNotIn('e0_aec_yml_sha256', spc.as_dict())
        spc.e0, spc.e0_atom_corrections_applied, spc.e0_bond_corrections_applied = -100.0, True, False
        spc.e0_aec_yml_sha256 = 'a' * 64
        spc.arkane_rotor_modes = ['HinderedRotor', 'FreeRotor']
        restored = ARCSpecies(species_dict=spc.as_dict())
        self.assertEqual(restored.e0_aec_yml_sha256, 'a' * 64)
        self.assertIs(restored.e0_atom_corrections_applied, True)
        self.assertIs(restored.e0_bond_corrections_applied, False)
        self.assertEqual(restored.arkane_rotor_modes, ['HinderedRotor', 'FreeRotor'])
        spc.arkane_rotor_modes = []
        self.assertEqual(ARCSpecies(species_dict=spc.as_dict()).arkane_rotor_modes, [])

    def test_copy_e0_from_takes_the_switches_with_the_value_and_only_when_there_is_none(self):
        """Test that copy_e0_from() brings the switches of the run along and never replaces an existing e0"""
        source = ARCSpecies(label='a', smiles='CCO')
        source.e0, source.e0_atom_corrections_applied, source.e0_bond_corrections_applied = -50.0, True, False
        source.e0_aec_yml_sha256 = 'a' * 64
        target = ARCSpecies(label='a', smiles='CCO')
        target.copy_e0_from(source)
        self.assertEqual((target.e0, target.e0_atom_corrections_applied, target.e0_bond_corrections_applied,
                          target.e0_aec_yml_sha256), (-50.0, True, False, 'a' * 64))
        other = ARCSpecies(label='a', smiles='CCO')
        other.e0, other.e0_atom_corrections_applied, other.e0_bond_corrections_applied = -70.0, False, False
        other.e0_aec_yml_sha256 = 'b' * 64
        target.copy_e0_from(other)
        self.assertEqual((target.e0, target.e0_atom_corrections_applied, target.e0_bond_corrections_applied,
                          target.e0_aec_yml_sha256), (-50.0, True, False, 'a' * 64))
        zero = ARCSpecies(label='a', smiles='CCO')
        zero.e0 = 0.0
        zero.copy_e0_from(source)
        self.assertEqual((zero.e0, zero.e0_atom_corrections_applied, zero.e0_aec_yml_sha256), (0.0, None, None))


class TestTSGuess(unittest.TestCase):
    """
    Contains unit tests for the TSGuess class
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.tsg1 = TSGuess(method='AutoTST', family='H_Abstraction')
        cls.xyz_2 = """N       0.9177905887     0.5194617797     0.0000000000
                   H       1.8140204898     1.0381941417     0.0000000000
                   H      -0.4763167868     0.7509348722     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000000
                   N      -1.4430010939     0.0274543367     0.0000000000
                   H      -0.6371484821    -0.7497769134     0.0000000000
                   H      -2.0093636431     0.0331190314    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""
        cls.tsg2 = TSGuess(xyz=cls.xyz_2)
        cls.xyz_3 = """N       1.9177905887     0.5194617797     0.0000000000
                   H       1.8140204898     1.0381941417     0.0000000000
                   H      -0.4763167868     0.7509348722     0.0000000000
                   N       0.9992350860    -0.7048575683     0.0000000000
                   N      -1.4430010939     0.0274543367     0.0000000000
                   H      -0.6371484821    -0.7497769134     0.0000000000
                   H      -2.0093636431     0.0331190314    -0.8327683174
                   H      -2.0093636431     0.0331190314     0.8327683174"""
        cls.tsg3 = TSGuess(method='KinBot', family='H_Abstraction', xyz=cls.xyz_3)
        cls.tsg3.index = 3
        cls.tsg3.method_index = 1
        cls.tsg3.method_direction = 'F'
        cls.tsg3.success = True

    def test_str(self):
        """Test the string representation of the object"""
        str_representation = str(self.tsg3)
        expected_representation = 'TSGuess(index=3, method="kinbot", method_index=1, method_direction="F", success=True)'
        self.assertEqual(str_representation, expected_representation)

    def test_as_dict(self):
        """Test TSGuess.as_dict()"""
        tsg_dict = self.tsg1.as_dict()
        expected_dict = {'method': 'autotst',
                         'method_sources': ['autotst'],
                         'conformer_index': None,
                         'family': 'H_Abstraction',
                         'index': None,
                         'success': None,
                         'method_index': None,
                         't0': None,
                         }
        self.assertEqual(tsg_dict, expected_dict)

    def test_from_dict(self):
        """
        Test TSGuess.from_dict()

        Also tests that the round trip to and from a dictionary ended in an RMG Reaction object.
        """
        ts_dict = self.tsg1.as_dict()
        tsg = TSGuess(ts_dict=ts_dict)
        self.assertEqual(tsg.method, 'autotst')
        self.assertEqual(tsg.method_sources, ['autotst'])
        ts_dict_for_report = self.tsg1.as_dict(for_report=True)
        self.assertEqual(list(ts_dict_for_report.keys()), ['method', 'method_sources', 'method_index', 'success', 'index',
                                                           'conformer_index', 'initial_xyz', 'opt_xyz'])

    def test_level_round_trip(self):
        """Test that the TSGuess.level attribute survives an as_dict()/from_dict() round trip"""
        level = {'method': 'wb97x-d3', 'basis': 'def2-tzvp', 'software': 'orca'}
        tsg = TSGuess(method='orca_neb', success=True, level=level)
        tsg_dict = tsg.as_dict()
        self.assertEqual(tsg_dict['level'], level)
        tsg_restored = TSGuess(ts_dict=tsg_dict)
        self.assertEqual(tsg_restored.level, level)
        # A guess without a level round-trips to None and omits the key.
        tsg_no_level = TSGuess(method='gcn', success=True)
        self.assertIsNone(tsg_no_level.level)
        tsg_no_level_dict = tsg_no_level.as_dict()
        self.assertNotIn('level', tsg_no_level_dict)
        self.assertIsNone(TSGuess(ts_dict=tsg_no_level_dict).level)

    def test_execution_time_survives_the_dict_round_trip(self):
        """Test that a non-zero execution time is not zeroed by an as_dict()/from_dict() restart round trip"""
        for execution_time in [datetime.timedelta(seconds=3, microseconds=420000),
                               datetime.timedelta(days=2, hours=3),
                               datetime.timedelta(0),
                               ]:
            tsg = TSGuess(method='KinBot', family='H_Abstraction', xyz=self.xyz_3, success=True)
            tsg.execution_time = execution_time
            tsg_dict = tsg.as_dict()
            self.assertEqual(tsg_dict['execution_time'], str(execution_time))
            restored = TSGuess(ts_dict=tsg_dict)
            self.assertEqual(restored.execution_time, execution_time,
                             msg=f'execution time {str(execution_time)!r} was not preserved by the round trip')

    def test_a_user_guess_execution_time_is_overwritten_without_being_parsed(self):
        """Test that restoring a user guess does not warn about an execution time it then discards"""
        restart_path = os.path.join(ARC_PATH, 'arc', 'testing', 'restart', '2_restart_rate', 'restart.yml')
        ts_dicts = [ts_dict for spc_dict in read_yaml_file(restart_path)['species']
                    for ts_dict in spc_dict.get('ts_guesses') or list()]
        self.assertTrue(any(ts_dict.get('execution_time') == '0' for ts_dict in ts_dicts),
                        msg='the fixture no longer holds an unparseable execution time, so this test is vacuous')
        with self.assertNoLogs('arc', level='WARNING'):
            restored = [TSGuess(ts_dict=ts_dict) for ts_dict in ts_dicts]
        for tsg in restored:
            self.assertIn('user guess', tsg.method)
            self.assertEqual(tsg.execution_time, datetime.timedelta(0))

    def test_an_unparseable_execution_time_still_warns_when_it_is_kept(self):
        """Test that an unparseable execution time of a guess that keeps it is still reported"""
        with self.assertLogs('arc', level='WARNING'):
            tsg = TSGuess(ts_dict={'method': 'kinbot', 'execution_time': '0', 'initial_xyz': self.xyz_3})
        self.assertIsNone(tsg.execution_time)

    def test_process_xyz(self):
        """Test the process_xyz() method"""
        # path
        tsg_1 = TSGuess(method='user guess 1', xyz=os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH2+N2H3.out'))
        self.assertEqual(tsg_1.initial_xyz['symbols'], ('N', 'H', 'H', 'N', 'H', 'H', 'N', 'H'))

        # str
        xyz_str = """N      -0.44735300    0.68014700   -0.09089500
                     H      -0.45117100    1.14212100    0.81470100
                     H       0.67466500    0.38087400   -0.23231200
                     N      -1.22855900   -0.47112100   -0.00376900
                     H      -1.81591200   -0.50329100    0.81549900
                     H      -1.78227800   -0.57066300   -0.84167400
                     N       1.90970800   -0.14857900   -0.07003300
                     H       1.74001300   -0.84912300    0.66973800"""
        tsg_2 = TSGuess(method='user guess 2', xyz=xyz_str)
        self.assertEqual(tsg_2.initial_xyz['symbols'], ('N', 'H', 'H', 'N', 'H', 'H', 'N', 'H'))

        # dict
        xyz_dict = {'symbols': ('N', 'H', 'H', 'N', 'H', 'H', 'N', 'H'),
                    'isotopes': (14, 1, 1, 14, 1, 1, 14, 1),
                    'coords': ((-0.447353, 0.680147, -0.090895), (-0.451171, 1.142121, 0.814701),
                               (0.674665, 0.380874, -0.232312), (-1.228559, -0.471121, -0.003769),
                               (-1.815912, -0.503291, 0.815499), (-1.782278, -0.570663, -0.841674),
                               (1.909708, -0.148579, -0.070033), (1.740013, -0.849123, 0.669738))}
        tsg_3 = TSGuess(method='user guess 3', xyz=xyz_dict)
        self.assertEqual(tsg_3.initial_xyz['symbols'], ('N', 'H', 'H', 'N', 'H', 'H', 'N', 'H'))

    def test_get_xyz(self):
        """Test the get_xyz() method"""
        self.assertIsNone(self.tsg1.get_xyz())
        self.assertEqual(self.tsg2.get_xyz()['symbols'], ('N', 'H', 'H', 'N', 'N', 'H', 'H', 'H'))
        tsg = TSGuess(xyz=self.xyz_2)
        tsg.opt_xyz = {'symbols': ('C',), 'coords': ((-1.0, 0.0, 0.0),)}
        self.assertEqual(tsg.get_xyz()['symbols'], ('C',))

    def test_almost_equal_tsgs(self):
        """Test the almost_equal_tsgs() method."""
        self.assertTrue(self.tsg2.almost_equal_tsgs(self.tsg2))
        self.assertFalse(self.tsg3.almost_equal_tsgs(self.tsg2))
        self.assertFalse(self.tsg2.almost_equal_tsgs(self.tsg3))


    def test_add_method_source(self):
        """Test adding a method to a TS guess's method_sources"""
        tsg = TSGuess(method='KinBot', success=True)
        self.assertEqual(tsg.method_sources, ['kinbot'])
        tsg.add_method_source('GoFlow')
        tsg.add_method_source('goflow')
        tsg.add_method_source('Linear (w=0.35, 1)')
        self.assertEqual(tsg.method_sources, ['kinbot', 'goflow', 'linear (w=0.35, 1)'])

    def test_other_method_sources(self):
        """The sources a renamed guess reports besides its method name each method once, case-insensitively"""
        tsg = TSGuess(method='Heuristics', success=True)
        tsg.method += ' and GCN'
        tsg.add_method_source('GCN')
        self.assertEqual(tsg.method_sources, ['heuristics', 'gcn'])
        self.assertEqual(tsg.other_method_sources(), [])
        tsg.add_method_source('GoFlow')
        self.assertEqual(tsg.other_method_sources(), ['goflow'])
        self.assertEqual(TSGuess(method='Linear (w=0.35, 1)', success=True).other_method_sources(), [])

TS0_CONF_0 = """O       1.29503100   -0.10783400    0.00000100
H       1.38087500    0.85868300   -0.00000100
C      -1.20395400    0.00755100    0.00000100
H       0.00766600   -0.17858500   -0.00002000
H      -1.38410100    1.08884500    0.00008300
H      -1.57048400   -0.47571900   -0.91306300
H      -1.57047900   -0.47585800    0.91299300"""

TS0_CONF_2 = """O       0.04727500   -1.29949900   -0.00000000
H      -0.92221100   -1.34391100   -0.00000000
C       0.04727500    1.20415500    0.00000000
H       0.17043600   -0.01444300    0.00000000
H       1.07908100    1.57540000    0.00000000
H      -0.49458100    1.47700600   -0.91276900
H      -0.49458100    1.47700600    0.91276900"""

TS3_CONF_1 = """C      -1.55999800   -0.09499500   -0.00000100
H      -1.54613600   -0.66021400    0.93471600
H      -2.06781400    0.87031300   -0.00215700
H      -1.54504700   -0.66384100   -0.93249700
C       0.61314700    0.56683700   -0.00001100
O       1.35501300   -0.29716400    0.00000100"""

TS3_CONF_6 = """C      -1.56062600   -0.09547100    0.00022300
H      -2.03058500    0.77263400    0.46453100
H      -1.68070900   -0.21615000   -1.07863000
H      -1.45219600   -1.00137300    0.60075100
C       0.61294200    0.56570100    0.00255200
O       1.35619900   -0.29706200   -0.00041300"""

TS3_CONF_12 = """C       1.56086400    0.09607300   -0.00000000
C      -0.61060500   -0.56221500   -0.00000000
O      -1.35978300    0.29565600    0.00000000
H       1.41097300    1.17806700   -0.00019100
H       1.88292100   -0.37339000   -0.93150200
H       1.88282100   -0.37307200    0.93169600"""

TS3_CONF_13 = """C       1.55995800    0.09499800    0.00000400
C      -0.61314600   -0.56685900   -0.00000600
O      -1.35496200    0.29718600   -0.00000200
H       1.54581600    0.66160100   -0.93386600
H       2.06762600   -0.87038800    0.00054900
H       1.54537900    0.66246700    0.93334000"""


BUTANOL_C3_HO2_TS = """C    -1.36752930   -0.89536926    0.02583360
C    -0.69029807    0.22775237    0.79974377
O    -1.09409042    1.48432199    0.26312102
C     0.83895616    0.12750132    0.82387050
C     1.50591319    0.17681012   -0.54475879
H    -2.45613499   -0.80922296    0.11486749
H    -1.14334801   -0.84150068   -1.04445063
H    -1.06545698   -1.87688729    0.40308725
H    -1.04867557    0.19976677    1.83500239
H    -0.91422222    1.47882045   -0.69202877
H     1.13537238   -0.79854081    1.33038369
H     1.32580815    1.15393065    1.55319758
H     1.26651496    1.10317554   -1.07511971
H     2.59397839    0.13145224   -0.43012231
H     1.20443523   -0.66968536   -1.16841926
O     1.75856547    2.06631227    2.20148831
O     3.04343650    1.77748249    2.38745555
H     3.20385700    2.11569679    1.49259447"""


def reflect_xyz(xyz: dict) -> dict:
    """
    Return the mirror image of a geometry through the xy plane.

    Args:
        xyz (dict): The geometry.

    Returns:
        dict: The reflected geometry, in the same atom order.
    """
    return xyz_from_data(coords=[(x, y, -z) for x, y, z in xyz['coords']], symbols=xyz['symbols'])


def move_atom_along_bond(xyz: str, anchor: int, atom: int, distance: float) -> dict:
    """
    Move ``atom`` along the ``anchor``-``atom`` axis to the given distance from ``anchor``.

    Args:
        xyz (str): The geometry as a string.
        anchor (int): The index of the fixed atom.
        atom (int): The index of the atom to move.
        distance (float): The new ``anchor``-``atom`` distance in Angstrom.

    Returns:
        dict: The modified geometry.
    """
    xyz_dict = str_to_xyz(xyz)
    coords = np.array(xyz_dict['coords'])
    coords[atom] = coords[anchor] + set_vector_length(coords[atom] - coords[anchor], distance)
    return xyz_from_data(coords=coords, symbols=xyz_dict['symbols'])


def make_opt_tsg(index: int, method: str, xyz: str | dict, energy: float | None) -> TSGuess:
    """
    Make a successful TS guess that carries an optimized geometry and an energy.

    Args:
        index (int): The guess index.
        method (str): The guess method.
        xyz (str | dict): The optimized geometry.
        energy (float | None): The energy in kJ/mol.

    Returns:
        TSGuess: The guess.
    """
    tsg = TSGuess(index=index, method=method, success=True, xyz=xyz, energy=energy)
    tsg.opt_xyz = xyz
    return tsg


class TestTSGuessPermutedFold(unittest.TestCase):
    """
    Contains unit tests showing that TS guesses with the same structure but different atom numbering stay apart.
    """

    def cluster(self, tsgs: list[TSGuess]) -> ARCSpecies:
        """
        Cluster the given guesses on a fresh TS species.

        Args:
            tsgs (list[TSGuess]): The guesses.

        Returns:
            ARCSpecies: The TS species after clustering.
        """
        ts = ARCSpecies(label='TS', is_ts=True)
        ts.ts_guesses = tsgs
        ts.cluster_tsgs()
        return ts

    def test_cluster_tsgs_keeps_swapped_methyl_h_apart(self):
        """Two guesses that differ only by swapping two methyl H atoms do not fold."""
        swapped = sort_xyz_using_indices(str_to_xyz(TS0_CONF_0), [0, 1, 2, 3, 5, 4, 6])
        ts = self.cluster([make_opt_tsg(0, 'goflow', TS0_CONF_0, 0.0),
                           make_opt_tsg(1, 'linear', swapped, 0.0)])
        self.assertEqual([tsg.method_sources for tsg in ts.ts_guesses], [['goflow'], ['linear']])

    def test_cluster_tsgs_keeps_heavy_atoms_first_apart(self):
        """The same geometry listed with heavy atoms first does not fold."""
        heavy_first = sort_xyz_using_indices(str_to_xyz(TS0_CONF_0), [0, 2, 1, 3, 4, 5, 6])
        ts = self.cluster([make_opt_tsg(0, 'goflow', TS0_CONF_0, 0.0),
                           make_opt_tsg(1, 'linear', heavy_first, 0.0)])
        self.assertEqual([tsg.method_sources for tsg in ts.ts_guesses], [['goflow'], ['linear']])

    def test_almost_equal_tsgs_keeps_pilot_heavy_atoms_first_pair_apart(self):
        """A goflow opt and a linear opt (heavy atoms first) that ended on the same TS conformer do not fold."""
        goflow = make_opt_tsg(0, 'goflow', TS3_CONF_1, 0.0)
        linear = make_opt_tsg(1, 'linear (w=0.50, 0)', TS3_CONF_13, 0.0)
        self.assertFalse(goflow.almost_equal_tsgs(linear))

    def test_almost_equal_tsgs_keeps_distinct_pilot_conformers(self):
        """Different TS conformers of one reaction within the energy window stay apart."""
        ts0_a = make_opt_tsg(0, 'heuristics', TS0_CONF_0, 0.0)
        ts0_b = make_opt_tsg(1, 'heuristics', TS0_CONF_2, 0.0409)
        self.assertFalse(ts0_a.almost_equal_tsgs(ts0_b))
        ts3_a = make_opt_tsg(0, 'goflow', TS3_CONF_1, 0.0)
        ts3_b = make_opt_tsg(1, 'rits', TS3_CONF_6, 0.0672)
        self.assertFalse(ts3_a.almost_equal_tsgs(ts3_b))
        ts3_c = make_opt_tsg(0, 'goflow', TS3_CONF_1, None)
        ts3_d = make_opt_tsg(1, 'linear (w=0.35, 0)', TS3_CONF_12, None)
        self.assertFalse(ts3_c.almost_equal_tsgs(ts3_d))

    def test_almost_equal_tsgs_migrating_h_vs_spectator_h(self):
        """A migrating H put back in a spectator position on its carbon is a different structure."""
        spectator_like = move_atom_along_bond(TS0_CONF_0, anchor=2, atom=3, distance=1.09)
        relabeled_spectator_like = sort_xyz_using_indices(spectator_like, [0, 1, 2, 4, 3, 5, 6])
        ts_a = make_opt_tsg(0, 'goflow', TS0_CONF_0, 0.0)
        self.assertFalse(ts_a.almost_equal_tsgs(make_opt_tsg(2, 'linear', spectator_like, 0.0)))
        self.assertFalse(ts_a.almost_equal_tsgs(make_opt_tsg(3, 'linear', relabeled_spectator_like, 0.0)))

    def test_almost_equal_tsgs_keeps_migrating_h_listed_as_spectator_apart(self):
        """The same geometry listed with the migrating H in a spectator H's slot does not fold."""
        relabeled = sort_xyz_using_indices(str_to_xyz(TS0_CONF_0), [0, 1, 2, 4, 3, 5, 6])
        ts_a = make_opt_tsg(0, 'goflow', TS0_CONF_0, 0.0)
        ts_b = make_opt_tsg(1, 'linear', relabeled, 0.0)
        self.assertFalse(ts_a.almost_equal_tsgs(ts_b))

    def test_almost_equal_tsgs_folds_mirror_image_same_numbering(self):
        """A TS conformer and its mirror image with the same atom numbering fold."""
        xyz = str_to_xyz(TS3_CONF_6)
        ts_a = make_opt_tsg(0, 'goflow', xyz, 0.0)
        ts_b = make_opt_tsg(1, 'rits', reflect_xyz(xyz), 0.0)
        self.assertTrue(ts_a.almost_equal_tsgs(ts_b))

    def test_almost_equal_tsgs_keeps_renumbered_mirror_image_apart(self):
        """A TS conformer and its renumbered mirror image do not fold, since they differ in atom order."""
        xyz = str_to_xyz(TS3_CONF_6)
        mirror = reflect_xyz(sort_xyz_using_indices(str_to_xyz(TS3_CONF_6), [0, 4, 5, 2, 1, 3]))
        ts_a = make_opt_tsg(0, 'goflow', xyz, 0.0)
        ts_b = make_opt_tsg(1, 'rits', mirror, 0.0)
        self.assertFalse(ts_a.almost_equal_tsgs(ts_b))

    def test_cluster_tsgs_never_folds_a_converged_guess_into_an_unconverged_renumbered_copy(self):
        """A converged guess and an unconverged renumbered copy remain separate in either insertion order."""
        swapped = sort_xyz_using_indices(str_to_xyz(TS0_CONF_0), [0, 1, 2, 3, 5, 4, 6])
        for unconverged_first in (True, False):
            unconverged = TSGuess(index=0, method='goflow', success=True, xyz=TS0_CONF_0)
            converged = make_opt_tsg(1, 'linear', swapped, -5.0)
            ts = self.cluster([unconverged, converged] if unconverged_first else [converged, unconverged])
            self.assertEqual(len(ts.ts_guesses), 2)
            survivor = next(tsg for tsg in ts.ts_guesses if tsg.index == 1)
            self.assertEqual(survivor.energy, -5.0)
            self.assertIsNotNone(survivor.opt_xyz)
            self.assertEqual(survivor.method_sources, ['linear'])

    def test_cluster_tsgs_keeps_the_map_order_guess_when_an_earlier_guess_swaps_the_migrating_h(self):
        """An earlier iC3H7 <=> nC3H7 guess with the migrating H (6) and a spectator H (3) swapped does not absorb
        the later guess in the reaction's atom order."""
        xyz = check_xyz_dict(os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'TS3.log'))
        order = [0, 1, 2, 6, 4, 5, 3, 7, 8, 9]
        swapped = sort_xyz_using_indices(xyz, order)
        ts = self.cluster([make_opt_tsg(0, 'goflow', swapped, 0.0),
                           make_opt_tsg(1, 'heuristics', xyz, 0.0)])
        map_order = [tsg for tsg in ts.ts_guesses if tsg.index == 1]
        self.assertEqual(len(map_order), 1)
        self.assertEqual(map_order[0].opt_xyz, xyz)
        self.assertEqual(map_order[0].method_sources, ['heuristics'])

    def test_cluster_tsgs_folds_by_atom_order_not_by_handedness(self):
        """Clustering compares the C3 H abstraction TS of (S)-2-butanol + HO2 in atom order, not by handedness.

        A renumbered copy listed first stays apart whether or not it is also mirrored, because no atom map is
        searched. The mirror image in the same atom order folds, because its distance matrix is the same.
        """
        xyz = str_to_xyz(BUTANOL_C3_HO2_TS)
        renumbered = sort_xyz_using_indices(xyz, [0, 1, 2, 3, 4, 7, 6, 5, 8, 9, 11, 10, 14, 13, 12, 15, 16, 17])
        for first in (renumbered, reflect_xyz(renumbered)):
            ts = self.cluster([make_opt_tsg(0, 'rits', first, 0.0),
                               make_opt_tsg(1, 'heuristics', xyz, 0.0)])
            self.assertEqual([tsg.method_sources for tsg in ts.ts_guesses], [['rits'], ['heuristics']])
        ts = self.cluster([make_opt_tsg(0, 'rits', reflect_xyz(xyz), 0.0),
                           make_opt_tsg(1, 'heuristics', xyz, 0.0)])
        self.assertEqual([tsg.method_sources for tsg in ts.ts_guesses], [['rits', 'heuristics']])


class TestSkippedMethods(unittest.TestCase):
    """
    Contains unit tests for the skipped_methods record of a TS species.
    """

    def test_a_new_ts_has_no_skipped_methods(self):
        """A new TS species starts with an empty skipped_methods record."""
        self.assertEqual(ARCSpecies(label='TS0', is_ts=True).skipped_methods, dict())
        self.assertNotIn('skipped_methods', ARCSpecies(label='TS0', is_ts=True).as_dict())

    def test_skipped_methods_round_trip(self):
        """skipped_methods survives as_dict() and from_dict(), apart from unsuccessful_methods."""
        ts = ARCSpecies(label='TS1', is_ts=True)
        ts.skipped_methods = {'autotst': 'AUTOTST_PYTHON is not set', 'kinbot': 'KINBOT_PYTHON is not set'}
        ts.unsuccessful_methods = ['gcn']
        species_dict = ts.as_dict()
        self.assertEqual(species_dict['skipped_methods'], ts.skipped_methods)
        restored = ARCSpecies(species_dict=species_dict)
        self.assertEqual(restored.skipped_methods, ts.skipped_methods)
        self.assertEqual(restored.unsuccessful_methods, ['gcn'])

    def test_an_old_record_with_a_skip_in_unsuccessful_methods_loads_unchanged(self):
        """A record written before skipped_methods existed is not re-judged on restart."""
        species_dict = ARCSpecies(label='TS2', is_ts=True).as_dict()
        species_dict['unsuccessful_methods'] = ['autotst']
        restored = ARCSpecies(species_dict=species_dict)
        self.assertEqual(restored.unsuccessful_methods, ['autotst'])
        self.assertEqual(restored.skipped_methods, dict())

    def test_ts_report_lists_skipped_methods_apart(self):
        """The TS report names skipped adapters and their causes under their own heading."""
        ts = ARCSpecies(label='TS3', is_ts=True)
        ts.chosen_ts_method = 'linear'
        ts.successful_methods = ['linear']
        ts.skipped_methods = {'autotst': 'AUTOTST_PYTHON is not set'}
        ts.make_ts_report()
        self.assertIn('skipped because their engine is not available', ts.ts_report)
        self.assertIn('autotst (AUTOTST_PYTHON is not set)', ts.ts_report)
        self.assertNotIn('unsuccessfully', ts.ts_report)


class TestTsAdapterFailuresPersistence(unittest.TestCase):
    """The TS adapter failures a TS species records survive a restart."""

    def test_ts_adapter_failures_round_trip(self):
        """as_dict() writes the records only when there are any, and from_dict() restores them."""
        ts = ARCSpecies(label='TS0', is_ts=True)
        self.assertEqual(ts.ts_adapter_failures, list())
        self.assertNotIn('ts_adapter_failures', ts.as_dict())
        failure = {'adapter': 'heuristics', 'exception_type': 'KeyError', 'message': 'None'}
        ts.ts_adapter_failures.append(failure)
        restored = ARCSpecies(species_dict=ts.as_dict())
        self.assertEqual(restored.ts_adapter_failures, [failure])

    def test_ts_adapter_failures_default_for_an_old_restart_file(self):
        """A restart dictionary written before the field existed restores an empty list."""
        species_dict = ARCSpecies(label='TS0', is_ts=True).as_dict()
        species_dict.pop('ts_adapter_failures', None)
        self.assertEqual(ARCSpecies(species_dict=species_dict).ts_adapter_failures, list())


class TestIsHeldTogether(unittest.TestCase):
    """
    Contains unit tests for recognizing a transition state geometry that fell apart
    """

    TIGHT = {'symbols': ('C', 'H', 'H'), 'isotopes': (12, 1, 1),
             'coords': ((0.0, 0.0, 0.0), (0.0, 0.0, 1.1), (1.1, 0.0, 0.0))}

    def stretch(self, distance, symbol='H'):
        """Move the last atom of the tight geometry to a distance from the carbon, as an atom of an element."""
        return {'symbols': ('C', 'H', symbol), 'isotopes': self.TIGHT['isotopes'],
                'coords': self.TIGHT['coords'][:2] + ((distance, 0.0, 0.0),)}

    def test_the_widest_gap(self):
        """Test the ratio and the distance of the longest edge that connects the atoms"""
        ratio, distance = get_widest_gap(self.stretch(5.0))
        self.assertAlmostEqual(distance, 5.0)
        self.assertAlmostEqual(ratio, 5.0 / 1.07, places=5)
        self.assertEqual(get_widest_gap({'symbols': ('H',), 'isotopes': (1,), 'coords': ((0.0, 0.0, 0.0),)}),
                         (0.0, 0.0))
        self.assertIsNone(get_widest_gap(self.stretch(2.0, symbol='Fe')))

    def test_loose_transition_states(self):
        """Test that the loosest TSs of several families are in one piece relative to a tight guess"""
        cases = read_yaml_file(os.path.join(ARC_TESTING_PATH, 'yml_testing', 'ts_graph_bonds.yml'))
        geometries = {label: str_to_xyz(cases[label]['ts_xyz']) for label in ('TS4', 'TS5', 'TS6', 'TS7', 'TS8')}
        for path in (('freq', 'TS_C2H5O2_HO2_elimination_wrong_saddle.log'), ('composite', 'TS0_composite_2043.out'),
                     ('freq', 'TS_C2H5Cl_HCl_elimination_second_saddle.log'), ('freq', 'TS_CH3SH_OH.log')):
            geometries[path[-1]] = parse_geometry(os.path.join(ARC_TESTING_PATH, *path))
        for label, xyz in geometries.items():
            with self.subTest(label=label):
                self.assertTrue(is_held_together(xyz, reference_xyz=self.TIGHT))

    def test_geometries_that_fell_apart(self):
        """Test a hydrogen atom that left its radical, and two molecules 3.7 Angstroms from each other"""
        for path in (('composite', 'C3H7', 'TS4.log'), ('TS_confs', 'TS0_conf_1.out')):
            with self.subTest(path=path):
                xyz = parse_geometry(os.path.join(ARC_TESTING_PATH, *path))
                self.assertFalse(is_held_together(xyz, reference_xyz=self.TIGHT))

    def test_fragments_that_just_separated(self):
        """Test the CH3 and CHO of a drifted transition state search at a C-C distance of 3.1 Angstroms"""
        xyz = str_to_xyz("""C       0.65734720    1.76104310    1.10108172
                             C       0.20029502   -0.78572920   -0.66294797
                             O      -0.98342490   -0.49068475   -0.78408923
                             H      -0.39777736    1.58267534    1.53019855
                             H       0.90865206    0.51897140   -1.06640293
                             H       0.91494856   -1.80466667   -0.44671278
                             H       1.44473849    1.88495756    0.05655339""")
        ratio, distance = get_widest_gap(xyz)
        self.assertGreater(ratio, 2.0)
        self.assertLess(distance, 3.2)
        self.assertFalse(is_held_together(xyz, reference_xyz=self.TIGHT))

    def test_the_limits(self):
        """Test that a gap must exceed the ratio, the distance and the gap of the reference to be refused"""
        self.assertTrue(is_held_together(self.stretch(2.9), reference_xyz=self.TIGHT))
        self.assertFalse(is_held_together(self.stretch(3.1), reference_xyz=self.TIGHT))
        self.assertTrue(is_held_together(self.stretch(3.1, symbol='Cl'), reference_xyz=self.TIGHT))
        self.assertTrue(is_held_together(self.stretch(3.1), reference_xyz=self.stretch(3.2)))
        self.assertFalse(is_held_together(self.stretch(3.3), reference_xyz=self.stretch(3.2)))
        self.assertFalse(is_held_together(self.stretch(1.5, symbol='Fe'), reference_xyz=self.TIGHT))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
