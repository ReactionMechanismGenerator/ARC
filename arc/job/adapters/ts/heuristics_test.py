#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.adapters.ts.heuristics module
"""

import copy
import itertools
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from arc.common import almost_equal_coords, get_single_bond_length
from arc.family import get_reaction_family_products
from arc.job.adapters.ts.heuristics import (BREAKING_BOND_LENGTHS,
                                            DEFAULT_BOND_STRETCH,
                                            FORMING_BOND_LENGTHS,
                                            HeuristicsAdapter,
                                            are_h_abs_wells_reversed,
                                            combine_coordinates_with_redundant_atoms,
                                            determine_glue_params,
                                            find_distant_neighbor,
                                            generate_the_two_constrained_zmats,
                                            get_modified_params_from_zmat_2,
                                            get_new_map_based_on_zmat_1,
                                            get_new_zmat_2_map,
                                            set_zmat_bond,
                                            stretch_zmat_bond,
                                            get_main_reactant_and_water_from_hydrolysis_reaction,
                                            setup_zmat_indices,
                                            get_neighbors_by_electronegativity,
                                            get_matching_dihedrals,
                                            generate_dihedral_variants,
                                            check_dao_angle,
                                            check_ts_bonds,
                                            h_abstraction,
                                            hydrolysis,
                                            )
from arc.job.adapters.common import ts_adapters_by_rmg_family
from arc.job.adapters.ts.seed_hub import (H_ATOM_BOND_CUTOFF,
                                          _get_h_abs_atoms_from_xyz,
                                          _h_atom_bond_cutoff,
                                          _is_valid_h_abs_atom_assignment,
                                          get_h_abs_atoms,
                                          get_h_abs_atoms_from_reaction,
                                          get_ts_seeds,
                                          get_wrapper_constraints,
                                          )
from arc.molecule.molecule import Molecule
from arc.reaction import ARCReaction
from arc.species.converter import str_to_xyz, zmat_to_xyz, zmat_from_xyz
from arc.species.species import ARCSpecies, TSGuess, colliding_atoms
from arc.species.vectors import calculate_angle, calculate_dihedral_angle, calculate_distance
from arc.species.zmat import _compare_zmats, get_parameter_from_atom_indices

from arc.species.species import check_isomorphism
from arc.species.zmat import remove_zmat_atom_0
from arc.species.converter import relocate_zmat_dummy_atoms_to_the_end

EXPECTED_BREAKING_BOND_LENGTHS = {'C': 1.31, 'N': 1.23, 'O': 1.19}
EXPECTED_FORMING_BOND_LENGTHS = {'C': 1.37, 'N': 1.30, 'O': 1.26}
EXPECTED_DEFAULT_BOND_STRETCH = 1.2

H2S_XYZ = """S 0.0000000 0.0000000 0.1030000
H 0.0000000 0.9616000 -0.8240000
H 0.0000000 -0.9616000 -0.8240000"""
HS_XYZ = """S 0.0000000 0.0000000 0.0000000
H 0.0000000 0.0000000 1.3400000"""
HBR_XYZ = """H 0.0000000 0.0000000 0.0000000
Br 0.0000000 0.0000000 1.4100000"""
BR_XYZ = """Br 0.0000000 0.0000000 0.0000000"""


class TestHeuristicsAdapter(unittest.TestCase):
    """
    Contains unit tests for the HeuristicsAdapter class.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.scratch_dir = tempfile.mkdtemp(prefix='arc_test_heuristics_')
        cls.addClassCleanup(shutil.rmtree, cls.scratch_dir, ignore_errors=True)
        cls.oh_xyz = """O 0.0000000 0.0000000 0.1078170
                        H 0.0000000 0.0000000 -0.8625320"""
        cls.h2o_xyz = """O      -0.00032832    0.39781490    0.00000000
                         H      -0.76330345   -0.19953755    0.00000000
                         H       0.76363177   -0.19827735    0.00000000"""
        cls.h2_xyz = {'coords': ((0, 0, 0.3736550), (0, 0, -0.3736550)), 'isotopes': (1, 1), 'symbols': ('H', 'H')}
        cls.h2 = ARCSpecies(label='H2', smiles='[H][H]', xyz=cls.h2_xyz)
        cls.o = ARCSpecies(label='O', smiles='[O]')
        cls.h = ARCSpecies(label='H', smiles='[H]')
        cls.oh = ARCSpecies(label='OH', smiles='[OH]', xyz=cls.oh_xyz)
        cls.h2o = ARCSpecies(label='H2O', smiles='O', xyz=cls.h2o_xyz)
        cls.ccooh_xyz = {'symbols': ('C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H', 'H'),
                         'isotopes': (12, 12, 16, 16, 1, 1, 1, 1, 1, 1),
                         'coords': ((-1.34047, -0.03188, 0.16703), (0.07658, -0.19298, -0.34334),
                                    (0.27374, 0.70670, -1.43275), (1.64704, 0.49781, -1.86879),
                                    (-2.06314, -0.24194, -0.62839), (-1.53242, -0.70687, 1.00574),
                                    (-1.51781, 0.99794, 0.49424), (0.24018, -1.21958, -0.68782),
                                    (0.79344, 0.03863, 0.45152), (1.95991, 1.39912, -1.67215))}
        cls.ccooj_xyz = {'symbols': ('C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H'),
                         'isotopes': (12, 12, 16, 16, 1, 1, 1, 1, 1),
                         'coords': ((-1.10653, -0.06552, 0.042602), (0.385508, 0.205048, 0.049674),
                                    (0.759622, 1.114927, -1.032928), (0.675395, 0.525342, -2.208593),
                                    (-1.671503, 0.860958, 0.166273), (-1.396764, -0.534277, -0.898851),
                                    (-1.36544, -0.740942, 0.862152), (0.97386, -0.704577, -0.082293),
                                    (0.712813, 0.732272, 0.947293))}
        cls.c2h6_xyz = {'symbols': ('C', 'C', 'H', 'H', 'H', 'H', 'H', 'H'),
                        'isotopes': (12, 12, 1, 1, 1, 1, 1, 1),
                        'coords': ((0.75560, 0.02482, 0.00505), (-0.75560, -0.02482, -0.00505),
                                   (1.17380, -0.93109, -0.32410), (1.11891, 0.80903, -0.66579),
                                   (1.12656, 0.23440, 1.01276), (-1.17380, 0.93109, 0.32410),
                                   (-1.11891, -0.809039, 0.66579), (-1.12656, -0.23440, -1.01276))}
        cls.c2h5_xyz = """C      -0.62870399    0.02330636   -0.00849448
                          C       0.85160870   -0.05497517    0.04976674
                          H      -1.06100002   -0.98045393   -0.04651515
                          H      -0.94436731    0.57609393   -0.89725353
                          H      -1.01744999    0.53143528    0.87837737
                          H       1.37701694   -0.84406878   -0.47511337
                          H       1.42289567    0.74866241    0.49923247"""
        cls.h2_mol = ARCSpecies(label='H2', smiles='[H][H]', xyz=cls.h2_xyz).mol
        cls.ch3_xyz = """C       0.00000000    0.00000001   -0.00000000
                         H       1.06690511   -0.17519582    0.05416493
                         H      -0.68531716   -0.83753536   -0.02808565
                         H      -0.38158795    1.01273118   -0.02607927"""
        cls.ch4_xyz = {'symbols': ('C', 'H', 'H', 'H', 'H'), 'isotopes': (12, 1, 1, 1, 1),
                       'coords': ((-5.45906343962835e-10, 4.233517924761169e-10, 2.9505240956083194e-10),
                                  (-0.6505520089868748, -0.7742801979689132, -0.4125187934483119),
                                  (-0.34927557824779626, 0.9815958255612931, -0.3276823191685369),
                                  (-0.022337921721882443, -0.04887374527620588, 1.0908766524267022),
                                  (1.0221655095024578, -0.15844188273952128, -0.350675540104908))}
        cls.ch4_mol = ARCSpecies(label='CH4', smiles='C', xyz=cls.ch4_xyz).mol
        cls.n2h4_xyz = str_to_xyz("""N      -0.67026921   -0.02117571   -0.25636419
                          N       0.64966276    0.05515705    0.30069593
                          H      -1.27787600    0.74907557    0.03694453
                          H      -1.14684483   -0.88535632    0.02014513
                          H       0.65472168    0.28979031    1.29740292
                          H       1.21533718    0.77074524   -0.16656810""")
        cls.n2h4_mol = ARCSpecies(label='N2H4', smiles='NN', xyz=cls.n2h4_xyz).mol
        cls.nh3_xyz = str_to_xyz("""N       0.00064924   -0.00099698    0.29559292
                         H      -0.41786606    0.84210396   -0.09477452
                         H      -0.52039228   -0.78225292   -0.10002797
                         H       0.93760911   -0.05885406   -0.10079043""")
        cls.nh3_mol = ARCSpecies(label='NH3', smiles='N', xyz=cls.nh3_xyz).mol
        cls.nh2_xyz = str_to_xyz("""N       0.00022972    0.40059496    0.00000000
                                    H      -0.83174214   -0.19982058    0.00000000
                                    H       0.83151242   -0.20077438    0.00000000""")
        cls.h2o_xyz = str_to_xyz("""O      -0.00032832    0.39781490    0.00000000
                                    H      -0.76330345   -0.19953755    0.00000000
                                    H       0.76363177   -0.19827735    0.00000000""")
        cls.ch3ch2oh = ARCSpecies(label='CH3CH2OH', smiles='CCO', xyz="""C      -0.97459464    0.29181710    0.10303882
                                                                         C       0.39565894   -0.35143697    0.10221676
                                                                         O       0.30253309   -1.63748710   -0.49196889
                                                                         H      -1.68942501   -0.32359616    0.65926091
                                                                         H      -0.93861751    1.28685508    0.55523033
                                                                         H      -1.35943743    0.38135479   -0.91822428
                                                                         H       0.76858330   -0.46187184    1.12485643
                                                                         H       1.10301149    0.25256708   -0.47388355
                                                                         H       1.19485981   -2.02360458   -0.47786539""")
        cls.ch3ooh = ARCSpecies(label='CH3OOH', smiles='COO', xyz="""C      -0.76039072    0.01483858   -0.00903344
                                                                     O       0.44475333    0.76952102    0.02291303
                                                                     O       0.16024511    1.92327904    0.86381800
                                                                     H      -1.56632337    0.61401630   -0.44251282
                                                                     H      -1.02943316   -0.30449156    1.00193709
                                                                     H      -0.60052507   -0.86954495   -0.63086438
                                                                     H       0.30391344    2.59629139    0.17435159""")

        cls.water = ARCSpecies(label='H2O', smiles='O', xyz="""O      -0.00032700    0.39565700    0.00000000
        H      -0.75690800   -0.19845300    0.00000000
        H       0.75723500   -0.19720400    0.00000000""")
        cls.methylformate = ARCSpecies(label='ester', smiles='COC=O', xyz="""C      -1.01765390   -0.08355112    0.05206009
        O       0.22303684   -0.79051481    0.05294172
        C       0.35773087   -1.66017412   -0.97863090
        O      -0.45608483   -1.87500387   -1.86208833
        H      -1.82486467   -0.81522856    0.14629516 
        H      -1.06962462    0.60119223    0.90442455
        H      -1.14968688    0.45844916   -0.88969505
        H       1.33643417   -2.15859899   -0.90083808""")
        cls.acetic_acid = ARCSpecies(label='acid', smiles='CC(=O)O', xyz="""C      -0.92388497    0.26665029   -0.14915313
        C       0.41299734   -0.37841629    0.00959894
        O       0.62774816   -1.53407965    0.33161574
        O       1.42589890    0.46969647   -0.24689306
        H      -1.01860792    1.10010001    0.55120865
        H      -1.04837584    0.61282781   -1.17812429
        H      -1.70667782   -0.46488649    0.07043813
        H       2.23089150   -0.07206674   -0.10807745""")
        cls.ethanol = ARCSpecies(label='alcohol', smiles='OCC', xyz="""O       1.19051468    0.74721872    0.55745278
        C       0.42396685   -0.33421819    0.04897215
        C      -0.98542075    0.14578863   -0.22414249
        H       2.08706846    0.40878057    0.72232827
        H       0.41841326   -1.14061638    0.78839856
        H       0.89171403   -0.69551584   -0.87175392
        H      -0.97955985    0.96896352   -0.94625607
        H      -1.44657152    0.52976777    0.69182626
        H      -1.60463449   -0.66494303   -0.61804700""")
        cls.formicacid = ARCSpecies(label='formicacid', smiles='C(=O)O', xyz="""C      -0.39120646    0.07781977    0.13864035
        O      -0.92483455   -0.71970938   -0.60912134
        O       0.93691157    0.26838190    0.13942568
        H      -0.89084150    0.72004713    0.87848577
        H       1.26997096   -0.34653955   -0.54743033""")
        cls.methanol = ARCSpecies(label='methanol', smiles='CO', xyz="""C      -0.36862686   -0.00871354    0.04292587
        O       0.98182901   -0.04902010    0.46594709
        H      -0.57257378    0.95163086   -0.43693396
        H      -0.55632373   -0.82564527   -0.65815446
        H      -1.01755588   -0.12311763    0.91437513
        H       1.10435907    0.67758465    1.10037299""")
        cls.acetonitrile = ARCSpecies(label='nitrile', smiles='CC#N', xyz="""C      -0.48629842    0.00448354    0.00136213
        C       0.97554967   -0.00899430   -0.00273253
        N       2.13574353   -0.01969098   -0.00598223
        H      -0.88318669   -0.63966273   -0.78887729
        H      -0.87565097   -0.35336611    0.95910491
        H      -0.86615712    1.01723058   -0.16287498""")
        cls.imidic_acid = ARCSpecies(label='acid', smiles='CC(O)=N', xyz="""C      -0.95184918   -0.34383640    0.27749809
        C       0.40787045    0.04165652   -0.17951964
        O       0.49758652    1.21928238   -0.79192045
        N       1.48315686   -0.64715910   -0.06425624
        H      -1.56199325   -0.61442732   -0.58808675
        H      -0.89746501   -1.19773120    0.95792817
        H      -1.41661007    0.49427007    0.80380287
        H       1.43056708    1.33384843   -1.04192555
        H       1.28070929   -1.53312020    0.41216154""")
        cls.ethyleneoxide = ARCSpecies(label='ether', smiles='C1CO1', xyz="""C      -0.73103000   -0.04646300    0.06435400
C       0.72760500    0.10564700    0.01160200
O       0.04187500   -0.72362100   -0.92868600
H      -1.36764100    0.75367000   -0.30587200
H      -1.17678900   -0.68478600    0.82356100
H       1.15756500    1.01700400   -0.39719600
H       1.34841600   -0.42145200    0.73223700""")
        cls.ethyleneglycol = ARCSpecies(label='alcohol', smiles='C(CO)O', xyz="""O      -1.53938900    0.86956400    0.16926200
C      -0.90062800   -0.37363000   -0.14226000
C      -1.78595900   -1.46045700    0.43864000
O      -1.91351700   -1.32061800    1.84404200
H      -0.90863900    1.58212100    0.03809800
H       0.09166600   -0.42853000    0.32293400
H      -0.79439500   -0.50559300   -1.22812100
H      -1.34671000   -2.44297700    0.24952500
H      -2.76759800   -1.42346700   -0.05607100
H      -2.15881000   -0.39901700    1.98917200""")
        cls.allylmethylether = ARCSpecies(label='ether', smiles='C=CCOC', xyz="""C       2.24051202    1.04153068    0.19486347
        C       1.10659712    0.58234118    0.74083019
        C       0.16338489   -0.36827342    0.07674238
        O      -0.00738172   -1.48018240    0.95029996
        C      -0.89152333   -2.44569234    0.39890889
        H       2.55998781    0.74063014   -0.79771591
        H       2.88053617    1.72597545    0.74310056
        H       0.83267744    0.90476855    1.74255103
        H       0.55255009   -0.71024239   -0.88913402
        H      -0.80072247    0.12806836   -0.08052245
        H      -0.49138857   -2.84032162   -0.54006077
        H      -0.98849098   -3.27013487    1.11037749
        H      -1.88123946   -2.00923795    0.23313156""")
        cls.allylalcohol = ARCSpecies(label='alcohol', smiles='C=CCO', xyz="""C      -1.52682541   -0.19194750   -0.17281541
        C      -0.40630181    0.18362433    0.45744638
        C       0.89960438    0.44544042   -0.21619860
        O       1.26209057    1.79490593    0.02459363
        H      -2.44231366   -0.36966852    0.38380790
        H      -1.55956509   -0.33307605   -1.24882770
        H      -0.42113902    0.30719547    1.53825844
        H       1.67685800   -0.20286001    0.19855306
        H       0.85438611    0.28223717   -1.29754528
        H       0.50870998    2.34042848   -0.25927076""")
        cls.acetamide = ARCSpecies(label='amide', smiles='CC(=O)N', xyz="""C       1.10760981   -0.06195096   -0.07465698
C      -0.28279459   -0.19244661    0.47836893
O      -0.76333777   -1.25950344    0.84075145
N      -0.99437508    0.96533352    0.55638164
H       1.19468276   -0.68174655   -0.97108544
H       1.34171196    0.97277779   -0.33936488
H       1.82419932   -0.40246705    0.67757751
H      -1.93524371    0.91299784    0.92464616
H      -0.63325570    1.86305111    0.26809395""")
        cls.ammonia = ARCSpecies(label='amine', smiles='N', xyz="""N       0.00064924   -0.00099698    0.29559292
H      -0.41786606    0.84210396   -0.09477452
H      -0.52039228   -0.78225292   -0.10002797
H       0.93760911   -0.05885406   -0.10079043""")
        cls.benzamide = ARCSpecies(label='amide', smiles='C1=CC=CC=C1C(=O)N', xyz="""C       0.02406042    1.07877013    0.26424337
C       1.38891822    1.37139283    0.28510228
C       2.32165679    0.35574124    0.08135062
C       1.89229414   -0.95101202   -0.14974810
C       0.52668674   -1.24826306   -0.17038981
C      -0.41489992   -0.23412560    0.04744473
C      -1.88074492   -0.48932167    0.03531130
O      -2.68819802    0.41054791   -0.16101181
N      -2.30823742   -1.76367784    0.28239630
H      -0.69919556    1.87725702    0.41979936
H       1.72181259    2.39197169    0.45694294
H       3.38453807    0.58491031    0.09426306
H       2.62280279   -1.73763731   -0.32294062
H       0.22046525   -2.26713606   -0.38344205
H      -1.70408144   -2.52799066    0.54098462
H      -3.30777598   -1.92019120    0.27981193""")
        cls.benzoyl = ARCSpecies(label='benzoyl', smiles='C1=CC=CC=C1C(=O)O', xyz="""C      -0.18985385    1.27034645   -0.23363322
C      -1.57890492    1.17186499   -0.13319938
C      -2.18068609   -0.07844120    0.00742639
C      -1.39707546   -1.23185055    0.04799168
C      -0.00710015   -1.13763032   -0.05216040
C       0.60204045    0.11559795   -0.19351299
C       2.07279801    0.26826941   -0.30374600
O       2.67411260    1.31925133   -0.42831386
O       2.72649982   -0.90613791   -0.25283572
H       0.27276852    2.24928995   -0.34316862
H      -2.19058154    2.07017174   -0.16469933
H      -3.26265825   -0.15423252    0.08558343
H      -1.86840430   -2.20550765    0.15768451
H       0.59058844   -2.04515889   -0.01898448
H       3.66918927   -0.65134306   -0.33610950""")
        cls.malononitrile = ARCSpecies(label='nitrile', smiles='N#CC(C#N)', xyz="""N      -2.18112669    1.02419451    0.00876053
C      -1.21207265    0.38522802    0.00538987
C      -0.01011698   -0.45119476    0.00133359
C       1.22812060    0.33047430   -0.00750528
N       2.22484025    0.92533224   -0.01452270
H      -0.02012675   -1.10452741    0.88124864
H      -0.02951777   -1.10950691   -0.87470464""")
        cls.iminopropanoic_acid = ARCSpecies(label='imine', smiles='N=C(O)C(C#N)', xyz="""N       1.08761470    1.20942794    0.02869931
C       0.72094617   -0.02042197   -0.00900129
O       1.69914939   -0.91426006   -0.18471210
C      -0.63647764   -0.61808894    0.18150798
C      -1.70229213    0.30165773   -0.20783131
N      -2.54435820    1.04519579   -0.49922098
H       0.29194728    1.84186248    0.18467011
H       2.52767273   -0.40935065   -0.27491806
H      -0.70494480   -1.53618745   -0.41219569
H      -0.73664727   -0.89373946    1.23654320""")
        cls.phenylethanimine = ARCSpecies(label='imine', smiles='c1ccccc1C(=N)C', xyz="""C       0.45780349    1.06857125   -0.19224526
        C       1.81425409    1.33449779    0.01894805
C       2.66519037    0.32552995    0.46751606
C       2.16360565   -0.95203351    0.70642685
C       0.80932992   -1.22043991    0.49635350
C      -0.05427922   -0.21287994    0.04552340
C      -1.49752902   -0.53941187   -0.16746471
N      -1.94201576   -1.73606811    0.06159544
C      -2.43653310    0.54060141   -0.65348173
H      -0.17512162    1.87800283   -0.54174004
H       2.20753530    2.33099177   -0.16697472
H       3.71944447    0.53443580    0.63106141
H       2.82337950   -1.74186579    1.05624804
H       0.42917332   -2.22229939    0.68645387
H      -2.94698099   -1.80207650   -0.13009056
H      -2.10721900    0.90816936   -1.62946617
H      -2.46053024    1.36395217    0.06597366
H      -3.45360689    0.15275707   -0.76116277""")
        cls.ethylamine = ARCSpecies(label='amine', smiles='CCN', xyz="""C      -1.14264899   -0.06058026   -0.03332469
        C       0.26912880    0.49496284    0.03304382
        N       1.21966642   -0.56664747    0.33628965
        H      -1.43371056   -0.51780317    0.91844437
        H      -1.23525080   -0.81736666   -0.81966584
        H      -1.85393441    0.74205986   -0.25306388
        H       0.32681273    1.26512119    0.80885729
        H       0.53039286    0.96148310   -0.92252276
        H       2.16545120   -0.18719811    0.32509986
        H       1.18773917   -1.27609387   -0.39480684""")
        cls.zmat_1 = {'symbols': ('C', 'C', 'H', 'H', 'H', 'H', 'H', 'O', 'O', 'H'),
                      'coords': ((None, None, None), ('R_1_0', None, None),
                                 ('R_2_0', 'A_2_0_1', None),
                                 ('R_3_0', 'A_3_0_1', 'D_3_0_1_2'),
                                 ('R_4_0', 'A_4_0_1', 'D_4_0_1_3'),
                                 ('R_5_1', 'A_5_1_0', 'D_5_1_0_4'),
                                 ('R_6_1', 'A_6_1_0', 'D_6_1_0_5'),
                                 ('R_7_1', 'A_7_1_0', 'D_7_1_0_6'),
                                 ('R_8_7', 'A_8_7_1', 'D_8_7_1_0'),
                                 ('R_9_8', 'A_9_8_7', 'D_9_8_7_1')),
                      'vars': {'R_1_0': 1.514747977256775, 'R_2_0': 1.0950205326080322, 'A_2_0_1': 110.62464141845703,
                               'R_3_0': 1.093567967414856, 'A_3_0_1': 110.91426086425781,
                               'D_3_0_1_2': 120.87266977773987,
                               'R_4_0': 1.0950090885162354, 'A_4_0_1': 110.62271118164062,
                               'D_4_0_1_3': 120.87301274044218,
                               'R_5_1': 1.0951433181762695, 'A_5_1_0': 110.20822143554688,
                               'D_5_1_0_4': 181.16392677464202,
                               'R_6_1': 1.095141053199768, 'A_6_1_0': 110.2014389038086, 'D_6_1_0_5': 239.4199964284852,
                               'R_7_1': 1.4265729188919067, 'A_7_1_0': 108.63387298583984,
                               'D_7_1_0_6': 240.2886512602055,
                               'R_8_7': 1.455925464630127, 'A_8_7_1': 105.58023071289062,
                               'D_8_7_1_0': 179.9922243050821,
                               'R_9_8': 0.9741224646568298, 'A_9_8_7': 96.3006591796875,
                               'D_9_8_7_1': 242.3527063196313},
                      'map': {0: 0, 1: 1, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8, 7: 2, 8: 3, 9: 9}}
        cls.zmat_2 = {'symbols': ('H', 'C', 'C', 'H', 'H', 'H', 'H', 'H'),
                      'coords': ((None, None, None), ('R_1_0', None, None),
                                 ('R_2_1', 'A_2_1_0', None),
                                 ('R_3_1', 'A_3_1_2', 'D_3_1_2_0'),
                                 ('R_4_1', 'A_4_1_2', 'D_4_1_2_3'),
                                 ('R_5_2', 'A_5_2_1', 'D_5_2_1_4'),
                                 ('R_6_2', 'A_6_2_1', 'D_6_2_1_5'),
                                 ('R_7_2', 'A_7_2_1', 'D_7_2_1_6')),
                      'vars': {'R_1_0': 1.0940775871276855, 'R_2_1': 1.5120487213134766, 'A_2_1_0': 110.5680160522461,
                               'R_3_1': 1.0940725803375244, 'A_3_1_2': 110.56890869140625,
                               'D_3_1_2_0': 239.99938309284218,
                               'R_4_1': 1.0940817594528198, 'A_4_1_2': 110.56755065917969,
                               'D_4_1_2_3': 239.9997190582892,
                               'R_5_2': 1.0940725803375244, 'A_5_2_1': 110.56890869140625,
                               'D_5_2_1_4': 59.99971758419434,
                               'R_6_2': 1.0940840244293213, 'A_6_2_1': 110.56790924072266,
                               'D_6_2_1_5': 239.99905123159166,
                               'R_7_2': 1.0940817594528198, 'A_7_2_1': 110.56755065917969,
                               'D_7_2_1_6': 240.00122783407815},
                      'map': {0: 3, 1: 0, 2: 1, 3: 2, 4: 4, 5: 5, 6: 6, 7: 7}}
        cls.zmat_3 = {'symbols': ('C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H', 'H', 'X'),
                      'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),
                                 ('R_3_2', 'A_3_2_1', 'D_3_2_1_0'), ('R_4_0', 'A_4_0_1', 'D_4_0_1_3'),
                                 ('R_5_0', 'A_5_0_1', 'D_5_0_1_4'), ('R_6_0', 'A_6_0_1', 'D_6_0_1_5'),
                                 ('R_7_1', 'A_7_1_0', 'D_7_1_0_6'), ('R_8_1', 'A_8_1_0', 'D_8_1_0_7'),
                                 ('R_9_3', 'A_9_3_2', 'D_9_3_2_1'), ('RX_10_9', 'AX_10_9_3', 'DX_10_9_3_2')),
                      'vars': {'R_1_0': 1.5147479951212197, 'R_2_1': 1.4265728986680748, 'A_2_1_0': 108.63387152978416,
                               'R_3_2': 1.4559254886404387, 'A_3_2_1': 105.58023544826183,
                               'D_3_2_1_0': 179.9922243050821,
                               'R_4_0': 1.0950205915944824, 'A_4_0_1': 110.62463321031589,
                               'D_4_0_1_3': 59.13545080998071,
                               'R_5_0': 1.093567969297245, 'A_5_0_1': 110.91425998596507,
                               'D_5_0_1_4': 120.87266977773987,
                               'R_6_0': 1.0950091062890002, 'A_6_0_1': 110.62270362433773,
                               'D_6_0_1_5': 120.87301274044218,
                               'R_7_1': 1.0951433842986755, 'A_7_1_0': 110.20822115119915,
                               'D_7_1_0_6': 181.16392677464265,
                               'R_8_1': 1.0951410439636102, 'A_8_1_0': 110.20143800025897,
                               'D_8_1_0_7': 239.4199964284852,
                               'R_9_3': 1.1689469645782498, 'A_9_3_2': 96.30065819269021,
                               'D_9_3_2_1': 242.3527063196313,
                               'RX_10_9': 1.0, 'AX_10_9_3': 90.0, 'DX_10_9_3_2': 0},
                      'map': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 'X10'}}
        cls.zmat_4 = {'symbols': ('H', 'C', 'C', 'H', 'H', 'H', 'H', 'H'),
                      'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),
                                 ('R_3_1', 'A_3_1_2', 'D_3_1_2_0'), ('R_4_1', 'A_4_1_2', 'D_4_1_2_3'),
                                 ('R_5_2', 'A_5_2_1', 'D_5_2_1_4'), ('R_6_2', 'A_6_2_1', 'D_6_2_1_5'),
                                 ('R_7_2', 'A_7_2_1', 'D_7_2_1_6')),
                      'vars': {'R_1_0': 1.3128870801982788, 'R_2_1': 1.5120487296562577, 'A_2_1_0': 110.56890700195424,
                               'R_3_1': 1.0940775789443724, 'A_3_1_2': 110.56801921096591,
                               'D_3_1_2_0': 120.00061587714492,
                               'R_4_1': 1.0940817193677925, 'A_4_1_2': 110.56754686774481,
                               'D_4_1_2_3': 119.99910067703652,
                               'R_5_2': 1.0940725668318991, 'A_5_2_1': 110.56890700195424,
                               'D_5_2_1_4': 59.99971758419434,
                               'R_6_2': 1.0940840619688397, 'A_6_2_1': 110.56790845138725,
                               'D_6_2_1_5': 239.99905123159166,
                               'R_7_2': 1.0940817193677925, 'A_7_2_1': 110.56754686774481,
                               'D_7_2_1_6': 240.00122783407815},
                      'map': {0: 2, 1: 0, 2: 1, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7}}
        cls.zmat_5 = {'symbols': ('C', 'C', 'X', 'C', 'C', 'C', 'X', 'C', 'X', 'H', 'H', 'H', 'H', 'H', 'X', 'H', 'X'),
                      'coords': ((None, None, None), ('R_1_0', None, None), ('RX_2_1', 'AX_2_1_0', None),
                                 ('R_3_1', 'AX_3_1_2', 'DX_3_1_2_0'), ('R_4_3', 'A_4_3_1', 'DX_4_3_1_2'),
                                 ('R_5_3', 'A_5_3_1', 'D_5_3_1_4'), ('RX_6_5', 'AX_6_5_3', 'DX_6_5_3_1'),
                                 ('R_7_5', 'AX_7_5_6', 'DX_7_5_6_3'), ('RX_8_0', 'AX_8_0_1', 'DX_8_0_1_7'),
                                 ('R_9_0', 'AX_9_0_8', 'DX_9_0_8_1'), ('R_10_3', 'A_10_3_1', 'D_10_3_1_7'),
                                 ('R_11_4', 'A_11_4_3', 'D_11_4_3_1'), ('R_12_4', 'A_12_4_3', 'D_12_4_3_1'),
                                 ('R_13_4', 'A_13_4_3', 'D_13_4_3_1'), ('RX_14_7', 'AX_14_7_5', 'DX_14_7_5_1'),
                                 ('R_15_7', 'AX_15_7_14', 'DX_15_7_14_5'), ('RX_16_10', 'AX_16_10_3', 'DX_16_10_3_1')),
                      'vars': {'R_1_0': 1.2014696201892123, 'RX_2_1': 1.0, 'AX_2_1_0': 90.0,
                               'R_3_1': 1.4764335616394748,
                               'AX_3_1_2': 90.0, 'DX_3_1_2_0': 180.0, 'R_4_3': 1.528403848430877,
                               'A_4_3_1': 110.10474745663315, 'DX_4_3_1_2': 250.79698398730164,
                               'R_5_3': 1.4764334808980883,
                               'A_5_3_1': 112.26383853893992, 'D_5_3_1_4': 123.05092674196338, 'RX_6_5': 1.0,
                               'AX_6_5_3': 90.0, 'DX_6_5_3_1': 180, 'R_7_5': 1.201469520969646, 'AX_7_5_6': 90.0,
                               'DX_7_5_6_3': 180.0, 'RX_8_0': 1.0, 'AX_8_0_1': 90.0, 'DX_8_0_1_7': 180,
                               'R_9_0': 1.065642981503376, 'AX_9_0_8': 90.0, 'DX_9_0_8_1': 180.0,
                               'R_10_3': 1.3169771399805865, 'A_10_3_1': 108.17388195099538,
                               'D_10_3_1_7': 119.20794850242746, 'R_11_4': 1.0969184758191393,
                               'A_11_4_3': 111.59730790975621, 'D_11_4_3_1': 62.15337627950438,
                               'R_12_4': 1.096052090430251,
                               'A_12_4_3': 111.0304823817703, 'D_12_4_3_1': 302.14665453695886,
                               'R_13_4': 1.0960521991926764, 'A_13_4_3': 111.03046862714851,
                               'D_13_4_3_1': 182.16006499876246, 'RX_14_7': 1.0, 'AX_14_7_5': 90.0, 'DX_14_7_5_1': 180,
                               'R_15_7': 1.0656433171015254, 'AX_15_7_14': 90.0, 'DX_15_7_14_5': 180.0, 'RX_16_10': 1.0,
                               'AX_16_10_3': 90.0, 'DX_16_10_3_1': 0},
                      'map': {0: 0, 1: 1, 2: 'X12', 3: 2, 4: 3, 5: 4, 6: 'X13', 7: 5, 8: 'X14', 9: 6, 10: 7, 11: 8,
                              12: 9,
                              13: 10, 14: 'X15', 15: 11, 16: 'X16'}}
        cls.zmat_6 = {'symbols': ('H', 'C', 'C', 'C', 'X', 'C', 'X', 'C', 'X', 'H', 'H', 'X', 'H'),
                      'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),
                                 ('R_3_1', 'A_3_1_2', 'D_3_1_2_0'), ('RX_4_2', 'AX_4_2_1', 'DX_4_2_1_3'),
                                 ('R_5_2', 'AX_5_2_4', 'DX_5_2_4_1'), ('RX_6_3', 'AX_6_3_1', 'DX_6_3_1_2'),
                                 ('R_7_3', 'AX_7_3_6', 'DX_7_3_6_1'), ('RX_8_5', 'AX_8_5_2', 'DX_8_5_2_7'),
                                 ('R_9_5', 'AX_9_5_8', 'DX_9_5_8_2'), ('R_10_1', 'A_10_1_2', 'D_10_1_2_7'),
                                 ('RX_11_7', 'AX_11_7_3', 'DX_11_7_3_2'), ('R_12_7', 'AX_12_7_11', 'DX_12_7_11_3')),
                      'vars': {'R_1_0': 1.3155122903491134, 'R_2_1': 1.4707410587114869, 'A_2_1_0': 109.22799244788278,
                               'R_3_1': 1.4707410587114869, 'A_3_1_2': 113.21235050581743,
                               'D_3_1_2_0': 121.94357782706227,
                               'RX_4_2': 1.0, 'AX_4_2_1': 90.0, 'DX_4_2_1_3': 180, 'R_5_2': 1.2013089233618282,
                               'AX_5_2_4': 90.0, 'DX_5_2_4_1': 180.0, 'RX_6_3': 1.0, 'AX_6_3_1': 90.0,
                               'DX_6_3_1_2': 180,
                               'R_7_3': 1.2013088241289895, 'AX_7_3_6': 90.0, 'DX_7_3_6_1': 180.0, 'RX_8_5': 1.0,
                               'AX_8_5_2': 90.0, 'DX_8_5_2_7': 180, 'R_9_5': 1.06567033240585, 'AX_9_5_8': 90.0,
                               'DX_9_5_8_2': 180.0, 'R_10_1': 1.0962601875867035, 'A_10_1_2': 109.22799322222649,
                               'D_10_1_2_7': 121.94358050468233, 'RX_11_7': 1.0, 'AX_11_7_3': 90.0, 'DX_11_7_3_2': 180,
                               'R_12_7': 1.0656705002006313, 'AX_12_7_11': 90.0, 'DX_12_7_11_3': 180.0},
                      'map': {0: 7, 1: 2, 2: 1, 3: 3, 4: 'X9', 5: 0, 6: 'X10', 7: 4, 8: 'X11', 9: 5, 10: 6, 11: 'X12',
                              12: 8}}

    def assert_h_abs_reactive_core(self, xyz, a, h, b, a2=180.0, msg='', breaking=None, forming=None):
        """
        Assert that an H abstraction TS guess has the expected reactive core A-H...B.

        Args:
            xyz (dict): The Cartesian coordinates of the TS guess.
            a (int): The 0-index of the donor atom A.
            h (int): The 0-index of the migrating hydrogen atom H.
            b (int): The 0-index of the acceptor atom B.
            a2 (float, optional): The expected A-H-B angle in degrees.
            msg (str, optional): An identifying message reported on an assertion failure.
            breaking (float, optional): The expected A-H distance in Angstrom, by default the expected breaking
                                        bond length of atom A's element.
            forming (float, optional): The expected H-B distance in Angstrom, by default the expected forming
                                       bond length of atom B's element.
        """
        breaking = breaking if breaking is not None else EXPECTED_BREAKING_BOND_LENGTHS[xyz['symbols'][a]]
        forming = forming if forming is not None else EXPECTED_FORMING_BOND_LENGTHS[xyz['symbols'][b]]
        self.assertEqual(xyz['symbols'][h], 'H', msg=msg)
        self.assertAlmostEqual(calculate_distance(coords=xyz, atoms=[a, h]),
                               breaking, places=3, msg=f'{msg} (breaking A-H bond)')
        self.assertAlmostEqual(calculate_distance(coords=xyz, atoms=[h, b]),
                               forming, places=3, msg=f'{msg} (forming H-B bond)')
        self.assertAlmostEqual(calculate_angle(coords=xyz, atoms=[a, h, b]), a2, places=2, msg=f'{msg} (A-H-B angle)')

    def expected_stretched_bond(self, xyz, atoms):
        """
        Return the length a well bond takes under the default multiplicative stretch.

        Args:
            xyz (dict): The Cartesian coordinates of the well.
            atoms (list): The 0-indices of the two bonded atoms.

        Returns:
            float: The stretched bond length in Angstrom.
        """
        return EXPECTED_DEFAULT_BOND_STRETCH * calculate_distance(coords=xyz, atoms=atoms)

    def test_bond_length_constants(self):
        """Test the H abstraction reactive-core bond length constants and the element rule that applies them."""
        self.assertEqual(set(BREAKING_BOND_LENGTHS), {'C', 'N', 'O'})
        self.assertEqual(set(FORMING_BOND_LENGTHS), {'C', 'N', 'O'})
        for symbol in ('C', 'N', 'O'):
            self.assertAlmostEqual(BREAKING_BOND_LENGTHS[symbol], EXPECTED_BREAKING_BOND_LENGTHS[symbol], places=6)
            self.assertAlmostEqual(FORMING_BOND_LENGTHS[symbol], EXPECTED_FORMING_BOND_LENGTHS[symbol], places=6)
            self.assertGreater(BREAKING_BOND_LENGTHS[symbol], get_single_bond_length(symbol, 'H'))
            self.assertGreater(FORMING_BOND_LENGTHS[symbol], get_single_bond_length(symbol, 'H'))
        self.assertAlmostEqual(DEFAULT_BOND_STRETCH, EXPECTED_DEFAULT_BOND_STRETCH, places=6)
        for symbol in ('H', 'S', 'Si', 'P', 'Br', 'I'):
            self.assertNotIn(symbol, BREAKING_BOND_LENGTHS)
            self.assertNotIn(symbol, FORMING_BOND_LENGTHS)

    def test_set_zmat_bond(self):
        """Test the set_zmat_bond() function."""
        zmat2_copy = copy.deepcopy(self.zmat_2)
        self.assertNotAlmostEqual(self.zmat_2['vars']['R_2_1'], 1.29, places=3)
        set_zmat_bond(zmat=zmat2_copy, indices=(1, 0), length=1.29)
        self.assertAlmostEqual(zmat2_copy['vars']['R_2_1'], 1.29, places=10)
        set_zmat_bond(zmat=zmat2_copy, indices=(1, 0), length=1.36)
        self.assertAlmostEqual(zmat2_copy['vars']['R_2_1'], 1.36, places=10)

    def test_h_abstraction_reactive_core_distances(self):
        """Test that h_abstraction() places the reactive core at the empirical absolute distances."""
        ch4 = ARCSpecies(label='CH4', smiles='C', xyz=self.ch4_xyz)
        ch3 = ARCSpecies(label='CH3', smiles='[CH3]', xyz=self.ch3_xyz)
        oh = ARCSpecies(label='OH', smiles='[OH]', xyz=self.oh_xyz)
        h2o = ARCSpecies(label='H2O', smiles='O', xyz=self.h2o_xyz)
        c2h6 = ARCSpecies(label='C2H6', smiles='CC', xyz=self.c2h6_xyz)
        c2h5 = ARCSpecies(label='C2H5', smiles='C[CH2]', xyz=self.c2h5_xyz)
        for label, rxn in [('CH4 + OH', ARCReaction(r_species=[ch4, oh], p_species=[ch3, h2o])),
                           ('C2H6 + OH', ARCReaction(r_species=[c2h6, oh], p_species=[c2h5, h2o]))]:
            seeds = h_abstraction(reaction=rxn, dihedral_increment=120)
            self.assertGreater(len(seeds), 0)
            for i, seed in enumerate(seeds):
                reactive_atoms = seed['metadata']['reactive_atoms']
                self.assert_h_abs_reactive_core(xyz=seed['xyz'],
                                                a=reactive_atoms['A'],
                                                h=reactive_atoms['H'],
                                                b=reactive_atoms['B'],
                                                msg=f'{label} seed {i}',
                                                )

    def test_h_abstraction_bond_lengths_are_element_aware(self):
        """
        Test that a C/N/O partner takes the absolute reactive-core distance while any other partner
        takes the multiplicative stretch of its well bond.

        An H-atom acceptor gets a forming H...H bond of about 0.90 A (1.2 times the H2 bond) rather than an
        absolute prior. An S-H or H-Br bond, whose equilibrium length exceeds the absolute priors, ends up
        longer than the equilibrium bond, not shorter. The two bonds of a seed are treated independently.
        """
        ch4 = ARCSpecies(label='CH4', smiles='C', xyz=self.ch4_xyz)
        ch3 = ARCSpecies(label='CH3', smiles='[CH3]', xyz=self.ch3_xyz)
        oh = ARCSpecies(label='OH', smiles='[OH]', xyz=self.oh_xyz)
        h2o = ARCSpecies(label='H2O', smiles='O', xyz=self.h2o_xyz)
        h2s = ARCSpecies(label='H2S', smiles='S', xyz=H2S_XYZ)
        hs = ARCSpecies(label='HS', smiles='[SH]', xyz=HS_XYZ)
        hbr = ARCSpecies(label='HBr', smiles='Br', xyz=HBR_XYZ)
        br = ARCSpecies(label='Br', smiles='[Br]', xyz=BR_XYZ)
        h2_bond = self.expected_stretched_bond(xyz=self.h2_xyz, atoms=[0, 1])
        sh_bond = self.expected_stretched_bond(xyz=h2s.get_xyz(), atoms=[0, 1])
        hbr_bond = self.expected_stretched_bond(xyz=hbr.get_xyz(), atoms=[0, 1])
        self.assertAlmostEqual(h2_bond, 0.8968, places=3)
        self.assertGreater(sh_bond, get_single_bond_length('S', 'H'))
        self.assertGreater(hbr_bond, get_single_bond_length('H', 'Br'))
        cases = [('CH4 + OH', ARCReaction(r_species=[ch4, oh], p_species=[ch3, h2o]), 'C', 'O',
                  EXPECTED_BREAKING_BOND_LENGTHS['C'], EXPECTED_FORMING_BOND_LENGTHS['O']),
                 ('CH4 + H', ARCReaction(r_species=[ch4, self.h], p_species=[ch3, self.h2]), 'C', 'H',
                  EXPECTED_BREAKING_BOND_LENGTHS['C'], h2_bond),
                 ('H2 + O', ARCReaction(r_species=[self.h2, self.o], p_species=[self.h, self.oh]), 'H', 'O',
                  h2_bond, EXPECTED_FORMING_BOND_LENGTHS['O']),
                 ('CH4 + HS', ARCReaction(r_species=[ch4, hs], p_species=[ch3, h2s]), 'C', 'S',
                  EXPECTED_BREAKING_BOND_LENGTHS['C'], sh_bond),
                 ('H2S + CH3', ARCReaction(r_species=[h2s, ch3], p_species=[hs, ch4]), 'S', 'C',
                  sh_bond, EXPECTED_FORMING_BOND_LENGTHS['C']),
                 ('CH4 + Br', ARCReaction(r_species=[ch4, br], p_species=[ch3, hbr]), 'C', 'Br',
                  EXPECTED_BREAKING_BOND_LENGTHS['C'], hbr_bond),
                 ('HBr + CH3', ARCReaction(r_species=[hbr, ch3], p_species=[br, ch4]), 'Br', 'C',
                  hbr_bond, EXPECTED_FORMING_BOND_LENGTHS['C']),
                 ]
        for label, rxn, symbol_a, symbol_b, breaking, forming in cases:
            with self.subTest(reaction=label):
                self.assertEqual(rxn.family, 'H_Abstraction')
                seeds = h_abstraction(reaction=rxn, dihedral_increment=120)
                self.assertGreater(len(seeds), 0)
                for i, seed in enumerate(seeds):
                    reactive_atoms = seed['metadata']['reactive_atoms']
                    self.assertEqual(seed['xyz']['symbols'][reactive_atoms['A']], symbol_a)
                    self.assertEqual(seed['xyz']['symbols'][reactive_atoms['B']], symbol_b)
                    self.assert_h_abs_reactive_core(xyz=seed['xyz'],
                                                    a=reactive_atoms['A'],
                                                    h=reactive_atoms['H'],
                                                    b=reactive_atoms['B'],
                                                    msg=f'{label} seed {i}',
                                                    breaking=breaking,
                                                    forming=forming,
                                                    )

    def test_h_abstraction_explicit_stretch_is_multiplicative_for_every_element(self):
        """Test that an explicit stretch factor multiplies the well bond regardless of the partner element."""
        ch4 = ARCSpecies(label='CH4', smiles='C', xyz=self.ch4_xyz)
        ch3 = ARCSpecies(label='CH3', smiles='[CH3]', xyz=self.ch3_xyz)
        oh = ARCSpecies(label='OH', smiles='[OH]', xyz=self.oh_xyz)
        h2o = ARCSpecies(label='H2O', smiles='O', xyz=self.h2o_xyz)
        stretched_seed = h_abstraction(reaction=ARCReaction(r_species=[ch4, oh], p_species=[ch3, h2o]),
                                       r1_stretch=1.2, r2_stretch=1.2, dihedral_increment=120)[0]
        reactive_atoms = stretched_seed['metadata']['reactive_atoms']
        self.assertAlmostEqual(calculate_distance(coords=stretched_seed['xyz'],
                                                  atoms=[reactive_atoms['H'], reactive_atoms['B']]),
                               1.1628, places=3)
        self.assertAlmostEqual(calculate_distance(coords=stretched_seed['xyz'],
                                                  atoms=[reactive_atoms['A'], reactive_atoms['H']]),
                               1.2 * calculate_distance(coords=ch4.get_xyz(), atoms=[0, reactive_atoms['H']]),
                               places=3)

    def test_heuristics_for_h_abstraction_1(self):
        """
        Test that ARC can generate TS guesses based on heuristics for H Abstraction reactions.
        """
        # H2 + O <=> H + OH
        rxn1 = ARCReaction(r_species=[self.h2, self.o], p_species=[self.h, self.oh])
        self.assertEqual(rxn1.family, 'H_Abstraction')
        heuristics_1 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn1],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=10,
                                         )
        heuristics_1.execute_incore()
        self.assertTrue(rxn1.ts_species.is_ts)
        self.assertEqual(rxn1.ts_species.charge, 0)
        self.assertEqual(rxn1.ts_species.multiplicity, 3)
        self.assertEqual(len(rxn1.ts_species.ts_guesses), 2)
        self.assertEqual(rxn1.ts_species.ts_guesses[0].initial_xyz['symbols'], ('H', 'H', 'O'))
        h2_bond = self.expected_stretched_bond(xyz=self.h2_xyz, atoms=[0, 1])
        self.assert_h_abs_reactive_core(xyz=rxn1.ts_species.ts_guesses[0].initial_xyz, a=0, h=1, b=2, msg='H2 + O',
                                        breaking=h2_bond)
        expected_xyz = {'symbols': ('H', 'H', 'O'), 'isotopes': (1, 1, 16),
                        'coords': ((0.0, 0.0, -1.9655781777696844),
                                   (0.0, 0.0, -1.0688061984377142), (0.0, 0.0, 0.19119380156228583))}
        self.assertTrue(almost_equal_coords(rxn1.ts_species.ts_guesses[0].initial_xyz, expected_xyz,
                                            rtol=1e-3, atol=1e-3))

        # H + OH <=> H2 + O
        rxn2 = ARCReaction(r_species=[self.h, self.oh], p_species=[self.h2, self.o])
        heuristics_2 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn2],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=10,
                                         )
        heuristics_2.execute_incore()
        self.assertEqual(len(rxn2.ts_species.ts_guesses), 1)
        self.assertEqual(rxn2.ts_species.ts_guesses[0].initial_xyz['symbols'], ('H', 'O', 'H'))
        self.assert_h_abs_reactive_core(xyz=rxn2.ts_species.ts_guesses[0].initial_xyz, a=1, h=2, b=0, msg='H + OH',
                                        forming=h2_bond)

        # OH + H <=> H2 + O
        rxn3 = ARCReaction(r_species=[self.oh, self.h], p_species=[self.h2, self.o])
        heuristics_3 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn3],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=10,
                                         )
        heuristics_3.execute_incore()
        self.assertEqual(len(rxn3.ts_species.ts_guesses), 1)
        self.assertEqual(rxn3.ts_species.ts_guesses[0].initial_xyz['symbols'], ('O', 'H', 'H'))
        self.assert_h_abs_reactive_core(xyz=rxn3.ts_species.ts_guesses[0].initial_xyz, a=0, h=1, b=2, msg='OH + H',
                                        forming=h2_bond)

        # CH4 + H <=> CH3 + H2
        ch4 = ARCSpecies(label='CH4', smiles='C', xyz=self.ch4_xyz)
        ch3 = ARCSpecies(label='CH3', smiles='[CH3]', xyz=self.ch3_xyz)
        rxn4 = ARCReaction(reactants=['CH4', 'H'], products=['CH3', 'H2'],
                           r_species=[ch4, self.h], p_species=[ch3, self.h2])
        self.assertEqual(rxn4.family, 'H_Abstraction')
        self.assertEqual(rxn4.atom_map[0], 0)
        for index in [1, 2, 3, 4]:
            self.assertIn(rxn4.atom_map[index], [1, 2, 3, 4, 5])
        self.assertIn(rxn4.atom_map[5], [4, 5])
        heuristics_4 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn4],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=120,
                                         )
        heuristics_4.execute_incore()
        self.assertTrue(rxn4.ts_species.is_ts)
        self.assertEqual(rxn4.ts_species.charge, 0)
        self.assertEqual(rxn4.ts_species.multiplicity, 2)
        self.assertEqual(len(rxn4.ts_species.ts_guesses), 4)  # No dihedral scans for H attacking at 180 degrees.
        self.assertTrue(rxn4.ts_species.ts_guesses[0].success)
        self.assertEqual(rxn4.ts_species.ts_guesses[0].initial_xyz['symbols'], ('C', 'H', 'H', 'H', 'H', 'H'))
        self.assert_h_abs_reactive_core(xyz=rxn4.ts_species.ts_guesses[0].initial_xyz, a=0, h=1, b=5, msg='CH4 + H',
                                        forming=h2_bond)

    def test_heuristics_duplicate_credits_heuristics_in_method_sources(self):
        """A heuristics guess that matches an existing guess adds 'heuristics' to that guess's method_sources."""
        rxn = ARCReaction(r_species=[self.h2, self.o], p_species=[self.h, self.oh])
        kwargs = dict(job_type='tsg', reactions=[rxn], testing=True, project='test',
                      project_directory=os.path.join(self.scratch_dir, 'heuristics'), dihedral_increment=10)
        HeuristicsAdapter(**kwargs).execute_incore()
        n_guesses = len(rxn.ts_species.ts_guesses)
        self.assertGreater(n_guesses, 0)
        for tsg in rxn.ts_species.ts_guesses:
            tsg.method, tsg.method_sources = 'GoFlow', ['goflow']
        HeuristicsAdapter(**kwargs).execute_incore()
        self.assertEqual(len(rxn.ts_species.ts_guesses), n_guesses)
        for tsg in rxn.ts_species.ts_guesses:
            self.assertEqual(tsg.method_sources, ['goflow', 'heuristics'])

    def test_heuristics_skips_earlier_guess_without_coordinates(self):
        """An earlier failed guess with no coordinates does not stop Heuristics from adding its guesses."""
        rxn = ARCReaction(r_species=[self.h2, self.o], p_species=[self.h, self.oh])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, multiplicity=rxn.multiplicity, charge=rxn.charge)
        rxn.ts_species.ts_guesses.append(TSGuess(method='RitS', index=0, success=False))
        HeuristicsAdapter(job_type='tsg', reactions=[rxn], testing=True, project='test',
                          project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                          dihedral_increment=10).execute_incore()
        self.assertEqual(len([tsg for tsg in rxn.ts_species.ts_guesses if tsg.success]), 2)

    def test_heuristics_skips_successful_earlier_guess_without_coordinates(self):
        """An earlier successful guess with no coordinates does not stop Heuristics from adding its guesses."""
        rxn = ARCReaction(r_species=[self.h2, self.o], p_species=[self.h, self.oh])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, multiplicity=rxn.multiplicity, charge=rxn.charge)
        rxn.ts_species.ts_guesses.append(TSGuess(method='RitS', index=0, success=True))
        HeuristicsAdapter(job_type='tsg', reactions=[rxn], testing=True, project='test',
                          project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                          dihedral_increment=10).execute_incore()
        self.assertEqual(len([tsg for tsg in rxn.ts_species.ts_guesses if tsg.initial_xyz is not None]), 2)

    def test_heuristics_failed_guess_does_not_absorb_new_guess(self):
        """A failed earlier guess that kept its coordinates does not absorb a successful Heuristics guess."""
        rxn = ARCReaction(r_species=[self.h2, self.o], p_species=[self.h, self.oh])
        kwargs = dict(job_type='tsg', reactions=[rxn], testing=True, project='test',
                      project_directory=os.path.join(self.scratch_dir, 'heuristics'), dihedral_increment=10)
        HeuristicsAdapter(**kwargs).execute_incore()
        n_guesses = len(rxn.ts_species.ts_guesses)
        for tsg in rxn.ts_species.ts_guesses:
            tsg.success, tsg.method, tsg.method_sources = False, 'RitS', ['rits']
        HeuristicsAdapter(**kwargs).execute_incore()
        self.assertEqual(len([tsg for tsg in rxn.ts_species.ts_guesses if tsg.success]), n_guesses)
        failed_guesses = [tsg for tsg in rxn.ts_species.ts_guesses if not tsg.success]
        self.assertEqual(len(failed_guesses), n_guesses)
        for tsg in failed_guesses:
            with self.subTest(index=tsg.index):
                self.assertEqual(tsg.method_sources, ['rits'])

    def test_h_abstraction_with_empty_product_dicts(self):
        """
        Test that h_abstraction() does not raise and returns an empty list of TS guesses
        when reaction.product_dicts is empty (rather than crashing on an unguarded [0] index).
        """
        rxn1 = ARCReaction(r_species=[self.h2, self.o], p_species=[self.h, self.oh])
        self.assertEqual(rxn1.family, 'H_Abstraction')
        rxn1.product_dicts = []
        xyz_guesses = h_abstraction(reaction=rxn1)
        self.assertEqual(xyz_guesses, [])

    def test_heuristics_for_h_abstraction_2(self):
        # C3H8 + HO2 <=> C3H7 + H2O2
        c3h8_xyz = """C	0.0000000 0.0000000 0.5949240
                      C 0.0000000 1.2772010 -0.2630030
                      C 0.0000000 -1.2772010 -0.2630030
                      H 0.8870000 0.0000000 1.2568980
                      H -0.8870000 0.0000000 1.2568980
                      H 0.0000000 2.1863910 0.3643870
                      H 0.0000000 -2.1863910 0.3643870
                      H 0.8933090 1.3136260 -0.9140200
                      H -0.8933090 1.3136260 -0.9140200
                      H -0.8933090 -1.3136260 -0.9140200
                      H 0.8933090 -1.3136260 -0.9140200"""
        ho2_xyz = """O 0.0553530 -0.6124600 0.0000000
                     O 0.0553530 0.7190720 0.0000000
                     H -0.8856540 -0.8528960 0.0000000"""
        c3h7_xyz = """C 1.3077700 -0.2977690 0.0298660
                      C 0.0770610 0.5654390 -0.0483740
                      C -1.2288150 -0.2480100 0.0351080
                      H -2.1137100 0.4097560 -0.0247200
                      H -1.2879330 -0.9774520 -0.7931500
                      H -1.2803210 -0.8079420 0.9859990
                      H 0.1031750 1.3227340 0.7594170
                      H 0.0813910 1.1445730 -0.9987260
                      H 2.2848940 0.1325040 0.2723890
                      H 1.2764100 -1.3421290 -0.3008110"""
        h2o2_xyz = """O 0.0000000 0.7275150 -0.0586880
                      O 0.0000000 -0.7275150 -0.0586880
                      H 0.7886440 0.8942950 0.4695060
                      H -0.7886440 -0.8942950 0.4695060"""
        c3h8 = ARCSpecies(label='C3H8', smiles='CCC', xyz=c3h8_xyz)
        ho2 = ARCSpecies(label='HO2', smiles='O[O]', xyz=ho2_xyz)
        c3h7 = ARCSpecies(label='C3H7', smiles='[CH2]CC', xyz=c3h7_xyz)
        h2o2 = ARCSpecies(label='H2O2', smiles='OO', xyz=h2o2_xyz)
        rxn5 = ARCReaction(reactants=['C3H8', 'HO2'], products=['C3H7', 'H2O2'],
                           r_species=[c3h8, ho2], p_species=[c3h7, h2o2])
        self.assertEqual(rxn5.family, 'H_Abstraction')
        heuristics_5 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn5],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=120,
                                         )
        heuristics_5.execute_incore()
        self.assertTrue(rxn5.ts_species.is_ts)
        self.assertEqual(rxn5.ts_species.charge, 0)
        self.assertEqual(rxn5.ts_species.multiplicity, 2)
        self.assertEqual(len(rxn5.ts_species.ts_guesses), 18)
        self.assertEqual(rxn5.ts_species.ts_guesses[0].initial_xyz['symbols'],
                         ('C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'O', 'O', 'H'))
        self.assertEqual(rxn5.ts_species.ts_guesses[1].initial_xyz['symbols'],
                         ('C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'O', 'O', 'H'))
        self.assertEqual(rxn5.ts_species.ts_guesses[2].initial_xyz['symbols'],
                         ('C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'O', 'O', 'H'))
        self.assertTrue(rxn5.ts_species.ts_guesses[0].success)
        self.assertTrue(rxn5.ts_species.ts_guesses[1].success)
        self.assertTrue(rxn5.ts_species.ts_guesses[2].success)

    def test_heuristics_for_h_abstraction_3(self):
        # CCCOH + OH <=> CCCO + H2O
        cccoh_xyz = """C -1.4562640 1.2257490 0.0000000
                       C 0.0000000 0.7433860 0.0000000
                       C 0.1008890 -0.7771710 0.0000000
                       O 1.4826600 -1.1256940 0.0000000
                       H -1.5081640 2.3212940 0.0000000
                       H -1.9909330 0.8624630 0.8882620
                       H -1.9909330 0.8624630 -0.8882620
                       H 0.5289290 1.1236530 0.8845120
                       H 0.5289290 1.1236530 -0.8845120
                       H -0.4109400 -1.1777970 0.8923550
                       H -0.4109400 -1.1777970 -0.8923550
                       H 1.5250230 -2.0841670 0.0000000"""
        ccco_xyz = """C      -1.22579665    0.34157501   -0.08330600
                      C      -0.04626439   -0.57243496    0.22897599
                      C      -0.11084721   -1.88672335   -0.59040103
                      O       0.94874959   -2.60335587   -0.24842497
                      H      -2.17537216   -0.14662734    0.15781317
                      H      -1.15774972    1.26116047    0.50644174
                      H      -1.23871523    0.61790236   -1.14238547
                      H       0.88193016   -0.02561912    0.01201028
                      H      -0.05081615   -0.78696747    1.30674288
                      H      -1.10865982   -2.31155703   -0.39617740
                      H      -0.21011639   -1.57815495   -1.64338139"""
        cccoh = ARCSpecies(label='CCCOH', smiles='CCCO', xyz=cccoh_xyz)
        ccco = ARCSpecies(label='CCCO', smiles='CCC[O]', xyz=ccco_xyz)
        rxn6 = ARCReaction(reactants=['CCCOH', 'OH'], products=['CCCO', 'H2O'],
                           r_species=[cccoh, self.oh], p_species=[ccco, self.h2o])
        self.assertEqual(rxn6.family, 'H_Abstraction')
        heuristics_6 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn6],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=20,
                                         )
        heuristics_6.execute_incore()
        self.assertTrue(rxn6.ts_species.is_ts)
        self.assertEqual(rxn6.ts_species.charge, 0)
        self.assertEqual(rxn6.ts_species.multiplicity, 2)
        self.assertEqual(rxn6.ts_species.ts_guesses[0].initial_xyz['symbols'],
                         ('C', 'C', 'C', 'O', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'O', 'H'))
        self.assertEqual(len(rxn6.ts_species.ts_guesses[1].initial_xyz['coords']), 14)

    def test_heuristics_for_h_abstraction_4(self):
        # C=COH + H <=> C=CO + H2
        cdcoh_xyz = """C      -0.80601307   -0.11773769    0.32792128
                       C       0.23096883    0.47536513   -0.26437348
                       O       1.44620485   -0.11266560   -0.46339257
                       H      -1.74308628    0.41660480    0.45016601
                       H      -0.75733964   -1.13345488    0.70278513
                       H       0.21145717    1.48838416   -0.64841675
                       H       1.41780836   -1.01649567   -0.10468897"""
        cdco_xyz = """C      -0.68324480   -0.04685539   -0.10883672
                      C       0.63642204    0.05717653    0.10011041
                      O       1.50082619   -0.82476680    0.32598015
                      H      -1.27691852    0.84199331   -0.29048852
                      H      -1.17606821   -1.00974165   -0.10030145
                      H       0.99232452    1.08896899    0.06242974"""
        cdcoh = ARCSpecies(label='C=COH', smiles='C=CO', xyz=cdcoh_xyz)
        cdco = ARCSpecies(label='C=CO', smiles='C=C[O]', xyz=cdco_xyz)
        rxn7 = ARCReaction(reactants=['C=COH', 'H'], products=['C=CO', 'H2'],
                           r_species=[cdcoh, self.h], p_species=[cdco, self.h2])
        self.assertEqual(rxn7.family, 'H_Abstraction')
        heuristics_7 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn7],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=120,
                                         )
        heuristics_7.execute_incore()
        self.assertTrue(rxn7.ts_species.is_ts)
        self.assertEqual(rxn7.ts_species.charge, 0)
        self.assertEqual(rxn7.ts_species.multiplicity, 2)
        self.assertEqual(len(rxn7.ts_species.ts_guesses), 1)  # No dihedral scans for H attacking at 180 degrees.
        self.assertEqual(rxn7.ts_species.ts_guesses[0].initial_xyz['symbols'], ('C', 'C', 'O', 'H', 'H', 'H', 'H', 'H'))

    def test_heuristics_for_h_abstraction_5(self):
        # NCO + NH2 <=> HNCO + NH
        nco_xyz = """N       1.36620399    0.00000000    0.00000000
                     C      -0.09510200    0.00000000    0.00000000
                     O      -1.27110200    0.00000000    0.00000000"""
        nh2_xyz = """N       0.00022972    0.40059496    0.00000000
                     H      -0.83174214   -0.19982058    0.00000000
                     H       0.83151242   -0.20077438    0.00000000"""
        hnco_xyz = """N      -0.70061553    0.28289128   -0.18856549
                      C       0.42761869    0.11537693    0.07336374
                      O       1.55063087   -0.07323229    0.35677630
                      H      -1.27763403   -0.32503592    0.39725197"""
        nh_xyz = """N       0.50949998    0.00000000    0.00000000
                    H      -0.50949998    0.00000000    0.00000000"""
        nco = ARCSpecies(label='NCO', smiles='[N]=C=O', xyz=nco_xyz)
        nh2 = ARCSpecies(label='NH2', smiles='[NH2]', xyz=nh2_xyz)
        hnco = ARCSpecies(label='HNCO', smiles='N=C=O', xyz=hnco_xyz)
        nh = ARCSpecies(label='NH', smiles='[NH]', xyz=nh_xyz)
        rxn8 = ARCReaction(r_species=[nco, nh2], p_species=[hnco, nh])
        self.assertEqual(rxn8.family, 'H_Abstraction')
        heuristics_8 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn8],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=120,
                                         )
        heuristics_8.execute_incore()
        self.assertTrue(rxn8.ts_species.is_ts)
        self.assertEqual(rxn8.ts_species.charge, 0)
        self.assertEqual(rxn8.ts_species.multiplicity, 3)
        self.assertEqual(len(rxn8.ts_species.ts_guesses), 6)
        expected_coords = [((0.0, 0.107577, 0.939124), (0.0, 0.821784, 0.012038), (0.0, 1.513588, -0.935833),
                            (0.0, -2.294469, 0.144723), (0.0, -1.126676, 0.530934), (0.0, -2.294469, -0.881277)),
                           ((0.730376, 0.500413, -0.254377), (-0.226110, 0.694433, 0.391433),
                            (-1.201250, 0.871796, 1.019683), (0.730376, -1.901634, -1.048778),
                            (0.730376, -0.733841, -0.662567), (0.730376, -1.901634, -2.074778)),
                           ((-0.730376, 0.500413, -0.254377), (0.226110, 0.694433, 0.391433),
                            (1.201250, 0.871796, 1.019683), (-0.730376, -1.901634, -1.048778),
                            (-0.730376, -0.733841, -0.662567), (-0.730376, -1.901634, -2.074778)),
                           ((0.0, 0.107577, 0.939124), (0.0, 0.821784, 0.012038), (0.0, 1.513588, -0.935833),
                            (0.0, -2.294469, 0.144723), (0.0, -2.294469, -0.881277), (0.0, -1.126676, 0.530934)),
                           ((0.730376, 0.500413, -0.254377), (-0.226110, 0.694433, 0.391433),
                            (-1.201250, 0.871796, 1.019683), (0.730376, -1.901634, -1.048778),
                            (0.730376, -1.901634, -2.074778), (0.730376, -0.733841, -0.662567)),
                           ((-0.730376, 0.500413, -0.254377), (0.226110, 0.694433, 0.391433),
                            (1.201250, 0.871796, 1.019683), (-0.730376, -1.901634, -1.048778),
                            (-0.730376, -1.901634, -2.074778), (-0.730376, -0.733841, -0.662567)),
                           ]
        for i, (coords, ts_guess) in enumerate(zip(expected_coords, rxn8.ts_species.ts_guesses)):
            self.assertEqual(ts_guess.initial_xyz['symbols'], ('N', 'C', 'O', 'N', 'H', 'H'))
            self.assertEqual(ts_guess.initial_xyz['isotopes'], (14, 12, 16, 14, 1, 1))
            expected_xyz = {'symbols': ('N', 'C', 'O', 'N', 'H', 'H'), 'isotopes': (14, 12, 16, 14, 1, 1),
                            'coords': coords}
            self.assertTrue(almost_equal_coords(ts_guess.initial_xyz, expected_xyz, rtol=1e-3, atol=1e-3),
                            msg=f'NCO + NH2 guess {i}: {ts_guess.initial_xyz}')
            h_index = 4 if i < 3 else 5
            self.assert_h_abs_reactive_core(xyz=ts_guess.initial_xyz, a=3, h=h_index, b=0,
                                            msg=f'NCO + NH2 guess {i}')
        for i, j in itertools.combinations(range(len(rxn8.ts_species.ts_guesses)), 2):
            self.assertFalse(almost_equal_coords(rxn8.ts_species.ts_guesses[i].initial_xyz,
                                                 rxn8.ts_species.ts_guesses[j].initial_xyz),
                             msg=f'NCO + NH2 guesses {i} and {j} are not unique')

    def test_heuristics_for_h_abstraction_6(self):
        # butenylnebzene + CCOO <=> butenylnebzene_rad + CCOOH
        butenylnebzene_xyz = """C      -1.71226453   -0.84554485    0.38526063
                                C      -3.04422965   -0.42914264    0.41012166
                                C      -3.42029899    0.74723413   -0.23559352
                                C      -2.46544277    1.50753989   -0.90818256
                                C      -1.13299223    1.09288376   -0.93424603
                                C      -0.74341165   -0.08513522   -0.28306031
                                C       0.69357354   -0.54411184   -0.32741768
                                C       0.96111341   -1.45397252   -1.53003141
                                C       2.38975018   -1.92155599   -1.55932472
                                C       3.25117244   -1.64080060   -2.54512753
                                H      -1.43447830   -1.76767058    0.89062734
                                H      -3.78886508   -1.02369999    0.93270709
                                H      -4.45754439    1.07063686   -0.21594061
                                H      -2.75843025    2.42373310   -1.41396154
                                H      -0.39940594    1.69445181   -1.46624302
                                H       0.93550160   -1.06555454    0.60815996
                                H       1.35380726    0.33269483   -0.35901826
                                H       0.70851184   -0.92832434   -2.45979346
                                H       0.31045732   -2.33637041   -1.48650631
                                H       2.72442421   -2.53507765   -0.72507466
                                H       2.96318630   -1.03906198   -3.40168902
                                H       4.27083810   -2.01270921   -2.51458029"""
        peroxyl_xyz = """C      -1.05582103   -0.03329574   -0.10080257
                         C       0.41792695    0.17831205    0.21035514
                         O       1.19234020   -0.65389683   -0.61111443
                         O       2.44749684   -0.41401220   -0.28381363
                         H      -1.33614002   -1.09151783    0.08714882
                         H      -1.25953618    0.21489046   -1.16411897
                         H      -1.67410396    0.62341419    0.54699514
                         H       0.59566350   -0.06437686    1.28256640
                         H       0.67254676    1.24676329    0.02676370"""
        peroxide_xyz = """C      -1.34047532   -0.03188958    0.16703197
                          C       0.07658214   -0.19298564   -0.34334978
                          O       0.27374087    0.70670928   -1.43275058
                          O       1.64704173    0.49781461   -1.86879814
                          H      -2.06314673   -0.24194344   -0.62839800
                          H      -1.53242454   -0.70687225    1.00574309
                          H      -1.51781587    0.99794893    0.49424821
                          H       0.24018222   -1.21958121   -0.68782344
                          H       0.79344780    0.03863434    0.45152272
                          H       1.95991273    1.39912383   -1.67215155"""
        butenylnebzene_rad1_xyz = """C      -1.88266976   -0.87687529   -0.63607576
                                     C      -3.06025073   -0.20236914   -0.30870889
                                     C      -3.07096712    0.71611053    0.73950868
                                     C      -1.90403911    0.96368054    1.45998739
                                     C      -0.72563713    0.29023608    1.13460173
                                     C      -0.70473521   -0.64221365    0.08717649
                                     C       0.57567571   -1.35823396   -0.27232070
                                     C       1.47982006   -0.51744899   -1.11962456
                                     C       2.90883262   -0.59134257   -0.96873657
                                     C       3.75183420    0.10706027   -1.73634793
                                     H      -1.88917338   -1.58645450   -1.46031384
                                     H      -3.96913141   -0.39219681   -0.87352986
                                     H      -3.98783434    1.24160615    0.99265871
                                     H      -1.91005379    1.68377589    2.27388853
                                     H       0.18057426    0.49821548    1.69940227
                                     H       0.34051301   -2.28273463   -0.81410484
                                     H       1.07516828   -1.66856944    0.65418851
                                     H       1.05110536    0.09965361   -1.90323723
                                     H       3.30722691   -1.24504321   -0.19595001
                                     H       4.82473956    0.02594832   -1.59289339
                                     H       3.40309973    0.77336779   -2.51917155"""
        butenylnebzene_rad2_xyz = """C       0.86557186    0.88201467    0.63421602
                                     C       2.10949019    1.51449365    0.71246655
                                     C       3.25224601    0.86186581    0.25912210
                                     C       3.14957012   -0.42059281   -0.27342877
                                     C       1.90421947   -1.05251000   -0.35083861
                                     C       0.74699841   -0.41118094    0.10593634
                                     C      -0.58479314   -1.01936532    0.04460380
                                     C      -0.85980476   -2.42967089   -0.36144757
                                     C      -1.19954275   -2.52225943   -1.82034160
                                     C      -2.37408626   -2.95334594   -2.29914371
                                     H      -0.01246578    1.41307286    0.99522772
                                     H       2.18292853    2.51633055    1.12713435
                                     H       4.22023612    1.35204102    0.31838735
                                     H       4.03880532   -0.93210312   -0.63266934
                                     H       1.86256917   -2.04849879   -0.78187681
                                     H      -1.44058451   -0.38162928    0.24463988
                                     H      -0.01456714   -3.08941132   -0.14056348
                                     H      -1.69219098   -2.80180034    0.24897564
                                     H      -0.42576150   -2.21925087   -2.52323755
                                     H      -2.55420789   -2.99614384   -3.36897081
                                     H      -3.17872709   -3.26780622   -1.64194211"""
        butenylnebzene = ARCSpecies(label='butenylnebzene', smiles='c1ccccc1CCC=C', xyz=butenylnebzene_xyz)
        peroxyl = ARCSpecies(label='CCOO', smiles='CCO[O]', xyz=peroxyl_xyz)
        peroxide = ARCSpecies(label='CCOOH', smiles='CCOO', xyz=peroxide_xyz)
        butenylnebzene_rad1 = ARCSpecies(label='butenylnebzene_rad1', smiles='c1ccccc1C[CH]C=C',
                                         xyz=butenylnebzene_rad1_xyz)
        butenylnebzene_rad2 = ARCSpecies(label='butenylnebzene_rad2', smiles='c1ccccc1[CH]CC=C',
                                         xyz=butenylnebzene_rad2_xyz)
        rxn9 = ARCReaction(r_species=[butenylnebzene, peroxyl], p_species=[peroxide, butenylnebzene_rad1])
        rxn10 = ARCReaction(r_species=[butenylnebzene, peroxyl], p_species=[peroxide, butenylnebzene_rad2])
        self.assertEqual(rxn9.family, 'H_Abstraction')
        self.assertEqual(rxn10.family, 'H_Abstraction')
        heuristics_9 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn9],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=120,
                                         )
        heuristics_9.execute_incore()
        self.assertTrue(rxn9.ts_species.is_ts)
        self.assertEqual(rxn9.ts_species.charge, 0)
        self.assertEqual(rxn9.ts_species.multiplicity, 2)
        self.assertEqual(len(rxn9.ts_species.ts_guesses), 6)
        self.assertEqual(rxn9.ts_species.ts_guesses[2].initial_xyz['symbols'],
                         ('C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'H', 'H',
                          'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'C', 'C',
                          'O', 'O', 'H', 'H', 'H', 'H', 'H'))
        heuristics_10 = HeuristicsAdapter(job_type='tsg',
                                          reactions=[rxn10],
                                          testing=True,
                                          project='test',
                                          project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                          dihedral_increment=120,
                                          )
        heuristics_10.execute_incore()
        self.assertTrue(rxn10.ts_species.is_ts)
        self.assertEqual(rxn10.ts_species.charge, 0)
        self.assertEqual(rxn10.ts_species.multiplicity, 2)
        self.assertEqual(len(rxn10.ts_species.ts_guesses), 6)
        self.assertEqual(rxn10.ts_species.ts_guesses[1].initial_xyz['symbols'],
                         ('C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'H', 'H',
                          'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'C', 'C',
                          'O', 'O', 'H', 'H', 'H', 'H', 'H'))

    def test_heuristics_for_h_abstraction_7(self):
        # C2H5O + CH3OH <=> C2H5OH + CH3O
        c2h5o_xyz = """C      -0.74046271    0.02568566   -0.00568694
                       C       0.79799272   -0.01511040    0.00517437
                       O       1.17260343   -0.72227959   -1.04851579
                       H      -1.13881231   -0.99286049    0.06963185
                       H      -1.14162013    0.59700303    0.84092854
                       H      -1.13266865    0.46233725   -0.93283228
                       H       1.11374677    1.03794239    0.06905096
                       H       1.06944350   -0.38306117    1.00698657"""
        ch3oh_xyz = """C      -0.36862686   -0.00871354    0.04292587
                       O       0.98182901   -0.04902010    0.46594709
                       H      -0.57257378    0.95163086   -0.43693396
                       H      -0.55632373   -0.82564527   -0.65815446
                       H      -1.01755588   -0.12311763    0.91437513
                       H       1.10435907    0.67758465    1.10037299"""
        c2h5oh_xyz = """C      -0.97459464    0.29181710    0.10303882
                        C       0.39565894   -0.35143697    0.10221676
                        O       0.30253309   -1.63748710   -0.49196889
                        H      -1.68942501   -0.32359616    0.65926091
                        H      -0.93861751    1.28685508    0.55523033
                        H      -1.35943743    0.38135479   -0.91822428
                        H       0.76858330   -0.46187184    1.12485643
                        H       1.10301149    0.25256708   -0.47388355
                        H       1.19485981   -2.02360458   -0.47786539"""
        ch3o_xyz = """C       0.03807240    0.00035621   -0.00484242
                      O       1.35198769    0.01264937   -0.17195885
                      H      -0.33965241   -0.14992727    1.02079480
                      H      -0.51702680    0.90828035   -0.29592912
                      H      -0.53338088   -0.77135867   -0.54806440"""
        c2h5o = ARCSpecies(label='C2H5O', smiles='CC[O]', xyz=c2h5o_xyz)
        ch3oh = ARCSpecies(label='CH3OH', smiles='CO', xyz=ch3oh_xyz)
        c2h5oh = ARCSpecies(label='C2H5OH', smiles='CCO', xyz=c2h5oh_xyz)
        ch3o = ARCSpecies(label='CH3O', smiles='C[O]', xyz=ch3o_xyz)
        rxn11 = ARCReaction(r_species=[c2h5o, ch3oh], p_species=[c2h5oh, ch3o])
        self.assertEqual(rxn11.family, 'H_Abstraction')
        heuristics_11 = HeuristicsAdapter(job_type='tsg',
                                          reactions=[rxn11],
                                          testing=True,
                                          project='test',
                                          project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                          dihedral_increment=30,
                                          )
        heuristics_11.execute_incore()
        self.assertTrue(rxn11.ts_species.is_ts)
        self.assertEqual(rxn11.ts_species.charge, 0)
        self.assertEqual(rxn11.ts_species.multiplicity, 2)
        self.assertEqual(len(rxn11.ts_species.ts_guesses), 12)
        self.assertEqual(rxn11.ts_species.ts_guesses[0].initial_xyz['symbols'],
                         ('C', 'C', 'O', 'H', 'H', 'H', 'H', 'H', 'C', 'O', 'H', 'H', 'H', 'H'))

    def test_heuristics_for_h_abstraction_8(self):
        # NH3 + OH <=> NH2 + H2O
        nh3 = ARCSpecies(label='NH3', smiles='N', xyz=self.nh3_xyz)
        oh = ARCSpecies(label='OH', smiles='[OH]', xyz=self.oh_xyz)
        nh2 = ARCSpecies(label='NH2', smiles='[NH2]', xyz=self.nh2_xyz)
        h2o = ARCSpecies(label='H2O', smiles='O', xyz=self.h2o_xyz)
        rxn12 = ARCReaction(r_species=[nh3, oh], p_species=[nh2, h2o])
        self.assertEqual(rxn12.family, 'H_Abstraction')
        raw_seeds = h_abstraction(reaction=rxn12, dihedral_increment=60)
        expected_reactive_atoms = [
            {'A': product_dict['r_label_map']['*1'],
             'H': product_dict['r_label_map']['*2'],
             'B': product_dict['r_label_map']['*3']}
            for product_dict in rxn12.product_dicts
        ]
        for seed in raw_seeds:
            reactive_atoms = seed['metadata']['reactive_atoms']
            self.assertIn(reactive_atoms, expected_reactive_atoms)
            self.assertTrue(seed['xyz']['symbols'][reactive_atoms['H']].startswith('H'))
            self.assertFalse(seed['xyz']['symbols'][reactive_atoms['A']].startswith('H'))
            self.assertFalse(seed['xyz']['symbols'][reactive_atoms['B']].startswith('H'))
        heuristics_12 = HeuristicsAdapter(job_type='tsg',
                                          reactions=[rxn12],
                                          testing=True,
                                          project='test',
                                          project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                          dihedral_increment=60,
                                          )
        heuristics_12.execute_incore()
        self.assertTrue(rxn12.ts_species.is_ts)
        self.assertEqual(rxn12.ts_species.charge, 0)
        self.assertEqual(rxn12.ts_species.multiplicity, 2)
        self.assertEqual(len(rxn12.ts_species.ts_guesses), 18)
        for i in range(6):
            self.assertTrue(rxn12.ts_species.ts_guesses[i].success)
        self.assertEqual(rxn12.ts_species.ts_guesses[0].initial_xyz['symbols'], ('N', 'H', 'H', 'H', 'O', 'H'))

        # Reverse order
        # NH2 + H2O <=> NH3 + OH
        rxn13 = ARCReaction(r_species=[nh2, h2o], p_species=[nh3, oh])
        self.assertEqual(rxn13.family, 'H_Abstraction')
        heuristics_13 = HeuristicsAdapter(job_type='tsg',
                                          reactions=[rxn13],
                                          testing=True,
                                          project='test',
                                          project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                          dihedral_increment=180,
                                          )
        heuristics_13.execute_incore()
        self.assertTrue(rxn13.ts_species.is_ts)
        self.assertEqual(rxn13.ts_species.charge, 0)
        self.assertEqual(rxn13.ts_species.multiplicity, 2)
        self.assertEqual(len(rxn13.ts_species.ts_guesses), 4)
        self.assertEqual(rxn13.ts_species.ts_guesses[0].initial_xyz['symbols'], ('N', 'H', 'H', 'O', 'H', 'H'))

        # different reactant order
        # H2O + NH2 <=> NH3 + OH
        rxn14 = ARCReaction(r_species=[h2o, nh2], p_species=[nh3, oh])
        self.assertEqual(rxn14.family, 'H_Abstraction')
        heuristics_14 = HeuristicsAdapter(job_type='tsg',
                                          reactions=[rxn14],
                                          testing=True,
                                          project='test',
                                          project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                          dihedral_increment=180,
                                          )
        heuristics_14.execute_incore()
        self.assertTrue(rxn14.ts_species.is_ts)
        self.assertEqual(rxn14.ts_species.charge, 0)
        self.assertEqual(rxn14.ts_species.multiplicity, 2)
        self.assertEqual(len(rxn14.ts_species.ts_guesses), 4)
        self.assertEqual(rxn14.ts_species.ts_guesses[0].initial_xyz['symbols'], ('O', 'H', 'H', 'N', 'H', 'H'))

        # different product order
        # NH2 + H2O <=> OH + NH3
        rxn15 = ARCReaction(r_species=[h2o, nh2], p_species=[nh3, oh])
        self.assertEqual(rxn15.family, 'H_Abstraction')
        heuristics_15 = HeuristicsAdapter(job_type='tsg',
                                          reactions=[rxn15],
                                          testing=True,
                                          project='test',
                                          project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                          dihedral_increment=180,
                                          )
        heuristics_15.execute_incore()
        self.assertTrue(rxn15.ts_species.is_ts)
        self.assertEqual(rxn15.ts_species.charge, 0)
        self.assertEqual(rxn15.ts_species.multiplicity, 2)
        self.assertEqual(len(rxn15.ts_species.ts_guesses), 4)
        self.assertEqual(rxn15.ts_species.ts_guesses[0].initial_xyz['symbols'], ('O', 'H', 'H', 'N', 'H', 'H'))

    def test_heuristics_for_h_abstraction_9(self):
        # NFCl + H2O <=> NHFCl + OH
        hnfcl = ARCSpecies(label='NHFCl', smiles='N(F)Cl', xyz="""N      -0.14626256    0.12816405    0.30745256
                                                                  F      -0.94719775   -0.91910939   -0.09669786
                                                                  Cl      1.53982436   -0.20497454   -0.07627978
                                                                  H      -0.44636405    0.99591988   -0.13447493""")
        nfcl = ARCSpecies(label='NFCl', smiles='[N](F)Cl', xyz="""N      -0.17697493    0.58788903    0.00000000
                                                                  F      -1.17300047   -0.36581404    0.00000000
                                                                  Cl      1.34997541   -0.22207499    0.00000000""")
        rxn16 = ARCReaction(r_species=[nfcl, self.h2o], p_species=[hnfcl, self.oh])
        self.assertEqual(rxn16.family, 'H_Abstraction')
        heuristics_16 = HeuristicsAdapter(job_type='tsg',
                                          reactions=[rxn16],
                                          testing=True,
                                          project='test',
                                          project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                          dihedral_increment=360,
                                          )
        heuristics_16.execute_incore()
        self.assertEqual(len(rxn16.ts_species.ts_guesses), 2)
        self.assertTrue(rxn16.ts_species.ts_guesses[0].success)
        self.assertEqual(rxn16.ts_species.ts_guesses[0].initial_xyz['symbols'], ('N', 'F', 'Cl', 'O', 'H', 'H'))

    def test_heuristics_for_h_abstraction_10(self):
        # HO2 + H2NN(T) <=> O2 + N2H3
        ho2_xyz = """O 0.0553530 -0.6124600 0.0000000
                     O 0.0553530 0.7190720 0.0000000
                     H -0.8856540 -0.8528960 0.0000000"""
        ho2 = ARCSpecies(label='HO2', smiles='O[O]', xyz=ho2_xyz)
        h2nnt = ARCSpecies(label='H2NN(T)', smiles='[N]N', xyz="""N       1.25464159   -0.04494405   -0.06271952
                                                                  N      -0.11832785   -0.00810069    0.29783210
                                                                  H      -0.59897890   -0.78596704   -0.15190060
                                                                  H      -0.53733484    0.83901179   -0.08321197""")
        o2 = ARCSpecies(label='O2', smiles='[O][O]', xyz="""O	0.0000000	0.0000000	0.6029240
                                                            O	0.0000000	0.0000000	-0.6029240""")
        n2h3 = ARCSpecies(label='N2H3', smiles='N[NH]')
        rxn17 = ARCReaction(r_species=[ho2, h2nnt], p_species=[o2, n2h3])
        self.assertEqual(rxn17.family, 'H_Abstraction')
        heuristics_16 = HeuristicsAdapter(job_type='tsg',
                                          reactions=[rxn17],
                                          testing=True,
                                          project='test',
                                          project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                          dihedral_increment=60,
                                          )
        heuristics_16.execute_incore()
        self.assertEqual(len(rxn17.ts_species.ts_guesses), 6)
        self.assertTrue(rxn17.ts_species.ts_guesses[0].success)
        self.assertEqual(rxn17.ts_species.ts_guesses[0].initial_xyz['symbols'], ('O', 'O', 'H', 'N', 'N', 'H', 'H'))

    def test_heuristics_for_h_abstraction_11(self):
        # HONO + HNOH <=> NO2 + NH2OH
        hono = ARCSpecies(label='HONO', smiles='ON=O')
        hnoh = ARCSpecies(label='HNOH', smiles='[NH]O')
        no2 = ARCSpecies(label='NO2', smiles='[O-][N+]=O')
        nh2oh = ARCSpecies(label='NH2OH', smiles='NO')
        rxn1 = ARCReaction(r_species=[hono, hnoh], p_species=[no2, nh2oh])
        self.assertEqual(rxn1.family, 'H_Abstraction')
        heuristics_1 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn1],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=60,
                                         )
        heuristics_1.execute_incore()
        self.assertTrue(rxn1.ts_species.is_ts)
        self.assertEqual(rxn1.ts_species.multiplicity, 2)
        self.assertEqual(len(rxn1.ts_species.ts_guesses), 6)

    def test_heuristics_for_h_abstraction_12(self):
        # H2NN(T) + N2H4 <=> N2H3 + N2H3
        h2nn = ARCSpecies(label='H2NN(T)', smiles='[N]N')
        n2h4 = ARCSpecies(label='N2H4', smiles='NN')
        n2h3 = ARCSpecies(label='N2H3', smiles='[NH]N')
        rxn1 = ARCReaction(r_species=[h2nn, n2h4], p_species=[n2h3, n2h3])
        self.assertEqual(rxn1.family, 'H_Abstraction')
        heuristics_1 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn1],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=60,
                                         )
        heuristics_1.execute_incore()
        self.assertTrue(rxn1.ts_species.is_ts)
        self.assertEqual(rxn1.ts_species.charge, 0)
        self.assertEqual(len(rxn1.ts_species.ts_guesses), 24)

    def test_heuristics_for_h_abstraction_13(self):
        # Molecules with linear motifs (and many dummy atoms in both R1H and P2H):
        rxn1 = ARCReaction(r_species=[ARCSpecies(label='CtC[CH]CtC', smiles='C#C[CH]C#C'),
                                      ARCSpecies(label='CtCC[C]CtC', smiles='C#CC(C)C#C')],
                           p_species=[ARCSpecies(label='CtCCCtC', smiles='C#CCC#C'),
                                      ARCSpecies(label='CtC[C][C]CtC', smiles='C#C[C](C)C#C')])
        self.assertEqual(rxn1.family, 'H_Abstraction')
        heuristics_1 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn1],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=60,
                                         )
        heuristics_1.execute_incore()
        self.assertEqual(len(rxn1.ts_species.ts_guesses), 6)

        ch3 = ARCSpecies(label='CH3', smiles='[CH3]')
        cdcdc = ARCSpecies(label='C=C=C', smiles='C=C=C')
        ch4 = ARCSpecies(label='CH4', smiles='C')
        chdcdc = ARCSpecies(label='CH=C=C', smiles='[CH]=C=C')
        rxn1 = ARCReaction(r_species=[ch3, cdcdc], p_species=[ch4, chdcdc])
        self.assertEqual(rxn1.family, 'H_Abstraction')
        heuristics_1 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn1],
                                         testing=True,
                                         project='test',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                         dihedral_increment=120,
                                         )
        heuristics_1.execute_incore()
        self.assertEqual(len(rxn1.ts_species.ts_guesses), 12)

    def test_heuristics_for_carbonyl_based_hydrolysis(self):
        """
        Test heuristics for carbonyl-based hydrolysis: C2H4O2 + H2O <=> CH2O2 + CH4O.
        """
        rxn = ARCReaction(r_species=[self.methylformate, self.water],
                          p_species=[self.formicacid, self.methanol],
                          family='carbonyl_based_hydrolysis')
        adapter = HeuristicsAdapter(job_type='tsg',
                                    reactions=[rxn],
                                    testing=True,
                                    project='test',
                                    project_directory=os.path.join(self.scratch_dir, 'heuristics_carbonyl'))
        adapter.execute_incore()
        self.assertEqual(rxn.family, 'carbonyl_based_hydrolysis')
        self.assertTrue(rxn.ts_species.is_ts)
        self.assertEqual(rxn.ts_species.ts_guesses[0].initial_xyz['symbols'],
                         ('C', 'O', 'C', 'O', 'H', 'H', 'H', 'H', 'O', 'H', 'H'))
        self.assertEqual(len(rxn.ts_species.ts_guesses), 6)

    def test_heuristics_for_ether_hydrolysis(self):
        """
        Test heuristics for ether hydrolysis: C3H8O + H2O <=> C2H6O + CH4O.
        """
        rxn = ARCReaction(r_species=[self.allylmethylether, self.water],
                          p_species=[self.allylalcohol, self.methanol])
        adapter = HeuristicsAdapter(job_type='tsg',
                                    reactions=[rxn],
                                    testing=True,
                                    project='test',
                                    project_directory=os.path.join(self.scratch_dir, 'heuristics_ether'))
        adapter.execute_incore()
        self.assertEqual(rxn.family, 'ether_hydrolysis')
        self.assertTrue(rxn.ts_species.is_ts)
        self.assertEqual(rxn.ts_species.ts_guesses[0].initial_xyz['symbols'],
                         ('C', 'C', 'C', 'O', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'O', 'H', 'H'))
        self.assertEqual(len(rxn.ts_species.ts_guesses), 4)

    def test_heuristics_for_nitrile_hydrolysis(self):
        """
        Test heuristics for nitrile hydrolysis: N#CC(C#N) + H2O <=> N=C(O)C(C#N).
        """
        rxn = ARCReaction(r_species=[self.malononitrile, self.water],
                          p_species=[self.iminopropanoic_acid])
        adapter = HeuristicsAdapter(job_type='tsg',
                                    reactions=[rxn],
                                    testing=True,
                                    project='test',
                                    project_directory=os.path.join(self.scratch_dir, 'heuristics_nitrile'))
        adapter.execute_incore()
        self.assertEqual(rxn.family, 'nitrile_hydrolysis')
        self.assertTrue(rxn.ts_species.is_ts)
        self.assertEqual(rxn.ts_species.ts_guesses[0].initial_xyz['symbols'],
                         ('N', 'C', 'C', 'C', 'N', 'H', 'H', 'O', 'H', 'H'))

    def test_heuristics_for_nitrile_hydrolysis_of_a_linear_molecule(self):
        """
        Test heuristics for nitrile hydrolysis of HCN, a linear molecule: C#N + H2O <=> OC=N.

        Regression test for a real pilot failure. The dihedral that places the water O is referenced to
        H, N and C, which lie on one line, so the dihedral was undefined (0/0 = NaN), every optimizer
        failed, and add_atom_to_xyz_using_internal_coords() raised a bare KeyError: None.
        The geometries are the pilot's optimized ones.
        """
        hcn = ARCSpecies(label='HCN', smiles='C#N', xyz="""C      -0.00000000    0.00000000   -0.49913500
N       0.00000000   -0.00000000    0.65321600
H      -0.00000000   -0.00000000   -1.57770000""")
        water = ARCSpecies(label='H2O', smiles='O', xyz="""O      -0.00000000   -0.00000000    0.11908100
H      -0.00000000    0.75477000   -0.47632400
H      -0.00000000   -0.75477000   -0.47632400""")
        rxn = ARCReaction(r_species=[hcn, water], p_species=[ARCSpecies(label='HN_CHOH', smiles='OC=N')])
        self.assertEqual(rxn.family, 'nitrile_hydrolysis')
        xyzs, families, indices = hydrolysis(reaction=rxn)
        self.assertEqual(len(xyzs), 2)
        self.assertEqual(set(families), {'nitrile_hydrolysis'})
        for xyz in xyzs:
            self.assertEqual(xyz['symbols'], ('C', 'N', 'H', 'O', 'H', 'H'))
            self.assertAlmostEqual(calculate_distance(coords=xyz['coords'], atoms=[0, 3]), 1.8, delta=0.05)

    def test_heuristics_reports_a_hydrolysis_value_error(self):
        """A ValueError from the hydrolysis builder is logged with its reason instead of being dropped silently."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='nitrile', smiles='CC#N', xyz=self.acetonitrile.get_xyz()),
                                     ARCSpecies(label='H2O', smiles='O', xyz=self.water.get_xyz())],
                          p_species=[ARCSpecies(label='acid', smiles='CC(O)=N', xyz=self.imidic_acid.get_xyz())])
        adapter = HeuristicsAdapter(job_type='tsg',
                                    reactions=[rxn],
                                    testing=True,
                                    project='test',
                                    project_directory=os.path.join(self.scratch_dir, 'heuristics_nitrile'))
        with patch('arc.job.adapters.ts.heuristics.hydrolysis',
                   side_effect=ValueError('Could not add a O atom: no optimizer produced a candidate.')), \
                self.assertLogs('arc', level='WARNING') as captured:
            adapter.execute_incore()
        self.assertTrue(any(rxn.label in record.getMessage() and 'no optimizer produced a candidate' in record.getMessage()
                            for record in captured.records))
        self.assertEqual(rxn.ts_species.ts_guesses, [])

    def test_heuristics_for_nitrile_hydrolysis_with_a_linear_substituent(self):
        """
        Test heuristics for nitrile hydrolysis of acetonitrile: CC#N + H2O <=> CC(O)=N.

        The CH3, C and N reference atoms of the O placement are collinear, so the dihedral is taken against
        the nearest off-axis atom, an H, rather than against floating-point noise: the guesses are reproducible
        and their dihedral against that H is the template value.
        """
        def run() -> list[dict]:
            """Generate the TS guesses."""
            rxn = ARCReaction(r_species=[ARCSpecies(label='nitrile', smiles='CC#N', xyz=self.acetonitrile.get_xyz()),
                                         ARCSpecies(label='H2O', smiles='O', xyz=self.water.get_xyz())],
                              p_species=[ARCSpecies(label='acid', smiles='CC(O)=N', xyz=self.imidic_acid.get_xyz())])
            self.assertEqual(rxn.family, 'nitrile_hydrolysis')
            return hydrolysis(reaction=rxn)[0]

        xyzs_1, xyzs_2 = run(), run()
        self.assertGreaterEqual(len(xyzs_1), 1)
        self.assertEqual(xyzs_1, xyzs_2)
        for xyz in xyzs_1:
            self.assertEqual(xyz['symbols'], ('C', 'C', 'N', 'H', 'H', 'H', 'O', 'H', 'H'))
            # a = the nitrile C (1), b = N (2), e = the methyl C (0), and the water O is atom 6. The three methyl H
            # atoms are equally near C0, so the reference is the lowest-index one, H3.
            dihedral = calculate_dihedral_angle(coords=xyz['coords'], torsion=[3, 2, 1, 6])
            self.assertAlmostEqual(abs((dihedral + 180) % 360 - 180), 174, delta=0.5)

    def test_keeping_atom_order_in_ts(self):
        """Test that the generated TS has the same atom order as in the reactants"""
        # reactant_reversed, products_reversed = False, False
        rxn_1 = ARCReaction(r_species=[ARCSpecies(label='C2H6', smiles='CC', xyz=self.c2h6_xyz),
                                       ARCSpecies(label='CCOOj', smiles='CCO[O]', xyz=self.ccooj_xyz)],
                            p_species=[ARCSpecies(label='C2H5', smiles='C[CH2]', xyz=self.c2h5_xyz),
                                       ARCSpecies(label='CCOOH', smiles='CCOO', xyz=self.ccooh_xyz)])
        self.assertIn(rxn_1.atom_map[0], [0, 1])
        self.assertIn(rxn_1.atom_map[1], [0, 1])
        for index in [2, 3, 4, 5, 6, 7]:
            self.assertIn(rxn_1.atom_map[index], [2, 3, 4, 5, 6, 16])
        self.assertEqual(rxn_1.atom_map[8:12], [7, 8, 9, 10])
        self.assertIn(tuple(rxn_1.atom_map[12:15]), itertools.permutations([13, 11, 12]))
        self.assertIn(rxn_1.atom_map[15:], [[14, 15], [15, 14]])
        heuristics_1 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn_1],
                                         testing=True,
                                         project='test_1',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics_1'),
                                         dihedral_increment=120,
                                         )
        heuristics_1.execute_incore()
        for tsg in rxn_1.ts_species.ts_guesses:
            self.assertEqual(tsg.initial_xyz['symbols'],
                             ('C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H'))

        # reactant_reversed, products_reversed = False, True
        rxn_2 = ARCReaction(r_species=[ARCSpecies(label='C2H6', smiles='CC', xyz=self.c2h6_xyz),
                                       ARCSpecies(label='CCOOj', smiles='CCO[O]', xyz=self.ccooj_xyz)],
                            p_species=[ARCSpecies(label='CCOOH', smiles='CCOO', xyz=self.ccooh_xyz),
                                       ARCSpecies(label='C2H5', smiles='C[CH2]', xyz=self.c2h5_xyz)])
        self.assertEqual(rxn_2.family, 'H_Abstraction')
        self.assertEqual(rxn_2.atom_map[:2], [11, 10])
        self.assertIn(tuple(rxn_2.atom_map[2:5]), itertools.permutations([9, 16, 15]))
        self.assertIn(tuple(rxn_2.atom_map[5:8]), itertools.permutations([12, 13, 14]))
        self.assertEqual(rxn_2.atom_map[8:12], [0, 1, 2, 3])
        self.assertIn(tuple(rxn_2.atom_map[12:15]), itertools.permutations([4, 5, 6]))
        self.assertIn(tuple(rxn_2.atom_map[15:]), itertools.permutations([7, 8]))
        heuristics_2 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn_2],
                                         testing=True,
                                         project='test_1',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics_1'),
                                         dihedral_increment=120,
                                         )
        heuristics_2.execute_incore()
        for tsg in rxn_2.ts_species.ts_guesses:
            self.assertEqual(tsg.initial_xyz['symbols'],
                             ('C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H'))

        # reactant_reversed, products_reversed = True, False
        rxn_3 = ARCReaction(r_species=[ARCSpecies(label='CCOOj', smiles='CCO[O]', xyz=self.ccooj_xyz),
                                       ARCSpecies(label='C2H6', smiles='CC', xyz=self.c2h6_xyz)],
                            p_species=[ARCSpecies(label='C2H5', smiles='C[CH2]', xyz=self.c2h5_xyz),
                                       ARCSpecies(label='CCOOH', smiles='CCOO', xyz=self.ccooh_xyz)])
        self.assertEqual(rxn_3.atom_map[:4], [7, 8, 9, 10])
        self.assertIn(tuple(rxn_3.atom_map[4:7]), itertools.permutations([11, 12, 13]))
        self.assertIn(tuple(rxn_3.atom_map[7:9]), itertools.permutations([14, 15]))
        self.assertEqual(rxn_3.atom_map[9:11], [1, 0])
        self.assertIn(tuple(rxn_3.atom_map[11:14]), itertools.permutations([16, 5, 6]))
        self.assertIn(tuple(rxn_3.atom_map[14:]), itertools.permutations([3, 4, 2]))

        heuristics_3 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn_3],
                                         testing=True,
                                         project='test_1',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics_1'),
                                         dihedral_increment=120,
                                         )
        heuristics_3.execute_incore()
        for tsg in rxn_3.ts_species.ts_guesses:
            self.assertEqual(tsg.initial_xyz['symbols'],
                             ('C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H'))

        # reactant_reversed, products_reversed = True, True
        rxn_4 = ARCReaction(r_species=[ARCSpecies(label='CCOOj', smiles='CCO[O]', xyz=self.ccooj_xyz),
                                       ARCSpecies(label='C2H6', smiles='CC', xyz=self.c2h6_xyz)],
                            p_species=[ARCSpecies(label='CCOOH', smiles='CCOO', xyz=self.ccooh_xyz),
                                       ARCSpecies(label='C2H5', smiles='C[CH2]', xyz=self.c2h5_xyz)])
        self.assertEqual(rxn_4.atom_map[:4], [0, 1, 2, 3])
        self.assertIn(tuple(rxn_4.atom_map[4:7]), itertools.permutations([4, 5, 6]))
        self.assertIn(tuple(rxn_4.atom_map[7:9]), itertools.permutations([7, 8]))
        self.assertEqual(rxn_4.atom_map[9:11], [11, 10])
        self.assertIn(tuple(rxn_4.atom_map[11:14]), itertools.permutations([9, 15, 16]))
        self.assertIn(tuple(rxn_4.atom_map[14:]), itertools.permutations([12, 13, 14]))
        heuristics_4 = HeuristicsAdapter(job_type='tsg',
                                         reactions=[rxn_4],
                                         testing=True,
                                         project='test_1',
                                         project_directory=os.path.join(self.scratch_dir, 'heuristics_1'),
                                         dihedral_increment=120,
                                         )
        heuristics_4.execute_incore()
        for tsg in rxn_4.ts_species.ts_guesses:
            self.assertEqual(tsg.initial_xyz['symbols'],
                             ('C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H'))

    def test_combine_coordinates_with_redundant_atoms(self):
        """
        Test the combine_coordinates_with_redundant_atoms() function.

        With O and C partners the reactive core takes the absolute distances; an explicit
        multiplicative stretch of 1.2 reproduces the geometry of the multiplicative-only builder.
        """
        expected_symbols = ('C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H', 'H', 'C', 'C', 'H', 'H', 'H', 'H', 'H')
        ts_xyz = combine_coordinates_with_redundant_atoms(
            xyz_1=self.ccooh_xyz,
            xyz_2=self.c2h6_xyz,
            mol_1=ARCSpecies(label='CCOOH', smiles='CCOO', xyz=self.ccooh_xyz).mol,
            mol_2=ARCSpecies(label='C2H6', smiles='CC', xyz=self.c2h6_xyz).mol,
            reactant_2=ARCSpecies(label='C2H5', smiles='C[CH2]', xyz=self.c2h5_xyz),
            h1=9,
            h2=5,
            c=2,
            d=0,
            a2=180,
            d2=None,
            d3=0,
            reactants_reversed=False,
        )
        self.assertEqual(ts_xyz['symbols'], expected_symbols)
        self.assert_h_abs_reactive_core(xyz=ts_xyz, a=3, h=9, b=11, a2=180.0, msg='CCOOH + C2H6, a2 = 180')

        ts_xyz_stretched = combine_coordinates_with_redundant_atoms(
            xyz_1=self.ccooh_xyz,
            xyz_2=self.c2h6_xyz,
            mol_1=ARCSpecies(label='CCOOH', smiles='CCOO', xyz=self.ccooh_xyz).mol,
            mol_2=ARCSpecies(label='C2H6', smiles='CC', xyz=self.c2h6_xyz).mol,
            reactant_2=ARCSpecies(label='C2H5', smiles='C[CH2]', xyz=self.c2h5_xyz),
            h1=9,
            h2=5,
            c=2,
            d=0,
            r1_stretch=1.2,
            r2_stretch=1.2,
            a2=180,
            d2=None,
            d3=0,
            reactants_reversed=False,
        )
        expected_xyz = {
            'symbols': ('C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H', 'H', 'C', 'C', 'H', 'H', 'H', 'H', 'H'),
            'isotopes': (12, 12, 16, 16, 1, 1, 1, 1, 1, 1, 12, 12, 1, 1, 1, 1, 1),
            'coords': ((1.5410341894056017, 0.03255278579527917, -2.1958803093604273),
                       (1.5410341894056017, 0.03255278579527917, -0.6811323321036524),
                       (0.3807836408624652, 0.7262089976674171, -0.22531436706462338),
                       (0.44725483370102004, 0.6862474252614342, 1.2285438144001),
                       (1.5410341894056017, 1.0573914061715723, -2.581594930574602),
                       (2.417813888620787, -0.491621171880301, -2.5862518253483486),
                       (0.6382978847026384, -0.45259259592322265, -2.5815563738259377),
                       (2.436246144172599, 0.5373544263141657, -0.30283384265673163),
                       (1.5201959575389625, -0.995008683824121, -0.3029562875823373),
                       (-0.5371462088963908, 0.07564215831498397, 1.3852370974886976),
                       (-2.2867840076236203, -0.9301984769015986, 0.23115065682441438),
                       (-1.6427630361819756, -0.6101509572468562, 1.5612250566727561),
                       (-3.208131363694941, -1.5016927398697992, 0.3778072894777962),
                       (-1.609416630920172, -1.5224707666144137, -0.3912654967124345),
                       (-2.5339216518555596, -0.010500763584261032, -0.3074446156924231),
                       (-1.3956300152903744, -1.5298551170593468, 2.099824519093628),
                       (-2.320130400140207, -0.017878639343882265, 2.183641197255159))}
        self.assertTrue(almost_equal_coords(ts_xyz_stretched, expected_xyz, rtol=1e-3, atol=1e-3))

        ts_xyz = combine_coordinates_with_redundant_atoms(xyz_1=self.ccooh_xyz,
                                                          xyz_2=self.c2h6_xyz,
                                                          mol_1=ARCSpecies(label='CCOOH', smiles='CCOO',
                                                                           xyz=self.ccooh_xyz).mol,
                                                          mol_2=ARCSpecies(label='C2H6', smiles='CC',
                                                                           xyz=self.c2h6_xyz).mol,
                                                          reactant_2=ARCSpecies(label='C2H5', smiles='C[CH2]',
                                                                                xyz=self.c2h5_xyz),
                                                          h1=9,
                                                          h2=5,
                                                          c=2,
                                                          d=0,
                                                          a2=150,
                                                          d2=30,
                                                          d3=120,
                                                          reactants_reversed=False,
                                                          )
        self.assertEqual(ts_xyz['symbols'], expected_symbols)
        self.assert_h_abs_reactive_core(xyz=ts_xyz, a=3, h=9, b=11, a2=150.0, msg='CCOOH + C2H6, a2 = 150')

        ts_xyz_stretched = combine_coordinates_with_redundant_atoms(xyz_1=self.ccooh_xyz,
                                                                    xyz_2=self.c2h6_xyz,
                                                                    mol_1=ARCSpecies(label='CCOOH', smiles='CCOO',
                                                                                     xyz=self.ccooh_xyz).mol,
                                                                    mol_2=ARCSpecies(label='C2H6', smiles='CC',
                                                                                     xyz=self.c2h6_xyz).mol,
                                                                    reactant_2=ARCSpecies(label='C2H5',
                                                                                          smiles='C[CH2]',
                                                                                          xyz=self.c2h5_xyz),
                                                                    h1=9,
                                                                    h2=5,
                                                                    c=2,
                                                                    d=0,
                                                                    r1_stretch=1.2,
                                                                    r2_stretch=1.2,
                                                                    a2=150,
                                                                    d2=30,
                                                                    d3=120,
                                                                    reactants_reversed=False,
                                                                    )
        expected_xyz = {
            'symbols': ('C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H', 'H', 'C', 'C', 'H', 'H', 'H', 'H', 'H'),
            'isotopes': (12, 12, 16, 16, 1, 1, 1, 1, 1, 1, 12, 12, 1, 1, 1, 1, 1),
            'coords': ((1.3718025969171979, 0.23742954398890095, -2.378138339962993),
                       (1.3718025969171979, 0.23742954398890095, -0.8633903627062183),
                       (0.21155204837406139, 0.9310857558610388, -0.4075723976671892),
                       (0.27802324121261623, 0.891124183455056, 1.0462857837975341),
                       (1.3718025969171979, 1.262268164365194, -2.763852961177168),
                       (2.2485822961323834, -0.28674441368667924, -2.7685098559509145),
                       (0.46906629221423457, -0.24771583772960085, -2.7638144044285036),
                       (2.2670145516841953, 0.7422311845077875, -0.4850918732592975),
                       (1.3509643650505587, -0.7901319256304993, -0.4852143181849031),
                       (-0.7063778013847946, 0.2805189165086057, 1.2029790668861318),
                       (-1.6675899857195289, -1.7647048216534997, 1.748867627178241),
                       (-1.5718122041529685, -0.6101944928182649, 0.7771558114650299),
                       (-2.3887853213596744, -2.5069659960925583, 1.3940149143273226),
                       (-1.9912618716664985, -1.4129403631715014, 2.7329982955164334),
                       (-0.6957522841048858, -2.2546439158856977, 1.860657306122405),
                       (-2.5436577650309165, -0.1202574787360858, 0.6653623387328302),
                       (-1.2481402862001663, -0.961958946530624, -0.20697484805157007))}
        self.assertTrue(almost_equal_coords(ts_xyz_stretched, expected_xyz, rtol=1e-3, atol=1e-3))

    def test_get_new_zmat2_map(self):
        """Test the get_new_zmat_2_map() function."""
        new_map = get_new_zmat_2_map(zmat_1=self.zmat_3,
                                     zmat_2=self.zmat_4,
                                     reactant_2=ARCSpecies(label='C2H5', smiles='C[CH2]', xyz=self.c2h5_xyz),
                                     reactants_reversed=False,
                                     )
        expected_new_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 'X10',
                            11: 12, 12: 11, 13: 16, 14: 17, 15: 14, 16: 15, 17: 13}
        self.assertEqual(new_map, expected_new_map)

        new_map = get_new_zmat_2_map(zmat_1=self.zmat_3,
                                     zmat_2=self.zmat_4,
                                     reactant_2=ARCSpecies(label='C2H5', smiles='C[CH2]', xyz=self.c2h5_xyz),
                                     reactants_reversed=True,
                                     )
        expected_new_map = {0: 7, 1: 8, 2: 9, 3: 10, 4: 11, 5: 12, 6: 13, 7: 14, 8: 15, 9: 16, 10: 'X17',
                            11: 1, 12: 0, 13: 5, 14: 6, 15: 3, 16: 4, 17: 2}
        self.assertEqual(new_map, expected_new_map)

        reactant_2 = ARCSpecies(label='CtC[CH]CtC', smiles='C#C[CH]C#C',
                                xyz={'symbols': ('C', 'C', 'C', 'C', 'C', 'H', 'H', 'H'),
                                     'isotopes': (12, 12, 12, 12, 12, 1, 1, 1),
                                     'coords': ((-2.291605883571667, -0.42331822283552906, -0.5890813676244919),
                                                (-1.2473364930399486, 0.10981539119094576, -0.33203134389873684),
                                                (-0.014210927595876454, 0.7422328036476595, -0.027581014832650772),
                                                (1.2434491739534939, 0.09321854939774785, -0.12912903785018146),
                                                (2.308402589136876, -0.453969497537813, -0.2143594496463511),
                                                (-3.216005202211226, -0.9003163297195633, -0.8182367178025766),
                                                (-0.03399884322236979, 1.7757469592667339, 0.2998700214665439),
                                                (3.251305586550735, -0.9434096534101759, -0.2914025307027816))})
        new_map = get_new_zmat_2_map(zmat_1=self.zmat_5,
                                     zmat_2=self.zmat_6,
                                     reactant_2=reactant_2,
                                     reactants_reversed=True,
                                     )
        # To determine if this test fails for atom-mapping related reasons, use the following xyz:
        # xyz_7 = {'coords': ((-0.11052302098955041, -0.5106945989206113, -2.3628726319919022),
        #     (-0.11052302098955041, -0.5106945989206113, -1.16140301180269),
        #     (-0.11052302098955023, -0.5106945989206112, 0.3150305498367847),
        #     (1.2448888490560643, -0.9827789526552368, 0.8404002762169092),
        #     (-0.4375559903969747, 0.8159552435098156, 0.8744100775429131),
        #     (-0.7036838926552011, 1.8955361195204183, 1.3296134184916002),
        #     (-0.11052302098955026, -0.5106945989206114, -3.4285156134952786),
        #     (-1.0248180325342278, -1.3649565013173555, 0.7257981498364177),
        #     (1.4854985838822663, -1.9838179319127962, 0.46442407690321375),
        #     (1.2491645770965545, -1.0250999599192192, 1.9356267705316639),
        #     (-0.939726019056252, 2.853070310535801, 1.733355993511537)),
        # 'isotopes': (12, 12, 12, 12, 12, 12, 1, 1, 1, 1, 1),
        # 'symbols': ('C', 'C', 'C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H')}
        # To generate a reaction, and check it's atom mapping!
        # Another mapping option to try is:
        # expected_new_map = {0: 12, 1: 13, 2: 'X24', 3: 14, 4: 15, 5: 16, 6: 'X25', 7: 17, 8: 'X26', 9: 18, 10: 19,
        #                     11: 20, 12: 21, 13: 22, 14: 'X27', 15: 23, 16: 'X28', 17: 2, 18: 3, 19: 1, 21: 4, 23: 0,
        #                     25: 7, 26: 6, 28: 5, 20: 'X8', 22: 'X9', 24: 'X10', 27: 'X11'}
        
        # Test isomorphism of the mapped reactant_2 part
        zmat_2_mod = remove_zmat_atom_0(self.zmat_6)
        zmat_2_mod['map'] = relocate_zmat_dummy_atoms_to_the_end(zmat_2_mod['map'])
        spc_from_zmat_2 = ARCSpecies(label='spc_from_zmat_2', xyz=zmat_2_mod, multiplicity=reactant_2.multiplicity,
                                     number_of_radicals=reactant_2.number_of_radicals, charge=reactant_2.charge)
        
        # Verify that all physical atom indices in new_map that came from zmat_2 correctly map to reactant_2
        # Atom indices in new_map are for the combined species.
        # Atoms 0-16 in self.zmat_5, atoms 1-12 in self.zmat_6 (13 atoms total, index 0 removed).
        # In get_new_zmat_2_map, zmat_2 atoms are mapped to indices in new_map.
        
        num_atoms_1 = len(self.zmat_5['symbols'])
        atom_map = dict()
        for i in range(1, len(self.zmat_6['symbols'])):
            if not isinstance(self.zmat_6['symbols'][i], str) or self.zmat_6['symbols'][i] != 'X':
                # This is a physical atom in zmat_2 (at index i)
                # Its index in the combined Z-Matrix is num_atoms_1 + i - 1
                combined_idx = num_atoms_1 + i - 1
                if combined_idx in new_map:
                    # new_map[combined_idx] is the index in reactant_2
                    # i-1 is the index in spc_from_zmat_2
                    atom_map[i-1] = new_map[combined_idx]

        # Verify the atom_map is a valid isomorphism
        self.assertTrue(check_isomorphism(spc_from_zmat_2.mol, reactant_2.mol, atom_map))

    def test_get_new_map_based_on_zmat_1(self):
        """Test the get_new_map_based_on_zmat_1() function."""
        new_map = get_new_map_based_on_zmat_1(zmat_1=self.zmat_1, zmat_2=self.zmat_2, reactants_reversed=False)
        self.assertEqual(new_map, {0: 0, 1: 1, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8, 7: 2, 8: 3, 9: 9})

        new_map = get_new_map_based_on_zmat_1(zmat_1=self.zmat_1, zmat_2=self.zmat_2, reactants_reversed=True)
        self.assertEqual(new_map, {0: 7, 1: 8, 2: 11, 3: 12, 4: 13, 5: 14, 6: 15, 7: 9, 8: 10, 9: 16})  # +7

        new_map = get_new_map_based_on_zmat_1(zmat_1=self.zmat_2, zmat_2=self.zmat_1, reactants_reversed=False)
        self.assertEqual(new_map, {0: 3, 1: 0, 2: 1, 3: 2, 4: 4, 5: 5, 6: 6, 7: 7})

        new_map = get_new_map_based_on_zmat_1(zmat_1=self.zmat_2, zmat_2=self.zmat_1, reactants_reversed=True)
        self.assertEqual(new_map, {0: 12, 1: 9, 2: 10, 3: 11, 4: 13, 5: 14, 6: 15, 7: 16})  # +9

        new_map = get_new_map_based_on_zmat_1(zmat_1=self.zmat_3, zmat_2=self.zmat_4, reactants_reversed=False)
        self.assertEqual(new_map, {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 'X10'})

        new_map = get_new_map_based_on_zmat_1(zmat_1=self.zmat_3, zmat_2=self.zmat_4, reactants_reversed=True)
        self.assertEqual(new_map, {0: 7, 1: 8, 2: 9, 3: 10, 4: 11, 5: 12, 6: 13, 7: 14, 8: 15, 9: 16, 10: 'X17'})  # +7

        new_map = get_new_map_based_on_zmat_1(zmat_1=self.zmat_4, zmat_2=self.zmat_3, reactants_reversed=False)
        self.assertEqual(new_map, {0: 2, 1: 0, 2: 1, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7})

        new_map = get_new_map_based_on_zmat_1(zmat_1=self.zmat_4, zmat_2=self.zmat_3, reactants_reversed=True)
        self.assertEqual(new_map, {0: 12, 1: 10, 2: 11, 3: 13, 4: 14, 5: 15, 6: 16, 7: 17})  # +10

        new_map = get_new_map_based_on_zmat_1(zmat_1=self.zmat_5, zmat_2=self.zmat_6, reactants_reversed=False)
        self.assertEqual(new_map, {0: 0, 1: 1, 2: 'X12', 3: 2, 4: 3, 5: 4, 6: 'X13', 7: 5, 8: 'X14', 9: 6, 10: 7, 11: 8,
                                   12: 9, 13: 10, 14: 'X15', 15: 11, 16: 'X16'})

        new_map = get_new_map_based_on_zmat_1(zmat_1=self.zmat_5, zmat_2=self.zmat_6, reactants_reversed=True)
        self.assertEqual(new_map, {0: 12, 1: 13, 2: 'X24', 3: 14, 4: 15, 5: 16, 6: 'X25', 7: 17, 8: 'X26', 9: 18,
                                   10: 19, 11: 20, 12: 21, 13: 22, 14: 'X27', 15: 23, 16: 'X28'})  # +12

        new_map = get_new_map_based_on_zmat_1(zmat_1=self.zmat_6, zmat_2=self.zmat_5, reactants_reversed=False)
        self.assertEqual(new_map, {0: 7, 1: 2, 2: 1, 3: 3, 4: 'X9', 5: 0, 6: 'X10', 7: 4, 8: 'X11', 9: 5, 10: 6,
                                   11: 'X12', 12: 8})

        new_map = get_new_map_based_on_zmat_1(zmat_1=self.zmat_6, zmat_2=self.zmat_5, reactants_reversed=True)
        self.assertEqual(new_map, {0: 23, 1: 18, 2: 17, 3: 19, 4: 'X25', 5: 16, 6: 'X26', 7: 20, 8: 'X27', 9: 21,
                                   10: 22, 11: 'X28', 12: 24})  # +16

    def test_generate_the_two_constrained_zmats_1(self):
        """Test the generate_the_two_constrained_zmats() function."""
        zmat_1, zmat_2 = generate_the_two_constrained_zmats(xyz_1=self.ccooh_xyz,
                                                            xyz_2=self.c2h6_xyz,
                                                            mol_1=ARCSpecies(label='CCOOH', smiles='CCOO',
                                                                             xyz=self.ccooh_xyz).mol,
                                                            mol_2=ARCSpecies(label='C2H6', smiles='CC',
                                                                             xyz=self.c2h6_xyz).mol,
                                                            h1=9,
                                                            h2=3,
                                                            a=3,
                                                            b=0,
                                                            c=2,
                                                            d=1,
                                                            )
        self.assertTrue(_compare_zmats(zmat_1, self.zmat_1, r_tol=0.01, a_tol=0.01, d_tol=0.01))
        self.assertTrue(_compare_zmats(zmat_2, self.zmat_2, r_tol=0.01, a_tol=0.01, d_tol=0.01))

        zmat_1, zmat_2 = generate_the_two_constrained_zmats(xyz_1=self.ch4_xyz,
                                                            xyz_2=self.h2_xyz,
                                                            mol_1=self.ch4_mol,
                                                            mol_2=self.h2_mol,
                                                            h1=2,
                                                            h2=0,
                                                            a=0,
                                                            b=1,
                                                            c=None,
                                                            d=None,
                                                            )
        expected_zmat_1 = {'symbols': ('H', 'H', 'H', 'C', 'H'),
                           'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),
                                      ('R_3_0', 'A_3_0_1', 'D_3_0_1_2'), ('R_4_3', 'A_4_3_0', 'D_4_3_0_2')),
                           'vars': {'R_1_0': 1.783554196357727, 'R_2_1': 1.783554196357727,
                                    'A_2_1_0': 59.999996185302734, 'R_3_0': 1.092199444770813,
                                    'A_3_0_1': 35.26438522338867, 'D_3_0_1_2': 324.7356118469746,
                                    'R_4_3': 1.0921993255615234, 'A_4_3_0': 109.47122192382812,
                                    'D_4_3_0_2': 120.00000068116007},
                           'map': {0: 1, 1: 3, 2: 4, 3: 0, 4: 2}}
        expected_zmat_2 = {'symbols': ('H', 'H'), 'coords': ((None, None, None), ('R_1_0', None, None)),  # R_1_0
                           'vars': {'R_1_0': 0.7473099866382779}, 'map': {0: 0, 1: 1}}
        self.assertTrue(_compare_zmats(zmat_1, expected_zmat_1, r_tol=0.01, a_tol=0.01, d_tol=0.01))
        self.assertTrue(_compare_zmats(zmat_2, expected_zmat_2, r_tol=0.01, a_tol=0.01, d_tol=0.01))

    def test_generate_the_two_constrained_zmats_2(self):
        zmat_1, zmat_2 = generate_the_two_constrained_zmats(xyz_1=self.n2h4_xyz,
                                                            xyz_2=self.nh3_xyz,
                                                            mol_1=self.n2h4_mol,
                                                            mol_2=self.nh3_mol,
                                                            h1=2,
                                                            h2=1,
                                                            a=0,
                                                            b=0,
                                                            c=1,
                                                            d=None,
                                                            )
        expected_zmat_1 = {'symbols': ('H', 'H', 'H', 'N', 'N', 'H'),
                           'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),  # A_2_1_0
                                      ('R_3_1', 'A_3_1_2', 'D_3_1_2_0'), ('R_4_3', 'A_4_3_1', 'D_4_3_1_0'),
                                      ('R_5_4', 'A_5_4_3', 'D_5_4_3_2')),
                           'vars': {'R_1_0': 2.5015993118286133, 'R_2_1': 1.6397618055343628,
                                    'A_2_1_0': 85.88031768798828, 'R_3_1': 1.023964524269104,
                                    'A_3_1_2': 36.857383728027344, 'D_3_1_2_0': 23.003053425503172,
                                    'R_4_3': 1.4346996545791626, 'A_4_3_1': 113.24586486816406,
                                    'D_4_3_1_0': 27.701374618632435, 'R_5_4': 1.0239644050598145,
                                    'A_5_4_3': 113.24588012695312, 'D_5_4_3_2': 284.3887426902492},
                           'map': {0: 3, 1: 4, 2: 5, 3: 1, 4: 0, 5: 2}}
        expected_zmat_2 = {'symbols': ('H', 'N', 'H', 'H'),
                           'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),  # R_1_0
                                      ('R_3_1', 'A_3_1_0', 'D_3_1_0_2')),
                           'vars': {'R_1_0': 1.0190000355938578, 'R_2_1': 1.0189999771005855,
                                    'A_2_1_0': 105.99799962283844, 'R_3_1': 1.0190000940871264,
                                    'A_3_1_0': 105.99799852287603, 'D_3_1_0_2': 112.36218461898632},
                           'map': {0: 1, 1: 0, 2: 2, 3: 3}}
        self.assertTrue(_compare_zmats(zmat_1, expected_zmat_1, r_tol=0.01, a_tol=0.01, d_tol=0.01))
        self.assertTrue(_compare_zmats(zmat_2, expected_zmat_2, r_tol=0.01, a_tol=0.01, d_tol=0.01))

    def test_generate_the_two_constrained_zmats_3(self):
        zmat_1, zmat_2 = generate_the_two_constrained_zmats(xyz_2=self.n2h4_xyz,
                                                            xyz_1=self.nh3_xyz,
                                                            mol_2=self.n2h4_mol,
                                                            mol_1=self.nh3_mol,
                                                            h2=2,
                                                            h1=1,
                                                            b=0,
                                                            a=0,
                                                            d=1,
                                                            c=None,
                                                            )
        expected_zmat_1 = {'symbols': ('H', 'H', 'N', 'H'),
                           'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_0', 'A_2_0_1', None),
                                      ('R_3_2', 'A_3_2_0', 'D_3_2_0_1')),
                           'vars': {'R_1_0': 1.627597689628601, 'R_2_0': 1.0189999341964722,
                                    'A_2_0_1': 37.0009880065918, 'R_3_2': 1.0190000534057617,  # R_3_2
                                    'A_3_2_0': 105.99800872802734, 'D_3_2_0_1': 112.36217876566015},
                           'map': {0: 2, 1: 3, 2: 0, 3: 1}}
        expected_zmat_2 = {'symbols': ('H', 'N', 'N', 'H', 'H', 'H'),
                           'coords': (
                               (None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),  # R_1_0, A_2_1_0
                               ('R_3_1', 'A_3_1_2', 'D_3_1_2_0'), ('R_4_2', 'A_4_2_1', 'D_4_2_1_3'),
                               ('R_5_2', 'A_5_2_1', 'D_5_2_1_4')),
                           'vars': {'R_1_0': 1.0239644050598145, 'R_2_1': 1.4346996545791626,
                                    'A_2_1_0': 113.24588012695312, 'R_3_1': 1.0248854160308838,
                                    'A_3_1_2': 111.58697509765625, 'D_3_1_2_0': 240.07077704046904,
                                    'R_4_2': 1.023964524269104, 'A_4_2_1': 113.24586486816406,
                                    'D_4_2_1_3': 284.3887260014507, 'R_5_2': 1.0248851776123047,
                                    'A_5_2_1': 111.58697509765625, 'D_5_2_1_4': 240.0707951638342},
                           'map': {0: 2, 1: 0, 2: 1, 3: 3, 4: 4, 5: 5}}
        self.assertTrue(_compare_zmats(zmat_1, expected_zmat_1, r_tol=0.01, a_tol=0.01, d_tol=0.01))
        self.assertTrue(_compare_zmats(zmat_2, expected_zmat_2, r_tol=0.01, a_tol=0.01, d_tol=0.01))

    def test_generate_the_two_constrained_zmats_4(self):
        zmat_1, zmat_2 = generate_the_two_constrained_zmats(xyz_1=self.ch3ch2oh.get_xyz(),
                                                            xyz_2=self.ch3ooh.get_xyz(),
                                                            mol_1=self.ch3ch2oh.mol,
                                                            mol_2=self.ch3ooh.mol,
                                                            h1=8,
                                                            a=2,
                                                            c=1,
                                                            h2=6,
                                                            b=2,
                                                            d=1,
                                                            )
        expected_zmat_1 = {'symbols': ('C', 'H', 'H', 'H', 'H', 'H', 'C', 'O', 'H'),
                           'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_0', 'A_2_0_1', None),
                                      ('R_3_0', 'A_3_0_1', 'D_3_0_1_2'), ('R_4_3', 'A_4_3_0', 'D_4_3_0_1'),
                                      ('R_5_4', 'A_5_4_3', 'D_5_4_3_0'), ('R_6_0', 'A_6_0_1', 'D_6_0_1_4'),
                                      ('R_7_6', 'A_7_6_0', 'D_7_6_0_5'), ('R_8_7', 'A_8_7_6', 'D_8_7_6_0')),  # A_8_7_6
                           'vars': {'R_1_0': 1.0950337648391724, 'R_2_0': 1.0935593843460083,
                                    'A_2_0_1': 108.8328628540039, 'R_3_0': 1.0950340032577515,
                                    'A_3_0_1': 106.87371826171875, 'D_3_0_1_2': 242.6215154409431,
                                    'R_4_3': 3.0681724548339844, 'A_4_3_0': 27.468975067138672,
                                    'D_4_3_0_1': 240.4633372341249, 'R_5_4': 1.7827603816986084,
                                    'A_5_4_3': 54.746910095214844, 'D_5_4_3_0': 219.39614758137319,
                                    'R_6_0': 1.5137276649475098, 'A_6_0_1': 110.6325912475586,
                                    'D_6_0_1_4': 24.509123650965563, 'R_7_6': 1.4197372198104858,
                                    'A_7_6_0': 109.0130386352539, 'D_7_6_0_5': 240.46405277770435,
                                    'R_8_7': 0.972385048866272, 'A_8_7_6': 107.0633544921875,
                                    'D_8_7_6_0': 179.99951584936258},
                           'map': {0: 0, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7, 6: 1, 7: 2, 8: 8}}
        expected_zmat_2 = {'symbols': ('H', 'O', 'C', 'O', 'H', 'H', 'H'),
                           'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),
                                      ('R_3_1', 'A_3_1_0', 'D_3_1_0_2'), ('R_4_2', 'A_4_2_3', 'D_4_2_3_1'),
                                      ('R_5_2', 'A_5_2_3', 'D_5_2_3_4'), ('R_6_2', 'A_6_2_3', 'D_6_2_3_5')),
                           'vars': {'R_1_0': 0.9741406440734863, 'R_2_1': 2.2916336059570312,
                                    'A_2_1_0': 111.40901184082031, 'R_3_1': 1.4557554721832275,
                                    'A_3_1_0': 96.30924987792969, 'D_3_1_0_2': 34.63115564274292,
                                    'R_4_2': 1.09382164478302, 'A_4_2_3': 110.0324935913086,
                                    'D_4_2_3_1': 60.84271231265853, 'R_5_2': 1.0938084125518799,
                                    'A_5_2_3': 110.03299713134766, 'D_5_2_3_4': 238.4134975536592,
                                    'R_6_2': 1.0928699970245361, 'A_6_2_3': 108.55512237548828,
                                    'D_6_2_3_5': 240.7911024479184}, 'map': {0: 6, 1: 2, 2: 0, 3: 1, 4: 3, 5: 4, 6: 5}}
        self.assertTrue(_compare_zmats(zmat_1, expected_zmat_1, r_tol=0.01, a_tol=0.01, d_tol=0.01))
        self.assertTrue(_compare_zmats(zmat_2, expected_zmat_2, r_tol=0.01, a_tol=0.01, d_tol=0.01))

    def test_generate_the_two_constrained_zmats_5(self):
        zmat_1, zmat_2 = generate_the_two_constrained_zmats(xyz_2=self.ch3ch2oh.get_xyz(),
                                                            xyz_1=self.ch3ooh.get_xyz(),
                                                            mol_2=self.ch3ch2oh.mol,
                                                            mol_1=self.ch3ooh.mol,
                                                            h2=8,
                                                            b=2,
                                                            d=1,
                                                            h1=6,
                                                            a=2,
                                                            c=1,
                                                            )
        expected_zmat_1 = {'symbols': ('C', 'H', 'H', 'H', 'O', 'O', 'H'),
                           'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_0', 'A_2_0_1', None),
                                      ('R_3_0', 'A_3_0_1', 'D_3_0_1_2'), ('R_4_0', 'A_4_0_1', 'D_4_0_1_3'),
                                      ('R_5_4', 'A_5_4_0', 'D_5_4_0_3'), ('R_6_5', 'A_6_5_4', 'D_6_5_4_0')),  # A_6_5_4
                           'vars': {'R_1_0': 1.09382164478302, 'R_2_0': 1.0938084125518799,
                                    'A_2_0_1': 110.18033599853516, 'R_3_0': 1.0928699970245361,
                                    'A_3_0_1': 109.0003662109375, 'D_3_0_1_2': 119.56910439183824,
                                    'R_4_0': 1.4223003387451172, 'A_4_0_1': 110.0324935913086,
                                    'D_4_0_1_3': 118.9322728845415, 'R_5_4': 1.4557554721832275,
                                    'A_5_4_0': 105.53988647460938, 'D_5_4_0_3': 180.04731322811497,
                                    'R_6_5': 0.9741406440734863, 'A_6_5_4': 96.30924987792969,
                                    'D_6_5_4_0': 242.22744613021646}, 'map': {0: 0, 1: 3, 2: 4, 3: 5, 4: 1, 5: 2, 6: 6}}
        expected_zmat_2 = {'symbols': ('H', 'O', 'C', 'C', 'H', 'H', 'H', 'H', 'H'),
                           'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),
                                      ('R_3_1', 'A_3_1_0', 'D_3_1_0_2'), ('R_4_2', 'A_4_2_3', 'D_4_2_3_1'),
                                      ('R_5_2', 'A_5_2_3', 'D_5_2_3_4'), ('R_6_2', 'A_6_2_3', 'D_6_2_3_5'),
                                      ('R_7_3', 'A_7_3_2', 'D_7_3_2_6'), ('R_8_3', 'A_8_3_2', 'D_8_3_2_7')),
                           'vars': {'R_1_0': 0.972385048866272, 'R_2_1': 2.3889963626861572,
                                    'A_2_1_0': 143.86575317382812, 'R_3_1': 1.4197372198104858,
                                    'A_3_1_0': 107.0633544921875, 'D_3_1_0_2': 359.99950824713164,
                                    'R_4_2': 1.0950337648391724, 'A_4_2_3': 110.6325912475586,
                                    'D_4_2_3_1': 59.12026293645304, 'R_5_2': 1.0935593843460083,
                                    'A_5_2_3': 110.9225845336914, 'D_5_2_3_4': 120.87939658650379,
                                    'R_6_2': 1.0950340032577515, 'A_6_2_3': 110.63255310058594,
                                    'D_6_2_3_5': 120.87939551565508, 'R_7_3': 1.0941026210784912,
                                    'A_7_3_2': 110.54409790039062, 'D_7_3_2_6': 181.34310124526942,
                                    'R_8_3': 1.094102382659912, 'A_8_3_2': 110.54409790039062,
                                    'D_8_3_2_7': 239.07189759901027},
                           'map': {0: 8, 1: 2, 2: 0, 3: 1, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7}}
        self.assertTrue(_compare_zmats(zmat_1, expected_zmat_1, r_tol=0.01, a_tol=0.01, d_tol=0.01))
        self.assertTrue(_compare_zmats(zmat_2, expected_zmat_2, r_tol=0.01, a_tol=0.01, d_tol=0.01))

    def test_generate_the_two_constrained_zmats_6(self):
        zmat_1, zmat_2 = generate_the_two_constrained_zmats(xyz_1=self.ch3ch2oh.get_xyz(),
                                                            xyz_2=self.ch3ooh.get_xyz(),
                                                            mol_1=self.ch3ch2oh.mol,
                                                            mol_2=self.ch3ooh.mol,
                                                            h1=7,
                                                            a=4,
                                                            c=2,
                                                            h2=3,
                                                            b=0,
                                                            d=1,
                                                            )
        expected_zmat_1 = {'symbols': ('O', 'H', 'C', 'C', 'H', 'H', 'H', 'H', 'H'),
                           'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),
                                      ('R_3_2', 'A_3_2_1', 'D_3_2_1_0'), ('R_4_2', 'A_4_2_3', 'D_4_2_3_1'),
                                      ('R_5_2', 'A_5_2_3', 'D_5_2_3_4'), ('R_6_3', 'A_6_3_2', 'D_6_3_2_5'),
                                      ('R_7_0', 'A_7_0_3', 'D_7_0_3_2'), ('R_8_1', 'A_8_1_0', 'D_8_1_0_3')),
                           'vars': {'R_1_0': 3.344974994659424, 'R_2_1': 1.0935593843460083,
                                    'A_2_1_0': 24.11415672302246, 'R_3_2': 1.5137276649475098,
                                    'A_3_2_1': 110.9225845336914, 'D_3_2_1_0': 359.99966761000894,
                                    'R_4_2': 1.0950337648391724, 'A_4_2_3': 110.6325912475586,
                                    'D_4_2_3_1': 239.12060339004628, 'R_5_2': 1.0950340032577515,
                                    'A_5_2_3': 110.63255310058594, 'D_5_2_3_4': 241.75879172737805,
                                    'R_6_3': 1.0941026210784912, 'A_6_3_2': 110.54409790039062,
                                    'D_6_3_2_5': 181.34310124526942, 'R_7_0': 0.972385048866272,
                                    'A_7_0_3': 107.0633544921875, 'D_7_0_3_2': 179.99951584936258,
                                    'R_8_1': 2.509397506713867, 'A_8_1_0': 37.757564544677734,
                                    'D_8_1_0_3': 35.458506109251914},
                           'map': {0: 2, 1: 4, 2: 0, 3: 1, 4: 3, 5: 5, 6: 6, 7: 8, 8: 7}}
        expected_zmat_2 = {'symbols': ('H', 'C', 'O', 'O', 'H', 'H', 'H'),
                           'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),
                                      ('R_3_2', 'A_3_2_1', 'D_3_2_1_0'), ('R_4_1', 'A_4_1_2', 'D_4_1_2_3'),
                                      ('R_5_1', 'A_5_1_2', 'D_5_1_2_4'), ('R_6_3', 'A_6_3_2', 'D_6_3_2_1')),
                           'vars': {'R_1_0': 1.09382164478302, 'R_2_1': 1.4223003387451172,
                                    'A_2_1_0': 110.0324935913086, 'R_3_2': 1.4557554721832275,
                                    'A_3_2_1': 105.53988647460938, 'D_3_2_1_0': 60.84271231265853,
                                    'R_4_1': 1.0938084125518799, 'A_4_1_2': 110.03299713134766,
                                    'D_4_1_2_3': 299.2562112207745, 'R_5_1': 1.0928699970245361,
                                    'A_5_1_2': 108.55512237548828, 'D_5_1_2_4': 240.7911024479184,
                                    'R_6_3': 0.9741406440734863, 'A_6_3_2': 96.30924987792969,
                                    'D_6_3_2_1': 242.22744613021646}, 'map': {0: 3, 1: 0, 2: 1, 3: 2, 4: 4, 5: 5, 6: 6}}
        self.assertTrue(_compare_zmats(zmat_1, expected_zmat_1, r_tol=0.01, a_tol=0.01, d_tol=0.01))
        self.assertTrue(_compare_zmats(zmat_2, expected_zmat_2, r_tol=0.01, a_tol=0.01, d_tol=0.01))

    def test_stretch_zmat_bond(self):
        """Test the stretch_zmat_bond function."""
        zmat2_copy = copy.deepcopy(self.zmat_2)
        stretch_zmat_bond(zmat=zmat2_copy, indices=(1, 0), stretch=1.5)
        self.assertEqual(zmat2_copy['vars']['R_2_1'], self.zmat_2['vars']['R_2_1'] * 1.5)

    def test_determine_glue_params(self):
        """Test the determine_glue_params() function."""
        zmat_0 = {'symbols': ('O', 'H'), 'coords': ((None, None, None), ('R_1_0', None, None)),
                  'vars': {'R_1_0': 1.1644188088546794}, 'map': {0: 0, 1: 1}}
        param_a2, param_d2, param_d3 = determine_glue_params(zmat=zmat_0,
                                                             add_dummy=False,
                                                             h1=0,
                                                             a=1,
                                                             c=None,
                                                             d=None,
                                                             )
        self.assertEqual(param_a2, 'A_2_0_1')  # B-H-A
        self.assertEqual(param_d2, None)  # B-H-A-C
        self.assertEqual(param_d3, None)  # D-B-H-A

        # None linear
        zmat_1 = {'symbols': ('H', 'N', 'C', 'H', 'H', 'H', 'H'),
                  'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),
                             ('R_3_2', 'A_3_2_1', 'D_3_2_1_0'), ('R_4_2', 'A_4_2_1', 'D_4_2_1_3'),
                             ('R_5_2', 'A_5_2_1', 'D_5_2_1_4'), ('R_6_1', 'A_6_1_2', 'D_6_1_2_5')),
                  'vars': {'R_1_0': 1.019169359544101, 'R_2_1': 1.451965854148702, 'A_2_1_0': 109.41187480598941,
                           'R_3_2': 1.0935188594180785, 'A_3_2_1': 110.20496026605478,
                           'D_3_2_1_0': 60.83821034525936, 'R_4_2': 1.0935188594180785,
                           'A_4_2_1': 110.20495933616156, 'D_4_2_1_3': 240.4644263689792,
                           'R_5_2': 1.0936965384360282, 'A_5_2_1': 110.59878027260544,
                           'D_5_2_1_4': 239.76779188408136, 'R_6_1': 1.0191693010605467,
                           'A_6_1_2': 109.41187816450345, 'D_6_1_2_5': 65.17113681053117},
                  'map': {0: 5, 1: 1, 2: 0, 3: 2, 4: 3, 5: 4, 6: 6}}
        param_a2, param_d2, param_d3 = determine_glue_params(zmat=zmat_1,
                                                             add_dummy=False,
                                                             h1=5,
                                                             a=1,
                                                             c=0,
                                                             d=1,
                                                             )
        self.assertEqual(param_a2, 'A_7_0_1')  # B-H-A
        self.assertEqual(param_d2, 'D_7_0_1_2')  # B-H-A-C
        self.assertEqual(param_d3, 'D_8_7_0_1')  # D-B-H-A

        # Linear
        param_a2, param_d2, param_d3 = determine_glue_params(zmat=zmat_1,
                                                             add_dummy=True,
                                                             h1=5,
                                                             a=1,
                                                             c=0,
                                                             d=1,
                                                             )
        self.assertEqual(param_a2, 'A_8_0_1')  # B-H-A
        self.assertEqual(param_d2, 'D_8_0_7_1')  # B-H-X-A
        self.assertEqual(param_d3, 'D_9_8_1_2')  # D-B-A-C/X

        zmat_1_copy = copy.deepcopy(self.zmat_1)
        param_a2, param_d2, param_d3 = determine_glue_params(zmat=zmat_1_copy,
                                                             add_dummy=True,
                                                             h1=9,
                                                             a=3,
                                                             c=2,
                                                             d=0,
                                                             )
        self.assertEqual(param_a2, 'A_11_9_8')
        self.assertEqual(param_d2, 'D_11_9_10_8')
        self.assertEqual(param_d3, 'D_12_11_8_7')
        self.assertEqual(zmat_1_copy['symbols'][-1], 'X')
        self.assertEqual(zmat_1_copy['coords'][-1], ('RX_10_9', 'AX_10_9_8', 'DX_10_9_8_7'))
        self.assertEqual(zmat_1_copy['vars']['RX_10_9'], 1.0)
        self.assertEqual(zmat_1_copy['vars']['AX_10_9_8'], 90)
        self.assertEqual(zmat_1_copy['vars']['DX_10_9_8_7'], 0)
        self.assertEqual(zmat_1_copy['map'][10], 'X10')
        expected_xyz_1 = {'symbols': ('C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H', 'H', 'X'),
                          'isotopes': (12, 12, 16, 16, 1, 1, 1, 1, 1, 1, None),
                          'coords': ((0.5984683885502095, -0.3414997156337019, -1.784376056988566),
                                     (0.5984683885502095, -0.3414997156337019, -0.26962807973179115),
                                     (-0.561782159992927, 0.352156496238436, 0.1861898853072379),
                                     (-0.4953109671543722, 0.3121949238324531, 1.6400480667719612),
                                     (0.5984683885502095, 0.6833389047425913, -2.170090678202741),
                                     (1.4752480877653946, -0.865673673309282, -2.174747572976487),
                                     (-0.30426791615275384, -0.8266450973522037, -2.170052121454076),
                                     (1.493680343317207, 0.16330192488518464, 0.10867040971512965),
                                     (0.5776301566835702, -1.369061185253102, 0.108547964789524),
                                     (-1.315645169318881, -0.19664279862292228, 1.770625802679126),
                                     (-1.4545596701784862, -0.22670306931712683, 0.7807777630403547))}
        self.assertTrue(almost_equal_coords(zmat_to_xyz(zmat_1_copy, keep_dummy=True), expected_xyz_1))

        zmat_2 = {'symbols': ('C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                  'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),
                             ('R_3_1', 'A_3_1_2', 'D_3_1_2_0'), ('R_4_1', 'A_4_1_2', 'D_4_1_2_3'),
                             ('R_5_2', 'A_5_2_1', 'D_5_2_1_4'), ('R_6_0', 'A_6_0_1', 'D_6_0_1_2'),
                             ('R_7_2', 'A_7_2_1', 'D_7_2_1_6'), ('R_8_2', 'A_8_2_1', 'D_8_2_1_7'),
                             ('R_9_0', 'A_9_0_1', 'D_9_0_1_2'), ('R_10_0', 'A_10_0_1', 'D_10_0_1_2')),
                  'vars': {'R_1_0': 1.538597152766632, 'R_2_1': 1.538597152766632, 'A_2_1_0': 112.21956716174662,
                           'R_3_1': 1.1067875520527994, 'A_3_1_2': 109.48164208764113, 'D_3_1_2_0': 121.77882792718154,
                           'R_4_1': 1.1067875520527994, 'A_4_1_2': 109.48164208764113, 'D_4_1_2_3': 116.44234414563692,
                           'R_5_2': 1.325576275438579, 'A_5_2_1': 111.50202139070583, 'D_5_2_1_4': 58.22117207281846,
                           'R_6_0': 1.1046468961988158, 'A_6_0_1': 111.50202139070583, 'D_6_0_1_2': 180.0,
                           'R_7_2': 1.1059615583516615, 'A_7_2_1': 110.8283376252455, 'D_7_2_1_6': 300.2088700889345,
                           'R_8_2': 1.1059615583516615, 'A_8_2_1': 110.8283376252455, 'D_8_2_1_7': 119.58225745206313,
                           'R_9_0': 1.1059615583516615, 'A_9_0_1': 110.8283376252455, 'D_9_0_1_2': 300.2088700889345,
                           'R_10_0': 1.1059615583516615, 'A_10_0_1': 110.8283376252455,
                           'D_10_0_1_2': 59.79112991106552},
                  'map': {0: 2, 1: 0, 2: 1, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10}}
        param_a2, param_d2, param_d3 = determine_glue_params(zmat=zmat_2,
                                                             add_dummy=False,
                                                             h1=1,
                                                             a=5,
                                                             c=0,
                                                             d=1,
                                                             )
        self.assertEqual(param_a2, 'A_11_2_5')
        self.assertEqual(param_d2, 'D_11_2_5_1')
        self.assertEqual(param_d3, 'D_12_11_2_5')

    def test_get_modified_params_from_zmat_2(self):
        """Test the get_modified_params_from_zmat_2() function."""
        zmat_1 = {'symbols': ('C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'X'),
                  'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_0', 'A_2_0_1', None),
                             ('R_3_0', 'A_3_0_1', 'D_3_0_1_2'), ('R_4_1', 'A_4_1_0', 'D_4_1_0_3'),
                             ('R_5_1', 'A_5_1_0', 'D_5_1_0_4'), ('R_6_1', 'A_6_1_0', 'D_6_1_0_5'),
                             ('R_7_0', 'A_7_0_1', 'D_7_0_1_6'), ('RX_8_7', 'AX_8_7_0', 'DX_8_7_0_1')),
                  'vars': {'R_1_0': 1.5120487296562577, 'R_2_0': 1.0940775789443724, 'A_2_0_1': 110.56801921096591,
                           'R_3_0': 1.0940817193677925, 'A_3_0_1': 110.56754686774481, 'D_3_0_1_2': 119.99910067703652,
                           'R_4_1': 1.0940725668318991, 'A_4_1_0': 110.56890700195424, 'D_4_1_0_3': 59.99971758419434,
                           'R_5_1': 1.0940840619688397, 'A_5_1_0': 110.56790845138725, 'D_5_1_0_4': 239.99905123159166,
                           'R_6_1': 1.0940817193677925, 'A_6_1_0': 110.56754686774481, 'D_6_1_0_5': 240.00122783407815,
                           'R_7_0': 1.3128870801982788, 'A_7_0_1': 110.56890700195424, 'D_7_0_1_6': 300.00028241580566,
                           'RX_8_7': 1.0, 'AX_8_7_0': 90.0, 'DX_8_7_0_1': 0},
                  'map': {0: 0, 1: 1, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 2, 8: 'X8'}}
        zmat_2 = {'symbols': ('H', 'O', 'O', 'C', 'C', 'H', 'H', 'H', 'H', 'H'),
                  'coords': ((None, None, None), ('R_1_0', None, None), ('R_2_1', 'A_2_1_0', None),
                             ('R_3_2', 'A_3_2_1', 'D_3_2_1_0'), ('R_4_3', 'A_4_3_2', 'D_4_3_2_1'),
                             ('R_5_4', 'A_5_4_3', 'D_5_4_3_2'), ('R_6_4', 'A_6_4_3', 'D_6_4_3_5'),
                             ('R_7_4', 'A_7_4_3', 'D_7_4_3_6'), ('R_8_3', 'A_8_3_4', 'D_8_3_4_7'),
                             ('R_9_3', 'A_9_3_4', 'D_9_3_4_8')),
                  'vars': {'R_1_0': 1.1689469645782498, 'R_2_1': 1.4559254886404387, 'A_2_1_0': 96.30065819269021,
                           'R_3_2': 1.4265728986680748, 'A_3_2_1': 105.58023544826183, 'D_3_2_1_0': 242.3527063196313,
                           'R_4_3': 1.5147479951212197, 'A_4_3_2': 108.63387152978416, 'D_4_3_2_1': 179.9922243050821,
                           'R_5_4': 1.0950205915944824, 'A_5_4_3': 110.62463321031589, 'D_5_4_3_2': 59.1268942923763,
                           'R_6_4': 1.093567969297245, 'A_6_4_3': 110.91425998596507, 'D_6_4_3_5': 120.87266977773987,
                           'R_7_4': 1.0950091062890002, 'A_7_4_3': 110.62270362433773, 'D_7_4_3_6': 120.87301274044218,
                           'R_8_3': 1.0951433842986755, 'A_8_3_4': 110.20822115119915, 'D_8_3_4_7': 181.16392677464265,
                           'R_9_3': 1.0951410439636102, 'A_9_3_4': 110.20143800025897, 'D_9_3_4_8': 239.4199964284852},
                  'map': {0: 9, 1: 3, 2: 2, 3: 1, 4: 0, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8}}
        new_symbols, new_coords, new_vars, new_map = \
            get_modified_params_from_zmat_2(zmat_1=zmat_1,
                                            zmat_2=zmat_2,
                                            reactant_2=ARCSpecies(label='CCOOj', smiles='CCO[O]', xyz=self.ccooj_xyz),
                                            add_dummy=True,
                                            glue_params=('A_9_7_8', 'D_9_7_8_0', 'D_10_9_7_0'),
                                            h1=2,
                                            a=0,
                                            c=1,
                                            a2=150,
                                            d2=0,
                                            d3=120,
                                            )
        expected_new_symbols = (
            'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'X', 'O', 'O', 'C', 'C', 'H', 'H', 'H', 'H', 'H')
        expected_new_coords = (
            (None, None, None), ('R_1_0', None, None), ('R_2_0', 'A_2_0_1', None), ('R_3_0', 'A_3_0_1', 'D_3_0_1_2'),
            ('R_4_1', 'A_4_1_0', 'D_4_1_0_3'), ('R_5_1', 'A_5_1_0', 'D_5_1_0_4'), ('R_6_1', 'A_6_1_0', 'D_6_1_0_5'),
            ('R_7_0', 'A_7_0_1', 'D_7_0_1_6'), ('RX_8_7', 'AX_8_7_0', 'DX_8_7_0_1'), ('R_9_2', 'A_9_7_8', 'D_9_7_8_0'),
            ('R_10_9', 'A_10_9_0', 'D_10_9_7_0'), ('R_11_10', 'A_11_10_9', 'D_11_10_9_8'),
            ('R_12_11', 'A_12_11_10', 'D_12_11_10_9'), ('R_13_12', 'A_13_12_11', 'D_13_12_11_10'),
            ('R_14_12', 'A_14_12_11', 'D_14_12_11_13'), ('R_15_12', 'A_15_12_11', 'D_15_12_11_14'),
            ('R_16_11', 'A_16_11_12', 'D_16_11_12_15'), ('R_17_11', 'A_17_11_12', 'D_17_11_12_16'))
        expected_new_vars = {
            'R_1_0': 1.5120487296562577, 'R_2_0': 1.0940775789443724, 'A_2_0_1': 110.56801921096591,
            'R_3_0': 1.0940817193677925, 'A_3_0_1': 110.56754686774481, 'D_3_0_1_2': 119.99910067703652,
            'R_4_1': 1.0940725668318991, 'A_4_1_0': 110.56890700195424, 'D_4_1_0_3': 59.99971758419434,
            'R_5_1': 1.0940840619688397, 'A_5_1_0': 110.56790845138725, 'D_5_1_0_4': 239.99905123159166,
            'R_6_1': 1.0940817193677925, 'A_6_1_0': 110.56754686774481, 'D_6_1_0_5': 240.00122783407815,
            'R_7_0': 1.3128870801982788, 'A_7_0_1': 110.56890700195424, 'D_7_0_1_6': 300.00028241580566, 'RX_8_7': 1.0,
            'AX_8_7_0': 90.0, 'DX_8_7_0_1': 0, 'R_9_2': 1.1689469645782498, 'A_9_7_8': 240, 'D_9_7_8_0': 0,
            'R_10_9': 1.4559254886404387, 'A_10_9_0': 96.30065819269021, 'D_10_9_7_0': 120,
            'R_11_10': 1.4265728986680748, 'A_11_10_9': 105.58023544826183, 'D_11_10_9_8': 242.3527063196313,
            'R_12_11': 1.5147479951212197, 'A_12_11_10': 108.63387152978416, 'D_12_11_10_9': 179.9922243050821,
            'R_13_12': 1.0950205915944824, 'A_13_12_11': 110.62463321031589, 'D_13_12_11_10': 59.1268942923763,
            'R_14_12': 1.093567969297245, 'A_14_12_11': 110.91425998596507, 'D_14_12_11_13': 120.87266977773987,
            'R_15_12': 1.0950091062890002, 'A_15_12_11': 110.62270362433773, 'D_15_12_11_14': 120.87301274044218,
            'R_16_11': 1.0951433842986755, 'A_16_11_12': 110.20822115119915, 'D_16_11_12_15': 181.16392677464265,
            'R_17_11': 1.0951410439636102, 'A_17_11_12': 110.20143800025897, 'D_17_11_12_16': 239.4199964284852}
        expected_new_map = {0: 0, 1: 1, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 2, 8: 'X8', 9: 12,
                            10: 11, 11: 10, 12: 9, 13: 14, 14: 15, 15: 13, 16: 16, 17: 17}
        self.assertTrue(_compare_zmats({'symbols': new_symbols, 'coords': new_coords, 'vars': new_vars, 'map': new_map},
                                       {'symbols': expected_new_symbols, 'coords': expected_new_coords,
                                        'vars': expected_new_vars, 'map': expected_new_map},
                                       r_tol=0.01, a_tol=0.01, d_tol=0.01))

    def test_find_distant_neighbor(self):
        """Test the find_distant_neighbor() function."""
        xyz_1 = {'symbols': ('S', 'O', 'O', 'N', 'C', 'H', 'H', 'H', 'H', 'H'),
                 'isotopes': (32, 16, 16, 14, 12, 1, 1, 1, 1, 1),
                 'coords': ((-0.06618943, -0.12360663, -0.07631983),
                            (-0.79539707, 0.86755487, 1.02675668),
                            (-0.68919931, 0.25421823, -1.34830853),
                            (0.01546439, -1.54297548, 0.44580391),
                            (1.59721519, 0.47861334, 0.00711),
                            (1.94428095, 0.40772394, 1.03719428),
                            (2.20318015, -0.14715186, -0.64755729),
                            (1.59252246, 1.5117895, -0.33908352),
                            (-0.8785689, -2.02453514, 0.38494433),
                            (-1.34135876, 1.49608206, 0.53295071))}
        mol_1 = ARCSpecies(label='CS(=O)(O)[NH]', xyz=xyz_1).mol
        self.assertEqual(find_distant_neighbor(mol=mol_1, start=8), 0)
        self.assertEqual(find_distant_neighbor(mol=mol_1, start=9), 0)
        self.assertEqual(find_distant_neighbor(mol=mol_1, start=5), 0)
        self.assertIn(find_distant_neighbor(mol=mol_1, start=2), [1, 3, 4])
        self.assertIn(find_distant_neighbor(mol=mol_1, start=4), [1, 2, 3])
        self.assertIn(find_distant_neighbor(mol=mol_1, start=3), [1, 2, 4])
        self.assertIn(find_distant_neighbor(mol=mol_1, start=0), [5, 6, 7, 8, 9])

        xyz_2 = {'symbols': ('S', 'H', 'O', 'N', 'C', 'H', 'H', 'H', 'H'),
                 'isotopes': (32, 1, 16, 14, 12, 1, 1, 1, 1),
                 'coords': ((-0.06618943, -0.12360663, -0.07631983),
                            (-0.79539707, 0.86755487, 1.02675668),
                            (-0.68919931, 0.25421823, -1.34830853),
                            (0.01546439, -1.54297548, 0.44580391),
                            (1.59721519, 0.47861334, 0.00711),
                            (1.94428095, 0.40772394, 1.03719428),
                            (2.20318015, -0.14715186, -0.64755729),
                            (1.59252246, 1.5117895, -0.33908352),
                            (-0.8785689, -2.02453514, 0.38494433))}
        mol_2 = ARCSpecies(label='C[SH](=O)[NH]', xyz=xyz_2).mol
        self.assertEqual(find_distant_neighbor(mol=mol_2, start=8), 0)
        self.assertEqual(find_distant_neighbor(mol=mol_2, start=5), 0)
        self.assertIn(find_distant_neighbor(mol=mol_2, start=2), [3, 4])
        self.assertIn(find_distant_neighbor(mol=mol_2, start=4), [2, 3])
        self.assertIn(find_distant_neighbor(mol=mol_2, start=3), [2, 4])
        self.assertIn(find_distant_neighbor(mol=mol_2, start=0), [5, 6, 7, 8])

        xyz_3 = """C                 -2.27234259   -0.78101274   -0.00989219
                   H                 -1.94047502   -1.78971513   -0.14135849
                   H                 -1.87026865   -0.16873290   -0.78986011
                   H                 -3.34123881   -0.74952096   -0.04689398
                   C                 -1.79025824   -0.25578524    1.35514655
                   H                 -2.12212581    0.75291715    1.48661285
                   H                 -2.19233218   -0.86806508    2.13511447
                   N                 -0.32177464   -0.29904964    1.40598078
                   H                  0.05399540    0.27317450    0.67703880
                   H                 -0.00873286    0.04200717    2.29236958"""
        mol_3 = ARCSpecies(label='EA', smiles='NCC', xyz=xyz_3).mol
        self.assertEqual(find_distant_neighbor(mol=mol_3, start=9), 4)
        self.assertEqual(find_distant_neighbor(mol=mol_3, start=8), 4)
        self.assertIn(find_distant_neighbor(mol=mol_3, start=5), [0, 7])
        self.assertIn(find_distant_neighbor(mol=mol_3, start=6), [0, 7])
        self.assertEqual(find_distant_neighbor(mol=mol_3, start=1), 4)
        self.assertEqual(find_distant_neighbor(mol=mol_3, start=2), 4)
        self.assertEqual(find_distant_neighbor(mol=mol_3, start=2), 4)

    def _check_h_abs_wells_reversed(self, rxn: 'ARCReaction', expected_r_reversed: bool, expected_p_reversed: bool):
        """Helper: run are_h_abs_wells_reversed against the family products and assert the orientations."""
        product_dicts = get_reaction_family_products(rxn=rxn,
                                                     rmg_family_set=[rxn.family],
                                                     consider_rmg_families=True,
                                                     consider_arc_families=False,
                                                     discover_own_reverse_rxns_in_reverse=False,
                                                     )
        r_reversed, p_reversed, _ = are_h_abs_wells_reversed(rxn, product_dict=product_dicts[0])
        self.assertEqual(r_reversed, expected_r_reversed)
        self.assertEqual(p_reversed, expected_p_reversed)

    def test_are_h_abs_wells_reversed_neither_reversed(self):
        """C2H6 + OH <=> C2H5 + H2O — neither r nor p reversed."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='C2H6', smiles='CC'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='C2H5', smiles='[CH2]C'),
                                     ARCSpecies(label='H2O', smiles='O')])
        self._check_h_abs_wells_reversed(rxn, expected_r_reversed=False, expected_p_reversed=False)

    def test_are_h_abs_wells_reversed_r_reversed(self):
        """OH + C2H6 <=> C2H5 + H2O — reactants reversed."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='OH', smiles='[OH]'),
                                     ARCSpecies(label='C2H6', smiles='CC')],
                          p_species=[ARCSpecies(label='C2H5', smiles='[CH2]C'),
                                     ARCSpecies(label='H2O', smiles='O')])
        self._check_h_abs_wells_reversed(rxn, expected_r_reversed=True, expected_p_reversed=False)

    def test_are_h_abs_wells_reversed_p_reversed(self):
        """C2H6 + OH <=> H2O + C2H5 — products reversed."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='C2H6', smiles='CC'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='H2O', smiles='O'),
                                     ARCSpecies(label='C2H5', smiles='[CH2]C')])
        self._check_h_abs_wells_reversed(rxn, expected_r_reversed=False, expected_p_reversed=True)

    def test_are_h_abs_wells_reversed_both_reversed(self):
        """OH + C2H6 <=> H2O + C2H5 — reactants and products reversed."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='OH', smiles='[OH]'),
                                     ARCSpecies(label='C2H6', smiles='CC')],
                          p_species=[ARCSpecies(label='H2O', smiles='O'),
                                     ARCSpecies(label='C2H5', smiles='[CH2]C')])
        self._check_h_abs_wells_reversed(rxn, expected_r_reversed=True, expected_p_reversed=True)

    def test_are_h_abs_wells_reversed_h_plus_h2o(self):
        """H + H2O <=> H2 + OH — reactants and products reversed."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='H', smiles='[H]'),
                                     ARCSpecies(label='H2O', smiles='O')],
                          p_species=[ARCSpecies(label='H2', smiles='[H][H]'),
                                     ARCSpecies(label='OH', smiles='[OH]')])
        self._check_h_abs_wells_reversed(rxn, expected_r_reversed=True, expected_p_reversed=True)

    def test_are_h_abs_wells_reversed_butyrate(self):
        """CCCC(O)=O + OH <=> CCCC([O])=O + H2O — neither r nor p reversed."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CCCC(O)=O', smiles='CCCC(O)=O'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CCCC([O])=O', smiles='CCCC([O])=O'),
                                     ARCSpecies(label='H2O', smiles='O')])
        self._check_h_abs_wells_reversed(rxn, expected_r_reversed=False, expected_p_reversed=False)

    def test_process_hydrolysis_reaction(self):
        """Test the process_hydrolysis_reaction() function."""
        acetamide = self.acetamide
        water = self.water
        acetic_acid = self.acetic_acid
        ammonia = self.ammonia
        rxn = ARCReaction(r_species=[acetamide, water], p_species=[acetic_acid, ammonia])
        main_reactant, water_mol = get_main_reactant_and_water_from_hydrolysis_reaction(rxn)
        self.assertEqual(main_reactant.label, acetamide.label)

        benzoyl = self.benzoyl
        ethylamine = self.ethylamine
        benzamide = self.benzamide
        ethanol = self.ethanol
        rxn_no_water = ARCReaction(r_species=[benzoyl, ethylamine], p_species=[benzamide, ethanol])
        with self.assertRaises(ValueError) as cm:
            get_main_reactant_and_water_from_hydrolysis_reaction(rxn_no_water)
        self.assertEqual(str(cm.exception), "Reactants must include a non-water molecule and water.")

        rxn_only_water = ARCReaction(r_species=[water, water], p_species=[water, water])
        with self.assertRaises(ValueError) as cm:
            get_main_reactant_and_water_from_hydrolysis_reaction(rxn_only_water)
        self.assertEqual(str(cm.exception), "Reactants must include a non-water molecule and water.")

    def test_get_neighbors_by_electronegativity(self):
        """Test the get_neighbors_by_electronegativity() function."""
        spc = ARCSpecies(label='H', smiles='[H]')
        with self.assertRaises(ValueError) as cm:
            get_neighbors_by_electronegativity(spc, 0, 0, False)
        self.assertEqual(str(cm.exception), "Atom at index 0 has no valid neighbors.")

        spc = ARCSpecies(label='carbonyl', smiles='C=O')
        atom_index = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_carbon())
        exclude = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_oxygen())
        neighbor1 = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_hydrogen())
        neighbor2 = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_hydrogen() and i != neighbor1)
        self.assertEqual(get_neighbors_by_electronegativity(spc, atom_index, exclude), (neighbor1, [neighbor2]))

        spc = ARCSpecies(label='NH2C(=O)H', smiles='NC(=O)')
        atom_index = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_carbon())
        neighbors = [neighbor for neighbor in spc.mol.atoms[atom_index].edges.keys()]
        exclude = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_hydrogen() and atom in neighbors)
        highest = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_oxygen())
        second_highest = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_nitrogen())
        self.assertEqual(get_neighbors_by_electronegativity(spc, atom_index, exclude), (highest, [second_highest]))

        spc = ARCSpecies(label='ClOCH2OH', smiles='ClOCO')
        atom_index = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_carbon())
        neighbors = [neighbor for neighbor in spc.mol.atoms[atom_index].edges.keys()]
        exclude = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_hydrogen() and atom in neighbors)
        first_oxygen = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_oxygen())
        second_oxygen = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_oxygen() and i != first_oxygen)
        second_hydrogen = next(i for i, atom in enumerate(spc.mol.atoms) if atom.is_hydrogen() and i != exclude)
        self.assertEqual(get_neighbors_by_electronegativity(spc, atom_index, exclude),
                         (first_oxygen, [second_oxygen, second_hydrogen]))

    def test_setup_zmat_indices(self):
        """Test the setup_zmat_indices() function."""
        initial_xyz = {'coords': ((-0.36862686, -0.00871354, 0.04292587),
                                  (0.98182901, -0.0490201, 0.46594709),
                                  (-0.57257378, 0.95163086, -0.43693396),
                                  (-0.55632373, -0.82564527, -0.65815446),
                                  (-1.01755588, -0.12311763, 0.91437513),
                                  (1.10435907, 0.67758465, 1.10037299)),
                       'isotopes': (12, 16, 1, 1, 1, 1),
                       'symbols': ('C', 'O', 'H', 'H', 'H', 'H')}
        xyz_indices = {'a': 0, 'b': 1, 'e': 2, 'd': 3}
        initial_zmat, zmat_indices = setup_zmat_indices(initial_xyz, xyz_indices)
        self.assertIsNotNone(zmat_indices['a'])
        self.assertIsNotNone(zmat_indices['b'])
        self.assertIsNotNone(zmat_indices['e'])
        self.assertIsNotNone(zmat_indices['d'])

        xyz_indices_no_d = {'a': 0, 'b': 1, 'e': 2, 'd': None}
        initial_zmat, zmat_indices = setup_zmat_indices(initial_xyz, xyz_indices_no_d)
        self.assertIsNone(zmat_indices['d'])

    def test_get_matching_dihedrals(self):
        """
        Test get_matching_dihedrals.
        """
        zmat = {'vars': {'D_1_2_3_4': 60,
                         'D_1_2_5_6': 120,
                         'D_2_3_4_5': 180,
                         'DX_1_2_4_7': 90,
                         'DX_3_4_5_6': -60,
                         'D_2_3_5_6': 150}}
        matches_with_d = get_matching_dihedrals(zmat, a=1, b=2, e=3, d=4)
        expected_matches_with_d = [[1, 2, 3, 4], [1, 2, 4, 7]]
        self.assertEqual(matches_with_d, expected_matches_with_d,
                         "get_matching_dihedrals with 'd' provided failed.")
        matches_without_d = get_matching_dihedrals(zmat, a=1, b=2, e=3, d=None)
        expected_matches_without_d = [[1, 2, 3, 4]]
        self.assertEqual(matches_without_d, expected_matches_without_d,
                         "get_matching_dihedrals without 'd' provided failed.")

    def test_generate_dihedral_variants(self):
        """
        Test generate_dihedral_variants
        """
        formicacid = self.formicacid
        formicacid_coords = formicacid.get_xyz()
        zmat_formicacid_1 = zmat_from_xyz(formicacid_coords)
        indices = [3, 1, 0, 2]
        adjustment_factors = [15, 25]
        parameter_name = get_parameter_from_atom_indices(zmat=zmat_formicacid_1, indices=indices, xyz_indexed=False)

        # dihedral angle value is 180
        variants_1 = generate_dihedral_variants(zmat_formicacid_1, indices, adjustment_factors)
        variant_values_1 = [variant["vars"][parameter_name] for variant in variants_1]
        expected_values_1 = [165.0, 155.0]
        self.assertEqual(len(variant_values_1), len(expected_values_1))
        for v, e in zip(variant_values_1, expected_values_1):
            self.assertAlmostEqual(v, e, delta=0.5)

        # dihedral angel value is 0
        zmat_formicacid_2 = copy.deepcopy(zmat_formicacid_1)
        zmat_formicacid_2["vars"][parameter_name] = 0
        variants_2 = generate_dihedral_variants(zmat_formicacid_2, indices, adjustment_factors)
        variant_values_2 = [variant["vars"][parameter_name] for variant in variants_2]
        expected_values_2 = [15.0, 25.0]
        self.assertEqual(len(variant_values_2), len(expected_values_2))
        for v, e in zip(variant_values_2, expected_values_2):
            self.assertAlmostEqual(v, e, delta=0.5)

        # dihedral angle value is 90
        zmat_formicacid_3 = copy.deepcopy(zmat_formicacid_1)
        zmat_formicacid_3["vars"][parameter_name] = 90
        variants_3 = generate_dihedral_variants(zmat_formicacid_3, indices, adjustment_factors)
        variant_values_3 = [variant["vars"][parameter_name] for variant in variants_3]
        expected_values_3 = []
        self.assertEqual(len(variant_values_3), len(expected_values_3))
        for v, e in zip(variant_values_3, expected_values_3):
            self.assertAlmostEqual(v, e, delta=0.5)

        # dihedral angle value is 360
        zmat_formicacid_4 = copy.deepcopy(zmat_formicacid_1)
        zmat_formicacid_4["vars"][parameter_name] = 360
        variants_4 = generate_dihedral_variants(zmat_formicacid_4, indices, adjustment_factors)
        variant_values_4 = [variant["vars"][parameter_name] for variant in variants_4]
        expected_values_4 = [15.0, 25.0]
        self.assertEqual(len(variant_values_4), len(expected_values_4))
        for v, e in zip(variant_values_4, expected_values_4):
            self.assertAlmostEqual(v, e, delta=0.5)

        # dihedral angle value is -9
        zmat_formicacid_5 = copy.deepcopy(zmat_formicacid_1)
        zmat_formicacid_5["vars"][parameter_name] = -9
        variants_5 = generate_dihedral_variants(zmat_formicacid_5, indices, adjustment_factors)
        variant_values_5 = [variant["vars"][parameter_name] for variant in variants_5]
        expected_values_5 = [6.0, 16.0]
        self.assertEqual(len(variant_values_5), len(expected_values_5))
        for v, e in zip(variant_values_5, expected_values_5):
            self.assertAlmostEqual(v, e, delta=0.5)

        # dihedral angle value is 180 + flip
        zmat_flip = copy.deepcopy(zmat_formicacid_1)
        zmat_flip["vars"][parameter_name] = 0
        variants_flip = generate_dihedral_variants(zmat_flip, indices, adjustment_factors, flip=True)
        variant_values_flip = [v["vars"][parameter_name] for v in variants_flip]
        expected_flip = [-165.0, -155.0]
        self.assertEqual(len(variant_values_flip), len(expected_flip))
        for v, e in zip(variant_values_flip, expected_flip):
            self.assertAlmostEqual(v, e, delta=0.5)

    def test_check_dao_angle(self):
        """Test the check_dao_angle() function."""
        initial_xyz = {'coords': ((0.30355829, -0.66195506, -1.72681105),
                                  (-0.43699079, 0.12678172, -0.66520607),
                                  (-0.43699079, 0.12678172, 0.76025877),
                                  (-0.43699079, 1.54424376, 1.2153343),
                                  (-1.51651197, -1.74230895, -0.7476734),
                                  (0.22760699, -1.92765268, -0.60796871),
                                  (-0.48269046, -1.432306, -2.16308677),
                                  (-1.2382232, 0.71323739, -1.12821542),
                                  (0.53171526, 0.5251499, -0.98644288),
                                  (-1.24394344, 2.15646467, 0.80128544),
                                  (-0.52457078, 1.54152685, 2.30509001),
                                  (0.53491089, 1.96742818, 0.94377345),
                                  (1.09881554, -0.99733851, 0.22229234)),
                       'isotopes': (12, 12, 16, 12, 1, 1, 1, 1, 1, 1, 1, 1, 16),
                       'symbols': ('C', 'C', 'O', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'O')}
        d1_indices = [0, 7, 1, 12]
        d2_indices = [0, 8, 1, 12]
        result = check_dao_angle(d1_indices, initial_xyz)
        self.assertTrue(result)
        result = check_dao_angle(d2_indices, initial_xyz)
        self.assertFalse(result)

    def test_check_ts_bonds(self):
        """Test the check_ts_bonds() function."""
        initial_xyz_str1 = """Cl     -0.53400971   -1.20319371   -1.44406381
C      -0.53400971   -1.20319371    0.32841058
C      -0.53400971    0.21902198    0.83449069
O      -1.26462888    1.07894027    0.34668602
Cl      1.53426851    1.14297915    0.85911118
H      -0.45140709   -1.91562715    1.15398835
H      -1.46761551   -1.40028827   -0.20631013
O      -0.43514883    0.94568191    2.47832518
H       0.58786134    1.18684413    1.87883293
H      -0.30139889    0.23142254    3.12085495"""
        initial_xyz = str_to_xyz(initial_xyz_str1)
        result = check_ts_bonds(initial_xyz, [7, 8, 9, 2, 4])
        self.assertTrue(result)

    def test_execute_incore_propagates_the_seed_method_and_family(self):
        """A seed's ``method`` and ``family`` reach the TSGuess and the saved geometry filename."""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        rxn = ARCReaction(r_species=[self.h2, self.o], p_species=[self.h, self.oh])
        seed_xyz = str_to_xyz("""H 0.0 0.0 -1.90
                                 H 0.0 0.0 -0.98
                                 O 0.0 0.0  0.18""")
        seed = {'xyz': seed_xyz,
                'method': 'Heuristics-XY',
                'family': 'XY_Addition_MultipleBond',
                'source_adapter': 'heuristics',
                'metadata': {}}
        heuristics = HeuristicsAdapter(job_type='tsg',
                                       reactions=[rxn],
                                       testing=True,
                                       project='test',
                                       project_directory=project_directory,
                                       dihedral_increment=120,
                                       )
        with patch('arc.job.adapters.ts.heuristics.get_heuristics_seeds', return_value=[seed]):
            heuristics.execute_incore()
        self.assertEqual(len(rxn.ts_species.ts_guesses), 1)
        ts_guess = rxn.ts_species.ts_guesses[0]
        self.assertEqual(ts_guess.method, 'heuristics-xy')
        self.assertEqual(ts_guess.family, 'XY_Addition_MultipleBond')
        self.assertEqual(ts_guess.method_index, 0)
        self.assertTrue(ts_guess.success)
        self.assertTrue(almost_equal_coords(ts_guess.initial_xyz, seed_xyz))
        saved_path = os.path.join(heuristics.local_path, 'Heuristics-XY_0.xyz')
        self.assertTrue(os.path.isfile(saved_path))
        with open(saved_path, 'r') as f:
            comment = f.readlines()[1]
        self.assertIn('family: XY_Addition_MultipleBond', comment)
        self.assertNotIn(f'family: {rxn.family}', comment)

    def test_execute_incore_warns_when_no_seeds_are_generated(self):
        """An empty seed list is logged for every family, not only for the hydrolysis families."""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        rxn = ARCReaction(r_species=[self.h2, self.o], p_species=[self.h, self.oh])
        heuristics = HeuristicsAdapter(job_type='tsg',
                                       reactions=[rxn],
                                       testing=True,
                                       project='test',
                                       project_directory=project_directory,
                                       dihedral_increment=120,
                                       )
        with patch('arc.job.adapters.ts.heuristics.get_heuristics_seeds', return_value=[]):
            with self.assertLogs('arc', level='WARNING') as log:
                heuristics.execute_incore()
        self.assertTrue(any('failed to generate any valid TS guesses' in message for message in log.output),
                        msg=f'The empty seed list was not logged:\n{log.output}')
        self.assertEqual(rxn.ts_species.ts_guesses, [])

    def test_execute_incore_merges_a_duplicate_seed_into_an_existing_guess(self):
        """A seed identical to an existing successful guess adds a source instead of a new guess."""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        rxn = ARCReaction(r_species=[self.h2, self.o], p_species=[self.h, self.oh])
        rxn.ts_species = ARCSpecies(label='TS', is_ts=True, charge=rxn.charge, multiplicity=rxn.multiplicity)
        seed_xyz = str_to_xyz("""H 0.0 0.0 -1.90
                                 H 0.0 0.0 -0.98
                                 O 0.0 0.0  0.18""")
        existing = TSGuess(method='GCN', method_index=0, success=True, xyz=seed_xyz)
        rxn.ts_species.append_ts_guess(existing)
        seed = {'xyz': seed_xyz,
                'method': 'Heuristics',
                'family': rxn.family,
                'source_adapter': 'heuristics',
                'metadata': {}}
        heuristics = HeuristicsAdapter(job_type='tsg',
                                       reactions=[rxn],
                                       testing=True,
                                       project='test',
                                       project_directory=project_directory,
                                       dihedral_increment=120,
                                       )
        with patch('arc.job.adapters.ts.heuristics.get_heuristics_seeds', return_value=[seed]):
            heuristics.execute_incore()
        self.assertEqual(len(rxn.ts_species.ts_guesses), 1)
        merged = rxn.ts_species.ts_guesses[0]
        self.assertEqual(merged.method, 'gcn')
        self.assertIn('heuristics', merged.method_sources)
        self.assertIn('gcn', merged.method_sources)
        self.assertFalse(os.path.isfile(os.path.join(heuristics.local_path, 'Heuristics_0.xyz')))

    def _get_h_abs_product_dicts(self, rxn: 'ARCReaction') -> list:
        """Helper: get the H_Abstraction family product dicts of ``rxn``."""
        return get_reaction_family_products(rxn=rxn,
                                            rmg_family_set=[rxn.family],
                                            consider_rmg_families=True,
                                            consider_arc_families=False,
                                            discover_own_reverse_rxns_in_reverse=False,
                                            )

    def test_are_h_abs_wells_reversed_star_2_is_the_first_atom_of_the_second_dict_product(self):
        """C2H6 + OH <=> C2H5 + H2O with the transferred H first in the second dict product.

        p_label_map['*2'] is a global index into the concatenated dict products, so a value equal
        to the number of atoms of the first dict product already belongs to the second one and the
        H bearing dict product is the second one. No RMG template was found that orders its products
        this way, so the dict products are written out here with the transferred H of the water
        first. The reaction product paired with the H bearing dict product must be the water in both
        product orders.
        """
        h2o_h_first = Molecule().from_adjacency_list("""1 H u0 p0 c0 {2,S}
2 O u0 p2 c0 {1,S} {3,S}
3 H u0 p0 c0 {2,S}
""")
        c2h5, h2o = ARCSpecies(label='C2H5', smiles='[CH2]C'), ARCSpecies(label='H2O', smiles='O')
        dict_products = [c2h5.mol.copy(deep=True), h2o_h_first]
        p_star_2 = len(dict_products[0].atoms)
        self.assertTrue(dict_products[1].atoms[0].is_hydrogen())
        rxn = ARCReaction(r_species=[ARCSpecies(label='C2H6', smiles='CC'),
                                     ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[c2h5, h2o])
        self.assertEqual(rxn.family, 'H_Abstraction')
        product_dict = self._get_h_abs_product_dicts(rxn)[0]
        product_dict['products'] = dict_products
        product_dict['p_label_map'] = {'*2': p_star_2}
        _, products_reversed, dict_products_reversed = are_h_abs_wells_reversed(rxn, product_dict=product_dict)
        self.assertFalse(dict_products_reversed)
        self.assertFalse(products_reversed)
        self.assertEqual(rxn.p_species[int(not products_reversed)].mol.get_formula(), 'H2O')
        rxn_reversed_products = ARCReaction(r_species=[ARCSpecies(label='C2H6', smiles='CC'),
                                                       ARCSpecies(label='OH', smiles='[OH]')],
                                            p_species=[h2o, c2h5])
        product_dict = self._get_h_abs_product_dicts(rxn_reversed_products)[0]
        product_dict['products'] = dict_products
        product_dict['p_label_map'] = {'*2': p_star_2}
        _, products_reversed, dict_products_reversed = are_h_abs_wells_reversed(rxn_reversed_products,
                                                                                  product_dict=product_dict)
        self.assertFalse(dict_products_reversed)
        self.assertTrue(products_reversed)
        self.assertEqual(rxn_reversed_products.p_species[int(not products_reversed)].mol.get_formula(), 'H2O')

    def test_are_h_abs_wells_reversed_star_2_is_the_first_atom_of_the_second_reactant(self):
        """CH3 + H2 <=> CH4 + H — *2 is the first atom of the second reactant.

        One of the two product dicts labels the first H of H2 as *2, i.e. r_label_map['*2'] equals
        the number of atoms in the first reactant. The transferring H is then in the second
        reactant, so reactants_reversed must be True, and h_abstraction must index h1 into H2
        rather than into CH3.
        """
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                     ARCSpecies(label='H2', smiles='[H][H]')],
                          p_species=[ARCSpecies(label='CH4', smiles='C'),
                                     ARCSpecies(label='H', smiles='[H]')])
        self.assertEqual(rxn.family, 'H_Abstraction')
        product_dicts = self._get_h_abs_product_dicts(rxn)
        n_atoms_r_0 = len(rxn.r_species[0].mol.atoms)
        boundary_dicts = [p_dict for p_dict in product_dicts if p_dict['r_label_map']['*2'] == n_atoms_r_0]
        self.assertEqual(len(boundary_dicts), 1)
        reactants = rxn.get_reactants_and_products(return_copies=False)[0]
        for product_dict in product_dicts:
            reactants_reversed, _, _ = are_h_abs_wells_reversed(rxn, product_dict=product_dict)
            reactant = reactants[int(reactants_reversed)]
            h1 = product_dict['r_label_map']['*2']
            if reactants_reversed:
                h1 -= len(reactants[0].mol.atoms)
            self.assertLess(h1, len(reactant.mol.atoms))
            self.assertTrue(reactant.mol.atoms[h1].is_hydrogen())
        self.assertTrue(are_h_abs_wells_reversed(rxn, product_dict=boundary_dicts[0])[0])
        rxn.product_dicts = product_dicts
        xyz_guesses = h_abstraction(reaction=rxn, dihedral_increment=120)
        self.assertTrue(len(xyz_guesses))

    def test_are_h_abs_wells_reversed_with_a_charge_separated_perception(self):
        """isoxazol-5-yl + propyne <=> isoxazole + propargyl, with a charge separated re-perception.

        Perceiving isoxazole from its Cartesian coordinates may yield the charge separated aromatic
        [n-]1ccc[o+]1 rather than the neutral c1ccno1. Here every copy of isoxazole is given that form
        deterministically: the orientation must still be resolved against the neutral graph the reaction
        holds, so that the product paired with each dict product keeps its molecular formula.
        """
        isoxazole_charge_separated_adjlist = """1 C u0 p0 c0 {2,S} {5,D} {6,S}
2 C u0 p0 c0 {1,S} {3,D} {7,S}
3 C u0 p0 c0 {2,D} {4,S} {8,S}
4 N u0 p2 c-1 {3,S} {5,S}
5 O u0 p1 c+1 {1,D} {4,S}
6 H u0 p0 c0 {1,S}
7 H u0 p0 c0 {2,S}
8 H u0 p0 c0 {3,S}
"""
        isoxazolyl = ARCSpecies(label='isoxazolyl', smiles='O1[C]=CC=N1', multiplicity=2)
        isoxazolyl.final_xyz = str_to_xyz("""O       1.62581768   -0.29842095   -0.47814520
C       0.65307399   -1.11584355   -0.97117760
C      -0.57247729   -0.54346433   -0.73207366
C      -0.27021319    0.65775554   -0.07029399
N       1.04374329    0.82411794    0.09216569
H      -1.53760759   -0.94291122   -1.00026412
H      -0.94233690    1.41876655    0.30089417""")
        propyne = ARCSpecies(label='propyne', smiles='C#CC')
        propyne.final_xyz = str_to_xyz("""C       1.69667781   -0.18348962    0.34176455
C       0.50414063   -0.05452099    0.28779005
C      -0.94919940    0.10265252    0.22201144
H       2.75513851   -0.29795839    0.38967067
H      -1.44299398   -0.87115669    0.15094730
H      -1.23736098    0.69413790   -0.65222854
H      -1.32640259    0.61033527    1.11485159""")
        isoxazole = ARCSpecies(label='isoxazole', smiles='c1ccno1')
        isoxazole.final_xyz = str_to_xyz("""C      -1.09143635   -0.08868244   -0.00645500
C      -0.03176118    0.77687168   -0.08273051
C       1.09337013   -0.05945157    0.02217020
N       0.75345117   -1.34403600    0.15327038
O      -0.63329583   -1.35807858    0.13462360
H      -2.16536354    0.01990666   -0.03354656
H      -0.06648136    1.84914961   -0.19678701
H       2.14151697    0.20432063    0.00945491""")
        propargyl = ARCSpecies(label='propargyl', smiles='C#C[CH2]', multiplicity=2)
        propargyl.final_xyz = str_to_xyz("""C       1.49185539    0.01644235    0.23786746
C       0.30713117    0.00338503    0.04897028
C      -1.08917296   -0.01200422   -0.17366215
H       2.54370249    0.02803524    0.40557840
H      -1.61674460    0.90953448   -0.38628957
H      -1.63677149   -0.94539289   -0.13246443""")
        rxn = ARCReaction(r_species=[isoxazolyl, propyne], p_species=[isoxazole, propargyl])
        self.assertEqual(rxn.family, 'H_Abstraction')
        self.assertEqual(rxn.p_species[0].mol.get_net_charge(), 0)
        self.assertTrue(all(not atom.charge for atom in rxn.p_species[0].mol.atoms))
        product_dicts = self._get_h_abs_product_dicts(rxn)
        original_copy = ARCSpecies.copy

        def charge_separated_copy(spc):
            """Copy a species, giving a copy of isoxazole its charge separated aromatic form."""
            copied = original_copy(spc)
            if copied.mol is not None and copied.mol.get_formula() == 'C3H3NO':
                copied.mol = Molecule().from_adjacency_list(isoxazole_charge_separated_adjlist,
                                                            raise_atomtype_exception=False,
                                                            raise_charge_exception=False,
                                                            )
                copied.mol_list = None
            return copied

        with patch.object(ARCSpecies, 'copy', charge_separated_copy):
            self.assertTrue(any(atom.charge for atom in isoxazole.copy().mol.atoms))
            for product_dict in product_dicts:
                _, products_reversed, dict_products_reversed = are_h_abs_wells_reversed(rxn,
                                                                                          product_dict=product_dict)
                product = rxn.get_reactants_and_products(return_copies=False)[1][int(not products_reversed)]
                dict_product = product_dict['products'][int(not dict_products_reversed)]
                self.assertEqual(product.mol.get_formula(), dict_product.get_formula())

    def test_heuristics_for_h_abstraction_linear_cumulene_acceptor(self):
        # A cumulene (double-linear O=C=C) H-abstraction acceptor: HCCO + THF <=> CH2CO + THF_rad.
        # The acceptor product (ketene) has a collinear O=C=C backbone; after removing the redundant H,
        # its reduced zmat carries a collinear (~0 deg) bond angle that zmat_to_xyz cannot place (all atoms
        # collapse to the origin), which previously raised a SpeciesError inside the atom-mapping step and
        # yielded no TS guesses. The builder must now recover a valid combined structure.
        hcco_xyz = {'symbols': ('O', 'C', 'C', 'H'), 'isotopes': (16, 12, 12, 1),
                    'coords': ((-0.996315, 0.647862, 0.0), (0.985725, -0.782196, 0.0),
                               (0.0, 0.042764, 0.0), (2.056167, -0.746307, 0.0))}
        ketene_xyz = {'symbols': ('O', 'C', 'C', 'H', 'H'), 'isotopes': (16, 12, 12, 1, 1),
                      'coords': ((0.0, 0.0, 1.258284), (0.0, 0.0, -1.203594), (0.0, 0.0, 0.103424),
                                 (0.0, 0.939888, -1.732624), (0.0, -0.939888, -1.732624))}
        thf_xyz = {'symbols': ('O', 'C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                   'isotopes': (16, 12, 12, 12, 12, 1, 1, 1, 1, 1, 1, 1, 1),
                   'coords': ((0.0, 0.0, 1.240693), (-0.307372, -0.698827, -0.989684),
                              (0.307372, 0.698827, -0.989684), (0.0, 1.165081, 0.428647),
                              (0.0, -1.165081, 0.428647), (-1.386637, -0.638055, -1.145748),
                              (0.111128, -1.358444, -1.748946), (1.386637, 0.638055, -1.145748),
                              (-0.111128, 1.358444, -1.748946), (-0.985667, 1.64344, 0.479232),
                              (0.7404, 1.866175, 0.818913), (0.985667, -1.64344, 0.479232),
                              (-0.7404, -1.866175, 0.818913))}
        thf_rad_xyz = {'symbols': ('O', 'C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                       'isotopes': (16, 12, 12, 12, 12, 1, 1, 1, 1, 1, 1, 1),
                       'coords': ((-0.765665, -0.986183, -0.060071), (0.093511, 1.206488, -0.190713),
                                  (1.232815, 0.240321, 0.155856), (-1.140085, 0.376675, 0.149294),
                                  (0.592627, -1.070428, -0.148362), (0.131081, 2.140234, 0.368336),
                                  (0.110708, 1.439925, -1.256145), (2.1369, 0.419334, -0.42724),
                                  (1.506174, 0.331401, 1.217331), (-2.004576, 0.594346, -0.477252),
                                  (-1.427388, 0.495868, 1.199024), (0.999212, -2.04998, 0.060061))}
        hcco = ARCSpecies(label='HCCO', smiles='[CH]=C=O', xyz=hcco_xyz)
        thf = ARCSpecies(label='THF', smiles='C1CCOC1', xyz=thf_xyz)
        ketene = ARCSpecies(label='CH2CO', smiles='C=C=O', xyz=ketene_xyz)
        thf_rad = ARCSpecies(label='THF_rad', smiles='[CH]1CCCO1', xyz=thf_rad_xyz)
        rxn = ARCReaction(r_species=[hcco, thf], p_species=[ketene, thf_rad])
        self.assertEqual(rxn.family, 'H_Abstraction')
        heuristics = HeuristicsAdapter(job_type='tsg',
                                       reactions=[rxn],
                                       testing=True,
                                       project='test',
                                       project_directory=os.path.join(self.scratch_dir, 'heuristics_cumulene'),
                                       dihedral_increment=120,
                                       )
        heuristics.execute_incore()
        # The combine must yield valid (non-degenerate, non-colliding) TS guesses for the cumulene acceptor.
        self.assertTrue(rxn.ts_species.is_ts)
        self.assertGreater(len(rxn.ts_species.ts_guesses), 0)
        tsg_xyz = rxn.ts_species.ts_guesses[0].initial_xyz
        self.assertEqual(len(tsg_xyz['symbols']), 17)  # HCCO (4) + THF (13).
        coords = np.array(tsg_xyz['coords'], dtype=float)
        self.assertFalse(np.isnan(coords).any())
        self.assertFalse(colliding_atoms(tsg_xyz))
        # The transferred H sits between the two carbons at reasonable forming/breaking distances (~1.3 Angstrom).
        c_indices = [i for i, s in enumerate(tsg_xyz['symbols']) if s == 'C']
        for h in [i for i, s in enumerate(tsg_xyz['symbols']) if s == 'H']:
            near = sorted(calculate_distance(coords=tsg_xyz['coords'], atoms=[h, c]) for c in c_indices)
            if near[0] < 1.6 and near[1] < 1.8:
                self.assertGreater(near[0], 1.0)
                self.assertGreater(near[1], 1.0)
                break
        else:
            self.fail('Did not find a transferred H bridging two carbons in the cumulene-acceptor TS guess.')

    def test_heuristics_for_h_abstraction_symmetric_reactants(self):
        """Symmetric H-abstraction with identical reactants (OH + OH <=> H2O + O).

        Regression: with identical reactants, different product_dicts place the transferring H (*2)
        in different reactants, so a reaction-level reactants_reversed value mis-indexed h1 into the
        wrong reactant and raised IndexError. reactants_reversed must be computed per product_dict.
        """
        o_triplet = ARCSpecies(label='O', smiles='[O]', xyz='O 0.0 0.0 0.0')
        rxn = ARCReaction(r_species=[self.oh, self.oh], p_species=[self.h2o, o_triplet])
        self.assertEqual(rxn.family, 'H_Abstraction')
        heuristics = HeuristicsAdapter(job_type='tsg',
                                       reactions=[rxn],
                                       testing=True,
                                       project='test',
                                       project_directory=os.path.join(self.scratch_dir, 'heuristics'),
                                       dihedral_increment=30,
                                       )
        heuristics.execute_incore()  # Must not raise IndexError.
        self.assertGreater(len(rxn.ts_species.ts_guesses), 0)


class TestHeuristicsHub(unittest.TestCase):
    """Unit tests for shared heuristic seed and CREST-constraint helpers."""

    def test_get_ts_seeds_h_abstraction(self):
        rxn = SimpleNamespace(family='H_Abstraction')
        with patch('arc.job.adapters.ts.heuristics.h_abstraction',
                   return_value=[{'xyz': {'symbols': ('H',), 'coords': ((0.0, 0.0, 0.0),), 'isotopes': (1,)},
                                  'method': 'Heuristics',
                                  'metadata': {'source': 'reaction_mapping'}}]):
            seeds = get_ts_seeds(reaction=rxn, base_adapter='heuristics', dihedral_increment=60)
        self.assertEqual(len(seeds), 1)
        self.assertEqual(seeds[0]['family'], 'H_Abstraction')
        self.assertEqual(seeds[0]['method'], 'Heuristics')
        self.assertEqual(seeds[0]['source_adapter'], 'heuristics')
        self.assertEqual(seeds[0]['metadata'], {'source': 'reaction_mapping'})

    def test_get_ts_seeds_hydrolysis(self):
        rxn = SimpleNamespace(family='carbonyl_based_hydrolysis')
        xyz = {'symbols': ('O',), 'coords': ((0.0, 0.0, 0.0),), 'isotopes': (16,)}
        with patch('arc.job.adapters.ts.heuristics.hydrolysis',
                   return_value=([xyz], ['carbonyl_based_hydrolysis'], [[0, 1, 2]])):
            seeds = get_ts_seeds(reaction=rxn, base_adapter='heuristics')
        self.assertEqual(len(seeds), 1)
        self.assertEqual(seeds[0]['family'], 'carbonyl_based_hydrolysis')
        self.assertEqual(seeds[0]['xyz'], xyz)
        self.assertEqual(seeds[0]['metadata'], {'indices': [0, 1, 2]})

    def test_get_wrapper_constraints_crest(self):
        rxn = SimpleNamespace(family='H_Abstraction')
        xyz = str_to_xyz("""O 0.0000 0.0000 0.0000
                            H 0.0000 0.0000 0.9600
                            O 0.9000 0.0000 0.0000""")
        seed = {'xyz': xyz, 'family': rxn.family}
        constraints = get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed)
        self.assertIsInstance(constraints, dict)
        self.assertLessEqual({'A', 'H', 'B', 'atoms', 'distance_pairs', 'angle_atoms'}, set(constraints))
        self.assertEqual(
            (constraints['A'], constraints['H'], constraints['B']),
            constraints['angle_atoms'],
        )
        self.assertEqual(len(constraints['atoms']), 3)
        self.assertEqual(len(constraints['distance_pairs']), 2)

    def test_get_wrapper_constraints_crest_symmetric_oh_oh(self):
        """The transferring H must be bracketed by the two O atoms in either atom ordering."""
        rxn = SimpleNamespace(family='H_Abstraction')
        seeds_and_expected_atoms = [
            (str_to_xyz("""O 0.00000000 -0.02752832 -1.20590500
                            H 0.00000000 -0.02752832 -0.03383145
                            O 0.00000000 -0.02752832  1.12142787
                            H 0.00000000  0.90131726  1.37454478"""), 1),
            (str_to_xyz("""O 0.00000000 -0.02752832  1.12142787
                            H 0.00000000  0.90131726  1.37454478
                            O 0.00000000 -0.02752832 -1.20590500
                            H 0.00000000 -0.02752832 -0.03383145"""), 3),
        ]
        for xyz, expected_h_atom in seeds_and_expected_atoms:
            with self.subTest(symbols=xyz['symbols']):
                seed = {
                    'xyz': xyz,
                    'family': rxn.family,
                    'metadata': {'reactive_atoms': {'A': 0, 'H': expected_h_atom, 'B': 2}},
                }
                constraints = get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed)
                self.assertEqual(constraints['angle_atoms'][1], expected_h_atom)
                self.assertSetEqual({constraints['angle_atoms'][0], constraints['angle_atoms'][2]}, {0, 2})
                self.assertFalse(xyz['symbols'][constraints['angle_atoms'][0]].startswith('H'))
                self.assertFalse(xyz['symbols'][constraints['angle_atoms'][2]].startswith('H'))

    def test_get_wrapper_constraints_crest_supports_abstraction_by_an_h_atom(self):
        """R-H + H <=> R + H2: the acceptor may itself be a hydrogen.

        Only the transferred atom has to be a hydrogen. CREST constraints are index-based, so
        requiring a heavy acceptor silently excluded every abstraction by an H atom.
        """
        rxn = SimpleNamespace(family='H_Abstraction')
        xyz = str_to_xyz("""C  0.0000 0.0000 0.0000
                            H  1.0300 0.0000 -0.3600
                            H -0.5100 -0.8900 -0.3600
                            H -0.5100 0.8900 -0.3600
                            H  0.0000 0.0000 1.3000
                            H  0.0000 0.0000 2.2000""")
        seed = {'xyz': xyz, 'family': rxn.family,
                'metadata': {'reactive_atoms': {'A': 0, 'H': 4, 'B': 5}}}
        constraints = get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed)
        self.assertIsNotNone(constraints)
        self.assertEqual(constraints['atoms'], (0, 4, 5))
        self.assertEqual(constraints['distance_pairs'], ((0, 4), (4, 5)))
        self.assertEqual(constraints['angle_atoms'], (0, 4, 5))

    def test_get_wrapper_constraints_crest_rejects_hydrogen_as_heavy_atom(self):
        rxn = SimpleNamespace(family='H_Abstraction')
        xyz = str_to_xyz("""O -1.0000 0.0000 0.0000
                            H  0.0000 0.0000 0.0000
                            O  1.0000 0.0000 0.0000
                            H  2.0000 0.0000 0.0000""")
        seed = {
            'xyz': xyz,
            'family': rxn.family,
            'metadata': {'reactive_atoms': {'A': 0, 'H': 1, 'B': 3}},
        }
        self.assertIsNone(get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed))

    def test_get_ts_seeds_preserves_invalid_explicit_reactive_atoms(self):
        """Do not hide an invalid generator mapping with the geometric compatibility fallback."""
        rxn = SimpleNamespace(family='H_Abstraction')
        xyz = str_to_xyz("""O -1.0000 0.0000 0.0000
                            H  0.0000 0.0000 0.0000
                            O  1.0000 0.0000 0.0000
                            H  2.0000 0.0000 0.0000""")
        invalid_atoms = {'A': 0, 'H': 1, 'B': 3}
        with patch('arc.job.adapters.ts.heuristics.h_abstraction', return_value=[{
            'xyz': xyz,
            'method': 'Heuristics',
            'metadata': {'reactive_atoms': invalid_atoms},
        }]):
            seed = get_ts_seeds(reaction=rxn, base_adapter='heuristics')[0]
        self.assertEqual(seed['metadata']['reactive_atoms'], invalid_atoms)
        self.assertIsNone(get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed))

    def test_get_wrapper_constraints_crest_prefers_explicit_reactive_atoms(self):
        """Explicit generator metadata wins when distances would select a spectator hydrogen."""
        rxn = SimpleNamespace(family='H_Abstraction')
        xyz = str_to_xyz("""O -1.0000 0.0000 0.0000
                            H  0.0000 0.0000 0.0000
                            O  1.0000 0.0000 0.0000
                            H  0.0000 1.5000 0.0000""")
        seed = {
            'xyz': xyz,
            'family': rxn.family,
            'metadata': {'reactive_atoms': {'A': 0, 'H': 3, 'B': 2}},
        }
        self.assertEqual(
            get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed),
            {
                'A': 0,
                'H': 3,
                'B': 2,
                'atoms': (0, 3, 2),
                'distance_pairs': ((0, 3), (3, 2)),
                'angle_atoms': (0, 3, 2),
            },
        )

    def test_get_ts_seeds_carries_the_xy_label_maps_into_the_crest_constraints(self):
        """The XY seed builder's label maps reach the hub seeds and become the six CREST distance pairs."""
        ethylene = ARCSpecies(label='R1', smiles='C=C', multiplicity=1,
                              xyz='C 0 0 0.667\nC 0 0 -0.667\nH 0 0.921 1.232\n'
                                  'H 0 -0.921 1.232\nH 0 0.921 -1.232\nH 0 -0.921 -1.232')
        hcl = ARCSpecies(label='R2', smiles='Cl', multiplicity=1, xyz='Cl 0 0 0.071\nH 0 0 -1.211')
        chloroethane = ARCSpecies(label='P1', smiles='CCCl', multiplicity=1)
        rxn = ARCReaction(r_species=[ethylene, hcl], p_species=[chloroethane])
        label_maps = [{'*2': 0, '*1': 1, '*3': 7, '*4': 6}, {'*2': 1, '*1': 0, '*3': 7, '*4': 6}]
        rxn.product_dicts = [{'family': 'XY_Addition_MultipleBond', 'r_label_map': label_map}
                             for label_map in label_maps]
        rxn.family = 'XY_Addition_MultipleBond'
        hub_seeds = get_ts_seeds(reaction=rxn)
        self.assertEqual([seed['metadata']['reactive_atoms'] for seed in hub_seeds], label_maps)
        self.assertEqual([seed['method'] for seed in hub_seeds], ['Heuristics-XY', 'Heuristics-XY'])
        self.assertEqual(
            [get_wrapper_constraints('crest', reaction=rxn, seed=seed) for seed in hub_seeds],
            [
                {
                    'atoms': tuple(label_map[label] for label in ('*1', '*2', '*3', '*4')),
                    'distance_pairs': (
                        (label_map['*1'], label_map['*2']),
                        (label_map['*1'], label_map['*3']),
                        (label_map['*1'], label_map['*4']),
                        (label_map['*2'], label_map['*3']),
                        (label_map['*2'], label_map['*4']),
                        (label_map['*3'], label_map['*4']),
                    ),
                }
                for label_map in label_maps
            ],
        )

    def test_get_wrapper_constraints_crest_xy_addition(self):
        """XY constraints follow the exact family-label mapping for both seed orderings."""
        rxn = SimpleNamespace(family='XY_Addition_MultipleBond')
        xyz = str_to_xyz("""C 0.0 0.0  0.667
                            C 0.0 0.0 -0.667
                            H 0.0 1.6  0.667
                            Cl 0.0 2.1 -0.667""")
        for reactive_atoms in (
            {'*1': 1, '*2': 0, '*3': 2, '*4': 3},
            {'*1': 0, '*2': 1, '*3': 2, '*4': 3},
        ):
            with self.subTest(reactive_atoms=reactive_atoms):
                seed = {
                    'xyz': xyz,
                    'family': rxn.family,
                    'metadata': {'reactive_atoms': reactive_atoms},
                }
                self.assertEqual(
                    get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed),
                    {
                        'atoms': tuple(reactive_atoms[label] for label in ('*1', '*2', '*3', '*4')),
                        'distance_pairs': (
                            (reactive_atoms['*1'], reactive_atoms['*2']),
                            (reactive_atoms['*1'], reactive_atoms['*3']),
                            (reactive_atoms['*1'], reactive_atoms['*4']),
                            (reactive_atoms['*2'], reactive_atoms['*3']),
                            (reactive_atoms['*2'], reactive_atoms['*4']),
                            (reactive_atoms['*3'], reactive_atoms['*4']),
                        ),
                    },
                )

    def test_get_wrapper_constraints_crest_rejects_invalid_explicit_xy_atoms(self):
        """Do not infer an XY mapping when explicit generator metadata is invalid."""
        rxn = SimpleNamespace(family='XY_Addition_MultipleBond')
        xyz = str_to_xyz("""C 0.0 0.0  0.667
                            C 0.0 0.0 -0.667
                            H 0.0 1.6  0.667
                            Cl 0.0 2.1 -0.667""")
        invalid_atoms = {'*1': 0, '*2': 1, '*3': 2, '*4': 2}
        with patch('arc.job.adapters.ts.heuristics.xy_addition', return_value=[{
            'xyz': xyz,
            'method': 'Heuristics-XY',
            'metadata': {'reactive_atoms': invalid_atoms},
        }]):
            seed = get_ts_seeds(reaction=rxn)[0]
        self.assertEqual(seed['metadata']['reactive_atoms'], invalid_atoms)
        self.assertIsNone(get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed))

    def test_get_wrapper_constraints_crest_xy_without_metadata_is_silent(self):
        """A backup seed that carries no explicit XY mapping is skipped without an 'Invalid' warning."""
        rxn = SimpleNamespace(family='XY_Addition_MultipleBond')
        xyz = str_to_xyz("""C 0.0 0.0  0.667
                            C 0.0 0.0 -0.667
                            H 0.0 1.6  0.667
                            Cl 0.0 2.1 -0.667""")
        seed = {'xyz': xyz, 'family': rxn.family, 'metadata': {}}
        with patch('arc.job.adapters.ts.seed_hub.logger') as mock_logger:
            self.assertIsNone(get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed))
        self.assertFalse(mock_logger.warning.called,
                         msg=f'A seed without explicit XY metadata was reported as invalid: '
                             f'{mock_logger.warning.call_args_list}')

    def test_get_wrapper_constraints_crest_unsupported_family(self):
        rxn = SimpleNamespace(family='carbonyl_based_hydrolysis')
        xyz = str_to_xyz("""O 0.0000 0.0000 0.0000
                            H 0.0000 0.0000 0.9600
                            H 0.9000 0.0000 0.0000""")
        seed = {'xyz': xyz, 'family': rxn.family}
        atoms = get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed)
        self.assertIsNone(atoms)

    def test_h_atom_bond_cutoff_brackets_a_bound_hydrogen(self):
        """An H is a valid free H just past a carbon's bonding cutoff and bound just below it.

        Carbon's cutoff is ``H_ATOM_BOND_CUTOFF``, the floor of every element-specific cutoff, and
        the two cases sit 0.05 A on either side of it, so widening or narrowing it changes one of
        them.
        """
        self.assertAlmostEqual(H_ATOM_BOND_CUTOFF, 1.5, delta=1e-9)
        self.assertAlmostEqual(_h_atom_bond_cutoff('C'), H_ATOM_BOND_CUTOFF, delta=1e-9)
        for neighbour_distance, expected in ((H_ATOM_BOND_CUTOFF - 0.05, False),
                                             (H_ATOM_BOND_CUTOFF + 0.05, True)):
            with self.subTest(neighbour_distance=neighbour_distance):
                xyz = str_to_xyz(f"""H 0.0 0.0 0.0
                                     H 0.0 0.0 1.6
                                     O 0.0 0.0 2.6
                                     C {neighbour_distance} 0.0 0.0""")
                self.assertEqual(_is_valid_h_abs_atom_assignment(xyz=xyz, atoms={'A': 0, 'H': 1, 'B': 2}),
                                 expected)

    def test_h_atom_bond_cutoff_is_element_aware(self):
        """The bonding cutoff widens with the estimated X--H bond length, never below the floor.

        The rows cover each source the cutoff can draw on: the floor, ARC's tabulated single bond
        length, the covalent radii sum, and the largest radius of an element that is tabulated only
        per spin state.
        """
        for symbol, expected in (('H', 1.5),
                                 ('C', 1.5),
                                 ('Cl', 1.5),
                                 ('Si', 1.702),
                                 ('I', 1.8745),
                                 ('Ge', 1.7365),
                                 ('Sn', 1.955),
                                 ('Fe', 2.1045),
                                 ):
            with self.subTest(symbol=symbol):
                self.assertAlmostEqual(_h_atom_bond_cutoff(symbol), expected, places=4)
        for symbol in ('Xx', 26):
            with self.subTest(symbol=symbol):
                self.assertAlmostEqual(_h_atom_bond_cutoff(symbol), H_ATOM_BOND_CUTOFF, delta=1e-9)

    def test_a_long_heavy_element_hydride_bond_is_not_a_free_h(self):
        """A hydrogen at a Ge--H, Sn--H, I--H or Fe--H bond length is bound, not a free H radical.

        All four bonds are longer than ``H_ATOM_BOND_CUTOFF``, so a single flat cutoff reads them
        as free hydrogens. The distances are experimental bond lengths, and the free counter-case
        sits at a non-bonded separation from the same element.
        """
        for symbol, bond_length, free_distance in (('Ge', 1.53, 2.50),
                                                   ('Sn', 1.70, 2.70),
                                                   ('I', 1.61, 2.60),
                                                   ('Fe', 1.55, 2.60),
                                                   ):
            for neighbour_distance, expected in ((bond_length, False), (free_distance, True)):
                with self.subTest(symbol=symbol, neighbour_distance=neighbour_distance):
                    xyz = str_to_xyz(f"""H 0.0 0.0 0.0
                                         H 0.0 0.0 1.6
                                         O 0.0 0.0 2.6
                                         {symbol} {neighbour_distance} 0.0 0.0""")
                    self.assertEqual(_is_valid_h_abs_atom_assignment(xyz=xyz, atoms={'A': 0, 'H': 1, 'B': 2}),
                                     expected)

    def test_h_abs_atom_selection_tie_break_keeps_the_first_hydrogen(self):
        """When two hydrogens tie on the sum of the distances to their partners, the first is kept.

        Each hydrogen is a free H atom, so the candidate partners of either are the other hydrogen
        and the two oxygens. Both hydrogens reach the same partner-distance sum of 4.236 A, and the
        lower index wins.
        """
        xyz = str_to_xyz("""O -2.0  0.0 0.0
                            O  2.0  0.0 0.0
                            H  0.0  1.0 0.0
                            H  0.0 -1.0 0.0""")
        self.assertEqual(_get_h_abs_atoms_from_xyz(xyz), {'H': 2, 'A': 3, 'B': 0})

    def test_h_abs_atoms_resolve_a_free_h_reactant(self):
        """A free H atom is a valid H-abstraction reactant, as in CH4 + H <=> CH3 + H2.

        The only heavy atom of this TS is the methyl carbon, so searching for the two partners of
        the transferred hydrogen among the heavy atoms alone leaves fewer than two candidates and
        resolves no triad at all. The three methyl hydrogens are bound to the carbon and stay
        excluded.
        """
        xyz = str_to_xyz("""C  0.000  0.000  0.000
                            H  0.000  0.000  1.290
                            H  1.028  0.000 -0.363
                            H -0.514  0.890 -0.363
                            H -0.514 -0.890 -0.363
                            H  0.000  0.000  2.650""")
        self.assertEqual(_get_h_abs_atoms_from_xyz(xyz), {'H': 1, 'A': 0, 'B': 5})
        self.assertTrue(_is_valid_h_abs_atom_assignment(xyz=xyz, atoms={'A': 0, 'H': 1, 'B': 5}))
        rxn = SimpleNamespace(family='H_Abstraction')
        constraints = get_wrapper_constraints(wrapper='crest',
                                              reaction=rxn,
                                              seed={'xyz': xyz, 'family': 'H_Abstraction'},
                                              )
        self.assertEqual(constraints['atoms'], (0, 1, 5))
        self.assertEqual(constraints['distance_pairs'], ((0, 1), (1, 5)))
        self.assertEqual(constraints['angle_atoms'], (0, 1, 5))

    def test_get_h_abs_atoms_from_xyz_without_two_partner_atoms(self):
        """A geometry with fewer than two candidate partners has no A--H--B triad.

        Water has three atoms and still yields no triad: each of its hydrogens is bound to the
        oxygen, so it is a spectator rather than a free H atom that the other could take as a
        partner. The two hydrogens of this equilibrium geometry are 1.514 A apart, past the cutoff
        of a hydrogen neighbour, so it is the oxygen at 0.958 A that binds them.
        """
        xyz = str_to_xyz("""O 0.0 0.0 0.0
                            H 0.0 0.0 0.97""")
        self.assertIsNone(_get_h_abs_atoms_from_xyz(xyz))
        water = str_to_xyz("""O 0.0000  0.0000  0.1173
                              H 0.0000  0.7572 -0.4692
                              H 0.0000 -0.7572 -0.4692""")
        self.assertGreater(calculate_distance(coords=water['coords'], atoms=[1, 2]), H_ATOM_BOND_CUTOFF)
        self.assertIsNone(_get_h_abs_atoms_from_xyz(water))

    def test_h_abs_atoms_follow_the_reaction_atom_labels(self):
        """
        The A/H/B triad is taken from the reaction's atom labels, and the nearest-partner geometry
        rule is only a fallback for a reaction without them.

        The transferring hydrogen of this seed sits 1.5 A from each oxygen, while a spectator
        hydrogen sits 1.0 A from both, so the geometry alone would pin the spectator.
        """
        xyz = str_to_xyz("""O -1.0000 0.0000 0.0000
                            H  0.0000 0.0000 0.0000
                            O  1.0000 0.0000 0.0000
                            H  0.0000 1.5000 0.0000""")
        labelled = SimpleNamespace(family='H_Abstraction',
                                   product_dicts=[{'family': 'H_Abstraction',
                                                   'r_label_map': {'*1': 0, '*2': 3, '*3': 2}}])
        self.assertEqual(get_h_abs_atoms_from_reaction(reaction=labelled, xyz=xyz), {'A': 0, 'H': 3, 'B': 2})
        self.assertEqual(get_h_abs_atoms(reaction=labelled, xyz=xyz), {'A': 0, 'H': 3, 'B': 2})
        self.assertEqual(_get_h_abs_atoms_from_xyz(xyz), {'H': 1, 'A': 0, 'B': 2})
        unlabelled = SimpleNamespace(family='H_Abstraction')
        self.assertIsNone(get_h_abs_atoms_from_reaction(reaction=unlabelled, xyz=xyz))
        self.assertEqual(get_h_abs_atoms(reaction=unlabelled, xyz=xyz), {'H': 1, 'A': 0, 'B': 2})
        constraints = get_wrapper_constraints(wrapper='crest', reaction=labelled, seed={'xyz': xyz})
        self.assertEqual(constraints['atoms'], (0, 3, 2))

    def test_h_abs_atoms_pick_the_labelled_hydrogen_nearest_to_its_partners(self):
        """
        Of several equivalent hydrogens the atom labels enumerate, the one closest to A and B in
        the seed is taken, and a label set that is not a valid triad in the seed is ignored.
        """
        xyz = str_to_xyz("""C  0.000  0.000  0.000
                            H  0.000  0.000  1.290
                            H  1.028  0.000 -0.363
                            H -0.514  0.890 -0.363
                            H -0.514 -0.890 -0.363
                            O  0.000  0.000  2.650
                            H  0.900  0.000  2.970""")
        def product_dict(r_label_map):
            return {'family': 'H_Abstraction', 'r_label_map': r_label_map}

        reaction = SimpleNamespace(family='H_Abstraction',
                                   product_dicts=[product_dict({'*1': 0, '*2': h, '*3': 5})
                                                  for h in (4, 3, 2, 1)]
                                                 + [product_dict({'*1': 0, '*2': 6, '*3': 5}),
                                                    product_dict({'*1': 0, '*2': 0, '*3': 5})])
        self.assertEqual(get_h_abs_atoms_from_reaction(reaction=reaction, xyz=xyz), {'A': 0, 'H': 1, 'B': 5})
        invalid_only = SimpleNamespace(family='H_Abstraction',
                                       product_dicts=[product_dict({'*1': 0, '*2': 0, '*3': 5}),
                                                      product_dict({'*1': 0, '*3': 5}),
                                                      {}])
        self.assertIsNone(get_h_abs_atoms_from_reaction(reaction=invalid_only, xyz=xyz))
        self.assertEqual(get_h_abs_atoms(reaction=invalid_only, xyz=xyz), {'H': 1, 'A': 0, 'B': 5})

    def test_h_abs_atoms_skip_reverse_discovered_and_foreign_product_dicts(self):
        """
        A product dict discovered in reverse, whose labels index the products, or one of another
        family contributes no candidate, even where its triad would be valid in the seed and win the
        nearest-partner tiebreak.
        """
        xyz = str_to_xyz("""C  0.000  0.000  0.000
                            H  0.000  0.000  1.290
                            H  1.028  0.000 -0.363
                            H -0.514  0.890 -0.363
                            H -0.514 -0.890 -0.363
                            O  0.000  0.000  2.650
                            H  0.900  0.000  2.970""")
        forward = {'family': 'H_Abstraction', 'r_label_map': {'*1': 0, '*2': 2, '*3': 5},
                   'discovered_in_reverse': False}
        reverse = {'family': 'H_Abstraction', 'r_label_map': {'*1': 0, '*2': 1, '*3': 5},
                   'discovered_in_reverse': True}
        foreign = {'family': 'intra_H_migration', 'r_label_map': {'*1': 0, '*2': 1, '*3': 5}}
        reaction = SimpleNamespace(family='H_Abstraction', product_dicts=[reverse, foreign, forward])
        self.assertEqual(get_h_abs_atoms_from_reaction(reaction=reaction, xyz=xyz), {'A': 0, 'H': 2, 'B': 5})
        skipped_only = SimpleNamespace(family='H_Abstraction', product_dicts=[reverse, foreign])
        self.assertIsNone(get_h_abs_atoms_from_reaction(reaction=skipped_only, xyz=xyz))
        self.assertEqual(get_h_abs_atoms(reaction=skipped_only, xyz=xyz), {'H': 1, 'A': 0, 'B': 5})

    def test_get_ts_seeds_unsupported_adapter(self):
        rxn = SimpleNamespace(family='H_Abstraction')
        with self.assertRaises(ValueError):
            get_ts_seeds(reaction=rxn, base_adapter='gcn')

    def test_get_wrapper_constraints_unsupported_wrapper(self):
        rxn = SimpleNamespace(family='H_Abstraction')
        with self.assertRaises(ValueError):
            get_wrapper_constraints(wrapper='foo_wrapper', reaction=rxn, seed={})

    def test_get_wrapper_constraints_crest_no2_ono(self):
        """The NO2 -> ONO constraints pin the breaking C-N, forming C-O, and retained N-O bonds."""
        rxn = ARCReaction(label='R1 <=> P1',
                          r_species=[ARCSpecies(label='R1', smiles='[O-][N+](=O)CC', multiplicity=1)],
                          p_species=[ARCSpecies(label='P1', smiles='CCON=O', multiplicity=1)])
        self.assertEqual(rxn.family, 'intra_NO2_ONO_conversion')
        xyz = rxn.r_species[0].get_xyz()
        seed = {'xyz': xyz, 'family': rxn.family, 'metadata': {}}
        constraints = get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed)
        self.assertIsInstance(constraints, dict)
        self.assertLessEqual({'C', 'N', 'O', 'atoms', 'distance_pairs', 'angle_atoms'}, set(constraints))
        c_atom, n_atom, o_atom = constraints['C'], constraints['N'], constraints['O']
        self.assertEqual(len({c_atom, n_atom, o_atom}), 3)
        self.assertEqual(xyz['symbols'][c_atom], 'C')
        self.assertEqual(xyz['symbols'][n_atom], 'N')
        self.assertEqual(xyz['symbols'][o_atom], 'O')
        self.assertEqual(constraints['atoms'], (c_atom, n_atom, o_atom))
        self.assertEqual(constraints['distance_pairs'],
                         ((c_atom, n_atom), (c_atom, o_atom), (n_atom, o_atom)))
        self.assertEqual(constraints['angle_atoms'], (c_atom, n_atom, o_atom))

    def test_get_wrapper_constraints_crest_no2_ono_explicit_labels(self):
        """Explicit RMG recipe labels on the seed metadata are honored for NO2 -> ONO."""
        rxn = SimpleNamespace(family='intra_NO2_ONO_conversion')
        xyz = str_to_xyz("""C 0.0000 0.0000 0.0000
                            N 1.5000 0.0000 0.0000
                            O 2.1000 1.0000 0.0000
                            O 2.1000 -1.0000 0.0000""")
        for reactive_atoms in ({'*1': 0, '*2': 1, '*3': 2}, {'C': 0, 'N': 1, 'O': 2}):
            with self.subTest(reactive_atoms=reactive_atoms):
                seed = {'xyz': xyz, 'family': rxn.family, 'metadata': {'reactive_atoms': reactive_atoms}}
                self.assertEqual(
                    get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed),
                    {
                        'C': 0,
                        'N': 1,
                        'O': 2,
                        'atoms': (0, 1, 2),
                        'distance_pairs': ((0, 1), (0, 2), (1, 2)),
                        'angle_atoms': (0, 1, 2),
                    },
                )

    def test_get_wrapper_constraints_crest_rejects_invalid_no2_ono_atoms(self):
        """An invalid or incomplete NO2 -> ONO atom assignment returns None without raising."""
        rxn = SimpleNamespace(family='intra_NO2_ONO_conversion')
        xyz = str_to_xyz("""C 0.0000 0.0000 0.0000
                            N 1.5000 0.0000 0.0000
                            O 2.1000 1.0000 0.0000
                            O 2.1000 -1.0000 0.0000""")
        for reactive_atoms in ({'*1': 1, '*2': 0, '*3': 2},
                               {'*1': 0, '*2': 1, '*3': 1},
                               {'*1': 0, '*2': 1, '*3': 9},
                               {'*1': 0, '*2': 1},
                               None):
            with self.subTest(reactive_atoms=reactive_atoms):
                seed = {'xyz': xyz, 'family': rxn.family, 'metadata': {'reactive_atoms': reactive_atoms}}
                self.assertIsNone(get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed))

    def test_intra_no2_ono_conversion_is_registered_for_crest(self):
        """CREST is a registered TS adapter for the intra_NO2_ONO_conversion family."""
        self.assertIn('crest', ts_adapters_by_rmg_family['intra_NO2_ONO_conversion'])


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
