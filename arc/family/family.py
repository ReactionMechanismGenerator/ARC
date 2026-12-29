"""
A module for working with RMG reaction families.
"""

from typing import TYPE_CHECKING
import ast
import functools
import os
import re
import warnings
from itertools import combinations

from arc.common import clean_text, get_logger, is_ring_bond
from arc.exceptions import InvalidAdjacencyListError, RecipeError
from arc.imports import settings
from arc.molecule import Bond, Group, Molecule
from arc.molecule.resonance import generate_resonance_structures_safely

if TYPE_CHECKING:
    from arc.species import ARCSpecies
    from arc.reaction.reaction import ARCReaction

RMG_DB_PATH = settings['RMG_DB_PATH']
ARC_FAMILIES_PATH = settings['ARC_FAMILIES_PATH']

logger = get_logger()

# How many resonance structures of a >20-atom reactant to search for reaction sites in
# generate_unimolecular_products(). ``None`` (the default) searches all of them.
#
# Truncating this is *lossy*, and not only for equivalent Kekule re-drawings: resonance also
# covers N and S chemistries and conjugated allyls, where the later structures expose sites the
# first two do not. Measured over all 112 families with a limit of 2, the fraction of distinct
# product sets never enumerated was 53% for fluorenyl (5 structures), 42% for naphthylethyl (4),
# 46% for 1,3-diphenylallyl (4), 47% for a biphenyl aminyl radical (4), 48% for a biphenyl thiyl
# radical (4) and 71% for a nitro-naphthylmethyl radical (7). This propagates all the way out:
# for [CH2]Cc1cccc2ccccc12 -> [CH2]CC12C=CC1c1ccccc12, a limit of 2 finds no family at all,
# while searching every structure correctly identifies Intra_2+2_cycloaddition_Cd.
#
# Searching all structures costs roughly 2x in this stage alone, but only ~20% end to end
# (8.5 s vs 7.2 s and 13.1 s vs 10.5 s for the two reactions above, over all families), since
# the adjacency-list cache in determine_possible_reaction_products_from_family() absorbs the
# duplicate product graphs the extra structures generate. Set this to an int only where missing
# reaction sites is acceptable in exchange for that ~20%, e.g. a coarse screening pass.
RESONANCE_SEARCH_LIMIT: int | None = None


# A family whose recipe is malformed is cached as its RecipeError, so it is reported once and then unavailable.
REACTION_FAMILY_CACHE: dict[tuple[str, bool], 'ReactionFamily | RecipeError'] = {}

# Pre-compiled regex patterns
ENTRY_PATTERN = re.compile(r'entry\((.*?)\)', re.DOTALL)
LABEL_PATTERN = re.compile(r'label\s*=\s*(["\'])(.*?)\1|label\s*=\s*(\w+)')
GROUP_PATTERN = re.compile(r'group\s*=\s*(?:("""(.*?)"""|"(.*?)"|\'(.*?)\')|(OR\{.*?\}))', re.DOTALL)
REVERSIBLE_PATTERN = re.compile(r'reversible\s*=\s*(True|False)')
OWN_REVERSE_PATTERN = re.compile(r'ownReverse\s*=\s*(True|False)')
RECIPE_PATTERN = re.compile(r'recipe\((.*?)\)', re.DOTALL)
REACTANTS_PATTERN = re.compile(r'reactants\s*=\s*\[(.*?)\]', re.DOTALL)
PRODUCTS_PATTERN = re.compile(r'products\s*=\s*\[(.*?)\]', re.DOTALL)
ACTIONS_PATTERN = re.compile(r'actions\s*=\s*\[(.*?)\]', re.DOTALL)

RADICAL_RECIPE_ACTIONS = ('GAIN_RADICAL', 'LOSE_RADICAL')
BOND_RECIPE_ACTIONS = ('CHANGE_BOND', 'FORM_BOND', 'BREAK_BOND')
ATOM_RECIPE_ACTIONS = ('GAIN_RADICAL', 'LOSE_RADICAL', 'GAIN_CHARGE', 'LOSE_CHARGE', 'GAIN_PAIR', 'LOSE_PAIR')


def get_reaction_family(label: str, consider_arc_families: bool = True) -> 'ReactionFamily':
    """
    A helper function for getting a cached ReactionFamily object.

    A family whose recipe is malformed is logged once at ERROR level, and every lookup of it raises the same error.

    Args:
        label (str): The reaction family label.
        consider_arc_families (bool, optional): Whether to consider ARC's custom families.

    Raises:
        RecipeError: If the family's recipe is malformed.

    Returns:
        ReactionFamily: The ReactionFamily object.
    """
    key = (label, consider_arc_families)
    if key not in REACTION_FAMILY_CACHE:
        try:
            REACTION_FAMILY_CACHE[key] = ReactionFamily(label=label, consider_arc_families=consider_arc_families)
        except RecipeError as e:
            logger.error(f'The {label} family is unavailable for this run: {e}')
            # Cache a bare copy and raise a fresh one per lookup, so no traceback or chained exception keeps frames alive.
            REACTION_FAMILY_CACHE[key] = RecipeError(str(e))
    cached = REACTION_FAMILY_CACHE[key]
    if isinstance(cached, RecipeError):
        raise RecipeError(str(cached))
    return cached


def get_rmg_db_subpath(*parts: str, must_exist: bool = False) -> str:
    """Return a path under the RMG database, handling both source and packaged layouts."""
    if RMG_DB_PATH is None:
        if must_exist:
            raise FileNotFoundError('RMG_DB_PATH is not set; cannot locate the RMG database.')
        return os.path.join('input', *parts)
    candidates = [
        os.path.join(RMG_DB_PATH, 'input', *parts),
        os.path.join(RMG_DB_PATH, *parts),
    ]
    if must_exist:
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
    return candidates[0]


@functools.lru_cache(maxsize=None)
def read_groups_file_lines(label: str, consider_arc_families: bool = True) -> tuple[str, ...]:
    """
    Read the ``groups.py`` file for an RMG/ARC reaction family, cached per process.

    Returns a tuple of lines (immutable) so the cache cannot be mutated by callers.

    Args:
        label (str): The reaction family label.
        consider_arc_families (bool, optional): Whether to consider ARC's custom families.

    Returns:
        tuple[str, ...]: The contents of the groups file, one tuple element per line.
    """
    groups_path = get_rmg_db_subpath('kinetics', 'families', label, 'groups.py', must_exist=True)
    if not os.path.isfile(groups_path):
        if consider_arc_families:
            groups_path = os.path.join(ARC_FAMILIES_PATH, f'{label}.py')
        if not os.path.isfile(groups_path):
            raise FileNotFoundError(f'Could not find the groups file for family {label}')
    with open(groups_path, 'r') as f:
        return tuple(f.readlines())


class ReactionFamily(object):
    """
    A class for representing a reaction family.

    Instances are cached per ``(label, consider_arc_families)`` so the
    family ``groups.py`` file is read and parsed at most once per process.
    The cached object is treated as immutable; do not mutate its public attributes after construction.

    Args:
        label (str): The reaction family label.
        consider_arc_families (bool, optional): Whether to consider ARC's custom families
                                                when searching for the family groups file.

    Attributes:
        label (str): The reaction family label.
    """

    _cache: dict[tuple[str, bool], ReactionFamily] = dict()

    def __new__(cls,
                label: str,
                consider_arc_families: bool = True,
                ):
        if label is None:
            raise ValueError('Cannot initialize a ReactionFamily object without a label')
        key = (label, consider_arc_families)
        cached = cls._cache.get(key)
        if cached is not None:
            return cached
        instance = super().__new__(cls)
        cls._cache[key] = instance
        return instance

    def __init__(self,
                 label: str,
                 consider_arc_families: bool = True,
                 ):
        if getattr(self, '_initialized', False):
            return
        try:
            self._load(label, consider_arc_families)
        except Exception:
            ReactionFamily._cache.pop((label, consider_arc_families), None)
            raise
        self._initialized = True

    def _load(self, label: str, consider_arc_families: bool):
        """
        Read and parse the family groups file.

        Args:
            label (str): The reaction family label.
            consider_arc_families (bool): Whether to consider ARC's custom families.
        """
        self.label = label
        self.groups_as_lines = read_groups_file_lines(label, consider_arc_families)
        self.reversible = is_reversible(self.groups_as_lines)
        self.own_reverse = is_own_reverse(self.groups_as_lines)
        self.non_ring_bonds = get_labeled_bonds(self.groups_as_lines, 'non_ring_bonds', label)
        self.ring_bonds = get_labeled_bonds(self.groups_as_lines, 'ring_bonds', label)
        
        reactant_labels = get_initial_reactant_labels_from_template(self.groups_as_lines)
        all_necessary_entries = get_entries(self.groups_as_lines, entry_labels=reactant_labels, recursive=True)
        self.reactants = get_reactant_groups_from_template(self.groups_as_lines, entries=all_necessary_entries)
        self.entries = all_necessary_entries
        
        self.groups = {}
        for reactant_group in self.reactants:
            for label in reactant_group:
                if label not in self.groups and label in self.entries:
                    self.groups[label] = Group().from_adjacency_list(self.entries[label])
        self.reactant_num = self.get_reactant_num()
        self.product_num = get_product_num(self.groups_as_lines)
        entry_labels = list()
        for reactant_group in self.reactants:
            entry_labels.extend(reactant_group)
        self.entries = get_entries(self.groups_as_lines, entry_labels=entry_labels)
        self.groups_by_label: dict[str, Group] = {
            label: Group().from_adjacency_list(adjlist)
            for label, adjlist in self.entries.items()
        }
        self.actions = get_recipe_actions(self.groups_as_lines, self.label)
        group_atom_labels = {atom.label for group in self.groups_by_label.values() for atom in group.atoms}
        for key, bonds in (('non_ring_bonds', self.non_ring_bonds), ('ring_bonds', self.ring_bonds)):
            unknown = sorted({atom_label for bond in bonds for atom_label in bond} - group_atom_labels)
            if unknown:
                raise RecipeError(f'{key} of family {self.label} uses atom labels {unknown} '
                                  f'that are not in its reactant groups.')
        self.has_a_disconnected_reactant = self.get_has_a_disconnected_reactant()

    def __str__(self):
        """
        A string representation of the object.
        """
        return f'ReactionFamily(label={self.label})'

    def generate_products(self,
                          reactants: list[ARCSpecies],
                          ) -> dict[str | tuple[str, str], list[tuple[list[Molecule], dict[int, str]]]]:
        """
        Generate a list of all the possible reaction products of this family starting from the list of ``reactants``.

        reactant_to_group_maps has the following structure::

            {0: [{'group': 1, 'subgroup': <label of group that is subgraphisomorphic with reactant 0>}, ...],
             1: [{'group': 0, 'subgroup': <label of group that is subgraphisomorphic with reactant 1>}, ...]}

        Args:
            reactants (list[ARCSpecies]): The reactants to generate reaction products for.

        Returns:
            dict[str | tuple[str, str], list[tuple[list[Molecule], dict[int, str]]]]:
                The generated reaction products in different possible reaction paths including iso-teleological paths.
                keys are family group labels used to generate the products,
                values are a list of the corresponding possible products and isomorphic subgraphs.
        """
        if self.reactant_num != len(reactants):
            return dict()
        reactant_to_group_maps = dict()
        for reactant_idx, reactant in enumerate(reactants):
            for groups_idx, group_labels in enumerate(self.reactants):
                for group_label in group_labels:
                    group = self.groups_by_label[group_label]
                    for mol in reactant.mol_list or [reactant.mol]:
                        if not any(a.atomtype for a in mol.atoms):
                            # Update atomtypes if they are missing (e.g., from SMILES)
                            mol.update_atomtypes(log_species=False, raise_exception=False)
                        splits = group.split()
                        if mol.is_subgraph_isomorphic(other=group, save_order=True) \
                                or len(splits) > 1 and any(mol.is_subgraph_isomorphic(other=g, save_order=True) for g in splits):
                            if reactant_idx not in reactant_to_group_maps:
                                reactant_to_group_maps[reactant_idx] = list()
                            reactant_to_group_maps[reactant_idx].append({'group': groups_idx, 'subgroup': group_label})
        if self.reactant_num != len(reactant_to_group_maps.keys()):
            return dict()
        return self.generate_products_by_reactant_groups(reactants=reactants,
                                                         reactant_to_group_maps=reactant_to_group_maps)

    def generate_products_by_reactant_groups(self,
                                             reactants: list[ARCSpecies],
                                             reactant_to_group_maps: dict[int, list[dict[str, int | str]]],
                                             ) -> dict[str | tuple[str, str], list[tuple[list[Molecule], dict[int, str]]]]:
        """
        Generate a list of all the possible reaction products of this family starting from the list of ``reactants``
        and the mapping of reactant indices to family groups.

        Args:
            reactants (list[ARCSpecies]): The reactants to generate reaction products for.
            reactant_to_group_maps (dict[int, list[dict[str, int | str]]]): A dictionary mapping reactant indices
                                                                                  to groups that match them.

        Returns:
            dict[str, list[tuple[list[Molecule], dict[int, str]]]]:
                The generated reaction products.
                Keys are family group labels used to generate the products.
                Values are lists of tuples with entries:
                (0) a list of the corresponding possible reactions, (1) the isomorphic subgraph.
        """
        if len(reactants) == 1:
            return self.generate_unimolecular_products(reactants=reactants,
                                                       reactant_to_group_maps=reactant_to_group_maps)
        elif len(reactants) == 2:
            return self.generate_bimolecular_products(reactants=reactants,
                                                      reactant_to_group_maps=reactant_to_group_maps)
        logger.error(f'Unsupported number of reactants encountered in generate_products_by_reactant_groups: '
                     f'{len(reactants)}')
        return dict()

    def generate_unimolecular_products(self,
                                       reactants: list[ARCSpecies],
                                       reactant_to_group_maps: dict[int, list[dict[str, int | str]]],
                                       ) -> dict[str, list[tuple[list[Molecule], dict[int, str]]]]:
        """
        Generate a list of all the possible unimolecular reaction products of this family starting from
        the list of ``reactants`` and the mapping of reactant indices to family groups.

        Args:
            reactants (list[ARCSpecies]): The reactants to generate reaction products for.
            reactant_to_group_maps (dict[int, list[dict[str, int | str]]]): A dictionary mapping reactant indices
                                                                                  to groups that match them.

        Returns:
            dict[str, list[tuple[list[Molecule], dict[int, str]]]]:
                The generated reaction products.
                Keys are family group labels used to generate the products.
                Values are lists of tuples with entries:
                (0) a list of the corresponding possible reactions, (1) the isomorphic subgraph.
        """
        isomorphic_subgraph_dicts = list()
        reactant_to_group_maps = reactant_to_group_maps[0]
        mol_list = reactants[0].mol_list or [reactants[0].mol]
        if RESONANCE_SEARCH_LIMIT is not None \
                and len(mol_list) > RESONANCE_SEARCH_LIMIT and len(mol_list[0].atoms) > 20:
            mol_list = mol_list[:RESONANCE_SEARCH_LIMIT]
        for mol in mol_list:
            for reactant_to_group_map in reactant_to_group_maps:
                group = self.groups_by_label[reactant_to_group_map['subgroup']]
                isomorphic_subgraphs = mol.find_subgraph_isomorphisms(other=group, save_order=True)
                if len(isomorphic_subgraphs):
                    for isomorphic_subgraph in isomorphic_subgraphs:
                        isomorphic_subgraph_dicts.append(
                            {'mols': [mol],
                             'groups': [group],
                             'subgroup': reactant_to_group_map['subgroup'],
                             'isomorphic_subgraph': {mol.atoms.index(atom): group_atom.label
                                                     for atom, group_atom in isomorphic_subgraph.items()}})
        products_by_group = dict()
        for isomorphic_subgraph_dict in isomorphic_subgraph_dicts:
            try:
                product_lists = self.apply_recipe(mols=isomorphic_subgraph_dict['mols'],
                                                  isomorphic_subgraph=isomorphic_subgraph_dict['isomorphic_subgraph'])
            except ValueError:
                continue
            if product_lists is not None:
                if isomorphic_subgraph_dict['subgroup'] not in products_by_group:
                    products_by_group[isomorphic_subgraph_dict['subgroup']] = list()
                for product_list in product_lists:
                    products_by_group[isomorphic_subgraph_dict['subgroup']].append((product_list,
                                                                                    isomorphic_subgraph_dict['isomorphic_subgraph']))
        return products_by_group

    def generate_bimolecular_products(self,
                                      reactants: list[ARCSpecies],
                                      reactant_to_group_maps: dict[int, list[dict[str, int | str]]],
                                      ) -> dict[tuple[str, str], list[tuple[list[Molecule], dict[int, str]]]]:
        """
        Generate a list of all the possible bimolecular reaction products of this family starting from
        the list of ``reactants`` and the mapping of reactant indices to family groups.
        A template with a single (disconnected) group spanning both reactants is matched piecewise.
        A template with a group per reactant is matched group by group, even if a reactant's own group
        is disconnected (e.g., a hydroxide-water cluster species).

        reactant_to_group_maps has the following structure::

            {0: [{'group': 1, 'subgroup': <label of group that is subgraphisomorphic with reactant 0>}, ...],
             1: [{'group': 0, 'subgroup': <label of group that is subgraphisomorphic with reactant 1>}, ...]}

        Args:
            reactants (list[ARCSpecies]): The reactants to generate reaction products for.
            reactant_to_group_maps (dict[int, list[dict[str, int | str]]]): A dictionary mapping reactant indices
                                                                                  to groups that match them.

        Returns:
            dict[tuple[str, str], list[tuple[list[Molecule], dict[int, str]]]]:
                The generated reaction products.
                Keys are family group labels used to generate the products.
                Values are lists of tuples with entries:
                (0) a list of the corresponding possible reactions, (1) the isomorphic subgraph.
        """
        if list(reactant_to_group_maps.keys()) != [0, 1]:
            return dict()
        isomorphic_subgraph_dicts = list()
        for mol_1 in reactants[0].mol_list or [reactants[0].mol]:
            for mol_2 in reactants[1].mol_list or [reactants[1].mol]:
                splits = self.groups_by_label[reactant_to_group_maps[0][0]['subgroup']].split()
                if len(self.reactants) == 1 and len(splits) > 1:
                    for i in [0, 1]:
                        isomorphic_subgraphs_1 = mol_1.find_subgraph_isomorphisms(other=splits[i], save_order=True)
                        isomorphic_subgraphs_2 = mol_2.find_subgraph_isomorphisms(other=splits[not i], save_order=True)
                        if len(isomorphic_subgraphs_1) and len(isomorphic_subgraphs_2):
                            for isomorphic_subgraph_1 in isomorphic_subgraphs_1:
                                for isomorphic_subgraph_2 in isomorphic_subgraphs_2:
                                    isomorphic_subgraph_dicts.append(
                                        {'mols': [mol_1, mol_2],
                                         'subgroups': reactant_to_group_maps[0][0]['subgroup'],
                                         'isomorphic_subgraph': get_isomorphic_subgraph(isomorphic_subgraph_1,
                                                                                        isomorphic_subgraph_2,
                                                                                        mol_1,
                                                                                        mol_2)})
                    continue
                for reactant_to_group_map_1 in reactant_to_group_maps[0]:
                    group_1 = self.groups_by_label[reactant_to_group_map_1['subgroup']]
                    for reactant_to_group_map_2 in reactant_to_group_maps[1]:
                        group_2 = self.groups_by_label[reactant_to_group_map_2['subgroup']]
                        isomorphic_subgraphs_1 = mol_1.find_subgraph_isomorphisms(other=group_1, save_order=True)
                        isomorphic_subgraphs_2 = mol_2.find_subgraph_isomorphisms(other=group_2, save_order=True)
                        
                        if len(isomorphic_subgraphs_1) and len(isomorphic_subgraphs_2):
                            for isomorphic_subgraph_1 in isomorphic_subgraphs_1:
                                for isomorphic_subgraph_2 in isomorphic_subgraphs_2:
                                    # Create the combined isomorphic subgraph.
                                    # Note: get_isomorphic_subgraph needs to know which subgraph corresponds to which template index.
                                    # It assumes mol_1 corresponds to the first group match and mol_2 to the second.
                                    # The labels are already inside the group_atom.label.
                                    
                                    isomorphic_subgraph_dicts.append(
                                        {'mols': [mol_1, mol_2],
                                         'subgroups': (reactant_to_group_map_1['subgroup'],
                                                       reactant_to_group_map_2['subgroup']),
                                         'isomorphic_subgraph': get_isomorphic_subgraph(isomorphic_subgraph_1,
                                                                                        isomorphic_subgraph_2,
                                                                                        mol_1,
                                                                                        mol_2)})
        products_by_group = dict()
        for isomorphic_subgraph_dict in isomorphic_subgraph_dicts:
            try:
                product_lists = self.apply_recipe(mols=isomorphic_subgraph_dict['mols'],
                                                  isomorphic_subgraph=isomorphic_subgraph_dict['isomorphic_subgraph'])
            except ValueError:
                continue
            if product_lists is not None:
                if isomorphic_subgraph_dict['subgroups'] not in products_by_group:
                    products_by_group[isomorphic_subgraph_dict['subgroups']] = list()
                for product_list in product_lists:
                    products_by_group[isomorphic_subgraph_dict['subgroups']].append((product_list,
                                                                                     isomorphic_subgraph_dict['isomorphic_subgraph']))
        return products_by_group

    def apply_recipe(self,
                     mols: list[Molecule],
                     isomorphic_subgraph: dict[int, str],
                     ) -> list[list[Molecule]] | None:
        """
        Apply the family recipe to the given reactant molecules and return all possible product sets.

        Merges the reactant molecules into a single structure, applies each action in the recipe,
        then splits the result into disconnected fragments. If the number of fragments matches
        ``product_num``, a single product set is returned. If more fragments are produced than
        ``product_num`` and a reactant of the family is a disconnected species (e.g., a hydroxide-water
        cluster, see ``has_a_disconnected_reactant``), all valid ways of grouping the fragments into
        ``product_num`` products are returned, from which the caller selects the set that is isomorphic
        to the expected products. Otherwise, more fragments than ``product_num`` give no product set.

        Args:
            mols (list[Molecule]): The reactant molecule(s).
            isomorphic_subgraph (dict[int, str]): Mapping of atom indices to group atom labels
                                                  representing the matched subgraph.

        Raises:
            ValueError: If an invalid action is encountered.

        Returns:
            list[list[Molecule]] | None: A list of candidate product sets, where each set is a
                                         list of ``product_num`` molecules. Returns ``None`` if
                                         the recipe cannot produce the expected number of products.
        """
        structure = Molecule()
        for mol in mols:
            structure = structure.merge(mol.copy(deep=True))
        structure = add_labels_to_molecule(structure, isomorphic_subgraph)
        if not self._meets_ring_constraints(structure):
            return None
        for action in self.actions:
            if action[0] in ['CHANGE_BOND', 'FORM_BOND', 'BREAK_BOND']:
                structure.reset_connectivity_values()
                label_1, info, label_2 = action[1:]
                labeled_1 = structure.get_labeled_atoms(label_1)
                atom_1 = labeled_1[0] if labeled_1 else None
                if label_1 == label_2 and len(labeled_1) >= 2:
                    # Same label on two different atoms (e.g., R_Recombination: * + * → *-*)
                    atom_2 = labeled_1[1]
                else:
                    labeled_2 = structure.get_labeled_atoms(label_2)
                    atom_2 = labeled_2[0] if labeled_2 else None
                if atom_1 is None or atom_2 is None or atom_1 is atom_2:
                    raise ValueError('Invalid atom labels in reaction recipe.')
                if action[0] == 'CHANGE_BOND':
                    if not structure.has_bond(atom_1, atom_2):
                        raise ValueError('Attempted to change a nonexistent bond.')
                    bond = structure.get_bond(atom_1, atom_2)
                    if bond.is_benzene():
                        structure.props['validAromatic'] = False
                    atom_1.apply_action(['CHANGE_BOND', label_1, info, label_2])
                    atom_2.apply_action(['CHANGE_BOND', label_1, info, label_2])
                    bond.apply_action(['CHANGE_BOND', label_1, info, label_2])
                elif action[0] == 'FORM_BOND':
                    if structure.has_bond(atom_1, atom_2):
                        raise ValueError('Attempted to create an existing bond.')
                    if info != 1:
                        raise ValueError(f'Attempted to create bond of type {info}')
                    bond = Bond(atom_1, atom_2, order=info)
                    structure.add_bond(bond)
                    atom_1.apply_action(['FORM_BOND', label_1, info, label_2])
                    atom_2.apply_action(['FORM_BOND', label_1, info, label_2])
                elif action[0] == 'BREAK_BOND':
                    if not structure.has_bond(atom_1, atom_2):
                        raise ValueError('Attempted to remove a nonexistent bond.')
                    bond = structure.get_bond(atom_1, atom_2)
                    structure.remove_bond(bond)
                    atom_1.apply_action(['BREAK_BOND', label_1, info, label_2])
                    atom_2.apply_action(['BREAK_BOND', label_1, info, label_2])
            elif action[0] in ['LOSE_RADICAL', 'GAIN_RADICAL', 'LOSE_PAIR', 'GAIN_PAIR']:
                label, change = action[1:]
                change = int(change)
                labeled_atoms = structure.get_labeled_atoms(label)
                if not labeled_atoms:
                    raise ValueError(f'Unable to find atom with label "{label}" while applying reaction recipe.')
                for atom in labeled_atoms:
                    atom.apply_action([action[0], label, change])
            else:
                raise ValueError(f'Unknown action "{action[0]}" encountered.')
        if 'validAromatic' in structure.props and not structure.props['validAromatic']:
            structure.kekulize()
        for atom in structure.atoms:
            atom.update_charge()
        structures = structure.split()
        if len(structures) < self.product_num:
            return None
        updated_structures = list()
        for s in structures:
            s.update(log_species=False, raise_atomtype_exception=False, sort_atoms=False)
            updated_structures.append(s)
        if len(updated_structures) == self.product_num:
            return [updated_structures]
        if not self.has_a_disconnected_reactant:
            return None
        return self._get_merged_product_sets(updated_structures)

    def _get_merged_product_sets(self, structures: list[Molecule]) -> list[list[Molecule]] | None:
        """
        Generate all candidate product sets by partitioning disconnected fragments into groups.

        Called when the number of fragments produced after applying the recipe exceeds
        ``product_num``. Enumerates all ways to assign the fragments into ``product_num``
        non-empty groups, merging the fragments within each group into a single
        (potentially disconnected) molecule. The caller is responsible for selecting
        the candidate set that is isomorphic to the expected reaction products.

        Args:
            structures (list[Molecule]): The disconnected molecular fragments produced after
                                         splitting the post-recipe structure.

        Returns:
            list[list[Molecule]] | None: A list of candidate product sets, each containing
                                         ``product_num`` molecules. Returns ``None`` if no
                                         valid partitioning can be generated.
        """
        n = len(structures)
        k = self.product_num
        result = []

        def partition(remaining, num_groups):
            if num_groups == 1:
                yield [remaining]
                return
            for size in range(1, len(remaining) - num_groups + 2):
                for combo in combinations(remaining, size):
                    if combo[0] != remaining[0]:
                        continue
                    rest = [i for i in remaining if i not in combo]
                    for tail in partition(rest, num_groups - 1):
                        yield [list(combo)] + tail

        for groups in partition(list(range(n)), k):
            product_set = []
            for indices in groups:
                frags = [structures[i] for i in indices]
                if len(frags) == 1:
                    product_set.append(frags[0])
                else:
                    merged = frags[0].copy(deep=True)
                    for frag in frags[1:]:
                        merged = merged.merge(frag.copy(deep=True))
                    merged.update(log_species=False, raise_atomtype_exception=False, sort_atoms=False)
                    product_set.append(merged)
            result.append(product_set)

        return result if result else None

    def _meets_ring_constraints(self, structure: Molecule) -> bool:
        """
        Check whether the labeled reactant structure meets the ring constraints of the family: none of its
        ``non_ring_bonds`` is in a ring, and all of its ``ring_bonds`` are.

        Args:
            structure (Molecule): The labeled reactant structure.

        Returns:
            bool: Whether the ring constraints are met.
        """
        def is_labeled_ring_bond(label_1: str, label_2: str) -> bool:
            atoms_1, atoms_2 = structure.get_labeled_atoms(label_1), structure.get_labeled_atoms(label_2)
            return bool(atoms_1 and atoms_2 and is_ring_bond(structure, atoms_1[0], atoms_2[0]))

        return not any(is_labeled_ring_bond(*bond) for bond in self.non_ring_bonds) \
            and all(is_labeled_ring_bond(*bond) for bond in self.ring_bonds)

    def get_has_a_disconnected_reactant(self) -> bool:
        """
        Determine whether a reactant of this family is a disconnected species (e.g., a hydroxide-water cluster),
        i.e., whether the template of a multi-reactant family has a group per reactant and one of them is disconnected.
        Only ARC's own families (in ``ARC_FAMILIES_PATH``) with more than one reactant are considered; ``False`` is
        returned for any other family. For a family with a disconnected reactant, ``apply_recipe`` merges the extra
        fragments left by the recipe into ``product_num`` products.

        Returns:
            bool: Whether a reactant of this family is a disconnected species.
        """
        if not os.path.isfile(os.path.join(ARC_FAMILIES_PATH, f'{self.label}.py')):
            return False
        if self.reactant_num < 2 or len(self.reactants) != self.reactant_num:
            return False
        return any(len(self.groups_by_label[label].split()) > 1
                   for reactant_group in self.reactants for label in reactant_group if label in self.groups_by_label)

    def get_reactant_num(self) -> int:
        """
        Get the number of reactants for this family.
        Uses the explicit ``reactantNum`` value from the groups file if available,
        otherwise infers from the template group structure.

        Returns:
            int: The number of reactants.
        """
        for line in self.groups_as_lines:
            stripped = line.strip()
            if stripped.startswith('reactantNum'):
                match = re.search(r'reactantNum\s*=\s*(\d+)', stripped)
                if match:
                    return int(match.group(1))
        if len(self.reactants) == 1:
            group = self.groups[self.reactants[0][0]]
            groups = group.split()
            return len(groups)
        else:
            return len(self.reactants)


def get_reaction_family_products(rxn: ARCReaction,
                                 rmg_family_set: list[str] | str | None = None,
                                 consider_rmg_families: bool = True,
                                 consider_arc_families: bool = True,
                                 discover_own_reverse_rxns_in_reverse: bool = False,
                                 dropped_families: dict[str, str] | None = None,
                                 ) -> list[dict]:
    """
    Determine the RMG reaction family for a given ARC reaction by generating corresponding product dicts.

    Args:
        rxn (ARCReaction): The ARC reaction object.
        rmg_family_set (list[str] | str, optional): The RMG family set to use from
                                                          RMG-database/input/kinetics/families/recommended.py.
                                                          Can be a name of a defined set, or a list
                                                          of explicit family labels to consider.
                                                          Note that 'all' skips family sets whose label contains
                                                          'surface' and surface family directories, but still
                                                          includes an individual surface family that a set with a
                                                          non-surface label lists (e.g. the electrochem set's
                                                          Surface_Proton_Electron_Reduction_* families).
                                                          ``None`` (the default) means ``settings['rmg_family_set']``,
                                                          read on every call.
        consider_rmg_families (bool, optional): Whether to consider RMG's families.
        consider_arc_families (bool, optional): Whether to consider ARC's custom families.
        discover_own_reverse_rxns_in_reverse (bool, optional): Whether to discover reactions belonging to a family
                                                               which is its own reverse (its template applied in
                                                               reverse is the same) from both directions.
                                                               ``True`` will cause the function to discover reactions
                                                               in both directions, ``False`` will cause the function
                                                               to discover reactions only in the forward direction.
                                                               Reverse-discovered matches that this flag admits are
                                                               still dropped by prioritize_family_product_dicts()
                                                               whenever a forward match exists, so the flag only
                                                               widens the result for a reaction that no family
                                                               matches in the forward direction.
        dropped_families (dict[str, str], optional): If given, filled with the families that matched after the
                                                     direction gate but were then dropped, mapped to the gate
                                                     that dropped them (see prioritize_family_product_dicts()).

    Returns:
        list[dict]: The list of product dictionaries with the reaction family label, ordered and filtered
                    by prioritize_family_product_dicts(), so that the first entry is the family match to use.
                    Keys are: 'family', 'group_labels', 'products', 'r_label_map', 'p_label_map',
                    'own_reverse', 'discovered_in_reverse'.
    """
    family_labels = get_all_families(rmg_family_set=rmg_family_set,
                                     consider_rmg_families=consider_rmg_families,
                                     consider_arc_families=consider_arc_families)
    product_dicts = list()
    # Pre-build the flipped reaction and the product copies once; guard against ValueError from
    # to_smiles() (e.g. when openbabel is unavailable) so we can fall back to lazy creation per family.
    # Only the *product* copies are reused across families. Reactant copies are deliberately rebuilt
    # per call: generate_products() mutates them, and reusing a mutated set leaks state into the next
    # family, which made the resulting atom map depend on family iteration order (and so on
    # PYTHONHASHSEED -- it produced a chemically wrong map for CH2CH2NH2 <=> CH3CH2NH on 2 of 8 seeds).
    try:
        flipped_rxn = rxn.flip_reaction(report_family=False)
        fwd_products = rxn.get_reactants_and_products(return_copies=True)[1]
        rev_products = flipped_rxn.get_reactants_and_products(return_copies=True)[1]
    except (KeyError, ValueError, InvalidAdjacencyListError) as e:
        logger.debug(f'Could not pre-build flipped reaction copies: {type(e).__name__}: {e}')
        flipped_rxn = fwd_products = rev_products = None
    # Shared adjacency-list → bool caches for check_product_isomorphism: one per direction.
    # Families appearing multiple times in the family list (e.g. due to 'all' including both
    # RMG and ARC copies) share results for the same template-product graph across calls.
    fwd_iso_cache: dict[tuple, bool] = {}
    rev_iso_cache: dict[tuple, bool] = {}
    unavailable_families: dict[str, str] = {}
    for family_label in family_labels:
        try:
            # Forward:
            products = determine_possible_reaction_products_from_family(rxn=rxn,
                                                                        family_label=family_label,
                                                                        consider_arc_families=consider_arc_families,
                                                                        reverse=False,
                                                                        p_species=fwd_products,
                                                                        iso_cache=fwd_iso_cache,
                                                                        )
            if len(products):
                product_dicts.extend(filter_products_by_reaction(rxn=rxn, product_dicts=products,
                                                                  p_species=fwd_products))

            # Reverse:
            if flipped_rxn is None:
                flipped_rxn = rxn.flip_reaction(report_family=False)
                rev_products = flipped_rxn.get_reactants_and_products(return_copies=True)[1]
            products = determine_possible_reaction_products_from_family(rxn=flipped_rxn,
                                                                        family_label=family_label,
                                                                        consider_arc_families=consider_arc_families,
                                                                        reverse=True,
                                                                        p_species=rev_products,
                                                                        iso_cache=rev_iso_cache,
                                                                        )
            if len(products):
                filtered_products = filter_products_by_reaction(rxn=flipped_rxn, product_dicts=products,
                                                                 p_species=rev_products)
                if not discover_own_reverse_rxns_in_reverse:
                    product_dicts.extend([prod for prod in filtered_products if not prod['own_reverse']])
                else:
                    product_dicts.extend(filtered_products)
        except RecipeError as e:
            unavailable_families[family_label] = str(e)
        except (KeyError, ValueError, InvalidAdjacencyListError) as e:
            logger.debug(f'Skipping family {family_label} due to unsupported group definition: {type(e).__name__}: {e}')
    for family_label, cause in unavailable_families.items():
        if family_label not in rxn.unavailable_families:
            logger.warning(f'Reaction {rxn.label} was not checked against the {family_label} family, '
                           f'which is unavailable: {cause}')
        rxn.unavailable_families[family_label] = cause
    return prioritize_family_product_dicts(rxn=rxn,
                                           product_dicts=product_dicts,
                                           consider_arc_families=consider_arc_families,
                                           dropped_families=dropped_families,
                                           )


def has_radical_recipe_action(actions: list[list]) -> bool:
    """
    Determine whether a family recipe changes the number of unpaired electrons of any of its labeled atoms.

    Args:
        actions (list[list]): The recipe actions of a reaction family.

    Returns:
        bool: Whether the recipe contains a ``GAIN_RADICAL`` or a ``LOSE_RADICAL`` action.
    """
    return any(action[0] in RADICAL_RECIPE_ACTIONS for action in actions)


def count_recipe_bond_changes(actions: list[list]) -> tuple[int, int]:
    """
    Count the bond changes a family recipe prescribes.

    Args:
        actions (list[list]): The recipe actions of a reaction family.

    Returns:
        tuple[int, int]: The number of bonds the recipe forms or breaks,
                         and the number of bonds the recipe changes the order of.
    """
    formed_or_broken = len([action for action in actions if action[0] in ('FORM_BOND', 'BREAK_BOND')])
    changed = len([action for action in actions if action[0] == 'CHANGE_BOND'])
    return formed_or_broken, changed


def get_recipe_center(product_dict: dict, actions: list[list]) -> frozenset[int]:
    """
    Get the reaction center of a family match: the reactant atoms that its family recipe acts on.

    Template labels that no recipe action names (e.g., the ring-path atoms of Intra_RH_Add_Exocyclic)
    are not part of the center. A label that the template gives to several atoms (e.g., the two '*' atoms of
    R_Recombination) is stored with a suffix ('*', '*_2'), and all of its atoms are part of the center.

    Args:
        product_dict (dict): A family product dictionary.
        actions (list[list]): The recipe actions of that family.

    Returns:
        frozenset[int]: The reactant atom indices the recipe acts on.
    """
    label_map = product_dict.get('r_label_map') or dict()
    recipe_labels = {entry for action in actions for entry in action[1:] if isinstance(entry, str) and entry.startswith('*')}
    return frozenset(index for label, index in label_map.items() if re.sub(r'_\d+$', '', label) in recipe_labels)


def get_recipe_bond_changes(product_dict: dict, actions: list[list]) -> frozenset[tuple]:
    """
    Get the bonds a family match forms, breaks, or changes the order of, as reactant atom index pairs.

    Two matches with the same bond changes describe the same reaction channel and give the same atom map.
    An action between two atoms that share a label (e.g., ['FORM_BOND', '*', 1, '*'] of R_Recombination)
    joins the atom stored as '*' with the one stored as '*_2'.

    Args:
        product_dict (dict): A family product dictionary.
        actions (list[list]): The recipe actions of that family.

    Returns:
        frozenset[tuple]: Entries of (action name, frozenset of the two atom indices, order change).
                          Empty if the label map does not cover the recipe.
    """
    label_map = product_dict.get('r_label_map') or dict()
    changes = set()
    for action in actions:
        if action[0] in ('FORM_BOND', 'BREAK_BOND', 'CHANGE_BOND'):
            second = f'{action[3]}_2' if action[3] == action[1] else action[3]
            if action[1] not in label_map or second not in label_map:
                return frozenset()
            changes.add((action[0], frozenset((label_map[action[1]], label_map[second])),
                         action[2] if action[0] == 'CHANGE_BOND' else None))
    return frozenset(changes)


def get_subsumed_families(product_dicts: list[dict],
                          actions_by_family: dict[str, list[list]],
                          ) -> set[str]:
    """
    Get the families whose match is described more fully by another family's match of the same reaction.

    The reaction center of a match is the set of reactant atoms its family recipe acts on (get_recipe_center()).
    A family is subsumed when the reaction center of one of its matches is a strict subset of the
    reaction center of a match of another family, unless a center of that other family is in turn a
    strict subset of a center of the first one, directly or through other families (families that contain
    each other through different matches are tied with each other, while each may still subsume a third family). Both matches give the
    reaction's products, so the other family describes the same change and accounts for more of the
    atoms that take part in it, e.g., the [3,3] shift of 6_membered_central_C-C_shift subsumes the [1,3]
    shift that 1,3_sigmatropic_rearrangement finds in a Cope rearrangement. Equal or partly overlapping
    centers subsume nothing, and a match with an empty center is never compared.

    Args:
        product_dicts (list[dict]): The family product dictionaries of one reaction, all in one index space.
        actions_by_family (dict[str, list[list]]): The recipe actions of every family in ``product_dicts``.

    Returns:
        set[str]: The labels of the subsumed families.
    """
    centers = dict()
    for product_dict in product_dicts:
        center = get_recipe_center(product_dict, actions_by_family[product_dict['family']])
        if len(center):
            centers.setdefault(product_dict['family'], list()).append(center)
    contains = {(larger, smaller) for larger, larger_centers in centers.items()
                for smaller, smaller_centers in centers.items() if larger != smaller
                and any(small < large for small in smaller_centers for large in larger_centers)}
    for middle in centers:
        contains |= {(larger, smaller) for larger, inner in contains if inner == middle
                     for outer, smaller in contains if outer == middle and larger != smaller}
    return {smaller for larger, smaller in contains if (smaller, larger) not in contains}


def get_undecided_family_ties(product_dicts: list[dict],
                              consider_arc_families: bool = True,
                              head: str | None = None,
                              ) -> list[str]:
    """
    Get the families that tie with the first-ranked family without the most specific family rule deciding it.

    ``product_dicts`` is the ranked output of prioritize_family_product_dicts(). Another family ties with the
    first one when it is not subsumed (get_subsumed_families()) and none of its matches has the same bond
    changes (get_recipe_bond_changes()) as a match of the first family: the two families then describe
    different reaction channels to the same products, and only the bond-change counts or the family order
    chose between them. A family that shares a channel with the first one is not tied by its other matches,
    which are usually the same channel on symmetry-equivalent atoms (e.g., the two radical N atoms of NCN).
    A family whose recipe cannot be read is reported as tied. A ``head`` family other than the first-ranked one
    (e.g., a family kept from a restart file) ties in the same way, unless it is itself subsumed: then the rule
    decided against it, and nothing ties with it.

    Args:
        product_dicts (list[dict]): The ranked family product dictionaries of one reaction.
        consider_arc_families (bool, optional): Whether ARC's custom families were considered.
        head (str, optional): The family used for the reaction. Defaults to the first-ranked family.

    Returns:
        list[str]: The tied families, in ranked order, without the head family.
    """
    families = list(dict.fromkeys(product_dict['family'] for product_dict in product_dicts))
    if len(families) < 2:
        return list()
    try:
        actions_by_family = {family: get_reaction_family(label=family, consider_arc_families=consider_arc_families).actions
                             for family in families}
    except (FileNotFoundError, KeyError, ValueError, InvalidAdjacencyListError):
        return [family for family in families if family != (head or families[0])]
    subsumed = get_subsumed_families(product_dicts, actions_by_family)
    head = head or families[0]
    if head in subsumed:
        return list()
    head_changes = {get_recipe_bond_changes(product_dict, actions_by_family[head])
                    for product_dict in product_dicts if product_dict['family'] == head} - {frozenset()}
    tied = list()
    for family in families:
        if family == head or family in subsumed:
            continue
        changes = {get_recipe_bond_changes(product_dict, actions_by_family[family])
                   for product_dict in product_dicts if product_dict['family'] == family} - {frozenset()}
        if not len(changes & head_changes):
            tied.append(family)
    return tied


def prioritize_family_product_dicts(rxn: ARCReaction,
                                    product_dicts: list[dict],
                                    consider_arc_families: bool = True,
                                    dropped_families: dict[str, str] | None = None,
                                    ) -> list[dict]:
    """
    Order family product dictionaries so that the first entry is the family match to use,
    and drop the entries that must not be used.

    An entry discovered in the reverse direction carries an atom label map in the index space of the
    flipped reaction, so all such entries are dropped whenever at least one entry was discovered in the
    forward direction (the direction gate). This gate reads only ``discovered_in_reverse`` and is therefore
    applied even when a family recipe cannot be read. If any of the reactants carries unpaired electrons,
    only the entries whose family recipe gains or loses a radical are kept, provided that this keeps at least
    one entry and drops at least one (the radical gate). The remaining entries of the families that
    get_subsumed_families() finds to be subsumed by another family's match (by the atoms their recipes act on)
    are placed after all other entries, so the most specific family is used. Within these two groups, entries are ordered by the number
    of bonds their family recipe forms or breaks, then by the number of bonds it changes the order of, then by
    the order in which the families were considered, which is the order of ``get_all_families()``. Entries of
    the same family keep their relative order. The radical gate and the bond-change ordering need the family
    recipes, so an unreadable recipe leaves the direction-gated entries in the order they were discovered in.

    Args:
        rxn (ARCReaction): The ARC reaction object.
        product_dicts (list[dict]): The family product dictionaries to order.
        consider_arc_families (bool, optional): Whether ARC's custom families were considered.
        dropped_families (dict[str, str], optional): If given, filled with the families that passed the
                                                     direction gate and were dropped by the radical gate,
                                                     mapped to ``'radical gate'``.

    Returns:
        list[dict]: The ordered product dictionaries.
    """
    forward_dicts = [product_dict for product_dict in product_dicts
                     if not product_dict['discovered_in_reverse']]
    if len(forward_dicts):
        product_dicts = forward_dicts
    if len(product_dicts) < 2:
        return product_dicts
    family_order, actions_by_family = dict(), dict()
    for product_dict in product_dicts:
        family_label = product_dict['family']
        if family_label in family_order:
            continue
        try:
            actions_by_family[family_label] = get_reaction_family(
                label=family_label, consider_arc_families=consider_arc_families).actions
        except (FileNotFoundError, KeyError, ValueError, InvalidAdjacencyListError) as e:
            logger.warning(f'Could not read the recipe of the {family_label} family, so the family match of '
                           f'reaction {rxn.label} is chosen by the discovery order alone: {type(e).__name__}: {e}')
            return product_dicts
        family_order[family_label] = len(family_order)
    if any(spc.multiplicity is not None and spc.multiplicity > 1 for spc in rxn.r_species):
        radical_dicts = [product_dict for product_dict in product_dicts
                         if has_radical_recipe_action(actions_by_family[product_dict['family']])]
        if len(radical_dicts) and len(radical_dicts) < len(product_dicts):
            if dropped_families is not None:
                kept = {product_dict['family'] for product_dict in radical_dicts}
                dropped_families.update({family: 'radical gate' for family in family_order if family not in kept})
            product_dicts = radical_dicts
    subsumed = get_subsumed_families(product_dicts, actions_by_family)
    return sorted(product_dicts,
                  key=lambda product_dict: (product_dict['family'] in subsumed,
                                            *count_recipe_bond_changes(actions_by_family[product_dict['family']]),
                                            family_order[product_dict['family']]))


def _product_graph_key(mols: list[Molecule]) -> tuple:
    """
    Build a cache key identifying a set of product molecules by graph alone.

    ``Molecule.to_adjacency_list()`` writes each atom's reaction-site label
    (``*1``, ``*2``, ...) into a column of its own, so using it verbatim keys on
    the template match as well as on the graph. Atom equivalence in
    ``is_isomorphic()`` ignores labels, so two candidates that differ only in
    where the labels landed must share one entry. The label column is therefore
    dropped token-wise rather than by regex: substituting it out textually would
    leave the remaining columns ragged and re-split the very keys this merges.

    In practice this rarely changes the hit rate -- label placement and atom
    ordering co-vary, so the ordering usually separates the candidates anyway --
    but it makes the key mean what the cache assumes it means, and keeps that
    true if product atom ordering is ever canonicalized.

    Args:
        mols (list[Molecule]): The product molecules.

    Returns:
        tuple: A hashable, label-independent key.
    """
    keys = list()
    for mol in mols:
        lines = list()
        for line in mol.to_adjacency_list().splitlines():
            tokens = line.split()
            if len(tokens) > 1 and tokens[0].isdigit() and tokens[1].startswith('*'):
                del tokens[1]
            lines.append(' '.join(tokens))
        keys.append('\n'.join(lines))
    return tuple(keys)


def determine_possible_reaction_products_from_family(rxn: ARCReaction,
                                                     family_label: str,
                                                     consider_arc_families: bool = True,
                                                     reverse: bool = False,
                                                     p_species: list | None = None,
                                                     iso_cache: dict | None = None,
                                                     ) -> list[dict]:
    """
    Determine the possible reaction products for a given ARC reaction and a given RMG reaction family.

    Structure of the returned product_dicts::

        [{'family': str: Family label,
          'group_labels': tuple[str, str]: Group labels used to generate the products,
          'products': list[Molecule]: The generated products,
          'r_label_map': dict[str, int]: Mapping of reactant atom indices to labels,
          'p_label_map': dict[str, int]: Mapping of product labels to atom indices
                                         (refers to the given 'products' in this dict
                                         and not to the products of the original reaction),
          'own_reverse': bool: Whether the family's template also represents its own reverse,
          'discovered_in_reverse': bool: Whether the reaction was discovered in reverse},
         ]

    Args:
        rxn (ARCReaction): The ARC reaction object.
        family_label (str): The reaction family label.
        consider_arc_families (bool, optional): Whether to consider ARC's custom families.
        reverse (bool, optional): Whether the reaction is in reverse.
        p_species (list, optional): Pre-built product species copies for isomorphism check.
                                    When provided, skips the internal get_reactants_and_products() call
                                    inside isomorphic_products. The caller must ensure these are not mutated.
        iso_cache (dict, optional): Shared adjacency-list → bool cache for check_product_isomorphism.
                                    When provided, results are shared across multiple calls with the same
                                    p_species (e.g., across all families in get_reaction_family_products).
                                    The caller owns the dict and must NOT share it across different p_species.

    Returns:
        list[dict]: A list of dictionaries, each containing the family label, the group labels, the products,
                    and whether the family's template also represents its own reverse.
    """
    product_dicts = list()
    family = get_reaction_family(label=family_label, consider_arc_families=consider_arc_families)
    # A fresh reactant copy per call: generate_products() mutates it.
    products = family.generate_products(reactants=rxn.get_reactants_and_products(return_copies=True)[0])
    if products:
        if p_species is None:
            p_species = rxn.get_reactants_and_products(return_copies=True)[1]
        if iso_cache is None:
            iso_cache = {}
        for group_labels, product_lists in products.items():
            for product_list in product_lists:
                template_mols, r_label_dict = product_list[0], product_list[1]
                # Cache check_product_isomorphism by adjacency-list key. generate_products()
                # emits many candidates that share a product graph, and the isomorphism result
                # depends only on that graph, so it is computed once per unique graph.
                adj_key = _product_graph_key(template_mols)
                if adj_key in iso_cache:
                    if not iso_cache[adj_key]:
                        continue
                else:
                    result = check_product_isomorphism(products=template_mols, p_species=p_species)
                    iso_cache[adj_key] = result
                    if not result:
                        continue
                # Build r_label_map preserving duplicate labels by suffixing
                # (e.g., R_Recombination has two atoms labeled '*' → '*' and '*_2').
                r_label_map = {}
                for key, val in r_label_dict.items():
                    if not val:
                        continue
                    label = val
                    suffix = 2
                    while label in r_label_map:
                        label = f'{val}_{suffix}'
                        suffix += 1
                    r_label_map[label] = key
                offsets = [0]
                for mol in template_mols:
                    offsets.append(offsets[-1] + len(mol.atoms))
                p_label_map: dict[str, int] = dict()
                for i, mol in enumerate(template_mols):
                    base = offsets[i]
                    for j, atom in enumerate(mol.atoms):
                        if atom.label:
                            label = atom.label
                            suffix = 2
                            while label in p_label_map:
                                label = f'{atom.label}_{suffix}'
                                suffix += 1
                            p_label_map[label] = base + j
                product_dicts.append({
                    'family': family_label,
                    'group_labels': group_labels,
                    'products': template_mols,
                    'r_label_map': r_label_map,
                    'p_label_map': p_label_map,
                    'own_reverse': family.own_reverse,
                    'discovered_in_reverse': reverse,
                })
    return product_dicts


def filter_products_by_reaction(rxn: ARCReaction,
                                product_dicts: list[dict],
                                p_species: list | None = None,
                                ) -> list[dict]:
    """
    Filter the possible reaction products by the ARC reaction.

    Args:
        rxn (ARCReaction): The ARC reaction object.
        product_dicts (list[dict]): A list of dictionaries, each containing the family label, the group labels,
                                    the products, and whether the family's template also represents its own reverse.
        p_species (list, optional): Pre-built product species copies. When provided, skips the internal
                                    get_reactants_and_products() call. The caller must ensure these are not mutated.

    Returns:
        list[dict]: The filtered list of product dictionaries.
    """
    filtered_product_dicts, r_label_maps = list(), list()
    if p_species is None:
        _, p_species = rxn.get_reactants_and_products(return_copies=True)
    for product_dict in product_dicts:
        if len(product_dict['products']) != len(p_species):
            continue
        if product_dict['r_label_map'] in r_label_maps:
            continue
        if check_product_isomorphism(product_dict['products'], p_species):
            filtered_product_dicts.append(product_dict)
            r_label_maps.append(product_dict['r_label_map'])
    return filtered_product_dicts


def check_product_isomorphism(products: list[Molecule],
                              p_species: list[ARCSpecies],
                              ) -> bool:
    """
    Check whether the products are isomorphic to the given species.
    Falls back to comparing the standard InChI, the multiplicity, and the electron-agnostic
    connectivity (elements and explicit hydrogen positions, ignoring bond orders, charges and
    radical electrons) when graph isomorphism fails
    (e.g., different Lewis structures perceived from XYZ vs SMILES).
    Tautomers, which share a standard InChI but place their hydrogens on different heavy atoms,
    are rejected.
    The connectivity comparison is made first, so an InChI is only ever generated for a
    candidate/species pair that it admits.
    Neither the given molecules nor the molecules of the given species are modified.

    Args:
        products (list[Molecule]): The products to check.
        p_species (list[ARCSpecies]): The species to check against.

    Returns:
        bool: Whether the products are isomorphic to the species.
    """
    if len(products) != len(p_species):
        return False
    prods_a = [generate_resonance_structures_safely(mol) or [mol.copy(deep=True)] for mol in products]
    prods_b = [spc.mol_list or [spc.mol] for spc in p_species]
    # For singlet biradicals (multiplicity forced below the natural value),
    # add a copy with the natural multiplicity so template-generated products
    # (which use the high-spin default) can match.
    for i, spc in enumerate(p_species):
        n_rad = spc.mol.get_radical_count()
        natural_mult = n_rad + 1
        if n_rad and spc.mol.multiplicity < natural_mult:
            aug = [m.copy(deep=True) for m in prods_b[i]]
            for m in aug:
                m.multiplicity = natural_mult
            prods_b[i] = prods_b[i] + aug
    isomorphic = [False] * len(products)
    for i, prod_a in enumerate(prods_a):
        for prod_b in prods_b:
            if isomorphic[i]:
                break
            for mol_a in prod_a:
                if any(mol_b.is_isomorphic(mol_a, save_order=True) for mol_b in prod_b):
                    isomorphic[i] = True
                    break
    if all(isomorphic):
        return True
    # Fall back to InChI comparison for unmatched products.
    # Different Lewis structures perceived from XYZ vs SMILES (e.g., O=C=C(O)C=O vs O=C[C-](O)C#[O+])
    # may not be graph-isomorphic but share the same InChI.
    inchi_cache: dict[int, str | None] = dict()
    for i, product in enumerate(products):
        if isomorphic[i]:
            continue
        for spc in p_species:
            if not product.is_isomorphic(spc.mol, save_order=True, strict=False):
                continue
            inchi_a = _get_inchi(product, inchi_cache)
            if inchi_a is None:
                break
            if inchi_a == _get_inchi(spc.mol, inchi_cache):
                isomorphic[i] = True
                break
    return all(isomorphic)


def _get_inchi(mol: Molecule,
               cache: dict[int, str | None],
               ) -> str | None:
    """
    Get the standard InChI of a molecule.

    ``mol`` is not modified: the conversion, which reorders the atoms of the molecule it is
    given, is run on a deep copy.
    Results, including failures, are memoized in ``cache`` keyed by the identity of ``mol``,
    so that no molecule is converted more than once per cache. Every molecule passed with a
    given ``cache`` must be kept alive for as long as that ``cache`` is in use.

    Args:
        mol (Molecule): The molecule to convert.
        cache (dict): An identity-keyed InChI cache to read from and populate.

    Returns:
        str | None: The standard InChI, or ``None`` if no backend could generate one.
    """
    key = id(mol)
    if key not in cache:
        try:
            cache[key] = mol.copy(deep=True).to_inchi()
        except Exception as e:
            logger.debug(f'Could not generate an InChI for:\n{mol.to_adjacency_list()}\nGot: {e}')
            cache[key] = None
    return cache[key]


def get_all_families(rmg_family_set: list[str] | str | None = None,
                     consider_rmg_families: bool = True,
                     consider_arc_families: bool = True,
                     ) -> list[str]:
    """
    Get all available RMG and ARC families.
    If ``rmg_family_set`` is a list of family labels and does not contain family sets, it will be returned as is
    (an explicitly given list defines its own order).

    ``'all'`` considers every recommended family set whose label does not contain 'surface' together
    with every family that exists as a directory in the RMG database.

    Otherwise the result is assembled from three tiers, concatenated in this order: the families the
    requested recommended family set(s) contribute, then the families that exist as an RMG database
    directory, then ARC's families. Each tier is sorted by label, and duplicates are removed while
    keeping the first occurrence, so a family a recommended set contributes stays in the recommended
    tier and is always positioned before a family reachable only as a database directory. Callers
    that take the first matching family therefore resolve to a recommended family whenever one
    matches, and resolve to the same family in every process: the order depends neither on
    ``PYTHONHASHSEED`` nor on dict, set or file system iteration. Both properties are part of the
    contract: sorting across the tiers, appending the directories first, or de-duplicating the
    result through a set would break the first, and leaving a tier unsorted would break the second.

    Args:
        rmg_family_set (list[str] | str, optional): The RMG family set to use.
                                                    ``None`` (the default) means ``settings['rmg_family_set']``,
                                                    read on every call.
        consider_rmg_families (bool, optional): Whether to consider RMG's families.
        consider_arc_families (bool, optional): Whether to consider ARC's custom families.

    Returns:
        list[str]: A list of all available families.
    """
    rmg_family_set = rmg_family_set or settings['rmg_family_set']
    family_sets = get_rmg_recommended_family_sets()
    if isinstance(rmg_family_set, list) and all(fam not in family_sets for fam in rmg_family_set):
        return rmg_family_set
    recommended_families, directory_families, arc_families = list(), list(), list()
    if consider_rmg_families:
        if not isinstance(rmg_family_set, list) and rmg_family_set not in list(family_sets) + ['all']:
            raise ValueError(f'Invalid RMG family set: {rmg_family_set}')
        if rmg_family_set == 'all':
            for family_set_label, families in family_sets.items():
                if 'surface' not in family_set_label:
                    recommended_families.extend(families)
            directory_families = list(get_rmg_family_directories())
        else:
            recommended_families = list(family_sets[rmg_family_set]) \
                if isinstance(rmg_family_set, str) and rmg_family_set in family_sets else list(rmg_family_set)
    if consider_arc_families:
        for family in os.listdir(ARC_FAMILIES_PATH):
            if family.startswith('.') or family.startswith('_'):
                continue
            arc_families.append(os.path.splitext(family)[0])
    ordered, seen = list(), set()
    for family in sorted(recommended_families) + sorted(directory_families) + sorted(arc_families):
        if family not in seen:
            seen.add(family)
            ordered.append(family)
    return ordered


@functools.lru_cache(maxsize=1)
def get_rmg_family_directories() -> list[str]:
    """
    List every reaction family that exists as a directory in the RMG database, whether or not it
    belongs to a recommended family set. A directory counts as a family only if it holds a
    ``groups.py`` template. Directories whose name contains 'surface' are skipped; a surface family
    that a recommended set lists still reaches ``get_all_families`` through that set.
    An empty list is returned if the RMG database is unavailable.

    Returns:
        list[str]: The family directory names available in the RMG database, sorted by name.
    """
    if RMG_DB_PATH is None:
        return list()
    families_dir = get_rmg_db_subpath('kinetics', 'families', must_exist=True)
    if not os.path.isdir(families_dir):
        return list()
    families = list()
    for name in sorted(os.listdir(families_dir)):
        if name.startswith('.') or name.startswith('_') or 'surface' in name.lower():
            continue
        family_path = os.path.join(families_dir, name)
        if os.path.isdir(family_path) and os.path.isfile(os.path.join(family_path, 'groups.py')):
            families.append(name)
    return families


@functools.lru_cache(maxsize=1)
def get_rmg_recommended_family_sets() -> dict[str, tuple[str, ...]]:
    """
    Get the recommended RMG family sets from RMG-database/input/kinetics/families/recommended.py.

    The family labels of each set are returned as a tuple in the order in which they are written
    in ``recommended.py``, since the sets are declared there as Python set literals whose iteration
    order depends on ``PYTHONHASHSEED``. A set whose elements are not all plain string literals
    is sorted instead, so that the returned order never depends on the hash seed.

    Returns:
        dict[str, tuple[str, ...]]: The recommended RMG family sets.
    """
    family_sets = dict()
    recommended_path = get_rmg_db_subpath('kinetics', 'families', 'recommended.py', must_exist=True)
    if not os.path.isfile(recommended_path):
        raise FileNotFoundError(f'Could not find the recommended RMG families file at {recommended_path}')
    with open(recommended_path, 'r') as f:
        recommended_content = f.read()
    for node in ast.parse(recommended_content).body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, (ast.Set, ast.List, ast.Tuple)):
            continue
        elements = [element.value for element in node.value.elts
                    if isinstance(element, ast.Constant) and isinstance(element.value, str)]
        if len(elements) != len(node.value.elts):
            try:
                elements = sorted(ast.literal_eval(node.value))
            except ValueError:
                logger.debug(f'Could not parse a family set from {recommended_path}, skipping it.')
                continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                family_sets[target.id] = tuple(elements)
    return family_sets


def add_labels_to_molecule(mol: Molecule,
                           isomorphic_subgraph: dict,
                           ) -> Molecule:
    """
    Add atom labels to a molecule based on an isomorphic subgraph.

    Args:
         mol ('Molecule'): The molecule to add labels to.
         isomorphic_subgraph (dict): A dictionary representing the isomorphic subgraph. E.g.::
                                         {<Atom 'C'>: <GroupAtom [*2 'R!H']>,
                                          <Atom 'C.'>: <GroupAtom [*1 'R!H']>,
                                          <Atom 'H'>: <GroupAtom [*3 'H']>
                                        }

    Returns:
         'Molecule': The molecule with atom labels added.
    """
    for atom_index, label in isomorphic_subgraph.items():
        mol.atoms[atom_index].label = label
    return mol


def is_reversible(groups_as_lines: list[str]) -> bool:
    """
    Determine whether the reaction family is reversible.

    Returns:
        bool: Whether the reaction family is reversible.
    """
    groups_str = ''.join(groups_as_lines)
    match = REVERSIBLE_PATTERN.search(groups_str)
    if match:
        return match.group(1) == 'True'
    return True


def is_own_reverse(groups_as_lines: list[str]) -> bool:
    """
    Determine whether the reaction family's template also represents its own reverse.

    Returns:
        bool: Whether the reaction family's template also represents its own reverse.
    """
    groups_str = ''.join(groups_as_lines)
    match = OWN_REVERSE_PATTERN.search(groups_str)
    if match:
        return match.group(1) == 'True'
    return False


def get_labeled_bonds(groups_as_lines: list[str], key: str, family_label: str) -> list[tuple[str, str]]:
    """
    Get the labeled bonds of a reaction family given in its groups file under ``key``, e.g.,
    ``non_ring_bonds = [('*1', '*2')]`` (bonds that must not be in a ring) or ``ring_bonds = [('*1', '*2')]``
    (bonds that must be in a ring). A site that violates the constraint does not match the family.
    The file is parsed as a Python module; the value may span several lines.

    Args:
        groups_as_lines (list[str]): The lines of the groups file.
        key (str): The variable name in the groups file, e.g., 'non_ring_bonds' or 'ring_bonds'.
        family_label (str): The family label, used in error messages.

    Raises:
        RecipeError: If the file does not parse, or if the value is not a list of atom label pairs.

    Returns:
        list[tuple[str, str]]: The pairs of atom labels, an empty list if none are given.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)
            module = ast.parse(''.join(line if line.endswith('\n') else line + '\n' for line in groups_as_lines))
    except SyntaxError as e:
        raise RecipeError(f'The groups file of family {family_label} does not parse, line {e.lineno}: '
                          f'{(e.text or "").strip()!r}: {e.msg}')
    for node in module.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == key
                                                for target in node.targets):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                value = None
            if not isinstance(value, (list, tuple)) or not all(
                    isinstance(pair, (list, tuple)) and len(pair) == 2 and all(isinstance(label, str) for label in pair)
                    for pair in value):
                raise RecipeError(f'{key} of family {family_label} at line {node.lineno} must be a list of '
                                  f'atom label pairs, e.g., [(\'*1\', \'*2\')].')
            return [tuple(pair) for pair in value]
    return list()


def get_reactant_groups_from_template(groups_as_lines: list[str],
                                      entries: dict[str, str] | None = None,
                                      ) -> list[list[str]]:
    """
    Get the reactant groups from a template content string.
    Descends the entries if a group is defined as an OR complex,
    e.g.: group = "OR{Xtrirad_H, Xbirad_H, Xrad_H, X_H}"

    Args:
        groups_as_lines (list[str]): The template content string.
        entries (dict[str, str], optional): Pre-extracted entries.

    Returns:
        list[list[str]]: The non-complex reactant groups.
    """
    reactant_labels = get_initial_reactant_labels_from_template(groups_as_lines)
    if entries is None:
        entries = get_entries(groups_as_lines, entry_labels=reactant_labels)
    result = list()
    for reactant_label in reactant_labels:
        adj = get_group_adjlist(groups_as_lines, entry_label=reactant_label, entries=entries)
        if 'OR{' not in adj:
            result.append([reactant_label])
        else:
            stack = [reactant_label]
            while any('OR{' in get_group_adjlist(groups_as_lines, entry_label=label, entries=entries) for label in stack):
                label = stack.pop(0)
                group_adjlist = get_group_adjlist(groups_as_lines, entry_label=label, entries=entries)
                if 'OR{' not in group_adjlist:
                    stack.append(label)
                else:
                    stack.extend(descent_complex_group(group_adjlist))
            result.append(stack)
    return result


def get_product_num(groups_as_lines: list[str]) -> int:
    """
    Get the number of products from a template content string.
    Uses the explicit ``productNum`` value from the groups file if available,
    otherwise infers from the template product labels.

    Args:
        groups_as_lines (list[str]): The template content string.

    Returns:
        int: The number of products.
    """
    for line in groups_as_lines:
        stripped = line.strip()
        if stripped.startswith('productNum'):
            match = re.search(r'productNum\s*=\s*(\d+)', stripped)
            if match:
                return int(match.group(1))
    return len(get_initial_reactant_labels_from_template(groups_as_lines, products=True))


def descent_complex_group(group: str) -> list[str]:
    """
    Descend a group if it is defined as an OR complex,
    e.g.: group = "OR{Xtrirad_H, Xbirad_H, Xrad_H, X_H}".

    Args:
        group (str): The group to descend.

    Returns:
        list[str]: The non-complex reactant group labels, e.g.: ['Xtrirad_H', 'Xbirad_H', 'Xrad_H', 'X_H'].
    """
    if group.startswith('OR{') and group.endswith('}'):
        group = [c.strip() for c in group[3:-1].split(',')]
    if isinstance(group, str):
        group = [group]
    return group


def get_initial_reactant_labels_from_template(groups_as_lines: list[str],
                                              products: bool = False,
                                              ) -> list[str]:
    """
    Get the initial reactant labels from a template content string.
    Does not descent the entries if the corresponding group is defined as an OR complex.

    Args:
        groups_as_lines (list[str]): The template content string.
        products (bool, optional): Whether to get the product labels instead of the reactant labels.

    Returns:
        list[str]: The reactant groups.
    """
    groups_str = ''.join(groups_as_lines)
    pattern = PRODUCTS_PATTERN if products else REACTANTS_PATTERN
    match = pattern.search(groups_str)
    if match:
        content = match.group(1)
        # Use regex to find all quoted strings (with backreferences) or unquoted words
        labels = re.findall(r'(["\'])(.*?)\1|(\w+)', content)
        return [label[1] or label[2] for label in labels]
    return list()


def get_recipe_actions(groups_as_lines: list[str], family_label: str) -> list[list[str | int]]:
    """
    Get the recipe actions from the lines of a family groups file.

    The file is parsed as a Python module, as RMG executes it, and the actions are taken from its single
    top-level ``recipe(...)`` call. A missing trailing comma, a closing bracket on the last action's line,
    or an action that spans lines are therefore all read as RMG reads them.
    Each action is normalized by ``normalize_recipe_action()``.

    Args:
        groups_as_lines (list[str]): The lines of the groups file.
        family_label (str): The family label, used in error messages.

    Raises:
        RecipeError: If the file does not parse, does not have exactly one recipe, or an action is malformed.

    Returns:
        list[list[str | int]]: The recipe actions.
    """
    lines = [line.rstrip('\n') for line in groups_as_lines]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)
            module = ast.parse('\n'.join(lines))
    except SyntaxError as e:
        raise RecipeError(f'The groups file of family {family_label} does not parse, line {e.lineno}: '
                          f'{(e.text or "").strip()!r}: {e.msg}')
    calls = [node.value for node in module.body if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
             and isinstance(node.value.func, ast.Name) and node.value.func.id == 'recipe']
    if len(calls) != 1:
        raise RecipeError(f'The groups file of family {family_label} has {len(calls)} recipe() calls, expected one.')
    call = calls[0]
    if len(call.args) == 1 and not call.keywords:
        actions_node = call.args[0]
    elif not call.args and [kw.arg for kw in call.keywords] == ['actions']:
        actions_node = call.keywords[0].value
    else:
        actions_node = None
    if not isinstance(actions_node, ast.List):
        raise RecipeError(f'The recipe of family {family_label} at line {call.lineno} has no actions list: '
                          f'{lines[call.lineno - 1].strip()!r}')
    actions = list()
    for node in actions_node.elts:
        line_number = node.lineno
        line = lines[line_number - 1].strip()
        try:
            action = ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError):
            raise RecipeError(f'Malformed recipe action in family {family_label}, line {line_number}: {line!r}: '
                              f'not a literal')
        actions.append(normalize_recipe_action(action, family_label, line_number, line))
    return actions


def normalize_recipe_action(action: object,
                            family_label: str,
                            line_number: int,
                            line: str,
                            ) -> list[str | int]:
    """
    Validate one recipe action against RMG's recipe grammar and convert its order or change token to an int.
    RMG-database writes this token either as an int (``-1``) or as a string of an int (``'-1'``).
    The action name is upper-cased, as RMG does.

    Args:
        action (object): The action as read from the groups file.
        family_label (str): The family label, used in error messages.
        line_number (int): The 1-based line number of the action in the groups file.
        line (str): The text of that line.

    Raises:
        RecipeError: If the action is not a list, has an unknown name or a wrong length, has a non-string
                     atom label, or has an order/change token that is not an integer.

    Returns:
        list[str | int]: ``[name, label, int, label]`` for a bond action, ``[name, label, int]`` for an atom action.
    """
    prefix = f'Malformed recipe action in family {family_label}, line {line_number}: {line!r}: '
    if not isinstance(action, list) or not action:
        raise RecipeError(prefix + f'expected a non-empty list, got {action!r}')
    name = action[0].upper() if isinstance(action[0], str) else action[0]
    if name in BOND_RECIPE_ACTIONS:
        length, label_indices = 4, (1, 3)
    elif name in ATOM_RECIPE_ACTIONS:
        length, label_indices = 3, (1,)
    else:
        raise RecipeError(prefix + f'unknown action {name!r}')
    if len(action) != length:
        raise RecipeError(prefix + f'{name} takes {length} items, got {len(action)}')
    if not all(isinstance(action[i], str) for i in label_indices):
        raise RecipeError(prefix + f'{name} atom labels must be strings')
    token = action[2]
    if isinstance(token, bool) or not isinstance(token, (int, str)):
        raise RecipeError(prefix + f'the order/change {token!r} is not an integer')
    try:
        value = int(token)
    except ValueError:
        raise RecipeError(prefix + f'the order/change {token!r} is not an integer')
    return [name, action[1], value] + action[3:]


def split_entries(groups_str: str) -> list[str]:
    """Split a groups.py source string into the bodies of every top-level
    ``entry(...)`` block.

    A naive ``re.findall(r'entry\\((.*?)\\)', ..., re.DOTALL)`` is fooled by
    ``)`` characters that appear inside the entry's string literals (for
    example a ``label = "C1(R)(H)(O(OC3(OH)(R'))C2)"`` for Korcek_step2),
    causing the entry to be truncated and downstream parsing to miss the
    label and the group adjacency list entirely.

    This helper does a small character-by-character scan that tracks
    parenthesis depth while skipping over single-quoted, double-quoted,
    and triple-quoted string literals. The body returned for each entry
    is the text between the opening ``entry(`` and the matching ``)``:
    exactly what the original ``re.findall`` was supposed to return.
    """
    bodies: list[str] = []
    n = len(groups_str)
    pos = 0
    while True:
        marker = groups_str.find('entry(', pos)
        if marker < 0:
            break
        body_start = marker + len('entry(')
        # Walk forward from body_start, tracking paren depth and skipping
        # over string literals.  Start at depth 1 because we're already
        # inside the outer ``entry(`` parentheses.
        depth = 1
        j = body_start
        in_string: str | None = None  # None | '"' | "'" | '"""' | "'''"
        while j < n and depth > 0:
            if in_string is None:
                # Check for a triple-quoted string opener first.
                triple = groups_str[j:j + 3]
                if triple in ('"""', "'''"):
                    in_string = triple
                    j += 3
                    continue
                ch = groups_str[j]
                if ch in ('"', "'"):
                    in_string = ch
                    j += 1
                    continue
                if ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            else:
                if len(in_string) == 3:
                    if groups_str[j:j + 3] == in_string:
                        in_string = None
                        j += 3
                        continue
                    j += 1
                    continue
                ch = groups_str[j]
                if ch == '\\' and j + 1 < n:
                    # Skip the escape and the escaped character.
                    j += 2
                    continue
                if ch == in_string:
                    in_string = None
                    j += 1
                    continue
                j += 1
        if depth != 0:
            # Unmatched ``entry(``, give up rather than mis-attribute.
            break
        bodies.append(groups_str[body_start:j])
        pos = j + 1
    return bodies


def get_entries(groups_as_lines: list[str],
                entry_labels: list[str],
                recursive: bool = False,
                ) -> dict[str, str]:
    """
    Get the requested entries from a template content string.

    Args:
        groups_as_lines (list[str]): The template content string.
        entry_labels (list[str], optional): The entry labels to extract. If None, all entries are extracted.
        recursive (bool, optional): Whether to recursively extract child entries for OR complexes.

    Returns:
        dict[str, str]: The extracted entries, keys are the labels, values are the groups.
    """
    groups_str = "\n" + "".join(groups_as_lines)
    # Split by `entry(` but keep the delimiter-ish part
    parts = re.split(r"\nentry\s*\(", groups_str)
    
    temp_entries = {}
    label_pat = re.compile(r"label\s*=\s*(?:([\"'])(.*?)\1|(\w+))")
    group_pat = re.compile(r"group\s*=\s*(?:\"\"\"(.*?)\"\"\"|([\"'])(.*?)\2|(OR\{.*?\}))", re.DOTALL)

    for part in parts[1:]: # Skip the header
        label_match = label_pat.search(part)
        group_match = group_pat.search(part)
        if label_match and group_match:
            label = label_match.group(2) or label_match.group(3)
            # Extract the matched regex group (1 for triple quotes, 3 for single/double quotes, 4 for OR complex)
            adj = group_match.group(1) or group_match.group(3) or group_match.group(4)
            temp_entries[label] = clean_text(adj)

    if entry_labels is None:
        return temp_entries

    all_entries = {}
    to_process = list(entry_labels)
    processed = set()
    while to_process:
        label = to_process.pop()
        if label in processed or label not in temp_entries:
            continue
        processed.add(label)
        adj = temp_entries[label]
        if recursive and 'OR{' in adj:
            # Match OR{label1, label2, ...}
            or_match = re.search(r'OR\s*\{\s*(.*?)\s*\}', adj, re.DOTALL)
            if or_match:
                children_str = or_match.group(1)
                children = [c.strip() for c in children_str.split(',')]
                to_process.extend(children)
        else:
            all_entries[label] = adj
    return all_entries


def get_group_adjlist(groups_as_lines: list[str],
                      entry_label: str,
                      entries: dict[str, str] | None = None,
                      ) -> str:
    """
    Get the corresponding group value for the given entry label.

    Args:
        groups_as_lines (list[str]): The template content string.
        entry_label (str): The entry label to extract.
        entries (dict[str, str], optional): Pre-extracted entries.

    Returns:
        str: The extracted group.
    """
    if entries is not None and entry_label in entries:
        return entries[entry_label]
    specific_entries = get_entries(groups_as_lines, entry_labels=[entry_label])
    return specific_entries[entry_label]


def get_isomorphic_subgraph(isomorphic_subgraph_1: dict,
                            isomorphic_subgraph_2: dict,
                            mol_1: Molecule,
                            mol_2: Molecule,
                            ) -> dict:
    """
    Get the isomorphic subgraph from two isomorphic subgraphs and the corresponding molecules.

    Args:
        isomorphic_subgraph_1 (dict): The isomorphic subgraph of the first molecule.
        isomorphic_subgraph_2 (dict): The isomorphic subgraph of the second molecule.
        mol_1 ('Molecule'): The first molecule.
        mol_2 ('Molecule'): The second molecule.

    Returns:
        dict: The isomorphic subgraph which is a dict map of atom indices and group labels.
              E.g.: {0: '*3', 4: '*1', 7: '*2'}
    """
    isomorphic_subgraph = dict()
    len_mol_1 = len(mol_1.atoms)
    for atom, group_atom in isomorphic_subgraph_1.items():
        isomorphic_subgraph[mol_1.atoms.index(atom)] = group_atom.label
    for atom, group_atom in isomorphic_subgraph_2.items():
        isomorphic_subgraph[mol_2.atoms.index(atom) + len_mol_1] = group_atom.label
    return isomorphic_subgraph


def isomorphic_products(rxn: ARCReaction,
                        products: list[Molecule],
                        ) -> bool:
    """
    Check whether the reaction products are isomorphic to the family-generated products.

    Args:
        rxn (ARCReaction): The ARC reaction object.
        products (list[Molecule]): The products to check.

    Returns:
        bool: Whether the products are isomorphic to the species.
    """
    p_species = rxn.get_reactants_and_products(return_copies=True)[1]
    return check_product_isomorphism(products, p_species)


def check_family_name(family: str
                      ) -> bool:
    """
    Check whether the family name is defined.

    Args:
        family (str): The family name.

    Returns:
        bool: Whether the family is defined.
    """
    if not isinstance(family, str) and family is not None:
        raise TypeError("Family name must be a string or None.")
    return family in get_all_families() or family is None
