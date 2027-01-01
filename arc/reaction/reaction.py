"""
A module for representing a reaction.
"""

import copy

from rdkit import Chem

from arc.common import get_element_mass, get_logger
from arc.exceptions import ReactionError, InputError, RecipeError
from arc.family.family import (ReactionFamily, family_is_defined, get_all_families, get_reaction_family,
                               get_reaction_family_products, get_undecided_family_ties)
from arc.molecule.resonance import generate_resonance_structures_safely
from arc.species.conformers import embed_rdkit
from arc.species.converter import (align_xyz_to_ref_coords,
                                   check_xyz_dict,
                                   sort_xyz_using_indices,
                                   to_rdkit_mol,
                                   translate_to_center_of_mass,
                                   translate_xyz,
                                   xyz_to_str,
                                   )
from arc.mapping.cluster import map_reaction_clusters
from arc.mapping.driver import map_reaction
from arc.molecule.molecule import Molecule
from arc.species.species import ARCSpecies, check_atom_balance, check_extensions, check_label


logger = get_logger()

ATOM_MAP_SOURCES = ('declared', 'inferred')



def get_resonance_bond_orders(mol: Molecule,
                              index_1: int,
                              index_2: int,
                              ) -> list[float]:
    """
    Get the order of the bond between two atom indices of ``mol`` in each of its resonance structures.

    Atoms are located in each resonance structure by their atom ID rather than by their index.
    If ``mol`` has no valid atom IDs, a copy of ``mol`` carrying freshly assigned IDs is used instead
    and ``mol`` itself is left unchanged. A resonance structure in which the two atoms are not bonded
    is skipped, and an empty list is returned if the bond was located in no resonance structure.

    Args:
        mol (Molecule): The molecule to generate resonance structures for.
        index_1 (int): The index in ``mol`` of the first atom of the bond.
        index_2 (int): The index in ``mol`` of the second atom of the bond.

    Returns:
        list[float]: The bond order in each resonance structure in which the bond was located.
    """
    if not mol.atom_ids_valid():
        mol = mol.copy(deep=True)
        mol.assign_atom_ids()
    mol_list = generate_resonance_structures_safely(mol,
                                                    keep_isomorphic=True,
                                                    filter_structures=True,
                                                    save_order=True,
                                                    ) or [mol]
    id_1, id_2 = mol.atoms[index_1].id, mol.atoms[index_2].id
    bond_orders, skipped = list(), 0
    for structure in mol_list:
        atoms_by_id = {atom.id: atom for atom in structure.atoms}
        atom_1, atom_2 = atoms_by_id[id_1], atoms_by_id[id_2]
        if not structure.has_bond(atom_1, atom_2):
            skipped += 1
            continue
        bond_orders.append(structure.get_bond(atom_1, atom_2).order)
    if skipped:
        logger.debug(f'Could not locate the bond between atoms {index_1} and {index_2} of '
                     f'{mol.get_formula()} in {skipped} of its {len(mol_list)} resonance structures.')
    return bond_orders


class ARCReaction(object):
    """
    A class for representing a chemical reaction.

    Either give reactants and products (just list of labels corresponding to :ref:`ARCSpecies <species>`),
    a reaction label, or an RMG Reaction object.
    If the reactants and products in the RMG Reaction aren't ARCSpecies, they will be created.

    The ARCReaction object stores the labels corresponding to the reactants, products and TS ARCSpecies objects
    as self.reactants, self.products, and self.ts_label, respectively.

    Args:
        label (str, optional): The reaction's label in the format `r1 + r2 <=> p1 + p2`
                               (or unimolecular on either side, as appropriate).
        reactants (list[str], optional): A list of reactant *labels* corresponding to an :ref:`ARCSpecies <species>`.
        products (list[str], optional): A list of product *labels* corresponding to an :ref:`ARCSpecies <species>`.
        r_species (list[ARCSpecies], optional): A list of reactants :ref:`ARCSpecies <species>` objects.
        p_species (list[ARCSpecies], optional): A list of products :ref:`ARCSpecies <species>` objects.
        ts_label (str, optional): The :ref:`ARCSpecies <species>` label of the respective TS.
        ts_xyz_guess (list, optional): A list of TS XYZ user guesses, each in a string format.
        family (str, optional): The reaction family, if applicable.
        xyz (list, optional): Identical to `ts_xyz_guess`, used as a shortcut.
        multiplicity (int, optional): The reaction surface multiplicity. A trivial guess will be made unless provided.
        charge (int, optional): The reaction surface charge.
        reaction_dict (dict, optional): A dictionary to create this object from (used when restarting ARC).
        species_list (list, optional): A list of ARCSpecies entries for matching reactants and products
                                       to existing species.
        preserve_param_in_scan (list, optional): Entries are length two iterables of atom indices (1-indexed)
                                                 between which distances and dihedrals of these pivots must be
                                                 preserved. Used for identification of rotors which break a TS.
        kinetics (dict[str, float | tuple[float, str]], optional): The high pressure limit rate coefficient
                                                                         calculated by ARC. Keys are 'A' (value, unit),
                                                                         n (value), and Ea (value, unit).
        extensions (dict, optional): Data owned by a downstream tool, keyed by the tool's name (e.g., ``'t3'``).
                                     ARC does not read it, and writes it back to the restart file verbatim.

    Attributes:
        label (str): The reaction's label in the format `r1 + r2 <=> p1 + p2`
                     (or unimolecular on either side, as appropriate).
        family (str): The RMG kinetic family, if applicable.
        family_own_reverse (bool): Whether the RMG family is its own reverse.
        family_source (str): How the family was chosen: ``'input'`` (set by the user), ``'rule'`` (chosen by
                             the family ranking of prioritize_family_product_dicts()), or ``'restart_legacy'``
                             (restored from a restart file written before this record existed).
                             ``None`` if no family is known, or if code set it with no known source.
        family_candidates (list[dict]): Every family that matched after the direction gate, in ranked order,
                                        as ``{'family': str, 'dropped_by': None | 'radical gate'}``.
        n_family_candidates (int): The number of families that matched after both gates.
        family_tie (dict): Set when the family was chosen among families that describe different reaction
                           channels and that the most specific family rule does not order, as
                           ``{'families': [...], 'searched': str, 'not_searched': [...]}``, also for a family
                           restored from a legacy restart file. ``None`` otherwise, including when the user set
                           the family.
        unavailable_families (dict[str, str]): Families that could not be used for this reaction because their
                                               recipe is malformed, keyed by label, with the cause as the value.
                                               Not saved in the restart file.
        reactants (list[str]): A list of reactants labels corresponding to an :ref:`ARCSpecies <species>`.
        products (list[str]): A list of products labels corresponding to an :ref:`ARCSpecies <species>`.
        r_species (list[ARCSpecies]): A list of reactants :ref:`ARCSpecies <species>` objects.
        p_species (list[ARCSpecies]): A list of products :ref:`ARCSpecies <species>` objects.
        ts_species (ARCSpecies): The :ref:`ARCSpecies <species>` corresponding to the reaction's TS.
        dh_rxn298 (float): The heat of reaction at 298K in J/mol.
        kinetics (dict[str, float | tuple[float, str]]): The high pressure limit rate coefficient
                                                               calculated by ARC. Keys are 'A' (value, unit),
                                                               n (value), and Ea (value, unit).
        extensions (dict): Data owned by a downstream tool, keyed by the tool's name, kept verbatim.
        rmg_kinetics (list[dict[str, float]]): The Arrhenius kinetics from RMG's libraries and families.
                                               Each dict has 'A' in cm-s-mol units, 'n', and 'Ea' in kJ/mol as keys,
                                               and a 'comment' key with a description of the source of the kinetics.
        long_kinetic_description (str): A description for the species entry in the thermo library outputted.
        ts_xyz_guess (list): A list of TS XYZ user guesses, each in a string format.
        multiplicity (int): The reaction surface multiplicity. A trivial guess will be made unless provided.
        charge (int): The reaction surface charge.
        index (int): An auto-generated index associating the ARCReaction object with the
                     corresponding TS :ref:`ARCSpecies <species>` object.
        ts_label (str): The :ref:`ARCSpecies <species>` label of the respective TS.
        preserve_param_in_scan (list): Entries are length two iterables of atom indices (1-indexed) between which
                                       distances and dihedrals of these pivots must be preserved.
        product_dicts (list[dict]): A list of dictionaries with the RMG reaction family products.
        atom_map (list[int]): An atom map, mapping the reactant atoms to the product atoms. Entry ``i`` is the 0-based
                              index of the product atom that reactant atom ``i`` becomes. Reactant atoms are counted
                              over the species of ``get_reactants_and_products`` in that order (``r_species`` order,
                              not the sorted ``reactants`` labels), each species contributing its atoms in its own
                              atom order once per occurrence, and product atoms are counted the same way over the
                              products before ``get_products_xyz`` sorts them with this map.
                              I.e., an atom map of [0, 2, 1] means that reactant atom 0 matches product atom 0,
                              reactant atom 1 matches product atom 2, and reactant atom 2 matches product atom 1.
        atom_map_source (str): ``'inferred'`` when ARC computed the map with ``map_reaction``, ``'declared'`` when it
                               was explicitly declared (an ``atom_map_source: declared`` entry of the reaction
                               dict), ``None`` when there is no map or its origin was not recorded.
        atom_map_method (str): The algorithm that computed an inferred map, ``None`` otherwise.
        done_opt_r_n_p (bool): Whether the optimization of all reactants and products is complete.
    """
    def __init__(self,
                 label: str = '',
                 reactants: list[str] | None = None,
                 products: list[str] | None = None,
                 r_species: list[ARCSpecies] | None = None,
                 p_species: list[ARCSpecies] | None = None,
                 ts_label: str | None = None,
                 ts_xyz_guess: list | None = None,
                 family: str | None = None,
                 xyz: list | None = None,
                 multiplicity: int | None = None,
                 charge: int | None = None,
                 reaction_dict: dict | None = None,
                 species_list: list[ARCSpecies] | None = None,
                 preserve_param_in_scan: list | None = None,
                 kinetics: dict[str, float | tuple[float, str]] = None,
                 extensions: dict[str, dict] | None = None,
                 ):
        self.arrow = ' <=> '
        self.plus = ' + '
        self.r_species = r_species or list()
        self.p_species = p_species or list()
        self.kinetics = kinetics
        self.extensions = check_extensions(extensions)
        self.rmg_kinetics = None
        self.long_kinetic_description = ''
        self._family = None
        self._family_determined = False
        self._family_own_reverse = None
        self._family_source = None
        self._family_candidates = None
        self._n_family_candidates = None
        self._family_tie = None
        self._family_candidates_attempted = False
        self._product_dicts = None
        self.unavailable_families: dict[str, str] = {}
        self._identity_reaction_warned = False
        if family is not None:
            if family_is_defined(family):
                self.family = family
                self._family_source = 'input'
            else:
                raise ValueError(f"Invalid family name: {family}")
        self.ts_label = ts_label
        self.dh_rxn298 = None
        self.ts_xyz_guess = ts_xyz_guess or xyz or list()
        self.preserve_param_in_scan = preserve_param_in_scan
        self._atom_map = None
        self._atom_map_source = None
        self._atom_map_method = None
        self._atom_map_clusters = None
        self._charge = charge
        self._multiplicity = multiplicity
        if reaction_dict is not None:
            # Reading from a dictionary
            self.from_dict(reaction_dict=reaction_dict, species_list=species_list)
        else:
            # Not reading from a dictionary
            self.label = label
            self.index = None
            self.ts_species = None
            reactants = reactants or [spc.label for spc in self.r_species]
            self.reactants = [check_label(reactant)[0] for reactant in reactants] if reactants else list()
            products = products or [spc.label for spc in self.p_species] or None
            self.products = [check_label(product)[0] for product in products] if products else list()
            if not self.label \
                    and not (len(self.reactants) * len(self.products)) \
                    and not (len(self.r_species) * len(self.p_species)):
                raise InputError(f'Cannot determine reactants and/or products labels for reaction {self.label}')
            self.set_label_reactants_products()
            self.ts_xyz_guess = ts_xyz_guess or list()
            self.done_opt_r_n_p = None
        if (len(self.reactants) > 3 or len(self.products) > 3) and len(self.ts_xyz_guess) == 0:
            raise ReactionError(f'An ARC Reaction can have up to three reactants / products. got {len(self.reactants)} '
                                f'reactants and {len(self.products)} products for reaction {self.label}.')
        if not isinstance(self.ts_xyz_guess, list):
            self.ts_xyz_guess = [self.ts_xyz_guess]
        self.remove_dup_species()
        self.check_atom_balance()
        self.check_charge_balance()

    @property
    def atom_map(self):
        """
        The reactants to products atom map.

        Warning:
            Mapping requires 3D coordinates, so reading this property generates a cheap conformer
            (an RDKit embedding followed by a force field optimization) for every reactant and
            product that has none, storing it on the species. Until check_atom_balance() stopped
            generating a conformer for every species this was guaranteed to be a no-op here, and
            the cost merely moved rather than appeared.
        """
        if self._atom_map is None \
                and all(species.get_xyz(generate=True) is not None for species in self.r_species + self.p_species):
            _atom_map = map_reaction(rxn=self, backend='ARC')
            if _atom_map is not None:
                method = 'arc.mapping.driver.map_reaction'
                if self.family:
                    method = f'{method} (family: {self.family})'
                self._set_atom_map(_atom_map, 'inferred', method)
        if self._atom_map is None:
            logger.error(f"The requested ARC reaction {self} could not be atom mapped.")
        return self._atom_map

    @atom_map.setter
    def atom_map(self, value):
        """Allow setting the atom map. The origin of a map set this way is not recorded."""
        self._set_atom_map(value, None)

    @property
    def atom_map_source(self) -> str | None:
        """Where the stored atom map came from, ``'declared'`` or ``'inferred'``. Never computes a map."""
        return self._atom_map_source if self._atom_map is not None else None

    @property
    def atom_map_method(self) -> str | None:
        """The algorithm that computed the stored atom map if it is inferred. Never computes a map."""
        return self._atom_map_method if self._atom_map is not None and self._atom_map_source == 'inferred' else None

    def _set_atom_map(self,
                      value: list[int] | None,
                      source: str | None,
                      method: str | None = None,
                      ):
        """Set the atom map together with its origin, a ``None`` map having neither source nor method."""
        self._atom_map = value
        self._atom_map_source = source if value is not None and source in ATOM_MAP_SOURCES else None
        self._atom_map_method = method if self._atom_map_source == 'inferred' else None

    def write_atom_map_to_dict(self, reaction_dict: dict) -> dict:
        """
        Write the stored atom map, with its source and method when they are known, into a reaction dictionary.

        The ``atom_map``, ``atom_map_source`` and ``atom_map_method`` entries already in the dictionary are replaced
        by the stored ones, or removed if no map is stored. A map is never computed.

        Args:
            reaction_dict (dict): A reaction dictionary as returned by ``as_dict()``, which is modified in place.

        Returns:
            dict: The same reaction dictionary.
        """
        for key in ('atom_map', 'atom_map_source', 'atom_map_method'):
            reaction_dict.pop(key, None)
        if self._atom_map is not None:
            reaction_dict['atom_map'] = self._atom_map
            if self._atom_map_source is not None:
                reaction_dict['atom_map_source'] = self._atom_map_source
            if self._atom_map_method is not None:
                reaction_dict['atom_map_method'] = self._atom_map_method
        return reaction_dict

    def _get_atom_map_state(self) -> tuple[list[int] | None, str | None, str | None]:
        """The stored atom map with its source and method, without computing a map."""
        return self._atom_map, self._atom_map_source, self._atom_map_method

    def _restore_atom_map_state(self, state: tuple[list[int] | None, str | None, str | None]):
        """Restore an atom map state obtained from ``_get_atom_map_state``."""
        self._atom_map, self._atom_map_source, self._atom_map_method = state

    @property
    def atom_map_clusters(self):
        """The distinct reaction channels of this reaction, as clustered atom maps.

        Each entry is an ``arc.mapping.cluster.MapCluster``: one chemically distinct channel, hence one
        transition state to search for, whose ``degeneracy`` is that channel's reaction path degeneracy.
        More than one cluster is uncommon - it was seen for 1 of 293 mapped reactions of the benchmark
        corpus - and marks a reaction for which ``atom_map`` picked one channel by an arbitrary tie-break.

        This is much more expensive than ``atom_map``: it sweeps every RMG template product dictionary, in
        both reaction directions, and every superimposable backbone candidate per scissored fragment. It is
        therefore computed lazily, on first access only, and is never triggered by ``atom_map``. The result
        is cached even when empty, so a failed attempt is not silently repaid on every access; assign
        ``None`` to force a recomputation.

        Not persisted by ``as_dict``, unlike ``atom_map`` - it is a derived quantity that can always be
        recomputed from the species.
        """
        if self._atom_map_clusters is None:
            if not all(species.get_xyz(generate=False) is not None
                       for species in self.r_species + self.p_species):
                # Not yet computable rather than failed: without geometries no mapping was attempted, so
                # this must stay distinguishable from a genuine failure and must not be reported as one.
                logger.debug(f'Not clustering atom maps for {self}: not all species have geometries yet.')
                return None
            self._atom_map_clusters = map_reaction_clusters(rxn=self, backend='ARC')
            if not self._atom_map_clusters:
                # Logged once, here, immediately after the attempt that failed. The empty result is cached,
                # so later accesses return it without repeating this.
                logger.error(f"The requested ARC reaction {self} could not be atom mapped into channels.")
        return self._atom_map_clusters

    @atom_map_clusters.setter
    def atom_map_clusters(self, value):
        """Allow setting or resetting the atom map clusters"""
        self._atom_map_clusters = value

    @property
    def product_dicts(self):
        """The RMG reaction family product dictionaries, all belonging to this reaction's family"""
        if self._product_dicts is None:
            dropped_families = dict()
            self._product_dicts = self.restrict_product_dicts_to_family(
                self.get_product_dicts(rmg_family_set=self.family_set_with_pinned_family(),
                                       dropped_families=dropped_families),
                dropped_families=dropped_families)
        return self._product_dicts

    def family_set_with_pinned_family(self) -> list[str] | None:
        """
        The family set to search for this reaction's product dictionaries: the configured set
        (``settings['rmg_family_set']``), with this reaction's family added if it is defined but not in that set and
        was not chosen by the ranking rule (``family_source`` 'rule'), which ranks only the configured set. A family
        restored from a restart file that predates the source record ('restart_legacy') is added as well.

        Returns:
            list[str] | None: ``None`` (search the configured set) if the reaction has no family, the rule chose it,
                              or it is in the configured set or is not defined; otherwise the configured set and the
                              family.
        """
        if self._family is None or self._family_source == 'rule':
            return None
        family_set = get_all_families()
        if self._family in family_set or self.get_reaction_family_object(family=self._family) is None:
            return None
        return family_set + [self._family]

    @product_dicts.setter
    def product_dicts(self, value):
        """
        Allow setting the product dictionaries. They may come from another family set or be restricted
        already, so the family candidates recorded for the previous ones are cleared, and left unknown.
        """
        self._product_dicts = value
        self._family_candidates, self._n_family_candidates, self._family_tie = None, None, None
        self._family_candidates_attempted = False

    @property
    def charge(self):
        """The net electric charge of the reaction PES"""
        if self._charge is None:
            if len(self.r_species):
                self._charge = self.get_rxn_charge()
        return self._charge

    @charge.setter
    def charge(self, value):
        """Allow setting the reaction charge"""
        if value is not None and not isinstance(value, int):
            raise InputError(f'Reaction charge must be an integer, got {value} which is a {type(value)}.')
        self._charge = value

    @property
    def multiplicity(self):
        """The electron spin multiplicity of the reaction PES"""
        if self._multiplicity is None:
            self._multiplicity = self.get_rxn_multiplicity()
            if self._multiplicity is not None:
                logger.info(f'Setting multiplicity of reaction {self.label} to {self._multiplicity}')
            elif len(self.r_species) and len(self.p_species):
                logger.error(f'Could not determine multiplicity for the reaction: {self.label}')
        return self._multiplicity

    @multiplicity.setter
    def multiplicity(self, value):
        """Allow setting the reaction multiplicity"""
        self._multiplicity = value
        if value is not None and not isinstance(value, int):
                raise InputError(f'Reaction multiplicity must be an integer, got {value} which is a {type(value)}.')

    @property
    def family(self):
        """The RMG reaction family"""
        if not self._family_determined:
            self._family = self.determine_family()[0]
            self._family_determined = True
        return self._family

    @family.setter
    def family(self, value):
        """
        Allow setting family. Product dictionaries that were already generated are restricted to the
        new family, and are discarded so that they are regenerated on demand if none of them belong
        to it. The family source is cleared, callers that know it (user input, a restart file) set it.
        """
        if value is not None and not isinstance(value, str):
            raise InputError(f'Reaction family must be a string, got {value} which is a {type(value)}.')
        self._family = value
        self._family_determined = True
        self._family_own_reverse = None
        self._family_source = None
        self._family_tie = None
        self._family_candidates_attempted = False
        if self._product_dicts is not None and value is not None:
            self._product_dicts = [product_dict for product_dict in self._product_dicts
                                   if product_dict['family'] == value] or None

    @property
    def family_own_reverse(self):
        """The RMG reaction family's own reverse property"""
        if self._family_own_reverse is None:
            self._family_own_reverse = self.get_family_own_reverse()
        return self._family_own_reverse

    @family_own_reverse.setter
    def family_own_reverse(self, value):
        """Allow setting family_own_reverse"""
        self._family_own_reverse = bool(value)

    @property
    def family_source(self):
        """How the RMG reaction family was chosen"""
        if not self._family_determined:
            _ = self.family
        return self._family_source

    @property
    def family_candidates(self):
        """Every RMG family that matched after the direction gate, and the gate that dropped it, if any"""
        self.ensure_family_candidates()
        return self._family_candidates

    @property
    def n_family_candidates(self):
        """The number of RMG families that matched after both gates"""
        self.ensure_family_candidates()
        return self._n_family_candidates

    @property
    def family_tie(self):
        """The families tied with the one used, that the most specific family rule did not decide, if any"""
        self.ensure_family_candidates()
        return self._family_tie

    def ensure_family_candidates(self):
        """
        Generate the product dictionaries, which records the family candidates, unless already done
        or already attempted since the family or the product dictionaries were last set. A family that
        was set and that the reaction does not match leaves the candidates unknown, the error is raised
        again wherever the product dictionaries are used.
        """
        if self._family_candidates is None and self._product_dicts is None and not self._family_candidates_attempted:
            self._family_candidates_attempted = True
            try:
                _ = self.product_dicts
            except ReactionError as e:
                logger.debug(f'Could not determine the family candidates of reaction {self.label}: {e}')

    def __str__(self) -> str:
        """Return a string representation of the object"""
        str_representation = f'ARCReaction('
        str_representation += f'label="{self.label}", '
        if self.preserve_param_in_scan is not None:
            str_representation += f'preserve_param_in_scan="{self.preserve_param_in_scan}", '
        str_representation += f'multiplicity={self.multiplicity}, '
        str_representation += f'charge={self.charge})'
        return str_representation

    def as_dict(self,
                reset_atom_ids: bool = False,
                report_family: bool = True,
                ) -> dict:
        """
        A helper function for dumping this object as a dictionary in a YAML file for restarting ARC.

        Args:
            reset_atom_ids (bool, optional): Whether to reset the atom IDs in the .mol Molecule attribute of reactant
                                             and product species. Useful when copying the object to avoid duplicate
                                             atom IDs between different object instances.
            report_family (bool, optional): Whether to report the reaction family.

        Returns:
            dict: The dictionary representation of the object instance.
        """
        reaction_dict = dict()
        reaction_dict['label'] = self.label
        if self.index is not None:
            reaction_dict['index'] = self.index
        reaction_dict['multiplicity'] = self.multiplicity
        if self.charge != 0:
            reaction_dict['charge'] = self.charge
        reaction_dict['reactants'] = self.reactants
        reaction_dict['products'] = self.products
        reaction_dict['r_species'] = [spc.as_dict(reset_atom_ids=reset_atom_ids) for spc in self.r_species]
        reaction_dict['p_species'] = [spc.as_dict(reset_atom_ids=reset_atom_ids) for spc in self.p_species]
        if self.ts_species is not None:
            reaction_dict['ts_species'] = self.ts_species.as_dict()
        self.write_atom_map_to_dict(reaction_dict)
        if self.done_opt_r_n_p is not None:
            reaction_dict['done_opt_r_n_p'] = self.done_opt_r_n_p
        if self.preserve_param_in_scan is not None:
            reaction_dict['preserve_param_in_scan'] = self.preserve_param_in_scan
        if report_family:
            if self.family is not None:
                reaction_dict['family'] = self.family
                reaction_dict['family_source'] = self._family_source
                if self._family_candidates is not None:
                    reaction_dict['family_candidates'] = self._family_candidates
                    reaction_dict['n_family_candidates'] = self._n_family_candidates
                if self._family_tie is not None:
                    reaction_dict['family_tie'] = self._family_tie
            if self.family_own_reverse:
                reaction_dict['family_own_reverse'] = self.family_own_reverse
        if self.long_kinetic_description:
            reaction_dict['long_kinetic_description'] = self.long_kinetic_description
        if len(self.ts_xyz_guess):
            reaction_dict['ts_xyz_guess'] = self.ts_xyz_guess
        reaction_dict['label'] = self.label
        if self.extensions:
            reaction_dict['extensions'] = copy.deepcopy(self.extensions)
        if self.ts_label is not None:
            reaction_dict['ts_label'] = self.ts_label
        return reaction_dict

    def from_dict(self,
                  reaction_dict: dict,
                  species_list: list | None = None,
                  ):
        """
        A helper function for loading this object from a dictionary in a YAML file for restarting ARC.
        """
        self.index = reaction_dict['index'] if 'index' in reaction_dict else None
        self.extensions = copy.deepcopy(check_extensions(reaction_dict.get('extensions'))) or None
        self.label = reaction_dict['label'] if 'label' in reaction_dict else ''
        self.multiplicity = reaction_dict['multiplicity'] if 'multiplicity' in reaction_dict else None
        self.charge = reaction_dict.get('charge')
        self.reactants = reaction_dict.get('reactants') or list()
        self.products = reaction_dict.get('products') or list()
        if 'family' in reaction_dict and reaction_dict['family'] is not None:
            self.family = reaction_dict['family']
            if 'family_source' in reaction_dict:
                self._family_source = reaction_dict['family_source']
            else:
                # as_dict() always writes the species, a reaction written by a user normally does not.
                self._family_source = 'restart_legacy' if 'r_species' in reaction_dict else 'input'
            self._family_candidates = reaction_dict.get('family_candidates')
            self._n_family_candidates = reaction_dict.get('n_family_candidates')
            self._family_tie = reaction_dict.get('family_tie')
        if 'family_own_reverse' in reaction_dict:
            self.family_own_reverse = reaction_dict['family_own_reverse']
        self.set_label_reactants_products(species_list)
        if not (len(self.reactants) * len(self.products)):
            raise InputError(f'Cannot determine reactants and/or products labels for reaction {self.label}')
        if not (len(self.reactants) * len(self.products)):
            raise InputError(f'All species in a reaction must be labeled (and the labels must correspond '
                             f'to respective Species in ARC).\nProblematic reaction:{self.label}')
        if self.ts_label is None:
            self.ts_label = reaction_dict['ts_label'] if 'ts_label' in reaction_dict else None
        if species_list is not None and 'r_species' in reaction_dict and len(reaction_dict['r_species']) \
                and 'p_species' in reaction_dict and len(reaction_dict['p_species']):
            self.r_species, self.p_species = list(), list()
            for spc in species_list:
                for r_spc_dict in reaction_dict['r_species']:
                    if r_spc_dict['label'] in [spc.label, spc.original_label]:
                        self.r_species.append(spc)
                for p_spc_dict in reaction_dict['p_species']:
                    if p_spc_dict['label'] in [spc.label, spc.original_label]:
                        self.p_species.append(spc)
        else:
            self.r_species = [ARCSpecies(species_dict=r_dict) for r_dict in reaction_dict['r_species']] \
                if 'r_species' in reaction_dict else self.r_species or list()
            self.p_species = [ARCSpecies(species_dict=p_dict) for p_dict in reaction_dict['p_species']] \
                if 'p_species' in reaction_dict else self.p_species or list()
        self.reactants = self.reactants or [spc.label for spc in self.r_species]
        self.products = self.products or [spc.label for spc in self.p_species]
        self.ts_species = ARCSpecies(species_dict=reaction_dict['ts_species']) if 'ts_species' in reaction_dict else None
        self.long_kinetic_description = reaction_dict['long_kinetic_description'] \
            if 'long_kinetic_description' in reaction_dict else ''
        self.ts_xyz_guess = reaction_dict['ts_xyz_guess'] if 'ts_xyz_guess' in reaction_dict \
            else reaction_dict['xyz'] if 'xyz' in reaction_dict else list()
        self.preserve_param_in_scan = reaction_dict['preserve_param_in_scan'] \
            if 'preserve_param_in_scan' in reaction_dict else None
        self.atom_map = reaction_dict['atom_map'] if 'atom_map' in reaction_dict else None
        self._set_atom_map(self._atom_map,
                           reaction_dict.get('atom_map_source'),
                           reaction_dict['atom_map_method'] if isinstance(reaction_dict.get('atom_map_method'), str)
                           else None)
        self.done_opt_r_n_p = reaction_dict['done_opt_r_n_p'] if 'done_opt_r_n_p' in reaction_dict else None

    def copy(self):
        """
        Get a copy of this object instance.

        Returns:
            ARCReaction: A copy of this object instance.
        """
        reaction_dict = self.as_dict(reset_atom_ids=True)
        copied_rxn = ARCReaction(reaction_dict=reaction_dict)
        copied_rxn._identity_reaction_warned = self._identity_reaction_warned
        return copied_rxn

    def flip_reaction(self, report_family: bool = True):
        """
        Get a copy of this object instance with flipped reactants and products.

        Args:
            report_family (bool, optional): Whether to report the reaction family.

        Returns:
            ARCReaction: A copy of this object instance with flipped reactants and products.
        """
        reaction_dict = self.as_dict(reset_atom_ids=True, report_family=report_family)
        reset_keys = ['label', 'index', 'atom_map', 'atom_map_source', 'atom_map_method', 'family',
                      'family_own_reverse', 'family_source', 'family_candidates', 'n_family_candidates',
                      'family_tie', 'long_kinetic_description']
        if 'r_species' in reaction_dict.keys() and 'p_species' in reaction_dict.keys():
            reaction_dict['r_species'], reaction_dict['p_species'] = reaction_dict['p_species'], reaction_dict['r_species']
        else:
            reset_keys.extend(['r_species', 'p_species'])
        if 'reactants' in reaction_dict.keys() and 'products' in reaction_dict.keys():
            reaction_dict['reactants'], reaction_dict['products'] = reaction_dict['products'], reaction_dict['reactants']
        else:
            reset_keys.extend(['reactants', 'products'])
        for key in reset_keys:
            if key in reaction_dict.keys():
                del reaction_dict[key]
        label_splits = self.label.split(self.arrow)
        reaction_dict['label'] = self.arrow.join([label_splits[1], label_splits[0]])
        flipped_rxn = ARCReaction(reaction_dict=reaction_dict)
        flipped_rxn.set_label_reactants_products()
        flipped_rxn._identity_reaction_warned = self._identity_reaction_warned
        return flipped_rxn

    def is_isomerization(self):
        """
        Determine whether this is an isomerization reaction (i.e., A <=> B).

        Returns:
            bool: Whether this is an isomerization reaction.
        """
        reactants, products = self.get_reactants_and_products(return_copies=False)
        return len(reactants) == 1 and len(products) == 1

    def is_unimolecular(self):
        """
        Determine whether this is a unimolecular reaction (e.g., A <=> B or A <=> B + C or A + B <=> C).

        Returns:
            bool: Whether this is a unimolecular reaction.
        """
        reactants, products = self.get_reactants_and_products(return_copies=False)
        return len(reactants) == 1 or len(products) == 1

    def is_identity_reaction(self) -> bool:
        """
        Determine whether the reactants and the products are the same species (e.g., [CH2]CCC <=> [CH2]CCC),
        including their stereochemistry. A species whose structure is unknown is not considered the same as any other.

        Returns:
            bool: Whether this is an identity reaction.
        """
        reactants, products = self.get_reactants_and_products(return_copies=False)
        if not len(reactants) or len(reactants) != len(products):
            return False
        unmatched = list(products)
        for reactant in reactants:
            index = next((i for i, product in enumerate(unmatched)
                          if reactant.is_isomorphic(product) and have_same_stereochemistry(reactant, product)), None)
            if index is None:
                return False
            del unmatched[index]
        return True

    def set_label_reactants_products(self, species_list: list[ARCSpecies] | None = None):
        """A helper function for settings the label, reactants, and products attributes for a Reaction"""
        # First make sure that reactants and products labels are defined (most often used).
        if not len(self.reactants) or not len(self.products):
            if self.label:
                if self.arrow not in self.label:
                    raise ReactionError(f'A reaction label must contain an arrow ("{self.arrow}")')
                reactants, products = self.label.split(self.arrow)
                if self.plus in reactants:
                    self.reactants = reactants.split(self.plus)
                else:
                    self.reactants = [reactants]
                if self.plus in products:
                    self.products = products.split(self.plus)
                else:
                    self.products = [products]
                self.reactants = [reactant.strip() for reactant in self.reactants]
                self.products = [product.strip() for product in self.products]
                if species_list is not None:
                    if len(self.reactants) and len(self.products):
                        labels = [spc.label for spc in species_list]
                        original_labels = [spc.original_label for spc in species_list]
                        for spc_label in self.reactants + self.products:
                            if spc_label not in labels + original_labels:
                                raise ValueError(f'The species {spc_label} appears in the reaction label\n'
                                                 f'{self.label}\n'
                                                 f'Yet no species with a corresponding label was defined in ARC.')
                    if not len(self.r_species) and len(self.reactants):
                        self.r_species = [spc for spc in species_list if spc.label in self.reactants
                                          or spc.original_label in self.reactants]
                    if not len(self.p_species) and len(self.products):
                        self.p_species = [spc for spc in species_list if spc.label in self.products
                                          or spc.original_label in self.products]
            elif len(self.r_species) and len(self.p_species):
                self.reactants = [r.label for r in self.r_species]
                self.products = [p.label for p in self.p_species]
        if not self.label:
            if len(self.reactants) and len(self.products):
                self.label = self.arrow.join([self.plus.join(r for r in self.reactants),
                                              self.plus.join(p for p in self.products)])
            elif len(self.r_species) and len(self.p_species):
                self.label = self.arrow.join([self.plus.join(r.label for r in self.r_species),
                                              self.plus.join(p.label for p in self.p_species)])
        if not self.label and not (len(self.reactants) * len(self.products)):
            raise ReactionError('Either a label or reactants and products lists must be specified')
        self.reactants = [check_label(reactant)[0] for reactant in self.reactants]
        self.products = [check_label(product)[0] for product in self.products]
        if bool(len(self.reactants)) ^ bool(len(self.products)):
            raise ReactionError(f'Both the reactants and products must be specified for a reaction, '
                                f'got: reactants = {self.reactants}, products = {self.products}.')

    def get_rxn_charge(self) -> int | None:
        """
        Get the net charge of the reaction PES as the stoichiometric sum of the reactant charges.

        Returns:
            int | None: The reaction charge, ``None`` if the reactant species are not set.
        """
        if len(self.r_species):
            return sum(r.charge * self.get_species_count(species=r, well=0) for r in self.r_species)
        return None

    def get_rxn_multiplicity(self) -> int | None:
        """
        Determine the surface multiplicity from the multiplicities of the reactant and product species.

        Returns:
            int | None: The reaction multiplicity, ``None`` if it cannot be determined, e.g., if the
                        species needed to determine it are not attached yet.
        """
        reactants, products = self.get_reactants_and_products()
        multiplicity = None
        if not len(reactants):
            return None
        if len(reactants) == 1:
            return reactants[0].multiplicity
        if len(products) == 1:
            return products[0].multiplicity
        if not len(products):
            return None
        ordered_r_mult_list = sorted([r_spc.multiplicity for r_spc in reactants])
        ordered_p_mult_list = sorted([p_spc.multiplicity for p_spc in products])

        for list_1, list_2 in [(ordered_r_mult_list, ordered_p_mult_list),
                               (ordered_p_mult_list, ordered_r_mult_list)]:
            if all(m == 1 for m in list_1) and multiplicity is None:
                multiplicity = 1  # S + S = S or T
                break
            if all(m == 2 for m in list_1) and len(list_1) == 2 \
                    and all(m == 2 for m in list_2) and len(list_2) == 2 and multiplicity is None:
                multiplicity = 1  # D + D = S or T
                break
            if 2 in list_1 and all(m == 1 for i, m in enumerate(list_1) if i != list_1.index(2)):
                multiplicity = 2  # S + D = D
                break
            if 3 in list_1 and all(m == 1 for i, m in enumerate(list_1) if i != list_1.index(3)):
                multiplicity = 3  # S + T = T
                break
            if 4 in list_1 and all(m == 1 for i, m in enumerate(list_1) if i != list_1.index(4)):
                multiplicity = 4  # S + Q = Q
                break
            if all(m == 2 for m in list_1):
                # D + D = S or T
                # D + D + D = D or Q
                if len(list_1) % 2 == 0:  # even number of D's in list_1, m must be an odd number
                    if any(m > 2 for m in list_2):
                        multiplicity = max(list_2) if max(list_2) % 2 == 1 else max(list_2) - 1
                else:  # odd number of D's in list_1, m must be even
                    multiplicity = max(list_2) if max(list_2) % 2 == 0 else max(list_2) - 1
            if all(m == 3 for m in list_1):
                # T + T = S or P
                # T + T + T = T or 7
                if len(list_1) % 2 == 0:  # even number of T's in list_1, m must be 1 or 5
                    multiplicity = 1
                    logger.warning(f'ASSUMING a multiplicity of 1 (singlet) for reaction {self.label}')
                else:  # odd number of D's in list_1, m must be 3 or 7
                    multiplicity = 3
                    logger.warning(f'ASSUMING a multiplicity of 3 (triplet) for reaction {self.label}')
            if list_1 == [2, 3] and 4 not in list_2:
                # D + T = D or Q
                multiplicity = 2
                logger.warning(f'ASSUMING a multiplicity of 2 (doublet) for reaction {self.label}')

        if multiplicity is None:
            logger.error(f'Could not determine multiplicity for reaction {self.label}')
            return None
        return multiplicity

    def get_product_dicts(self,
                          rmg_family_set: list[str] | str | None = None,
                          consider_rmg_families: bool = True,
                          consider_arc_families: bool = True,
                          discover_own_reverse_rxns_in_reverse: bool = False,
                          dropped_families: dict[str, str] | None = None,
                          ) -> list[dict]:
        """
        A helper function for getting the RMG family product_dicts using the ARC family module.

        Structure of the returned product_dicts::

            [{'family': str: Family label,
              'group_labels': tuple[str, str]: Group labels used to generate the products,
              'products': list[Molecule]: The generated products,
              'r_label_map': dict[int, str]: Mapping of reactant atom indices to labels,
              'p_label_map': dict[str, int]: Mapping of product labels to atom indices
                                             (refers to the given 'products' in this dict
                                             and not to the products of the original reaction),
              'own_reverse': bool: Whether the family's template also represents its own reverse,
              'discovered_in_reverse': bool: Whether the reaction was discovered in reverse},
             ]

        Args:
            rmg_family_set (list[str] | str, optional): The RMG family set to use.
                                                        ``None`` (the default) means ``settings['rmg_family_set']``,
                                                        read on every call.
            consider_rmg_families (bool, optional): Whether to consider RMG's families in addition to ARC's.
            consider_arc_families (bool, optional): Whether to consider ARC's families in addition to RMG's.
            discover_own_reverse_rxns_in_reverse (bool, optional): Whether to discover own reverse reactions in reverse.
            dropped_families (dict[str, str], optional): If given, filled with the families that matched after the
                                                         direction gate but were dropped by a later gate.

        Returns:
            list[dict]: A list of dictionaries with the RMG reaction family products.
        """
        product_dicts = get_reaction_family_products(rxn=self,
                                                     rmg_family_set=rmg_family_set,
                                                     consider_rmg_families=consider_rmg_families,
                                                     consider_arc_families=consider_arc_families,
                                                     discover_own_reverse_rxns_in_reverse=discover_own_reverse_rxns_in_reverse,
                                                     dropped_families=dropped_families,
                                                     )
        return product_dicts

    def restrict_product_dicts_to_family(self,
                                         product_dicts: list[dict],
                                         dropped_families: dict[str, str] | None = None,
                                         ) -> list[dict]:
        """
        Restrict family product dictionaries to the entries of a single reaction family,
        and record every family that matched and how the family was chosen.

        The retained family is this reaction's family if one was set, otherwise the family of the
        first entry, which prioritize_family_product_dicts() ranked first. Entries of any other family
        are dropped, so that a family recipe is only ever combined with an atom label map generated by
        that same family.

        Args:
            product_dicts (list[dict]): The family product dictionaries to restrict, in ranked order.
            dropped_families (dict[str, str], optional): The families that matched after the direction gate
                                                         but were dropped by a later gate, mapped to that gate.

        Raises:
            ReactionError: If this reaction's family was set and none of the entries belong to it,
                           unless that family is unavailable.

        Returns:
            list[dict]: The product dictionaries belonging to a single family,
                        empty if this reaction's family was set and is unavailable.
        """
        families = list()
        for product_dict in product_dicts:
            if product_dict['family'] not in families:
                families.append(product_dict['family'])
        if not len(families):
            if self._family is not None and self.get_reaction_family_object(family=self._family) is None:
                self._family_candidates, self._n_family_candidates, self._family_tie = None, None, None
            else:
                self._family_candidates, self._n_family_candidates, self._family_tie = list(), 0, None
            return product_dicts
        family = self._family if self._family is not None else families[0]
        restricted = [product_dict for product_dict in product_dicts if product_dict['family'] == family]
        if not len(restricted):
            if self.get_reaction_family_object(family=family) is None:
                self._family_candidates, self._n_family_candidates, self._family_tie = None, None, None
                return restricted
            raise ReactionError(f'Reaction {self.label} was assigned the {family} family, but it does not match '
                                f'this family. The families it does match are: {families}.')
        self._family_candidates = [{'family': candidate, 'dropped_by': None} for candidate in families] \
            + [{'family': candidate, 'dropped_by': gate} for candidate, gate in (dropped_families or dict()).items()]
        self._n_family_candidates = len(families)
        dropped = f' The {list(dropped_families)} families also matched, and were dropped by the ' \
                  f'{sorted(set(dropped_families.values()))}.' if dropped_families else ''
        if self._family is None:
            self._family_source = 'rule'
            tied = get_undecided_family_ties(product_dicts)
            self._family_tie = {'families': [family] + tied, 'searched': family, 'not_searched': tied} if tied else None
            if tied:
                logger.warning(f'Reaction {self.label} matches the {[family] + tied} families through different bond '
                               f'changes. This is an overlap tie that the most specific family rule does not decide, '
                               f'so {family} is used by the fewest bond changes and then the family order, and the '
                               f'{tied} channel(s) will not be searched. Set the "family" attribute of this reaction '
                               f'to choose the channel to search.{dropped}')
            elif len(families) > 1:
                logger.warning(f'Reaction {self.label} matches several reaction families: {families}. '
                               f'Using {family}, ranked first by the most specific family rule, then by the '
                               f'fewest bond changes. Set the "family" attribute of this reaction to choose a '
                               f'different one.{dropped}')
            else:
                logger.info(f'Reaction {self.label} matches the {family} family.{dropped}')
        else:
            if self._family_source in ('rule', 'restart_legacy'):
                tied = get_undecided_family_ties(product_dicts, head=family)
                self._family_tie = {'families': [family] + tied, 'searched': family, 'not_searched': tied} if tied else None
                if family != families[0]:
                    logger.info(f'Reaction {self.label} keeps the {family} family that was chosen before, although '
                                f'{families[0]} is now ranked first.')
            if len(families) > 1 or dropped:
                logger.info(f'Reaction {self.label} was assigned the {family} family, '
                            f'it also matches {[f for f in families if f != family]}.{dropped}')
        self.warn_if_identity_reaction(family=family)
        return restricted

    def adopt_product_dicts(self,
                            product_dicts: list[dict],
                            dropped_families: dict[str, str] | None = None,
                            ) -> list[dict]:
        """
        Adopt family product dictionaries generated outside the cached ``product_dicts`` property,
        e.g., from a wider RMG family set, as this reaction's product dictionaries.

        The entries are first restricted by restrict_product_dicts_to_family(), so a preset family is
        never replaced: only its own entries are kept, and none are kept if it is unavailable. If no
        family was set, the family ranked first is chosen, and its source, candidates, and tie are
        recorded as they would be when the product dictionaries are generated on demand.

        Args:
            product_dicts (list[dict]): The family product dictionaries to adopt, in ranked order.
            dropped_families (dict[str, str], optional): The families that matched after the direction gate
                                                         but were dropped by a later gate, mapped to that gate.

        Raises:
            ReactionError: If this reaction's family was set, is available, and none of the entries belong to it.

        Returns:
            list[dict]: The adopted product dictionaries, empty if none belong to this reaction's family.
        """
        restricted = self.restrict_product_dicts_to_family(product_dicts, dropped_families=dropped_families)
        if len(restricted):
            self._product_dicts = restricted
            if self._family is None:
                self._family = restricted[0]['family']
                self._family_own_reverse = None
                self._family_determined = True
        return restricted

    def warn_if_identity_reaction(self, family: str):
        """
        Warn once, when the family is chosen or before the TS search of a preset or restored family, if this is
        an identity reaction, since the IRC end points then do not discriminate the channel. An unavailable family
        is named with its cause, as not searched. Copies and flipped copies of this reaction do not warn again.

        Args:
            family (str): The family to be searched.
        """
        if self._identity_reaction_warned or not self.is_identity_reaction():
            return
        self._identity_reaction_warned = True
        if self.get_reaction_family_object(family=family) is None and family in self.unavailable_families:
            channel = f'The {family} family is unavailable, not searched: {self.unavailable_families[family]}'
        else:
            channel = f'The {family} family will be searched.'
        logger.warning(f'Reaction {self.label} is an identity reaction (its reactants and products are the same '
                       f'species), so the IRC end points do not discriminate the channel. {channel} Set the '
                       f'"family" attribute of this reaction to search another channel.')

    def get_family_own_reverse(self) -> bool:
        """
        Get whether this reaction's family template also represents its own reverse.

        Returns:
            bool: Whether the family's template also represents its own reverse.
        """
        family = self.family
        if family is None:
            return False
        try:
            reaction_family = self.get_reaction_family_object()
        except FileNotFoundError:
            logger.error(f'Could not find the groups file of the {family} family of reaction {self.label}, '
                         f'assuming that this family is not its own reverse.')
            return False
        return reaction_family.own_reverse if reaction_family is not None else False

    def get_reaction_family_object(self, family: str | None = None) -> ReactionFamily | None:
        """
        Get the ReactionFamily object of this reaction's family, or of another family.

        A family whose recipe is malformed is recorded in ``unavailable_families`` with its cause,
        so this reaction is treated as having no usable family and other reactions are unaffected.
        If it is this reaction's family, its candidates, count, and tie are left unknown, since it was not searched.

        Args:
            family (str, optional): The family label. Defaults to the reaction's own family.

        Returns:
            ReactionFamily | None: The family object, ``None`` if there is no family or it is unavailable.
        """
        family = family or self.family
        if family is None:
            return None
        try:
            return get_reaction_family(label=family)
        except RecipeError as e:
            if family not in self.unavailable_families:
                logger.warning(f'Reaction {self.label} cannot use the {family} family, which is unavailable: {e}')
            self.unavailable_families[family] = str(e)
            if family == self._family:
                self._family_candidates, self._n_family_candidates, self._family_tie = None, None, None
            return None

    def determine_family(self,
                         rmg_family_set: list[str] | str | None = None,
                         consider_rmg_families: bool = True,
                         consider_arc_families: bool = True,
                         discover_own_reverse_rxns_in_reverse: bool = False,
                         ):
        """
        Determine the RMG reaction family.
        When all arguments are left at their defaults, the cached ``product_dicts`` property is used
        instead of generating a new product dicts list.

        Args:
            rmg_family_set (list[str] | str, optional): The RMG family set to use.
                                                        ``None`` (the default) means ``settings['rmg_family_set']``,
                                                        read on every call.
            consider_rmg_families (bool, optional): Whether to consider RMG's families in addition to ARC's.
            consider_arc_families (bool, optional): Whether to consider ARC's families in addition to RMG's.
            discover_own_reverse_rxns_in_reverse (bool, optional): Whether to discover own reverse reactions in reverse.

        Returns:
            tuple[str | None, bool | None]: The reaction family label,
                and whether the family's template also represents its own reverse.
        """
        if rmg_family_set is None and consider_rmg_families and consider_arc_families and not discover_own_reverse_rxns_in_reverse:
            product_dicts = self.product_dicts
        else:
            product_dicts = get_reaction_family_products(rxn=self,
                                                         rmg_family_set=rmg_family_set,
                                                         consider_rmg_families=consider_rmg_families,
                                                         consider_arc_families=consider_arc_families,
                                                         discover_own_reverse_rxns_in_reverse=discover_own_reverse_rxns_in_reverse,
                                                         )
        if len(product_dicts):
            family, family_own_reverse = product_dicts[0]['family'], product_dicts[0]['own_reverse']
            return family, family_own_reverse
        return None, None

    def check_attributes(self):
        """Check that the Reaction object is defined correctly"""
        self.set_label_reactants_products()
        if not self.label:
            raise ReactionError('A reaction seems to not be defined correctly')
        if self.arrow not in self.label:
            raise ReactionError(f'A reaction label must include a double ended arrow with spaces on both '
                                f'sides: "{self.arrow}". Got:{self.label}')
        if '+' in self.label and self.plus not in self.label:
            raise ReactionError(f'Reactants or products in a reaction label must separated with {self.plus} '
                                f'(has spaces on both sides). Got:{self.label}')
        species_labels = self.label.split(self.arrow)
        reactants = [check_label(reactant)[0] for reactant in species_labels[0].split(self.plus)]
        products = [check_label(product)[0] for product in species_labels[1].split(self.plus)]
        if len(self.reactants):
            for reactant in reactants:
                if reactant not in self.reactants:
                    raise ReactionError(f'Reactant {reactant} from the reaction label {self.label} '
                                        f'is not in self.reactants ({self.reactants})')
            for reactant in self.reactants:
                if reactant not in reactants:
                    raise ReactionError(f'Reactant {reactant} is not in the reaction label ({self.label})')
        if len(self.products):
            for product in products:
                if product not in self.products:
                    raise ReactionError(f'Product {product} from the reaction {self.label} '
                                        f'is not in self.products ({self.products})')
            for product in self.products:
                if product not in products:
                    raise ReactionError(f'Product {product} is not in the reaction label ({self.label})')
        if len(self.r_species):
            for reactant in self.r_species:
                if reactant.label not in self.reactants:
                    raise ReactionError(f'Reactant {reactant.label} from {self.label} '
                                        f'is not in self.reactants ({self.reactants})')
            for reactant in reactants:
                if reactant not in [r.label for r in self.r_species]:
                    raise ReactionError(f'Reactant {reactant} from the reaction label {self.label} '
                                        f'is not in self.r_species ({[r.label for r in self.r_species]})')
            for reactant in self.reactants:
                if reactant not in [r.label for r in self.r_species]:
                    raise ReactionError(f'Reactant {reactant} is not in '
                                        f'self.r_species ({[r.label for r in self.r_species]})')
        if len(self.p_species):
            for product in self.p_species:
                if product.label not in self.products:
                    raise ReactionError(f'Product {product.label} from {self.label} '
                                        f'is not in self.products ({self.reactants})')
            for product in products:
                if product not in [p.label for p in self.p_species]:
                    raise ReactionError(f'Product {product} from the reaction label {self.label} '
                                        f'is not in self.p_species ({[p.label for p in self.p_species]})')
            for product in self.products:
                if product not in [p.label for p in self.p_species]:
                    raise ReactionError(f'Product {product} is not in '
                                        f'self.p_species ({[p.label for p in self.p_species]})')

    def remove_dup_species(self):
        """
        Make sure each species is considered only once in reactants, products, r_species, and p_species.
        The same species in the reactants/products is considered through get_species_count().
        """
        self.reactants = sorted(list(set(self.reactants)))
        self.products = sorted(list(set(self.products)))
        self.r_species = remove_dup_species(self.r_species)
        self.p_species = remove_dup_species(self.p_species)

    def check_done_opt_r_n_p(self):
        """
        Check whether the ``final_xyz`` attributes of all ``r_species`` and ``p_species``
        are populated, and flag ``self.done_opt_r_n_p`` as ``True`` if they are.
        Useful to know when to spawn TS search jobs.
        """
        if not self.done_opt_r_n_p:
            self.done_opt_r_n_p = all(spc.final_xyz is not None for spc in self.r_species + self.p_species)

    def check_atom_balance(self,
                           ts_xyz: dict | None = None,
                           raise_error: bool = True,
                           ) -> bool:
        """
        Check atom balance between reactants, TSs, and product wells.

        Args:
            ts_xyz (dict | None): An alternative TS xyz to check.
                                     If unspecified, user guesses and the ts_species will be checked.
            raise_error (bool, optional): Whether to raise an error if an imbalance is found.

        Raises:
            ReactionError: If not all wells and TSs are atom balanced.
                           The exception is not raised if ``raise_error`` is ``False``.

        Returns:
            bool: Whether all wells and TSs are atom balanced.
        """
        balanced_wells, balanced_ts_xyz, balanced_xyz_guess, balanced_ts_species_mol, balanced_ts_species_xyz = \
            True, True, True, True, True
        r_well, p_well = '', ''

        for reactant in self.r_species:
            count = self.get_species_count(species=reactant, well=0)
            entry = _get_atom_balance_entry(species=reactant)
            if entry:
                r_well += (entry + '\n') * count
            else:
                r_well = ''
                break

        for product in self.p_species:
            count = self.get_species_count(species=product, well=1)
            entry = _get_atom_balance_entry(species=product)
            if entry:
                p_well += (entry + '\n') * count
            else:
                p_well = ''
                break

        if r_well:
            for xyz_guess in self.ts_xyz_guess:
                balanced_xyz_guess *= check_atom_balance(entry_1=xyz_guess, entry_2=r_well)

            if p_well:
                balanced_wells = check_atom_balance(entry_1=r_well, entry_2=p_well)

            if ts_xyz:
                balanced_ts_xyz = check_atom_balance(entry_1=ts_xyz, entry_2=r_well)

            if self.ts_species is not None:
                if self.ts_species.mol is not None:
                    balanced_ts_species_mol = check_atom_balance(entry_1=self.ts_species.mol, entry_2=r_well)

                ts_xyz = self.ts_species.get_xyz()
                if ts_xyz is not None:
                    balanced_ts_species_xyz = check_atom_balance(entry_1=self.ts_species.get_xyz(), entry_2=r_well)

        if not balanced_wells:
            logger.error(f'The reactant(s) and product(s) wells of reaction {self.label}, are not atom balanced.')
        if not balanced_ts_xyz:
            logger.error(f'The generated TS xyz for reaction {self.label} '
                         f'is not atom balances with the reactant(s) well.')
        if not balanced_ts_species_mol:
            logger.error(f'The TS mol for reaction {self.label} is not atom balances with the reactant(s) well.')
        if not balanced_ts_species_xyz:
            logger.error(f'The TS coordinates for reaction {self.label} '
                         f'are not atom balances with the reactant(s) well.')
        if not balanced_xyz_guess:
            logger.error(f'Check TS xyz user guesses of reaction {self.label}, '
                         f'some are not atom balances with the reactant(s) well.')
        if not all([balanced_wells, balanced_ts_xyz, balanced_ts_species_mol,
                    balanced_ts_species_xyz, balanced_xyz_guess]):
            if raise_error:
                raise ReactionError(f'The Reaction {self.label} is not atom balanced.\n'
                                    f'balanced wells: {balanced_wells}\n'
                                    f'balanced ts xyz: {balanced_ts_xyz}\n'
                                    f'balanced ts species mol: {balanced_ts_species_mol}\n'
                                    f'balanced ts species xyz: {balanced_ts_species_xyz}\n'
                                    f'balanced xyz guess: {bool(balanced_xyz_guess)}')
            return False

        return True

    def check_charge_balance(self) -> None:
        """
        Check that the reactants and products carry the same net charge, and that it matches the reaction charge.

        Raises:
            ReactionError: If the reactant and product charges differ, or the reaction charge does not match them.
        """
        if not len(self.r_species) or not len(self.p_species):
            return
        r_charge = self.get_rxn_charge()
        p_charge = sum(p.charge * self.get_species_count(species=p, well=1) for p in self.p_species)
        if r_charge != p_charge:
            raise ReactionError(f'Reaction {self.label} is not charge balanced: the reactants carry a net charge of '
                                f'{r_charge}, the products {p_charge}.')
        if self.charge != r_charge:
            raise ReactionError(f'Reaction {self.label} was given charge {self.charge}, '
                                f'but its reactants and products carry a net charge of {r_charge}.')

    def get_species_count(self,
                          species: ARCSpecies | None = None,
                          label: str | None = None,
                          well: int = 0,
                          ) -> int:
        """
        Get the number of times a species participates in the reactants or products well.
        Either ``species`` or ``label`` must be given.

        Args:
            species (ARCSpecies, optional): The species to check.
            label (str, optional): The species label.
            well (int, optional): Either ``0`` or ``1`` for the reactants or products well, respectively.

        Returns:
            int | None:
                The number of occurrences of this species in the respective well.
        """
        if species is None and label is None:
            raise ValueError('Called get_species_count without a species nor its label.')
        if well not in [0, 1]:
            raise ValueError(f'Got well = {well}, expected either 0 or 1.')
        label = species.label if species is not None else label
        well_str = self.label.split('<=>')[well]
        wells = [check_label(spc_label)[0] for spc_label in well_str.strip().split(self.plus)]
        count = sum([label == spc_label for spc_label in wells])
        return count

    def get_reactants_and_products(self,
                                   return_copies: bool = True,
                                   ) -> tuple[list[ARCSpecies], list[ARCSpecies]]:
        """
        Get a list of reactant and product species including duplicate species, if any.
        The species could either be ``ARCSpecies`` or ``RMGSpecies`` object instance.

        Args:
            return_copies (bool, optional): Whether to return unique object instances using the copy() method.

        Returns: tuple[list[ARCSpecies], list[ARCSpecies]]
            The reactants and products.
        """
        reactants, products = list(), list()
        for r_spc in self.r_species:
            for i in range(self.get_species_count(species=r_spc, well=0)):
                reactants.append(r_spc.copy() if return_copies else r_spc)
        for p_spc in self.p_species:
            for i in range(self.get_species_count(species=p_spc, well=1)):
                products.append(p_spc.copy() if return_copies else p_spc)
        return reactants, products

    def get_expected_changing_bonds(self,
                                    r_label_dict: dict[str, int],
                                    family: str | None = None,
                                    ) -> tuple[list[tuple[int, int]] | None, list[tuple[int, int]] | None]:
        """
        Get the expected forming and breaking bonds from the RMG reaction template.

        Args:
            r_label_dict (dict[str, int]): The RMG reaction atom labels and corresponding atom indices
                                           of atoms in a TemplateReaction.
            family (str, optional): The reaction family label to take the recipe from.
                                    Defaults to the reaction's own family.

        Returns:
            tuple[list[tuple[int, int]], list[tuple[int, int]]]:
                A list of tuples of atom indices representing breaking and forming bonds.
        """
        reaction_family = self.get_reaction_family_object(family=family)
        if reaction_family is None:
            return None, None
        # E.g.: [['BREAK_BOND', '*1', 1, '*2'], ['FORM_BOND', '*2', 1, '*3'], ['GAIN_RADICAL', '*1', '1']]
        expected_breaking_bonds = [tuple(sorted([r_label_dict[action[1]], r_label_dict[action[3]]]))
                                   for action in reaction_family.actions if action[0] == 'BREAK_BOND']
        expected_forming_bonds = [tuple(sorted([r_label_dict[action[1]], r_label_dict[action[3]]]))
                                  for action in reaction_family.actions if action[0] == 'FORM_BOND']
        return expected_breaking_bonds, expected_forming_bonds

    def get_number_of_atoms_in_reaction_zone(self) -> int | None:
        """
        Get the number of atoms that participate in the reaction zone according to the reaction's RMG recipe.

        Returns:
            int: The number of atoms that participate in the reaction zone.
        """
        family = self.get_reaction_family_object()
        if family is None:
            return None
        # E.g.: [['BREAK_BOND', '*1', 1, '*2'], ['FORM_BOND', '*2', 1, '*3'], ['GAIN_RADICAL', '*1', '1']
        labels = list()
        for action in family.actions:
            for entry in action:
                if isinstance(entry, str) and '*' in entry:
                    labels.append(entry)
        labels = set(labels)
        return len(labels)

    def get_single_mapped_product_xyz(self) -> ARCSpecies | None:
        """
        Get a copy of the product species with mapped cartesian coordinates of a reaction with a single product.

        Returns:
            ARCSpecies | None: The corresponding ARCSpecies object with mapped coordinates.
        """
        if len(self.p_species) > 1:
            logger.error(f'Can only return a mapped product for reactions with a single product, '
                         f'got {len(self.p_species)}.')
            return None
        mapped_xyz = sort_xyz_using_indices(xyz_dict=self.p_species[0].get_xyz(), indices=self.atom_map)
        mapped_product = ARCSpecies(label=self.p_species[0].label,
                                    mol=self.p_species[0].mol.copy(deep=True),
                                    multiplicity=self.p_species[0].multiplicity,
                                    charge=self.p_species[0].charge,
                                    xyz=mapped_xyz,
                                    )
        return mapped_product

    def get_reactants_xyz(self, return_format='str') -> dict | str:
        """
        Get a combined string/dict representation of the cartesian coordinates of all reactant species.
        A species participating more than once in the reactant well contributes its atoms once per
        occurrence.

        Args:
            return_format (str): Either ``'dict'`` to return a dict format or ``'str'`` to return a string format.
                                 Default: ``'str'``.

        Returns: dict | str
            The combined cartesian coordinates.

        Todo:
            Orient the fragments according to the reactive site.
        """
        xyz_dict = dict()
        reactants = [spc for spc in self.r_species
                     for _ in range(self.get_species_count(species=spc, well=0))]
        if len(reactants) == 1:
            xyz_dict = reactants[0].get_xyz()
        elif len(reactants) >= 2:
            xyz_dict = {'symbols': tuple(), 'isotopes': tuple(), 'coords': tuple()}
            for i, reactant in enumerate(reactants):
                xyz = translate_to_center_of_mass(reactant.get_xyz())
                if i:
                    xyz = translate_xyz(xyz_dict=xyz,
                                        translation=(sum(spc.radius for spc in reactants[:i]) * 1.1 * i, 0, 0))
                xyz_dict['symbols'] += xyz['symbols']
                xyz_dict['isotopes'] += xyz['isotopes']
                xyz_dict['coords'] += xyz['coords']
        xyz_dict = translate_to_center_of_mass(check_xyz_dict(xyz_dict))
        if return_format == 'str':
            xyz_dict = xyz_to_str(xyz_dict)
        return xyz_dict

    def get_products_xyz(self,
                         return_format='str',
                         align_to_reactants: bool = False,
                         ) -> dict | str:
        """
        Get a combined string/dict representation of the cartesian coordinates of all product species.
        The resulting coordinates are ordered as the reactants using an atom map.
        A species participating more than once in the product well contributes its atoms once per
        occurrence.

        Args:
            return_format (str): Either ``'dict'`` to return a dict format or ``'str'`` to return a string format.
                                 Default: ``'str'``.
            align_to_reactants (bool, optional): Whether to rigidly superimpose (Kabsch) each product fragment
                                                 onto the reactant atoms it maps to, so that each product atom
                                                 starts near the reactant atom it corresponds to. This gives
                                                 double-ended TS search methods (e.g., NEB, QST2) a short and
                                                 physical interpolation path. If the alignment cannot be
                                                 performed (e.g., no atom map), the default (unaligned)
                                                 placement is returned instead. Default: ``False``.

        Returns: dict | str
            The combined cartesian coordinates.
        """
        # Expand each species by its count in the product well (see get_reactants_xyz) so that a
        # repeated product contributes all of its atoms and the combined geometry matches the atom map.
        products = [spc for spc in self.p_species
                    for _ in range(self.get_species_count(species=spc, well=1))]
        xyz_dict = self._get_products_xyz_aligned_to_reactants(products) if align_to_reactants else None
        if xyz_dict is None:
            if len(products) == 1:
                xyz_dict = products[0].get_xyz()
            else:
                xyz_dict = {'symbols': tuple(), 'isotopes': tuple(), 'coords': tuple()}
                for i, product in enumerate(products):
                    xyz = translate_to_center_of_mass(product.get_xyz())
                    if i:
                        xyz = translate_xyz(xyz_dict=xyz,
                                            translation=(sum(spc.radius for spc in products[:i]) * 1.1 * i, 0, 0))
                    xyz_dict['symbols'] += xyz['symbols']
                    xyz_dict['isotopes'] += xyz['isotopes']
                    xyz_dict['coords'] += xyz['coords']
            xyz_dict = translate_to_center_of_mass(check_xyz_dict(xyz_dict))
            xyz_dict = sort_xyz_using_indices(xyz_dict=xyz_dict, indices=self.atom_map)
        if return_format == 'str':
            xyz_dict = xyz_to_str(xyz_dict)
        return xyz_dict

    def _get_products_xyz_aligned_to_reactants(self, products: list) -> dict | None:
        """
        Build the combined product coordinates with each product fragment rigidly superimposed (Kabsch)
        onto the reactant atoms it maps to via the reaction's atom map.

        Each fragment keeps its own (e.g., optimized) internal geometry, but is rotated and translated
        so that its atoms overlay the corresponding reactant atoms. The combined coordinates are returned
        in the reactant frame (as returned by :meth:`get_reactants_xyz`) and ordered as the reactants
        (i.e., already sorted using the atom map).

        Args:
            products (list): The product ARCSpecies, expanded by their respective counts in the product well
                             (a species formed more than once, e.g. 'A <=> B + B', appears once per occurrence).

        Returns: dict | None
            The combined, aligned, reactant-ordered cartesian coordinates,
            or ``None`` if the alignment cannot be performed.
        """
        if self.atom_map is None:
            logger.warning(f'Cannot align the products of reaction {self.label} to the reactants '
                           f'without an atom map. Using the unaligned product placement instead.')
            return None
        product_xyzs = [product.get_xyz() for product in products]
        reactant_xyzs = [reactant.get_xyz() for reactant in self.r_species]
        if any(xyz is None for xyz in product_xyzs + reactant_xyzs):
            logger.warning(f'Cannot align the products of reaction {self.label} to the reactants, '
                           f'since not all species have coordinates. '
                           f'Using the unaligned product placement instead.')
            return None
        num_atoms = sum(len(xyz['symbols']) for xyz in product_xyzs)
        if len(self.atom_map) != num_atoms or sorted(self.atom_map) != list(range(num_atoms)):
            logger.warning(f'Cannot align the products of reaction {self.label} to the reactants: '
                           f'the atom map is not a valid permutation of the {num_atoms} product atoms. '
                           f'Using the unaligned product placement instead.')
            return None
        reactants_xyz = self.get_reactants_xyz(return_format='dict')
        if len(reactants_xyz['symbols']) != num_atoms:
            logger.warning(f'Cannot align the products of reaction {self.label} to the reactants: '
                           f'the reactants have {len(reactants_xyz["symbols"])} atoms, '
                           f'while the products have {num_atoms} atoms. '
                           f'Using the unaligned product placement instead.')
            return None
        # self.atom_map[reactant_index] = product_index; invert it to look up reactant atoms by product index.
        inverse_map = [0] * num_atoms
        for r_index, p_index in enumerate(self.atom_map):
            inverse_map[p_index] = r_index
        combined_xyz = {'symbols': tuple(), 'isotopes': tuple(), 'coords': tuple()}
        offset = 0
        for product_xyz in product_xyzs:
            fragment_size = len(product_xyz['symbols'])
            ref_coords = [reactants_xyz['coords'][inverse_map[offset + j]] for j in range(fragment_size)]
            aligned_xyz = align_xyz_to_ref_coords(xyz_dict=product_xyz, ref_coords=ref_coords)
            combined_xyz['symbols'] += aligned_xyz['symbols']
            combined_xyz['isotopes'] += aligned_xyz['isotopes']
            combined_xyz['coords'] += aligned_xyz['coords']
            offset += fragment_size
        xyz_dict = check_xyz_dict(combined_xyz)
        xyz_dict = sort_xyz_using_indices(xyz_dict=xyz_dict, indices=self.atom_map)
        return xyz_dict

    def get_element_mass(self) -> list[float]:
        """
        Get the mass of all elements of a reaction. Uses the atom order of the reactants.

        Returns:
            list[float]: The masses of all elements in the reactants.
        """
        masses = list()
        for reactant in self.get_reactants_and_products()[0]:
            for atom in reactant.mol.atoms:
                masses.append(get_element_mass(atom.element.symbol)[0])
        return masses

    def get_bonds(self,
                  r_bonds_only: bool = False,
                  ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """
        Get the connectivity of the reactants and products, all mapped to the atom indices of the reactants.

        Args:
            r_bonds_only (bool, optional): Whether to return only the reactant bonds.

        Returns:
            tuple[list[tuple[int, int]], list[tuple[int, int]]]:
                A length-2 tuple is which entries represent reactants and product information, respectively.
                Each entry is a list of tuples, each represents a bond and contains sorted atom indices.
        """
        reactants, products = self.get_reactants_and_products()
        r_bonds, p_bonds = list(), list()
        len_atoms = 0
        for spc in reactants:
            for i, atom_1 in enumerate(spc.mol.atoms):
                for atom2, bond12 in atom_1.edges.items():
                    bond = tuple(sorted([i + len_atoms, spc.mol.atoms.index(atom2) + len_atoms]))
                    if bond not in r_bonds:
                        r_bonds.append(bond)
            len_atoms += spc.number_of_atoms
        len_atoms = 0
        if r_bonds_only:
            return r_bonds, p_bonds
        if self.atom_map is None:
            raise ReactionError('Cannot get product bonds without an atom map.')
        for spc in products:
            for i, atom_1 in enumerate(spc.mol.atoms):
                for atom2, bond12 in atom_1.edges.items():
                    bond = [i + len_atoms, spc.mol.atoms.index(atom2) + len_atoms]
                    bond = tuple(sorted([self.atom_map.index(bond[0]), self.atom_map.index(bond[1])]))
                    if bond not in p_bonds:
                        p_bonds.append(bond)
            len_atoms += spc.number_of_atoms
        return r_bonds, p_bonds

    def get_reactive_bonds_from_family(
        self,
        product_dict: dict | None = None,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]] | None:
        """
        Derive formed, broken, and order-changed bonds directly from the RMG family's
        recipe actions and ``r_label_map``, bypassing ``atom_map``.

        All returned tuples are in reactant global index space. This is the canonical source
        used elsewhere in ARC (see ``arc.mapping.engine.find_all_breaking_bonds``),
        and is sufficient for NMD validation which only needs reactive-atom roles.

        Only a product dict of the reaction's family that was discovered in the forward
        direction is used. A product dict discovered in reverse carries an ``r_label_map``
        in *product* global index space and recipe actions that describe the reverse
        direction, so it cannot express reactant-space bonds and is skipped.

        Args:
            product_dict (dict, optional): The entry of ``product_dicts`` to take the ``r_label_map`` from.
                                           The first suitable entry is used if not given. ``None`` is returned
                                           for an entry of another family or one discovered in reverse.

        Returns:
            tuple[formed, broken, changed] | None: ``None`` when the family is unavailable,
            when no forward-discovered product dict of the reaction's family exists, or when
            a recipe label cannot be resolved, in which case the label-based path cannot be
            taken and the caller falls back to atom-map-derived bonds.
        """
        if self.family is None or not self.product_dicts:
            return None
        candidates = self.product_dicts if product_dict is None else [product_dict]
        product_dict = next((candidate for candidate in candidates
                             if candidate.get('family') == self.family
                             and not candidate.get('discovered_in_reverse', False)), None)
        if product_dict is None:
            return None
        r_label_map = product_dict.get('r_label_map')
        if not r_label_map:
            return None
        reaction_family = self.get_reaction_family_object()
        if reaction_family is None:
            return None
        actions = reaction_family.actions
        formed, broken, changed = list(), list(), list()
        for action in actions:
            kind = action[0].upper()
            if kind not in ('BREAK_BOND', 'FORM_BOND', 'CHANGE_BOND'):
                continue
            label_1, label_2 = action[1], action[3]
            idx_1 = self._resolve_label_index(r_label_map, label_1, preferred_occurrence=0)
            idx_2 = self._resolve_label_index(
                r_label_map, label_2,
                preferred_occurrence=1 if label_1 == label_2 else 0,
            )
            if idx_1 is None or idx_2 is None or idx_1 == idx_2:
                return None
            bond = tuple(sorted((idx_1, idx_2)))
            if kind == 'FORM_BOND':
                formed.append(bond)
            elif kind == 'BREAK_BOND':
                broken.append(bond)
            else:
                changed.append(bond)
        return formed, broken, changed

    @staticmethod
    def _resolve_label_index(
        label_map: dict[str, int],
        label: str,
        preferred_occurrence: int = 0,
    ) -> int | None:
        """
        Resolve an RMG label (e.g. ``'*1'``) to a global atom index in ``label_map``.

        When the same label appears twice in a recipe (e.g. ``R_Recombination``),
        the label map disambiguates duplicates via suffixed keys (``'*'``, ``'*_2'``).
        The matching keys are ordered, and ``preferred_occurrence`` selects among them,
        clamped to the last one when it exceeds the number of matches.

        Args:
            label_map (dict[str, int]): A mapping of RMG labels to global atom indices.
            label (str): The RMG label to resolve.
            preferred_occurrence (int, optional): Which of the matching keys to resolve to.

        Returns:
            int | None: The global atom index, ``None`` if ``label`` matches no key of ``label_map``.
        """
        keys = sorted(k for k in label_map if k == label or k.startswith(f'{label}_'))
        if not keys:
            return None
        return label_map[keys[min(preferred_occurrence, len(keys) - 1)]]

    def get_formed_and_broken_bonds(self) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """
        Get all bonds that were formed or broken in the reaction.
        Returns:
            tuple[list[tuple[int, int]], list[tuple[int, int]]]: The formed and broken bonds.
        """
        if self.atom_map is None and self.family and self.product_dicts:
            family_bonds = self.get_reactive_bonds_from_family()
            if family_bonds is not None:
                formed, broken, _changed = family_bonds
                logger.warning(
                    f'Using RMG-family-derived formed/broken bonds for reaction {self} '
                    f'because no atom map is available.'
                )
                return formed, broken
        r_bonds, p_bonds = self.get_bonds()
        r_bonds, p_bonds = set(r_bonds), set(p_bonds)
        formed_bonds, broken_bonds = p_bonds - r_bonds, r_bonds - p_bonds
        return list(formed_bonds), list(broken_bonds)

    def get_changed_bonds(self) -> list[tuple[int, int]]:
        """
        Get all bonds that change their bond order in the reaction.

        The bond order of a shared bond is averaged over the resonance structures in which it could be
        located; a bond that could not be located in any resonance structure is not reported as changed.

        Returns:
            list[tuple[int, int]]: The bonds that change their bond order.
        """
        if self.atom_map is None and self.family and self.product_dicts:
            family_bonds = self.get_reactive_bonds_from_family()
            if family_bonds is not None:
                _formed, _broken, changed = family_bonds
                return changed
        r_bonds, p_bonds = self.get_bonds()
        r_bonds, p_bonds = set(r_bonds), set(p_bonds)
        shared_bonds = p_bonds.intersection(r_bonds)
        reactants, products = self.get_reactants_and_products(return_copies=True)
        changed_bonds = list()
        for bond in shared_bonds:
            r_bos, p_bos = list(), list()
            len_atoms = 0
            for reactant in reactants:
                if bond[0] - len_atoms < len(reactant.mol.atoms) and bond[1] - len_atoms < len(reactant.mol.atoms):
                    r_bos = get_resonance_bond_orders(reactant.mol, bond[0] - len_atoms, bond[1] - len_atoms)
                len_atoms += reactant.number_of_atoms
                break
            len_atoms = 0
            for product in products:
                mapped_bond = (self.atom_map[bond[0]], self.atom_map[bond[1]])
                if mapped_bond[0] - len_atoms < len(product.mol.atoms) and mapped_bond[1] - len_atoms < len(product.mol.atoms):
                    p_bos = get_resonance_bond_orders(product.mol, mapped_bond[0] - len_atoms, mapped_bond[1] - len_atoms)
                len_atoms += product.number_of_atoms
                break
            if len(r_bos) and len(p_bos) and sum(r_bos) / len(r_bos) != sum(p_bos) / len(p_bos):
                changed_bonds.append(bond)
        return changed_bonds

    def copy_e0_values(self, other_rxn: ARCReaction | None):
        """
        Copy the E0 values from another reaction object instance for the TS
        and for all species if they have corresponding labels, together with the correction switches
        of the Arkane run that wrote each of them.

        Args:
            other_rxn (ARCReaction): An ARCReaction object instance from which E0 values will be copied.
        """
        if other_rxn is not None:
            self.ts_species.copy_e0_from(other_rxn.ts_species)
            for spc in self.r_species + self.p_species:
                for other_spc in other_rxn.r_species + other_rxn.p_species:
                    if spc.label == other_spc.label:
                        spc.copy_e0_from(other_spc)

    def get_rxn_smiles(self) -> str | None:
        """
        returns the reaction smiles of the reaction.

        Raises:
            ValueError: If any of the species (reactants or products) has no SMILES (or could not be generated for some reason).

        Returns: string
            The reaction SMILES
        """
        reactants, products = self.get_reactants_and_products(return_copies=True)
        smiles_r = [reactant.mol.copy(deep=True).to_smiles() for reactant in reactants]
        smiles_p = [product.mol.copy(deep=True).to_smiles() for product in products]
        if not any(smiles_r) or not any(smiles_p):
            raise ValueError(f"""Could not find smiles for one or more species
                                 got: reactants: {smiles_r}
                                      products: {smiles_p}""")
        return ".".join(smiles_r)+">>"+".".join(smiles_p)


def has_potential_stereo_element(species: ARCSpecies) -> bool:
    """
    Determine whether the graph of a species allows a stereo center or a stereo double bond.

    Args:
        species (ARCSpecies): The species.

    Returns:
        bool: Whether the species may have a stereo element, ``True`` if its graph cannot be read.
    """
    try:
        return bool(len(Chem.FindPotentialStereo(to_rdkit_mol(species.mol))))
    except Exception:
        return True


def get_stereo_geometry(species: ARCSpecies) -> dict | None:
    """
    Get a geometry of a species that carries its stereochemistry. The cheap conformer is embedded from a graph
    with no stereochemistry, so its descriptors are arbitrary, and it is not used.

    Args:
        species (ARCSpecies): The species.

    Returns:
        dict | None: The optimized, initial, most stable, or first conformer geometry, ``None`` if there is none.
    """
    conformer = species.conformers[0] if species.conformers else None
    return species.final_xyz or species.initial_xyz or species.most_stable_conformer or conformer


def get_isomeric_smiles(species: ARCSpecies) -> str | None:
    """
    Get the canonical isomeric SMILES of a species, with the stereochemistry (R/S, E/Z) assigned from its geometry.

    Args:
        species (ARCSpecies): The species.

    Returns:
        str | None: The canonical isomeric SMILES, ``None`` if the species has no geometry that carries its
                    stereochemistry, or if RDKit cannot build it or assign its stereochemistry.
    """
    xyz = get_stereo_geometry(species)
    if xyz is None:
        return None
    try:
        rd_mol = embed_rdkit(label=species.label, mol=species.mol, xyz=xyz)
        if rd_mol is None or not rd_mol.GetNumConformers():
            return None
        rd_mol.UpdatePropertyCache(strict=False)
        Chem.rdmolops.AssignStereochemistryFrom3D(rd_mol, 0)
        return Chem.MolToSmiles(rd_mol, isomericSmiles=True)
    except Exception:
        return None


def have_same_stereochemistry(species_1: ARCSpecies, species_2: ARCSpecies) -> bool:
    """
    Determine whether two isomorphic species are the same stereoisomer.
    If both have a geometry that carries their stereochemistry, their canonical isomeric SMILES built from these
    geometries must be equal, and a SMILES that RDKit cannot build makes them different. Otherwise, the stereochemistry
    is unknown: they are the same if neither graph allows a stereo element, and are not considered the same if one does.

    Args:
        species_1 (ARCSpecies): A species.
        species_2 (ARCSpecies): A species isomorphic with ``species_1``.

    Returns:
        bool: Whether the two species are the same stereoisomer.
    """
    if get_stereo_geometry(species_1) is not None and get_stereo_geometry(species_2) is not None:
        smiles_1, smiles_2 = get_isomeric_smiles(species_1), get_isomeric_smiles(species_2)
        return smiles_1 is not None and smiles_1 == smiles_2
    return not has_potential_stereo_element(species_1) and not has_potential_stereo_element(species_2)


def _get_atom_balance_entry(species: ARCSpecies) -> str:
    """
    Get an xyz string representation of a species to be used in an atom balance check.

    An atom balance check only counts element symbols, it never uses the coordinates.
    Therefore, an already available geometry is used if the species has one, and otherwise the
    element symbols are read off the species' 2D graph and given placeholder coordinates.
    This avoids cheaply generating a 3D conformer (an RDKit embedding followed by a force field
    optimization, by far the most expensive step of an atom balance check) merely to count atoms.

    Warning:
        In the 2D graph case every atom is placed at the origin, so the returned string is a
        fabricated geometry. It must only ever be used for counting elements, which is why this
        function is private to this module.

    Note:
        The conditions under which coordinates and a 2D graph are considered mirror
        ``ARCSpecies.get_xyz(generate=True)``: a TS species only ever reports the coordinates of
        its TS guesses, the ``mol_list`` fallback matches that method's
        ``self.mol is not None or self.mol_list is not None`` guard, and the resulting element
        counts are identical to those of a generated conformer, which is embedded from the very
        same 2D graph.

    Args:
        species (ARCSpecies): The species to represent.

    Returns:
        str: An xyz string representation of the species,
             or an empty string if the species has neither coordinates nor a 2D graph.
    """
    xyz = species.get_xyz(generate=False)
    if xyz is not None and xyz:
        return xyz_to_str(xyz)
    if species.is_ts:
        return ''
    mol = species.mol if species.mol is not None else (species.mol_list[0] if species.mol_list else None)
    if mol is None or not len(mol.atoms):
        return ''
    return '\n'.join(f'{atom.element.symbol} 0.0 0.0 0.0' for atom in mol.atoms)


def remove_dup_species(species_list: list[ARCSpecies]) -> list[ARCSpecies]:
    """
    Remove duplicate species from a species list.
    Used when assigning r_species and p_species.

    Args:
        species_list (list[ARCSpecies]): The species list to process.

    Returns:
        list[ARCSpecies]: A list of species without duplicates.
    """
    if species_list is None or not(len(species_list)):
        return list()
    new_species_list = list()
    for species in species_list:
        if species.label not in [spc.label for spc in new_species_list]:
            new_species_list.append(species)
    return new_species_list
