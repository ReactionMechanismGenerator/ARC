"""
An adapter for executing Arkane.
"""

import math
import os
import re
import shutil
from abc import ABC
from typing import Callable, TYPE_CHECKING

from mako.template import Template

import arc.plotter as plotter
from arc.checks.common import get_ts_validation_comment
from arc.common import ARC_PATH, get_logger, is_str_float, read_yaml_file
from arc.exceptions import AtomTypeError, InputError
from arc.imports import incore_commands, settings
from arc.level import METHODS_RUN_AS
from arc.molecule.converter import to_rdkit_mol
from arc.molecule.molecule import Molecule
from arc.molecule.resonance import generate_resonance_structures_safely
from arc.job.env_run import rmg_env_command
from arc.job.local import execute_command
from arc.statmech.adapter import StatmechAdapter
from arc.statmech.factory import register_statmech_adapter

from arc.species.conformers import find_internal_rotors
from arc.species.optical_isomers import determine_optical_isomers, get_rotor_torsions
from arc.species.species import (TS_GRAPH_INVALIDATION_REASON, ThermoData, adopt_arkane_statmech_value,
                                 is_reactive_ring_rejection)

if TYPE_CHECKING:
    from arc.level import Level
    from arc.reaction import ARCReaction
    from arc.species.species import ARCSpecies


RMG_DB_PATH = settings['RMG_DB_PATH']
logger = get_logger()

# Section boundary markers in the RMG quantum_corrections/data.py file.
AEC_SECTION_START = "atom_energies = {"
AEC_SECTION_END = "pbac = {"
PBAC_SECTION_START = "pbac = {"
PBAC_SECTION_END = "mbac = {"
MBAC_SECTION_START = "mbac = {"
MBAC_SECTION_END = "freq_dict ="
FREQ_SECTION_START = "freq_dict = {"

# Causes for a torsion that is not treated as a hindered rotor, so Arkane keeps it as a harmonic mode.
ROTOR_FALLBACK_SCAN_FAILED = 'scan failed'
ROTOR_FALLBACK_SCAN_STOPPED = 'scan stopped (lower conformer found)'
ROTOR_FALLBACK_SCAN_INCOMPLETE = 'scan not completed'
ROTOR_FALLBACK_TS_REACTION_ZONE = 'TS reaction zone'
ROTOR_FALLBACK_RING = 'ring'
ROTOR_FALLBACK_REACTIVE_RING = 'reactive ring'
ROTOR_FALLBACK_TS_GRAPH = 'TS graph contradicts the geometry'
ROTOR_FALLBACK_USER_CHOICE = 'user choice'
ROTOR_FALLBACK_BDE_FRAGMENT = 'not scanned (BDE fragment)'
RING_FALLBACK_CAUSES = (ROTOR_FALLBACK_RING, ROTOR_FALLBACK_REACTIVE_RING)
TS_REACTION_ZONE_CODE = 'pivTS'
HARMONIC_FALLBACK_MESSAGE_PREFIX = 'Harmonic-fallback torsions (not treated as hindered rotors): '
HARMONIC_FALLBACK_MESSAGE_SUFFIX = ' [end of harmonic-fallback torsions]; '

# Tunneling method ARC uses for every reaction kinetics fit. Single source
# of truth: the Arkane input template renders this constant, and output.yml
# / the TCKDB adapter both read it back so downstream consumers know which
# correction was applied.
ARKANE_TUNNELING_METHOD = 'Eckart'

# The kinds of Arkane step ARC runs, as recorded in a ``statmech_failure`` mark: a thermo step, an E0-only step
# (the TS energy check and ``e0_only`` species), and a kinetics step.
ARKANE_STEP_KINDS = ('thermo', 'e0', 'kinetics')
# The key in the Scheduler output dictionary that holds a record's ``statmech_failure`` mark.
STATMECH_FAILURE_KEY = 'statmech_failure'
# The maximal length of the ``cause`` of a ``statmech_failure`` mark, which goes into output.yml.
STATMECH_FAILURE_CAUSE_MAX_LENGTH = 200


main_input_template = """#!/usr/bin/env python
# -*- coding: utf-8 -*-

title = '${title}'
description = \"\"\"
${description}
\"\"\"

% if model_chemistry:
modelChemistry = ${model_chemistry}
% endif
${atom_energies}${freq_scale_factor}
useHinderedRotors = ${use_hindered_rotors}
useAtomCorrections = ${use_aec}
useBondCorrections = ${use_bac}
% if bool(use_bac):
bondCorrectionType = '${bac_type}'
% endif

% for spc in species_list:
% if spc.get('adjlist'):
species('${spc['label']}', '${spc['path']}'${spc['pdep_data'] if 'pdep_data' in spc else ''},
        structure=adjacencyList(\"\"\"
${spc['adjlist']}\"\"\"))
% elif spc['smiles']:
species('${spc['label']}', '${spc['path']}'${spc['pdep_data'] if 'pdep_data' in spc else ''},
        structure=SMILES('${spc['smiles']}'), spinMultiplicity=${spc['multiplicity']})
% else:
species('${spc['label']}', '${spc['path']}'${spc['pdep_data'] if 'pdep_data' in spc else ''})
% endif
% endfor

% for ts in ts_list:
transitionState('${ts['label']}', '${ts['path']}')
% endfor

% for rxn in reaction_list:
reaction(
    label='${rxn.label}',
    reactants=${rxn.reactants},
    products=${rxn.products},
    transitionState='${rxn.ts_species.label}',
    tunneling='${tunneling_method}',
)
% endfor

% if len(reaction_list):
% for rxn in reaction_list:
kinetics(label='${rxn.label}',
         Tmin=${t_min or (300, 'K')}, Tmax=${t_max or (3000, 'K')}, Tcount=${t_count or 25})
% endfor
% endif

% if compute_thermo:
% for spc in species_list:
thermo('${spc['label']}', 'NASA')
% endfor
% endif

"""

species_input_template = """#!/usr/bin/env python
# -*- coding: utf-8 -*-

linear = ${linear}
%if spin_multiplicity is not None:
spinMultiplicity = ${spin_multiplicity}
spin_multiplicity = ${spin_multiplicity}
%endif
%if external_symmetry is not None:
externalSymmetry = ${external_symmetry}
%endif
% if optical_isomers is not None:
# opticalIsomers: ${optical_isomers_cause}
opticalIsomers = ${optical_isomers}
% else:
# opticalIsomers not set by ARC (${optical_isomers_cause}); Arkane estimates it from the point group
% endif

energy = Log('${sp_path}')
geometry = Log('${freq_path}')
frequencies = Log('${freq_path}')

% for line in fallback_lines:
# Harmonic fallback: ${line}
% endfor
%if use_hindered_rotors:
rotors = [
% for rotor in rotors:
    HinderedRotor(
        scanLog=Log('${rotor['scan_path']}'),
        pivots = ${rotor['pivots']},
        top = ${rotor['top']},
        symmetry = ${rotor['symmetry']},
        fit='best',
    ),
% endfor
]
%endif

"""


class ArkaneAdapter(StatmechAdapter, ABC):
    """
    A class for working with the Arkane statmech software.

    Args:
        output_directory (str): The path to the ARC project output directory.
        calcs_directory (str): The path to the ARC project calculations directory.
        output_dict (dict): Keys are labels, values are output file paths.
                            See Scheduler for a description of this dictionary.
        bac_type (str | None): The bond additivity correction type. 'p' for Petersson- or 'm' for Melius-type BAC.
                                  ``None`` to not use BAC.
        species (list[ARCSpecies]): A list of ARCSpecies objects to compute thermodynamic properties for.
        reactions (list[ARCReaction] | None): A list of ARCReaction objects to compute kinetics for.
        sp_level (Level, optional): The level of theory used for energy corrections.
        freq_scale_factor (float, optional): The harmonic frequencies scaling factor.
        skip_nmd (bool, optional): Whether to skip the normal mode displacement check. ``True`` to skip.
        species_dict (dict, optional): Keys are labels, values are ARCSpecies objects.
        T_min (tuple, optional): The minimum temperature for kinetics computations, e.g., (500, 'K').
        T_max (tuple, optional): The maximum temperature for kinetics computations, e.g., (3000, 'K').
        T_count (int, optional): The number of temperature points between t_min and t_max for kinetics computations.
    """
    def __init__(self,
                 output_directory: str,
                 calcs_directory: str,
                 output_dict: dict,
                 species: list[ARCSpecies],
                 reactions: list[ARCReaction] | None = None,
                 bac_type: str | None = None,
                 sp_level: Level | None = None,
                 freq_level: Level | None = None,
                 freq_scale_factor: float = 1.0,
                 skip_nmd: bool = False,
                 species_dict: dict = None,
                 T_min: tuple = None,
                 T_max: tuple = None,
                 T_count: int = 50,
                 ):
        self.output_directory = output_directory
        self.calcs_directory = calcs_directory
        self.output_dict = output_dict
        self.bac_type = bac_type
        self.species = species if isinstance(species, list) else [species]
        self.reactions = reactions if isinstance(reactions, list) else [reactions] if reactions is not None else None
        self.sp_level = sp_level
        self.freq_level = freq_level
        self.freq_scale_factor = freq_scale_factor
        self.skip_nmd = skip_nmd
        self.species_dict = species_dict or {spc.label: spc for spc in self.species}
        self.T_min = T_min
        self.T_max = T_max
        self.T_count = T_count
        if not self.output_directory or not self.calcs_directory:
            raise InputError(f'Output and calcs directories must be given, got: {self.output_directory}, {self.calcs_directory}')

    def __str__(self) -> str:
        """
        A short representation of the current ArkaneAdapter.

        Returns:
            str: The desired string representation.
        """
        str_ = 'ArkaneAdapter('
        str_ += f'output_directory={self.output_directory}, '
        str_ += f'calcs_directory={self.calcs_directory}, '
        str_ += f'bac_type={self.bac_type}, '
        if self.sp_level is not None:
            str_ += f'sp_level={self.sp_level.simple()}, '
        if self.freq_level is not None:
            str_ += f'freq_level={self.freq_level.simple()}, '
        str_ += f'freq_scale_factor={self.freq_scale_factor}, '
        str_ += f'species={[s.label for s in self.species]}, '
        if self.reactions is not None:
            str_ += f'reactions={[r.label for r in self.reactions]}, '
        str_ += f'T_min={self.T_min}, '
        str_ += f'T_max={self.T_max}, '
        str_ += f'T_count={self.T_count})'
        return str_

    def compute_thermo(self,
                       e0_only: bool = False,
                       skip_rotors: bool = False,
                       ) -> None:
        """
        Generate thermodynamic data for a species. Populates the species.thermo attribute.
        A thermo step computes only the species with ``compute_thermo`` and leaves the others as they are. It gives
        each of its species a new empty ``ThermoData`` before Arkane runs, so that a failed step leaves no older
        thermo. An E0-only step computes all species and does not touch ``species.thermo``.

        Args:
            e0_only (bool, optional): Whether to only run statmech (w/o thermo) to compute E0.
            skip_rotors (bool, optional): Whether to skip internal rotor consideration. Default: ``False``.
        """
        statmech_dir = create_statmech_dir(calcs_directory=self.calcs_directory,
                                           subdir='thermo',
                                           delete_existing_subdir=True)
        self.generate_arkane_input(statmech_dir=statmech_dir, skip_rotors=skip_rotors, e0_only=e0_only)
        self.generate_species_files(statmech_dir, skip_rotors, check_compute_thermo=not e0_only)
        kind = 'e0' if e0_only else 'thermo'
        step_species = [species for species in self.species if e0_only or species.compute_thermo]
        self.reset_step_records(step_species)
        if not e0_only:
            for species in step_species:
                species.thermo = ThermoData()
        if not run_arkane(statmech_dir, kind=kind):
            self.mark_failed_records(step_species, kind, get_arkane_failure_cause(statmech_dir, kind))
            return
        self.parse_arkane_thermo_output(statmech_dir)
        self.mark_records_without_result(step_species, kind, statmech_dir)

    def compute_high_p_rate_coefficient(self,
                                        skip_rotors: bool = False,
                                        estimate_dh_rxn: bool = False,
                                        require_ts_convergence: bool = True,
                                        verbose: bool = False,
                                        ) -> None:
        """
        Generate a high pressure rate coefficient for a reaction.
        Populates the reaction.kinetics attribute.
        An older rate of any reaction given to this step, also one that the caller set, is removed before Arkane runs,
        so that a step that fails or leaves out an unconverged TS leaves no older rate.
        The E0 and the ``statmech_failure`` mark of each well and TS of the step are those of this step.

        Args:
            skip_rotors (bool, optional): Whether to skip internal rotor consideration. Default: ``False``.
            estimate_dh_rxn (bool, optional): Whether to estimate DH reaction instead of computing it. Default: ``False``.
                                              Useful for checking that the reaction could in principle be computed even
                                              when thermodynamic properties of reactants and products were still not computed.
            require_ts_convergence (bool, optional): Whether to attempt computing a rate only for converged TS species.
            verbose (bool, optional): Whether to log messages.
        """
        for reaction in self.reactions:
            reaction.kinetics = None
        self.filter_out_unconverged_reactions(require_ts_convergence=require_ts_convergence)
        statmech_dir = create_statmech_dir(calcs_directory=self.calcs_directory,
                                           subdir='kinetics',
                                           delete_existing_subdir=True)
        self.generate_arkane_input(statmech_dir=statmech_dir, skip_rotors=skip_rotors)
        self.generate_species_files(statmech_dir, skip_rotors, check_compute_thermo=False)
        self.generate_ts_files(statmech_dir, skip_rotors)
        records = list(dict.fromkeys(record for reaction in self.reactions for record in
                                     reaction.r_species + reaction.p_species + [reaction.ts_species]))
        self.reset_step_records(records)
        success = run_arkane(statmech_dir, kind='kinetics')
        if not success:
            self.mark_failed_records(records, 'kinetics', get_arkane_failure_cause(statmech_dir, 'kinetics'))
            return
        self.parse_arkane_kinetics_output(statmech_dir)
        self.mark_records_without_result(records, 'kinetics', statmech_dir,
                                         reaction_labels={reaction.ts_species.label: reaction.label
                                                          for reaction in self.reactions})
        for reaction in self.reactions:
            plotter.log_kinetics(reaction.ts_species.label, path=statmech_dir)
            ts_validation = get_ts_validation_comment(reaction.ts_species)
            if ts_validation is not None:
                logger.error(f'The above rate coefficient of reaction {reaction.label} is not validated. '
                             f'{ts_validation}')
            clean_output_directory(species_path=os.path.join(self.output_directory, 'rxns', reaction.ts_species.label),
                                   is_ts=True)

    def reset_step_records(self, records: list) -> None:
        """
        Clear the E0 and the ``statmech_failure`` mark of the records whose E0 an Arkane step is about to compute,
        so that after the step a record carries only the E0 this step parsed.

        Args:
            records (list): The ARCSpecies objects (wells or TSs) whose E0 the step computes.
        """
        for record in records:
            record.e0 = None
            self.set_statmech_failure(record.label, None)

    def mark_failed_records(self, records: list, kind: str, cause: str) -> None:
        """
        Mark records of an Arkane step that produced no result at all, and log one line naming them.

        Args:
            records (list): The ARCSpecies objects (wells or TSs) of the step.
            kind (str): The step kind, one of ``ARKANE_STEP_KINDS``.
            cause (str): Why the step failed.
        """
        for record in records:
            self.set_statmech_failure(record.label, {'step': kind, 'cause': cause})
        if records:
            logger.error(f'The Arkane {kind} step produced no result; no E0 is set for: '
                         f'{", ".join(record.label for record in records)}.')

    def mark_records_without_result(self,
                                    records: list,
                                    kind: str,
                                    statmech_dir: str,
                                    reaction_labels: dict | None = None,
                                    ) -> None:
        """
        Mark each record of an Arkane step whose result is missing from the step's ``output.py``.
        An E0 this step parsed for the record is kept.

        Args:
            records (list): The ARCSpecies objects (wells or TSs) of the step.
            kind (str): The step kind, one of ``ARKANE_STEP_KINDS``.
            statmech_dir (str): The step's statmech directory.
            reaction_labels (dict, optional): For a kinetics step, the reaction label of each TS label.
        """
        content = read_arkane_output(statmech_dir)
        reaction_labels = reaction_labels or dict()
        for record in records:
            reaction_label = reaction_labels.get(record.label)
            if arkane_output_has_result(content, kind=kind, label=record.label, reaction_label=reaction_label):
                continue
            if record.e0 is None:
                cause = f'Arkane output.py has no {kind} result for {record.label}'
            elif reaction_label is not None:
                cause = f'Arkane output.py has no kinetics block for reaction {reaction_label}'
            else:
                cause = f'Arkane output.py has no {kind} block for {record.label}'
            self.set_statmech_failure(record.label, {'step': kind, 'cause': cause})
            logger.error(f'{cause}.')

    def set_statmech_failure(self, label: str, mark: dict | None) -> None:
        """
        Set or clear the ``statmech_failure`` mark of a record in the Scheduler output dictionary.
        A label with no entry there is skipped, so this never creates a partial entry.

        Args:
            label (str): The record label.
            mark (dict | None): The mark (``step`` and ``cause``), ``None`` to clear it.
        """
        if label in self.output_dict:
            self.output_dict[label][STATMECH_FAILURE_KEY] = normalize_statmech_failure(mark)

    def set_reaction_dh_rxn(self, estimate_dh_rxn: bool):
        """
        Set the reaction enthalpy of reaction at 298 K (dh_rxn298) for the given reaction.

        Args:
            estimate_dh_rxn (bool): Whether to estimate the enthalpy of reaction.
                                    If True, uses electronic energies or E0 values if available.
        """
        for reaction in self.reactions:
            est_dh_rxn = estimate_dh_rxn \
                         or any(spc.thermo is None for spc in reaction.r_species + reaction.p_species)
            if not est_dh_rxn:
                reaction.dh_rxn298 = \
                    sum([product.thermo.get_enthalpy(298) * reaction.get_species_count(product, well=1)
                         for product in reaction.p_species]) \
                    - sum([reactant.thermo.get_enthalpy(298) * reaction.get_species_count(reactant, well=0)
                           for reactant in reaction.r_species])
            elif all([spc.e_elect is not None for spc in reaction.r_species + reaction.p_species]):
                reaction.dh_rxn298 = \
                    sum([product.e_elect * 1e3 * reaction.get_species_count(product, well=1)
                         for product in reaction.p_species]) \
                    - sum([reactant.e_elect * 1e3 * reaction.get_species_count(reactant, well=0)
                           for reactant in reaction.r_species])
            elif all([spc.e0 is not None for spc in reaction.r_species + reaction.p_species]):
                reaction.dh_rxn298 = \
                    sum([product.e0 * 1e3 * reaction.get_species_count(product, well=1)
                         for product in reaction.p_species]) \
                    - sum([reactant.e0 * 1e3 * reaction.get_species_count(reactant, well=0)
                           for reactant in reaction.r_species])

    def filter_out_unconverged_reactions(self, require_ts_convergence: bool = True) -> None:
        """
        Filter out reactions with unconverged transition states.

        Args:
            require_ts_convergence (bool): Whether to filter out reactions with unconverged TSs.
        """
        if require_ts_convergence:
            self.reactions = [reaction for reaction in self.reactions if
                              self.output_dict[reaction.ts_species.label]['convergence']]
            unconverged_rxns = [reaction for reaction in self.reactions if
                                not self.output_dict[reaction.ts_species.label]['convergence']]
            if unconverged_rxns:
                logger.warning(f'The following reactions have unconverged TSs and will not be computed:')
                for reaction in unconverged_rxns:
                    logger.warning(f'  {reaction.label} with TS {reaction.ts_species.label}')

    def generate_arkane_input(self,
                              statmech_dir: str,
                              skip_rotors: bool = False,
                              e0_only: bool = False,
                              ) -> None:
        """
        Generate the Arkane main input file.

        Args:
            statmech_dir (str): The path to the statmech directory.
            skip_rotors (bool, optional): Whether to skip internal rotor consideration. Default: ``False``.
        """
        input_path = os.path.join(statmech_dir, 'input.py')
        input_content = self.render_arkane_input_template(statmech_dir=statmech_dir,
                                                          skip_rotors=skip_rotors,
                                                          e0_only=e0_only)
        with open(input_path, 'w', encoding='utf-8') as f:
            f.write(input_content)

    def render_arkane_input_template(self,
                                     statmech_dir: str,
                                     skip_rotors: bool = False,
                                     e0_only: bool = False,
                                     ) -> str:
        """
        Render the Arkane main input template.

        Args:
            statmech_dir (str): The path to the statmech directory.
            skip_rotors (bool, optional): Whether to skip internal rotor consideration. Default: ``False``.
            e0_only (bool, optional): Whether to only run statmech (w/o thermo) to compute E0. Default: ``False``.
        """
        reaction_species_labels = set()
        for rxn in self.reactions or list():
            reactants, products = rxn.get_reactants_and_products(return_copies=False)
            rxn.reactants = [spc.label for spc in reactants]
            rxn.products = [spc.label for spc in products]
            reaction_species_labels.update(rxn.reactants + rxn.products)
        species_list = list()
        for spc in self.species:
            # A species named by a reaction must be declared even when its thermo is not being
            # computed: Arkane's reaction() references species by label from the declared-species
            # dict, so an undeclared reactant/product raises KeyError and no rate is produced.
            if e0_only or spc.compute_thermo or spc.label in reaction_species_labels:
                smiles = spc.mol.copy(deep=True).to_smiles() if not spc.is_ts else ''
                adjlist = ''
                if smiles:
                    # SMILES cannot encode a lone-pair singlet (e.g. a singlet carbene [CH2]): re-perceiving
                    # the SMILES yields unpaired radicals whose count clashes with the multiplicity (Hund's
                    # rule) when Arkane saves the thermo library, crashing the whole thermo step. When the
                    # SMILES does not round-trip to the same multiplicity, emit the lossless adjacency list.
                    perceived_mult = None
                    try:
                        perceived_mult = Molecule(smiles=smiles).multiplicity
                    except (ValueError, AtomTypeError):
                        perceived_mult = None
                    if perceived_mult != spc.mol.multiplicity:
                        adjlist = spc.mol.copy(deep=True).to_adjacency_list()
                        smiles = ''
                species_list.append({'label': spc.label,
                                     'path': spc.yml_path or os.path.join(statmech_dir, 'species', f'{spc.label}.py'),
                                     'smiles': smiles,
                                     'adjlist': adjlist,
                                     'multiplicity': spc.multiplicity,
                                     })
        ts_list = [{'label': rxn.ts_species.label,
                     'path': rxn.ts_species.yml_path or os.path.join(statmech_dir, 'TSs', f'{rxn.ts_species.label}.py')}
                     for rxn in self.reactions] if self.reactions else list()

        model_chemistry = get_arkane_model_chemistry(sp_level=self.sp_level,
                                                     freq_level=self.freq_level,
                                                     freq_scale_factor=self.freq_scale_factor
                                                     ) or ''

        aec_dict = read_yaml_file(os.path.join(ARC_PATH, 'data', 'AEC.yml'))
        atom_energies = f'\natomEnergies = {aec_dict[self.sp_level.simple()]}' \
            if self.sp_level.simple() in aec_dict else ''

        if not model_chemistry and not atom_energies:
            logger.warning(f'SP level {self.sp_level} is not recognized by Arkane and has no AEC entry in ARC. '
                           f'Atom and bond energy corrections will be DISABLED for this Arkane run. '
                           f'Thermo and kinetics results will lack these corrections.')

        freq_scale_factor = f'\nfrequencyScaleFactor = {self.freq_scale_factor}' \
            if self.freq_scale_factor is not None else ''
        calc_type = 'kinetics' if self.reactions else 'thermo'
        return Template(main_input_template).render(
            title=f'Arkane {calc_type} calculation',
            description='Generated by ARC.',
            model_chemistry=model_chemistry,
            atom_energies=atom_energies,
            freq_scale_factor=freq_scale_factor,
            use_hindered_rotors=True if not skip_rotors else False,
            use_aec=bool(model_chemistry or atom_energies),
            use_bac=True if self.bac_type is not None and bool(model_chemistry or atom_energies) else False,
            bac_type=self.bac_type,
            species_list=species_list,
            ts_list=ts_list,
            reaction_list=self.reactions or list(),
            compute_thermo=calc_type == 'thermo' and not e0_only,
            t_min=self.T_min,
            t_max=self.T_max,
            t_count=self.T_count,
            tunneling_method=ARKANE_TUNNELING_METHOD,
        )

    def generate_species_files(self,
                               statmech_dir: str,
                               skip_rotors: bool,
                               check_compute_thermo: bool = False,
                               ) -> None:
        """
        Generate individual species input files.

        Args:
            statmech_dir (str): The path to the statmech directory.
            skip_rotors (bool): Whether to skip internal rotor consideration.
            check_compute_thermo (bool, optional): Whether to check if species.compute_thermo is True.
                                                   Default: ``False``.
        """
        species_dir = os.path.join(statmech_dir, 'species')
        os.makedirs(species_dir, exist_ok=True)
        for spc in self.species:
            if spc.yml_path or check_compute_thermo and not spc.compute_thermo:
                continue
            self.generate_species_file(spc, species_dir, skip_rotors)

    def generate_ts_files(self, statmech_dir: str,
                          skip_rotors: bool,
                          ) -> None:
        """
        Generate the TS input files. A warning is logged for each reaction that mixes species loaded from an
        Arkane YAML file, whose number of optical isomers is the one stored there, with species ARC decides it for.

        Args:
            statmech_dir (str): The path to the statmech directory.
            skip_rotors (bool): Whether to skip internal rotor consideration.
        """
        ts_dir = os.path.join(statmech_dir, 'TSs')
        os.makedirs(ts_dir, exist_ok=True)
        for rxn in self.reactions:
            warn_of_yml_optical_isomers(rxn)
            if rxn.ts_species.yml_path:
                continue
            self.generate_species_file(rxn.ts_species, ts_dir, skip_rotors, reaction=rxn)

    def generate_species_file(self,
                              species: 'ARCSpecies',
                              species_dir: str,
                              skip_rotors: bool,
                              reaction: 'ARCReaction | None' = None,
                              ) -> None:
        """
        Generate input file for a single species.

        The species' multiplicity is written under both ``spinMultiplicity`` and ``spin_multiplicity``,
        and is omitted when it is ``None``. ``externalSymmetry`` and ``opticalIsomers`` are written only
        for values the user gave.

        Args:
            species (ARCSpecies): The species object to generate the file for.
            species_dir (str): The directory to save the species file in.
            skip_rotors (bool): Whether to skip internal rotor consideration.
            reaction (ARCReaction, optional): The reaction whose TS is ``species``, ``None`` for a well.
        """
        file_path = os.path.join(species_dir, f'{species.label}.py')
        species.arkane_file = file_path
        if os.path.isfile(file_path):
            os.remove(file_path)
        rotors = [rotor for rotor in species.rotors_dict.values() if rotor['success']] if species.rotors_dict else list()
        use_rotors = not skip_rotors and bool(rotors)
        fallback = get_harmonic_fallback_torsions(species, skip_rotors=skip_rotors)
        if fallback and not skip_rotors:
            logger.info(format_harmonic_fallback_message(species.label, fallback))
        optical_isomers = get_optical_isomers(species, rotors=rotors if use_rotors else list(), reaction=reaction,
                                              fallback=fallback)
        content = Template(species_input_template).render(
            linear=species.is_linear,
            spin_multiplicity=species.multiplicity,
            sp_path=self.output_dict[species.label]['paths']['composite'] or self.output_dict[species.label]['paths']['sp'],
            freq_path=self.output_dict[species.label]['paths']['freq'] or self.output_dict[species.label]['paths']['sp'],
            optical_isomers=optical_isomers,
            optical_isomers_cause=species.optical_isomers_cause,
            use_hindered_rotors=use_rotors,
            rotors=rotors,
            fallback_lines=[describe_harmonic_fallback_torsion(entry, with_scan=True) for entry in fallback],
            external_symmetry=None if 'external_symmetry' in species.statmech_derived else species.external_symmetry,
        )
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)

    def parse_arkane_thermo_output(self, statmech_dir: str) -> None:
        """Parse Arkane thermodynamic output and assign results to species."""
        output_path = os.path.join(statmech_dir, 'output.py')
        if not os.path.isfile(output_path):
            logger.error(f'Missing Arkane output: {output_path}')
            return
        with open(output_path, 'r', encoding='utf-8') as f:
            output_content = f.read()
        for species in self.species:
            parse_species_thermo(species, output_content)
            clean_output_directory(os.path.join(self.output_directory, 'Species', species.label))

        script_path = os.path.join(ARC_PATH, 'arc', 'scripts', 'save_arkane_thermo.py')
        rmg_db_path = RMG_DB_PATH or ""
        command = rmg_env_command(py_args=[script_path],
                                  cwd=statmech_dir,
                                  env_vars={'RMG_DB_PATH': rmg_db_path, 'RMG_DATABASE': rmg_db_path})
        stdout, stderr = execute_command(command=command, shell=True, executable='/bin/bash')
        if len(stderr):
            logger.error(f'Error while running Arkane thermo script:\n{stderr}')
        thermo_yaml_path = os.path.join(statmech_dir, 'thermo.yaml')
        content = dict()
        if os.path.isfile(thermo_yaml_path):
            content = read_yaml_file(thermo_yaml_path) or {}
            valid_labels = [lbl for lbl in content if lbl in self.species_dict]
            if valid_labels:
                h_header = "H298 (kJ/mol)"
                s_header = "S298 (J/mol/K)"
                label_width = max(len(lbl) for lbl in valid_labels + ["Label"])
                h_width     = max(len(h_header),
                                  max(len(f"{content[lbl]['H298']:.2f}") for lbl in valid_labels))
                s_width     = max(len(s_header),
                                  max(len(f"{content[lbl]['S298']:.2f}") for lbl in valid_labels))
                logger.info("\nComputed thermo data:")
                header = f"{'   Label':<{label_width}}     {h_header:>{h_width}}  {s_header:>{s_width}}"
                logger.info(header)
                for lbl in valid_labels:
                    spc = self.species_dict[lbl]
                    if spc.thermo is None:
                        # ``ARCSpecies.__init__`` sets ``self.thermo = ThermoData()`` unconditionally,
                        # so no species ARC builds itself can reach this loop with ``None``. A caller's
                        # subclass can, though, by re-assigning the attribute after ``super().__init__()``
                        # -- which is exactly how T3's ``T3Species`` produced the crash this guards
                        # (fixed at the source in T3 PR #187). Other call sites across the codebase
                        # (e.g., ``ArkaneAdapter.set_reaction_dh_rxn``, ``processor.process_arc_project``,
                        # ``output.get_species_output_dict``) already tolerate ``None`` here.
                        #
                        # Supply the container rather than crash: the Arkane results being assigned are
                        # real and already computed, and losing them means discarding converged QM jobs
                        # at the reporting stage. Warn rather than repair silently, so a caller
                        # re-introducing this stays visible instead of being absorbed.
                        logger.warning(f'Species {lbl} reached the Arkane thermo assignment loop with '
                                       f'.thermo set to None, instead of the ThermoData() instance '
                                       f'ARCSpecies.__init__() assigns. Supplying an empty ThermoData() '
                                       f'container so the computed results are not lost.')
                        spc.thermo = ThermoData()
                    spc.thermo.H298 = content[lbl]['H298']
                    spc.thermo.S298 = content[lbl]['S298']
                    spc.thermo.data = content[lbl]['data']
                    spc.thermo.nasa_low = content[lbl].get('nasa_low')
                    spc.thermo.nasa_high = content[lbl].get('nasa_high')
                    spc.thermo.thermo_points = content[lbl].get('thermo_points')

                    line = (
                        f"   {lbl:<{label_width}}  "
                        f"{spc.thermo.H298:>{h_width}.2f}  "
                        f"{spc.thermo.S298:>{s_width}.2f}"
                    )
                    logger.info(line)

        pressure_pa = get_standard_state_pressure(content)
        for species in self.species:
            if species.thermo is not None and species.thermo.H298 is not None:
                species.thermo.standard_state_pressure_pa = pressure_pa

    def parse_arkane_kinetics_output(self, statmech_dir: str) -> None:
        """Parse Arkane kinetic output and assign results to reactions."""
        output_path = os.path.join(statmech_dir, 'output.py')
        if not os.path.isfile(output_path):
            logger.error(f'Missing Arkane output: {output_path}')
            return

        with open(output_path, 'r', encoding='utf-8') as f:
            output_content = f.read()

        for rxn in self.reactions:
            parse_reaction_kinetics(rxn, output_content)
            self._reject_kinetics_on_unphysical_frequencies(rxn, output_content)

        # Parse conformer statmech (external_symmetry, optical_isomers) for all
        # species involved in the kinetics — the thermo path handles this via
        # parse_species_thermo, but kinetics-only runs skip thermo entirely.
        for species in self.species:
            _parse_conformer_statmech(species, output_content)
        for rxn in self.reactions:
            _parse_conformer_statmech(rxn.ts_species, output_content)

    @staticmethod
    def _reject_kinetics_on_unphysical_frequencies(rxn: 'ARCReaction', output_content: str) -> None:
        """
        Discard a rate coefficient computed from a conformer carrying a near-zero frequency,
        and record the reason in the reaction's ``long_kinetic_description``.

        Args:
            rxn (ARCReaction): The reaction whose kinetics were just parsed.
            output_content (str): The contents of Arkane's ``output.py``.
        """
        rxn.long_kinetic_description = '\n'.join(
            line for line in (rxn.long_kinetic_description or '').split('\n')
            if not line.startswith(DISCARDED_KINETICS_NOTE)).strip('\n')
        if rxn.kinetics is None:
            return
        labels = [spc.label for spc in rxn.r_species + rxn.p_species]
        if rxn.ts_species is not None:
            labels.append(rxn.ts_species.label)
        offenders = {label: find_unphysical_frequencies(label, output_content) for label in labels}
        offenders = {label: freqs for label, freqs in offenders.items() if freqs}
        if not offenders:
            return
        detail = '; '.join(f'{label}: {freqs} cm^-1' for label, freqs in offenders.items())
        logger.error(f'Discarding the computed rate coefficient for {rxn.label}: near-zero vibrational '
                     f'frequencies ({detail}) give a divergent harmonic partition function. This usually means '
                     f'the TS has a second, small imaginary frequency that Arkane kept as a vibration; treat that '
                     f'mode explicitly (e.g., as a hindered or free rotor).')
        rxn.kinetics = None
        note = f'{DISCARDED_KINETICS_NOTE} near-zero vibrational frequencies ({detail}).'
        rxn.long_kinetic_description = f'{rxn.long_kinetic_description}\n{note}' \
            if rxn.long_kinetic_description else note


def _classify_rotor_fallback(rotor: dict) -> str:
    """
    Determine why a rotor that is not passed to Arkane stays a harmonic mode.

    Args:
        rotor (dict): A ``rotors_dict`` entry whose ``success`` is falsy.

    Returns:
        str: One of the ``ROTOR_FALLBACK_*`` cause labels.
    """
    reason = rotor.get('invalidation_reason') or ''
    if rotor.get('success') is None:
        if any(isinstance(method, dict) and 'change conformer' in method for method in rotor.get('trsh_methods') or list()):
            return ROTOR_FALLBACK_SCAN_STOPPED
        return ROTOR_FALLBACK_SCAN_INCOMPLETE
    if TS_GRAPH_INVALIDATION_REASON in reason:
        return ROTOR_FALLBACK_TS_GRAPH
    if is_reactive_ring_rejection(rotor):
        return ROTOR_FALLBACK_REACTIVE_RING
    if TS_REACTION_ZONE_CODE in reason:
        return ROTOR_FALLBACK_TS_REACTION_ZONE
    return ROTOR_FALLBACK_SCAN_FAILED


def _pick_scan_end_atoms(mol: Molecule, atom1, atom2) -> tuple:
    """
    Pick the two end atoms of a dihedral about the ``atom1``-``atom2`` bond, so that all four atoms differ.
    Each end is the lowest-index neighbor, preferring heavy atoms; the first end moves on to its next candidate
    when the second pivot has no neighbor left besides it (e.g., the C-O bond of oxirane).

    Args:
        mol (Molecule): The molecule.
        atom1 (Atom): The first pivotal atom.
        atom2 (Atom): The second pivotal atom.

    Returns:
        tuple: The two end atoms, ``(None, None)`` if no four-distinct-atom dihedral exists (e.g., the O-O bond of
               dioxirane).
    """
    def preference(neighbor) -> tuple[bool, int]:
        """
        Get the sort key of a candidate end atom: heavy atoms first, then the lowest index.

        Args:
            neighbor (Atom): The candidate end atom.

        Returns:
            tuple[bool, int]: Whether it is a hydrogen, and its index in ``mol``.
        """
        return neighbor.is_hydrogen(), mol.atoms.index(neighbor)

    for end1 in sorted([neighbor for neighbor in atom1.edges if neighbor is not atom2], key=preference):
        ends2 = sorted([neighbor for neighbor in atom2.edges if neighbor is not atom1 and neighbor is not end1],
                       key=preference)
        if ends2:
            return end1, ends2[0]
    return None, None


def _get_aromatic_bonds(mol: Molecule) -> set[frozenset[int]]:
    """
    Get the bonds of ``mol`` that RDKit perceives as aromatic, whichever Kekulé structure ``mol`` holds.

    Args:
        mol (Molecule): The molecule.

    Returns:
        set[frozenset[int]]: The 0-indexed atom pairs of the aromatic bonds, empty if RDKit cannot sanitize ``mol``.
    """
    try:
        rd_mol = to_rdkit_mol(mol.copy(deep=True), remove_h=False, save_order=True)
    except (KeyError, ValueError):
        return set()
    return {frozenset((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())) for bond in rd_mol.GetBonds()
            if bond.GetIsAromatic()}


def _get_rigid_bonds(mol: Molecule) -> set[frozenset[int]]:
    """
    Get non-single or aromatic bonds across the least charge-separated, non-expanded-octet resonance forms.

    Select forms independently of the stored form, including it in the generated set. Discard forms with
    expanded octets if any non-expanded-octet forms exist, then minimize the sum of absolute atomic charges.
    This includes delocalized pi radicals without adding rigid bonds from charge-separated lone-pair donation
    or hypervalent resonance forms of saturated heterocycles. If generation fails, use the stored form alone.

    Args:
        mol (Molecule): The molecule.

    Returns:
        set[frozenset[int]]: The 0-indexed atom pairs of the bonds.
    """
    structures = [mol] + (generate_resonance_structures_safely(mol, keep_isomorphic=True,
                                                              filter_structures=False) or [])
    octet_structures = [structure for structure in structures
                        if all(2 * (int(atom.get_total_bond_order()) + atom.lone_pairs)
                               + atom.radical_electrons <= 8 for atom in structure.atoms)]
    structures = octet_structures or structures
    minimum_charge = min(sum(abs(atom.charge) for atom in structure.atoms) for structure in structures)
    rigid_bonds = set()
    for structure in structures:
        if sum(abs(atom.charge) for atom in structure.atoms) != minimum_charge:
            continue
        rigid_bonds |= _get_aromatic_bonds(structure)
        rigid_bonds |= {frozenset((structure.atoms.index(bond.atom1), structure.atoms.index(bond.atom2)))
                        for bond in structure.get_all_edges() if not bond.is_single()}
    return rigid_bonds


def _ring_torsions(mol: Molecule) -> list[dict]:
    """
    List the torsions of ``mol`` that ``find_internal_rotors()`` skips because their bond is in a ring.
    The set is independent of the stored resonance form: exclude bonds that are non-single or aromatic in
    any of the least charge-separated, non-expanded-octet forms selected by ``_get_rigid_bonds()``.
    If resonance generation fails, the stored structure alone determines the set.

    Args:
        mol (Molecule): The molecule.

    Returns:
        list[dict]: Entries with 1-indexed ``pivots`` and ``scan``; ``scan`` is ``None`` when no dihedral about the
                    bond has four distinct atoms.
    """
    rigid_bonds = _get_rigid_bonds(mol)
    torsions = list()
    for bond in mol.get_all_edges():
        atom1, atom2 = sorted([bond.atom1, bond.atom2], key=mol.atoms.index)
        if atom1.is_non_hydrogen() and atom2.is_non_hydrogen() \
                and mol.is_bond_in_cycle(bond) and len(atom1.edges) > 1 and len(atom2.edges) > 1 \
                and frozenset((mol.atoms.index(atom1), mol.atoms.index(atom2))) not in rigid_bonds:
            end1, end2 = _pick_scan_end_atoms(mol, atom1, atom2)
            pivots = [mol.atoms.index(atom1) + 1, mol.atoms.index(atom2) + 1]
            scan = [mol.atoms.index(end1) + 1] + pivots + [mol.atoms.index(end2) + 1] if end1 is not None else None
            torsions.append({'pivots': pivots, 'scan': scan})
    return sorted(torsions, key=lambda torsion: torsion['pivots'])


def get_harmonic_fallback_torsions(species: 'ARCSpecies', skip_rotors: bool = False) -> list[dict]:
    """
    List every torsion of a species or TS that Arkane does not treat as a hindered rotor, with its cause.
    Arkane receives only the rotors whose ``success`` is truthy; each torsion listed here stays a harmonic mode.
    Species loaded from an Arkane YAML file and IRC endpoint species are never scanned, and get no entries.
    The rotors of a species without stored rotors are "not scanned (BDE fragment)" for a bond-dissociation fragment
    (``e0_only`` and no ``compute_thermo``), and "user choice" otherwise.

    Args:
        species (ARCSpecies): The species or TS.
        skip_rotors (bool, optional): Whether rotors are skipped for this Arkane run altogether.

    Returns:
        list[dict]: Entries with ``pivots``, ``scan``, ``cause`` (a ``ROTOR_FALLBACK_*`` label), and ``reason``
                    (the recorded invalidation reason, ``''`` if none).
    """
    if species.yml_path or (not species.is_ts and species.irc_label):
        return list()
    rotors_dict, mol = species.rotors_dict, species.mol
    fallback = list()
    if rotors_dict:
        for rotor in rotors_dict.values():
            if rotor.get('success') and not skip_rotors:
                continue
            cause = ROTOR_FALLBACK_USER_CHOICE if skip_rotors else _classify_rotor_fallback(rotor)
            fallback.append({'pivots': rotor.get('pivots'), 'scan': rotor.get('scan'), 'cause': cause,
                             'reason': ' '.join(str(rotor.get('invalidation_reason') or '').split())})
    elif mol is not None:
        cause = ROTOR_FALLBACK_BDE_FRAGMENT \
            if species.e0_only and not species.compute_thermo else ROTOR_FALLBACK_USER_CHOICE
        for structure in species.mol_list or [mol]:
            for rotor in find_internal_rotors(structure.copy(deep=True)):
                if all(entry['pivots'] != rotor['pivots'] for entry in fallback):
                    fallback.append({'pivots': rotor['pivots'], 'scan': rotor['scan'],
                                     'cause': cause, 'reason': ''})
    if mol is not None:
        stored_axes = set()
        for rotor in (rotors_dict or dict()).values():
            pivots = rotor.get('pivots') or list()
            for axis in (pivots if pivots and isinstance(pivots[0], (list, tuple)) else [pivots]):
                stored_axes.add(frozenset(axis))
        for torsion in _ring_torsions(mol):
            if frozenset(torsion['pivots']) in stored_axes:
                continue
            fallback.append({'pivots': torsion['pivots'], 'scan': torsion['scan'], 'cause': ROTOR_FALLBACK_RING,
                             'reason': ''})
    return fallback


def count_harmonic_fallback_torsions(fallback: list[dict]) -> tuple[int, int]:
    """
    Count the harmonic-fallback torsions, keeping the structural ring torsions apart.

    Args:
        fallback (list[dict]): Entries from ``get_harmonic_fallback_torsions()``.

    Returns:
        tuple[int, int]: The number of non-ring fallback torsions, and the number of ring and reactive-ring torsions.
    """
    n_ring = sum(1 for entry in fallback if entry['cause'] in RING_FALLBACK_CAUSES)
    return len(fallback) - n_ring, n_ring


def describe_harmonic_fallback_torsion(entry: dict, with_scan: bool = False) -> str:
    """
    Describe one harmonic-fallback torsion in a single line.

    Args:
        entry (dict): An entry from ``get_harmonic_fallback_torsions()``.
        with_scan (bool, optional): Whether to include the four scan atoms.

    Returns:
        str: E.g., ``'pivots [1, 2]: scan failed (Could not read energies)'``.
    """
    scan = f', scan {entry["scan"]}' if with_scan else ''
    return f'pivots {entry["pivots"]}{scan}: {describe_harmonic_fallback_cause(entry)}'


def describe_harmonic_fallback_cause(entry: dict) -> str:
    """
    Describe why one harmonic-fallback torsion is not treated as a hindered rotor.

    Args:
        entry (dict): An entry from ``get_harmonic_fallback_torsions()``.

    Returns:
        str: The cause and its recorded reason, e.g., ``'scan failed (Could not read energies)'``.
    """
    reason = f' ({entry["reason"]})' if entry['reason'] else ''
    return f'{entry["cause"]}{reason}'


def get_untreated_torsions(fallback: list[dict]) -> list[tuple[tuple[int, int, int, int], str]]:
    """
    Get the 0-indexed torsions of harmonic-fallback entries, each with why it is not treated as a hindered rotor.
    Entries without a four-atom scan (e.g., the O-O bond of dioxirane) are skipped.

    Args:
        fallback (list[dict]): Entries from ``get_harmonic_fallback_torsions()``.

    Returns:
        list[tuple[tuple[int, int, int, int], str]]: The torsions, one per rotor dimension, and their causes.
    """
    return [(torsion, describe_harmonic_fallback_cause(entry))
            for entry in fallback for torsion in get_rotor_torsions([entry])]


def format_harmonic_fallback_message(label: str, fallback: list[dict]) -> str:
    """
    Format the harmonic-fallback torsions of a species as one warning, between the markers that
    ``record_harmonic_fallback_warnings()`` replaces.

    Args:
        label (str): The species label.
        fallback (list[dict]): Entries from ``get_harmonic_fallback_torsions()``.

    Returns:
        str: The warning.
    """
    body = '; '.join(describe_harmonic_fallback_torsion(entry) for entry in fallback)
    return f'{HARMONIC_FALLBACK_MESSAGE_PREFIX}{label}: {body}{HARMONIC_FALLBACK_MESSAGE_SUFFIX}'


def record_harmonic_fallback_warnings(output_dict: dict, species_dict: dict) -> None:
    """
    Write the harmonic-fallback torsions of every converged species and TS into its status ``warnings``,
    replacing any such warning recorded earlier (e.g., before a restart), and log them.

    Args:
        output_dict (dict): The scheduler's output (status) dictionary, keyed by label.
        species_dict (dict): ARCSpecies objects keyed by label.
    """
    pattern = re.compile(re.escape(HARMONIC_FALLBACK_MESSAGE_PREFIX) + '.*?'
                         + re.escape(HARMONIC_FALLBACK_MESSAGE_SUFFIX), re.DOTALL)
    for label, entry in output_dict.items():
        species = species_dict.get(label)
        if species is None or not isinstance(entry, dict):
            continue
        warnings = pattern.sub('', entry.get('warnings') or '')
        if entry.get('convergence'):
            fallback = get_harmonic_fallback_torsions(species)
            if fallback:
                message = format_harmonic_fallback_message(label, fallback)
                logger.warning(message)
                warnings += message
        entry['warnings'] = warnings


def warn_of_yml_optical_isomers(reaction: 'ARCReaction') -> None:
    """
    Warn when a reaction mixes species loaded from an Arkane YAML file with species whose number of optical isomers
    ARC decides from their rotors. A YAML species keeps the number stored in its file (often Arkane's point-group
    estimate), so the reaction path degeneracy may combine numbers decided by different rules.

    Args:
        reaction (ARCReaction): The reaction.
    """
    species = list(reaction.r_species) + list(reaction.p_species) + [reaction.ts_species]
    yml_species = [spc for spc in species if spc.yml_path]
    if yml_species and len(yml_species) < len(species):
        logger.warning(f'Reaction {reaction.label} mixes species loaded from an Arkane YAML file, which keep the '
                       f'number of optical isomers stored there ('
                       f'{", ".join(f"{spc.label}: {spc.optical_isomers}" for spc in yml_species)}), with species '
                       f'whose number ARC decides from their rotors.')


def get_optical_isomers(species: 'ARCSpecies',
                        rotors: list[dict],
                        reaction: 'ARCReaction | None' = None,
                        fallback: list[dict] | None = None,
                        ) -> int | None:
    """
    Get the number of optical isomers to write into an Arkane species or TS file, and record its cause in
    ``species.optical_isomers_cause``. A valid user-given ``species.optical_isomers`` wins; a value listed in
    ``species.statmech_derived`` is not user-given. A number ARC decides is listed there. Otherwise, the number is
    2 for a chiral structure, unless the treated rotors reach its mirror image (1). When it cannot be determined,
    a warning is logged and ``None`` is returned, so the key is omitted and Arkane estimates it from the point group.

    Args:
        species (ARCSpecies): The well or TS.
        rotors (list[dict]): The rotors written into the Arkane file.
        reaction (ARCReaction, optional): The reaction whose TS is ``species``, ``None`` for a well.
        fallback (list[dict], optional): The harmonic-fallback torsions of ``species`` (see
                                         ``get_harmonic_fallback_torsions()``), used to name the cause.

    Returns:
        int | None: The number of optical isomers, ``None`` if it could not be determined.
    """
    result = determine_optical_isomers(species, rotors, reaction=reaction,
                                       untreated=get_untreated_torsions(fallback or list()))
    species.optical_isomers_cause = result.cause
    if result.kind != 'user':
        species.optical_isomers = result.value
        if result.value is None:
            species.statmech_derived.discard('optical_isomers')
        else:
            species.statmech_derived.add('optical_isomers')
    if result.value is None:
        logger.warning(f'Could not determine the number of optical isomers of {species.label} ({result.cause}). '
                       f'Arkane will estimate it from the point group of the geometry, which ignores the rotors.')
    else:
        logger.info(f'Optical isomers of {species.label}: {result.value} ({result.cause})')
    return result.value


def run_arkane(statmech_dir: str, kind: str | None = None) -> bool:
    """
    Execute an Arkane calculation within statmech_dir that contains an 'input.py' file.

    Args:
        statmech_dir (str): The path to the statmech directory containing the 'input.py' file.
        kind (str, optional): The step kind, one of ``ARKANE_STEP_KINDS``. When given, the run is accepted only if
                              ``output.py`` holds a result of that kind (see ``arkane_output_has_result``).

    Returns:
        bool: Whether Arkane wrote a non-empty ``output.py`` that holds a result of the requested kind.
    """
    if kind is not None and kind not in ARKANE_STEP_KINDS:
        raise ValueError(f'The Arkane step kind must be one of {ARKANE_STEP_KINDS}, got {kind!r}.')
    if not os.path.isdir(statmech_dir):
        logger.error(f'Cannot run Arkane in {statmech_dir} because it does not exist.')
        return False
    input_file = os.path.join(statmech_dir, 'input.py')
    if not os.path.isfile(input_file):
        logger.error(f'Cannot run Arkane in {statmech_dir} because it does not contain an input.py file.')
        return False
    rmg_db_path = RMG_DB_PATH or ""
    arkane_suffix = ' 2> >(tee -a stderr.log >&2) | tee -a stdout.log'
    shell_script = rmg_env_command(py_args=['-m', 'arkane', 'input.py'],
                                   cwd=statmech_dir,
                                   env_vars={'RMG_DB_PATH': rmg_db_path, 'RMG_DATABASE': rmg_db_path},
                                   suffix=arkane_suffix)

    std_out, std_err = execute_command(command=shell_script,
                                       shell=True,
                                       no_fail=True,
                                       executable='/bin/bash')

    # The authoritative success signal is whether Arkane wrote an ``output.py`` holding a result.
    # Stderr content alone is unreliable: upstream tools (OpenBabel, Arkane's ``git rev-parse``
    # provenance stamp, JAX/XLA's TPU probe) emit lines that look like errors but don't represent
    # failure. The classification below is advisory: unknown stderr lines are logged so they're
    # visible without making them load-bearing.
    real_errors = _classify_arkane_stderr(std_err)
    output_file = os.path.join(statmech_dir, 'output.py')

    if not os.path.isfile(output_file):
        if real_errors:
            logger.error("Arkane run failed: %s", _summarize_arkane_stderr(real_errors))
        logger.error(
            f'Arkane run finished but {output_file} was not created. '
            'Check stdout/stderr.'
        )
        return False

    content = read_arkane_output(statmech_dir)
    if not content.strip() or (kind is not None and not arkane_output_has_result(content, kind=kind)):
        what = 'is empty' if not content.strip() else f'holds no {kind} result'
        stderr_note = f': {_summarize_arkane_stderr(real_errors)}' if real_errors else ''
        logger.error(f'Arkane run failed, {output_file} {what}{stderr_note}')
        return False

    if real_errors:
        logger.warning(
            "Arkane emitted errors but still produced output.py (proceeding): %s",
            _summarize_arkane_stderr(real_errors),
        )
    logger.debug(f'Arkane run completed:\n{std_out}')
    return True


def read_arkane_output(statmech_dir: str) -> str:
    """
    Read the ``output.py`` file Arkane wrote in a statmech directory.

    Args:
        statmech_dir (str): The statmech directory.

    Returns:
        str: The file content, an empty string if the file does not exist.
    """
    output_path = os.path.join(statmech_dir, 'output.py')
    if not os.path.isfile(output_path):
        return ''
    with open(output_path, 'r', encoding='utf-8', errors='replace') as f:
        return f.read()


def find_closed_block(start_pattern: str, content: str) -> str | None:
    """
    Find the first block of Arkane's ``output.py`` that is closed. Parentheses inside a quoted string do not count.

    Args:
        start_pattern (str): A regular expression for the start of the block, with its opening parenthesis.
        content (str): The ``output.py`` content.

    Returns:
        str | None: The block up to its closing parenthesis, ``None`` if no such block is closed.
    """
    for start in re.finditer(start_pattern, content):
        block, depth = content[start.start():], 0
        for token in re.finditer(r"""'(?:\\.|[^'\\])*'?|"(?:\\.|[^"\\])*"?|[()]""", block, re.DOTALL):
            depth += {'(': 1, ')': -1}.get(token.group(), 0)
            if depth == 0:
                return block[:token.end()]
    return None


def arkane_output_has_result(content: str,
                             kind: str,
                             label: str | None = None,
                             reaction_label: str | None = None,
                             ) -> bool:
    """
    Whether Arkane's ``output.py`` content holds a result of an Arkane step kind.
    This is the one definition of a parsed result, used both for a whole run and for one record.
    A ``thermo`` or ``kinetics`` block counts only if it is closed:

    - ``'e0'``: a ``conformer`` block with a parseable E0 (no ``thermo`` block is required).
    - ``'thermo'``: the ``'e0'`` result and a ``thermo`` block with a thermo model (Arkane writes ``NASA``).
    - ``'kinetics'``: for a whole run, a ``kinetics`` block; for one record (a well or a TS), a parseable E0 and,
      when ``reaction_label`` is given (a TS), the ``kinetics`` block of that reaction.

    Args:
        content (str): The ``output.py`` content.
        kind (str): The step kind, one of ``ARKANE_STEP_KINDS``.
        label (str, optional): A record label. If not given, any label counts.
        reaction_label (str, optional): For ``'kinetics'`` and one TS, the label of its reaction.

    Returns:
        bool: Whether the result is present.
    """
    if kind not in ARKANE_STEP_KINDS:
        raise ValueError(f'The Arkane step kind must be one of {ARKANE_STEP_KINDS}, got {kind!r}.')
    if not content or not content.strip():
        return False
    label_pattern = re.escape(label) if label is not None else r'[^\'"]+'
    has_e0 = parse_e0(label, content) is not None if label is not None \
        else re.search(r"conformer\(\s*label\s*=\s*['\"][^'\"]+['\"].*?E0\s*=\s*\(\s*[-+]?\d",
                       content, re.DOTALL) is not None
    if kind == 'e0':
        return has_e0
    if kind == 'thermo':
        return has_e0 and find_closed_block(
            rf"thermo\(\s*label\s*=\s*['\"]{label_pattern}['\"]\s*,\s*thermo\s*=\s*\w+\(",
            content) is not None
    if label is not None and reaction_label is None:
        return has_e0
    kinetics_label = re.escape(reaction_label) if reaction_label is not None else r'[^\'"]+'
    has_kinetics = find_closed_block(rf"kinetics\(\s*label\s*=\s*['\"]{kinetics_label}['\"]", content) is not None
    return has_kinetics and (label is None or has_e0)


def get_arkane_failure_cause(statmech_dir: str, kind: str) -> str:
    """
    Describe why an Arkane step produced no result, from the salient line of its ``stderr.log``.

    Args:
        statmech_dir (str): The step's statmech directory.
        kind (str): The step kind, one of ``ARKANE_STEP_KINDS``.

    Returns:
        str: The cause.
    """
    stderr_path = os.path.join(statmech_dir, 'stderr.log')
    real_errors = list()
    if os.path.isfile(stderr_path):
        with open(stderr_path, 'r', encoding='utf-8', errors='replace') as f:
            real_errors = _classify_arkane_stderr(f.readlines())
    if not os.path.isfile(os.path.join(statmech_dir, 'output.py')):
        what = 'Arkane wrote no output.py'
    elif not read_arkane_output(statmech_dir).strip():
        what = 'Arkane output.py is empty'
    else:
        what = f'Arkane output.py holds no {kind} result'
    return f'{what}: {_summarize_arkane_stderr(real_errors)}' if real_errors else what


def format_statmech_failure_cause(cause) -> str:
    """
    Make a ``statmech_failure`` cause fit for output.yml: one line, each absolute path reduced to its file name,
    cut at ``STATMECH_FAILURE_CAUSE_MAX_LENGTH`` characters.

    Args:
        cause: The cause text.

    Returns:
        str: The formatted cause.
    """
    text = ' '.join(str(cause).split())
    text = re.sub(r'(?<![\w.~])~?/[^\s\'",:;()\[\]]+',
                  lambda m: os.path.basename(m.group(0).rstrip('/')) or m.group(0), text)
    if len(text) > STATMECH_FAILURE_CAUSE_MAX_LENGTH:
        text = text[:STATMECH_FAILURE_CAUSE_MAX_LENGTH - 3] + '...'
    return text


def normalize_statmech_failure(mark) -> dict | None:
    """
    Return a ``statmech_failure`` mark in the form output.yml carries, or ``None``.
    A mark that is not a mapping with a known ``step`` is dropped with a warning, never passed on.

    Args:
        mark: The stored mark, ``None`` when no Arkane step failed for the record.

    Returns:
        dict | None: ``{'step': <one of ARKANE_STEP_KINDS>, 'cause': <formatted cause>}``, or ``None``.
    """
    if mark is None:
        return None
    if not isinstance(mark, dict) or mark.get('step') not in ARKANE_STEP_KINDS:
        logger.warning(f'Ignoring a malformed statmech_failure mark: {mark!r}')
        return None
    return {'step': mark['step'], 'cause': format_statmech_failure_cause(mark.get('cause') or '')}


# Cosmetic stderr lines from upstream tools that Arkane shells out to.
# Tracking these explicitly (rather than accepting all stderr) keeps the
# WARNING log signal-rich: if a NEW source of stderr noise appears, it
# shows up loudly until we either fix it or add it here.
_ARKANE_STDERR_IGNORABLE_PHRASES: tuple[str, ...] = (
    "Open Babel Warning",
    "Accepted unusual valence",
    "==============================",
    "pjrt_executable.cc",
    # Arkane runs `git rev-parse` to stamp its output with the
    # RMG-database commit; when run from a non-git CWD (the
    # common case under conda-installed databases) git emits
    # this and Arkane carries on regardless.
    "fatal: not a git repository",
)


def _classify_arkane_stderr(std_err: list[str] | None) -> list[str]:
    """Return the subset of ``std_err`` lines that aren't known cosmetic noise.

    Used by :func:`run_arkane` for advisory logging only — the boolean
    success signal is whether Arkane produced ``output.py``, not whether
    this list is empty.
    """
    if not std_err:
        return []
    real: list[str] = []
    for line in std_err:
        stripped = line.strip()
        if not stripped:
            continue
        if not any(phrase in stripped for phrase in _ARKANE_STDERR_IGNORABLE_PHRASES):
            real.append(stripped)
    return real


def _summarize_arkane_stderr(real_errors: list[str]) -> str:
    """Condense classified Arkane stderr to the salient error line for logging.

    Arkane failures surface as a full Python traceback; dumping every line into arc.log is noise,
    especially when Arkane still produced output.py (e.g. a first attempt that failed on the Eckart
    barrier and was retried). Return the actual exception line — the informative part — plus a count
    of the remaining lines, rather than the whole traceback.
    """
    if not real_errors:
        return ''
    # Prefer the Python exception line, e.g. "ValueError: ...". Skip the conda wrapper's own
    # "ERROR conda.cli..." line, which only reports that the child process exited non-zero.
    exception_lines = [ln for ln in real_errors
                       if re.match(r'^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception):', ln)]
    salient = exception_lines[-1] if exception_lines else real_errors[-1]
    extra = len(real_errors) - 1
    return salient + (f' [+{extra} more stderr line(s)]' if extra > 0 else '')


def clean_output_directory(species_path: str,  # todo
                           is_ts: bool = False,
                           ) -> None:
    """
    Relocate Arkane files.

    Args:
        species_path (str): The path to the species folder.
        is_ts (bool, optional): Whether the species represents a TS, in which case reaction files will be generated.
    """
    # 1. The YAML file
    species_yaml_base_path = os.path.join(species_path, 'arkane', 'species')
    if os.path.exists(species_yaml_base_path):
        species_yaml_files = os.listdir(species_yaml_base_path)
        if species_yaml_files:
            for yml_file in species_yaml_files:
                if '.yml' in yml_file:
                    shutil.move(src=os.path.join(species_yaml_base_path, yml_file),
                                dst=os.path.join(species_path, yml_file))
        shutil.rmtree(species_yaml_base_path)

    if is_ts:
        # 2. reaction files
        # 2.1. the reaction path (PES)
        paths_path = os.path.join(species_path, 'arkane', 'paths')
        if os.path.exists(paths_path):
            path_diagram_files = os.listdir(paths_path)
            if path_diagram_files:
                path_file = path_diagram_files[0]
                target_file = os.path.join(os.path.dirname(path_file), f'reaction_path.{path_file.split(".")[-1]}')
                shutil.move(src=os.path.join(paths_path, path_file),
                            dst=os.path.join(species_path, target_file))
            shutil.rmtree(paths_path)

        # 2.2. the Arrhenius plot
        plot_path = os.path.join(species_path, 'arkane', 'plots')
        if os.path.exists(plot_path):
            plot_files = os.listdir(plot_path)
            if plot_files:
                for plot_file in plot_files:
                    if '<=>' in plot_file:
                        target_file = os.path.join(os.path.dirname(plot_file), f'Arrhenius_plot.{plot_file.split(".")[-1]}')
                        shutil.move(src=os.path.join(plot_path, plot_file),
                                    dst=os.path.join(species_path, target_file))
                        if len(plot_files) == 1:
                            shutil.rmtree(plot_path)

    # 3. thermo plots
    plot_path = os.path.join(species_path, 'arkane', 'plots')
    if os.path.exists(plot_path):
        plot_files = os.listdir(plot_path)
        if plot_files:
            plot_file = plot_files[0]
            target_file = os.path.join(os.path.dirname(plot_file), f'thermo_properties_plot.{plot_file.split(".")[-1]}')
            shutil.move(src=os.path.join(plot_path, plot_file),
                        dst=os.path.join(species_path, target_file))
        shutil.rmtree(plot_path)


def create_statmech_dir(calcs_directory: str,
                        subdir: str | None = None,
                        delete_existing_subdir: bool = True,
                        ) -> str:
    """
    Create the statmech directory in the calcs directory.

    Args:
        calcs_directory (str): The path to the ARC project calculations directory.
        subdir (str, optional): A subdirectory to create within the statmech directory. Default: ``None``.
        delete_existing_subdir (bool, optional): Whether to delete the existing subdirectory if it exists. Default: ``True``.

    Returns:
        str: The path to the statmech directory.
    """
    statmech_dir = os.path.join(calcs_directory, 'statmech')
    if subdir:
        statmech_dir = os.path.join(statmech_dir, subdir)
    if delete_existing_subdir and os.path.isdir(statmech_dir):
        shutil.rmtree(statmech_dir)
    if not os.path.isdir(statmech_dir):
        os.makedirs(statmech_dir, exist_ok=True)
    return statmech_dir


def _extract_section(file_path: str, section_start: str, section_end: str | None = None) -> str | None:
    """
    Extract a section from a file between section_start and section_end.

    Args:
        file_path (str): Path to the file to read.
        section_start (str): String marking the start of the section.
        section_end (str | None): String marking the end of the section.
                                     If ``None``, reads to the end of the file.

    Returns:
        str | None: Extracted section as string, or None if not found.
    """
    if not os.path.isfile(file_path):
        return None
    with open(file_path, 'r') as f:
        text = f.read()
    start_idx = text.find(section_start)
    if start_idx == -1:
        return None
    if section_end is None:
        return text[start_idx:]
    end_idx = text.find(section_end, start_idx + len(section_start))
    if end_idx == -1:
        return None
    return text[start_idx:end_idx + len(section_end)]


def get_qm_corrections_files() -> list[str]:
    """
    Return quantum corrections data.py paths from the RMG database.
    """
    candidates = [
        os.path.join(RMG_DB_PATH, 'input', 'quantum_corrections', 'data.py'),
        os.path.join(RMG_DB_PATH, 'quantum_corrections', 'data.py'),
    ]
    existing = [path for path in candidates if os.path.isfile(path)]
    if not existing:
        raise InputError(
            "Could not locate Arkane quantum corrections data.py. "
            f"Checked: {', '.join(candidates)}. "
            "Please set RMG_DB_PATH to a valid RMG database."
        )
    return existing


def _normalize_name(name: str | None) -> str | None:
    """
    Normalize a method or basis name for comparison:
      - lowercase
      - remove hyphens and spaces

    Examples:
        "DLPNO-CCSD(T)-F12" -> "dlpnoccsd(t)f12"
        "cc-pVTZ-F12"       -> "ccpvtzf12"
    """
    if name is None:
        return None
    return name.replace('-', '').replace(' ', '').lower()


def _split_method_year(method_norm: str) -> tuple:
    """
    Split a normalized method into (base_method, year).

    Examples:
        "dlpnoccsd(t)f122023" -> ("dlpnoccsd(t)f12", 2023)
        "dlpnoccsd(t)f12"     -> ("dlpnoccsd(t)f12", None)
    """
    m = re.match(r"^(.*?)(\d{4})$", method_norm)
    if not m:
        return method_norm, None
    base, year_str = m.groups()
    return base, int(year_str)


def get_aec_method_mismatch(composite_method: 'Level | None', sp_level: 'Level | None',
                            arkane_level: 'Level | None', species: 'ARCSpecies | None' = None,
                            get_job_level: Callable | None = None) -> dict | None:
    """
    Return the method of the energies and the method of the atom energies if they differ.
    A year, another spelling, another basis set or a name in ``METHODS_RUN_AS`` makes no difference.

    Args:
        composite_method (Level, optional): The composite method. It gives the energies if there is one.
        sp_level (Level, optional): The single point level. It gives the energies if there is no composite method.
        arkane_level (Level, optional): The level whose atom energies Arkane uses.
        species (ARCSpecies, optional): If given, only a species whose thermo ARC computed can have a mismatch.
        get_job_level (Callable, optional): ``Scheduler.get_job_level()``, for the adaptive level of ``species``.
            Not used with no heavy atom: no adaptive range has such a species, and the given level stays.

    Returns:
        dict | None: ``{'sp_method': <method>, 'aec_method': <method>}``, or ``None``.
    """
    if species is not None and (species.is_ts or species.yml_path or getattr(species.thermo, 'H298', None) is None):
        return None
    energy_level, job_type = (composite_method, 'composite') if composite_method else (sp_level, 'sp')
    if species and get_job_level and (species.adaptive_lot_n_heavy or species.number_of_heavy_atoms):
        energy_level = get_job_level(species.label, energy_level, job_type)
    methods = [level.method for level in (energy_level, arkane_level) if level is not None]
    base_names = {name: _split_method_year(_normalize_name(name))[0]
                  for name in (*methods, *METHODS_RUN_AS.keys(), *METHODS_RUN_AS.values())}
    run_as = {base_names[name]: base_names[method] for name, method in METHODS_RUN_AS.items()}
    compared = {run_as.get(base_names[method], base_names[method]) for method in methods}
    return dict(zip(('sp_method', 'aec_method'), methods)) if len(compared) == 2 else None


def _parse_lot_params(lot_str: str) -> dict:
    """
    Parse method, basis, and software from a LevelOfTheory(...) string.

    Example lot_str:
        "LevelOfTheory(method='dlpnoccsd(t)f122023',basis='ccpvtzf12',software='orca')"
    """
    params = {'method': None, 'basis': None, 'software': None}
    for key in params.keys():
        m = re.search(rf"{key}='([^']+)'", lot_str)
        if m:
            params[key] = m.group(1)
    return params


def _iter_level_keys_from_section(file_path: str,
                                  section_start: str,
                                  section_end: str | None = None) -> list[str]:
    """
    Return all LevelOfTheory(...) key strings that appear as dictionary keys
    in a given section of data.py.

    These look like:
        "LevelOfTheory(method='...',basis='...',software='...')" : { ... }
    """
    section = _extract_section(file_path, section_start, section_end)
    if section is None:
        return []

    # Match things like: "LevelOfTheory(...)" : { ... }
    pattern = r'"(LevelOfTheory\([^"]*\))"\s*:'
    return re.findall(pattern, section, flags=re.DOTALL)


def _available_years_for_level(level: "Level",
                               file_path: str,
                               section_start: str,
                               section_end: str | None = None) -> list[int | None]:
    """
    Return a sorted list of available year suffixes for a given Level in a section.
    """
    if level is None or level.method is None:
        return []

    target_method_norm = _normalize_name(level.method)
    target_base, _ = _split_method_year(target_method_norm)
    target_basis_norm = _normalize_name(level.basis)
    target_software = level.software.lower() if level.software else None

    years = set()
    for lot_str in _iter_level_keys_from_section(file_path, section_start, section_end):
        params = _parse_lot_params(lot_str)
        cand_method = params.get('method')
        cand_basis = params.get('basis')
        cand_sw = params.get('software')

        if cand_method is None:
            continue

        cand_method_norm = _normalize_name(cand_method)
        cand_base, cand_year = _split_method_year(cand_method_norm)

        if cand_base != target_base:
            continue
        if target_basis_norm is not None:
            cand_basis_norm = _normalize_name(cand_basis)
            if cand_basis_norm != target_basis_norm:
                continue
        if target_software is not None and cand_sw is not None:
            if cand_sw.lower() != target_software:
                continue

        years.add(cand_year)

    # Sort with None first to represent "no year suffix"
    return sorted(years, key=lambda y: (-1 if y is None else y))


def _format_years(years: list[int | None]) -> str:
    """
    Format a list of years for logging.
    """
    if not years:
        return "none"
    return ", ".join("none" if y is None else str(y) for y in years)


def find_best_across_files(level: "Level",
                            qm_corr_files: list[str],
                            section_start: str,
                            section_end: str | None,
                            ) -> str | None:
    """
    Search all quantum-corrections files for the best matching LevelOfTheory key.

    Returns the first match found, preserving file priority order.
    """
    for qm_corr_file in qm_corr_files:
        result = _find_best_level_key_for_sp_level(level, qm_corr_file, section_start, section_end)
        if result is not None:
            return result
    return None


def _all_available_years(level: "Level",
                         qm_corr_files: list[str],
                         section_start: str,
                         section_end: str | None,
                         ) -> list[int | None]:
    """
    Aggregate available year suffixes for a Level across all quantum-corrections files.
    """
    years = set()
    for qm_corr_file in qm_corr_files:
        years.update(_available_years_for_level(level, qm_corr_file, section_start, section_end))
    return sorted(years, key=lambda y: (-1 if y is None else y))


def _warn_no_match(level: "Level",
                   qm_corr_files: list[str],
                   section_start: str,
                   section_end: str | None,
                   label: str = "AEC",
                   ) -> None:
    """
    Log a warning when no matching LevelOfTheory key was found, listing available years.
    """
    years = _all_available_years(level, qm_corr_files, section_start, section_end)
    if level.year is not None:
        logger.warning(
            f"No Arkane {label} entry found for year {level.year} at {level.simple()}; "
            f"available years: {_format_years(years)}"
        )
    elif years:
        logger.warning(
            f"No Arkane {label} entry found for {level.simple()} without a year; "
            f"available years: {_format_years(years)}. "
            f"Specify a year to select a matching entry."
        )
    else:
        logger.warning(
            f"No Arkane {label} entry found for {level.simple()} in the RMG database."
        )


def _find_best_level_key_for_sp_level(level: "Level",
                                      file_path: str,
                                      section_start: str,
                                      section_end: str | None = None) -> str | None:
    """
    Given an ARC Level and a data.py section, find the LevelOfTheory(...) key string
    that best matches the level's method/basis, allowing:
      - hyphen-insensitive comparison
      - an optional 4-digit year suffix in Arkane's method
    and choose the *no-year* entry when no year is specified.
    """
    if level is None or level.method is None:
        return None

    target_method_norm = _normalize_name(level.method)
    target_base, method_year = _split_method_year(target_method_norm)
    explicit_year = level.year
    if explicit_year is not None and method_year is not None and explicit_year != method_year:
        raise InputError(
            f"Conflicting year specifications for level '{level}': "
            f"explicit year={explicit_year}, method suffix year={method_year}. "
            "Please remove the year suffix from the method name or update the 'year' attribute to match."
        )
    target_year = explicit_year if explicit_year is not None else method_year
    target_basis_norm = _normalize_name(level.basis)
    target_software = level.software.lower() if level.software else None

    best_key = None
    best_year = None

    for lot_str in _iter_level_keys_from_section(file_path, section_start, section_end):
        params = _parse_lot_params(lot_str)
        cand_method = params.get('method')
        cand_basis = params.get('basis')
        cand_sw = params.get('software')

        if cand_method is None:
            continue

        cand_method_norm = _normalize_name(cand_method)
        cand_base, cand_year = _split_method_year(cand_method_norm)

        # method base must match
        if cand_base != target_base:
            continue

        # basis must match (normalized), if we have one
        if target_basis_norm is not None:
            cand_basis_norm = _normalize_name(cand_basis)
            if cand_basis_norm != target_basis_norm:
                continue

        # Software matching: if BOTH user and DB specify software, they must agree.
        # If either side omits software the entry still passes, so a user without a
        # software preference matches the first qualifying entry in file order.
        if target_software is not None and cand_sw is not None:
            if cand_sw.lower() != target_software:
                continue

        # Exact year requested: take the first candidate with that year.
        # Earlier filters already ensured method/basis/software match.
        if target_year is not None:
            if cand_year != target_year:
                continue
            best_key = lot_str
            break

        # No target year specified: prefer no-year entry; if absent, pick latest year.
        if cand_year is None:
            best_key = lot_str
            break

        if best_year is None or cand_year > best_year:
            best_year = cand_year
            best_key = lot_str

    return best_key


def _level_to_str(level: Level) -> str:
    """
    Convert Level to Arkane's LevelOfTheory string representation.

    Args:
        level (Level): Level object to convert.

    Returns:
        str: LevelOfTheory string representation.
    """
    method = _normalize_name(level.method)
    if level.year is not None and not method.endswith(str(level.year)):
        method = f"{method}{level.year}"

    parts = [f"method='{method}'"]
    if level.basis:
        parts.append(f"basis='{_normalize_name(level.basis)}'")
    if level.software:
        parts.append(f"software='{level.software.lower()}'")
    return f"LevelOfTheory({','.join(parts)})".replace('-', '')


def get_arkane_model_chemistry(sp_level: Level,
                               freq_level: Level | None = None,
                               freq_scale_factor: float | None = None,
                               ) -> str | None:
    """
    Get Arkane model chemistry string with database validation.

    Reads quantum_corrections/data.py as plain text, searches for
    LevelOfTheory(...) keys, and matches:
      - method:   ignoring hyphens and optional 4-digit year suffix
      - basis:    ignoring hyphens and spaces

    When a year is explicitly specified in the Level, only entries with that exact
    year are matched. If no year is specified and an entry without a year exists,
    that entry is used. Only when no year is specified and no no-year entry exists,
    if multiple entries differ only by year, the one with the *latest* year is
    chosen.

    Args:
        sp_level (Level): Level of theory for energy.
        freq_level (Level | None): Level of theory for frequencies.
        freq_scale_factor (float | None): Frequency scaling factor.

    Returns:
        str | None: Arkane-compatible model chemistry string.
    """
    qm_corr_files = get_qm_corrections_files()

    # Composite methods and user-supplied freq_scale_factor both only need an AEC entry.
    if sp_level.method_type == 'composite' or freq_scale_factor is not None:
        best_energy = find_best_across_files(sp_level, qm_corr_files, AEC_SECTION_START, AEC_SECTION_END)
        if best_energy is None:
            _warn_no_match(sp_level, qm_corr_files, AEC_SECTION_START, AEC_SECTION_END, label="AEC")
            return None
        return best_energy

    # CompositeLevelOfTheory: need both energy (AEC) and frequency entries.
    if freq_level is None:
        raise ValueError("freq_level required when freq_scale_factor isn't provided")

    best_energy = find_best_across_files(sp_level, qm_corr_files, AEC_SECTION_START, AEC_SECTION_END)
    best_freq = find_best_across_files(freq_level, qm_corr_files, FREQ_SECTION_START, None)

    if best_energy is None or best_freq is None:
        if best_energy is None:
            _warn_no_match(sp_level, qm_corr_files, AEC_SECTION_START, AEC_SECTION_END, label="AEC")
        if best_freq is None:
            _warn_no_match(freq_level, qm_corr_files, FREQ_SECTION_START, None, label="frequency correction")
        return None

    return (
        "CompositeLevelOfTheory(\n"
        f"    freq={best_freq},\n"
        f"    energy={best_energy}\n"
        ")"
    )


def check_arkane_aec(sp_level: Level, raise_error: bool = False) -> bool:
    """
    Check that Arkane has AEC for the given sp level of theory (no BAC check).
    Used when bac_type is None but we still want to verify AEC availability.

    Args:
        sp_level (Level): Level of theory for energy.
        raise_error (bool): Whether to raise an error if AEC is missing.

    Returns:
        bool: True if AEC is available, False otherwise.
    """
    try:
        qm_corr_files = get_qm_corrections_files()
    except InputError as e:
        logger.warning(f'Could not load Arkane quantum corrections data: {e}')
        return False
    best_aec_key = find_best_across_files(sp_level, qm_corr_files, AEC_SECTION_START, AEC_SECTION_END)
    if best_aec_key is not None:
        logger.info(f'Arkane atom energy corrections (AEC) matched for {best_aec_key} (BAC disabled)')
    else:
        _warn_no_match(sp_level, qm_corr_files, AEC_SECTION_START, AEC_SECTION_END, label="AEC")
        if raise_error:
            raise ValueError(f'Arkane has no atom energy corrections (AEC) for {_level_to_str(sp_level)}.')
    return best_aec_key is not None


def check_arkane_bacs(sp_level: Level,
                      bac_type: str = 'p',
                      raise_error: bool = False,
                      ) -> bool:
    """
    Check that Arkane has AECs and BACs for the given sp level of theory.

    Uses plain-text parsing of quantum_corrections/data.py, matching LevelOfTheory
    keys by method base (ignore hyphens + optional year) and basis (normalized),
    picking the latest year where multiple exist.

    Args:
        sp_level (Level): Level of theory for energy.
        bac_type (str): Type of bond additivity correction ('p' for Petersson, 'm' for Melius).
        raise_error (bool): Whether to raise an error if AECs or BACs are missing.

    Returns:
        bool: True if both AECs and BACs are available, False otherwise.
    """
    try:
        qm_corr_files = get_qm_corrections_files()
    except InputError as e:
        logger.warning(f'Could not load Arkane quantum corrections data: {e}')
        return False

    if bac_type.lower() == 'm':
        bac_start, bac_end = MBAC_SECTION_START, MBAC_SECTION_END
    else:
        bac_start, bac_end = PBAC_SECTION_START, PBAC_SECTION_END

    best_aec_key = find_best_across_files(sp_level, qm_corr_files, AEC_SECTION_START, AEC_SECTION_END)
    best_bac_key = find_best_across_files(sp_level, qm_corr_files, bac_start, bac_end)

    has_aec = best_aec_key is not None
    has_bac = best_bac_key is not None
    has_encorr = bool(has_aec and has_bac)

    if not has_encorr:
        repr_level = best_aec_key if best_aec_key is not None else _level_to_str(sp_level)
        year_note = ""
        aec_years = _all_available_years(sp_level, qm_corr_files, AEC_SECTION_START, AEC_SECTION_END)
        bac_years = _all_available_years(sp_level, qm_corr_files, bac_start, bac_end)
        if sp_level.year is not None:
            year_note = (
                f" Available AEC years: {_format_years(aec_years)}; "
                f"available BAC years: {_format_years(bac_years)}."
            )
        elif aec_years or bac_years:
            year_note = (
                f" Available AEC years: {_format_years(aec_years)}; "
                f"available BAC years: {_format_years(bac_years)}. "
                f"Specify a year to select a matching entry."
            )
        if has_aec and not has_bac:
            mssg = (
                f"Arkane atom energy corrections (AEC) matched for {repr_level}, "
                f"but bond additivity corrections (BAC) were NOT found in the RMG database. "
                f"Thermo/kinetics results will use AEC but lack BAC.{year_note}"
            )
        elif has_bac and not has_aec:
            mssg = (
                f"Arkane {bac_type.upper()}BAC matched for {best_bac_key}, "
                f"but atom energy corrections (AEC) were NOT found in the RMG database. "
                f"Energy corrections will be disabled.{year_note}"
            )
        else:
            mssg = (
                f"Arkane does not have atom energy corrections (AEC) or bond additivity corrections (BAC) "
                f"for {repr_level}.{year_note}"
            )
        if raise_error:
            raise ValueError(mssg)
        else:
            logger.warning(mssg)
    else:
        logger.info(f'Arkane energy corrections matched for {best_aec_key} (AEC and {bac_type.upper()}BAC)')
    return has_encorr


def get_standard_state_pressure(content: dict) -> float | None:
    """
    Return the standard-state pressure in Pa recorded in an Arkane ``thermo.yaml`` mapping.

    Every record written by one Arkane run carries the same pressure, which
    ``arc/scripts/save_arkane_thermo.py`` reads from RMG's translational partition
    function, so the first record carrying one supplies it for the whole run.

    Args:
        content (dict): The parsed ``thermo.yaml`` content, keyed by species label.

    Returns:
        Optional[float]: The standard-state pressure in Pa, or ``None`` when no record carries one.
    """
    for record in content.values():
        if isinstance(record, dict) and record.get('standard_state_pressure_pa') is not None:
            return record['standard_state_pressure_pa']
    return None


def parse_species_thermo(species, output_content: str) -> None:
    """Parse thermodynamic data for a single species."""
    # Parse E0
    e0 = parse_e0(species.label, output_content)
    if e0 is not None:
        species.e0 = e0
    # Parse statmech properties from the conformer block
    _parse_conformer_statmech(species, output_content)
    # Parse thermo data
    thermo_match = re.search(
        rf"thermo\(\s*label\s*=\s*['\"]{re.escape(species.label)}['\"].*?thermo\s*=\s*ThermoData\((.*?)\)\s*\)",
        output_content,
        re.DOTALL
    )
    if thermo_match:
        thermo_block = thermo_match.group(1)
        species.thermo.update(parse_thermo_block(thermo_block))


def parse_reaction_kinetics(reaction, output_content: str) -> None:
    """
    Parse Arrhenius kinetics data for a single reaction from Arkane output.

    Args:
        reaction: The reaction object (must have a .label attribute).
        output_content (str): The full Arkane output file content.

    Populates:
        reaction.kinetics (dict): A dictionary with Arrhenius parameters and units.
        The ``e0`` (float) of each well and of the TS that has one in the output, in kJ/mol.
    """
    for record in [*reaction.r_species, *reaction.p_species, reaction.ts_species]:
        e0 = parse_e0(record.label, output_content)
        if e0 is not None:
            record.e0 = e0
    block = find_closed_block(rf"kinetics\(\s*label\s*=\s*['\"]{re.escape(reaction.label)}['\"]", output_content)
    arr_block = find_closed_block(r"Arrhenius\(", block or '')
    if arr_block is None:
        logger.warning(f"No closed kinetics block with an Arrhenius rate found for reaction: {reaction.label}")
        return

    kinetics = dict()
    def find_tuple(key):
        pat = rf"{key}\s*=\s*\(\s*([-+]?[\d.eE+-]+)\s*,\s*['\"]([^'\"]+)['\"]"
        m = re.search(pat, arr_block)
        if m:
            return float(m.group(1)), m.group(2)
        return None

    def find_scalar(key):
        pat = rf"\b{key}\s*=\s*([-+]?[\d.eE+-]+)"
        m = re.search(pat, arr_block)
        return float(m.group(1)) if m else None

    kinetics["A"]    = find_tuple("A")
    kinetics["n"]    = find_scalar("n")
    kinetics["Ea"]   = find_tuple("Ea")
    kinetics["T0"]   = find_tuple("T0")
    kinetics["Tmin"] = find_tuple("Tmin")
    kinetics["Tmax"] = find_tuple("Tmax")
    m_comment = re.search(r"comment\s*=\s*['\"](.*?)['\"]", arr_block, re.DOTALL)
    if m_comment:
        comment = m_comment.group(1).strip()
        kinetics["comment"] = comment
        # Parse uncertainties and fit metadata from the comment string.
        # Format: "Fitted to 50 data points; dA = *|/ 1.48466, dn = +|- 0.0514738, dEa = +|- 0.294364 kJ/mol"
        m_npts = re.search(r'Fitted to (\d+) data points', comment)
        if m_npts:
            kinetics['n_data_points'] = int(m_npts.group(1))
        m_da = re.search(r'dA\s*=\s*\*\|/\s*([\d.eE+-]+)', comment)
        if m_da:
            kinetics['dA'] = float(m_da.group(1))
        m_dn = re.search(r'dn\s*=\s*\+\|-\s*([\d.eE+-]+)', comment)
        if m_dn:
            kinetics['dn'] = float(m_dn.group(1))
        m_dea = re.search(r'dEa\s*=\s*\+\|-\s*([\d.eE+-]+)\s*(kJ/mol)?', comment)
        if m_dea:
            kinetics['dEa'] = float(m_dea.group(1))
            kinetics['dEa_units'] = m_dea.group(2) or 'kJ/mol'
    mark_ts_validation_in_kinetics(reaction=reaction, kinetics=kinetics)
    # Stamp the tunneling method here, where we know these specific A/n/Ea came
    # out of the Arkane run ARC rendered ARKANE_TUNNELING_METHOD into. Callers
    # that default this from the template constant instead would also stamp
    # kinetics restored from a restart file, supplied in the input YAML, or
    # produced by a future non-Arkane StatmechAdapter, none of which carry the
    # correction.
    kinetics['tunneling'] = ARKANE_TUNNELING_METHOD
    reaction.kinetics = kinetics


def mark_ts_validation_in_kinetics(reaction, kinetics: dict) -> None:
    """
    Stamp the TS validation verdict onto a parsed kinetics dictionary.

    Adds a ``ts_validation`` key and appends the marker to the Arrhenius ``comment``. The rate
    coefficient values are not modified. A TS for which the IRC check was not performed
    (``None``) or was passed (``True``) leaves ``kinetics`` untouched.

    Args:
        reaction: The reaction object the kinetics were computed for.
        kinetics (dict): The parsed Arrhenius kinetics dictionary, modified in place.
    """
    ts_species = getattr(reaction, 'ts_species', None)
    marker = get_ts_validation_comment(ts_species)
    if marker is None:
        return
    kinetics['ts_validation'] = marker
    comment = kinetics.get('comment', None) or ''
    kinetics['comment'] = f'{comment}\n{marker}' if comment else marker
    logger.error(f'Computed a rate coefficient for reaction {reaction.label} although its TS '
                 f'{ts_species.label} failed the IRC check. {marker}\n'
                 f'TS checks: {ts_species.ts_checks}')


def _parse_conformer_statmech(species, content: str) -> None:
    """
    Parse external_symmetry and optical_isomers from the Arkane conformer block.

    These live inside the conformer's modes list, e.g.::

        NonlinearRotor(symmetry=2, ...)
        optical_isomers = 1,
    """
    block = _extract_conformer_block(species.label, content)
    if block is None:
        return
    oi_match = re.search(r'optical_isomers\s*=\s*(\d+)', block)
    if oi_match:
        adopt_arkane_statmech_value(species, 'optical_isomers', int(oi_match.group(1)), source="Arkane's output")
    sym_match = re.search(r'(?:NonlinearRotor|LinearRotor)\s*\(.*?symmetry\s*=\s*(\d+)', block, re.DOTALL)
    if sym_match:
        adopt_arkane_statmech_value(species, 'external_symmetry', int(sym_match.group(1)), source="Arkane's output")


def _extract_conformer_block(label: str, content: str) -> str | None:
    """
    Return the full ``conformer(...)`` block for a label from Arkane's output.

    Uses balanced-paren matching from the block's start rather than a regex: the block contains
    nested parentheses, so a lazy `.*?)` stops at the first inner one.
    """
    start_pattern = rf"conformer\(\s*label\s*=\s*['\"]{re.escape(label)}['\"]"
    m_start = re.search(start_pattern, content, re.DOTALL)
    if not m_start:
        return None
    idx = m_start.start() + len('conformer(')
    depth = 1
    while idx < len(content) and depth > 0:
        if content[idx] == '(':
            depth += 1
        elif content[idx] == ')':
            depth -= 1
        idx += 1
    if depth != 0:
        return None
    return content[m_start.start():idx]


# A harmonic oscillator's partition function, 1/(1 - exp(-h*nu/kT)), diverges as nu -> 0.
# Real vibrations of a bound species are tens of cm^-1 or more, so a mode below this is an artifact.
MIN_PHYSICAL_FREQ = 5.0  # cm^-1
DISCARDED_KINETICS_NOTE = 'Rate coefficient discarded:'


def find_unphysical_frequencies(label: str, content: str) -> list[float]:
    """
    Return the near-zero or ``nan`` vibrational frequencies in a species' Arkane conformer block.

    Arkane re-derives the frequencies from the projected Hessian whenever rotors are present, keeping
    the ``n_vib`` largest eigenvalues (``np.sqrt(eig[-n_vib:])``). A TS with a second, small imaginary
    mode then retains a residual ~0 eigenvalue as a vibration, or ``nan`` when it is slightly negative.
    Hence this reads Arkane's output rather than the frequencies ARC passed in.

    Args:
        label (str): The species label whose conformer block to inspect.
        content (str): The contents of Arkane's ``output.py``.

    Returns:
        list[float]: The offending frequencies in cm^-1; empty when the conformer is sound.
    """
    block = _extract_conformer_block(label, content)
    if block is None:
        return list()
    unphysical = list()
    for freq_list in re.findall(r'HarmonicOscillator\s*\(\s*frequencies\s*=\s*\(\s*\[([^\]]*)\]',
                                block, re.DOTALL):
        for token in freq_list.split(','):
            token = token.strip()
            if not is_str_float(token):
                continue
            freq = float(token)
            if math.isnan(freq) or abs(freq) < MIN_PHYSICAL_FREQ:
                unphysical.append(freq)
    return unphysical


def parse_e0(label: str, content: str) -> float | None:
    """Parse E0 value for a species."""
    pattern = rf"conformer\(\s*label\s*=\s*['\"]{re.escape(label)}['\"].*?E0\s*=\s*\(([^)]*)\)"
    match = re.search(pattern, content, re.DOTALL)
    if not match:
        return None

    e0_block = match.group(1)
    value_match = re.search(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?).*?['\"]kJ/mol['\"]", e0_block, re.DOTALL)
    return float(value_match.group(1)) if value_match else None


def parse_thermo_block(block: str) -> dict:
    """Parse thermo data block into dictionary, including full ThermoData."""
    thermo_data = {}

    # Parse H298 and S298
    h298_match = re.search(r"H298\s*=\s*\(\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?).*?['\"]kJ/mol['\"]", block,
                           re.DOTALL)
    s298_match = re.search(r"S298\s*=\s*\(\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?).*?['\"]J/\(mol\*K\)['\"]", block,
                           re.DOTALL)

    if h298_match:
        thermo_data['H298'] = float(h298_match.group(1))
    if s298_match:
        thermo_data['S298'] = float(s298_match.group(1))

    # Parse full thermo data
    thermo_data['thermo_data'] = parse_thermo_data_block(block)
    return thermo_data


def parse_thermo_data_block(block: str) -> dict:
    """
    Parse a ThermoData block from Arkane output.

    Args:
        block (str): The ThermoData block content of the species.

    Returns:
        dict: Parsed ThermoData parameters.
    """
    thermo_data = {}
    patterns = {'Tdata': r"Tdata\s*=\s*\((\[.*?\]),\s*['\"]([^'\"]+)['\"]\)",
                'Cpdata': r"Cpdata\s*=\s*\((\[.*?\]),\s*['\"]([^'\"]+)['\"]\)",
                'H298': r"H298\s*=\s*\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?),\s*['\"]([^'\"]+)['\"]\)",
                'S298': r"S298\s*=\s*\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?),\s*['\"]([^'\"]+)['\"]\)",
                'Tmin': r"Tmin\s*=\s*\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?),\s*['\"]([^'\"]+)['\"]\)",
                'Tmax': r"Tmax\s*=\s*\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?),\s*['\"]([^'\"]+)['\"]\)",
                'Cp0': r"Cp0\s*=\s*\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?),\s*['\"]([^'\"]+)['\"]\)",
                'CpInf': r"CpInf\s*=\s*\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?),\s*['\"]([^'\"]+)['\"]\)"}
    for key, pattern in patterns.items():
        match = re.search(pattern, block, re.DOTALL)
        if match:
            value_str, unit = match.groups()
            if key in ['Tdata', 'Cpdata']:  # Handle list values
                try:
                    value = eval(value_str, {'__builtins__': None}, {})
                except (ValueError, SyntaxError, TypeError, NameError):
                    value = value_str
            else:  # Handle scalar values
                try:
                    value = float(value_str)
                except (ValueError, TypeError):
                    value = value_str
            thermo_data[key] = value
    return thermo_data


register_statmech_adapter('arkane', ArkaneAdapter)
