"""
An adapter for executing Arkane.
"""

import hashlib
import math
import os
import re
import shutil
from abc import ABC
from typing import TYPE_CHECKING

import numpy as np
from mako.template import Template

import arc.plotter as plotter
from arc.checks.common import get_imaginary_freqs, get_ts_validation_comment
from arc.common import (ARC_PATH,
                        R,
                        calculate_arrhenius_rate_coefficient,
                        get_logger,
                        get_temperature_tuple,
                        is_str_float,
                        normalize_name as _normalize_name,
                        read_yaml_file,
                        )
from arc.exceptions import AtomTypeError, InputError
from arc.imports import incore_commands, settings
from arc.molecule.converter import to_rdkit_mol
from arc.molecule.molecule import Molecule
from arc.molecule.resonance import generate_resonance_structures_safely
from arc.parser.adapters.qchem import QCHEM_HESSIAN_COLUMNS, QChemParser
from arc.parser.parser import determine_ess, parse_1d_scan_energies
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

ARKANE_ONE_DIMENSIONAL_ROTOR_MODES = ('HinderedRotor', 'FreeRotor')
ARKANE_MULTI_DIMENSIONAL_ROTOR_MODES = ('HinderedRotor2D', 'HinderedRotorClassicalND')
ARKANE_UNKNOWN_ROTOR_MODE = 'Mode'
ARKANE_KINETICS_STATEMENT_REGEX = re.compile(r"kinetics\(\s*label\s*=")
ARKANE_REVERSE_RATE_REGEX = re.compile(r"^#\s*k_rev \(TST\+T\)\s*=", re.MULTILINE)
ARKANE_ROTOR_MODE_REGEX = re.compile(
    rf"\b({'|'.join(ARKANE_ONE_DIMENSIONAL_ROTOR_MODES + ARKANE_MULTI_DIMENSIONAL_ROTOR_MODES)}"
    rf"|{ARKANE_UNKNOWN_ROTOR_MODE})\(")

ARKANE_STANDARD_STATE_PRESSURE_PA = 101325.0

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

MAX_ARRHENIUS_FIT_FACTOR = 2.0
MIN_ARRHENIUS_FIT_POINTS = 10
ARKANE_KINETICS_LABEL_REGEX = re.compile(r"""^kinetics\(\s*label\s*=\s*(['"])(?P<label>.*?)\1,""", re.MULTILINE)
ARKANE_FORWARD_RATES_REGEX = re.compile(r'^#\s+Temp\.\s+k \(TST\)\s+Tunneling\s+k \(TST\+T\)\s+Units\s*\n'
                                        r'#\s+=[= ]*\n'
                                        r'(?P<rows>(?:#\s+[^\s=].*\n)+)', re.MULTILINE)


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

% if bonds:
bonds = ${bonds}

% endif
% for line in fallback_lines:
# Harmonic fallback: ${line}
% endfor
%if use_hindered_rotors:
rotors = [
% for rotor in rotors:
    HinderedRotor(
        scanLog=${rotor['scan_log']},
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

    Attributes:
        use_aec (bool | None): The ``useAtomCorrections`` value of the last Arkane input this adapter rendered,
                               recorded onto the thermo that run produces. ``None`` until an input is rendered.
        use_bac (bool | None): The ``useBondCorrections`` value of the last Arkane input this adapter rendered.
                               ``None`` until an input is rendered.
        aec_yml_sha256 (str | None): The SHA-256 of ARC's ``data/AEC.yml`` that the last Arkane input this adapter
                                     rendered took its ``atomEnergies`` from, recorded onto the E0 that run produces.
                                     ``None`` until an input is rendered, and when the last one did not use it.
        aec_yml_sha256s (set[str]): The SHA-256 digests of ARC's ``data/AEC.yml`` recorded each time this adapter
                                    rendered ``atomEnergies`` from it. Empty when it never did.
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
        self.T_min = get_temperature_tuple(T_min, name='T_min')
        self.T_max = get_temperature_tuple(T_max, name='T_max')
        self.T_count = T_count
        self.use_aec = None
        self.use_bac = None
        self.aec_yml_sha256 = None
        self.aec_yml_sha256s = set()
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

        Args:
            e0_only (bool, optional): Whether to only run statmech (w/o thermo) to compute E0.
            skip_rotors (bool, optional): Whether to skip internal rotor consideration. Default: ``False``.
        """
        statmech_dir = create_statmech_dir(calcs_directory=self.calcs_directory,
                                           subdir='thermo',
                                           delete_existing_subdir=True)
        self.generate_arkane_input(statmech_dir=statmech_dir, skip_rotors=skip_rotors, e0_only=e0_only)
        self.generate_species_files(statmech_dir, skip_rotors, check_compute_thermo=not e0_only)
        if not run_arkane(statmech_dir):
            # No output.py was produced — parsing would either error or
            # silently miss data. Skip cleanly; matches the kinetics
            # caller's gate.
            return
        self.parse_arkane_thermo_output(statmech_dir, e0_only=e0_only)

    def compute_high_p_rate_coefficient(self,
                                        skip_rotors: bool = False,
                                        estimate_dh_rxn: bool = False,
                                        require_ts_convergence: bool = True,
                                        verbose: bool = False,
                                        ) -> None:
        """
        Generate a high pressure rate coefficient for a reaction.
        Populates the reaction.kinetics attribute.

        Args:
            skip_rotors (bool, optional): Whether to skip internal rotor consideration. Default: ``False``.
            estimate_dh_rxn (bool, optional): Whether to estimate DH reaction instead of computing it. Default: ``False``.
                                              Useful for checking that the reaction could in principle be computed even
                                              when thermodynamic properties of reactants and products were still not computed.
            require_ts_convergence (bool, optional): Whether to attempt computing a rate only for converged TS species.
            verbose (bool, optional): Whether to log messages.
        """
        self.filter_out_unconverged_reactions(require_ts_convergence=require_ts_convergence)
        statmech_dir = create_statmech_dir(calcs_directory=self.calcs_directory,
                                           subdir='kinetics',
                                           delete_existing_subdir=True)
        self.generate_arkane_input(statmech_dir=statmech_dir, skip_rotors=skip_rotors)
        self.generate_species_files(statmech_dir, skip_rotors, check_compute_thermo=False)
        self.generate_ts_files(statmech_dir, skip_rotors)
        if run_arkane(statmech_dir):
            self.parse_arkane_kinetics_output(statmech_dir)
        if not any(reaction.kinetics for reaction in self.reactions):
            return
        for reaction in self.reactions:
            plotter.log_kinetics(reaction.ts_species.label, path=statmech_dir)
            ts_validation = get_ts_validation_comment(reaction.ts_species)
            if ts_validation is not None:
                logger.error(f'The above rate coefficient of reaction {reaction.label} is not validated. '
                             f'{ts_validation}')
            clean_output_directory(species_path=os.path.join(self.output_directory, 'rxns', reaction.ts_species.label),
                                   is_ts=True)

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

        aec_yml_path = os.path.join(ARC_PATH, 'data', 'AEC.yml')
        aec_dict = read_yaml_file(aec_yml_path)
        aec_yml_key = _match_aec_yml_key(self.sp_level, aec_dict)
        atom_energies = f'\natomEnergies = {aec_dict[aec_yml_key]}' if aec_yml_key is not None else ''
        self.aec_yml_sha256 = get_file_sha256(aec_yml_path) if aec_yml_key is not None else None
        if self.aec_yml_sha256 is not None:
            self.aec_yml_sha256s.add(self.aec_yml_sha256)

        self.use_aec = bool(model_chemistry or atom_energies)
        self.use_bac = self.bac_type is not None and self.use_aec
        if not self.use_aec:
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
            use_aec=self.use_aec,
            use_bac=self.use_bac,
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
        rotors = [dict(rotor, scan_log=get_arkane_scan_log(species=species,
                                                          rotor_index=rotor_index,
                                                          rotor=rotor,
                                                          directory=species_dir))
                  for rotor_index, rotor in species.rotors_dict.items() if rotor['success']] \
            if species.rotors_dict else list()
        use_rotors = not skip_rotors and bool(rotors)
        freq_path = self.output_dict[species.label]['paths']['freq'] or self.output_dict[species.label]['paths']['sp']
        if use_rotors:
            freq_path = get_arkane_freq_log(path=freq_path, label=species.label, directory=species_dir)
        fallback = get_harmonic_fallback_torsions(species, skip_rotors=skip_rotors)
        if fallback and not skip_rotors:
            logger.info(format_harmonic_fallback_message(species.label, fallback))
        optical_isomers = get_optical_isomers(species, rotors=rotors if use_rotors else list(), reaction=reaction,
                                              fallback=fallback)
        content = Template(species_input_template).render(
            linear=species.is_linear,
            spin_multiplicity=species.multiplicity,
            sp_path=self.output_dict[species.label]['paths']['composite'] or self.output_dict[species.label]['paths']['sp'],
            freq_path=freq_path,
            optical_isomers=optical_isomers,
            optical_isomers_cause=species.optical_isomers_cause,
            use_hindered_rotors=use_rotors,
            rotors=rotors,
            fallback_lines=[describe_harmonic_fallback_torsion(entry, with_scan=True) for entry in fallback],
            external_symmetry=None if 'external_symmetry' in species.statmech_derived else species.external_symmetry,
            bonds=dict(species.bond_corrections or dict()),
        )
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)

    def parse_arkane_thermo_output(self, statmech_dir: str, e0_only: bool = False) -> None:
        """
        Parse Arkane thermodynamic output and assign results to species.

        The thermo of a species whose conformer carries an unphysical vibrational frequency is discarded,
        except on an ``e0_only`` pass, which computes no thermo.

        Args:
            statmech_dir (str): The statmech directory that holds Arkane's ``output.py``.
            e0_only (bool, optional): Whether the Arkane run computed only E0.
        """
        output_path = os.path.join(statmech_dir, 'output.py')
        if not os.path.isfile(output_path):
            logger.error(f'Missing Arkane output: {output_path}')
            return
        with open(output_path, 'r', encoding='utf-8') as f:
            output_content = f.read()
        thermo_parsed_from_output = set()
        for species in self.species:
            if parse_species_thermo(species, output_content, use_aec=self.use_aec, use_bac=self.use_bac,
                                    aec_yml_sha256=self.aec_yml_sha256):
                thermo_parsed_from_output.add(species.label)
            clean_output_directory(os.path.join(self.output_directory, 'Species', species.label))
        discarded_labels = set() if e0_only else self._discard_thermo_on_unphysical_frequencies(output_content)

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
            valid_labels = [lbl for lbl in content if lbl in self.species_dict and lbl not in discarded_labels]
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
                    if spc.yml_path:
                        spc.thermo.atom_corrections_applied = None
                        spc.thermo.bond_corrections_applied = None
                        spc.thermo.atom_corrections_level = None
                    else:
                        spc.thermo.atom_corrections_applied = self.use_aec
                        spc.thermo.bond_corrections_applied = self.use_bac
                        spc.thermo.atom_corrections_level = self.sp_level if self.use_aec else None

                    line = (
                        f"   {lbl:<{label_width}}  "
                        f"{spc.thermo.H298:>{h_width}.2f}  "
                        f"{spc.thermo.S298:>{s_width}.2f}"
                    )
                    logger.info(line)

        pressure_pa = get_standard_state_pressure(content)
        for species in self.species:
            if species.thermo is not None and species.thermo.H298 is not None:
                if pressure_pa is None and species.label in thermo_parsed_from_output:
                    species.thermo.standard_state_pressure_pa = ARKANE_STANDARD_STATE_PRESSURE_PA
                else:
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
            parse_reaction_kinetics(rxn, output_content, use_aec=self.use_aec, use_bac=self.use_bac,
                                    aec_yml_sha256=self.aec_yml_sha256)
            self._reject_kinetics_on_unphysical_frequencies(rxn, output_content)
            self._flag_kinetics_on_uncovered_imaginary_modes(rxn, output_content)
            warn_on_poor_arrhenius_fit(rxn, output_content)

        # Parse conformer statmech (external_symmetry, optical_isomers) for all
        # species involved in the kinetics — the thermo path handles this via
        # parse_species_thermo, but kinetics-only runs skip thermo entirely.
        for species in self.species:
            _parse_conformer_statmech(species, output_content)
        for rxn in self.reactions:
            _parse_conformer_statmech(rxn.ts_species, output_content)

    def _discard_thermo_on_unphysical_frequencies(self, output_content: str) -> set[str]:
        """
        Discard the thermo of every species whose conformer carries an unphysical vibrational frequency,
        and record the reason in the species' ``long_thermo_description``.

        Args:
            output_content (str): The contents of Arkane's ``output.py``.

        Returns:
            set[str]: The labels of the species whose thermo was discarded.
        """
        offenders = get_unphysical_frequencies([species.label for species in self.species], output_content)
        for species in self.species:
            note = None
            if species.label in offenders:
                detail = describe_unphysical_frequencies({species.label: offenders[species.label]})
                logger.error(f'Discarding the computed thermo of {species.label}: unphysical vibrational '
                             f'frequencies ({detail}). '
                             f'{explain_unphysical_frequencies({species.label: offenders[species.label]})}')
                species.thermo = ThermoData()
                note = f'{DISCARDED_THERMO_NOTE} unphysical vibrational frequencies ({detail}).'
            species.long_thermo_description = replace_discard_note(description=species.long_thermo_description,
                                                                   prefix=DISCARDED_THERMO_NOTE,
                                                                   note=note)
        return set(offenders)

    @staticmethod
    def _reject_kinetics_on_unphysical_frequencies(rxn: 'ARCReaction', output_content: str) -> None:
        """
        Discard a rate coefficient computed from a reactant, product or TS conformer carrying an
        unphysical vibrational frequency, and record the reason in the reaction's ``long_kinetic_description``.

        Args:
            rxn (ARCReaction): The reaction whose kinetics were just parsed.
            output_content (str): The contents of Arkane's ``output.py``.
        """
        ts_label = rxn.ts_species.label if rxn.ts_species is not None else None
        offenders = dict()
        if rxn.kinetics is not None:
            labels = [spc.label for spc in rxn.r_species + rxn.p_species]
            if ts_label is not None:
                labels.append(ts_label)
            offenders = get_unphysical_frequencies(labels, output_content)
        note = None
        if offenders:
            detail = describe_unphysical_frequencies(offenders)
            logger.error(f'Discarding the computed rate coefficient for {rxn.label}: unphysical vibrational '
                         f'frequencies ({detail}). {explain_unphysical_frequencies(offenders, ts_label=ts_label)}')
            rxn.kinetics = None
            note = f'{DISCARDED_KINETICS_NOTE} unphysical vibrational frequencies ({detail}).'
        rxn.long_kinetic_description = replace_discard_note(description=rxn.long_kinetic_description,
                                                            prefix=DISCARDED_KINETICS_NOTE,
                                                            note=note)

    @staticmethod
    def _flag_kinetics_on_uncovered_imaginary_modes(rxn: 'ARCReaction', output_content: str) -> None:
        """
        Flag a kept rate coefficient whose TS has additional imaginary modes that no internal rotor covers,
        and record the flag in the reaction's ``long_kinetic_description``. The rate coefficient is kept.

        The additional modes are the imaginary frequencies of the TS beyond its most negative one, as ARC's freq
        check recorded them. They count as covered when Arkane's TS conformer has an internal rotor
        (``HinderedRotor`` or ``FreeRotor``): Arkane then derives the vibrations from the Hessian with the rotors
        projected out, and an additional mode that no rotor accounts for remains as a near-zero or ``nan``
        vibration, which discards the rate coefficient instead.

        Args:
            rxn (ARCReaction): The reaction whose kinetics were just parsed and checked.
            output_content (str): The contents of Arkane's ``output.py``.
        """
        note = None
        if rxn.kinetics is not None and rxn.ts_species is not None:
            extra_freqs = get_additional_imaginary_frequencies(rxn.ts_species)
            ts_label = rxn.ts_species.label
            if extra_freqs and not has_internal_rotor(ts_label, output_content):
                logger.warning(f'The rate coefficient of {rxn.label} is kept, but TS {ts_label} has additional '
                               f'imaginary frequencies {extra_freqs} cm^-1 that no hindered rotor covers, so '
                               f"Arkane's conformer of the TS omits them. The rate coefficient misses their "
                               f'partition function contribution and is likely underestimated. If a mode is a '
                               f'torsion, treat it as a hindered rotor with a rotor scan; otherwise check whether '
                               f'it is numerical noise.')
                note = f'{UNCOVERED_IMAGINARY_MODES_NOTE} TS {ts_label} has additional imaginary frequencies ' \
                       f'{extra_freqs} cm^-1 that no hindered rotor covers, so the rate coefficient misses their ' \
                       f'partition function contribution.'
        rxn.long_kinetic_description = replace_discard_note(description=rxn.long_kinetic_description,
                                                            prefix=UNCOVERED_IMAGINARY_MODES_NOTE,
                                                            note=note)


QCHEM_HESSIAN_TITLE = 'Hessian of the SCF Energy'


def get_arkane_freq_log(path: str,
                        label: str,
                        directory: str,
                        ) -> str:
    """
    Get the log that Arkane reads the geometry and the force constants of a species with hindered rotors from.

    Arkane reads the Cartesian Hessian of a Q-Chem log from the block below ``Hessian of the SCF Energy`` (or
    ``Final Hessian.``), which Q-Chem 6.1 does not print. For a Q-Chem log without such a block, whose Hessian ARC
    parses, return the path of a copy in ``directory`` with that block appended in the layout of Q-Chem 5, six
    columns per page, in hartree/bohr^2 to seven decimals. The block is written only if the geometry of the Hessian
    is the last orientation of the log, the one Arkane reads the geometry from. For any other log, return ``path``.

    Args:
        path (str): The path to the frequency log.
        label (str): The species label.
        directory (str): The directory to write the copy in.

    Returns:
        str: The path to the log for Arkane.
    """
    if not path or not os.path.isfile(path) or determine_ess(log_file_path=path, raise_error=False) != 'qchem':
        return path
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()
    if QCHEM_HESSIAN_TITLE in content or 'Final Hessian.' in content:
        return path
    parser = QChemParser(path)
    triangle = parser.parse_cartesian_hessian_lower_triangle()
    hessian_xyz = parser.parse_cartesian_hessian_geometry()[0]
    if triangle is None or hessian_xyz != parser.parse_geometry():
        logger.warning(f'The Q-Chem frequency log {path} of {label} holds no Cartesian Hessian in the frame of its '
                       f'geometry, so Arkane cannot project out the internal rotors of {label}. Run the frequency job '
                       f'with VIBMAN_PRINT 4.')
        return path
    dimension = 3 * len(hessian_xyz['symbols'])
    hessian = np.zeros((dimension, dimension))
    index = 0
    for i in range(dimension):
        for j in range(i + 1):
            hessian[i, j] = hessian[j, i] = triangle[index]
            index += 1
    block = [f' {QCHEM_HESSIAN_TITLE}']
    for first in range(0, dimension, QCHEM_HESSIAN_COLUMNS):
        columns = range(first, min(first + QCHEM_HESSIAN_COLUMNS, dimension))
        block.append(''.join(f'{column + 1:>12d}' for column in columns))
        for row in range(dimension):
            block.append(f'{row + 1:>5d}' + ''.join(f'{hessian[row, column]:>12.7f}' for column in columns))
    copy_path = os.path.join(directory, f'{label}_freq_hessian.out')
    with open(copy_path, 'w', encoding='utf-8') as f:
        f.write(content.rstrip('\n') + '\n\n' + '\n'.join(block) + '\n')
    return copy_path


def get_arkane_scan_log(species,
                        rotor_index: int,
                        rotor: dict,
                        directory: str,
                        ) -> str:
    """
    Get the Arkane input expression that points a hindered rotor at its scan.

    For a Q-Chem or an ORCA scan, write the scan that ARC parses from it as a ``ScanLog`` text file in ``directory``,
    and return the expression for that file. The parsed Q-Chem scan starts at the grid point nearest to the optimized
    conformer and ends at a copy of that point. The parsed ORCA scan keeps the point order of the log; Arkane does not
    read a scan from an ORCA log. For any other scan log, and for a scan that cannot be parsed, return the expression
    for the log itself.

    Args:
        species (ARCSpecies): The species the rotor belongs to.
        rotor_index (int): The index of the rotor in ``species.rotors_dict``.
        rotor (dict): The rotor dictionary.
        directory (str): The directory to write the ``ScanLog`` file in.

    Returns:
        str: ``Log('<scan log>')``, or ``ScanLog('<scan file>')`` for a Q-Chem or an ORCA scan.
    """
    scan_path = rotor['scan_path']
    ess = determine_ess(log_file_path=scan_path, raise_error=False) \
        if scan_path and os.path.isfile(scan_path) else None
    if ess == 'qchem':
        energies, angles = parse_1d_scan_energies(log_file_path=scan_path)
        if energies is not None and angles is not None and len(energies):
            scan_file = os.path.join(directory, f'{species.label}_rotor_{rotor_index}_scan.txt')
            plotter.save_rotor_text_file(angles=angles, energies=energies, path=scan_file)
            return f"ScanLog('{scan_file}')"
        logger.warning(f'Could not parse the Q-Chem scan {scan_path} of rotor {rotor_index} of {species.label}, '
                       f'giving Arkane the raw log, which starts at the first grid point.')
    elif ess == 'orca':
        try:
            energies, angles = parse_1d_scan_energies(log_file_path=scan_path)
        except ValueError as e:
            logger.warning(f'Could not parse the ORCA scan {scan_path} of rotor {rotor_index} of {species.label}, '
                           f'giving Arkane the raw log, which it cannot read a scan from: {e}')
        else:
            scan_file = os.path.join(directory, f'{species.label}_rotor_{rotor_index}_scan.txt')
            plotter.save_rotor_text_file(angles=angles, energies=energies, path=scan_file)
            return f"ScanLog('{scan_file}')"
    return f"Log('{scan_path}')"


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
    List every torsion of a species or TS that ARC does not hand to Arkane as a hindered rotor, with its cause.
    Arkane receives only the rotors whose ``success`` is truthy; each torsion listed here stays a harmonic mode.
    A rotor Arkane receives and drops is not listed.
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


def run_arkane(statmech_dir: str) -> bool:
    """
    Execute an Arkane calculation within statmech_dir that contains an 'input.py' file.

    Args:
        statmech_dir (str): The path to the statmech directory containing the 'input.py' file.
    """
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

    # The authoritative success signal is whether Arkane wrote
    # ``output.py``. Stderr content alone is unreliable — upstream tools
    # (OpenBabel, Arkane's ``git rev-parse`` provenance stamp, JAX/XLA's
    # TPU probe) emit lines that look like errors but don't represent
    # failure, and using stderr-non-empty as a gate caused us to discard
    # complete Arkane runs (see the kinetics caller, which bails on a
    # False return). The classification below is now advisory: if stderr
    # has lines that don't match a known-cosmetic pattern, we log them
    # at WARNING so they're visible without making them load-bearing.
    real_errors = _classify_arkane_stderr(std_err)
    output_file = os.path.join(statmech_dir, 'output.py')
    output_present = os.path.isfile(output_file)

    if real_errors and output_present:
        logger.warning(
            "Arkane emitted errors but still produced output.py (proceeding): %s",
            _summarize_arkane_stderr(real_errors),
        )
    elif real_errors and not output_present:
        # Genuine failure: stderr has real errors AND no output. Log the salient error (the full
        # traceback is preserved in the run directory's stderr.log if a deeper look is needed).
        logger.error("Arkane run failed: %s", _summarize_arkane_stderr(real_errors))

    if not output_present:
        logger.error(
            f'Arkane run finished but {output_file} was not created. '
            'Check stdout/stderr.'
        )
        return False

    logger.debug(f'Arkane run completed:\n{std_out}')
    return True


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


def get_file_sha256(path: str) -> str | None:
    """
    The SHA-256 of the bytes of the file at ``path``, which identifies a correction table. ``None`` when the file
    cannot be read.

    Args:
        path (str): The file path.
    """
    try:
        with open(path, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        logger.debug(f"Could not hash '{path}'", exc_info=True)
        return None


def get_qm_corrections_files(rmg_db_path: str | None = None) -> list[str]:
    """
    Return quantum corrections data.py paths from the RMG database.

    Args:
        rmg_db_path (str, optional): The RMG database path. Defaults to ``RMG_DB_PATH``.
    """
    rmg_db_path = rmg_db_path or RMG_DB_PATH
    candidates = [
        os.path.join(rmg_db_path, 'input', 'quantum_corrections', 'data.py'),
        os.path.join(rmg_db_path, 'quantum_corrections', 'data.py'),
    ]
    existing = [path for path in candidates if os.path.isfile(path)]
    if not existing:
        raise InputError(
            "Could not locate Arkane quantum corrections data.py. "
            f"Checked: {', '.join(candidates)}. "
            "Please set RMG_DB_PATH to a valid RMG database."
        )
    return existing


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


DISPERSION_SUFFIX_REGEX = re.compile(r'g?d[234](\(?bj\)?)?$')


def _canonical_dispersion(dispersion: str | None) -> str:
    """
    Return a dispersion correction in one canonical spelling, so that ``gd3bj``, ``D3(BJ)``, ``d3-bj`` and
    ``EmpiricalDispersion=GD3BJ`` all read ``d3bj``. Gaussian's ``g``-prefixed spellings (``gd2``, ``gd3``, ``gd3bj``)
    lose the prefix.

    Args:
        dispersion (str | None): The dispersion correction, as a method suffix or a ``Level.dispersion`` value.

    Returns:
        str: The canonical dispersion, ``''`` if there is none.
    """
    if not dispersion:
        return ''
    dispersion = dispersion.lower()
    for character in ('-', ' ', '(', ')'):
        dispersion = dispersion.replace(character, '')
    dispersion = dispersion.removeprefix('empiricaldispersion=')
    if dispersion in ('gd2', 'gd3', 'gd3bj'):
        dispersion = dispersion[1:]
    return dispersion


SEPARATELY_PARAMETRIZED_DISPERSION_BASES = ('b97', 'wb97x', 'wb97m')


def _effective_method(method: str | None, dispersion: str | None = None) -> tuple:
    """
    Split a method into the normalized base it is matched on and its refit year, with the dispersion correction
    folded into the base in a canonical spelling. The dispersion may be carried in the method string or passed
    separately (a ``Level.dispersion`` value), so ``b3lyp`` + ``gd3bj``, ``b3lyp-d3bj`` and ``b3lyp-d3(bj)`` all
    give ``b3lypd3bj``, while ``wb97xd`` and ``wb97xd3`` stay two methods.

    The dispersion suffix of a normalized method is matched by ``DISPERSION_SUFFIX_REGEX`` (e.g., the ``d3(bj)`` of
    ``b3lypd3(bj)``).

    ``SEPARATELY_PARAMETRIZED_DISPERSION_BASES`` lists the functionals whose dispersion-suffixed name is a separately
    parametrized functional, not the functional with an added dispersion correction: B97-D/B97-D3 (Grimme's refit of
    B97, Arkane's ``b97d3``), wB97X-D/wB97X-D3 (Chai & Head-Gordon; Lin et al., Arkane's ``wb97xd``/``wb97xd3``), and
    wB97M-D3(BJ) (Najibi & Goerigk, not in Arkane's database).

    For a functional in ``SEPARATELY_PARAMETRIZED_DISPERSION_BASES`` a dispersion correction given separately, or
    in Gaussian's ``g``-prefixed spelling of an added correction (``b97-gd3``), is not folded: B97 + D3 is not the
    B97-D3 functional. The base is then ``'<functional> + <dispersion>'``, which contains a space, so it never
    equals a method as written in an Arkane key other than one in that same added-correction spelling. The
    functional's own name (``b97-d3``, ``b97d3``, ``wb97xd3``) is still folded as for any method.

    Examples:
        ("B3LYP-D3(BJ)", None) -> ("b3lypd3bj", None)
        ("b3lyp", "gd3bj")     -> ("b3lypd3bj", None)
        ("b2plyp-gd3", None)   -> ("b2plypd3", None)
        ("b2plypd32023", None) -> ("b2plypd3", 2023)
        ("wb97xd", None)       -> ("wb97xd", None)
        ("b97-d3", None)       -> ("b97d3", None)
        ("b97", "gd3")         -> ("b97 + d3", None)
        ("wb97x-gd3", None)    -> ("wb97x + d3", None)

    Args:
        method (str | None): The method, as written in a level or an Arkane key.
        dispersion (str | None): A dispersion correction carried outside the method string.

    Returns:
        tuple: The normalized ``(base, year)``; ``(None, None)`` without a method.
    """
    method_norm = _normalize_name(method)
    if method_norm is None:
        return None, None
    base, year = _split_method_year(method_norm)
    added = ''
    suffix = DISPERSION_SUFFIX_REGEX.search(base)
    if suffix is not None:
        stem = base[:suffix.start()]
        if stem in SEPARATELY_PARAMETRIZED_DISPERSION_BASES and suffix.group().startswith('g'):
            base, added = stem, _canonical_dispersion(suffix.group())
        else:
            base = stem + _canonical_dispersion(suffix.group())
    if base in SEPARATELY_PARAMETRIZED_DISPERSION_BASES:
        added += _canonical_dispersion(dispersion)
    else:
        base += _canonical_dispersion(dispersion)
    return (f'{base} + {added}' if added else base), year


def _legacy_key_method(method: str | None) -> tuple:
    """
    Split a method into the normalized base and refit year without folding in a dispersion correction. Used for
    frequency keys (see ``_key_method``).

    Args:
        method (str | None): The method.

    Returns:
        tuple: The normalized ``(base, year)``; ``(None, None)`` without a method.
    """
    method_norm = _normalize_name(method)
    if method_norm is None:
        return None, None
    return _split_method_year(method_norm)


def _reads_level_fields(section_start: str) -> bool:
    """
    Whether matching in a data.py section reads a level's ``dispersion`` and ``solvation_method`` fields.

    The energy-correction sections (atom energies, PBAC, MBAC) do: those corrections belong to the exact model
    chemistry, and Arkane has none for a solvated level or for a dispersion variant it does not list. The frequency
    section does not: its keys are matched on the method and basis strings alone.

    Args:
        section_start (str): The start marker of the section.

    Returns:
        bool: Whether the level's dispersion and solvation fields are matched.
    """
    return section_start != FREQ_SECTION_START


def _key_method(method: str | None, dispersion: str | None, section_start: str) -> tuple:
    """
    Return the normalized ``(base, year)`` a method is matched on in a data.py section: with the dispersion folded
    in (``_effective_method``) for energy-correction sections, without it (``_legacy_key_method``) for frequencies.

    Args:
        method (str | None): The method.
        dispersion (str | None): A dispersion correction carried outside the method string.
        section_start (str): The start marker of the section.

    Returns:
        tuple: The normalized ``(base, year)``.
    """
    if _reads_level_fields(section_start):
        return _effective_method(method, dispersion)
    return _legacy_key_method(method)


def normalized_method_and_basis(level: 'Level') -> tuple:
    """
    Return a level's effective method and basis, normalized the way ARC matches levels against Arkane's database:
    case, hyphens and spaces are ignored, a trailing four-digit refit year is stripped from the method, and the
    dispersion correction is folded into the method (see ``_effective_method``).

    Args:
        level (Level): The level of theory.

    Returns:
        tuple: The normalized ``(method, basis)``.
    """
    return _effective_method(level.method, level.dispersion)[0], _normalize_name(level.basis)


def _no_match_note(level: 'Level') -> str:
    """
    Return why a level may have no Arkane energy corrections although its method and basis string does: a
    solvation method (Arkane has no energy corrections for solvated levels), or a separate dispersion field
    (matched as part of the method). ``''`` for a level with neither.

    Args:
        level (Level): The level of theory.

    Returns:
        str: The note, starting with a space, or ``''``.
    """
    if level.solvation_method is not None:
        return (f' The level has solvation method {level.solvation_method}, and Arkane has no energy corrections '
                f'for solvated levels.')
    if level.dispersion is not None:
        effective = _effective_method(level.method, level.dispersion)[0]
        if ' + ' in effective:
            return (f' The level adds a dispersion correction ({level.dispersion}) to {level.method}, whose '
                    f'dispersion-corrected variants are separately parametrized functionals, so it matches none of '
                    f'them.')
        return (f' The level\'s dispersion correction ({level.dispersion}) is matched as part of its method, '
                f'i.e., as {effective}.')
    return ''


def _startup_remedy_note(level: 'Level') -> str:
    """
    Return the remedies for a level that has no Arkane energy corrections because of its solvation method or
    dispersion field, for the startup AEC/BAC check. ``''`` for a level with neither.

    Args:
        level (Level): The level of theory.

    Returns:
        str: The note, starting with a space, or ``''``.
    """
    note = _no_match_note(level)
    if not note:
        return ''
    kind = 'gas-phase' if level.solvation_method is not None else 'non-dispersion'
    return (f'{note} To proceed, set compute_thermo to False, or set a {kind} arkane_level_of_theory that Arkane '
            f'has corrections for: ARC then warns that its atom energies are subtracted from energies at another '
            f'level, and H298 is not a formation enthalpy for these energies. An entry in data/AEC.yml does not '
            f'satisfy this check.')


def _match_aec_yml_key(level: 'Level', aec_dict: dict) -> str | None:
    """
    Return the key of ARC's ``data/AEC.yml`` whose atom energies belong to ``level``, ``None`` if there is none.

    A key is written as ``Level.simple()`` writes a level: ``method[/basis][ (year)]``. It is compared with the
    level as Arkane keys are, with the dispersion folded into the method (see ``_effective_method``). The entries
    are gas-phase, so a level with a solvation method matches none.

    Args:
        level (Level): The level of theory.
        aec_dict (dict): The ``data/AEC.yml`` content.

    Returns:
        str | None: The matching key.
    """
    if level is None or level.method is None or level.solvation_method is not None:
        return None
    if level.dispersion is None and level.simple() in aec_dict:
        return level.simple()
    base, method_year = _effective_method(level.method, level.dispersion)
    target = (base, _normalize_name(level.basis), level.year if level.year is not None else method_year)
    for key in aec_dict:
        match = re.fullmatch(r'(?P<method>[^/]+?)(?:/(?P<basis>.+?))?(?: \((?P<year>\d{4})\))?', str(key))
        if match is None:
            continue
        cand_base, cand_method_year = _effective_method(match['method'])
        cand_year = int(match['year']) if match['year'] is not None else cand_method_year
        if (cand_base, _normalize_name(match['basis']), cand_year) == target:
            return key
    return None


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
    In the energy-correction sections the method is matched with the dispersion folded in (see
    ``_effective_method``), and a solvated level, which Arkane has no entries for, has none; frequency keys are
    matched on the method and basis strings alone (see ``_reads_level_fields``).
    """
    if level is None or level.method is None:
        return []
    if level.solvation_method is not None and _reads_level_fields(section_start):
        return []

    target_base, _ = _key_method(level.method, level.dispersion, section_start)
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

        cand_base, cand_year = _key_method(cand_method, None, section_start)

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
    note = _no_match_note(level) if _reads_level_fields(section_start) else ''
    if level.year is not None:
        logger.warning(
            f"No Arkane {label} entry found for year {level.year} at {level.simple()}; "
            f"available years: {_format_years(years)}.{note}"
        )
    elif years:
        logger.warning(
            f"No Arkane {label} entry found for {level.simple()} without a year; "
            f"available years: {_format_years(years)}. "
            f"Specify a year to select a matching entry.{note}"
        )
    else:
        logger.warning(
            f"No Arkane {label} entry found for {level.simple()} in the RMG database.{note}"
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

    The level's dispersion correction is part of its method whether it is carried in the method string or in the
    separate ``dispersion`` field (see ``_effective_method``), so ``b3lyp`` with ``dispersion: gd3bj`` matches only
    a ``b3lypd3bj`` key, never a plain ``b3lyp`` one. A level with a ``solvation_method`` matches no key: Arkane's
    energy corrections are all gas-phase. Both rules apply to the energy-correction sections only; frequency keys
    are matched on the method and basis strings alone (see ``_reads_level_fields``).
    """
    if level is None or level.method is None:
        return None

    target_base, method_year = _key_method(level.method, level.dispersion, section_start)
    explicit_year = level.year
    if explicit_year is not None and method_year is not None and explicit_year != method_year:
        raise InputError(
            f"Conflicting year specifications for level '{level}': "
            f"explicit year={explicit_year}, method suffix year={method_year}. "
            "Please remove the year suffix from the method name or update the 'year' attribute to match."
        )
    if level.solvation_method is not None and _reads_level_fields(section_start):
        return None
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

        cand_base, cand_year = _key_method(cand_method, None, section_start)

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


MISSING_CORRECTIONS_ADVICE = ('\nUse an sp_level for which the RMG database has corrections for its software, '
                              'or state an arkane_level_of_theory that has them and corresponds to the sp_level, '
                              'or set compute_thermo to False.')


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
            raise ValueError(f'Arkane has no atom energy corrections (AEC) for {_level_to_str(sp_level)}.'
                             f'{_startup_remedy_note(sp_level) or MISSING_CORRECTIONS_ADVICE}')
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
        year_note += _startup_remedy_note(sp_level)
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
            raise ValueError(mssg if _startup_remedy_note(sp_level) else f'{mssg}{MISSING_CORRECTIONS_ADVICE}')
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


def _stamp_e0_corrections(species,
                          use_aec: bool | None,
                          use_bac: bool | None,
                          aec_yml_sha256: str | None = None,
                          ) -> None:
    """
    Record on a species the correction switches and the ``AEC.yml`` digest of the Arkane run that wrote its ``e0``.

    A species declared by an Arkane YAML is loaded as-is (``StatMechJob.load`` returns before applying any
    correction), so the switches and the digest of the run say nothing about its energy and it is stamped ``None``.

    Args:
        species (ARCSpecies): The species whose ``e0`` was just parsed.
        use_aec (bool | None): The ``useAtomCorrections`` value of the run, ``None`` if not known.
        use_bac (bool | None): The ``useBondCorrections`` value of the run, ``None`` if not known.
        aec_yml_sha256 (str | None): The SHA-256 of the ``data/AEC.yml`` the run rendered its atom energies from,
                                     ``None`` if it did not render them from it.
    """
    if species.yml_path:
        use_aec, use_bac, aec_yml_sha256 = None, None, None
    species.e0_atom_corrections_applied = use_aec
    species.e0_bond_corrections_applied = use_bac
    species.e0_aec_yml_sha256 = aec_yml_sha256


def parse_species_thermo(species,
                         output_content: str,
                         use_aec: bool | None = None,
                         use_bac: bool | None = None,
                         aec_yml_sha256: str | None = None,
                         ) -> bool:
    """
    Parse thermodynamic data for a single species.

    Args:
        species (ARCSpecies): The species to populate.
        output_content (str): The full Arkane output file content.
        use_aec (bool, optional): The ``useAtomCorrections`` value of the Arkane run that wrote the output.
        use_bac (bool, optional): The ``useBondCorrections`` value of the Arkane run that wrote the output.
        aec_yml_sha256 (str, optional): The SHA-256 of the ``data/AEC.yml`` the Arkane run that wrote the output
                                        rendered its atom energies from.

    Returns:
        bool: Whether the output holds a thermo block of the species, and it was parsed into ``species.thermo``.
    """
    e0 = parse_e0(species.label, output_content)
    if e0 is not None:
        species.e0 = e0
        _stamp_e0_corrections(species, use_aec, use_bac, aec_yml_sha256)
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
    return thermo_match is not None


def parse_reaction_kinetics(reaction,
                            output_content: str,
                            use_aec: bool | None = None,
                            use_bac: bool | None = None,
                            aec_yml_sha256: str | None = None,
                            ) -> None:
    """
    Parse Arrhenius kinetics data for a single reaction from Arkane output.

    Args:
        reaction: The reaction object (must have a .label attribute).
        output_content (str): The full Arkane output file content.
        use_aec (bool, optional): The ``useAtomCorrections`` value of the Arkane run that wrote the output.
        use_bac (bool, optional): The ``useBondCorrections`` value of the Arkane run that wrote the output.
        aec_yml_sha256 (str, optional): The SHA-256 of the ``data/AEC.yml`` the Arkane run that wrote the output
                                        rendered its atom energies from.

    Populates:
        reaction.kinetics (dict): A dictionary with Arrhenius parameters and units, the ``use_aec`` switch
            of the run as ``atom_corrections_applied``, and ``reverse_rate_computed`` from
            :func:`arkane_computed_reverse_rate`.
    """
    e0 = parse_e0(reaction.ts_species.label, output_content)
    if e0 is not None:
        reaction.ts_species.e0 = e0
        _stamp_e0_corrections(reaction.ts_species, use_aec, use_bac, aec_yml_sha256)
    label_pat = rf"kinetics\(\s*label\s*=\s*['\"]{re.escape(reaction.label)}['\"],"
    m_label = re.search(label_pat, output_content)
    if not m_label:
        logger.warning(f"Kinetics block not found for reaction: {reaction.label}")
        return

    arr_start = output_content.find("Arrhenius(", m_label.end())
    if arr_start == -1:
        logger.warning(f"'Arrhenius(' not found after label for reaction: {reaction.label}")
        return
    idx = arr_start + len("Arrhenius(")
    depth = 1

    while idx < len(output_content) and depth > 0:
        c = output_content[idx]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        idx += 1

    if depth != 0:
        logger.warning(f"Unbalanced parentheses in Arrhenius block for {reaction.label}")
        return

    arr_block = output_content[arr_start + len("Arrhenius(") : idx - 1]  # Extract the interior of Arrhenius( … )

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
    kinetics['reverse_rate_computed'] = arkane_computed_reverse_rate(output_content, m_label.start())
    yml_species = [reaction.ts_species] + list(reaction.r_species) + list(reaction.p_species)
    kinetics['atom_corrections_applied'] = None if any(spc.yml_path for spc in yml_species) else use_aec
    reaction.kinetics = kinetics


def arkane_computed_reverse_rate(output_content: str, kinetics_start: int) -> bool:
    """
    Whether the Arkane kinetics job whose ``kinetics(label=...)`` statement starts at ``kinetics_start`` computed the
    reverse rate coefficient.

    Arkane writes a reaction's output as one section that ends with its ``kinetics(label=...)`` statement; when the
    job computed the rate from transition state theory, the section holds the reverse rate coefficients fitted to
    Arrhenius expressions, as ``# k_rev (TST) = ...`` and ``# k_rev (TST+T) = ...`` lines. The section is the text
    from the preceding ``kinetics(label=`` statement, or from the start of the output, to ``kinetics_start``.

    Args:
        output_content (str): The full Arkane output file content.
        kinetics_start (int): The index in ``output_content`` at which the reaction's ``kinetics(`` statement starts.

    Returns:
        bool: ``True`` when the section holds a ``# k_rev (TST+T) =`` line, ``False`` when it does not.
    """
    section_start = 0
    for match in ARKANE_KINETICS_STATEMENT_REGEX.finditer(output_content, 0, kinetics_start):
        section_start = match.end()
    return ARKANE_REVERSE_RATE_REGEX.search(output_content, section_start, kinetics_start) is not None


def parse_arkane_forward_rates(label: str, output_content: str) -> tuple[list[tuple[float, float]], str | None]:
    """
    Parse the forward rate coefficients, tunneling included, that Arkane tabulated for a reaction.

    Arkane writes the table of a reaction between the ``kinetics()`` statement of the preceding reaction and the
    ``kinetics()`` statement of the reaction itself. Rows without a positive, finite rate coefficient, and rows
    with a zero tunneling factor (for which Arkane did not use transition state theory), are left out.

    Args:
        label (str): The reaction label.
        output_content (str): The full Arkane output file content.

    Returns:
        tuple[list[tuple[float, float]], str | None]:
            - The (temperature in K, rate coefficient) pairs, empty if no table could be read.
            - The units of the rate coefficients, ``None`` if no table could be read.
    """
    section_start = 0
    for statement in ARKANE_KINETICS_LABEL_REGEX.finditer(output_content):
        if statement.group('label') == label:
            break
        section_start = statement.end()
    else:
        return list(), None
    table = ARKANE_FORWARD_RATES_REGEX.search(output_content[section_start:statement.start()])
    if table is None:
        return list(), None
    rates, all_units = list(), set()
    for row in table.group('rows').splitlines():
        columns = row.split()
        if len(columns) != 7 or columns[2] != 'K' or not all(is_str_float(columns[i]) for i in (1, 4, 5)):
            return list(), None
        temperature, tunneling, rate = float(columns[1]), float(columns[4]), float(columns[5])
        if temperature > 0 and tunneling != 0 and math.isfinite(rate) and rate > 0:
            rates.append((temperature, rate))
            all_units.add(columns[6])
    if len(all_units) != 1:
        return list(), None
    return rates, all_units.pop()


def get_largest_arrhenius_fit_error(kinetics: dict,
                                    rates: list[tuple[float, float]],
                                    ) -> tuple[float, float] | None:
    """
    Find the temperature at which an Arrhenius expression differs most from given rate coefficients.

    Args:
        kinetics (dict): The Arrhenius parameters, as parsed by :func:`parse_reaction_kinetics`.
        rates (list[tuple[float, float]]): The (temperature in K, rate coefficient) pairs, in the units of ``A``.

    Returns:
        tuple[float, float] | None: The ratio of the expression to the rate coefficient, and the temperature in K.
                                    ``None`` if the expression cannot be evaluated at any of the temperatures.
    """
    A, n, Ea = kinetics['A'], kinetics['n'], kinetics['Ea']
    T0 = kinetics['T0'][0] if kinetics.get('T0') else 1.0
    ratios = list()
    for temperature, rate in rates:
        fitted_rate = float(calculate_arrhenius_rate_coefficient(A=A[0] / T0 ** n, n=n, Ea=Ea[0], T=temperature,
                                                                 Ea_units=Ea[1]))
        ratio = fitted_rate / rate
        if math.isfinite(ratio) and ratio > 0:
            ratios.append((ratio, temperature))
    return max(ratios, key=lambda entry: abs(math.log(entry[0])), default=None)


def find_t_min_for_arrhenius_fit(rates: list[tuple[float, float]]) -> tuple[int, float] | None:
    """
    Find the lowest T_min, in steps of 50 K, from which a three-parameter Arrhenius expression fits the given rate
    coefficients within a factor of ``MAX_ARRHENIUS_FIT_FACTOR``. The expression is fitted by linear least squares in
    ln(k), as Arkane does, to the rate coefficients at the temperatures above T_min and at the closest temperature
    that is not above it, so that the fit covers the whole range from T_min. At least half of the rate coefficients,
    and no fewer than ``MIN_ARRHENIUS_FIT_POINTS``, are kept.

    Args:
        rates (list[tuple[float, float]]): The (temperature in K, rate coefficient) pairs.

    Returns:
        tuple[int, float] | None: T_min in K, and the largest factor between that fit and the rate coefficients.
                                  ``None`` if there is no such T_min.
    """
    temperatures, ln_k = np.array([rate[0] for rate in rates]), np.log([rate[1] for rate in rates])
    for T_min in range(int(min(temperatures) // 50 + 1) * 50, int(max(temperatures)), 50):
        kept = temperatures >= max(temperatures[temperatures <= T_min])
        if kept.sum() < max(len(rates) / 2, MIN_ARRHENIUS_FIT_POINTS):
            break
        T = temperatures[kept]
        terms = np.column_stack((np.ones_like(T), np.log(T), -1 / (R * T)))
        parameters = np.linalg.lstsq(terms, ln_k[kept], rcond=None)[0]
        factor = float(np.exp(np.max(np.abs(terms @ parameters - ln_k[kept]))))
        if factor <= MAX_ARRHENIUS_FIT_FACTOR:
            return T_min, factor
    return None


def describe_poor_arrhenius_fit(label: str, kinetics: dict, output_content: str) -> str | None:
    """
    Describe how far an Arrhenius fit is from the forward rate coefficients that Arkane computed, if it is off by more
    than a factor of ``MAX_ARRHENIUS_FIT_FACTOR`` at any of the temperatures of the fit.

    Args:
        label (str): The reaction label.
        kinetics (dict): The Arrhenius parameters, as parsed by :func:`parse_reaction_kinetics`.
        output_content (str): The full Arkane output file content.

    Raises:
        ValueError: If the fit cannot be compared with the rate coefficients.

    Returns:
        str | None: The description, with the T_min that gives a good fit if there is one. ``None`` for a good fit.
    """
    rates, units = parse_arkane_forward_rates(label, output_content)
    if not rates:
        raise ValueError('could not read the rate coefficients from the Arkane output')
    if kinetics['A'][1] != units:
        raise ValueError(f'the A factor is in {kinetics["A"][1]}, the rate coefficients are in {units}')
    T_min = kinetics['Tmin'][0] if kinetics.get('Tmin') else min(rates)[0]
    T_max = kinetics['Tmax'][0] if kinetics.get('Tmax') else max(rates)[0]
    rates = [rate for rate in rates if T_min * (1 - 1e-4) <= rate[0] <= T_max * (1 + 1e-4)]
    largest_error = get_largest_arrhenius_fit_error(kinetics=kinetics, rates=rates)
    if largest_error is None:
        raise ValueError('could not evaluate the fit')
    ratio, temperature = largest_error
    factor = max(ratio, 1 / ratio)
    if factor <= MAX_ARRHENIUS_FIT_FACTOR:
        return None
    description = f'The Arrhenius fit of reaction {label} over {T_min:g}-{T_max:g} K is poor: compared to the rate ' \
                  f'coefficients that Arkane computed, it is up to {factor:.3g} times too ' \
                  f'{"high" if ratio > 1 else "low"} (at {temperature:g} K). '
    better_fit = find_t_min_for_arrhenius_fit(rates)
    if better_fit is None:
        return description + 'Consider a narrower temperature range (T_min, T_max).'
    return description + f'Consider raising T_min to {better_fit[0]} K: a fit over {better_fit[0]}-{T_max:g} K ' \
                         f'should be within a factor of about {better_fit[1]:.2g}.'


def warn_on_poor_arrhenius_fit(reaction: 'ARCReaction', output_content: str) -> None:
    """
    Log a warning if the Arrhenius fit of a reaction is far from the forward rate coefficients that Arkane computed.
    The kinetics of the reaction are not modified. A fit that cannot be checked gives a debug message.

    Args:
        reaction (ARCReaction): The reaction whose kinetics were parsed from ``output_content``.
        output_content (str): The full Arkane output file content.
    """
    if reaction.kinetics is None:
        return
    try:
        description = describe_poor_arrhenius_fit(reaction.label, reaction.kinetics, output_content)
    except (ArithmeticError, LookupError, TypeError, ValueError) as e:
        logger.debug(f'Did not check the Arrhenius fit of reaction {reaction.label}: {type(e).__name__}: {e}')
        return
    if description is not None:
        logger.warning(description)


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


MIN_PHYSICAL_FREQ = 5.0
DISCARDED_KINETICS_NOTE = 'Rate coefficient discarded:'
DISCARDED_THERMO_NOTE = 'Thermo discarded:'
UNCOVERED_IMAGINARY_MODES_NOTE = 'Rate coefficient likely underestimated:'


def find_unphysical_frequencies(label: str, content: str) -> list[float]:
    """
    Return the negative, near-zero or ``nan`` vibrational frequencies in a species' Arkane conformer block.

    A frequency is unphysical when it is ``nan`` or below ``MIN_PHYSICAL_FREQ`` (5 cm^-1), which includes every
    negative frequency. The frequencies are read from the ``HarmonicOscillator`` modes of the conformer block.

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
            if math.isnan(freq) or freq < MIN_PHYSICAL_FREQ:
                unphysical.append(freq)
    return unphysical


def get_arkane_treatment(rotor_modes: list[str] | None) -> str | None:
    """
    The statistical-mechanics treatment of an Arkane conformer, as a TCKDB ``StatmechTreatmentKind``.

    Args:
        rotor_modes (list[str], optional): The rotor modes of the conformer block, ``None`` if not parsed.

    Returns:
        str | None: ``None`` when the modes were not parsed, or when any rotor mode is of unknown kind (Arkane
            writes a multi-dimensional rotor as ``Mode(quantum=...)``). ``'rrho'`` when the conformer has no rotor
            mode, ``'rrho_1d'`` when every rotor mode is a ``HinderedRotor`` or ``FreeRotor``, ``'rrho_nd'`` when
            every one is a ``HinderedRotor2D`` or ``HinderedRotorClassicalND``, and ``'rrho_1d_nd'`` when both
            kinds are present.
    """
    if rotor_modes is None or ARKANE_UNKNOWN_ROTOR_MODE in rotor_modes:
        return None
    has_1d = any(mode in ARKANE_ONE_DIMENSIONAL_ROTOR_MODES for mode in rotor_modes)
    has_nd = any(mode in ARKANE_MULTI_DIMENSIONAL_ROTOR_MODES for mode in rotor_modes)
    if has_1d and has_nd:
        return 'rrho_1d_nd'
    if has_nd:
        return 'rrho_nd'
    return 'rrho_1d' if has_1d else 'rrho'


def _parse_conformer_statmech(species, content: str) -> None:
    """
    Parse external_symmetry, optical_isomers and the rotor modes from the Arkane conformer block.

    These live inside the conformer's modes list, e.g.::

        NonlinearRotor(symmetry=2, ...)
        optical_isomers = 1,

    The rotor modes Arkane kept (``HinderedRotor``, ``FreeRotor``, ``HinderedRotor2D``,
    ``HinderedRotorClassicalND``, and ``Mode``, which is how Arkane writes a multi-dimensional rotor, in order)
    are recorded as ``species.arkane_rotor_modes``. Arkane drops every
    rotor, and treats the species as a rigid rotor and harmonic oscillator, when the frequency log carries no
    force-constant matrix, so the list can be empty where ARC found rotors. A block without a ``modes`` list
    leaves ``arkane_rotor_modes`` as it was.
    """
    block = _extract_conformer_block(species.label, content)
    if block is None:
        return
    if re.search(r'\bmodes\s*=\s*\[', block):
        species.arkane_rotor_modes = ARKANE_ROTOR_MODE_REGEX.findall(block)
    oi_match = re.search(r'optical_isomers\s*=\s*(\d+)', block)
    if oi_match:
        adopt_arkane_statmech_value(species, 'optical_isomers', int(oi_match.group(1)), source="Arkane's output")
    sym_match = re.search(r'(?:NonlinearRotor|LinearRotor)\s*\(.*?symmetry\s*=\s*(\d+)', block, re.DOTALL)
    if sym_match:
        adopt_arkane_statmech_value(species, 'external_symmetry', int(sym_match.group(1)), source="Arkane's output")


def get_additional_imaginary_frequencies(ts_species: 'ARCSpecies') -> list[float]:
    """
    Return the imaginary frequencies of a TS beyond its most negative one, the reaction mode.

    Args:
        ts_species (ARCSpecies): The TS species.

    Returns:
        list[float]: The additional imaginary frequencies in cm^-1, most negative first; empty when there are none.
    """
    imaginary_freqs = get_imaginary_freqs(ts_species) or list()
    return imaginary_freqs[1:]


def has_internal_rotor(label: str, content: str) -> bool:
    """
    Return whether a conformer block in Arkane's output has an internal rotor, a ``HinderedRotor`` or ``FreeRotor``.

    Args:
        label (str): The label of the conformer.
        content (str): The contents of Arkane's ``output.py``.

    Returns:
        bool: Whether the conformer has an internal rotor; ``False`` when Arkane's output has no such conformer.
    """
    block = _extract_conformer_block(label, content)
    return block is not None and re.search(r'\b(?:HinderedRotor|FreeRotor)\s*\(', block) is not None


def get_unphysical_frequencies(labels: list[str], content: str) -> dict[str, list[float]]:
    """
    Return the unphysical vibrational frequencies of each conformer in Arkane's output that carries any.

    Args:
        labels (list[str]): The labels of the conformers to inspect.
        content (str): The contents of Arkane's ``output.py``.

    Returns:
        dict[str, list[float]]: The offending frequencies in cm^-1, keyed by the label of each offending conformer.
    """
    offenders = {label: find_unphysical_frequencies(label, content) for label in labels}
    return {label: freqs for label, freqs in offenders.items() if freqs}


def describe_unphysical_frequencies(offenders: dict[str, list[float]]) -> str:
    """
    Return the unphysical frequencies of each offending conformer as ``'label: [freqs] cm^-1'`` entries.

    Args:
        offenders (dict[str, list[float]]): The offending frequencies in cm^-1, keyed by conformer label.

    Returns:
        str: The entries, separated by ``'; '``.
    """
    return '; '.join(f'{label}: {freqs} cm^-1' for label, freqs in offenders.items())


def explain_unphysical_frequencies(offenders: dict[str, list[float]], ts_label: str | None = None) -> str:
    """
    Return the cause of the unphysical frequencies and how to treat them, one sentence per kind of offender.

    Args:
        offenders (dict[str, list[float]]): The offending frequencies in cm^-1, keyed by conformer label.
        ts_label (str, optional): The label of the TS conformer among the offenders, if any.

    Returns:
        str: The explanation.
    """
    sentences = list()
    if any(freq < 0 for freq in offenders.get(ts_label, list())):
        sentences.append(f'The negative frequency of {ts_label} is a second imaginary frequency of the TS that Arkane '
                         f'kept as a vibration (Q-Chem logs). The harmonic partition function of a conformer with '
                         f'negative frequencies is unphysical, and negative for an odd number of them; treat the '
                         f'mode as a hindered rotor via a rotor scan, or check whether it is numerical noise.')
    stable_negative = [label for label, freqs in offenders.items()
                       if label != ts_label and any(freq < 0 for freq in freqs)]
    if stable_negative:
        sentences.append(f'The negative frequency of {", ".join(stable_negative)} is an imaginary mode that Arkane '
                         f'kept as a vibration. The harmonic partition function of a conformer with negative '
                         f'frequencies is unphysical, and negative for an odd number of them.')
    if any(math.isnan(freq) or freq >= 0 for freqs in offenders.values() for freq in freqs):
        sentences.append('A near-zero or nan frequency gives a divergent harmonic partition function. This usually '
                         'means a small imaginary mode that Arkane kept as a vibration; treat that mode explicitly '
                         '(e.g., as a hindered or free rotor).')
    return ' '.join(sentences)


def get_discard_reason(description: str | None, prefix: str) -> str | None:
    """
    Return the reason of the discard note in a description, the text after ``prefix`` on the note's line.

    Args:
        description (str): The description, e.g., a species' ``long_thermo_description``.
        prefix (str): The prefix of the discard note line.

    Returns:
        str | None: The reason, or ``None`` when the description has no such note.
    """
    if not isinstance(description, str):
        return None
    for line in description.split('\n'):
        if line.startswith(prefix):
            return line[len(prefix):].strip() or None
    return None


def replace_discard_note(description: str | None, prefix: str, note: str | None) -> str:
    """
    Return a description without its lines that start with ``prefix``, with ``note`` appended on a line of its own.
    A description with no such line is returned unchanged, or as ``''`` if it is ``None``, when there is no note
    to append.

    Args:
        description (str): The description, e.g., a reaction's ``long_kinetic_description``.
        prefix (str): The prefix of the note lines to remove.
        note (str, optional): The note to append, if any.

    Returns:
        str: The updated description.
    """
    lines = (description or '').split('\n')
    kept_lines = [line for line in lines if not line.startswith(prefix)]
    if note is None and len(kept_lines) == len(lines):
        return description or ''
    description = '\n'.join(kept_lines).strip('\n')
    if note is None:
        return description
    return f'{description}\n{note}' if description else note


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
