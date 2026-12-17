"""
An adapter for executing Arkane.
"""

import math
import os
import re
import shutil
from abc import ABC
from typing import TYPE_CHECKING

from mako.template import Template

import arc.plotter as plotter
from arc.checks.common import get_ts_validation_comment
from arc.common import ARC_PATH, EA_UNIT_CONVERSION, get_logger, is_str_float, read_yaml_file
from arc.exceptions import AtomTypeError, InputError
from arc.imports import incore_commands, settings
from arc.molecule.molecule import Molecule
from arc.job.env_run import rmg_env_command
from arc.job.local import execute_command
from arc.parser.factory import ess_factory
from arc.parser.parser import determine_ess
from arc.statmech.adapter import StatmechAdapter, clear_thermo_not_computed, record_thermo_not_computed
from arc.statmech.factory import register_statmech_adapter

from arc.species.species import ThermoData, adopt_arkane_statmech_value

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

# Tunneling method ARC uses for every reaction kinetics fit. Single source
# of truth: the Arkane input template renders this constant, and output.yml
# / the TCKDB adapter both read it back so downstream consumers know which
# correction was applied.
ARKANE_TUNNELING_METHOD = 'Eckart'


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
%if optical_isomers is not None:
opticalIsomers = ${optical_isomers}
%endif

energy = Log('${sp_path}')
geometry = Log('${geo_path}')
frequencies = Log('${freq_path}')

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

        Thermo is requested for every species with ``compute_thermo`` set, unless ``e0_only`` is set or the
        adapter holds reactions. A requested species that was assigned no thermo from this run is logged as an
        error and recorded in its ``output_dict`` entry, together with the salient error line of Arkane's
        stderr when there is one, and its ``thermo`` is replaced by an empty ``ThermoData``, so no thermo
        from an earlier run remains on it. A requested species that was assigned thermo has any earlier such
        record removed.

        Args:
            e0_only (bool, optional): Whether to only run statmech (w/o thermo) to compute E0.
            skip_rotors (bool, optional): Whether to skip internal rotor consideration. Default: ``False``.
        """
        statmech_dir = create_statmech_dir(calcs_directory=self.calcs_directory,
                                           subdir='thermo',
                                           delete_existing_subdir=True)
        self.generate_arkane_input(statmech_dir=statmech_dir, skip_rotors=skip_rotors, e0_only=e0_only)
        self.generate_species_files(statmech_dir, skip_rotors, check_compute_thermo=not e0_only)
        _, stderr_line = _run_arkane(statmech_dir)
        labels_with_thermo = self.parse_arkane_thermo_output(statmech_dir)
        if e0_only or self.reactions:
            return
        reported = f'; Arkane reported: {stderr_line}' if stderr_line else ''
        for species in self.species:
            if not species.compute_thermo:
                continue
            if species.label in labels_with_thermo:
                clear_thermo_not_computed(output_dict=self.output_dict, label=species.label)
                continue
            logger.error(f'No thermo was read for species {species.label}{reported}')
            species.thermo = ThermoData()
            record_thermo_not_computed(output_dict=self.output_dict, label=species.label,
                                       reported_by='Arkane', reported_line=stderr_line)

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
        success = run_arkane(statmech_dir)
        if not success:
            return
        self.parse_arkane_kinetics_output(statmech_dir)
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
        Generate individual species input files.

        Args:
            statmech_dir (str): The path to the statmech directory.
            skip_rotors (bool): Whether to skip internal rotor consideration.
        """
        ts_dir = os.path.join(statmech_dir, 'TSs')
        os.makedirs(ts_dir, exist_ok=True)
        for ts in [rxn.ts_species for rxn in self.reactions]:
            if ts.yml_path:
                continue
            self.generate_species_file(ts, ts_dir, skip_rotors)

    def generate_species_file(self, species, species_dir: str, skip_rotors: bool) -> None:
        """
        Generate input file for a single species.

        The species' multiplicity is written under both ``spinMultiplicity`` and ``spin_multiplicity``,
        and is omitted when it is ``None``. ``externalSymmetry`` and ``opticalIsomers`` are written only
        for values the user gave.

        Args:
            species (ARCSpecies): The species object to generate the file for.
            species_dir (str): The directory to save the species file in.
            skip_rotors (bool): Whether to skip internal rotor consideration.
        """
        file_path = os.path.join(species_dir, f'{species.label}.py')
        species.arkane_file = file_path
        if os.path.isfile(file_path):
            os.remove(file_path)
        rotors = [rotor for rotor in species.rotors_dict.values() if rotor['success']] if species.rotors_dict else list()
        use_rotors = not skip_rotors and bool(rotors)
        paths = self.output_dict[species.label]['paths']
        freq_path = paths['freq'] or paths['sp']
        content = Template(species_input_template).render(
            linear=species.is_linear,
            spin_multiplicity=species.multiplicity,
            sp_path=paths['composite'] or paths['sp'],
            geo_path=get_geometry_log_path(freq_path=freq_path, geo_path=paths.get('geo')),
            freq_path=freq_path,
            use_hindered_rotors=use_rotors,
            rotors=rotors,
            external_symmetry=None if 'external_symmetry' in species.statmech_derived else species.external_symmetry,
            optical_isomers=None if 'optical_isomers' in species.statmech_derived else species.optical_isomers,
        )
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)

    def parse_arkane_thermo_output(self, statmech_dir: str) -> set[str]:
        """
        Parse Arkane thermodynamic output and assign results to species.

        Args:
            statmech_dir (str): The path to the statmech directory holding Arkane's ``output.py``.

        Returns:
            set[str]: The labels of the species that were assigned thermo from this output.
        """
        labels_with_thermo = set()
        output_path = os.path.join(statmech_dir, 'output.py')
        if not os.path.isfile(output_path):
            logger.error(f'Missing Arkane output: {output_path}')
            return labels_with_thermo
        with open(output_path, 'r', encoding='utf-8') as f:
            output_content = f.read()
        for species in self.species:
            if parse_species_thermo(species, output_content):
                labels_with_thermo.add(species.label)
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
                    labels_with_thermo.add(lbl)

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
        return labels_with_thermo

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


def run_arkane(statmech_dir: str) -> bool:
    """
    Execute an Arkane calculation within statmech_dir that contains an 'input.py' file.

    Args:
        statmech_dir (str): The path to the statmech directory containing the 'input.py' file.

    Returns:
        bool: Whether Arkane wrote a non-empty ``output.py``. See :func:`_run_arkane`.
    """
    return _run_arkane(statmech_dir)[0]


def _run_arkane(statmech_dir: str) -> tuple[bool, str]:
    """
    Execute an Arkane calculation within statmech_dir that contains an 'input.py' file.

    The run succeeds when Arkane wrote a non-empty ``output.py``, whatever its stderr holds; a missing or
    empty ``output.py`` is a failed run. Stderr lines that are not known cosmetic noise
    (see :func:`_classify_arkane_stderr`) are condensed by :func:`_summarize_arkane_stderr`, which is logged
    as an error when the run failed and as a warning otherwise; the full stderr is kept in the run
    directory's ``stderr.log``.

    Args:
        statmech_dir (str): The path to the statmech directory containing the 'input.py' file.

    Returns:
        tuple[bool, str]: Whether the run succeeded, and the salient error line of Arkane's stderr
                          (see :func:`_salient_arkane_stderr_line`), empty when stderr holds only cosmetic noise.
    """
    if not os.path.isdir(statmech_dir):
        logger.error(f'Cannot run Arkane in {statmech_dir} because it does not exist.')
        return False, ''
    input_file = os.path.join(statmech_dir, 'input.py')
    if not os.path.isfile(input_file):
        logger.error(f'Cannot run Arkane in {statmech_dir} because it does not contain an input.py file.')
        return False, ''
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

    real_errors = _classify_arkane_stderr(std_err)
    stderr_summary = _summarize_arkane_stderr(real_errors)
    stderr_line = _salient_arkane_stderr_line(real_errors)
    output_file = os.path.join(statmech_dir, 'output.py')
    output_present = os.path.isfile(output_file)
    output_written = output_present and os.path.getsize(output_file) > 0

    if real_errors and output_written:
        logger.warning("Arkane emitted errors but still produced output.py (proceeding): %s", stderr_summary)
    elif real_errors:
        logger.error("Arkane run failed: %s", stderr_summary)

    if not output_present:
        logger.error(
            f'Arkane run finished but {output_file} was not created. '
            'Check stdout/stderr.'
        )
        return False, stderr_line
    if not output_written:
        logger.error(f'Arkane run finished but {output_file} is empty. Check stdout/stderr.')
        return False, stderr_line

    logger.debug(f'Arkane run completed:\n{std_out}')
    return True, stderr_line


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
    success signal is whether Arkane produced a non-empty ``output.py``, not whether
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
    salient = _salient_arkane_stderr_line(real_errors)
    extra = len(real_errors) - 1
    return salient + (f' [+{extra} more stderr line(s)]' if extra > 0 else '')


def _salient_arkane_stderr_line(real_errors: list[str]) -> str:
    """
    Return the salient line of classified Arkane stderr.

    This is the last Python exception line (e.g. ``ValueError: ...``), and the last line when there is none.
    The conda wrapper's own ``ERROR conda.cli...`` line does not count as an exception line.

    Args:
        real_errors (list[str]): The stderr lines that are not known cosmetic noise.

    Returns:
        str: The salient line, empty when ``real_errors`` is empty.
    """
    if not real_errors:
        return ''
    exception_lines = [ln for ln in real_errors
                       if re.match(r'^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception):', ln)]
    return exception_lines[-1] if exception_lines else real_errors[-1]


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


def get_geometry_log_path(freq_path: str, geo_path: str | None) -> str:
    """
    Get the log an Arkane species file reads the species geometry from.

    This is ``geo_path`` when both logs are xTB outputs, the frequency log carries no geometry block
    (an ``xtb --hess`` output), a geometry parses from ``geo_path`` and no frequencies parse from it.
    In every other case it is the frequency log.

    Args:
        freq_path (str): The path to the log Arkane reads the frequencies from.
        geo_path (str | None): The path to the geometry optimization log.

    Returns:
        str: The path to the log Arkane reads the geometry from.
    """
    if not all(path and os.path.isfile(path) and determine_ess(log_file_path=path, raise_error=False) == 'xtb'
               for path in (freq_path, geo_path)):
        return freq_path
    if ess_factory(log_file_path=freq_path, ess_adapter='xtb').parse_geometry() is not None:
        return freq_path
    geo_log = ess_factory(log_file_path=geo_path, ess_adapter='xtb')
    if geo_log.parse_geometry() is None or geo_log.parse_frequencies() is not None:
        return freq_path
    return geo_path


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


def parse_species_thermo(species, output_content: str) -> bool:
    """
    Parse thermodynamic data for a single species.

    The thermo is read only from the species' own ``thermo(...)`` block, so a block of another species is
    never assigned to it. A ``ThermoData`` found there replaces the species' ``thermo`` with a new ``ThermoData``
    holding only the values read from it (see :func:`parse_thermo_block`). A ``ThermoData`` that
    :func:`parse_thermo_data_block` refuses leaves the species' ``thermo`` unchanged.

    Args:
        species (ARCSpecies): The species to assign E0, statmech properties and thermo to.
        output_content (str): The contents of Arkane's ``output.py``.

    Returns:
        bool: Whether the species' ``thermo(...)`` block holds a readable ``ThermoData`` that was assigned to the
              species.
    """
    # Parse E0
    e0 = parse_e0(species.label, output_content)
    if e0 is not None:
        species.e0 = e0
    # Parse statmech properties from the conformer block
    _parse_conformer_statmech(species, output_content)
    # Parse thermo data
    label_match = re.search(rf"thermo\(\s*label\s*=\s*['\"]{re.escape(species.label)}['\"]", output_content)
    thermo_call = _extract_parenthesized(output_content, label_match.start()) if label_match else None
    data_match = re.search(r"thermo\s*=\s*ThermoData\(", thermo_call) if thermo_call else None
    data_call = _extract_parenthesized(thermo_call, data_match.start()) if data_match else None
    fields = parse_thermo_block(data_call[data_call.index('(') + 1:-1]) if data_call is not None else None
    if fields is None:
        return False
    species.thermo = ThermoData(**fields)
    return True


def parse_reaction_kinetics(reaction, output_content: str) -> None:
    """
    Parse Arrhenius kinetics data for a single reaction from Arkane output.

    Args:
        reaction: The reaction object (must have a .label attribute).
        output_content (str): The full Arkane output file content.

    Populates:
        reaction.kinetics (dict): A dictionary with Arrhenius parameters and units.
    """
    e0 = parse_e0(reaction.ts_species.label, output_content)
    if e0 is not None:
        reaction.ts_species.e0 = e0
    label_pat = rf"kinetics\(\s*label\s*=\s*['\"]{re.escape(reaction.label)}['\"],"
    m_label = re.search(label_pat, output_content)
    if not m_label:
        logger.warning(f"Kinetics block not found for reaction: {reaction.label}")
        return

    arr_start = output_content.find("Arrhenius(", m_label.end())
    if arr_start == -1:
        logger.warning(f"'Arrhenius(' not found after label for reaction: {reaction.label}")
        return
    arr_call = _extract_parenthesized(output_content, arr_start)
    if arr_call is None:
        logger.warning(f"Unbalanced parentheses in Arrhenius block for {reaction.label}")
        return

    arr_block = arr_call[len("Arrhenius("):-1]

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
    return _extract_parenthesized(content, m_start.start())


def _extract_parenthesized(content: str, start: int) -> str | None:
    """
    Return the text of ``content`` from ``start`` through the parenthesis that closes the first ``(`` at or after
    ``start``.

    Parentheses are matched by depth counting, so the returned text holds every nested parenthesis of the call,
    e.g. the whole ``thermo(...)`` block when ``start`` is the index of its ``thermo(``.

    Args:
        content (str): The text to read, e.g. the contents of Arkane's ``output.py``.
        start (int): The index in ``content`` the returned text starts at.

    Returns:
        str | None: The text, or ``None`` when no ``(`` follows ``start`` or it is never closed.
    """
    open_idx = content.find('(', start)
    if open_idx == -1:
        return None
    depth = 0
    for idx in range(open_idx, len(content)):
        if content[idx] == '(':
            depth += 1
        elif content[idx] == ')':
            depth -= 1
            if depth == 0:
                return content[start:idx + 1]
    return None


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


THERMO_DATA_UNITS = {'Tdata': 'K',
                     'Cpdata': 'J/(mol*K)',
                     'H298': 'kJ/mol',
                     'S298': 'J/(mol*K)',
                     'Tmin': 'K',
                     'Tmax': 'K',
                     'Cp0': 'J/(mol*K)',
                     'CpInf': 'J/(mol*K)',
                     }
THERMO_DATA_LIST_KEYS = ('Tdata', 'Cpdata')
THERMO_NUMBER_PATTERN = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def parse_thermo_block(block: str) -> dict | None:
    """
    Parse the arguments of an Arkane ``ThermoData(...)`` into the keyword arguments of ARC's ``ThermoData``.

    ``H298`` (kJ/mol) and ``S298`` (J/(mol*K)) are floats. ``Tdata``, ``Cpdata``, ``Cp0``, ``CpInf``, ``Tmin``
    and ``Tmax`` are ``(value, unit)`` tuples in K and J/(mol*K). A quantity missing from ``block`` is left out.

    Args:
        block (str): The text between the parentheses of a ``ThermoData(...)`` in Arkane's ``output.py``.

    Returns:
        dict | None: The keyword arguments, or ``None`` when :func:`parse_thermo_data_block` refuses the block.
    """
    thermo_data = parse_thermo_data_block(block)
    if thermo_data is None:
        return None
    fields = {key: thermo_data[key] for key in ('H298', 'S298') if key in thermo_data}
    for key in ('Tdata', 'Cpdata', 'Cp0', 'CpInf', 'Tmin', 'Tmax'):
        if key in thermo_data:
            fields[key] = (thermo_data[key], THERMO_DATA_UNITS[key])
    return fields


def thermo_data_unit_factor(key: str, unit: str) -> float | None:
    """
    Get the factor that converts a ``ThermoData`` quantity from the unit Arkane wrote to its unit in
    ``THERMO_DATA_UNITS``.

    ``H298`` is read in any energy unit of ``EA_UNIT_CONVERSION`` (J/mol, kJ/mol, cal/mol, kcal/mol).
    ``S298``, ``Cpdata``, ``Cp0`` and ``CpInf`` are read in the same energy units per kelvin, written as
    ``'<energy>/(mol*K)'``, e.g. ``'cal/(mol*K)'``. ``Tdata``, ``Tmin`` and ``Tmax`` are read in K only.

    Args:
        key (str): The ``ThermoData`` quantity, a key of ``THERMO_DATA_UNITS``.
        unit (str): The unit Arkane wrote the quantity in.

    Returns:
        float | None: The factor, or ``None`` when ``unit`` is not a unit ``key`` is read in.
    """
    target = THERMO_DATA_UNITS[key]
    if target == 'K':
        return 1.0 if unit == 'K' else None
    per_kelvin = '/(mol*K)'
    if target == 'kJ/mol':
        energy_unit = unit
    elif unit.endswith(per_kelvin):
        energy_unit = unit[:-len(per_kelvin)] + '/mol'
    else:
        return None
    factor = EA_UNIT_CONVERSION.get(energy_unit)
    if factor is None:
        return None
    return factor / EA_UNIT_CONVERSION[target] if target == 'kJ/mol' else factor


def parse_thermo_data_block(block: str) -> dict | None:
    """
    Parse the quantities of an Arkane ``ThermoData(...)`` and convert each to its unit in ``THERMO_DATA_UNITS``.

    Each quantity is read only from its own ``<key> = (<value>, '<unit>'...)`` tuple, and is converted from the
    unit written in that tuple (see :func:`thermo_data_unit_factor`). An uncertainty that follows the unit is
    ignored. ``Tdata`` and ``Cpdata`` are lists of floats, the other quantities floats. A quantity missing from
    ``block`` is left out. The whole block is refused, with an error logged, when a quantity is written in a unit
    it is not read in or a list holds a value that is not a number.

    Args:
        block (str): The text between the parentheses of a ``ThermoData(...)`` in Arkane's ``output.py``.

    Returns:
        dict | None: Keys are the quantities found, values are their converted values. ``None`` when the block is
                     refused.
    """
    thermo_data = dict()
    for key in THERMO_DATA_UNITS:
        value_pattern = r"\[([^\]]*)\]" if key in THERMO_DATA_LIST_KEYS else f"({THERMO_NUMBER_PATTERN})"
        match = re.search(rf"\b{key}\s*=\s*\(\s*{value_pattern}\s*,\s*['\"]([^'\"]+)['\"]", block)
        if match is None:
            continue
        value_str, unit = match.groups()
        factor = thermo_data_unit_factor(key, unit)
        if factor is None:
            logger.error(f"Refusing an Arkane ThermoData block: its {key} is given in '{unit}', which ARC does not "
                         f"convert to {THERMO_DATA_UNITS[key]}.")
            return None
        if key not in THERMO_DATA_LIST_KEYS:
            thermo_data[key] = float(value_str) * factor
            continue
        tokens = [token.strip() for token in value_str.split(',') if token.strip()]
        if not all(is_str_float(token) for token in tokens):
            logger.error(f"Refusing an Arkane ThermoData block: its {key} list [{value_str}] holds a value that "
                         f"is not a number.")
            return None
        thermo_data[key] = [float(token) * factor for token in tokens]
    return thermo_data


register_statmech_adapter('arkane', ArkaneAdapter)
