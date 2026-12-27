#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for arc/scripts/upgrade_output_yml.py
"""

import copy
import os
import shutil
import stat
import tempfile
import unittest
import unittest.mock
from typing import Callable

from arc.common import ARC_TESTING_PATH, read_yaml_file, save_yaml_file
from arc.output import EnergyCorrections, _compute_cost_metrics, _resonance_multiple_bonds_once, _spc_to_dict
from arc.output_schema_test import build_output_document
from arc.reaction.reaction import ARCReaction
from arc.scripts.upgrade_output_yml import (COMPOSITE_STEP_ROUTES,
                                            ESS_INPUT_OPTIONS,
                                            OPT_BLOCKS,
                                            WRITER_SHAPES,
                                            OutputUpgradeError,
                                            _add_ess_program_keys,
                                            _add_rotor_keys,
                                            _detect_writer_shape,
                                            complete_document,
                                            main,
                                            upgrade_output_yml,
                                            )
from arc.species.species import ARCSpecies


RESTART_DIRECTORY = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate')
COARSE_OPT_LOG = os.path.join(RESTART_DIRECTORY, 'calcs', 'Species', 'NH2_opt.out')
ORCA_LOG = os.path.join(ARC_TESTING_PATH, 'orca_example_opt.log')
FIXTURE_HEADER = {'arc_git_commit': None, 'arc_version': '1.1.0', 'datetime_completed': '2026-01-01 00:00'}
GEOMETRY_ISOTOPE_KEYS = ('xyz_isotopes', 'opt_input_xyz_isotopes', 'coarse_opt_input_xyz_isotopes')
ATOM_MAP_KEYS = ('atom_map', 'atom_map_reactant_labels', 'atom_map_product_labels', 'atom_map_source',
                 'atom_map_method')
N2H4_ROTOR = {'pivots': [1, 2], 'top': [1, 3, 4], 'scan': [3, 1, 2, 5], 'dimensions': 1, 'symmetry': 1,
              'scan_path': '', 'invalidation_reason': '', 'times_dihedral_set': 0, 'trsh_counter': 0,
              'trsh_methods': list(), 'directed_scan_type': 'ess', 'directed_scan': dict()}
N2H4_ZWITTERION = """1 N u0 p2 c-1 {2,S} {4,S}
2 N u0 p0 c+1 {1,S} {3,S} {5,S} {6,S}
3 H u0 p0 c0 {2,S}
4 H u0 p0 c0 {1,S}
5 H u0 p0 c0 {2,S}
6 H u0 p0 c0 {2,S}
"""
KINETICS = {'A': (1.2e5, 'cm^3/(mol*s)'), 'n': 2.1, 'Ea': (12.3, 'kJ/mol'), 'Tmin': (300.0, 'K'),
            'Tmax': (3000.0, 'K'), 'dA': 1.48, 'dn': 0.05, 'dEa': 0.29, 'dEa_units': 'kJ/mol', 'n_data_points': 50,
            'tunneling': 'Eckart', 'atom_corrections_applied': True, 'comment': 'Fitted to 50 data points',
            'ts_validation': None}
RECORDED_COST_METRICS = {'wall_time_hrs': 5.5, 'total_job_count': 3, 'total_execution_time_hrs': 2.0,
                         'total_core_hours': 16.0, 'jobs_missing_time': 0, 'jobs_missing_cores': 0,
                         'per_ess': {'gaussian': {'job_count': 3, 'execution_time_hrs': 2.0, 'core_hours': 16.0,
                                                  'jobs_missing_time': 0}}}
WB97XD3_ORCA = {'method': 'wb97xd3', 'basis': 'def2tzvp', 'software': 'orca'}
WB97XD3 = {'method': 'wb97xd3', 'basis': 'def2tzvp'}
EARLIER_1_4_DOCUMENT = os.path.join(ARC_TESTING_PATH, 'output_yml', 'schema_1.4_before_native_logs_ch3.yml')
NATIVE_LOG_KEYS = ('ess_native_logs', 'conformer_ess_native_log')
UNADDED_STATMECH_KEYS = ('optical_isomers_cause', 'ring_check_dropped_bonds', 'harmonic_fallback_torsions',
                         'n_harmonic_fallback_torsions', 'n_ring_torsions')


def fixture_path(shape: int) -> str:
    """The output.yml the 1.3 writer of ``shape`` wrote for the 2_restart_rate project, with a coarse opt of NH2."""
    return os.path.join(ARC_TESTING_PATH, 'output_yml', f'schema_1.3_{WRITER_SHAPES[shape]}_restart_rate.yml')


def load_document(shape: int) -> dict:
    """
    The document of ``fixture_path`` with the ``cost_metrics`` of a run that recorded no job.

    The fixtures of the first four shapes were written by arcbench writers and hold that block. The fixture of the
    last shape was written without it, and an arcbench writer of that shape writes it, so it is added there.
    """
    document = read_yaml_file(fixture_path(shape))
    if 'cost_metrics' not in document:
        document['cost_metrics'] = _compute_cost_metrics(completed_job_records=None, t0=None)
    return document


def restart_with_coarse_opt(project_directory: str) -> dict:
    """The 2_restart_rate restart dictionary, with NH2's coarse opt log copied into ``project_directory``."""
    restart = read_yaml_file(os.path.join(RESTART_DIRECTORY, 'restart.yml'))
    coarse_log = os.path.join(project_directory, 'calcs', 'Species', 'NH2', 'opt_coarse', 'output.out')
    os.makedirs(os.path.dirname(coarse_log))
    shutil.copy(COARSE_OPT_LOG, coarse_log)
    restart['output']['NH2']['paths']['geo_coarse'] = coarse_log
    return restart


def writer_document(change_restart: Callable[[dict], None] | None = None,
                    kinetics: dict | None = None,
                    irc_requested: bool = True,
                    ) -> dict:
    """
    The document the current writer produces for the fixtures' restart dictionary, with their header values.

    Args:
        change_restart (Callable, optional): Changes the restart dictionary in place before the writer reads it.
        kinetics (dict, optional): The kinetics of every reaction.
        irc_requested (bool, optional): Whether the run requested IRC jobs.
    """
    project_directory = tempfile.mkdtemp()
    try:
        restart = restart_with_coarse_opt(project_directory)
        if change_restart is not None:
            change_restart(restart)
        species = [ARCSpecies(species_dict=entry) for entry in restart['species']]
        species_dict = {spc.label: spc for spc in species}
        reactions = [ARCReaction(reaction_dict=entry, species_list=species) for entry in restart['reactions']]
        for rxn in reactions:
            rxn.kinetics = copy.deepcopy(kinetics)
            if rxn.ts_label in species_dict:
                rxn.ts_species = species_dict[rxn.ts_label]
        document = build_output_document(project_directory=project_directory, species_dict=species_dict,
                                         output_dict=restart['output'], reactions=reactions,
                                         corrections=EnergyCorrections(aec={}, bac={}, aec_key=None, bac_key=None),
                                         rotors_requested=restart['job_types']['rotors'],
                                         irc_requested=irc_requested)
    finally:
        shutil.rmtree(project_directory, ignore_errors=True)
    document.update(FIXTURE_HEADER)
    document['parser_evidence']['document_id'] = '0' * 32
    return document


def with_stated_values(document: dict) -> dict:
    """``document`` with a value in every key whose meaning differs between the 1.3 writers."""
    for record in document['species'] + document['transition_states']:
        for key in GEOMETRY_ISOTOPE_KEYS:
            record[key] = [14, 1, 1] if record['label'] == 'NH2' else None
        record['freq_hessian_method'] = 'analytic'
        record['statmech']['rigid_rotor_kind'] = 'symmetric_top'
    nh2 = document['species'][0]
    nh2['coarse_opt_input_xyz_isotopes'] = [14, 1, 1]
    nh2['conformers_isotopes'] = [[14, 1, 1]]
    ts = document['transition_states'][0]
    ts['reaction_coordinate_mode_index'] = 1
    side = {'endpoint_label': None, 'participants': list()}
    ts['irc_participant_mapping'] = {'reactants': dict(side), 'products': dict(side), 'sides_distinguishable': True,
                                     'atom_order_matches_ts': True}
    if 'neb_succeeded' not in ts:
        ts['irc_participant_mapping']['reactants']['endpoint'] = 1
        ts['irc_participant_mapping']['products']['endpoint'] = 2
    else:
        ts['neb_succeeded'] = False
    if 'nmd_forced' in ts:
        ts['nmd_forced'] = True
    reaction = document['reactions'][0]
    reaction.update({'atom_map': [0, 1, 2], 'atom_map_reactant_labels': ['NH2'], 'atom_map_product_labels': ['NH2'],
                     'atom_map_source': 'inferred', 'atom_map_method': 'ARC mapping driver'})
    if 'ts_atom_map' in reaction:
        reaction.update({'ts_atom_map': None, 'ts_atom_map_unavailable_reason': 'irc_fallback_path'})
    document['arc_aec_yml_sha256'] = 'b' * 64
    return document


class TestUpgradeOutputYml(unittest.TestCase):
    """
    Contains unit tests for upgrading a schema 1.3 output.yml to schema 1.4.
    """

    @classmethod
    def setUpClass(cls):
        """A method that is run before all unit tests in this class."""
        cls.maxDiff = None
        cls.restart = read_yaml_file(os.path.join(RESTART_DIRECTORY, 'restart.yml'))
        cls.written = writer_document()

    def make_project(self, document, restart=None) -> str:
        """A project directory holding ``document`` as its output.yml and ``restart`` as its restart.yml."""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        os.makedirs(os.path.join(project_directory, 'output'))
        save_yaml_file(path=os.path.join(project_directory, 'output', 'output.yml'), content=document)
        save_yaml_file(path=os.path.join(project_directory, 'restart.yml'),
                       content=self.restart if restart is None else restart)
        return project_directory

    def upgrade(self, project_directory: str, **kwargs) -> dict:
        """Upgrade the project's document to a file in it and return the document read back from that file."""
        output_path = os.path.join(project_directory, 'upgraded.yml')
        upgrade_output_yml(project_directory, output_path, **kwargs)
        return read_yaml_file(output_path)

    def assert_refused(self, project_directory: str, expected_in_message: str) -> None:
        """Assert that upgrading the project's document is refused, naming ``expected_in_message``, and writes nothing."""
        output_path = os.path.join(project_directory, 'upgraded.yml')
        with self.assertRaises(OutputUpgradeError) as cm:
            upgrade_output_yml(project_directory, output_path)
        self.assertIn(expected_in_message, str(cm.exception))
        self.assertFalse(os.path.exists(output_path))

    def restart_with(self, species_label: str, **changes) -> dict:
        """A copy of the restart dictionary with ``changes`` applied to a species; ``None`` deletes a key."""
        restart = copy.deepcopy(self.restart)
        entry = next(entry for entry in restart['species'] if entry['label'] == species_label)
        for key, value in changes.items():
            if value is None:
                entry.pop(key, None)
            else:
                entry[key] = value
        return restart

    def restart_after(self, change_restart: Callable[[dict], None]) -> dict:
        """A copy of the restart dictionary, changed in place by ``change_restart``."""
        restart = copy.deepcopy(self.restart)
        change_restart(restart)
        return restart

    def expected_upgrade(self, shape: int) -> dict:
        """The writer document as an upgrade of the ``shape`` fixture states it."""
        expected = copy.deepcopy(self.written)
        expected['upgraded_from'] = '1.3'
        for record in expected['species'] + expected['transition_states']:
            for key in UNADDED_STATMECH_KEYS:
                del record['statmech'][key]
        for record in expected['reactions']:
            if shape < ESS_INPUT_OPTIONS:
                record.update({'family_candidates': None, 'n_family_candidates': None, 'ts_adapter_failures': None,
                               'identity_reaction': None})
            if shape < COMPOSITE_STEP_ROUTES:
                record['ts_atom_map_unavailable_reason'] = 'no_atom_map'
        if shape < COMPOSITE_STEP_ROUTES:
            for record in expected['species'] + expected['transition_states']:
                record['statmech']['rigid_rotor_kind'] = None
        return expected

    def test_each_writer_shape_is_recognised(self):
        """Every fixture is recognised as the writer that wrote it."""
        for shape, name in enumerate(WRITER_SHAPES):
            with self.subTest(shape=name):
                self.assertEqual(_detect_writer_shape(load_document(shape)), shape)

    def test_each_writer_shape_upgrades_to_the_writer_document(self):
        """Upgrading the document of every 1.3 writer gives the 1.4 writer's document, null where it cannot be known."""
        for shape, name in enumerate(WRITER_SHAPES):
            with self.subTest(shape=name):
                upgraded = self.upgrade(self.make_project(load_document(shape)))
                self.assertEqual(upgraded, self.expected_upgrade(shape))
        self.assertEqual(self.written['reactions'][0]['family_candidates'], list())
        self.assertEqual(self.written['reactions'][0]['ts_atom_map_unavailable_reason'], 'no_ts')
        self.assertEqual([record['statmech']['rigid_rotor_kind'] for record in self.written['species']],
                         ['asymmetric_top', 'asymmetric_top', 'asymmetric_top', 'asymmetric_top'])
        first = load_document(0)
        self.assertEqual(first['species'][0]['coarse_opt_input_xyz_isotopes'], [14, 1, 1])
        self.assertEqual(first['species'][0]['xyz_isotopes'], [14, 1, 1])
        self.assertEqual(first['species'][0]['conformers_isotopes'], [[14, 1, 1]])
        self.assertIsNone(self.written['species'][0]['coarse_opt_input_xyz_isotopes'])
        self.assertIsNotNone(self.written['species'][0]['coarse_opt_input_xyz'])
        self.assertEqual(load_document(1)['reactions'][0]['reactant_species_labels'], list())

    def test_every_existing_value_is_kept_except_the_stated_ones(self):
        """
        Every value a 1.3 document holds is in the upgraded document, except the keys 1.3 removed, which are deleted,
        and the values whose 1.4 meaning the document's writer did not state, which are null.
        """
        def assert_kept(original, upgraded_value, path):
            if isinstance(original, dict):
                for key, value in original.items():
                    self.assertIn(key, upgraded_value, path)
                    assert_kept(value, upgraded_value[key], f'{path}/{key}')
            elif isinstance(original, list):
                self.assertEqual(len(upgraded_value), len(original), path)
                for index, value in enumerate(original):
                    assert_kept(value, upgraded_value[index], f'{path}[{index}]')
            else:
                self.assertEqual(upgraded_value, original, path)

        for shape, name in enumerate(WRITER_SHAPES):
            with self.subTest(shape=name):
                document = with_stated_values(load_document(shape))
                upgraded = self.upgrade(self.make_project(copy.deepcopy(document)))
                expected = copy.deepcopy(document)
                expected['schema_version'] = '1.4'
                expected['rmg_database'].pop('quantum_corrections_path', None)
                expected['rmg_database'].pop('matches_arc_rmg_db_path', None)
                mapping = expected['transition_states'][0]['irc_participant_mapping']
                for side in ('reactants', 'products'):
                    mapping[side].pop('endpoint', None)
                reaction = expected['reactions'][0]
                if shape < COMPOSITE_STEP_ROUTES:
                    for record in expected['species'] + expected['transition_states']:
                        for key in GEOMETRY_ISOTOPE_KEYS:
                            record[key] = None
                        if 'conformers_isotopes' in record:
                            record['conformers_isotopes'] = [None] * len(record['conformers_isotopes'])
                        record['statmech']['rigid_rotor_kind'] = None
                    expected['transition_states'][0]['reaction_coordinate_mode_index'] = None
                    mapping['atom_order_matches_ts'] = None
                    reaction.update({key: None for key in ATOM_MAP_KEYS})
                    reaction.update({'ts_atom_map': None, 'ts_atom_map_unavailable_reason': 'no_atom_map'})
                    for key in ('reactant_species_labels', 'product_species_labels'):
                        if reaction.get(key) == list():
                            reaction[key] = None
                    expected['arc_aec_yml_sha256'] = None
                elif shape < ESS_INPUT_OPTIONS:
                    reaction['ts_atom_map_unavailable_reason'] = 'not_recorded'
                if shape < OPT_BLOCKS:
                    for record in expected['species'] + expected['transition_states']:
                        record['freq_hessian_method'] = None
                assert_kept(expected, upgraded, '')
                if shape >= ESS_INPUT_OPTIONS:
                    self.assertEqual(upgraded['reactions'][0]['ts_atom_map_unavailable_reason'],
                                     'irc_fallback_path')
                if shape >= COMPOSITE_STEP_ROUTES:
                    self.assertEqual(upgraded['species'][0]['coarse_opt_input_xyz_isotopes'], [14, 1, 1])
                    self.assertIs(upgraded['transition_states'][0]['irc_participant_mapping']['atom_order_matches_ts'],
                                  True)

    def test_a_false_atom_order_verdict_is_kept(self):
        """A writer before composite_step_routes stated false on evidence 1.4 states false on too."""
        document = with_stated_values(load_document(0))
        document['transition_states'][0]['irc_participant_mapping']['atom_order_matches_ts'] = False
        upgraded = self.upgrade(self.make_project(document))
        self.assertIs(upgraded['transition_states'][0]['irc_participant_mapping']['atom_order_matches_ts'], False)

    def test_orca_levels_are_respelled_before_ess_input_options(self):
        """An ORCA level a writer before ess_input_options spelled as ARC does is spelled as ORCA's input does."""
        for shape, name in enumerate(WRITER_SHAPES):
            with self.subTest(shape=name):
                document = load_document(shape)
                document['opt_level'] = dict(WB97XD3_ORCA)
                document['neb_level'] = {'method': 'wb97xd3', 'basis': 'def2tzvp'}
                document['sp_level'] = {'method': 'wb97xd3', 'basis': 'def2tzvp', 'software': 'gaussian'}
                nh2 = document['species'][0]
                nh2['levels']['opt'] = dict(WB97XD3)
                nh2['ess_software'] = {**(nh2['ess_software'] or dict()), 'opt': 'orca'}
                nh2['conformer_levels'] = [dict(WB97XD3)]
                nh2['conformer_ess_software'] = ['orca']
                nh2['conformer_ess_version'] = ['5.0.4']
                nh2['conformer_energy_level'] = dict(WB97XD3)
                nh2['conformer_energy_kind'] = 'electronic_kj_mol'
                ts = document['transition_states'][0]
                for key, value in (('irc_logs', 'calcs/TSs/TS0/irc_f/output.log'), ('irc_log_routes', None),
                                   ('irc_log_directions', 'forward'), ('irc_log_levels', dict(WB97XD3)),
                                   ('irc_log_blocks', None), ('irc_log_input_options', None)):
                    if key in ts:
                        ts[key] = [value]
                project_directory = self.make_project(document)
                os.makedirs(os.path.join(project_directory, 'calcs', 'TSs', 'TS0', 'irc_f'))
                shutil.copy(ORCA_LOG, os.path.join(project_directory, 'calcs', 'TSs', 'TS0', 'irc_f', 'output.log'))
                upgraded = self.upgrade(project_directory)
                respelled = 'wb97x-d3' if shape < ESS_INPUT_OPTIONS else 'wb97xd3'
                self.assertEqual(upgraded['opt_level']['method'], respelled)
                self.assertEqual(upgraded['neb_level']['method'], respelled)
                self.assertEqual(upgraded['sp_level']['method'], 'wb97xd3')
                self.assertEqual(upgraded['species'][0]['levels']['opt']['method'], respelled)
                self.assertEqual(upgraded['species'][0]['conformer_levels'][0]['method'], respelled)
                self.assertEqual(upgraded['transition_states'][0]['irc_log_levels'][0]['method'], respelled)
                if shape < ESS_INPUT_OPTIONS:
                    self.assertIsNone(upgraded['species'][0]['conformer_energy_level'])
                else:
                    self.assertEqual(upgraded['species'][0]['conformer_energy_level'], WB97XD3)

    def test_a_document_holding_cost_metrics_keeps_it(self):
        """cost_metrics, which the 1.4 schema of this ARC defines and requires, is kept unchanged by the upgrade."""
        for shape in range(len(WRITER_SHAPES)):
            with self.subTest(shape=WRITER_SHAPES[shape]):
                document = load_document(shape)
                document['cost_metrics'] = copy.deepcopy(RECORDED_COST_METRICS)
                upgraded = self.upgrade(self.make_project(document))
                self.assertEqual(upgraded['cost_metrics'], RECORDED_COST_METRICS)

    def test_a_document_without_cost_metrics_is_refused(self):
        """A document without cost_metrics fails the 1.4 schema of this ARC, which requires it: it is refused."""
        for shape in range(len(WRITER_SHAPES)):
            with self.subTest(shape=WRITER_SHAPES[shape]):
                document = load_document(shape)
                del document['cost_metrics']
                self.assert_refused(self.make_project(document), "<root>: 'cost_metrics' is a required property")

    def test_a_document_mixing_writer_shapes_is_refused(self):
        """A document whose records come from different 1.3 writers is refused, naming two records that disagree."""
        document = load_document(OPT_BLOCKS)
        del document['species'][1]['opt_blocks']
        self.assert_refused(self.make_project(document),
                            'output.yml mixes records of different 1.3 writers: species NH2 holds opt_blocks, but '
                            'species N2H3 lacks opt_blocks')
        document = load_document(COMPOSITE_STEP_ROUTES)
        document['rmg_database']['matches_arc_rmg_db_path'] = True
        self.assert_refused(self.make_project(document), 'but rmg_database holds matches_arc_rmg_db_path')
        document = load_document(1)
        del document['transition_states'][0]['nmd_forced']
        self.assert_refused(self.make_project(document), 'but transition state TS0 lacks nmd_forced')
        document = load_document(ESS_INPUT_OPTIONS)
        del document['species'][2]['statmech']['unresolved_torsions']
        self.assert_refused(self.make_project(document), 'but species NH statmech lacks unresolved_torsions')
        document = with_stated_values(load_document(COMPOSITE_STEP_ROUTES))
        document['transition_states'][0]['irc_participant_mapping']['products']['endpoint'] = 2
        self.assert_refused(self.make_project(document),
                            'but transition state TS0 irc_participant_mapping.products holds endpoint')

    def test_writers_the_records_do_not_tell_apart_are_taken_as_the_earliest(self):
        """A document whose records allow several writers is upgraded as the earliest of them would have to be."""
        document = load_document(ESS_INPUT_OPTIONS)
        document.update({'species': list(), 'transition_states': list(), 'reactions': list(),
                         'opt_level': dict(WB97XD3_ORCA)})
        self.assertEqual(_detect_writer_shape(document), COMPOSITE_STEP_ROUTES)
        upgraded = self.upgrade(self.make_project(document))
        self.assertEqual(upgraded['opt_level']['method'], 'wb97x-d3')

    def test_a_failed_write_leaves_the_target_as_it_was(self):
        """The output path is replaced whole: a write that fails part way leaves it unchanged, and no temporary file."""
        project_directory = self.make_project(load_document(ESS_INPUT_OPTIONS))
        output_path = os.path.join(project_directory, 'upgraded.yml')
        with open(output_path, 'w') as f:
            f.write('kept\n')

        def write_part_then_fail(path, content):
            with open(path, 'w') as f:
                f.write('schema_version: ')
            raise OSError('No space left on device')

        with unittest.mock.patch('arc.scripts.upgrade_output_yml.save_yaml_file', side_effect=write_part_then_fail):
            with self.assertRaises(OSError):
                upgrade_output_yml(project_directory, output_path, overwrite=True)
        with open(output_path) as f:
            self.assertEqual(f.read(), 'kept\n')
        self.assertEqual([name for name in os.listdir(project_directory) if name.endswith('.tmp')], list())
        with unittest.mock.patch('arc.scripts.upgrade_output_yml.save_yaml_file', side_effect=save_yaml_file) as spy:
            upgrade_output_yml(project_directory, output_path, overwrite=True)
        self.assertNotIn(os.path.realpath(output_path), [os.path.realpath(call.kwargs['path'])
                                                         for call in spy.call_args_list])
        self.assertEqual(read_yaml_file(output_path)['upgraded_from'], '1.3')

    def test_an_unrecorded_value_source_is_null(self):
        """A document's symmetry values get null sources, which the upgraded document validates with."""
        document = load_document(0)
        document['species'][0]['statmech'].update({'external_symmetry': 2, 'optical_isomers': 1})
        upgraded = self.upgrade(self.make_project(document))
        statmech = upgraded['species'][0]['statmech']
        self.assertEqual((statmech['external_symmetry'], statmech['optical_isomers']), (2, 1))
        self.assertIsNone(statmech['external_symmetry_source'])
        self.assertIsNone(statmech['optical_isomers_source'])

    def test_ts_adapter_failures_are_stated_only_where_restart_records_them(self):
        """The failures restart.yml records on the reaction's TS are added, and null where it records none."""
        failure = {'adapter': 'heuristics', 'exception_type': 'ValueError', 'message': 'no guess'}
        restart = self.restart_with('TS0', ts_adapter_failures=[failure])
        restart['reactions'][0]['ts_label'] = 'TS0'
        upgraded = self.upgrade(self.make_project(load_document(0), restart))
        self.assertEqual(upgraded['reactions'][0]['ts_adapter_failures'], [failure])
        restart = self.restart_with('TS0')
        restart['reactions'][0]['ts_label'] = 'TS0'
        upgraded = self.upgrade(self.make_project(load_document(0), restart))
        self.assertIsNone(upgraded['reactions'][0]['ts_adapter_failures'])

    @staticmethod
    def with_ts_checks(ts_checks: dict) -> Callable[[dict], None]:
        """A change of the restart dictionary that gives the reaction its TS, with the given ``ts_checks``, and IRC."""
        def change_restart(restart: dict) -> None:
            restart['reactions'][0]['ts_label'] = 'TS0'
            restart['job_types']['irc'] = True
            next(entry for entry in restart['species'] if entry['label'] == 'TS0')['ts_checks'] = ts_checks
        return change_restart

    def document_of_the_1_3_writer(self, written: dict) -> dict:
        """The 1.4 writer's document without the 1.4 keys and the ts_validation_caution no 1.3 writer stated."""
        document = copy.deepcopy(written)
        document['schema_version'] = '1.3'
        document.pop('upgraded_from', None)
        for record in document['species'] + document['transition_states']:
            record.pop('is_cyclic', None)
            record.pop('internal_rotors', None)
            record.pop('sp_energy_method_taken', None)
            record.pop('ess_native_logs', None)
            record.pop('conformer_ess_native_log', None)
            for key in ('torsions', 'rejected_torsions', 'unresolved_torsions'):
                for torsion in (record.get('statmech') or dict()).get(key) or list():
                    torsion.pop('delocalised', None)
        for record in document['reactions']:
            record.pop('ts_validation_caution', None)
            if isinstance(record.get('kinetics'), dict):
                record['kinetics'].pop('reverse_rate_computed', None)
        return document

    def test_the_values_only_a_log_or_the_arkane_output_state_are_null(self):
        """Test that the energy method of every record and whether a rate's Arkane run computed the reverse rate are
        null in the upgraded document, where the writer stated the flag from its Arkane run"""
        written = writer_document(kinetics=dict(KINETICS, reverse_rate_computed=True))
        self.assertIs(written['reactions'][0]['kinetics']['reverse_rate_computed'], True)
        upgraded = self.upgrade(self.make_project(self.document_of_the_1_3_writer(written)))
        for record in upgraded['species'] + upgraded['transition_states']:
            with self.subTest(label=record['label']):
                self.assertIn('sp_energy_method_taken', record)
                self.assertIsNone(record['sp_energy_method_taken'])
        self.assertIn('reverse_rate_computed', upgraded['reactions'][0]['kinetics'])
        self.assertIsNone(upgraded['reactions'][0]['kinetics']['reverse_rate_computed'])
        expected = copy.deepcopy(written)
        expected['upgraded_from'] = '1.3'
        expected['reactions'][0]['kinetics']['reverse_rate_computed'] = None
        self.assertEqual(upgraded, expected)

    @staticmethod
    def write_pyscf_job(project_directory: str, job_name: str) -> str:
        """Write a PySCF job's output.yml and pyscf.log under ``project_directory`` and return the output.yml path."""
        job_dir = os.path.join(project_directory, 'calcs', 'Species', 'H2', job_name)
        os.makedirs(job_dir)
        output_path = os.path.join(job_dir, 'output.yml')
        save_yaml_file(path=output_path, content={'schema_version': 2, 'adapter': 'pyscf', 'success': True,
                                                  'pyscf_version': '2.13.1', 'log_file': 'pyscf.log',
                                                  'sp': -3081.0})
        with open(os.path.join(job_dir, 'pyscf.log'), 'w') as f:
            f.write('PySCF version 2.13.1\n')
        return output_path

    def test_a_yaml_program_is_reidentified_and_the_native_logs_are_added(self):
        """Test that an ess_software entry a 1.3 writer stated as yaml names the program its output.yml names, and
        that ess_native_logs is read from the same logs and is null where ess_software is"""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sp_path = self.write_pyscf_job(project_directory, 'sp_a1')
        spc = ARCSpecies(label='H2', smiles='[H][H]')
        paths = {'geo': os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out'), 'sp': sp_path}
        record = {'ess_software': {'opt': 'gaussian', 'sp': 'yaml'}}
        _add_ess_program_keys(record, spc, paths, project_directory)
        self.assertEqual(record['ess_software'], {'opt': 'gaussian', 'sp': 'pyscf'})
        self.assertEqual(record['ess_native_logs'],
                         {'sp': os.path.join('calcs', 'Species', 'H2', 'sp_a1', 'pyscf.log')})
        record = {'ess_software': {'sp': 'yaml'}}
        _add_ess_program_keys(record, spc, {'sp': os.path.join(project_directory, 'missing.yml')}, project_directory)
        self.assertEqual(record['ess_software'], {'sp': 'yaml'})
        self.assertIsNone(record['ess_native_logs'])
        record = {'ess_software': None}
        _add_ess_program_keys(record, spc, paths, project_directory)
        self.assertIsNone(record['ess_software'])
        self.assertIsNone(record['ess_native_logs'])

    def test_a_yaml_neb_log_is_reidentified_from_the_record(self):
        """Test that the neb entry is read from the record's neb_log when paths names no NEB log, as the writer
        reads a neb_log taken from the chosen TS guess"""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        neb_path = self.write_pyscf_job(project_directory, 'neb_a1')
        record = {'ess_software': {'neb': 'yaml'},
                  'neb_log': os.path.relpath(neb_path, project_directory)}
        _add_ess_program_keys(record, ARCSpecies(label='H2', smiles='[H][H]'), dict(), project_directory)
        self.assertEqual(record['ess_software'], {'neb': 'pyscf'})
        self.assertEqual(record['ess_native_logs'],
                         {'neb': os.path.join('calcs', 'Species', 'H2', 'neb_a1', 'pyscf.log')})

    def test_a_yaml_conformer_and_rotor_scan_program_is_reidentified(self):
        """Test that a conformer_ess_software entry and a rotor scan ess_software stated as yaml name the program
        their output.yml names, that conformer_ess_native_log is read from the conformer logs, and that a conformer
        with no log keeps a null entry"""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        conformer_path = self.write_pyscf_job(project_directory, 'conf_opt_0')
        scan_path = self.write_pyscf_job(project_directory, 'scan_a1')
        spc = ARCSpecies(label='H2', smiles='[H][H]')
        spc.conformer_logs = [conformer_path, None]
        record = {'ess_software': None,
                  'conformers': ['H 0 0 0\nH 0 0 0.74', 'H 0 0 0\nH 0 0 0.75'],
                  'conformer_ess_software': ['yaml', None],
                  'conformer_ess_version': ['PySCF 2.13.1', None],
                  'rotor_scans': [{'key': 'scan_rotor_0', 'ess_software': 'yaml',
                                   'source_log': os.path.relpath(scan_path, project_directory)},
                                  {'key': 'scan_rotor_1', 'ess_software': 'gaussian', 'source_log': None}]}
        _add_ess_program_keys(record, spc, dict(), project_directory)
        self.assertEqual(record['conformer_ess_software'], ['pyscf', None])
        self.assertEqual(record['conformer_ess_version'], ['PySCF 2.13.1', None])
        self.assertEqual(record['conformer_ess_native_log'],
                         [os.path.join('calcs', 'Species', 'H2', 'conf_opt_0', 'pyscf.log'), None])
        self.assertEqual([scan['ess_software'] for scan in record['rotor_scans']], ['pyscf', 'gaussian'])

    def test_a_1_3_record_without_conformer_programs_gets_null_entries(self):
        """Test that a record a 1.3 writer gave conformers but no conformer programs gets null entries in all three
        conformer program keys"""
        record = {'ess_software': None, 'conformers': ['H 0 0 0\nH 0 0 0.74']}
        _add_ess_program_keys(record, ARCSpecies(label='H2', smiles='[H][H]'), dict(), tempfile.gettempdir())
        self.assertEqual(record['conformer_ess_software'], [None])
        self.assertEqual(record['conformer_ess_version'], [None])
        self.assertEqual(record['conformer_ess_native_log'], [None])

    def test_an_unconfirmed_ts_gets_the_ts_validation_caution_the_writer_states(self):
        """Test that a kept rate whose TS has no IRC verdict gets the caution, as in the writer's document"""
        unconfirmed = {'E0': True, 'e_elect': True, 'IRC': None, 'freq': True, 'NMD': True, 'warnings': ''}
        written = writer_document(self.with_ts_checks(unconfirmed), kinetics=KINETICS)
        caution = written['reactions'][0]['ts_validation_caution']
        self.assertTrue(caution.startswith('IRC NOT CONFIRMED (IRC not completed)'))
        project_directory = self.make_project(self.document_of_the_1_3_writer(written),
                                              restart=self.restart_after(self.with_ts_checks(unconfirmed)))
        upgraded = self.upgrade(project_directory)
        self.assertEqual(upgraded['reactions'][0]['ts_validation_caution'], caution)
        expected = copy.deepcopy(written)
        expected['upgraded_from'] = '1.3'
        self.assertEqual(upgraded, expected)

    def test_a_confirmed_ts_gets_no_ts_validation_caution(self):
        """Test that a kept rate whose TS passed its IRC gets none, as the writer states none"""
        confirmed = {'E0': True, 'e_elect': True, 'IRC': True, 'freq': True, 'NMD': True, 'warnings': ''}
        written = writer_document(self.with_ts_checks(confirmed), kinetics=KINETICS)
        self.assertNotIn('ts_validation_caution', written['reactions'][0])
        project_directory = self.make_project(self.document_of_the_1_3_writer(written),
                                              restart=self.restart_after(self.with_ts_checks(confirmed)))
        upgraded = self.upgrade(project_directory)
        self.assertNotIn('ts_validation_caution', upgraded['reactions'][0])
        expected = copy.deepcopy(written)
        expected['upgraded_from'] = '1.3'
        self.assertEqual(upgraded, expected)

    def test_a_reaction_without_a_rate_or_without_a_requested_irc_gets_no_ts_validation_caution(self):
        """Test that no caution is stated for a reaction without kinetics, or when the run requested no IRC"""
        unconfirmed = {'E0': True, 'e_elect': True, 'IRC': None, 'freq': True, 'NMD': True, 'warnings': ''}
        no_rate = writer_document(self.with_ts_checks(unconfirmed), kinetics=None)
        self.assertNotIn('ts_validation_caution', no_rate['reactions'][0])
        upgraded = self.upgrade(self.make_project(self.document_of_the_1_3_writer(no_rate),
                                                  restart=self.restart_after(self.with_ts_checks(unconfirmed))))
        self.assertNotIn('ts_validation_caution', upgraded['reactions'][0])

        def without_irc(restart: dict) -> None:
            self.with_ts_checks(unconfirmed)(restart)
            restart['job_types']['irc'] = False

        no_irc = writer_document(without_irc, kinetics=KINETICS, irc_requested=False)
        self.assertNotIn('ts_validation_caution', no_irc['reactions'][0])
        upgraded = self.upgrade(self.make_project(self.document_of_the_1_3_writer(no_irc),
                                                  restart=self.restart_after(without_irc)))
        self.assertNotIn('ts_validation_caution', upgraded['reactions'][0])

    def test_only_a_1_3_document_is_upgraded(self):
        """1.0, 1.1, 1.2 and 1.5 documents are refused."""
        for version in ('1.0', '1.1', '1.2', '1.5'):
            with self.subTest(version=version):
                document = load_document(ESS_INPUT_OPTIONS)
                document['schema_version'] = version
                self.assert_refused(self.make_project(document), f"this one is '{version}'")

    def test_malformed_files_are_refused(self):
        """Files an upgrade cannot read as a 1.3 run are refused with the reason, and the command exits with it."""
        document = load_document(ESS_INPUT_OPTIONS)
        cases = {'no reactions': ({k: v for k, v in document.items() if k != 'reactions'}, self.restart,
                                  'output.yml reactions is missing, not a list'),
                 'species null': ({**document, 'species': None}, self.restart, 'output.yml species is None'),
                 'a record without a label': (
                     {**document, 'transition_states': [{k: v for k, v in document['transition_states'][0].items()
                                                         if k != 'label'}]},
                     self.restart, 'output.yml transition_states[0] is not a record with a label'),
                 'a document that is not a mapping': (['1.3'], self.restart,
                                                      'output.yml does not hold a mapping but list'),
                 'a restart that is not a mapping': (document, ['species'],
                                                     'restart.yml does not hold a mapping but list'),
                 'a restart species without a label': (document, self.restart_with('NH', label=None),
                                                       'restart.yml species[2] has no label'),
                 'a restart reaction without a label': (
                     document, {**self.restart, 'reactions': [{'reactants': ['NH2']}]},
                     'restart.yml reactions[0] has no label'),
                 }
        for case, (output, restart, message) in cases.items():
            with self.subTest(case=case):
                project_directory = self.make_project(output, restart)
                self.assert_refused(project_directory, message)
                with self.assertRaises(SystemExit) as cm:
                    main([project_directory, os.path.join(project_directory, 'upgraded.yml')])
                self.assertTrue(str(cm.exception.code).startswith('Not upgraded: '))
                self.assertIn(message, str(cm.exception.code))

    def test_irc_logs_that_are_not_a_list_are_refused(self):
        """A TS record whose irc_logs is not a list is refused, naming the record, and the command exits with it."""
        document = load_document(ESS_INPUT_OPTIONS)
        document['transition_states'][0]['irc_logs'] = 'irc_forward.log'
        project_directory = self.make_project(document)
        message = "output.yml transition_states[0] irc_logs is 'irc_forward.log', not a list"
        self.assert_refused(project_directory, message)
        with self.assertRaises(SystemExit) as cm:
            main([project_directory, os.path.join(project_directory, 'upgraded.yml')])
        self.assertIn(f'Not upgraded: The files cannot be read as a 1.3 run:\n  {message}', str(cm.exception.code))

    def test_a_restart_species_arc_cannot_restore_is_refused(self):
        """A restart.yml species ARC cannot restore is refused, naming it and ARC's reason, and the command exits."""
        restart = copy.deepcopy(self.restart)
        index = next(i for i, entry in enumerate(restart['species']) if entry['label'] == 'NH2')
        restart['species'][index] = {'label': 'NH2'}
        project_directory = self.make_project(load_document(ESS_INPUT_OPTIONS), restart)
        message = 'restart.yml species NH2 cannot be restored: SpeciesError: '
        self.assert_refused(project_directory, message)
        with self.assertRaises(SystemExit) as cm:
            main([project_directory, os.path.join(project_directory, 'upgraded.yml')])
        self.assertTrue(str(cm.exception.code).startswith(f'Not upgraded: {message}'))

    def test_a_count_restart_disagrees_with_refuses_the_document(self):
        """A restart.yml with a rotor the document does not list is refused, naming the species."""
        for success, key in ((True, 'torsions'), (False, 'rejected_torsions')):
            restart = self.restart_with('N2H4', rotors_dict={0: {**N2H4_ROTOR, 'success': success}})
            for shape in (0, ESS_INPUT_OPTIONS):
                with self.subTest(key=key, shape=WRITER_SHAPES[shape]):
                    document = load_document(shape)
                    document['species'][3]['statmech'].pop('rejected_torsions', None)
                    self.assert_refused(self.make_project(document, restart),
                                        f'N2H4: output.yml lists 0 statmech.{key}, restart.yml holds 1 such rotors')

    def test_rotors_of_a_record_without_statmech_refuse_the_document(self):
        """A record without statmech is refused when restart.yml holds rotors for it."""
        restart = self.restart_with('N2H4', rotors_dict={0: {**N2H4_ROTOR, 'success': True}})
        document = load_document(ESS_INPUT_OPTIONS)
        document['species'][3]['statmech'] = None
        self.assert_refused(self.make_project(document, restart),
                            'N2H4: output.yml has no statmech, restart.yml holds 1 rotors')

    def test_an_unresolved_rotor_is_checked_only_against_a_document_that_lists_them(self):
        """A rotor without a result is refused against a document that lists them and added to one that does not."""
        restart = self.restart_with('N2H4', rotors_dict={0: {**N2H4_ROTOR, 'success': None}})
        self.assert_refused(self.make_project(load_document(ESS_INPUT_OPTIONS), restart),
                            'N2H4: output.yml lists 0 statmech.unresolved_torsions, restart.yml holds 1')
        upgraded = self.upgrade(self.make_project(load_document(OPT_BLOCKS), restart))
        n2h4 = next(record for record in upgraded['species'] if record['label'] == 'N2H4')
        self.assertEqual(n2h4['statmech']['unresolved_torsions'],
                         [{'rotor_index': 0, 'atom_indices': [3, 1, 2, 5], 'pivot_atoms': [1, 2], 'delocalised': False,
                           'dimension': 1}])
        self.assertEqual(n2h4['internal_rotors'], {'searched': True, 'identified': 1, 'delocalised': 0,
                                                   'succeeded': 0, 'failed': 0, 'not_run': 1})

    def test_the_rotor_search_of_every_record_is_the_writer_s(self):
        """
        Every species states the rotor search of its graph, whether or not restart.yml holds rotors for it, and the
        TS, whose graph is perceived from its geometry, states no search, in every writer shape, as the writer does.
        """
        no_rotor = {'searched': True, 'identified': 0, 'delocalised': 0, 'succeeded': 0, 'failed': 0, 'not_run': 0}
        unrecorded = {'searched': True, 'identified': 1, 'delocalised': 0, 'succeeded': None, 'failed': None,
                      'not_run': None}
        not_searched = {'searched': False, 'identified': None, 'delocalised': None, 'succeeded': None,
                        'failed': None, 'not_run': None}
        expected = {'NH2': no_rotor, 'N2H3': unrecorded, 'NH': no_rotor, 'N2H4': unrecorded, 'TS0': not_searched}
        written = {record['label']: record['internal_rotors']
                   for record in self.written['species'] + self.written['transition_states']}
        self.assertEqual(written, expected)
        for shape, name in enumerate(WRITER_SHAPES):
            with self.subTest(shape=name):
                upgraded = self.upgrade(self.make_project(load_document(shape)))
                self.assertEqual({record['label']: record['internal_rotors']
                                  for record in upgraded['species'] + upgraded['transition_states']}, expected)

    def test_every_rotor_a_document_lists_gets_a_delocalised_mark(self):
        """A rotor the 1.3 document lists is marked as the writer marks it."""
        restart = self.restart_with('N2H4', rotors_dict={0: {**N2H4_ROTOR, 'success': False,
                                                             'invalidation_reason': 'rotor set too many times'}})
        document = load_document(ESS_INPUT_OPTIONS)
        document['species'][3]['statmech']['rejected_torsions'] = [
            {'rotor_index': 0, 'invalidation_reason': 'rotor set too many times', 'atom_indices': [3, 1, 2, 5],
             'pivot_atoms': [1, 2], 'dimension': 1}]
        upgraded = self.upgrade(self.make_project(document, restart))
        n2h4 = next(record for record in upgraded['species'] if record['label'] == 'N2H4')
        self.assertEqual([entry['delocalised'] for entry in n2h4['statmech']['rejected_torsions']], [False])
        self.assertEqual(n2h4['internal_rotors'], {'searched': True, 'identified': 1, 'delocalised': 0,
                                                   'succeeded': 0, 'failed': 1, 'not_run': 0})

    def test_the_rotor_keys_of_a_restored_species_are_the_writer_s(self):
        """
        Pent-2-enyl with a delocalised rotor rejected, one unresolved and two treated, allyl marked to skip rotor scans,
        and the rotor-free hydroxide ion: the rotor keys added to their records stripped of them, for the species
        restored from its dict, are the ones the writer wrote.
        """
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        pentenyl = ARCSpecies(label='pentenyl', smiles='[CH2]C=CCC')
        pentenyl.determine_rotors()
        for rotor, success in zip(pentenyl.rotors_dict.values(), (False, True, True, None)):
            rotor['success'] = success
        allyl = ARCSpecies(label='allyl', smiles='[CH2]C=C')
        allyl.rotors_dict = None
        hydroxide = ARCSpecies(label='hydroxide', smiles='[OH-]')
        hydroxide.determine_rotors()
        expected = {'pentenyl': ({'searched': True, 'identified': 4, 'delocalised': 2, 'succeeded': 2, 'failed': 1,
                                  'not_run': 1}, [False, False, True, True]),
                    'allyl': ({'searched': True, 'identified': 1, 'delocalised': 1, 'succeeded': None, 'failed': None,
                               'not_run': None}, []),
                    'hydroxide': ({'searched': True, 'identified': 0, 'delocalised': None, 'succeeded': 0, 'failed': 0,
                                   'not_run': 0}, [])}
        for spc in (pentenyl, allyl, hydroxide):
            with self.subTest(label=spc.label):
                spc.final_xyz = spc.get_xyz()
                spc.e_elect, spc.e0, spc.freqs = -105236.6, -105136.6, [1300.0, 1500.0]
                spc.optical_isomers, spc.external_symmetry, spc._is_linear = 1, 1, False
                output_dict = {spc.label: {'convergence': True, 'paths': {}, 'job_types': {'opt': True}}}
                written = _spc_to_dict(spc, output_dict, project_directory, rotors_requested=True)
                entries = [entry for key in ('torsions', 'rejected_torsions', 'unresolved_torsions')
                           for entry in written['statmech'][key]]
                self.assertEqual((written['internal_rotors'], [entry['delocalised'] for entry in entries]),
                                 expected[spc.label])
                record = copy.deepcopy(written)
                del record['internal_rotors']
                for key in ('torsions', 'rejected_torsions', 'unresolved_torsions'):
                    for entry in record['statmech'][key]:
                        del entry['delocalised']
                restored = ARCSpecies(species_dict=spc.as_dict())
                _add_rotor_keys(record, restored, _resonance_multiple_bonds_once(restored))
                self.assertEqual(record, written)

    def test_a_multiplicity_charge_or_e0_restart_disagrees_with_refuses_the_document(self):
        """The multiplicity, charge and E0 of a record must be those restart.yml holds, E0 within a tolerance."""
        document = load_document(ESS_INPUT_OPTIONS)
        self.assert_refused(self.make_project(document, self.restart_with('N2H4', multiplicity=3)),
                            'N2H4: output.yml states multiplicity 1, restart.yml 3')
        changed = copy.deepcopy(document)
        changed['species'][3]['charge'] = 2
        self.assert_refused(self.make_project(changed), 'N2H4: output.yml states charge 2, restart.yml 0')
        self.assert_refused(self.make_project(document, self.restart_with('N2H4', e0=100.0)),
                            'N2H4: output.yml states statmech.e0_kj_mol None, restart.yml e0 100.0')
        changed = copy.deepcopy(document)
        changed['species'][3]['statmech']['e0_kj_mol'] = 100.1
        self.assert_refused(self.make_project(changed, self.restart_with('N2H4', e0=100.0)),
                            'N2H4: output.yml states statmech.e0_kj_mol 100.1, restart.yml e0 100.0')
        changed['species'][3]['statmech']['e0_kj_mol'] = 100.0 + 1e-9
        upgraded = self.upgrade(self.make_project(changed, self.restart_with('N2H4', e0=100.0)))
        self.assertAlmostEqual(upgraded['species'][3]['statmech']['e0_kj_mol'], 100.0, places=6)

    def test_a_species_missing_from_restart_refuses_the_document(self):
        """Every species of the document must be in restart.yml."""
        restart = copy.deepcopy(self.restart)
        restart['species'] = [entry for entry in restart['species'] if entry['label'] != 'NH']
        self.assert_refused(self.make_project(load_document(0), restart), 'NH is not in restart.yml')

    def test_a_family_restart_disagrees_with_refuses_the_document(self):
        """A reaction family restart.yml holds must be the one the document states."""
        restart = copy.deepcopy(self.restart)
        restart['reactions'][0]['family'] = 'H_Abstraction'
        self.assert_refused(self.make_project(load_document(0), restart),
                            "output.yml states family None, restart.yml 'H_Abstraction'")

    def test_a_species_without_a_graph_in_restart_has_a_null_ring_flag(self):
        """is_cyclic is null when restart.yml holds no graph, though one is perceived on loading it."""
        restart = self.restart_with('NH2', mol=None)
        self.assertIsNotNone(ARCSpecies(species_dict=restart['species'][0]).mol)
        upgraded = self.upgrade(self.make_project(load_document(0), restart))
        self.assertEqual({record['label']: record['is_cyclic'] for record in upgraded['species']},
                         {'NH2': None, 'N2H3': False, 'NH': False, 'N2H4': False})

    def test_a_species_with_only_a_smiles_in_restart_has_a_null_ring_flag(self):
        """A graph made from a SMILES is not one restart.yml holds."""
        restart = self.restart_with('N2H4', mol=None, smiles='NN')
        upgraded = self.upgrade(self.make_project(load_document(0), restart))
        self.assertIsNone(next(record for record in upgraded['species'] if record['label'] == 'N2H4')['is_cyclic'])

    def test_a_graph_restart_holds_as_a_dict_is_used(self):
        """A mol restart.yml holds in its dict form is the species' graph, unless it is not authoritative."""
        entry = next(entry for entry in self.restart['species'] if entry['label'] == 'N2H4')
        as_dict = ARCSpecies(species_dict=entry).as_dict()
        self.assertIsInstance(as_dict['mol'], dict)
        restart = copy.deepcopy(self.restart)
        restart['species'] = [as_dict if spc['label'] == 'N2H4' else spc for spc in restart['species']]
        upgraded = self.upgrade(self.make_project(load_document(0), restart))
        self.assertIs(upgraded['species'][3]['is_cyclic'], False)
        with unittest.mock.patch('arc.scripts.upgrade_output_yml.dict_repr_is_authoritative', return_value=False):
            upgraded = self.upgrade(self.make_project(load_document(0), restart))
        self.assertIsNone(upgraded['species'][3]['is_cyclic'])

    def test_the_held_graph_decides_the_identity_reaction(self):
        """
        identity_reaction is judged on the adjacency lists restart.yml holds, and is null when a participant has none.
        """
        restart = copy.deepcopy(self.restart)
        n2h4 = next(entry for entry in restart['species'] if entry['label'] == 'N2H4')
        zwitterion = {**copy.deepcopy(n2h4), 'label': 'N2H4b', 'mol': N2H4_ZWITTERION}
        restart['species'].append(zwitterion)
        del restart['reactions'][0]['ts_xyz_guess']
        restart['reactions'][0].update({'label': 'N2H4 <=> N2H4b', 'reactants': ['N2H4'], 'products': ['N2H4b'],
                                        'r_species': [n2h4], 'p_species': [zwitterion]})
        document = load_document(OPT_BLOCKS)
        document['species'].append({**copy.deepcopy(document['species'][3]), 'label': 'N2H4b'})
        document['reactions'][0]['label'] = 'N2H4 <=> N2H4b'
        upgraded = self.upgrade(self.make_project(document, restart))
        self.assertIs(upgraded['reactions'][0]['identity_reaction'], False)
        restart['reactions'][0].update({'label': 'N2H4 <=> N2H4', 'products': ['N2H4'], 'p_species': [n2h4]})
        document['reactions'][0]['label'] = 'N2H4 <=> N2H4'
        upgraded = self.upgrade(self.make_project(document, restart))
        self.assertIs(upgraded['reactions'][0]['identity_reaction'], True)
        restart = self.restart_with('N2H4', mol=None)
        del restart['reactions'][0]['ts_xyz_guess']
        restart['reactions'][0].update({'label': 'N2H4 <=> N2H4', 'reactants': ['N2H4'], 'products': ['N2H4'],
                                        'r_species': [restart['species'][3]], 'p_species': [restart['species'][3]]})
        document = load_document(OPT_BLOCKS)
        document['reactions'][0]['label'] = 'N2H4 <=> N2H4'
        upgraded = self.upgrade(self.make_project(document, restart))
        self.assertIsNone(upgraded['reactions'][0]['identity_reaction'])

    def test_a_document_that_fails_validation_is_not_written(self):
        """An upgraded document the 1.4 schema rejects is not written."""
        document = load_document(0)
        document['species'][0]['an_unknown_key'] = 1
        self.assert_refused(self.make_project(document), 'an_unknown_key')

    def test_an_existing_target_is_kept_unless_overwrite_is_given(self):
        """An existing file at the output path is refused, and replaced only with overwrite."""
        project_directory = self.make_project(load_document(ESS_INPUT_OPTIONS))
        output_path = os.path.join(project_directory, 'upgraded.yml')
        with open(output_path, 'w') as f:
            f.write('kept\n')
        with self.assertRaises(OutputUpgradeError) as cm:
            upgrade_output_yml(project_directory, output_path)
        self.assertIn('exists', str(cm.exception))
        with open(output_path) as f:
            self.assertEqual(f.read(), 'kept\n')
        upgrade_output_yml(project_directory, output_path, overwrite=True)
        self.assertEqual(read_yaml_file(output_path)['schema_version'], '1.4')

    def test_the_written_file_has_the_permissions_of_arc_outputs(self):
        """The upgraded file gets the permissions save_yaml_file gives a new file, not those of a temporary file."""
        project_directory = self.make_project(load_document(ESS_INPUT_OPTIONS))
        output_path = os.path.join(project_directory, 'upgraded.yml')
        upgrade_output_yml(project_directory, output_path)
        reference = os.path.join(project_directory, 'reference.yml')
        save_yaml_file(path=reference, content={'a': 1})
        self.assertEqual(stat.S_IMODE(os.stat(output_path).st_mode), stat.S_IMODE(os.stat(reference).st_mode))
        self.assertEqual([name for name in os.listdir(project_directory) if name.endswith('.tmp')], list())

    def test_the_project_files_are_never_replaced(self):
        """The project's output.yml and restart.yml are refused as the output path, with overwrite too."""
        project_directory = self.make_project(load_document(ESS_INPUT_OPTIONS))
        for name in (os.path.join('output', 'output.yml'), 'restart.yml'):
            path = os.path.join(project_directory, name)
            with open(path) as f:
                content = f.read()
            with self.subTest(name=name):
                with self.assertRaises(OutputUpgradeError) as cm:
                    upgrade_output_yml(project_directory, path, overwrite=True)
                self.assertIn('cannot replace the project file', str(cm.exception))
                with open(path) as f:
                    self.assertEqual(f.read(), content)

    def test_the_command_line(self):
        """The command writes the upgraded document, and exits with the reason when it is refused."""
        project_directory = self.make_project(load_document(ESS_INPUT_OPTIONS))
        output_path = os.path.join(project_directory, 'upgraded.yml')
        main([project_directory, output_path])
        self.assertEqual(read_yaml_file(output_path)['upgraded_from'], '1.3')
        with self.assertRaises(SystemExit) as cm:
            main([project_directory, output_path])
        self.assertIn('Not upgraded', str(cm.exception.code))



class TestCompleteAnEarlier14Document(unittest.TestCase):
    """
    Contains unit tests for completing a schema 1.4 output.yml that a writer before ess_native_logs and
    conformer_ess_native_log wrote.
    """

    def make_project(self, document: dict) -> str:
        """A project directory holding ``document`` as its output.yml, and no restart.yml or calculation files."""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        os.makedirs(os.path.join(project_directory, 'output'))
        save_yaml_file(path=os.path.join(project_directory, 'output', 'output.yml'), content=document)
        return project_directory

    def test_the_fixture_lacks_only_the_native_log_keys(self):
        """Test that the fixture is a 1.4 document holding neither native log key, with conformers"""
        document = read_yaml_file(EARLIER_1_4_DOCUMENT)
        self.assertEqual(document['schema_version'], '1.4')
        self.assertIn('conformers', document['species'][0])
        for key in NATIVE_LOG_KEYS:
            self.assertNotIn(key, document['species'][0])

    def test_the_native_log_keys_are_added_as_null_without_the_calculations(self):
        """Test that without restart.yml and the calculation files the two keys are added as null, every other
        value is kept, and the written document validates"""
        original = read_yaml_file(EARLIER_1_4_DOCUMENT)
        project_directory = self.make_project(original)
        output_path = os.path.join(project_directory, 'completed.yml')
        upgrade_output_yml(project_directory, output_path)
        completed = read_yaml_file(output_path)
        record = completed['species'][0]
        for key in UNADDED_STATMECH_KEYS:
            self.assertNotIn(key, record['statmech'])
        self.assertIsNone(record['ess_native_logs'])
        self.assertEqual(record['conformer_ess_native_log'], [None] * len(record['conformers']))
        for key in NATIVE_LOG_KEYS:
            record.pop(key)
        self.assertEqual(completed, original)
        self.assertEqual(read_yaml_file(os.path.join(project_directory, 'output', 'output.yml')), original)

    def test_the_native_logs_and_a_yaml_program_are_read_where_the_logs_exist(self):
        """Test that a record naming a PySCF job's output.yml gets its native log and program, and a conformer the
        native log restart.yml's conformer log names"""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        job_paths = dict()
        for job_name in ('sp_a1', 'conf_opt_a0'):
            job_dir = os.path.join(project_directory, 'calcs', 'Species', 'CH3', job_name)
            os.makedirs(job_dir)
            job_paths[job_name] = os.path.join(job_dir, 'output.yml')
            save_yaml_file(path=job_paths[job_name], content={'schema_version': 2, 'adapter': 'pyscf',
                                                              'success': True, 'pyscf_version': '2.13.1',
                                                              'log_file': 'pyscf.log'})
            with open(os.path.join(job_dir, 'pyscf.log'), 'w') as f:
                f.write('PySCF version 2.13.1\n')
        document = read_yaml_file(EARLIER_1_4_DOCUMENT)
        record = document['species'][0]
        record['sp_log'] = os.path.relpath(job_paths['sp_a1'], project_directory)
        record['ess_software']['sp'] = 'yaml'
        record['conformer_ess_software'] = ['yaml']
        restart = {'species': [{'label': 'CH3', 'conformer_logs': [job_paths['conf_opt_a0']]}]}
        complete_document(document, project_directory, restart=restart)
        self.assertEqual(record['ess_software'], {'freq': 'molpro', 'opt': 'molpro', 'sp': 'pyscf'})
        self.assertEqual(record['ess_native_logs'],
                         {'sp': os.path.join('calcs', 'Species', 'CH3', 'sp_a1', 'pyscf.log')})
        self.assertEqual(record['conformer_ess_software'], ['pyscf'])
        self.assertEqual(record['conformer_ess_native_log'],
                         [os.path.join('calcs', 'Species', 'CH3', 'conf_opt_a0', 'pyscf.log')])

    def test_completing_twice_writes_the_same_file(self):
        """Test that completing the completed document leaves it as it is, byte for byte"""
        project_directory = self.make_project(read_yaml_file(EARLIER_1_4_DOCUMENT))
        first_path = os.path.join(project_directory, 'completed.yml')
        upgrade_output_yml(project_directory, first_path)
        second_project = self.make_project(read_yaml_file(first_path))
        second_path = os.path.join(second_project, 'completed.yml')
        upgrade_output_yml(second_project, second_path)
        with open(first_path) as first, open(second_path) as second:
            self.assertEqual(first.read(), second.read())

    def test_a_document_of_the_current_writer_is_not_changed(self):
        """Test that completing a document the current writer wrote changes nothing"""
        written = writer_document()
        self.assertEqual(complete_document(copy.deepcopy(written), RESTART_DIRECTORY,
                                           restart=read_yaml_file(os.path.join(RESTART_DIRECTORY, 'restart.yml'))),
                         written)

    def assert_completion_refused(self, document: dict, expected_in_message: str, restart_text: str | None = None,
                                  output_name: str = 'completed.yml', **kwargs) -> None:
        """Assert that completing ``document`` is refused, naming ``expected_in_message``, and writes nothing."""
        project_directory = self.make_project(document)
        if restart_text is not None:
            with open(os.path.join(project_directory, 'restart.yml'), 'w') as f:
                f.write(restart_text)
        output_path = os.path.join(project_directory, output_name)
        existed = os.path.exists(output_path)
        with self.assertRaises(OutputUpgradeError) as cm:
            upgrade_output_yml(project_directory, output_path, **kwargs)
        self.assertIn(expected_in_message, str(cm.exception))
        self.assertEqual(os.path.exists(output_path), existed)
        self.assertEqual([name for name in os.listdir(project_directory) if name.endswith('.tmp')], list())

    def test_a_conformer_list_longer_than_the_conformers_is_refused(self):
        """Test that a stated conformer list with more entries than conformers is refused, not cut"""
        document = read_yaml_file(EARLIER_1_4_DOCUMENT)
        document['species'][0]['conformer_ess_software'] = ['molpro', 'molpro', 'molpro']
        self.assert_completion_refused(document, 'Record CH3 states conformer_ess_software')

    def test_a_conformer_list_shorter_than_the_conformers_is_refused(self):
        """Test that a stated empty conformer list for a record with a conformer is refused, not padded"""
        document = read_yaml_file(EARLIER_1_4_DOCUMENT)
        document['species'][0]['conformer_ess_version'] = list()
        self.assert_completion_refused(document, 'Record CH3 states conformer_ess_version []')
        document = read_yaml_file(EARLIER_1_4_DOCUMENT)
        document['species'][0]['conformer_ess_native_log'] = list()
        self.assert_completion_refused(document, 'Record CH3 states conformer_ess_native_log []')

    def test_a_conformer_list_of_another_length_is_refused_in_a_1_3_upgrade_too(self):
        """Test that the 1.3 upgrade refuses a stated conformer list of another length than the conformers"""
        record = {'ess_software': None, 'label': 'H2', 'conformers': ['H 0 0 0\nH 0 0 0.74'],
                  'conformer_ess_software': [None, None]}
        with self.assertRaises(OutputUpgradeError) as cm:
            _add_ess_program_keys(record, ARCSpecies(label='H2', smiles='[H][H]'), dict(), tempfile.gettempdir())
        self.assertIn('Record H2 states conformer_ess_software [None, None]', str(cm.exception))

    def test_an_output_path_that_is_a_directory_is_refused(self):
        """Test that a directory at the output path is refused, with or without overwrite"""
        for overwrite in (False, True):
            with self.subTest(overwrite=overwrite):
                project_directory = self.make_project(read_yaml_file(EARLIER_1_4_DOCUMENT))
                output_path = os.path.join(project_directory, 'a_directory')
                os.makedirs(output_path)
                with self.assertRaises(OutputUpgradeError) as cm:
                    upgrade_output_yml(project_directory, output_path, overwrite=overwrite)
                self.assertIn('is a directory', str(cm.exception))
                self.assertEqual(os.listdir(output_path), list())

    def test_an_unreadable_restart_is_refused(self):
        """Test that a restart.yml that cannot be read as YAML, or holds no mapping, is refused naming it"""
        document = read_yaml_file(EARLIER_1_4_DOCUMENT)
        self.assert_completion_refused(document, 'restart.yml cannot be read as YAML',
                                       restart_text='species: [label: CH3\nconformer_logs: [\n')
        self.assert_completion_refused(document, 'restart.yml does not hold a mapping but list',
                                       restart_text='- species\n')

    def test_a_malformed_1_4_document_is_refused(self):
        """Test that a 1.4 document whose records cannot be read is refused and nothing is written"""
        document = read_yaml_file(EARLIER_1_4_DOCUMENT)
        document['species'] = None
        project_directory = self.make_project(document)
        output_path = os.path.join(project_directory, 'completed.yml')
        with self.assertRaises(OutputUpgradeError) as cm:
            upgrade_output_yml(project_directory, output_path)
        self.assertIn('output.yml species is None', str(cm.exception))
        self.assertFalse(os.path.exists(output_path))

if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
