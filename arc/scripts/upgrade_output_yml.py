#!/usr/bin/env python3
"""
Upgrade the ``output.yml`` of a finished ARC run from schema 1.3 to schema 1.4, or complete a 1.4 one.

The document is read from ``<project_directory>/output/output.yml`` and the values it lacks are built from the
``restart.yml`` of the same project directory by the writer's own helpers. A value ``restart.yml`` cannot supply is
``null``. Schema 1.3 was written by five successive writers, which differ in the keys they emit and, for some keys,
in what a value means; the writer is recognised from the keys the document holds, and a value whose 1.4 meaning the
document's writer did not state is ``null``. A 1.4 document written before ``ess_native_logs`` and
``conformer_ess_native_log`` existed gets those keys and nothing else (``complete_document``); ``restart.yml`` is
optional for it. The result is validated against the 1.4 schema of the running ARC before it is written to a
separate path; the project's own ``output.yml`` is never replaced.

Usage::

    python -m arc.scripts.upgrade_output_yml /path/to/project /path/to/upgraded_output.yml [--overwrite]
"""

import argparse
import json
import math
import os
import sys
import tempfile
import types
from typing import Callable

import yaml
from jsonschema import Draft202012Validator

from arc.checks.common import get_ts_validation_caution
from arc.common import ARC_PATH, get_logger, read_yaml_file, save_yaml_file
from arc.exceptions import (AtomTypeError,
                            ConverterError,
                            InputError,
                            InvalidAdjacencyListError,
                            ReactionError,
                            RotorError,
                            SpeciesError,
                            TSError)
from arc.molecule.molecule import Molecule
from arc.output import (_adaptive_levels_as_written,
                        _conformer_input_options_to_fields,
                        _conformer_provenance_to_fields,
                        _get_conformer_ess,
                        _get_ess_native_logs,
                        _get_ess_software,
                        _get_internal_rotors,
                        _get_irc_log_input_options,
                        _get_is_cyclic,
                        _get_nmd_forced,
                        _get_rotor_scans_enabled,
                        _get_species_labels,
                        _get_ts_adapter_failures,
                        _get_unresolved_torsions,
                        _identify_log_ess,
                        _is_delocalised_rotor,
                        _level_as_written_for,
                        _resonance_multiple_bonds_once,
                        _rotors_with_success,
                        _species_input_options_to_dict,
                        )
from arc.reaction.reaction import ARCReaction
from arc.species.species import ARCSpecies, dict_repr_is_authoritative


logger = get_logger()

SOURCE_SCHEMA_VERSION = '1.3'
TARGET_SCHEMA_VERSION = '1.4'
OUTPUT_SCHEMA_PATH = os.path.join(ARC_PATH, 'arc', 'schemas', 'output_yml_schema.json')

WRITER_SHAPES = ('first', 'nmd_forced', 'composite_step_routes', 'opt_blocks', 'ess_input_options')
FIRST, NMD_FORCED, COMPOSITE_STEP_ROUTES, OPT_BLOCKS, ESS_INPUT_OPTIONS = range(len(WRITER_SHAPES))
ADDED_KEY_MARKERS = {
    'record': {'composite_step_routes': COMPOSITE_STEP_ROUTES,
               'opt_blocks': OPT_BLOCKS,
               'ess_input_options': ESS_INPUT_OPTIONS},
    'transition_state': {'nmd_forced': NMD_FORCED,
                         'neb_succeeded': COMPOSITE_STEP_ROUTES,
                         'irc_log_blocks': OPT_BLOCKS,
                         'irc_log_input_options': ESS_INPUT_OPTIONS},
    'statmech': {'unresolved_torsions': ESS_INPUT_OPTIONS,
                 'rotor_scans_enabled': ESS_INPUT_OPTIONS},
    'reaction': {'reactant_species_labels': NMD_FORCED,
                 'ts_atom_map': NMD_FORCED,
                 'family_source': ESS_INPUT_OPTIONS,
                 'identity_reaction': ESS_INPUT_OPTIONS},
}
REMOVED_KEY_MARKERS = {
    'rmg_database': {'matches_arc_rmg_db_path': COMPOSITE_STEP_ROUTES},
    'irc_participant_side': {'endpoint': COMPOSITE_STEP_ROUTES},
}
REMOVED_RMG_DATABASE_KEYS = ('quantum_corrections_path', 'matches_arc_rmg_db_path')
LOG_ONLY_SPECIES_KEYS = ('opt_blocks', 'freq_blocks', 'sp_blocks', 'composite_blocks', 'composite_step_routes',
                         'sp_energy_method_taken')
GEOMETRY_ISOTOPE_KEYS = ('xyz_isotopes', 'opt_input_xyz_isotopes', 'coarse_opt_input_xyz_isotopes')
ATOM_MAP_KEYS = ('atom_map', 'atom_map_reactant_labels', 'atom_map_product_labels', 'atom_map_source',
                 'atom_map_method')
REQUESTED_LEVEL_KEYS = ('composite_method', 'opt_level', 'freq_level', 'sp_level', 'scan_level', 'irc_level',
                        'conformer_opt_level', 'conformer_sp_level', 'ts_guess_level')
RECORD_LISTS = ('species', 'transition_states', 'reactions')
E0_TOLERANCE_KJ_MOL = 1e-6


class OutputUpgradeError(Exception):
    """The document cannot be upgraded; nothing was written."""


def upgrade_output_yml(project_directory: str,
                       output_path: str,
                       overwrite: bool = False,
                       ) -> dict:
    """
    Upgrade the 1.3 ``output.yml`` of a finished project to 1.4 (``upgrade_document``), or complete a 1.4 one
    (``complete_document``), and write the result to ``output_path``.

    Args:
        project_directory (str): The project directory, holding ``output/output.yml`` and ``restart.yml``. A 1.4
            document is completed without ``restart.yml`` when the project holds none.
        output_path (str): Where to write the upgraded document.
        overwrite (bool): Whether to replace an existing file at ``output_path``. The project's own
            ``output.yml`` and ``restart.yml`` are never replaced.

    Raises:
        OutputUpgradeError: If the document cannot be upgraded. Nothing is written then.

    Returns:
        dict: The upgraded document.
    """
    output_yml = os.path.join(project_directory, 'output', 'output.yml')
    restart_yml = os.path.join(project_directory, 'restart.yml')
    if not os.path.isfile(output_yml):
        raise OutputUpgradeError(f'{output_yml} does not exist.')
    target = os.path.realpath(output_path)
    if target in (os.path.realpath(output_yml), os.path.realpath(restart_yml)):
        raise OutputUpgradeError(f'The upgraded document cannot replace the project file {output_path}.')
    if os.path.isdir(target):
        raise OutputUpgradeError(f'{output_path} is a directory, not a file the document can be written to.')
    if os.path.exists(target) and not overwrite:
        raise OutputUpgradeError(f'{output_path} exists; pass overwrite to replace it.')
    schema = _load_schema()
    document = _read_project_file(output_yml)
    if isinstance(document, dict) and document.get('schema_version') == TARGET_SCHEMA_VERSION:
        restart = None
        if os.path.isfile(restart_yml):
            restart = _read_project_file(restart_yml)
            if not isinstance(restart, dict):
                raise OutputUpgradeError(f'{restart_yml} does not hold a mapping but {type(restart).__name__}.')
        document = complete_document(document=document, project_directory=project_directory, restart=restart)
        action = 'completed'
    else:
        if not os.path.isfile(restart_yml):
            raise OutputUpgradeError(f'{restart_yml} does not exist.')
        document = upgrade_document(document=document,
                                    restart=_read_project_file(restart_yml),
                                    project_directory=project_directory,
                                    schema=schema)
        action = 'upgraded'
    validate_document(document, schema)
    _write_atomically(target, document)
    logger.info(f'Wrote the schema {TARGET_SCHEMA_VERSION} document {action} from {output_yml} to {output_path}')
    return document


def _read_project_file(path: str):
    """
    Read a project's YAML file.

    Raises:
        OutputUpgradeError: Naming the file, if its content cannot be read as YAML.

    Returns:
        The file content.
    """
    try:
        return read_yaml_file(path)
    except yaml.YAMLError as e:
        raise OutputUpgradeError(f'{path} cannot be read as YAML: {e}') from e


def complete_document(document: dict,
                      project_directory: str,
                      restart: dict | None = None,
                      ) -> dict:
    """
    Add to a 1.4 document the keys a 1.4 writer before them did not emit, ``ess_native_logs`` on each species and TS
    record and ``conformer_ess_native_log`` on each record with conformers, as ``_add_ess_program_keys`` adds them to
    an upgraded 1.3 document, and re-identify an ``ess_software``, ``conformer_ess_software`` or rotor scan
    ``ess_software`` entry stated as ``yaml``. Every other value, and every key the document already holds, is kept,
    the header included, so completing a completed document, or one the current writer wrote, changes nothing.

    The logs read are those the record names (``opt_log``, ``freq_log``, ``sp_log``, ``composite_log``, ``neb_log``
    and ``irc_logs``), taken against ``project_directory``, and for each conformer the optimization log
    ``restart.yml`` records for the species (``conformer_logs``). A log that is not on disk is not read: when the
    project's calculation files are not available, ``ess_native_logs`` is ``null``, every ``conformer_ess_native_log``
    entry is ``null``, and a ``yaml`` entry stays ``yaml``. Without ``restart`` every ``conformer_ess_native_log``
    entry is ``null``.

    Args:
        document (dict): The 1.4 ``output.yml`` content. It is changed in place.
        project_directory (str): The project directory, which relative paths are taken against.
        restart (dict, optional): The ``restart.yml`` content of the same run.

    Raises:
        OutputUpgradeError: If the document is not a 1.4 document with lists of labelled records, or a record states
            a conformer list of another length than its ``conformers``.

    Returns:
        dict: The completed document.
    """
    _check_document_records(document, TARGET_SCHEMA_VERSION)
    restart_species = restart.get('species') if isinstance(restart, dict) else None
    conformer_logs = dict()
    for entry in restart_species if isinstance(restart_species, list) else list():
        if isinstance(entry, dict) and isinstance(entry.get('label'), str):
            conformer_logs[entry['label']] = entry.get('conformer_logs')
    for record in document['species'] + document['transition_states']:
        paths = {'geo': record.get('opt_log'), 'freq': record.get('freq_log'), 'sp': record.get('sp_log'),
                 'composite': record.get('composite_log'), 'neb': record.get('neb_log'),
                 'irc': record.get('irc_logs') or list()}
        spc = types.SimpleNamespace(label=record['label'], conformer_logs=conformer_logs.get(record['label']))
        _add_ess_program_keys(record, spc, paths, project_directory)
    return document


def upgrade_document(document: dict,
                     restart: dict,
                     project_directory: str,
                     schema: dict | None = None,
                     ) -> dict:
    """
    Add the keys a 1.3 document lacks, built from the restart dictionary of the same run, and state as ``null``
    every value whose 1.4 meaning the document's writer did not state.

    The writer is the one ``_detect_writer_shape`` recognises. Every writer before the one that added
    ``composite_step_routes`` read the isotope lists from ARC's geometries, classified ``statmech.rigid_rotor_kind``
    from moments of inertia, exported ``atom_map`` without checking the atom order of the exported geometries, and
    stated ``reaction_coordinate_mode_index``, ``irc_participant_mapping.atom_order_matches_ts`` and
    ``arc_aec_yml_sha256`` on weaker evidence, so those values are ``null``, as are the atom map's labels and
    provenance, and ``ts_atom_map`` with the reason ``no_atom_map``. ``freq_hessian_method`` is ``null`` before the
    writer that added ``opt_blocks``. Before the writer that added ``ess_input_options``, an ORCA level is respelled
    as the 1.4 writer spells it, and the ``ts_atom_map_unavailable_reason`` ``irc_fallback_path`` becomes
    ``not_recorded``. The keys schema 1.3 removed (``rmg_database.quantum_corrections_path``,
    ``rmg_database.matches_arc_rmg_db_path`` and the IRC participant sides' ``endpoint``) are deleted. Values held
    only by ESS logs or by the Arkane output (among them ``sp_energy_method_taken`` and a rate's
    ``reverse_rate_computed``), and value sources and TS adapter failures ``restart.yml`` does not record, are
    ``null``.
    A reaction that holds a rate gets the ``ts_validation_caution`` the current writer states for its TS, which no 1.3
    writer stated. An entry of ``ess_software``, ``conformer_ess_software`` or a rotor scan's ``ess_software`` that a
    1.3 writer stated as ``yaml``, ARC's parser name for the ``output.yml`` an in-core job hands its results over in,
    is re-identified from that log as the program it names (``pyscf``), and ``ess_native_logs`` and
    ``conformer_ess_native_log`` are read from the same logs.

    Args:
        document (dict): The 1.3 ``output.yml`` content. It is changed in place.
        restart (dict): The ``restart.yml`` content of the same run.
        project_directory (str): The project directory, which relative paths are taken against.
        schema (dict, optional): The 1.4 ``output.yml`` JSON schema. ARC's own when not given.

    Raises:
        OutputUpgradeError: If the document is not a 1.3 document this ARC can upgrade, ``restart.yml`` does not
            describe the run the document states, or a record states a conformer list of another length than its
            ``conformers``.

    Returns:
        dict: The upgraded document.
    """
    _check_structure(document, restart)
    _check_top_level_keys(document, schema or _load_schema())
    shape = _detect_writer_shape(document)
    species_dicts = {entry['label']: entry for entry in restart.get('species') or list()}
    species, reactions = _restore_restart_objects(species_dicts, restart.get('reactions') or list())
    for rxn in reactions.values():
        if rxn.ts_label in species:
            rxn.ts_species = species[rxn.ts_label]
    _check_consistency(document, species, reactions)
    held_graphs = {label: _get_held_graph(species_dicts[label], spc) for label, spc in species.items()}

    output_dict = restart.get('output') or dict()
    rotors_requested = (restart.get('job_types') or dict()).get('rotors')
    for record in document['species'] + document['transition_states']:
        spc = species[record['label']]
        entry = output_dict.get(spc.label) or dict()
        multiple_bonds = _resonance_multiple_bonds_once(spc)
        _add_common_keys(record, spc, entry, rotors_requested, project_directory, shape, multiple_bonds)
        if record.get('is_ts'):
            _add_transition_state_keys(record, spc, entry, project_directory, shape)
        else:
            record['is_cyclic'] = _get_is_cyclic(types.SimpleNamespace(mol=held_graphs[spc.label]))
        _add_rotor_keys(record, spc, multiple_bonds)
    irc_requested = (restart.get('job_types') or dict()).get('irc', True)
    for record in document['reactions']:
        _add_reaction_keys(record, reactions[record['label']], species_dicts, held_graphs, shape,
                           irc_requested=irc_requested, output_dict=output_dict)
    _upgrade_header(document, shape)
    document['schema_version'] = TARGET_SCHEMA_VERSION
    document['upgraded_from'] = SOURCE_SCHEMA_VERSION
    return document


def validate_document(document: dict, schema: dict | None = None) -> None:
    """
    Validate a document against ARC's ``output.yml`` JSON schema.

    Raises:
        OutputUpgradeError: If the document does not satisfy the schema, listing every violation.
    """
    errors = sorted({f'{"/".join(str(part) for part in error.absolute_path) or "<root>"}: {error.message}'
                     for error in Draft202012Validator(schema or _load_schema()).iter_errors(document)})
    if errors:
        raise OutputUpgradeError('The upgraded document does not satisfy the output.yml schema:\n'
                                 + '\n'.join(f'  {error}' for error in errors))


def _load_schema() -> dict:
    """The ``output.yml`` JSON schema of the running ARC."""
    with open(OUTPUT_SCHEMA_PATH) as handle:
        return json.load(handle)


RESTORE_ERRORS = (AtomTypeError, ConverterError, InputError, InvalidAdjacencyListError, ReactionError, RotorError,
                  SpeciesError, TSError)


def _restore_restart_objects(species_dicts: dict, reaction_dicts: list) -> tuple:
    """
    Restore each species and reaction of ``restart.yml`` the way ARC restores a restarted run.

    Args:
        species_dicts (dict): The ``restart.yml`` species dictionaries by label.
        reaction_dicts (list): The ``restart.yml`` reaction dictionaries.

    Raises:
        OutputUpgradeError: Naming the entry ARC cannot restore, and why.

    Returns:
        tuple: The species by label, and the reactions by label.
    """
    species, reactions = dict(), dict()
    for label, entry in species_dicts.items():
        try:
            species[label] = ARCSpecies(species_dict=entry)
        except RESTORE_ERRORS as e:
            raise OutputUpgradeError(f'restart.yml species {label} cannot be restored: '
                                     f'{type(e).__name__}: {e}') from e
    for entry in reaction_dicts:
        try:
            reactions[entry['label']] = ARCReaction(reaction_dict=entry, species_list=list(species.values()))
        except RESTORE_ERRORS as e:
            raise OutputUpgradeError(f'restart.yml reaction {entry["label"]} cannot be restored: '
                                     f'{type(e).__name__}: {e}') from e
    return species, reactions


def _check_structure(document, restart) -> None:
    """
    Check that both files hold what an upgrade reads: a 1.3 document with lists of labelled records, and a restart
    dictionary whose species and reactions are labelled.

    Raises:
        OutputUpgradeError: Naming what is missing or malformed.
    """
    _check_document_version(document, SOURCE_SCHEMA_VERSION)
    if not isinstance(restart, dict):
        raise OutputUpgradeError(f'restart.yml does not hold a mapping but {type(restart).__name__}.')
    problems = _record_list_problems(document)
    for key in ('species', 'reactions'):
        entries = restart.get(key) or list()
        if not isinstance(entries, list):
            problems.append(f'restart.yml {key} is not a list')
            continue
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict) or not isinstance(entry.get('label'), str):
                problems.append(f'restart.yml {key}[{index}] has no label')
    if problems:
        raise OutputUpgradeError('The files cannot be read as a 1.3 run:\n'
                                 + '\n'.join(f'  {problem}' for problem in problems))


def _check_document_version(document, version: str) -> None:
    """
    Check that ``document`` is a mapping stating ``version``.

    Raises:
        OutputUpgradeError: If it is not a mapping or states another version.
    """
    if not isinstance(document, dict):
        raise OutputUpgradeError(f'output.yml does not hold a mapping but {type(document).__name__}.')
    stated = document.get('schema_version')
    if stated != version:
        raise OutputUpgradeError(f'Only a schema_version {SOURCE_SCHEMA_VERSION} document can be upgraded, or a '
                                 f'schema_version {TARGET_SCHEMA_VERSION} one completed, this one is {stated!r}. '
                                 f'Re-run the project to get a schema_version {TARGET_SCHEMA_VERSION} document.')


def _record_list_problems(document: dict) -> list[str]:
    """
    The ways the record lists of ``document`` cannot be read: a list that is missing or not a list, a record that
    is not a mapping with a label, and ``irc_logs`` that is not a list.
    """
    problems = list()
    for key in RECORD_LISTS:
        records = document.get(key)
        if not isinstance(records, list):
            problems.append(f'output.yml {key} is {"missing" if key not in document else repr(records)}, '
                            f'not a list')
            continue
        for index, record in enumerate(records):
            if not isinstance(record, dict) or not isinstance(record.get('label'), str):
                problems.append(f'output.yml {key}[{index}] is not a record with a label')
            elif not isinstance(record.get('irc_logs') or list(), list):
                problems.append(f'output.yml {key}[{index}] irc_logs is {record["irc_logs"]!r}, not a list')
    return problems


def _check_document_records(document, version: str) -> None:
    """
    Check that ``document`` is a mapping stating ``version`` whose record lists can be read.

    Raises:
        OutputUpgradeError: Naming what is missing or malformed.
    """
    _check_document_version(document, version)
    problems = _record_list_problems(document)
    if problems:
        raise OutputUpgradeError(f'The document cannot be read as a {version} document:\n'
                                 + '\n'.join(f'  {problem}' for problem in problems))


def _check_top_level_keys(document: dict, schema: dict) -> None:
    """
    Check that the 1.4 schema defines every top-level key of the document, so that none is dropped.

    Raises:
        OutputUpgradeError: Naming the keys the schema does not define.
    """
    unknown = sorted(key for key in document if key not in schema.get('properties', dict()))
    if unknown:
        raise OutputUpgradeError(f'output.yml holds {", ".join(unknown)}, which the schema '
                                 f'{TARGET_SCHEMA_VERSION} of this ARC does not define. An upgrade does not drop '
                                 f'them; upgrade the document with an ARC whose schema defines them.')


def _detect_writer_shape(document: dict) -> int:
    """
    Recognise which 1.3 writer wrote the document, from keys its records hold.

    The writers are ``WRITER_SHAPES`` in order, each named by a key every record of its kind holds from that writer
    on: ``first``; ``nmd_forced`` (TS records; reactions gained ``reactant_species_labels`` and ``ts_atom_map``);
    ``composite_step_routes`` (every species and TS record; TS records gained ``neb_succeeded``, and
    ``rmg_database.matches_arc_rmg_db_path`` and the IRC participant sides' ``endpoint`` were removed);
    ``opt_blocks`` (every species and TS record; TS records gained ``irc_log_blocks``); ``ess_input_options``
    (every species and TS record; TS records gained ``irc_log_input_options``, ``statmech`` gained
    ``unresolved_torsions`` and ``rotor_scans_enabled``, reactions gained ``family_source`` and
    ``identity_reaction``). Every holder of a marker narrows the writers the document can come from.

    Raises:
        OutputUpgradeError: If no single writer can have written every record, naming two that disagree.

    Returns:
        int: The earliest writer the document can come from, an index into ``WRITER_SHAPES``.
    """
    earliest, latest = (FIRST, None), (len(WRITER_SHAPES) - 1, None)
    for where, kind, holder in _marker_holders(document):
        for key, shape in ADDED_KEY_MARKERS.get(kind, dict()).items():
            held = key in holder
            bound = (shape, f'{where} holds {key}') if held else (shape - 1, f'{where} lacks {key}')
            if held and bound[0] > earliest[0]:
                earliest = bound
            elif not held and bound[0] < latest[0]:
                latest = bound
        for key, shape in REMOVED_KEY_MARKERS.get(kind, dict()).items():
            held = key in holder
            bound = (shape - 1, f'{where} holds {key}') if held else (shape, f'{where} lacks {key}')
            if held and bound[0] < latest[0]:
                latest = bound
            elif not held and bound[0] > earliest[0]:
                earliest = bound
    if earliest[0] > latest[0]:
        raise OutputUpgradeError(f'output.yml mixes records of different 1.3 writers: {earliest[1]}, '
                                 f'but {latest[1]}.')
    return earliest[0]


def _marker_holders(document: dict):
    """Yield ``(where, kind, mapping)`` for every mapping of the document whose keys tell its writer apart."""
    if isinstance(document.get('rmg_database'), dict):
        yield 'rmg_database', 'rmg_database', document['rmg_database']
    for key, name in (('species', 'species'), ('transition_states', 'transition state')):
        for record in document[key]:
            where = f'{name} {record["label"]}'
            yield where, 'record', record
            if isinstance(record.get('statmech'), dict):
                yield f'{where} statmech', 'statmech', record['statmech']
            if key != 'transition_states':
                continue
            yield where, 'transition_state', record
            mapping = record.get('irc_participant_mapping')
            for side in ('reactants', 'products'):
                if isinstance(mapping, dict) and isinstance(mapping.get(side), dict):
                    yield f'{where} irc_participant_mapping.{side}', 'irc_participant_side', mapping[side]
    for record in document['reactions']:
        yield f'reaction {record["label"]}', 'reaction', record


def _check_consistency(document: dict, species: dict, reactions: dict) -> None:
    """
    Check that ``restart.yml`` describes the run the document states, so that no record mixes the two.

    Every species, TS and reaction of the document must be in ``restart.yml``, with the multiplicity and charge it
    states, and, for a record with ``statmech``, the ``e0`` it states as ``statmech.e0_kj_mol`` (within
    ``E0_TOLERANCE_KJ_MOL``). A record with ``statmech`` must list as many rotors in ``torsions``,
    ``rejected_torsions`` and (where present) ``unresolved_torsions`` as ``restart.yml`` holds with ``success``
    ``True``, ``False`` and ``None``, a missing list counting as empty; a record without ``statmech`` must have no
    rotors in ``restart.yml``. A reaction family ``restart.yml`` holds must be the one the document states.

    Raises:
        OutputUpgradeError: Naming every record that disagrees.
    """
    problems = list()
    for record in document['species'] + document['transition_states']:
        label = record['label']
        spc = species.get(label)
        if spc is None:
            problems.append(f'{label} is not in restart.yml')
            continue
        for key in ('multiplicity', 'charge'):
            if record.get(key) != getattr(spc, key):
                problems.append(f'{label}: output.yml states {key} {record.get(key)!r}, restart.yml '
                                f'{getattr(spc, key)!r}')
        statmech = record.get('statmech')
        if not isinstance(statmech, dict):
            if spc.rotors_dict:
                problems.append(f'{label}: output.yml has no statmech, restart.yml holds {len(spc.rotors_dict)} '
                                f'rotors')
            continue
        if not _is_same_e0(statmech.get('e0_kj_mol'), spc.e0):
            problems.append(f'{label}: output.yml states statmech.e0_kj_mol {statmech.get("e0_kj_mol")!r}, '
                            f'restart.yml e0 {spc.e0!r}')
        for key, success in (('torsions', True), ('rejected_torsions', False), ('unresolved_torsions', None)):
            if key == 'unresolved_torsions' and key not in statmech:
                continue
            listed, held = len(statmech.get(key) or list()), len(_rotors_with_success(spc, success))
            if listed != held:
                problems.append(f'{label}: output.yml lists {listed} statmech.{key}, restart.yml holds {held} '
                                f'such rotors')
    for record in document['reactions']:
        rxn = reactions.get(record['label'])
        if rxn is None:
            problems.append(f'reaction {record["label"]} is not in restart.yml')
        elif rxn._family_determined and rxn._family != record.get('family'):
            problems.append(f'reaction {record["label"]}: output.yml states family {record.get("family")!r}, '
                            f'restart.yml {rxn._family!r}')
    if problems:
        raise OutputUpgradeError('restart.yml does not describe the run output.yml states:\n'
                                 + '\n'.join(f'  {problem}' for problem in problems))


def _is_same_e0(stated, held) -> bool:
    """Whether two E0 values are both absent, or both numbers within ``E0_TOLERANCE_KJ_MOL`` of each other."""
    if stated is None or held is None:
        return stated is None and held is None
    return math.isclose(float(stated), float(held), rel_tol=0, abs_tol=E0_TOLERANCE_KJ_MOL)


def _add_common_keys(record: dict,
                     spc: ARCSpecies,
                     entry: dict,
                     rotors_requested: bool | None,
                     project_directory: str,
                     shape: int,
                     multiple_bonds: Callable[[], set[tuple[int, int]] | None],
                     ) -> None:
    """
    Add the species and TS keys a record lacks, and null or respell the values its writer stated with another
    meaning (see ``upgrade_document``). The value sources are ``null``: a run that predates them did not record
    them. ``multiple_bonds`` is the callable from ``_resonance_multiple_bonds_once`` for ``spc``.
    """
    if shape < COMPOSITE_STEP_ROUTES:
        for key in GEOMETRY_ISOTOPE_KEYS:
            record[key] = None
        if 'conformers_isotopes' in record:
            record['conformers_isotopes'] = [None] * len(record['conformers_isotopes'])
        if isinstance(record.get('statmech'), dict):
            record['statmech']['rigid_rotor_kind'] = None
    if shape < OPT_BLOCKS:
        record['freq_hessian_method'] = None
    if shape < ESS_INPUT_OPTIONS:
        _respell_record_levels(record, spc)
    for key in LOG_ONLY_SPECIES_KEYS:
        record.setdefault(key, None)
    _add_ess_program_keys(record, spc, entry.get('paths') or dict(), project_directory)
    record.setdefault('ess_input_options', _species_input_options_to_dict(entry))
    conformer_input_options, conformer_energy_input_options = \
        _conformer_input_options_to_fields(spc, len(record.get('conformers') or list()))
    record.setdefault('conformer_input_options', conformer_input_options)
    record.setdefault('conformer_energy_input_options', conformer_energy_input_options)
    statmech = record.get('statmech')
    if isinstance(statmech, dict):
        statmech.setdefault('optical_isomers_source', None)
        statmech.setdefault('external_symmetry_source', None)
        statmech.setdefault('rotor_scans_enabled', _get_rotor_scans_enabled(spc, rotors_requested))
        if 'unresolved_torsions' not in statmech:
            statmech['unresolved_torsions'] = _get_unresolved_torsions(spc, project_directory,
                                                                       multiple_bonds=multiple_bonds)


def _add_ess_program_keys(record: dict, spc: ARCSpecies, paths: dict, project_directory: str) -> None:
    """
    Re-identify from its log every entry a 1.3 writer stated as ``yaml``, keeping ``yaml`` where the log is missing
    or names no program: an ``ess_software`` entry from the log ``paths`` names for its job type (and, for ``neb``,
    the record's ``neb_log``, as the writer reads it), a ``conformer_ess_software`` entry from the conformer's
    optimization log in ``spc.conformer_logs`` (``spc`` is the restored species, or anything with that attribute),
    and a rotor scan's ``ess_software`` from its ``source_log``.

    Add ``ess_native_logs`` from the same logs, ``null`` where ``ess_software`` is ``null`` as the writer gates both
    on convergence. For a record with conformers, add ``conformer_ess_software`` and ``conformer_ess_version`` with
    null entries where a 1.3 writer did not state them, and ``conformer_ess_native_log``, whose entry is null
    wherever the matching ``conformer_ess_software`` entry is.

    Raises:
        OutputUpgradeError: If the record states ``conformer_ess_software``, ``conformer_ess_version`` or
            ``conformer_ess_native_log`` as anything but a list as long as its ``conformers``.
    """
    paths = dict(paths)
    if record.get('neb_log') and not paths.get('neb'):
        paths['neb'] = record['neb_log']
    software = record.get('ess_software')
    if isinstance(software, dict):
        if 'yaml' in software.values():
            observed = _get_ess_software(paths, project_directory) or dict()
            record['ess_software'] = {key: (observed.get(key) or value) if value == 'yaml' else value
                                      for key, value in software.items()}
        record.setdefault('ess_native_logs', _get_ess_native_logs(paths, project_directory))
    else:
        record.setdefault('ess_native_logs', None)
    if 'conformers' in record:
        n_conformers = len(record['conformers'])
        for key in ('conformer_ess_software', 'conformer_ess_version', 'conformer_ess_native_log'):
            stated = record.get(key, [None] * n_conformers)
            if not isinstance(stated, list) or len(stated) != n_conformers:
                raise OutputUpgradeError(f'Record {record.get("label")} states {key} {stated!r}, not a list of its '
                                         f'{n_conformers} conformers.')
        record.setdefault('conformer_ess_software', [None] * n_conformers)
        record.setdefault('conformer_ess_version', [None] * n_conformers)
        observed_software, _, observed_native_logs = _get_conformer_ess(spc, n_conformers, project_directory)
        record['conformer_ess_software'] = [(observed or stated) if stated == 'yaml' else stated
                                            for stated, observed in zip(record['conformer_ess_software'],
                                                                        observed_software)]
        record.setdefault('conformer_ess_native_log',
                          [native_log if program is not None else None
                           for program, native_log in zip(record['conformer_ess_software'], observed_native_logs)])
    for scan in record.get('rotor_scans') or list():
        if isinstance(scan, dict) and scan.get('ess_software') == 'yaml':
            scan['ess_software'] = _identify_log_ess(scan.get('source_log'), project_directory) or 'yaml'


def _add_rotor_keys(record: dict,
                    spc: ARCSpecies,
                    multiple_bonds: Callable[[], set[tuple[int, int]] | None],
                    ) -> None:
    """
    Add ``internal_rotors`` to a species or TS record, and the ``delocalised`` mark to each rotor its statmech lists
    hold, as the writer builds them for the species restored from ``restart.yml``. ``multiple_bonds`` is the
    callable from ``_resonance_multiple_bonds_once`` for ``spc``.
    """
    record['internal_rotors'] = _get_internal_rotors(spc, multiple_bonds=multiple_bonds)
    statmech = record.get('statmech')
    if not isinstance(statmech, dict):
        return
    entries = [entry for key in ('torsions', 'rejected_torsions', 'unresolved_torsions')
               for entry in statmech.get(key) or list()]
    bonds = multiple_bonds() if entries else None
    for entry in entries:
        entry['delocalised'] = _is_delocalised_rotor(entry.get('pivot_atoms'), bonds)


def _respell_record_levels(record: dict, spc: ARCSpecies) -> None:
    """
    Spell the method of every ORCA level of a record as the 1.4 writer does: ``levels`` by ``ess_software``,
    ``conformer_levels`` by ``conformer_ess_software``, and ``conformer_energy_level`` as the writer derives it from
    ``restart.yml``, which is ``null`` when that is not the same level.
    """
    software = record.get('ess_software') if isinstance(record.get('ess_software'), dict) else dict()
    if isinstance(record.get('levels'), dict):
        record['levels'] = {key: _level_as_written_for(level, software.get(key))
                            for key, level in record['levels'].items()}
    conformer_software = list(record.get('conformer_ess_software') or list())
    if record.get('conformer_levels'):
        record['conformer_levels'] = [
            _level_as_written_for(level, program) for level, program in
            zip(record['conformer_levels'], conformer_software + [None] * len(record['conformer_levels']))]
    level = record.get('conformer_energy_level')
    if isinstance(level, dict) and _level_as_written_for(level, 'orca') != level:
        derived = _conformer_provenance_to_fields(spc, len(record.get('conformers') or list()),
                                                  conformer_software)[2]
        same_level = _level_as_written_for(derived, 'orca') == _level_as_written_for(level, 'orca')
        record['conformer_energy_level'] = derived if same_level else None


def _add_transition_state_keys(record: dict, spc: ARCSpecies, entry: dict, project_directory: str,
                               shape: int) -> None:
    """
    Add the TS keys a record lacks, null the values its writer stated on weaker evidence, respell its IRC levels by
    the program each IRC log states, and drop the IRC participant sides' removed ``endpoint``.
    """
    n_logs = len(record.get('irc_logs') or list())
    record.setdefault('irc_log_blocks', [None] * n_logs)
    record.setdefault('irc_log_input_options', _get_irc_log_input_options(entry.get('paths') or dict(), n_logs))
    record.setdefault('neb_succeeded', None)
    record.setdefault('nmd_forced', _get_nmd_forced(spc))
    mapping = record.get('irc_participant_mapping')
    if isinstance(mapping, dict):
        for side in ('reactants', 'products'):
            if isinstance(mapping.get(side), dict):
                mapping[side].pop('endpoint', None)
    if shape < COMPOSITE_STEP_ROUTES:
        record['reaction_coordinate_mode_index'] = None
        if isinstance(mapping, dict) and mapping.get('atom_order_matches_ts') is True:
            mapping['atom_order_matches_ts'] = None
    if shape < ESS_INPUT_OPTIONS and record.get('irc_log_levels'):
        record['irc_log_levels'] = [_level_as_written_for(level, _identify_log_ess(path, project_directory))
                                    for level, path in zip(record['irc_log_levels'],
                                                           list(record.get('irc_logs') or list())
                                                           + [None] * len(record['irc_log_levels']))]


def _add_reaction_keys(record: dict,
                       rxn: ARCReaction,
                       species_dicts: dict,
                       held_graphs: dict,
                       shape: int,
                       irc_requested: bool = True,
                       output_dict: dict | None = None,
                       ) -> None:
    """
    Add the reaction keys a record lacks, and null the atom maps its writer stated without the 1.4 guarantees.
    An empty list of reactant or product species, which a writer before ``composite_step_routes`` wrote for a
    reaction that holds no species objects, is ``null``.

    The family record is the one ``restart.yml`` holds, as ARC restores it, and ``null`` when it holds no family.
    ``identity_reaction`` is ``null`` unless ``restart.yml`` holds the graph of every participant.
    ``ts_adapter_failures`` is ``null`` unless the restart dictionary of the reaction's TS records them.
    A rate's ``reverse_rate_computed``, stated only by the Arkane run's output, is ``null``.
    ``ts_validation_caution`` is added, as the writer states it, to a record that holds a rate, from the TS's
    ``ts_checks``, whether IRC jobs were requested and the Scheduler output dictionary ``restart.yml`` holds;
    no 1.3 writer stated it.
    """
    reactants, products = rxn.get_reactants_and_products(return_copies=False)
    record.setdefault('reactant_species_labels', _get_species_labels(reactants))
    record.setdefault('product_species_labels', _get_species_labels(products))
    family_held = rxn._family_determined
    record.setdefault('family_source', rxn._family_source if family_held else None)
    record.setdefault('family_candidates', rxn._family_candidates if family_held else None)
    record.setdefault('n_family_candidates', rxn._n_family_candidates if family_held else None)
    record.setdefault('family_tie', rxn._family_tie if family_held else None)
    record.setdefault('identity_reaction', _get_identity_reaction(rxn, held_graphs))
    ts_dict = species_dicts.get(rxn.ts_label) or dict()
    record.setdefault('ts_adapter_failures',
                      _get_ts_adapter_failures(rxn) if 'ts_adapter_failures' in ts_dict else None)
    if isinstance(record.get('kinetics'), dict):
        record['kinetics'].setdefault('reverse_rate_computed', None)
    if record.get('kinetics') is not None and 'ts_validation_caution' not in record:
        caution = get_ts_validation_caution(rxn.ts_species, irc_requested=irc_requested, output_dict=output_dict)
        if caution is not None:
            record['ts_validation_caution'] = caution
    if shape < COMPOSITE_STEP_ROUTES:
        for key in ('reactant_species_labels', 'product_species_labels'):
            if record[key] == list():
                record[key] = None
        record.update({key: None for key in ATOM_MAP_KEYS})
        record.update({'ts_atom_map': None, 'ts_atom_map_unavailable_reason': 'no_atom_map'})
    elif shape < ESS_INPUT_OPTIONS and record.get('ts_atom_map_unavailable_reason') == 'irc_fallback_path':
        record['ts_atom_map_unavailable_reason'] = 'not_recorded'


def _get_identity_reaction(rxn: ARCReaction, held_graphs: dict) -> bool | None:
    """
    Whether the reactants and products are the same species, judged on the graphs ``restart.yml`` holds.

    ``None`` unless it holds the graph of every participant. The participants' ``mol`` is replaced by the graph
    ``restart.yml`` holds, and their resonance structures are dropped.
    """
    reactants, products = rxn.get_reactants_and_products(return_copies=False)
    if not reactants or not products or any(held_graphs.get(spc.label) is None for spc in reactants + products):
        return None
    for spc in reactants + products:
        spc.mol, spc.mol_list = held_graphs[spc.label], None
    return rxn.is_identity_reaction()


def _upgrade_header(document: dict, shape: int) -> None:
    """Drop the run-level keys 1.3 removed, and null or respell the values the document's writer stated otherwise."""
    for key in REMOVED_RMG_DATABASE_KEYS:
        (document.get('rmg_database') or dict()).pop(key, None)
    if shape < COMPOSITE_STEP_ROUTES:
        document['arc_aec_yml_sha256'] = None
    if shape < ESS_INPUT_OPTIONS:
        for key in REQUESTED_LEVEL_KEYS:
            if isinstance(document.get(key), dict):
                document[key] = _level_as_written_for(document[key], document[key].get('software'))
        if isinstance(document.get('neb_level'), dict):
            document['neb_level'] = _level_as_written_for(document['neb_level'], 'orca')
        if 'adaptive_levels' in document:
            document['adaptive_levels'] = _adaptive_levels_as_written(document['adaptive_levels'])


def _get_held_graph(species_dict: dict, spc: ARCSpecies) -> Molecule | None:
    """
    The 2D graph ``restart.yml`` holds for a species: its ``mol`` entry or adjacency list.

    ``None`` when it holds neither, or holds one ARC cannot read, so that no graph perceived from a SMILES, an InChI
    or coordinates is used.
    """
    mol = species_dict.get('mol')
    if isinstance(mol, dict):
        return spc.mol if dict_repr_is_authoritative(species_dict, mol=spc.mol) else None
    adjlist = mol if isinstance(mol, str) else species_dict.get('adjlist')
    if not isinstance(adjlist, str):
        return None
    try:
        return Molecule().from_adjacency_list(adjlist, raise_atomtype_exception=False, raise_charge_exception=False)
    except (ValueError, AtomTypeError, InvalidAdjacencyListError) as e:
        logger.warning(f'Could not read the adjacency list restart.yml holds for {spc.label}, so its graph is '
                       f'not used: {e}')
        return None


def _write_atomically(path: str, document: dict) -> None:
    """
    Write ``document`` to ``path`` through a temporary file in the same directory, with the permissions the
    process's umask gives a newly created file.
    """
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, suffix='.output.yml.tmp')
    os.close(fd)
    try:
        save_yaml_file(path=tmp_path, content=document)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp_path, 0o666 & ~umask)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def main(argv=None):
    """Parse the command line and upgrade the document, exiting with a message if it cannot be upgraded."""
    parser = argparse.ArgumentParser(description='Upgrade the schema 1.3 output.yml of a finished ARC run to '
                                                 'schema 1.4, from the restart.yml of the same run, or add to a '
                                                 '1.4 one the keys an earlier 1.4 writer did not emit. The '
                                                 "project's own output.yml is never replaced.")
    parser.add_argument('project_directory', help='The project directory, holding output/output.yml and '
                                                  'restart.yml (optional for a 1.4 document).')
    parser.add_argument('output_path', help='Where to write the upgraded document.')
    parser.add_argument('--overwrite', action='store_true',
                        help="Replace an existing file at output_path (never the project's output.yml).")
    args = parser.parse_args(argv)
    try:
        upgrade_output_yml(args.project_directory, args.output_path, overwrite=args.overwrite)
    except OutputUpgradeError as e:
        sys.exit(f'Not upgraded: {e}')


if __name__ == '__main__':
    main()
