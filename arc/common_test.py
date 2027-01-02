#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for ARC's common module
"""

import copy
import datetime
import logging.handlers
import os
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from random import shuffle

import arc.common as common
import arc.species.converter as converter
from arc.exceptions import InputError, SettingsError, SpeciesError
from arc.imports import settings
from arc.molecule import Molecule
from arc.settings import external_paths
from arc.species.species import ARCSpecies


servers = settings['servers']


class TestCommon(unittest.TestCase):
    """
    Contains unit tests for ARC's common module
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.default_job_types = {'conf_opt': True,
                                 'opt': True,
                                 'fine': True,
                                 'freq': True,
                                 'sp': True,
                                 'rotors': True,
                                 'irc': True,
                                 'conf_sp': False,
                                 'orbitals': False,
                                 'stability': False,
                                 'onedmin': False,
                                 'bde': False,
                                 }

    def test_read_yaml_file(self):
        """Test the read_yaml_file() function"""
        restart_path = os.path.join(common.ARC_TESTING_PATH, 'restart', '1_restart_thermo', 'restart.yml')
        input_dict = common.read_yaml_file(restart_path)
        self.assertIsInstance(input_dict, dict)
        self.assertTrue('reactions' in input_dict)
        self.assertTrue('freq_level' in input_dict)
        self.assertTrue('ts_guess_level' in input_dict)
        self.assertTrue('running_jobs' in input_dict)

        with self.assertRaises(InputError):
            common.read_yaml_file('nopath')

    def test_save_yaml_file_replaces_the_target_atomically(self):
        """Test that save_yaml_file() writes a sibling temp file and renames it onto the target"""
        tmp_dir = tempfile.mkdtemp(prefix='arc_test_save_yaml_')
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        path = os.path.join(tmp_dir, 'restart.yml')
        common.save_yaml_file(path=path, content={'project': 'first'})
        self.assertEqual(common.read_yaml_file(path), {'project': 'first'})
        os.chmod(path, 0o600)
        inode_before = os.stat(path).st_ino
        common.save_yaml_file(path=path, content={'project': 'second', 'species': [{'label': 'H2O'}]})
        self.assertEqual(common.read_yaml_file(path), {'project': 'second', 'species': [{'label': 'H2O'}]})
        self.assertNotEqual(os.stat(path).st_ino, inode_before)
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        self.assertEqual(os.listdir(tmp_dir), ['restart.yml'])
        nested = os.path.join(tmp_dir, 'new', 'dir', 'file.yml')
        common.save_yaml_file(path=nested, content=['a'])
        self.assertEqual(common.read_yaml_file(nested), ['a'])

    def test_save_yaml_file_sets_the_mode_before_it_writes_the_content(self):
        """Test that the temporary file of a private target is never readable by others"""
        tmp_dir = tempfile.mkdtemp(prefix='arc_test_save_yaml_')
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        path = os.path.join(tmp_dir, 'restart.yml')
        common.save_yaml_file(path=path, content={'project': 'first'})
        os.chmod(path, 0o600)
        real_fdopen, real_fsync, modes = os.fdopen, os.fsync, list()

        def recording_fdopen(fd, *args, **kwargs):
            modes.append((os.fstat(fd).st_mode & 0o777, os.fstat(fd).st_size))
            return real_fdopen(fd, *args, **kwargs)

        def recording_fsync(fd):
            modes.append((os.fstat(fd).st_mode & 0o777, os.fstat(fd).st_size))
            return real_fsync(fd)

        with patch('arc.common.os.fdopen', side_effect=recording_fdopen), \
                patch('arc.common.os.fsync', side_effect=recording_fsync):
            common.save_yaml_file(path=path, content={'project': 'second'})
        self.assertEqual(modes[0], (0o600, 0))
        self.assertEqual(modes[1][0], 0o600)
        self.assertGreater(modes[1][1], 0)
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    def test_save_yaml_file_keeps_the_mode_of_a_file_that_its_group_can_read(self):
        """Test that a file that its group can read (0640) keeps its mode, although its replacement starts at 0600"""
        tmp_dir = tempfile.mkdtemp(prefix='arc_test_save_yaml_')
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        path = os.path.join(tmp_dir, 'restart.yml')
        common.save_yaml_file(path=path, content={'project': 'first'})
        os.chmod(path, 0o640)
        common.save_yaml_file(path=path, content={'project': 'second'})
        self.assertEqual(common.read_yaml_file(path), {'project': 'second'})
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o640)

    def test_save_yaml_file_writes_through_a_symbolic_link(self):
        """Test that a save through a symbolic link updates the linked file and keeps the link"""
        tmp_dir = tempfile.mkdtemp(prefix='arc_test_save_yaml_')
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        project_dir, other_disk = os.path.join(tmp_dir, 'project'), os.path.join(tmp_dir, 'other_disk')
        os.makedirs(project_dir)
        target, link = os.path.join(other_disk, 'restart.yml'), os.path.join(project_dir, 'restart.yml')
        common.save_yaml_file(path=target, content={'project': 'first'})
        os.symlink(os.path.join('..', 'other_disk', 'restart.yml'), link)
        common.save_yaml_file(path=link, content={'project': 'second'})
        self.assertTrue(os.path.islink(link))
        self.assertEqual(common.read_yaml_file(target), {'project': 'second'})
        self.assertEqual(os.listdir(project_dir), ['restart.yml'])
        self.assertEqual(os.listdir(other_disk), ['restart.yml'])

    def test_save_yaml_file_keeps_the_old_file_when_the_write_fails(self):
        """Test that a failure before the rename leaves the previous file intact and no temp file behind"""
        tmp_dir = tempfile.mkdtemp(prefix='arc_test_save_yaml_')
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        path = os.path.join(tmp_dir, 'restart.yml')
        common.save_yaml_file(path=path, content={'project': 'intact'})
        with patch('arc.common.os.fsync', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                common.save_yaml_file(path=path, content={'project': 'lost'})
        self.assertEqual(common.read_yaml_file(path), {'project': 'intact'})
        self.assertEqual(os.listdir(tmp_dir), ['restart.yml'])

    def test_read_yaml_file_does_not_coerce_yaml_1_1_booleans(self):
        """Test that YAML 1.1 boolean aliases are read as strings, not as booleans.

        A bare SMILES that looks like a YAML 1.1 boolean (e.g., ``NO`` for hydroxylamine)
        must survive as a string, while genuine ``true``/``false`` values must still load as bools.
        """
        content = ('smiles_1: NO\n'
                   'smiles_2: ON\n'
                   'word_1: yes\n'
                   'word_2: Off\n'
                   'word_3: n\n'
                   'bool_1: true\n'
                   'bool_2: False\n'
                   'bool_3: TRUE\n')
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False) as f:
            f.write(content)
            path = f.name
        try:
            loaded = common.read_yaml_file(path)
        finally:
            os.remove(path)
        self.assertEqual(loaded['smiles_1'], 'NO')
        self.assertEqual(loaded['smiles_2'], 'ON')
        self.assertEqual(loaded['word_1'], 'yes')
        self.assertEqual(loaded['word_2'], 'Off')
        self.assertEqual(loaded['word_3'], 'n')
        self.assertIs(loaded['bool_1'], True)
        self.assertIs(loaded['bool_2'], False)
        self.assertIs(loaded['bool_3'], True)
        self.assertEqual(common.from_yaml('smiles: NO\nkeep_files: true\n'),
                         {'smiles': 'NO', 'keep_files': True})

    def test_read_element_dicts_nobelium(self):
        """Test that nobelium ('No') is not coerced into a boolean by the YAML loader."""
        self.assertEqual(common.SYMBOL_BY_NUMBER[102], 'No')
        self.assertEqual(common.NUMBER_BY_SYMBOL['No'], 102)
        self.assertIn('No', common.MASS_BY_SYMBOL)
        self.assertTrue(all(isinstance(symbol, str) for symbol in common.NUMBER_BY_SYMBOL.keys()))
        self.assertTrue(all(isinstance(symbol, str) for symbol in common.MASS_BY_SYMBOL.keys()))

    def test_get_git_commit(self):
        """Test the get_git_commit() function"""
        git_commit = common.get_git_commit()
        # output format: ['fafdb957049917ede565cebc58b29899f597fb5a', 'Fri Mar 29 11:09:50 2019 -0400']
        self.assertEqual(len(git_commit[0]), 40)
        self.assertEqual(len(git_commit[1].split()), 6)
        self.assertIsInstance(git_commit[0], str)
        self.assertIsInstance(git_commit[1], str)

    def test_the_arc_release_is_read_once(self):
        """Test that the ARC commit is the one of the first call, also in the log header, after the checkout moved"""
        common.get_arc_git_head.cache_clear()
        self.addCleanup(common.get_arc_git_head.cache_clear)
        with patch('arc.common.get_git_commit', side_effect=[('a' * 40, 'date'), ('b' * 40, 'date')]):
            with self.assertLogs('arc', level='INFO') as logs:
                common.log_header(project='release_test')
            self.assertIn('a' * 40, '\n'.join(logs.output))
            self.assertEqual(common.get_arc_release(), {'arc_version': common.VERSION, 'arc_git_commit': 'a' * 40})

    def test_an_unreadable_arc_commit_is_none(self):
        """Test that ARC without a readable git HEAD states its version and a null commit"""
        common.get_arc_git_head.cache_clear()
        self.addCleanup(common.get_arc_git_head.cache_clear)
        with patch('arc.common.get_git_commit', return_value=('', '')):
            self.assertEqual(common.get_arc_release(), {'arc_version': common.VERSION, 'arc_git_commit': None})

    def test_read_arc_release(self):
        """Test reading the ARC release beside a log, and that a missing, broken or foreign record reads as None"""
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        log = os.path.join(folder, 'output.out')
        path = os.path.join(folder, common.ARC_RELEASE_FILENAME)
        self.assertIsNone(common.read_arc_release(None))
        self.assertIsNone(common.read_arc_release(log))
        with open(log, 'w') as f:
            f.write('log')
        os.utime(log, (4e9, 4e9))
        self.assertIsNone(common.read_arc_release(log))
        for content, expected in [
            ("{arc_version: '1.1.0', arc_git_commit: abc}", {'arc_version': '1.1.0', 'arc_git_commit': 'abc'}),
            ("{arc_version: '1.1.0', arc_git_commit: null}", {'arc_version': '1.1.0', 'arc_git_commit': None}),
            ('{arc_version: null}', None), ('[1, 2]', None), ('{unclosed: [', None), ('', None),
        ]:
            with self.subTest(content=content):
                with open(path, 'w') as f:
                    f.write(content)
                self.assertEqual(common.read_arc_release(log), expected)

    def test_a_log_older_than_the_record_has_no_arc_release(self):
        """Test that the record of a job that has not written its log yet is not given to the earlier log beside it"""
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        log, path = (os.path.join(folder, name) for name in ('output.out', common.ARC_RELEASE_FILENAME))
        release = {'arc_version': '1.1.0', 'arc_git_commit': 'b' * 40}
        common.save_yaml_file(path, release)
        self.assertIsNone(common.read_arc_release(log))
        with open(log, 'w') as f:
            f.write('log')
        for log_time, expected in [(1000, None), (2000, release), (3000, release)]:
            with self.subTest(log_time=log_time):
                os.utime(path, (2000, 2000))
                os.utime(log, (log_time, log_time))
                self.assertEqual(common.read_arc_release(log), expected)

    def test_get_git_branch(self):
        """Test the get_git_branch() function"""
        git_branch = common.get_git_branch()
        self.assertIsInstance(git_branch, str)

    def test_submit_script_memory_mib(self):
        """Test the submit_script_memory_mib() function"""
        self.assertEqual(common.submit_script_memory_mib(14), 15770)
        self.assertEqual(common.submit_script_memory_mib(14, capped=True), 15053)
        self.assertEqual(common.submit_script_memory_mib(7.3), 8223)
        self.assertEqual(common.submit_script_memory_mib(7.3, capped=True), 7849)
        self.assertEqual(common.submit_script_memory_mib(0.5), 564)

    def test_time_lapse(self):
        """Test the time_lapse() function"""
        t0 = time.time()
        time.sleep(2)
        lap = common.time_lapse(t0)
        self.assertEqual(lap, '00:00:02')

    def test_time_lapse_beyond_a_day(self):
        """Test that time_lapse() gives a whole number of days and stays readable by timedelta_from_str()"""
        now = time.time()
        self.assertEqual(common.time_lapse(now - 30 * 3600), '1 days, 06:00:00')
        self.assertEqual(common.time_lapse(now - 3 * 86400), '3 days, 00:00:00')
        self.assertEqual(common.time_lapse(now - (400 * 86400 + 1)), '400 days, 00:00:01')
        for seconds in [6 * 3600, 23 * 3600 + 59 * 60 + 59, 30 * 3600, 3 * 86400, 400 * 86400 + 1]:
            lap = common.time_lapse(now - seconds)
            self.assertEqual(common.timedelta_from_str(lap), datetime.timedelta(seconds=seconds),
                             msg=f'time_lapse() gave {lap!r}, which does not read back as {seconds} s')

    def test_format_duration(self):
        """Test the format_duration() function"""
        self.assertEqual(common.format_duration(datetime.timedelta(0)), '0.0 s')
        self.assertEqual(common.format_duration(datetime.timedelta(seconds=3.42)), '3.4 s')
        self.assertEqual(common.format_duration(datetime.timedelta(minutes=7)), '7.0 m')
        self.assertEqual(common.format_duration(datetime.timedelta(hours=13, minutes=7)), '13.1 h')
        self.assertEqual(common.format_duration(datetime.timedelta(days=2, hours=3)), '2.1 d')
        self.assertEqual(common.format_duration(datetime.timedelta(days=140, hours=1)), '140.0 d')

    def test_format_duration_keeps_sub_minute_timings_distinct(self):
        """Test that the sub-minute TS guess timings of a real run render to three distinct strings"""
        rendered = [common.format_duration(datetime.timedelta(seconds=seconds))
                    for seconds in [3.4, 16.8, 18.1]]
        self.assertEqual(rendered, ['3.4 s', '16.8 s', '18.1 s'])
        self.assertEqual(len(set(rendered)), 3)

    def test_format_duration_unit_boundaries(self):
        """Test that format_duration() steps up a unit rather than reporting a full unit's worth of the smaller"""
        self.assertEqual(common.format_duration(datetime.timedelta(seconds=59.9)), '59.9 s')
        self.assertEqual(common.format_duration(datetime.timedelta(seconds=59.99)), '1.0 m')
        self.assertEqual(common.format_duration(datetime.timedelta(seconds=60)), '1.0 m')
        self.assertEqual(common.format_duration(datetime.timedelta(minutes=59.99)), '1.0 h')
        self.assertEqual(common.format_duration(datetime.timedelta(hours=23.99)), '1.0 d')

    def test_format_duration_spans_seconds_to_days(self):
        """Test that format_duration() gives one decimal place and a unit symbol across its whole range"""
        rendered = [common.format_duration(datetime.timedelta(seconds=seconds))
                    for seconds in [0, 0.05, 3.4, 59.9, 60, 3599, 3600, 86399, 86400, 12096000, 864000000]]
        self.assertEqual(rendered, ['0.0 s', '0.1 s', '3.4 s', '59.9 s', '1.0 m', '1.0 h', '1.0 h',
                                    '1.0 d', '1.0 d', '140.0 d', '10000.0 d'])
        for cell in rendered:
            self.assertRegex(cell, r'^\d+\.\d [smhd]$')

    def test_format_duration_from_str(self):
        """Test that format_duration() accepts the str() representation of a timedelta"""
        for delta in [datetime.timedelta(seconds=3.42),
                      datetime.timedelta(hours=13, minutes=7, seconds=6.5),
                      datetime.timedelta(days=1, seconds=12),
                      datetime.timedelta(days=2, hours=3)]:
            self.assertEqual(common.format_duration(str(delta)), common.format_duration(delta))

    def test_format_duration_uninterpretable(self):
        """Test that format_duration() reports an absent or negative duration as an empty string"""
        for duration in [None, '', 'not a duration', 24, datetime.timedelta(seconds=-1)]:
            self.assertEqual(common.format_duration(duration), '')

    def test_format_duration_reads_a_string_exactly_as_timedelta_from_str_does(self):
        """Test that format_duration() and timedelta_from_str() agree on every duration string"""
        for time_str in ['0:00:00', '0:00:00.500000', '0:00:03.4', '0:00:03.420000', '0:00:16.8', '0:00:18.1',
                         '0:17:05', '13:07:06.500000', '1 day, 0:00:00', '2 days, 3:00:00', '400 days, 0:00:01',
                         '-1 day, 23:59:59', '-3 days, 5:00:00', '1hr2m3s', '45s',
                         '', '   ', 'not a duration', '3:04', 'None']:
            self.assertEqual(common.format_duration(time_str),
                             common.format_duration(common.timedelta_from_str(time_str)),
                             msg=f'{time_str!r} is read differently by the two entry points')
        self.assertEqual([common.format_duration(time_str) for time_str in ['0:00:03.4', '0:00:16.8', '0:00:18.1']],
                         ['3.4 s', '16.8 s', '18.1 s'])
        self.assertEqual(common.format_duration('0:00:00'), '0.0 s')
        self.assertEqual(common.format_duration('0:00:00.500000'), '0.5 s')
        self.assertEqual(common.format_duration('2 days, 3:00:00'), '2.1 d')
        self.assertEqual(common.format_duration('-1 day, 23:59:59'), '')
        self.assertEqual(common.timedelta_from_str('-1 day, 23:59:59'), datetime.timedelta(seconds=-1))
        self.assertEqual(common.format_duration('not a duration'), '')

    def test_format_duration_does_not_warn_for_an_absent_duration(self):
        """Test that format_duration() reports an absent duration quietly, without a parse warning"""
        with self.assertNoLogs('arc', level='WARNING'):
            for duration in [None, '', '   ', datetime.timedelta(seconds=-1)]:
                self.assertEqual(common.format_duration(duration), '')

    def test_format_table(self):
        """Test the format_table() function"""
        table = common.format_table(headers=['Label', ('H298', '(kJ/mol)')],
                                    rows=[['CH4', '-74.60'], ['a longer label', '1.00']],
                                    alignments='<>',
                                    )
        self.assertEqual(table, ['Label               H298',
                                 '                (kJ/mol)',
                                 '--------------  --------',
                                 'CH4               -74.60',
                                 'a longer label      1.00'])

    def test_format_table_column_widths(self):
        """Test that format_table() sizes each column to its widest entry, header or cell"""
        table = common.format_table(headers=['A', 'BBBBB'], rows=[['CCC', 'D']], separator='|', rule_char='')
        self.assertEqual(table, ['A  |BBBBB', 'CCC|D'])

    def test_format_table_no_rows(self):
        """Test that format_table() renders the header alone when there are no rows"""
        self.assertEqual(common.format_table(headers=['A', 'BB'], rows=[]), ['A  BB', '-  --'])

    def test_format_table_raises_on_a_ragged_row(self):
        """Test that format_table() rejects a row or an alignment string that does not match the headers"""
        with self.assertRaises(InputError):
            common.format_table(headers=['A', 'B'], rows=[['1']])
        with self.assertRaises(InputError):
            common.format_table(headers=['A', 'B'], rows=[['1', '2']], alignments='<')

    def test_format_table_raises_input_error_on_a_bad_cell_or_alignment(self):
        """Test that format_table() reports a non-string cell or an unknown alignment as an InputError"""
        for row in [[None, '2'], [1, '2'], [['1'], '2']]:
            with self.assertRaises(InputError):
                common.format_table(headers=['A', 'B'], rows=[row])
        with self.assertRaises(InputError):
            common.format_table(headers=['A', 'B'], rows=[['1', '2']], alignments='<x')

    def test_format_table_with_an_empty_header(self):
        """Test that format_table() renders a column with an empty multi-line header and no rows"""
        self.assertEqual(common.format_table(headers=[()], rows=[]), [''])

    def test_normalize_name(self):
        """Test the normalize_name function"""
        self.assertEqual(common.normalize_name('DLPNO-CCSD(T)-F12'), 'dlpnoccsd(t)f12')
        self.assertEqual(common.normalize_name('ccpvtz f12'), 'ccpvtzf12')
        self.assertEqual(common.normalize_name('wB97X-D3'), common.normalize_name('wb97xd3'))
        self.assertEqual(common.normalize_name('def2-TZVP'), 'def2tzvp')
        self.assertIsNone(common.normalize_name(None))

    def test_check_ess_settings(self):
        """Test the check_ess_settings function"""
        server_names = list(servers.keys())
        ess_settings1 = {'gaussian': [server_names[0]], 'molpro': [server_names[1], server_names[0]],
                         'qchem': [server_names[0]], 'orca': [server_names[0]]}
        ess_settings2 = {'gaussian': server_names[0], 'molpro': server_names[1], 'qchem': server_names[0],
                         'orca': [server_names[1]]}
        ess_settings3 = {'gaussian': server_names[0], 'molpro': [server_names[1], server_names[0]],
                         'qchem': server_names[0], 'orca': 'local'}
        ess_settings4 = {'gaussian': server_names[0], 'molpro': server_names[1], 'qchem': server_names[0],
                         'orca': [server_names[1], server_names[0]]}
        ess_settings5 = {'gaussian': 'local', 'molpro': server_names[1], 'qchem': server_names[0],
                         'orca': [server_names[0]], 'terachem': server_names[0]}

        ess_settings1 = common.check_ess_settings(ess_settings1)
        ess_settings2 = common.check_ess_settings(ess_settings2)
        ess_settings3 = common.check_ess_settings(ess_settings3)
        ess_settings4 = common.check_ess_settings(ess_settings4)
        ess_settings5 = common.check_ess_settings(ess_settings5)

        ess_list = [ess_settings1, ess_settings2, ess_settings3, ess_settings4, ess_settings5]

        for ess in ess_list:
            for soft, server_list in ess.items():
                self.assertTrue(soft in ['gaussian', 'molpro', 'orca', 'qchem', 'terachem'])
                self.assertIsInstance(server_list, list)

        with self.assertRaises(SettingsError):
            ess_settings6 = {'nosoft': ['server1']}
            common.check_ess_settings(ess_settings6)
        with self.assertRaises(SettingsError):
            ess_settings7 = {'gaussian': ['noserver']}
            common.check_ess_settings(ess_settings7)

    def test_determine_top_group_indices(self):
        """Test determining the top group in a molecule"""
        spc_1 = ARCSpecies(label='spc_1', smiles='CCO', xyz="""C      -0.97459464    0.29181710    0.10303882
                                                               C       0.39565894   -0.35143697    0.10221676
                                                               O       0.30253309   -1.63748710   -0.49196889
                                                               H      -1.68942501   -0.32359616    0.65926091
                                                               H      -0.93861751    1.28685508    0.55523033
                                                               H      -1.35943743    0.38135479   -0.91822428
                                                               H       0.76858330   -0.46187184    1.12485643
                                                               H       1.10301149    0.25256708   -0.47388355
                                                               H       1.19485981   -2.02360458   -0.47786539""")
        top, top_has_heavy_atoms = common.determine_top_group_indices(spc_1.mol,
                                                                      atom1=spc_1.mol.atoms[0],
                                                                      atom2=spc_1.mol.atoms[1],
                                                                      )
        self.assertEqual(top, [2, 7, 8, 3, 9])
        top, top_has_heavy_atoms = common.determine_top_group_indices(spc_1.mol,
                                                                      atom1=spc_1.mol.atoms[0],
                                                                      atom2=spc_1.mol.atoms[1],
                                                                      index=0,
                                                                      )
        self.assertEqual(top, [1, 6, 7, 2, 8])

        spc_2 = ARCSpecies(label='spc_2', smiles='CCl', xyz="""C      -0.13907898   -0.00452380   -0.00236673
                                                               Cl      1.62669770    0.05291133    0.02768175
                                                               H      -0.50777491   -0.18308484    1.01009636
                                                               H      -0.45879122   -0.81430981   -0.66186117
                                                               H      -0.52105258    0.94900712   -0.37355021""")
        top, top_has_heavy_atoms = common.determine_top_group_indices(spc_2.mol,
                                                                      atom1=spc_2.mol.atoms[0],
                                                                      atom2=spc_2.mol.atoms[1],
                                                                      index=0,
                                                                      )
        self.assertEqual(top, [1])

        spc_3 = ARCSpecies(label='spc_3', smiles='[O]Cl', xyz="""O       0.84074010    0.00000000    0.00000000
                                                                 Cl     -0.84074010    0.00000000    0.00000000""")
        top, top_has_heavy_atoms = common.determine_top_group_indices(spc_3.mol,
                                                                      atom1=spc_3.mol.atoms[0],
                                                                      atom2=spc_3.mol.atoms[1],
                                                                      index=0,
                                                                      )
        self.assertEqual(top, [1])
        top, top_has_heavy_atoms = common.determine_top_group_indices(spc_3.mol,
                                                                      atom1=spc_3.mol.atoms[1],
                                                                      atom2=spc_3.mol.atoms[0],
                                                                      index=0,
                                                                      )
        self.assertEqual(top, [0])

        spc_4 = ARCSpecies(label='spc_4', smiles='c1cc(OC)ccc1OC(CC)SF',
                           xyz="""C       0.94215818    0.68259790   -0.88468248
                                  C       2.26853480    0.67405892   -0.43827136
                                  C       2.67171279   -0.24624190    0.52623293
                                  O       3.92802249   -0.36692583    1.05121570
                                  C       4.91605664    0.53301876    0.56522390
                                  C       1.73721797   -1.15343774    1.03003385
                                  C       0.41050395   -1.14495773    0.58353699
                                  C       0.00403820   -0.21696773   -0.37187302
                                  O      -1.24786249   -0.09420914   -0.90395655
                                  C      -2.34211052   -0.74644555   -0.24812824
                                  C      -3.60183081    0.09941937   -0.49599944
                                  C      -3.48543146    1.48913951    0.12201008
                                  S      -2.63174622   -2.42257099   -0.92600337
                                  F      -3.71723126   -2.90971886    0.13619095
                                  H       0.63778273    1.40294019   -1.64072806
                                  H       2.95487566    1.39638959   -0.86636549
                                  H       4.65183250    1.57078604    0.79400990
                                  H       5.90677644    0.28085546    0.95761333
                                  H       4.95383303    0.43163142   -0.52369005
                                  H       2.04709640   -1.88218094    1.77575511
                                  H      -0.26284396   -1.88840238    0.99556971
                                  H      -2.18639696   -0.81327590    0.83508536
                                  H      -3.77036870    0.22560086   -1.57312199
                                  H      -4.48612013   -0.39141797   -0.07174634
                                  H      -2.64439268    2.04641598   -0.30206953
                                  H      -4.39788184    2.06307772   -0.06860114
                                  H      -3.34536255    1.42469609    1.20573587""")
        atom1 = spc_4.mol.atoms[9]  # this is the C atom at the S, O, H, and C junction
        atom2a = spc_4.mol.atoms[10]  # C
        atom2b = spc_4.mol.atoms[8]  # O
        atom2c = spc_4.mol.atoms[12]  # S
        atom2d = spc_4.mol.atoms[21]  # H

        top, top_has_heavy_atoms = common.determine_top_group_indices(spc_4.mol, atom1, atom2a)
        self.assertEqual(len(top), 7)
        self.assertTrue(top_has_heavy_atoms)

        top, top_has_heavy_atoms = common.determine_top_group_indices(spc_4.mol, atom1, atom2b)
        self.assertEqual(len(top), 16)
        self.assertTrue(top_has_heavy_atoms)

        top, top_has_heavy_atoms = common.determine_top_group_indices(spc_4.mol, atom1, atom2c)
        self.assertEqual(len(top), 2)
        self.assertTrue(top_has_heavy_atoms)

        top, top_has_heavy_atoms = common.determine_top_group_indices(spc_4.mol, atom1, atom2d)
        self.assertEqual(top, [22])
        self.assertFalse(top_has_heavy_atoms)  # H

    def test_extremum_list(self):
        """Test the extremum_list() function"""
        lst = []
        min_lst = common.extremum_list(lst)
        self.assertIsNone(min_lst)

        lst = [None]
        min_lst = common.extremum_list(lst)
        self.assertIsNone(min_lst)

        lst = [None, None]
        min_lst = common.extremum_list(lst)
        self.assertIsNone(min_lst)

        lst = [0]
        min_lst = common.extremum_list(lst)
        self.assertEqual(min_lst, 0)

        lst = [-8]
        min_lst = common.extremum_list(lst)
        self.assertEqual(min_lst, -8)

        lst = [-8, -80]
        min_lst = common.extremum_list(lst)
        self.assertEqual(min_lst, -80)

        lst = [-8, None]
        min_lst = common.extremum_list(lst)
        self.assertEqual(min_lst, -8)

        lst = [-8, -8, -8, -8]
        min_lst = common.extremum_list(lst)
        self.assertEqual(min_lst, -8)

        lst = [-8, None, None, 100, -79, None]
        min_lst = common.extremum_list(lst)
        self.assertEqual(min_lst, -79)

        lst = [-8, None, None, 100, -79, None]
        max_lst = common.extremum_list(lst, return_min=False)
        self.assertEqual(max_lst, 100)

    def test_get_get_extremum_index(self):
        """Test the get_extremum_index() function."""
        lst = []
        extremum_index = common.get_extremum_index(lst)
        self.assertIsNone(extremum_index)

        lst = [None]
        extremum_index = common.get_extremum_index(lst)
        self.assertIsNone(extremum_index)

        lst = [None, None]
        extremum_index = common.get_extremum_index(lst)
        self.assertIsNone(extremum_index)

        lst = [100]
        extremum_index = common.get_extremum_index(lst)
        self.assertEqual(extremum_index, 0)

        lst = [-8, -80]
        extremum_index = common.get_extremum_index(lst)
        self.assertEqual(extremum_index, 1)

        lst = [-8, None]
        extremum_index = common.get_extremum_index(lst)
        self.assertEqual(extremum_index, 0)

        lst = [-8, -8, -8, -8]
        extremum_index = common.get_extremum_index(lst)
        self.assertEqual(extremum_index, 0)

        lst = [-8, None, None, 100, -79, None]
        extremum_index = common.get_extremum_index(lst)
        self.assertEqual(extremum_index, 4)

        lst = [-8, None, None, 100, -79, None]
        extremum_index = common.get_extremum_index(lst, return_min=False)
        self.assertEqual(extremum_index, 3)

        lst = [8, None, 0, 100, 79, None]
        extremum_index = common.get_extremum_index(lst, skip_values=[0])
        self.assertEqual(extremum_index, 0)

    def test_sum_list_entries(self):
        """Test the sum_list_entries() function."""
        lst = list()
        self.assertEqual(common.sum_list_entries(lst), 0)

        lst = [1]
        self.assertEqual(common.sum_list_entries(lst), 1)

        lst = [-5.26, 7.8]
        self.assertEqual(common.sum_list_entries(lst), 2.54)

        lst = [-5.26, 7.8, None]
        self.assertEqual(common.sum_list_entries(lst), None)

        lst = [-5.26, 7.8, 'string']
        self.assertEqual(common.sum_list_entries(lst), None)

        lst = [-2, 6]
        self.assertEqual(common.sum_list_entries(lst, multipliers=[2, 1.5]), 5.0)

        lst = [-2, 6, 1]
        self.assertEqual(common.sum_list_entries(lst, multipliers=[2, 1.5]), 6.0)

    def test_key_by_val(self):
        """Test the key_by_val() function."""
        d = {1: 5, 2: 8}
        self.assertEqual(common.key_by_val(d, 8), 2)

        d = {1: 5, 2: 8, 5: 8}
        self.assertIn(common.key_by_val(d, 8), [2, 5])

        d = {1: 5, 2: None, 3: 9}
        self.assertEqual(common.key_by_val(d, 9), 3)
        self.assertEqual(common.key_by_val(d, None), 2)

        d = {1: 5, 2: 'X', 3: 9}
        self.assertEqual(common.key_by_val(d, 9), 3)
        self.assertEqual(common.key_by_val(d, 'X'), 2)

        d = {1: 5, 2: 'X8', 3: 9}
        self.assertEqual(common.key_by_val(d, 8), 2)

        with self.assertRaises(ValueError):
            common.key_by_val(d, 10)

    def test_almost_equal_lists(self):
        """Test the almost_equal_lists() function."""
        l1 = [0]
        l2 = [0]
        self.assertTrue(common.almost_equal_lists(l1, l2))

        l1, l2 = [0.0000000001], [0]
        l1, l2 = [0.0000000001], [0]
        self.assertTrue(common.almost_equal_lists(l1, l2))

        l1 = [[1, 2.0000000005], [3, 5]]
        l2 = [[1, 2],            [3, 5.00000001]]
        self.assertTrue(common.almost_equal_lists(l1, l2))

        l1 = [[1, 2.005], [3, 5]]
        l2 = [[1, 2],     [3, 5.01]]
        self.assertTrue(common.almost_equal_lists(l1, l2, rtol=0.01, atol=0.1))

        l1 = [[1, 6], [3, 5]]
        l2 = [[1, 2], [3, 5.01]]
        self.assertFalse(common.almost_equal_lists(l1, l2, rtol=0.01, atol=0.1))

        l1 = [[1, 2], [3, 5],    [4, 8]]
        l2 = [[1, 2], [3, 5.01], [4, 500]]
        self.assertFalse(common.almost_equal_lists(l1, l2, rtol=0.01, atol=0.1))

        l1 = [[1, [2, 10, (8, 9.9005)]], [3, 5]]
        l2 = [[1, [2, 10, (8, 9.9)]],    [3, 5]]
        self.assertTrue(common.almost_equal_lists(l1, l2, rtol=0.01, atol=0.1))

        l1 = [[1, [2, 10, (8, 9.9005)]], [3, 5]]
        l2 = [[1, [2, 10, (8, 999.9)]],  [3, 5]]
        self.assertFalse(common.almost_equal_lists(l1, l2, rtol=0.01, atol=0.1))

    def test_initialize_job_with_given_job_type(self):
        """Test the initialize_job_types() function"""
        job_types = {'conf_opt': False, 'opt': True, 'fine': True, 'freq': True, 'sp': False, 'rotors': False, 'irc': True}
        job_types_expected = copy.deepcopy(self.default_job_types)
        job_types_expected.update(job_types)
        job_types_initialized = common.initialize_job_types(job_types)
        self.assertEqual(job_types_expected, job_types_initialized)

    def test_initialize_job_with_empty_job_type(self):
        """Test the initialize_job_types() function"""
        job_types = {}
        job_types_expected = copy.deepcopy(self.default_job_types)
        job_types_expected.update(job_types)
        job_types_initialized = common.initialize_job_types(job_types)
        self.assertEqual(job_types_expected, job_types_initialized)

    def test_initialize_job_with_bde_job_type(self):
        """Test the initialize_job_types() function"""
        job_types = {'bde': True}
        job_types_expected = copy.deepcopy(self.default_job_types)
        job_types_expected.update(job_types)
        job_types_initialized = common.initialize_job_types(job_types)
        self.assertEqual(job_types_expected, job_types_initialized)

    def test_initialize_job_types_does_not_mutate_global(self):
        """Test that initialize_job_types() does not mutate the module-level default_job_types dict"""
        default_before = copy.deepcopy(common.default_job_types)
        common.initialize_job_types(None)
        common.initialize_job_types(None, specific_job_type='bde')
        self.assertIn('fine_grid', common.default_job_types)
        self.assertEqual(default_before, common.default_job_types)

    def test_initialize_job_with_specific_job_type(self):
        """Test the initialize_job_types() function"""
        specific_job_type = 'freq'
        specific_job_type_expected = {job_type: False for job_type in self.default_job_types.keys()}
        specific_job_type_expected[specific_job_type] = True
        specific_job_type_initialized = common.initialize_job_types({}, specific_job_type=specific_job_type)
        self.assertEqual(specific_job_type_expected, specific_job_type_initialized)

    def test_initialize_job_with_conflict_job_type(self):
        """Test the initialize_job_types() function"""
        specific_job_type = 'sp'
        conflict_job_type = {'bde': True}
        specific_job_type_expected = {job_type: False for job_type in self.default_job_types.keys()}
        specific_job_type_expected[specific_job_type] = True
        specific_job_type_initialized = common.initialize_job_types(conflict_job_type,
                                                                    specific_job_type=specific_job_type)
        self.assertEqual(specific_job_type_expected, specific_job_type_initialized)

    def test_initialize_job_with_specific_bde_job_type(self):
        """Test the initialize_job_types() function"""
        specific_job_type = 'bde'
        bde_default = {'opt': True, 'fine': True, 'freq': True, 'sp': True, 'bde': True}
        specific_job_type_expected = {job_type: False for job_type in self.default_job_types.keys()}
        specific_job_type_expected.update(bde_default)
        specific_job_type_initialized = common.initialize_job_types({}, specific_job_type=specific_job_type)
        self.assertEqual(specific_job_type_expected, specific_job_type_initialized)

    def test_initialize_job_with_not_supported_job_type(self):
        """Test the initialize_job_types() function"""
        with self.assertRaises(InputError):
            job_types = {'fake_job': True}
            common.initialize_job_types(job_types)
        with self.assertRaises(InputError):
            specific_job_type = 'fake_job_type'
            common.initialize_job_types({}, specific_job_type=specific_job_type)

    def test_sort_two_lists_by_the_first(self):
        """Test the sort_two_lists_by_the_first function"""
        list1 = [5, 2, 8, 1, 0]
        list2 = ['D', 'C', 'E', 'B', 'A']
        list1, list2 = common.sort_two_lists_by_the_first(list1, list2)
        self.assertEqual(list1, [0, 1, 2, 5, 8])
        self.assertEqual(list2, ['A', 'B', 'C', 'D', 'E'])

        list1 = [-402175.42413054925, -402175.42413054925, -402175.42413054925]
        list2 = [
            {'symbols': ('O', 'C', 'C', 'H', 'H', 'H'), 'isotopes': (16, 12, 12, 1, 1, 1),
             'coords': ((1.289877, -1.027889, -0.472673), (-0.705088, 0.018405, 0.167196),
                        (0.681617, 0.004981, -0.157809), (-1.21258, 0.938155, 0.439627),
                        (-1.264105, -0.911112, 0.141353), (1.210279, 0.97746, -0.117693))},
            {'symbols': ('O', 'C', 'C', 'H', 'H', 'H'), 'isotopes': (16, 12, 12, 1, 1, 1),
             'coords': ((1.438259, -0.905929, 0.233373), (-0.722557, -0.021223, 0.05388),
                        (0.695838, 0.042156, -0.059689), (-1.184869, -0.935184, 0.411808),
                        (-1.348775, 0.824904, -0.209994), (1.122104, 0.995276, -0.429377))},
            {'symbols': ('O', 'C', 'C', 'H', 'H', 'H'), 'isotopes': (16, 12, 12, 1, 1, 1),
             'coords': ((-1.097258, 1.288817, 0.280596), (0.66579, -0.163586, -0.235383),
                        (-0.646392, 0.135474, 0.230984), (1.308294, 0.646397, -0.564452),
                        (1.03492, -1.183579, -0.268027), (-1.265354, -0.723524, 0.556282))}]
        list1, list2 = common.sort_two_lists_by_the_first(list1, list2)
        self.assertEqual(list1, [-402175.42413054925, -402175.42413054925, -402175.42413054925])
        self.assertEqual(list2, [
            {'symbols': ('O', 'C', 'C', 'H', 'H', 'H'), 'isotopes': (16, 12, 12, 1, 1, 1),
             'coords': ((1.289877, -1.027889, -0.472673), (-0.705088, 0.018405, 0.167196),
                        (0.681617, 0.004981, -0.157809), (-1.21258, 0.938155, 0.439627),
                        (-1.264105, -0.911112, 0.141353), (1.210279, 0.97746, -0.117693))},
            {'symbols': ('O', 'C', 'C', 'H', 'H', 'H'), 'isotopes': (16, 12, 12, 1, 1, 1),
             'coords': ((1.438259, -0.905929, 0.233373), (-0.722557, -0.021223, 0.05388),
                        (0.695838, 0.042156, -0.059689), (-1.184869, -0.935184, 0.411808),
                        (-1.348775, 0.824904, -0.209994), (1.122104, 0.995276, -0.429377))},
            {'symbols': ('O', 'C', 'C', 'H', 'H', 'H'), 'isotopes': (16, 12, 12, 1, 1, 1),
             'coords': ((-1.097258, 1.288817, 0.280596), (0.66579, -0.163586, -0.235383),
                        (-0.646392, 0.135474, 0.230984), (1.308294, 0.646397, -0.564452),
                        (1.03492, -1.183579, -0.268027), (-1.265354, -0.723524, 0.556282))}])

        list1 = [-293712.44825524034, -293712.4484442763, -293719.9392868027]
        list2 = [
            {'symbols': ('N', 'N', 'H', 'H', 'H', 'H'), 'isotopes': (14, 14, 1, 1, 1, 1),
             'coords': ((0.626959, 0.049055, 0.398851), (-0.627579, -0.002911, -0.40088),
                        (1.135191, 0.833831, -0.015525), (1.156572, -0.755054, 0.054181),
                        (-1.135811, -0.787687, 0.013496), (-1.157192, 0.801198, -0.056209))},
            {'symbols': ('N', 'N', 'H', 'H', 'H', 'H'), 'isotopes': (14, 14, 1, 1, 1, 1),
             'coords': ((0.650715, 0.034647, 0.359727), (-0.650716, -0.034614, -0.359727),
                        (1.181164, -0.741554, -0.042786), (1.107, 0.847165, -0.061582),
                        (-1.106969, -0.847181, 0.061521), (-1.181193, 0.741537, 0.042846))},
            {'symbols': ('N', 'N', 'H', 'H', 'H', 'H'), 'isotopes': (14, 14, 1, 1, 1, 1),
             'coords': ((-0.679412, 0.224819, -0.236977), (0.680753, -0.233287, -0.22462),
                        (-0.974999, 0.570328, 0.676502), (-1.260937, -0.580211, -0.451942),
                        (1.263604, 0.56338, -0.465582), (0.970991, -0.54503, 0.702618))}]
        list1, list2 = common.sort_two_lists_by_the_first(list1, list2)
        self.assertEqual(list1, [-293719.9392868027, -293712.4484442763, -293712.44825524034])
        self.assertEqual(list2, [
            {'isotopes': (14, 14, 1, 1, 1, 1), 'symbols': ('N', 'N', 'H', 'H', 'H', 'H'),
             'coords': ((-0.679412, 0.224819, -0.236977), (0.680753, -0.233287, -0.22462),
                        (-0.974999, 0.570328, 0.676502), (-1.260937, -0.580211, -0.451942),
                        (1.263604, 0.56338, -0.465582), (0.970991, -0.54503, 0.702618))},
            {'isotopes': (14, 14, 1, 1, 1, 1), 'symbols': ('N', 'N', 'H', 'H', 'H', 'H'),
             'coords': ((0.650715, 0.034647, 0.359727), (-0.650716, -0.034614, -0.359727),
                        (1.181164, -0.741554, -0.042786), (1.107, 0.847165, -0.061582),
                        (-1.106969, -0.847181, 0.061521), (-1.181193, 0.741537, 0.042846))},
            {'isotopes': (14, 14, 1, 1, 1, 1), 'symbols': ('N', 'N', 'H', 'H', 'H', 'H'),
             'coords': ((0.626959, 0.049055, 0.398851), (-0.627579, -0.002911, -0.40088),
                        (1.135191, 0.833831, -0.015525), (1.156572, -0.755054, 0.054181),
                        (-1.135811, -0.787687, 0.013496), (-1.157192, 0.801198, -0.056209))}])

        list1 = [5, None, 1]
        list2 = [1, 2, 3]
        list1, list2 = common.sort_two_lists_by_the_first(list1, list2)
        self.assertEqual(list1, [1, 5])
        self.assertEqual(list2, [3, 1])

        list1 = [None, None, None]
        list2 = [1, 2, 3]
        list1, list2 = common.sort_two_lists_by_the_first(list1, list2)
        self.assertEqual(list1, [])
        self.assertEqual(list2, [])

    def test_check_that_all_entries_are_in_list(self):
        """Test the check_that_all_entries_are_in_list() function."""
        list_1 = [2, 5]
        list_2 = [5, 2]
        self.assertTrue(common.check_that_all_entries_are_in_list(list_1, list_2))
        list_1 = [2, 5, 6]
        list_2 = [2, 5]
        self.assertFalse(common.check_that_all_entries_are_in_list(list_1, list_2))
        list_1 = [2, 6]
        list_2 = [2, 5]
        self.assertFalse(common.check_that_all_entries_are_in_list(list_1, list_2))
        list_1 = [(0, 1), (1, 2), (1, 3), (0, 4), (0, 5), (2, 6), (0, 7), (2, 9), (2, 8)]
        list_2 = [(0, 1), (1, 3), (0, 4), (2, 6), (0, 7), (1, 2), (2, 9), (0, 5), (2, 8)]
        self.assertTrue(common.check_that_all_entries_are_in_list(list_1, list_2))

    def test_is_notebook(self):
        """Test whether ARC is being called from an IPython notebook"""
        is_notebook = common.is_notebook()
        self.assertFalse(is_notebook)

    def test_is_str_float(self):
        """Test the is_str_float() function"""
        self.assertTrue(common.is_str_float('123'))
        self.assertTrue(common.is_str_float('.2'))
        self.assertTrue(common.is_str_float('125.84'))
        self.assertTrue(common.is_str_float('6e02'))
        self.assertTrue(common.is_str_float('+1e1'))
        self.assertFalse(common.is_str_float('+1e1e'))
        self.assertFalse(common.is_str_float('text 34'))
        self.assertFalse(common.is_str_float(' '))
        self.assertFalse(common.is_str_float('R1'))
        self.assertFalse(common.is_str_float('D_3_5_7_4'))
        self.assertFalse(common.is_str_float('--'))

    def test_get_finite_float(self):
        """Test the get_finite_float() function"""
        self.assertEqual(common.get_finite_float('125.84'), 125.84)
        self.assertEqual(common.get_finite_float('-6e02'), -600.0)
        self.assertEqual(common.get_finite_float(' -39.778648884742 '), -39.778648884742)
        for value in ['NaN', 'nan', 'inf', '-inf', 'Infinity', '********', 'energy', ' ', '', None]:
            self.assertIsNone(common.get_finite_float(value), msg=repr(value))

    def test_is_str_int(self):
        """Test the is_str_int() function"""
        self.assertTrue(common.is_str_int('0'))
        self.assertTrue(common.is_str_int('123'))
        self.assertTrue(common.is_str_int('+123'))
        self.assertTrue(common.is_str_int('-123'))
        self.assertFalse(common.is_str_int('6e02'))
        self.assertFalse(common.is_str_int('+1e1'))
        self.assertFalse(common.is_str_int('+1e1e'))
        self.assertFalse(common.is_str_int('text 34'))
        self.assertFalse(common.is_str_int(' '))
        self.assertFalse(common.is_str_int('R1'))
        self.assertFalse(common.is_str_int('D_3_5_7_4'))
        self.assertFalse(common.is_str_int('.2'))
        self.assertFalse(common.is_str_int('.0'))
        self.assertFalse(common.is_str_int('125.84'))
        self.assertFalse(common.is_str_int('0.0'))

    def test_clean_text(self):
        """Test the clean_text() function"""
        self.assertEqual(common.clean_text('R1'), 'R1')
        self.assertEqual(common.clean_text('   D_3_5_7_4"\n'), 'D_3_5_7_4')
        self.assertEqual(common.clean_text('"OR{Cd_Cdd, Cdd_Cd, Cd_Cd, Sd_Cd, N1dc_N5ddc, N3d_Cd}",\n    '),
                         'OR{Cd_Cdd, Cdd_Cd, Cd_Cd, Sd_Cd, N1dc_N5ddc, N3d_Cd}')
        self.assertEqual(common.clean_text('\n"""\n1 *1 Cd        u0 {2,D} {3,S} {4,S}\n2 *2 Cdd       u0 {1,D} {5,D}\n3    H         u0 {1,S}\n4    H         u0 {1,S}\n5    [O2d,S2d] u0 {2,D}\n""",\n    '),
                         """1 *1 Cd        u0 {2,D} {3,S} {4,S}
2 *2 Cdd       u0 {1,D} {5,D}
3    H         u0 {1,S}
4    H         u0 {1,S}
5    [O2d,S2d] u0 {2,D}""")

    def test_join_stream_lines(self):
        """Test the join_stream_lines() function"""
        self.assertEqual(common.join_stream_lines(None), '')
        self.assertEqual(common.join_stream_lines([]), '')
        self.assertEqual(common.join_stream_lines(''), '')
        self.assertEqual(common.join_stream_lines('  qstat: cannot connect to server  '),
                         'qstat: cannot connect to server')
        self.assertEqual(common.join_stream_lines(['qstat: cannot connect to server\n',
                                                   'qstat: Connection refused\n']),
                         'qstat: cannot connect to server qstat: Connection refused')
        self.assertEqual(common.join_stream_lines(('a', 'b')), 'a b')
        self.assertEqual(common.join_stream_lines([b'qstat: cannot connect to server\n']),
                         'qstat: cannot connect to server')
        self.assertEqual(common.join_stream_lines(b'qstat: cannot connect to server'),
                         'qstat: cannot connect to server')
        self.assertEqual(common.join_stream_lines([b'\xff invalid utf-8']), '� invalid utf-8')

    def test_get_element_mass(self):
        """Test determining the mass of an atom"""
        self.assertEqual(common.get_element_mass('H'), (1.00782503224, 1))
        self.assertEqual(common.get_element_mass('C'), (12.0000000, 6))
        self.assertEqual(common.get_element_mass('C', 13), (13.00335483507, 6))
        self.assertEqual(common.get_element_mass('O'), (15.99491461957, 8))

    def test_count_electrons(self):
        """Test counting the electrons of a chemical composition"""
        self.assertEqual(common.count_electrons(('C', 'H', 'H', 'H', 'H')), 10)
        self.assertEqual(common.count_electrons(('O', 'H')), 9)
        self.assertEqual(common.count_electrons(tuple()), 0)
        self.assertEqual(common.count_electrons(('O', 'H'), charge=-1), 10)
        self.assertEqual(common.count_electrons(('C', 'H', 'H', 'H', 'H'), charge=1), 9)
        self.assertEqual(common.count_electrons(('N', 'H', 'H', 'H', 'H'), charge=1), 10)
        self.assertEqual(common.count_electrons(['C', 'C', 'H', 'H', 'H', 'H', 'H', 'H']), 18)

    def test_count_electrons_unrecognized_symbol(self):
        """Test that counting the electrons of an unrecognized atom symbol raises an error"""
        with self.assertRaises(SpeciesError) as cm:
            common.count_electrons(('O', 'Xx'))
        self.assertIn('Could not identify atom symbol Xx.', str(cm.exception))
        with self.assertRaises(SpeciesError) as cm:
            common.count_electrons(('O', 'Xx'), label='spc1')
        self.assertIn('Could not identify atom symbol Xx of species spc1.', str(cm.exception))

    def test_is_multiplicity_parity_valid(self):
        """Test checking the parity of an electron count against a spin multiplicity"""
        self.assertTrue(common.is_multiplicity_parity_valid(n_electrons=16, multiplicity=1))
        self.assertTrue(common.is_multiplicity_parity_valid(n_electrons=16, multiplicity=3))
        self.assertFalse(common.is_multiplicity_parity_valid(n_electrons=16, multiplicity=2))
        self.assertTrue(common.is_multiplicity_parity_valid(n_electrons=17, multiplicity=2))
        self.assertTrue(common.is_multiplicity_parity_valid(n_electrons=17, multiplicity=4))
        self.assertFalse(common.is_multiplicity_parity_valid(n_electrons=17, multiplicity=1))
        self.assertTrue(common.is_multiplicity_parity_valid(n_electrons=7, multiplicity=4))
        self.assertFalse(common.is_multiplicity_parity_valid(n_electrons=7, multiplicity=3))

    def test_get_atom_radius(self):
        """Test determining the covalent radius of an atom"""
        self.assertEqual(common.get_atom_radius('C'), 0.76)
        self.assertEqual(common.get_atom_radius('S'), 1.05)
        self.assertEqual(common.get_atom_radius('O'), 0.66)
        self.assertEqual(common.get_atom_radius('H'), 0.31)
        self.assertEqual(common.get_atom_radius('N'), 0.71)
        self.assertIsNone(common.get_atom_radius('wrong'))

    def test_get_single_bond_length(self):
        """Test getting an approximation for a single bond length"""
        self.assertEqual(common.get_single_bond_length('C', 'C'), 1.54)
        self.assertEqual(common.get_single_bond_length('C', 'O'), 1.43)
        self.assertEqual(common.get_single_bond_length('O', 'C'), 1.43)
        self.assertEqual(common.get_single_bond_length('P', 'Si'), 2.22)
        self.assertEqual(common.get_single_bond_length('N', 'N'), 1.45)
        self.assertEqual(common.get_single_bond_length('N', 'N', 1, 1), 1.81)
        self.assertEqual(common.get_single_bond_length('N', 'O', 1, -1), 1.2)
        self.assertEqual(common.get_single_bond_length('N', 'N', 1, 0), 1.45)
        self.assertEqual(common.get_single_bond_length('N', 'N', 0, -1), 1.45)
        self.assertEqual(common.get_single_bond_length('Xx', 'Yy'), 1.75)  # default value for unknown elements

    def test_distance_matrix(self):
        """Test computing a Euclidean distance matrix between rows of two arrays"""
        # trivial: a single atom
        a = np.array([[0.0, 0.0, 0.0]])
        np.testing.assert_array_equal(common.distance_matrix(a=a, b=a), np.zeros((1, 1)))

        # trivial: two atoms
        a = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_array_equal(common.distance_matrix(a=a, b=a), np.array([[0.0, 1.0], [1.0, 0.0]]))

        # normal case
        a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        b = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        expected = np.array([[0.0, 1.0], [1.0, np.sqrt(2)], [2.0, 1.0]])
        np.testing.assert_allclose(common.distance_matrix(a=a, b=b), expected)

        # non-square: a and b of different lengths (M != N)
        a = np.random.rand(5, 3)
        b = np.random.rand(3, 3)
        dmat = common.distance_matrix(a=a, b=b)
        self.assertEqual(dmat.shape, (5, 3))

        # extreme/error case: ValueError on mismatched inner dimensions
        a = np.array([[0.0, 0.0, 0.0]])
        b = np.array([[0.0, 0.0]])
        with self.assertRaises(ValueError):
            common.distance_matrix(a=a, b=b)

    def test_get_bonds_from_dmat(self):
        """test getting bonds from a distance matrix"""
        dmat_1 = np.array([[0, 5, 2],
                           [5, 0, 5],
                           [2, 5, 0]])
        dmat_bonds_1 = common.get_bonds_from_dmat(dmat=dmat_1, elements=['C', 'C', 'H'])
        self.assertEqual(dmat_bonds_1, [(0, 2)])
        dmat_2 = np.array([[0, 1, 2],
                           [1, 0, 5],
                           [2, 5, 0]])
        dmat_bonds_2 = common.get_bonds_from_dmat(dmat=dmat_2, elements=['C', 'C', 'H'])
        self.assertEqual(dmat_bonds_2, [(0, 1), (0, 2)])

        h2_xyz = {'symbols': ('H', 'H'), 'isotopes': (1, 1), 'coords': ((0.0, 0.0, 0.371517), (0.0, 0.0, -0.371517))}
        bonds = common.get_bonds_from_dmat(dmat=converter.xyz_to_dmat(h2_xyz), elements=h2_xyz['symbols'])
        self.assertEqual(bonds, [(0, 1)])

        nh3_xyz = {'symbols': ('N', 'H', 'H', 'H'), 'isotopes': (14, 1, 1, 1),
                   'coords': ((0.0006492354002636227, -0.0009969784288894215, 0.2955929244020652),
                              (-0.4178660616416419, 0.842103963871788, -0.09477452075659776),
                              (-0.5203922802597125, -0.7822529247012627, -0.10002797449860866),
                              (0.9376091065010891, -0.05885406074163403, -0.10079042914685925))}
        nh3_dmat = converter.xyz_to_dmat(nh3_xyz)
        bonds = common.get_bonds_from_dmat(dmat=nh3_dmat, elements=nh3_xyz['symbols'])
        self.assertTrue(common.check_that_all_entries_are_in_list(bonds, [(0, 1), (0, 2), (0, 3)]))

        with self.assertRaises(ValueError):
            common.get_bonds_from_dmat(dmat=nh3_dmat, elements=h2_xyz['symbols'])

        c5diol_xyz = {'symbols': ('O', 'C', 'C', 'C', 'C', 'C', 'O', 'H', 'H', 'H', 'H', 'H', 'H',
                                  'H', 'H', 'H', 'H', 'H', 'H'),
                      'isotopes': (16, 12, 12, 12, 12, 12, 16, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
                      'coords': ((-0.7424236292317568, 1.8880948990185775, 0.7094655459117919),
                                 (-1.69936658455501, 0.8765955319978836, 0.4418752644358258),
                                 (-2.319641524664334, 0.9851238322799277, -0.9492998396013165),
                                 (-1.3604476725233865, 0.7009204927719811, -2.110341289097591),
                                 (-0.17304644597340518, 1.6519684539247455, -2.3046019185178146),
                                 (-0.5560182128159811, 3.1121210696379262, -2.521968614455213),
                                 (-0.9988904149050924, 3.70111326206134, -1.3039774797343486),
                                 (-0.9305849561093252, 2.65049516982463, 0.11982419502552191),
                                 (-1.2151825911022744, -0.09577045040706897, 0.5762170967451388),
                                 (-2.486206440387856, 0.9626947162342055, 1.1982005901051487),
                                 (-2.7806693858193388, 1.9695584826317185, -1.0803901927484965),
                                 (-3.136574179993242, 0.254842775339988, -1.0090088874510745),
                                 (-0.9675452279527998, -0.3176192411324763, -1.9980855151799954),
                                 (-1.9486132279848114, 0.696520542998205, -3.037240645079648),
                                 (0.5124481026165748, 1.565276995656951, -1.4550836995590979),
                                 (0.3805701966789545, 1.309740628333202, -3.187871325120396),
                                 (0.31874961995347606, 3.6737255646101694, -2.865553968557727),
                                 (-1.348690242126151, 3.20647349995194, -3.2707873365181532),
                                 (-1.150962458565406, 4.645286501517968, -1.4926167602923543))}
        bonds = common.get_bonds_from_dmat(dmat=converter.xyz_to_dmat(c5diol_xyz), elements=c5diol_xyz['symbols'])
        self.assertTrue(common.check_that_all_entries_are_in_list(
            bonds, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (0, 7), (1, 8), (1, 9), (2, 10), (2, 11), (3, 12),
                    (3, 13), (4, 14), (4, 15), (5, 16), (5, 17), (6, 18)]))

        b_butenyl_xyz = {'symbols': ('C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C',
                                     'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                         'isotopes': (12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
                         'coords': ((0.8655718620447994, 0.8820146741298858, 0.6342160188049014),
                                    (2.109490186955037, 1.5144936515720024, 0.7124665459461635),
                                    (3.2522460147647636, 0.8618658053950043, 0.2591221025405695),
                                    (3.149570117424174, -0.4205928124241902, -0.27342876680717765),
                                    (1.9042194677600208, -1.0525100004662034, -0.35083860728394395),
                                    (0.7469984057387592, -0.4111809393224403, 0.10593633654400356),
                                    (-0.5847931386940496, -1.0193653172210266, 0.04460380361543761),
                                    (-0.8598047575202332, -2.429670891753131, -0.3614475690227426),
                                    (-1.1995427451661047, -2.5222594273301895, -1.820341604424373),
                                    (-2.3740862642155256, -2.9533459439072502, -2.2991437127263556),
                                    (-0.012465784856138728, 1.4130728619474153, 0.9952277243928566),
                                    (2.1829285341042826, 2.5163305471162896, 1.1271343450678533),
                                    (4.220236118638911, 1.3520410174671271, 0.31838735197853474),
                                    (4.038805315598044, -0.9321031172214398, -0.6326693440561406),
                                    (1.8625691696491857, -2.0484987888810378, -0.781876812936419),
                                    (-1.4405845087338476, -0.38162927917308864, 0.24463988010176366),
                                    (-0.014567136918820167, -3.089411321381447, -0.1405634825429265),
                                    (-1.6921909786924387, -2.8018003350298124, 0.24897564165176247),
                                    (-0.42576149750456516, -2.219250874579489, -2.5232375475370903),
                                    (-2.5542078891776994, -2.996143835485984, -3.368970805863449),
                                    (-3.1787270916846255, -3.26780621963705, -1.641942110891295))}
        bonds = common.get_bonds_from_dmat(dmat=converter.xyz_to_dmat(b_butenyl_xyz), elements=b_butenyl_xyz['symbols'])
        self.assertTrue(common.check_that_all_entries_are_in_list(
            bonds, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (0, 10),
                    (1, 11), (2, 12), (3, 13), (4, 14), (6, 15), (7, 16), (7, 17), (8, 18), (9, 19), (9, 20)]))

        # TS N2H3 + NH2 perturbation 1
        ts_n3h5_1_xyz = {'symbols': ('N', 'H', 'H', 'N', 'H', 'H', 'N', 'H'), 'isotopes': (14, 1, 1, 14, 1, 1, 14, 1),
                         'coords': ((-0.424886, 0.694403, -0.092695), (-0.473966, 1.196384, 0.779312),
                                    (0.050017, 0.609187, -0.289804), (-1.230175, -0.49518, -0.005872),
                                    (-1.816882, -0.464956, 0.807105), (-1.846181, -0.503768, -0.816157),
                                    (1.943069, -0.169246, -0.067924), (1.737758, -0.876687, 0.671382))}
        bonds = common.get_bonds_from_dmat(dmat=converter.xyz_to_dmat(ts_n3h5_1_xyz), elements=ts_n3h5_1_xyz['symbols'], n_fragments=2)
        self.assertTrue(common.check_that_all_entries_are_in_list(bonds, [(0, 1), (0, 2), (0, 3), (3, 4), (3, 5), (6, 7)]))

        # TS N2H3 + NH2 perturbation 2
        ts_n3h5_2_xyz = {'symbols': ('N', 'H', 'H', 'N', 'H', 'H', 'N', 'H'), 'isotopes': (14, 1, 1, 14, 1, 1, 14, 1),
                         'coords': ((-0.468986, 0.665003, -0.092695), (-0.415166, 1.078784, 0.852812),
                                    (1.402417, 0.109387, -0.172204), (-1.230175, -0.43638, -0.005872),
                                    (-1.816882, -0.538456, 0.821805), (-1.713881, -0.636068, -0.874957),
                                    (1.869569, -0.139846, -0.082624), (1.737758, -0.832587, 0.656682))}
        bonds = common.get_bonds_from_dmat(dmat=converter.xyz_to_dmat(ts_n3h5_2_xyz), elements=ts_n3h5_2_xyz['symbols'], n_fragments=2)
        self.assertTrue(common.check_that_all_entries_are_in_list(bonds, [(0, 1), (0, 3), (3, 4), (3, 5), (2, 6), (6, 7)]))

        # TS C3 intra H migration 1
        ts_c3_intra_h_1_xyz = {'symbols': ('C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                               'isotopes': (12, 12, 12, 1, 1, 1, 1, 1, 1, 1),
                               'coords': ((1.524852, 0.591965, -0.276141), (0.15624659, -0.07605135, -0.22609488),
                                          (-1.00575771, 0.59324294, 0.32280653), (0.11884265, -1.16827906, -0.35326306),
                                          (2.19484, 0.138175, -1.010532), (1.441557, 1.657406, -0.52194235),
                                          (-0.290061, 0.790224, -0.88231488), (2.00176129, 0.53979971, 0.708471),
                                          (-1.84853706, 0.023846, 0.73488606), (-0.89616871, 1.61707229, 0.73243706))}
        bonds = common.get_bonds_from_dmat(dmat=converter.xyz_to_dmat(ts_c3_intra_h_1_xyz), elements=ts_c3_intra_h_1_xyz['symbols'])
        self.assertTrue(common.check_that_all_entries_are_in_list(
            bonds, [(0, 1), (1, 2), (1, 3), (0, 4), (0, 5), (1, 6), (0, 7), (2, 8), (2, 9)]))

        # TS C3 intra H migration 2
        ts_c3_intra_h_2_xyz = {'symbols': ('C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                               'isotopes': (12, 12, 12, 1, 1, 1, 1, 1, 1, 1),
                               'coords': ((1.524852, 0.591965, -0.276141), (0.20330541, -0.06428665, -0.29668312),
                                          (-0.98222829, 0.62853706, 0.40515947), (0.13060735, -1.13298494, -0.31796894),
                                          (2.19484, 0.138175, -1.010532), (1.441557, 1.657406, -0.51017765),
                                          (-1.290061, 0.190224, -0.95290312), (2.02529071, 0.51627029, 0.708471),
                                          (-1.81324294, 0.023846, 0.69959194), (-0.87263929, 1.64060171, 0.69714294))}
        bonds = common.get_bonds_from_dmat(dmat=converter.xyz_to_dmat(ts_c3_intra_h_2_xyz), elements=ts_c3_intra_h_2_xyz['symbols'])
        self.assertTrue(common.check_that_all_entries_are_in_list(
            bonds, [(0, 1), (1, 2), (1, 3), (0, 4), (0, 5), (0, 7), (2, 8), (2, 9), (2, 6)]))

        # TS C3 intra H migration 3
        ts_c3_intra_h_3_xyz = {'symbols': ('C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                               'isotopes': (12, 12, 12, 1, 1, 1, 1, 1, 1, 1),
                               'coords': ((0.52243, -0.940297, -0.553226),
                                          (0.0853459676972449, 0.19778650807568876, 0.2683129515458674),
                                          (-0.9372640161513774, 1.2163625242270664, 0.11038855652982141),
                                          (0.3409084755398544, 0.08505557338043682, 1.4489635733804367),
                                          (1.487662, -1.382626, -0.294747), (0.581946, -0.596182, -1.5863334755398544),
                                          (0.8060955791123762, 1.1427712525325744, -0.04576614676087361),
                                          (-0.2413660489202912, -1.7526210489202914, -0.530005),
                                          (-1.4459875733804366, 1.71243, 0.7424384266195632),
                                          (-1.3369720489202912, 1.1281310489202914, -1.0204525733804366))}
        bonds = common.get_bonds_from_dmat(dmat=converter.xyz_to_dmat(ts_c3_intra_h_3_xyz), elements=ts_c3_intra_h_3_xyz['symbols'])
        self.assertTrue(common.check_that_all_entries_are_in_list(
            bonds, [(0, 1), (1, 2), (0, 4), (0, 5), (0, 7), (2, 8), (1, 3), (1, 6), (2, 9)]))
        ts_c3_intra_h_4_xyz = {'symbols': ('C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                               'isotopes': (12, 12, 12, 1, 1, 1, 1, 1, 1, 1),
                               'coords': ((0.52243, -0.940297, -0.553226),
                                          (0.22391003230275508, 0.16314549192431121, 0.47615904845413265),
                                          (-0.8679819838486225, 1.1124394757729337, -0.13209855652982141),
                                          (0.3509475244601456, 0.0549384266195632, 1.4188464266195633),
                                          (1.487662, -1.382626, -0.294747), (0.581946, -0.596182, -1.5963725244601457),
                                          (-0.04722357911237618, 1.6547627474674258, 0.014468146760873612),
                                          (-0.2212879510797088, -1.7325429510797088, -0.530005),
                                          (-1.4158704266195632, 1.71243, 0.7725555733804368),
                                          (-1.3168939510797086, 1.1080529510797088, -0.9903354266195631))}
        bonds = common.get_bonds_from_dmat(dmat=converter.xyz_to_dmat(ts_c3_intra_h_4_xyz), elements=ts_c3_intra_h_4_xyz['symbols'])
        self.assertTrue(common.check_that_all_entries_are_in_list(
            bonds, [(0, 1), (1, 2), (1, 3), (0, 4), (0, 5), (2, 6), (0, 7), (2, 9), (2, 8)]))
        bonds = common.get_bonds_from_dmat(dmat=converter.xyz_to_dmat(ts_c3_intra_h_4_xyz),
                                           elements=ts_c3_intra_h_4_xyz['symbols'], tolerance=1.5)
        self.assertTrue(common.check_that_all_entries_are_in_list(
            bonds, [(0, 1), (1, 2), (1, 3), (0, 4), (0, 5), (2, 6), (0, 7), (2, 9), (2, 8)]))

        ts_c3_intra_h_4_dmat = np.array([[0.0, 1.53828901, 2.51482024, 2.21561943, 1.09276674, 1.10005089, 2.71682111, 1.08688051, 3.54283303, 2.78745668],
                                         [1.53828901, 0.0, 1.56951093, 0.95734361, 2.14027444, 2.23610266, 1.58480092, 2.19184899, 2.27530511, 2.32755947],
                                         [2.51482024, 1.56951093, 0.0, 2.23819748, 3.43523869, 2.67689685, 0.9946058, 2.94456579, 1.21596442, 0.96856168],
                                         [2.21561943, 0.95734361, 2.23819748, 0.0, 2.50900652, 3.09335795, 2.16569999, 2.70565426, 2.50731248, 3.11366385],
                                         [1.09276674, 2.14027444, 3.43523869, 2.50900652, 0.0, 1.77004086, 3.41719449, 1.76019832, 4.37595784, 3.81482096],
                                         [1.10005089, 2.23610266, 2.67689685, 3.09335795, 1.77004086, 0.0, 2.83855849, 1.75318016, 3.86429556, 2.62245894],
                                         [2.71682111, 1.58480092, 0.9946058, 2.16569999, 3.41719449, 2.83855849, 0.0, 3.43519858, 1.56563605, 1.70897182],
                                         [1.08688051, 2.19184899, 2.94456579, 2.70565426, 1.76019832, 1.75318016, 3.43519858, 0.0, 3.87188972, 3.0791625],
                                         [3.54283303, 2.27530511, 1.21596442, 2.50731248, 4.37595784, 3.86429556, 1.56563605, 3.87188972, 0.0, 1.86624024],
                                         [2.78745668, 2.32755947, 0.96856168, 3.11366385, 3.81482096, 2.62245894, 1.70897182, 3.0791625, 1.86624024, 0.0]], np.float64)
        bonds = common.get_bonds_from_dmat(dmat=ts_c3_intra_h_4_dmat, elements=ts_c3_intra_h_4_xyz['symbols'])
        self.assertTrue(common.check_that_all_entries_are_in_list(
            bonds, [(0, 1), (1, 2), (1, 3), (0, 4), (0, 5), (2, 6), (0, 7), (2, 9), (2, 8)]))

        # TS CH3CH2NH2 + H <=> CH3CHNH2 + H2, dmats generated from two perturbed geometries each in a different direction
        # *1: atom 1 (C atom), *2: atom 5 (abstracted H), *3: atom 10 (abstracting H)
        elements = ['N', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H']
        dmat_1 = [
            [0.0, 1.5090259346402959, 2.5172759431530243, 0.7950770533587272, 1.0474365896134326, 1.8368939426118225,
             1.9540650655179468, 2.8114651959035895, 3.440516794254548, 2.8104289394195154, 3.598392289463991],
            [1.5090259346402959, 0.0, 1.710363447648614, 2.116480215311915, 2.151404555387096, 0.7810219174357843,
             0.969135237808477, 2.376042234476513, 2.2500088284432445, 2.3083024527780127, 2.552810584578915],
            [2.5172759431530243, 1.710363447648614, 0.0, 2.9968112724257634, 2.592021808092268, 1.7983085854153713,
             2.1295983024833713, 1.1037689520168332, 1.1163540804384426, 1.0441400855329384, 3.548417909916891],
            [0.7950770533587272, 2.116480215311915, 2.9968112724257634, 0.0, 1.4595141462779728, 2.5811532604031697,
             2.2626774056563317, 3.017019658938956, 3.945141916042076, 3.3682074787593317, 4.317904523789208],
            [1.0474365896134326, 2.151404555387096, 2.592021808092268, 1.4595141462779728, 0.0, 2.1806906406498605,
             2.81247658444124, 2.9040510974355214, 3.634597633190848, 2.49248375571737, 3.974590190698698],
            [1.8368939426118225, 0.7810219174357843, 1.7983085854153713, 2.5811532604031697, 2.1806906406498605, 0.0,
             1.7052235065299475, 2.7148348360817702, 2.2600210076633855, 2.076081769677702, 2.0384600329293936],
            [1.9540650655179468, 0.969135237808477, 2.1295983024833713, 2.2626774056563317, 2.81247658444124,
             1.7052235065299475, 0.0, 2.459312625277458, 2.4734530668131622, 2.9860874132892476, 3.080568847606993],
            [2.8114651959035895, 2.376042234476513, 1.1037689520168332, 3.017019658938956, 2.9040510974355214,
             2.7148348360817702, 2.459312625277458, 0.0, 1.7845662476633397, 1.7877716361611289, 4.560922031971599],
            [3.440516794254548, 2.2500088284432445, 1.1163540804384426, 3.945141916042076, 3.634597633190848,
             2.2600210076633855, 2.4734530668131622, 1.7845662476633397, 0.0, 1.7487964829584288, 3.4532709952115606],
            [2.8104289394195154, 2.3083024527780127, 1.0441400855329384, 3.3682074787593317, 2.49248375571737,
             2.076081769677702, 2.9860874132892476, 1.7877716361611289, 1.7487964829584288, 0.0, 3.7110656385670673],
            [3.598392289463991, 2.552810584578915, 3.548417909916891, 4.317904523789208, 3.974590190698698,
             2.0384600329293936, 3.080568847606993, 4.560922031971599, 3.4532709952115606, 3.7110656385670673, 0.0]]
        bonds = common.get_bonds_from_dmat(dmat=np.array(dmat_1, np.float64), elements=elements, n_fragments=2)
        self.assertTrue(common.check_that_all_entries_are_in_list(
            bonds, [(0, 1), (1, 2), (0, 3), (0, 4), (1, 5), (1, 6), (2, 7), (2, 8), (2, 9)]))

        dmat_2 = [
            [0.0, 1.4123925549714023, 2.5389708109479114, 1.2581822445168058, 0.9941687157160606, 2.5543277703490532,
             2.2049537515899096, 2.9030994024137327, 3.453642408332476, 2.7717454994874133, 2.6912643033410175],
            [1.4123925549714023, 0.0, 1.3603746862851966, 2.073403892754172, 1.9718898158695954, 1.890462207541803,
             1.29496367545339, 1.972351759907336, 2.1141037631581976, 2.0399458679182443, 2.1295382501089968],
            [2.5389708109479114, 1.3603746862851966, 0.0, 3.1821091260680543, 2.6558074350323992, 2.6229559820411184,
             2.2428217672699176, 1.0910956578496303, 1.0712616831372197, 1.1464296245426653, 2.62863252978441],
            [1.2581822445168058, 2.073403892754172, 3.1821091260680543, 0.0, 1.8593041168733335, 3.4060875852877266,
             2.3052644860561964, 3.195595147656094, 4.074584144225373, 3.6707302807822617, 3.733972817045404],
            [0.9941687157160606, 1.9718898158695954, 2.6558074350323992, 1.8593041168733335, 0.0, 3.2105016838046323,
             3.0392594195236327, 2.8927491738202695, 3.6746277646231484, 2.5178093015058636, 3.1401710236858857],
            [2.5543277703490532, 1.890462207541803, 2.6229559820411184, 3.4060875852877266, 3.2105016838046323, 0.0,
             2.00073767150549, 3.5958390798940223, 2.7423274409012826, 3.021922340267745, 0.7523699800467102],
            [2.2049537515899096, 1.29496367545339, 2.2428217672699176, 2.3052644860561964, 3.0392594195236327,
             2.00073767150549, 0.0, 2.6816273919677567, 2.570219463496617, 3.1934763809576823, 2.5958884959836257],
            [2.9030994024137327, 1.972351759907336, 1.0910956578496303, 3.195595147656094, 2.8927491738202695,
             3.5958390798940223, 2.6816273919677567, 0.0, 1.7677230177500438, 1.754715704027976, 3.673784860949396],
            [3.453642408332476, 2.1141037631581976, 1.0712616831372197, 4.074584144225373, 3.6746277646231484,
             2.7423274409012826, 2.570219463496617, 1.7677230177500438, 0.0, 1.783887124931921, 2.7650434189370765],
            [2.7717454994874133, 2.0399458679182443, 1.1464296245426653, 3.6707302807822617, 2.5178093015058636,
             3.021922340267745, 3.1934763809576823, 1.754715704027976, 1.783887124931921, 0.0, 2.7359815651907393],
            [2.6912643033410175, 2.1295382501089968, 2.62863252978441, 3.733972817045404, 3.1401710236858857,
             0.7523699800467102, 2.5958884959836257, 3.673784860949396, 2.7650434189370765, 2.7359815651907393, 0.0]]
        bonds = common.get_bonds_from_dmat(dmat=np.array(dmat_2, np.float64), elements=elements)
        self.assertTrue(common.check_that_all_entries_are_in_list(
            bonds, [(0, 1), (1, 2), (0, 3), (0, 4), (1, 6), (2, 7), (2, 8), (2, 9), (5, 10)]))

        irc_1_xyz = converter.str_to_xyz(""" O                 -0.41278100    1.32451200    1.69341300
                                             C                 -0.36012400    0.71815900    0.68711000
                                             C                  0.07168300   -0.73373200    0.45498600
                                             O                 -0.09882100   -1.07908500   -0.89888400
                                             O                  0.69058000   -0.12998800   -1.65496000
                                             H                  0.05586000    0.59945600   -1.74796200
                                             H                  1.11467600   -0.83984800    0.77895200
                                             H                 -0.57663000   -1.40626900    1.02593400""")
        irc_2_xyz = converter.str_to_xyz(""" O                 -0.43783600    1.29437500    1.69860500
                                             C                 -0.27875600    0.77603900    0.63081800
                                             C                  0.05866100   -0.70395300    0.45930700
                                             O                 -0.05939300   -1.06149500   -0.93456800
                                             O                  0.65685500   -0.22958000   -1.67443200
                                             H                 -0.35607400    1.32805100   -0.32564200
                                             H                  1.08243900   -0.89713600    0.79060300
                                             H                 -0.63911300   -1.34159000    1.00373600""")
        bonds_1 = common.get_bonds_from_dmat(dmat=converter.xyz_to_dmat(irc_1_xyz), elements=irc_1_xyz['symbols'])
        self.assertEqual(bonds_1, [(0, 1), (1, 2), (2, 3), (2, 6), (2, 7), (3, 4), (4, 5)])
        bonds_2 = common.get_bonds_from_dmat(dmat=converter.xyz_to_dmat(irc_2_xyz), elements=irc_2_xyz['symbols'])
        self.assertEqual(bonds_2, [(0, 1), (1, 2), (1, 5), (2, 3), (2, 6), (2, 7), (3, 4)])

    def test_globalize_paths(self):
        """Test modifying a file's contents to correct absolute file paths"""
        project_directory = os.path.join(tempfile.mkdtemp(prefix='arc_test_globalize_'), '4_globalized_paths')
        self.addCleanup(shutil.rmtree, os.path.dirname(project_directory), ignore_errors=True)
        shutil.copytree(os.path.join(common.ARC_TESTING_PATH, 'restart', '4_globalized_paths'), project_directory)
        restart_path = os.path.join(project_directory, 'restart_paths.yml')
        content = common.read_yaml_file(path=restart_path, project_directory=project_directory)
        self.assertEqual(content['output']['restart'], 'Restarted ARC at 2020-02-28 12:51:14.446086; ')
        self.assertIn(os.path.join(project_directory, 'calcs', 'Species', 'HCN', 'freq_a38229', 'output.out'),
                      content['output']['spc']['paths']['freq'])
        self.assertNotIn('gpfs/workspace/users/user', content['output']['spc']['paths']['freq'])

    def test_find_old_project_directory(self):
        """Test finding the project directory a restart file was written in"""
        self.assertIsNone(common.find_old_project_directory({'output': {'freq': '/tmp/x/output.out'}}, '/new'))
        content = {'output': {'freq': '/a/b/proj/calcs/Species/H2O/freq_a1/output.out',
                              'geo': '/a/b/proj/output/Species/H2O/geometry/H2O.xyz'},
                   'species': [{'yml_path': '/x/other/output/Species/OH/OH.yml'}]}
        self.assertEqual(common.find_old_project_directory(content, '/new'), '/a/b/proj')
        content['running_jobs'] = {'H2O': [{'project_directory': '/stated/proj/'}]}
        self.assertEqual(common.find_old_project_directory(content, '/new'), '/stated/proj')

    def test_get_test_project_name(self):
        """Test getting a pytest-xdist worker scoped project name"""
        original = os.environ.get('PYTEST_XDIST_WORKER')
        self.addCleanup(self._restore_xdist_worker_env, original)
        os.environ.pop('PYTEST_XDIST_WORKER', None)
        self.assertEqual(common.get_test_project_name('project_1'), 'project_1')
        os.environ['PYTEST_XDIST_WORKER'] = 'gw3'
        self.assertEqual(common.get_test_project_name('project_1'), 'project_1_gw3')

    def test_get_test_project_directory(self):
        """Test getting a pytest-xdist worker scoped project directory"""
        original = os.environ.get('PYTEST_XDIST_WORKER')
        self.addCleanup(self._restore_xdist_worker_env, original)
        os.environ['PYTEST_XDIST_WORKER'] = 'gw5'
        self.assertEqual(common.get_test_project_directory('project_2'),
                         os.path.join(common.ARC_PATH, 'Projects', 'project_2_gw5'))
        os.environ.pop('PYTEST_XDIST_WORKER', None)
        self.assertEqual(common.get_test_project_directory('project_2'),
                         os.path.join(common.ARC_PATH, 'Projects', 'project_2'))

    @staticmethod
    def _restore_xdist_worker_env(original: str | None):
        """Restore the PYTEST_XDIST_WORKER environment variable to its original value"""
        if original is None:
            os.environ.pop('PYTEST_XDIST_WORKER', None)
        else:
            os.environ['PYTEST_XDIST_WORKER'] = original

    def test_estimate_orca_mem_cpu_requirement(self):
        """Test estimating memory and cpu requirements for an Orca job."""
        num_heavy_atoms_0 = 0
        est_cpu_0, est_memory_0 = common.estimate_orca_mem_cpu_requirement(num_heavy_atoms_0)
        expected_cpu_0, expected_memory_0 = 2, 4000.0
        self.assertEqual(est_cpu_0, expected_cpu_0)
        self.assertEqual(est_memory_0, expected_memory_0)

        num_heavy_atoms_1 = 12
        est_cpu_1, est_memory_1 = common.estimate_orca_mem_cpu_requirement(num_heavy_atoms_1)
        expected_cpu_1, expected_memory_1 = 50, 100000.0
        self.assertEqual(est_cpu_1, expected_cpu_1)
        self.assertEqual(est_memory_1, expected_memory_1)

        num_heavy_atoms_2 = 12
        est_cpu_2, est_memory_2 = common.estimate_orca_mem_cpu_requirement(num_heavy_atoms_2, 'server2', True)
        expected_cpu_2, expected_memory_2 = 24, 48000.0
        self.assertEqual(est_cpu_2, expected_cpu_2)
        self.assertEqual(est_memory_2, expected_memory_2)

    def test_check_torsion_change(self):
        """Test checking if torsion changes are significant"""
        ics = {0: [120], 1: [126], 2: [176], 3: [-174]}
        torsions = pd.DataFrame(data=ics, index=['D1'])
        self.assertFalse(common.check_torsion_change(
            torsions, 1, 0, threshold=20.0, delta=0.0)['D1'])
        self.assertTrue(common.check_torsion_change(
            torsions, 1, 0, threshold=5.0, delta=0.0)['D1'])
        self.assertFalse(common.check_torsion_change(
            torsions, 1, 0, threshold=5.0, delta=8.0)['D1'])
        self.assertTrue(common.check_torsion_change(
            torsions, 2, 1, threshold=20.0, delta=8.0)['D1'])
        self.assertTrue(common.check_torsion_change(
            torsions, 3, 1, threshold=20.0, delta=8.0)['D1'])
        self.assertFalse(common.check_torsion_change(
            torsions, 3, 2, threshold=20.0, delta=8.0)['D1'])

    def test_is_same_pivot(self):
        """Test whether two torsions have the same pivot"""
        self.assertTrue(common.is_same_pivot([1, 2, 3, 4], [5, 2, 3, 4]))
        self.assertTrue(common.is_same_pivot([1, 2, 3, 4], [4, 3, 2, 5]))
        self.assertFalse(common.is_same_pivot([1, 2, 3, 4], [5, 4, 3, 2]))
        self.assertTrue(common.is_same_pivot("[1, 2, 3, 4]", [5, 2, 3, 4]))
        self.assertTrue(common.is_same_pivot([1, 2, 3, 4], "[4, 3, 2, 5]"))
        self.assertFalse(common.is_same_pivot("[1, 2, 3, 4]", "[5, 4, 3, 2]"))

    def test_is_same_sequence_sublist(self):
        """Test whether a sequence appears in a list"""
        self.assertTrue(common.is_same_sequence_sublist([1, 2, 3], [1, 2, 3, 4]))
        self.assertTrue(common.is_same_sequence_sublist([2, 3, 4], [1, 2, 3, 4]))
        self.assertFalse(common.is_same_sequence_sublist([1, 3, 4], [1, 2, 3, 4]))
        self.assertFalse(common.is_same_sequence_sublist([4, 3, 2], [1, 2, 3, 4]))

    def test_get_ordered_intersection_of_two_lists(self):
        """Test get ordered intersection of two lists"""
        l1 = [1, 2, 3, 3, 5, 6]
        l2 = [6, 3, 5, 5, 1]

        l3_out_0 = common.get_ordered_intersection_of_two_lists(l1, l2, order_by_first_list=True, return_unique=True)
        l3_expected_0 = [1, 3, 5, 6]
        self.assertEqual(l3_out_0, l3_expected_0)

        l3_out_1 = common.get_ordered_intersection_of_two_lists(l1, l2, order_by_first_list=True, return_unique=False)
        l3_expected_1 = [1, 3, 3, 5, 6]
        self.assertEqual(l3_out_1, l3_expected_1)

        l3_out_2 = common.get_ordered_intersection_of_two_lists(l1, l2, order_by_first_list=False, return_unique=True)
        l3_expected_2 = [6, 3, 5, 1]
        self.assertEqual(l3_out_2, l3_expected_2)

        l3_out_3 = common.get_ordered_intersection_of_two_lists(l1, l2, order_by_first_list=False, return_unique=False)
        l3_expected_3 = [6, 3, 5, 5, 1]
        self.assertEqual(l3_out_3, l3_expected_3)

        l1 = [1, 2, 3, 3, 5, 6]
        l2 = [7]
        self.assertEqual(common.get_ordered_intersection_of_two_lists(l1, l2), list())

    def test_is_angle_linear(self):
        """Test whether an angle is close to 180 or 0 degrees"""
        self.assertTrue(common.is_angle_linear(180.0))
        self.assertTrue(common.is_angle_linear(179.8))
        self.assertTrue(common.is_angle_linear(0.01))
        self.assertFalse(common.is_angle_linear(0.9))
        self.assertFalse(common.is_angle_linear(150.0))
        self.assertTrue(common.is_angle_linear(angle=3.0, tolerance=5.0))

    def test_is_xyz_linear(self):
        """Test that we can determine the linearity of a molecule from its coordinates"""
        # All 'symbols' are dummy, as linearity only depends on coordinates
        xyz1 = {'symbols': ('X', 'X', 'X'),
                'coords': ((0.000000, 0.000000, 0.000000),
                           (0.000000, 0.000000, 1.159076),
                           (0.000000, 0.000000, -1.159076))}  # a trivial case

        xyz2 = {'symbols': tuple('X' for _ in range(9)),
                'coords': ((-0.06618943, -0.12360663, -0.07631983),
                           (-0.79539707, 0.86755487, 1.02675668),
                           (-0.68919931, 0.25421823, -1.34830853),
                           (0.01546439, -1.54297548, 0.44580391),
                           (1.94428095, 0.40772394, 1.03719428),
                           (2.20318015, -0.14715186, -0.64755729),
                           (1.59252246, 1.51178950, -0.33908352),
                           (-0.87856890, -2.02453514, 0.38494433),
                           (-1.34135876, 1.49608206, 0.53295071))}  # a non-linear multi-atom molecule

        xyz3 = {'symbols': ('X', 'X', 'X'),
                'coords': ((0.0000000000, 0.0000000000, 0.3146069129),
                           (-1.0906813653, 0.0000000000, -0.1376405244),
                           (1.0906813653, 0.0000000000, -0.1376405244))}  # NO2, a non-linear 3-atom molecule

        xyz4 = {'symbols': ('X', 'X', 'X'),
                'coords': ((0.0000000000, 0.0000000000, 0.1413439534),
                           (-0.8031792912, 0.0000000000, -0.4947038368),
                           (0.8031792912, 0.0000000000, -0.4947038368))}  # NH2, a non-linear 3-atom molecule

        xyz5 = {'symbols': ('X', 'X', 'X'),
                'coords': ((-0.5417345330, 0.8208150346, 0.0000000000),
                           (0.9206183692, 1.6432038228, 0.0000000000),
                           (-1.2739176462, 1.9692549926, 0.0000000000))}  # HSO, a non-linear 3-atom molecule

        xyz6 = {'symbols': ('X', 'X', 'X'),
                'coords': ((1.18784533, 0.98526702, 0.00000000),
                           (0.04124533, 0.98526702, 0.00000000),
                           (-1.02875467, 0.98526702, 0.00000000))}  # HCN, a linear 3-atom molecule

        xyz7 = {'symbols': ('X', 'X', 'X', 'X'),
                'coords': ((-4.02394116, 0.56169428, 0.00000000),
                           (-5.09394116, 0.56169428, 0.00000000),
                           (-2.82274116, 0.56169428, 0.00000000),
                           (-1.75274116, 0.56169428, 0.00000000))}  # C2H2, a linear 4-atom molecule

        xyz8 = {'symbols': ('X', 'X', 'X', 'X'),
                'coords': ((-1.02600933, 2.12845307, 0.00000000),
                           (-0.77966935, 0.95278385, 0.00000000),
                           (-1.23666197, 3.17751246, 0.00000000),
                           (-0.56023545, -0.09447399, 0.00000000))}  # C2H2, just 0.5 degree off from linearity, so NOT linear

        xyz9 = {'symbols': ('X', 'X', 'X'),
                'coords': ((-1.1998, 0.1610, 0.0275),
                           (-1.4021, 0.6223, -0.8489),
                           (-1.48302, 0.80682, -1.19946))}  # just 3 points in space on a straight line (not a physical molecule)

        xyz10 = {'symbols': ('X',),
                 'coords': ((-1.1998, 0.1610, 0.0275),)}  # mono-atomic species, non-linear

        xyz11 = {'symbols': ('X', 'X', 'X'),
                 'coords': ((1.06026500, -0.07706800, 0.03372800),
                            (3.37340700, -0.07706800, 0.03372800),
                            (2.21683600, -0.07706800, 0.03372800))}  # CO2 at wb97xd/6-311+g(d,p), linear

        xyz12 = {'symbols': tuple('X' for _ in range(6)),
                 'coords': ((1.05503600, -0.00335000, 0.09823600),
                            (2.42816800, -0.00335000, 0.09823600),
                            (-0.14726400, -0.00335000, 0.09823600),
                            (3.63046800, -0.00335000, 0.09823600),
                            (-1.21103500, -0.00335000, 0.09823600),
                            (4.69423900, -0.00335000, 0.09823600))}  # C#CC#C at wb97xd/6-311+g(d,p), linear

        self.assertTrue(common.is_xyz_linear(xyz1))   # a trivial case
        self.assertTrue(common.is_xyz_linear(xyz6))   # HCN, a linear 3-atom molecule
        self.assertTrue(common.is_xyz_linear(xyz7))   # C2H2, a linear 4-atom molecule
        self.assertTrue(common.is_xyz_linear(xyz9))   # just 3 points in space on a straight line (not a physical molecule)
        self.assertTrue(common.is_xyz_linear(xyz11))  # CO2 at wb97xd/6-311+g(d,p), linear
        self.assertTrue(common.is_xyz_linear(xyz12))  # C#CC#C at wb97xd/6-311+g(d,p), linear
        self.assertFalse(common.is_xyz_linear(xyz2))  # a non-linear multi-atom molecule
        self.assertFalse(common.is_xyz_linear(xyz3))  # NO2, a non-linear 3-atom molecule
        self.assertFalse(common.is_xyz_linear(xyz4))  # NH2, a non-linear 3-atom molecule
        self.assertFalse(common.is_xyz_linear(xyz5))  # HSO, a non-linear 3-atom molecule
        self.assertFalse(common.is_xyz_linear(xyz8))  # C2H2, just 0.5 degree off from linearity, so NOT linear
        self.assertFalse(common.is_xyz_linear(xyz10)) # mono-atomic species, non-linear

    def test_get_angle_in_180_range(self):
        """Test the getting a corresponding angle in the -180 to +180 range"""
        self.assertEqual(common.get_angle_in_180_range(0), 0)
        self.assertEqual(common.get_angle_in_180_range(10), 10)
        self.assertAlmostEqual(common.get_angle_in_180_range(-5.364589, round_to=None), -5.364589)
        self.assertAlmostEqual(common.get_angle_in_180_range(-5.364589, round_to=None), -5.364589)
        self.assertEqual(common.get_angle_in_180_range(-120), -120)
        self.assertAlmostEqual(common.get_angle_in_180_range(179.999), 180, 2)
        self.assertEqual(common.get_angle_in_180_range(180), -180)
        self.assertEqual(common.get_angle_in_180_range(-180), -180)
        self.assertEqual(common.get_angle_in_180_range(181), -179)
        self.assertEqual(common.get_angle_in_180_range(360), 0)
        self.assertEqual(common.get_angle_in_180_range(-360), 0)
        self.assertEqual(common.get_angle_in_180_range(362), 2)
        self.assertEqual(common.get_angle_in_180_range(1000), -80)
        self.assertEqual(common.get_angle_in_180_range(-1000), 80)
        # Angles round-tripped through the restart YAML are stored as strings (e.g. the Scheduler's
        # rotors_dict[i]['original_dihedrals'], saved as ':.2f' strings), so the function must
        # accept a string angle too.
        self.assertEqual(common.get_angle_in_180_range('60.00'), 60)
        self.assertEqual(common.get_angle_in_180_range('181'), -179)
        self.assertAlmostEqual(common.get_angle_in_180_range('-5.364589', round_to=None), -5.364589)
        self.assertEqual(common.get_angle_in_180_range(247.62), -112.38)
        self.assertEqual(common.get_angle_in_180_range(0), 0)
        self.assertEqual(common.get_angle_in_180_range(180), -180)
        self.assertEqual(common.get_angle_in_180_range(-180), -180)
        self.assertEqual(common.get_angle_in_180_range(360), 0)
        self.assertEqual(common.get_angle_in_180_range(270), -90)
        self.assertEqual(common.get_angle_in_180_range(-270), 90)
        self.assertAlmostEqual(common.get_angle_in_180_range(45.5), 45.5, places=7)
        self.assertAlmostEqual(common.get_angle_in_180_range(719.9), -0.1, places=7)
        self.assertAlmostEqual(common.get_angle_in_180_range(-5.364589, round_to=2), -5.36)

    def test_signed_angular_diff(self):
        """Test the signed angular difference between two angles"""
        # simple forward/backward diffs
        self.assertEqual(common.signed_angular_diff(10, 15), -5)
        self.assertEqual(common.signed_angular_diff(15, 10), 5)
        # wrap‑around behavior
        self.assertEqual(common.signed_angular_diff(350, 10), -20)
        self.assertEqual(common.signed_angular_diff(10, 350), 20)
        # edge at 180°
        self.assertEqual(common.signed_angular_diff(0, 180), -180)
        self.assertEqual(common.signed_angular_diff(180, 0), -180)
        # decimal diffs
        self.assertAlmostEqual(common.signed_angular_diff(1.5, -1.5), 3.0, places=7)
        self.assertAlmostEqual(common.signed_angular_diff(-1.5, 1.5), -3.0, places=7)
        # across the ±180 boundary
        self.assertEqual(common.signed_angular_diff(181, -179), 0)
        self.assertEqual(common.signed_angular_diff(-179, 181), 0)
        self.assertEqual(common.signed_angular_diff(-179, 183), -2.0)
        self.assertEqual(common.signed_angular_diff(-179, 179), 2.0)
        self.assertEqual(common.signed_angular_diff(179, -179), -2)
        self.assertEqual(common.signed_angular_diff(-179, 179), 2)
        self.assertEqual(common.signed_angular_diff(120, -120), -120)
        self.assertEqual(common.signed_angular_diff(120, 240), -120)


    def test_get_close_tuple(self):
        """Test getting a close tuple of strings from a list of tuples for a given tuple"""
        keys = [('121.1', '-180.0'), ('129.1', '-180.0'), ('137.1', '-180.0'), ('145.1', '-180.0'), ('153.1', '-180.0'),
                ('161.1', '-180.0'), ('169.1', '-180.0'), ('177.1', '-180.0'), ('-174.9', '-180.0'),
                ('-166.9', '-180.0'), ('-158.9', '-180.0')]
        self.assertEqual(('161.1', '-180.0'), common.get_close_tuple(key_1=('161.1', '-180.0'), keys=keys))
        self.assertEqual(('161.1', '-180.0'), common.get_close_tuple(key_1=('161.12', '-180.0'), keys=keys))
        self.assertEqual(('161.1', '-180.0'), common.get_close_tuple(key_1=('161.075', '-180.0'), keys=keys))
        self.assertEqual(('161.1', '-180.0'), common.get_close_tuple(key_1=(161.075, '-180.0'), keys=keys))
        self.assertEqual(('161.1', '-180.0'), common.get_close_tuple(key_1=(161.075, -180.03), keys=keys))
        self.assertEqual(('161.1', '-150.0'), common.get_close_tuple(key_1=('161.12', '-150.0'), keys=keys))
        self.assertIsNone(common.get_close_tuple(key_1=(1.075, -150.03), keys=keys))
        with self.assertRaises(ValueError):
            common.get_close_tuple(key_1=(1.075, -150.03), keys=keys, raise_error=True)

    def test_get_number_with_ordinal_indicator(self):
        """Test the get_number_with_ordinal_indicator() function"""
        self.assertEqual(common.get_number_with_ordinal_indicator(1), '1st')
        self.assertEqual(common.get_number_with_ordinal_indicator(2), '2nd')
        self.assertEqual(common.get_number_with_ordinal_indicator(3), '3rd')
        self.assertEqual(common.get_number_with_ordinal_indicator(4), '4th')
        self.assertEqual(common.get_number_with_ordinal_indicator(50), '50th')
        self.assertEqual(common.get_number_with_ordinal_indicator(23), '23rd')
        self.assertEqual(common.get_number_with_ordinal_indicator(31), '31st')
        self.assertEqual(common.get_number_with_ordinal_indicator(22), '22nd')
        self.assertEqual(common.get_number_with_ordinal_indicator(100), '100th')

    def test_timedelta_from_str(self):
        """Test reconstructing a timedelta object from its string representation"""
        t0 = datetime.datetime.now()
        time.sleep(0.5)
        delta = datetime.datetime.now() - t0
        str_delta = str(delta)
        self.assertIn('0:00:00.5', str_delta)
        reconstructed_delta = common.timedelta_from_str(str_delta)
        self.assertIsInstance(reconstructed_delta, datetime.timedelta)
        self.assertEqual(reconstructed_delta, delta)

        self.assertEqual(common.timedelta_from_str('0:00:03.420000'),
                         datetime.timedelta(seconds=3, microseconds=420000))
        self.assertEqual(common.timedelta_from_str('2 days, 3:00:00'), datetime.timedelta(days=2, hours=3))
        self.assertEqual(common.timedelta_from_str('1 day, 0:00:00'), datetime.timedelta(days=1))
        self.assertEqual(common.timedelta_from_str('400 days, 0:00:01'), datetime.timedelta(days=400, seconds=1))
        self.assertEqual(common.timedelta_from_str('-1 day, 23:59:59'), datetime.timedelta(seconds=-1))

        self.assertEqual(common.timedelta_from_str('0:00:00'), datetime.timedelta(0))
        self.assertIsNotNone(common.timedelta_from_str('0:00:00'))

        self.assertEqual(common.timedelta_from_str('1hr2m3s'), datetime.timedelta(hours=1, minutes=2, seconds=3))
        self.assertEqual(common.timedelta_from_str('45s'), datetime.timedelta(seconds=45))
        self.assertEqual(common.timedelta_from_str('2m'), datetime.timedelta(minutes=2))

        for time_str in ['', '   ', '0', 'None', 'nonsense', '1:2', '3:04', 'hrms', '0:00:03.42x']:
            self.assertIsNone(common.timedelta_from_str(time_str), msg=f'{time_str!r} must not parse')
        self.assertIsNone(common.timedelta_from_str(None))
        self.assertIsNone(common.timedelta_from_str(5))

    def test_timedelta_from_str_round_trip(self):
        """Test that timedelta_from_str() inverts str() for a spread of durations"""
        for delta in [datetime.timedelta(0),
                      datetime.timedelta(microseconds=1),
                      datetime.timedelta(seconds=0.5),
                      datetime.timedelta(seconds=3, microseconds=420000),
                      datetime.timedelta(minutes=17, seconds=5),
                      datetime.timedelta(hours=26, minutes=3, seconds=9, microseconds=123456),
                      datetime.timedelta(days=2, hours=3),
                      datetime.timedelta(days=400, seconds=1),
                      datetime.timedelta(seconds=-1),
                      datetime.timedelta(days=-3, hours=5),
                      ]:
            self.assertEqual(common.timedelta_from_str(str(delta)), delta, msg=f'failed to round-trip {str(delta)!r}')

    def test_torsions_to_scans(self):
        """Test the torsions_to_scans() function"""
        self.assertEqual(common.torsions_to_scans([0, 1, 2, 3]), [[1, 2, 3, 4]])
        self.assertEqual(common.torsions_to_scans([1, 2, 3, 4], direction=-1), [[0, 1, 2, 3]])
        self.assertEqual(common.torsions_to_scans([1, 2, 3, 4], direction=2), [[0, 1, 2, 3]])
        self.assertEqual(common.torsions_to_scans([[0, 1, 2, 3], [5, 7, 8, 9]]), [[1, 2, 3, 4], [6, 8, 9, 10]])
        with self.assertRaises(TypeError):
            common.torsions_to_scans('4, 3, 5, 6')
        with self.assertRaises(ValueError):
            common.torsions_to_scans([[0, 1, 2, 3], [6, 8, 9, 10]], direction=-1)

    def test_convert_list_index_0_to_1(self):
        """Test the convert_list_index_0_to_1() function"""
        self.assertEqual(common.convert_list_index_0_to_1([]), [])
        self.assertEqual(common.convert_list_index_0_to_1([0]), [1])
        self.assertEqual(common.convert_list_index_0_to_1([1], direction=-1), [0])
        self.assertEqual(common.convert_list_index_0_to_1([0, 5, 8]), [1, 6, 9])  # test list
        self.assertEqual(common.convert_list_index_0_to_1((0, 5, 8), direction=1), (1, 6, 9))  # test tuple
        self.assertEqual(common.convert_list_index_0_to_1([1, 5, 8], direction=-1), [0, 4, 7])
        with self.assertRaises(ValueError):
            common.convert_list_index_0_to_1([-9])
        with self.assertRaises(ValueError):
            common.convert_list_index_0_to_1([0], direction=-1)

    def test_calc_rmsd(self):
        """Test compute the root-mean-square deviation between two matrices."""
        # Test a np.array type input:
        a_1 = np.array([1, 2, 3, 4])
        b_1 = np.array([1, 2, 3, 4])
        rmsd_1 = common.calc_rmsd(a_1, b_1)
        self.assertEqual(rmsd_1, 0.0)

        # Test a list type input:
        a_2 = [1, 2, 3, 4]
        b_2 = [1, 2, 3, 4]
        rmsd_2 = common.calc_rmsd(a_2, b_2)
        self.assertEqual(rmsd_2, 0.0)

        # Test a 1-length list:
        a_3 = [1]
        b_3 = [2]
        rmsd_3 = common.calc_rmsd(a_3, b_3)
        self.assertEqual(rmsd_3, 1.0)

        a_4 = np.array([1, 2, 3, 4])
        b_4 = np.array([4, 3, 2, 1])
        rmsd_4 = common.calc_rmsd(a_4, b_4)
        self.assertAlmostEqual(rmsd_4, 2.23606797749979)

        a_5 = np.array([[1, 2], [3, 4]])
        b_5 = np.array([[4, 3], [2, 1]])
        rmsd_5 = common.calc_rmsd(a_5, b_5)
        self.assertAlmostEqual(rmsd_5, 3.1622776601683795)

    def test_safe_copy_file(self):
        """tests the safe_copy_file() function."""
        scratch_dir = tempfile.mkdtemp(prefix='arc_test_safe_copy_')
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        source_path = os.path.join(common.ARC_TESTING_PATH, 'freq', 'CO2_xtb.out')
        destination_path = os.path.join(scratch_dir, 'CO2_xtb_copy.out')
        common.safe_copy_file(source=source_path, destination=destination_path)
        self.assertTrue(os.path.isfile(destination_path))
        # Check that no error is being raised if we attempt to copy to the same destination.
        common.safe_copy_file(source=source_path, destination=destination_path)

    def test_sort_atoms_in_descending_label_order(self):
        """tests the sort_atoms_in_descending_label_order function"""
        mol = Molecule(smiles="C1CCCC1")
        for index, atom in enumerate(mol.atoms):
            atom.label = str(index)
        shuffle(mol.atoms)
        common.sort_atoms_in_descending_label_order(mol=mol)
        for index, atom in enumerate(mol.atoms):
            self.assertEqual(str(index), atom.label)
        mol = Molecule(smiles="NC1=NC=NC2=C1N=CN2")
        for index, atom in enumerate(mol.atoms):
            atom.label = str(index)
        shuffle(mol.atoms)
        common.sort_atoms_in_descending_label_order(mol=mol)
        for index, atom in enumerate(mol.atoms):
            self.assertEqual(str(index), atom.label)
        mol = Molecule(smiles = "C")
        mol.atoms[0].label = "a"
        self.assertIsNone(common.sort_atoms_in_descending_label_order(mol=mol))

    def test_almost_equal_coords(self):
        """Test the almost_equal_coords() function"""
        with self.assertRaises(TypeError):
            common.almost_equal_coords([1], [2])
        ch4_a = {'symbols': ('C', 'H', 'H', 'H', 'H'),
                 'isotopes': (12, 1, 1, 1, 1),
                 'coords': ((0.0, 0.0, 0.0),
                            (0.6300326, 0.6300326, 0.6300326),
                            (-0.6300326, -0.6300326, 0.6300326),
                            (-0.6300326, 0.6300326, -0.6300326),
                            (0.6300326, -0.6300326, -0.6300326))}
        ch4_b = {'symbols': ('H', 'C', 'H', 'H', 'H'),
                 'isotopes': (1, 12, 1, 1, 1),
                 'coords': ((0.6300326, 0.6300326, 0.6300326),
                            (0.0, 0.0, 0.0),
                            (-0.6300326, -0.6300326, 0.6300326),
                            (-0.6300326, 0.6300326, -0.6300326),
                            (0.6300326, -0.6300326, -0.6300326))}
        ch4_c = {'symbols': ('C', 'H', 'H', 'H', 'H'),
                 'isotopes': (12, 1, 1, 1, 1),
                 'coords': ((0.0, 0.0, 0.0),
                            (0.6300324, 0.6300324, 0.6300324),
                            (-0.6300324, -0.6300324, 0.6300324),
                            (-0.6300324, 0.6300324, -0.6300324),
                            (0.6300324, -0.6300324, -0.6300324))}
        ch4_d = {'symbols': ('C', 'H', 'H', 'H', 'H'),
                 'isotopes': (12, 1, 1, 1, 1),
                 'coords': ((0.0, 0.0, 0.0),
                            (-0.6300324, -0.6300324, -0.6300324),
                            (0.6300324, 0.6300324, -0.6300324),
                            (0.6300324, -0.6300324, 0.6300324),
                            (-0.6300324, 0.6300324, 0.6300324))}
        self.assertFalse(common.almost_equal_coords(ch4_a, ch4_b))
        self.assertTrue(common.almost_equal_coords(ch4_a, ch4_a))
        self.assertTrue(common.almost_equal_coords(ch4_a, ch4_c))
        self.assertFalse(common.almost_equal_coords(ch4_a, ch4_d))

    def test_dfs(self):
        """Test the dfs() function."""
        mol = Molecule(smiles='O')
        visited = common.dfs(mol=mol, start=0)
        self.assertEqual(visited, [0, 1, 2])
        visited = common.dfs(mol=mol, start=1)
        self.assertEqual(visited, [0, 1, 2])
        visited = common.dfs(mol=mol, start=1, sort_result=False)
        self.assertEqual(visited[0], 1)
        self.assertEqual(sorted(visited), [0, 1, 2])

        mol = Molecule(smiles='CC(CC)C')
        visited = common.dfs(mol=mol, start=0)
        self.assertEqual(visited, list(range(17)))

        spc = ARCSpecies(label='H2O.H2O',
                         xyz=""" O                 -2.25790521    1.74901183    0.00000000
                                 H                 -1.29790521    1.74901183    0.00000000
                                 H                 -2.57835980    2.65394766    0.00000000
                                 O                  2.23814237   -1.56126480    0.00000000
                                 H                  3.19814237   -1.56126480    0.00000000
                                 H                  1.91768778   -0.65632897    0.00000000""",
                         fragments=[[0, 1, 2], [3, 4, 5]])
        visited = common.dfs(mol=spc.mol, start=0)
        self.assertEqual(visited, [0, 1, 2, 3, 4, 5])

        mol = Molecule(smiles='CC(CC)C.C')
        visited = common.dfs(mol=mol, start=0)
        self.assertEqual(visited, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17])
        visited = common.dfs(mol=mol, start=21)
        self.assertEqual(visited, [5, 18, 19, 20, 21])
    
    def test_is_xyz_mol_match(self):
        """test the is_xyz_mol_match function"""
        xyz1 = {'coords': ((0.9177905887, 0.5194617797, 0.0),
                           (1.8140204898, 1.0381941417, 0.0),
                           (-0.4763167868, 0.7509348722, 0.0),
                           (0.999235086, -0.7048575683, 0.0),
                           (-1.4430010939, 0.0274543367, 0.0),
                           (-0.6371484821, -0.7497769134, 0.0),
                           (-2.0093636431, 0.0331190314, -0.8327683174),
                           (-2.0093636431, 0.0331190314, 0.8327683174)),
                'isotopes': (14, 1, 1, 14, 14, 1, 1, 1),
                'symbols': ('N', 'H', 'H', 'N', 'N', 'H', 'H', 'H')}
        mol1 = converter.perceive_molecule_from_xyz(xyz1, n_fragments=2)
        self.assertTrue(common.is_xyz_mol_match(mol1, xyz1))
        mol2 = Molecule(smiles="CCCC")
        self.assertFalse(common.is_xyz_mol_match(mol2, xyz1))
        xyz2 = {'coords': ((-1.917881683438569, -0.2559899676506647, -0.18387537398950518),
            (-0.46613900647877093, -0.5015648201803543, -0.5627969270693719),
            (0.46613896124631365, 0.5015651413962865, 0.11351208539519701),
            (1.9178817615848325, 0.2559897963130066, -0.2654088973727458),
            (-2.2384553065778596, 0.7457958651105412, -0.4871989751724505),
            (-2.06265761472002, -0.35084272427108437, 0.8970458843864058),
            (-2.567308636432751, -0.9848304423976812, -0.6788069909092624),
            (-0.3618598454997, -0.4315366161604987, -1.6518340624292893),
            (-0.18705172809174478, -1.521998299852992, -0.27538426879116396),
            (0.3618591035654003, 0.43153688022623043, 1.2025494067409448),
            (0.18705199598927585, 1.5219988047901418, -0.17390048059784674),
            (2.238454802004582, -0.7457965095921628, 0.037914346099216116),
            (2.0626580972825423, 0.3508433121264869, -1.3463299029756333),
            (2.5673090995664274, 0.9848295801427642, 0.22952353914113932)),
            'isotopes': (12, 12, 12, 12, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
            'symbols': ('C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H')}
        self.assertFalse(common.is_xyz_mol_match(mol1, xyz2))
        self.assertTrue(common.is_xyz_mol_match(mol2, xyz2))
        
    def test_convert_to_hours(self):
        """Test the convert_to_hours() function"""
        time_str = '0:00:00'
        self.assertEqual(common.convert_to_hours(time_str), 0.0)
        time_str = '3600:00:00'
        self.assertEqual(common.convert_to_hours(time_str), 3600.0)
        time_str = '190:40:10'
        self.assertAlmostEqual(common.convert_to_hours(time_str), 190.66944444444442)

    def test_get_temperature_tuple(self):
        """Test the get_temperature_tuple() function"""
        self.assertIsNone(common.get_temperature_tuple(None))
        for temperature in (600, [600, 'K'], (600, 'K'), [600, 'k']):
            self.assertEqual(common.get_temperature_tuple(temperature), (600, 'K'))
        for number in (np.int64(600), np.float64(600)):
            for temperature in (number, [number, 'K']):
                value, _ = common.get_temperature_tuple(temperature)
                self.assertEqual(value, 600)
                self.assertIn(type(value), (int, float))
        for bad in (0, -5, True, np.True_, float('nan'), float('inf'), [float('nan'), 'K'], 'hot',
                    [600], [600, 'C'], [600, 700], ['600', 'K'], [0, 'K']):
            with self.assertRaises(InputError) as cm:
                common.get_temperature_tuple(bad, name='T_min')
            self.assertIn('T_min', str(cm.exception))

    def test_calculate_arrhenius_rate_coefficient(self):
        """
        Test the calculate_arrhenius_rate() function.
        """
        self.assertAlmostEqual(common.calculate_arrhenius_rate_coefficient(
            A=1e12, n=0.5, Ea=30, T=1000, Ea_units='cal/mol') / 3.11e+13, 1.0, places=2)
        self.assertAlmostEqual(common.calculate_arrhenius_rate_coefficient(
            A=1e12, n=0.5, Ea=30, T=1000, Ea_units='kcal/mol') / 8.78e+06, 1.0, places=2)
        self.assertAlmostEqual(common.calculate_arrhenius_rate_coefficient(
            A=1e12, n=0.5, Ea=8.2, T=1000, Ea_units='kJ/mol') / 1.18e+13, 1.0, places=2)
        self.assertAlmostEqual(common.calculate_arrhenius_rate_coefficient(
            A=1e12, n=0.5, Ea=8200, T=1000, Ea_units='J/mol') / 1.18e+13, 1.0, places=2)
        As = [1e12, 2e12]
        ns = [0.5, 1.0]
        Eas = [8.2, 16.4]       # in kJ/mol
        Ts = [300, 600]
        rates = common.calculate_arrhenius_rate_coefficient(A=As, n=ns, Ea=Eas, T=Ts, Ea_units='kJ/mol')
        # should return a numpy array of length 2
        self.assertIsInstance(rates, np.ndarray)
        self.assertEqual(rates.shape, (2,))
        expected = [646906742086.741, 44819013802123.64]
        for i in range(2):
            self.assertAlmostEqual(rates[i] / expected[i], 1.0, places=2)

        # invalid units should raise
        with self.assertRaises(ValueError):
            common.calculate_arrhenius_rate_coefficient(A=1e12, n=0.5, Ea=10, T=300, Ea_units='invalid_unit')

        # non-positive temperature should raise
        for bad_T in (0, -100):
            with self.assertRaises(ValueError):
                common.calculate_arrhenius_rate_coefficient(A=1e12, n=0.5, Ea=10, T=bad_T, Ea_units='kJ/mol')


class TestInitializeLogDeferredWarnings(unittest.TestCase):
    """initialize_log() must flush any deferred import-time warnings
    (queued in arc.settings.external_paths before handlers were attached
    to the 'arc' logger) into the log once its handlers exist."""

    def setUp(self):
        external_paths.drain_deferred_warnings()
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_dir.cleanup)
        self.log_file = os.path.join(self.tmp_dir.name, 'arc.log')

    def _read_log(self) -> str:
        with open(self.log_file, 'r') as f:
            return f.read()

    def test_deferred_warning_is_flushed_into_the_log_file(self):
        external_paths.queue_deferred_warning('a deferred warning that must reach arc.log')
        common.initialize_log(log_file=self.log_file, project='test_deferred_warnings')
        self.assertIn('a deferred warning that must reach arc.log', self._read_log())

    def test_no_deferred_warnings_leaves_nothing_to_flush(self):
        common.initialize_log(log_file=self.log_file, project='test_deferred_warnings')
        self.assertNotIn('Warning: ', self._read_log())

    def test_repeated_initialize_log_does_not_re_log_a_drained_warning(self):
        external_paths.queue_deferred_warning('only flushed once')
        common.initialize_log(log_file=self.log_file, project='test_deferred_warnings')
        common.initialize_log(log_file=self.log_file, project='test_deferred_warnings')
        self.assertEqual(self._read_log().count('only flushed once'), 1)


class TestRouteLoggerToArcLog(unittest.TestCase):
    """route_logger_to_arc_log() hands a named logger's records to ARC's handlers for one block."""

    name = 'route_logger_to_arc_log_test_package'

    def setUp(self):
        saved = list(common.logger.handlers)
        self.addCleanup(self._restore_arc_handlers, saved)
        for handler in saved:
            common.logger.removeHandler(handler)
        self.handler = logging.handlers.BufferingHandler(capacity=100)
        self.handler.setLevel(logging.DEBUG)
        common.logger.addHandler(self.handler)
        self.target = logging.getLogger(self.name)
        self.addCleanup(self.target.setLevel, logging.NOTSET)

    @staticmethod
    def _restore_arc_handlers(saved):
        for handler in list(common.logger.handlers):
            common.logger.removeHandler(handler)
        for handler in saved:
            common.logger.addHandler(handler)

    def test_info_and_above_from_the_logger_and_its_children_are_routed(self):
        with common.route_logger_to_arc_log(self.name):
            self.assertFalse(self.target.propagate)
            logging.getLogger(f'{self.name}.child').debug('debug record')
            logging.getLogger(f'{self.name}.child').info('info record')
            self.target.warning('warning record')
        self.assertEqual([record.getMessage() for record in self.handler.buffer],
                         ['info record', 'warning record'])

    def test_the_logger_is_restored_when_the_block_raises(self):
        self.target.setLevel(logging.ERROR)

        def raise_inside_the_block():
            with common.route_logger_to_arc_log(self.name):
                raise RuntimeError('raised inside the block')

        self.assertRaises(RuntimeError, raise_inside_the_block)
        self.assertEqual(self.target.handlers, [])
        self.assertEqual(self.target.level, logging.ERROR)
        self.assertTrue(self.target.propagate)

    def test_a_nested_block_adds_no_second_handler(self):
        with common.route_logger_to_arc_log(self.name):
            with common.route_logger_to_arc_log(self.name):
                self.assertEqual(self.target.handlers, [self.handler])
                self.target.warning('nested record')
            self.assertEqual(self.target.handlers, [self.handler])
            self.assertFalse(self.target.propagate)
        self.assertEqual([record.getMessage() for record in self.handler.buffer], ['nested record'])
        self.assertEqual(self.target.handlers, [])
        self.assertTrue(self.target.propagate)

    def test_a_logger_without_arc_handlers_is_left_untouched(self):
        common.logger.removeHandler(self.handler)
        with common.route_logger_to_arc_log(self.name):
            self.assertEqual(self.target.handlers, [])
            self.assertEqual(self.target.level, logging.NOTSET)
            self.assertTrue(self.target.propagate)


class TestCheckRemotePathsOfPathNamingAdapters(unittest.TestCase):
    """
    An adapter whose input file names a path on the server cannot run on a server that has no
    absolute ``path``, and the shipped remote server examples had no ``path`` at all, so this is
    reported at startup rather than when the first TS search reaches it.
    """

    def _use_servers(self, servers_dict):
        """Point arc.common at ``servers_dict`` for the duration of one test."""
        original = common.servers
        common.servers = servers_dict
        self.addCleanup(setattr, common, 'servers', original)

    def test_a_server_without_a_path_is_reported(self):
        """The ordinary remote configuration, since no shipped server example defined a path."""
        self._use_servers({'remote': {'cluster_soft': 'PBS', 'address': 'host.edu', 'un': 'user'}})
        with self.assertRaises(SettingsError) as raised:
            common.check_remote_paths_of_path_naming_adapters(ess_settings={'orca': ['remote']},
                                                              ts_adapters=['heuristics', 'orca_neb'])
        self.assertIn('remote', str(raised.exception))
        self.assertIn('path', str(raised.exception))

    def test_an_absolute_path_is_accepted(self):
        """A correctly configured server must not be reported."""
        self._use_servers({'remote': {'cluster_soft': 'PBS', 'address': 'host.edu', 'un': 'user',
                                      'path': '/home'}})
        common.check_remote_paths_of_path_naming_adapters(ess_settings={'orca': ['remote']},
                                                          ts_adapters=['orca_neb'])

    def test_a_relative_path_is_reported(self):
        """A relative path is what the remote directories are rooted at, and Orca cannot follow it."""
        self._use_servers({'remote': {'cluster_soft': 'PBS', 'address': 'host.edu', 'un': 'user',
                                      'path': 'runs'}})
        with self.assertRaises(SettingsError):
            common.check_remote_paths_of_path_naming_adapters(ess_settings={'orca': ['remote']},
                                                              ts_adapters=['orca_neb'])

    def test_an_adapter_that_is_not_used_is_not_checked(self):
        """A server that no path-naming adapter runs on must not block a run that never uses one."""
        self._use_servers({'remote': {'cluster_soft': 'PBS', 'address': 'host.edu', 'un': 'user'}})
        common.check_remote_paths_of_path_naming_adapters(ess_settings={'orca': ['remote']},
                                                          ts_adapters=['heuristics', 'autotst'])

    def test_the_local_server_is_not_checked(self):
        """A local job reads its files from the directory ARC wrote them to, with no remote path."""
        self._use_servers({'local': {'cluster_soft': 'local', 'un': 'user'}})
        common.check_remote_paths_of_path_naming_adapters(ess_settings={'orca': ['local']},
                                                          ts_adapters=['orca_neb'])

    def test_the_adapter_is_checked_on_the_ess_key_it_resolves_its_server_from(self):
        """
        OrcaNEBAdapter is given its server while it is still an OrcaAdapter, so it runs wherever
        orca runs. Keying the check on "orca_neb" instead would never match a real configuration.
        """
        self._use_servers({'remote': {'cluster_soft': 'PBS', 'address': 'host.edu', 'un': 'user'}})
        common.check_remote_paths_of_path_naming_adapters(ess_settings={'orca_neb': ['remote']},
                                                          ts_adapters=['orca_neb'])

    def test_check_ess_settings_runs_the_check(self):
        """The startup path must reach it, which is the whole point of validating there."""
        self._use_servers({'remote': {'cluster_soft': 'PBS', 'address': 'host.edu', 'un': 'user'}})
        with self.assertRaises(SettingsError):
            common.check_ess_settings(ess_settings={'orca': ['remote']}, ts_adapters=['orca_neb'])

    def test_the_shipped_server_examples_define_an_absolute_path(self):
        """The documented configuration must be a working one, not the one that fails."""
        for name in ['server1', 'server2', 'server3']:
            path = settings['servers'][name].get('path')
            self.assertIsNotNone(path, f'{name} has no "path" entry')
            self.assertTrue(os.path.isabs(path), f'{name} has a relative path: {path!r}')


class TestRebaseRestartPaths(unittest.TestCase):
    """
    Contains unit tests for reading an input or restart file from the folder it lies in, as ARC.py does
    """

    def setUp(self):
        """
        A method that is run before each unit test in this class.
        """
        self.root = tempfile.mkdtemp(prefix='arc_test_rebase_')
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.here = os.path.join(self.root, 'here')
        self.other = os.path.join(self.root, 'other')
        os.makedirs(self.here)

    def read(self, text: str, name: str = 'restart.yml') -> dict:
        """Write a file in the current project folder and read it with that folder as the project directory"""
        path = os.path.join(self.here, name)
        with open(path, 'w') as f:
            f.write(text)
        return common.read_yaml_file(path=path, project_directory=self.here)

    def check_new_input_with_a_species_of_another_project(self, folder: str):
        """Check that a new input file loads a species from the given folder of another project"""
        path = os.path.join(self.other, folder, 'Species', 'N4H6', 'N4H6.yml')
        os.makedirs(os.path.dirname(path))
        shutil.copy(os.path.join(common.ARC_TESTING_PATH, 'yml_testing', 'N4H6.yml'), path)
        content = self.read(f'project: new\nspecies:\n- label: N4H6\n  yml_path: {path}\n', name='input.yml')
        self.assertEqual(ARCSpecies(species_dict=content['species'][0]).mol.get_formula(), 'H6N4')
        self.assertEqual(content['species'][0]['yml_path'], path)

    def test_new_input_points_into_the_output_folder_of_another_project(self):
        """Test that a new input file loads a species from the output folder of another project"""
        self.check_new_input_with_a_species_of_another_project('output')

    def test_new_input_points_into_the_calcs_folder_of_another_project(self):
        """Test that a new input file loads a species from the calcs folder of another project"""
        self.check_new_input_with_a_species_of_another_project('calcs')

    def test_new_input_keeps_a_path_under_the_project_directory_it_states(self):
        """Test that a path under the project directory that a new input file states is not changed"""
        content = self.read(f'project: new\nproject_directory: {self.other}\n'
                            f'species:\n- label: OH\n  xyz: {self.other}/geoms/OH.xyz\n', name='input.yml')
        self.assertEqual(content['species'][0]['xyz'], f'{self.other}/geoms/OH.xyz')

    def test_new_input_keeps_the_project_directory_it_states(self):
        """Test that a new input file keeps its own project directory"""
        content = self.read(f'project: new\nproject_directory: {self.other}\n'
                            f'species:\n- label: OH\n  smiles: "[OH]"\n', name='input.yml')
        self.assertEqual(content['project_directory'], self.other)

    def test_new_input_in_flow_style(self):
        """Test that a path in a flow-style mapping of a new input file is read as written"""
        path = f'{self.other}/calcs/Species/OH/a/out.log'
        content = self.read(f'project: new\nspecies:\n- {{label: OH, xyz: {path}, charge: 0}}\n', name='input.yml')
        self.assertEqual(content['species'][0], {'label': 'OH', 'xyz': path, 'charge': 0})

    def test_moved_restart_with_a_quoted_key(self):
        """Test that a path under a quoted key moves"""
        content = self.read("project: p\noutput:\n  plain: /old/p/calcs/Species/x/o\n"
                            "  'C#C': /old/p/calcs/Species/x/o\n")
        self.assertEqual(content['output'], {'plain': f'{self.here}/calcs/Species/x/o',
                                             'C#C': f'{self.here}/calcs/Species/x/o'})

    def test_moved_restart_with_a_nested_list(self):
        """Test that a path in a nested list moves"""
        content = self.read('project: p\noutput:\n  plain: /old/p/calcs/Species/x/o\n  nested:\n'
                            '  - - /old/p/calcs/Species/x/o\n    - 1\n')
        self.assertEqual(content['output'], {'plain': f'{self.here}/calcs/Species/x/o',
                                             'nested': [[f'{self.here}/calcs/Species/x/o', 1]]})

    def test_moved_restart_with_a_project_directory_under_the_home_folder(self):
        """Test that the project directory of a running job moves when it is written with a tilde"""
        content = self.read('project: p\noutput:\n  plain: /old/p/calcs/Species/x/o\nrunning_jobs:\n  x:\n'
                            '  - job_name: sp_a1\n    project_directory: ~/runs/p\n')
        self.assertEqual(content['running_jobs']['x'][0]['project_directory'], self.here)

    def test_moved_restart_with_paths_of_two_projects(self):
        """Test that only the paths of the most common project in ``output`` move, and one warning names both"""
        with self.assertLogs('arc', level=logging.WARNING) as logs:
            content = self.read('project: p\noutput:\n  freq: /old/p/calcs/Species/x/o\n'
                                '  geo: /old/p/output/Species/x/x.xyz\n  sp: /old/q/calcs/Species/x/o\n')
        self.assertEqual(content['output'], {'freq': f'{self.here}/calcs/Species/x/o',
                                             'geo': f'{self.here}/output/Species/x/x.xyz',
                                             'sp': '/old/q/calcs/Species/x/o'})
        self.assertEqual([record.levelno for record in logs.records], [logging.WARNING])
        self.assertIn('/old/p', logs.records[0].getMessage())
        self.assertIn('/old/q', logs.records[0].getMessage())

    def check_unmoved_restart(self, own: int, foreign: int):
        """Check that a restart file in its own folder is read as written, with no warning"""
        paths = [f'{self.here}/calcs/Species/x/{i}' for i in range(own)] \
            + [f'{self.other}/calcs/Species/x/{i}' for i in range(foreign)]
        restart = {'project': 'p', 'output': {'x': {'paths': paths}},
                   'species': [{'label': 'x', 'yml_path': f'{self.other}/output/Species/x/x.yml'}]}
        with self.assertNoLogs('arc', level=logging.WARNING):
            content = self.read(common.to_yaml(restart))
        self.assertEqual(content, restart)

    def test_unmoved_restart_with_a_species_of_another_project(self):
        """Test that an unmoved restart file with a species of another project is not changed"""
        self.check_unmoved_restart(own=2, foreign=0)

    def test_unmoved_restart_with_more_paths_of_another_project(self):
        """Test that an unmoved restart file is not changed when most paths in ``output`` are of another project"""
        self.check_unmoved_restart(own=1, foreign=2)

    def test_moved_restart_with_running_jobs(self):
        """Test that each path below the project directory of the running jobs moves, and nothing else changes"""

        def restart(project: str, *job_directories: str) -> dict:
            return {'output': {'H2O': {'paths': {'freq': f'{project}/calcs/Species/H2O/freq_a1/output.out',
                                                 'irc': [f'{project}/calcs/TSs/TS0/irc_a2/output.out'],
                                                 'composite': ''}}},
                    'species': [{'label': 'H2O', 'extensions': {'/old/runs/p/key': (f'{project}/pair', 1)},
                                 'rotors_dict': {0: {'scan_path': f'{project}/output/Species/H2O/rotors/a3.out'}},
                                 'yml_path': '/old/runs/p2/output/Species/OH/OH.yml'},
                                {'label': 'TS0', 'checkfile': f'{project}/calcs/TS_guesses/TS0/tsg_a4/check.chk'}],
                    'reactions': [{'label': 'rxn', 'ts_xyz_guess': f'{project}/output/rxns/rxn/ts.xyz'}],
                    'running_jobs': {'H2O': [{'job_name': f'sp_a{i}', 'project_directory': directory}
                                             for i, directory in enumerate(job_directories)]},
                    'notes': 'It ran in /old/runs/p, a sibling of /old/runs/p2'}

        content = self.read(common.to_yaml(restart('/old/runs/p', '/old/runs/p', '/old/runs/p/', 'runs/p')))
        self.assertEqual(content, restart(self.here, self.here, self.here, self.here))

    def test_moved_restart_with_a_top_level_project_directory(self):
        """Test that the top-level project directory of a moved restart file becomes the current one"""
        content = self.read('project_directory: /old/p\noutput:\n  freq: /old/p/calcs/Species/x/o\n')
        self.assertEqual(content, {'project_directory': self.here,
                                   'output': {'freq': f'{self.here}/calcs/Species/x/o'}})

    def test_moved_restart_with_one_wrapped_path(self):
        """Test that a path that YAML wraps moves whole, whichever project subfolder it is the only one in"""
        old = '/home/user/My Research Projects/combustion of oxygenated fuels/ARC runs/project one'
        task = 'tasks/H2O/attempts/0/calcs/Species/H2O/sp_a1/output.out'
        for path in [f'calcs/Species/H2O/pipe_species_sp_0/{task}', f'calcs/batches/pipe_species_sp_0/{task}',
                     'calcs/TSs/TS0/freq a2/output.out', 'calcs/TS_guesses/TS0/tsg_a3/check.chk',
                     "output/Species/H2O/geometry/it's: the H2O #1.xyz", 'output/rxns/rxn/ts.xyz']:
            with self.subTest(path=path):
                text = common.to_yaml({'output': {'H2O': {'paths': {'geo': f'{old}/{path}'}}}})
                self.assertNotIn(old, text)
                self.assertEqual(self.read(text)['output']['H2O']['paths']['geo'], f'{self.here}/{path}')

    def test_moved_restart_of_a_project_in_the_root_folder(self):
        """Test that only the calcs and output paths of a project in the root folder move"""
        content = self.read("output:\n  x:\n    composite: ''\n    freq: /calcs/Species/x/o\n"
                            "species:\n- yml_path: /elsewhere/x.yml\n")
        self.assertEqual(content, {'output': {'x': {'composite': '', 'freq': f'{self.here}/calcs/Species/x/o'}},
                                   'species': [{'yml_path': '/elsewhere/x.yml'}]})

    def test_moved_restart_into_a_folder_with_a_space_in_its_name(self):
        """Test that paths move whole and unquoted into a project folder with a space in its name"""
        self.here = os.path.join(self.root, 'new folder')
        os.makedirs(self.here)
        content = self.read('output:\n  x:\n    freq: /old/p/calcs/Species/x/o\n'
                            'species:\n- yml_path: /old/p/output/Species/x/x.yml\n')
        self.assertEqual(content, {'output': {'x': {'freq': f'{self.root}/new folder/calcs/Species/x/o'}},
                                   'species': [{'yml_path': f'{self.root}/new folder/output/Species/x/x.yml'}]})

    def test_moved_restart_is_saved_and_read_again(self):
        """Test that a moved restart file that is saved and read again gives the same data, and no other file"""
        content = self.read('output:\n  x:\n    freq: /old/p/calcs/Species/x/o\nrunning_jobs:\n  x:\n'
                            '  - job_name: sp_a1\n    project_directory: /old/p\n')
        self.assertEqual(content['output']['x']['freq'], f'{self.here}/calcs/Species/x/o')
        path = os.path.join(self.here, 'restart.yml')
        common.save_yaml_file(path=path, content=content)
        self.assertEqual(common.read_yaml_file(path=path, project_directory=self.here), content)
        self.assertEqual(os.listdir(self.here), ['restart.yml'])

    def make_files(self, *paths: str):
        """Make empty files, and the folders they are in"""
        for path in paths:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, 'w').close()

    def read_species(self, *species: dict, geo: str = '') -> list:
        """Read the given species from a restart file with no running job and one path in ``output``"""
        return self.read(common.to_yaml({'output': {'x': {'paths': {'geo': geo}}}, 'species': [*species]}))['species']

    def test_moved_restart_with_empty_output_paths(self):
        """Test that the paths ARC saved in a TS move, and the paths of two other projects do not"""
        checkfile, log = 'calcs/TSs/TS0/opt_a1/check.chk', 'calcs/TS_guesses/TS0/tsg_a2/stringfile.xyz0000'

        def ts(project: str) -> dict:
            return {'label': 'TS0', 'rotors_dict': None, 'checkfile': f'{project}/{checkfile}', 'ts_guesses': [
                {'log_path': f'{project}/{log}', 'method_source_paths': {'xtb_gsm': f'{project}/{log}'}}]}

        yml_files = [f'output/Species/{label}/{label}.yml' for label in 'ABCD']
        self.make_files(*[f'{self.here}/{path}' for path in [checkfile, log] + yml_files],
                        *[f'{self.other}/{path}' for path in yml_files])
        others = [{'yml_path': f'{self.other}/{path}'} for path in yml_files] \
            + [{'checkfile': '/old/q/calcs/Species/E/opt_a1/check.chk'}, {'checkfile': '/elsewhere/check.chk'}]
        with self.assertNoLogs('arc', level=logging.WARNING):
            species = self.read_species(ts('/old/p'), *others)
        self.assertEqual(species, [ts(self.here)] + others)

    def test_moved_restart_with_one_path_in_a_species(self):
        """Test that each path ARC saves in a species shows the old project directory when it is the only one"""
        path = 'calcs/Species/x/job_a1/output.out'
        self.make_files(f'{self.here}/{path}')
        for name, build in {'checkfile': lambda p: {'checkfile': p},
                            'conformer_logs': lambda p: {'conformer_logs': [None, p]},
                            'freq_log_path': lambda p: {'nmd_record': {'freq_log_path': p}},
                            'log_path': lambda p: {'ts_guesses': [{'log_path': p}]},
                            'method_source_paths': lambda p: {'ts_guesses': [{'method_source_paths': {'xtb_gsm': p}}]},
                            'scan_path': lambda p: {'rotors_dict': {0: {'scan_path': p}}},
                            'log': lambda p: {'derived_stability_verdict': {'log': p}}}.items():
            with self.subTest(name=name):
                self.assertEqual(self.read_species(build(f'/old/p/{path}')), [build(f'{self.here}/{path}')])

    def test_unmoved_restart_with_a_missing_checkfile(self):
        """Test that paths stay with no warning: of another project with one file left, and of this one with none"""
        others, own = [[{'checkfile': f'{project}/calcs/Species/{label}/opt_a1/check.chk'} for label in 'AB']
                       for project in [self.other, self.here]]
        self.make_files(others[0]['checkfile'])
        for species in [others, own]:
            with self.subTest(species=species), self.assertNoLogs('arc', level=logging.WARNING):
                self.assertEqual(self.read_species(*species), species)
        self.assertEqual(self.read('output:\n  x: 1\n'), {'output': {'x': 1}})

    def test_moved_restart_without_its_files(self):
        """Test that the paths stay when their files are nowhere, and one warning names the old project directory"""
        species = {'checkfile': '/old/p/calcs/TSs/TS0/opt_a1/check.chk'}
        with self.assertLogs('arc', level=logging.WARNING) as logs:
            self.assertEqual(self.read_species(species), [species])
        self.assertEqual([record.levelno for record in logs.records], [logging.WARNING])
        self.assertIn('/old/p', logs.records[0].getMessage())

    def test_moved_restart_shows_its_old_directory_in_output_first(self):
        """Test that a path in ``output`` shows the old project directory before the paths of the species do"""
        path = 'calcs/Species/x/opt_a1/check.chk'
        self.make_files(f'{self.here}/{path}', f'{self.other}/{path}')
        species = [{'checkfile': f'{self.other}/{path}'}, {'checkfile': f'/old/p/{path}'}]
        self.assertEqual(self.read_species(*species, geo='/old/p/calcs/Species/x/opt_a1/output.out'),
                         [species[0], {'checkfile': f'{self.here}/{path}'}])

    def read_with_warnings(self, restart: dict) -> tuple[dict, list[str]]:
        """Read a restart file with the given content, and return what was read and the text of each warning"""
        logger = common.get_logger()
        with patch.object(logger, 'handle', wraps=logger.handle) as handle:
            content = self.read(common.to_yaml(restart))
        records = [call.args[0] for call in handle.call_args_list]
        return content, [record.getMessage() for record in records if record.levelno >= logging.WARNING]

    def check_path_left_in_the_other_project(self, field: str, files_in: list[str], moves: bool):
        """
        Check a restart file with a path of the current project in ``output`` and one of the other in a species.

        Args:
            field (str): The field of the species that has the path of the other project.
            files_in (list[str]): The project folders that have the file.
            moves (bool): Whether the path must move, with one warning that has it in full. Else no warning may come.
        """
        place = f'calcs/Species/x/{field}_a1/output.out'

        def species(project: str) -> dict:
            path = f'{project}/{place}'
            return {'conformer_logs': {'conformer_logs': [None, path]},
                    'freq_log_path': {'nmd_record': {'freq_log_path': path}},
                    'log': {'derived_stability_verdict': {'log': path}},
                    'log_path': {'ts_guesses': [{'log_path': path}]},
                    'method_source_paths': {'ts_guesses': [{'method_source_paths': {'xtb_gsm': path}}]},
                    'scan_path': {'rotors_dict': {0: {'scan_path': path}}}}.get(field, {field: path})

        self.make_files(*[f'{project}/{place}' for project in files_in])
        content, warnings = self.read_with_warnings(
            {'output': {'x': {'paths': {'geo': f'{self.here}/calcs/Species/x/opt_a0/output.out'}}},
             'species': [species(self.other)]})
        self.assertEqual(content['species'], [species(self.here if moves else self.other)])
        self.assertEqual([f'{self.other}/{place}' in warning for warning in warnings], [True] if moves else [])

    def test_left_path_moves_when_its_file_is_only_here(self):
        """Test that each path ARC saves in a species moves with a warning if its file is only in this project"""
        for field in ['checkfile', 'conformer_logs', 'freq_log_path', 'log', 'log_path', 'method_source_paths',
                      'scan_path']:
            with self.subTest(field=field):
                self.check_path_left_in_the_other_project(field, files_in=[self.here], moves=True)

    def test_left_path_stays_when_its_file_is_still_there(self):
        """Test that a path of another project stays when its file is there, though this project has one as well"""
        for field in ['checkfile', 'conformer_logs', 'freq_log_path', 'log', 'log_path', 'method_source_paths',
                      'scan_path']:
            with self.subTest(field=field):
                self.check_path_left_in_the_other_project(field, files_in=[self.here, self.other], moves=False)

    def test_left_path_stays_when_its_file_is_nowhere(self):
        """Test that a path of another project stays when neither project has its file"""
        for field in ['checkfile', 'conformer_logs', 'freq_log_path', 'log', 'log_path', 'method_source_paths',
                      'scan_path']:
            with self.subTest(field=field):
                self.check_path_left_in_the_other_project(field, files_in=[], moves=False)

    def test_left_path_that_a_user_gave_stays(self):
        """Test that the path of a species file stays when its file is only in this project"""
        self.check_path_left_in_the_other_project('yml_path', files_in=[self.here], moves=False)

    def test_left_paths_of_a_second_old_project_in_output(self):
        """Test that the paths of a second old project move if their files are here, and one warning has them all"""
        geo, irc = 'calcs/Species/x/opt_a1/output.out', 'calcs/TSs/TS0/irc_a2/output.out'
        self.make_files(f'{self.here}/{geo}', f'{self.here}/{irc}')

        def output(second: str, first: str) -> dict:
            return {'x': {'paths': {'geo': f'{second}/{geo}', 'irc': [f'{second}/{irc}']}},
                    'y': {'paths': {key: f'{first}/calcs/Species/y/{key}/output.out' for key in ['geo', 'freq', 'sp']}}}

        content, warnings = self.read_with_warnings({'output': output(second='/old/q', first='/old/p')})
        self.assertEqual(content['output'], output(second=self.here, first=self.here))
        named = [warning for warning in warnings if f'/old/q/{geo}' in warning or f'/old/q/{irc}' in warning]
        self.assertEqual(len(named), 1)
        for text in [f'/old/q/{geo}', f'/old/q/{irc}', self.here]:
            self.assertIn(text, named[0])

    def read_with_a_running_job(self, *projects: str, stated: str = '/old/p') -> tuple[dict, list[str]]:
        """Read a restart file with a running job in the stated project and a path of each given one in ``output``"""
        content, warnings = self.read_with_warnings(
            {'output': {'x': [f'{project}/calcs/Species/x/opt_a1/output.out' for project in projects]},
             'running_jobs': {'x': [{'job_name': 'sp_a2', 'project_directory': stated}]}})
        return content['output'], warnings

    def test_running_jobs_and_output_name_different_projects(self):
        """Test that the project of the running jobs decides, and one warning names it and the one in ``output``"""
        output, warnings = self.read_with_a_running_job('/old/p', '/old/q')
        self.assertEqual(output, {'x': [f'{self.here}/calcs/Species/x/opt_a1/output.out',
                                        '/old/q/calcs/Species/x/opt_a1/output.out']})
        self.assertEqual([('/old/p' in warning, '/old/q' in warning) for warning in warnings], [(True, True)])

    def test_running_jobs_and_output_name_the_same_project(self):
        """Test that no warning comes when ``output`` has only paths of the running jobs' project and of this one"""
        output, warnings = self.read_with_a_running_job('/old/p', self.here)
        self.assertEqual(output, {'x': [f'{self.here}/calcs/Species/x/opt_a1/output.out'] * 2})
        self.assertEqual(warnings, [])

    def test_running_jobs_name_this_project_and_output_another_one(self):
        """Test that no warning comes when the project was not moved, though ``output`` has a path of another one"""
        output, warnings = self.read_with_a_running_job('/old/q', stated=self.here)
        self.assertEqual(output, {'x': ['/old/q/calcs/Species/x/opt_a1/output.out']})
        self.assertEqual(warnings, [])


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
