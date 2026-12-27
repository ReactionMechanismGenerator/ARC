#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.main module
"""

import logging
import os
import shutil
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from arc.common import ARC_INPUT_SCHEMA_VERSION, VERSION, get_logger, read_yaml_file
from arc.exceptions import InputError
from arc.imports import settings
from arc.job.adapters.common import ts_adapters_by_rmg_family
from arc.job.adapters.gaussian import GaussianAdapter
from arc.job.ssh import SSHClient
from arc.level import Level
from arc.main import ARC, process_adaptive_levels, ts_adapter_failure_lines
from arc.output import EnergyCorrections
from arc.reaction import ARCReaction
from arc.scheduler import Scheduler
from arc.settings.settings import default_levels_of_theory as repo_default_levels_of_theory
from arc.species.species import ARCSpecies

servers = settings['servers']


def setUpModule():
    """Give each run in this module an answer on the database folder, so that no RMG child starts."""
    patcher = patch('arc.main.check_rmg_database_folder', return_value='same')
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class TestARC(unittest.TestCase):
    """
    Contains unit tests for the ARC class
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.scratch_dir = tempfile.mkdtemp(prefix='arc_test_main_')
        cls.addClassCleanup(shutil.rmtree, cls.scratch_dir, ignore_errors=True)
        cls.servers = servers.keys()
        cls.job_types1 = {'conf_opt': True,
                          'opt': True,
                          'fine_grid': False,
                          'freq': True,
                          'sp': True,
                          'conf_sp': False,
                          'rotors': False,
                          'orbitals': False,
                          'lennard_jones': False,
                          'bde': True,
                          }

    def test_as_dict(self):
        """Test the as_dict() method of ARC"""
        spc1 = ARCSpecies(label='spc1',
                          smiles='CC',
                          compute_thermo=False,
                          )
        arc0 = ARC(project='arc_test',
                   project_directory=os.path.join(self.scratch_dir, 'arc_test'),
                   job_types=self.job_types1,
                   species=[spc1],
                   level_of_theory='ccsd(t)-f12/cc-pvdz-f12//b3lyp/6-311+g(3df,2p)',
                   ts_adapters=['heuristics', 'linear', 'AutoTST', 'GCN', 'xtb_gsm', 'orca_neb'],
                   )
        arc0.freq_level.args['keyword']['general'] = 'scf=(NDamp=30)'
        restart_dict = arc0.as_dict()
        long_thermo_description = restart_dict['species'][0]['long_thermo_description']
        self.assertIn('Bond corrections:', long_thermo_description)
        self.assertIn("'C-C': 1", long_thermo_description)
        self.assertIn("'C-H': 6", long_thermo_description)
        # mol.atoms are not tested since all id's (including connectivity) changes depending on how the test is run.
        expected_dict = {'schema_version': ARC_INPUT_SCHEMA_VERSION,
                         'arc_version': VERSION,
                         'arkane_level_of_theory': {'basis': 'cc-pvdz-f12',
                                                    'method': 'ccsd(t)-f12',
                                                    'method_type': 'wavefunction',
                                                    'software': 'molpro'},
                         'conformer_opt_level': {'basis': 'def2svp',
                                             'compatible_ess': ['gaussian', 'terachem'],
                                             'method': 'wb97xd',
                                             'method_type': 'dft',
                                             'software': 'gaussian'},
                         'ess_settings': {'ase': ['local'],
                                          'cfour': ['local'],
                                          'gaussian': ['local', 'server2'],
                                          'gcn': ['local'],
                                          'mockter': ['local'],
                                          'molpro': ['local', 'server2'],
                                          'onedmin': ['server1'],
                                          'openbabel': ['local'],
                                          'orca': ['local'],
                                          'orca_neb': ['local'],
                                          'pyscf': ['local'],
                                          'qchem': ['server1'],
                                          'rits': ['local'],
                                          'terachem': ['server1'],
                                          'torchani': ['local'],
                                          'xtb': ['local'],
                                          'xtb_gsm': ['local'],
                                          },
                         'freq_level': {'args': {'block': {},
                                                 'keyword': {'general': 'scf=(NDamp=30)'}},
                                        'basis': '6-311+g(3df,2p)',
                                        'method': 'b3lyp',
                                        'method_type': 'dft',
                                        'software': 'gaussian'},
                         'freq_scale_factor': 0.967,
                         'irc_level': {'basis': '6-311+g(3df,2p)',
                                       'method': 'b3lyp',
                                       'method_type': 'dft',
                                       'software': 'gaussian'},
                         'job_memory': 14,
                         'job_types': {'bde': True,
                                       'conf_opt': True,
                                       'conf_sp': False,
                                       'fine': False,
                                       'freq': True,
                                       'irc': True,
                                       'onedmin': False,
                                       'opt': True,
                                       'orbitals': False,
                                       'rotors': False,
                                       'sp': True,
                                       'stability': False},
                         'max_job_time': 120,
                         'opt_level': {'basis': '6-311+g(3df,2p)',
                                       'method': 'b3lyp',
                                       'method_type': 'dft',
                                       'software': 'gaussian'},
                         'project': 'arc_test',
                         'sp_level': {'basis': 'cc-pvdz-f12',
                                      'method': 'ccsd(t)-f12',
                                      'method_type': 'wavefunction',
                                      'software': 'molpro'},
                         'species': [{'bond_corrections': {'C-C': 1, 'C-H': 6},
                                      'compute_thermo': False,
                                      'label': 'spc1',
                                      'long_thermo_description': long_thermo_description,
                                      'mol': {'atom_order': restart_dict['species'][0]['mol']['atom_order'],
                                              'atoms': restart_dict['species'][0]['mol']['atoms'],
                                              'multiplicity': 1,
                                              'props': {}},
                                      'multiplicity': 1,
                                      'number_of_rotors': 0}],
                         'ts_adapters': ['heuristics', 'linear', 'AutoTST', 'GCN', 'xtb_gsm', 'orca_neb']}
        # import pprint  # left intentionally for debugging
        # print(pprint.pprint(restart_dict))
        self.assertEqual(restart_dict, expected_dict)

    def test_from_dict(self):
        """Test the from_dict() method of ARC"""
        restart_dict = {'composite_method': '',
                        'conformer_opt_level': 'b97-d3/6-311+g(d,p)',
                        'freq_level': 'wb97x-d3/6-311+g(d,p)',
                        'freq_scale_factor': 0.96,
                        'opt_level': 'wb97x-d3/6-311+g(d,p)',
                        'project': 'testing_from_dict',
                        'reactions': [],
                        'scan_level': '',
                        'sp_level': 'ccsd(t)-f12/cc-pvqz-f12',
                        'species': [{'bond_corrections': {'C-C': 1, 'C-H': 6},
                                     'charge': 1,
                                     'conformer_energies': [],
                                     'conformers': [],
                                     'external_symmetry': 1,
                                     'compute_thermo': False,
                                     'is_ts': False,
                                     'label': 'testing_spc1',
                                     'mol': '1 C u0 p0 c0 {2,S} {3,S} {4,S} {5,S}\n2 C u0 p0 c0 {1,S} {6,S} {7,S} {8,S}'
                                            '\n3 H u0 p0 c0 {1,S}\n4 H u0 p0 c0 {1,S}\n5 H u0 p0 c0 {1,S}\n6 H u0 p0 '
                                            'c0 {2,S}\n7 H u0 p0 c0 {2,S}\n8 H u0 p0 c0 {2,S}\n',
                                     'multiplicity': 2,
                                     'neg_freqs_trshed': [],
                                     'number_of_rotors': 0,
                                     'opt_level': '',
                                     'optical_isomers': 1,
                                     'rotors_dict': {},
                                     'xyzs': []}],
                        'project_directory': os.path.join(
                            self.scratch_dir, 'arc_project_for_testing_delete_after_usage_test_from_dict'),
                        }
        arc1 = ARC(project='wrong',
                   project_directory=os.path.join(self.scratch_dir, 'wrong'),
                   freq_scale_factor=0.95)
        self.assertEqual(arc1.freq_scale_factor, 0.95)  # user input
        arc2 = ARC(**restart_dict)
        self.assertEqual(arc2.freq_scale_factor, 0.96)  # loaded from the restart dict
        self.assertEqual(arc2.project, 'testing_from_dict')
        self.assertIn('arc_project_for_testing_delete_after_usage', arc2.project_directory)
        self.assertTrue(arc2.job_types['fine'])
        self.assertTrue(arc2.job_types['rotors'])
        self.assertEqual(arc2.sp_level.simple(), 'ccsd(t)-f12/cc-pvqz-f12')
        self.assertEqual(arc2.level_of_theory, '')
        self.assertEqual(arc2.species[0].label, 'testing_spc1')
        self.assertFalse(arc2.species[0].is_ts)
        self.assertEqual(arc2.species[0].charge, 1)

    def test_from_dict_specific_job(self):
        """Test the from_dict() method of ARC"""
        restart_dict = {'specific_job_type': 'bde',
                        'project': 'unit_test_specific_job',
                        'project_directory': os.path.join(self.scratch_dir, 'unit_test_specific_job'),
                        }
        arc1 = ARC(**restart_dict)
        job_type_expected = {'conf_opt': False, 'conf_sp': False, 'opt': True, 'freq': True, 'sp': True, 'rotors': False,
                             'orbitals': False, 'bde': True, 'onedmin': False, 'fine': True, 'irc': False,
                             'stability': False}
        self.assertEqual(arc1.job_types, job_type_expected)

    def test_rotor_scan_resolution_input_key(self):
        """Test the rotor_scan_resolution input key is parsed, stored, and round-tripped."""
        arc0 = ARC(project='arc_test_scan_res',
                   project_directory=os.path.join(self.scratch_dir, 'arc_test_scan_res'),
                   rotor_scan_resolution=4.0)
        self.assertEqual(arc0.rotor_scan_resolution, 4.0)
        self.assertEqual(arc0.as_dict()['rotor_scan_resolution'], 4.0)
        # Absent the key, the attribute is None and it is not written to the restart dict,
        # so an existing project's restart file is byte-identical to before this change.
        arc1 = ARC(project='arc_test_no_scan_res',
                   project_directory=os.path.join(self.scratch_dir, 'arc_test_no_scan_res'))
        self.assertIsNone(arc1.rotor_scan_resolution)
        self.assertNotIn('rotor_scan_resolution', arc1.as_dict())

    def test_rotor_scan_resolution_guard(self):
        """Test that a rotor scan resolution coarser than 20 degrees is refused."""
        with self.assertRaises(InputError):
            ARC(project='arc_test_coarse_scan_res',
                project_directory=os.path.join(self.scratch_dir, 'arc_test_coarse_scan_res'),
                rotor_scan_resolution=30.0)
        with self.assertRaises(InputError):
            ARC(project='arc_test_nonpositive_scan_res',
                project_directory=os.path.join(self.scratch_dir, 'arc_test_nonpositive_scan_res'),
                rotor_scan_resolution=0.0)
        # A non-numeric type (e.g. a quoted YAML value) is refused with a consistent InputError
        # rather than raising a raw TypeError from the numeric comparison.
        with self.assertRaises(InputError):
            ARC(project='arc_test_str_scan_res',
                project_directory=os.path.join(self.scratch_dir, 'arc_test_str_scan_res'),
                rotor_scan_resolution='4.0')
        # A bool is an int subclass; it must be refused rather than silently read as 1 or 0.
        with self.assertRaises(InputError):
            ARC(project='arc_test_true_scan_res',
                project_directory=os.path.join(self.scratch_dir, 'arc_test_true_scan_res'),
                rotor_scan_resolution=True)
        with self.assertRaises(InputError):
            ARC(project='arc_test_false_scan_res',
                project_directory=os.path.join(self.scratch_dir, 'arc_test_false_scan_res'),
                rotor_scan_resolution=False)
        # A value that does not divide 360 evenly leaves a fractional final step and is refused.
        with self.assertRaises(InputError):
            ARC(project='arc_test_indivisible_scan_res',
                project_directory=os.path.join(self.scratch_dir, 'arc_test_indivisible_scan_res'),
                rotor_scan_resolution=7.0)
        # Exactly 20 degrees (18 points) is the coarsest still accepted.
        arc0 = ARC(project='arc_test_boundary_scan_res',
                   project_directory=os.path.join(self.scratch_dir, 'arc_test_boundary_scan_res'),
                   rotor_scan_resolution=20.0)
        self.assertEqual(arc0.rotor_scan_resolution, 20.0)

    def test_allow_not_verified_in_libraries_must_be_a_bool(self):
        """A false-like string (e.g. YAML ``no``, loaded as the string 'no') is refused, not read as consent."""
        for value in ('no', 'false', 'off', 1):
            with self.assertRaises(InputError):
                ARC(project='arc_test_not_verified_str', allow_not_verified_in_libraries=value,
                    project_directory=os.path.join(self.scratch_dir, 'arc_test_not_verified_str'))
        self.assertTrue(ARC(project='arc_test_not_verified_true',
                            project_directory=os.path.join(self.scratch_dir, 'arc_test_not_verified_true'),
                            allow_not_verified_in_libraries=True).allow_not_verified_in_libraries)

    def test_check_project_name(self):
        """Test project name invalidity"""
        with self.assertRaises(InputError):
            ARC(project='ar c')
        with self.assertRaises(InputError):
            ARC(project='ar:c')
        with self.assertRaises(InputError):
            ARC(project='ar<c')
        with self.assertRaises(InputError):
            ARC(project='ar%c')

    def test_determine_model_chemistry_and_freq_scale_factor(self):
        """Test determining the model chemistry and the frequency scaling factor"""
        arc0 = ARC(project='arc_model_chemistry_test',
                   project_directory=os.path.join(self.scratch_dir, 'arc_model_chemistry_test'),
                   level_of_theory='CBS-QB3')
        self.assertEqual(str(arc0.arkane_level_of_theory), "cbs-qb3, software: gaussian")
        self.assertEqual(arc0.freq_scale_factor, 1.004)

        arc1 = ARC(project='arc_model_chemistry_test',
                   project_directory=os.path.join(self.scratch_dir, 'arc_model_chemistry_test'),
                   level_of_theory='cbs-qb3-paraskevas')
        self.assertEqual(str(arc1.arkane_level_of_theory), 'cbs-qb3-paraskevas, software: gaussian')
        self.assertEqual(arc1.freq_scale_factor, 1.004)
        self.assertEqual(arc1.bac_type, 'p')

        arc2 = ARC(project='arc_model_chemistry_test',
                   project_directory=os.path.join(self.scratch_dir, 'arc_model_chemistry_test'),
                   level_of_theory='ccsd(t)-f12/cc-pvtz-f12//m062x/cc-pvtz')
        self.assertEqual(str(arc2.arkane_level_of_theory), 'ccsd(t)-f12/cc-pvtz-f12, software: molpro')
        self.assertEqual(arc2.freq_scale_factor, 0.955)

        arc3 = ARC(project='arc_model_chemistry_test',
                   project_directory=os.path.join(self.scratch_dir, 'arc_model_chemistry_test'),
                   sp_level='ccsd(t)-f12/cc-pvtz-f12', opt_level='wb97xd/def2tzvp')
        self.assertEqual(str(arc3.arkane_level_of_theory), 'ccsd(t)-f12/cc-pvtz-f12, software: molpro')
        self.assertEqual(arc3.freq_scale_factor, 0.988)

    def test_g4_composite_takes_its_prescribed_freq_level_and_scale_factor(self):
        """Test that ARC pairs the G4 composite with the level the shipped settings prescribe.

        Patched with the repository's own mapping rather than read live: ``arc/imports.py`` overlays
        ``~/.arc/settings.py``, which may still carry the pre-mapping ``'B3LYP/CBSB7'`` string, and
        G4 would then silently take CBS-QB3's frequency level. Asserting against the repository
        default is what makes this a check on the shipped data instead of on local configuration.
        """
        with patch.dict('arc.level.default_levels_of_theory',
                        {'freq_for_composite': repo_default_levels_of_theory['freq_for_composite']}):
            arc_g4 = ARC(project='test',
                         project_directory=os.path.join(self.scratch_dir, 'test'),
                         composite_method='g4')
        self.assertEqual(arc_g4.composite_method.simple(), 'g4')
        self.assertEqual(arc_g4.freq_level.simple(), 'b3lyp/6-31g(2df,p)')
        self.assertEqual(arc_g4.freq_scale_factor, 0.9992)
        self.assertIsNone(arc_g4.sp_level)

    _SP_ONLY_JOB_TYPES = {'conf_opt': False, 'conf_sp': False, 'opt': False, 'freq': False, 'sp': True,
                          'rotors': False, 'irc': False, 'orbitals': False, 'lennard_jones': False, 'bde': False}

    def _composite_arc(self, **kwargs):
        """Initialize a composite ARC against the repository's own freq_for_composite mapping.

        ``calc_freq_factor=False`` for the same reason the composite cases in
        ``test_determine_model_chemistry_for_job_types`` use it: G3 has no entry in
        ``data/freq_scale_factors.yml``, and ``check_freq_scaling_factor()`` would then spawn Truhlar
        scale-factor QM jobs for small species nobody asked for - an hour of them, and unrelated to
        what is under test here.

        Args:
            **kwargs: Passed to ``ARC``.

        Returns:
            ARC: The initialized object.
        """
        with patch.dict('arc.level.default_levels_of_theory',
                        {'freq_for_composite': repo_default_levels_of_theory['freq_for_composite']}):
            return ARC(project='test',
                       project_directory=os.path.join(self.scratch_dir, 'test'),
                       calc_freq_factor=False, compute_thermo=False, compute_rates=False,
                       **kwargs)

    def test_a_composite_run_without_frequencies_needs_no_prescribed_freq_level(self):
        """A composite with no prescribed frequency level must not abort a run that asks for no frequencies.

        ARC refuses to guess a composite's frequency level, because the scale factor stored for a composite
        is that protocol's own ZPE factor. That refusal belongs where the level is actually used: the
        non-composite path leaves freq_level unset when 'freq' is off, while a single-point-only composite
        run used to raise at initialization, before any job existed to be mispaired.
        """
        arc_sp = self._composite_arc(composite_method='g3', job_types=self._SP_ONLY_JOB_TYPES)
        self.assertEqual(arc_sp.composite_method.simple(), 'g3')
        self.assertIsNone(arc_sp.freq_level)

    def test_a_composite_run_with_frequencies_still_refuses_an_unprescribed_freq_level(self):
        """Requesting frequencies for a composite ARC has no level for must still raise, not guess one"""
        with self.assertRaises(ValueError):
            self._composite_arc(composite_method='g3', job_types=dict(self._SP_ONLY_JOB_TYPES, freq=True))

    def test_a_composite_irc_run_still_needs_a_prescribed_freq_level(self):
        """An IRC run needs the composite's frequency level even with no frequency job requested.

        ``opt_level`` is None for a composite run, so ``spawn_post_irc_jobs()`` optimizes its endpoint
        species at ``freq_level``. Gating this resolution on job_types['freq'] alone would hand that call
        a None level instead of raising here, where the message says what to do about it.
        """
        with self.assertRaises(ValueError):
            self._composite_arc(composite_method='g3', job_types=dict(self._SP_ONLY_JOB_TYPES, irc=True))

    def test_determine_model_chemistry_for_job_types(self):
        """Test determining the model chemistry specification dictionary for job types"""
        # Test conflicted inputs: specify both level_of_theory and composite_method
        with self.assertRaises(InputError):
            ARC(project='test',
                project_directory=os.path.join(self.scratch_dir, 'test'),
                level_of_theory='ccsd(t)-f12/cc-pvtz-f12//wb97x-d/aug-cc-pvtz',
                composite_method='cbs-qb3')

        # Test illegal level of theory specification (method contains multiple slashes)
        with self.assertRaises(ValueError):
            ARC(project='test',
                project_directory=os.path.join(self.scratch_dir, 'test'),
                level_of_theory='dlpno-mp2-f12/D/cc-pVDZ(fi/sf/fw)//b3lyp/G/def2svp')

        # Test illegal job level specification (method contains multiple slashes)
        with self.assertRaises(ValueError):
            ARC(project='test',
                project_directory=os.path.join(self.scratch_dir, 'test'),
                opt_level='b3lyp/d/def2tzvp/def2tzvp/c')

        # Test illegal job level specification (method contains empty space)
        with self.assertRaises(ValueError):
            ARC(project='test',
                project_directory=os.path.join(self.scratch_dir, 'test'),
                opt_level='b3lyp/def2tzvp def2tzvp/c')

        # Test direct job level specification conflicts with level of theory specification
        with self.assertRaises(InputError):
            ARC(project='test',
                project_directory=os.path.join(self.scratch_dir, 'test'),
                level_of_theory='b3lyp/sto-3g', opt_level='wb97xd/def2tzvp')

        # Test deduce levels from default method from settings.py
        arc1 = ARC(project='test',
                   project_directory=os.path.join(self.scratch_dir, 'test'))
        self.assertEqual(arc1.opt_level.simple(), 'wb97xd/def2tzvp')
        self.assertEqual(arc1.freq_level.simple(), 'wb97xd/def2tzvp')
        self.assertEqual(arc1.sp_level.simple(), 'ccsd(t)-f12/cc-pvtz-f12')

        # Test deduce levels from composite method specification
        arc2 = ARC(project='test',
                   project_directory=os.path.join(self.scratch_dir, 'test'),
                   composite_method='cbs-qb3')
        self.assertIsNotNone(arc2.opt_level)
        self.assertIsNone(arc2.sp_level)
        self.assertIsNone(arc2.orbitals_level)
        self.assertEqual(arc2.freq_level.simple(), 'b3lyp/cbsb7')
        self.assertEqual(arc2.scan_level.simple(), 'b3lyp/cbsb7')
        self.assertEqual(arc2.composite_method.simple(), 'cbs-qb3')

        # Test deduce levels from level of theory specification
        arc3 = ARC(project='test',
                   project_directory=os.path.join(self.scratch_dir, 'test'),
                   level_of_theory='ccsd(t)-f12/cc-pvtz-f12//wb97m-v/def2tzvpd', freq_scale_factor=1)
        self.assertEqual(arc3.opt_level.simple(), 'wb97m-v/def2tzvpd')
        self.assertEqual(arc3.freq_level.simple(), 'wb97m-v/def2tzvpd')
        self.assertEqual(arc3.sp_level.simple(), 'ccsd(t)-f12/cc-pvtz-f12')
        self.assertEqual(arc3.scan_level.simple(), 'wb97m-v/def2tzvpd')
        self.assertIsNone(arc3.orbitals_level)

        arc4 = ARC(project='test',
                   project_directory=os.path.join(self.scratch_dir, 'test'),
                   opt_level='wb97x-d3/6-311++G(3df,3pd)', freq_level='m062x/def2-tzvpp',
                   sp_level='ccsd(t)f12/aug-cc-pvqz', calc_freq_factor=False, compute_thermo=False)
        self.assertEqual(arc4.opt_level.simple(), 'wb97x-d3/6-311++g(3df,3pd)')
        self.assertEqual(arc4.freq_level.simple(), 'm062x/def2-tzvpp')
        self.assertEqual(arc4.sp_level.simple(), 'ccsd(t)f12/aug-cc-pvqz')

        # Test deduce freq level from opt level
        arc7 = ARC(project='test',
                   project_directory=os.path.join(self.scratch_dir, 'test'),
                   opt_level='wb97xd/aug-cc-pvtz', calc_freq_factor=False)
        self.assertEqual(arc7.opt_level.simple(), 'wb97xd/aug-cc-pvtz')
        self.assertEqual(arc7.freq_level.simple(), 'wb97xd/aug-cc-pvtz')

        # Test a level not supported by Arkane does not raise error if compute_thermo is False
        arc8 = ARC(project='test',
                   project_directory=os.path.join(self.scratch_dir, 'test'),
                   sp_level='method/unsupported', calc_freq_factor=False, compute_thermo=False)
        self.assertEqual(arc8.sp_level.simple(), 'method/unsupported')
        self.assertEqual(arc8.freq_level.simple(), 'wb97xd/def2tzvp')

        # Test that a level not supported by Arkane does raise an error if compute_thermo is True (default)
        with self.assertRaises(ValueError):
            ARC(project='test',
                project_directory=os.path.join(self.scratch_dir, 'test'),
                sp_level='method/unsupported', calc_freq_factor=False)

        # Test dictionary format specification with auxiliary basis and DFT dispersion
        arc9 = ARC(project='test',
                   project_directory=os.path.join(self.scratch_dir, 'test'),
                   opt_level={},
                   freq_level={'method': 'B3LYP/G', 'basis': 'cc-pVDZ(fi/sf/fw)', 'auxiliary_basis': 'def2-svp/C',
                               'dispersion': 'DEF2-tzvp/c'},
                   sp_level={'method': 'DLPNO-CCSD(T)-F12', 'basis': 'cc-pVTZ-F12',
                             'auxiliary_basis': 'aug-cc-pVTZ/C', 'cabs': 'cc-pVTZ-F12-CABS'},
                   calc_freq_factor=False, compute_thermo=False)
        self.assertEqual(arc9.opt_level.simple(), 'wb97xd/def2tzvp')
        self.assertEqual(str(arc9.freq_level), 'b3lyp/g/cc-pvdz(fi/sf/fw), auxiliary_basis: def2-svp/c, '
                                               'dispersion: def2-tzvp/c, software: gaussian')
        self.assertEqual(str(arc9.sp_level),
                         'dlpno-ccsd(t)-f12/cc-pvtz-f12, auxiliary_basis: aug-cc-pvtz/c, '
                         'cabs: cc-pvtz-f12-cabs, software: orca')

        # Test using default frequency and orbital level for composite job, also forbid rotors job
        arc10 = ARC(project='test',
                    project_directory=os.path.join(self.scratch_dir, 'test'),
                    composite_method='cbs-qb3', calc_freq_factor=False,
                    job_types={'rotors': False, 'orbitals': True})
        self.assertEqual(arc10.freq_level.simple(), 'b3lyp/cbsb7')
        self.assertIsNone(arc10.scan_level)
        self.assertEqual(arc10.orbitals_level.simple(), 'b3lyp/cbsb7')

        # Test using specified frequency, scan, and orbital for composite job
        arc11 = ARC(project='test',
                    project_directory=os.path.join(self.scratch_dir, 'test'),
                    composite_method='cbs-qb3', freq_level='wb97xd/6-311g', scan_level='apfd/def2svp',
                    orbitals_level='hf/sto-3g', job_types={'orbitals': True}, calc_freq_factor=False)
        self.assertEqual(arc11.scan_level.simple(), 'apfd/def2svp')
        self.assertEqual(arc11.freq_level.simple(), 'wb97xd/6-311g')
        self.assertEqual(arc11.orbitals_level.simple(), 'hf/sto-3g')

        # Test using default frequency and orbital level for job specified from level of theory, also forbid rotors job
        arc12 = ARC(project='test',
                    project_directory=os.path.join(self.scratch_dir, 'test'),
                    level_of_theory='b3lyp/sto-3g', calc_freq_factor=False,
                    job_types={'rotors': False, 'orbitals': True}, compute_thermo=False)
        self.assertIsNone(arc12.scan_level)
        self.assertEqual(arc12.freq_level.simple(), 'b3lyp/sto-3g')
        self.assertEqual(arc12.orbitals_level.simple(), 'wb97x-d3/def2tzvp')

        # Test using specified scan level
        arc13 = ARC(project='test',
                    project_directory=os.path.join(self.scratch_dir, 'test'),
                    level_of_theory='b3lyp/sto-3g', calc_freq_factor=False, scan_level='apfd/def2svp',
                    job_types={'rotors': True}, compute_thermo=False)
        self.assertEqual(arc13.scan_level.simple(), 'apfd/def2svp')

        # Test specifying semi-empirical and force-field methods using dictionary
        arc14 = ARC(project='test',
                    project_directory=os.path.join(self.scratch_dir, 'test'),
                    opt_level={'method': 'AM1'}, freq_level={'method': 'PM6'},
                    sp_level={'method': 'AMBER'}, calc_freq_factor=False, compute_thermo=False)
        self.assertEqual(arc14.opt_level.simple(), 'am1')
        self.assertEqual(arc14.freq_level.simple(), 'pm6')
        self.assertEqual(arc14.sp_level.simple(), 'amber')

        # Test explicit year in arkane_level_of_theory dictionary
        arc15 = ARC(project='test',
                    project_directory=os.path.join(self.scratch_dir, 'test'),
                    sp_level='wb97xd/def2tzvp',
                    opt_level='wb97xd/def2tzvp',
                    arkane_level_of_theory={'method': 'wb97xd', 'basis': 'def2tzvp', 'year': 2023},
                    bac_type=None,
                    calc_freq_factor=False, compute_thermo=False)
        self.assertEqual(arc15.arkane_level_of_theory.year, 2023)

        # Test warning when year is specified on sp_level instead of arkane_level_of_theory
        arc16 = ARC(project='test',
                    project_directory=os.path.join(self.scratch_dir, 'test'),
                    sp_level={'method': 'wb97xd', 'basis': 'def2tzvp', 'year': 2023},
                    opt_level='wb97xd/def2tzvp',
                    calc_freq_factor=False, compute_thermo=False)
        with open(os.path.join(arc16.project_directory, 'arc.log'), 'r') as f:
            log_content = f.read()
        self.assertIn('"year" attribute on sp_level', log_content)

    def test_determine_unique_species_labels(self):
        """Test the determine_unique_species_labels method"""
        spc0 = ARCSpecies(label='spc0', smiles='CC', compute_thermo=False)
        spc1 = ARCSpecies(label='spc1', smiles='CC', compute_thermo=False)
        spc2 = ARCSpecies(label='spc2', smiles='CC', compute_thermo=False)
        arc0 = ARC(project='arc_test',
                   project_directory=os.path.join(self.scratch_dir, 'arc_test'),
                   job_types=self.job_types1, species=[spc0, spc1, spc2],
                   level_of_theory='ccsd(t)-f12/cc-pvdz-f12//b3lyp/6-311+g(3df,2p)')
        self.assertEqual(arc0.unique_species_labels, ['spc0', 'spc1', 'spc2'])
        spc3 = ARCSpecies(label='spc0', smiles='CC', compute_thermo=False)
        arc0.species.append(spc3)
        with self.assertRaises(ValueError):
            arc0.determine_unique_species_labels()

    def test_duplicate_reaction_labels_raise(self):
        """Test that ARC rejects two reactions sharing a label at input time, and accepts distinct labels"""
        species = [ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]'),
                   ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O'),
                   ARCSpecies(label='H2O_b', smiles='O')]
        level = 'ccsd(t)-f12/cc-pvdz-f12//b3lyp/6-311+g(3df,2p)'
        rxn_dicts = [{'label': 'CH4 + OH <=> CH3 + H2O'}, {'label': 'CH4 + OH <=> CH3 + H2O'}]
        with self.assertRaises(InputError) as cm:
            ARC(project='arc_test', job_types=self.job_types1, species=species, reactions=rxn_dicts,
                level_of_theory=level, project_directory=os.path.join(self.scratch_dir, 'arc_test'))
        self.assertIn("'CH4 + OH <=> CH3 + H2O'", str(cm.exception))
        rxn_objects = [ARCReaction(label='CH4 + OH <=> CH3 + H2O', r_species=species[:2], p_species=species[2:4]),
                       ARCReaction(r_species=species[:2], p_species=species[2:4])]
        with self.assertRaises(InputError):
            ARC(project='arc_test', job_types=self.job_types1, species=species, reactions=rxn_objects,
                level_of_theory=level, project_directory=os.path.join(self.scratch_dir, 'arc_test'))
        rxn_dicts = [{'label': 'CH4 + OH <=> CH3 + H2O'}, {'label': 'CH4 + OH <=> CH3 + H2O_b'}]
        arc0 = ARC(project='arc_test', job_types=self.job_types1, species=species, reactions=rxn_dicts,
                   level_of_theory=level, project_directory=os.path.join(self.scratch_dir, 'arc_test'))
        self.assertEqual([rxn.label for rxn in arc0.reactions], ['CH4 + OH <=> CH3 + H2O', 'CH4 + OH <=> CH3 + H2O_b'])

    def test_add_hydrogen_for_bde(self):
        """Test the add_hydrogen_for_bde method"""
        spc0 = ARCSpecies(label='spc0', smiles='CC', compute_thermo=False)
        arc0 = ARC(project='arc_test',
                   project_directory=os.path.join(self.scratch_dir, 'arc_test'),
                   job_types=self.job_types1, species=[spc0],
                   level_of_theory='ccsd(t)-f12/cc-pvdz-f12//b3lyp/6-311+g(3df,2p)')
        arc0.add_hydrogen_for_bde()
        self.assertEqual(len(arc0.species), 1)

        spc1 = ARCSpecies(label='spc1', smiles='CC', compute_thermo=False, bdes=['all_h'])
        arc1 = ARC(project='arc_test',
                   project_directory=os.path.join(self.scratch_dir, 'arc_test'),
                   job_types=self.job_types1, species=[spc1],
                   level_of_theory='ccsd(t)-f12/cc-pvdz-f12//b3lyp/6-311+g(3df,2p)')
        arc1.add_hydrogen_for_bde()
        self.assertEqual(len(arc1.species), 2)
        self.assertIn('H', [spc.label for spc in arc1.species])

    def test_process_adaptive_levels(self):
        """Test processing the adaptive levels (YAML-friendly list-of-entries schema)"""
        # None passes through.
        self.assertIsNone(process_adaptive_levels(None))

        # A normal, multi-range specification. Job types sharing a level are given as a
        # whitespace- or comma-separated key; a level may be a string or a Level dict.
        adaptive_levels_1 = [{'atom_range': [1, 5],
                              'levels': {'opt freq': 'wb97xd/6-311+g(2d,2p)',
                                         'sp': 'ccsd(t)-f12/aug-cc-pvtz-f12'}},
                             {'atom_range': [6, 15],
                              'levels': {'opt, freq': 'b3lyp/cbsb7',
                                         'sp': 'dlpno-ccsd(t)/def2-tzvp'}},
                             {'atom_range': [16, 30],
                              'levels': {'opt freq': 'b3lyp/6-31g(d,p)',
                                         'sp': {'method': 'wb97xd', 'basis': '6-311+g(2d,2p)'}}},
                             {'atom_range': [31, 'inf'],
                              'levels': {'opt freq': 'b3lyp/6-31g(d,p)',
                                         'sp': 'b3lyp/6-311+g(d,p)'}}]
        processed_1 = process_adaptive_levels(adaptive_levels_1)
        self.assertEqual(processed_1[(6, 15)][('sp',)].simple(), 'dlpno-ccsd(t)/def2-tzvp')
        self.assertEqual(processed_1[(16, 30)][('sp',)].simple(), 'wb97xd/6-311+g(2d,2p)')
        self.assertEqual(processed_1[(1, 5)][('opt', 'freq')].simple(), 'wb97xd/6-311+g(2d,2p)')

        # A single range covering everything, and a float 'inf' is accepted as the upper bound.
        processed_2 = process_adaptive_levels([{'atom_range': [1, float('inf')],
                                                'levels': {'opt freq': 'b3lyp/6-31g(d,p)',
                                                           'sp': 'b3lyp/6-311+g(d,p)'}}])
        self.assertEqual(processed_2[(1, 'inf')][('sp',)].simple(), 'b3lyp/6-311+g(d,p)')

        # Restart round-trip: as_dict() must emit the list form and reproduce the same structure.
        arc0 = ARC(project='adaptive_levels_test',
                   project_directory=os.path.join(self.scratch_dir, 'adaptive_levels_test'),
                   adaptive_levels=adaptive_levels_1)
        restart_levels = arc0.as_dict()['adaptive_levels']
        self.assertIsInstance(restart_levels, list)
        reprocessed = process_adaptive_levels(restart_levels)
        self.assertEqual(reprocessed[(6, 15)][('sp',)].simple(), 'dlpno-ccsd(t)/def2-tzvp')
        self.assertEqual(set(reprocessed.keys()), set(processed_1.keys()))

        # Not a list (the legacy tuple-dict form is no longer accepted).
        with self.assertRaises(InputError):
            process_adaptive_levels(4)
        with self.assertRaises(InputError):
            process_adaptive_levels({(1, 5): {('opt', 'freq'): 'wb97xd/6-311+g(2d,2p)'},
                                     (6, 'inf'): {'sp': 'b3lyp/6-311+g(d,p)'}})
        # atom_range is not a 2-length list.
        with self.assertRaises(InputError):
            process_adaptive_levels([{'atom_range': [5], 'levels': {'sp': 'b3lyp/6-311+g(d,p)'}}])
        # 'inf' is only allowed as the upper bound.
        with self.assertRaises(InputError):
            process_adaptive_levels([{'atom_range': [float('inf'), 'inf'], 'levels': {'sp': 'b3lyp/6-311+g(d,p)'}}])
        with self.assertRaises(InputError):
            process_adaptive_levels([{'atom_range': ['inf', 10], 'levels': {'sp': 'b3lyp/6-311+g(d,p)'}}])
        # The last range does not end with 'inf'.
        with self.assertRaises(InputError):
            process_adaptive_levels([{'atom_range': [1, 5], 'levels': {'sp': 'wb97xd/def2tzvp'}},
                                     {'atom_range': [6, 75], 'levels': {'sp': 'b3lyp/6-311+g(d,p)'}}])
        # The first range does not start at 1.
        with self.assertRaises(InputError):
            process_adaptive_levels([{'atom_range': [2, 5], 'levels': {'sp': 'wb97xd/def2tzvp'}},
                                     {'atom_range': [6, 'inf'], 'levels': {'sp': 'b3lyp/6-311+g(d,p)'}}])
        # 'levels' is not a dict.
        with self.assertRaises(InputError):
            process_adaptive_levels([{'atom_range': [1, 5], 'levels': {'sp': 'wb97xd/def2tzvp'}},
                                     {'atom_range': [6, 'inf'], 'levels': 'b3lyp/6-31g(d,p)'}])
        # Non-consecutive atom ranges.
        with self.assertRaises(InputError):
            process_adaptive_levels([{'atom_range': [1, 5], 'levels': {'sp': 'wb97xd/def2tzvp'}},
                                     {'atom_range': [15, 'inf'], 'levels': {'sp': 'b3lyp/6-311+g(d,p)'}}])
        # An entry missing required keys.
        with self.assertRaises(InputError):
            process_adaptive_levels([{'levels': {'sp': 'wb97xd/def2tzvp'}}])

    def test_process_level_of_theory(self):
        """
        Tests the process_level_of_theory function.
        """
        arc0 = ARC(project='test_0',
                   project_directory=os.path.join(self.scratch_dir, 'test_0'),
                   level_of_theory='ccsd(t)-f12/cc-pvdz-f12//b3lyp/6-311+g(3df,2p)',
                   bac_type=None, freq_scale_factor=1)
        arc1 = ARC(project='test_1',
                   project_directory=os.path.join(self.scratch_dir, 'test_1'),
                   level_of_theory='wb97xd/6-311+g(2d,2p)',
                   arkane_level_of_theory="b3lyp/6-311+g(3df,2p)",
                   bac_type=None,
                   freq_scale_factor=1,
                   job_types={"freq": True,
                              "sp": True,
                              "opt": False})
        arc2 = ARC(project='test_2',
                   project_directory=os.path.join(self.scratch_dir, 'test_2'),
                   sp_level='wb97xd/6-311+g(2d,2p)',
                   opt_level='wb97xd/6-311+g(2d,2p)',
                   arkane_level_of_theory="b3lyp/6-311+g(3df,2p)",
                   bac_type=None,
                   freq_scale_factor=1,
                   job_types={"freq": True,
                              "sp": False,
                              "opt": False})
        arc3 = ARC(project='test_3',
                   project_directory=os.path.join(self.scratch_dir, 'test_3'),
                   sp_level='wb97xd/6-311+g(2d,2p)',
                   opt_level='wb97xd/6-311+g(2d,2p)',
                   arkane_level_of_theory="b3lyp/6-311+g(3df,2p)",
                   bac_type=None,
                   freq_scale_factor=1,
                   job_types={"opt": False})

        arc0.process_level_of_theory(), arc1.process_level_of_theory(), arc2.process_level_of_theory(), arc3.process_level_of_theory()
        for arc in [arc0, arc1, arc2, arc3]:
            self.assertIsInstance(arc.sp_level, Level)
            self.assertIsInstance(arc.opt_level, Level)
            self.assertIsInstance(arc.freq_level, Level)

    def test_unknown_ts_adapter(self):
        """
        Tests that ARC raises an error when unknown TS adapters are given.
        """
        spc1 = ARCSpecies(label='spc1',
                          smiles='CC',
                          compute_thermo=False,
                          )
        with self.assertRaises(InputError):
            arc0 = ARC(project='arc_test',
                       project_directory=os.path.join(self.scratch_dir, 'arc_test'),
                       job_types=self.job_types1,
                       species=[spc1],
                       level_of_theory='ccsd(t)-f12/cc-pvdz-f12//b3lyp/6-311+g(3df,2p)',
                       ts_adapters=['WRONG ADAPTER', 'AutoTST', 'GCN', 'xtb_gsm'],
                       )

    def test_reaction_multiplicity_from_input_dict_reaches_ts(self):
        """Test that a reaction whose species are named by label in an input dict gets the right TS multiplicity"""
        project_directory = os.path.join(self.scratch_dir, 'arc_test_rxn_multiplicity')
        input_dict = {'project': 'arc_test_rxn_multiplicity',
                      'project_directory': project_directory,
                      'calc_freq_factor': False,
                      'compute_thermo': False,
                      'species': [{'label': 'R', 'smiles': '[CH2]C(C)CC'}, {'label': 'P', 'smiles': 'CC(C)[CH]C'}],
                      'reactions': [{'label': 'R <=> P', 'reactants': ['R'], 'products': ['P']}]}
        arc0 = ARC(**input_dict)
        sched = Scheduler(project=arc0.project, species_list=arc0.species, rxn_list=arc0.reactions,
                          ess_settings={'gaussian': ['local']}, project_directory=project_directory, testing=True,
                          job_types={'conf_opt': False, 'opt': True, 'freq': True, 'sp': True, 'rotors': False,
                                     'fine_grid': False})
        self.assertEqual(arc0.reactions[0].multiplicity, 2)
        ts_species = [spc for spc in sched.species_list if spc.is_ts]
        self.assertEqual(len(ts_species), 1)
        self.assertEqual(ts_species[0].multiplicity, 2)

    def test_ts_adapter_listed_in_the_family_map_is_accepted_without_a_module(self):
        """Test that a TS adapter the family map lists is accepted even when this build has no module for it.

        Such an adapter is dropped for each reaction at TS search time with a named warning.
        """
        unregistered = 'absent_unregistered_ts_adapter'
        family_map = {'H_Abstraction': ts_adapters_by_rmg_family['H_Abstraction'] + [unregistered]}
        with patch.dict(ts_adapters_by_rmg_family, family_map):
            arc0 = ARC(project='arc_test',
                       job_types=self.job_types1,
                       species=[ARCSpecies(label='spc1', smiles='CC', compute_thermo=False)],
                       level_of_theory='ccsd(t)-f12/cc-pvdz-f12//b3lyp/6-311+g(3df,2p)',
                       ts_adapters=[unregistered, 'linear'],
                       )
        self.assertEqual(arc0.ts_adapters, [unregistered, 'linear'])

    def test_summary_reports_the_warnings_of_a_converged_species(self):
        """Test that the run summary prints the warnings of a species that converged"""
        arc0 = ARC(project='arc_test',
                   project_directory=os.path.join(self.scratch_dir, 'arc_test'),
                   job_types=self.job_types1,
                   species=[ARCSpecies(label='spc1', smiles='CC', compute_thermo=False)],
                   level_of_theory='ccsd(t)-f12/cc-pvdz-f12//b3lyp/6-311+g(3df,2p)',
                   )
        arc0.output = {'spc1': {'convergence': True,
                                'job_types': {},
                                'info': '',
                                'warnings': 'the electronic energy and the ZPE were computed with different '
                                            'SCF references; ',
                                'errors': '',
                                'wavefunction_stability': 'external_instability (RHF-->UHF, -0.0312)',
                                }}
        with self.assertLogs(logger=get_logger(), level=logging.INFO) as captured:
            status_dict = arc0.summary()
        self.assertTrue(status_dict['spc1'])
        self.assertTrue(any('different SCF references' in record for record in captured.output))
        self.assertTrue(any('external_instability' in record for record in captured.output))

class TestExecuteReleasesPooledConnections(unittest.TestCase):
    """The SSH connections a run holds open must be released by the run, not by interpreter exit."""

    @staticmethod
    def _arc():
        """An ARC object without the project setup __init__ does, which this does not need."""
        return ARC.__new__(ARC)

    def test_the_pool_is_released_when_the_run_finishes(self):
        """A consumer that never goes through ARC.py must still release its connections."""
        with patch.object(ARC, '_execute', return_value={'spc': 'converged'}), \
                patch('arc.main.reset_default_pool') as released:
            status = self._arc().execute()
        self.assertEqual(status, {'spc': 'converged'})
        released.assert_called_once()

    def test_the_pool_is_released_when_the_run_raises(self):
        """An interrupted or failed run is exactly when connections would otherwise be left open."""
        with patch.object(ARC, '_execute', side_effect=ValueError('the run went wrong')), \
                patch('arc.main.reset_default_pool') as released:
            self.assertRaises(ValueError, self._arc().execute)
        released.assert_called_once()

    def test_the_pool_is_released_on_a_keyboard_interrupt(self):
        """Ctrl-C is how a long run usually ends, and it is not an Exception."""
        with patch.object(ARC, '_execute', side_effect=KeyboardInterrupt), \
                patch('arc.main.reset_default_pool') as released:
            self.assertRaises(KeyboardInterrupt, self._arc().execute)
        released.assert_called_once()


class TestOutputYmlNebLevel(unittest.TestCase):
    """
    Contains unit tests for the NEB level that output.yml records.
    """

    def test_neb_level_follows_the_scheduler_ts_adapters(self):
        """Test that the NEB level is resolved from the run's resolved adapters when the input sets none."""
        scratch_dir = tempfile.mkdtemp(prefix='arc_test_neb_level_')
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        arc0 = ARC(project='arc_test_neb_level_from_scheduler', calc_freq_factor=False,
                   project_directory=os.path.join(scratch_dir, 'arc_test_neb_level_from_scheduler'))
        self.assertIsNone(arc0.ts_adapters)
        scheduler = SimpleNamespace(ts_adapters=['heuristics', 'orca_neb'], ts_adapters_source='repo default',
                                    output=dict(), species_dict=dict(), rxn_list=list(), remote_project_paths=dict(),
                                    cleanable_remote_project_paths=lambda: dict(),
                                    keeps_local_check_files=lambda: False, get_job_level=None)
        neb_settings = dict(settings, orca_neb_settings={'level': 'wb97xd/def2svp'})
        with patch('arc.main.Scheduler', return_value=scheduler), \
                patch('arc.processor.settings', neb_settings), \
                patch('arc.main.process_arc_project'), \
                patch('arc.main.write_output_yml') as write_output_yml, \
                patch.object(ARC, 'clean_check_files'), \
                patch.object(ARC, 'summary', return_value=dict()):
            arc0.execute()
        neb_level = write_output_yml.call_args.kwargs['neb_level']
        self.assertEqual(neb_level, Level(repr='wb97xd/def2svp'))
        self.assertEqual(write_output_yml.call_args.kwargs['ts_adapters'], ['heuristics', 'orca_neb'])


class TestServerMappingBorrowsItsConnection(unittest.TestCase):
    """The connection the ESS survey opens is the one the run's jobs then need."""

    REMOTE = {'zeus': {'cluster_soft': 'PBS', 'address': 'z.example.edu', 'un': 'u'}}

    def _map_servers(self, found):
        """Survey the remote servers with every find_package() answering ``found``."""
        arc_object = ARC.__new__(ARC)
        arc_object.ess_settings = dict()
        with patch('arc.main.servers', self.REMOTE), \
                patch('arc.main.borrow_ssh_client') as borrow:
            borrow.return_value.__enter__.return_value.find_package.return_value = found
            arc_object.determine_ess_settings()
        return arc_object, borrow

    def test_one_connection_is_borrowed_per_server(self):
        """The survey asks after five packages, and used to open one connection for all of them."""
        _, borrow = self._map_servers(found=[])
        borrow.assert_called_once_with('zeus')

    def test_the_borrowed_connection_is_released(self):
        _, borrow = self._map_servers(found=[])
        borrow.return_value.__exit__.assert_called_once()

    def test_what_the_survey_finds_is_unchanged(self):
        """Borrowing instead of opening must not change the answer the survey gives."""
        arc_object, _ = self._map_servers(found=['/usr/bin/g16'])
        self.assertEqual(arc_object.ess_settings['gaussian'], ['zeus'])
        self.assertEqual(arc_object.ess_settings['orca'], ['zeus'])


class ReachedTheCleanup(Exception):
    """Raised to stop a run right after its check file cleanup, so the rest of the run is not needed."""


class SchedulerStub(object):
    """Stands in for a Scheduler that has finished running a project's jobs on a server."""

    cleanable_remote_project_paths = Scheduler.cleanable_remote_project_paths
    keeps_local_check_files = Scheduler.keeps_local_check_files

    def __init__(self,
                 remote_project_paths: dict,
                 unreadable_queue_servers: dict | None = None,
                 stranded_jobs: dict | None = None,
                 ):
        self.remote_project_paths = remote_project_paths
        self.unreadable_queue_servers = unreadable_queue_servers or dict()
        self.stranded_jobs = stranded_jobs or dict()
        self.output = dict()
        self.species_dict = dict()
        self.rxn_list = list()


class TestCheckFileCleanup(unittest.TestCase):
    """
    Contains unit tests for deleting ESS checkfiles when ARC terminates, both locally and on the servers.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.project = 'arc_check_file_cleanup_test'
        cls.other_project = 'an_unrelated_arc_project'
        cls.server = 'server2'
        cls.server_settings = {'cluster_soft': 'Slurm',
                               'address': 'server2.host.edu',
                               'un': 'test_user',
                               'key': 'path_to_rsa_key',
                               }

    def setUp(self):
        """
        A method that is run before each unit test in this class.
        Set up a fake remote server: a temporary directory in which the commands ARC would have sent
        to a server are actually executed, so that the real cleanup code path is exercised.
        The server definition is pinned so that neither a user settings file nor a missing 'server2'
        entry can change the remote path this test builds and cleans.
        """
        self.remote_root = tempfile.mkdtemp()
        local_root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.remote_root, ignore_errors=True)
        self.addCleanup(shutil.rmtree, local_root, ignore_errors=True)
        self.project_directory = os.path.join(local_root, self.project)
        for patcher in [patch.dict('arc.job.adapter.servers', {self.server: self.server_settings}),
                        patch.dict('arc.job.ssh.servers', {self.server: self.server_settings}),
                        patch.object(SSHClient, 'connect', lambda ssh_client: None),
                        patch.object(SSHClient, '_send_command_to_server',
                                     lambda ssh_client, command, remote_path='':
                                     self.send_command_to_fake_server(command, remote_path))]:
            patcher.start()
            self.addCleanup(patcher.stop)

    def send_command_to_fake_server(self, command: str, remote_path: str = '') -> tuple:
        """
        Execute a command in the fake remote server directory instead of sending it to a server.

        Args:
            command (str): The command to execute.
            remote_path (str, optional): The directory path at which the command will be executed.

        Returns: tuple[list, list]
            The lines of the standard output and of the standard error streams.
        """
        result = subprocess.run(command, shell=True, capture_output=True, text=True,
                                cwd=os.path.join(self.remote_root, remote_path))
        return result.stdout.splitlines(True), result.stderr.splitlines(True)

    def get_remote_project_path(self, project: str) -> str:
        """
        Get the remote path of a project's directory, as spawning a job on the server determines it.

        Args:
            project (str): The ARC project name.

        Returns: str
            The remote path of the project's directory.
        """
        job = GaussianAdapter(execution_type='queue',
                              job_type='opt',
                              level=Level(method='b3lyp', basis='6-31g'),
                              project=project,
                              project_directory=self.project_directory,
                              species=[ARCSpecies(label='spc1', smiles='C')],
                              server=self.server,
                              testing=True,
                              )
        return job.remote_project_path

    def set_up_arc_and_check_files(self, keep_checks: bool) -> ARC:
        """
        Create an ARC object running Gaussian on the fake remote server, along with the check files
        it would have left behind locally and remotely.

        Args:
            keep_checks (bool): Whether to keep ESS checkfiles when ARC terminates.

        Returns: ARC
            The ARC object.
        """
        arc0 = ARC(project=self.project,
                   project_directory=self.project_directory,
                   species=[ARCSpecies(label='spc1', smiles='CC', compute_thermo=False)],
                   level_of_theory='ccsd(t)-f12/cc-pvdz-f12//b3lyp/6-311+g(3df,2p)',
                   ess_settings={'gaussian': ['local', self.server]},
                   keep_checks=keep_checks,
                   )
        self.remote_project_paths = {self.server: self.get_remote_project_path(self.project)}
        self.local_check_path = os.path.join(arc0.project_directory, 'calcs', 'Species', 'spc1',
                                             'opt_a1', 'check.chk')
        self.remote_check_path = os.path.join(self.remote_root, self.remote_project_paths[self.server],
                                              'spc1', 'opt_a1', 'check.chk')
        self.remote_output_path = os.path.join(self.remote_root, self.remote_project_paths[self.server],
                                               'spc1', 'opt_a1', 'input.log')
        self.other_project_check_path = os.path.join(self.remote_root,
                                                     self.get_remote_project_path(self.other_project),
                                                     'spc2', 'opt_a1', 'check.chk')
        for path in [self.local_check_path, self.remote_check_path,
                     self.remote_output_path, self.other_project_check_path]:
            if not os.path.isdir(os.path.dirname(path)):
                os.makedirs(os.path.dirname(path))
            with open(path, 'w') as f:
                f.write('dummy file content')
        return arc0

    def test_check_files_are_deleted_locally_and_remotely(self):
        """Test that check files are deleted on the server as well as locally when keep_checks is False,
        and that only check files, and only those under this project's own remote directory, are deleted"""
        arc0 = self.set_up_arc_and_check_files(keep_checks=False)
        arc0.clean_check_files(remote_project_paths=self.remote_project_paths)
        self.assertFalse(os.path.isfile(self.local_check_path))
        self.assertFalse(os.path.isfile(self.remote_check_path))
        self.assertTrue(os.path.isfile(self.remote_output_path))
        self.assertTrue(os.path.isfile(self.other_project_check_path))

    def test_check_files_are_kept_locally_and_remotely(self):
        """Test that check files are kept on the server as well as locally when keep_checks is True"""
        arc0 = self.set_up_arc_and_check_files(keep_checks=True)
        arc0.clean_check_files(remote_project_paths=self.remote_project_paths)
        self.assertTrue(os.path.isfile(self.local_check_path))
        self.assertTrue(os.path.isfile(self.remote_check_path))
        self.assertTrue(os.path.isfile(self.remote_output_path))
        self.assertTrue(os.path.isfile(self.other_project_check_path))

    def test_check_files_are_deleted_locally_when_no_server_was_used(self):
        """Test that a project which only ran locally still has its local check files deleted"""
        arc0 = self.set_up_arc_and_check_files(keep_checks=False)
        arc0.clean_check_files()
        self.assertFalse(os.path.isfile(self.local_check_path))
        self.assertTrue(os.path.isfile(self.remote_check_path))

    def test_a_run_reaches_the_remote_cleanup_with_the_scheduler_remote_paths(self):
        """Test that executing a project actually deletes the server's check files, the cleanup is wired"""
        arc0 = self.set_up_arc_and_check_files(keep_checks=False)
        scheduler = SchedulerStub(remote_project_paths=self.remote_project_paths)
        with patch('arc.main.Scheduler', return_value=scheduler), \
                patch.object(ARC, 'delete_leftovers', side_effect=ReachedTheCleanup):
            with self.assertRaises(ReachedTheCleanup):
                arc0.execute()
        self.assertFalse(os.path.isfile(self.local_check_path))
        self.assertFalse(os.path.isfile(self.remote_check_path))
        self.assertTrue(os.path.isfile(self.remote_output_path))
        self.assertTrue(os.path.isfile(self.other_project_check_path))

    def test_a_run_keeps_the_check_files_of_jobs_left_on_an_unreadable_queue(self):
        """Jobs left on a remote queue that stayed unreadable keep both their remote and the local check files"""
        arc0 = self.set_up_arc_and_check_files(keep_checks=False)
        scheduler = SchedulerStub(remote_project_paths=self.remote_project_paths,
                                  unreadable_queue_servers={self.server: dict()},
                                  stranded_jobs={'spc': ['opt_a7']})
        with patch('arc.main.Scheduler', return_value=scheduler), \
                patch.object(ARC, 'delete_leftovers', side_effect=ReachedTheCleanup):
            with self.assertRaises(ReachedTheCleanup):
                arc0.execute()
        self.assertTrue(os.path.isfile(self.remote_check_path))
        self.assertTrue(os.path.isfile(self.local_check_path))

    def test_a_run_keeps_the_local_check_file_a_held_back_job_names(self):
        """A job held back before its server was recorded as unreadable still reads its checkpoint from calcs"""
        arc0 = self.set_up_arc_and_check_files(keep_checks=False)
        scheduler = SchedulerStub(remote_project_paths=self.remote_project_paths,
                                  stranded_jobs={'spc': ['sp_a8']})
        with patch('arc.main.Scheduler', return_value=scheduler), \
                patch.object(ARC, 'delete_leftovers', side_effect=ReachedTheCleanup):
            with self.assertRaises(ReachedTheCleanup):
                arc0.execute()
        self.assertTrue(os.path.isfile(self.local_check_path))

    def test_a_run_keeps_the_local_check_files_when_the_local_queue_was_unreadable(self):
        """Jobs left running on the local queue run from the project's calcs directory"""
        arc0 = self.set_up_arc_and_check_files(keep_checks=False)
        scheduler = SchedulerStub(remote_project_paths=self.remote_project_paths,
                                  unreadable_queue_servers={'local': dict()})
        with patch('arc.main.Scheduler', return_value=scheduler), \
                patch.object(ARC, 'delete_leftovers', side_effect=ReachedTheCleanup):
            with self.assertRaises(ReachedTheCleanup):
                arc0.execute()
        self.assertTrue(os.path.isfile(self.local_check_path))
        self.assertFalse(os.path.isfile(self.remote_check_path))

    def tearDown(self):
        """
        A method that is run after each unit test in this class.
        Detach ARC's log file handler before removing the directory it writes into,
        so that a later test logging through it does not hit a deleted file.
        """
        arc_logger = get_logger()
        for handler in arc_logger.handlers[:]:
            if isinstance(handler, logging.FileHandler):
                handler.close()
                arc_logger.removeHandler(handler)
        shutil.rmtree(self.remote_root, ignore_errors=True)
        shutil.rmtree(os.path.dirname(self.project_directory), ignore_errors=True)


class ReachedProcessing(Exception):
    """Raised by a stand-in for process_arc_project() to stop a run once processing is reached."""

    def __init__(self, species_dict: dict):
        super().__init__('process_arc_project() was reached')
        self.species_dict = species_dict


def stop_at_processing(**kwargs) -> None:
    """
    Stand in for process_arc_project(), and stop the run there.

    Args:
        kwargs: The arguments ARC passes to process_arc_project().
    """
    raise ReachedProcessing(species_dict=kwargs['species_dict'])


class TestProjectInfoAfterAFailedIrcCheck(unittest.TestCase):
    """
    Contains unit tests for saving the project info file, and reaching processing,
    after a failed IRC check deleted the IRC endpoint species of a TS.
    """

    TS_XYZ = """N       0.91779059    0.51946178    0.00000000
                H       1.81402049    1.03819414    0.00000000
                H       0.00000000    0.00000000    0.00000000
                H       0.91779059    1.22790192    0.72426890"""

    def setUp(self):
        """
        A method that is run before each unit test.
        """
        self.project = 'arc_irc_check_project_info_test'
        self.project_directory = os.path.join(tempfile.mkdtemp(), self.project)

    def make_arc(self) -> ARC:
        """
        Create an ARC object with one species and one TS.

        Returns: ARC
            The ARC object.
        """
        return ARC(project=self.project,
                   project_directory=self.project_directory,
                   species=[ARCSpecies(label='spc1', smiles='CC', compute_thermo=False),
                            ARCSpecies(label='TS1', is_ts=True, xyz=self.TS_XYZ, multiplicity=1, charge=0,
                                       compute_thermo=False)],
                   level_of_theory='ccsd(t)-f12/cc-pvdz-f12//b3lyp/6-311+g(3df,2p)',
                   ess_settings={'gaussian': ['local'], 'molpro': ['local']},
                   )

    def run_a_failed_irc_check(self, **kwargs) -> Scheduler:
        """
        Build a real Scheduler from the arguments ARC passes, then spawn an IRC endpoint species for TS1
        and delete it again, as a failed IRC check does.

        Args:
            kwargs: The arguments ARC passes to the Scheduler.

        Returns: Scheduler
            The Scheduler after the failed IRC check.
        """
        sched = Scheduler(**kwargs, testing=True)
        for label in ['spc1', 'TS1']:
            sched.output[label]['convergence'] = True
        irc_spc = ARCSpecies(label='IRC_TS1_1', xyz=self.TS_XYZ, compute_thermo=False, irc_label='TS1')
        sched.species_list.append(irc_spc)
        sched.species_dict[irc_spc.label] = irc_spc
        sched.initialize_output_dict(label=irc_spc.label)
        sched.species_dict['TS1'].irc_label = irc_spc.label
        sched.job_dict['TS1'] = dict()
        sched.delete_all_species_jobs('TS1')
        return sched

    def test_save_project_info_file_reports_a_species_without_output_as_failed(self):
        """Test that a species or TS without an output entry is reported as failed"""
        arc0 = self.make_arc()
        arc0.output = {'TS1': {'convergence': True}}
        rxn = ARCReaction(r_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC')],
                          p_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C')])
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True, xyz=self.TS_XYZ, multiplicity=1, charge=0)
        arc0.reactions = [rxn]
        arc0.save_project_info_file()
        with open(os.path.join(self.project_directory, f'{self.project}.info'), 'r') as f:
            txt = f.read()
        self.assertIn('Species spc1 (Failed!)', txt)
        self.assertIn('TS TS1 (run time', txt)
        info = read_yaml_file(os.path.join(self.project_directory, f'{self.project}_info.yml'))
        self.assertEqual(info['species'][0]['label'], 'spc1')
        self.assertIs(info['species'][0]['success'], False)
        self.assertIs(info['reactions'][0]['success'], False)

    def test_a_failed_irc_check_still_reaches_processing(self):
        """Test that a run whose IRC check failed writes its project info and reaches processing"""
        arc0 = self.make_arc()
        with patch('arc.main.Scheduler', side_effect=self.run_a_failed_irc_check), \
                patch('arc.main.process_arc_project', side_effect=stop_at_processing):
            with self.assertRaises(ReachedProcessing) as reached:
                arc0.execute()
        self.assertEqual(sorted(reached.exception.species_dict.keys()), ['TS1', 'spc1'])
        self.assertEqual([spc.label for spc in arc0.species], ['spc1', 'TS1'])
        info = read_yaml_file(os.path.join(self.project_directory, f'{self.project}_info.yml'))
        self.assertEqual([spc['label'] for spc in info['species']], ['spc1'])

    def tearDown(self):
        """
        A method that is run after each unit test.
        Detach ARC's log file handler before removing the directory it writes into.
        """
        arc_logger = get_logger()
        for handler in arc_logger.handlers[:]:
            if isinstance(handler, logging.FileHandler):
                handler.close()
                arc_logger.removeHandler(handler)
        shutil.rmtree(os.path.dirname(self.project_directory), ignore_errors=True)


class TestTsAdapterFailureLines(unittest.TestCase):
    """The run summary lists every TS adapter failure the Scheduler caught."""

    def test_one_line_per_failure(self):
        """Each caught failure gives one line naming the reaction, the adapter, and the exception."""
        rxn_1 = SimpleNamespace(label='HCN + H2O <=> HN_CHOH', ts_species=SimpleNamespace(ts_adapter_failures=[
            {'adapter': 'heuristics', 'exception_type': 'KeyError', 'message': 'None'},
            {'adapter': 'kinbot', 'exception_type': 'ValueError', 'message': 'bad'}]))
        rxn_2 = SimpleNamespace(label='OH + CH4 <=> H2O + CH3', ts_species=SimpleNamespace(ts_adapter_failures=[]))
        rxn_3 = SimpleNamespace(label='A <=> B', ts_species=None)
        self.assertEqual(ts_adapter_failure_lines([rxn_1, rxn_2, rxn_3]),
                         ["HCN + H2O <=> HN_CHOH: TS adapter 'heuristics' raised KeyError: None",
                          "HCN + H2O <=> HN_CHOH: TS adapter 'kinbot' raised ValueError: bad"])

    def test_no_failures_give_no_lines(self):
        """A run with no caught failure adds nothing to the summary."""
        self.assertEqual(ts_adapter_failure_lines([]), [])


class TestThermoWarnings(unittest.TestCase):
    """ARC says when the atom energies are of another method than the energies, and when an Arkane step failed."""

    def setUp(self):
        self.project_directory = tempfile.mkdtemp(prefix='arc_test_thermo_warnings_')
        self.addCleanup(shutil.rmtree, self.project_directory, ignore_errors=True)

    def start(self, **kwargs) -> tuple[ARC, list[str]]:
        """Return an ARC object, and the warnings on enthalpies of formation that it gave when it was made."""
        kwargs = {'project': 'p', 'bac_type': None, 'freq_scale_factor': 1.0, **kwargs}
        with patch('arc.main.initialize_log'), patch('arc.main.check_arkane_aec'), \
                self.assertLogs('arc', level=logging.INFO) as logs:
            arc_object = ARC(project_directory=self.project_directory, **kwargs)
        messages = [record.getMessage() for record in logs.records if record.levelno == logging.WARNING]
        return arc_object, [message for message in messages if 'enthalpies of formation' in message]

    def summarize(self, output: dict, **kwargs) -> tuple[dict, list[str]]:
        """Return the status and the warnings of the summary of a run at gfn2 with atom energies of CBS-QB3."""
        arc_object, _ = self.start(level_of_theory='gfn2', arkane_level_of_theory='cbs-qb3', **kwargs)
        arc_object.output = output
        with self.assertLogs('arc', level=logging.INFO) as logs:
            status = arc_object.summary()
        return status, [record.getMessage() for record in logs.records if record.levelno == logging.WARNING]

    def test_atom_energies_of_another_method(self):
        """Test that one warning names both methods, for a single point level and for a composite method"""
        for method in ['gfn2', 'g4']:
            with self.subTest(method=method):
                _, warnings = self.start(level_of_theory=method, arkane_level_of_theory='cbs-qb3')
                self.assertEqual(len(warnings), 1)
                self.assertRegex(warnings[0], f'cbs-qb3.*{method}')

    def test_atom_energies_of_another_method_without_thermo(self):
        """Test that there is no warning if thermochemistry is not wanted"""
        _, warnings = self.start(level_of_theory='gfn2', arkane_level_of_theory='cbs-qb3', compute_thermo=False)
        self.assertEqual(warnings, [])

    def test_atom_energies_of_the_same_method(self):
        """Test that a year, a spelling, a basis, no named level, or a name that is run as the other is no warning"""
        for method, level in [('b97d3/def2tzvp', 'b97d32023/def2tzvp'), ('wb97xd/def2tzvp', 'wB97X-D/def2-TZVP'),
                              ('wb97xd/def2tzvp', {'method': 'wb97xd', 'basis': 'def2tzvp', 'year': 2023}),
                              ('wb97xd/def2tzvp', 'wb97xd/6-311+g(d,p)'), ('wb97xd/def2tzvp', None),
                              ('cbs-qb3', 'cbs-qb3-paraskevas'), ('cbs-qb3-paraskevas', 'cbs-qb3'),
                              ('gfn2', 'gfn2-xtb'), ('gfn2-xtb', 'gfn2')]:
            with self.subTest(method=method, level=level):
                _, warnings = self.start(level_of_theory=method, arkane_level_of_theory=level)
                self.assertEqual(warnings, [])

    def test_restart_with_the_level_that_arc_took(self):
        """Test that a restart gives no warning on the level that ARC took itself and saved"""
        restart = self.start(level_of_theory='gfn2')[0].as_dict()
        self.assertEqual(restart['arkane_level_of_theory']['method'], 'gfn2')
        self.assertEqual(self.start(**restart)[1], [])

    def test_summary_of_a_species_with_a_failure_or_with_other_atom_energies(self):
        """Test that one warning names the failed step and its cause, or both methods, and the status stays True"""
        spc = ARCSpecies(label='spc1', smiles='CC')
        spc.thermo.H298 = 7777.0
        mark = {'step': 'thermo', 'cause': 'Arkane output.py is empty'}
        for species, failure, texts in [([], mark, mark.values()), ([spc], None, ['gfn2', 'cbs-qb3'])]:
            with self.subTest(failure=failure):
                status, warnings = self.summarize({'spc1': {'convergence': True, 'statmech_failure': failure}},
                                                  species=species)
                self.assertEqual((status, len(warnings)), ({'spc1': True}, 1))
                for text in ['spc1', *texts]:
                    self.assertIn(text, warnings[0])

    def test_summary_without_a_failed_arkane_step(self):
        """Test that the summary has no warning on species with no failure and no thermo, or with no object"""
        output = {'spc1': {'convergence': True, 'statmech_failure': None}, 'spc2': {'convergence': True}}
        status, warnings = self.summarize(output, species=[ARCSpecies(label='spc1', smiles='CC')])
        self.assertEqual((status, warnings), ({'spc1': True, 'spc2': True}, []))

    def test_adaptive_levels_compare_the_level_of_each_species(self):
        """Test that output.yml and the summary use the level of each species, whatever the level of the run is"""
        def finish_the_jobs(**kwargs) -> Scheduler:
            scheduler = Scheduler(**kwargs, testing=True)
            for spc in scheduler.species_list:
                spc.thermo.H298, scheduler.output[spc.label]['convergence'] = 7777.0, True
            return scheduler

        adaptive_levels = [{'atom_range': [1, 2], 'levels': {'sp': 'b3lyp/def2qzvp', 'composite': 'g4'}},
                           {'atom_range': [3, 'inf'], 'levels': {'sp': 'wb97xd/def2qzvp'}}]
        for run, methods in [({'sp_level': 'wb97xd/def2qzvp'}, {'C2H6': 'b3lyp', 'C3H8': None}),
                             ({'sp_level': 'b3lyp/def2qzvp'}, {'C2H6': 'b3lyp', 'C3H8': None}),
                             ({'composite_method': 'cbs-qb3'}, {'C2H6': 'g4', 'C3H8': 'cbs-qb3'}),
                             ({'sp_level': 'b3lyp/def2qzvp'}, {'H2': 'b3lyp', 'C3H8': None}),
                             ({'sp_level': 'wb97xd/def2qzvp'}, {'H2_rxn': 'b3lyp', 'C3H8': None})]:
            smiles = {'H2': '[H][H]', 'H2_rxn': '[H][H]', 'C2H6': 'CC', 'C3H8': 'CCC'}
            species = [ARCSpecies(label=label, smiles=smiles[label],
                                  adaptive_lot_n_heavy=1 if label == 'H2_rxn' else None) for label in methods]
            arc_object, _ = self.start(arkane_level_of_theory='wb97xd/def2tzvp', species=species, **run,
                                       adaptive_levels=adaptive_levels, ess_settings={'gaussian': ['local']})
            with self.subTest(run=run, species=[*methods]), patch('arc.main.Scheduler', side_effect=finish_the_jobs), \
                    patch('arc.main.process_arc_project') as process, \
                    patch('arc.output._get_arkane_provenance', return_value=(None, None)), \
                    patch('arc.output._get_energy_corrections', return_value=EnergyCorrections(*[None] * 4)), \
                    patch('arc.output._compute_species_corrections', return_value={}), \
                    self.assertLogs('arc', level=logging.INFO) as logs:
                arc_object.execute()
                doc = read_yaml_file(os.path.join(self.project_directory, 'output', 'output.yml'))
                fields = {spc['label']: spc['aec_method_mismatch'] for spc in doc['species']}
                named = [log.getMessage().split()[3] for log in logs.records if 'not an enthalpy' in log.getMessage()]
                expected = {spc: name and {'sp_method': name, 'aec_method': 'wb97xd'} for spc, name in methods.items()}
                self.assertEqual((fields, named), (expected, [spc for spc, name in methods.items() if name]))
                given = process.call_args.kwargs
                mismatches = {label: given['get_aec_mismatch'](spc) for label, spc in given['species_dict'].items()}
                self.assertEqual(mismatches, expected)


class TestFactorOfTheTSEnergyCheck(unittest.TestCase):
    """A run gives its scale factor to the TS energy check, and the check of the database folder to output.yml."""

    def setUp(self):
        self.project_directory = tempfile.mkdtemp(prefix='arc_test_ts_energy_check_')
        self.addCleanup(shutil.rmtree, self.project_directory, ignore_errors=True)
        self.factors = list()

    def make_arc(self, **kwargs) -> ARC:
        """Return an ARC object with the reaction nC3H7 <=> iC3H7 and its TS."""
        reactant, product = ARCSpecies(label='nC3H7', smiles='[CH2]CC'), ARCSpecies(label='iC3H7', smiles='C[CH]C')
        ts = ARCSpecies(label='TS1', is_ts=True, xyz=product.get_xyz())
        rxn = ARCReaction(r_species=[reactant], p_species=[product], ts_label='TS1')
        with patch('arc.main.initialize_log'), patch('arc.main.check_arkane_aec'):
            return ARC(project='p', project_directory=self.project_directory, species=[reactant, product, ts],
                       reactions=[rxn], level_of_theory='wb97xd/def2tzvp', ess_settings={'gaussian': ['local']},
                       bac_type=None, compare_to_rmg=False, **kwargs)

    def check_the_ts(self, **kwargs) -> Scheduler:
        """Stand in for a Scheduler that has finished the jobs: make a real one, and let it check the E0 of the TS."""
        def keep_the_factor(reaction: ARCReaction, freq_scale_factor: float | None, **_) -> None:
            self.factors.append(freq_scale_factor)
            reaction.ts_species.e0 = None if freq_scale_factor is None else -100 * freq_scale_factor
            reaction.ts_species.ts_checks['E0'] = True

        scheduler = Scheduler(**kwargs, testing=True)
        for output in scheduler.output.values():
            output['convergence'], output['paths']['composite'] = True, 'composite.out'
        with patch('arc.scheduler.check_ts', side_effect=keep_the_factor):
            scheduler.check_rxn_e0_by_spc('TS1')
        return scheduler

    def run_without_results(self, arc_object: ARC) -> None:
        """Run a project without the statmech step and without output.yml."""
        with patch('arc.main.Scheduler', side_effect=self.check_the_ts), \
                patch('arc.main.process_arc_project'), patch('arc.main.write_output_yml'):
            arc_object.execute()

    def run_to_output_yml(self, arc_object: ARC) -> dict:
        """Run a project to its output.yml, and return the content of this file."""
        with patch('arc.main.Scheduler', side_effect=self.check_the_ts), \
                patch('arc.output._compute_point_groups', return_value={}), \
                patch('arc.output._get_arkane_provenance', return_value=(None, None)), \
                patch('arc.output._get_energy_corrections', return_value=EnergyCorrections(*[None] * 4)), \
                patch('arc.output._compute_species_corrections', return_value={}):
            arc_object.execute()
        return read_yaml_file(os.path.join(self.project_directory, 'output', 'output.yml'))

    def test_the_check_gets_the_factor_of_the_project(self):
        """Test that check_ts() gets the factor of the ARC object"""
        self.run_without_results(self.make_arc(freq_scale_factor=0.988, job_types={'rotors': False}))
        self.assertEqual(self.factors, [0.988])

    def test_output_yml_has_the_e0_of_the_check(self):
        """Test that the E0 of the check stands in output.yml if neither rates nor thermo are computed"""
        arc_object = self.make_arc(freq_scale_factor=0.988, job_types={'rotors': False},
                                   compute_rates=False, compute_thermo=False)
        ts = self.run_to_output_yml(arc_object)['transition_states'][0]
        self.assertAlmostEqual(ts['statmech']['e0_kj_mol'], -98.8)

    def test_a_project_without_a_factor(self):
        """Test that check_ts() gets 1.0 if the ARC object has no factor, as in a run without frequencies"""
        arc_object = self.make_arc(job_types={'rotors': False, 'freq': False})
        self.assertIsNone(arc_object.freq_scale_factor)
        self.run_without_results(arc_object)
        self.assertEqual(self.factors, [1.0])

    def test_output_yml_has_the_check_of_the_database_folder(self):
        """Test that a run checks the database folder once, and that output.yml has the word of the check"""
        arc_object = self.make_arc(freq_scale_factor=0.988, job_types={'rotors': False},
                                   compute_rates=False, compute_thermo=False)
        with patch('arc.main.check_rmg_database_folder', return_value='different') as check:
            doc = self.run_to_output_yml(arc_object)
        check.assert_called_once_with()
        self.assertEqual(doc['rmg_database_folder_check'], 'different')


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
