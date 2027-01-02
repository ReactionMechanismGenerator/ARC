#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for restarting ARC from a restart file that has paths of two project folders
"""

import logging
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from arc.common import get_logger, read_yaml_file, save_yaml_file
from arc.main import ARC

ETHANOL_GEO = 'calcs/Species/ethanol/opt_a1/output.out'
ETHANOL_SCAN = 'calcs/Species/ethanol/scan_a2/output.out'
PROPANE_GEO = 'calcs/Species/propane/opt_a3/output.out'


class TestRestartPathsOfTwoProjects(unittest.TestCase):
    """
    Contains unit tests for the paths that an ARC object has after a restart, as ARC.py does it.
    No job type is requested, so no level of theory is looked up and no job can be spawned.
    """

    def setUp(self):
        """
        A method that is run before each unit test in this class.
        """
        self.maxDiff = None
        self.root = tempfile.mkdtemp(prefix='arc_test_restart_paths_')
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.here = os.path.join(self.root, 'here')
        self.other = os.path.join(self.root, 'other')
        os.makedirs(self.here)
        os.makedirs(self.other)

    def write_here(self, place: str, text: str):
        """
        Write a file in the current project folder.

        Args:
            place (str): The path of the file, relative to the project folder.
            text (str): The content of the file.
        """
        path = os.path.join(self.here, place)
        os.makedirs(os.path.dirname(path))
        with open(path, 'w') as f:
            f.write(text)

    def make_restart(self, geo_paths: dict[str, str], species: list[dict]) -> dict:
        """
        Make the content of a restart file.

        Args:
            geo_paths (dict[str, str]): The ``geo`` path in ``output`` by species label.
            species (list[dict]): The species of the restart file.

        Returns:
            dict: The content, with no project directory.
        """
        job_types = ['conf_opt', 'conf_sp', 'opt', 'fine', 'freq', 'sp', 'rotors', 'orbitals', 'bde', 'onedmin',
                     'irc', 'stability']
        return {'project': 'restart_paths',
                'ess_settings': {'gaussian': 'local'},
                'job_types': {job_type: False for job_type in job_types},
                'output': {label: {'paths': {'geo': geo}} for label, geo in geo_paths.items()},
                'species': species}

    def read_restart(self, geo_paths: dict[str, str], species: list[dict]) -> dict:
        """
        Write a restart file in the current project folder and read it with that folder as the project directory.

        Args:
            geo_paths (dict[str, str]): The ``geo`` path in ``output`` by species label.
            species (list[dict]): The species of the restart file.

        Returns:
            dict: The arguments for ARC.
        """
        path = os.path.join(self.here, 'restart.yml')
        save_yaml_file(path=path, content=self.make_restart(geo_paths=geo_paths, species=species))
        content = read_yaml_file(path=path, project_directory=self.here)
        content.setdefault('project_directory', self.here)
        return content

    def check_geo_and_scan_are_here(self, geo_project: str):
        """
        Check that ARC has the geo and the scan path of a species in the current project folder,
        when the scan path in the restart file is in the other project, whose files are gone.

        Args:
            geo_project (str): The project folder that the geo path in the restart file is in.
        """
        self.write_here(ETHANOL_GEO, 'the geometry of ethanol')
        self.write_here(ETHANOL_SCAN, 'the rotor scan of ethanol')
        rotor = {'pivots': [1, 2], 'top': [1, 4, 5, 6], 'scan': [4, 1, 2, 3], 'dimensions': 1, 'success': True,
                 'invalidation_reason': '', 'scan_path': os.path.join(self.other, ETHANOL_SCAN)}
        content = self.read_restart(geo_paths={'ethanol': os.path.join(geo_project, ETHANOL_GEO)},
                                    species=[{'label': 'ethanol', 'smiles': 'CCO', 'number_of_rotors': 1,
                                              'rotors_dict': {0: rotor}}])
        arc_object = ARC(**content)
        self.assertEqual({'geo': arc_object.output['ethanol']['paths']['geo'],
                          'scan_path': arc_object.species[0].rotors_dict[0]['scan_path']},
                         {'geo': os.path.join(self.here, ETHANOL_GEO),
                          'scan_path': os.path.join(self.here, ETHANOL_SCAN)})

    def test_geo_and_scan_in_the_other_project(self):
        """Test that the geo and the scan path move when both are in the old project"""
        self.check_geo_and_scan_are_here(geo_project=self.other)

    def test_geo_here_and_scan_in_the_other_project(self):
        """Test that the scan path moves when the geo path is in the current project already"""
        self.check_geo_and_scan_are_here(geo_project=self.here)

    def test_missing_geo_of_the_other_project_is_not_replaced_silently(self):
        """Test that a path to a missing file of another project is kept, or that a warning names it"""
        self.write_here(ETHANOL_GEO, 'the geometry of ethanol')
        self.write_here(PROPANE_GEO, 'a geometry of propane that the other project did not write')
        old = os.path.join(self.other, PROPANE_GEO)
        logger = get_logger()
        with patch.object(logger, 'handle', wraps=logger.handle) as handle:
            content = self.read_restart(geo_paths={'ethanol': os.path.join(self.here, ETHANOL_GEO), 'propane': old},
                                        species=[{'label': 'ethanol', 'smiles': 'CCO'},
                                                 {'label': 'propane', 'smiles': 'CCC'}])
            path_after_read = content['output']['propane']['paths']['geo']
            arc_object = ARC(**content)
        path_after_arc = arc_object.output['propane']['paths']['geo']
        records = [call.args[0] for call in handle.call_args_list]
        warnings = [record.getMessage() for record in records if record.levelno >= logging.WARNING]
        self.assertTrue(path_after_arc == old or any(old in warning for warning in warnings),
                        f'The path {os.path.relpath(old, self.root)} was replaced and no warning names it. '
                        f'After read_yaml_file(): {os.path.relpath(path_after_read, self.root)}. '
                        f'After ARC(): {os.path.relpath(path_after_arc, self.root)}. '
                        f'Warnings seen: {len(warnings)}.')

    def test_missing_geo_is_replaced_with_a_warning_when_no_file_was_read(self):
        """Test that ARC replaces a missing geo path in the arguments it is given, and one warning has the path"""
        self.write_here(ETHANOL_GEO, 'the geometry of ethanol')
        old = os.path.join(self.other, ETHANOL_GEO)
        arguments = self.make_restart(geo_paths={'ethanol': old}, species=[{'label': 'ethanol', 'smiles': 'CCO'}])
        logger = get_logger()
        with patch.object(logger, 'handle', wraps=logger.handle) as handle:
            arc_object = ARC(project_directory=self.here, **arguments)
        self.assertEqual(arc_object.output['ethanol']['paths']['geo'], os.path.join(self.here, ETHANOL_GEO))
        records = [call.args[0] for call in handle.call_args_list]
        warnings = [record.getMessage() for record in records if record.levelno >= logging.WARNING]
        self.assertEqual(len([warning for warning in warnings if old in warning]), 1)

    def check_relative_geo(self, saved: str, used: str, number_of_warnings: int, read: bool = True):
        """
        Check the geo path that ARC has after a restart from a file with a relative geo path.

        Args:
            saved (str): The relative path in the restart file.
            used (str): The path that ARC must have.
            number_of_warnings (int): The number of warnings that must have the path of the restart file.
            read (bool, optional): Whether the restart file is read, or else its content is given to ARC.
        """
        geo_paths, species = {'ethanol': saved}, [{'label': 'ethanol', 'smiles': 'CCO'}]
        logger = get_logger()
        with patch.object(logger, 'handle', wraps=logger.handle) as handle:
            if read:
                arguments = self.read_restart(geo_paths=geo_paths, species=species)
            else:
                arguments = {'project_directory': self.here, **self.make_restart(geo_paths=geo_paths, species=species)}
            arc_object = ARC(**arguments)
        self.assertEqual(arc_object.output['ethanol']['paths']['geo'], used)
        records = [call.args[0] for call in handle.call_args_list]
        warnings = [record.getMessage() for record in records if record.levelno >= logging.WARNING]
        self.assertEqual(len([warning for warning in warnings if saved in warning]), number_of_warnings)

    def test_relative_geo_is_replaced_with_a_warning(self):
        """Test that a relative geo path is replaced by the file at the same place in the current project"""
        self.write_here(ETHANOL_GEO, 'the geometry of ethanol')
        self.check_relative_geo(f'old/{ETHANOL_GEO}', os.path.join(self.here, ETHANOL_GEO), number_of_warnings=1)

    def test_relative_geo_is_replaced_with_a_warning_when_no_file_was_read(self):
        """Test that ARC replaces a relative geo path in the arguments it is given"""
        self.write_here(ETHANOL_GEO, 'the geometry of ethanol')
        self.check_relative_geo(f'old/{ETHANOL_GEO}', os.path.join(self.here, ETHANOL_GEO), number_of_warnings=1,
                                read=False)

    def test_relative_geo_with_no_folder_before_it_is_replaced(self):
        """Test that a geo path that is relative to the project folder is replaced"""
        self.write_here(ETHANOL_GEO, 'the geometry of ethanol')
        self.check_relative_geo(ETHANOL_GEO, os.path.join(self.here, ETHANOL_GEO), number_of_warnings=1)

    def test_relative_geo_with_no_file_is_kept(self):
        """Test that a relative geo path is kept if the current project does not have its file"""
        self.check_relative_geo(f'old/{ETHANOL_GEO}', f'old/{ETHANOL_GEO}', number_of_warnings=0)

    def test_relative_geo_that_is_found_as_given_is_kept(self):
        """Test that a relative geo path is kept if its file is found from the working folder"""
        self.write_here(ETHANOL_GEO, 'the geometry of ethanol')
        self.write_here(f'../old/{ETHANOL_GEO}', 'the geometry of ethanol in the old project')
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        self.check_relative_geo(f'old/{ETHANOL_GEO}', f'old/{ETHANOL_GEO}', number_of_warnings=0)

    def test_relative_geo_in_the_folder_of_projects_is_found_there(self):
        """Test that the file of a relative geo path below the ``Projects`` folder of ARC comes before a local one"""
        self.write_here(ETHANOL_GEO, 'the geometry of ethanol')
        self.write_here(f'../Projects/old/{ETHANOL_GEO}', 'the geometry of ethanol in the old project')
        with patch('arc.common.ARC_PATH', self.root), patch('arc.main.ARC_PATH', self.root):
            self.check_relative_geo(f'old/{ETHANOL_GEO}', os.path.join(self.root, 'Projects', 'old', ETHANOL_GEO),
                                    number_of_warnings=0)

    def test_relative_scan_path_is_replaced(self):
        """Test that a relative rotor scan path is replaced by the file at the same place in the current project"""
        self.other = 'old'
        self.check_geo_and_scan_are_here(geo_project=self.here)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
