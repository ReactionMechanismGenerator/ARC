#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.submit module
"""

import unittest

from arc.settings.submit import submit_scripts


class TestSubmit(unittest.TestCase):
    """
    Contains unit tests for the submit module
    """

    def test_servers(self):
        """Test server keys in submit_scripts"""
        for server in submit_scripts.keys():
            self.assertTrue(server in ['local', 'atlas', 'txe1', 'pbs_sample', 'server1', 'server2', 'server3'])

    def test_orca_templates_return_the_irc_trajectories(self):
        """Test that every ORCA submit script copies back the IRC trajectory files"""
        templates = [(server, name, template) for server, scripts in submit_scripts.items()
                     for name, template in scripts.items()
                     if name in ['orca', 'orca_job'] and 'input.in' in template]
        self.assertGreaterEqual(len(templates), 5)
        for server, name, template in templates:
            copies_all = 'cp * "$SubmitDir/"' in template
            names_trj = 'input_IRC_*_trj.xyz' in template
            self.assertTrue(copies_all or names_trj, msg=f'{server}/{name}')


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
