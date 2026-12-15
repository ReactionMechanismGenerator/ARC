#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.trsh.server module
"""

import unittest
from unittest.mock import patch

import arc.job.trsh as trsh


class TestTrsh(unittest.TestCase):
    """
    Contains unit tests for the arc.job.trsh.server module
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None

    @patch(
        "arc.job.trsh.server.servers",
        {
            "test_server": {
                "cluster_soft": "PBS",
                "un": "test_user",
                "queues": {"short_queue": "24:00:0","middle_queue": "48:00:00", "long_queue": "3600:00:00"},
            }
        },
    )  
    @patch(
        "arc.job.trsh.server.execute_command"
    )
    def test_user_queue_setting_trsh(self, mock_execute_command):
        """ Test the trsh_job_queue function with user specified queue """
        # Mocking the groups and qstat command outputs
        mock_execute_command.side_effect = [
            (["users group1"], []),  # Simulates 'groups' command output
            (
                ["Queue Memory CPU Time Walltime Node Run Que Lm State"],
                [],
            ),  # Simulates 'qstat' command output
        ]

        # Call the trsh_job_queue function with test data
        result, success = trsh.trsh_job_queue("test_server", "test_job", 24)

        # Assertions
        self.assertIn("short_queue", result)
        self.assertIn("long_queue", result)
        self.assertTrue(success)

        # Now put in 'short_queue' in attempted_queues
        result, success = trsh.trsh_job_queue(
            "test_server", "test_job", 24, attempted_queues=["short_queue"]
        )

        # Assertions
        self.assertNotIn("short_queue", result)
        self.assertIn("long_queue", result)
        self.assertTrue(success)

        # Now put in 'long_queue' in attempted_queues
        result, success = trsh.trsh_job_queue(
            "test_server", "test_job", 24, attempted_queues=["long_queue"]
        )

        # Assertions
        self.assertIn("short_queue", result)
        self.assertNotIn("long_queue", result)
        self.assertTrue(success)

    @patch('arc.job.trsh.server.servers', {
        'test_server': {
            'cluster_soft': 'PBS',
            'un': 'test_user',
            'queue': {},
        }
    })
    @patch('arc.job.trsh.server.execute_command')
    def test_query_pbs_trsh_job_queue(self, mock_execute_command):
        """ Test the trsh_job_queue function with PBS queue """
        # Setting up the mock responses for execute_command
        mock_execute_command.side_effect = [
            (["users group1"], []),
            (["Queue Memory CPU Time Walltime Node Run Que Lm State",
              "---------------- ------ -------- -------- ---- ----- ----- ----  -----",
              "workq -- -- -- -- 0 0 -- D S",
              "maytal_q -- -- -- -- 7 0 -- E R",
              # ... add other queue lines as needed
              ], []),  # Simulates 'qstat -q' command output
            # Simulate 'qstat -Qf {queue_name}' for each queue
            (["Queue: maytal_q", "other info", "resources_default.walltime = 48:00:00", "acl_groups = group1"], []),  # For maytal_q
        ]

        # Call the trsh_job_queue function with test data
        result, success = trsh.trsh_job_queue("test_server", "test_job", 24, attempted_queues=None)

        # Assertions to verify function behavior
        self.assertIsNotNone(result)
        self.assertIn('maytal_q', result.keys())
        self.assertIn('48:00:00', result.values())
        self.assertTrue(success)


class TestTrshJobOnServerConnections(unittest.TestCase):
    """Troubleshooting a server must not leave an SSH connection open behind it."""

    def _trsh(self, nodes=None):
        """Troubleshoot a job on a remote server, and return the borrow mock and the result."""
        client = patch.object(trsh.server, 'borrow_ssh_client')
        borrow = client.start()
        self.addCleanup(client.stop)
        ssh = borrow.return_value.__enter__.return_value
        ssh.list_available_nodes.return_value = nodes if nodes is not None else ['node01']
        ssh.read_remote_file.return_value = ['#!/bin/bash\n'] * 10
        result = trsh.trsh_job_on_server(server='server1',
                                         job_name='opt_a103',
                                         job_id=123,
                                         job_server_status='errored',
                                         remote_path='/home/u/runs/job',
                                         server_nodes=list())
        return borrow, ssh, result

    def test_every_connection_is_borrowed_and_released(self):
        """The node lookup used to open a client with no context manager, and never close it."""
        borrow, _, _ = self._trsh()
        self.assertEqual(borrow.call_count, 4)
        self.assertEqual(borrow.return_value.__exit__.call_count, borrow.call_count)

    def test_every_connection_is_for_the_troubleshooted_server(self):
        borrow, _, _ = self._trsh()
        self.assertEqual({call.args[0] for call in borrow.call_args_list}, {'server1'})

    def test_the_node_lookup_still_picks_a_node(self):
        """The leak fix must not change what troubleshooting decides."""
        _, ssh, result = self._trsh(nodes=['node01', 'node02'])
        ssh.list_available_nodes.assert_called_once()
        self.assertEqual(result, ('node01', True))

    def test_an_unknown_cluster_software_is_reported_rather_than_raising(self):
        """
        The report of an unknown cluster software was spelled ``logger.denug``, so reaching this
        branch raised AttributeError instead of declining to troubleshoot.
        """
        client = patch.object(trsh.server, 'borrow_ssh_client')
        borrow = client.start()
        self.addCleanup(client.stop)
        ssh = borrow.return_value.__enter__.return_value
        ssh.list_available_nodes.return_value = ['node01']
        ssh.read_remote_file.return_value = ['#!/bin/bash\n'] * 10
        server = dict(trsh.server.servers['server1'], cluster_soft='Cobalt')
        with patch.dict(trsh.server.servers, {'server1': server}), \
                patch.dict(trsh.server.submit_filenames, {'Cobalt': 'submit.sh'}), \
                self.assertLogs(trsh.server.logger, level='DEBUG') as captured:
            result = trsh.trsh_job_on_server(server='server1',
                                             job_name='opt_a103',
                                             job_id=123,
                                             job_server_status='errored',
                                             remote_path='/home/u/runs/job',
                                             server_nodes=list())
        self.assertEqual(result, (None, False))
        self.assertIn('Unknown cluster software Cobalt', '\n'.join(captured.output))

    def test_the_node_directive_is_inserted_when_the_submit_file_has_none(self):
        """
        The loop that looks for an existing node directive broke on its first iteration
        regardless of what that line held, so a submit file without one was uploaded unchanged.
        """
        borrow, ssh, result = self._trsh()
        uploaded = ssh.upload_file.call_args.kwargs['file_string']
        self.assertIn('#$ -l h=node01', uploaded)
        self.assertEqual(result, ('node01', True))

    def test_an_existing_node_directive_is_replaced_rather_than_added(self):
        """A submit file that already names a node must come back naming the new one, once."""
        client = patch.object(trsh.server, 'borrow_ssh_client')
        borrow = client.start()
        self.addCleanup(client.stop)
        ssh = borrow.return_value.__enter__.return_value
        ssh.list_available_nodes.return_value = ['node02']
        ssh.read_remote_file.return_value = ['#!/bin/bash\n'] * 4 + ['#$ -l h=node01\n'] + ['#!/bin/bash\n'] * 5
        trsh.trsh_job_on_server(server='server1',
                                job_name='opt_a103',
                                job_id=123,
                                job_server_status='errored',
                                remote_path='/home/u/runs/job',
                                server_nodes=list())
        uploaded = ssh.upload_file.call_args.kwargs['file_string']
        self.assertEqual(uploaded.count('#$ -l h='), 1)
        self.assertIn('#$ -l h=node02', uploaded)

    def test_no_node_available_gives_up_without_uploading(self):
        """With nothing to switch to there is nothing to resubmit, and no third connection."""
        borrow, ssh, result = self._trsh(nodes=list())
        self.assertEqual(result, (None, False))
        ssh.upload_file.assert_not_called()
        self.assertEqual(borrow.return_value.__exit__.call_count, borrow.call_count)


if __name__ == "__main__":
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
