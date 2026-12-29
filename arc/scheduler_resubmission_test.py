"""
Regression tests for one submission per retry, with healthy and parked jobs left alone.

The real
``Scheduler`` runs from its constructor through its main loop. Only the queue programs, the SSH transport, the submit
script templates and ``time.sleep()`` are stand-ins. The outputs are Gaussian logs from ``arc/testing``; a crashed job
leaves the first part of one, as a node failure does. For PySCF, which ARC runs in its own process, the stand-in is the
call that starts the PySCF process.
"""

import contextlib
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from arc.common import ARC_TESTING_PATH, almost_equal_coords, read_yaml_file, save_yaml_file, signed_angular_diff
from arc.imports import settings, submit_scripts
from arc.job.ssh import SSHClient
from arc.job.ssh_pool import reset_default_pool, set_default_pool
from arc.level import Level
from arc.parser.parser import parse_e_elect, parse_geometry
from arc.scheduler import Scheduler
from arc.species.converter import str_to_xyz
from arc.species.species import ARCSpecies, TSGuess
from arc.species.vectors import calculate_dihedral_angle, calculate_distance


REAL_SLEEP = time.sleep
LOGS = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species')
SMILES = {'N2H4': 'NN', 'NH2': '[NH2]', 'nC3H7': '[CH2]CC'}

SCRIPTS = {'Slurm': '#!/bin/bash -l\n#SBATCH -J {name}\n#SBATCH -N 1\n#SBATCH -n {cpus}\n#SBATCH -t {t_max}\n'
                    '#SBATCH --mem-per-cpu={memory}\n\ng16 input.gjf\n',
           'PBS': '#!/bin/bash -l\n#PBS -N {name}\n#PBS -l ncpus={cpus}\n#PBS -l walltime={t_max}\n'
                  '#PBS -l mem={memory}\n\ng16 input.gjf\n'}


class _Killed(BaseException):
    """ARC is killed: no ARC handler catches this."""


class _PassLimit(BaseException):
    """The main loop ran for more passes than any run here needs."""


class _Queue(object):
    """
    The queue of one server, behind the shell commands ARC sends.

    Args:
        plan (dict, optional): Per species label (or job-name prefix), the fate of each submission, in turn, as
                               ``(result, passes)``. The job ends after ``passes`` sleeps of the main loop. ``result``
                               is ``'good'``, ``'high'`` (higher energy and expanded geometry),
                               ``'turned'`` (N2H4, half a degree more), ``'imaginary'`` (N2H4, one frequency),
                               ``'crash'`` (a log that stops midway), ``'none'`` (no log),
                               ``'failed'`` (a good log, and the queue then lists the job as failed), or
                               ``'refused'`` (the queue does not accept the job). A job past the end of the plan is
                               ``('good', 1)``.
        nodes (tuple, optional): The nodes that ``sinfo`` lists as idle.
        lose_answer_of (int, optional): The number of the accepted job whose submission gets no answer, while the
                                        queue listing fails too.
    """

    def __init__(self, plan=None, nodes=('node01', 'node02', 'node03'), lose_answer_of=None):
        self.plan = {label: list(fates) for label, fates in (plan or dict()).items()}
        self.nodes, self.lose_answer_of = nodes, lose_answer_of
        self.jobs, self.accepted, self.cancelled = dict(), list(), list()
        self.failing_listings, self.hidden, self.after_accept = 0, set(), None
        self.most_copies, self.most_copies_in_a_folder = 0, 0

    def run(self, command, folder=None):
        """Answer one shell command: the queue programs from memory, and any other command from the real shell."""
        match = re.match(r'cd (?:-- )?("[^"]+"|\S+); (.*?)(?:; cd )?$', command, re.DOTALL)
        if match:
            folder, command = shlex.split(match.group(1))[0], match.group(2)
        program = os.path.basename(command.split()[0])
        if program in ('sbatch', 'qsub'):
            return self.submit(folder, command.split()[-1])
        if program in ('squeue', 'qstat') and '-f' not in command.split():
            return self.listing(slurm=program == 'squeue')
        if program in ('scancel', 'qdel'):
            self.cancel(command.split()[1])
            return list(), list(), 0
        if program == 'sinfo':
            return ['HOSTNAMES STATE CPU_LOAD REASON'] + [f'{node} idle 0.01 none' for node in self.nodes], list(), 0
        if program == 'pbsnodes':
            return list(self.nodes), list(), 0
        if program == 'scontrol':
            job = self.jobs[command.split()[-1]]
            return [f'JobId=1 JobName={job.server_name}', f'   WorkDir={job.folder}'], list(), 0
        if program not in ('[', 'mkdir', 'chmod', 'ls', 'LC_ALL=C', 'cd'):
            raise AssertionError(f'unexpected command: {command}')
        done = subprocess.run(command, shell=True, capture_output=True, text=True)
        return done.stdout.splitlines(), done.stderr.splitlines(), done.returncode

    def submit(self, folder, script_name):
        """Accept a job, unless the plan says that the queue refuses it."""
        with open(os.path.join(folder, script_name)) as f:
            script = f.read()
        label = os.path.basename(os.path.dirname(folder))
        fates = self.plan.get(os.path.basename(folder).split('_a')[0], self.plan.get(label, list()))
        result, passes = fates.pop(0) if fates else ('good', 1)
        if result == 'refused':
            return list(), ['error: Batch job submission failed: Unspecified error'], 1
        job = SimpleNamespace(job_id=str(101 + len(self.accepted)), label=label, name=os.path.basename(folder),
                              folder=folder, script=script, result=result, passes=passes, age=0, state='R',
                              server_name=re.search(r'^#(?:SBATCH -J|PBS -N) (\S+)', script, re.MULTILINE).group(1))
        self.accepted.append(job)
        self.jobs[job.job_id] = job
        folders = [queued.folder for queued in self.jobs.values() if queued.label == label]
        self.most_copies = max(self.most_copies, len(folders))
        self.most_copies_in_a_folder = max(self.most_copies_in_a_folder, folders.count(folder))
        if self.after_accept is not None:
            self.after_accept(job)
        if len(self.accepted) == self.lose_answer_of:
            self.failing_listings = 3
            return list(), list(), 0
        return [f'Submitted batch job {job.job_id}' if script_name == 'submit.sl' else f'{job.job_id}.pbs'], list(), 0

    def listing(self, slurm):
        """List the queue as squeue or qstat does."""
        if self.failing_listings:
            self.failing_listings -= 1
            return list(), ['Socket timed out'], 1
        jobs = [job for job in self.jobs.values() if job.job_id not in self.hidden]
        self.hidden.clear()
        if slurm:
            return ['  JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)'] \
                + [f'  {job.job_id} normal {job.server_name[:8]} tester {job.state} 0:05 1 node01' for job in jobs], \
                list(), 0
        return ['', 'pbs:', "Req'd Req'd Elap", 'Job ID Username Queue Jobname SessID NDS TSK Memory Time S Time',
                '-' * 60] + [f'{job.job_id}.pbs tester main_q {job.server_name[:10]} 1 1 8 14gb 24:00 R 00:05'
                             for job in jobs], list(), 0

    def cancel(self, job_id):
        """Delete a job. One that ran leaves the part of the log it wrote, and one that did not run leaves none."""
        job = self.jobs.pop(job_id, None)
        self.cancelled.append((job_id, job is not None))
        if job is not None and job.age:
            self.write_log(job, 'crash')

    def advance(self):
        """Let the jobs run while the main loop sleeps."""
        for job in list(self.jobs.values()):
            job.age += 1
            if job.state == 'R' and job.age >= job.passes:
                self.write_log(job, job.result)
                if job.result == 'failed':
                    job.state = 'F'
                    self.hidden.add(job.job_id)
                else:
                    del self.jobs[job.job_id]

    @staticmethod
    def write_log(job, result):
        """Write the Gaussian log that a job leaves in its folder."""
        if result == 'none':
            return
        kind = 'freq' if job.name.startswith('freq') else 'opt'
        with open(os.path.join(LOGS, f'{job.label}_{kind}.out')) as f:
            lines = f.readlines()
        if result == 'imaginary':
            lines = [line.replace(' 459.7240', '-459.7240') for line in lines]
        if result in ('high', 'turned'):
            text = ''.join(lines)
            raised, factors = (0.1, (1.01, 1.01, 1.01)) if result == 'high' else (0.0, (1.0, 1.0, 1.02))
            text = re.sub(r'(SCF Done:.*?=\s*)(-?\d+\.\d+)',
                          lambda m: m[1] + str(float(m[2]) + raised), text)
            text = re.sub(r'^( *\d+ +\d+ +\d+)( +-?\d+\.\d+){3} *$',
                          lambda m: m[1] + ''.join(f'{float(v) * factor:16.6f}' for v, factor in
                                                   zip(m[0].split()[-3:], factors)), text, flags=re.MULTILINE)
            lines = text.splitlines(keepends=True)
        with open(os.path.join(job.folder, 'input.log'), 'w') as f:
            f.writelines(lines[:600] if result == 'crash' else lines)

    def copies(self, label='N2H4'):
        """The jobs of a species that stand in the queue, as (queue ID, ARC job name)."""
        return [(job.job_id, job.name) for job in self.jobs.values() if job.label == label]

    def history(self, label='N2H4'):
        """The jobs of a species that the queue ever accepted, as (queue ID, number of the ARC job it belongs to)."""
        jobs = [job for job in self.accepted if job.label == label]
        names = list(dict.fromkeys(job.name for job in jobs))
        return [(job.job_id, names.index(job.name) + 1) for job in jobs]


class _Lines(list):
    """The stdout or stderr of one command that was sent over SSH."""

    def __init__(self, lines, exit_status):
        super().__init__(f'{line}\n' for line in lines)
        self.channel = SimpleNamespace(status_event=SimpleNamespace(wait=lambda timeout: True),
                                       recv_exit_status=lambda: exit_status, close=lambda: None)

    def readlines(self):
        return list(self)


class _Transport(object):
    """The paramiko session and SFTP client of an ``SSHClient``: the files of the server are in a local folder."""

    def __init__(self, queue):
        self.queue = queue

    def exec_command(self, command, timeout=None):
        stdout, stderr, exit_status = (list(), list(), 0) if command == 'ls' else self.queue.run(command)
        return None, _Lines(stdout, exit_status), _Lines(stderr, exit_status)

    @staticmethod
    def get(remotepath, localpath):
        shutil.copyfile(remotepath, localpath)

    @staticmethod
    def put(localpath, remotepath):
        shutil.copyfile(localpath, remotepath)

    open = staticmethod(open)
    stat = staticmethod(os.stat)


class _FakeQueueTestCase(unittest.TestCase):
    """A real Scheduler, one requested job type per species, on the fake queue."""

    MAX_PASSES = 60

    def setUp(self):
        self.root = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        base = {'un': 'tester', 'cpus': 8, 'memory': 64}
        servers = {'local': dict(base, cluster_soft='Slurm')}
        for name, cluster_soft in (('server2', 'Slurm'), ('server3', 'PBS')):
            servers[name] = dict(base, cluster_soft=cluster_soft, address='host.example.edu', key='',
                                 path=os.path.join(self.root, f'{name}_home'))
        scripts = {name: {'gaussian': SCRIPTS[server['cluster_soft']]} for name, server in servers.items()}
        for patcher in (patch.dict(settings['servers'], servers), patch.dict(submit_scripts, scripts),
                        patch('arc.job.adapter.local_arc_path', self.root),
                        patch('arc.job.local.execute_command', new=self.execute_command),
                        patch('arc.job.trsh.execute_command', new=self.execute_command),
                        patch('time.sleep', new=self.sleep)):
            patcher.start()
            self.addCleanup(patcher.stop)

        @contextlib.contextmanager
        def borrow(server):
            client = SSHClient(server)
            client._ssh = client._sftp = _Transport(self.queue)
            yield client
        set_default_pool(SimpleNamespace(borrow=borrow, close_all=lambda: None))
        self.addCleanup(reset_default_pool)
        self.new_run()

    def new_run(self, **kwargs):
        """Start over with an empty queue, project folder and job ledger."""
        self.project_directory = tempfile.mkdtemp(dir=self.root)
        self.ledger = os.path.join(self.root, 'initiated_jobs.csv')
        if os.path.isfile(self.ledger):
            os.remove(self.ledger)
        for name in ('server2_home', 'server3_home'):
            shutil.rmtree(os.path.join(self.root, name), ignore_errors=True)
        self.queue, self.passes, self.on_pass, self.log = _Queue(**kwargs), 0, None, list()

    def execute_command(self, command, return_exit_status=False, **kwargs):
        """Stand in for the shell on the local machine."""
        answer = self.queue.run(command)
        return answer if return_exit_status else answer[:2]

    def sleep(self, seconds):
        """The queue moves on only when the main loop itself sleeps. The standard library's short sleeps are real."""
        if seconds < 1:
            REAL_SLEEP(seconds)
            return
        if sys._getframe(1).f_code.co_name != 'schedule_jobs':
            return
        self.passes += 1
        if self.passes > self.MAX_PASSES:
            raise _PassLimit
        if self.on_pass is not None:
            self.on_pass()
        self.queue.advance()

    def run_arc(self, server, labels=('N2H4',), restart=False, expect=None, kind='opt', software='gaussian', also=()):
        """
        Construct a Scheduler, which runs the main loop to its end, as an ARC run or a restart does.

        Args:
            server (str): The server.
            labels (tuple, optional): The species.
            restart (bool, optional): Whether to start from the restart.yml on disk.
            expect (type, optional): The exception that ends the run.
            kind (str, optional): The one job type enabled for this run.
            software (str, optional): The electronic structure software of every job.
            also (tuple, optional): More job types enabled for this run.

        Returns:
            Scheduler: The scheduler, in the state the run left it.
        """
        restart_dict = dict()
        if restart:
            restart_dict = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
            species = [ARCSpecies(species_dict=species_dict) for species_dict in restart_dict['species']]
        else:
            species = [ARCSpecies(label=label, smiles=SMILES[label],
                                  xyz=parse_geometry(os.path.join(LOGS, f'{label}_opt.out'))) for label in labels]
        level = Level(method='wb97xd', basis='def2tzvp', software=software)
        job_types = {job_type: job_type == kind or job_type in also for job_type in
                     ('conf_opt', 'conf_sp', 'opt', 'fine', 'freq', 'sp', 'rotors', 'orbitals', 'onedmin', 'irc',
                      'bde')}
        self.scheduler = Scheduler.__new__(Scheduler)
        with self.assertLogs('arc', level='INFO') as logged, \
                self.assertRaises(expect) if expect is not None else contextlib.nullcontext():
            self.scheduler.__init__(project='retry', ess_settings={software: [server]}, species_list=species,
                                    composite_method=None, conformer_opt_level=level, opt_level=level,
                                    freq_level=level, sp_level=level, scan_level=level, ts_guess_level=level,
                                    orbitals_level=level, project_directory=self.project_directory,
                                    job_types=job_types, restart_dict=restart_dict)
        self.log = [record.getMessage() for record in logged.records]
        self.errors = [record.getMessage() for record in logged.records if record.levelno == logging.ERROR]
        self.warnings = [record.getMessage() for record in logged.records if record.levelno == logging.WARNING]
        return self.scheduler

    def kill_after(self, accepted, when):
        """Kill ARC right after the queue accepts its n-th job, or at the next sleep of the main loop."""
        def kill(*_):
            if len(self.queue.accepted) == accepted:
                raise _Killed
        if when == 'at once':
            self.queue.after_accept = kill
        else:
            self.on_pass = kill

    def restart_arc(self, server, **kwargs):
        """Start a new Scheduler from restart.yml, on the queue as the earlier run left it."""
        self.queue.after_accept = self.on_pass = None
        return self.run_arc(server, restart=True, **kwargs)

    def logged(self, text):
        """The log messages that hold a text."""
        return [message for message in self.log if text in message]

    def resent_from(self):
        """The server statuses with which ``troubleshoot_server()`` was called on a job that was not done."""
        return re.findall(r'has server status "([^"]*)"', '\n'.join(self.log))

    def saved_jobs(self, label='N2H4'):
        """The jobs restart.yml lists for a species, as (queue ID, server status)."""
        restart = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
        return [(job['job_id'], job['job_status'][0]) for job in restart['running_jobs'].get(label, list())]

    def assert_converged(self, label='N2H4'):
        """ARC read a good output of the species."""
        output = self.scheduler.output[label]
        self.assertIs(output['convergence'], True)
        self.assertTrue(output['job_types']['opt'])
        self.assertTrue(os.path.isfile(output['paths']['geo']))
        self.assertTrue(self.logged(f'All jobs for species {label} successfully converged.'))

    def assert_failed(self, label='N2H4'):
        """ARC ended the species as not converged: an ERROR line, and an entry with no geometry."""
        output = self.scheduler.output[label]
        self.assertIsNone(output['convergence'])
        self.assertFalse(output['job_types']['opt'])
        self.assertEqual(output['paths']['geo'], '')
        self.assertTrue(self.logged(f'Species {label} did not converge. Job type status is: '))


class TestControl(_FakeQueueTestCase):
    """The setup reads a job that ends well."""

    def test_an_optimization_that_ends_well_is_read(self):
        """Right: the control. One job per species, which the loop reads, and the species converges."""
        for server in ('local', 'server2', 'server3'):
            for labels in (('N2H4',), ('N2H4', 'NH2')):
                with self.subTest(server=server, labels=labels):
                    self.new_run(plan={'NH2': [('good', 5)]})
                    sched = self.run_arc(server, labels)
                    for label in labels:
                        self.assert_converged(label)
                        self.assertEqual(len(self.queue.history(label)), 1)
                    self.assertEqual(self.passes, 5 if 'NH2' in labels else 1)
                    self.assertEqual((sched.running_jobs, self.queue.jobs, self.queue.cancelled), ({}, {}, []))


class TestWhatReachesTheLastBranch(_FakeQueueTestCase):
    """
    The last branch needs the latest opt job of the species to have a server status that is not ``done``.

    ``end_job()`` returns ``True`` only for a job that is ``done``, so the job that ended never gets there itself.
    """

    def test_an_output_that_is_missing_twice_does_not_reach_it(self):
        """Right: ARC runs the job once more, then ends the species as not converged. Nothing stays in the queue."""
        self.new_run(plan={'N2H4': [('none', 1), ('none', 1)]})
        self.run_arc('local')
        self.assertTrue(self.logged('for the second time ARC did not find the output'))
        self.assertEqual(self.queue.history(), [('101', 1), ('102', 2)])
        self.assertEqual((self.resent_from(), self.queue.jobs), ([], {}))
        self.assert_failed()

    def test_a_job_the_queue_lists_as_failed_does_not_reach_it(self):
        """Questionable: ARC does not send the job again, but it also does not read the good output it has."""
        self.new_run(plan={'N2H4': [('failed', 1)]})
        self.run_arc('local')
        self.assertEqual(self.queue.history(), [('101', 1)])
        self.assertEqual(self.resent_from(), [])
        self.assertEqual(list(self.scheduler.job_dict['N2H4']['opt'].values())[0].job_status[0], 'errored')
        self.assert_failed()


class TestOneRetry(_FakeQueueTestCase):
    """A crash either resubmits this job or starts the next method, never both."""

    PLAN = {'N2H4': [('crash', 1), ('crash', 2), ('good', 6)], 'NH2': [('good', 12)]}

    def test_a_healthy_next_job_runs_untouched(self):
        """PBS and Slurm without a node must forget the old crash and read the next job."""
        for server, nodes in (('server2', ()), ('server3', ('node01',))):
            for labels in (('N2H4',), ('N2H4', 'NH2')):
                with self.subTest(server=server, labels=labels):
                    self.new_run(plan={'N2H4': [('crash', 1), ('good', 3)], 'NH2': [('good', 6)]}, nodes=nodes)
                    self.run_arc(server, labels)
                    history = self.queue.history()
                    self.assertEqual([number for _, number in history], [1, 2])
                    self.assertEqual(self.queue.cancelled, [(history[0][0], False)])
                    self.assertEqual(self.resent_from(), [])
                    self.assertEqual((self.scheduler.running_jobs, self.queue.jobs), ({}, {}))
                    for label in labels:
                        self.assert_converged(label)

    def test_one_retry_then_the_next_method(self):
        """The first crash sends one copy; the second crash advances beyond change_node."""
        for server in ('local', 'server2'):
            for labels in (('N2H4',), ('N2H4', 'NH2')):
                with self.subTest(server=server, labels=labels):
                    self.new_run(plan=self.PLAN)
                    self.run_arc(server, labels)
                    history = self.queue.history()
                    self.assertEqual([number for _, number in history], [1, 1, 2])
                    self.assertEqual(self.queue.most_copies, 1)
                    self.assertEqual(self.queue.cancelled, [(history[0][0], False)])
                    jobs = list(self.scheduler.job_dict['N2H4']['opt'].values())
                    self.assertIn('change_node', jobs[0].ess_trsh_methods)
                    self.assertIn('trsh_attempt', jobs[1].ess_trsh_methods)
                    self.assertEqual((self.scheduler.running_jobs, self.queue.jobs), ({}, {}))
                    for label in labels:
                        self.assert_converged(label)

    def test_restart_between_crashes_keeps_change_node(self):
        """A kill during submission or at the next sleep preserves the method already tried."""
        for server in ('local', 'server2'):
            for when in ('at once', 'at the next sleep'):
                with self.subTest(server=server, when=when):
                    self.new_run(plan=self.PLAN)
                    self.kill_after(accepted=2, when=when)
                    self.run_arc(server, expect=_Killed)
                    saved = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
                    self.assertEqual(len(saved['running_jobs']['N2H4']), 1)
                    self.assertIn('change_node', saved['running_jobs']['N2H4'][0]['ess_trsh_methods'])
                    self.assertEqual(self.queue.copies(), [('102', self.queue.accepted[0].name)])
                    self.restart_arc(server)
                    self.assertEqual(self.queue.history(), [('101', 1), ('102', 1), ('103', 2)])
                    self.assertEqual(self.queue.cancelled, [('101', False)])
                    self.assertEqual(self.queue.most_copies, 1)
                    self.assert_converged()

    def test_restart_with_the_next_method_in_the_queue(self):
        """ARC is killed while the healthy next job is in the queue, and a restart tracks its one copy."""
        for server in ('local', 'server2'):
            for when in ('at once', 'at the next sleep'):
                with self.subTest(server=server, when=when):
                    self.new_run(plan=self.PLAN)
                    self.kill_after(accepted=3, when=when)
                    self.run_arc(server, expect=_Killed)
                    self.assertEqual(self.queue.copies(), [('103', self.queue.accepted[-1].name)])
                    self.assertEqual(len(self.saved_jobs()), 1)
                    self.restart_arc(server)
                    self.assertEqual(len(self.queue.accepted), 3)
                    self.assertEqual(self.queue.copies(), [])
                    self.assert_converged()

    def test_running_job_is_left_alone_by_opt_troubleshooting(self):
        """The fallback cannot cancel a tracked job or one with a running server status."""
        for tracked, status in ((True, 'running'), (True, 'done'), (False, 'running')):
            with self.subTest(tracked=tracked, status=status):
                self.new_run(plan={'N2H4': [('good', 4)]})
                self.kill_after(accepted=1, when='at the next sleep')
                self.run_arc('local', expect=_Killed)
                job = next(iter(self.scheduler.job_dict['N2H4']['opt'].values()))
                job.job_status[0] = status
                if not tracked:
                    self.scheduler.running_jobs['N2H4'].clear()
                with self.assertLogs('arc', level='INFO') as logged:
                    self.scheduler.troubleshoot_opt_jobs('N2H4')
                self.assertEqual(len(logged.records), 1)
                self.assertIn('Leaving running or parked opt job', logged.records[0].getMessage())
                self.assertEqual(len(self.queue.accepted), 1)
                self.assertEqual(self.queue.cancelled, [])
                self.assertEqual(self.queue.copies(), [('101', job.job_name)])

    def test_a_parked_job_is_not_sent_again_and_a_restart_reads_it(self):
        """A lost answer leaves one queued copy, preserved through the optimization fallback."""
        for server in ('local', 'server2'):
            for lost in (2, 3):
                with self.subTest(server=server, lost=lost):
                    self.new_run(plan=self.PLAN, lose_answer_of=lost)
                    self.run_arc(server)
                    self.assertTrue(self.logged('ARC does not submit it again'))
                    name = self.queue.accepted[lost - 1].name
                    self.assertEqual(self.queue.copies(), [(str(100 + lost), name)])
                    self.assertEqual(self.queue.most_copies_in_a_folder, 1)
                    self.assertEqual(self.queue.cancelled, [('101', False)])
                    self.assertEqual(self.scheduler.stranded_jobs['N2H4'], [name])
                    self.assertEqual(self.saved_jobs(), [(None, 'submission_unknown')])
                    with self.assertLogs('arc', level='INFO') as logged:
                        self.scheduler.troubleshoot_opt_jobs('N2H4')
                    self.assertEqual(len(logged.records), 1)
                    self.assertIn('Leaving running or parked opt job', logged.records[0].getMessage())
                    self.assertEqual(len(self.queue.accepted), lost)
                    self.assertEqual(self.queue.cancelled, [('101', False)])
                    self.restart_arc(server)
                    self.assertEqual(len(self.queue.accepted), 3)
                    self.assertEqual(self.queue.most_copies_in_a_folder, 1)
                    self.assert_converged()

    def test_a_crashed_frequency_job_has_one_retry_or_the_next_method(self):
        """The same choice as for an optimization, through the code that ends a frequency job."""
        for server, nodes, expected in (('server3', ('node01',), [1, 2]),
                                        ('server2', (), [1, 2]),
                                        ('local', ('node01',), [1, 1, 2]),
                                        ('server2', ('node01',), [1, 1, 2])):
            with self.subTest(server=server, nodes=nodes):
                fates = [('crash', 1)] * (len(expected) - 1) + [('good', 3)]
                self.new_run(plan={'N2H4': fates}, nodes=nodes)
                snapshots = []
                self.on_pass = lambda: snapshots.append((
                    list(self.scheduler.running_jobs.get('N2H4', [])),
                    [job.name for job in self.queue.jobs.values()]))
                self.run_arc(server, kind='freq')
                self.assertTrue(snapshots)
                for running, queued in snapshots:
                    self.assertEqual(running, queued)
                    self.assertEqual(len(running), 1)
                self.assertEqual([number for _, number in self.queue.history()], expected)
                self.assertEqual(self.queue.cancelled, [('101', False)])
                self.assertEqual(self.queue.most_copies, 1)
                self.assertTrue(self.scheduler.output['N2H4']['job_types']['freq'])
                self.assertIs(self.scheduler.output['N2H4']['convergence'], True)
                self.assertEqual(self.queue.jobs, {})

    def test_submission_result_distinguishes_no_node_and_refusal(self):
        """Use the real adapter and queue: permission to retry is not a confirmed submission."""
        for server, nodes, fate, expected in (('local', ('node01',), 'good', True),
                                              ('server2', ('node01',), 'good', True),
                                              ('server2', (), 'good', False),
                                              ('server3', ('node01',), 'good', False),
                                              ('server2', ('node01',), 'refused', False)):
            with self.subTest(server=server, nodes=nodes, fate=fate):
                self.new_run(plan={'N2H4': [('good', 1), (fate, 3)]}, nodes=nodes)
                self.run_arc(server)
                job = next(iter(self.scheduler.job_dict['N2H4']['opt'].values()))
                self.assertIs(job.troubleshoot_server(), expected)
                self.assertEqual(len(self.queue.copies()), int(expected))

    def test_a_queue_job_that_still_runs_is_replaced_by_one_copy(self):
        """The old copy is cancelled in the queue, and exactly one new copy is sent if there is a node for it."""
        for server, nodes, submitted in (('local', ('node01',), True), ('server2', ('node01',), True),
                                         ('server2', (), False)):
            with self.subTest(server=server, nodes=nodes):
                self.new_run(plan={'N2H4': [('good', 4), ('good', 4)]}, nodes=nodes)
                self.kill_after(accepted=1, when='at the next sleep')
                self.run_arc(server, expect=_Killed)
                job = next(iter(self.scheduler.job_dict['N2H4']['opt'].values()))
                self.assertEqual(self.queue.copies(), [('101', job.job_name)])
                self.assertIs(job.troubleshoot_server(), submitted)
                self.assertEqual(self.queue.cancelled, [('101', True)])
                self.assertEqual(self.queue.history(), [('101', 1), ('102', 1)] if submitted else [('101', 1)])
                self.assertEqual(self.queue.copies(), [('102', job.job_name)] if submitted else [])

    def test_refused_change_node_continues_to_the_next_method(self):
        """A refused resubmission is not tracked as a running copy of the old crash."""
        self.new_run(plan={'N2H4': [('crash', 1), ('refused', 0), ('good', 3)]})
        self.run_arc('server2')
        self.assertEqual([number for _, number in self.queue.history()], [1, 2])
        self.assertEqual(self.queue.cancelled, [('101', False)])
        self.assert_converged()

    def test_failures_after_two_crashes_leave_no_job_in_the_queue(self):
        """Each retry follows the end of the job before it, so ARC sends no job that it does not track."""
        for server, failures in (('local', [('none', 1), ('none', 1)]),
                                  ('server2', [('refused', 0), ('refused', 0)])):
            for labels in (('N2H4',), ('N2H4', 'NH2')):
                with self.subTest(server=server, labels=labels):
                    self.new_run(plan={'N2H4': [('crash', 1), ('crash', 8)] + failures + [('good', 2)],
                                       'NH2': [('good', 14)]})
                    self.run_arc(server, labels)
                    self.assertEqual(len(self.queue.history()), 4 if server == 'local' else 2)
                    self.assertEqual(self.queue.copies(), [])
                    self.assertEqual(self.saved_jobs(), [])
                    self.assert_failed()
                    if 'NH2' in labels:
                        self.assert_converged('NH2')

    def test_untracked_errored_fallback_remains_out_of_scope(self):
        """Characterize the remaining input: an already untracked error can still be sent without tracking."""
        for server in ('local', 'server2'):
            with self.subTest(server=server):
                self.new_run()
                self.run_arc(server)
                job = next(iter(self.scheduler.job_dict['N2H4']['opt'].values()))
                job.job_status[0] = 'errored'
                self.scheduler.troubleshoot_opt_jobs('N2H4')
                self.assertEqual(self.queue.copies(), [('102', job.job_name)])
                self.assertEqual(self.scheduler.running_jobs.get('N2H4'), [])
                self.assertEqual(self.saved_jobs(), [(None, 'submission_unknown')])


    def test_directed_scan_retry_keeps_its_folder_until_the_point_finishes(self):
        """
        A retried point stays unfinished, keeps its files, and is processed once after its energy arrives, which makes
        the energies relative. A profile function sees the call, so no method of the Scheduler or the job is replaced.
        """
        for server in ('local', 'server2'):
            with self.subTest(server=server):
                self.new_run()
                sched = self.run_arc(server)
                self.queue.plan['N2H4'] = [('crash', 1), ('good', 3)]
                torsions = [[2, 0, 1, 4]]
                rotor = {'pivots': [[1, 2]], 'torsion': torsions, 'scan': [[3, 1, 2, 5]],
                         'directed_scan_type': 'brute_force_sp', 'directed_scan': {}, 'number_of_running_jobs': 1,
                         'original_dihedrals': [], 'cont_indices': [], 'invalidation_reason': '', 'success': None,
                         'scan_path': '', 'trsh_methods': [], 'trsh_counter': 0, 'dimensions': 1, 'top': [[1, 3]],
                         'symmetry': None, 'max_e': None}
                sched.species_dict['N2H4'].rotors_dict = {0: rotor}
                sched.run_job(label='N2H4', xyz=sched.species_dict['N2H4'].get_xyz(),
                              level_of_theory=sched.scan_level, job_type='directed_scan', job_adapter='gaussian',
                              directed_scan_type='brute_force_sp', torsions=torsions, dihedrals=[0.0], rotor_index=0)
                point = next(iter(sched.job_dict['N2H4']['directed_scan'].values()))
                processed, retry_observations = [], []

                def check_queued_point():
                    self.assertEqual(sched.count_unfinished_scan_points('N2H4', 0), 1)
                    self.assertEqual(rotor['number_of_running_jobs'], 1)
                    self.assertEqual(processed, [])
                    self.assertEqual(rotor['directed_scan'], {})
                    self.assertTrue(os.path.isdir(point.local_path), 'running directed-scan point lost its folder')
                    if len(self.queue.accepted) == 3:
                        self.assertEqual(self.queue.copies(), [('103', point.job_name)])
                        retry_observations.append(point.job_id)

                def observe_processing(frame, event, arg):
                    if event == 'call' and frame.f_code is Scheduler.process_directed_scans.__code__:
                        processed.append((sched.count_unfinished_scan_points('N2H4', 0),
                                          rotor['directed_scan'][('0.00',)]['energy']))

                self.on_pass = check_queued_point
                previous_profile = sys.getprofile()
                try:
                    sys.setprofile(observe_processing)
                    with self.assertLogs('arc', level='INFO'):
                        sched.schedule_jobs()
                finally:
                    sys.setprofile(previous_profile)
                self.assertEqual(retry_observations, ['103'] * 3)
                self.assertEqual(self.queue.history(), [('101', 1), ('102', 2), ('103', 2)])
                self.assertEqual(self.queue.cancelled, [('102', False)])
                self.assertEqual(point.job_status[1]['status'], 'done')
                self.assertFalse(os.path.exists(point.local_path))
                expected_energy = parse_e_elect(os.path.join(LOGS, 'N2H4_opt.out'))
                self.assertIsNotNone(expected_energy)
                self.assertEqual(processed, [(0, expected_energy)])
                self.assertEqual(float(rotor['directed_scan'][('0.00',)]['energy']), 0.0)
                self.assertEqual(sched.count_unfinished_scan_points('N2H4', 0), 0)
                self.assertEqual(rotor['number_of_running_jobs'], 0)
                self.assertTrue(os.path.isfile(rotor['scan_path']))
                self.assertEqual(self.queue.jobs, {})


class TestSecondConformerCrash(_FakeQueueTestCase):
    """The same conformer may fail twice without disappearing from troubleshooting."""

    def prepare_conformer(self, server, fates, kind='conf_opt', ts=False, software='gaussian'):
        """Run a failing conformer beside a healthy alternative with a higher-energy output."""
        if kind == 'conf_sp':
            sched = self.prepare_conformer(server, ['good'])
            self.finish_conformer()
        else:
            self.new_run()
            sched = self.run_arc(server)
        species = sched.species_dict['N2H4']
        xyz = parse_geometry(os.path.join(LOGS, 'N2H4_opt.out'))
        other = dict(xyz, coords=tuple(tuple(1.01 * x for x in atom) for atom in xyz['coords']))
        species.conformers, species.conformer_energies = [xyz, other], [None, -5.0]
        sched.output['N2H4']['convergence'] = None
        sched.output['N2H4']['conformers'] = ''
        sched.job_types['opt'] = False
        sched.ess_settings[software] = [server]
        if ts:
            species.is_ts = True
            species.ts_conf_spawned = True
            species.ts_guesses = [TSGuess(index=i, method='user guess', success=True, xyz=geo)
                                  for i, geo in enumerate(species.conformers)]
            for i, guess in enumerate(species.ts_guesses):
                guess.conformer_index = i
        self.queue.plan['N2H4'] = [(fate, 2) for fate in fates]
        self.queue.plan[f'{kind}_1'] = [('high', 1)] * 10
        self.first_submission = len(self.queue.accepted)
        sched.run_job(label='N2H4', xyz=xyz, job_type=kind, conformer=0, job_adapter=software,
                      level_of_theory=Level(method='wb97xd', basis='def2tzvp', software=software))
        sched.run_job(label='N2H4', xyz=other, job_type=kind, conformer=1, job_adapter='gaussian',
                      level_of_theory=sched.opt_level)
        return sched

    def conformer_history(self):
        """Normalize only conformer zero's submissions, excluding the setup and healthy conformer."""
        jobs = [job for job in self.queue.accepted[self.first_submission:]
                if job.name in ('conf_opt_0', 'conf_sp_0')]
        names = list(dict.fromkeys(job.server_name for job in jobs))
        return [names.index(job.server_name) + 1 for job in jobs]

    def finish_conformer(self):
        """Use the production main loop; retain its messages for assertions."""
        with self.assertLogs('arc', level='INFO') as logged:
            self.scheduler.schedule_jobs()
        self.log = [record.getMessage() for record in logged.records]

    def assert_lowest_read(self, ts=False):
        """The failed conformer's result, not the already completed alternative, wins."""
        species = self.scheduler.species_dict['N2H4']
        expected = parse_geometry(os.path.join(LOGS, 'N2H4_opt.out'))
        if ts:
            guess = next(guess for guess in species.ts_guesses if guess.conformer_index == 0)
            self.assertEqual(guess.energy, 0.0)
            self.assertTrue(almost_equal_coords(guess.opt_xyz, expected))
            self.assertEqual(species.chosen_ts, 0)
        else:
            self.assertEqual(species.conformer_energies[0], parse_e_elect(os.path.join(LOGS, 'N2H4_opt.out')))
            self.assertLess(species.conformer_energies[0], species.conformer_energies[1])
            self.assertFalse(almost_equal_coords(species.conformers[0], species.conformers[1]))
            self.assertTrue(almost_equal_coords(species.conformers[0], expected))
            self.assertEqual(species.most_stable_conformer, 0)
        self.assertTrue(almost_equal_coords(species.initial_xyz, expected))
        self.assertEqual(self.scheduler.output['N2H4']['errors'], '')
        self.assertEqual((self.scheduler.running_jobs, self.queue.jobs), ({}, {}))

    def test_two_crashes_read_the_lowest_conformer(self):
        for server in ('local', 'server2'):
            for kind in ('conf_opt', 'conf_sp'):
                with self.subTest(server=server, kind=kind):
                    self.prepare_conformer(server, ['crash', 'crash', 'good'], kind=kind)
                    self.finish_conformer()
                    self.assert_lowest_read()
                    self.assertEqual(self.conformer_history(), [1, 1, 2])

    def test_one_crash_reads_the_resend(self):
        for server in ('local', 'server2'):
            with self.subTest(server=server):
                self.prepare_conformer(server, ['crash', 'good'])
                self.finish_conformer()
                self.assert_lowest_read()
                self.assertEqual(self.conformer_history(), [1, 1])

    def test_restart_between_conformer_crashes(self):
        for server in ('local', 'server2'):
            for when in ('at once', 'at the next sleep'):
                with self.subTest(server=server, when=when):
                    self.prepare_conformer(server, ['crash', 'crash', 'good'])
                    self.kill_after(accepted=4, when=when)
                    with self.assertRaises(_Killed):
                        self.finish_conformer()
                    self.restart_arc(server)
                    self.assert_lowest_read()
                    self.assertEqual(self.conformer_history(), [1, 1, 2])

    def test_parked_conformer_resend_restarts_and_advances(self):
        for server in ('local', 'server2'):
            with self.subTest(server=server):
                self.prepare_conformer(server, ['crash', 'crash', 'good'])
                self.queue.lose_answer_of = 4
                self.finish_conformer()
                self.assertEqual(len(self.queue.accepted), 4)
                self.assertEqual(self.saved_jobs(), [(None, 'submission_unknown')])
                self.assertTrue(self.scheduler.stranded_jobs['N2H4'])
                self.assertIsNone(self.scheduler.species_dict['N2H4'].conformer_energies[0])
                self.restart_arc(server)
                self.assert_lowest_read()
                self.assertEqual(self.conformer_history(), [1, 1, 2])
                self.assertEqual(self.queue.most_copies_in_a_folder, 1)

    def test_ts_guess_optimization_advances_after_two_crashes(self):
        self.prepare_conformer('local', ['crash', 'crash', 'good'], ts=True)
        self.finish_conformer()
        self.assert_lowest_read(ts=True)
        self.assertEqual(self.conformer_history(), [1, 1, 2])

    def test_pbs_conformer_moves_directly_to_the_next_method(self):
        self.prepare_conformer('server3', ['crash', 'good'])
        self.finish_conformer()
        self.assert_lowest_read()
        self.assertEqual(self.conformer_history(), [1, 2])

    def test_a_conformer_that_always_crashes_ends_with_an_error(self):
        for server, expected in (('local', 3), ('server2', 3), ('server3', 2)):
            with self.subTest(server=server):
                self.prepare_conformer(server, ['crash'] * 20)
                self.finish_conformer()
                self.assertEqual(len(self.conformer_history()), expected)
                self.assertIsNone(self.scheduler.species_dict['N2H4'].conformer_energies[0])
                self.assertEqual(self.scheduler.species_dict['N2H4'].most_stable_conformer, 1)
                self.assertIn('Could not troubleshoot conf_opt', self.scheduler.output['N2H4']['errors'])
                self.assertEqual((self.scheduler.running_jobs, self.queue.jobs), ({}, {}))

    def test_pyscf_conformer_two_failures_leave_an_error(self):
        folders = []

        def fail(python, script, flag, folder):
            self.assertLess(len(folders), 2, 'PySCF must stop after its second failure')
            folders.append(folder)
            save_yaml_file(os.path.join(folder, 'output.yml'),
                           {'schema_version': 1, 'adapter': 'pyscf', 'success': False,
                            'error': f'RuntimeError: run {len(folders)} died'})
            return SimpleNamespace(returncode=0, stdout='', stderr='')

        with patch('arc.job.adapters.pyscf_adapter.run_in_conda_env', new=fail):
            self.prepare_conformer('local', [], software='pyscf')
            self.finish_conformer()
        self.assertEqual(len(folders), 2)
        self.assertEqual(len(set(folders)), 1)
        self.assertIsNone(self.scheduler.species_dict['N2H4'].conformer_energies[0])
        self.assertEqual(self.scheduler.species_dict['N2H4'].most_stable_conformer, 1)
        self.assertIn('Could not troubleshoot conf_opt', self.scheduler.output['N2H4']['errors'])


class TestInProcessRetry(_FakeQueueTestCase):
    """A PySCF job runs in ARC's own process. One that fails runs once more, and the second result is the one read."""

    def run_pyscf(self, cluster_soft, fates):
        """
        Optimize one species with PySCF on the local machine, and check that each planned run was used.
        The optimized geometry is not the one that the job starts from, so a test can see which of them was read.

        Args:
            cluster_soft (str): The queue software of the local machine, ``'local'`` if it has none.
            fates (tuple): Whether each run of PySCF ends well, in turn. A run past the end fails the test.
        """
        start = parse_geometry(os.path.join(LOGS, 'N2H4_opt.out'))
        self.optimized = dict(start, coords=tuple(tuple(1.01 * x for x in atom) for atom in start['coords']))
        folders = list()

        def run_in_conda_env(python, script, flag, folder):
            self.assertEqual((os.path.basename(script), flag), ('pyscf_script.py', '--yml_path'))
            self.assertTrue(os.path.isfile(os.path.join(folder, 'input.yml')))
            self.assertLess(len(folders), len(fates), 'PySCF ran more times than planned')
            good = fates[len(folders)]
            folders.append(folder)
            output = {'schema_version': 1, 'adapter': 'pyscf', 'success': good,
                      'error': None if good else f'RuntimeError: run {len(folders)} died'}
            if good:
                output.update(opt_xyz=self.optimized, sp=-293000.0)
            save_yaml_file(os.path.join(folder, 'output.yml'), output)
            return SimpleNamespace(returncode=0, stdout='', stderr='')

        local = dict(settings['servers']['local'], cluster_soft=cluster_soft)
        with patch.dict(settings['servers'], {'local': local}), \
                patch('arc.job.adapters.pyscf_adapter.run_in_conda_env', new=run_in_conda_env):
            self.run_arc('local', software='pyscf')
        self.assertEqual(len(folders), len(fates))
        self.assertEqual(len(set(folders)), 1)
        self.assertEqual((self.queue.accepted, self.scheduler.running_jobs), ([], {}))

    def assert_read(self):
        """The species converged at the geometry of the good run, with no error, and nothing was asked of the queue."""
        self.assert_converged()
        self.assertEqual(self.queue.cancelled, [])
        self.assertTrue(almost_equal_coords(self.scheduler.species_dict['N2H4'].final_xyz, self.optimized))
        self.assertEqual(self.scheduler.output['N2H4']['errors'], '')

    def assert_ended(self):
        """The species ended as not converged, with an ERROR in the log."""
        self.assert_failed()
        self.assertTrue([error for error in self.errors if 'Could not troubleshoot opt for N2H4' in error])

    def test_a_good_run_beside_a_queue(self):
        """The control: PySCF runs once."""
        self.run_pyscf('Slurm', (True,))
        self.assert_read()

    def test_a_failure_then_a_good_run_beside_a_queue(self):
        """The good second run is read."""
        self.run_pyscf('Slurm', (False, True))
        self.assert_read()

    def test_two_failures_beside_a_queue(self):
        """There is no third run."""
        self.run_pyscf('Slurm', (False, False))
        self.assert_ended()

    def test_a_good_run_without_a_queue(self):
        """The control: PySCF runs once."""
        self.run_pyscf('local', (True,))
        self.assert_read()

    def test_a_failure_then_a_good_run_without_a_queue(self):
        """The failure does not stop ARC, and the good second run is read."""
        self.run_pyscf('local', (False, True))
        self.assert_read()

    def test_two_failures_without_a_queue(self):
        """The failures end the species, not ARC, and the job has the error of the second run."""
        self.run_pyscf('local', (False, False))
        self.assert_ended()
        job, = self.scheduler.job_dict['N2H4']['opt'].values()
        self.assertEqual(job.job_status[1]['error'], 'RuntimeError: run 2 died')


class TestKilledDuringASubmission(_FakeQueueTestCase):
    """
    ARC is killed right after the queue accepts a job, and starts again from the restart.yml that it saved just before
    that submission. The restart must do all the work that a run with no kill does.
    """

    def start(self, server, species, kill_at=None, plan=None, on_pass=None, others=(), **kwargs):
        """
        Run ARC on one species, and on others if given, from a restart.yml that holds only the species.

        Args:
            server (str): The server.
            species (ARCSpecies): The species.
            kill_at (int, optional): The number of the accepted job at which ARC is killed. ``None`` runs to the end.
            plan (dict, optional): The fates of the submissions (see ``_Queue``).
            on_pass (Callable, optional): What to do at each sleep of the main loop.
            others (tuple, optional): More species of the run.
        """
        self.new_run(plan=plan)
        self.on_pass = on_pass
        save_yaml_file(os.path.join(self.project_directory, 'restart.yml'),
                       {'species': [spc.as_dict() for spc in (species, *others)]})
        if kill_at is not None:
            self.kill_after(accepted=kill_at, when='at once')
        self.run_arc(server, restart=True, expect=_Killed if kill_at is not None else None, **kwargs)

    def scan(self, server, killed_at_point=None, label='N2H4', scan_types=('brute_force_sp',), pivots='all',
             before_restart=lambda: None, also=('rotors',), at_its_end=False, **kwargs):
        """
        Optimize a species, then scan its one rotor, by brute force if not told otherwise. Every job ends well.

        Args:
            server (str): The server.
            killed_at_point (int, optional): The scan point at whose submission ARC is killed. ARC then starts again.
            label (str, optional): The species.
            scan_types (tuple, optional): The types of the directed scans of the rotor.
            pivots (str | list, optional): The rotors to scan: ``'all'`` one by one, or ``['all']`` together.
            before_restart (Callable, optional): What to do between the kill and the restart.
            also (tuple, optional): The job types enabled beside the optimization.
            at_its_end (bool, optional): Whether the kill comes later: the point has ended and left the list of running
                                         jobs, ARC has not read its result, and the next point is not submitted.

        Returns:
            list: The number of points that the processed scan holds, at each call of ``process_directed_scans()``.
        """
        points = list()

        def observe_processing(frame, event, arg):
            if event == 'call' and frame.f_code is Scheduler.process_directed_scans.__code__:
                species = frame.f_locals['self'].species_dict[frame.f_locals['label']]
                points.append(len(species.rotors_dict[frame.f_locals['rotor_index']]['directed_scan']))
            if event == 'call' and frame.f_code is Scheduler.check_directed_scan_job.__code__ and at_its_end \
                    and len(self.queue.accepted) == 1 + killed_at_point:
                raise _Killed

        species = ARCSpecies(label=label, smiles=SMILES[label], directed_rotors={key: [pivots] for key in scan_types},
                             xyz=parse_geometry(os.path.join(LOGS, f'{label}_opt.out')))
        previous_profile = sys.getprofile()
        sys.setprofile(observe_processing)
        try:
            self.start(server, species, kill_at=killed_at_point and 1 + killed_at_point + at_its_end, also=also,
                       **kwargs)
            if killed_at_point is not None:
                self.assertEqual(points, [])
                self.assertEqual(self.queue.accepted[-1].name.rsplit('_', 1)[0], 'directed_scan')
                before_restart()
                sys.setprofile(observe_processing)
                self.restart_arc(server, also=also)
        finally:
            sys.setprofile(previous_profile)
        self.assert_converged(label)
        self.assertEqual((self.scheduler.running_jobs, self.queue.jobs), ({}, {}))
        return points

    def scan_submissions(self):
        """The number of scan points that the queue accepted."""
        return len([job for job in self.queue.accepted if job.name.startswith('directed_scan')])

    def test_a_directed_scan_with_no_kill_has_all_its_points(self):
        """The control: one job per angle, and the scan is processed once, with every angle of its jobs."""
        for server in ('local', 'server2'):
            with self.subTest(server=server):
                points = self.scan(server)
                jobs = self.scheduler.job_dict['N2H4']['directed_scan'].values()
                self.assertEqual(points, [len({f'{job.dihedrals[0]:.2f}' for job in jobs})])
                self.assertEqual(self.scan_submissions(), 360 / settings['rotor_scan_resolution'] + 1)
                self.assertGreater(points[0], 2)

    def assert_scan_is_whole(self, killed_at_point, submissions=45, **kwargs):
        """A scan that a kill interrupts holds as many points as one with no kill, on the local machine and by SSH."""
        for server in ('local', 'server2'):
            with self.subTest(server=server):
                whole = self.scan(server, **kwargs)
                points = self.scan(server, killed_at_point=killed_at_point, **kwargs)
                self.assertEqual(points, whole, f'points processed, after {self.scan_submissions()} submissions')
                self.assertEqual(self.scan_submissions(), submissions)

    def test_a_directed_scan_killed_at_its_first_point_has_all_its_points(self):
        self.assert_scan_is_whole(killed_at_point=1)

    def test_a_directed_scan_killed_at_its_second_point_has_all_its_points(self):
        self.assert_scan_is_whole(killed_at_point=2)

    def test_a_diagonal_scan_has_all_its_points(self):
        points = self.scan('local', scan_types=('brute_force_sp_diagonal',))
        self.assertEqual((points, self.scan_submissions()), ([45], 46))

    def test_two_scans_of_one_torsion_have_their_own_points(self):
        points = self.scan('local', scan_types=('brute_force_sp', 'brute_force_opt'))
        self.assertEqual((points, self.scan_submissions()), ([45, 45], 92))

    def test_a_diagonal_scan_killed_at_its_second_point_has_all_its_points(self):
        self.assert_scan_is_whole(killed_at_point=2, scan_types=('brute_force_sp_diagonal',))

    @contextlib.contextmanager
    def two_torsions(self):
        """Scan two torsions, four angles for each, the first one twice. ``self.plot`` stands in for the 2D plot."""
        shutil.copyfile(os.path.join(ARC_TESTING_PATH, 'opt', 'nC3H7.out'), os.path.join(self.root, 'nC3H7_opt.out'))
        with patch.dict(globals(), LOGS=self.root), patch('arc.scheduler.rotor_scan_resolution', 120), \
                patch('arc.scheduler.plotter.plot_2d_rotor_scan') as self.plot:
            yield {'label': 'nC3H7', 'pivots': ['all']}

    def test_a_scan_of_two_torsions_killed_at_its_third_point_has_all_its_combinations(self):
        with self.two_torsions() as torsions:
            self.assert_scan_is_whole(killed_at_point=3, submissions=11, **torsions)
            whole = self.scan('local', **torsions)
        self.assertEqual((whole, self.scan_submissions(), self.plot.called), ([9], 16, True))

    def test_a_diagonal_scan_of_two_torsions_is_not_plotted_as_a_grid(self):
        with self.two_torsions() as torsions:
            points = self.scan('local', scan_types=('brute_force_sp_diagonal',), **torsions)
        self.assertEqual((points, self.scan_submissions(), self.plot.called), ([3], 4, False))

    def test_a_restart_knows_an_angle_in_any_notation(self):
        """One saved angle is a full turn away from the angle of the scan, and the other differs by the rounding."""
        def rewrite_angles():
            path = os.path.join(self.project_directory, 'restart.yml')
            restart = read_yaml_file(path)
            for job, shift in zip(restart['running_jobs']['N2H4'], (360, 0.01), strict=True):
                job['dihedrals'] = [angle + shift for angle in job['dihedrals']]
            save_yaml_file(path, restart)

        self.assertEqual(self.scan('local', killed_at_point=2, before_restart=rewrite_angles), [45])
        self.assertEqual(self.scan_submissions(), 45)

    def scan_with_results(self, act=lambda: None, opt=('good', 'good'), results=3, freq=('imaginary', 2), **kwargs):
        """
        Scan N2H4, and do something once, when the first points have a result. The other points take longer.
        A frequency job, if enabled, ends then too, with an imaginary frequency.

        Args:
            act (Callable, optional): What to do.
            opt (tuple, optional): The results of the optimizations (see ``_Queue``).
            results (int, optional): The number of points that have a result then.
            freq (tuple, optional): The fate of the first frequency job (see ``_Queue``).

        Returns:
            list: The number of points that the scan holds, at each call of ``process_directed_scans()``.
        """
        def on_pass():
            rotors = self.scheduler.species_dict['N2H4'].rotors_dict
            if rotors and len(rotors[0]['directed_scan']) == results:
                self.on_pass = None
                act()

        plan = {'opt': [(result, 1) for result in opt], 'freq': [freq],
                'directed_scan': [('good', 1)] * results + [('good', 9)] * 43}
        return self.scan('local', plan=plan, on_pass=on_pass, **kwargs)

    def test_a_restart_submits_no_point_that_has_a_result(self):
        def kill():
            self.scheduler.save_restart_dict(force=True)
            raise _Killed

        self.assertEqual((self.scan_with_results(kill, killed_at_point=47), self.scan_submissions()), ([45], 46))

    def change_conformer(self, point=6):
        """Take the geometry of one scan point as the new conformer, as the troubleshooting of a scan does."""
        job = list(self.scheduler.job_dict['N2H4']['directed_scan'].values())[point - 1]
        self.assertTrue(self.scheduler.troubleshoot_scan_job(job, methods={'change conformer': job.xyz})[0])

    def test_a_restart_after_a_change_of_conformer_takes_no_result_of_the_old_one(self):
        """The change deletes the 43 jobs. ARC is killed at the first point of the new scan, with the same angles."""
        def check():
            species = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))['species'][0]
            self.assertEqual([rotor['directed_scan'] for rotor in species['rotors_dict'].values()], [{}])

        points = self.scan_with_results(self.change_conformer, killed_at_point=48, before_restart=check)
        self.assertEqual((points, self.scan_submissions()), ([45], 46 + 45))

    def assert_only_new_points(self, points, old_jobs=46, new_jobs=46, cancelled=43, processed=(45,)):
        """The jobs of an old scan come first, and the rotor holds the angles of the jobs after them only."""
        jobs = list(self.scheduler.job_dict['N2H4']['directed_scan'].values())
        old, new = ({(f'{job.dihedrals[0]:.2f}',) for job in part} for part in (jobs[:old_jobs], jobs[old_jobs:]))
        self.assertEqual((len(jobs), len(self.queue.cancelled), old & new, tuple(points)),
                         (old_jobs + new_jobs, cancelled, set(), processed))
        self.assertEqual(set(self.scheduler.species_dict['N2H4'].rotors_dict[0]['directed_scan']), new)

    def test_a_scan_after_a_change_of_conformer_holds_only_its_own_points(self):
        self.assert_only_new_points(self.scan_with_results(self.change_conformer, opt=('good', 'turned')))

    def test_a_scan_after_an_imaginary_frequency_holds_only_its_own_points(self):
        """ARC gives up the scan, optimizes two perturbed conformers and then the better one, and scans that one."""
        self.assert_only_new_points(self.scan_with_results(opt=('good', 'turned'), also=('rotors', 'freq')))
        self.assertTrue(self.logged('Species N2H4 has 1 imaginary frequencies'))

    def continuous(self):
        """Give the arguments for a scan by optimizations that ARC submits one after the other, at three angles."""
        patcher = patch('arc.scheduler.rotor_scan_resolution', 120)
        patcher.start()
        self.addCleanup(patcher.stop)
        return {'scan_types': ('cont_opt',)}

    def test_a_continuous_scan_with_no_kill_has_all_its_points(self):
        """The control: one job per angle, and the scan is processed once."""
        continuous = self.continuous()
        for server in ('local', 'server2'):
            with self.subTest(server=server):
                points = self.scan(server, **continuous)
                self.assert_only_new_points(points, old_jobs=0, new_jobs=3, cancelled=0, processed=(3,))

    def test_a_continuous_scan_after_a_change_of_conformer_holds_only_its_own_points(self):
        """The conformer changes when the first point has a result and the second one is in the queue."""
        points = self.scan_with_results(lambda: self.change_conformer(point=2), opt=('good', 'turned'), results=1,
                                        **self.continuous())
        self.assert_only_new_points(points, old_jobs=2, new_jobs=3, cancelled=1, processed=(3,))

    def test_a_continuous_scan_after_an_imaginary_frequency_holds_only_its_own_points(self):
        """The frequency job ends when the first point has a result and the second one is in the queue."""
        points = self.scan_with_results(opt=('good', 'turned'), results=1, also=('rotors', 'freq'),
                                        **self.continuous())
        self.assertTrue(self.logged('Species N2H4 has 1 imaginary frequencies'))
        self.assert_only_new_points(points, old_jobs=2, new_jobs=3, cancelled=1, processed=(3,))

    def test_a_whole_continuous_scan_is_run_again_after_a_change_of_conformer(self):
        """The first scan is processed, and a long frequency job keeps the species open until the conformer changes."""
        points = self.scan_with_results(lambda: self.change_conformer(point=2), opt=('good', 'turned'),
                                        freq=('good', 30), also=('rotors', 'freq'), **self.continuous())
        self.assert_only_new_points(points, old_jobs=3, new_jobs=3, cancelled=1, processed=(3, 3))

    def test_a_continuous_scan_killed_at_its_first_point_submits_each_point_once(self):
        self.assert_scan_is_whole(killed_at_point=1, submissions=3, **self.continuous())

    def test_a_continuous_scan_killed_at_its_second_point_submits_each_point_once(self):
        self.assert_scan_is_whole(killed_at_point=2, submissions=3, **self.continuous())

    def test_a_continuous_scan_killed_between_two_points_begins_again(self):
        """No job is left, and the result of the first point is lost: the restart runs all three points."""
        points = self.scan('local', killed_at_point=1, at_its_end=True, **self.continuous())
        self.assertEqual((points, self.scan_submissions()), ([3], 1 + 3))

    def assert_species_is_not_turned(self, **kwargs):
        """The restart file has one initial geometry at the first point, which is not turned, and at the second one."""
        geometries = list()

        def read_geometry():
            species = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))['species'][0]
            geometries.append(str_to_xyz(species['initial_xyz']))

        for point in (1, 2):
            self.scan('local', killed_at_point=point, before_restart=read_geometry, **kwargs)
        self.assertTrue(almost_equal_coords(*geometries), 'the second point turned the species')

    def test_a_continuous_scan_keeps_the_geometry_of_the_species(self):
        self.assert_species_is_not_turned(**self.continuous())

    def test_a_continuous_diagonal_scan_keeps_the_geometry_of_the_species(self):
        with self.two_torsions() as torsions:
            self.assert_species_is_not_turned(scan_types=('cont_opt_diagonal',), **torsions)

    def test_a_brute_force_scan_keeps_the_geometry_of_the_species(self):
        self.assert_species_is_not_turned()

    def test_a_diagonal_brute_force_scan_keeps_the_geometry_of_the_species(self):
        with self.two_torsions() as torsions:
            self.assert_species_is_not_turned(scan_types=('brute_force_sp_diagonal',), **torsions)

    def scan_two_rotors_after_a_lost_point(self):
        """
        Scan the two rotors of a given geometry one by one, with no optimization. ARC is killed at the last point of the
        first rotor, and the restart file lacks the second point, so the restart sends it, then the second rotor.

        Returns:
            tuple: The angle of the second point, and the angles of the first torsion in the given geometry, in the job
                   of the second point, and in the first job of the second rotor.
        """
        with self.two_torsions():
            given = parse_geometry(os.path.join(LOGS, 'nC3H7_opt.out'))
            species = ARCSpecies(label='nC3H7', smiles=SMILES['nC3H7'], directed_rotors={'brute_force_sp': ['all']},
                                 xyz=given)
            self.start('local', species, kill_at=4, kind='rotors')
            path = os.path.join(self.project_directory, 'restart.yml')
            restart = read_yaml_file(path)
            lost = restart['running_jobs']['nC3H7'].pop(1)
            save_yaml_file(path, restart)
            self.restart_arc('local', kind='rotors')
        jobs = list(self.scheduler.job_dict['nC3H7']['directed_scan'].values())
        self.assertEqual(([job.rotor_index for job in jobs], self.scan_submissions()), ([0] * 4 + [1] * 4, 4 + 1 + 4))
        return lost['dihedrals'][0], *(calculate_dihedral_angle(coords=xyz, torsion=jobs[0].torsions[0])
                                       for xyz in (given, jobs[3].xyz, jobs[4].xyz))

    def test_the_next_rotor_is_scanned_at_the_given_geometry(self):
        _, given, _, next_rotor = self.scan_two_rotors_after_a_lost_point()
        self.assertAlmostEqual(signed_angular_diff(next_rotor, given), 0, delta=0.1)

    def test_a_point_that_a_restart_sends_again_has_its_own_angle(self):
        lost, given, sent_again, _ = self.scan_two_rotors_after_a_lost_point()
        self.assertAlmostEqual(signed_angular_diff(sent_again, lost), 0, delta=0.1)
        self.assertAlmostEqual(signed_angular_diff(sent_again, given), 120, delta=0.1)

    def test_a_continuous_scan_submits_the_geometry_of_each_angle(self):
        """The first job gets the optimized geometry, and each later job gets it turned to the angle of its point."""
        self.scan('local', **self.continuous())
        jobs = list(self.scheduler.job_dict['N2H4']['directed_scan'].values())
        geometry = parse_geometry(os.path.join(LOGS, 'N2H4_opt.out'))
        species = self.scheduler.species_dict['N2H4']
        for job in jobs:
            species.set_dihedral(scan=job.torsions[0], index=0, deg_abs=job.dihedrals[0], count=False, xyz=geometry,
                                 chk_rotor_list=False)
            wanted = geometry if job is jobs[0] else species.initial_xyz
            with self.subTest(angle=job.dihedrals[0]):
                self.assertTrue(almost_equal_coords(job.xyz, wanted, atol=0.01))
        self.assertEqual(len({round(job.dihedrals[0]) for job in jobs}), 3)

    def scan_beside_nh2(self, *fates):
        """
        Scan N2H4 at four angles, the first one twice, while the optimization of NH2 stays in the queue.

        Args:
            fates (tuple): The results of the first scan jobs (see ``_Queue``). A job with no log is sent once more.

        Returns:
            tuple: The number of points at each call of ``process_directed_scans()``, and what ARC reports of NH2.
        """
        nh2 = ARCSpecies(label='NH2', smiles=SMILES['NH2'], xyz=parse_geometry(os.path.join(LOGS, 'NH2_opt.out')))
        with patch('arc.scheduler.rotor_scan_resolution', 120):
            points = self.scan('local', others=(nh2,), plan={'directed_scan': [(result, 1) for result in fates],
                                                             'NH2': [('good', 12)]})
        self.assert_converged('NH2')
        output = self.scheduler.output['NH2']
        return points, (output['convergence'], output['job_types'], self.scheduler.species_dict['NH2'].final_xyz)

    def rotor_files(self):
        """The names of the files that ARC wrote for the scans of N2H4."""
        folder = os.path.join(self.project_directory, 'output', 'Species', 'N2H4', 'rotors')
        return sorted(os.listdir(folder)) if os.path.isdir(folder) else list()

    def test_a_directed_scan_with_no_result_fails_its_rotor_only(self):
        """Every point fails for good: the rotor has a reason, one error gives it, and NH2 ends as without the fault."""
        _, wanted = self.scan_beside_nh2()
        self.assertEqual(len(self.rotor_files()), 2)
        points, nh2 = self.scan_beside_nh2(*['none'] * 8)
        rotor = self.scheduler.species_dict['N2H4'].rotors_dict[0]
        reason = '0 of 4 points of the directed scan gave an energy'
        self.assertEqual((points, self.scan_submissions(), nh2), ([0], 8, wanted))
        self.assertEqual((rotor['success'], rotor['invalidation_reason'], rotor['scan_path']), (False, reason, ''))
        errors = [error for error in self.errors if 'N2H4' in error]
        self.assertEqual(len(errors), 1, errors)
        self.assertIn(reason, errors[0])
        self.assertIn(str(rotor['pivots']), errors[0])
        self.assertEqual(self.rotor_files(), [])

    def test_a_directed_scan_with_some_results_is_processed_with_them(self):
        """Two of the four points fail for good: the scan file holds the other two, and nothing counts the lost ones."""
        points, _ = self.scan_beside_nh2('none', 'none', 'good', 'good', 'none', 'none')
        rotor = self.scheduler.species_dict['N2H4'].rotors_dict[0]
        self.assertEqual((points, self.scan_submissions()), ([2], 6))
        self.assertEqual((rotor['success'], rotor['invalidation_reason']), (None, ''))
        self.assertEqual(set(read_yaml_file(rotor['scan_path'])['directed_scan']), set(rotor['directed_scan']))
        self.assertEqual([name.rsplit('.', 1)[1] for name in self.rotor_files()], ['png', 'yml'])

    def test_a_restart_does_not_repeat_a_directed_scan_with_no_result(self):
        self.scan_beside_nh2(*['none'] * 8)
        species = self.restart_arc('local', also=('rotors',)).species_dict['N2H4']
        self.assertEqual(self.scan_submissions(), 8)
        self.assertIs(self.scheduler.rotor_scans_pending_on_restart(species), False)

    def process(self, *scans):
        """
        Process scans about the bond of N2H4, with a point at each of three angles.

        Args:
            scans (tuple): Per scan, its type, its number of torsions, and the energies of its points.

        Returns:
            list: The rotor of each scan.
        """
        xyz = self.run_arc('local').species_dict['N2H4'].get_xyz()
        self.scheduler.species_dict['N2H4'].rotors_dict = rotors = {
            i: {'pivots': [[1, 2]], 'torsion': [[2, 0, 1, 4]] * torsions, 'scan': [[3, 1, 2, 5]] * torsions,
                'directed_scan_type': scan_type, 'original_dihedrals': [], 'success': None, 'invalidation_reason': '',
                'scan_path': '', 'directed_scan': {
                    (angle,) * torsions: {'energy': energy, 'xyz': xyz, 'is_isomorphic': True, 'trsh': []}
                    for angle, energy in zip(('-120.00', '0.00', '120.00'), energies, strict=True)}}
            for i, (scan_type, torsions, energies) in enumerate(scans)}
        with patch('arc.scheduler.rotor_scan_resolution', 120):
            for i in rotors:
                self.scheduler.process_directed_scans('N2H4', rotor_index=i)
        return list(rotors.values())

    def test_a_directed_scan_whose_jobs_give_no_energy_fails_its_rotor(self):
        """The jobs ended well, but no log has an energy. A good scan about the same bond is processed after them."""
        numbers = {('brute_force_sp', 1): 4, ('brute_force_sp', 2): 16, ('brute_force_sp_diagonal', 2): 4,
                   ('cont_opt', 1): 3, ('cont_opt', 2): 12, ('cont_opt_diagonal', 2): 3}
        with self.assertLogs('arc', level='INFO') as logged:
            *failed, good = self.process(*[(*scan, [None] * 3) for scan in numbers],
                                         ('brute_force_opt', 1, [1.0, 5.0, 3.0]))
        reasons = [f'0 of {number} points of the directed scan gave an energy' for number in numbers.values()]
        self.assertEqual([(rotor['success'], rotor['invalidation_reason'], rotor['scan_path']) for rotor in failed],
                         [(False, reason, '') for reason in reasons])
        errors = [record.getMessage() for record in logged.records if record.levelno == logging.ERROR]
        self.assertEqual([reason in error for reason, error in zip(reasons, errors, strict=True)], [True] * 6)
        self.assertIsNone(good['success'])
        self.assertEqual(self.rotor_files(), ['[1, 2].png', '[[1, 2]]_brute_force_opt.yml'])

    def test_a_point_with_no_energy_is_a_gap_in_the_scan(self):
        rotor, = self.process(('brute_force_sp', 1, [1.0, None, 3.0]))
        points = read_yaml_file(rotor['scan_path'])['directed_scan']
        self.assertEqual({angle: point['energy'] for (angle,), point in points.items()},
                         {'-120.00': '0.00', '0.00': None, '120.00': '2.00'})
        self.assertEqual((rotor['success'], self.rotor_files()),
                         (None, ['[1, 2].png', '[[1, 2]]_brute_force_sp.yml']))

    def test_a_scan_of_two_torsions_with_too_few_points_has_no_figure(self):
        """Only three points are there: one warning says why there is no figure, and ARC processes the next scan."""
        with self.assertLogs('arc', level='INFO') as logged:
            rotors = self.process(('brute_force_sp', 2, [1.0, 5.0, 3.0]), ('brute_force_opt', 1, [1.0, 5.0, 3.0]))
        warnings = [record.getMessage() for record in logged.records if record.levelno == logging.WARNING]
        self.assertEqual(len(warnings), 1, warnings)
        for text in ('N2H4', '[[1, 2]]', 'is missing too many points'):
            self.assertIn(text, warnings[0])
        self.assertEqual([rotor['success'] for rotor in rotors], [None, None])
        self.assertEqual(self.rotor_files(),
                         ['[1, 2].png', '[[1, 2]]_brute_force_opt.yml', '[[1, 2]]_brute_force_sp.yml'])

    @staticmethod
    def fates(letters):
        """Give the fates of scan jobs: G is a good job, N one with no log, H one of a high energy, C a crashed one."""
        return [({'G': 'good', 'N': 'none', 'H': 'high', 'C': 'crash'}[letter], 1) for letter in letters]

    def scan_with_fates(self, letters, scan_types=('cont_opt',), resolution=120, plan=None, **kwargs):
        """
        Scan N2H4 with a given fate of each scan job.

        Args:
            letters (str): The fates of the first scan jobs (see ``fates()``). The later ones end well.
            scan_types (tuple, optional): The types of the directed scans of the rotor.
            resolution (int, optional): The angle between two points.
            plan (dict, optional): The fates of the other jobs (see ``_Queue``).

        Returns:
            list: The number of points that the processed scan holds, at each call of ``process_directed_scans()``.
        """
        plan = {'directed_scan': self.fates(letters), **(plan or dict())}
        with patch('arc.scheduler.rotor_scan_resolution', resolution):
            return self.scan('local', scan_types=scan_types, plan=plan, **kwargs)

    def rotor(self, index=0):
        """The rotor of N2H4 with a given index, as the run left it."""
        return self.scheduler.species_dict['N2H4'].rotors_dict[index]

    def scan_jobs(self):
        """The scan jobs of N2H4 that ARC made, in turn."""
        return list(self.scheduler.job_dict['N2H4']['directed_scan'].values())

    def test_a_continuous_scan_goes_on_without_a_failed_point_and_a_restart_does_not_repeat_it(self):
        points = self.scan_with_fates('GGGNNGG', resolution=60)
        errors = [error for error in self.errors if 'without this point' in error]
        with self.subTest('the scan'):
            self.assertEqual((points, self.scan_submissions(), len(self.rotor_files())), ([5], 7, 2))
        with self.subTest('the error'):
            self.assertEqual(len(errors), 1, self.errors)
            for text in ('N2H4', '[[1, 2]]', '150.27'):
                self.assertIn(text, errors[0])
        for restart in (1, 2):
            with self.subTest(restart=restart), patch('arc.scheduler.rotor_scan_resolution', 60):
                self.queue.plan['directed_scan'] = self.fates('GGGNN')
                self.restart_arc('local', also=('rotors',))
                self.assertEqual((self.scan_submissions(), len(self.rotor()['directed_scan'])), (7, 5))

    def test_a_continuous_scan_ends_with_the_points_it_has(self):
        """Each point that fails for good has one error. A scan with no point fails its rotor with a reason."""
        for letters, submissions, points, failed in (('N' * 20, 6, 0, 3), ('NNGG', 4, 2, 1), ('GGNN', 4, 2, 1),
                                                     ('G' + 'C' * 20, 7, 1, 2)):
            with self.subTest(fates=letters):
                processed = self.scan_with_fates(letters)
                errors = [error for error in self.errors if 'without this point' in error]
                self.assertEqual((processed, self.scan_submissions(), len(errors)), ([points], submissions, failed))
                reason = '' if points else '0 of 3 points of the directed scan gave an energy'
                self.assertEqual(self.rotor()['invalidation_reason'], reason)

    def test_each_input_of_a_restarted_opt_scan_optimizes_at_the_angle_of_its_point(self):
        """
        ARC is killed when the second point is in the queue. The point that ends with no result is sent again, so its
        angle stands twice. Each input is read when it is submitted, as ARC deletes the folder of a finished point.
        """
        submit, inputs = _Queue.submit, list()

        def read_input(queue, folder, script_name):
            if os.path.basename(folder).startswith('directed_scan'):
                with open(os.path.join(folder, 'input.gjf')) as f:
                    inputs.append(f.read())
            return submit(queue, folder, script_name)

        for scan_type, angles in (('brute_force_opt', (330.27, 90.27, 210.27, 90.27)),
                                  ('cont_opt', (330.27, 90.27, 90.27, 210.27))):
            inputs.clear()
            with self.subTest(scan_type=scan_type), patch.object(_Queue, 'submit', new=read_input):
                points = self.scan_with_fates('GNGG', scan_types=(scan_type,), killed_at_point=2)
                self.assertEqual((points, len(inputs)), ([3], 4))
                for text, angle in zip(inputs, angles, strict=True):
                    self.assertIn('opt=(', text)
                    self.assertEqual(re.findall(r'^D .*$', text, re.MULTILINE), ['D 3 1 2 4 F'])
                    atoms = re.findall(r'^[A-Z][a-z]?(?: +-?\d+\.\d+){3}$', text, re.MULTILINE)
                    dihedral = calculate_dihedral_angle(str_to_xyz('\n'.join(atoms)), torsion=[3, 1, 2, 4], index=1)
                    self.assertAlmostEqual(signed_angular_diff(dihedral, angle), 0, delta=0.1)

    def test_the_point_after_a_failed_one_starts_from_the_input_geometry_of_the_failed_one(self):
        """The first point gives an expanded geometry, which the failed second point and the third one start from."""
        self.scan_with_fates('HNNG')
        n_n = [calculate_distance(coords=job.xyz, atoms=[0, 1]) for job in self.scan_jobs()]
        self.assertEqual(len(n_n), 4)
        self.assertAlmostEqual(n_n[3], n_n[1], places=4)
        self.assertGreater(n_n[3], n_n[0] + 0.01)

    def test_two_scans_of_one_bond_have_their_own_jobs_results_and_files(self):
        points = self.scan_with_fates('GGGGGHG', scan_types=('brute_force_sp', 'cont_opt'))
        self.assertEqual((points, self.scan_submissions()), ([3, 3], 7))
        for index, (scan_type, wanted) in enumerate((('brute_force_sp', dict()), ('cont_opt', {'90.27': '262.55'}))):
            with self.subTest(scan_type=scan_type):
                rotor = self.rotor(index)
                self.assertEqual(os.path.basename(rotor['scan_path']), f'[[1, 2]]_{scan_type}.yml')
                in_file = {key: point['energy'] for (key,), point in
                           read_yaml_file(rotor['scan_path'])['directed_scan'].items()}
                self.assertEqual(len(in_file), 3)
                self.assertEqual({key: energy for key, energy in in_file.items() if energy != '0.00'}, wanted)
                self.assertEqual({key: f'{point["energy"]:.2f}' for (key,), point in rotor['directed_scan'].items()},
                                 in_file)

    def test_a_scan_by_the_ess_leaves_the_file_of_another_scan_of_its_bond(self):
        self.scan_with_fates('GGGG', scan_types=('ess', 'brute_force_sp'))
        by_type = {rotor['directed_scan_type']: rotor['scan_path'] for rotor in (self.rotor(0), self.rotor(1))}
        self.assertEqual(os.path.basename(by_type['brute_force_sp']), '[[1, 2]]_brute_force_sp.yml')
        self.assertNotEqual(by_type['ess'], by_type['brute_force_sp'])

    def test_a_failed_scan_is_run_again_at_the_geometry_after_an_imaginary_frequency(self):
        """No point of the first scan has a result, and its reason goes with the old geometry."""
        points = self.scan_with_fates('N' * 8, scan_types=('brute_force_sp',), also=('rotors', 'freq'),
                                      plan={'opt': [('good', 1), ('turned', 1)], 'freq': [('imaginary', 6)]})
        self.assertEqual((self.rotor()['success'], self.rotor()['invalidation_reason']), (None, ''))
        self.assert_only_new_points(points, old_jobs=8, new_jobs=4, cancelled=0, processed=(0, 3))

    def test_a_whole_scan_is_run_again_at_the_geometry_after_an_imaginary_frequency(self):
        for scan_type, jobs in (('cont_opt', 3), ('brute_force_opt', 4), ('brute_force_sp', 4)):
            with self.subTest(scan_type=scan_type):
                points = self.scan_with_fates('', scan_types=(scan_type,), also=('rotors', 'freq'),
                                              plan={'opt': [('good', 1), ('turned', 1)], 'freq': [('imaginary', 9)]})
                self.assert_only_new_points(points, old_jobs=jobs, new_jobs=jobs, cancelled=0, processed=(3, 3))

    def test_an_ordinary_scan_is_run_again_at_the_geometry_after_an_imaginary_frequency(self):
        species = ARCSpecies(label='N2H4', smiles='NN', xyz=parse_geometry(os.path.join(LOGS, 'N2H4_opt.out')))
        self.start('local', species, also=('rotors', 'freq'),
                   plan={'opt': [('good', 1), ('turned', 1)], 'freq': [('imaginary', 9)]})
        self.assertEqual(len([job for job in self.queue.accepted if job.name.startswith('scan_')]), 2)

    def scan_ts(self, scan_type, letters):
        """
        Optimize a TS from its one guess, which is chosen, and scan its rotor. The guess stays.

        Args:
            scan_type (str): The type of the directed scan.
            letters (str): The fates of the first scan jobs (see ``fates()``).

        Returns:
            list: The warnings that name the guess.
        """
        xyz = parse_geometry(os.path.join(LOGS, 'N2H4_opt.out'))
        ts = ARCSpecies(label='N2H4', is_ts=True, smiles='NN', xyz=xyz, directed_rotors={scan_type: ['all']})
        guess, = ts.ts_guesses
        guess.opt_xyz, guess.energy, guess.index = xyz, 0.0, 0
        ts.chosen_ts, ts.chosen_ts_list, ts.ts_guesses_exhausted, ts.final_xyz = 0, [0], False, xyz
        with patch('arc.scheduler.rotor_scan_resolution', 120):
            self.start('local', ts, plan={'directed_scan': self.fates(letters)}, also=('rotors',))
        ts = self.scheduler.species_dict['N2H4']
        self.assertEqual((ts.chosen_ts, ts.ts_guesses_exhausted), (0, False))
        return [warning for warning in self.warnings if 'without this point, and the TS guess stays' in warning]

    def test_a_ts_whose_scan_has_no_result_keeps_its_guess(self):
        """Each of the four points has one warning, and the rotor has the reason of a scan with no result."""
        self.assertEqual(len(self.scan_ts('brute_force_sp', 'C' * 40)), 4)
        self.assertIs(self.rotor()['success'], False)
        self.assertEqual(self.rotor()['invalidation_reason'], '0 of 4 points of the directed scan gave an energy')

    def test_a_ts_keeps_its_guess_and_its_scan_without_a_failed_point(self):
        self.assertEqual(len(self.scan_ts('cont_opt', 'GCCCCCG')), 1)
        self.assertEqual((len(self.rotor()['directed_scan']), self.scan_submissions()), (2, 7))
        self.assertTrue(os.path.isfile(self.rotor()['scan_path']))
        self.assert_converged()

    def scan_with_an_unreadable_point(self, number, *names):
        """
        Scan N2H4 by single points, where some of ARC's parsers find nothing in the log of one scan job.

        Args:
            number (int): The number of the scan job.
            names (tuple): The names of the parsers.

        Returns:
            dict: The point of this job.
        """
        def blind(parse):
            def parse_other_jobs(log_file_path, *args, **kwargs):
                jobs = [job.name for job in self.queue.accepted if job.name.startswith('directed_scan')]
                if os.path.basename(os.path.dirname(log_file_path)) in jobs[number - 1:number]:
                    return None
                return parse(log_file_path, *args, **kwargs)
            return parse_other_jobs

        with contextlib.ExitStack() as patches:
            for name, parse in (('parse_e_elect', parse_e_elect), ('parse_geometry', parse_geometry)):
                if name in names:
                    patches.enter_context(patch(f'arc.scheduler.parser.{name}', new=blind(parse)))
            self.scan_with_fates('', scan_types=('brute_force_sp',))
        self.angle = f'{self.scan_jobs()[number - 1].dihedrals[0]:.2f}'
        return self.rotor()['directed_scan'][(self.angle,)]

    def test_a_restart_loads_a_scan_point_with_no_geometry(self):
        point = self.scan_with_an_unreadable_point(2, 'parse_e_elect', 'parse_geometry')
        self.assertEqual((point['energy'], point['xyz']), (None, None))
        self.restart_arc('local', also=('rotors',))
        point = self.rotor()['directed_scan'][(self.angle,)]
        self.assertEqual((point['energy'], point['xyz'], self.scan_submissions()), (None, None, 4))

    def test_a_job_with_no_energy_does_not_replace_the_energy_of_its_angle(self):
        """The fourth job has the angle of the first one."""
        point = self.scan_with_an_unreadable_point(4, 'parse_e_elect')
        self.assertEqual((self.angle, point['energy']), ('-29.73', 0.0))

    def test_a_directed_scan_by_the_ess_whose_output_is_no_scan_fails_its_rotor(self):
        self.assertEqual(self.scan_with_fates('', scan_types=('ess',)), [])
        self.assertIs(self.rotor()['success'], False)
        self.assertIn('Could not read energies', self.rotor()['invalidation_reason'])

    def ts_guess_record(self, kill_at=None):
        """
        Optimize a TS from its one successful guess.

        Args:
            kill_at (int, optional): The number of the accepted job at which ARC is killed. ARC then starts again.

        Returns:
            tuple: The chosen method, the successful methods, and the path of the guess's log, as ARC recorded them.
        """
        self.guess_log = os.path.join(ARC_TESTING_PATH, 'neb', 'neb_res.out')
        ts = ARCSpecies(label='N2H4', is_ts=True, multiplicity=1, rxn_label='NH2 + NH2 <=> N2H4')
        ts.append_ts_guess(TSGuess(method='orca_neb', success=True, log_path=self.guess_log,
                                   xyz=parse_geometry(os.path.join(LOGS, 'N2H4_opt.out'))))
        ts.tsg_spawned = True
        self.start('local', ts, kill_at=kill_at)
        if kill_at is not None:
            self.restart_arc('local')
        self.assert_converged()
        ts = self.scheduler.species_dict['N2H4']
        return ts.chosen_ts_method, ts.successful_methods, self.scheduler.output['N2H4']['paths']['neb']

    def test_the_one_ts_guess_is_recorded_with_no_kill(self):
        """The control: ARC records the method and the log of the guess that it optimizes."""
        self.assertEqual(self.ts_guess_record(), ('orca_neb', ['orca_neb'], self.guess_log))

    def test_the_one_ts_guess_is_recorded_after_a_kill_at_its_optimization(self):
        """The restart finds the optimization in the queue, and still records the method and the log of the guess."""
        self.assertEqual(self.ts_guess_record(kill_at=1), ('orca_neb', ['orca_neb'], self.guess_log))

    def restart_on_a_rejected_rotor(self, directed_rotors=None, in_queue=True):
        """
        Kill ARC at the submission of a TS scan, and restart it with a check that rejects the rotor of the scan.
        The first run has no such check, like a project of an ARC version from before the check.

        Args:
            directed_rotors (dict, optional): The directed scans of the TS. ``None`` leaves the scan to Gaussian.
            in_queue (bool, optional): Whether the scan job is still in the queue at the restart.

        Returns:
            list: The warnings that the scan job may still run.
        """
        log = os.path.join(ARC_TESTING_PATH, 'composite', 'TS_butylene_intra_H_migration.out')
        shutil.copyfile(log, os.path.join(self.root, 'TS_opt.out'))
        ts = ARCSpecies(label='TS', is_ts=True, xyz=parse_geometry(log), directed_rotors=directed_rotors)
        ts.initial_xyz = parse_geometry(log)
        with patch.dict(globals(), LOGS=self.root):
            with patch.object(ARCSpecies, 'check_reactive_ring_rotors'):
                self.start('local', ts, kill_at=2, also=('rotors',))
            name = self.queue.accepted[1].name
            self.assertEqual(name.rsplit('_', 1)[0], 'directed_scan' if directed_rotors else 'scan')
            self.assertEqual(self.saved_jobs('TS'), [(None, 'submission_unknown')])
            if not in_queue:
                self.queue.jobs.clear()
            self.assertEqual(self.queue.copies('TS'), [('102', name)] if in_queue else [])
            self.restart_arc('local', also=('rotors',))
        self.assertIn('reactive ring', self.scheduler.species_dict['TS'].rotors_dict[0]['invalidation_reason'])
        self.assertEqual((self.scheduler.running_jobs, len(self.queue.accepted)), ({}, 2))
        return [text for text in self.warnings if name in text and re.search('may still (be )?run', text)]

    def test_a_scan_of_a_rejected_rotor_is_deleted_or_reported(self):
        """ARC looks for the scan in the queue before it drops it from its lists, and deletes the job."""
        warnings = self.restart_on_a_rejected_rotor()
        self.assertTrue(('102', True) in self.queue.cancelled or warnings, 'neither a delete nor a warning')
        self.assertEqual(self.queue.cancelled, [('102', True)])
        self.assertEqual(self.logged('that could not be read'), [], 'this queue answers')

    def test_a_directed_scan_of_a_rejected_rotor_is_deleted_or_reported(self):
        """ARC looks for the scan point in the queue before it drops it, and deletes the job or gives a warning."""
        warnings = self.restart_on_a_rejected_rotor(directed_rotors={'brute_force_sp': ['all']})
        self.assertTrue(('102', True) in self.queue.cancelled or warnings, 'neither a delete nor a warning')

    def test_a_scan_of_a_rejected_rotor_that_left_the_queue_is_dropped_in_silence(self):
        """Right: there is nothing to delete, and no warning says that the job may still run."""
        self.assertEqual((self.restart_on_a_rejected_rotor(in_queue=False), self.queue.cancelled), ([], []))


if __name__ == '__main__':
    unittest.main()
