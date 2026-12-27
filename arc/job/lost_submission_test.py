"""
This module contains unit tests of the arc.job.lost_submission module

The scheduler programs and their output are synthetic: small shell scripts that ARC's local submission runs through
the real ``execute_command()``.

``TestOpenPBSAnswers`` differs: it reads recorded answers of a real server.
"""

import logging
import os
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

import arc.job.local as local
from arc.common import ARC_TESTING_PATH
from arc.exceptions import QueueQueryError
from arc.imports import settings
from arc.job.lost_submission import DIALECTS, SUBMISSION_UNKNOWN, details_command, is_shown_name
from arc.job.lost_submission import FOLDER_MARKER, SubmissionLookup
from arc.job.queue_status import run_queue_query


REAL_SLEEP = time.sleep

HTCONDOR_STATUS = settings['check_status_command']['HTCondor']

SUBMIT = """#!/bin/sh
echo "$(basename "$0")" >> {state}/commands
answer=$(head -n 1 {state}/answers)
sed -i 1d {state}/answers
[ "$answer" = dropped ] && exit 0
name=$(sed -n 's/^#SBATCH -J //p; s/^#PBS -N //p; s/^#[$] -N //p; s/^+JobName *= *"\\(.*\\)"$/\\1/p' "$1")
id=$((101 + $(wc -l < {state}/submitted)))
echo "$id ${{name:-none}} $(pwd)" >> {state}/submitted
[ "$answer" = late ] && {{ echo "$id ${{name:-none}} $(pwd)" >> {state}/late; exit 0; }}
echo "$id ${{name:-none}} $(pwd)" >> {state}/queue
[ "$answer" = lost ] && exit 0
"""

STATUS = """#!/bin/sh
echo "$(basename "$0") $1" >> {state}/commands
[ -e {state}/dead ] && {{ echo 'Socket timed out' >&2; exit 1; }}
"""

FAMILIES = {
    'Slurm': {
        'submit': ('sbatch', 'echo "Submitted batch job $id"\n'),
        'status': {'squeue': """
echo '             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)'
awk '{{printf "%18s    normal %8.8s   tester  R       0:05      1 node01\\n", $1, $2}}' {state}/queue
""",
                   'scontrol': """
awk -v id="$3" 'BEGIN {{e = 1}} $1 ~ "^" id "(_|$)" {{e = 0
  print "JobId=" id " JobName=" $2 "\\n   UserId=tester(1) GroupId=users(1)\\n   JobState=RUNNING Reason=None"
  if ($3 != "-") print "   Command=" $3 "/submit.sl\\n   WorkDir=" $3
  print "   StdOut=/dev/null\\n"}} END {{exit e}}' {state}/queue
"""},
        'command': '{bin}/squeue -u $USER',
        'script': '#!/bin/bash -l\n#SBATCH -p normal\n#SBATCH -J {name}\n#SBATCH -N 1\n\tcd x\n',
        'array_row': '{id}_[2-5]',
    },
    'PBS': {
        'submit': ('qsub', 'echo "$id.pbs-server"\n'),
        'status': {'qstat': """
if [ "$1" = -f ]; then
  awk -v id="$2" 'BEGIN {{e = 1}} index($1, id) == 1 {{e = 0
    print "Job Id: " $1 ".pbs-server\\n    Job_Name = " $2 "\\n    job_state = R"
    v = "    Variable_List = PBS_O_HOME=/home/tester,PBS_O_LANG=C,PBS_O_SHELL=/bin/bash,"
    if ($3 != "-") v = v "PBS_O_WORKDIR=" $3 ","
    v = v "PBS_O_SYSTEM=Linux,PBS_O_QUEUE=main_q"
    while (length(v) > 78) {{print substr(v, 1, 78); v = "\\t" substr(v, 79)}}
    print v "\\n    comment = Job run on node01\\n"}} END {{exit e}}' {state}/queue
  exit
fi
[ -s {state}/queue ] || exit 0
printf '\\npbs-server: \\n%60s\\n' "Req'd  Req'd   Elap"
echo 'Job ID          Username Queue    Jobname    SessID NDS TSK Memory Time  S Time'
echo '--------------- -------- -------- ---------- ------ --- --- ------ ----- - -----'
awk '{{printf "%s.pbs-ser* tester   main_q   %-10.10s  12345   1   8   14gb 24:00 R 00:05\\n", $1, $2}}' {state}/queue
"""},
        'command': '. /dev/null; {bin}/qstat -u $USER',
        'script': '#!/bin/bash -l\n#PBS -N {name}\n#PBS -q main_q\n\tcd x\n',
        'array_row': '{id}[]',
    },
    'OGE': {
        'submit': ('qsub', 'echo "Your job $id (\\"$name\\") has been submitted"\n'),
        'status': {'qstat': """
[ "$SGE_ROOT" = /opt/sge ] || exit 1
if [ "$1" = -j ]; then
  awk -v id="$2" 'BEGIN {{e = 1}} $1 == id {{e = 0
    print "==============================\\njob_number:                 " $1
    if ($3 != "-") print "sge_o_workdir:              " $3
    print "job_name:                   " $2 "\\n"}} END {{exit e}}' {state}/queue
  exit
fi
[ -s {state}/queue ] || exit 0
echo 'job-ID  prior   name       user         state submit/start at     queue           slots ja-task-ID'
echo '------------------------------------------------------------------------------------------------'
awk '{{printf "%7s 0.45326 %-10.10s tester       r     10/26/2018 11:08:30 long@node18 8\\n", $1, $2}}' {state}/queue
"""},
        'command': 'export SGE_ROOT=/opt/sge; {bin}/qstat -u $USER',
        'script': '#!/bin/bash -l\n#$ -N {name}\n#$ -l long\n',
        'array_row': '{id}',
    },
    'HTCondor': {
        'submit': ('condor_submit', 'echo "Submitting job(s)."; echo "1 job(s) submitted to cluster $id."\n'),
        'status': {'condor_q': """
if [ "$1" != -cons ]; then
  [ "$2 $3 $4" = '-long -attributes Iwd,JobName' ] || exit 1
  awk -v id="$1" '$1 == id && $3 != "-" {{print "Iwd = \\"" $3 "\\""}}
                  $1 == id && $2 != "none" {{print "JobName = \\"" $2 "\\""}}' {state}/queue
  exit
fi
awk '{{n[$1]++; print $1 "." n[$1] - 1 " R 8 14000 " ($2 == "none" ? "undefined" : $2) " 5"}}' {state}/queue
"""},
        'command': '{bin}/' + HTCONDOR_STATUS,
        'script': 'Universe      = vanilla\n+JobName      = "{name}"\nqueue\n',
        'array_row': '{id}',
    },
}


class FakeScheduler(object):
    """
    The programs of one scheduler family in a temporary folder.

    The queue is a file with a ``<job ID> <name> <folder>`` line per job; the folder ``-`` is one the scheduler does
    not show. ``answers`` gives what happens to each submission, in turn: ``accepted`` (also once it is used up),
    ``lost`` (queued, no answer), ``late`` (queued only when ``show_late_jobs()`` is called, no answer), or
    ``dropped`` (not queued, no answer).

    Args:
        root (str): The temporary folder.
        cluster_soft (str): The cluster software.
        answers (tuple[str, ...], optional): What happens to each submission.
    """

    def __init__(self, root: str, cluster_soft: str, answers: tuple[str, ...] = ()):
        family = FAMILIES[cluster_soft]
        self.root, self.cluster_soft, self.family = root, cluster_soft, family
        bin_path = os.path.join(root, 'bin')
        os.makedirs(bin_path)
        for name in ('commands', 'submitted', 'queue', 'late'):
            self.write(name, '')
        self.write('answers', ''.join(f'{answer}\n' for answer in answers))
        submit_name, answer = family['submit']
        programs = {submit_name: SUBMIT.format(state=root) + answer}
        programs.update({name: STATUS.format(state=root) + body.format(state=root)
                         for name, body in family['status'].items()})
        for name, content in programs.items():
            self.write(os.path.join('bin', name), content)
            os.chmod(os.path.join(bin_path, name), 0o700)
        self.status_command = family['command'].replace('{bin}', bin_path)
        self.submit_command = os.path.join(bin_path, submit_name)

    def write(self, name: str, content: str):
        with open(os.path.join(self.root, name), 'w') as f:
            f.write(content)

    def lines(self, name: str) -> list[str]:
        with open(os.path.join(self.root, name)) as f:
            return f.read().splitlines()

    def add_job(self, job_id: str, name: str, folder: str):
        """Put a job in the queue that this test did not submit."""
        with open(os.path.join(self.root, 'queue'), 'a') as f:
            f.write(f'{job_id} {name} {folder}\n')

    def show_late_jobs(self):
        for line in self.lines('late'):
            self.add_job(*line.split())
        self.write('late', '')


class TestLostSubmission(unittest.TestCase):
    """A job whose submission gave no ID is looked for in the queue before it is submitted again."""

    def setUp(self):
        self.root = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.sleeps, self.on_sleep = list(), None
        patcher = patch('time.sleep', side_effect=self.sleep)
        patcher.start()
        self.addCleanup(patcher.stop)

    def sleep(self, seconds: float):
        """Record a wait of ARC's. The standard library polls a child process with waits below a second."""
        if seconds < 1:
            REAL_SLEEP(seconds)
            return
        self.sleeps.append(seconds)
        if self.on_sleep is not None:
            self.on_sleep()

    def scheduler(self, cluster_soft: str, answers: tuple[str, ...] = (), name: str | None = 'a12') -> FakeScheduler:
        """Install the programs of a scheduler, and write the submit script of one job in a new folder."""
        self.sleeps.clear()
        root = tempfile.mkdtemp(dir=self.root)
        scheduler = FakeScheduler(root=root, cluster_soft=cluster_soft, answers=answers)
        self.folder = os.path.join(root, 'conf_opt_0')
        os.makedirs(self.folder)
        script = ''.join(line for line in scheduler.family['script'].format(name=name).splitlines(keepends=True)
                         if name is not None or 'None' not in line)
        with open(os.path.join(self.folder, settings['submit_filenames'][cluster_soft]), 'w') as f:
            f.write(script)
        return scheduler

    def submit(self, scheduler: FakeScheduler, path: str | None = None, **kwargs) -> tuple[str | None, str | None]:
        """Submit the job through ARC's local submission."""
        cluster_soft = scheduler.cluster_soft
        with patch.dict(settings['servers'], {'local': {'cluster_soft': cluster_soft, 'un': 'tester'}}), \
                patch.dict(settings['check_status_command'], {cluster_soft: scheduler.status_command}), \
                patch.dict(settings['submit_command'], {cluster_soft: scheduler.submit_command}):
            return local.submit_job(path=path or self.folder, **kwargs)

    def test_a_job_whose_answer_was_lost_is_found_and_not_submitted_again(self):
        for cluster_soft in FAMILIES:
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft, answers=('lost',))
                with self.assertLogs('arc', level='INFO') as logged:
                    self.assertEqual(self.submit(scheduler), ('running', '101'))
                self.assertEqual(scheduler.lines('submitted'), [f'101 a12 {self.folder}'])
                self.assertEqual(self.sleeps, list())
                self.assertEqual(len(scheduler.lines('commands')), 3)
                self.assertEqual(len(logged.records), 1, logged.output)
                self.assertIn('101', logged.records[0].getMessage())
                self.assertIn('ARC had no job ID', logged.records[0].getMessage())
                self.assertNotIn('gave no job ID', logged.records[0].getMessage())

    def test_a_job_that_shows_only_at_the_second_look_is_found(self):
        for cluster_soft in FAMILIES:
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft, answers=('late',))
                self.on_sleep = scheduler.show_late_jobs
                self.assertEqual(self.submit(scheduler), ('running', '101'))
                self.assertEqual(self.sleeps, [10])
                self.assertEqual(len(scheduler.lines('submitted')), 1)

    def test_a_job_that_is_not_found_twice_is_submitted_again_once(self):
        """Neither the same name in another folder nor an older number in the same folder is the job."""
        for cluster_soft in FAMILIES:
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft, answers=('dropped',))
                scheduler.add_job('90', 'a12', '/home/tester/another/conf_opt_0')
                scheduler.add_job('91', 'a12', self.folder + '1')
                scheduler.add_job('92', 'a12', os.path.dirname(self.folder))
                scheduler.add_job('93', 'a11', self.folder)
                scheduler.add_job('94', 'a1', self.folder)
                self.assertEqual(self.submit(scheduler), ('running', '101'))
                self.assertEqual(scheduler.lines('submitted'), [f'101 a12 {self.folder}'])
                self.assertEqual(self.sleeps, [10])

    def test_the_wait_between_the_two_looks_is_a_setting(self):
        scheduler = self.scheduler('Slurm', answers=('dropped',))
        with patch.dict(settings, {'lost_submission_wait': 45}):
            self.assertEqual(self.submit(scheduler), ('running', '101'))
        self.assertEqual(self.sleeps, [45])

    def test_a_job_whose_answer_is_lost_at_the_second_submission_is_found(self):
        for cluster_soft in FAMILIES:
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft, answers=('dropped', 'lost'))
                self.assertEqual(self.submit(scheduler), ('running', '101'))
                self.assertEqual(len(scheduler.lines('submitted')), 1)

    def test_a_queue_that_does_not_answer_stops_the_job(self):
        for cluster_soft in FAMILIES:
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft, answers=('lost',))
                scheduler.write('dead', '')
                with self.assertLogs('arc', level='WARNING') as logged:
                    self.assertEqual(self.submit(scheduler), (SUBMISSION_UNKNOWN, None))
                self.assertEqual(len(scheduler.lines('submitted')), 1)
                messages = [record.getMessage() for record in logged.records if record.levelno == logging.WARNING]
                self.assertEqual(len(messages), 1, messages)
                self.assertIn(self.folder, messages[0])
                self.assertIn('Socket timed out', messages[0])
                self.assertIn('ARC has no job ID', messages[0])
                self.assertNotIn('gave no job ID', messages[0])

    def test_a_job_of_that_name_without_a_folder_stops_the_job(self):
        for cluster_soft in FAMILIES:
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft, answers=('dropped',))
                scheduler.add_job('90', 'a12', '-')
                self.assertEqual(self.submit(scheduler), (SUBMISSION_UNKNOWN, None))
                self.assertEqual(scheduler.lines('submitted'), list())

    def test_two_matching_jobs_stop_the_job(self):
        for cluster_soft in FAMILIES:
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft, answers=('lost',))
                scheduler.add_job('90', 'a12', self.folder)
                self.assertEqual(self.submit(scheduler), (SUBMISSION_UNKNOWN, None))
                self.assertEqual(len(scheduler.lines('submitted')), 1)

    def test_a_script_without_a_name_is_looked_for_by_its_folder(self):
        for cluster_soft in FAMILIES:
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft, answers=('lost',), name=None)
                scheduler.add_job('90', 'none', '/home/tester/another/conf_opt_0')
                self.assertEqual(self.submit(scheduler), ('running', '101'))
                self.assertEqual(len(scheduler.lines('submitted')), 1)

    def recover_after_restart(self, scheduler, expected_name):
        """Use the real command runner, with ARC's expected name independent of the remote script."""
        family = scheduler.cluster_soft
        with patch.dict(settings['servers'], {'local': {'cluster_soft': family, 'un': 'tester'}}), \
                patch.dict(settings['check_status_command'], {family: scheduler.status_command}):
            return local.recover_submission(self.folder, expected_name=expected_name)

    def test_restart_name_ignores_missing_or_stale_script(self):
        for family in FAMILIES:
            for script in ('missing', 'old'):
                for present in (False, True):
                    with self.subTest(family=family, script=script, present=present):
                        scheduler = self.scheduler(family, name='old_name')
                        if script == 'missing':
                            os.remove(os.path.join(self.folder, settings['submit_filenames'][family]))
                        scheduler.add_job('90', 'old_name', self.folder)
                        scheduler.add_job('91', 'expected', self.folder + '_other')
                        if present:
                            scheduler.add_job('101', 'expected', self.folder)
                        result = self.recover_after_restart(scheduler, 'expected')
                        self.assertEqual(result, ('running', '101') if present else None)
                        self.assertEqual(scheduler.lines('submitted'), [])

    def test_restart_without_a_template_name_is_unknown_only_if_folder_matches(self):
        for family in FAMILIES:
            for matching_folder in (False, True):
                with self.subTest(family=family, matching_folder=matching_folder):
                    scheduler = self.scheduler(family, name=None)
                    scheduler.add_job('90', 'other_name', self.folder if matching_folder else self.folder + '_other')
                    self.assertEqual(self.recover_after_restart(scheduler, None),
                                     (SUBMISSION_UNKNOWN, None) if matching_folder else None)

    def test_restart_without_a_scheduler_name_is_unknown(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                scheduler = self.scheduler(family)
                scheduler.add_job('90', 'a12', self.folder)
                program, label = {'Slurm': ('scontrol', ' JobName='), 'PBS': ('qstat', 'Job_Name = '),
                                  'OGE': ('qstat', 'job_name:'), 'HTCondor': ('condor_q', 'JobName = ')}[family]
                path = os.path.join(scheduler.root, 'bin', program)
                with open(path) as source:
                    script = source.read()
                self.assertIn(label, script)
                with open(path, 'w') as target:
                    target.write(script.replace(label, ' Omitted: '))
                with self.assertLogs('arc', level='WARNING') as logged:
                    self.assertEqual(self.recover_after_restart(scheduler, 'a12'), (SUBMISSION_UNKNOWN, None))
                self.assertTrue(any('name' in line.lower() for line in logged.output))

    def test_restart_missing_folder_is_absent_but_unanswered_folder_is_unknown(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                scheduler = self.scheduler(family)
                shutil.rmtree(self.folder)
                self.assertIsNone(self.recover_after_restart(scheduler, 'a12'))
                with patch.object(local, 'execute_command', return_value=([], ['Socket timed out'], None)):
                    self.assertEqual(self.recover_after_restart(scheduler, 'a12'), (SUBMISSION_UNKNOWN, None))

    def test_restart_permission_failure_does_not_mean_missing_folder(self):
        """The refusal is a stand-in, since a real one by ``chmod`` depends on the user who runs the test."""
        scheduler = self.scheduler('Slurm')
        with patch.object(local, 'execute_command', return_value=([], ['Permission denied'], 2)):
            self.assertEqual(self.recover_after_restart(scheduler, 'a12'), (SUBMISSION_UNKNOWN, None))

    def test_restart_silent_transport_is_not_an_empty_queue(self):
        scheduler = self.scheduler('Slurm')
        execute = local.execute_command

        def no_answer(command, **kwargs):
            return (None, None, None) if command == scheduler.status_command else execute(command, **kwargs)

        with patch.object(local, 'execute_command', side_effect=no_answer):
            self.assertEqual(self.recover_after_restart(scheduler, 'a12'), (SUBMISSION_UNKNOWN, None))

    def test_a_listing_without_names_is_looked_through_by_folder_and_full_name(self):
        """An older number in the same folder is told apart by the full name the scheduler gives."""
        for cluster_soft in ('Slurm', 'PBS', 'OGE'):
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft, answers=('lost',))
                scheduler.add_job('90', 'a11', self.folder)
                scheduler.status_command = f"{scheduler.status_command} | awk '$1 ~ /^[0-9]/ {{print $1, \"R\"}}'"
                self.assertEqual(self.submit(scheduler), ('running', '101'))
                self.assertEqual(len(scheduler.lines('submitted')), 1)

    def test_another_job_that_ends_during_a_look_by_folder_does_not_matter(self):
        """A job that was listed and has left the queue when its folder is asked for is skipped."""
        scheduler = self.scheduler('Slurm', answers=('lost',), name=None)
        listing = os.path.join(scheduler.root, 'bin', 'squeue')
        with open(listing) as f:
            content = f.read()
        ended = '[ $(grep -c squeue {0}/commands) = 1 ] && echo "90 normal none tester R 0:05 1 node01"\nexit 0\n'
        with open(listing, 'w') as f:
            f.write(content + ended.format(scheduler.root))
        self.assertEqual(self.submit(scheduler), ('running', '101'))
        self.assertEqual(len(scheduler.lines('submitted')), 1)

    def test_a_folder_reached_through_a_link_is_the_same_folder(self):
        """The scheduler may give the folder as ARC used it, or with its links resolved."""
        for cluster_soft in FAMILIES:
            for resolved in (True, False):
                with self.subTest(cluster_soft=cluster_soft, resolved=resolved):
                    scheduler = self.scheduler(cluster_soft, answers=('dropped',))
                    link = os.path.join(scheduler.root, 'link')
                    os.symlink(self.folder, link)
                    scheduler.add_job('90', 'a12', self.folder if resolved else link)
                    self.assertEqual(self.submit(scheduler, path=link), ('running', '90'))
                    self.assertEqual(scheduler.lines('submitted'), list())

    def test_a_long_pbs_folder_that_qstat_breaks_over_lines_is_read_whole(self):
        for length in range(100, 260, 7):
            scheduler = self.scheduler('PBS', answers=('lost',))
            folder = os.path.join(self.folder, 'x' * length)
            shutil.copytree(self.folder, folder)
            self.assertEqual(self.submit(scheduler, path=folder), ('running', '101'), length)
            self.assertEqual(len(scheduler.lines('submitted')), 1)

    def test_a_job_array_is_taken_by_its_id(self):
        """An array has one ID, also where the queue shows a line per task and cuts the array's name."""
        for cluster_soft, family in FAMILIES.items():
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft, answers=('dropped',), name='pipe_conf_opt_batch_0')
                row_id = family['array_row'].format(id='4242')
                for job_id in (row_id, '4242_1') if cluster_soft == 'Slurm' else (row_id, row_id):
                    scheduler.add_job(job_id, 'pipe_conf_opt_batch_0', self.folder)
                scheduler.add_job('90', 'pipe_conf_opt_batch_1', self.folder)
                self.assertEqual(self.submit(scheduler), ('running', '4242[]' if cluster_soft == 'PBS' else '4242'))
                self.assertEqual(scheduler.lines('submitted'), list())

    def test_an_earlier_job_that_arc_knows_is_not_taken(self):
        for cluster_soft, family in FAMILIES.items():
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft, answers=('dropped',))
                scheduler.add_job(family['array_row'].format(id='90'), 'a12', self.folder)
                known = {'PBS': '90[]', 'OGE': '90.1-10:1'}.get(cluster_soft, '90')
                self.assertEqual(self.submit(scheduler, ignored_job_ids=(known, )), ('running', '101'))

    def test_an_answered_submission_sends_one_command(self):
        for cluster_soft in FAMILIES:
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft)
                execute = local.execute_command
                with patch('arc.job.local.execute_command', side_effect=execute) as mock_execute:
                    self.assertEqual(self.submit(scheduler), ('running', '101'))
                filename = settings['submit_filenames'][cluster_soft]
                mock_execute.assert_called_once()
                self.assertEqual(mock_execute.call_args.args,
                                 (f'cd "{self.folder}"; {scheduler.submit_command} {filename}', ))

    def test_a_status_command_that_arc_cannot_use_stops_the_job(self):
        """A wrapper of the user's gives no way to ask for a folder, and a missing command gives no answer."""
        for command in ('echo "JOBID NAME"; echo "90 a12"', '/no/such/program/squeue', None):
            with self.subTest(command=command):
                scheduler = self.scheduler('Slurm', answers=('lost',))
                scheduler.status_command = command
                self.assertEqual(self.submit(scheduler), (SUBMISSION_UNKNOWN, None))
                self.assertEqual(len(scheduler.lines('submitted')), 1)

    def break_submit_program(self, scheduler: FakeScheduler, exit_status: int):
        """Make the shell give this status for the submit program: 127 for no such file, 126 for no permission."""
        if exit_status == 127:
            os.rename(scheduler.submit_command, scheduler.submit_command + '.away')
        else:
            os.chmod(scheduler.submit_command, 0o600)

    def test_a_submit_program_that_could_not_run_is_a_failed_submission(self):
        """The queue is not asked, and the job is not held back, also where the queue would not answer."""
        for cluster_soft in FAMILIES:
            for exit_status in (127, 126):
                with self.subTest(cluster_soft=cluster_soft, exit_status=exit_status):
                    scheduler = self.scheduler(cluster_soft)
                    scheduler.write('dead', '')
                    self.break_submit_program(scheduler, exit_status)
                    with self.assertLogs('arc', level='INFO') as logged:
                        self.assertEqual(self.submit(scheduler), (None, None))
                    self.assertEqual(scheduler.lines('commands'), list())
                    self.assertEqual(self.sleeps, [10])
                    self.assertEqual(len(logged.records), 1, logged.output)
                    self.assertIn(f'"{scheduler.submit_command}"', logged.records[0].getMessage())
                    self.assertIn(str(exit_status), logged.records[0].getMessage())

    def test_a_submit_program_that_is_back_at_the_second_submission_is_used(self):
        """The second submission is judged by its own exit status: its lost answer is looked for in the queue."""
        for answer in ('accepted', 'lost'):
            with self.subTest(answer=answer):
                scheduler = self.scheduler('Slurm', answers=(answer, ))
                self.break_submit_program(scheduler, 127)
                self.on_sleep = lambda: os.rename(scheduler.submit_command + '.away', scheduler.submit_command)
                self.assertEqual(self.submit(scheduler), ('running', '101'))
                self.assertEqual(len(scheduler.lines('submitted')), 1)

    def test_a_submit_program_that_ran_and_failed_is_looked_for(self):
        for exit_status in (1, 255):
            with self.subTest(exit_status=exit_status):
                scheduler = self.scheduler('Slurm', answers=('lost', ))
                with open(scheduler.submit_command) as f:
                    program = f.read()
                scheduler.write(os.path.join('bin', 'sbatch'), program.replace('exit 0', f'exit {exit_status}'))
                self.assertEqual(self.submit(scheduler), ('running', '101'))
                self.assertEqual(len(scheduler.lines('submitted')), 1)

    def test_a_printed_job_id_counts_whatever_the_exit_status(self):
        for cluster_soft in FAMILIES:
            with self.subTest(cluster_soft=cluster_soft):
                scheduler = self.scheduler(cluster_soft)
                with open(scheduler.submit_command, 'a') as f:
                    f.write('exit 127\n')
                self.assertEqual(self.submit(scheduler), ('running', '101'))
                self.assertEqual(len(scheduler.lines('submitted')), 1)


class TestDetailsCommand(unittest.TestCase):
    """The command that shows one job is made out of the user's own status command."""

    def test_the_path_and_the_prefix_are_kept(self):
        for cluster_soft, status_command, expected in (
                ('slurm', '/usr/bin/squeue -u $USER', '/usr/bin/scontrol show job 7'),
                ('slurm', 'squeue', 'scontrol show job 7'),
                ('slurm', 'module load slurm && squeue -u $USER', 'module load slurm && scontrol show job 7'),
                ('slurm', '/opt/squeue/bin/squeue -u $USER', '/opt/squeue/bin/scontrol show job 7'),
                ('slurm', 'ssh login "/usr/bin/squeue -u $USER"', 'ssh login "/usr/bin/scontrol show job 7"'),
                ('slurm', "bash -lc 'squeue -u tester'", "bash -lc 'scontrol show job 7'"),
                ('oge', settings['check_status_command']['OGE'],
                 'export SGE_ROOT=/opt/sge; /opt/sge/bin/lx24-amd64/qstat -j 7'),
                ('pbs', '/usr/local/bin/qstat -u $USER', '/usr/local/bin/qstat -f 7'),
                ('htcondor', HTCONDOR_STATUS, 'condor_q 7 -long -attributes Iwd,JobName'),
                ('slurm', '/home/tester/bin/my_squeue', None)):
            with self.subTest(status_command=status_command):
                self.assertEqual(details_command(status_command, DIALECTS[cluster_soft], '7'), expected)

    def test_the_brackets_of_an_array_id_are_escaped(self):
        self.assertEqual(details_command('qstat -u $USER', DIALECTS['pbs'], '7[]'), 'qstat -f 7\\[\\]')

    def test_a_cut_name_matches_by_its_start(self):
        for shown, matches in (('pipe_conf_opt', True), ('pipe_con', True), ('pipe_conf*', True), ('pipe', False),
                               ('pipe_conf_sp', False), ('pipe_conf_opt_1', False)):
            self.assertEqual(is_shown_name(shown, 'pipe_conf_opt'), matches, shown)
        self.assertFalse(is_shown_name('a1', 'a12'))


class TestAnswersOfAllSchedulers(unittest.TestCase):
    """
    The lookup, after a submission and at a restart, on made up answers of a server in memory.

    ``jobs`` gives, for each job ID in the queue, its name and the folders that the scheduler shows for it.
    """

    folder = '/r/job'
    lists = {'Slurm': ('JOBID PARTITION NAME USER ST TIME NODES', '{i} normal {n:.8} tester R 0:05 1 node01'),
             'PBS': ('Job ID Username Queue Jobname SessID', '{i}.srv tester workq {n:.10} 75 1 10 -- 730:00 R 0:20'),
             'OGE': ('job-ID prior name user state', '{i} 0.45 {n:.10} tester r 10/26/2018 11:08:30 long'),
             'HTCondor': ('', '{i}.0 R 10 28161 {n} 56')}
    details = {'Slurm': ('scontrol show job ', 'JobId={i} JobName={n}', '   WorkDir={f}'),
               'PBS': ('qstat -f ', '    Job_Name = {n}', '    Variable_List = PBS_O_WORKDIR={f},A=b'),
               'OGE': ('qstat -j ', 'job_name:   {n}', 'sge_o_workdir:   {f}'),
               'HTCondor': ('condor_q ', 'JobName = "{n}"', 'Iwd = "{f}"')}
    names = {'Slurm': '#SBATCH --job-name={n}', 'PBS': '#PBS -N {n}', 'OGE': '#$ -N {n}', 'HTCondor': '+JobName = {n}'}

    def look(self, family, jobs, name='a12', restart=False, script=None, banner=(), ended=(), command=None):
        """
        Look for the job ``name`` of ``folder``.

        Args:
            family (str): The cluster software.
            jobs (dict): The jobs in the queue.
            name (str, optional): The name in the submit script, ``None`` for a script that sets none.
            restart (bool, optional): Whether ARC restarts, and so knows the name.
            script (list, optional): More lines of the submit script.
            banner (tuple, optional): What the server prints before each answer.
            ended (tuple, optional): The jobs that leave the queue when ARC asks for their details.
            command (Callable, optional): Another reader of a command, tried first.

        Returns:
            tuple: What ``recover()`` returned.
        """
        queue, self.commands = dict(jobs), list()
        head, row = self.lists[family]
        details, name_line, folder_line = self.details[family]
        lines = [self.names[family].format(n=name)] if name is not None else []

        def run(sent):
            self.commands.append(sent)
            if sent.startswith('cd -- '):
                answer = [FOLDER_MARKER, self.folder, self.folder] + lines + (script or [])
            elif sent.split('/')[-1].startswith(details) and '-cons' not in sent:
                job_id = sent.split('/')[-1].removeprefix(details).split()[0]
                if job_id in ended:
                    queue.pop(job_id, None)
                if job_id not in queue:
                    return list(banner), [] if family == 'HTCondor' else ['no such job'], int(family != 'HTCondor')
                answer = [name_line.format(i=job_id, n=queue[job_id][0])] \
                    + [line if line.startswith('   Command=') else folder_line.format(f=line)
                       for line in queue[job_id][1:]]
            else:
                answer = [head] + [row.format(i=job_id, n=job[0]) for job_id, job in queue.items()]
                answer = command(answer) if command is not None else answer
            return list(banner) + answer, [], 0

        with patch('time.sleep'):
            return SubmissionLookup(run=run, server='server1', cluster_soft=family, path=self.folder,
                                    status_command=settings['check_status_command'][family], submit_filename='s',
                                    expected_name=(name and name.strip('"')) if restart else '').recover()

    def each(self, check, *cases):
        """Run ``check(family, restart, *case)`` as subtests: each scheduler and case, with a restart and with none."""
        for family, *case in cases or [(family, ) for family in self.lists]:
            for restart in (False, True):
                with self.subTest(family=family, restart=restart, case=str(case)):
                    check(family, restart, *case)

    def warned(self, family, jobs, **kwargs):
        """The one warning of a lookup that cannot tell whether the job is in the queue."""
        with self.assertLogs('arc', level='WARNING') as logged:
            self.assertEqual(self.look(family, jobs, **kwargs), (SUBMISSION_UNKNOWN, None))
        self.assertEqual(len(logged.records), 1)
        return logged.records[0].getMessage()

    def test_a_banner_before_each_answer_changes_nothing(self):
        def check(family, restart, banner):
            jobs = {'7': ('a99', '/r/other')}
            self.assertIsNone(self.look(family, jobs, restart=restart, banner=(banner, )))
            jobs['101'] = ('a12', '/r/job')
            self.assertEqual(self.look(family, jobs, restart=restart, banner=(banner, )), ('running', '101'))

        self.each(check, *[(family, banner) for family in self.lists for banner in
                           ('Welcome to X', '24 nodes are down', '2026.12.25 is a holiday')])

    def test_a_slurm_job_that_works_elsewhere_is_known_by_the_folder_of_its_script(self):
        def check(family, restart, folder, found):
            jobs = {'101': ('a12', '/scratch/u', f'   Command={folder}/submit.sl')}
            self.assertEqual(self.look(family, jobs, restart=restart, script=['#SBATCH --chdir=/scratch/u']), found)

        self.each(check, ('Slurm', '/r/job', ('running', '101')), ('Slurm', '/r/other', None))

    def test_a_script_that_sets_the_work_folder_leaves_a_job_of_its_name_open(self):
        """The queue shows only the work folder, so ARC cannot tell. A script that sets none has no such doubt."""
        def check(family, restart, line):
            jobs = {'101': ('a12', '/scratch/u')}
            message = self.warned(family, jobs, restart=restart, script=[line])
            self.assertIn('works in /scratch/u, and the submit script in /r/job ', message)
            self.assertIsNone(self.look(family, jobs, restart=restart))
            self.assertIsNone(self.look(family, {'101': ('conformer1', '/scratch/u')}, 'conformer0', restart, [line]))

        self.each(check, ('Slurm', '#SBATCH --chdir=/scratch/u'), ('Slurm', '#SBATCH -D /scratch/u'),
                  ('HTCondor', 'InitialDir = /scratch/u'))

    def test_a_job_of_another_run_does_not_hide_the_job(self):
        """The two jobs have one name, and the script sets the work folder."""
        def check(family, restart, order):
            jobs = {'90': ('a12', '/other'), '101': ('a12', '/r/job')}
            self.assertEqual(self.look(family, {job_id: jobs[job_id] for job_id in order}, restart=restart,
                                       script=['initialdir = /r/job']), ('running', '101'))

        self.each(check, ('HTCondor', ('90', '101')), ('HTCondor', ('101', '90')))

    def test_a_job_of_another_run_alone_can_be_the_job(self):
        def check(family, restart):
            message = self.warned(family, {'90': ('a12', '/other')}, restart=restart, script=['initialdir = /r/job'])
            self.assertIn('job 90 works in /other, and the submit script in /r/job ', message)

        self.each(check, ('HTCondor', ))

    def test_two_jobs_that_match_are_named_and_a_job_of_another_run_is_not(self):
        def check(family, restart):
            jobs = {'90': ('a12', '/other'), '101': ('a12', '/r/job'), '102': ('a12', '/r/job')}
            message = self.warned(family, jobs, restart=restart, script=['initialdir = /r/job'])
            self.assertIn('jobs 101, 102 all match', message)
            self.assertNotIn('90', message)

        self.each(check, ('HTCondor', ))

    def test_a_job_with_several_folders_is_mine_only_if_one_of_them_is(self):
        def check(family, restart, name):
            self.assertIsNone(self.look(family, {'7': ('a12', '/p/0', '/p/1')}, name=name, restart=restart))
            jobs = {'7': ('a99', '/p/0', '/p/1'), '101': ('a12', '/p/0', '/r/job')}
            found = (SUBMISSION_UNKNOWN, None) if restart and name is None else ('running', '101')
            self.assertEqual(self.look(family, jobs, name=name, restart=restart), found)

        self.each(check, ('HTCondor', 'a12'), ('HTCondor', None))

    def test_a_job_that_ends_between_the_list_and_the_question_is_skipped(self):
        def check(family, restart):
            jobs = {'7': ('a12', '/r/other'), '101': ('a12', '/r/job')}
            self.assertEqual(self.look(family, jobs, restart=restart, ended=('7', )), ('running', '101'))
            self.assertIsNone(self.look(family, jobs, restart=restart, ended=('7', '101')))

        self.each(check)

    def test_a_quoted_name_is_read_whole(self):
        """A list cuts it, also at a space: the first eight characters of the last name end with one."""
        def check(family, restart, name):
            jobs = {'101': (name, '/r/job')}
            self.assertEqual(self.look(family, jobs, name=f'"{name}"', restart=restart), ('running', '101'))

        self.each(check, *[(family, name) for family in self.lists for name in
                           ('arc job', 'my arc job is long', 'arc job of mine')])

    def test_only_the_jobs_shown_under_the_name_are_asked(self):
        """The name is cut in the lists of three schedulers. One folder question, one list and one job are enough."""
        def check(family, restart):
            jobs = {str(1000 + i): (f'b{i}', '/r/other') for i in range(200)}
            self.assertIsNone(self.look(family, jobs, name='pipe_conf_opt_0', restart=restart))
            self.assertEqual(len(self.commands), 3)
            jobs['101'] = ('pipe_conf_opt_0', '/r/job')
            self.assertEqual(self.look(family, jobs, name='pipe_conf_opt_0', restart=restart), ('running', '101'))
            self.assertEqual(len(self.commands), 3)

        self.each(check)

    def test_at_most_twenty_jobs_are_asked_when_no_name_can_choose_them(self):
        """The script sets no name, or the list shows none."""
        def check(family, restart, kwargs):
            jobs = {str(1000 + i): (f'b{i}', '/r/other') for i in range(20)}
            self.assertIsNone(self.look(family, jobs, restart=restart, **kwargs))
            self.assertEqual(len(self.commands), 43)
            jobs['101'] = ('a12', '/r/job')
            self.assertIn('21 jobs', self.warned(family, jobs, restart=restart, **kwargs))
            self.assertEqual(len(self.commands), 2)

        def without_names(lines):
            return [line.split()[0] + ' R' for line in lines if line[:1].isdigit()]

        self.each(check, *[(family, kwargs) for family in ('Slurm', 'PBS', 'OGE')
                           for kwargs in ({'name': None}, {'command': without_names})])

    def test_a_comma_in_a_pbs_folder_is_read(self):
        def check(family, restart):
            with patch.object(self, 'folder', '/r/a,b'):
                self.assertEqual(self.look(family, {'101': ('a12', '/r/a\\,b')}, restart=restart), ('running', '101'))

        self.each(check, ('PBS', ))


class TestOpenPBSAnswers(unittest.TestCase):
    """
    The lookup of a lost submission understands what an OpenPBS server prints.

    The texts in ``arc/testing/server/pbs_queue`` are real answers of an OpenPBS server, with stand-ins for all names,
    numbers and paths. Three things are made up: ``near_row``, a job of the same name whose number is the start of
    5000101, with its details; the answer of ``cd`` to a missing folder; and the marker, paths and script of the folder.
    """

    folder = '/home/user/runs/job-folder-1'
    missing_folder = '/home/user/runs/job-folder-1/no-such-folder'
    list_command = '/opt/pbs/bin/qstat -u $USER'
    details_command = '/opt/pbs/bin/qstat -f '
    near_row = '500010.pbs-ser* user     example* arcprobe   15000*   1   1  1024m 00:10 R 00:00\n'

    def setUp(self):
        self.commands = list()
        self.listing = self.text('qstat_u_one_job'), [], 0
        self.details = {'5000101': self.text('qstat_f_running'), '5000102': self.text('qstat_f_second_job')}
        patcher = patch('time.sleep')
        self.sleep = patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def text(name: str) -> list[str]:
        """Read the lines of a recorded answer."""
        with open(os.path.join(ARC_TESTING_PATH, 'server', 'pbs_queue', f'{name}.txt')) as f:
            return f.readlines()

    def answer(self, command: str, job_name: str) -> tuple[list[str], list[str], int]:
        """Answer a command of the lookup as the server did."""
        self.commands.append(command)
        if command == self.list_command:
            return self.listing
        if command.startswith(self.details_command):
            job_id = command.removeprefix(self.details_command)
            if job_id in self.details:
                return self.details[job_id], [], 0
            return [], self.text('qstat_f_unknown_job'), 153
        if command == f'LC_ALL=C ls -d -- {self.missing_folder}':
            return [], self.text('ls_no_folder'), 2
        if command.startswith(f'cd -- {self.missing_folder} '):
            return [], ['cd: No such file or directory\n'], 1
        if command.startswith(f'cd -- {self.folder} '):
            lines = [FOLDER_MARKER, self.folder, self.folder, '#!/bin/bash', f'#PBS -N {job_name}']
            return [f'{line}\n' for line in lines], [], 0
        raise AssertionError(f'Unexpected command: {command}')

    def look(self, job_name: str, restart: bool, path: str | None = None) -> tuple[str, str | None] | None:
        """Look for a job, either right after its submission or after a restart of ARC, which knows the job's name."""
        self.commands.clear()
        self.sleep.reset_mock()
        return SubmissionLookup(run=lambda command: self.answer(command, job_name),
                                server='server1',
                                cluster_soft='PBS',
                                status_command=self.list_command,
                                path=path or self.folder,
                                submit_filename='submit.sh',
                                expected_name=job_name if restart else '').recover()

    def asked_ids(self) -> list[str]:
        """Get the job IDs whose details were asked for, in order."""
        return [command.removeprefix(self.details_command) for command in self.commands
                if command.startswith(self.details_command)]

    def add_near_job(self):
        """Give the made up job 500010 its details: those of 5000101, but with another folder."""
        self.details['500010'] = [line.replace('5000101', '500010').replace('job-folder-1', 'job-folder-2')
                                  for line in self.details['5000101']]

    def test_a_running_job_is_found(self):
        for restart in (False, True):
            with self.subTest(restart=restart):
                self.assertEqual(self.look('arcprobe', restart), ('running', '5000101'))
                self.assertEqual(self.asked_ids(), ['5000101'])
                self.sleep.assert_not_called()

    def test_a_waiting_job_is_found(self):
        self.listing = self.text('qstat_u_two_jobs'), [], 0
        self.assertIn(' Q ', self.listing[0][-1])
        for restart in (False, True):
            with self.subTest(restart=restart):
                self.assertEqual(self.look('arcinner', restart), ('running', '5000102'))
                self.assertEqual(self.asked_ids(), ['5000102'])
                self.sleep.assert_not_called()

    def test_a_job_of_another_name_is_not_found(self):
        for restart in (False, True):
            with self.subTest(restart=restart):
                self.assertIsNone(self.look('arcother', restart))
                self.assertEqual(self.commands.count(self.list_command), 2)
                self.assertEqual(self.asked_ids(), [])

    def test_a_folder_that_was_never_made_means_no_job(self):
        for restart in (False, True):
            with self.subTest(restart=restart):
                self.assertIsNone(self.look('arcprobe', restart, path=self.missing_folder))
                self.assertTrue(self.commands[-1].startswith('LC_ALL=C ls '))
                self.assertNotIn(self.list_command, self.commands)

    def test_a_list_without_a_server_is_not_an_empty_queue(self):
        self.listing = [], self.text('qstat_u_no_server'), 255
        for restart in (False, True):
            with self.subTest(restart=restart):
                self.assertEqual(self.look('arcprobe', restart), (SUBMISSION_UNKNOWN, None))
                self.assertEqual(self.commands.count(self.list_command), 3)

    def check_failed_query(self, name: str, exit_status: int):
        """Check that a recorded failure is raised with its own text, and not read as an answer."""
        lines = self.text(name)
        with self.assertRaises(QueueQueryError) as cm:
            run_queue_query(lambda: ([], lines, exit_status), server='server1')
        self.assertEqual(cm.exception.exit_status, exit_status)
        self.assertEqual(cm.exception.output, ' '.join(line.strip() for line in lines))

    def test_an_unknown_job_is_a_failed_query(self):
        self.check_failed_query('qstat_f_unknown_job', 153)

    def test_no_server_is_a_failed_query(self):
        self.check_failed_query('qstat_u_no_server', 255)

    def test_a_job_is_told_from_one_whose_number_starts_the_same(self):
        rows = self.text('qstat_u_one_job')
        self.listing = rows[:-1] + [self.near_row] + rows[-1:], [], 0
        self.add_near_job()
        for restart in (False, True):
            with self.subTest(restart=restart):
                self.assertEqual(self.look('arcprobe', restart), ('running', '5000101'))
                self.assertEqual(self.asked_ids(), ['500010', '5000101'])

    def test_a_number_that_starts_the_same_is_not_our_job(self):
        self.listing = self.text('qstat_u_one_job')[:-1] + [self.near_row], [], 0
        self.add_near_job()
        for restart in (False, True):
            with self.subTest(restart=restart):
                self.assertIsNone(self.look('arcprobe', restart))
                self.assertEqual(self.asked_ids(), ['500010'] * 2)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
