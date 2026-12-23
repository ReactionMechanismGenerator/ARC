"""
A module for running jobs on the local machine.
When transitioning to Python 3, use
`subprocess.run() <https://docs.python.org/3/library/subprocess.html#subprocess.run>`_
"""

import datetime
import os
import re
import shutil
import signal
import subprocess
import time
from collections.abc import Callable

from arc.common import get_logger
from arc.exceptions import QueueQueryError, SettingsError
from arc.imports import settings
from arc.job.lost_submission import SubmissionLookup, is_job_id
from arc.job.queue_status import configured_queue_query_timeout, run_queue_query
from arc.job.ssh import (NEVER_SUBMITTED_EXIT_STATUSES, SUBMISSION_CAP_WAIT_SECONDS, check_job_status_in_stdout,
                         submission_cap_reached)


logger = get_logger()

SUBMISSION_CAP_REACHED = 'cap_reached'
PBS_REFUSALS = ('qsub: Illegal attribute or resource value',
                'Please do NOT submit jobs on compute nodes',
                'Jobs should be submitted on login server')

servers, check_status_command, submit_command, submit_filenames, delete_command, output_filenames = \
    settings['servers'], settings['check_status_command'], settings['submit_command'], settings['submit_filenames'],\
    settings['delete_command'], settings['output_filenames']


def execute_command(command: str | list[str],
                    shell: bool = True,
                    no_fail: bool = False,
                    executable: str | None = None,
                    return_exit_status: bool = False,
                    timeout: float | None = None,
                    ) -> tuple[list | None, list | None] | tuple[list | None, list | None, int | None]:
    """
    Execute a command.

    Notes:
        If ``no_fail`` is ``True``, then a warning is logged and ``False`` is returned
        so that the calling function can debug the situation.

    Args:
        command (str | list[str]): An array of string commands to send.
        shell (bool, optional): Specifies whether the command should be executed using bash instead of Python.
        no_fail (bool, optional): If ``True`` then ARC will not crash if an error is encountered.
        executable (str, optional): Select a specific shell to run with, e.g., '/bin/bash'.
                                    Default shell of the subprocess command is '/bin/sh'.
        return_exit_status (bool, optional): Whether to also return the command's exit status.
        timeout (float, optional): Seconds the command may run before it is killed. ``None`` waits for it.

    Raises:
        TimeoutError: If the command ran longer than ``timeout`` seconds.

    Returns: tuple[list, list] | tuple[list, list, int]:
        - A list of lines of standard output stream.
        - A list of lines of the standard error stream.
        - The exit status, only if ``return_exit_status`` is ``True``.
    """
    error = None
    if not isinstance(command, list):
        command = [command]
    command = [' && '.join(command)]
    i, max_times_to_try = 1, 30
    sleep_time = 60  # Seconds
    while i < max_times_to_try:
        try:
            if timeout is None:
                completed_process = subprocess.run(command, shell=shell, capture_output=True, executable=executable)
            else:
                completed_process = run_with_timeout(command, shell=shell, executable=executable, timeout=timeout)
            if return_exit_status:
                return (_format_stdout(completed_process.stdout), _format_stdout(completed_process.stderr),
                        completed_process.returncode)
            return _format_stdout(completed_process.stdout), _format_stdout(completed_process.stderr)
        except subprocess.CalledProcessError as e:
            error = e  # Store the error so we can raise a SettingsError if needed.
            if no_fail:
                _output_command_error_message(command, e, logger.warning)
                return (None, None, None) if return_exit_status else (None, None)
            else:
                _output_command_error_message(command, e, logger.error)
                logger.error(f'ARC is sleeping for {sleep_time * i} seconds before retrying.\nPlease check whether '
                             f'this is a server issue by executing the command manually on the server.')
                logger.info('ZZZZZ..... ZZZZZ.....')
                time.sleep(sleep_time * i)  # In seconds
                i += 1
    # If unsuccessful:
    raise SettingsError(f'The command "{command}" is erroneous, got: \n{error}'
                        f'\nThis maybe either a server issue or the command is wrong.'
                        f'\nTo check if this is a server issue, please run the command on server and restart ARC.'
                        f'\nTo correct the command, modify settings.py'
                        f'\nTips: use "which" command to locate cluster software commands on server.'
                        f'\nExample: type "which sbatch" on a server running Slurm to find the correct '
                        f'sbatch path required in the submit_command dictionary.')


def run_with_timeout(command: list[str],
                     shell: bool,
                     executable: str | None,
                     timeout: float,
                     ) -> subprocess.CompletedProcess:
    """
    Run a command in its own process group, and kill the whole group if it runs too long.

    Args:
        command (list[str]): The command.
        shell (bool): Whether to run the command through the shell.
        executable (str | None): The shell to run it with, ``None`` for the default one.
        timeout (float): Seconds the command may run.

    Raises:
        TimeoutError: If the command ran longer than ``timeout`` seconds. Its process group is killed first.

    Returns:
        subprocess.CompletedProcess: The finished command, with its stdout and stderr.
    """
    with subprocess.Popen(command, shell=shell, executable=executable, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as e:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise TimeoutError(f'The command "{command}" did not finish within {timeout} seconds.') from e
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)


def _output_command_error_message(command: list[str],
                                  error: subprocess.CalledProcessError,
                                  logging_func,
                                  ) -> None:
    """
    Formats and logs the error message returned from a command at the desired logging level

    Args:
        command (list[str]): The command that threw the error.
        error (subprocess.CalledProcessError): The exception caught by python from subprocess.
        logging_func: ``logging.warning`` or ``logging.error`` as a function object.
    """
    logging_func('The server command is erroneous.')
    logging_func(f'Tried to submit the following command:\n{command}')
    logging_func('And got the following status (cmd, message, output, return code)')
    logging_func(error.cmd)
    logger.info('\n')
    logging_func(error)
    logger.info('\n')
    logging_func(error.output)
    logger.info('\n')
    logging_func(error.returncode)


def _format_stdout(stdout: bytes) -> list[str]:
    """
    Format the stdout as a list of unicode strings

    Args:
        stdout (bytes): The standard output.

    Returns:
        List(str): The decoded lines from stdout.
    """
    lines, list_of_strs = stdout.splitlines(), list()
    for line in lines:
        list_of_strs.append(line.decode())
    return list_of_strs


def check_job_status(job_id: int) -> str:
    """
    Possible status values: ``before_submission``, ``running``, ``errored on node xx``, ``done``
    Status line formats:

    OGE::

        540420 0.45326 xq1340b    user_name       r     10/26/2018 11:08:30 long1@node18.cluster

    Slurm::

        14428     debug xq1371m2   user_name  R 50-04:04:46      1 node06

    PBS (taken from zeldo.dow.com)::

        Job ID                  Username    Queue    Jobname         SessID  NDS   TSK   Memory      Time    S   Time
        ----------------------- ----------- -------- --------------- ------ ----- ------ --------- --------- - ---------
        2016614.zeldo.local     u780444     workq    scan.pbs         75380     1     10       --  730:00:00 R  00:00:20
        2016616.zeldo.local     u780444     workq    scan.pbs         75380     1     10       --  730:00:00 R  00:00:20

    HTCondor (using ARC's modified condor_q command)::

        3261.0 R 10 28161 a2719 56
        3263.0 R 10 28161 a2721 23
        3268.0 R 10 28161 a2726 18
        3269.0 R 10 28161 a2727 17
        3270.0 P 10 28161 a2728 23

    Raises:
        QueueQueryError: If the queue status command keeps failing, so the job's status is unknown.
    """
    server = 'local'
    cmd = check_status_command[servers[server]['cluster_soft']]
    stdout = run_queue_query(lambda: execute_command(cmd, return_exit_status=True,
                                                     timeout=configured_queue_query_timeout()),
                             server=server)
    return check_job_status_in_stdout(job_id=job_id, stdout=stdout, server=server)


def delete_job(job_id: int | str):
    """
    Deletes a running job.
    """
    cmd = f"{delete_command[servers['local']['cluster_soft']]} {job_id}"
    success = not bool(execute_command(cmd, no_fail=True)[1])
    if not success:
        logger.warning(f'Detected possible error when trying to delete job {job_id}. Checking to see if the job is '
                       f'still running...')
        try:
            running_jobs = check_running_jobs_ids(missing_command_reads_empty=False)
        except QueueQueryError as e:
            logger.warning(f'ARC could not verify whether job {job_id} is still running: {e}')
            return
        if job_id in running_jobs:
            logger.error(f'Job {job_id} was scheduled for deletion, but the deletion command has appeared to errored. '
                         f'The job is still running.')
            raise RuntimeError(f'Could not delete job {job_id}')
        else:
            logger.info(f'Job {job_id} is no longer running.')


def check_running_jobs_ids(missing_command_reads_empty: bool = True,
                           on_missing_command: Callable[[], None] | None = None,
                           ) -> list[str]:
    """
    Check which jobs are still running on the server for this user.

    Args:
        missing_command_reads_empty (bool, optional): Whether a missing queue command (exit status 127) reads as no
                                                      jobs. Pass ``False`` while ARC tracks jobs on the local queue.
        on_missing_command (Callable[[], None], optional): Called when a missing queue command was read as no jobs.

    Raises:
        QueueQueryError: If the queue status command keeps failing, so which jobs run is unknown.

    Returns:
        list[str]: List of job IDs.
    """
    cluster_soft = servers['local']['cluster_soft'].lower()
    if cluster_soft == 'local':
        # This machine has no queueing system, so there are no queue job IDs to report.
        # Jobs here run in-core (e.g., PySCF) or as a local pipe worker pool.
        return list()
    if cluster_soft not in ['slurm', 'oge', 'sge', 'pbs', 'htcondor']:
        raise ValueError(f"Server cluster software {servers['local']['cluster_soft']} is not supported.")
    cmd = check_status_command[servers['local']['cluster_soft']]
    stdout = run_queue_query(lambda: execute_command(cmd, return_exit_status=True,
                                                     timeout=configured_queue_query_timeout()),
                             server='local',
                             missing_command_reads_empty=missing_command_reads_empty,
                             on_missing_command=on_missing_command)
    running_job_ids = parse_running_jobs_ids(stdout, cluster_soft=cluster_soft)
    return running_job_ids


def parse_running_jobs_ids(stdout: list[str],
                           cluster_soft: str | None = None,
                           ) -> list[str]:
    """
    A helper function for parsing job IDs from the stdout of a job status command.

    Args:
        stdout (list[str]): The stdout of a job status command.
        cluster_soft (str | None): The cluster software.

    Returns:
        List(str): List of job IDs.
    """
    cluster_soft = cluster_soft or servers['local']['cluster_soft'].lower()
    i_dict = {'slurm': 0, 'oge': 1, 'sge': 1, 'pbs': 4, 'htcondor': -1}
    split_by_dict = {'slurm': ' ', 'oge': ' ', 'sge': ' ', 'pbs': '.', 'htcondor': '.'}
    running_job_ids = list()
    for i, status_line in enumerate(stdout):
        if i > i_dict[cluster_soft]:
            job_id = status_line.strip().split(split_by_dict[cluster_soft])[0]
            job_id = f'{job_id}'  # job_id is sometimes a byte, this transforms b'bytes' into "b'bytes'"
            if "b'" in job_id:
                job_id = job_id.split("b'")[1].split("'")[0]
            running_job_ids.append(job_id)
    return running_job_ids


def submit_job(path: str,
               cluster_soft: str | None = None,
               submit_cmd: str | None = None,
               submit_filename: str | None = None,
               wait_on_cap: bool = True,
               ignored_job_ids: tuple[str, ...] = (),
               ) -> tuple[str | None, str | None]:
    """
    Submit a job.
    If the scheduler refuses the submission because the per-user job cap is reached,
    the submission is retried every ``SUBMISSION_CAP_WAIT_SECONDS`` until it is accepted,
    unless ``wait_on_cap`` is ``False``, in which case the refusal is returned immediately
    so that the caller can resize the submission (e.g., a smaller job array).
    A printed job ID is read first: the job is in the queue, whatever stderr says.
    A submission that gave no job ID is looked for in the queue (see ``recover_submission()``) before the job is
    submitted again. A submission that the scheduler refused in words ARC knows is not, and neither is one whose exit
    status is 127 (the shell did not find the submit command) or 126 (it could not execute it): then nothing was
    submitted. Any other status, or none, does not tell whether the job is in the queue.

    Args:
        path (str): The job's folder path, where the submit script is located (just the folder path, w/o the filename).
        cluster_soft (str, optional): The server cluster software.
        submit_cmd (str, optional): The submit command.
        submit_filename (str, optional): The submit script file name.
        wait_on_cap (bool, optional): Whether to wait and retry when the per-user job cap is reached.
        ignored_job_ids (tuple[str, ...], optional): The IDs of earlier jobs with the same name and folder.

    Returns:
        tuple[str | None, str | None]: job_status, job_id
            ``job_status`` is ``SUBMISSION_CAP_REACHED`` and ``job_id`` is ``None``
            if the cap was reached and ``wait_on_cap`` is ``False``.
            ``job_status`` is ``SUBMISSION_UNKNOWN`` and ``job_id`` is ``None`` if the job may be in the queue but
            ARC could not tell, so the job must not be submitted again.
    """
    cluster_soft = cluster_soft or servers['local']['cluster_soft']
    job_status, job_id = '', ''
    submit_cmd = submit_cmd or submit_command[cluster_soft]
    submit_filename = submit_filename or submit_filenames[cluster_soft]
    cmd = f'cd "{path}"; {submit_cmd} {submit_filename}'
    stdout, stderr, exit_status = execute_command(cmd, return_exit_status=True)
    if not len(stdout) and not submission_cap_reached(cluster_soft, stderr):
        if exit_status in NEVER_SUBMITTED_EXIT_STATUSES or _is_pbs_refusal(cluster_soft, stderr):
            time.sleep(10)
        else:
            recovered = recover_submission(path, submit_filename=submit_filename, ignored_job_ids=ignored_job_ids)
            if recovered is not None:
                return recovered
        stdout, stderr, exit_status = execute_command(cmd, return_exit_status=True)
    job_id = _read_printed_job_id(stdout, cluster_soft)
    if not job_id and not wait_on_cap and stderr and submission_cap_reached(cluster_soft, stderr):
        logger.warning(f'The scheduler refused the submission because of the per-user job cap:\n{stderr}')
        return SUBMISSION_CAP_REACHED, None
    waited = False
    while not job_id and stderr and submission_cap_reached(cluster_soft, stderr):
        logger.warning(f'Max number of submitted jobs was reached, sleeping {SUBMISSION_CAP_WAIT_SECONDS} s '
                       f'before retrying the submission...')
        time.sleep(SUBMISSION_CAP_WAIT_SECONDS)
        waited = True
        stdout, stderr, exit_status = execute_command(cmd, return_exit_status=True)
        job_id = _read_printed_job_id(stdout, cluster_soft)
    if waited and len(stdout):
        logger.info('The job was submitted after waiting for the per-user job cap to clear.')
    if job_id:
        if stderr:
            logger.warning(f'Job {job_id} was submitted, and the submit command also printed:\n{stderr}')
        return 'running', job_id
    if _is_pbs_refusal(cluster_soft, stderr):
        if any(PBS_REFUSALS[0] in err_line for err_line in stderr):
            raise ValueError(f'Got the following error when trying to submit job:\n{stderr}. Please check your submit script')
        raise ValueError('PBS job submission attempted from a compute node. Submit jobs from the login server.')
    if exit_status in NEVER_SUBMITTED_EXIT_STATUSES:
        logger.error(f'The submit command "{submit_cmd}" could not be run (exit status {exit_status}), so the job in '
                     f'{path} was not submitted. stderr was:\n{stderr}')
        return ('errored', '') if stdout else (None, None)
    recovered = recover_submission(path, submit_filename=submit_filename, ignored_job_ids=ignored_job_ids)
    if recovered is not None:
        return recovered
    if not len(stdout):
        return None, None
    if len(stderr) > 0 or len(stdout) == 0:
        logger.warning(f'Got the following error when trying to submit job:\n{stderr}.')
        job_status = 'errored'
    else:
        job_id = _determine_job_id(stdout=stdout, cluster_soft=cluster_soft)
    job_status = 'running' if job_id else job_status
    return job_status, job_id


def recover_submission(path: str,
                       submit_filename: str | None = None,
                       ignored_job_ids: tuple[str, ...] = (),
                       expected_name: str | None = '',
                       ) -> tuple[str, str | None] | None:
    """
    Look in the local queue for a job whose submission gave no job ID.

    Args:
        path (str): The job's folder path.
        submit_filename (str, optional): The submit script file name.
        ignored_job_ids (tuple[str, ...], optional): The IDs of earlier jobs with the same name and folder.
        expected_name (str | None, optional): Restart name from ARC; None means unnamed, '' uses the server script.

    Returns:
        tuple[str, str | None] | None: See :meth:`arc.job.lost_submission.SubmissionLookup.recover`.
    """
    cluster_soft = servers['local']['cluster_soft']
    return SubmissionLookup(run=lambda command: execute_command(command, return_exit_status=True,
                                                                timeout=configured_queue_query_timeout()),
                            server='local',
                            cluster_soft=cluster_soft,
                            status_command=check_status_command.get(cluster_soft),
                            path=path,
                            submit_filename=submit_filename or submit_filenames.get(cluster_soft, ''),
                            ignored_job_ids=ignored_job_ids, expected_name=expected_name).recover()


def _is_pbs_refusal(cluster_soft: str, stderr: list[str]) -> bool:
    """
    Whether PBS refused a submission for a reason that ``submit_job()`` raises.

    Args:
        cluster_soft (str): The server cluster software.
        stderr (list[str]): The stderr got from submitting a job.

    Returns:
        bool: Whether the submission was refused.
    """
    return cluster_soft.lower() == 'pbs' and any(phrase in line for line in stderr for phrase in PBS_REFUSALS)


def _read_printed_job_id(stdout: list[str], cluster_soft: str) -> str:
    """
    Read the job ID a submission printed, if it printed one.

    Args:
        stdout (list[str]): The stdout got from submitting a job.
        cluster_soft (str): The server cluster software.

    Returns:
        str: The job ID, empty if stdout holds none. A site banner is not an ID, and may stand before one.
    """
    for i in range(len(stdout)):
        try:
            job_id = _determine_job_id(stdout=stdout[i:], cluster_soft=cluster_soft)
        except (IndexError, ValueError):
            continue
        if is_job_id(job_id):
            return job_id
    return ''


def _determine_job_id(stdout: list[str],
                      cluster_soft: str | None = None
                      ) -> str:
    """
    Determine the job ID right after it was submitted from the stdout.

    Args:
        stdout (list[str]): The stdout got from submitting a job.
        cluster_soft (str, optional): The server cluster software.

    Returns:
        str: The determined job ID.
    """
    job_id = ''
    cluster_soft = cluster_soft or servers['local']['cluster_soft']
    cluster_soft = cluster_soft.lower() if cluster_soft is not None else None
    if cluster_soft in ['oge', 'sge'] and 'submitted' in stdout[0].lower():
        job_id = stdout[0].split()[2]
    elif cluster_soft == 'slurm' and 'submitted' in stdout[0].lower():
        job_id = stdout[0].split()[3]
    elif cluster_soft == 'pbs':
        job_id = stdout[0].split('.')[0]
    elif cluster_soft == 'htcondor' and 'submitting' in stdout[0].lower():
        if len(stdout) and len(stdout[1].split()) and len(stdout[1].split()[-1].split('.')):
            job_id = stdout[1].split()[-1].split('.')[0]
    else:
        raise ValueError(f'Unrecognized cluster software: {cluster_soft}')
    return job_id


def get_last_modified_time(file_path_1: str,
                           file_path_2: str | None = None,
                           ) -> datetime.datetime | None:
    """
    Returns the last modified time of ``file_path_1`` if the file exists,
    else returns the last modified time of ``file_path_2`` if the file exists.

    Args:
        file_path_1 (str): The path to file 1.
        file_path_2 (str, optional): The path to file 2.
    """
    timestamp = None
    if os.path.isfile(file_path_1):
        try:
            timestamp = os.stat(file_path_1).st_mtime
        except (IOError, OSError):
            pass
    if timestamp is None and file_path_2 is not None:
        try:
            timestamp = os.stat(file_path_2).st_mtime
        except (IOError, OSError):
            return None
    return datetime.datetime.fromtimestamp(timestamp) if timestamp is not None else None


def write_file(file_path: str, file_string: str) -> None:
    """
    Write ``file_string`` as the file's content in ``file_path``.

    Args:
        file_path (str): The file path.
        file_string (str): The content to be written into the file.
    """
    with open(file_path, 'w') as f:
        f.write(file_string)


def rename_output(local_file_path: str,
                  software: str,
                  ) -> None:
    """
    Rename the output file to "output.out" for consistency between software.

    Args:
        local_file_path (str): The full path to the output.out file.
        software (str): The software used for the job by which the original output file name was determined.
    """
    software = software.lower()

    for i in range(5):
        if not os.path.isfile(local_file_path) \
                and not os.path.isfile(os.path.join(os.path.dirname(local_file_path), output_filenames[software])):
            # Wait for file to be transferred on the server (the head node might be busy).
            time.sleep(6)
        else:
            break
    else:
        # Nothing to rename.
        return None

    if os.path.isfile(os.path.join(os.path.dirname(local_file_path), output_filenames[software])):
        shutil.move(src=os.path.join(os.path.dirname(local_file_path), output_filenames[software]), dst=local_file_path)


def change_mode(mode: str,
                file_name: str,
                recursive: bool = False,
                path: str = '',
                ) -> None:
    """
    Change the mode of a file or a directory.

    Args:
        mode (str): The mode change to be applied, can be either octal or symbolic.
        file_name (str): The path to the file or the directory to be changed.
        recursive (bool, optional): Whether to recursively change the mode to all files
                                    under a directory. ``True`` for recursively change.
        path (str, optional): The directory path at which the command will be executed.
    """
    if os.path.isfile(path):
        path = os.path.dirname(path)
    recursive = ' -R' if recursive else ''
    command = [f'cd "{path}"'] if path else []
    command.append(f'chmod{recursive} {mode} {file_name}')
    execute_command(command=command)


def delete_all_local_arc_jobs(jobs: list[str | int] | None = None) -> None:
    """
    Delete all ARC-spawned jobs (with job name starting with `a` and a digit) from the local server.
    Make sure you know what you're doing, so unrelated jobs won't be deleted...
    Useful when terminating ARC while some (ghost) jobs are still running.

    Args:
        jobs (list[str | int], optional): Specific ARC job IDs to delete.

    Raises:
        QueueQueryError: If the queue status command keeps failing, so the jobs to delete are unknown.
    """
    server = 'local'
    if server in servers:
        print('\nDeleting all ARC jobs from local server...')
        cmd = check_status_command[servers[server]['cluster_soft']]
        stdout = run_queue_query(lambda: execute_command(cmd, no_fail=True, return_exit_status=True,
                                                         timeout=configured_queue_query_timeout()),
                                 server=server,
                                 missing_command_reads_empty=True)
        for status_line in stdout:
            s = re.search(r' a\d+', status_line)
            if s is not None:
                job_name = s.group()[1:]
                cluster_soft = servers[server]['cluster_soft'].lower()
                server_job_id = None
                if jobs is None or job_name in jobs:
                    if cluster_soft == 'slurm':
                        server_job_id = status_line.split()[0]
                        delete_job(server_job_id)
                    elif cluster_soft == 'pbs':
                        server_job_id = status_line.split()[0]
                        delete_job(server_job_id)
                    elif cluster_soft in ['oge', 'sge']:
                        delete_job(job_name)
                    elif cluster_soft == 'htcondor':
                        server_job_id = status_line.split()[0].split('.')[0]
                        delete_job(server_job_id)
                    else:
                        raise ValueError(f'Unrecognized cluster software {cluster_soft}.')
                    aux_text = f' ({server_job_id} on server)' if server_job_id is not None else ''
                    print(f'deleted job {job_name}{aux_text}.')
        print('\ndone.')
