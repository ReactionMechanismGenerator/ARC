"""
A module for finding a job in the queue after its submission gave ARC no job ID.

A scheduler can accept a job while its answer is lost: the connection drops, or the submit command prints nothing.
Submitting such a job again puts two copies of it in the queue, which may write the same files. ``SubmissionLookup``
therefore looks for the job before ARC submits it again. The local and the SSH submissions both use it.

A job name such as ``a12`` is not unique, since two ARC runs can both use it, and a folder is used again when a
conformer or a TS guess job is rerun. Only the two together identify a job.
"""

import re
import shlex
import time
from collections.abc import Callable
from typing import NamedTuple

import paramiko

from arc.common import get_logger
from arc.exceptions import QueueQueryError, ServerError
from arc.job.queue_status import configured_lost_submission_wait, run_queue_query


logger = get_logger()

SUBMISSION_UNKNOWN = 'submission_unknown'
FOLDER_MARKER = 'ARC_JOB_FOLDER'
MIN_CUT_NAME_LENGTH = 8
MAX_ASKED_JOBS = 20
"""
The most jobs that one look in the queue asks for their folder. Two looks, each with one list and 20 questions, and one
question for the job's own folder are at most 43 commands, over one open connection, if each command answers at once and
no job leaves the queue meanwhile. The cap limits the processes on a login node.
"""
NAME = r'("[^"\n]*"|\'[^\'\n]*\'|\S+)'
NEVER = r'(?!)'


class Dialect(NamedTuple):
    """
    How a scheduler names a job and its folder.

    ``row_id`` captures a job ID in the first field of a status line, without a server, task or process suffix.
    ``details`` is the command that shows one job, and ``folder`` and ``name`` capture the job's submission folder and
    its full name in what that command prints. ``directive`` captures the job's name in a submit script.
    Slurm and HTCondor show the folder a job works in, which its script can set: ``sets_folder`` matches such a line.
    ``script_folder`` captures the folder of the submit script, which Slurm shows too.
    The form of HTCondor's ``details`` is taken from its manual, not from the answers of a real queue.
    """
    status_program: str
    details: str
    row_id: str
    folder: str
    name: str
    directive: str
    sets_folder: str = NEVER
    script_folder: str = NEVER


GRID_ENGINE = Dialect(status_program='qstat',
                      details='qstat -j {job_id}',
                      row_id=r'(\d+)$',
                      folder=r'^sge_o_workdir:\s+(.+)$',
                      name=r'^job_name:\s+(.+)$',
                      directive=r'^#\$\s+(?:.*?\s)?-N\s*' + NAME)
DIALECTS = {'slurm': Dialect(status_program='squeue',
                             details='scontrol show job {job_id}',
                             row_id=r'(\d+)(?:[_+].*)?$',
                             folder=r'^\s*WorkDir=(.+)$',
                             name=r'\bJobName=(.+)$',
                             directive=r'^#SBATCH\s+(?:.*?\s)?(?:-J\s*|--job-name(?:=|\s+))' + NAME,
                             sets_folder=r'^#SBATCH\s+(?:.*?\s)?(?:-D|--chdir[=\s])',
                             script_folder=r'^\s*Command=(/.*)/'),
            'pbs': Dialect(status_program='qstat',
                           details='qstat -f {job_id}',
                           row_id=r'(\d+(?:\[\d*\])?)(?:\..*)?$',
                           folder=r'\bPBS_O_WORKDIR=(.+?)(?=,\w+=|$)',
                           name=r'^\s*Job_Name = (.+)$',
                           directive=r'^#PBS\s+(?:.*?\s)?-N\s*' + NAME),
            'oge': GRID_ENGINE,
            'sge': GRID_ENGINE,
            'htcondor': Dialect(status_program='condor_q',
                                details='condor_q {job_id} -long -attributes Iwd,JobName',
                                row_id=r'(\d+)(?:\.\d*)?$',
                                folder=r'^Iwd = "(.*)"$',
                                name=r'^JobName = "(.*)"$',
                                directive=r'^\s*(?:\+|MY\.)JobName\s*=\s*' + NAME,
                                sets_folder=r'(?i)^\s*initialdir\s*='),
            }


class SubmissionLookup(object):
    """
    Look in a server's queue for a job whose submission gave no job ID.

    Args:
        run (Callable[[str], tuple[list | None, list | None, int | None]]): Runs a shell command on the server, and
                                                                            returns its (stdout, stderr, exit status).
        server (str): The server name.
        cluster_soft (str): The server's cluster software.
        status_command (str | None): The user's ``check_status_command`` for it.
        path (str): The folder on the server the job was submitted from.
        submit_filename (str): The name of the submit script in that folder.
        ignored_job_ids (tuple[str, ...], optional): The IDs of earlier jobs with the same name and folder.
        expected_name (str | None, optional): Restart name from ARC; None means unnamed, '' uses the server script.
    """

    def __init__(self,
                 run: Callable[[str], tuple[list | None, list | None, int | None]],
                 server: str,
                 cluster_soft: str,
                 status_command: str | None,
                 path: str,
                 submit_filename: str,
                 ignored_job_ids: tuple[str, ...] = (),
                 expected_name: str | None = '',
                 ):
        self.run = run
        self.server = server
        self.cluster_soft = cluster_soft.lower()
        self.status_command = status_command
        self.path = path
        self.submit_filename = submit_filename
        self.ignored_job_ids = {re.match(r'\d*(?:\[\])?', str(job_id)).group() for job_id in ignored_job_ids}
        self.job_name = None
        self.sets_folder = False
        self.expected_name = expected_name

    def recover(self) -> tuple[str, str | None] | None:
        """
        Look for the job, and look once more after ``lost_submission_wait`` seconds if it is not in the queue.

        Returns:
            tuple[str, str | None] | None: ``('running', job_id)`` if the job is in the queue,
                                           ``(SUBMISSION_UNKNOWN, None)`` if there was no usable answer, so the job
                                           must not be submitted again, and ``None`` if it was not found twice.
        """
        try:
            try:
                folders = self.read_submission()
            except QueueQueryError:
                _, errors, status = self.run(f'LC_ALL=C ls -d -- {shlex.quote(self.path)}')
                if status == 2 and errors and all(line.rstrip().endswith(': No such file or directory')
                                                  for line in errors):
                    return None
                raise
            job_id = self.find_job(folders)
            if job_id is None:
                time.sleep(configured_lost_submission_wait())
                job_id = self.find_job(folders)
        except (ServerError, OSError, paramiko.SSHException) as e:
            logger.warning(f'ARC has no job ID for a job on {self.server} from {self.path}, and could not tell '
                           f'whether the job is in the queue. It is not submitted again. Got: {e}')
            return SUBMISSION_UNKNOWN, None
        if job_id is None:
            return None
        logger.info(f'ARC had no job ID for a job on {self.server}, but the job is in the queue: '
                    f'ARC tracks it as job {job_id} (from {self.path}).')
        return 'running', job_id

    def read_submission(self) -> set[str]:
        """
        Read what the job was submitted with, on the server: its folder, and the name its submit script gives it.

        Sets ``job_name``, to ``None`` if the script does not set exactly one name, and ``sets_folder``, whether the
        script gives the job another folder to work in.

        Raises:
            QueueQueryError: If the folder could not be read.

        Returns:
            set[str]: The folder's path as ARC used it, and with its links resolved.
        """
        lines = self.query(f'cd -- {shlex.quote(self.path)} && echo {FOLDER_MARKER} && pwd && pwd -P '
                           f'&& (cat -- {shlex.quote(self.submit_filename)} || true)')
        start = lines.index(FOLDER_MARKER) + 1 if FOLDER_MARKER in lines else len(lines)
        folders, script = set(lines[start:start + 2]), lines[start + 2:]
        if not folders:
            raise self.no_answer(f'could not read the folder {self.path}')
        names = {match.group(1).strip('"\'') for match in (re.search(self.dialect().directive, line)
                                                           for line in script) if match}
        self.job_name = names.pop() if len(names) == 1 else None
        self.sets_folder = any(re.search(self.dialect().sets_folder, line) for line in script)
        if self.expected_name != '':
            self.job_name = self.expected_name
        return folders

    def find_job(self, folders: set[str]) -> str | None:
        """
        Look once for the job in the queue.

        Only the jobs shown under the job's name are asked for their folder. If the name is not known, or the status
        command does not show names, each of the user's jobs is asked, up to ``MAX_ASKED_JOBS``.
        A job that left the queue before it was asked is skipped.

        Args:
            folders (set[str]): The accepted spellings of the job's folder.

        Raises:
            QueueQueryError: If the queue did not answer, a job in it shows no folder, several jobs match, too many
                             jobs can be this one, or no job matches and a job of this name works in a folder that its
                             script may set.

        Returns:
            str | None: The job ID, or ``None`` if the job is not in the queue.
        """
        rows, names_shown = self.list_queue()
        by_name = self.job_name is not None and names_shown
        candidates = [job_id for job_id, lines in rows.items() if job_id not in self.ignored_job_ids
                      and (not by_name or any(shows_name(fields, self.job_name) for fields in lines))]
        if len(candidates) > MAX_ASKED_JOBS:
            raise self.no_answer(f'the list holds {len(rows)} jobs, {len(candidates)} of them can be this one, and ARC '
                                 f'asks at most {MAX_ASKED_JOBS} for their folder')
        matches, possible = list(), None
        for job_id in candidates:
            try:
                shown_folders, name, shows_script = self.read_details(job_id)
            except QueueQueryError:
                if job_id not in self.list_queue()[0]:
                    continue
                raise
            name_fits = None in (name, self.job_name) or name == self.job_name
            if folders & shown_folders:
                if self.expected_name != '' and None in (name, self.job_name):
                    raise self.no_answer(f'cannot compare the expected and queued names for job {job_id}')
                if name_fits:
                    matches.append(job_id)
            elif name_fits and self.sets_folder and not shows_script:
                possible = possible or (f'job {job_id} works in {", ".join(sorted(shown_folders))}, and the submit '
                                        f'script in {self.path} sets the folder to work in, so this can be the job')
        if len(matches) > 1:
            raise self.no_answer(f'jobs {", ".join(matches)} all match')
        if possible and not matches:
            raise self.no_answer(possible)
        return matches[0] if matches else None

    def list_queue(self) -> tuple[dict[str, list[list[str]]], bool]:
        """
        List the user's jobs with their own status command.

        Raises:
            QueueQueryError: If the queue did not answer.

        Returns:
            tuple[dict[str, list[list[str]]], bool]:
                - The fields of each line of a job, keyed by its job ID. The tasks of an array are one job.
                - Whether the listing shows job names.
        """
        dialect = self.dialect()
        if not self.status_command:
            raise self.no_answer(f'there is no check_status_command for {self.cluster_soft}')
        rows, names_shown = dict(), 'JobName' in self.status_command
        for line in self.query(self.status_command):
            fields = line.split()
            match = re.match(dialect.row_id, fields[0]) if fields else None
            if match:
                rows.setdefault(re.sub(r'\[\d+\]', '[]', match.group(1)), list()).append(fields[1:])
            elif any(re.fullmatch(r'(?:job_?)?name', field, re.IGNORECASE) for field in fields):
                names_shown = True
        return rows, names_shown

    def read_details(self, job_id: str) -> tuple[set[str], str | None, bool]:
        """
        Ask the scheduler for the folders and the full name of a job. ``qstat -f`` breaks a long line and continues it
        after a tab, so such lines are joined first.

        Args:
            job_id (str): The job ID.

        Raises:
            QueueQueryError: If the scheduler did not answer, or gave no folder.

        Returns:
            tuple[set[str], str | None, bool]:
                - The folders. The processes of one HTCondor cluster can have different ones.
                - The name, ``None`` if it is not shown.
                - Whether the folder of the job's submit script is one of the folders.
        """
        dialect = self.dialect()
        command = details_command(self.status_command, dialect, job_id)
        if command is None:
            raise self.no_answer(f'ARC cannot make the command that shows a job out of the check_status_command '
                                 f'{self.status_command}')
        text = '\n'.join(self.query(command)).replace('\n\t', '')
        folders = {folder.replace('\\,', ',').strip() for folder in re.findall(dialect.folder, text, re.MULTILINE)}
        script_folders = set(re.findall(dialect.script_folder, text, re.MULTILINE))
        names = {name.strip() for name in re.findall(dialect.name, text, re.MULTILINE)}
        if not folders:
            raise self.no_answer(f'the scheduler gave no folder for job {job_id}')
        return folders | script_folders, names.pop() if len(names) == 1 else None, bool(script_folders)

    def query(self, command: str) -> list[str]:
        """
        Run a command on the server, retrying it while it fails.

        Args:
            command (str): The command.

        Raises:
            QueueQueryError: If every attempt failed.

        Returns:
            list[str]: The lines it printed.
        """
        def run():
            answer = self.run(command)
            if self.expected_name != '' and answer[2] is None:
                raise self.no_answer('the command returned no exit status')
            return answer
        return [line.rstrip('\r\n') for line in run_queue_query(run, server=self.server)]

    def dialect(self) -> Dialect:
        """
        Get how the server's scheduler names a job and its folder.

        Raises:
            QueueQueryError: If ARC does not know the scheduler.

        Returns:
            Dialect: The scheduler's commands and patterns.
        """
        if self.cluster_soft not in DIALECTS:
            raise self.no_answer(f'ARC cannot look for a job on {self.cluster_soft}')
        return DIALECTS[self.cluster_soft]

    def no_answer(self, reason: str) -> QueueQueryError:
        """
        Make the error for a lookup that has no usable answer.

        Args:
            reason (str): What is missing.

        Returns:
            QueueQueryError: The error.
        """
        return QueueQueryError(f'No usable answer from the queue on {self.server}: {reason}.',
                               server=self.server, output=reason)


def is_job_id(text: object) -> bool:
    """
    Check whether what was read from the answer to a submission is a job ID, and not a word of a banner.

    Args:
        text (object): The text, e.g., ``4242``, a PBS array's ``4242[]``, or an SGE array's ``4242.1-10:1``.

    Returns:
        bool: Whether it is a job ID.
    """
    return re.fullmatch(r'\d+(?:\[\d*\]|\.\d+-\d+:\d+)?', str(text).strip()) is not None


def read_printed_job_id(stdout: list[str], cluster_soft: str) -> str:
    """
    Read the job ID a submission printed, if it printed one.

    The last line is read first, since a site banner stands before the ID.

    Args:
        stdout (list[str]): The stdout got from submitting a job.
        cluster_soft (str): The server cluster software.

    Returns:
        str: The job ID, empty if stdout holds none.
    """
    for i in reversed(range(len(stdout))):
        try:
            job_id = determine_job_id(stdout=stdout[i:], cluster_soft=cluster_soft)
        except (IndexError, ValueError):
            continue
        if is_job_id(job_id):
            return job_id
    return ''


def determine_job_id(stdout: list[str], cluster_soft: str) -> str:
    """
    Determine the job ID right after it was submitted from the stdout.

    PBS prints the ID alone on its line, before the server's name, so a line of several words or a date is not an ID.

    Args:
        stdout (list[str]): The stdout got from submitting a job.
        cluster_soft (str): The server cluster software.

    Returns:
        str: The determined job ID.
    """
    job_id = ''
    cluster_soft = cluster_soft.lower()
    if cluster_soft in ['oge', 'sge'] and 'submitted' in stdout[0].lower():
        job_id = stdout[0].split()[2]
    elif cluster_soft == 'slurm' and 'submitted' in stdout[0].lower():
        job_id = stdout[0].split()[3]
    elif cluster_soft == 'pbs':
        if re.fullmatch(r'\d+(?:\[\d*\])?(?:\.\S*[a-zA-Z]\S*)?', stdout[0].strip()):
            job_id = stdout[0].strip().split('.')[0]
    elif cluster_soft == 'htcondor' and 'submitting' in stdout[0].lower():
        if len(stdout) and len(stdout[1].split()) and len(stdout[1].split()[-1].split('.')):
            job_id = stdout[1].split()[-1].split('.')[0]
    else:
        raise ValueError(f'Unrecognized cluster software: {cluster_soft}')
    return job_id


def shows_name(fields: list[str], job_name: str) -> bool:
    """
    Check whether a status line shows a job's name, in one field or, if the name holds spaces, in neighbouring ones.

    Args:
        fields (list[str]): The fields of the line.
        job_name (str): The job's full name.

    Returns:
        bool: Whether the line shows the name.
    """
    return any(is_shown_name(' '.join(fields[start:end]), job_name) for start in range(len(fields))
               for end in range(start + 1, start + 1 + len(job_name.split())))


def is_shown_name(shown: str, job_name: str) -> bool:
    """
    Check whether a text shows a job's name, in full or cut to the width of its column. ``squeue`` cuts a name at 8
    characters (``MIN_CUT_NAME_LENGTH``), ``qstat`` at 10 or more.

    Args:
        shown (str): The text, with single spaces. PBS may end a cut name with ``*``.
        job_name (str): The job's full name.

    Returns:
        bool: Whether the text shows the name.
    """
    name, shortest = (' '.join(text.split()) for text in (job_name, job_name[:MIN_CUT_NAME_LENGTH]))
    start = shown.rstrip('*')
    return shown == name or len(start) >= len(shortest) and name.startswith(start)


def details_command(status_command: str, dialect: Dialect, job_id: str) -> str | None:
    """
    Make the command that shows one job out of the user's status command.

    The path of the status program and all that stands before it are kept, e.g., ``export SGE_ROOT=/opt/sge;``,
    ``module load slurm &&`` or ``ssh login "``. An open quote is closed.

    Args:
        status_command (str): The user's ``check_status_command``.
        dialect (Dialect): The scheduler's commands.
        job_id (str): The job ID.

    Returns:
        str | None: The command, or ``None`` if the status command does not call the scheduler's status program.
    """
    match = re.search(rf'(?:^|[\s;&|("\'])((?:[^\s;&|("\']*/)?){dialect.status_program}(?=[\s;&|)"\']|$)',
                      status_command)
    if match is None:
        return None
    before = status_command[:match.end(1)]
    command = before + dialect.details.format(job_id=re.sub(r'([\[\]])', r'\\\1', job_id))
    return command + ''.join(quote for quote in '"\'' if before.count(quote) % 2)
