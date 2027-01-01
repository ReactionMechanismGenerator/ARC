#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.job.pipe_run module
"""

import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock

import arc.job.local as local_module
from arc.job.ssh import SUBMISSION_CAP_WAIT_SECONDS
from arc.job.adapters.mockter import MockAdapter
from arc.job.pipe import pipe_run as pipe_run_module
from arc.job.pipe.pipe_state import (TASK_FAMILY_TO_JOB_TYPE, TaskState, TaskStateRecord, PipeRunState, TaskSpec,
                                     get_task_attempt_dir, read_task_state, update_task_state)
from arc.job.pipe.pipe_run import (PipeRun, SCHEDULER_JOB_GONE, build_rotor_scan_1d_tasks, build_species_leaf_task,
                                   is_stale_ts_task, local_cpu_budget, local_worker_limit, worker_cpu_cores)
import arc.parser.parser as parser
from arc.testing.qchem_outputs import qchem_chain_failures, qchem_irc_truncations
from arc.common import ARC_PATH, ARC_TESTING_PATH
from arc.level import Level
from arc.output import _parse_scan_constraints
from arc.species import ARCSpecies
from arc.species.converter import str_to_xyz
from arc.species.species import TSGuess


def _repo_pipe_submit():
    """A copy of the pipe submit templates in the repository's ``arc/settings/submit.py``, without any user overlay."""
    spec = importlib.util.spec_from_file_location('_repo_submit_settings',
                                                  os.path.join(ARC_PATH, 'arc', 'settings', 'submit.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.pipe_submit)


def _make_spec(task_id, label='H2O', smiles='O', task_family='conf_opt',
               engine='mockter', level=None, required_cores=1, required_memory_mb=512):
    """Helper to create a TaskSpec for testing."""
    spc = ARCSpecies(label=label, smiles=smiles)
    return TaskSpec(
        task_id=task_id,
        task_family=task_family,
        owner_type='species',
        owner_key=label,
        input_fingerprint=f'{task_id}_fp',
        engine=engine,
        level=level or {'method': 'mock', 'basis': 'mock'},
        required_cores=required_cores,
        required_memory_mb=required_memory_mb,
        input_payload={'species_dicts': [spc.as_dict()]},
        ingestion_metadata={'conformer_index': 0},
    )


class TestAdapterPipeRejection(unittest.TestCase):

    def test_execute_pipe_raises_value_error(self):
        job = MockAdapter(
            execution_type='incore', job_type='sp',
            level=Level(method='mock', basis='mock'),
            project='test',
            project_directory=os.path.join(tempfile.gettempdir(), 'pipe_reject_test'),
            species=[ARCSpecies(label='H2O', smiles='O')],
            testing=True)
        job.execution_type = 'pipe'
        with self.assertRaises(ValueError):
            job.execute()


class TestPipeRunStaging(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_run_stage_')
        self.tasks = [_make_spec(f'task_{i}') for i in range(3)]
        self.run = PipeRun(
            project_directory=self.tmpdir, run_id='test_001',
            tasks=self.tasks, cluster_software='slurm', max_attempts=3)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_stage_creates_directory_tree(self):
        self.run.stage()
        for task in self.tasks:
            task_dir = os.path.join(self.run.pipe_root, 'tasks', task.task_id)
            self.assertTrue(os.path.isfile(os.path.join(task_dir, 'spec.json')))
            self.assertTrue(os.path.isfile(os.path.join(task_dir, 'state.json')))

    def test_stage_sets_status(self):
        self.run.stage()
        self.assertEqual(self.run.status, PipeRunState.STAGED)

    def test_run_json_written(self):
        self.run.stage()
        run_path = os.path.join(self.run.pipe_root, 'run.json')
        self.assertTrue(os.path.isfile(run_path))
        with open(run_path) as f:
            data = json.load(f)
        self.assertEqual(data['run_id'], 'test_001')
        self.assertEqual(data['status'], 'STAGED')

    def test_run_json_has_rich_metadata(self):
        """run.json includes homogeneous task_family, engine, level, and timestamps."""
        self.run.stage()
        with open(os.path.join(self.run.pipe_root, 'run.json')) as f:
            data = json.load(f)
        self.assertEqual(data['task_family'], 'conf_opt')
        self.assertEqual(data['engine'], 'mockter')
        self.assertEqual(data['level'], {'method': 'mock', 'basis': 'mock'})
        self.assertIsNotNone(data['created_at'])
        self.assertIsNone(data['submitted_at'])
        self.assertIsNone(data['scheduler_job_id'])


class TestPipeRunFromDir(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_run_fromdir_')
        self.tasks = [_make_spec(f'task_{i}') for i in range(2)]
        self.run = PipeRun(
            project_directory=self.tmpdir, run_id='restore_test',
            tasks=self.tasks, cluster_software='pbs',
            max_workers=50, max_attempts=5)
        self.run.stage()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_from_dir_reconstructs(self):
        restored = PipeRun.from_dir(self.run.pipe_root)
        self.assertEqual(restored.run_id, 'restore_test')
        self.assertEqual(restored.cluster_software, 'pbs')
        self.assertEqual(restored.max_workers, 50)
        self.assertEqual(restored.status, PipeRunState.STAGED)
        self.assertEqual(len(restored.tasks), 2)

    def test_from_dir_rich_metadata(self):
        restored = PipeRun.from_dir(self.run.pipe_root)
        self.assertIsNotNone(restored.created_at)
        self.assertIsNone(restored.scheduler_job_id)


class TestPipeRunWriteSubmitScript(unittest.TestCase):

    def setUp(self):
        pipe_run_module._warned_template_keys.clear()
        self.addCleanup(pipe_run_module._warned_template_keys.clear)
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_submit_script_')

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _make_run(self, cluster_software, max_workers=10, n_tasks=None):
        n = n_tasks if n_tasks is not None else max_workers
        tasks = [_make_spec(f't_{i}') for i in range(n)]
        run = PipeRun(project_directory=self.tmpdir, run_id='sub_test',
                      tasks=tasks, cluster_software=cluster_software,
                      max_workers=max_workers)
        run.stage()
        return run

    def test_slurm_content(self):
        run = self._make_run('slurm', max_workers=25, n_tasks=25)
        path = run.write_submit_script()
        self.assertTrue(os.path.isfile(path))
        with open(path) as f:
            content = f.read()
        self.assertIn('#!/bin/bash -l', content)
        self.assertIn('#SBATCH --array=1-25', content)
        self.assertIn('WORKER_ID=$SLURM_ARRAY_TASK_ID', content)
        self.assertIn('-m arc.scripts.pipe_worker', content)

    def test_pbs_content(self):
        run = self._make_run('pbs', max_workers=8, n_tasks=8)
        path = run.write_submit_script()
        with open(path) as f:
            content = f.read()
        self.assertIn('#PBS -J 1-8', content)
        self.assertIn('WORKER_ID="$PBS_ARRAY_INDEX"', content)

    def test_htcondor_content(self):
        run = self._make_run('htcondor', max_workers=12, n_tasks=12)
        path = run.write_submit_script()
        self.assertEqual(os.path.basename(path), 'submit.sub')
        with open(path) as f:
            content = f.read()
        self.assertIn('queue 12', content)

    def _arc_root(self):
        """The directory containing the ``arc`` package that is running this test."""
        return os.path.dirname(os.path.dirname(os.path.abspath(sys.modules['arc'].__file__)))

    def _render(self, cluster_software, run_id='root_test'):
        tasks = [_make_spec(f't_{i}') for i in range(2)]
        run = PipeRun(project_directory=self.tmpdir, run_id=run_id, tasks=tasks,
                      cluster_software=cluster_software, max_workers=2)
        run.stage()
        with open(run.write_submit_script()) as f:
            return f.read()

    def test_shell_templates_put_the_arc_root_first_on_pythonpath_before_the_worker(self):
        """Every shell template exports the driver's ARC root on PYTHONPATH before the worker starts."""
        for soft in ('slurm', 'pbs', 'sge', 'local'):
            with self.subTest(cluster_software=soft):
                lines = self._render(soft, run_id=f'root_{soft}').splitlines()
                export_idx = next(i for i, line in enumerate(lines) if line.lstrip().startswith('export PYTHONPATH='))
                worker_idx = next(i for i, line in enumerate(lines) if '-m arc.scripts.pipe_worker' in line)
                self.assertLess(export_idx, worker_idx)
                self.assertEqual(shlex.split(lines[export_idx])[1],
                                 f'PYTHONPATH={self._arc_root()}${{PYTHONPATH:+:$PYTHONPATH}}')
                self.assertFalse(any(line.lstrip().startswith('cd ') for line in lines))

    def test_arc_root_follows_pre_cmd_and_env_setup(self):
        """A pre_cmd or an engine env_setup cannot displace the ARC root, because it is exported after them."""
        pipe = dict(pipe_run_module.pipe_settings,
                    pre_cmd='export PYTHONPATH=/somewhere/else',
                    env_setup={'mockter': 'export MOCKTER_FLAG=1'})
        with unittest.mock.patch.object(pipe_run_module, 'pipe_settings', pipe):
            content = self._render('pbs', run_id='root_order')
        self.assertLess(content.index('export PYTHONPATH=/somewhere/else'), content.index('MOCKTER_FLAG=1'))
        self.assertLess(content.index('MOCKTER_FLAG=1'), content.rindex('export PYTHONPATH='))

    def test_arc_root_with_spaces_and_quotes_is_quoted(self):
        """An ARC root containing spaces or quotes survives the shell script and the HTCondor environment line."""
        root = '/opt/my arc/it\'s "here"'
        with unittest.mock.patch.object(pipe_run_module, 'ARC_PATH', root):
            pbs = self._render('pbs', run_id='root_quote_pbs').splitlines()
            condor = self._render('htcondor', run_id='root_quote_condor')
        export_line = next(line for line in pbs if line.startswith('export PYTHONPATH='))
        self.assertEqual(shlex.split(export_line)[1], f'PYTHONPATH={root}${{PYTHONPATH:+:$PYTHONPATH}}')
        self.assertIn('environment = "PYTHONPATH=\'/opt/my arc/it\'\'s ""here""\'"', condor)

    def test_htcondor_sets_the_arc_root_in_the_job_environment(self):
        """HTCondor does not run env_setup, so its submit file carries the ARC root in its own environment line."""
        content = self._render('htcondor', run_id='root_condor')
        self.assertIn(f'environment = "PYTHONPATH=\'{self._arc_root()}\'"', content)
        self.assertLess(content.index('environment ='), content.index('queue '))

    def test_worker_imports_the_driver_arc_despite_a_shadowing_pythonpath(self):
        """The rendered preamble makes ``import arc`` resolve to the driver's ARC, whatever PYTHONPATH the shell has."""
        decoy = tempfile.mkdtemp(prefix='pipe_decoy_arc_')
        start_dir = tempfile.mkdtemp(prefix='pipe_start_dir_')
        self.addCleanup(shutil.rmtree, decoy, ignore_errors=True)
        self.addCleanup(shutil.rmtree, start_dir, ignore_errors=True)
        os.makedirs(os.path.join(decoy, 'arc'))
        with open(os.path.join(decoy, 'arc', '__init__.py'), 'w') as f:
            f.write('DECOY = True\n')
        with unittest.mock.patch.object(pipe_run_module, 'pipe_settings', dict()):
            lines = self._render('pbs', run_id='root_exec').splitlines()
        worker_idx = next(i for i, line in enumerate(lines) if '-m arc.scripts.pipe_worker' in line)
        probe = f'{shlex.quote(sys.executable)} -c "import arc, os; print(os.path.dirname(arc.__file__))"'
        script = '\n'.join(lines[:worker_idx] + [probe])
        env = dict(os.environ, PYTHONPATH=decoy, PBS_ARRAY_INDEX='1')
        result = subprocess.run(['bash', '-c', script], cwd=start_dir, env=env,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(os.path.realpath(result.stdout.strip()), os.path.realpath(os.path.join(self._arc_root(), 'arc')))

    def test_a_template_that_cannot_carry_the_arc_root_is_warned_about(self):
        """Rendering a template without ``{env_setup}`` (shell) or ``{arc_root}`` (HTCondor) logs a warning naming it."""
        repo_templates = _repo_pipe_submit()
        for soft, carrier in (('pbs', '{env_setup}'), ('slurm', '{env_setup}'), ('htcondor', '{arc_root}')):
            with self.subTest(cluster_software=soft):
                templates = dict(repo_templates)
                templates[soft] = repo_templates[soft].replace(carrier, '')
                with unittest.mock.patch.object(pipe_run_module, 'pipe_submit', templates):
                    with self.assertLogs('arc', level='WARNING') as context_manager:
                        self._render(soft, run_id=f'warn_{soft}')
                message = '\n'.join(context_manager.output)
                self.assertIn(f'"{soft}"', message)
                self.assertIn(carrier, message)

    def test_a_template_that_cannot_carry_the_arc_root_is_warned_about_once(self):
        """Rendering the same unsuitable template repeatedly logs its warning once, not on every render."""
        templates = _repo_pipe_submit()
        templates['pbs'] = templates['pbs'].replace('{env_setup}', '')
        with unittest.mock.patch.object(pipe_run_module, 'pipe_submit', templates):
            with self.assertLogs('arc', level='WARNING') as context_manager:
                self._render('pbs', run_id='warn_once_1')
                self._render('pbs', run_id='warn_once_2')
                self._render('pbs', run_id='warn_once_3')
        self.assertEqual(len([line for line in context_manager.output if '"pbs"' in line]), 1)

    def test_the_default_templates_render_without_an_arc_root_warning(self):
        """The repository's own templates all carry the ARC root, so rendering them logs no warning."""
        templates = _repo_pipe_submit()
        for soft in ('slurm', 'pbs', 'sge', 'htcondor', 'local'):
            with self.subTest(cluster_software=soft):
                with unittest.mock.patch.object(pipe_run_module, 'pipe_submit', templates):
                    with self.assertNoLogs('arc', level='WARNING'):
                        self._render(soft, run_id=f'nowarn_{soft}')

    def test_local_content(self):
        """A local pipe run renders a plain background worker pool, with no queue directives."""
        run = self._make_run('local', max_workers=4, n_tasks=4)
        path = run.write_submit_script()
        self.assertEqual(os.path.basename(path), 'submit.sh')
        with open(path) as f:
            content = f.read()
        self.assertIn('-m arc.scripts.pipe_worker', content)
        self.assertIn('for WORKER_ID in $(seq 1', content)
        self.assertIn('wait', content)
        self.assertIn('export OMP_NUM_THREADS=', content)
        self.assertIn('export ARC_PIPE_LOCAL_CPUS=', content)  # carries the capped budget to the worker
        self.assertNotIn('#SBATCH', content)
        self.assertNotIn('#PBS', content)

    def test_queue_scripts_do_not_export_local_worker_cpus(self):
        """Only the local template sets ARC_PIPE_LOCAL_CPUS, so queued workers keep ARC's default cores."""
        for soft in ('slurm', 'pbs', 'sge', 'htcondor'):
            tasks = [_make_spec(f't_{i}') for i in range(4)]
            run = PipeRun(project_directory=self.tmpdir, run_id=f'sub_{soft}',
                          tasks=tasks, cluster_software=soft, max_workers=4)
            run.stage()
            with open(run.write_submit_script()) as f:
                self.assertNotIn('ARC_PIPE_LOCAL_CPUS', f.read())

    def test_local_worker_count_is_capped_by_machine(self):
        """The local pool never exceeds what the machine can run concurrently."""
        run = self._make_run('local', max_workers=1000, n_tasks=1000)
        _, _, array_size = run._submission_resources()
        self.assertLessEqual(array_size, local_worker_limit(run.tasks[0].required_cores,
                                                            run.tasks[0].required_memory_mb))
        self.assertGreaterEqual(array_size, 1)

    def test_local_per_worker_cores_capped_by_cpu_budget(self):
        """A worker asking for more cores than the local CPU budget is capped at the budget.

        Otherwise a single worker's OMP/MKL/OPENBLAS thread exports would exceed the budget.
        """
        tasks = [_make_spec(f't{i}', required_cores=8) for i in range(4)]
        run = PipeRun(project_directory=self.tmpdir, run_id='budget_cap',
                      tasks=tasks, cluster_software='local', max_workers=4)
        run.stage()
        servers = {'local': {'cluster_soft': 'local', 'cpus': 4}}
        pipe = {'local_max_workers': None}
        with unittest.mock.patch.object(pipe_run_module, 'servers_dict', servers), \
                unittest.mock.patch.dict(pipe_run_module.settings, {'pipe_settings': pipe, 'servers': servers}):
            cpus, _, array_size = run._submission_resources()
        self.assertEqual(cpus, 4)                  # capped from 8 down to the 4-core budget
        self.assertLessEqual(cpus * array_size, 4)  # workers x cores stays within the budget

    def test_overwrite_is_safe(self):
        run = self._make_run('slurm')
        p1 = run.write_submit_script()
        p2 = run.write_submit_script()
        self.assertEqual(p1, p2)

    def test_unsupported_raises(self):
        run = self._make_run('mystery')
        with self.assertRaises(NotImplementedError):
            run.write_submit_script()

    def test_shell_script_is_executable(self):
        """Shell submit scripts (slurm/pbs/sge) have executable permissions."""
        import stat
        run = self._make_run('slurm')
        path = run.write_submit_script()
        mode = os.stat(path).st_mode
        self.assertTrue(mode & stat.S_IXUSR, 'slurm script should be user-executable')

    def test_htcondor_sub_not_executable(self):
        """HTCondor .sub files should not have executable bit set."""
        import stat
        run = self._make_run('htcondor')
        path = run.write_submit_script()
        mode = os.stat(path).st_mode
        self.assertFalse(mode & stat.S_IXUSR, '.sub should not be executable')


class TestPipeRunEnvPreamble(unittest.TestCase):
    """Tests for _build_env_preamble and env injection into submit scripts."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_env_preamble_')

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _make_run(self, cluster_software='slurm', n_tasks=3):
        tasks = [_make_spec(f't_{i}') for i in range(n_tasks)]
        run = PipeRun(project_directory=self.tmpdir, run_id='env_test',
                      tasks=tasks, cluster_software=cluster_software,
                      max_workers=n_tasks)
        run.stage()
        return run

    def test_ld_library_path_in_slurm_script(self):
        """LD_LIBRARY_PATH export appears in generated slurm submit script."""
        run = self._make_run('slurm')
        path = run.write_submit_script()
        with open(path) as f:
            content = f.read()
        self.assertIn('export LD_LIBRARY_PATH=', content)
        self.assertIn('export CONDA_PREFIX=', content)

    def test_ld_library_path_in_pbs_script(self):
        """LD_LIBRARY_PATH export appears in generated PBS submit script."""
        run = self._make_run('pbs')
        path = run.write_submit_script()
        with open(path) as f:
            content = f.read()
        self.assertIn('export LD_LIBRARY_PATH=', content)

    def test_ld_library_path_before_python(self):
        """LD_LIBRARY_PATH export appears before the python command."""
        run = self._make_run('slurm')
        path = run.write_submit_script()
        with open(path) as f:
            content = f.read()
        ld_pos = content.index('export LD_LIBRARY_PATH=')
        py_pos = content.index('-m arc.scripts.pipe_worker')
        self.assertLess(ld_pos, py_pos)

    def test_pre_cmd_injected(self):
        """User-configured pre_cmd appears in the submit script."""
        run = self._make_run('slurm')
        patched = {'pre_cmd': 'module load openbabel/3.1'}
        with unittest.mock.patch.dict('arc.job.pipe.pipe_run.pipe_settings', patched):
            path = run.write_submit_script()
        with open(path) as f:
            content = f.read()
        self.assertIn('module load openbabel/3.1', content)


    def test_local_scratch_follows_pipe_root_under_calcs(self):
        """Local runs scratch under scratch_base using pipe_root relative to <project>/calcs."""
        run = self._make_run('local')
        with unittest.mock.patch.dict('arc.job.pipe.pipe_run.pipe_settings', {'scratch_base': '/scratch'}):
            preamble = run._build_env_preamble()
        rel_root = os.path.relpath(run.pipe_root, os.path.join(self.tmpdir, 'calcs'))
        self.assertIn(f'export TMPDIR="/scratch/{rel_root}/$WORKER_ID"', preamble)

    def test_local_scratch_falls_back_to_run_id_when_project_moved(self):
        """A pipe_root outside the recorded project directory scratches under run_id, never a '..' path."""
        run = self._make_run('local')
        moved = tempfile.mkdtemp(prefix='pipe_env_moved_')
        self.addCleanup(shutil.rmtree, moved, ignore_errors=True)
        run.project_directory = moved
        with unittest.mock.patch.dict('arc.job.pipe.pipe_run.pipe_settings', {'scratch_base': '/scratch'}):
            preamble = run._build_env_preamble()
        self.assertIn('export TMPDIR="/scratch/env_test/$WORKER_ID"', preamble)
        self.assertNotIn('..', preamble)


class TestPipeRunQueueLimit(unittest.TestCase):
    """Tests that a pipe array shrinks to fit the per-user job limit of the queue."""

    CAP_LINE = "qsub: would exceed queue generic's per-user limit"

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_run_queue_limit_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.sizes_tried = list()
        self.wait_on_cap_args = list()
        self.sleeps = list()
        self.free = None
        self.allowance = None
        for patcher in (unittest.mock.patch('arc.job.local.submit_job', side_effect=self._fake_submit_job),
                        unittest.mock.patch.object(pipe_run_module, 'discover_job_allowance',
                                          side_effect=lambda **kwargs: self.allowance),
                        unittest.mock.patch.object(pipe_run_module.time, 'sleep', side_effect=self.sleeps.append),
                        unittest.mock.patch.dict(pipe_run_module.settings['submit_command'], {'PBS': sys.executable}),
                        unittest.mock.patch.dict(pipe_run_module.pipe_settings, {'max_queued_jobs': None})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _fake_submit_job(self, path, cluster_soft=None, submit_filename=None, wait_on_cap=True, **kwargs):
        """A scheduler that refuses a PBS array larger than the free slots, as Zeus does."""
        with open(os.path.join(path, submit_filename)) as f:
            size = int(re.search(r'#PBS -J 1-(\d+)', f.read()).group(1))
        self.sizes_tried.append(size)
        self.wait_on_cap_args.append(wait_on_cap)
        free = self.free() if callable(self.free) else self.free
        if free is not None and size > free:
            return local_module.SUBMISSION_CAP_REACHED, None
        return 'running', f'{1000 + len(self.sizes_tried)}[].zeus'

    def _make_run(self, n_tasks=80, max_workers=100):
        run = PipeRun(project_directory=self.tmpdir, run_id='qlimit', tasks=[_make_spec(f't_{i}') for i in range(n_tasks)],
                      cluster_software='pbs', max_workers=max_workers)
        run.stage()
        return run

    def test_array_larger_than_the_limit_shrinks_without_waiting(self):
        self.free = 40
        run = self._make_run()
        status, job_id = run.submit_to_scheduler()
        self.assertEqual(status, 'running')
        self.assertEqual(self.sizes_tried, [80, 40])
        self.assertEqual(self.wait_on_cap_args, [False, False])
        self.assertEqual(run.array_size, 40)
        self.assertEqual(self.sleeps, list())
        with open(os.path.join(run.pipe_root, 'submit.sh')) as f:
            self.assertIn('#PBS -J 1-40', f.read())

    def test_array_is_not_larger_than_the_tasks(self):
        run = self._make_run(n_tasks=7)
        run.submit_to_scheduler()
        self.assertEqual(self.sizes_tried, [7])

    def test_partially_free_allowance_admits_a_smaller_array(self):
        self.free = 12
        run = self._make_run()
        run.submit_to_scheduler()
        self.assertEqual(self.sizes_tried, [80, 40, 20, 10])
        self.assertEqual(self.sleeps, list())

    def test_temporarily_full_queue_waits_instead_of_settling_for_one_worker(self):
        free_slots = iter([0, 0, 0, 0, 0, 0, 0, 0, 40])
        self.free = lambda: next(free_slots)
        run = self._make_run()
        status, _ = run.submit_to_scheduler()
        self.assertEqual(status, 'running')
        self.assertEqual(self.sizes_tried, [80, 40, 20, 10, 5, 2, 1, 80, 40])
        self.assertEqual(self.sleeps, [SUBMISSION_CAP_WAIT_SECONDS])
        self.assertEqual(run.array_size, 40)

    def test_discovered_allowance_sizes_the_first_attempt(self):
        self.allowance = 34
        self.free = 40
        run = self._make_run()
        run.submit_to_scheduler()
        self.assertEqual(self.sizes_tried, [34])

    def test_no_allowance_left_waits_with_a_single_worker_array(self):
        self.allowance = 0
        free_slots = iter([0, 5])
        self.free = lambda: next(free_slots)
        run = self._make_run()
        run.submit_to_scheduler()
        self.assertEqual(self.sizes_tried, [1, 1])
        self.assertEqual(self.sleeps, [SUBMISSION_CAP_WAIT_SECONDS])

    def test_override_setting_is_passed_to_the_discovery(self):
        run = self._make_run(n_tasks=3)
        with unittest.mock.patch.dict(pipe_run_module.pipe_settings, {'max_queued_jobs': 25}), \
                unittest.mock.patch.object(pipe_run_module, 'discover_job_allowance', return_value=None) as discover:
            run.submit_to_scheduler()
        self.assertEqual(discover.call_args.kwargs['limit_override'], 25)
        self.assertEqual(discover.call_args.kwargs['cluster_software'], 'PBS')

    def test_non_cap_failure_is_returned_without_shrinking(self):
        run = self._make_run()
        with unittest.mock.patch('arc.job.local.submit_job', return_value=(None, None)) as submit:
            self.assertEqual(run.submit_to_scheduler(), (None, None))
        self.assertEqual(submit.call_count, 1)

    def test_array_size_survives_a_restart_from_disk(self):
        self.free = 40
        run = self._make_run()
        run.submit_to_scheduler()
        run._save_run_metadata()
        self.assertEqual(PipeRun.from_dir(run.pipe_root).array_size, 40)

    def test_fewer_workers_than_tasks_still_counts_every_task(self):
        self.free = 4
        run = self._make_run(n_tasks=10)
        run.submit_to_scheduler()
        self.assertEqual(run.array_size, 2)
        self.assertEqual(run._count_task_states().get('PENDING', 0), 10)


class TestPipeRunReconcile(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_run_reconcile_')

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _complete_task(self, pipe_root, task_id):
        now = time.time()
        update_task_state(pipe_root, task_id, new_status=TaskState.CLAIMED,
                          claimed_by='w', claim_token='tok', claimed_at=now, lease_expires_at=now + 300)
        update_task_state(pipe_root, task_id, new_status=TaskState.RUNNING, started_at=now)
        update_task_state(pipe_root, task_id, new_status=TaskState.COMPLETED, ended_at=now)

    def test_orphan_retry_clears_claim_token(self):
        """Retry via reconcile clears claim_token."""
        run = PipeRun(project_directory=self.tmpdir, run_id='orphan',
                      tasks=[_make_spec('t')], cluster_software='slurm')
        run.stage()
        now = time.time()
        update_task_state(run.pipe_root, 't', new_status=TaskState.CLAIMED,
                          claimed_by='dead', claim_token='old_token',
                          claimed_at=now - 200, lease_expires_at=now - 10)
        run.reconcile()
        state = read_task_state(run.pipe_root, 't')
        self.assertEqual(state.status, 'PENDING')
        self.assertIsNone(state.claim_token)

    def test_all_completed(self):
        tasks = [_make_spec(f'task_{i}') for i in range(3)]
        run = PipeRun(project_directory=self.tmpdir, run_id='done',
                      tasks=tasks, cluster_software='slurm')
        run.stage()
        for t in tasks:
            self._complete_task(run.pipe_root, t.task_id)
        run.reconcile()
        self.assertEqual(run.status, PipeRunState.COMPLETED)
        self.assertIsNotNone(run.completed_at)
        with open(os.path.join(run.pipe_root, 'run.json')) as f:
            self.assertIsNotNone(json.load(f).get('completed_at'))

    def test_retryable_budget_exhausted(self):
        run = PipeRun(project_directory=self.tmpdir, run_id='exhausted',
                      tasks=[_make_spec('t')], cluster_software='slurm', max_attempts=1)
        run.stage()
        now = time.time()
        update_task_state(run.pipe_root, 't', new_status=TaskState.CLAIMED,
                          claimed_by='w', claim_token='tok', claimed_at=now, lease_expires_at=now + 300)
        update_task_state(run.pipe_root, 't', new_status=TaskState.RUNNING, started_at=now)
        update_task_state(run.pipe_root, 't', new_status=TaskState.FAILED_RETRYABLE,
                          ended_at=now + 5, failure_class='timeout')
        run.reconcile()
        state = read_task_state(run.pipe_root, 't')
        self.assertEqual(state.status, 'FAILED_TERMINAL')

    def test_terminal_run_not_regressed(self):
        tasks = [_make_spec(f'task_{i}') for i in range(2)]
        run = PipeRun(project_directory=self.tmpdir, run_id='terminal',
                      tasks=tasks, cluster_software='slurm')
        run.stage()
        for t in tasks:
            self._complete_task(run.pipe_root, t.task_id)
        run.reconcile()
        self.assertEqual(run.status, PipeRunState.COMPLETED)
        run.reconcile()
        self.assertEqual(run.status, PipeRunState.COMPLETED)

    def test_lease_expiry_orphans_running_task(self):
        """A RUNNING task with an expired lease is detected as orphaned."""
        tasks = [_make_spec('t0'), _make_spec('t1')]
        run = PipeRun(project_directory=self.tmpdir, run_id='lease',
                      tasks=tasks, cluster_software='pbs', max_attempts=1)
        run.stage()
        now = time.time()
        self._complete_task(run.pipe_root, 't0')
        # t1 is RUNNING with an already-expired lease.
        update_task_state(run.pipe_root, 't1', new_status=TaskState.CLAIMED,
                          claimed_by='w', claim_token='tok', claimed_at=now - 7200,
                          lease_expires_at=now - 10)
        update_task_state(run.pipe_root, 't1', new_status=TaskState.RUNNING,
                          started_at=now - 7200)
        run.reconcile()
        state = read_task_state(run.pipe_root, 't1')
        self.assertEqual(state.status, 'FAILED_TERMINAL')
        self.assertEqual(run.status, PipeRunState.COMPLETED_PARTIAL)

    def _run_task(self, run, task_id, lease_offset):
        now = time.time()
        update_task_state(run.pipe_root, task_id, new_status=TaskState.CLAIMED,
                          claimed_by='w', claim_token='tok', claimed_at=now - 100,
                          lease_expires_at=now + lease_offset)
        update_task_state(run.pipe_root, task_id, new_status=TaskState.RUNNING, started_at=now)

    def test_scheduler_job_gone_waits_for_the_lease_of_running_task(self):
        """A RUNNING task with a valid lease is not orphaned when the scheduler job is reported gone."""
        run = PipeRun(project_directory=self.tmpdir, run_id='gone_lease',
                      tasks=[_make_spec('t0')], cluster_software='pbs', max_attempts=1)
        run.stage()
        self._run_task(run, 't0', 86400)
        counts = run.reconcile(scheduler_job_alive=False)
        self.assertEqual(counts[TaskState.RUNNING.value], 1)

    def test_scheduler_job_gone_fails_running_task_after_its_lease(self):
        """When the scheduler job is gone, a RUNNING task whose lease expired is not retried."""
        run = PipeRun(project_directory=self.tmpdir, run_id='gone',
                      tasks=[_make_spec('t0'), _make_spec('t1')], cluster_software='pbs', max_attempts=1)
        run.stage()
        self._complete_task(run.pipe_root, 't0')
        self._run_task(run, 't1', -10)
        counts = run.reconcile(scheduler_job_alive=False)
        self.assertEqual(counts[TaskState.RUNNING.value], 0)
        state = read_task_state(run.pipe_root, 't1')
        self.assertEqual(state.status, 'FAILED_TERMINAL')
        self.assertIsNone(state.failure_class)
        self.assertEqual(run.status, PipeRunState.COMPLETED_PARTIAL)

    def test_scheduler_job_gone_marks_tasks_with_attempts_left(self):
        """Tasks that lost their scheduler job with attempts left, running or never run, are marked for hand-off."""
        run = PipeRun(project_directory=self.tmpdir, run_id='gone_marked',
                      tasks=[_make_spec('t0'), _make_spec('t1')], cluster_software='pbs', max_attempts=3)
        run.stage()
        self._run_task(run, 't0', -10)
        run.reconcile(scheduler_job_alive=False)
        for task_id in ('t0', 't1'):
            state = read_task_state(run.pipe_root, task_id)
            self.assertEqual((state.status, state.failure_class), ('FAILED_TERMINAL', SCHEDULER_JOB_GONE))
        self.assertEqual(run.status, PipeRunState.COMPLETED_PARTIAL)

    def test_a_lease_renewed_after_the_coordinator_read_is_not_orphaned(self):
        """The expiry is checked again under the lock, so a renewal that lands after the read is kept."""
        run = PipeRun(project_directory=self.tmpdir, run_id='renewed',
                      tasks=[_make_spec('t0')], cluster_software='pbs', max_attempts=1)
        run.stage()
        now = time.time()
        update_task_state(run.pipe_root, 't0', new_status=TaskState.CLAIMED,
                          claimed_by='w', claim_token='tok', claimed_at=now - 7200,
                          lease_expires_at=now - 10)
        update_task_state(run.pipe_root, 't0', new_status=TaskState.RUNNING, started_at=now - 7200)
        stale = read_task_state(run.pipe_root, 't0')
        update_task_state(run.pipe_root, 't0', lease_expires_at=now + 3600)
        with unittest.mock.patch.object(pipe_run_module, 'read_task_state', return_value=stale):
            counts = run.reconcile()
        state = read_task_state(run.pipe_root, 't0')
        self.assertEqual(state.status, 'RUNNING')
        self.assertEqual(state.claim_token, 'tok')
        self.assertEqual(counts['RUNNING'], 1)


class TestPipeRunResubmission(unittest.TestCase):
    """Tests for the resubmission guard against PBS Q-state workers."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_run_resub_')

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _make_run(self, n_tasks=5):
        tasks = [_make_spec(f't{i}') for i in range(n_tasks)]
        run = PipeRun(project_directory=self.tmpdir, run_id='resub',
                      tasks=tasks, cluster_software='slurm', max_attempts=3)
        run.stage()
        run.submitted_at = time.time() - 300  # submitted 5 min ago (past grace period)
        run.status = PipeRunState.SUBMITTED
        return run

    def _fail_retryable(self, pipe_root, task_id):
        """Simulate a worker claiming, running, then failing a task."""
        now = time.time()
        update_task_state(pipe_root, task_id, new_status=TaskState.CLAIMED,
                          claimed_by='w', claim_token='tok', claimed_at=now,
                          lease_expires_at=now + 300)
        update_task_state(pipe_root, task_id, new_status=TaskState.RUNNING, started_at=now)
        update_task_state(pipe_root, task_id, new_status=TaskState.FAILED_RETRYABLE,
                          ended_at=now + 1, failure_class='timeout')

    def _complete_task(self, pipe_root, task_id):
        now = time.time()
        update_task_state(pipe_root, task_id, new_status=TaskState.CLAIMED,
                          claimed_by='w', claim_token='tok', claimed_at=now,
                          lease_expires_at=now + 300)
        update_task_state(pipe_root, task_id, new_status=TaskState.RUNNING, started_at=now)
        update_task_state(pipe_root, task_id, new_status=TaskState.COMPLETED, ended_at=now)

    def test_no_resubmit_while_fresh_pending_exist(self):
        """PBS Q-state workers: fresh PENDING tasks mean workers are still starting.
        Even with retried tasks, don't resubmit — those workers will claim retried tasks too."""
        run = self._make_run(n_tasks=5)
        # Workers 1-3 started: t0 completed, t1 failed, t2 completed
        # Workers 4-5 still in PBS Q state: t3, t4 are fresh PENDING
        self._complete_task(run.pipe_root, 't0')
        self._fail_retryable(run.pipe_root, 't1')
        self._complete_task(run.pipe_root, 't2')
        # t3, t4 untouched → fresh PENDING (attempt_index == 0)

        run.reconcile()
        self.assertFalse(run.needs_resubmission,
                         'Should NOT resubmit: Q-state workers will pick up retried tasks')

    def test_resubmit_when_all_workers_done_and_retried_tasks_remain(self):
        """All original workers finished but some tasks failed and were retried.
        No fresh PENDING → no more workers coming → must resubmit."""
        run = self._make_run(n_tasks=3)
        # All 3 workers started: t0 completed, t1 failed, t2 completed
        self._complete_task(run.pipe_root, 't0')
        self._fail_retryable(run.pipe_root, 't1')
        self._complete_task(run.pipe_root, 't2')

        run.reconcile()
        self.assertTrue(run.needs_resubmission,
                        'Should resubmit: no fresh pending, no active workers, retried tasks waiting')

    def test_no_resubmit_within_grace_period(self):
        """Even with retried tasks and no fresh pending, respect the grace period."""
        run = self._make_run(n_tasks=2)
        run.submitted_at = time.time() - 10  # only 10 seconds ago (within 120s grace)
        self._complete_task(run.pipe_root, 't0')
        self._fail_retryable(run.pipe_root, 't1')

        run.reconcile()
        self.assertFalse(run.needs_resubmission,
                         'Should NOT resubmit: within grace period')

    def test_no_resubmit_while_workers_still_active(self):
        """Active workers (CLAIMED/RUNNING) means work is in progress — no resubmit."""
        run = self._make_run(n_tasks=3)
        self._complete_task(run.pipe_root, 't0')
        self._fail_retryable(run.pipe_root, 't1')
        # t2 is currently running (worker still active)
        now = time.time()
        update_task_state(run.pipe_root, 't2', new_status=TaskState.CLAIMED,
                          claimed_by='w', claim_token='tok', claimed_at=now,
                          lease_expires_at=now + 300)
        update_task_state(run.pipe_root, 't2', new_status=TaskState.RUNNING, started_at=now)

        run.reconcile()
        self.assertFalse(run.needs_resubmission,
                         'Should NOT resubmit: worker still active')


class TestPipeRunHomogeneity(unittest.TestCase):
    """Tests for PipeRun homogeneity validation."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_homo_')

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_mixed_families_rejected(self):
        """Mixing conf_opt and conf_sp in one run is rejected."""
        tasks = [_make_spec('t1', task_family='conf_opt'),
                 _make_spec('t2', task_family='conf_sp')]
        run = PipeRun(project_directory=self.tmpdir, run_id='mixed',
                      tasks=tasks, cluster_software='slurm')
        with self.assertRaises(ValueError):
            run.stage()

    def test_mixed_engines_rejected(self):
        tasks = [_make_spec('t1', engine='mockter'),
                 _make_spec('t2', engine='gaussian')]
        run = PipeRun(project_directory=self.tmpdir, run_id='mixed_eng',
                      tasks=tasks, cluster_software='slurm')
        with self.assertRaises(ValueError):
            run.stage()

    def test_homogeneous_conf_sp_accepted(self):
        tasks = [_make_spec(f't_{i}', task_family='conf_sp') for i in range(3)]
        run = PipeRun(project_directory=self.tmpdir, run_id='sp_ok',
                      tasks=tasks, cluster_software='slurm')
        run.stage()
        self.assertEqual(run.status, PipeRunState.STAGED)
        with open(os.path.join(run.pipe_root, 'run.json')) as f:
            data = json.load(f)
        self.assertEqual(data['task_family'], 'conf_sp')

    def test_from_dir_reconstructs_conf_sp(self):
        """from_dir reconstructs conf_sp tasks correctly."""
        tasks = [_make_spec(f't_{i}', task_family='conf_sp') for i in range(2)]
        run = PipeRun(project_directory=self.tmpdir, run_id='sp_restore',
                      tasks=tasks, cluster_software='slurm')
        run.stage()
        restored = PipeRun.from_dir(run.pipe_root)
        self.assertEqual(len(restored.tasks), 2)
        self.assertEqual(restored.tasks[0].task_family, 'conf_sp')

    def test_mixed_ts_and_conformer_rejected(self):
        """Mixing ts_opt and conf_opt in one run is rejected."""
        tasks = [_make_spec('t1', task_family='conf_opt'),
                 _make_spec('t2', task_family='ts_opt')]
        run = PipeRun(project_directory=self.tmpdir, run_id='mixed_ts_conf',
                      tasks=tasks, cluster_software='slurm')
        with self.assertRaises(ValueError):
            run.stage()

    def test_mixed_ts_families_rejected(self):
        """Mixing ts_guess_batch_method and ts_opt in one run is rejected."""
        tasks = [_make_spec('t1', task_family='ts_guess_batch_method'),
                 _make_spec('t2', task_family='ts_opt')]
        run = PipeRun(project_directory=self.tmpdir, run_id='mixed_ts',
                      tasks=tasks, cluster_software='slurm')
        with self.assertRaises(ValueError):
            run.stage()

    def test_homogeneous_ts_opt_accepted(self):
        tasks = [_make_spec(f't_{i}', task_family='ts_opt') for i in range(3)]
        run = PipeRun(project_directory=self.tmpdir, run_id='ts_ok',
                      tasks=tasks, cluster_software='slurm')
        run.stage()
        self.assertEqual(run.status, PipeRunState.STAGED)
        with open(os.path.join(run.pipe_root, 'run.json')) as f:
            self.assertEqual(json.load(f)['task_family'], 'ts_opt')

    def test_from_dir_reconstructs_ts_opt(self):
        tasks = [_make_spec(f't_{i}', task_family='ts_opt') for i in range(2)]
        run = PipeRun(project_directory=self.tmpdir, run_id='ts_restore',
                      tasks=tasks, cluster_software='slurm')
        run.stage()
        restored = PipeRun.from_dir(run.pipe_root)
        self.assertEqual(len(restored.tasks), 2)
        self.assertEqual(restored.tasks[0].task_family, 'ts_opt')

    def test_homogeneous_species_sp_accepted(self):
        tasks = [_make_spec(f't_{i}', task_family='species_sp') for i in range(3)]
        run = PipeRun(project_directory=self.tmpdir, run_id='sp_ok',
                      tasks=tasks, cluster_software='slurm')
        run.stage()
        self.assertEqual(run.status, PipeRunState.STAGED)

    def test_homogeneous_species_freq_accepted(self):
        tasks = [_make_spec(f't_{i}', task_family='species_freq') for i in range(3)]
        run = PipeRun(project_directory=self.tmpdir, run_id='freq_ok',
                      tasks=tasks, cluster_software='slurm')
        run.stage()
        self.assertEqual(run.status, PipeRunState.STAGED)

    def test_homogeneous_irc_accepted(self):
        tasks = [_make_spec(f't_{i}', task_family='irc') for i in range(3)]
        run = PipeRun(project_directory=self.tmpdir, run_id='irc_ok',
                      tasks=tasks, cluster_software='slurm')
        run.stage()
        self.assertEqual(run.status, PipeRunState.STAGED)

    def test_mixed_sp_and_freq_rejected(self):
        tasks = [_make_spec('t1', task_family='species_sp'),
                 _make_spec('t2', task_family='species_freq')]
        run = PipeRun(project_directory=self.tmpdir, run_id='mixed_leaf',
                      tasks=tasks, cluster_software='slurm')
        with self.assertRaises(ValueError):
            run.stage()

    def test_from_dir_reconstructs_species_sp(self):
        tasks = [_make_spec(f't_{i}', task_family='species_sp') for i in range(2)]
        run = PipeRun(project_directory=self.tmpdir, run_id='sp_restore',
                      tasks=tasks, cluster_software='slurm')
        run.stage()
        restored = PipeRun.from_dir(run.pipe_root)
        self.assertEqual(len(restored.tasks), 2)
        self.assertEqual(restored.tasks[0].task_family, 'species_sp')

    def test_homogeneous_rotor_scan_1d_accepted(self):
        tasks = [_make_spec(f't_{i}', task_family='rotor_scan_1d') for i in range(3)]
        run = PipeRun(project_directory=self.tmpdir, run_id='scan_ok',
                      tasks=tasks, cluster_software='slurm')
        run.stage()
        self.assertEqual(run.status, PipeRunState.STAGED)

    def test_mixed_scan_and_conformer_rejected(self):
        tasks = [_make_spec('t1', task_family='rotor_scan_1d'),
                 _make_spec('t2', task_family='conf_opt')]
        run = PipeRun(project_directory=self.tmpdir, run_id='mixed_scan',
                      tasks=tasks, cluster_software='slurm')
        with self.assertRaises(ValueError):
            run.stage()

    def test_from_dir_reconstructs_rotor_scan_1d(self):
        tasks = [_make_spec(f't_{i}', task_family='rotor_scan_1d') for i in range(2)]
        run = PipeRun(project_directory=self.tmpdir, run_id='scan_restore',
                      tasks=tasks, cluster_software='slurm')
        run.stage()
        restored = PipeRun.from_dir(run.pipe_root)
        self.assertEqual(len(restored.tasks), 2)
        self.assertEqual(restored.tasks[0].task_family, 'rotor_scan_1d')


class TestLocalCpuBudget(unittest.TestCase):
    """Unit tests for the single global local CPU budget and how it sizes the local worker pool."""

    def test_local_cpu_budget_reads_local_server_cpus(self):
        """The budget is the 'cpus' of the server whose cluster_soft is 'local'."""
        servers = {'local': {'cluster_soft': 'local', 'cpus': 12, 'memory': 32}}
        with unittest.mock.patch.object(pipe_run_module, 'servers_dict', servers):
            self.assertEqual(local_cpu_budget(), 12)

    def test_local_cpu_budget_falls_back_to_machine_cores(self):
        """Without a local server 'cpus', the budget falls back to the physical core count."""
        servers = {'zeus': {'cluster_soft': 'pbs', 'cpus': 24}}
        with unittest.mock.patch.object(pipe_run_module, 'servers_dict', servers):
            self.assertEqual(local_cpu_budget(), max(1, os.cpu_count() or 1))

    def test_local_cpu_budget_prefers_server_named_local(self):
        """When several servers are 'local', the one named 'local' wins (matches the submit script)."""
        servers = {'workstation': {'cluster_soft': 'local', 'cpus': 64},
                   'local': {'cluster_soft': 'local', 'cpus': 12}}
        with unittest.mock.patch.object(pipe_run_module, 'servers_dict', servers):
            self.assertEqual(local_cpu_budget(), 12)

    def test_local_cpu_budget_uses_first_local_when_none_named_local(self):
        """If no server is named 'local', the first server with cluster_soft 'local' is used."""
        servers = {'workstation': {'cluster_soft': 'local', 'cpus': 16}}
        with unittest.mock.patch.object(pipe_run_module, 'servers_dict', servers):
            self.assertEqual(local_cpu_budget(), 16)

    def test_local_cpu_budget_tolerates_whitespace_and_case(self):
        """'cluster_soft' matching ignores surrounding whitespace and case."""
        servers = {'local': {'cluster_soft': '  Local ', 'cpus': 8}}
        with unittest.mock.patch.object(pipe_run_module, 'servers_dict', servers):
            self.assertEqual(local_cpu_budget(), 8)

    def test_local_cpu_budget_rejects_invalid_cpus(self):
        """A non-positive or non-numeric 'cpus' fails safe to the machine core count, not a crash."""
        fallback = max(1, os.cpu_count() or 1)
        for bad in (0, None, -8, 'local'):
            servers = {'local': {'cluster_soft': 'local', 'cpus': bad}}
            with unittest.mock.patch.object(pipe_run_module, 'servers_dict', servers):
                self.assertEqual(local_cpu_budget(), fallback)

    def test_local_worker_limit_bounded_by_cpu_budget(self):
        """The derived worker count is the CPU budget divided by the cores each worker needs."""
        servers = {'local': {'cluster_soft': 'local', 'cpus': 12}}
        pipe = {'local_max_workers': None}
        with unittest.mock.patch.object(pipe_run_module, 'servers_dict', servers), \
                unittest.mock.patch.dict(pipe_run_module.settings, {'pipe_settings': pipe, 'servers': servers}):
            self.assertEqual(local_worker_limit(cpus_per_worker=1, memory_mb_per_worker=0), 12)
            self.assertEqual(local_worker_limit(cpus_per_worker=4, memory_mb_per_worker=0), 3)

    def test_local_max_workers_overrides_cpu_budget(self):
        """An explicit local_max_workers wins over the derived CPU budget."""
        servers = {'local': {'cluster_soft': 'local', 'cpus': 12}}
        pipe = {'local_max_workers': 4}
        with unittest.mock.patch.object(pipe_run_module, 'servers_dict', servers), \
                unittest.mock.patch.dict(pipe_run_module.settings, {'pipe_settings': pipe, 'servers': servers}):
            self.assertEqual(local_worker_limit(cpus_per_worker=1, memory_mb_per_worker=0), 4)

    def test_worker_cpu_cores_reads_dedicated_env(self):
        """A local worker pins its job to the budget-capped cores exported as ARC_PIPE_LOCAL_CPUS."""
        self.assertEqual(worker_cpu_cores({'ARC_PIPE_LOCAL_CPUS': '4'}), 4)
        self.assertEqual(worker_cpu_cores({'ARC_PIPE_LOCAL_CPUS': '4,1'}), 4)

    def test_worker_cpu_cores_ignores_ambient_omp(self):
        """A queued worker (no ARC_PIPE_LOCAL_CPUS) never picks up an ambient OMP_NUM_THREADS."""
        self.assertIsNone(worker_cpu_cores({'OMP_NUM_THREADS': '64'}))

    def test_worker_cpu_cores_falls_back_to_none(self):
        """Unset or unparseable value yields None, so the caller uses ARC's default allocation."""
        for env in ({}, {'ARC_PIPE_LOCAL_CPUS': ''}, {'ARC_PIPE_LOCAL_CPUS': '0'}, {'ARC_PIPE_LOCAL_CPUS': 'abc'}):
            self.assertIsNone(worker_cpu_cores(env))


class TestIngestTsOpt(unittest.TestCase):
    """Test the ingestion of a completed pipe ts_opt task into the matching TSGuess."""

    def setUp(self):
        self.ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        self.ts_species = ARCSpecies(label='TS_pipe', is_ts=True, xyz=self.ts_xyz, multiplicity=1, charge=0,
                                     compute_thermo=False)
        # The identity and the conformer job position deliberately diverge, and are not in the same order.
        self.tsg_a = TSGuess(index=7, method='heuristics', success=True, xyz=self.ts_xyz)
        self.tsg_a.conformer_index = 0
        self.tsg_b = TSGuess(index=3, method='gcn', success=True, xyz=self.ts_xyz)
        self.tsg_b.conformer_index = 1
        # Stored so that conformer_index disagrees with list position too: conformer 1 sits at
        # position 0. A lookup by position therefore cannot pass by coincidence.
        self.ts_species.ts_guesses = [self.tsg_b, self.tsg_a]
        self.pipe_root = tempfile.mkdtemp(prefix='pipe_ingest_ts_opt_')
        self.addCleanup(shutil.rmtree, self.pipe_root, ignore_errors=True)
        # Real converged TS conformer optimizations, discovered through the same result.json the
        # worker writes. Two different logs, so a cross-attributed result cannot pass unnoticed.
        self.logs = {0: os.path.join(ARC_TESTING_PATH, 'TS_confs', 'TS0_conf_0.out'),
                     1: os.path.join(ARC_TESTING_PATH, 'TS_confs', 'TS0_conf_1.out')}
        self.expected = {i: (parser.parse_geometry(log_file_path=path),
                             parser.parse_e_elect(log_file_path=path))
                         for i, path in self.logs.items()}

    def ingest(self, conformer_index, log_index=0):
        """Run _ingest_ts_opt() against a real attempt directory holding a real ESS log."""
        task_id = f't_ts_opt_{conformer_index}_{log_index}'
        spec = _make_spec(task_id, label='TS_pipe', task_family='ts_opt', engine='gaussian')
        spec.ingestion_metadata = {'conformer_index': conformer_index}
        state = TaskStateRecord(status=TaskState.COMPLETED.value, attempt_index=0)
        attempt_dir = get_task_attempt_dir(self.pipe_root, task_id, state.attempt_index)
        os.makedirs(attempt_dir, exist_ok=True)
        with open(os.path.join(attempt_dir, 'result.json'), 'w') as f:
            json.dump({'canonical_output_path': self.logs[log_index]}, f)
        pipe_run_module._ingest_ts_opt('run_0', self.pipe_root, spec, state,
                                       {'TS_pipe': self.ts_species}, 'TS_pipe')

    def test_ingestion_preserves_the_ts_guess_identity(self):
        """Test that ingesting a result does not overwrite TSGuess.index with the conformer index."""
        self.ingest(conformer_index=0, log_index=0)
        self.assertEqual(self.tsg_a.index, 7)
        self.assertEqual(self.tsg_a.conformer_index, 0)
        self.assertEqual(self.tsg_a.opt_xyz, self.expected[0][0])
        self.assertAlmostEqual(self.tsg_a.energy, self.expected[0][1], 5)

    def test_ingestion_updates_only_the_matching_ts_guess(self):
        """Test that a result is attributed by conformer_index, not by position in the ts_guesses list."""
        self.ingest(conformer_index=1, log_index=1)
        self.assertEqual(self.tsg_b.index, 3)
        self.assertEqual(self.tsg_b.opt_xyz, self.expected[1][0])
        self.assertAlmostEqual(self.tsg_b.energy, self.expected[1][1], 5)
        # The guess at list position 0, which holds the *other* conformer_index, is untouched.
        self.assertIsNone(self.tsg_a.opt_xyz)
        self.assertIsNone(self.tsg_a.energy)
        self.assertNotAlmostEqual(self.expected[0][1], self.expected[1][1], 3)

    def test_ingestion_of_an_unmatched_conformer_index_is_a_no_op(self):
        """Test that a result with no matching conformer_index does not touch any TSGuess."""
        with self.assertLogs('arc', level='WARNING') as context_manager:
            self.ingest(conformer_index=7, log_index=0)
        # Proves ingestion actually reached the attribution step rather than returning early.
        self.assertTrue(any('no TSGuess with conformer_index=7' in message
                            for message in context_manager.output))
        for tsg in (self.tsg_a, self.tsg_b):
            self.assertIsNone(tsg.opt_xyz)
            self.assertIsNone(tsg.energy)
        self.assertEqual(sorted(tsg.index for tsg in self.ts_species.ts_guesses), [3, 7])


class TestIngestConformerProvenance(unittest.TestCase):
    """Test that ingesting completed pipe conf_opt and conf_sp tasks records the task's level and energy source."""

    CONF_OPT = {'method': 'wb97xd', 'basis': 'def2-svp', 'software': 'gaussian'}
    CONF_SP = {'method': 'dlpno-ccsd(t)', 'basis': 'cc-pvtz', 'software': 'orca'}

    def setUp(self):
        self.species = ARCSpecies(label='methylamine', smiles='CN')
        xyz = self.species.get_xyz()
        self.species.conformers = [xyz, xyz]
        self.species.conformer_energies = [1.5, 0.0]
        self.species.conformer_levels = [None, None]
        self.species.conformer_energy_sources = [{'kind': 'force_field_kcal_mol', 'level': None}] * 2
        self.pipe_root = tempfile.mkdtemp(prefix='pipe_ingest_conf_')
        self.addCleanup(shutil.rmtree, self.pipe_root, ignore_errors=True)
        self.log = os.path.join(ARC_TESTING_PATH, 'TS_confs', 'TS0_conf_1.out')

    def ingest(self, ingest_function, family, level, conformer_index, log=None, input_options=None):
        """Run a conformer ingest function against a real attempt directory holding a real ESS log."""
        task_id = f't_{family}_{conformer_index}'
        spec = _make_spec(task_id, label='methylamine', task_family=family, engine='gaussian', level=level)
        spec.ingestion_metadata = {'conformer_index': conformer_index}
        state = TaskStateRecord(status=TaskState.COMPLETED.value, attempt_index=0)
        attempt_dir = get_task_attempt_dir(self.pipe_root, task_id, state.attempt_index)
        os.makedirs(attempt_dir, exist_ok=True)
        with open(os.path.join(attempt_dir, 'result.json'), 'w') as f:
            json.dump({'canonical_output_path': log or self.log, 'input_options': input_options}, f)
        ingest_function('run_0', self.pipe_root, spec, state, {'methylamine': self.species}, 'methylamine',
                        conformer_index)

    def test_conformer_tasks_record_the_options_their_worker_reported(self):
        """Test that a piped conf_opt states its options for the geometry and energy, a conf_sp for the energy only"""
        opt, sp = '#P opt=(calcfc) wb97xd/def2svp', '!uHF dlpno-ccsd(t) cc-pvtz\n!sp'
        self.ingest(pipe_run_module._ingest_conf_opt, 'conf_opt', self.CONF_OPT, 1,
                    input_options={'methylamine': opt})
        self.assertEqual(self.species.conformer_input_options, [None, opt])
        self.assertEqual(self.species.conformer_energy_sources[1]['input_options'], opt)
        self.ingest(pipe_run_module._ingest_conf_sp, 'conf_sp', self.CONF_SP, 1, input_options={'methylamine': sp})
        self.assertEqual(self.species.conformer_input_options, [None, opt])
        self.assertEqual(self.species.conformer_energy_sources[1]['input_options'], sp)
        self.ingest(pipe_run_module._ingest_conf_opt, 'conf_opt', self.CONF_OPT, 0)
        self.assertEqual(self.species.conformer_input_options, [None, opt])
        self.assertNotIn('input_options', self.species.conformer_energy_sources[0])

    def test_a_conf_opt_task_records_its_level_as_geometry_and_energy_level(self):
        """Test that a piped conformer optimization is recorded exactly as a scheduler-run one is"""
        self.ingest(pipe_run_module._ingest_conf_opt, 'conf_opt', self.CONF_OPT, 1)
        self.assertEqual(self.species.conformer_levels, [None, Level(repr=self.CONF_OPT).as_dict()])
        self.assertEqual(self.species.conformer_energy_sources,
                         [{'kind': 'force_field_kcal_mol', 'level': None},
                          {'kind': 'electronic_kj_mol', 'level': Level(repr=self.CONF_OPT).as_dict()}])
        self.assertAlmostEqual(self.species.conformer_energies[1], parser.parse_e_elect(log_file_path=self.log), 5)

    def test_a_conf_opt_task_records_its_log_and_a_conf_sp_or_failed_task_does_not(self):
        """Test that the log of the ingested optimization is recorded for its conformer only"""
        self.ingest(pipe_run_module._ingest_conf_opt, 'conf_opt', self.CONF_OPT, 1)
        self.assertEqual(self.species.conformer_logs, [None, self.log])
        self.ingest(pipe_run_module._ingest_conf_sp, 'conf_sp', self.CONF_SP, 0)
        self.assertEqual(self.species.conformer_logs, [None, self.log])
        with unittest.mock.patch.object(pipe_run_module.parser, 'parse_geometry', return_value=None):
            self.ingest(pipe_run_module._ingest_conf_opt, 'conf_opt', self.CONF_OPT, 0)
        self.assertEqual(self.species.conformer_logs, [None, self.log])

    def test_a_conf_sp_task_records_the_energy_level_and_keeps_the_geometry_level(self):
        """Test that a piped conformer single point names the energy's level and leaves the geometry's level"""
        self.ingest(pipe_run_module._ingest_conf_opt, 'conf_opt', self.CONF_OPT, 1)
        self.ingest(pipe_run_module._ingest_conf_sp, 'conf_sp', self.CONF_SP, 1)
        self.assertEqual(self.species.conformer_levels[1], Level(repr=self.CONF_OPT).as_dict())
        self.assertEqual(self.species.conformer_energy_sources[1],
                         {'kind': 'electronic_kj_mol', 'level': Level(repr=self.CONF_SP).as_dict()})

    def test_a_conf_opt_task_without_a_parsed_geometry_records_neither_energy_nor_level(self):
        """Test that an energy is not recorded against the force-field geometry when the optimized one is unread"""
        with unittest.mock.patch.object(pipe_run_module.parser, 'parse_geometry', return_value=None):
            self.ingest(pipe_run_module._ingest_conf_opt, 'conf_opt', self.CONF_OPT, 1)
        self.assertEqual(self.species.conformer_levels, [None, None])
        self.assertEqual(self.species.conformer_energies, [1.5, 0.0])
        self.assertEqual(self.species.conformer_energy_sources[1], {'kind': 'force_field_kcal_mol', 'level': None})

    def test_a_conf_opt_task_with_a_geometry_but_no_energy_stores_no_energy_as_the_scheduler_does(self):
        """Test that the old force-field energy and its source are not kept next to the new optimized geometry"""
        with unittest.mock.patch.object(pipe_run_module.parser, 'parse_e_elect', return_value=None):
            self.ingest(pipe_run_module._ingest_conf_opt, 'conf_opt', self.CONF_OPT, 1)
        self.assertEqual(self.species.conformer_levels, [None, Level(repr=self.CONF_OPT).as_dict()])
        self.assertEqual(self.species.conformer_energies, [1.5, None])
        self.assertEqual(self.species.conformer_energy_sources, [{'kind': 'force_field_kcal_mol', 'level': None}, None])

    def test_an_unparsed_task_leaves_the_force_field_record(self):
        """Test that a task whose output has no convergence leaves both the energy and its record untouched"""
        log = os.path.join(self.pipe_root, 'empty.out')
        with open(log, 'w') as f:
            f.write('not an ESS output\n')
        self.ingest(pipe_run_module._ingest_conf_opt, 'conf_opt', self.CONF_OPT, 0, log=log)
        self.assertEqual(self.species.conformer_levels, [None, None])
        self.assertEqual(self.species.conformer_energies, [1.5, 0.0])
        self.assertEqual(self.species.conformer_energy_sources[0], {'kind': 'force_field_kcal_mol', 'level': None})


class TestIngestTSGuessBatch(unittest.TestCase):
    """Test that a piped TS guess log is processed as the output of the adapter of its task."""

    def ingest(self, ingestion_metadata):
        """Ingest a Gaussian log as the output of a ``qst2`` ts_guess_batch_method task."""
        directory = tempfile.mkdtemp(prefix='pipe_run_tsg_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        log_path = os.path.join(directory, 'input.log')
        shutil.copy(os.path.join(ARC_TESTING_PATH, 'opt', 'TS_nC3H7-iC3H7.out'), log_path)
        spec = _make_spec('t_tsg', task_family='ts_guess_batch_method', engine='qst2')
        spec.ingestion_metadata = ingestion_metadata
        state = TaskStateRecord(status=TaskState.COMPLETED.value, attempt_index=0)
        species = ARCSpecies(label='TS0', is_ts=True, multiplicity=2, charge=0)
        with unittest.mock.patch.object(pipe_run_module, 'find_output_file', return_value=log_path):
            pipe_run_module._ingest_ts_guess_batch('run_0', directory, spec, state, {'TS0': species}, 'TS0')
        return species.ts_guesses

    def test_a_non_neb_log_gives_a_guess_of_its_own_method(self):
        """Test that the guess is attributed to the task's method and keeps the geometry of the log"""
        for ingestion_metadata in [{'tsg_index': 0, 'method': 'qst2'}, None]:
            with self.subTest(ingestion_metadata=ingestion_metadata):
                tsg_list = self.ingest(ingestion_metadata)
                self.assertEqual(len(tsg_list), 1)
                self.assertEqual(tsg_list[0].method, 'qst2')
                self.assertTrue(tsg_list[0].success)
                self.assertEqual(len(tsg_list[0].initial_xyz['symbols']), 10)


class TestIngestRecordsLevels(unittest.TestCase):
    """Test that piped freq and IRC tasks record their level next to the log path they store."""

    FREQ = {'method': 'wb97xd', 'basis': 'def2-svp', 'software': 'gaussian'}
    IRC = {'method': 'b3lyp', 'basis': '6-31g', 'software': 'gaussian'}

    def ingest(self, ingest_function, family, level, output, ingestion_metadata=None):
        """Run a freq or IRC ingest function on a task whose log is found and converged."""
        spec = _make_spec(f't_{family}', label='H2O', task_family=family, engine='gaussian', level=level)
        spec.ingestion_metadata = ingestion_metadata
        state = TaskStateRecord(status=TaskState.COMPLETED.value, attempt_index=0)
        with unittest.mock.patch.object(pipe_run_module, 'find_output_file', return_value='/x/output.out'), \
                unittest.mock.patch.object(pipe_run_module, 'check_ess_convergence', return_value=True):
            ingest_function('run_0', '/pipe', spec, state, {'H2O': object()}, 'H2O', output)

    def test_a_freq_task_records_its_level(self):
        """Test that the freq log path and its level are recorded together"""
        output = dict()
        self.ingest(pipe_run_module._ingest_species_freq, 'species_freq', self.FREQ, output)
        self.assertEqual(output['H2O']['paths']['freq'], '/x/output.out')
        self.assertEqual(output['H2O']['levels']['freq']['method'], 'wb97xd')

    def test_irc_tasks_record_their_direction_next_to_their_log(self):
        """Test that a piped IRC log is followed by its direction, so a later scheduler log is not mislabeled"""
        output = {'H2O': {'paths': {'irc': ['/x/scheduler_irc.out'], 'irc_directions': ['forward']}}}
        self.ingest(pipe_run_module._ingest_irc, 'irc', self.IRC, output,
                    ingestion_metadata={'irc_direction': 'reverse'})
        self.assertEqual(output['H2O']['paths']['irc'], ['/x/scheduler_irc.out', '/x/output.out'])
        self.assertEqual(output['H2O']['paths']['irc_directions'], ['forward', 'reverse'])
        output = dict()
        self.ingest(pipe_run_module._ingest_irc, 'irc', self.IRC, output)
        self.assertEqual(output['H2O']['paths']['irc_directions'], [None])

    def test_irc_directions_stay_in_lockstep_with_the_irc_logs(self):
        """Test that stale directions beyond the recorded IRC logs are dropped, as the IRC levels are"""
        output = {'H2O': {'paths': {'irc': ['/x/scheduler_irc.out'], 'irc_directions': ['forward', 'reverse', None]}}}
        self.ingest(pipe_run_module._ingest_irc, 'irc', self.IRC, output,
                    ingestion_metadata={'irc_direction': 'reverse'})
        self.assertEqual(output['H2O']['paths']['irc'], ['/x/scheduler_irc.out', '/x/output.out'])
        self.assertEqual(output['H2O']['paths']['irc_directions'], ['forward', 'reverse'])
        self.assertEqual(len(output['H2O']['paths']['irc_levels']), 2)

    def test_irc_tasks_record_each_log_level_in_lockstep(self):
        """Test that each piped IRC log's own level is recorded, padding a scheduler log recorded without one"""
        output = {'H2O': {'paths': {'irc': ['/x/scheduler_irc.out'], 'irc_directions': ['forward']}}}
        self.ingest(pipe_run_module._ingest_irc, 'irc', self.IRC, output,
                    ingestion_metadata={'irc_direction': 'reverse'})
        irc_levels = output['H2O']['paths']['irc_levels']
        self.assertEqual(len(irc_levels), 2)
        self.assertIsNone(irc_levels[0])
        self.assertEqual(irc_levels[1]['method'], 'b3lyp')
        self.ingest(pipe_run_module._ingest_irc, 'irc', self.FREQ, output)
        self.assertEqual([level['method'] if level else None for level in output['H2O']['paths']['irc_levels']],
                         [None, 'b3lyp', 'wb97xd'])

    def test_irc_tasks_at_levels_differing_only_in_deduced_fields_keep_the_level(self):
        """Test that the pair rule ignores the software, which ARC deduces and the record does not state"""
        output = dict()
        self.ingest(pipe_run_module._ingest_irc, 'irc', self.IRC, output)
        self.ingest(pipe_run_module._ingest_irc, 'irc', dict(self.IRC, software='orca'), output)
        self.assertEqual(output['H2O']['levels']['irc']['method'], 'b3lyp')

    def test_irc_tasks_record_their_level_by_the_pair_rule(self):
        """Test that two IRC tasks at one level record it, and a pair at different levels records none"""
        output = dict()
        for _ in range(2):
            self.ingest(pipe_run_module._ingest_irc, 'irc', self.IRC, output)
        self.assertEqual(output['H2O']['levels']['irc']['method'], 'b3lyp')
        self.ingest(pipe_run_module._ingest_irc, 'irc', self.FREQ, output)
        self.assertNotIn('irc', output['H2O']['levels'])


class TestIngestRecordsInputOptions(unittest.TestCase):
    """Test that piped freq and IRC tasks record the input options their worker captured, beside their level."""

    LEVEL = {'method': 'b3lyp', 'basis': '6-31g', 'software': 'gaussian'}

    def setUp(self):
        self.pipe_root = tempfile.mkdtemp(prefix='pipe_ingest_options_')
        self.addCleanup(shutil.rmtree, self.pipe_root, ignore_errors=True)
        self.n_tasks = 0

    def ingest(self, ingest_function, family, output, result=None, ingestion_metadata=None):
        """Run a freq or IRC ingest function on a task whose attempt holds ``result`` as its result.json."""
        self.n_tasks += 1
        task_id = f't_{family}_{self.n_tasks}'
        spec = _make_spec(task_id, label='H2O', task_family=family, engine='gaussian', level=self.LEVEL)
        spec.ingestion_metadata = ingestion_metadata
        state = TaskStateRecord(status=TaskState.COMPLETED.value, attempt_index=0)
        attempt_dir = get_task_attempt_dir(self.pipe_root, task_id, state.attempt_index)
        os.makedirs(attempt_dir, exist_ok=True)
        if result is not None:
            with open(os.path.join(attempt_dir, 'result.json'), 'w') as f:
                f.write(result if isinstance(result, str) else json.dumps(result))
        with unittest.mock.patch.object(pipe_run_module, 'find_output_file', return_value='/x/output.out'), \
                unittest.mock.patch.object(pipe_run_module, 'check_ess_convergence', return_value=True):
            ingest_function('run_0', self.pipe_root, spec, state, {'H2O': object()}, 'H2O', output)

    def test_a_freq_task_records_the_options_its_worker_captured(self):
        """Test that the freq options are read from the attempt's result.json for the task's species"""
        output = dict()
        self.ingest(pipe_run_module._ingest_species_freq, 'species_freq', output,
                    result={'input_options': {'H2O': '#P freq b3lyp/6-31g', 'CH4': '#P other'}})
        self.assertEqual(output['H2O']['input_options'], {'freq': '#P freq b3lyp/6-31g'})
        self.assertEqual(output['H2O']['levels']['freq']['method'], 'b3lyp')

    def test_a_task_without_recorded_options_states_none(self):
        """Test that a missing, unreadable or older result.json, or one without the species, records no options"""
        for result in (None, '{not json', {'canonical_output_path': '/x/output.out'}, {'input_options': None},
                       {'input_options': {'CH4': '#P freq'}}, {'input_options': {'H2O': ''}}):
            with self.subTest(result=result):
                output = {'H2O': {'paths': {}, 'input_options': {'freq': '#P stale'}}}
                self.ingest(pipe_run_module._ingest_species_freq, 'species_freq', output, result=result)
                self.assertEqual(output['H2O']['input_options'], dict())

    def test_irc_tasks_record_their_options_per_log_in_lockstep(self):
        """Test that each IRC log keeps its own options beside it, padding a log recorded without any"""
        forward = '#P irc=(CalcAll,forward,maxpoints=50,stepsize=7) b3lyp/6-31g'
        reverse = '#P irc=(CalcAll,reverse,maxpoints=50,stepsize=7) b3lyp/6-31g'
        output = {'H2O': {'paths': {'irc': ['/x/scheduler_irc.out'], 'irc_directions': ['forward']}}}
        self.ingest(pipe_run_module._ingest_irc, 'irc', output, result={'input_options': {'H2O': reverse}},
                    ingestion_metadata={'irc_direction': 'reverse'})
        self.assertEqual(output['H2O']['paths']['irc_input_options'], [None, reverse])
        self.assertEqual(output['H2O']['paths']['irc_directions'], ['forward', 'reverse'])
        output = dict()
        for options, direction in ((forward, 'forward'), (reverse, 'reverse')):
            self.ingest(pipe_run_module._ingest_irc, 'irc', output, result={'input_options': {'H2O': options}},
                        ingestion_metadata={'irc_direction': direction})
        self.assertEqual(output['H2O']['paths']['irc_input_options'], [forward, reverse])
        self.assertNotIn('input_options', output['H2O'])


class TestIngestIrc(unittest.TestCase):
    """Test the ingestion of a completed pipe irc task."""

    def setUp(self):
        self.pipe_root = tempfile.mkdtemp(prefix='pipe_ingest_irc_')
        self.addCleanup(shutil.rmtree, self.pipe_root, ignore_errors=True)
        self.complete = os.path.join(ARC_TESTING_PATH, 'irc', 'QChem_rpath', 'irc_m1.out')

    def ingest(self, log_path: str, task_id: str, engine: str = 'qchem') -> dict:
        """Run _ingest_irc() against an attempt directory whose result.json names ``log_path``."""
        spec = _make_spec(task_id, label='TS_pipe', task_family='irc', engine=engine)
        state = TaskStateRecord(status=TaskState.COMPLETED.value, attempt_index=0)
        attempt_dir = get_task_attempt_dir(self.pipe_root, task_id, state.attempt_index)
        os.makedirs(attempt_dir, exist_ok=True)
        with open(os.path.join(attempt_dir, 'result.json'), 'w') as f:
            json.dump({'canonical_output_path': log_path}, f)
        output = dict()
        pipe_run_module._ingest_irc('run_0', self.pipe_root, spec, state, {'TS_pipe': None}, 'TS_pipe', output)
        return output

    def test_a_complete_qchem_irc_output_is_ingested(self):
        """Test that the output of a Q-Chem IRC job, which has no OPTIMIZATION CONVERGED line, is ingested."""
        self.assertEqual(self.ingest(self.complete, 't_irc_complete')['TS_pipe']['paths']['irc'], [self.complete])

    def test_only_a_complete_orca_irc_output_is_ingested(self):
        """Test that an ORCA IRC output is ingested, and one stopped at its iteration limit is not."""
        log = os.path.join(ARC_TESTING_PATH, 'irc', 'orca_hcn_irc_b', 'input.log')
        self.assertEqual(self.ingest(log, 't_irc_orca', engine='orca')['TS_pipe']['paths']['irc'], [log])
        log = os.path.join(ARC_TESTING_PATH, 'irc', 'orca_hcn_irc_maxiter', 'input.log')
        self.assertEqual(self.ingest(log, 't_irc_orca_maxiter', engine='orca'), dict())

    def test_a_truncated_qchem_irc_output_is_not_ingested(self):
        """Test that a Q-Chem IRC output that ends after its first job, or in its second, is not ingested."""
        for name, cut in qchem_irc_truncations(self.complete).items():
            with self.subTest(name=name):
                path = os.path.join(self.pipe_root, f'{name.replace(" ", "_")}.out')
                with open(path, 'w') as f:
                    f.write(''.join(cut))
                self.assertEqual(self.ingest(path, f't_irc_{name.replace(" ", "_")}'), dict())


class TestCheckEssConvergenceJobType(unittest.TestCase):
    """Test that the status of a pipe task is determined for the job type of its task family."""

    expected_job_types = {'conf_opt': 'conf_opt',
                          'conf_sp': 'conf_sp',
                          'ts_opt': 'opt',
                          'species_sp': 'sp',
                          'species_freq': 'freq',
                          'irc': 'irc',
                          'rotor_scan_1d': 'scan'}

    def test_job_type_follows_the_task_family(self):
        """Test that determine_ess_status() is called with the job type of each task family."""
        for family, job_type in self.expected_job_types.items():
            with self.subTest(family=family):
                spec = _make_spec(f't_{family}', task_family=family, engine='qchem')
                with unittest.mock.patch('arc.job.trsh.determine_ess_status',
                                         return_value=('done', [], '', '')) as status:
                    converged = pipe_run_module.check_ess_convergence('run_0', spec, '/nonexistent.out', 'H2O')
                self.assertTrue(converged)
                self.assertEqual(status.call_args.kwargs['job_type'], job_type)

    def test_a_family_without_a_job_type_is_not_converged(self):
        """Test that a task family with no job type is reported as not converged, without a status check."""
        spec = _make_spec('t_no_job_type', task_family='species_freq', engine='qchem')
        with unittest.mock.patch.dict(TASK_FAMILY_TO_JOB_TYPE):
            del TASK_FAMILY_TO_JOB_TYPE['species_freq']
            with unittest.mock.patch('arc.job.trsh.determine_ess_status',
                                     return_value=('done', [], '', '')) as status, \
                    self.assertLogs('arc', level='WARNING') as context_manager:
                converged = pipe_run_module.check_ess_convergence('run_0', spec, '/nonexistent.out', 'H2O')
        self.assertFalse(converged)
        status.assert_not_called()
        self.assertIn('species_freq', '\n'.join(context_manager.output))


class TestIngestQChemOutputs(unittest.TestCase):
    """Test the ingestion of Q-Chem outputs of the pipe task families that do not optimize a geometry."""

    def setUp(self):
        self.pipe_root = tempfile.mkdtemp(prefix='pipe_ingest_qchem_')
        self.addCleanup(shutil.rmtree, self.pipe_root, ignore_errors=True)
        self.freq = os.path.join(ARC_TESTING_PATH, 'freq', 'QChem_hessian', 'freq_v4.out')
        self.sp = os.path.join(ARC_TESTING_PATH, 'trsh', 'qchem', 'completed_with_normal_error_lines.out')
        self.chain = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'QChem_butane_chain', 'opt_chain.out')

    def stage(self, task_family: str, log_path: str, task_id: str, metadata: dict = None):
        """Make a spec and a completed state whose result.json names ``log_path``."""
        spec = _make_spec(task_id, task_family=task_family, engine='qchem')
        if metadata is not None:
            spec.ingestion_metadata = metadata
        state = TaskStateRecord(status=TaskState.COMPLETED.value, attempt_index=0)
        attempt_dir = get_task_attempt_dir(self.pipe_root, task_id, state.attempt_index)
        os.makedirs(attempt_dir, exist_ok=True)
        with open(os.path.join(attempt_dir, 'result.json'), 'w') as f:
            json.dump({'canonical_output_path': log_path}, f)
        return spec, state

    def test_a_qchem_species_freq_output_is_ingested(self):
        """Test that a Q-Chem frequency output, which has no OPTIMIZATION CONVERGED line, is ingested."""
        spec, state = self.stage('species_freq', self.freq, 't_freq')
        output = dict()
        pipe_run_module._ingest_species_freq('run_0', self.pipe_root, spec, state, {'H2O': None}, 'H2O', output)
        self.assertEqual(output['H2O']['paths']['freq'], self.freq)

    def test_a_qchem_species_sp_output_is_ingested(self):
        """Test that a Q-Chem single point output, which has no OPTIMIZATION CONVERGED line, is ingested."""
        spec, state = self.stage('species_sp', self.sp, 't_sp')
        species = ARCSpecies(label='H2O', smiles='O')
        pipe_run_module._ingest_species_sp('run_0', self.pipe_root, spec, state, {'H2O': species}, 'H2O')
        self.assertIsNotNone(species.e_elect)
        self.assertAlmostEqual(species.e_elect, parser.parse_e_elect(log_file_path=self.sp), 5)

    def test_a_qchem_conf_sp_output_is_ingested(self):
        """Test that a Q-Chem conformer single point output is ingested."""
        spec, state = self.stage('conf_sp', self.sp, 't_conf_sp')
        species = ARCSpecies(label='H2O', smiles='O')
        species.conformer_energies = [None]
        pipe_run_module._ingest_conf_sp('run_0', self.pipe_root, spec, state, {'H2O': species}, 'H2O', 0)
        self.assertIsNotNone(species.conformer_energies[0])
        self.assertAlmostEqual(species.conformer_energies[0], parser.parse_e_elect(log_file_path=self.sp), 5)

    def test_a_qchem_freq_output_is_not_ingested_as_a_conf_opt(self):
        """Test that an output without a converged optimization is not ingested as a conformer optimization."""
        spec, state = self.stage('conf_opt', self.freq, 't_conf_opt')
        species = ARCSpecies(label='H2O', smiles='O')
        species.conformers = [None]
        species.conformer_energies = [None]
        pipe_run_module._ingest_conf_opt('run_0', self.pipe_root, spec, state, {'H2O': species}, 'H2O', 0)
        self.assertIsNone(species.conformers[0])
        self.assertIsNone(species.conformer_energies[0])

    def scan(self, lines: list, task_id: str) -> dict:
        """Ingest the Q-Chem rotor scan output made of ``lines`` and return the rotors_dict."""
        log_path = os.path.join(self.pipe_root, f'{task_id}.out')
        with open(log_path, 'w') as f:
            f.write(''.join(lines))
        spec, state = self.stage('rotor_scan_1d', log_path, task_id, metadata={'rotor_index': 0})
        species = ARCSpecies(label='H2O', smiles='O')
        species.rotors_dict = {0: dict()}
        pipe_run_module._ingest_rotor_scan_1d('run_0', self.pipe_root, spec, state, {'H2O': species}, 'H2O')
        return species.rotors_dict

    def test_a_qchem_rotor_scan_chain_is_checked_as_a_scan(self):
        """Test that a chain of constrained optimizations is ingested as a rotor scan only if every job converged."""
        with open(self.chain) as f:
            complete = f.readlines()
        self.assertEqual(self.scan(complete, 't_scan_complete')[0]['scan_path'],
                         os.path.join(self.pipe_root, 't_scan_complete.out'))
        failed = qchem_chain_failures(self.chain)['with a first job that did not converge']
        self.assertNotIn('scan_path', self.scan(failed, 't_scan_failed')[0])


class TestIngestRotorScan1d(unittest.TestCase):
    """Test the ingestion of a completed pipe rotor_scan_1d task into the matching rotor."""

    def setUp(self):
        self.pipe_root = tempfile.mkdtemp(prefix='pipe_ingest_rotor_scan_')
        self.addCleanup(shutil.rmtree, self.pipe_root, ignore_errors=True)
        self.spc = ARCSpecies(label='propane', smiles='CCC')
        self.spc.rotors_dict = {index: {'pivots': pivots, 'scan_path': '', 'scan_software': ''}
                                for index, pivots in enumerate([[1, 2], [2, 3]])}

    def ingest(self, terminated_normally=True):
        """Ingest a task of rotor 1 with an ORCA scan log that echoes two constraints, and return the log path."""
        spec = _make_spec('propane_scan_r1', label='propane', smiles='CCC', task_family='rotor_scan_1d', engine='orca')
        spec.ingestion_metadata = {'rotor_index': 1}
        state = TaskStateRecord(status=TaskState.COMPLETED.value, attempt_index=0)
        attempt_dir = get_task_attempt_dir(self.pipe_root, spec.task_id, state.attempt_index)
        os.makedirs(attempt_dir)
        scan_path = os.path.join(attempt_dir, 'input.log')
        with open(scan_path, 'w') as f:
            f.write('| 27> %geom\n| 28> Constraints\n| 29> { B 0 1 C }\n| 30> { B 3 1 C }\n| 31> end\n'
                    '| 32> Scan\n| 33> D 1 3 4 5 = -62.4, 297.6, 46\n| 34> end\n| 35> end\n')
            if terminated_normally:
                f.write('                             ****ORCA TERMINATED NORMALLY****\n')
        with open(os.path.join(attempt_dir, 'result.json'), 'w') as f:
            json.dump({'canonical_output_path': scan_path}, f)
        pipe_run_module.ingest_completed_task('run_0', self.pipe_root, spec, state, {'propane': self.spc}, dict())
        return scan_path

    def test_the_scan_software_is_recorded(self):
        """Test that the engine is recorded with the scan path, so that the constraints of the log can be read"""
        scan_path = self.ingest()
        rotor = self.spc.rotors_dict[1]
        self.assertEqual(rotor['scan_path'], scan_path)
        self.assertEqual(rotor['scan_software'], 'orca')
        constraints = _parse_scan_constraints(rotor, self.pipe_root)
        self.assertEqual([(constraint['coordinate_type'], constraint['atom_indices']) for constraint in constraints],
                         [('distance', [0, 1]), ('distance', [3, 1])])
        self.assertEqual(self.spc.rotors_dict[0], {'pivots': [1, 2], 'scan_path': '', 'scan_software': ''})

    def test_nothing_is_recorded_for_an_unconverged_scan(self):
        """Test that neither the scan path nor the software is recorded if the scan did not converge"""
        self.ingest(terminated_normally=False)
        self.assertEqual(self.spc.rotors_dict[1], {'pivots': [2, 3], 'scan_path': '', 'scan_software': ''})


class TestBuildRotorScan1dTasks(unittest.TestCase):
    """Unit tests for build_rotor_scan_1d_tasks: one task per rotor and scan_res propagation."""

    def setUp(self):
        self.spc = ARCSpecies(label='propane', smiles='CCC')
        # Two rotors, set explicitly to keep the test hermetic (no conformer generation).
        self.spc.rotors_dict = {0: {'torsion': [3, 0, 1, 2], 'pivots': [1, 2]},
                                1: {'torsion': [1, 2, 3, 8], 'pivots': [2, 3]}}
        self.level_dict = {'method': 'uma-s-1p2'}

    def test_one_task_per_rotor(self):
        tasks = build_rotor_scan_1d_tasks(self.spc, 'propane', [0, 1], self.level_dict, 'ase', 4096)
        self.assertEqual([t.task_id for t in tasks], ['propane_scan_r0', 'propane_scan_r1'])
        self.assertTrue(all(t.task_family == 'rotor_scan_1d' and t.engine == 'ase' for t in tasks))
        self.assertEqual([t.input_payload['rotor_index'] for t in tasks], [0, 1])

    def test_scan_res_carried_into_payload_when_given(self):
        tasks = build_rotor_scan_1d_tasks(self.spc, 'propane', [0, 1], self.level_dict, 'ase', 4096,
                                          scan_res=8.0)
        self.assertTrue(all(t.input_payload['scan_res'] == 8.0 for t in tasks))

    def test_scan_res_omitted_when_none(self):
        tasks = build_rotor_scan_1d_tasks(self.spc, 'propane', [0], self.level_dict, 'ase', 4096)
        self.assertNotIn('scan_res', tasks[0].input_payload)

    def test_constraints_in_the_payload(self):
        constraints = [([1, 2], 1.38)]
        tasks = build_rotor_scan_1d_tasks(self.spc, 'propane', [0, 1], self.level_dict, 'orca', 4096,
                                          constraints=constraints)
        self.assertEqual([task.input_payload['constraints'] for task in tasks], [constraints, constraints])
        tasks = build_rotor_scan_1d_tasks(self.spc, 'propane', [0], self.level_dict, 'orca', 4096)
        self.assertNotIn('constraints', tasks[0].input_payload)


class TestTsGuessStamp(unittest.TestCase):
    """The TS guess a task was created for is stamped into its metadata and compared on ingestion."""

    def setUp(self):
        self.spc = ARCSpecies(label='propane', smiles='CCC')
        self.spc.rotors_dict = {0: {'torsion': [3, 0, 1, 2], 'pivots': [1, 2]}}
        self.level_dict = {'method': 'mock'}

    def test_ts_tasks_carry_the_chosen_guess(self):
        self.spc.is_ts, self.spc.chosen_ts = True, 4
        scan = build_rotor_scan_1d_tasks(self.spc, 'propane', [0], self.level_dict, 'ase', 4096)[0]
        freq = build_species_leaf_task(self.spc, 'propane', 'species_freq', self.level_dict, 'ase', 4096)
        irc = build_species_leaf_task(self.spc, 'propane', 'irc', self.level_dict, 'ase', 4096,
                                      extra_ingestion={'irc_direction': 'forward'})
        self.assertEqual(scan.ingestion_metadata, {'rotor_index': 0, 'ts_guess': 4})
        self.assertEqual(freq.ingestion_metadata, {'ts_guess': 4})
        self.assertEqual(irc.ingestion_metadata, {'irc_direction': 'forward', 'ts_guess': 4})

    def test_stamp_survives_serialization(self):
        self.spc.is_ts, self.spc.chosen_ts = True, 4
        scan = build_rotor_scan_1d_tasks(self.spc, 'propane', [0], self.level_dict, 'ase', 4096)[0]
        self.assertEqual(TaskSpec.from_dict(scan.as_dict()).ingestion_metadata['ts_guess'], 4)

    def test_non_ts_species_is_not_stamped(self):
        scan = build_rotor_scan_1d_tasks(self.spc, 'propane', [0], self.level_dict, 'ase', 4096)[0]
        self.assertEqual(scan.ingestion_metadata, {'rotor_index': 0})

    def test_staleness_follows_chosen_ts(self):
        self.spc.is_ts, self.spc.chosen_ts = True, 4
        scan = build_rotor_scan_1d_tasks(self.spc, 'propane', [0], self.level_dict, 'ase', 4096)[0]
        self.assertFalse(is_stale_ts_task(scan, {'propane': self.spc}))
        self.spc.chosen_ts = 5
        self.assertTrue(is_stale_ts_task(scan, {'propane': self.spc}))
        self.spc.chosen_ts = None
        self.assertTrue(is_stale_ts_task(scan, {'propane': self.spc}))

    def test_task_without_a_stamp_is_never_stale(self):
        self.spc.is_ts, self.spc.chosen_ts = True, 5
        scan = build_rotor_scan_1d_tasks(self.spc, 'propane', [0], self.level_dict, 'ase', 4096)[0]
        scan.ingestion_metadata.pop('ts_guess')
        self.assertFalse(is_stale_ts_task(scan, {'propane': self.spc}))
        scan.ingestion_metadata['ts_guess'] = 4
        self.assertFalse(is_stale_ts_task(scan, {}))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
