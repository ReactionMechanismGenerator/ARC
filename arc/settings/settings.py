"""
ARC's settings

You may keep a short version of this file in a local ".arc" folder under your home folder.
Any definitions made to the local file will take precedence over this file.

``ts_adapters`` lists the TS search methods to try for a reaction; user guesses are always allowed. The default is
every adapter registered in ``ts_adapters_by_rmg_family`` (arc/job/adapters/common.py) except ``opt_in_ts_adapters``.
A listed adapter runs only if it is registered for the RMG family of the reaction. For a unimolecular reaction
without a registered family, the ones in ``ts_adapters_for_unknown_unimolecular`` run.
"""

import glob
import os
import string
import sys

from arc.settings.external_paths import (
    find_goflow_ckpt,
    find_goflow_feat_dict,
    find_goflow_repo,
    find_rits_ckpt,
    find_rits_repo,
)

# Users should update the following server dictionary.
# Instructions for RSA key generation can be found here:
# https://www.digitalocean.com/community/tutorials/how-to-set-up-ssh-keys--2
# 'key' is the path to the SSH *private* key to authenticate with, and is optional:
# omit it to authenticate via a running ssh-agent (including a forwarded one) or via the
# default key paths '~/.ssh/id_rsa', '~/.ssh/id_ecdsa' and '~/.ssh/id_ed25519'.
# ARC does not read '~/.ssh/config', so IdentityFile/ProxyJump/ProxyCommand have no effect.
# Set 'strict_host_key_checking': True on a server to refuse hosts absent from known_hosts
# instead of only warning about them.
# If ARC is being executed on a server, and ESS are available on that server, define a server named 'local',
# for which only the cluster software and username are required.
# servers = {
#     'pharos': {
#         'cluster_soft': 'OGE',  # Oracle Grid Engine (Sun Grin Engine)
#         'address': 'pharos.mit.edu',
#         'un': '<username>',
#     },
#     'rmg': {
#         'cluster_soft': 'Slurm',  # Simple Linux Utility for Resource Management
#         'address': 'rmg.mit.edu',
#         'un': '<username>',
#         'key': '/home/<username>/.ssh/id_rsa',
#     },
#    'local': {
#        'path': '/storage/group_name/',  # an absolute path on the server, under which ARC runs will be executed (e.g., '/storage/group_name/$USER/runs/ARC_Projects/project/')
#        'cluster_soft': 'OGE',
#        'un': '<username>',
#    },
# }
servers = {
    'server1': {
        'cluster_soft': 'OGE',
        'address': 'server1.host.edu',
        'path': '/home',  # an absolute path on the server holding the user directories; ARC runs under <path>/<un>/runs/ARC_Projects/
        'un': '<username>',
        'key': 'path_to_rsa_key',
        'max_simultaneous_jobs': 10,  # optional, "check_status_command" must be set to only return jobs for your user
    },
    'server2': {
        'cluster_soft': 'Slurm',
        'address': 'server2.host.edu',
        'path': '/home',  # an absolute path on the server holding the user directories; ARC runs under <path>/<un>/runs/ARC_Projects/
        'un': '<username>',
        'key': 'path_to_rsa_key',
        'cpus': 24,  # number of cpu's per node, optional (default: 8)
        'memory': 256,  # amount of memory per node in GB, optional (default: 16)
    },
    'server3': {
        'cluster_soft': 'PBS',
        'address': 'server3.host.edu',
        'path': '/home',  # an absolute path on the server holding the user directories; ARC runs under <path>/<un>/runs/ARC_Projects/
        'un': '<username>',
        'key': 'path_to_rsa_key',
    },
    # The machine ARC itself runs on. A 'local' server entry is required for any ESS that runs
    # in-core (e.g., 'pyscf'), since ARC validates every ESS's server against this dictionary.
    # Set 'cluster_soft' to 'local' on a workstation with no queueing system: jobs then run
    # in-core or as a local pipe worker pool rather than being submitted to a queue.
    # When 'cluster_soft' is 'local', 'cpus' is the single machine-wide CPU budget: it both caps
    # the cores any one in-core job may use and bounds the local worker pool (workers x cores/worker
    # <= cpus). Set it below the physical core count to leave headroom (e.g., 'cpus': 12 on a
    # 16-core box). 'pipe_settings['local_max_workers']' can override the derived worker count.
    'local': {
        'cluster_soft': 'HTCondor',  # or 'Slurm'/'PBS'/'OGE'/'SGE', or 'local' if there is no queue
        'un': '<username>',
        'cpus': 48,
        'queues': {'':''},  # {'queue_name':'HH:MM:SS'}
        'excluded_queues': ['queue_name1', 'queue_name2'],
    },
}

# List here servers you'd like to associate with specific ESS.
# An ordered list of servers indicates priority
# Keeping this dictionary empty will cause ARC to scan for software on the servers defined above
global_ess_settings = {
    'cfour': 'local',
    'gaussian': ['local', 'server2'],
    'gcn': 'local',
    'mockter': 'local',
    'molpro': ['local', 'server2'],
    'onedmin': 'server1',
    'orca': 'local',
    'qchem': 'server1',
    'rits': 'local',
    'terachem': 'server1',
    'xtb': 'local',
    'xtb_gsm': 'local',
    'torchani': 'local',
    'openbabel': 'local',
    'orca_neb': 'local',
    'qst2': 'local',
    'ase': 'local',
    'pyscf': 'local',
}

# Electronic structure software ARC may access (use lowercase):
supported_ess = ['cfour', 'gaussian', 'mockter', 'molpro', 'orca', 'qchem', 'terachem', 'onedmin', 'xtb', 'torchani', 'openbabel', 'ase', 'pyscf']

ts_adapters = ['heuristics', 'linear', 'autotst', 'gcn', 'xtb_gsm', 'orca_neb', 'kinbot', 'goflow', 'qst2', 'crest']

# List here job types to execute by default
default_job_types = {'conf_opt': True,        # defaults to True if not specified
                     'conf_sp': False,        # defaults to False if not specified
                     'opt': True,             # defaults to True if not specified
                     'fine_grid': True,       # defaults to True if not specified
                     'freq': True,            # defaults to True if not specified
                     'sp': True,              # defaults to True if not specified
                     'rotors': True,          # defaults to True if not specified
                     'irc': True,             # defaults to True if not specified
                     'orbitals': False,       # defaults to False if not specified
                     'stability': False,
                     'lennard_jones': False,  # defaults to False if not specified
                     'bde': False,            # defaults to False if not specified
                     }

# List here (complete or partial) phrases of methods or basis sets you'd like to associate to specific ESS
# Avoid ascribing the same phrase to more than one software, this may cause undeterministic assignment of software
# Format is levels_ess = {ess: ['phrase1', 'phrase2'], ess2: ['phrase3', 'phrase3']}
levels_ess = {
    'cfour': ['casscf'],
    'gaussian': ['apfd', 'b3lyp', 'm062x'],
    'mockter': ['mock'],
    'molpro': ['ccsd', 'cisd', 'vpz'],
    'qchem': ['m06-2x'],
    'orca': ['dlpno'],
    'terachem': ['pbe'],
    'xtb': ['xtb', 'gfn'],
    'torchani': ['torchani'],
    'openbabel': ['mmff94s', 'mmff94', 'gaff', 'uff', 'ghemical'],
    # Note: 'pyscf' is deliberately not listed here. Adding a phrase such as 'wb97m-v' would
    # silently re-route levels that currently run on QChem/Gaussian to the local PySCF adapter.
    # PySCF is opt-in: request it explicitly (e.g. Level(..., software='pyscf')).
}

# Status commands. Exit status 0 is an answer, also for an empty queue; any other exit status is an unreadable queue.
# Exit status 127 (command not installed) raises a SettingsError if the server's queue has not answered once in this
# run; on the local machine it reads as no jobs while ARC tracks no local queue job and the local server sets no
# `max_simultaneous_jobs`. A pipeline exits with its last command's status, e.g., `grep` exits with 1 on no match.
# While a server's queue is unreadable, ARC keeps the jobs it tracks there running, and puts off new submissions there
# if the server sets `max_simultaneous_jobs`.
# After `queue_outage_limit_hrs` hours (default 4, e.g. `queue_outage_limit_hrs = 12` in ~/.arc/settings.py), ARC stops
# polling that server and leaves its jobs in restart.yml for a restart.
# A status command attempt that does not answer within `queue_query_timeout` seconds (default 120) is stopped and
# counts as a failed attempt.
check_status_command = {'OGE': 'export SGE_ROOT=/opt/sge; /opt/sge/bin/lx24-amd64/qstat -u $USER',
                        'Slurm': '/usr/bin/squeue -u $USER',
                        'PBS': '/usr/local/bin/qstat -u $USER',
                        'HTCondor': """condor_q -cons 'Member(Jobstatus,{1,2})' -af:j '{"0","P","R","X","C","H",">","S"}[JobStatus]' RequestCpus RequestMemory JobName  '(Time() - EnteredCurrentStatus)'""",
                        }

submit_command = {'OGE': 'export SGE_ROOT=/opt/sge; /opt/sge/bin/lx24-amd64/qsub',
                  'Slurm': '/usr/bin/sbatch',
                  'PBS': '/usr/local/bin/qsub',
                  'HTCondor': 'condor_submit',
                  }

delete_command = {'OGE': 'export SGE_ROOT=/opt/sge; /opt/sge/bin/lx24-amd64/qdel',
                  'Slurm': '/usr/bin/scancel',
                  'PBS': '/usr/local/bin/qdel',
                  'HTCondor': 'condor_rm',
                  }

list_available_nodes_command = {
    'OGE': 'export SGE_ROOT=/opt/sge; /opt/sge/bin/lx24-amd64/qstat -f | grep "/8 " | grep "long" | grep -v "8/8"| grep -v "aAu"',
    'Slurm': 'sinfo -o "%n %t %O %E"',
    'PBS': 'pbsnodes',
    }

submit_filenames = {'OGE': 'submit.sh',
                    'Slurm': 'submit.sl',
                    'PBS': 'submit.sh',
                    'HTCondor': 'submit.sub',
                    }

t_max_format = {'OGE': 'hours',
                'Slurm': 'days',
                'PBS': 'hours',
                'HTCondor': 'hours',
                }

input_filenames = {'ase': 'input.yml',
                   'cfour': 'ZMAT',
                   'gaussian': 'input.gjf',
                   'mockter': 'input.yml',
                   'molpro': 'input.in',
                   'onedmin': 'input.in',
                   'orca': 'input.in',
                   'orca_neb': 'input.in',
                   'qst2': 'input.gjf',
                   'qchem': 'input.in',
                   'terachem': 'input.in',
                   'xtb': 'input.sh',
                   'pyscf': 'input.yml',
                   }

output_filenames = {'ase': 'output.yml',
                    'cfour': 'output.out',
                    'crest': 'output.yml',
                    'gaussian': 'input.log',
                    'gcn': 'output.yml',
                    'goflow': 'output.yml',
                    'mockter': 'output.yml',
                    'molpro': 'input.out',
                    'onedmin': 'output.out',
                    'orca': 'input.log',
                    'orca_neb': 'input.log',
                    'qst2': 'input.log',
                    'qchem': 'output.out',
                    'rits': 'output.yml',
                    'terachem': 'output.out',
                    'torchani': 'output.yml',
                    'xtb': 'output.out',
                    'openbabel':'output.yml',
                    'pyscf': 'output.yml',
                    }

default_levels_of_theory = {'conformer': 'wb97xd/def2svp',  # it's recommended to choose a method with dispersion
                            'ts_guesses': 'wb97xd/def2svp',
                            'opt': 'wb97xd/def2tzvp',  # good default for Gaussian
                            # 'opt': 'wb97m-v/def2tzvp',  # good default for QChem
                            'freq': 'wb97xd/def2tzvp',  # should be the same level as opt (to calc freq at min E)
                            'scan': 'wb97xd/def2tzvp',  # should be the same level as freq (to project out rotors)
                            'sp': 'ccsd(t)-f12/cc-pvtz-f12',  # This should be a level for which BAC is available
                            # 'sp': 'b3lyp/6-311+g(3df,2p)',
                            'irc': 'wb97xd/def2tzvp',  # should be the same level as opt
                            'orbitals': 'wb97x-d3/def2tzvp',  # save orbitals for visualization
                            'scan_for_composite': 'B3LYP/CBSB7',  # This is the frequency level of CBS-QB3
                            # Keyed by composite method. Each composite protocol prescribes its own
                            # frequency level, and data/freq_scale_factors.yml stores that protocol's
                            # own ZPE scale factor x 1.014 (see the 'note' fields there). Pairing a
                            # composite with another protocol's frequency level therefore applies a
                            # factor fitted against a different basis -- silently, in a job that
                            # converges and terminates normally. A composite absent from this mapping
                            # raises rather than defaulting; set `freq_level` explicitly to override.
                            'freq_for_composite': {'cbs-qb3': 'B3LYP/CBSB7',
                                                   'cbs-qb3-paraskevas': 'B3LYP/CBSB7',
                                                   'g4': 'B3LYP/6-31G(2df,p)',  # G4's prescribed level
                                                   },
                            'irc_for_composite': 'B3LYP/CBSB7',  # This is the frequency level of CBS-QB3
                            'orbitals_for_composite': 'B3LYP/CBSB7',  # This is the frequency level of CBS-QB3
                            }

# Software specific default settings
# Orca
# ARC accepts all the Orca options listed in the dictionary below. For specifying additional Orca options, please see
# documentation and Orca manual.
orca_default_options_dict = {
    'opt': {'keyword': {'opt_convergence': 'NormalOpt',
                        'fine_opt_convergence': 'TightOpt'}},
    'freq': {'keyword': {'use_num_freq': False}},
    'global': {'keyword': {'scf_convergence': 'TightSCF',
                           'dlpno_threshold': 'normalPNO'}},
}
tani_default_options_dict = {"model" : "ani2x", # available: 'ANI1ccx', 'ANI1x', 'ANI2x'
                             "device" : "cpu",  # available: 'cpu', 'cuda'
                             "engine" : "bfgs", # available:
                                                # 'BFGS': Broyden–Fletcher–Goldfarb–Shanno. This algorithm chooses each step from
                                                # the current atomic forces and an approximation of the Hessian matrix.
                                                # The Hessian is established from an initial guess which is gradually
                                                # improved as more forces are evaluated. Implemented in ASE.
                                                # 'SciPyFminBFGS': A Quasi-Newton method (Broydon-Fletcher-Goldfarb-Shanno).
                                                # An ASE interface to SciPy.
                                                # 'SciPyFminCG': A non-linear (Polak-Ribiere) conjugate gradient algorithm.
                                                # An ASE interface to SciPy.
                             "fmax" : 0.001,    # Make sure it is an int or a float.
                             "steps" : None}    # Make sure it is an int.
                             
ob_default_settings = {"FF" : "MMFF94s",
                       "opt_gradient_settings" : {"steps" : 2000,
                                                  "econv" : 1e-6}
                       }

# xTB-GSM
xtb_gsm_settings = {'sm_type': 'GSM',
                    'restart': 0,
                    'max_opt_iters': 160,
                    'step_opt_iters': 30,
                    'conv_tol': 0.0005,
                    'add_node_tol': 0.1,
                    'scaling': 1.0,
                    'ssm_dqmax': 0.8,
                    'growth_direction': 0,
                    'int_thresh': 2.0,
                    'min_spacing': 5.0,
                    'bond_fragments': 1,
                    'initial_opt': 0,
                    'final_opt': 150,
                    'product_limit': 100.0,
                    'ts_final_type': 1,
                    'nnodes': 15,
                    }

orca_neb_settings = {'keyword': {
                        'interpolation': 'IDPP',
                        'nnodes': 15,
                        'preopt': 'true',
                    },
                    'level': 'wb97x-d3/def2tzvp',  # ORCA spelling; it does not accept Gaussian's 'wb97xd'
                    }

qst2_settings = {'maxcycle': 150,
                 'level': 'wb97xd/def2svp',  # match the TS-guess opt level; the guess is refined later
                 }

ase_default_options_dict = {'optimizer': 'BFGS',
                            'fmax': 0.001,
                            'steps': 1000,
                            }

ASE_CALCULATORS_ENV = {'torchani': 'TANI_PYTHON',
                       'xtb': 'SELLA_PYTHON',
                       'uma': 'UMA_PYTHON',
                       }

# UMA (Universal Models for Atoms, Meta FAIR fairchem-core). The bare 'uma' calculator/level resolves
# to ARC's default model below, 'uma-s-1p2' (latest small -- fastest, still SOTA on most benchmarks);
# specific checkpoints are named explicitly, e.g. 'uma-m-1p1' (best-in-class/optimal medium, but
# heavier), or the legacy 'uma-s-1p1'/'uma-s-1'. UMA_LATEST_MODEL is ARC's default (not necessarily
# the newest checkpoint -- though here it also happens to be the latest small).
UMA_LATEST_MODEL = 'uma-s-1p2'

valid_chars = "-_[]=.,%s%s" % (string.ascii_letters, string.digits)

# The base random seed for the stochastic TS-search guess generators, so that a run with
# identical inputs reproduces the same set of TS guesses. ARC derives a per-repetition seed
# from it (base seed + repetition index), so repetitions still explore different starting
# points while the overall set stays reproducible. This matches the RDKit ``randomSeed=1``
# convention already used in arc/species/conformers.py and arc/molecule/draw.py, and can be
# overridden in ~/.arc/settings.py to sample a different (but equally reproducible) set.
# Currently honored by GCN (passed into the ts_gcn subprocess, which seeds python-random,
# NumPy and PyTorch). CREST 2.12 exposes no seed flag of any kind, so its GFN2-xTB
# metadynamics cannot be seeded from ARC and remains non-reproducible.
TS_SEARCH_RANDOM_SEED = 1

# A scan with better resolution (lower number here) takes more time to compute,
# but the automatically-derived rotor symmetry number is more likely to be correct.
rotor_scan_resolution = 8.0  # degrees. Default: 8.0

# rotor validation parameters
maximum_barrier = 40    # a rotor threshold (kJ/mol) above which the mode will be considered as vibrational if
                        # there's only one well. Default: 40 (~10 kcal/mol)
minimum_barrier = 1.0   # a rotor threshold (kJ/mol) below which it is considered a FreeRotor. Default: 1.0 kJ/mol
inconsistency_az = 5    # maximum allowed inconsistency (kJ/mol) between initial and final rotor scan points. Default: 5
inconsistency_ab = 0.3  # maximum allowed inconsistency between consecutive points in the scan given as a fraction
                        # of the maximum scan energy. Default: 30%
max_rotor_trsh = 4      # maximum number of times to troubleshoot the same rotor scan
max_ess_trsh = 25       # maximum number of times to troubleshoot the same ESS job (opt, sp, freq, etc.)

# Thresholds for identifying significant changes in bond distance, bond angle,
# or torsion angle during a rotor scan. For a TS, only 'bond' and 'torsion' are considered.
preserve_params_in_scan = {
    'bond': 0.1,  # Default: 10% of the original bond length
    'angle': 10,  # Default: 10 degrees
    'dihedral': 30,  # Default: 30 degrees
}

# Coefficients to be used in a y = A * x ** b fit
# to determine the number of workers in a pipe job to execute in parallel vs. the number of processes.
# This is y = 2.0 * x ** 0.30 by default, corresponding the following output:
# 10 -> 4, 100 -> 8, 1000 -> 16, 1e4 -> 32, 1e5 -> 63.
# 'cap' is the maximal number of workers to use per pipe.
# If the number of processes is equal or lesser than 'max_one', only a single worker will be used.
# If the number of processes is greater than 'max_one' but equal or lesser than 'max_two',
# only two workers will be used.
workers_coeff = {'A': 2.0, 'b': 0.25, 'cap': 100, 'max_one': 3, 'max_two': 9}

# Default job memory, cpu, time settings
default_job_settings = {
    'job_total_memory_gb': 14,
    'job_cpu_cores': 8,
    'job_time_limit_hrs': 120,
    'job_max_server_node_memory_allocation': 0.95,  # e.g., at most 95% node memory will be used per job **if needed**
}

# The fraction of a Gaussian job's total memory allocation given to Gaussian's %mem.
# The remainder is headroom for Gaussian's allocations outside %mem. The first entry is the
# default; on a Gaussian memory allocation failure ARC steps down this ladder while holding the
# queue reservation constant, so each step leaves strictly more headroom.
gaussian_memory_headroom_fractions = [0.90, 0.75, 0.60]

# Pipe mode settings: distributed HPC execution via job arrays.
# These can be overridden in ~/.arc/settings.py.
pipe_settings = {
    'enabled': False,          # Set to True to enable pipe mode (it is off by default, use it for large compute campaigns).
    'min_tasks': 10,           # Minimum batch size to trigger pipe mode.
    'max_workers': 100,        # Upper bound on array worker slots per PipeRun.
    'max_queued_jobs': None,   # The per-user job limit of the queue, if you know it (e.g., 40). None lets ARC read it from
                               # the scheduler and, whatever it reads, shrink a job array the queue refuses.
    'run_locally': False,      # Run the pipe array as a local pool of worker processes instead of
                               # submitting it to a queue. Use on a workstation with no queueing
                               # system (e.g., to parallelize local PySCF jobs).
    'local_max_workers': None, # Concurrent local workers. None derives a limit from the local CPU
                               # budget (the 'local' server's 'cpus') and available memory. Set an
                               # int to override; note an explicit value wins outright and can exceed
                               # the CPU budget, so total cores may pass servers['local']['cpus'].
    'max_attempts': 3,         # Retry budget per task before terminal failure; also the submission attempts of a pipe job array.
    'lease_duration_hrs': 1,   # Worker lease duration in hours (default 1h).
    'env_setup': {},           # Engine-specific shell setup commands, e.g.,
                               # {'gaussian': 'source /usr/local/g09/setup.sh',
                               #  'orca': 'source /usr/local/orca-5.0.4/setup.sh && source /usr/local/openmpi-4.1.1/setup.sh'}
    'pre_cmd': '',             # Global shell commands injected before every pipe worker invocation.
                               # Useful for e.g. 'conda activate arc_env' when the auto-detected
                               # LD_LIBRARY_PATH is not sufficient.
    'scratch_base': '',        # Base directory for worker scratch (e.g., '/gtmp'). Leave empty for system default.
}

# Criteria for identification of imaginary frequencies for transition states.
# An imaginary frequency is valid if it is between the following range (in cm-1):
LOWEST_MAJOR_TS_FREQ, HIGHEST_MAJOR_TS_FREQ = 75.0, 10000.0

# Optional UMA (FAIRChem) refinement of KinBot TS guesses, executed inside kinbot_env.
# 'refine': If True, each KinBot template TS guess is refined with a Sella saddle-point
#           search on Meta's UMA machine-learned potential before being returned to ARC.
#           Requires installing kinbot_env with ``devtools/install_kinbot.sh --uma`` and
#           either a local UMA checkpoint ('model_path') or a HuggingFace login with
#           access to the (license-gated) UMA models for downloading 'model_name'.
#           On any refinement failure ARC falls back to the unrefined template guess.
kinbot_uma_settings = {
    'refine': False,
    'model_path': '',           # e.g., '/home/user/checkpoints/uma-s-1p2.pt'
    'model_name': 'uma-s-1p2',  # used only if 'model_path' is empty
    'task_name': 'omol',
    'device': 'cpu',
    'fmax': 0.005,              # Sella force convergence criterion
    'steps': 250,               # maximal number of Sella steps
}

# ARC families folder path
ARC_FAMILIES_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data', 'families')

# The RMG reaction family set ARC uses to determine and validate reaction families whenever a
# family set is not given explicitly. 'default' considers only RMG's recommended families, as is
# appropriate for mechanism generation. Any other family set defined in
# RMG-database/input/kinetics/families/recommended.py may be used (e.g. 'halogens'), as may 'all',
# which unions the sets whose label does not contain 'surface' with the families that exist as RMG
# database directories.
rmg_family_set = 'default'

# Default environment names for sister repos
TS_GCN_PYTHON, TANI_PYTHON, UMA_PYTHON, AUTOTST_PYTHON, KINBOT_PYTHON, GOFLOW_PYTHON, GOFLOW_REPO_PATH, \
    GOFLOW_CKPT_PATH, GOFLOW_FEAT_DICT_PATH, RITS_PYTHON, RITS_REPO_PATH, RITS_CKPT_PATH, \
    ARC_PYTHON, XTB, XTB_PYTHON, OB_PYTHON, RMG_PYTHON, RMG_PATH, RMG_DB_PATH = \
    None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None

home = os.getenv("HOME") or os.path.expanduser("~")

# Helper function to find executables in common paths
def find_executable(env_name, executable_name='python'):
    candidate_paths = [
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(sys.executable))), env_name, 'bin', executable_name),
        os.path.join(home, 'mambaforge', 'envs', env_name, 'bin', executable_name),
        os.path.join(home, 'anaconda3', 'envs', env_name, 'bin', executable_name),
        os.path.join(home, 'miniconda3', 'envs', env_name, 'bin', executable_name),
        os.path.join(home, '.conda', 'envs', env_name, 'bin', executable_name),
        os.path.join(home, 'micromamba', 'envs', env_name, 'bin', executable_name),
        os.path.join(home, '.micromamba', 'envs', env_name, 'bin', executable_name),
        os.path.join(home, '.local', 'share', 'mamba', 'envs', env_name, 'bin', executable_name),
        os.path.join('/Local/ce_dana', 'anaconda3', 'envs', env_name, 'bin', executable_name),
    ]
    mamba_root = os.getenv('MAMBA_ROOT_PREFIX')
    if mamba_root:
        candidate_paths.append(os.path.join(mamba_root, 'envs', env_name, 'bin', executable_name))
    conda_prefix = os.getenv('CONDA_PREFIX')
    if conda_prefix:
        candidate_paths.append(os.path.join(os.path.dirname(conda_prefix), 'envs', env_name, 'bin', executable_name))
    conda_exe = os.getenv('CONDA_EXE')
    if conda_exe:
        conda_base = os.path.dirname(os.path.dirname(conda_exe))
        candidate_paths.append(os.path.join(conda_base, 'envs', env_name, 'bin', executable_name))
    conda_envs_path = os.getenv('CONDA_ENVS_PATH')
    if conda_envs_path:
        for path in conda_envs_path.split(os.pathsep):
            candidate_paths.append(os.path.join(path, env_name, 'bin', executable_name))
    for path in candidate_paths:
        if os.path.isfile(path):
            return path
    return None

TANI_PYTHON = find_executable('tani_env')
UMA_PYTHON = find_executable('uma_env')
SELLA_PYTHON = find_executable('sella_env')
OB_PYTHON = find_executable('ob_env')
TS_GCN_PYTHON = find_executable('ts_gcn')
AUTOTST_PYTHON = find_executable('tst_env')
KINBOT_PYTHON = find_executable('kinbot_env')
GOFLOW_PYTHON = find_executable('goflow_env')
RITS_PYTHON = find_executable('rits_env')
ARC_PYTHON = find_executable('arc_env')
XTB_PYTHON = find_executable('xtb_env')
PYSCF_PYTHON = find_executable('pyscf_env')
# Device PySCF runs on: 'cpu', or 'gpu' to use an NVIDIA GPU via gpu4pyscf (which must be
# installed in pyscf_env). Closed-shell analytic Hessians always fall back to the CPU.
PYSCF_DEVICE = 'cpu'
RMG_ENV_NAME = 'rmg_env'
RMG_PYTHON = find_executable('rmg_env')
XTB = find_executable('xtb_env', 'xtb')


# Filesystem-discovery helpers for ML-based TS adapters (find_goflow_*,
# find_rits_*) are defined in arc/settings/external_paths.py — kept out of
# this module so settings.py stays a pure data/config layer.  We invoke
# them here so the resulting paths sit alongside the other adapter paths
# (RMG_PATH, etc.) for downstream ``settings.get(...)`` consumers.
GOFLOW_REPO_PATH = find_goflow_repo()
GOFLOW_CKPT_PATH = find_goflow_ckpt(GOFLOW_REPO_PATH)
GOFLOW_FEAT_DICT_PATH = find_goflow_feat_dict(GOFLOW_REPO_PATH)
RITS_REPO_PATH = find_rits_repo()
RITS_CKPT_PATH = find_rits_ckpt(RITS_REPO_PATH)

# Ensure BABEL_LIBDIR and BABEL_DATADIR are set before any openbabel import.
# The danagroup conda build doesn't ship activate scripts that configure these.
# Remove once the danagroup package is fixed upstream.
_ob_prefix = os.environ.get('CONDA_PREFIX', sys.prefix)
if not os.environ.get('BABEL_LIBDIR'):
    _ob_lib_dirs = glob.glob(os.path.join(_ob_prefix, 'lib', 'openbabel', '*'))
    if _ob_lib_dirs and os.path.isdir(_ob_lib_dirs[0]):
        os.environ['BABEL_LIBDIR'] = _ob_lib_dirs[0]
if not os.environ.get('BABEL_DATADIR'):
    _ob_data_dirs = glob.glob(os.path.join(_ob_prefix, 'share', 'openbabel', '*'))
    if _ob_data_dirs and os.path.isdir(_ob_data_dirs[0]):
        os.environ['BABEL_DATADIR'] = _ob_data_dirs[0]

# Set RMG_DB_PATH with fallback methods
rmg_db_candidates, rmg_candidates = list(), list()


def add_rmg_db_candidates(prefix: str) -> None:
    """Add RMG-database candidates relative to a conda/mamba env prefix."""
    if not prefix:
        return
    rmg_db_candidates.extend([
        os.path.join(prefix, 'share', 'RMG-database'),
        os.path.join(prefix, 'share', 'rmg-database'),
        os.path.join(prefix, 'share', 'rmg', 'database'),
        os.path.join(prefix, 'share', 'rmg_database'),
        os.path.join(prefix, 'share', 'RMG_database'),
        os.path.join(prefix, 'share', 'rmgdatabase'),
        os.path.join(prefix, 'share', 'RMGdatabase'),
    ])
    rmg_db_candidates.extend(glob.glob(os.path.join(prefix, 'lib', 'python*', 'site-packages', 'RMG-database')))
    rmg_db_candidates.extend(glob.glob(os.path.join(prefix, 'lib', 'python*', 'site-packages', 'rmg-database')))
    rmg_db_candidates.extend(glob.glob(os.path.join(prefix, 'lib', 'python*', 'site-packages', 'rmg_database')))
    rmg_db_candidates.extend(glob.glob(os.path.join(prefix, 'lib', 'python*', 'site-packages', 'RMG_database')))
    rmg_db_candidates.extend(glob.glob(os.path.join(prefix, 'lib', 'python*', 'site-packages', 'rmgdatabase')))
    rmg_db_candidates.extend(glob.glob(os.path.join(prefix, 'lib', 'python*', 'site-packages', 'RMGdatabase')))
    for candidate in glob.glob(os.path.join(prefix, 'share', '**', 'recommended.py'), recursive=True):
        if candidate.endswith(os.path.join('input', 'kinetics', 'families', 'recommended.py')):
            rmg_db_candidates.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(candidate)))))

# Use exported RMG_PATH & RMG_DB_PATH if available
exported_rmg_path = os.getenv("RMG_PATH")
exported_rmg_db_path = os.getenv("RMG_DB_PATH") or os.getenv("RMG_DATABASE")
if exported_rmg_path:
    rmg_candidates.append(exported_rmg_path)
if exported_rmg_db_path:
    rmg_db_candidates.append(exported_rmg_db_path)

gw = os.getenv("GITHUB_WORKSPACE")  # e.g., /home/runner/work/ARC/ARC
if gw:
    rmg_candidates.append(os.path.join(gw, 'RMG-Py'))
    rmg_db_candidates.append(os.path.join(gw, 'RMG-database'))

for python_path in sys.path:
    if 'RMG-database' in python_path or 'rmgdatabase' in python_path or 'rmg_database' in python_path:
        rmg_db_candidates.append(python_path)
    if 'RMG-Py' in python_path:
        rmg_db_candidates.append(os.path.join(os.path.dirname(python_path), 'RMG-database'))

for p in sys.path:
    if 'RMG-Py' in p:
        rmg_candidates.append(p)
        rmg_db_candidates.append(os.path.join(os.path.dirname(p), 'RMG-database'))
    if 'RMG-database' in p or 'rmgdatabase' in p or 'rmg_database' in p:
        rmg_db_candidates.append(p)

add_rmg_db_candidates(os.path.dirname(os.path.dirname(sys.executable)))
if RMG_PYTHON:
    add_rmg_db_candidates(os.path.dirname(os.path.dirname(RMG_PYTHON)))
if os.getenv('MAMBA_ROOT_PREFIX'):
    add_rmg_db_candidates(os.path.join(os.getenv('MAMBA_ROOT_PREFIX'), 'envs', 'rmg_env'))
if os.getenv('CONDA_PREFIX'):
    add_rmg_db_candidates(os.path.join(os.path.dirname(os.getenv('CONDA_PREFIX')), 'envs', 'rmg_env'))
if os.getenv('CONDA_EXE'):
    conda_base = os.path.dirname(os.path.dirname(os.getenv('CONDA_EXE')))
    add_rmg_db_candidates(os.path.join(conda_base, 'envs', 'rmg_env'))
if os.getenv('CONDA_ENVS_PATH'):
    for path in os.getenv('CONDA_ENVS_PATH').split(os.pathsep):
        add_rmg_db_candidates(os.path.join(path, 'rmg_env'))

rmg_candidates.extend([
    os.path.join(home, 'Code', 'RMG-Py'),
    os.path.join(home, 'runner', 'work', 'ARC', 'ARC', 'RMG-Py')
])
rmg_db_candidates.extend([
    os.path.join(home, 'Code', 'RMG-database'),
    os.path.join(home, 'runner', 'work', 'ARC', 'ARC', 'RMG-database')
])

# Finalize RMG_PATH and RMG_DB_PATH
for path in rmg_candidates:
    if path and os.path.isdir(path):
        RMG_PATH = path
        break
for path in rmg_db_candidates:
    if path and os.path.isdir(path):
        RMG_DB_PATH = path
        break

# CREST (an opt-in TS-search wrapper, see docs/source/TS_search.rst).
# CREST_PATH is the crest executable, CREST_ENV_PATH a shell line that activates the environment
# providing it (either one is sufficient). Leave both as None to have ARC locate CREST when it is
# first used: it then looks for versioned standalone builds under CREST_STANDALONE_DIR (or the
# ARC_CREST_STANDALONE_DIR environment variable), then in the common conda/mamba 'crest_env'
# locations under the home directory, and finally on PATH.
CREST_PATH = None
CREST_ENV_PATH = None
CREST_STANDALONE_DIR = None

