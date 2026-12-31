"""
Submit scripts and incore commands
"""


# commands to execute ESS incore (without cluster software submission)
incore_commands = {
    'gaussian': ['g16 < input.gjf > input.log',
                 'formchk check.chk check.fchk',
                 ],
    'xtb': [
        'bash -lc "set -euo pipefail; '
        'export LC_ALL=C; export OPENBLAS_NUM_THREADS=1; '
        'if command -v micromamba >/dev/null 2>&1; then '
        '    micromamba run -n xtb_env bash input.sh; '
        'elif command -v conda >/dev/null 2>&1 || command -v mamba >/dev/null 2>&1; then '
        '    conda   run -n xtb_env bash input.sh; '
        'else '
        '    echo \'❌ Micromamba/Mamba/Conda required\' >&2; exit 1; '
        'fi"'
    ],
    'xtb_gsm': [
        'bash -lc "set -euo pipefail; '
        'if command -v micromamba >/dev/null 2>&1; then '
        '    micromamba run -n xtb_env ./gsm.orca; '
        'elif command -v conda >/dev/null 2>&1 || command -v mamba >/dev/null 2>&1; then '
        '    conda run -n xtb_env ./gsm.orca; '
        'else '
        '    echo \'❌ Micromamba/Mamba/Conda required\' >&2; exit 1; '
        'fi"'
    ],
    'sella': [
        'bash -lc "set -euo pipefail; '
        'if command -v micromamba >/dev/null 2>&1; then '
        '    micromamba run -n sella_env python sella_runner.py; '
        'elif command -v mamba >/dev/null 2>&1 || command -v conda >/dev/null 2>&1; then '
        '    conda run -n sella_env python sella_runner.py; '
        'else '
        '    echo \'❌ Micromamba/Mamba/Conda required\' >&2; exit 1; '
        'fi"'
    ],
}


# Submission scripts for pipe_worker array jobs, keyed by cluster scheduler type.
# These are server-independent templates. PipeRun.write_submit_script() formats
# them with: name, max_task_num, pipe_root, python_exe, cpus, memory, queue, env_setup, and
# arc_root. env_setup is shell code that sets PYTHONPATH with the driver's ARC root first, and
# arc_root is that root escaped for an HTCondor ``environment`` value, so a template should keep
# {env_setup} (or, for HTCondor, {arc_root}) for its workers to import the driver's ARC.
# Legacy note: this dict was previously keyed by server name and used for the
# old HDF5-based pipe.py design. It is now keyed by cluster scheduler type.
pipe_submit = {
    'slurm': """#!/bin/bash -l
#SBATCH -J {name}
#SBATCH -p {queue}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --mem={memory}
#SBATCH --array=1-{max_task_num}
#SBATCH -o {pipe_root}/out_%a.txt
#SBATCH -e {pipe_root}/err_%a.txt

{env_setup}
WORKER_ID=$SLURM_ARRAY_TASK_ID

{python_exe} -m arc.scripts.pipe_worker --pipe_root {pipe_root} --worker_id $WORKER_ID
""",
    # ARC passes a base-2-derived MiB integer into the PBS template. On our PBS
    # systems, the `mb` suffix is interpreted accordingly, so the directive
    # remains `mem={memory}mb` even though ARC's internal conversion uses
    # 1 GiB = 1024 MiB.
    'pbs': """#!/bin/bash -l
#PBS -N {name}
#PBS -q {queue}
#PBS -l ncpus={cpus}
#PBS -l mem={memory}mb
#PBS -J 1-{max_task_num}

{env_setup}
WORKER_ID="$PBS_ARRAY_INDEX"

{python_exe} -m arc.scripts.pipe_worker --pipe_root {pipe_root} --worker_id "$WORKER_ID"
""",
    'sge': """#!/bin/bash -l
#$ -N {name}
#$ -q {queue}
#$ -pe smp {cpus}
#$ -l h_vmem={memory}M
#$ -t 1-{max_task_num}
#$ -o {pipe_root}/out_$SGE_TASK_ID.txt
#$ -e {pipe_root}/err_$SGE_TASK_ID.txt

{env_setup}
WORKER_ID=$SGE_TASK_ID

{python_exe} -m arc.scripts.pipe_worker --pipe_root {pipe_root} --worker_id $WORKER_ID
""",
    'htcondor': """executable = {python_exe}
arguments = -m arc.scripts.pipe_worker --pipe_root {pipe_root} --worker_id $(Process)
environment = "PYTHONPATH='{arc_root}'"
request_cpus = {cpus}
request_memory = {memory}
output = {pipe_root}/out_$(Process).txt
error = {pipe_root}/err_$(Process).txt
log = {pipe_root}/condor.log
queue {max_task_num}
""",
    # No queueing system: run the array locally as a pool of background worker processes.
    # Pipe workers claim tasks from the shared pipe root themselves, so plain concurrent
    # workers reproduce array semantics without a scheduler. Each worker is pinned to
    # {cpus} threads so the pool cannot oversubscribe the machine.
    'local': """#!/bin/bash

export OMP_NUM_THREADS={cpus}
export MKL_NUM_THREADS={cpus}
export OPENBLAS_NUM_THREADS={cpus}

for WORKER_ID in $(seq 1 {max_task_num}); do
    (
{env_setup}
        export ARC_PIPE_LOCAL_CPUS={cpus}
        {python_exe} -m arc.scripts.pipe_worker --pipe_root {pipe_root} --worker_id $WORKER_ID
    ) > {pipe_root}/out_$WORKER_ID.txt 2> {pipe_root}/err_$WORKER_ID.txt &
done

wait
""",
}


# Submission scripts for queue-executed ASE (e.g. UMA/fairchem MLIP) jobs, keyed by cluster
# scheduler type. These are server-independent templates. ASEAdapter.get_queue_submit_script()
# formats them with: name, cpus, memory, t_max, pwd, env_setup, command, and the optional
# directive fields queue_directive/gpu_directive (Slurm) or queue_directive/gpu_select (PBS),
# each rendered as an empty string when the job does not request it. ``pwd`` is the job's
# submission directory (the remote path, or the local path for a 'local' server).
ase_submit = {
    'slurm': """#!/bin/bash -l

#SBATCH -J {name}
{queue_directive}#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --mem-per-cpu={memory}
#SBATCH -t {t_max}
#SBATCH -o out.txt
#SBATCH -e err.txt
{gpu_directive}
. ~/.bashrc

cd "{pwd}"
JOB_DIR="$(pwd)"  # resolve the submission directory to an absolute path for the ASE script below

export OMP_NUM_THREADS={cpus}
export MKL_NUM_THREADS={cpus}
export OPENBLAS_NUM_THREADS={cpus}

{env_setup}

touch initial_time

{command}

touch final_time
""",
    'pbs': """#!/bin/bash -l

#PBS -N {name}
{queue_directive}#PBS -l select=1:ncpus={cpus}:mem={memory}mb{gpu_select}
#PBS -l walltime={t_max}
#PBS -o out.txt
#PBS -e err.txt

. ~/.bashrc

cd "{pwd}"
JOB_DIR="$(pwd)"  # resolve the submission directory to an absolute path for the ASE script below

export OMP_NUM_THREADS={cpus}
export MKL_NUM_THREADS={cpus}
export OPENBLAS_NUM_THREADS={cpus}

{env_setup}

touch initial_time

{command}

touch final_time
""",
}


# Submission scripts stored as a dictionary with server and software as primary and secondary keys
submit_scripts = {
    'local': {
        # ARC passes a base-2-derived MiB integer into this sample PBS
        # template. On our PBS systems, the `mb` suffix is interpreted in
        # base-2, so the directive stays `mem={memory}mb`.
        'gaussian': """#!/bin/bash -l
#SBATCH -p normal
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

export g16root=/home/gridsan/groups/GRPAPI/Software
export PATH=$g16root/g16/:$g16root/gv:$PATH
which g16

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

GAUSS_SCRDIR=/state/partition1/user/{un}/$SLURM_JOB_NAME-$SLURM_JOB_ID
export $GAUSS_SCRDIR
. $g16root/g16/bsd/g16.profile

mkdir -p $GAUSS_SCRDIR

g16 < input.gjf > input.log

rm -rf $GAUSS_SCRDIR

touch final_time

        """,
        'orca': """#!/bin/bash -l
#SBATCH -p normal
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

WorkDir=/state/partition1/user/{un}/$SLURM_JOB_NAME-$SLURM_JOB_ID
SubmitDir=`pwd`

#openmpi
export PATH=/home/gridsan/alongd/openmpi-3.1.4/bin:$PATH
export LD_LIBRARY_PATH=/home/gridsan/alongd/openmpi-3.1.4/lib:$LD_LIBRARY_PATH

#Orca
orcadir=/home/gridsan/alongd/orca_4_2_1_linux_x86-64_openmpi314
export PATH=/home/gridsan/alongd/orca_4_2_1_linux_x86-64_openmpi314:$PATH
export LD_LIBRARY_PATH=/home/gridsan/alongd/orca_4_2_1_linux_x86-64_openmpi314:$LD_LIBRARY_PATH
echo "orcaversion"
which orca
mkdir -p $WorkDir
cd $WorkDir
cp $SubmitDir/input.in .
cp $SubmitDir/guess.gbw . 2>/dev/null

$orcadir/orca input.in > input.log
cp input.log  $SubmitDir/
cp input.gbw  $SubmitDir/ 2>/dev/null
cp input_IRC_*_trj.xyz  $SubmitDir/ 2>/dev/null
rm -rf  $WorkDir

touch final_time

""",
        'molpro': """#!/bin/bash -l
#SBATCH -p long
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

export PATH=/opt/molpro/molprop_2015_1_linux_x86_64_i8/bin:$PATH

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

sdir=/scratch/{un}/$SLURM_JOB_NAME-$SLURM_JOB_ID
SubmitDir=`pwd`

mkdir -p $sdir
cd $sdir

cp "$SubmitDir/input.in" .

molpro -n {cpus} -d $sdir input.in

cp input.* "$SubmitDir/"
cp geometry*.* "$SubmitDir/"

rm -rf $sdir

touch final_time

""",
        'gcn': """#!/bin/bash -l
#SBATCH -p long
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

conda activate ts_gcn

python $arc_path/arc/job/adapters/scripts/gcn_script.py --yml_in_path input.yml

touch final_time

""",
        'cfour': """#!/bin/bash -l
#SBATCH -p long
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

module load intel/2020.1.217 openmpi/4.0.3 cfour-mpi/2.1

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

export CFOUR_NUM_CORES=$SLURM_NTASKS

xcfour > output.out

# Clean the symlink:
if [[ -L "GENBAS" ]]; then unlink GENBAS; fi

touch final_time
""",
        'xtb': """#!/bin/bash -l
#SBATCH -p long
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

conda activate xtb_env

export OMP_NUM_THREADS={cpus},1
export OMP_MAX_ACTIVE_LEVELS=1
setenv OMP_SCHEDULE "dynamic"
export MKL_NUM_THREADS={cpus}
export XTBPATH=$PWD  # Add here all paths were configuration and/or parameter files are stored.

bash input.sh > output.out

touch final_time

""",
        'xtb_gsm': """#!/bin/bash -l
#SBATCH -p long
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

conda activate xtb_env

./gsm.orca

touch final_time

""",
    },

    'atlas': {
        # Atlas uses HTCondor, see docs here: https://htcondor.readthedocs.io/en/latest/
        # Gaussian 09
        'gaussian': """Universe      = vanilla

+JobName      = "{name}"

log           = job.log
output        = out.txt
error         = err.txt

getenv        = True
+g09root      = "/Local/ce_dana"
+PATH         = "$(g09root)/g09:$PATH"
+GAUSS_EXEDIR = "$(g09root)/g09:$GAUSS_EXEDIR"
environment   = "GAUSS_EXEDIR=/Local/ce_dana/g09 GAUSS_SCRDIR=/storage/ce_dana/{un}/scratch/g09/ g09root=/Local/ce_dana"

should_transfer_files = no

executable = job.sh

request_cpus  = {cpus}
request_memory = {memory}MB

queue

""",
        # will be renamed to ``job.sh`` when uploaded
        'gaussian_job': """#!/bin/csh

touch initial_time

mkdir -p /storage/ce_dana/{un}/scratch/g09/

source /Local/ce_dana/g09/bsd/g09.login

/Local/ce_dana/g09/g09 < input.gjf > input.log

touch final_time

""",

        # Orca
        'orca': """Universe      = vanilla

+JobName      = "{name}"

log           = job.log
output        = out.txt
error         = err.txt

getenv        = True
+WorkDir      = "/storage/ce_dana/{un}/scratch/orca/{name}"
environment   = "WorkDir=/storage/ce_dana/{un}/scratch/orca/{name}"

should_transfer_files = no

executable = job.sh

request_cpus  = {cpus}
request_memory = {memory}MB

queue

""",
        # will be renamed to ``job.sh`` when uploaded
        'orca_job': """#!/bin/bash -l

touch initial_time

export OrcaDir=/Local/ce_dana/orca_4_0_1_2_linux_x86-64_openmpi202
export PATH=$PATH:$OrcaDir

export OMPI_Dir=/Local/ce_dana/openmpi-2.0.2/bin
export PATH=$PATH:$OMPI_Dir

export LD_LIBRARY_PATH=/Local/ce_dana/openmpi-2.0.2/lib:$LD_LIBRARY_PATH

SubmitDir=`pwd`

which orca

mkdir -p $WorkDir
cd $WorkDir

cp "$SubmitDir/input.in" .
cp "$SubmitDir/guess.gbw" . 2>/dev/null

${{OrcaDir}}/orca input.in > input.log

cd $SubmitDir
cp "$WorkDir/input.log" .
cp "$WorkDir/input_property.txt" .
cp "$WorkDir/input.gbw" . 2>/dev/null
cp "$WorkDir"/input_IRC_*_trj.xyz . 2>/dev/null

rm -rf $WorkDir

touch final_time

""",
    },

    'server1': {
        # Gaussian 16
        'gaussian': """#!/bin/bash -l
#SBATCH -p long
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

export g16root=/opt
which g16

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

WorkDir=/scratch/{un}/$SLURM_JOB_NAME-$SLURM_JOB_ID
SubmitDir=`pwd`

GAUSS_SCRDIR=/scratch/{un}/g16/$SLURM_JOB_NAME-$SLURM_JOB_ID
export GAUSS_SCRDIR

mkdir -p $GAUSS_SCRDIR
mkdir -p $WorkDir

cd $WorkDir
. $g16root/g16/bsd/g16.profile

cp "$SubmitDir/input.gjf" .
cp "$SubmitDir/check.chk" .

g16 < input.gjf > input.log
formchk check.chk check.fchk
cp * "$SubmitDir/"

rm -rf $GAUSS_SCRDIR
rm -rf $WorkDir

touch final_time

""",
        # QChem 5.2
        'qchem': """#!/bin/bash -l

#$ -N {name}
#$ -l long{architecture}
#$ -l h_rt={t_max}
#$ -pe singlenode {cpus}
#$ -l h=!node60.cluster
#$ -cwd
#$ -o out.txt
#$ -e err.txt

echo "Running on node:"
hostname

source /opt/qchem/qcenv.sh

export QC=/opt/qchem
export QCSCRATCH=/scratch/{un}/{name}
export QCLOCALSCR=/scratch/{un}/{name}/qlscratch
. $QC/qcenv.sh

mkdir -p /scratch/{un}/{name}/qlscratch

touch initial_time

qchem -nt {cpus} input.in output.out

rm -r /scratch/{un}/{name}

touch final_time

""",
        # Molpro 2015
        'molpro': """#!/bin/bash -l
#SBATCH -p long
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

export PATH=/opt/molpro/molprop_2015_1_linux_x86_64_i8/bin:$PATH

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

sdir=/scratch/{un}/$SLURM_JOB_NAME-$SLURM_JOB_ID
SubmitDir=`pwd`

mkdir -p $sdir
cd $sdir

cp "$SubmitDir/input.in" .

molpro -n {cpus} -d $sdir input.in

cp input.* "$SubmitDir/"
cp geometry*.* "$SubmitDir/"

rm -rf $sdir

touch final_time

""",
        # Orca
        'orca': """#!/bin/bash -l
#SBATCH -p normal
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

export PATH=/opt/orca_4_2_1_linux_x86-64_openmpi314/:/opt/openmpi-3.1.4/bin/:$PATH
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/openmpi-3.1.4/lib/:/opt/openmpi-3.1.4/etc
which orca

export ORCA_DIR=/cm/shared/modulefiles/c3ddb/orca/4.1.2/
export OMPI_DIR=/cm/shared/modulefiles/c3ddb/openmpi/3.1.3/
export PATH=$PATH:$ORCA_DIR
export PATH=$PATH:$OMPI_DIR

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

WorkDir=/scratch/users/{un}/$SLURM_JOB_NAME-$SLURM_JOB_ID
SubmitDir=`pwd`

mkdir -p $WorkDir
cd $WorkDir

cp "$SubmitDir/input.in" .
cp "$SubmitDir/guess.gbw" . 2>/dev/null

${ORCA_DIR}/orca input.in > input.log
cp * "$SubmitDir/"

rm -rf $WorkDir

touch final_time

""",
        # TeraChem
        'terachem': """#!/bin/bash -l
#SBATCH -J {name}
#SBATCH -t {t_max}
#SBATCH --cpus-per-task=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:2
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

module load cuda92/toolkit
module load medsci
module load terachem

terachem input.in > output.out

touch final_time

""",
    },

    'server2': {
        # Gaussian 16
        'gaussian': """#!/bin/bash -l

#$ -N {name}
#$ -l long{architecture}
#$ -l h_rt={t_max}
#$ -l h_vmem={memory}M
#$ -pe singlenode {cpus}
#$ -cwd
#$ -o out.txt
#$ -e err.txt

echo "Running on node:"
hostname

touch initial_time

g16root=/opt
GAUSS_SCRDIR=/scratch/{un}/{name}
export g16root GAUSS_SCRDIR
. $g16root/g16/bsd/g16.profile
mkdir -p /scratch/{un}/{name}

g16 input.gjf

rm -r /scratch/{un}/{name}

touch final_time

""",
        # Gaussian 03
        'gaussian03_pharos': """#!/bin/bash -l

#$ -N {name}
#$ -l long{architecture}
#$ -l h_rt={t_max}
#$ -l h_vmem={memory}M
#$ -pe singlenode {cpus}
#$ -l h=!node60.cluster
#$ -cwd
#$ -o out.txt
#$ -e err.txt

echo "Running on node:"
hostname

touch initial_time

g03root=/opt
GAUSS_SCRDIR=/scratch/{un}/{name}
export g03root GAUSS_SCRDIR
. $g03root/g03/bsd/g03.profile
mkdir -p /scratch/{un}/{name}

g03 input.gjf

rm -r /scratch/{un}/{name}

touch final_time

""",
        # QChem 5.2
        'qchem': """#!/bin/bash -l

#$ -N {name}
#$ -l long{architecture}
#$ -l h_rt={t_max}
#$ -pe singlenode {cpus}
#$ -l h=!node60.cluster
#$ -cwd
#$ -o out.txt
#$ -e err.txt

echo "Running on node:"
hostname

touch initial_time

source /opt/qchem/qcenv.sh

export QC=/opt/qchem
export QCSCRATCH=/scratch/{un}/{name}
export QCLOCALSCR=/scratch/{un}/{name}/qlscratch
. $QC/qcenv.sh

mkdir -p /scratch/{un}/{name}/qlscratch

qchem -nt {cpus} input.in output.out

rm -r /scratch/{un}/{name}

touch final_time

""",
        # Molpro 2012
        'molpro': """#! /bin/bash -l

#$ -N {name}
#$ -l long{architecture}
#$ -l h_rt={t_max}
#$ -pe singlenode {cpus}
#$ -l h=!node60.cluster
#$ -cwd
#$ -o out.txt
#$ -e err.txt

echo "Running on node:"
hostname

touch initial_time

export PATH=/opt/molpro2012/molprop_2012_1_Linux_x86_64_i8/bin:$PATH

sdir=/scratch/{un}
mkdir -p /scratch/{un}/qlscratch

molpro -d $sdir -n {cpus} input.in

touch final_time

""",
        # OneDMin
        'onedmin': """#! /bin/bash -l

#$ -N {name}
#$ -l long{architecture}
#$ -l h_rt={t_max}
#$ -pe singlenode {cpus}
#$ -l h=!node60.cluster
#$ -cwd
#$ -o out.txt
#$ -e err.txt

echo "Running on node:"
hostname

touch initial_time

WorkDir=`pwd`
cd
sdir=/scratch/{un}
mkdir -p /scratch/{un}/onedmin
cd $WorkDir

~/auto1dmin/exe/auto1dmin.x < input.in > output.out

touch final_time

""",
        # Orca
        'orca': """#!/bin/bash -l

#$ -N {name}
#$ -l long{architecture}
#$ -l h_rt={t_max}
#$ -l h_vmem={memory}M
#$ -pe singlenode {cpus}
#$ -cwd
#$ -o out.txt
#$ -e err.txt

echo "Running on node:"
hostname

touch initial_time

export PATH=/opt/orca/:$PATH
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/lib/:/usr/local/etc

WorkDir=/scratch/{un}/{name}
SubmitDir=`pwd`

mkdir -p $WorkDir
cd $WorkDir

cp "$SubmitDir/input.in" .
cp "$SubmitDir/guess.gbw" . 2>/dev/null

/opt/orca/orca input.in > input.log
cp * "$SubmitDir/"

rm -rf $WorkDir

touch final_time

""",
    },
    'txe1': {
        'orca': """#!/bin/bash -l
#SBATCH -p normal
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time=5-0:00:00
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "memory per node : $SLURM_MEM_PER_NODE
echo "memory per cpu : $SLURM_MEM_PER_CPU
echo "============================================================"

touch initial_time

WorkDir=/state/partition1/user/{un}/$SLURM_JOB_NAME-$SLURM_JOB_ID
SubmitDir=`pwd`

#openmpi
export PATH=/home/gridsan/groups/GRPAPI/Software/openmpi-3.1.4/bin:$PATH
export LD_LIBRARY_PATH=/home/gridsan/groups/GRPAPI/Software/openmpi-3.1.4/lib:$LD_LIBRARY_PATH

#Orca
orcadir=/home/gridsan/groups/GRPAPI/Software/orca_4_2_1_linux_x86-64_openmpi314
export PATH=/home/gridsan/groups/GRPAPI/Software/orca_4_2_1_linux_x86-64_openmpi314:$PATH
export LD_LIBRARY_PATH=/home/gridsan/groups/GRPAPI/Software/orca_4_2_1_linux_x86-64_openmpi314:$LD_LIBRARY_PATH
echo "orcaversion"
which orca
mkdir -p $WorkDir
cd $WorkDir
cp $SubmitDir/input.in .
cp $SubmitDir/guess.gbw . 2>/dev/null

$orcadir/orca input.in > input.log
cp input.log  $SubmitDir/
cp input.gbw  $SubmitDir/ 2>/dev/null
cp input_IRC_*_trj.xyz  $SubmitDir/ 2>/dev/null
rm -rf  $WorkDir

touch final_time

        """,
    },
    'pbs_sample': {
        'gaussian': """#!/bin/bash -l
#PBS -q {queue}
#PBS -l nodes=1:ppn={cpus}
#PBS -l mem={memory}mb
#PBS -l walltime=48:00:00
#PBS -N {name}
#PBS -o out.txt
#PBS -e err.txt

touch initial_time

export g16root=/home/{un}/Software
export PATH=$g16root/g16/:$g16root/gv:$PATH
which g16

. $g16root/g16/bsd/g16.profile

export GAUSS_SCRDIR=/home/{un}/scratch/$SLURM_JOB_NAME-$SLURM_JOB_ID
mkdir -p $GAUSS_SCRDIR
chmod 750 $GAUSS_SCRDIR

g16 < input.gjf > input.log

rm -rf $GAUSS_SCRDIR

touch final_time

    """,
    },
 'server3': {
        'gaussian': """#!/bin/bash -l
#SBATCH -p normal
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

export g16root=/home/gridsan/groups/GRPAPI/Software
export PATH=$g16root/g16/:$g16root/gv:$PATH
which g16

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

GAUSS_SCRDIR=/state/partition1/user/{un}/$SLURM_JOB_NAME-$SLURM_JOB_ID
export $GAUSS_SCRDIR
. $g16root/g16/bsd/g16.profile

mkdir -p $GAUSS_SCRDIR

g16 < input.gjf > input.log

rm -rf $GAUSS_SCRDIR

touch final_time

        """,
        'orca': """#!/bin/bash -l
#SBATCH -p normal
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

WorkDir=/state/partition1/user/{un}/$SLURM_JOB_NAME-$SLURM_JOB_ID
SubmitDir=`pwd`

#openmpi
export PATH=/home/gridsan/alongd/openmpi-3.1.4/bin:$PATH
export LD_LIBRARY_PATH=/home/gridsan/alongd/openmpi-3.1.4/lib:$LD_LIBRARY_PATH

#Orca
orcadir=/home/gridsan/alongd/orca_4_2_1_linux_x86-64_openmpi314
export PATH=/home/gridsan/alongd/orca_4_2_1_linux_x86-64_openmpi314:$PATH
export LD_LIBRARY_PATH=/home/gridsan/alongd/orca_4_2_1_linux_x86-64_openmpi314:$LD_LIBRARY_PATH
echo "orcaversion"
which orca
mkdir -p $WorkDir
cd $WorkDir
cp $SubmitDir/input.in .
cp $SubmitDir/guess.gbw . 2>/dev/null

$orcadir/orca input.in > input.log
cp input.log  $SubmitDir/
cp input.gbw  $SubmitDir/ 2>/dev/null
cp input_IRC_*_trj.xyz  $SubmitDir/ 2>/dev/null
rm -rf  $WorkDir

touch final_time

""",
        'molpro': """#!/bin/bash -l
#SBATCH -p long
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

export PATH=/opt/molpro/molprop_2015_1_linux_x86_64_i8/bin:$PATH

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

sdir=/scratch/{un}/$SLURM_JOB_NAME-$SLURM_JOB_ID
SubmitDir=`pwd`

mkdir -p $sdir
cd $sdir

cp "$SubmitDir/input.in" .

molpro -n {cpus} -d $sdir input.in

cp input.* "$SubmitDir/"
cp geometry*.* "$SubmitDir/"

rm -rf $sdir

touch final_time

""",
        'gcn': """#!/bin/bash -l
#SBATCH -p long
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

conda activate ts_gcn

python $arc_path/arc/job/adapters/scripts/gcn_script.py --yml_in_path input.yml

touch final_time

""",
        'cfour': """#!/bin/bash -l
#SBATCH -p long
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

module load intel/2020.1.217 openmpi/4.0.3 cfour-mpi/2.1

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

export CFOUR_NUM_CORES=$SLURM_NTASKS

xcfour > output.out

# Clean the symlink:
if [[ -L "GENBAS" ]]; then unlink GENBAS; fi

touch final_time
""",
        'xtb': """#!/bin/bash -l
#SBATCH -p long
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

conda activate xtb_env

export OMP_NUM_THREADS={cpus},1
export OMP_MAX_ACTIVE_LEVELS=1
setenv OMP_SCHEDULE "dynamic"
export MKL_NUM_THREADS={cpus}
export XTBPATH=$PWD  # Add here all paths were configuration and/or parameter files are stored.

bash input.sh > output.out

touch final_time

""",
        'xtb_gsm': """#!/bin/bash -l
#SBATCH -p long
#SBATCH -J {name}
#SBATCH -N 1
#SBATCH -n {cpus}
#SBATCH --time={t_max}
#SBATCH --mem-per-cpu={memory}
#SBATCH -o out.txt
#SBATCH -e err.txt

echo "============================================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Job Name : $SLURM_JOB_NAME"
echo "Starting on : $(date)"
echo "Running on node : $SLURMD_NODENAME"
echo "Current directory : $(pwd)"
echo "============================================================"

touch initial_time

conda activate xtb_env

./gsm.orca

touch final_time

""",
},
    }
