# SLURM


## Configuration

Create `scripts/.slurm_config` file.

### Example:
```
REMOTE_USER="username" # Remote server username
REMOTE_HOST="remote.example.com" # Remote server address or hostname

EMAIL="user@example.com" # Contact email address for notifications/logging

PROJECT_NAME="project-name" # Name of the project or experiment
REMOTE_DIR="/home/u/username/remote-dir" # Path to the project directory on the remote server
LOCAL_DIR="/Users/localuser/path/to/project" # Path to the project directory on the local machine

JOB_NAME_PREFIX=JOB # Prefix used when naming jobs

RUNS=5 # Number of seeds to execute for each job (configuration)
MAX_JOBS=20 # Maximum number of jobs to run in parallel
MAX_RETRIES=5 # Maximum number of retries allowed for failed jobs

USE_DDP=false # Whether to use Distributed Data Parallel (true/false)
NNODES=1 # Number of nodes to use in the distributed setup
NPROC_PER_NODE=1 # Number of processes per node for distributed training
RDZV_BACKEND=c10d # Rendezvous backend used for coordinating distributed jobs
```


## rsync Version

We use some modern features of `rsync`, so make sure a recent version is installed on your system (tested with version 3.4.1). For example, macOS Sequoia comes with version 2.6.9 from 2006, which is outdated.

Check your rsync version with:
```bash
rsync --version
```


## Job Submission

Make sure you are in the `scripts` directory.

### Submit jobs with:
```bash
bash submit-jobs.sh [config1] [config2] ...
```

### For example, to submit jobs for the `mlp` configuration:
```bash
bash submit-jobs.sh mlp_baseline
```

### Options:
- `-c` – cancel all current jobs,
- `-r` – cancel all current jobs and delete remote data
- `-l` – cancel all current jobs and delete remote results data
- `-e` – do NOT (re)create the remote virtual environment

### Execute with Distributed Data Parallelism (DDP)

- Set the flag `USE_DDP` in `scripts/.slurm_config` to true
- Ensure that the flag `use_ddp` in the config files in `configs/` is also set to true
- For example, for running experiments on 4 nodes, set `NNODES=4` in `scripts/.slurm_config`


## Fetch Results

### Download results and SLURM output files:
```bash
bash update-local.sh
```
