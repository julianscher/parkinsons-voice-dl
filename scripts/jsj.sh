#!/bin/bash

#SBATCH --mail-type=FAIL,END
#SBATCH --partition=All
#SBATCH --export=All

slurm_config="$1"
install_remote_env="$2"
shift 2

CONFIG_FILE="./$slurm_config"
if [ -f "$CONFIG_FILE" ]; then
  # shellcheck disable=SC1090
  source "$CONFIG_FILE"
else
  echo "Config file $CONFIG_FILE not found."
  exit 1
fi

if ! command -v sbatch &> /dev/null; then
  echo "Not in a SLURM environment."
  exit 1
fi

cd "$REMOTE_DIR" || {
  echo "Failed to change directory to $REMOTE_DIR."
  exit 1
}

jsj_id=$(uuidgen | cut -d'-' -f1)
echo "Using jsj_id=$jsj_id"

if [ "$install_remote_env" = true ]; then
  rm -rf env || {
    echo "Failed to remove existing virtual environment."
    exit 1
  }

  python3 -m venv env || {
    echo "Failed to create virtual environment."
    exit 1
  }
  echo "$(date) - Virtual environment created."

  source env/bin/activate || {
    echo "Failed to activate the virtual environment."
    exit 1
  }
  echo "$(date) - Virtual environment activated."

  bash "$PROJECT_NAME/install-requirements.sh" "$PROJECT_NAME/requirements.txt" || {
    echo "pip install failed"
    exit 1
  }
  echo "$(date) - Requirements installed successfully."

  deactivate || {
    echo "$(date) - Failed to deactivate the virtual environment."
    exit 1
  }
else
  echo "$(date) - Skipping remote environment installation."
fi

num_queued_jobs() {
  squeue -u "$USER" | tail -n +2 | wc -l
}

num_queued_jobs_for_instance() {
  squeue -u "$USER" -o "%.100j" | tail -n +2 | awk -v id="$jsj_id" '$0 ~ id { count++ } END { print count+0 }'
}

submit_job() {
  config="$3"
  while [ "$(num_queued_jobs)" -ge "$MAX_JOBS" ]; do
    echo "$(date) - Waiting for available slot... ($(num_queued_jobs) jobs in queue or running)"
    sleep 10
  done

  if [ "${USE_DDP}" = true ]; then
    # To get permission to execute the script from within srun
    chmod +x "$PROJECT_NAME/scripts/ddp_job.sh"

    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=$1-$jsj_id
#SBATCH --nodes=$NNODES
#SBATCH --ntasks-per-node=1
#SBATCH --mail-user=$EMAIL
#SBATCH --mail-type=FAIL
#SBATCH --partition=All
#SBATCH --export=All

srun "$PROJECT_NAME/scripts/ddp_job.sh" "$slurm_config" main.py --config="$config.yml" --seed="$2" --slurm=True
EOF
  else
    sbatch --job-name="$1-$jsj_id" --mail-user="$EMAIL" "$PROJECT_NAME/scripts/job.sh" "$slurm_config" "main.py" \
       --config="$config.yml" \
       --seed="$2" \
       --slurm=True
  fi

  echo "$(date) - Submitted job $1-$jsj_id with seed $2"
}

if [ "${USE_DDP}" = true ]; then
  # shellcheck disable=SC2155
  export RDZV_ID=$(uuidgen)
  echo "Using RDZV_ID=$RDZV_ID"
fi

for config in "$@"; do
  echo "$(date) - Submitting jobs for configuration: $config"
  for seed in $(seq 1 $(("$RUNS"))); do
    job_name="$JOB_NAME_PREFIX-$config-$seed"
    submit_job "$job_name" "$seed" "$config"
  done
done

echo "$(date) - All jobs submitted."

consecutive_zero_counts=0

while [ "$consecutive_zero_counts" -lt 3 ]; do
  current_jobs=$(num_queued_jobs_for_instance)

  if [ "$current_jobs" -eq 0 ]; then
    ((consecutive_zero_counts++))
    echo "$(date) - No jobs detected ($consecutive_zero_counts/3)"
  else
    echo "$(date) - Jobs still running ($current_jobs)"
    consecutive_zero_counts=0
  fi

  sleep 20
done

echo "$(date) - All jobs completed."
