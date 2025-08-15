#!/bin/bash

CONFIG_FILE="./.slurm_config"
if [ -f "$CONFIG_FILE" ]; then
  # shellcheck disable=SC1090
  source "$CONFIG_FILE"
else
  echo "Config file $CONFIG_FILE not found."
  exit 1
fi

remove_all_files=false
cancel_all_jobs=false
remove_results=false
install_remote_env=true

configs=()

for arg in "$@"; do
  case "$arg" in
    -r) remove_all_files=true ;;
    -c) cancel_all_jobs=true ;;
    -l) remove_results=true ;;
    -e) install_remote_env=false ;;
    *) configs+=("$arg") ;;
  esac
done

job_name="JSJ"
script_name="jsj.sh"

if [ ${#configs[@]} -gt 0 ]; then
  job_name+="-$(IFS=+; echo "${configs[*]}")"
fi

if [ "$remove_all_files" = true ]; then
  echo "Canceling all SLURM jobs..."
  echo "Removing data from remote server..."
  # shellcheck disable=SC2029
  ssh "$REMOTE_USER@$REMOTE_HOST" "scancel -u $REMOTE_USER && rm -rf $REMOTE_DIR && mkdir -p $REMOTE_DIR && exit 0"
elif [ "$remove_results" = true ]; then
  echo "Canceling all SLURM jobs..."
  echo "Removing results data from remote server..."
  # shellcheck disable=SC2029
  ssh "$REMOTE_USER@$REMOTE_HOST" "
    scancel -u $REMOTE_USER && \
    rm -rf $REMOTE_DIR/$PROJECT_NAME/results && \
    find $REMOTE_DIR -type f -name '*.out' -delete && \
    exit 0
  "
elif [ "$cancel_all_jobs" = true ]; then
  echo "Canceling all SLURM jobs..."
  # shellcheck disable=SC2029
  ssh "$REMOTE_USER@$REMOTE_HOST" "scancel -u $REMOTE_USER && exit 0"
fi

echo "Transferring files to remote server..."
rsync -a --delete --info=progress2 --stats -e ssh \
  --include="*/" \
  --include="configs/**" \
  --include="data/**" \
  --include="scripts/**" \
  --include="src/**" \
  --include="main.py" \
  --include="install-requirements.sh" \
  --include="requirements.txt" \
  --exclude="*" \
  --prune-empty-dirs \
  "$LOCAL_DIR" "$REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR"

echo "Logging in and submitting SLURM job..."
ssh "$REMOTE_USER@$REMOTE_HOST" bash -s -- "$REMOTE_DIR" "$PROJECT_NAME" "$script_name" "$job_name" "$EMAIL" "$install_remote_env" "${configs[@]}" << 'EOF'
  remote_dir="$1"
  project_name="$2"
  script_name="$3"
  job_name="$4"
  email="$5"
  install_remote_env="$6"
  shift 6

  cd $remote_dir
  if command -v sbatch > /dev/null; then
    sbatch --job-name="$job_name" --mail-user="$email" --no-requeue $project_name/scripts/$script_name "$project_name/scripts/.slurm_config" "$install_remote_env" "$@"
    exit 0
  else
    echo "Not in a SLURM environment."
    exit 1
  fi
EOF
