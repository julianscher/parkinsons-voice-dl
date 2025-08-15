#!/bin/bash

#SBATCH --mail-type=FAIL
#SBATCH --partition=All
#SBATCH --export=All

slurm_config="$1"
shift

CONFIG_FILE="./$slurm_config"
if [ -f "$CONFIG_FILE" ]; then
  # shellcheck disable=SC1090
  source "$CONFIG_FILE"
else
  echo "$(date) - Config file $CONFIG_FILE not found."
  exit 1
fi

cd "$REMOTE_DIR/$PROJECT_NAME" || exit 1

source "$REMOTE_DIR/env/bin/activate" || {
  echo "Failed to activate the virtual environment."
  exit 1
}

export PYTHONPATH="$REMOTE_DIR/$PROJECT_NAME:$PYTHONPATH"

retries=0

echo "$(date) - Running..."
python "$@"
exit_code=$?

while [[ "$exit_code" -eq 134 || "$exit_code" -eq 135 || "$exit_code" -eq 139 ]] && [ "$retries" -lt "$MAX_RETRIES" ]; do
  echo "$(date) - Error detected (exit code $exit_code)."
  ((retries++))
  sleep 10
  echo "$(date) - Retrying ($retries/$MAX_RETRIES)..."
  python "$@"
  exit_code=$?
done

if [ "$exit_code" -ne 0 ]; then
  echo "$(date) - Script failed with exit code $exit_code after $retries retries."
  deactivate || echo "$(date) - Failed to deactivate the virtual environment."
  exit $exit_code
else
  echo "$(date) - Script completed successfully."
  deactivate || echo "$(date) - Failed to deactivate the virtual environment."
  exit 0
fi
