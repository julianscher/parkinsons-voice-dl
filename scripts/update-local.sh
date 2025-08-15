#!/bin/bash

CONFIG_FILE="./.slurm_config"
if [ -f "$CONFIG_FILE" ]; then
  # shellcheck disable=SC1090
  source "$CONFIG_FILE"
else
  echo "Config file $CONFIG_FILE not found."
  exit 1
fi

REMOTE_DIR_LOGS="$REMOTE_DIR/$PROJECT_NAME/results/logs"
LOCAL_DIR_LOGS="$LOCAL_DIR/results/"
LOCAL_DIR_SLURM_OUT="$LOCAL_DIR/results/slurm_out"

mkdir -p "$LOCAL_DIR_LOGS"
mkdir -p "$LOCAL_DIR_SLURM_OUT"

rsync -a --info=progress2 --stats -e ssh "$REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR_LOGS" "$LOCAL_DIR_LOGS"
rsync -a --info=progress2 --stats -e ssh --include="slurm-*.out" --exclude="*" "$REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR/" "$LOCAL_DIR_SLURM_OUT"
