#!/bin/bash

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

export LOGLEVEL=DEBUG
export NCCL_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG=DETAIL

echo "$(date) - Starting on $(hostname) (rank: $SLURM_NODEID)"
echo "SLURM_NNODES: $SLURM_NNODES"
echo "SLURM_NODELIST: $SLURM_JOB_NODELIST"

mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
head_node="${nodes[0]}"

echo "Resolved head node: $head_node"
echo "Testing hostname resolution..."
if ! getent hosts "$head_node"; then
  echo "ERROR: Cannot resolve hostname: $head_node"
  exit 1
fi

MASTER_PORT=${MASTER_PORT:-29500}
RDZV_ENDPOINT=$(getent hosts "$head_node" | awk '{ print $1 }'):$MASTER_PORT
echo "Resolved RDZV endpoint: $RDZV_ENDPOINT"

# Test port availability on head node
if [[ "$(hostname)" == "$head_node.cip.ifi.lmu.de" ]]; then
  echo "Checking if port $MASTER_PORT is free on head node..."
  if lsof -i :"$MASTER_PORT" &>/dev/null; then
    echo "ERROR: Port $MASTER_PORT is already in use on $head_node"
    exit 1
  else
    echo "Port $MASTER_PORT is available."
  fi
fi

NNODES=${NNODES:-$SLURM_NNODES}
NPROC_PER_NODE=${NPROC_PER_NODE:-$SLURM_GPUS_PER_NODE}
RDZV_BACKEND=${RDZV_BACKEND:-c10d}
NODE_RANK=${SLURM_NODEID}

echo "Launching torchrun:"
echo "  NNODES=$NNODES"
echo "  NPROC_PER_NODE=$NPROC_PER_NODE"
echo "  NODE_RANK=$NODE_RANK"
echo "  RDZV_ENDPOINT=$RDZV_ENDPOINT"
echo "  RDZV_BACKEND=$RDZV_BACKEND"
echo "  RDZV_ID=$RDZV_ID"

torchrun \
  --nnodes="$NNODES" \
  --nproc_per_node="$NPROC_PER_NODE" \
  --node_rank="$NODE_RANK" \
  --rdzv_backend="$RDZV_BACKEND" \
  --rdzv_endpoint="$RDZV_ENDPOINT" \
  --rdzv_id="$RDZV_ID" \
  "$@"
exit_code=$?

if [ "$exit_code" -ne 0 ]; then
  echo "$(date) - Script failed with exit code $exit_code."
  deactivate || echo "$(date) - Failed to deactivate the virtual environment."
  exit $exit_code
else
  echo "$(date) - Script completed successfully."
  deactivate || echo "$(date) - Failed to deactivate the virtual environment."
  exit 0
fi
