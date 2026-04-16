#!/bin/bash
# Quick wrapper to run V5 training with conda activation
# Usage: ./train_v5.sh mappo --attention true --physics true --timesteps 500000

# Activate conda environment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate marl

# Get algorithm (first argument)
ALGO=$1
shift  # Remove first argument

# Run training with remaining arguments
echo "Running ${ALGO}_v5.py with conda env 'marl'"
python ${ALGO}_v5.py "$@"
