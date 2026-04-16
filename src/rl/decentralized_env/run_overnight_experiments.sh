#!/bin/bash
################################################################################
# V5 Overnight Experiment Runner
# Runs complete ablation study for paper
################################################################################

set -e  # Exit on error
set -u  # Exit on undefined variable

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SCRIPT_DIR}/experiment_logs"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
MASTER_LOG="${LOG_DIR}/master_${TIMESTAMP}.log"

# Create log directory
mkdir -p "${LOG_DIR}"

# Logging function
log() {
    echo -e "${GREEN}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} $1" | tee -a "${MASTER_LOG}"
}

log_error() {
    echo -e "${RED}[$(date +'%Y-%m-%d %H:%M:%S')] ERROR:${NC} $1" | tee -a "${MASTER_LOG}"
}

log_warn() {
    echo -e "${YELLOW}[$(date +'%Y-%m-%d %H:%M:%S')] WARNING:${NC} $1" | tee -a "${MASTER_LOG}"
}

log_section() {
    echo "" | tee -a "${MASTER_LOG}"
    echo -e "${BLUE}================================================${NC}" | tee -a "${MASTER_LOG}"
    echo -e "${BLUE}$1${NC}" | tee -a "${MASTER_LOG}"
    echo -e "${BLUE}================================================${NC}" | tee -a "${MASTER_LOG}"
}

# Function to run a single experiment
run_experiment() {
    local exp_name=$1
    local algorithm=$2
    local attention=$3
    local physics=$4
    local comm=$5
    local energy=$6
    local timesteps=$7
    local drones=${8:-5}
    local nodes=${9:-30}
    
    local exp_log="${LOG_DIR}/${exp_name}_${TIMESTAMP}.log"
    local model_dir="models/${algorithm}_v5/${exp_name}"
    
    log_section "EXPERIMENT: ${exp_name}"
    log "Algorithm: ${algorithm}"
    log "Attention: ${attention}, Physics: ${physics}, Comm: ${comm}, Energy: ${energy}"
    log "Drones: ${drones}, Nodes: ${nodes}, Timesteps: ${timesteps}"
    log "Log: ${exp_log}"
    
    # Run experiment
    python3 ${algorithm}_v5.py \
        --attention ${attention} \
        --physics ${physics} \
        --comm ${comm} \
        --energy ${energy} \
        --drones ${drones} \
        --nodes ${nodes} \
        --timesteps ${timesteps} \
        --log-dir "${model_dir}" \
        --heatmaps true \
        --heatmap-freq 100 \
        --save-freq 50000 \
        2>&1 | tee "${exp_log}"
    
    local exit_code=$?
    
    if [ $exit_code -eq 0 ]; then
        log "✓ ${exp_name} completed successfully"
        echo "${exp_name}: SUCCESS" >> "${LOG_DIR}/summary_${TIMESTAMP}.txt"
    else
        log_error "✗ ${exp_name} failed with exit code ${exit_code}"
        echo "${exp_name}: FAILED (code ${exit_code})" >> "${LOG_DIR}/summary_${TIMESTAMP}.txt"
        
        # Continue with next experiment instead of failing completely
        log_warn "Continuing with next experiment..."
    fi
    
    # Save checkpoint info
    echo "Experiment: ${exp_name}" >> "${LOG_DIR}/checkpoints_${TIMESTAMP}.txt"
    echo "Model dir: ${model_dir}" >> "${LOG_DIR}/checkpoints_${TIMESTAMP}.txt"
    echo "Completed: $(date)" >> "${LOG_DIR}/checkpoints_${TIMESTAMP}.txt"
    echo "---" >> "${LOG_DIR}/checkpoints_${TIMESTAMP}.txt"
}

################################################################################
# START EXPERIMENTS
################################################################################

log_section "V5 OVERNIGHT EXPERIMENT SUITE"
log "Start time: $(date)"
log "Master log: ${MASTER_LOG}"
log "Script directory: ${SCRIPT_DIR}"

# Record system info
log "System info:"
python3 --version | tee -a "${MASTER_LOG}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "${MASTER_LOG}" || log "No GPU detected"

################################################################################
# EXPERIMENT SET 1: Core Ablation Study (MAPPO)
################################################################################

log_section "SET 1: Core Ablation Study (MAPPO, 5M steps)"

# Baseline: V3 (No attention, no physics)
run_experiment "v3_baseline" "mappo" "false" "false" "false" "false" 2000000 5 30

# V4: Physics only (no attention)
run_experiment "v4_physics_only" "mappo" "false" "true" "true" "true" 5000000 5 30

# V5 Full: Attention + Physics
run_experiment "v5_full" "mappo" "true" "true" "true" "true" 5000000 5 30

# Ablation: Attention only (no physics)
run_experiment "abl_attention_only" "mappo" "true" "false" "false" "false" 3000000 5 30

# Ablation: Communication only
run_experiment "abl_comm_only" "mappo" "false" "true" "true" "false" 4000000 5 30

# Ablation: Energy only
run_experiment "abl_energy_only" "mappo" "false" "true" "false" "true" 4000000 5 30

################################################################################
# EXPERIMENT SET 2: Algorithm Comparison (with full V5)
################################################################################

log_section "SET 2: Algorithm Comparison (Full V5, 5M steps)"

# SAC
run_experiment "sac_v5_full" "sac" "true" "true" "true" "true" 5000000 5 30

# TD3
run_experiment "td3_v5_full" "td3" "true" "true" "true" "true" 5000000 5 30

# DDPG
run_experiment "ddpg_v5_full" "ddpg" "true" "true" "true" "true" 5000000 5 30

################################################################################
# EXPERIMENT SET 3: Scalability Study (MAPPO with attention)
################################################################################

log_section "SET 3: Scalability Study (MAPPO + Attention + Physics)"

# Small: 3 drones, 10 nodes
run_experiment "scale_3x10" "mappo" "true" "true" "true" "true" 3000000 3 10

# Medium: 10 drones, 50 nodes
run_experiment "scale_10x50" "mappo" "true" "true" "true" "true" 7000000 10 50

# Large: 15 drones, 100 nodes
run_experiment "scale_15x100" "mappo" "true" "true" "true" "true" 10000000 15 100

################################################################################
# DONE
################################################################################

log_section "ALL EXPERIMENTS COMPLETE"
log "End time: $(date)"
log "Total experiments: $(grep -c ': ' ${LOG_DIR}/summary_${TIMESTAMP}.txt || echo 0)"
log "Successful: $(grep -c 'SUCCESS' ${LOG_DIR}/summary_${TIMESTAMP}.txt || echo 0)"
log "Failed: $(grep -c 'FAILED' ${LOG_DIR}/summary_${TIMESTAMP}.txt || echo 0)"

echo ""
echo -e "${GREEN}╔════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║         🎉 EXPERIMENT SUITE COMPLETE 🎉        ║${NC}"
echo -e "${GREEN}╚════════════════════════════════════════════════╝${NC}"
echo ""
log "Summary saved to: ${LOG_DIR}/summary_${TIMESTAMP}.txt"
log "Master log: ${MASTER_LOG}"
echo ""
echo -e "${YELLOW}View results:${NC}"
echo "  tensorboard --logdir models/"
echo ""
echo -e "${YELLOW}Check logs:${NC}"
echo "  cat ${MASTER_LOG}"
echo "  cat ${LOG_DIR}/summary_${TIMESTAMP}.txt"
echo ""

# Optional: Send notification (uncomment if you have mail configured)
# echo "Experiments complete. Check ${MASTER_LOG}" | mail -s "V5 Experiments Done" your@email.com

# Play sound notification (if available)
paplay /usr/share/sounds/freedesktop/stereo/complete.oga 2>/dev/null || true

exit 0
