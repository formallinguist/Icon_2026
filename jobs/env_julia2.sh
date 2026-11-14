# sourced by every job script
source $HOME/miniforge3/bin/activate llm
export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MODEL=${MODEL:-sarvamai/sarvam-30b}
cd ${ICON_ROOT:-$PWD} && mkdir -p logs out results submission
echo "job ${SLURM_JOB_ID:-local} on $(hostname)  model=$MODEL"
nvidia-smi --query-gpu=name,memory.total --format=csv
