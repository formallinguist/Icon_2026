# sourced by every job script (JURECA)
source ${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh
conda activate llm
export HF_HOME=${HF_CACHE:-$HOME/hf_cache} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MODEL=${MODEL:-sarvamai/sarvam-30b}
cd ${ICON_ROOT:-$PWD} && mkdir -p logs out results submission
echo "job ${SLURM_JOB_ID:-local} on $(hostname)  model=$MODEL"
nvidia-smi --query-gpu=name,memory.total --format=csv
export VLLM_CACHE_ROOT=${CACHE_ROOT:-$HOME/.cache}/vllm
export PIP_CACHE_DIR=${CACHE_ROOT:-$HOME/.cache}/pip
