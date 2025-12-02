#!/bin/bash
#SBATCH --job-name=selfrag_collect
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00
#SBATCH --output=logs/data_collection_%j.out
#SBATCH --error=logs/data_collection_%j.err

echo "=========================================="
echo "Self-RAG Data Collection on HPC"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo ""

# Load modules
module load cuda/11.8
module load python/3.9

# Activate environment
source venv/bin/activate

# Set environment variables
export TRANSFORMERS_CACHE=/scratch/$USER/hf_cache
export HF_HOME=/scratch/$USER/hf_cache

# Run data collection with real Self-RAG
python -c "
from dynamic_weight_learning_for_self_rag.training.data_collector import collect_training_data

collect_training_data(
    queries_file='data/raw/queries.jsonl',
    output_file='data/processed/training_data_real.jsonl',
    num_queries=100,  # Start small for testing
    use_real_selfrag=True,
    model_name='selfrag/selfrag_llama2_7b',
    load_in_4bit=True  # Use 4-bit quantization to save memory
)
"

echo ""
echo "End time: $(date)"
echo "=========================================="