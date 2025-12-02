#!/bin/bash
#SBATCH --job-name=selfrag_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=24:00:00

# Load modules
module load cuda/11.8
module load python/3.9

# Activate environment
source venv/bin/activate

# Run evaluation with real Self-RAG
python -m dynamic_weight_learning_for_self_rag.training.data_collector \
    --queries data/raw/queries.jsonl \
    --output data/processed/training_data.jsonl \
    --use-real-model