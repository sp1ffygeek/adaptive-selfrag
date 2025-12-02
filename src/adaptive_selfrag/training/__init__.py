"""
Training Module.

This module provides components for training the weight predictor:
- DataCollector: Collects training data via grid search
- QueryGenerator: Generates diverse training queries
- Trainer: Trains the DynamicWeightPredictor model
"""

from adaptive_selfrag.training.data_collector import collect_training_data
from adaptive_selfrag.training.query_generator import QueryGenerator
from adaptive_selfrag.training.trainer import train_weight_predictor

__all__ = [
    "collect_training_data",
    "QueryGenerator",
    "train_weight_predictor",
]
