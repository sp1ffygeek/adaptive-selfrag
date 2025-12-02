"""
Dynamic Weight Prediction Module.

This module provides neural network-based weight prediction from query features.
It is a standalone contribution that can be used independently of Self-RAG.

Components:
- QueryFeatureExtractor: Extracts linguistic and semantic features from queries
- DynamicWeightPredictor: Neural network that predicts optimal weights
- WeightPrediction: Data class for predicted weights
- WeightLearningDataset: PyTorch dataset for training
"""

from adaptive_selfrag.dynamic_weight.feature_extractor import QueryFeatureExtractor
from adaptive_selfrag.dynamic_weight.predictor import DynamicWeightPredictor
from adaptive_selfrag.dynamic_weight.prediction import WeightPrediction
from adaptive_selfrag.dynamic_weight.dataset import WeightLearningDataset

__all__ = [
    "QueryFeatureExtractor",
    "DynamicWeightPredictor",
    "WeightPrediction",
    "WeightLearningDataset",
]
