"""
Dataset class for weight learning.

This module defines the PyTorch Dataset for training the weight predictor.
"""

import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
from loguru import logger

from adaptive_selfrag.dynamic_weight.feature_extractor import QueryFeatureExtractor


class WeightLearningDataset(Dataset):
    """
    Dataset for training the weight predictor.

    Each sample consists of:
    - Query features (linguistic + semantic)
    - Target weights (w_rel, w_sup, w_use, threshold)
    - Performance score (used as confidence label)
    """

    def __init__(
            self,
            queries: List[str],
            optimal_weights: List[Dict[str, float]],
            feature_extractor: QueryFeatureExtractor
    ):
        """
        Initialize the dataset.

        Args:
            queries: List of query strings
            optimal_weights: List of dicts with keys: w_rel, w_sup, w_use, threshold, performance
            feature_extractor: QueryFeatureExtractor instance
        """
        logger.info(f"Creating WeightLearningDataset with {len(queries)} samples")

        self.queries = queries
        self.optimal_weights = optimal_weights
        self.feature_extractor = feature_extractor

        # Validate data
        if len(queries) != len(optimal_weights):
            raise ValueError(
                f"Mismatch: {len(queries)} queries but {len(optimal_weights)} weight configs"
            )

        # Pre-extract features for faster training
        logger.info("Pre-extracting features...")
        self.features = []
        for i, query in enumerate(queries):
            if (i + 1) % 100 == 0:
                logger.debug(f"Extracted features for {i + 1}/{len(queries)} queries")
            self.features.append(self.feature_extractor.get_feature_vector(query))

        logger.success(f"Dataset created with {len(self)} samples")
        logger.info(f"Feature dimension: {self.features[0].shape[0]}")

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.queries)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a single sample.

        Args:
            idx: Sample index

        Returns:
            features: Feature vector
            weights: Target weights [w_rel, w_sup, w_use, threshold]
            confidence: Target confidence (performance score)
        """
        features = self.features[idx]

        weights = torch.tensor([
            self.optimal_weights[idx]['w_rel'],
            self.optimal_weights[idx]['w_sup'],
            self.optimal_weights[idx]['w_use'],
            self.optimal_weights[idx]['threshold']
        ], dtype=torch.float32)

        # Use performance as a proxy for confidence (normalized to [0, 1])
        performance = self.optimal_weights[idx].get('performance', 0.5)
        confidence = torch.tensor([performance], dtype=torch.float32)

        return features, weights, confidence

    def get_query(self, idx: int) -> str:
        """Get query string at index."""
        return self.queries[idx]

    def get_statistics(self) -> Dict[str, float]:
        """
        Get dataset statistics.

        Returns:
            Dictionary with mean and std of each weight
        """
        import numpy as np

        w_rel = [w['w_rel'] for w in self.optimal_weights]
        w_sup = [w['w_sup'] for w in self.optimal_weights]
        w_use = [w['w_use'] for w in self.optimal_weights]
        threshold = [w['threshold'] for w in self.optimal_weights]
        performance = [w.get('performance', 0.5) for w in self.optimal_weights]

        stats = {
            'w_rel_mean': np.mean(w_rel),
            'w_rel_std': np.std(w_rel),
            'w_sup_mean': np.mean(w_sup),
            'w_sup_std': np.std(w_sup),
            'w_use_mean': np.mean(w_use),
            'w_use_std': np.std(w_use),
            'threshold_mean': np.mean(threshold),
            'threshold_std': np.std(threshold),
            'performance_mean': np.mean(performance),
            'performance_std': np.std(performance),
        }

        return stats

    def print_statistics(self):
        """Print dataset statistics."""
        stats = self.get_statistics()

        logger.info("Dataset Statistics:")
        logger.info(f"  w_rel:     {stats['w_rel_mean']:.3f} ± {stats['w_rel_std']:.3f}")
        logger.info(f"  w_sup:     {stats['w_sup_mean']:.3f} ± {stats['w_sup_std']:.3f}")
        logger.info(f"  w_use:     {stats['w_use_mean']:.3f} ± {stats['w_use_std']:.3f}")
        logger.info(f"  threshold: {stats['threshold_mean']:.3f} ± {stats['threshold_std']:.3f}")
        logger.info(f"  performance: {stats['performance_mean']:.3f} ± {stats['performance_std']:.3f}")
