"""
Dynamic weight predictor neural network.

This module defines the model architecture for predicting Self-RAG weights.
"""

import torch
import torch.nn as nn
from typing import List, Tuple
from pathlib import Path
from loguru import logger

from adaptive_selfrag.dynamic_weight.prediction import WeightPrediction


class DynamicWeightPredictor(nn.Module):
    """
    Neural network that predicts optimal Self-RAG weights based on query features.

    Architecture:
    - Input: Query features (handcrafted + semantic embeddings)
    - Hidden layers with LayerNorm and Dropout
    - Separate prediction heads for each weight
    - Confidence estimation
    """

    def __init__(
            self,
            input_dim: int = 396,
            hidden_dims: List[int] = [256, 128, 64],
            dropout: float = 0.2
    ):
        """
        Initialize the weight predictor.

        Args:
            input_dim: Input feature dimension
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout probability
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout

        logger.info(f"Initializing DynamicWeightPredictor")
        logger.info(f"  Input dim: {input_dim}")
        logger.info(f"  Hidden dims: {hidden_dims}")
        logger.info(f"  Dropout: {dropout}")

        # Build encoder layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        self.encoder = nn.Sequential(*layers)

        # Separate heads for each weight prediction
        self.w_rel_head = nn.Sequential(
            nn.Linear(prev_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Softplus()  # Ensure positive weights
        )

        self.w_sup_head = nn.Sequential(
            nn.Linear(prev_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Softplus()
        )

        self.w_use_head = nn.Sequential(
            nn.Linear(prev_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Softplus()
        )

        self.threshold_head = nn.Sequential(
            nn.Linear(prev_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()  # Threshold in [0, 1]
        )

        # Confidence estimator
        self.confidence_head = nn.Sequential(
            nn.Linear(prev_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        # Calculate total parameters
        total_params = sum(p.numel() for p in self.parameters())
        logger.success(f"Model initialized with {total_params:,} parameters")

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input features [batch_size, input_dim]

        Returns:
            weights: [batch_size, 4] tensor with [w_rel, w_sup, w_use, threshold]
            confidence: [batch_size, 1] prediction confidence
        """
        # Encode features
        encoded = self.encoder(x)

        # Predict each weight
        w_rel = self.w_rel_head(encoded)
        w_sup = self.w_sup_head(encoded)
        w_use = self.w_use_head(encoded)
        threshold = self.threshold_head(encoded)

        # Concatenate weights
        weights = torch.cat([w_rel, w_sup, w_use, threshold], dim=1)

        # Predict confidence
        confidence = self.confidence_head(encoded)

        return weights, confidence

    def predict(self, query_features: torch.Tensor) -> WeightPrediction:
        """
        Predict weights for a single query.

        Args:
            query_features: Feature vector for query

        Returns:
            WeightPrediction object with predicted weights
        """
        self.eval()
        with torch.no_grad():
            if query_features.dim() == 1:
                query_features = query_features.unsqueeze(0)

            weights, confidence = self.forward(query_features)
            weights = weights.squeeze().cpu().numpy()
            confidence = confidence.squeeze().cpu().item()

            return WeightPrediction(
                w_rel=float(weights[0]),
                w_sup=float(weights[1]),
                w_use=float(weights[2]),
                threshold=float(weights[3]),
                confidence=confidence
            )

    def predict_batch(self, query_features: torch.Tensor) -> List[WeightPrediction]:
        """
        Predict weights for multiple queries.

        Args:
            query_features: Batch of feature vectors [batch_size, feature_dim]

        Returns:
            List of WeightPrediction objects
        """
        self.eval()
        with torch.no_grad():
            weights, confidences = self.forward(query_features)
            weights = weights.cpu().numpy()
            confidences = confidences.cpu().numpy()

            predictions = []
            for i in range(len(weights)):
                predictions.append(WeightPrediction(
                    w_rel=float(weights[i, 0]),
                    w_sup=float(weights[i, 1]),
                    w_use=float(weights[i, 2]),
                    threshold=float(weights[i, 3]),
                    confidence=float(confidences[i, 0])
                ))

            return predictions

    def save(self, path: str):
        """
        Save model checkpoint.

        Args:
            path: Path to save the model
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'model_state_dict': self.state_dict(),
            'input_dim': self.input_dim,
            'hidden_dims': self.hidden_dims,
            'dropout': self.dropout,
        }

        torch.save(checkpoint, path)
        logger.success(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str, device: str = 'cpu') -> 'DynamicWeightPredictor':
        """
        Load model from checkpoint.

        Args:
            path: Path to the checkpoint
            device: Device to load the model on

        Returns:
            Loaded model instance
        """
        logger.info(f"Loading model from {path}")

        checkpoint = torch.load(path, map_location=device)

        model = cls(
            input_dim=checkpoint['input_dim'],
            hidden_dims=checkpoint['hidden_dims'],
            dropout=checkpoint['dropout']
        )

        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)

        logger.success(f"Model loaded successfully")
        return model

    @classmethod
    def from_pretrained(cls, path: str, device: str = 'cpu') -> 'DynamicWeightPredictor':
        """Alias for load method."""
        return cls.load(path, device)

    def get_num_parameters(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())

    def get_trainable_parameters(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
