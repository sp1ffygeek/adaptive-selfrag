"""
Weight prediction dataclass.

This module defines the data structure for predicted weights.
"""

from dataclasses import dataclass, asdict
from typing import Dict


@dataclass
class WeightPrediction:
    """
    Predicted weights for Self-RAG inference.

    Attributes:
        w_rel: Weight for relevance token (IsRel)
        w_sup: Weight for support token (IsSup)
        w_use: Weight for utility token (IsUse)
        threshold: Retrieval threshold
        confidence: Prediction confidence score [0, 1]
    """
    w_rel: float
    w_sup: float
    w_use: float
    threshold: float
    confidence: float

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return asdict(self)

    def __str__(self) -> str:
        """String representation."""
        return (
            f"WeightPrediction(w_rel={self.w_rel:.3f}, "
            f"w_sup={self.w_sup:.3f}, w_use={self.w_use:.3f}, "
            f"threshold={self.threshold:.3f}, confidence={self.confidence:.3f})"
        )

    def __repr__(self) -> str:
        """Detailed representation."""
        return self.__str__()

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> 'WeightPrediction':
        """Create from dictionary."""
        return cls(**data)

    def is_high_confidence(self, threshold: float = 0.7) -> bool:
        """
        Check if prediction is high confidence.

        Args:
            threshold: Minimum confidence threshold

        Returns:
            True if confidence >= threshold
        """
        return self.confidence >= threshold

    def validate(self) -> bool:
        """
        Validate weight ranges.

        Returns:
            True if all weights are in valid ranges
        """
        valid = True

        # Check if weights are positive
        if self.w_rel <= 0 or self.w_sup <= 0 or self.w_use <= 0:
            valid = False

        # Check if threshold is in [0, 1]
        if not (0 <= self.threshold <= 1):
            valid = False

        # Check if confidence is in [0, 1]
        if not (0 <= self.confidence <= 1):
            valid = False

        return valid
