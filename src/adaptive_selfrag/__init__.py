"""
Adaptive Self-RAG: Query-adaptive weight prediction for Self-RAG.

This package provides three main contributions:

1. **dynamic_weight**: Neural network-based weight prediction from query features
   - Predicts optimal retrieval weights based on query characteristics
   - Uses 396-dimensional features (12 linguistic + 384 semantic)

2. **selfrag_integration**: Integration with the Self-RAG framework
   - Wraps Self-RAG models for inference with dynamic weights
   - Provides evaluation against baseline configurations

3. **critique_guided**: Critique-guided second-pass retrieval (NEW)
   - Uses Self-RAG critique tokens to detect evidence issues
   - Rewrites queries based on critique feedback
   - Performs multi-pass retrieval for improved answers
   - Especially valuable for legal/regulatory domains

Example usage:
    ```python
    # Dynamic weight prediction
    from adaptive_selfrag.dynamic_weight import QueryFeatureExtractor, DynamicWeightPredictor
    
    # Self-RAG integration
    from adaptive_selfrag.selfrag_integration import RealSelfRAGEvaluator
    
    # Critique-guided multi-pass retrieval
    from adaptive_selfrag.critique_guided import (
        MultiPassSelfRAG,
        MultiPassConfig,
        VectorRetriever,
    )
    ```
"""

from adaptive_selfrag.__version__ import __version__
from adaptive_selfrag.dynamic_weight import (
    QueryFeatureExtractor,
    DynamicWeightPredictor,
    WeightPrediction,
    WeightLearningDataset,
)

__all__ = [
    "__version__",
    # Dynamic weight
    "QueryFeatureExtractor",
    "DynamicWeightPredictor",
    "WeightPrediction",
    "WeightLearningDataset",
]
