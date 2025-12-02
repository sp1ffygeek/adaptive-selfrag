"""
Self-RAG Integration Module.

This module provides integration with the Self-RAG framework, applying
dynamic weight predictions to actual Self-RAG inference.

Components:
- RealSelfRAGEvaluator: Evaluates queries using actual Self-RAG models
- SelfRAGEvaluator: Simplified evaluator for testing/development
- AdaptiveSelfRAGInference: Complete inference pipeline with dynamic weights
"""

from adaptive_selfrag.selfrag_integration.selfrag import RealSelfRAGEvaluator
from adaptive_selfrag.selfrag_integration.evaluator import SelfRAGEvaluator
from adaptive_selfrag.selfrag_integration.inference import AdaptiveSelfRAGInference

__all__ = [
    "RealSelfRAGEvaluator",
    "SelfRAGEvaluator",
    "AdaptiveSelfRAGInference",
]
