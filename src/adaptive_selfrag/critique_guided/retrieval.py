"""
Retrieval Module for Critique-Guided Self-RAG.

Provides retrieval functionality using sentence transformers
and vector similarity search.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from loguru import logger

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False


class VectorRetriever:
    """
    Vector-based retriever using sentence transformers.
    
    Maintains a vector index of passages and retrieves
    the most similar ones for a given query.
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        passages: Optional[List[str]] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize the retriever.
        
        Args:
            model_name: Sentence transformer model to use
            passages: Optional initial passages to index
            device: Device for model inference
        """
        if not HAS_SENTENCE_TRANSFORMERS:
            raise ImportError(
                "sentence-transformers required. Install with: "
                "pip install sentence-transformers"
            )
        
        logger.info(f"Initializing VectorRetriever with {model_name}")
        
        self.model = SentenceTransformer(model_name, device=device)
        self.passages: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.metadata: List[Dict] = []
        
        if passages:
            self.add_passages(passages)
        
        logger.success(f"VectorRetriever initialized")
    
    def add_passages(
        self,
        passages: List[str],
        metadata: Optional[List[Dict]] = None,
        batch_size: int = 32
    ):
        """
        Add passages to the index.
        
        Args:
            passages: List of passage texts
            metadata: Optional metadata for each passage
            batch_size: Batch size for encoding
        """
        logger.info(f"Adding {len(passages)} passages to index")
        
        # Encode passages
        new_embeddings = self.model.encode(
            passages,
            batch_size=batch_size,
            show_progress_bar=len(passages) > 100,
            convert_to_numpy=True,
        )
        
        # Add to index
        self.passages.extend(passages)
        
        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])
        
        # Add metadata
        if metadata:
            self.metadata.extend(metadata)
        else:
            self.metadata.extend([{} for _ in passages])
        
        logger.success(f"Index now contains {len(self.passages)} passages")
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.0
    ) -> Tuple[List[str], List[float]]:
        """
        Retrieve most similar passages for a query.
        
        Args:
            query: Query string
            top_k: Number of passages to retrieve
            threshold: Minimum similarity threshold
            
        Returns:
            Tuple of (passages, scores)
        """
        if self.embeddings is None or len(self.passages) == 0:
            logger.warning("No passages in index")
            return [], []
        
        # Encode query
        query_embedding = self.model.encode(query, convert_to_numpy=True)
        
        # Compute similarities
        similarities = np.dot(self.embeddings, query_embedding)
        
        # Normalize if needed
        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        similarities = similarities / (norms + 1e-8)
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Filter by threshold
        passages = []
        scores = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score >= threshold:
                passages.append(self.passages[idx])
                scores.append(score)
        
        logger.debug(f"Retrieved {len(passages)} passages (top score: {scores[0] if scores else 0:.3f})")
        
        return passages, scores
    
    def __call__(
        self,
        query: str,
        top_k: int = 5
    ) -> Tuple[List[str], List[float]]:
        """Allow using retriever as a callable."""
        return self.retrieve(query, top_k)
    
    def save(self, path: str):
        """Save index to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save embeddings
        np.save(path / "embeddings.npy", self.embeddings)
        
        # Save passages and metadata
        import json
        with open(path / "passages.json", "w") as f:
            json.dump({
                "passages": self.passages,
                "metadata": self.metadata,
            }, f)
        
        logger.success(f"Index saved to {path}")
    
    @classmethod
    def load(
        cls,
        path: str,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ) -> "VectorRetriever":
        """Load index from disk."""
        path = Path(path)
        
        retriever = cls(model_name=model_name)
        
        # Load embeddings
        retriever.embeddings = np.load(path / "embeddings.npy")
        
        # Load passages and metadata
        import json
        with open(path / "passages.json") as f:
            data = json.load(f)
            retriever.passages = data["passages"]
            retriever.metadata = data.get("metadata", [{} for _ in data["passages"]])
        
        logger.success(f"Index loaded from {path} ({len(retriever.passages)} passages)")
        
        return retriever


class HybridRetriever:
    """
    Hybrid retriever combining dense and sparse retrieval.
    
    Uses both vector similarity and keyword matching for
    improved retrieval quality.
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        passages: Optional[List[str]] = None,
        alpha: float = 0.7,  # Weight for dense retrieval
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            model_name: Sentence transformer model
            passages: Initial passages
            alpha: Weight for dense vs sparse (0-1)
        """
        self.dense_retriever = VectorRetriever(model_name, passages)
        self.alpha = alpha
        self.passages = self.dense_retriever.passages
        
        # Build simple keyword index
        self._keyword_index: Dict[str, List[int]] = {}
        if passages:
            self._build_keyword_index(passages)
        
        logger.info(f"HybridRetriever initialized (alpha={alpha})")
    
    def _build_keyword_index(self, passages: List[str]):
        """Build keyword to passage index."""
        import re
        
        for idx, passage in enumerate(passages):
            # Extract keywords (simple tokenization)
            words = re.findall(r'\b\w+\b', passage.lower())
            for word in set(words):
                if len(word) > 2:
                    if word not in self._keyword_index:
                        self._keyword_index[word] = []
                    self._keyword_index[word].append(idx)
    
    def _sparse_retrieve(
        self,
        query: str,
        top_k: int
    ) -> Tuple[List[int], List[float]]:
        """Sparse keyword-based retrieval."""
        import re
        
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        
        # Count keyword matches per passage
        scores: Dict[int, float] = {}
        for word in query_words:
            if word in self._keyword_index:
                for idx in self._keyword_index[word]:
                    scores[idx] = scores.get(idx, 0) + 1
        
        # Normalize by query length
        max_score = len(query_words)
        for idx in scores:
            scores[idx] /= max_score
        
        # Get top-k
        sorted_indices = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]
        
        return sorted_indices, [scores[i] for i in sorted_indices]
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> Tuple[List[str], List[float]]:
        """
        Hybrid retrieval combining dense and sparse.
        
        Args:
            query: Query string
            top_k: Number of results
            
        Returns:
            Tuple of (passages, scores)
        """
        # Dense retrieval
        dense_passages, dense_scores = self.dense_retriever.retrieve(query, top_k * 2)
        
        # Sparse retrieval
        sparse_indices, sparse_scores = self._sparse_retrieve(query, top_k * 2)
        
        # Combine scores
        combined_scores: Dict[str, float] = {}
        
        for passage, score in zip(dense_passages, dense_scores):
            combined_scores[passage] = self.alpha * score
        
        for idx, score in zip(sparse_indices, sparse_scores):
            passage = self.passages[idx]
            if passage in combined_scores:
                combined_scores[passage] += (1 - self.alpha) * score
            else:
                combined_scores[passage] = (1 - self.alpha) * score
        
        # Sort and return top-k
        sorted_passages = sorted(
            combined_scores.keys(),
            key=lambda x: combined_scores[x],
            reverse=True
        )[:top_k]
        
        passages = sorted_passages
        scores = [combined_scores[p] for p in passages]
        
        return passages, scores
    
    def __call__(
        self,
        query: str,
        top_k: int = 5
    ) -> Tuple[List[str], List[float]]:
        return self.retrieve(query, top_k)
    
    def add_passages(self, passages: List[str], **kwargs):
        """Add passages to both dense and sparse indices."""
        self.dense_retriever.add_passages(passages, **kwargs)
        self.passages = self.dense_retriever.passages
        self._build_keyword_index(passages)


class FilteredRetriever:
    """
    Retriever with domain/metadata filtering.
    
    Wraps another retriever and applies filters based on
    metadata or domain constraints.
    """
    
    def __init__(
        self,
        base_retriever: VectorRetriever,
    ):
        """
        Initialize filtered retriever.
        
        Args:
            base_retriever: Underlying retriever
        """
        self.base_retriever = base_retriever
        self.active_filters: Dict[str, List[str]] = {}
        
        logger.info("FilteredRetriever initialized")
    
    def set_filters(self, **filters):
        """Set active filters."""
        self.active_filters = filters
        logger.debug(f"Active filters: {filters}")
    
    def clear_filters(self):
        """Clear all filters."""
        self.active_filters = {}
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **filters
    ) -> Tuple[List[str], List[float]]:
        """
        Retrieve with filters applied.
        
        Args:
            query: Query string
            top_k: Number of results
            **filters: Additional filters to apply
            
        Returns:
            Filtered passages and scores
        """
        # Merge filters
        all_filters = {**self.active_filters, **filters}
        
        # Get more results to filter
        passages, scores = self.base_retriever.retrieve(query, top_k * 3)
        
        if not all_filters:
            return passages[:top_k], scores[:top_k]
        
        # Apply filters
        filtered_passages = []
        filtered_scores = []
        
        for passage, score in zip(passages, scores):
            if self._passes_filters(passage, all_filters):
                filtered_passages.append(passage)
                filtered_scores.append(score)
                
                if len(filtered_passages) >= top_k:
                    break
        
        return filtered_passages, filtered_scores
    
    def _passes_filters(self, passage: str, filters: Dict) -> bool:
        """Check if passage passes all filters."""
        passage_lower = passage.lower()
        
        for key, values in filters.items():
            if key == "domain":
                # Domain filter: passage must contain one of the domain terms
                if not any(v.lower() in passage_lower for v in values):
                    return False
            elif key == "exclude":
                # Exclude filter: passage must not contain any excluded terms
                if any(v.lower() in passage_lower for v in values):
                    return False
            elif key == "require":
                # Require filter: passage must contain all required terms
                if not all(v.lower() in passage_lower for v in values):
                    return False
        
        return True
    
    def __call__(
        self,
        query: str,
        top_k: int = 5
    ) -> Tuple[List[str], List[float]]:
        return self.retrieve(query, top_k)
