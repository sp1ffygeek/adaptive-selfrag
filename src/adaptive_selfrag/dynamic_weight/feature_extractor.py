"""
Query feature extraction for weight prediction.

This module extracts linguistic and semantic features from queries.
"""

import torch
import numpy as np
from typing import Dict, List
from transformers import AutoTokenizer, AutoModel
from loguru import logger


class QueryFeatureExtractor:
    """
    Extract features from queries for weight prediction.

    Extracts both handcrafted linguistic features and semantic embeddings.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize the feature extractor.

        Args:
            model_name: Name of the sentence transformer model
        """
        logger.info(f"Initializing QueryFeatureExtractor with model: {model_name}")

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

        # Get feature dimension
        sample_features = self.extract_features("test query")
        self.feature_dim = len(self._features_to_list(sample_features))

        logger.success(f"Feature extractor initialized. Feature dimension: {self.feature_dim}")

    def extract_features(self, query: str) -> Dict[str, float]:
        """
        Extract comprehensive features from a query.

        Args:
            query: Input query string

        Returns:
            Dictionary with linguistic and semantic features
        """
        features = {}

        # Basic linguistic features
        words = query.split()
        features['query_length'] = len(words)
        features['avg_word_length'] = np.mean([len(w) for w in words]) if words else 0
        features['has_question_mark'] = 1.0 if '?' in query else 0.0

        # Syntactic complexity
        features['num_commas'] = query.count(',')
        features['num_conjunctions'] = sum([1 for w in words if w.lower() in ['and', 'or', 'but']])
        features['complexity_score'] = features['num_commas'] + features['num_conjunctions']

        # Named entity estimation
        features['num_entities'] = sum([1 for w in words if w[0].isupper() and w not in ['I', 'A']])

        # Factual indicators
        factual_keywords = ['when', 'where', 'who', 'what', 'how many', 'tell me',
                            'explain', 'describe', 'compare', 'difference']
        features['factual_indicator'] = sum([1.0 for kw in factual_keywords if kw in query.lower()])

        # Question type classification
        features['is_comparison'] = 1.0 if any(
            w in query.lower() for w in ['compare', 'difference', 'versus', 'vs']) else 0.0
        features['is_definition'] = 1.0 if any(w in query.lower() for w in ['what is', 'define', 'meaning']) else 0.0
        features['is_temporal'] = 1.0 if any(w in query.lower() for w in ['when', 'date', 'year', 'time']) else 0.0
        features['is_quantitative'] = 1.0 if any(w in query.lower() for w in ['how many', 'count', 'number']) else 0.0

        # Get semantic embedding
        embeddings = self._get_embeddings(query)

        # Add embeddings to features
        for i, val in enumerate(embeddings):
            features[f'embed_{i}'] = float(val)

        return features

    def _get_embeddings(self, query: str) -> np.ndarray:
        """
        Get semantic embeddings for a query.

        Args:
            query: Input query string

        Returns:
            Embedding vector
        """
        with torch.no_grad():
            inputs = self.tokenizer(
                query,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128
            )
            outputs = self.model(**inputs)
            # Mean pooling
            embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

        return embeddings

    def _features_to_list(self, features: Dict[str, float]) -> List[float]:
        """
        Convert feature dictionary to ordered list.

        Args:
            features: Feature dictionary

        Returns:
            Ordered feature list
        """
        feature_list = []

        # Handcrafted features first (in consistent order)
        handcrafted_keys = [
            'query_length', 'avg_word_length', 'has_question_mark',
            'num_commas', 'num_conjunctions', 'complexity_score',
            'num_entities', 'factual_indicator', 'is_comparison',
            'is_definition', 'is_temporal', 'is_quantitative'
        ]

        for key in handcrafted_keys:
            feature_list.append(features[key])

        # Then embeddings (sorted by key for consistency)
        embed_keys = sorted([k for k in features.keys() if k.startswith('embed_')])
        for key in embed_keys:
            feature_list.append(features[key])

        return feature_list

    def get_feature_vector(self, query: str) -> torch.Tensor:
        """
        Convert query to feature vector (tensor).

        Args:
            query: Input query string

        Returns:
            Feature tensor
        """
        features = self.extract_features(query)
        feature_list = self._features_to_list(features)
        return torch.tensor(feature_list, dtype=torch.float32)

    def batch_extract(self, queries: List[str]) -> torch.Tensor:
        """
        Extract features for multiple queries.

        Args:
            queries: List of query strings

        Returns:
            Batch of feature tensors [batch_size, feature_dim]
        """
        logger.info(f"Extracting features for {len(queries)} queries")

        feature_vectors = []
        for query in queries:
            feature_vectors.append(self.get_feature_vector(query))

        batch = torch.stack(feature_vectors)
        logger.success(f"Extracted features with shape: {batch.shape}")

        return batch

    def get_feature_names(self) -> List[str]:
        """
        Get ordered list of feature names.

        Returns:
            List of feature names
        """
        handcrafted = [
            'query_length', 'avg_word_length', 'has_question_mark',
            'num_commas', 'num_conjunctions', 'complexity_score',
            'num_entities', 'factual_indicator', 'is_comparison',
            'is_definition', 'is_temporal', 'is_quantitative'
        ]

        # Get embedding dimension from a sample
        sample = self.extract_features("test")
        embed_keys = sorted([k for k in sample.keys() if k.startswith('embed_')])

        return handcrafted + embed_keys
