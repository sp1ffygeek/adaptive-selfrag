"""
Data collection for training the Dynamic Weight Predictor.

This module collects training data by evaluating different weight configurations
on a set of queries and finding the optimal weights for each query.
"""

import json
import itertools
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from loguru import logger
from tqdm import tqdm

from ..core import RealSelfRAGEvaluator
from ..selfrag_integration.evaluator import SelfRAGEvaluator


class DataCollector:
    """Collect training data by grid search over weight configurations."""

    def __init__(
            self,
            evaluator: SelfRAGEvaluator,
            weight_ranges: Optional[Dict[str, List[float]]] = None
    ):
        """
        Initialize data collector.

        Args:
            evaluator: SelfRAGEvaluator instance
            weight_ranges: Dictionary of weight ranges to search
        """
        self.evaluator = evaluator

        # Default weight ranges
        if weight_ranges is None:
            weight_ranges = {
                'w_rel': [0.5, 1.0, 1.5, 2.0],
                'w_sup': [0.5, 1.0, 1.5, 2.0],
                'w_use': [0.3, 0.5, 0.7, 1.0],
                'threshold': [0.1, 0.2, 0.3, 0.4]
            }
        else:
            # Convert Config object to dict if needed
            if hasattr(weight_ranges, 'to_dict'):
                weight_ranges = weight_ranges.to_dict()

        self.weight_ranges = weight_ranges
        logger.info(f"DataCollector initialized with weight ranges:")
        for key, values in weight_ranges.items():
            logger.info(f"  {key}: {values}")

    # Update collect_training_data function signature (line ~90)
    def collect_training_data(
            queries_file: str,
            output_file: str,
            num_queries: Optional[int] = None,
            config: Optional[Dict] = None,
            use_real_selfrag: bool = False,  # NEW
            model_name: str = "selfrag/selfrag_llama2_7b",  # NEW
            load_in_4bit: bool = False  # NEW
    ) -> None:
        """
        High-level function to collect training data.

        Args:
            queries_file: Path to input queries file
            output_file: Path to save training data
            num_queries: Maximum number of queries to process
            config: Optional configuration dictionary
            use_real_selfrag: If True, use real Self-RAG model instead of mock
            model_name: HuggingFace model name for real Self-RAG
            load_in_4bit: Use 4-bit quantization (for HPC with limited GPU memory)
        """
        logger.info("=" * 60)
        logger.info("COLLECTING TRAINING DATA")
        logger.info("=" * 60)

        # Load queries
        queries = load_queries_from_file(queries_file, num_queries)

        if not queries:
            logger.error("No queries loaded!")
            return

        # Initialize evaluator (CHANGED)
        if use_real_selfrag:
            logger.info("Using REAL Self-RAG model for evaluation")
            evaluator = RealSelfRAGEvaluator(
                model_name=model_name,
                load_in_4bit=load_in_4bit
            )
        else:
            logger.info("Using MOCK evaluator for testing")
            evaluator = SelfRAGEvaluator(use_mock=True)

    def find_optimal_weights(self, query: str) -> Dict[str, float]:
        """
        Find optimal weight configuration for a query via grid search.

        Args:
            query: Input query string

        Returns:
            Dictionary with optimal weights and performance
        """
        best_score = -1
        best_config = None

        # Grid search over all combinations
        configs = list(itertools.product(
            self.weight_ranges['w_rel'],
            self.weight_ranges['w_sup'],
            self.weight_ranges['w_use'],
            self.weight_ranges['threshold']
        ))

        for w_rel, w_sup, w_use, threshold in configs:
            score = self.evaluator.evaluate_query(query, w_rel, w_sup, w_use, threshold)

            if score > best_score:
                best_score = score
                best_config = {
                    'w_rel': w_rel,
                    'w_sup': w_sup,
                    'w_use': w_use,
                    'threshold': threshold,
                    'performance': score
                }

        return best_config

    def collect_data(
            self,
            queries: List[str],
            show_progress: bool = True
    ) -> Tuple[List[str], List[Dict[str, float]]]:
        """
        Collect training data for multiple queries.

        Args:
            queries: List of query strings
            show_progress: Whether to show progress bar

        Returns:
            Tuple of (queries, optimal_weights)
        """
        logger.info(f"Collecting training data for {len(queries)} queries...")

        optimal_weights = []
        iterator = tqdm(queries, desc="Processing queries") if show_progress else queries

        for query in iterator:
            optimal = self.find_optimal_weights(query)
            optimal_weights.append(optimal)

        logger.success(f"Collected {len(optimal_weights)} training samples")

        return queries, optimal_weights


def load_queries_from_file(file_path: str, num_queries: Optional[int] = None) -> List[str]:
    """
    Load queries from a file.

    Args:
        file_path: Path to queries file (JSON or JSONL)
        num_queries: Maximum number of queries to load

    Returns:
        List of query strings
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Queries file not found: {file_path}")

    logger.info(f"Loading queries from: {file_path}")

    queries = []

    # Handle different file formats
    if file_path.suffix == '.jsonl':
        with open(file_path, 'r') as f:
            for line in f:
                data = json.loads(line.strip())
                query = data.get('query') or data.get('question') or data.get('text')
                if query:
                    queries.append(query)
                    if num_queries and len(queries) >= num_queries:
                        break

    elif file_path.suffix == '.json':
        with open(file_path, 'r') as f:
            data = json.load(f)

            # Handle different JSON structures
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, str):
                        queries.append(item)
                    elif isinstance(item, dict):
                        query = item.get('query') or item.get('question') or item.get('text')
                        if query:
                            queries.append(query)

                    if num_queries and len(queries) >= num_queries:
                        break

            elif isinstance(data, dict):
                # Assume queries are in a 'queries' or 'data' field
                query_list = data.get('queries') or data.get('data') or data.get('questions')
                if query_list:
                    queries = query_list[:num_queries] if num_queries else query_list

    else:
        # Plain text file, one query per line
        with open(file_path, 'r') as f:
            for line in f:
                query = line.strip()
                if query:
                    queries.append(query)
                    if num_queries and len(queries) >= num_queries:
                        break

    logger.success(f"Loaded {len(queries)} queries")
    return queries


def collect_training_data(
        queries_file: str,
        output_file: str,
        num_queries: Optional[int] = None,
        config: Optional[Dict] = None
) -> None:
    """
    High-level function to collect training data.

    Args:
        queries_file: Path to input queries file
        output_file: Path to save training data
        num_queries: Maximum number of queries to process
        config: Optional configuration dictionary
    """
    logger.info("=" * 60)
    logger.info("COLLECTING TRAINING DATA")
    logger.info("=" * 60)

    # Load queries
    queries = load_queries_from_file(queries_file, num_queries)

    if not queries:
        logger.error("No queries loaded!")
        return

    # Initialize evaluator and collector
    evaluator = SelfRAGEvaluator(use_mock=True)

    # Get weight ranges from config if available
    weight_ranges = None
    if config and hasattr(config, 'data') and hasattr(config.data, 'weight_ranges'):
        weight_ranges = config.data.weight_ranges

    collector = DataCollector(evaluator, weight_ranges)

    # Collect data
    queries, optimal_weights = collector.collect_data(queries, show_progress=True)

    # Save to file
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    training_data = {
        'queries': queries,
        'optimal_weights': optimal_weights,
        'num_samples': len(queries),
        'weight_ranges': collector.weight_ranges
    }

    with open(output_path, 'w') as f:
        json.dump(training_data, f, indent=2)

    logger.success(f"Training data saved to: {output_path}")
    logger.info(f"Total samples: {len(queries)}")

    # Print statistics
    logger.info("\nWeight Statistics:")
    for key in ['w_rel', 'w_sup', 'w_use', 'threshold', 'performance']:
        values = [w[key] for w in optimal_weights]
        logger.info(f"  {key:12s}: {np.mean(values):.3f} ± {np.std(values):.3f}")