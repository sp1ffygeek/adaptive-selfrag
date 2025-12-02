"""
Adaptive Self-RAG Inference Pipeline.

This module provides the complete inference pipeline that combines
dynamic weight prediction with Self-RAG evaluation.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
from loguru import logger

from adaptive_selfrag.dynamic_weight import QueryFeatureExtractor, DynamicWeightPredictor
from adaptive_selfrag.selfrag_integration.evaluator import SelfRAGEvaluator


class AdaptiveSelfRAGInference:
    """
    Complete inference pipeline for Adaptive Self-RAG.
    
    Combines query feature extraction, weight prediction, and Self-RAG evaluation.
    """

    def __init__(
            self,
            model_path: str,
            feature_extractor: Optional[QueryFeatureExtractor] = None,
            use_real_selfrag: bool = False
    ):
        """
        Initialize the inference pipeline.

        Args:
            model_path: Path to trained weight predictor model
            feature_extractor: Optional pre-initialized feature extractor
            use_real_selfrag: Whether to use real Self-RAG model (requires GPU)
        """
        logger.info(f"Initializing AdaptiveSelfRAGInference")
        logger.info(f"  Model: {model_path}")
        
        self.model = DynamicWeightPredictor.load(model_path)
        self.feature_extractor = feature_extractor or QueryFeatureExtractor()
        
        if use_real_selfrag:
            from adaptive_selfrag.selfrag_integration.selfrag import RealSelfRAGEvaluator
            self.evaluator = RealSelfRAGEvaluator()
        else:
            self.evaluator = SelfRAGEvaluator(use_mock=True)
        
        logger.success("Inference pipeline initialized")

    def predict_weights(self, query: str):
        """Predict optimal weights for a single query."""
        features = self.feature_extractor.get_feature_vector(query)
        return self.model.predict(features)

    def infer(self, query: str) -> Dict:
        """
        Run complete inference on a query.
        
        Args:
            query: Input query string
            
        Returns:
            Dictionary with predicted weights and evaluation score
        """
        # Predict weights
        prediction = self.predict_weights(query)
        
        # Evaluate with predicted weights
        score = self.evaluator.evaluate_query(
            query,
            prediction.w_rel,
            prediction.w_sup,
            prediction.w_use,
            prediction.threshold
        )
        
        return {
            'query': query,
            'weights': prediction.to_dict(),
            'score': score,
            'confidence': prediction.confidence
        }

    def batch_infer(self, queries: List[str]) -> List[Dict]:
        """Run inference on multiple queries."""
        return [self.infer(query) for query in queries]


class BenchmarkEvaluator:
    """Evaluate the weight predictor on benchmark datasets."""

    def __init__(
            self,
            model_path: str,
            feature_extractor: QueryFeatureExtractor
    ):
        """
        Initialize evaluator.

        Args:
            model_path: Path to trained model
            feature_extractor: QueryFeatureExtractor instance
        """
        logger.info(f"Loading model from: {model_path}")
        self.model = DynamicWeightPredictor.load(model_path)
        self.feature_extractor = feature_extractor
        logger.success("Evaluator initialized")

    def predict_weights(self, query: str):
        """Predict weights for a single query."""
        features = self.feature_extractor.get_feature_vector(query)
        return self.model.predict(features)

    def evaluate_on_queries(
            self,
            queries: List[str],
            ground_truth_weights: Optional[List[Dict]] = None
    ) -> pd.DataFrame:
        """
        Evaluate weight predictions on a list of queries.

        Args:
            queries: List of query strings
            ground_truth_weights: Optional ground truth weights for comparison

        Returns:
            DataFrame with predictions and metrics
        """
        logger.info(f"Evaluating on {len(queries)} queries...")

        results = []

        for i, query in enumerate(queries):
            pred = self.predict_weights(query)

            result = {
                'query': query,
                'w_rel_pred': pred.w_rel,
                'w_sup_pred': pred.w_sup,
                'w_use_pred': pred.w_use,
                'threshold_pred': pred.threshold,
                'confidence': pred.confidence
            }

            # Add ground truth if available
            if ground_truth_weights and i < len(ground_truth_weights):
                gt = ground_truth_weights[i]
                result['w_rel_gt'] = gt['w_rel']
                result['w_sup_gt'] = gt['w_sup']
                result['w_use_gt'] = gt['w_use']
                result['threshold_gt'] = gt['threshold']

                # Calculate errors
                result['w_rel_error'] = abs(pred.w_rel - gt['w_rel'])
                result['w_sup_error'] = abs(pred.w_sup - gt['w_sup'])
                result['w_use_error'] = abs(pred.w_use - gt['w_use'])
                result['threshold_error'] = abs(pred.threshold - gt['threshold'])
                result['avg_error'] = np.mean([
                    result['w_rel_error'],
                    result['w_sup_error'],
                    result['w_use_error'],
                    result['threshold_error']
                ])

            results.append(result)

        df = pd.DataFrame(results)
        logger.success(f"Evaluation completed on {len(df)} queries")

        return df

    def compare_with_baselines(
            self,
            queries: List[str],
            evaluator: SelfRAGEvaluator
    ) -> pd.DataFrame:
        """
        Compare dynamic weights with fixed baseline configurations.

        Args:
            queries: List of test queries
            evaluator: SelfRAGEvaluator for scoring

        Returns:
            DataFrame with comparison results
        """
        logger.info("Comparing with baseline configurations...")

        baselines = {
            'Original': (1.0, 1.0, 0.5, 0.2),
            'High_Precision': (1.5, 2.0, 0.5, 0.1),
            'Balanced': (1.0, 1.0, 1.0, 0.2),
            'High_Recall': (0.5, 0.5, 1.5, 0.4),
        }

        results = []

        for query in queries:
            result = {'query': query}

            # Evaluate baselines
            for name, (w_rel, w_sup, w_use, threshold) in baselines.items():
                score = evaluator.evaluate_query(query, w_rel, w_sup, w_use, threshold)
                result[f'{name}_score'] = score

            # Evaluate dynamic
            pred = self.predict_weights(query)
            score = evaluator.evaluate_query(
                query, pred.w_rel, pred.w_sup, pred.w_use, pred.threshold
            )
            result['Dynamic_score'] = score
            result['confidence'] = pred.confidence

            # Calculate improvement
            baseline_score = result['Original_score']
            result['improvement'] = score - baseline_score
            result['improvement_pct'] = (score - baseline_score) / baseline_score * 100

            results.append(result)

        df = pd.DataFrame(results)
        logger.success("Baseline comparison completed")

        return df


def evaluate_model(
        model_path: str,
        test_data_path: str,
        output_dir: str,
        config: Optional[Dict] = None
):
    """
    High-level function to evaluate a trained model.

    Args:
        model_path: Path to trained model
        test_data_path: Path to test data file
        output_dir: Directory to save evaluation results
        config: Optional configuration dictionary
    """
    logger.info("=" * 60)
    logger.info("MODEL EVALUATION")
    logger.info("=" * 60)

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load test data
    logger.info(f"Loading test data from: {test_data_path}")
    with open(test_data_path, 'r') as f:
        test_data = json.load(f)

    queries = test_data.get('queries', [])
    ground_truth = test_data.get('optimal_weights', None)

    logger.info(f"Loaded {len(queries)} test queries")

    # Initialize evaluator
    feature_extractor = QueryFeatureExtractor()
    evaluator = BenchmarkEvaluator(model_path, feature_extractor)

    # Evaluate predictions
    predictions_df = evaluator.evaluate_on_queries(queries, ground_truth)

    # Save predictions
    predictions_file = output_path / 'predictions.csv'
    predictions_df.to_csv(predictions_file, index=False)
    logger.info(f"Predictions saved to: {predictions_file}")

    # If ground truth available, calculate metrics
    if ground_truth:
        logger.info("\nPrediction Errors:")
        for col in ['w_rel', 'w_sup', 'w_use', 'threshold']:
            error_col = f'{col}_error'
            if error_col in predictions_df.columns:
                mean_error = predictions_df[error_col].mean()
                std_error = predictions_df[error_col].std()
                logger.info(f"  {col:12s}: {mean_error:.4f} ± {std_error:.4f}")

        avg_error = predictions_df['avg_error'].mean()
        logger.info(f"  {'Average':12s}: {avg_error:.4f}")

    # Compare with baselines
    selfrag_evaluator = SelfRAGEvaluator()
    comparison_df = evaluator.compare_with_baselines(queries, selfrag_evaluator)

    # Save comparison
    comparison_file = output_path / 'baseline_comparison.csv'
    comparison_df.to_csv(comparison_file, index=False)
    logger.info(f"Baseline comparison saved to: {comparison_file}")

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 60)

    # Average scores
    score_cols = [col for col in comparison_df.columns if col.endswith('_score')]
    logger.info("\nAverage Scores:")
    for col in sorted(score_cols, key=lambda x: comparison_df[x].mean(), reverse=True):
        method = col.replace('_score', '')
        mean_score = comparison_df[col].mean()
        std_score = comparison_df[col].std()
        marker = "🏆 " if 'Dynamic' in method else "   "
        logger.info(f"{marker}{method:20s}: {mean_score:.4f} ± {std_score:.4f}")

    # Calculate improvement
    baseline_mean = comparison_df['Original_score'].mean()
    dynamic_mean = comparison_df['Dynamic_score'].mean()
    improvement = ((dynamic_mean - baseline_mean) / baseline_mean) * 100

    logger.info(f"\n📈 Improvement over baseline: {improvement:+.2f}%")
    logger.info(f"   Win rate: {(comparison_df['improvement'] > 0).mean() * 100:.1f}%")

    # Save summary
    summary = {
        'num_queries': len(queries),
        'average_scores': {col.replace('_score', ''): float(comparison_df[col].mean())
                           for col in score_cols},
        'improvement_pct': float(improvement),
        'win_rate': float((comparison_df['improvement'] > 0).mean() * 100)
    }

    summary_file = output_path / 'evaluation_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.success(f"Evaluation summary saved to: {summary_file}")

    logger.success("Evaluation completed!")
