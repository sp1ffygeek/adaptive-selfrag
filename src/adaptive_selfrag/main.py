#!/usr/bin/env python
"""
Main entry point for Adaptive Self-RAG.

This script provides a unified interface for:
- Collecting training data
- Training the weight predictor
- Evaluating the model
- Running inference
"""

import sys
import argparse
from pathlib import Path
from loguru import logger

from adaptive_selfrag.selfrag_integration.inference import evaluate_model

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from adaptive_selfrag.utils.logging_config import setup_logging
from adaptive_selfrag.utils.config import load_config
from adaptive_selfrag.dynamic_weight import QueryFeatureExtractor, DynamicWeightPredictor
from adaptive_selfrag.training.trainer import train_weight_predictor
from adaptive_selfrag.training.data_collector import collect_training_data


def setup_argparse() -> argparse.ArgumentParser:
    """Setup command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Adaptive Self-RAG: Query-adaptive weight prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Collect training data
  python main.py collect --queries data/raw/sample_queries.jsonl --output data/processed/training_data.jsonl

  # Train model
  python main.py train --data data/processed/training_data.jsonl --output models/final/

  # Evaluate model
  python main.py evaluate --model models/final/best_model.pt --test-data data/raw/test.jsonl

  # Run inference on a query
  python main.py predict --model models/final/best_model.pt --query "What is machine learning?"

  # Run full pipeline
  python main.py pipeline --config configs/default_config.yaml
        """
    )

    # Global arguments
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default_config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--log-level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging level'
    )
    parser.add_argument(
        '--log-dir',
        type=str,
        default='logs',
        help='Directory for log files'
    )

    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')

    # Collect command
    collect_parser = subparsers.add_parser('collect', help='Collect training data')
    collect_parser.add_argument('--queries', type=str, required=True, help='Path to queries file')
    collect_parser.add_argument('--output', type=str, required=True, help='Output file path')
    collect_parser.add_argument('--num-queries', type=int, help='Number of queries to process')

    # Train command
    train_parser = subparsers.add_parser('train', help='Train weight predictor')
    train_parser.add_argument('--data', type=str, required=True, help='Training data file')
    train_parser.add_argument('--output', type=str, default='models/final/', help='Output directory')
    train_parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    train_parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    train_parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')

    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate model')
    eval_parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    eval_parser.add_argument('--test-data', type=str, required=True, help='Test data file')
    eval_parser.add_argument('--output', type=str, default='results/', help='Output directory')

    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Run inference on queries')
    predict_parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    predict_parser.add_argument('--query', type=str, help='Single query to predict')
    predict_parser.add_argument('--queries-file', type=str, help='File with multiple queries')

    # Pipeline command (runs everything)
    pipeline_parser = subparsers.add_parser('pipeline', help='Run full pipeline')
    pipeline_parser.add_argument('--skip-collect', action='store_true', help='Skip data collection')
    pipeline_parser.add_argument('--skip-train', action='store_true', help='Skip training')

    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run interactive demo')
    demo_parser.add_argument('--model', type=str, help='Path to trained model (optional)')

    return parser


def command_collect(args, config):
    """Execute data collection command."""
    logger.info("=" * 60)
    logger.info("COLLECTING TRAINING DATA")
    logger.info("=" * 60)

    queries_path = Path(args.queries)
    if not queries_path.exists():
        logger.error(f"Queries file not found: {queries_path}")
        return 1

    logger.info(f"Loading queries from: {queries_path}")
    logger.info(f"Output will be saved to: {args.output}")

    try:
        collect_training_data(
            queries_file=args.queries,
            output_file=args.output,
            num_queries=args.num_queries,
            config=config
        )
        logger.success("Data collection completed successfully!")
        return 0
    except Exception as e:
        logger.exception(f"Data collection failed: {e}")
        return 1


def command_train(args, config):
    """Execute training command."""
    logger.info("=" * 60)
    logger.info("TRAINING WEIGHT PREDICTOR")
    logger.info("=" * 60)

    data_path = Path(args.data)
    if not data_path.exists():
        logger.error(f"Training data not found: {data_path}")
        return 1

    logger.info(f"Loading training data from: {data_path}")
    logger.info(f"Model will be saved to: {args.output}")
    logger.info(f"Training for {args.epochs} epochs with batch size {args.batch_size}")

    try:
        train_weight_predictor(
            data_file=args.data,
            output_dir=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            config=config
        )
        logger.success("Training completed successfully!")
        return 0
    except Exception as e:
        logger.exception(f"Training failed: {e}")
        return 1


def command_evaluate(args, config):
    """Execute evaluation command."""
    logger.info("=" * 60)
    logger.info("EVALUATING MODEL")
    logger.info("=" * 60)

    model_path = Path(args.model)
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return 1

    test_data_path = Path(args.test_data)
    if not test_data_path.exists():
        logger.error(f"Test data not found: {test_data_path}")
        return 1

    logger.info(f"Loading model from: {model_path}")
    logger.info(f"Test data: {test_data_path}")
    logger.info(f"Results will be saved to: {args.output}")

    try:
        evaluate_model(
            model_path=args.model,
            test_data_path=args.test_data,
            output_dir=args.output,
            config=config
        )
        logger.success("Evaluation completed successfully!")
        return 0
    except Exception as e:
        logger.exception(f"Evaluation failed: {e}")
        return 1


def command_predict(args, config):
    """Execute prediction command."""
    logger.info("=" * 60)
    logger.info("RUNNING INFERENCE")
    logger.info("=" * 60)

    model_path = Path(args.model)
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return 1

    # Load model and feature extractor
    logger.info(f"Loading model from: {model_path}")
    model = DynamicWeightPredictor.load(args.model)
    feature_extractor = QueryFeatureExtractor()

    # Single query
    if args.query:
        logger.info(f"\nQuery: {args.query}")
        features = feature_extractor.get_feature_vector(args.query)
        prediction = model.predict(features)

        logger.info("\nPredicted Weights:")
        logger.info(f"  w_rel:     {prediction.w_rel:.3f}")
        logger.info(f"  w_sup:     {prediction.w_sup:.3f}")
        logger.info(f"  w_use:     {prediction.w_use:.3f}")
        logger.info(f"  threshold: {prediction.threshold:.3f}")
        logger.info(f"  confidence: {prediction.confidence:.3f}")

        return 0

    # Multiple queries from file
    elif args.queries_file:
        queries_path = Path(args.queries_file)
        if not queries_path.exists():
            logger.error(f"Queries file not found: {queries_path}")
            return 1

        # Load queries
        import json
        with open(queries_path) as f:
            if queries_path.suffix == '.jsonl':
                queries = [json.loads(line)['query'] for line in f]
            else:
                queries = json.load(f)

        logger.info(f"Loaded {len(queries)} queries from {queries_path}")

        # Batch prediction
        features = feature_extractor.batch_extract(queries)
        predictions = model.predict_batch(features)

        # Display results
        logger.info("\nPredictions:")
        for i, (query, pred) in enumerate(zip(queries, predictions)):
            logger.info(f"\n[{i + 1}] {query}")
            logger.info(f"    w_rel={pred.w_rel:.3f}, w_sup={pred.w_sup:.3f}, "
                        f"w_use={pred.w_use:.3f}, threshold={pred.threshold:.3f}, "
                        f"conf={pred.confidence:.3f}")

        return 0

    else:
        logger.error("Please provide either --query or --queries-file")
        return 1


def command_pipeline(args, config):
    """Execute full pipeline."""
    logger.info("=" * 60)
    logger.info("RUNNING FULL PIPELINE")
    logger.info("=" * 60)

    # Step 1: Collect data (if not skipped)
    if not args.skip_collect:
        logger.info("\n[Step 1/3] Collecting training data...")
        logger.warning("Data collection not implemented in pipeline mode. Use 'collect' command.")

    # Step 2: Train model (if not skipped)
    if not args.skip_train:
        logger.info("\n[Step 2/3] Training model...")
        logger.warning("Training not implemented in pipeline mode. Use 'train' command.")

    # Step 3: Evaluate model
    logger.info("\n[Step 3/3] Evaluating model...")
    logger.warning("Evaluation not implemented in pipeline mode. Use 'evaluate' command.")

    logger.success("Pipeline completed!")
    return 0


def command_demo(args, config):
    """Run interactive demo."""
    logger.info("=" * 60)
    logger.info("INTERACTIVE DEMO")
    logger.info("=" * 60)

    # Load model if provided
    if args.model:
        model_path = Path(args.model)
        if not model_path.exists():
            logger.error(f"Model not found: {model_path}")
            return 1

        logger.info(f"Loading model from: {model_path}")
        model = DynamicWeightPredictor.load(args.model)
        feature_extractor = QueryFeatureExtractor()
    else:
        logger.info("No model provided, initializing random model for demo...")
        model = DynamicWeightPredictor(input_dim=396)
        feature_extractor = QueryFeatureExtractor()

    logger.info("\nEnter queries to predict weights (or 'quit' to exit):")

    while True:
        try:
            query = input("\n> ").strip()

            if query.lower() in ['quit', 'exit', 'q']:
                logger.info("Exiting demo...")
                break

            if not query:
                continue

            # Predict
            features = feature_extractor.get_feature_vector(query)
            prediction = model.predict(features)

            # Display results using logger
            logger.info("\nPredicted Weights:")
            logger.info(f"  w_rel:     {prediction.w_rel:.3f}")
            logger.info(f"  w_sup:     {prediction.w_sup:.3f}")
            logger.info(f"  w_use:     {prediction.w_use:.3f}")
            logger.info(f"  threshold: {prediction.threshold:.3f}")
            logger.info(f"  confidence: {prediction.confidence:.3f}")

        except KeyboardInterrupt:
            logger.info("\nExiting demo...")
            break
        except Exception as e:
            logger.error(f"Error: {e}")

    return 0


def main():
    """Main entry point."""
    # Parse arguments
    parser = setup_argparse()
    args = parser.parse_args()

    # Setup logging
    setup_logging(
        log_dir=args.log_dir,
        log_level=args.log_level,
        console_level=args.log_level
    )

    logger.info("=" * 60)
    logger.info("Adaptive Self-RAG")
    logger.info("=" * 60)

    # Load configuration
    config = None
    if hasattr(args, 'config') and args.config:
        config_path = Path(args.config)
        if config_path.exists():
            config = load_config(args.config)
            logger.info(f"Loaded configuration from: {config_path}")
        else:
            logger.warning(f"Config file not found: {config_path}, using defaults")

    # Execute command
    if not args.command:
        parser.print_help()
        return 1

    commands = {
        'collect': command_collect,
        'train': command_train,
        'evaluate': command_evaluate,
        'predict': command_predict,
        'pipeline': command_pipeline,
        'demo': command_demo,
    }

    if args.command in commands:
        return commands[args.command](args, config)
    else:
        logger.error(f"Unknown command: {args.command}")
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
