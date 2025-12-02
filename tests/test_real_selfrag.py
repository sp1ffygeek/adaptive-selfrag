"""
Quick test script for Real Self-RAG evaluator.
"""

from adaptive_selfrag.selfrag_integration.selfrag import RealSelfRAGEvaluator
from adaptive_selfrag.utils.logging_config import setup_logging
from loguru import logger


def main():
    setup_logging(log_level="INFO")

    logger.info("Testing Real Self-RAG Evaluator")

    # Initialize (will take a few minutes to download model first time)
    evaluator = RealSelfRAGEvaluator(
        model_name="selfrag/selfrag_llama2_7b",
        load_in_4bit=True  # Use quantization for testing
    )

    # Test queries
    test_queries = [
        "What is the capital of France?",
        "Explain how photosynthesis works",
        "Compare Python and Java programming languages"
    ]

    # Test with different weight configurations
    configs = [
        {"w_rel": 1.0, "w_sup": 1.0, "w_use": 0.5, "threshold": 0.2},
        {"w_rel": 1.5, "w_sup": 2.0, "w_use": 0.5, "threshold": 0.1},
    ]

    for query in test_queries:
        logger.info(f"\nQuery: {query}")
        for config in configs:
            score = evaluator.evaluate_query(query, **config)
            logger.info(f"  Config {config} → Score: {score:.3f}")


if __name__ == "__main__":
    main()