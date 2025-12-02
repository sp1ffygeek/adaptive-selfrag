# Adaptive Self-RAG

**Dynamic Weight Prediction and Critique-Guided Multi-Pass Retrieval for Self-RAG**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Version](https://img.shields.io/badge/version-0.2.0-green.svg)]()

## Overview

This project extends the [Self-RAG](https://arxiv.org/abs/2310.11511) (Self-Reflective Retrieval-Augmented Generation) framework with two novel contributions:

| Contribution | Problem Solved | Approach |
|-------------|----------------|----------|
| **Dynamic Weight Prediction** | Fixed retrieval weights don't adapt to query types | Neural network predicts optimal weights from query features |
| **Critique-Guided Retrieval** | Single-pass retrieval misses evidence | Critique analysis triggers adaptive second-pass retrieval |

## Key Features

- **Query-Adaptive Weights**: Automatically tune relevance, support, and utility weights per query
- **Multi-Pass Retrieval**: Detect insufficient evidence and refine retrieval
- **Legal Domain Support**: Specialized analyzers for regulatory/compliance queries
- **Modular Architecture**: Use components independently or together

## Quick Start

```bash
# Install
pip install -e .

# Dynamic weight prediction
from adaptive_selfrag.dynamic_weight import QueryFeatureExtractor, DynamicWeightPredictor

extractor = QueryFeatureExtractor()
predictor = DynamicWeightPredictor.load("models/final/best_model.pt")
weights = predictor.predict(extractor.get_feature_vector("What is GDPR Article 17?"))

# Critique-guided retrieval
from adaptive_selfrag.critique_guided import MultiPassSelfRAG, MultiPassConfig, VectorRetriever

pipeline = MultiPassSelfRAG(
    retriever=VectorRetriever(passages=your_docs),
    generator=your_generator,
    config=MultiPassConfig(max_passes=3, domain="legal")
)
result = pipeline.infer("What are data deletion requirements?")
```

## Architecture

```
adaptive-selfrag/
├── src/adaptive_selfrag/
│   ├── dynamic_weight/       # Contribution 1: Weight prediction
│   ├── critique_guided/      # Contribution 2: Multi-pass retrieval  
│   ├── selfrag_integration/  # Self-RAG model wrappers
│   ├── training/             # Training infrastructure
│   └── utils/                # Configuration & logging
├── tests/                    # Test suite
├── configs/                  # YAML configurations
└── docs/                     # Documentation
```

## Documentation

- [Getting Started](docs/getting-started.md) - Installation and setup
- [Dynamic Weight Prediction](docs/dynamic-weight.md) - Weight prediction system
- [Critique-Guided Retrieval](docs/critique-guided.md) - Multi-pass pipeline
- [API Reference](docs/api-reference.md) - Complete API documentation
- [Architecture](docs/architecture.md) - System design

## Results

| Metric | Dynamic Weights | Critique-Guided |
|--------|-----------------|-----------------|
| Improvement over baseline | 5-10% | Reduces insufficient evidence |
| Win rate | 60-65% | N/A (complementary) |
| Best for | Diverse query types | Complex/legal queries |

## Citation

```bibtex
@software{adaptive_selfrag_2024,
  title = {Adaptive Self-RAG: Dynamic Weight Prediction and Critique-Guided Retrieval},
  author = {Yadav, Pramod},
  year = {2024},
  url = {https://github.com/yourusername/adaptive-selfrag}
}
```

## References

- Asai et al. (2023). [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)

## License

MIT License - see [LICENSE](LICENSE) for details.
