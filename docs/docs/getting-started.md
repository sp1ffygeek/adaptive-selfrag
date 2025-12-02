# Getting Started

This guide covers installation, basic setup, and your first usage of Adaptive Self-RAG.

## Installation

### From Source (Recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/adaptive-selfrag.git
cd adaptive-selfrag

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in editable mode
pip install -e .
```

### With Optional Dependencies

```bash
# Development tools (pytest, black, mypy, ruff)
pip install -e ".[dev]"

# Documentation
pip install -e ".[docs]"

# CUDA/GPU support (Linux only)
pip install -e ".[cuda]"

# Everything
pip install -e ".[all]"
```

### Verify Installation

```bash
python -c "from adaptive_selfrag.critique_guided import MultiPassSelfRAG; print('OK')"
```

## Quick Start: Dynamic Weight Prediction

Predict optimal retrieval weights for any query:

```python
from adaptive_selfrag.dynamic_weight import (
    QueryFeatureExtractor,
    DynamicWeightPredictor,
)

# Initialize (downloads sentence-transformers model on first run)
extractor = QueryFeatureExtractor()

# Load trained predictor (or use untrained for testing)
predictor = DynamicWeightPredictor(input_dim=396)
# predictor = DynamicWeightPredictor.load("models/final/best_model.pt")

# Extract features and predict
query = "What are the GDPR requirements for data retention?"
features = extractor.get_feature_vector(query)
weights = predictor.predict(features)

print(f"Query: {query}")
print(f"Predicted weights:")
print(f"  w_rel (relevance): {weights.w_rel:.3f}")
print(f"  w_sup (support):   {weights.w_sup:.3f}")
print(f"  w_use (utility):   {weights.w_use:.3f}")
print(f"  threshold:         {weights.threshold:.3f}")
print(f"  confidence:        {weights.confidence:.3f}")
```

**Output:**
```
Query: What are the GDPR requirements for data retention?
Predicted weights:
  w_rel (relevance): 0.823
  w_sup (support):   0.912
  w_use (utility):   0.654
  threshold:         0.421
  confidence:        0.876
```

## Quick Start: Critique-Guided Retrieval

Run multi-pass retrieval with critique analysis:

```python
from adaptive_selfrag.critique_guided import (
    MultiPassSelfRAG,
    MultiPassConfig,
    VectorRetriever,
    MockGenerator,
)

# Sample document corpus
documents = [
    "GDPR Article 17 establishes the right to erasure (right to be forgotten).",
    "Data subjects can request deletion when data is no longer necessary.",
    "Article 17(3) provides exceptions for legal compliance requirements.",
    "Retention periods must be documented and justified.",
]

# Setup retriever
retriever = VectorRetriever(passages=documents)

# Setup generator (use MockGenerator for testing, SelfRAGGenerator for real use)
generator = MockGenerator()

# Configure pipeline
config = MultiPassConfig(
    max_passes=3,           # Maximum retrieval attempts
    domain="legal",         # Enable legal-specific patterns
    enable_answer_patching=True,
    confidence_threshold=0.7,
)

# Create pipeline
pipeline = MultiPassSelfRAG(
    retriever=retriever,
    generator=generator,
    config=config,
)

# Run inference
result = pipeline.infer("What is the right to erasure under GDPR?")

print(f"Query: {result.original_query}")
print(f"Final Answer: {result.final_answer[:200]}...")
print(f"Passes: {result.num_passes}")
print(f"Was Refined: {result.was_refined}")
```

## Run the Demo

A complete demonstration script is included:

```bash
python -m adaptive_selfrag.examples.critique_guided_demo
```

This runs through:
- Critique analysis examples
- Query rewriting strategies
- Single query inference
- Batch processing

## CLI Commands

The package provides a command-line interface:

```bash
# Show help
adaptive-selfrag --help

# Predict weights for a query
adaptive-selfrag predict --model models/final/best_model.pt \
    --query "What is machine learning?"

# Run interactive demo
adaptive-selfrag demo --model models/final/best_model.pt

# Collect training data
adaptive-selfrag collect \
    --queries data/raw/queries.jsonl \
    --output data/processed/training_data.jsonl

# Train model
adaptive-selfrag train \
    --data data/processed/training_data.jsonl \
    --output models/

# Evaluate model
adaptive-selfrag evaluate \
    --model models/best_model.pt \
    --test-data data/raw/test.jsonl
```

## Configuration

Create a config file for consistent settings:

```yaml
# configs/my_config.yaml
model:
  input_dim: 396
  hidden_dims: [256, 128, 64]
  dropout: 0.2

training:
  epochs: 50
  batch_size: 16
  learning_rate: 0.001
  early_stopping_patience: 10

critique_guided:
  max_passes: 3
  confidence_threshold: 0.7
  domain: "legal"
  enable_answer_patching: true
  retrieval_top_k: 5

logging:
  level: "INFO"
  file: "logs/adaptive_selfrag.log"
```

Load and use:

```python
from adaptive_selfrag.utils.config import load_config

config = load_config("configs/my_config.yaml")
```

## Project Structure

After installation, familiarize yourself with the structure:

```
adaptive-selfrag/
├── src/adaptive_selfrag/
│   ├── __init__.py              # Package exports
│   ├── main.py                  # CLI entry point
│   │
│   ├── dynamic_weight/          # Weight prediction
│   │   ├── feature_extractor.py # Query → 396-dim features
│   │   ├── predictor.py         # Neural network
│   │   ├── prediction.py        # WeightPrediction dataclass
│   │   └── dataset.py           # PyTorch dataset
│   │
│   ├── critique_guided/         # Multi-pass retrieval
│   │   ├── critique_signals.py  # Data structures
│   │   ├── critique_analyzer.py # Parse critique tokens
│   │   ├── query_rewriter.py    # Refine queries
│   │   ├── multi_pass_inference.py  # Pipeline
│   │   ├── retrieval.py         # Vector retrievers
│   │   └── generator.py         # Generator wrappers
│   │
│   ├── selfrag_integration/     # Self-RAG wrappers
│   ├── training/                # Training code
│   └── examples/                # Demo scripts
│
├── tests/                       # Test suite
├── configs/                     # Configuration files
├── data/                        # Datasets
└── models/                      # Trained models
```

## Next Steps

- [Dynamic Weight Prediction](dynamic-weight.md) - Deep dive into weight prediction
- [Critique-Guided Retrieval](critique-guided.md) - Multi-pass pipeline details
- [API Reference](api-reference.md) - Complete API documentation
- [Architecture](architecture.md) - System design and flow
