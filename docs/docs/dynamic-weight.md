# Dynamic Weight Prediction

This document details the dynamic weight prediction system that automatically tunes Self-RAG retrieval weights based on query characteristics.

## Motivation

Self-RAG combines critique scores using fixed weights:

```
score = w_rel * relevance + w_sup * support + w_use * utility
```

**Problem**: Optimal weights vary by query type:
- Factual queries → High support weight (need verified facts)
- Exploratory queries → High relevance weight (need broad coverage)
- Task-oriented queries → High utility weight (need actionable answers)

**Solution**: Train a neural network to predict query-specific weights.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                  Dynamic Weight Prediction                   │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Query Text                                                 │
│      │                                                      │
│      ▼                                                      │
│  ┌─────────────────────────────────────────┐               │
│  │       QueryFeatureExtractor             │               │
│  │  ┌─────────────┬─────────────────────┐  │               │
│  │  │ Handcrafted │ Semantic Embedding  │  │               │
│  │  │ (12 dims)   │ (384 dims)          │  │               │
│  │  └─────────────┴─────────────────────┘  │               │
│  └─────────────────────────────────────────┘               │
│      │                                                      │
│      ▼ [396-dimensional feature vector]                    │
│                                                             │
│  ┌─────────────────────────────────────────┐               │
│  │       DynamicWeightPredictor            │               │
│  │  Input(396) → 256 → 128 → 64 → Heads    │               │
│  │       │                          │       │               │
│  │       │    LayerNorm + ReLU     │       │               │
│  │       │    Dropout(0.2)         │       │               │
│  │       └──────────────────────────┘       │               │
│  └─────────────────────────────────────────┘               │
│      │                                                      │
│      ▼                                                      │
│  ┌─────────────────────────────────────────┐               │
│  │          WeightPrediction               │               │
│  │  • w_rel (relevance)  [Softplus]        │               │
│  │  • w_sup (support)    [Softplus]        │               │
│  │  • w_use (utility)    [Softplus]        │               │
│  │  • threshold          [Sigmoid]         │               │
│  │  • confidence         [Sigmoid]         │               │
│  └─────────────────────────────────────────┘               │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Feature Extraction

The `QueryFeatureExtractor` produces 396-dimensional feature vectors:

### Handcrafted Features (12 dimensions)

| Feature | Description |
|---------|-------------|
| `query_length` | Number of characters |
| `word_count` | Number of words |
| `avg_word_length` | Average word length |
| `question_word_present` | Contains who/what/when/where/why/how |
| `has_technical_terms` | Domain-specific vocabulary detected |
| `sentence_count` | Number of sentences |
| `has_comparison` | Contains comparison words |
| `has_negation` | Contains negation words |
| `has_temporal` | Contains time references |
| `has_quantifier` | Contains quantity words |
| `complexity_score` | Syntactic complexity estimate |
| `specificity_score` | How specific vs. general |

### Semantic Embedding (384 dimensions)

Uses `sentence-transformers/all-MiniLM-L6-v2` to capture semantic meaning:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embedding = model.encode(query)  # 384-dim vector
```

### Usage

```python
from adaptive_selfrag.dynamic_weight import QueryFeatureExtractor

extractor = QueryFeatureExtractor()

# Get complete feature vector
features = extractor.get_feature_vector("What is quantum computing?")
print(f"Feature shape: {features.shape}")  # (396,)

# Get features as dictionary (for inspection)
features_dict = extractor.extract_features("What is quantum computing?")
print(f"Word count: {features_dict['word_count']}")
print(f"Has question word: {features_dict['question_word_present']}")
```

## Neural Network Model

The `DynamicWeightPredictor` is a feedforward network with separate output heads:

### Architecture

```python
DynamicWeightPredictor(
    input_dim=396,
    hidden_dims=[256, 128, 64],
    dropout=0.2
)
```

**Layers:**
1. **Shared Backbone**: 396 → 256 → 128 → 64 with LayerNorm, ReLU, Dropout
2. **Weight Heads**: Separate linear layers with Softplus activation (ensures positive weights)
3. **Threshold Head**: Sigmoid activation (0-1 range)
4. **Confidence Head**: Sigmoid activation (0-1 range)

### Output

```python
@dataclass
class WeightPrediction:
    w_rel: float       # Relevance weight (0 to ~3)
    w_sup: float       # Support weight (0 to ~3)
    w_use: float       # Utility weight (0 to ~3)
    threshold: float   # Retrieval threshold (0-1)
    confidence: float  # Prediction confidence (0-1)
```

### Usage

```python
from adaptive_selfrag.dynamic_weight import DynamicWeightPredictor, QueryFeatureExtractor

# Initialize
extractor = QueryFeatureExtractor()
predictor = DynamicWeightPredictor(input_dim=396)

# Or load trained model
predictor = DynamicWeightPredictor.load("models/final/best_model.pt")

# Predict
features = extractor.get_feature_vector("Explain machine learning")
weights = predictor.predict(features)

print(f"w_rel: {weights.w_rel:.3f}")
print(f"w_sup: {weights.w_sup:.3f}")
print(f"w_use: {weights.w_use:.3f}")
```

## Training

### Data Collection

Training data is collected via grid search over weight combinations:

```python
from adaptive_selfrag.training import DataCollector

collector = DataCollector(
    evaluator=your_selfrag_evaluator,
    weight_grid={
        'w_rel': [0.5, 1.0, 1.5, 2.0],
        'w_sup': [0.5, 1.0, 1.5, 2.0],
        'w_use': [0.5, 1.0, 1.5, 2.0],
    }
)

# Collect optimal weights for each query
training_data = collector.collect(queries)
```

Each training sample contains:
- Query text
- 396-dimensional features
- Optimal weights (from grid search)
- Performance score

### Training Process

```python
from adaptive_selfrag.training import WeightPredictorTrainer

trainer = WeightPredictorTrainer(
    model=predictor,
    learning_rate=0.001,
    epochs=50,
    batch_size=16,
    early_stopping_patience=10,
)

trainer.train(
    train_data=training_data,
    val_data=validation_data,
    output_dir="models/"
)
```

### Loss Function

Multi-task loss combining weight prediction and confidence:

```python
loss = (
    mse_loss(pred_w_rel, true_w_rel) +
    mse_loss(pred_w_sup, true_w_sup) +
    mse_loss(pred_w_use, true_w_use) +
    bce_loss(pred_threshold, true_threshold)
)
```

## CLI Commands

```bash
# Collect training data
adaptive-selfrag collect \
    --queries data/raw/queries.jsonl \
    --output data/processed/training_data.jsonl \
    --grid-size 4

# Train model
adaptive-selfrag train \
    --data data/processed/training_data.jsonl \
    --output models/ \
    --epochs 50 \
    --batch-size 16

# Evaluate
adaptive-selfrag evaluate \
    --model models/best_model.pt \
    --test-data data/raw/test.jsonl

# Predict single query
adaptive-selfrag predict \
    --model models/best_model.pt \
    --query "What causes climate change?"
```

## Results

### Performance

| Metric | Value |
|--------|-------|
| Average improvement over fixed weights | 5-10% |
| Win rate (dynamic > fixed) | 60-65% |
| Training time | ~10 min (5000 queries) |
| Inference time | <1ms per query |

### Query Type Analysis

| Query Type | Optimal Weight Pattern |
|------------|----------------------|
| Factual (who/what/when) | High w_sup, medium w_rel |
| Explanatory (how/why) | Balanced weights |
| Comparative | High w_rel, medium w_use |
| Procedural | High w_use, medium w_sup |

## Integration with Self-RAG

Use predicted weights during Self-RAG inference:

```python
from adaptive_selfrag.dynamic_weight import QueryFeatureExtractor, DynamicWeightPredictor
from adaptive_selfrag.selfrag_integration import AdaptiveSelfRAGInference

# Setup
extractor = QueryFeatureExtractor()
predictor = DynamicWeightPredictor.load("models/best_model.pt")

# For each query
query = "What is the capital of France?"
features = extractor.get_feature_vector(query)
weights = predictor.predict(features)

# Use weights in Self-RAG scoring
score = (
    weights.w_rel * relevance_score +
    weights.w_sup * support_score +
    weights.w_use * utility_score
)

# Apply threshold
should_retrieve = score > weights.threshold
```

## Limitations

1. **Training Data Quality**: Depends on grid search evaluation accuracy
2. **Domain Shift**: May need retraining for new domains
3. **Feature Coverage**: Handcrafted features may miss domain-specific patterns

## Files

| File | Description |
|------|-------------|
| `dynamic_weight/feature_extractor.py` | QueryFeatureExtractor class |
| `dynamic_weight/predictor.py` | DynamicWeightPredictor neural network |
| `dynamic_weight/prediction.py` | WeightPrediction dataclass |
| `dynamic_weight/dataset.py` | PyTorch dataset for training |
| `training/trainer.py` | Training loop |
| `training/data_collector.py` | Grid search data collection |
