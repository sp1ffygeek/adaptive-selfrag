# Architecture

## System Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                           Adaptive Self-RAG                                  │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │                         User Query                                      │ │
│  └────────────────────────────────┬────────────────────────────────────────┘ │
│                                   │                                          │
│                                   ▼                                          │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │              CONTRIBUTION 1: Dynamic Weight Prediction                  │ │
│  │  ┌──────────────────┐    ┌──────────────────┐    ┌─────────────────┐   │ │
│  │  │ Feature Extractor│ → │ Neural Network   │ → │ Weight Prediction│   │ │
│  │  │ (396 dims)       │    │ [256,128,64]     │    │ w_rel,w_sup,w_use│   │ │
│  │  └──────────────────┘    └──────────────────┘    └─────────────────┘   │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
│                                   │                                          │
│                                   ▼                                          │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │                        Self-RAG Core                                    │ │
│  │  ┌──────────┐    ┌──────────────────┐    ┌────────────────────────┐    │ │
│  │  │ Retriever│ → │ Generator (LLM)  │ → │ Critique Tokens        │    │ │
│  │  │          │    │                  │    │ [Relevant][Supported] │    │ │
│  │  └──────────┘    └──────────────────┘    └────────────────────────┘    │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
│                                   │                                          │
│                                   ▼                                          │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │            CONTRIBUTION 2: Critique-Guided Multi-Pass                   │ │
│  │  ┌──────────────────┐    ┌─────────────┐    ┌───────────────────────┐  │ │
│  │  │ Critique Analyzer│ → │ Decision    │ → │ Query Rewriter        │  │ │
│  │  │ Parse tokens     │    │ Accept/Retry│    │ Refine for 2nd pass  │  │ │
│  │  └──────────────────┘    └─────────────┘    └───────────────────────┘  │ │
│  │                                   │                                     │ │
│  │                                   ▼                                     │ │
│  │                     [If retry: Loop back to Retriever]                  │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
│                                   │                                          │
│                                   ▼                                          │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │                         Final Answer                                    │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

## Module Dependencies

```
adaptive_selfrag/
│
├── dynamic_weight/           # Standalone - no internal deps
│   ├── feature_extractor.py  # sentence-transformers
│   ├── predictor.py          # torch
│   ├── prediction.py         # dataclasses
│   └── dataset.py            # torch
│
├── critique_guided/          # Standalone - no internal deps
│   ├── critique_signals.py   # dataclasses, enum
│   ├── critique_analyzer.py  # re, loguru
│   ├── query_rewriter.py     # re, loguru
│   ├── multi_pass_inference.py  # orchestrates above
│   ├── retrieval.py          # sentence-transformers, numpy
│   └── generator.py          # transformers (optional)
│
├── selfrag_integration/      # Depends on both above
│   ├── selfrag.py            # transformers, torch
│   ├── evaluator.py          # mock for testing
│   └── inference.py          # uses dynamic_weight
│
├── training/                 # Depends on dynamic_weight
│   ├── trainer.py            # torch
│   ├── data_collector.py     # uses selfrag_integration
│   └── query_generator.py    # standalone
│
└── utils/                    # Standalone utilities
    ├── config.py             # pyyaml
    └── logging_config.py     # loguru
```

## Data Flow

### Dynamic Weight Prediction

```
Query (str)
    │
    ▼
QueryFeatureExtractor.get_feature_vector()
    │
    ├── Handcrafted features (12 dims)
    │   └── length, word_count, question_words, etc.
    │
    └── Semantic embedding (384 dims)
        └── sentence-transformers encode()
    │
    ▼
np.ndarray (396,)
    │
    ▼
DynamicWeightPredictor.predict()
    │
    ├── Linear(396, 256) → LayerNorm → ReLU → Dropout
    ├── Linear(256, 128) → LayerNorm → ReLU → Dropout
    ├── Linear(128, 64)  → LayerNorm → ReLU → Dropout
    │
    ├── w_rel head → Softplus
    ├── w_sup head → Softplus
    ├── w_use head → Softplus
    ├── threshold head → Sigmoid
    └── confidence head → Sigmoid
    │
    ▼
WeightPrediction(w_rel, w_sup, w_use, threshold, confidence)
```

### Critique-Guided Retrieval

```
Query (str)
    │
    ▼
┌─────────────────────────────────────────┐
│ PASS 1                                  │
│                                         │
│ VectorRetriever.retrieve(query, top_k)  │
│     │                                   │
│     ▼                                   │
│ passages: List[str], scores: List[float]│
│     │                                   │
│     ▼                                   │
│ Generator.generate(query, passages)     │
│     │                                   │
│     ▼                                   │
│ answer: str, critique_scores: Dict      │
└─────────────────────────────────────────┘
    │
    ▼
CritiqueAnalyzer.analyze(answer, critique_scores)
    │
    ▼
CritiqueSignal(category, confidence, evidence_gaps, ...)
    │
    ▼
signal.requires_second_pass()?
    │
    ├── No  → Return answer
    │
    └── Yes ▼
            │
CritiqueAnalyzer.decide(signal, query, passages)
    │
    ▼
RetrievalDecision(action, rewrite_instructions, ...)
    │
    ▼
QueryRewriter.rewrite(query, decision, passages, answer)
    │
    ▼
refined_query: str
    │
    ▼
┌─────────────────────────────────────────┐
│ PASS 2 (same as Pass 1 with new query)  │
└─────────────────────────────────────────┘
    │
    ▼
MultiPassResult(final_answer, passes, was_refined, ...)
```

## Key Design Decisions

### 1. Modular Independence

Each contribution can be used independently:

```python
# Just dynamic weights
from adaptive_selfrag.dynamic_weight import QueryFeatureExtractor, DynamicWeightPredictor

# Just critique-guided
from adaptive_selfrag.critique_guided import MultiPassSelfRAG

# Or together
from adaptive_selfrag import QueryFeatureExtractor, DynamicWeightPredictor
from adaptive_selfrag.critique_guided import MultiPassSelfRAG
```

### 2. Pluggable Components

Retrievers and generators are callables, allowing easy substitution:

```python
# Any retriever that matches signature
def my_retriever(query: str, top_k: int) -> Tuple[List[str], List[float]]:
    ...

# Any generator that matches signature  
def my_generator(query: str, passages: List[str]) -> Tuple[str, Dict[str, float]]:
    ...

pipeline = MultiPassSelfRAG(retriever=my_retriever, generator=my_generator)
```

### 3. Domain Specialization

Legal domain has specialized implementations:

```python
# Base classes
CritiqueAnalyzer, QueryRewriter

# Legal domain subclasses
LegalCritiqueAnalyzer  # Adds legal-specific patterns
LegalQueryRewriter     # Adds citation requirements
```

### 4. Configuration-Driven

Behavior controlled via configuration, not code changes:

```python
config = MultiPassConfig(
    max_passes=3,
    domain="legal",
    strict_mode=True,
)
```

## External Dependencies

| Component | External Dependency | Purpose |
|-----------|-------------------|---------|
| Feature extraction | sentence-transformers | Semantic embeddings |
| Weight prediction | PyTorch | Neural network |
| Self-RAG model | transformers | LLM inference |
| Vector retrieval | numpy | Similarity computation |
| Logging | loguru | Structured logging |
| Config | PyYAML | Configuration files |
