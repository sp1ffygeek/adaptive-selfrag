# Critique-Guided Multi-Pass Retrieval

This document details the critique-guided retrieval system that uses Self-RAG's critique signals to trigger adaptive second-pass retrieval.

## Motivation

Self-RAG generates critique tokens that assess answer quality:
- `[Relevant]` / `[Irrelevant]`
- `[Fully supported]` / `[Partially supported]` / `[No support]`
- `[Utility:1-5]`

**Problem**: These critiques are used for scoring but not for retrieval decisions. When critique indicates insufficient evidence, Self-RAG still returns the same answer.

**Solution**: Analyze critique signals and trigger query rewriting + second retrieval when evidence is inadequate.

## Critique Categories

| Category | Patterns Detected | Action |
|----------|------------------|--------|
| `SUPPORTED` | `[Fully supported]` | Accept |
| `PARTIALLY_SUPPORTED` | `[Partially supported]` | Rewrite query |
| `INSUFFICIENT_EVIDENCE` | `[No support]` | Expand query |
| `CONTRADICTED` | "contradicts", "conflicts" | Strict rewrite |
| `HALLUCINATION_RISK` | `[Utility:1-2]` | Strict rewrite |

## Basic Usage

```python
from adaptive_selfrag.critique_guided import (
    MultiPassSelfRAG,
    MultiPassConfig,
    VectorRetriever,
    MockGenerator,
)

# Setup
retriever = VectorRetriever(passages=your_documents)
generator = MockGenerator()  # Use SelfRAGGenerator for real use

config = MultiPassConfig(
    max_passes=3,
    domain="legal",
    enable_answer_patching=True,
)

pipeline = MultiPassSelfRAG(retriever, generator, config)

# Run
result = pipeline.infer("What are GDPR Article 17 requirements?")

print(f"Answer: {result.final_answer}")
print(f"Passes: {result.num_passes}")
print(f"Refined: {result.was_refined}")
```

## Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_passes` | 3 | Maximum retrieval attempts |
| `confidence_threshold` | 0.7 | Minimum confidence to accept |
| `domain` | "general" | "general" or "legal" |
| `enable_answer_patching` | True | Merge answers from passes |
| `retrieval_top_k` | 5 | Passages per retrieval |
| `strict_mode` | False | Aggressive second-pass triggering |

## Query Rewriting Strategies

| Strategy | When Used | Example |
|----------|-----------|---------|
| Standard | Partial support | Add emphasis terms |
| Strict | Contradictions | Add domain filters, require authoritative sources |
| Expand | Insufficient evidence | Broaden with related terms |

## Legal Domain Support

```python
from adaptive_selfrag.critique_guided import (
    LegalCritiqueAnalyzer,
    LegalQueryRewriter,
)

# Detects: GDPR, HIPAA, DORA, SOX, PCI-DSS
# Extracts: Article/Section references
# Adds: Citation requirements
```

## Result Structure

```python
@dataclass
class MultiPassResult:
    original_query: str
    final_answer: str
    passes: List[PassResult]
    was_refined: bool
    improvement_score: float
    total_retrievals: int
```

## Files

| File | Description |
|------|-------------|
| `critique_signals.py` | Data structures |
| `critique_analyzer.py` | Parse critique tokens |
| `query_rewriter.py` | Query refinement |
| `multi_pass_inference.py` | Main pipeline |
| `retrieval.py` | Vector retrievers |
| `generator.py` | Generator wrappers |
