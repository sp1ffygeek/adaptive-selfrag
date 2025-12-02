# Adaptive Self-RAG Documentation

Welcome to the Adaptive Self-RAG documentation. This project extends the Self-RAG framework with two key contributions for improved retrieval-augmented generation.

## What is Self-RAG?

Self-RAG (Self-Reflective Retrieval-Augmented Generation) is a framework that trains a language model to:

1. **Decide when to retrieve**: Generate `[Retrieval]` or `[No Retrieval]` tokens
2. **Assess relevance**: Generate `[Relevant]` or `[Irrelevant]` for retrieved passages
3. **Check support**: Generate `[Fully supported]`, `[Partially supported]`, or `[No support]`
4. **Rate utility**: Generate `[Utility:1-5]` scores for answer quality

## Our Extensions

### Contribution 1: Dynamic Weight Prediction

**Problem**: Self-RAG uses fixed weights to combine critique scores, but optimal weights vary by query type.

**Solution**: Train a neural network to predict optimal weights from query features.

```
Query → Feature Extraction → Neural Network → Optimal Weights
         (396 dimensions)     [256,128,64]    (w_rel, w_sup, w_use)
```

[Learn more about Dynamic Weight Prediction →](dynamic-weight.md)

### Contribution 2: Critique-Guided Multi-Pass Retrieval

**Problem**: Self-RAG performs single-pass retrieval even when critique indicates insufficient evidence.

**Solution**: Analyze critique tokens and trigger query rewriting + second retrieval when needed.

```
Query → Pass 1 → Critique Analysis → Decision
                        ↓
         [If insufficient evidence]
                        ↓
         Query Rewrite → Pass 2 → Final Answer
```

[Learn more about Critique-Guided Retrieval →](critique-guided.md)

## When to Use Each

| Use Case | Recommended Approach |
|----------|---------------------|
| General QA with diverse queries | Dynamic Weight Prediction |
| Legal/regulatory document mapping | Critique-Guided + Legal Domain |
| High-stakes factual queries | Both (weights + multi-pass) |
| Simple factual lookups | Base Self-RAG sufficient |

## Quick Navigation

<div class="grid cards" markdown>

-   :material-scale-balance: **Dynamic Weights**

    ---

    Automatically tune retrieval weights per query

    [:octicons-arrow-right-24: Getting started](dynamic-weight.md)

-   :material-refresh: **Multi-Pass Retrieval**

    ---

    Critique-guided second-pass for better evidence

    [:octicons-arrow-right-24: Learn more](critique-guided.md)

-   :material-rocket-launch: **Quick Start**

    ---

    Installation and basic usage

    [:octicons-arrow-right-24: Get started](getting-started.md)

-   :material-api: **API Reference**

    ---

    Complete API documentation

    [:octicons-arrow-right-24: Reference](api-reference.md)

</div>

## Project Status

| Component | Status |
|-----------|--------|
| Dynamic Weight Prediction | ✅ Complete |
| Critique-Guided Retrieval | ✅ Complete |
| Legal Domain Analyzers | ✅ Complete |
| Real Self-RAG Integration | 🔄 Requires GPU |
| Training Pipeline | ✅ Complete |

## Requirements

- Python 3.9+
- PyTorch 2.0+
- sentence-transformers (for feature extraction)
- transformers (for Self-RAG model)

For GPU-accelerated Self-RAG inference, CUDA and additional dependencies are required.
