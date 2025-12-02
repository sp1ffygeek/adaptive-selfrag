"""
Critique-Guided Self-RAG Module.

This module extends Self-RAG with critique-guided second-pass retrieval:

1. **Critique Analysis**: Parse Self-RAG's reflection tokens to detect evidence issues
2. **Query Rewriting**: Refine queries based on critique signals
3. **Multi-Pass Retrieval**: Perform adaptive retrieval for better evidence
4. **Answer Patching**: Regenerate or patch answers with improved context

Key Components:
- CritiqueAnalyzer: Parses critique tokens and decides on retrieval actions
- QueryRewriter: Generates refined queries based on critique feedback
- MultiPassSelfRAG: Complete inference pipeline with critique-guided retrieval
- VectorRetriever: Sentence transformer-based retrieval
- SelfRAGGenerator: Self-RAG model wrapper

Example Usage:
    ```python
    from adaptive_selfrag.critique_guided import (
        MultiPassSelfRAG,
        MultiPassConfig,
        VectorRetriever,
        SelfRAGGenerator,
    )
    
    # Setup components
    retriever = VectorRetriever(passages=my_passages)
    generator = SelfRAGGenerator()
    
    # Configure multi-pass inference
    config = MultiPassConfig(
        max_passes=3,
        domain="legal",
        enable_answer_patching=True,
    )
    
    # Create pipeline
    pipeline = MultiPassSelfRAG(
        retriever=retriever,
        generator=generator,
        config=config,
    )
    
    # Run inference
    result = pipeline.infer("What are the GDPR requirements for data retention?")
    
    print(f"Final answer: {result.final_answer}")
    print(f"Passes: {result.num_passes}")
    print(f"Was refined: {result.was_refined}")
    ```

For Legal/Regulatory Domain:
    ```python
    from adaptive_selfrag.critique_guided import (
        MultiPassSelfRAG,
        MultiPassConfig,
        LegalCritiqueAnalyzer,
        LegalQueryRewriter,
    )
    
    config = MultiPassConfig(domain="legal", max_passes=3)
    pipeline = MultiPassSelfRAG(retriever, generator, config)
    ```
"""

# Data structures
from adaptive_selfrag.critique_guided.critique_signals import (
    CritiqueCategory,
    CritiqueSignal,
    RetrievalAction,
    RetrievalDecision,
    PassResult,
    MultiPassResult,
)

# Critique analysis
from adaptive_selfrag.critique_guided.critique_analyzer import (
    CritiqueAnalyzer,
    LegalCritiqueAnalyzer,
)

# Query rewriting
from adaptive_selfrag.critique_guided.query_rewriter import (
    QueryRewriter,
    RuleBasedQueryRewriter,
    LLMQueryRewriter,
    HybridQueryRewriter,
    LegalQueryRewriter,
)

# Multi-pass inference
from adaptive_selfrag.critique_guided.multi_pass_inference import (
    MultiPassConfig,
    MultiPassSelfRAG,
    create_multipass_selfrag,
    MockRetriever,
    MockGenerator,
)

# Retrieval
from adaptive_selfrag.critique_guided.retrieval import (
    VectorRetriever,
    HybridRetriever,
    FilteredRetriever,
)

# Generation
from adaptive_selfrag.critique_guided.generator import (
    BaseGenerator,
    SelfRAGGenerator,
    LocalLLMGenerator,
    APIGenerator,
)

__all__ = [
    # Data structures
    "CritiqueCategory",
    "CritiqueSignal",
    "RetrievalAction",
    "RetrievalDecision",
    "PassResult",
    "MultiPassResult",
    # Analysis
    "CritiqueAnalyzer",
    "LegalCritiqueAnalyzer",
    # Query rewriting
    "QueryRewriter",
    "RuleBasedQueryRewriter",
    "LLMQueryRewriter",
    "HybridQueryRewriter",
    "LegalQueryRewriter",
    # Multi-pass
    "MultiPassConfig",
    "MultiPassSelfRAG",
    "create_multipass_selfrag",
    # Retrieval
    "VectorRetriever",
    "HybridRetriever",
    "FilteredRetriever",
    # Generation
    "BaseGenerator",
    "SelfRAGGenerator",
    "LocalLLMGenerator",
    "APIGenerator",
    # Testing
    "MockRetriever",
    "MockGenerator",
]
