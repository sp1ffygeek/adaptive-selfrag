#!/usr/bin/env python
"""
Example: Critique-Guided Self-RAG for Regulatory Mapping

This example demonstrates how to use the critique-guided multi-pass
retrieval pipeline for legal/regulatory document mapping.

Usage:
    # First install the package (from project root):
    pip install -e .
    
    # Then run:
    python -m adaptive_selfrag.examples.critique_guided_demo

The pipeline:
1. Performs initial Self-RAG retrieval and generation
2. Analyzes critique tokens for evidence quality
3. If evidence is insufficient, rewrites the query
4. Performs second retrieval with refined query
5. Regenerates or patches the answer
"""

import json
from pathlib import Path
from loguru import logger

from adaptive_selfrag.critique_guided import (
    MultiPassSelfRAG,
    MultiPassConfig,
    VectorRetriever,
    MockGenerator,
    CritiqueCategory,
)


def create_sample_regulatory_corpus() -> list:
    """Create sample regulatory passages for demonstration."""
    return [
        # GDPR passages
        """GDPR Article 5 - Principles relating to processing of personal data:
        Personal data shall be processed lawfully, fairly and in a transparent manner 
        in relation to the data subject ('lawfulness, fairness and transparency').""",
        
        """GDPR Article 17 - Right to erasure ('right to be forgotten'):
        The data subject shall have the right to obtain from the controller the erasure 
        of personal data concerning him or her without undue delay.""",
        
        """GDPR Article 17(1)(a): The personal data are no longer necessary in relation 
        to the purposes for which they were collected or otherwise processed.""",
        
        """GDPR Article 17(3): Paragraphs 1 and 2 shall not apply to the extent that 
        processing is necessary for compliance with a legal obligation.""",
        
        """GDPR Article 6 - Lawfulness of processing:
        Processing shall be lawful only if and to the extent that at least one of the 
        following applies: the data subject has given consent...""",
        
        # HIPAA passages
        """HIPAA Security Rule § 164.308(a)(1) - Security Management Process:
        Implement policies and procedures to prevent, detect, contain, and correct 
        security violations.""",
        
        """HIPAA § 164.312(a)(1) - Access Control:
        Implement technical policies and procedures for electronic information systems 
        that maintain electronic protected health information.""",
        
        """HIPAA § 164.530(c) - Administrative Requirements - Safeguards:
        A covered entity must have in place appropriate administrative, technical, and 
        physical safeguards to protect the privacy of protected health information.""",
        
        # DORA passages
        """DORA Article 5 - ICT risk management framework:
        Financial entities shall have in place an internal governance and control 
        framework that ensures effective and prudent management of ICT risk.""",
        
        """DORA Article 6 - ICT systems, protocols and tools:
        Financial entities shall use and maintain updated ICT systems, protocols and 
        tools that are appropriate to support the performance of their activities.""",
    ]


def demo_single_query():
    """Demonstrate single query inference."""
    logger.info("=" * 60)
    logger.info("DEMO: Single Query Inference")
    logger.info("=" * 60)
    
    # Create corpus
    corpus = create_sample_regulatory_corpus()
    
    # Setup retriever with sample corpus
    retriever = VectorRetriever(passages=corpus)
    
    # Setup mock generator (replace with SelfRAGGenerator for real use)
    generator = MockGenerator(critique_sequence=[
        {'relevance': 0.6, 'support': 0.4, 'utility': 0.5},  # First pass: needs improvement
        {'relevance': 0.85, 'support': 0.8, 'utility': 0.8},  # Second pass: better
    ])
    
    # Configure for legal domain
    config = MultiPassConfig(
        max_passes=3,
        domain="legal",
        enable_answer_patching=True,
        confidence_threshold=0.7,
        retrieval_top_k=3,
    )
    
    # Create pipeline
    pipeline = MultiPassSelfRAG(
        retriever=retriever,
        generator=generator,
        config=config,
    )
    
    # Run query
    query = "What are the GDPR requirements for data deletion under Article 17?"
    
    logger.info(f"\nQuery: {query}")
    logger.info("-" * 40)
    
    result = pipeline.infer(query)
    
    # Display results
    logger.info(f"\n📊 Results:")
    logger.info(f"  Total passes: {result.num_passes}")
    logger.info(f"  Was refined: {result.was_refined}")
    logger.info(f"  Improvement score: {result.improvement_score:.3f}")
    
    logger.info(f"\n📝 Final Answer:")
    logger.info(f"  {result.final_answer[:200]}...")
    
    if result.final_critique:
        logger.info(f"\n🔍 Final Critique:")
        logger.info(f"  Category: {result.final_critique.category.value}")
        logger.info(f"  Confidence: {result.final_critique.confidence:.2f}")
    
    # Show pass history
    logger.info(f"\n📜 Pass History:")
    for pass_result in result.passes:
        logger.info(f"  Pass {pass_result.pass_number}:")
        logger.info(f"    Query: {pass_result.query[:50]}...")
        logger.info(f"    Passages retrieved: {len(pass_result.passages)}")
        if pass_result.critique:
            logger.info(f"    Critique: {pass_result.critique.category.value}")


def demo_batch_queries():
    """Demonstrate batch query processing."""
    logger.info("\n" + "=" * 60)
    logger.info("DEMO: Batch Query Processing")
    logger.info("=" * 60)
    
    corpus = create_sample_regulatory_corpus()
    retriever = VectorRetriever(passages=corpus)
    generator = MockGenerator()
    
    config = MultiPassConfig(max_passes=2, domain="legal")
    pipeline = MultiPassSelfRAG(retriever, generator, config)
    
    queries = [
        "What does GDPR Article 6 say about lawful processing?",
        "What are HIPAA security management requirements?",
        "How does DORA address ICT risk management?",
        "What are data subject rights under GDPR?",
    ]
    
    logger.info(f"\nProcessing {len(queries)} queries...")
    results = pipeline.batch_infer(queries, show_progress=True)
    
    # Summary
    logger.info("\n📊 Batch Summary:")
    refined_count = sum(1 for r in results if r.was_refined)
    avg_passes = sum(r.num_passes for r in results) / len(results)
    
    logger.info(f"  Queries processed: {len(results)}")
    logger.info(f"  Required refinement: {refined_count} ({100*refined_count/len(results):.0f}%)")
    logger.info(f"  Average passes: {avg_passes:.1f}")


def demo_critique_analysis():
    """Demonstrate critique analysis in detail."""
    logger.info("\n" + "=" * 60)
    logger.info("DEMO: Critique Analysis")
    logger.info("=" * 60)
    
    from adaptive_selfrag.critique_guided import LegalCritiqueAnalyzer
    
    analyzer = LegalCritiqueAnalyzer(strict_mode=True)
    
    # Sample Self-RAG output with critique tokens
    sample_outputs = [
        ("Full support case", 
         "Based on GDPR Article 17, data subjects have the right to erasure. "
         "[Fully supported] The retrieved passages directly support this claim."),
        
        ("Partial support case",
         "The data retention period is 7 years. [Partially supported] "
         "Some evidence found but missing specific article reference."),
        
        ("Insufficient evidence",
         "Organizations must implement security controls. "
         "Insufficient evidence - no relevant regulation found for this claim."),
        
        ("Contradiction detected",
         "Article 6 allows processing without consent. "
         "This contradicts Article 9 requirements for special category data."),
    ]
    
    for name, output in sample_outputs:
        logger.info(f"\n{name}:")
        logger.info(f"  Text: {output[:80]}...")
        
        signal = analyzer.analyze(output)
        
        logger.info(f"  Category: {signal.category.value}")
        logger.info(f"  Confidence: {signal.confidence:.2f}")
        logger.info(f"  Requires 2nd pass: {signal.requires_second_pass()}")
        logger.info(f"  Recommended action: {signal.get_recommended_action().value}")


def demo_query_rewriting():
    """Demonstrate query rewriting strategies."""
    logger.info("\n" + "=" * 60)
    logger.info("DEMO: Query Rewriting")
    logger.info("=" * 60)
    
    from adaptive_selfrag.critique_guided import (
        LegalQueryRewriter,
        CritiqueSignal,
        RetrievalDecision,
        RetrievalAction,
    )
    
    rewriter = LegalQueryRewriter()
    
    # Different rewrite scenarios
    scenarios = [
        {
            "name": "Missing citation",
            "query": "What are GDPR deletion requirements?",
            "critique": CritiqueSignal(
                category=CritiqueCategory.PARTIALLY_SUPPORTED,
                evidence_gaps=["specific article numbers", "retention period"],
            ),
            "action": RetrievalAction.REWRITE_QUERY,
        },
        {
            "name": "Contradiction resolution",
            "query": "Can data be processed without consent?",
            "critique": CritiqueSignal(
                category=CritiqueCategory.CONTRADICTED,
                contradictions=["Article 6 vs Article 9 requirements"],
            ),
            "action": RetrievalAction.STRICT_REWRITE,
        },
        {
            "name": "Expand coverage",
            "query": "What security controls are required?",
            "critique": CritiqueSignal(
                category=CritiqueCategory.INSUFFICIENT_EVIDENCE,
                missing_aspects=["technical measures", "organizational measures"],
            ),
            "action": RetrievalAction.EXPAND_QUERY,
        },
    ]
    
    for scenario in scenarios:
        logger.info(f"\n{scenario['name']}:")
        logger.info(f"  Original: {scenario['query']}")
        
        decision = RetrievalDecision(
            action=scenario['action'],
            critique=scenario['critique'],
            emphasis_terms=scenario['critique'].evidence_gaps[:2],
            domain_filters=["GDPR"] if "GDPR" in scenario['query'] else [],
        )
        
        refined = rewriter.rewrite(
            original_query=scenario['query'],
            decision=decision,
            passages=[],
            answer="",
        )
        
        logger.info(f"  Refined: {refined}")


def main():
    """Run all demos."""
    logger.info("🚀 Critique-Guided Self-RAG Demonstration")
    logger.info("=" * 60)
    
    # Run demos
    demo_critique_analysis()
    demo_query_rewriting()
    demo_single_query()
    demo_batch_queries()
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ All demos completed!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
