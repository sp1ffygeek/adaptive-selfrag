"""
Tests for critique-guided multi-pass Self-RAG.
"""

import pytest
from typing import Dict, List, Tuple

from adaptive_selfrag.critique_guided import (
    CritiqueCategory,
    CritiqueSignal,
    RetrievalAction,
    RetrievalDecision,
    PassResult,
    MultiPassResult,
    CritiqueAnalyzer,
    LegalCritiqueAnalyzer,
    RuleBasedQueryRewriter,
    LegalQueryRewriter,
    MultiPassConfig,
    MultiPassSelfRAG,
    MockRetriever,
    MockGenerator,
)


class TestCritiqueSignals:
    """Test critique signal data structures."""
    
    def test_critique_signal_creation(self):
        """Test creating a critique signal."""
        signal = CritiqueSignal(
            category=CritiqueCategory.PARTIALLY_SUPPORTED,
            confidence=0.7,
            evidence_gaps=["missing citation"],
        )
        
        assert signal.category == CritiqueCategory.PARTIALLY_SUPPORTED
        assert signal.confidence == 0.7
        assert "missing citation" in signal.evidence_gaps
    
    def test_requires_second_pass(self):
        """Test second pass requirement detection."""
        # Should require second pass
        partial = CritiqueSignal(category=CritiqueCategory.PARTIALLY_SUPPORTED)
        assert partial.requires_second_pass()
        
        insufficient = CritiqueSignal(category=CritiqueCategory.INSUFFICIENT_EVIDENCE)
        assert insufficient.requires_second_pass()
        
        # Should not require second pass
        supported = CritiqueSignal(category=CritiqueCategory.SUPPORTED)
        assert not supported.requires_second_pass()
        
        no_retrieval = CritiqueSignal(category=CritiqueCategory.NO_RETRIEVAL_NEEDED)
        assert not no_retrieval.requires_second_pass()
    
    def test_recommended_actions(self):
        """Test action recommendations."""
        supported = CritiqueSignal(category=CritiqueCategory.SUPPORTED)
        assert supported.get_recommended_action() == RetrievalAction.ACCEPT
        
        contradicted = CritiqueSignal(category=CritiqueCategory.CONTRADICTED)
        assert contradicted.get_recommended_action() == RetrievalAction.STRICT_REWRITE
        
        insufficient = CritiqueSignal(category=CritiqueCategory.INSUFFICIENT_EVIDENCE)
        assert insufficient.get_recommended_action() == RetrievalAction.EXPAND_QUERY


class TestCritiqueAnalyzer:
    """Test critique analyzer."""
    
    def test_analyzer_initialization(self):
        """Test analyzer initialization."""
        analyzer = CritiqueAnalyzer()
        assert analyzer is not None
        assert analyzer.confidence_threshold == 0.6
    
    def test_analyze_supported(self):
        """Test analyzing fully supported text."""
        analyzer = CritiqueAnalyzer()
        
        text = "The answer is well-supported. [Fully supported] Evidence directly supports the claim."
        signal = analyzer.analyze(text)
        
        assert signal.category == CritiqueCategory.SUPPORTED
    
    def test_analyze_partial_support(self):
        """Test analyzing partially supported text."""
        analyzer = CritiqueAnalyzer()
        
        text = "Some evidence found. [Partially supported] Needs additional information."
        signal = analyzer.analyze(text)
        
        assert signal.category == CritiqueCategory.PARTIALLY_SUPPORTED
    
    def test_analyze_insufficient(self):
        """Test analyzing insufficient evidence."""
        analyzer = CritiqueAnalyzer()
        
        text = "Cannot find support for this claim. Insufficient evidence."
        signal = analyzer.analyze(text)
        
        assert signal.category == CritiqueCategory.INSUFFICIENT_EVIDENCE
    
    def test_analyze_from_scores(self):
        """Test analyzing from pre-computed scores."""
        analyzer = CritiqueAnalyzer()
        
        # High scores = supported
        high_scores = {'relevance': 0.9, 'support': 0.85, 'utility': 0.8}
        signal = analyzer.analyze("", high_scores)
        assert signal.category == CritiqueCategory.SUPPORTED
        
        # Low scores = insufficient
        low_scores = {'relevance': 0.3, 'support': 0.2, 'utility': 0.4}
        signal = analyzer.analyze("", low_scores)
        assert signal.category == CritiqueCategory.INSUFFICIENT_EVIDENCE
    
    def test_decide_action(self):
        """Test decision making."""
        analyzer = CritiqueAnalyzer()
        
        # Partial support should trigger rewrite
        critique = CritiqueSignal(
            category=CritiqueCategory.PARTIALLY_SUPPORTED,
            evidence_gaps=["missing regulation reference"],
        )
        
        decision = analyzer.decide(critique, "test query", ["passage 1"])
        
        assert decision.should_retrieve_again
        assert len(decision.rewrite_instructions) > 0


class TestLegalCritiqueAnalyzer:
    """Test legal domain critique analyzer."""
    
    def test_legal_gap_extraction(self):
        """Test legal-specific gap extraction."""
        analyzer = LegalCritiqueAnalyzer()
        
        text = "Missing citation to GDPR Article 5. Does not cite regulation section."
        signal = analyzer.analyze(text)
        
        assert len(signal.evidence_gaps) > 0 or signal.category != CritiqueCategory.SUPPORTED


class TestQueryRewriter:
    """Test query rewriter."""
    
    def test_rule_based_rewrite(self):
        """Test rule-based query rewriting."""
        rewriter = RuleBasedQueryRewriter()
        
        critique = CritiqueSignal(
            category=CritiqueCategory.PARTIALLY_SUPPORTED,
            evidence_gaps=["specific article numbers"],
        )
        
        decision = RetrievalDecision(
            action=RetrievalAction.REWRITE_QUERY,
            critique=critique,
            emphasis_terms=["GDPR", "Article 17"],
        )
        
        refined = rewriter.rewrite(
            original_query="What are GDPR deletion rights?",
            decision=decision,
            passages=["Some context about GDPR"],
            answer="The right to erasure allows...",
        )
        
        assert len(refined) > len("What are GDPR deletion rights?")
        assert "GDPR" in refined or "Article" in refined
    
    def test_strict_rewrite(self):
        """Test strict rewrite for contradictions."""
        rewriter = RuleBasedQueryRewriter()
        
        critique = CritiqueSignal(
            category=CritiqueCategory.CONTRADICTED,
            contradictions=["Article 6 vs Article 9"],
        )
        
        decision = RetrievalDecision(
            action=RetrievalAction.STRICT_REWRITE,
            critique=critique,
            domain_filters=["GDPR"],
        )
        
        refined = rewriter.rewrite(
            original_query="What is the legal basis?",
            decision=decision,
            passages=[],
            answer="",
        )
        
        assert "authoritative" in refined.lower() or "source" in refined.lower()


class TestLegalQueryRewriter:
    """Test legal domain query rewriter."""
    
    def test_framework_detection(self):
        """Test regulatory framework detection."""
        rewriter = LegalQueryRewriter()
        
        critique = CritiqueSignal(category=CritiqueCategory.PARTIALLY_SUPPORTED)
        decision = RetrievalDecision(
            action=RetrievalAction.REWRITE_QUERY,
            critique=critique,
        )
        
        refined = rewriter.rewrite(
            original_query="What does HIPAA say about PHI?",
            decision=decision,
            passages=[],
            answer="",
        )
        
        # Should detect HIPAA framework
        assert "HIPAA" in refined


class TestMultiPassSelfRAG:
    """Test multi-pass inference pipeline."""
    
    def test_single_pass_supported(self):
        """Test single pass when first answer is supported."""
        # Mock that returns supported immediately
        retriever = MockRetriever()
        generator = MockGenerator(critique_sequence=[
            {'relevance': 0.9, 'support': 0.9, 'utility': 0.9}
        ])
        
        config = MultiPassConfig(max_passes=3)
        pipeline = MultiPassSelfRAG(retriever, generator, config)
        
        result = pipeline.infer("What is machine learning?")
        
        assert result.num_passes == 1
        assert not result.was_refined
    
    def test_multi_pass_refinement(self):
        """Test multiple passes when refinement is needed."""
        retriever = MockRetriever()
        generator = MockGenerator(critique_sequence=[
            {'relevance': 0.5, 'support': 0.3, 'utility': 0.4},  # Insufficient
            {'relevance': 0.8, 'support': 0.7, 'utility': 0.8},  # Better
        ])
        
        config = MultiPassConfig(max_passes=3)
        pipeline = MultiPassSelfRAG(retriever, generator, config)
        
        result = pipeline.infer("Complex legal query")
        
        assert result.num_passes >= 2
        assert result.was_refined
    
    def test_max_passes_limit(self):
        """Test that max passes is respected."""
        retriever = MockRetriever()
        # Always returns insufficient
        generator = MockGenerator(critique_sequence=[
            {'relevance': 0.3, 'support': 0.2, 'utility': 0.3},
            {'relevance': 0.3, 'support': 0.2, 'utility': 0.3},
            {'relevance': 0.3, 'support': 0.2, 'utility': 0.3},
            {'relevance': 0.3, 'support': 0.2, 'utility': 0.3},
        ])
        
        config = MultiPassConfig(max_passes=2)
        pipeline = MultiPassSelfRAG(retriever, generator, config)
        
        result = pipeline.infer("Difficult query")
        
        assert result.num_passes <= 2
    
    def test_legal_domain_config(self):
        """Test legal domain configuration."""
        retriever = MockRetriever()
        generator = MockGenerator()
        
        config = MultiPassConfig(domain="legal", max_passes=3)
        pipeline = MultiPassSelfRAG(retriever, generator, config)
        
        # Should use legal analyzer
        assert isinstance(pipeline.analyzer, LegalCritiqueAnalyzer)
    
    def test_batch_inference(self):
        """Test batch inference."""
        retriever = MockRetriever()
        generator = MockGenerator()
        
        config = MultiPassConfig(max_passes=2)
        pipeline = MultiPassSelfRAG(retriever, generator, config)
        
        queries = [
            "Query 1",
            "Query 2",
            "Query 3",
        ]
        
        results = pipeline.batch_infer(queries, show_progress=False)
        
        assert len(results) == 3
        for result in results:
            assert isinstance(result, MultiPassResult)


class TestMultiPassResult:
    """Test multi-pass result structure."""
    
    def test_get_all_passages(self):
        """Test aggregating passages from all passes."""
        result = MultiPassResult(
            original_query="test",
            final_answer="answer",
            passes=[
                PassResult(query="q1", passages=["p1", "p2"], answer="a1"),
                PassResult(query="q2", passages=["p2", "p3"], answer="a2"),
            ],
        )
        
        all_passages = result.get_all_passages()
        
        # Should deduplicate
        assert len(all_passages) == 3
        assert "p1" in all_passages
        assert "p2" in all_passages
        assert "p3" in all_passages


class TestIntegration:
    """Integration tests for the full pipeline."""
    
    def test_full_pipeline_mock(self):
        """Test full pipeline with mock components."""
        # Setup
        passages_db = {
            "What is GDPR Article 17?": [
                "Article 17 GDPR - Right to erasure ('right to be forgotten')...",
                "The data subject has the right to obtain from the controller...",
            ]
        }
        
        retriever = MockRetriever(passages_db)
        generator = MockGenerator(critique_sequence=[
            {'relevance': 0.6, 'support': 0.5, 'utility': 0.6},
            {'relevance': 0.85, 'support': 0.8, 'utility': 0.8},
        ])
        
        config = MultiPassConfig(
            max_passes=3,
            domain="legal",
            enable_answer_patching=True,
        )
        
        pipeline = MultiPassSelfRAG(retriever, generator, config)
        
        # Run inference
        result = pipeline.infer("What is GDPR Article 17?")
        
        # Verify
        assert result.original_query == "What is GDPR Article 17?"
        assert result.final_answer is not None
        assert len(result.final_answer) > 0
        assert result.num_passes >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
