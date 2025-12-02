"""
Multi-Pass Critique-Guided Self-RAG Inference.

Orchestrates the complete pipeline:
1. Initial Self-RAG pass with retrieval and generation
2. Critique analysis to detect evidence issues
3. Query rewriting based on critique
4. Second retrieval pass with refined query
5. Answer regeneration or patching
"""

import time
from typing import Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass
from loguru import logger

from adaptive_selfrag.critique_guided.critique_signals import (
    CritiqueSignal,
    CritiqueCategory,
    RetrievalAction,
    RetrievalDecision,
    PassResult,
    MultiPassResult,
)
from adaptive_selfrag.critique_guided.critique_analyzer import (
    CritiqueAnalyzer,
    LegalCritiqueAnalyzer,
)
from adaptive_selfrag.critique_guided.query_rewriter import (
    QueryRewriter,
    RuleBasedQueryRewriter,
    HybridQueryRewriter,
    LegalQueryRewriter,
)


@dataclass
class MultiPassConfig:
    """Configuration for multi-pass inference."""
    
    max_passes: int = 3
    confidence_threshold: float = 0.7
    improvement_threshold: float = 0.05
    strict_mode: bool = False
    use_llm_rewriter: bool = False
    enable_answer_patching: bool = True
    retrieval_top_k: int = 5
    domain: str = "general"  # "general" or "legal"


class MultiPassSelfRAG:
    """
    Multi-pass Self-RAG with critique-guided retrieval.
    
    Extends Self-RAG to use critique tokens for adaptive retrieval:
    - Analyzes critique after initial generation
    - Rewrites query if evidence is insufficient
    - Performs second retrieval and regeneration
    - Optionally patches answer instead of full regeneration
    """
    
    def __init__(
        self,
        retriever: Callable[[str, int], Tuple[List[str], List[float]]],
        generator: Callable[[str, List[str]], Tuple[str, Dict[str, float]]],
        config: Optional[MultiPassConfig] = None,
        llm_client: Optional[object] = None,
    ):
        """
        Initialize multi-pass Self-RAG.
        
        Args:
            retriever: Function that takes (query, top_k) and returns (passages, scores)
            generator: Function that takes (query, passages) and returns (answer, critique_scores)
            config: Configuration options
            llm_client: Optional LLM client for query rewriting
        """
        self.config = config or MultiPassConfig()
        self.retriever = retriever
        self.generator = generator
        
        # Initialize analyzer based on domain
        if self.config.domain == "legal":
            self.analyzer = LegalCritiqueAnalyzer(
                confidence_threshold=self.config.confidence_threshold,
                strict_mode=self.config.strict_mode,
            )
            self.rewriter = LegalQueryRewriter()
        else:
            self.analyzer = CritiqueAnalyzer(
                confidence_threshold=self.config.confidence_threshold,
                strict_mode=self.config.strict_mode,
            )
            if self.config.use_llm_rewriter and llm_client:
                self.rewriter = HybridQueryRewriter(llm_client)
            else:
                self.rewriter = RuleBasedQueryRewriter()
        
        logger.info(f"MultiPassSelfRAG initialized")
        logger.info(f"  Max passes: {self.config.max_passes}")
        logger.info(f"  Domain: {self.config.domain}")
        logger.info(f"  Answer patching: {self.config.enable_answer_patching}")
    
    def infer(self, query: str) -> MultiPassResult:
        """
        Run multi-pass inference on a query.
        
        Args:
            query: User query
            
        Returns:
            MultiPassResult with final answer and pass history
        """
        logger.info(f"Starting multi-pass inference for: {query[:50]}...")
        start_time = time.time()
        
        passes: List[PassResult] = []
        current_query = query
        total_retrievals = 0
        
        for pass_num in range(1, self.config.max_passes + 1):
            logger.info(f"=== Pass {pass_num} ===")
            
            # Retrieval
            passages, scores = self.retriever(current_query, self.config.retrieval_top_k)
            total_retrievals += 1
            
            logger.debug(f"Retrieved {len(passages)} passages")
            
            # Generation
            answer, critique_scores = self.generator(current_query, passages)
            
            # Analyze critique
            critique = self.analyzer.analyze(answer, critique_scores)
            
            # Record this pass
            pass_result = PassResult(
                query=current_query,
                passages=passages,
                answer=answer,
                critique=critique,
                pass_number=pass_num,
                retrieval_scores=scores,
            )
            passes.append(pass_result)
            
            # Check if we should stop
            if not critique.requires_second_pass():
                logger.info(f"Critique indicates sufficient support, stopping")
                break
            
            if pass_num >= self.config.max_passes:
                logger.info(f"Reached max passes ({self.config.max_passes})")
                break
            
            # Decide on action
            decision = self.analyzer.decide(critique, current_query, passages)
            
            if not decision.should_retrieve_again:
                logger.info(f"Decision: {decision.action.value}, stopping")
                break
            
            # Rewrite query for next pass
            current_query = self.rewriter.rewrite(
                original_query=query,  # Always start from original
                decision=decision,
                passages=passages,
                answer=answer,
            )
            
            logger.info(f"Refined query for pass {pass_num + 1}")
        
        # Determine final answer
        final_answer = self._select_final_answer(passes, query)
        was_refined = len(passes) > 1
        
        # Calculate improvement
        improvement_score = 0.0
        if was_refined and len(passes) >= 2:
            improvement_score = self._calculate_improvement(passes)
        
        elapsed = time.time() - start_time
        logger.success(f"Multi-pass inference complete in {elapsed:.2f}s")
        logger.info(f"  Passes: {len(passes)}, Retrievals: {total_retrievals}")
        logger.info(f"  Refined: {was_refined}, Improvement: {improvement_score:.3f}")
        
        return MultiPassResult(
            original_query=query,
            final_answer=final_answer,
            passes=passes,
            was_refined=was_refined,
            improvement_score=improvement_score,
            total_retrievals=total_retrievals,
        )
    
    def _select_final_answer(
        self,
        passes: List[PassResult],
        original_query: str
    ) -> str:
        """Select the best final answer from all passes."""
        
        if not passes:
            return "Unable to generate answer."
        
        if len(passes) == 1:
            return passes[0].answer
        
        # If answer patching is enabled and we have multiple passes
        if self.config.enable_answer_patching:
            return self._patch_answer(passes, original_query)
        
        # Otherwise, find the pass with best critique
        best_pass = max(
            passes,
            key=lambda p: p.critique.confidence if p.critique else 0.0
        )
        return best_pass.answer
    
    def _patch_answer(
        self,
        passes: List[PassResult],
        original_query: str
    ) -> str:
        """
        Patch the answer using information from all passes.
        
        Combines the best parts from each pass:
        - Main explanation from first supported pass
        - Citations from pass with best evidence
        - Additional context from later passes
        """
        if len(passes) < 2:
            return passes[0].answer if passes else ""
        
        first_answer = passes[0].answer
        last_answer = passes[-1].answer
        
        # Simple patching: use last answer if it's better supported
        first_critique = passes[0].critique
        last_critique = passes[-1].critique
        
        if last_critique and first_critique:
            # Prefer the answer with better support
            if last_critique.category in {
                CritiqueCategory.SUPPORTED,
                CritiqueCategory.PARTIALLY_SUPPORTED
            } and first_critique.category in {
                CritiqueCategory.INSUFFICIENT_EVIDENCE,
                CritiqueCategory.CONTRADICTED,
                CritiqueCategory.HALLUCINATION_RISK,
            }:
                return last_answer
        
        # If both are similar quality, merge citations
        # (Simple approach: append new citations from later passes)
        if self._has_citations(last_answer) and not self._has_citations(first_answer):
            citations = self._extract_citations(last_answer)
            if citations:
                return first_answer + "\n\nAdditional References:\n" + "\n".join(citations)
        
        # Default to last pass answer
        return last_answer
    
    def _has_citations(self, text: str) -> bool:
        """Check if text contains citations."""
        import re
        citation_patterns = [
            r'Article \d+',
            r'Section \d+',
            r'§\s*\d+',
            r'\[\d+\]',
            r'\(.*?\d{4}\)',
        ]
        return any(re.search(p, text) for p in citation_patterns)
    
    def _extract_citations(self, text: str) -> List[str]:
        """Extract citation strings from text."""
        import re
        citations = []
        
        patterns = [
            r'(Article \d+(?:\.\d+)?(?:\([a-z]\))?)',
            r'(Section \d+(?:\.\d+)?)',
            r'(§\s*\d+(?:\.\d+)?)',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            citations.extend(matches)
        
        return list(set(citations))
    
    def _calculate_improvement(self, passes: List[PassResult]) -> float:
        """Calculate improvement score between first and last pass."""
        
        if len(passes) < 2:
            return 0.0
        
        first = passes[0]
        last = passes[-1]
        
        # Compare critique confidence
        first_conf = first.critique.confidence if first.critique else 0.5
        last_conf = last.critique.confidence if last.critique else 0.5
        
        # Compare support levels
        support_scores = {
            CritiqueCategory.SUPPORTED: 1.0,
            CritiqueCategory.PARTIALLY_SUPPORTED: 0.6,
            CritiqueCategory.INSUFFICIENT_EVIDENCE: 0.2,
            CritiqueCategory.CONTRADICTED: 0.0,
            CritiqueCategory.HALLUCINATION_RISK: 0.1,
            CritiqueCategory.NO_RETRIEVAL_NEEDED: 0.8,
            CritiqueCategory.UNKNOWN: 0.3,
        }
        
        first_support = support_scores.get(
            first.critique.category if first.critique else CritiqueCategory.UNKNOWN,
            0.3
        )
        last_support = support_scores.get(
            last.critique.category if last.critique else CritiqueCategory.UNKNOWN,
            0.3
        )
        
        # Weighted improvement
        improvement = 0.5 * (last_conf - first_conf) + 0.5 * (last_support - first_support)
        
        return max(0.0, improvement)
    
    def batch_infer(
        self,
        queries: List[str],
        show_progress: bool = True
    ) -> List[MultiPassResult]:
        """Run inference on multiple queries."""
        
        results = []
        total = len(queries)
        
        for i, query in enumerate(queries):
            if show_progress:
                logger.info(f"Processing query {i+1}/{total}")
            
            result = self.infer(query)
            results.append(result)
        
        # Log summary statistics
        refined_count = sum(1 for r in results if r.was_refined)
        avg_passes = sum(r.num_passes for r in results) / len(results)
        avg_improvement = sum(r.improvement_score for r in results if r.was_refined) / max(refined_count, 1)
        
        logger.info(f"Batch inference complete:")
        logger.info(f"  Total queries: {total}")
        logger.info(f"  Refined: {refined_count} ({100*refined_count/total:.1f}%)")
        logger.info(f"  Avg passes: {avg_passes:.2f}")
        logger.info(f"  Avg improvement (when refined): {avg_improvement:.3f}")
        
        return results


class MockRetriever:
    """Mock retriever for testing."""
    
    def __init__(self, passages_db: Optional[Dict[str, List[str]]] = None):
        self.passages_db = passages_db or {}
        self.call_count = 0
    
    def __call__(
        self,
        query: str,
        top_k: int = 5
    ) -> Tuple[List[str], List[float]]:
        self.call_count += 1
        
        # Return from DB if available
        if query in self.passages_db:
            passages = self.passages_db[query][:top_k]
            scores = [1.0 - 0.1*i for i in range(len(passages))]
            return passages, scores
        
        # Generate mock passages
        passages = [
            f"Mock passage {i+1} for query: {query[:30]}..." 
            for i in range(top_k)
        ]
        scores = [1.0 - 0.1*i for i in range(top_k)]
        
        return passages, scores


class MockGenerator:
    """Mock generator for testing."""
    
    def __init__(
        self,
        critique_sequence: Optional[List[CritiqueCategory]] = None
    ):
        self.critique_sequence = critique_sequence or [
            CritiqueCategory.PARTIALLY_SUPPORTED,
            CritiqueCategory.SUPPORTED,
        ]
        self.call_count = 0
    
    def __call__(
        self,
        query: str,
        passages: List[str]
    ) -> Tuple[str, Dict[str, float]]:
        idx = min(self.call_count, len(self.critique_sequence) - 1)
        critique_cat = self.critique_sequence[idx]
        self.call_count += 1
        
        # Generate mock answer
        answer = f"Based on the provided context, {query}. "
        answer += f"This is supported by passages indicating..."
        
        # Generate critique scores based on category
        if critique_cat == CritiqueCategory.SUPPORTED:
            scores = {'relevance': 0.9, 'support': 0.85, 'utility': 0.8}
        elif critique_cat == CritiqueCategory.PARTIALLY_SUPPORTED:
            scores = {'relevance': 0.7, 'support': 0.5, 'utility': 0.6}
        elif critique_cat == CritiqueCategory.INSUFFICIENT_EVIDENCE:
            scores = {'relevance': 0.4, 'support': 0.2, 'utility': 0.4}
        else:
            scores = {'relevance': 0.5, 'support': 0.5, 'utility': 0.5}
        
        return answer, scores


def create_multipass_selfrag(
    retriever: Callable,
    generator: Callable,
    domain: str = "general",
    max_passes: int = 3,
    llm_client: Optional[object] = None,
) -> MultiPassSelfRAG:
    """
    Factory function to create MultiPassSelfRAG with common configurations.
    
    Args:
        retriever: Retrieval function
        generator: Generation function
        domain: "general" or "legal"
        max_passes: Maximum retrieval passes
        llm_client: Optional LLM for query rewriting
        
    Returns:
        Configured MultiPassSelfRAG instance
    """
    config = MultiPassConfig(
        max_passes=max_passes,
        domain=domain,
        use_llm_rewriter=llm_client is not None,
        enable_answer_patching=True,
    )
    
    return MultiPassSelfRAG(
        retriever=retriever,
        generator=generator,
        config=config,
        llm_client=llm_client,
    )
