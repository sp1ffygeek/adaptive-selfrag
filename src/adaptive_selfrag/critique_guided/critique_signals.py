"""
Critique signal data structures.

Defines the taxonomy of critique signals and decision rules for
triggering second-pass retrieval.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class CritiqueCategory(Enum):
    """Categories of critique signals from Self-RAG."""
    
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CONTRADICTED = "contradicted"
    HALLUCINATION_RISK = "hallucination_risk"
    NO_RETRIEVAL_NEEDED = "no_retrieval_needed"
    UNKNOWN = "unknown"


class RetrievalAction(Enum):
    """Actions to take based on critique analysis."""
    
    ACCEPT = "accept"                    # Answer is good, no second pass
    REWRITE_QUERY = "rewrite_query"      # Refine query and retrieve again
    STRICT_REWRITE = "strict_rewrite"    # Rewrite with stricter domain filters
    EXPAND_QUERY = "expand_query"        # Broaden query for more coverage
    REJECT = "reject"                    # Cannot produce reliable answer


@dataclass
class CritiqueSignal:
    """
    Parsed critique signal from Self-RAG output.
    
    Attributes:
        category: The critique category
        confidence: Model's confidence in this critique (0-1)
        evidence_gaps: Specific gaps identified in evidence
        contradictions: Specific contradictions found
        raw_text: Original critique text from model
    """
    category: CritiqueCategory
    confidence: float = 0.5
    evidence_gaps: List[str] = field(default_factory=list)
    contradictions: List[str] = field(default_factory=list)
    missing_aspects: List[str] = field(default_factory=list)
    raw_text: str = ""
    
    def requires_second_pass(self) -> bool:
        """Check if this critique requires a second retrieval pass."""
        return self.category in {
            CritiqueCategory.PARTIALLY_SUPPORTED,
            CritiqueCategory.INSUFFICIENT_EVIDENCE,
            CritiqueCategory.CONTRADICTED,
            CritiqueCategory.HALLUCINATION_RISK,
        }
    
    def get_recommended_action(self) -> RetrievalAction:
        """Get recommended action based on critique category."""
        action_map = {
            CritiqueCategory.SUPPORTED: RetrievalAction.ACCEPT,
            CritiqueCategory.PARTIALLY_SUPPORTED: RetrievalAction.REWRITE_QUERY,
            CritiqueCategory.INSUFFICIENT_EVIDENCE: RetrievalAction.EXPAND_QUERY,
            CritiqueCategory.CONTRADICTED: RetrievalAction.STRICT_REWRITE,
            CritiqueCategory.HALLUCINATION_RISK: RetrievalAction.STRICT_REWRITE,
            CritiqueCategory.NO_RETRIEVAL_NEEDED: RetrievalAction.ACCEPT,
            CritiqueCategory.UNKNOWN: RetrievalAction.REWRITE_QUERY,
        }
        return action_map.get(self.category, RetrievalAction.REWRITE_QUERY)


@dataclass
class RetrievalDecision:
    """
    Decision output from critique analysis.
    
    Contains the action to take and parameters for query rewriting.
    """
    action: RetrievalAction
    critique: CritiqueSignal
    rewrite_instructions: List[str] = field(default_factory=list)
    domain_filters: List[str] = field(default_factory=list)
    exclude_terms: List[str] = field(default_factory=list)
    emphasis_terms: List[str] = field(default_factory=list)
    
    @property
    def should_retrieve_again(self) -> bool:
        """Whether a second retrieval pass should be performed."""
        return self.action in {
            RetrievalAction.REWRITE_QUERY,
            RetrievalAction.STRICT_REWRITE,
            RetrievalAction.EXPAND_QUERY,
        }


@dataclass 
class PassResult:
    """
    Result from a single retrieval pass.
    
    Attributes:
        query: The query used for this pass
        passages: Retrieved passages
        answer: Generated answer
        critique: Critique signal for this answer
        pass_number: Which pass this is (1, 2, etc.)
    """
    query: str
    passages: List[str]
    answer: str
    critique: Optional[CritiqueSignal] = None
    pass_number: int = 1
    retrieval_scores: List[float] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for logging/serialization."""
        return {
            "query": self.query,
            "num_passages": len(self.passages),
            "answer_length": len(self.answer),
            "critique_category": self.critique.category.value if self.critique else None,
            "pass_number": self.pass_number,
        }


@dataclass
class MultiPassResult:
    """
    Complete result from multi-pass critique-guided retrieval.
    
    Attributes:
        original_query: The user's original query
        final_answer: The final answer after all passes
        passes: List of results from each pass
        was_refined: Whether the answer was refined via second pass
        improvement_score: Estimated improvement from refinement
    """
    original_query: str
    final_answer: str
    passes: List[PassResult] = field(default_factory=list)
    was_refined: bool = False
    improvement_score: float = 0.0
    total_retrievals: int = 1
    
    @property
    def num_passes(self) -> int:
        return len(self.passes)
    
    @property
    def final_critique(self) -> Optional[CritiqueSignal]:
        """Get critique from the final pass."""
        if self.passes:
            return self.passes[-1].critique
        return None
    
    def get_all_passages(self) -> List[str]:
        """Get all unique passages from all passes."""
        seen = set()
        all_passages = []
        for pass_result in self.passes:
            for p in pass_result.passages:
                if p not in seen:
                    seen.add(p)
                    all_passages.append(p)
        return all_passages
