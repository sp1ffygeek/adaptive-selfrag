"""
Critique-Guided Query Rewriter.

Uses critique signals from Self-RAG to generate refined queries
for second-pass retrieval.
"""

import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional
from loguru import logger

from adaptive_selfrag.critique_guided.critique_signals import (
    CritiqueSignal,
    RetrievalAction,
    RetrievalDecision,
)


class QueryRewriter(ABC):
    """Abstract base class for query rewriters."""
    
    @abstractmethod
    def rewrite(
        self,
        original_query: str,
        decision: RetrievalDecision,
        passages: List[str],
        answer: str,
    ) -> str:
        """
        Rewrite query based on critique decision.
        
        Args:
            original_query: The original user query
            decision: Retrieval decision with critique and instructions
            passages: Previously retrieved passages
            answer: Previously generated answer
            
        Returns:
            Refined query string
        """
        pass


class RuleBasedQueryRewriter(QueryRewriter):
    """
    Rule-based query rewriter using heuristics.
    
    Applies deterministic transformations based on critique signals
    without requiring an LLM. Fast and predictable.
    """
    
    def __init__(self):
        logger.info("RuleBasedQueryRewriter initialized")
    
    def rewrite(
        self,
        original_query: str,
        decision: RetrievalDecision,
        passages: List[str],
        answer: str,
    ) -> str:
        """Rewrite query using rule-based transformations."""
        
        critique = decision.critique
        action = decision.action
        
        # Start with original query
        refined_parts = [original_query]
        
        # Add emphasis terms
        if decision.emphasis_terms:
            emphasis = " specifically regarding " + ", ".join(decision.emphasis_terms[:3])
            refined_parts.append(emphasis)
        
        # Handle different actions
        if action == RetrievalAction.STRICT_REWRITE:
            refined_parts = self._strict_rewrite(
                original_query, critique, decision.domain_filters
            )
        elif action == RetrievalAction.EXPAND_QUERY:
            refined_parts = self._expand_query(original_query, passages)
        elif action == RetrievalAction.REWRITE_QUERY:
            refined_parts = self._standard_rewrite(
                original_query, critique, decision.emphasis_terms
            )
        
        # Remove excluded terms
        refined_query = " ".join(refined_parts)
        for term in decision.exclude_terms:
            refined_query = refined_query.replace(term, "")
        
        # Clean up
        refined_query = self._clean_query(refined_query)
        
        logger.info(f"Query rewritten: '{original_query[:50]}...' -> '{refined_query[:50]}...'")
        
        return refined_query
    
    def _strict_rewrite(
        self,
        query: str,
        critique: CritiqueSignal,
        domain_filters: List[str]
    ) -> List[str]:
        """Create a strict, focused query for contradiction resolution."""
        parts = [query]
        
        # Add domain filters as constraints
        if domain_filters:
            parts.append(f"within {' or '.join(domain_filters)}")
        
        # Add contradiction context
        if critique.contradictions:
            parts.append(f"resolving conflict with {critique.contradictions[0]}")
        
        # Add explicit requirement for authoritative sources
        parts.append("authoritative primary source")
        
        return parts
    
    def _expand_query(
        self,
        query: str,
        passages: List[str]
    ) -> List[str]:
        """Expand query to cast a wider net."""
        parts = [query]
        
        # Extract key terms from existing passages to find related content
        related_terms = self._extract_key_terms(passages)
        if related_terms:
            parts.append(f"or related to {' '.join(related_terms[:3])}")
        
        # Add synonyms/alternatives
        parts.append("including alternatives and related provisions")
        
        return parts
    
    def _standard_rewrite(
        self,
        query: str,
        critique: CritiqueSignal,
        emphasis_terms: List[str]
    ) -> List[str]:
        """Standard query refinement based on gaps."""
        parts = [query]
        
        # Add evidence gaps as additional requirements
        if critique.evidence_gaps:
            gaps_str = ", ".join(critique.evidence_gaps[:2])
            parts.append(f"including {gaps_str}")
        
        # Add missing aspects
        if critique.missing_aspects:
            aspects_str = ", ".join(critique.missing_aspects[:2])
            parts.append(f"addressing {aspects_str}")
        
        # Add emphasis
        if emphasis_terms:
            parts.append(f"emphasizing {emphasis_terms[0]}")
        
        return parts
    
    def _extract_key_terms(self, passages: List[str]) -> List[str]:
        """Extract key terms from passages for query expansion."""
        # Simple term frequency approach
        word_freq: Dict[str, int] = {}
        
        for passage in passages:
            words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', passage)
            for word in words:
                if len(word) > 3:
                    word_freq[word] = word_freq.get(word, 0) + 1
        
        # Return most frequent terms
        sorted_terms = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [term for term, _ in sorted_terms[:5]]
    
    def _clean_query(self, query: str) -> str:
        """Clean and normalize the query."""
        # Remove extra whitespace
        query = re.sub(r'\s+', ' ', query)
        # Remove duplicate words
        words = query.split()
        seen = set()
        unique_words = []
        for word in words:
            lower = word.lower()
            if lower not in seen:
                seen.add(lower)
                unique_words.append(word)
        return ' '.join(unique_words).strip()


class LLMQueryRewriter(QueryRewriter):
    """
    LLM-based query rewriter for sophisticated refinement.
    
    Uses a language model to generate refined queries based on
    critique signals, original query, and context.
    """
    
    REWRITE_PROMPT_TEMPLATE = """You are a query refinement expert. Given an original query, 
retrieved passages, a generated answer, and critique feedback, produce a refined query 
that will retrieve better evidence.

Original Query: {query}

Retrieved Passages (summary):
{passages_summary}

Generated Answer (summary):
{answer_summary}

Critique:
- Category: {critique_category}
- Evidence Gaps: {evidence_gaps}
- Missing Aspects: {missing_aspects}
- Contradictions: {contradictions}

Rewrite Instructions:
{instructions}

Domain Filters to Include: {domain_filters}
Terms to Emphasize: {emphasis_terms}

Generate a refined search query that:
1. Addresses the identified evidence gaps
2. Resolves any contradictions by seeking authoritative sources
3. Incorporates the domain filters and emphasis terms
4. Maintains the original intent while being more specific

Refined Query:"""
    
    def __init__(
        self,
        llm_client: Optional[object] = None,
        model_name: str = "gpt-3.5-turbo",
        use_local: bool = False,
    ):
        """
        Initialize LLM query rewriter.
        
        Args:
            llm_client: Pre-initialized LLM client (OpenAI, Anthropic, etc.)
            model_name: Model to use for rewriting
            use_local: Whether to use a local model
        """
        self.llm_client = llm_client
        self.model_name = model_name
        self.use_local = use_local
        
        # Fallback to rule-based if no LLM available
        self._fallback = RuleBasedQueryRewriter()
        
        logger.info(f"LLMQueryRewriter initialized (model={model_name}, local={use_local})")
    
    def rewrite(
        self,
        original_query: str,
        decision: RetrievalDecision,
        passages: List[str],
        answer: str,
    ) -> str:
        """Rewrite query using LLM."""
        
        # Build prompt
        prompt = self._build_prompt(original_query, decision, passages, answer)
        
        try:
            # Call LLM
            refined_query = self._call_llm(prompt)
            
            # Validate output
            if not refined_query or len(refined_query) < 5:
                logger.warning("LLM returned invalid query, using fallback")
                return self._fallback.rewrite(original_query, decision, passages, answer)
            
            logger.info(f"LLM rewrote query: '{refined_query[:80]}...'")
            return refined_query
            
        except Exception as e:
            logger.warning(f"LLM rewrite failed: {e}, using fallback")
            return self._fallback.rewrite(original_query, decision, passages, answer)
    
    def _build_prompt(
        self,
        query: str,
        decision: RetrievalDecision,
        passages: List[str],
        answer: str,
    ) -> str:
        """Build the rewrite prompt."""
        
        critique = decision.critique
        
        # Summarize passages (first 200 chars each)
        passages_summary = "\n".join([
            f"- {p[:200]}..." for p in passages[:3]
        ])
        
        # Summarize answer
        answer_summary = answer[:500] + "..." if len(answer) > 500 else answer
        
        return self.REWRITE_PROMPT_TEMPLATE.format(
            query=query,
            passages_summary=passages_summary,
            answer_summary=answer_summary,
            critique_category=critique.category.value,
            evidence_gaps=", ".join(critique.evidence_gaps) or "None identified",
            missing_aspects=", ".join(critique.missing_aspects) or "None identified",
            contradictions=", ".join(critique.contradictions) or "None identified",
            instructions="\n".join(decision.rewrite_instructions) or "Standard refinement",
            domain_filters=", ".join(decision.domain_filters) or "None",
            emphasis_terms=", ".join(decision.emphasis_terms) or "None",
        )
    
    def _call_llm(self, prompt: str) -> str:
        """Call the LLM to generate refined query."""
        
        if self.llm_client is None:
            raise ValueError("No LLM client configured")
        
        # Try OpenAI-style API
        if hasattr(self.llm_client, 'chat'):
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.3,
            )
            return response.choices[0].message.content.strip()
        
        # Try Anthropic-style API
        elif hasattr(self.llm_client, 'messages'):
            response = self.llm_client.messages.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
            )
            return response.content[0].text.strip()
        
        # Generic callable
        elif callable(self.llm_client):
            return self.llm_client(prompt).strip()
        
        raise ValueError("Unsupported LLM client type")


class HybridQueryRewriter(QueryRewriter):
    """
    Hybrid rewriter that combines rule-based and LLM approaches.
    
    Uses rules for simple cases and LLM for complex critiques.
    """
    
    def __init__(
        self,
        llm_client: Optional[object] = None,
        complexity_threshold: int = 2,
    ):
        """
        Initialize hybrid rewriter.
        
        Args:
            llm_client: Optional LLM client for complex cases
            complexity_threshold: Number of issues before using LLM
        """
        self.rule_rewriter = RuleBasedQueryRewriter()
        self.llm_rewriter = LLMQueryRewriter(llm_client) if llm_client else None
        self.complexity_threshold = complexity_threshold
        
        logger.info(f"HybridQueryRewriter initialized (threshold={complexity_threshold})")
    
    def rewrite(
        self,
        original_query: str,
        decision: RetrievalDecision,
        passages: List[str],
        answer: str,
    ) -> str:
        """Rewrite using appropriate method based on complexity."""
        
        # Calculate complexity
        critique = decision.critique
        complexity = (
            len(critique.evidence_gaps) +
            len(critique.contradictions) +
            len(critique.missing_aspects)
        )
        
        # Use LLM for complex cases
        if complexity >= self.complexity_threshold and self.llm_rewriter:
            logger.debug(f"Using LLM rewriter (complexity={complexity})")
            return self.llm_rewriter.rewrite(original_query, decision, passages, answer)
        
        # Use rules for simple cases
        logger.debug(f"Using rule-based rewriter (complexity={complexity})")
        return self.rule_rewriter.rewrite(original_query, decision, passages, answer)


class LegalQueryRewriter(RuleBasedQueryRewriter):
    """
    Specialized query rewriter for legal/regulatory domain.
    
    Adds domain-specific refinement strategies for compliance queries.
    """
    
    # Legal domain terms to always include when relevant
    REGULATORY_FRAMEWORKS = {
        'gdpr': ['GDPR', 'General Data Protection Regulation', 'EU data protection'],
        'hipaa': ['HIPAA', 'Health Insurance Portability', 'PHI protection'],
        'dora': ['DORA', 'Digital Operational Resilience Act', 'ICT risk'],
        'sox': ['SOX', 'Sarbanes-Oxley', 'internal controls'],
        'pci': ['PCI-DSS', 'Payment Card Industry', 'cardholder data'],
    }
    
    def __init__(self):
        super().__init__()
        logger.info("LegalQueryRewriter initialized with regulatory patterns")
    
    def rewrite(
        self,
        original_query: str,
        decision: RetrievalDecision,
        passages: List[str],
        answer: str,
    ) -> str:
        """Rewrite with legal domain awareness."""
        
        # Detect regulatory framework from query
        frameworks = self._detect_frameworks(original_query)
        
        # Add framework context to decision
        if frameworks and not decision.domain_filters:
            decision.domain_filters.extend(frameworks)
        
        # Call parent rewrite
        refined = super().rewrite(original_query, decision, passages, answer)
        
        # Add citation requirements if missing
        if 'article' not in refined.lower() and 'section' not in refined.lower():
            if any(f in refined.lower() for f in ['gdpr', 'hipaa', 'dora']):
                refined += " with specific article and section references"
        
        return refined
    
    def _detect_frameworks(self, query: str) -> List[str]:
        """Detect regulatory frameworks mentioned in query."""
        detected = []
        query_lower = query.lower()
        
        for key, terms in self.REGULATORY_FRAMEWORKS.items():
            if any(t.lower() in query_lower for t in terms):
                detected.append(terms[0])  # Use canonical name
        
        return detected
    
    def _strict_rewrite(
        self,
        query: str,
        critique: CritiqueSignal,
        domain_filters: List[str]
    ) -> List[str]:
        """Legal-specific strict rewrite."""
        parts = super()._strict_rewrite(query, critique, domain_filters)
        
        # Add legal-specific requirements
        parts.append("official regulation text")
        parts.append("with article and subsection citations")
        
        return parts
