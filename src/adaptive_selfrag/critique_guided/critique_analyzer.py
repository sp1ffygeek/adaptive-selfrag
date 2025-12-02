"""
Critique Analyzer for Self-RAG outputs.

Parses Self-RAG's critique/reflection tokens and determines
whether a second retrieval pass is needed.
"""

import re
from typing import Dict, List, Optional, Tuple
from loguru import logger

from adaptive_selfrag.critique_guided.critique_signals import (
    CritiqueCategory,
    CritiqueSignal,
    RetrievalAction,
    RetrievalDecision,
)


class CritiqueAnalyzer:
    """
    Analyzes Self-RAG critique tokens to determine retrieval strategy.
    
    Parses the model's self-reflection output and extracts:
    - Support level (fully/partially/not supported)
    - Evidence gaps
    - Contradictions
    - Hallucination risks
    
    Then decides whether to trigger second-pass retrieval.
    """
    
    # Patterns for detecting critique categories
    CRITIQUE_PATTERNS = {
        CritiqueCategory.SUPPORTED: [
            r'\[Fully supported\]',
            r'\[IsRel\].*\[IsSup\]',
            r'evidence fully supports',
            r'well-supported by',
            r'directly supported',
        ],
        CritiqueCategory.PARTIALLY_SUPPORTED: [
            r'\[Partially supported\]',
            r'partially support',
            r'some evidence',
            r'incomplete support',
            r'needs additional',
        ],
        CritiqueCategory.INSUFFICIENT_EVIDENCE: [
            r'\[No support\]',
            r'insufficient evidence',
            r'no relevant.*found',
            r'cannot find support',
            r'lack.*evidence',
            r'missing.*citation',
        ],
        CritiqueCategory.CONTRADICTED: [
            r'\[Contradicted\]',
            r'contradict',
            r'conflict.*with',
            r'inconsistent with',
            r'opposes',
        ],
        CritiqueCategory.HALLUCINATION_RISK: [
            r'\[Utility:[12]\]',  # Low utility scores
            r'hallucination',
            r'fabricat',
            r'not grounded',
            r'unverifiable',
            r'cannot verify',
        ],
        CritiqueCategory.NO_RETRIEVAL_NEEDED: [
            r'\[No Retrieval\]',
            r'no retrieval needed',
            r'common knowledge',
        ],
    }
    
    # Patterns for extracting specific gaps
    GAP_PATTERNS = [
        r'missing (?:information about|details on|evidence for) ([^.]+)',
        r'need(?:s)? more (?:information|details|evidence) (?:about|on|for) ([^.]+)',
        r'does not address ([^.]+)',
        r'lacks ([^.]+)',
        r'no mention of ([^.]+)',
    ]
    
    # Patterns for extracting contradictions
    CONTRADICTION_PATTERNS = [
        r'contradicts ([^.]+)',
        r'conflicts with ([^.]+)',
        r'inconsistent with ([^.]+)',
        r'opposes ([^.]+)',
    ]
    
    def __init__(
        self,
        confidence_threshold: float = 0.6,
        strict_mode: bool = False
    ):
        """
        Initialize the critique analyzer.
        
        Args:
            confidence_threshold: Minimum confidence to trust critique
            strict_mode: If True, trigger second pass on any doubt
        """
        self.confidence_threshold = confidence_threshold
        self.strict_mode = strict_mode
        
        # Compile patterns for efficiency
        self._compiled_patterns = {
            cat: [re.compile(p, re.IGNORECASE) for p in patterns]
            for cat, patterns in self.CRITIQUE_PATTERNS.items()
        }
        self._gap_patterns = [re.compile(p, re.IGNORECASE) for p in self.GAP_PATTERNS]
        self._contradiction_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.CONTRADICTION_PATTERNS
        ]
        
        logger.info(f"CritiqueAnalyzer initialized (strict_mode={strict_mode})")
    
    def analyze(
        self,
        generated_text: str,
        critique_scores: Optional[Dict[str, float]] = None
    ) -> CritiqueSignal:
        """
        Analyze Self-RAG output to extract critique signal.
        
        Args:
            generated_text: Full generated text including critique tokens
            critique_scores: Optional pre-extracted scores from model
            
        Returns:
            CritiqueSignal with parsed critique information
        """
        logger.debug(f"Analyzing critique from text of length {len(generated_text)}")
        
        # Detect primary category
        category, confidence = self._detect_category(generated_text, critique_scores)
        
        # Extract specific gaps and contradictions
        evidence_gaps = self._extract_gaps(generated_text)
        contradictions = self._extract_contradictions(generated_text)
        missing_aspects = self._extract_missing_aspects(generated_text)
        
        signal = CritiqueSignal(
            category=category,
            confidence=confidence,
            evidence_gaps=evidence_gaps,
            contradictions=contradictions,
            missing_aspects=missing_aspects,
            raw_text=self._extract_critique_section(generated_text),
        )
        
        logger.info(f"Critique analysis: {category.value} (confidence={confidence:.2f})")
        if evidence_gaps:
            logger.debug(f"  Evidence gaps: {evidence_gaps}")
        if contradictions:
            logger.debug(f"  Contradictions: {contradictions}")
        
        return signal
    
    def decide(
        self,
        critique: CritiqueSignal,
        query: str,
        passages: List[str]
    ) -> RetrievalDecision:
        """
        Decide what action to take based on critique.
        
        Args:
            critique: Parsed critique signal
            query: Original query
            passages: Retrieved passages from first pass
            
        Returns:
            RetrievalDecision with action and rewrite instructions
        """
        action = critique.get_recommended_action()
        
        # In strict mode, be more aggressive about second passes
        if self.strict_mode and critique.confidence < self.confidence_threshold:
            if action == RetrievalAction.ACCEPT:
                action = RetrievalAction.REWRITE_QUERY
        
        # Build rewrite instructions based on critique
        rewrite_instructions = []
        domain_filters = []
        exclude_terms = []
        emphasis_terms = []
        
        if action in {RetrievalAction.REWRITE_QUERY, RetrievalAction.STRICT_REWRITE}:
            # Add instructions based on evidence gaps
            for gap in critique.evidence_gaps:
                rewrite_instructions.append(f"Include information about: {gap}")
                emphasis_terms.append(gap)
            
            # Add instructions based on missing aspects
            for aspect in critique.missing_aspects:
                rewrite_instructions.append(f"Address: {aspect}")
                emphasis_terms.append(aspect)
            
            # For contradictions, add strict filters
            if critique.contradictions:
                for contradiction in critique.contradictions:
                    rewrite_instructions.append(f"Resolve contradiction: {contradiction}")
                
                if action == RetrievalAction.STRICT_REWRITE:
                    # Extract domain hints from passages
                    domain_filters = self._extract_domain_hints(passages)
        
        elif action == RetrievalAction.EXPAND_QUERY:
            rewrite_instructions.append("Broaden search to include related concepts")
            rewrite_instructions.append("Include alternative terminology")
        
        decision = RetrievalDecision(
            action=action,
            critique=critique,
            rewrite_instructions=rewrite_instructions,
            domain_filters=domain_filters,
            exclude_terms=exclude_terms,
            emphasis_terms=emphasis_terms,
        )
        
        logger.info(f"Retrieval decision: {action.value}")
        if rewrite_instructions:
            logger.debug(f"  Instructions: {rewrite_instructions[:3]}")
        
        return decision
    
    def _detect_category(
        self,
        text: str,
        scores: Optional[Dict[str, float]] = None
    ) -> Tuple[CritiqueCategory, float]:
        """Detect the primary critique category."""
        
        # If we have pre-computed scores, use them
        if scores:
            return self._category_from_scores(scores)
        
        # Otherwise, pattern match
        category_scores = {}
        
        for category, patterns in self._compiled_patterns.items():
            matches = sum(1 for p in patterns if p.search(text))
            if matches > 0:
                category_scores[category] = matches / len(patterns)
        
        if not category_scores:
            return CritiqueCategory.UNKNOWN, 0.3
        
        # Return highest scoring category
        best_category = max(category_scores.keys(), key=lambda k: category_scores[k])
        confidence = min(category_scores[best_category] * 1.5, 1.0)
        
        return best_category, confidence
    
    def _category_from_scores(
        self,
        scores: Dict[str, float]
    ) -> Tuple[CritiqueCategory, float]:
        """Convert Self-RAG scores to critique category."""
        
        relevance = scores.get('relevance', 0.5)
        support = scores.get('support', 0.5)
        utility = scores.get('utility', 0.5)
        
        # Decision logic based on score combinations
        if support >= 0.8 and relevance >= 0.7:
            return CritiqueCategory.SUPPORTED, support
        elif support >= 0.5:
            return CritiqueCategory.PARTIALLY_SUPPORTED, support
        elif support < 0.3 and relevance < 0.4:
            return CritiqueCategory.INSUFFICIENT_EVIDENCE, 1.0 - support
        elif utility < 0.3:
            return CritiqueCategory.HALLUCINATION_RISK, 1.0 - utility
        else:
            return CritiqueCategory.PARTIALLY_SUPPORTED, 0.5
    
    def _extract_gaps(self, text: str) -> List[str]:
        """Extract evidence gaps from critique text."""
        gaps = []
        for pattern in self._gap_patterns:
            matches = pattern.findall(text)
            gaps.extend(matches)
        return list(set(gaps))[:5]  # Limit to top 5
    
    def _extract_contradictions(self, text: str) -> List[str]:
        """Extract contradictions from critique text."""
        contradictions = []
        for pattern in self._contradiction_patterns:
            matches = pattern.findall(text)
            contradictions.extend(matches)
        return list(set(contradictions))[:3]
    
    def _extract_missing_aspects(self, text: str) -> List[str]:
        """Extract missing aspects that should be addressed."""
        aspects = []
        
        # Look for explicit mentions of what's missing
        missing_patterns = [
            r'should (?:also )?(?:include|mention|address) ([^.]+)',
            r'would benefit from ([^.]+)',
            r'(?:more|additional) ([^.]+) (?:needed|required)',
        ]
        
        for pattern in missing_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            aspects.extend(matches)
        
        return list(set(aspects))[:5]
    
    def _extract_critique_section(self, text: str) -> str:
        """Extract just the critique/reflection section from output."""
        # Look for common critique markers
        markers = [
            r'<reflect>(.*?)</reflect>',
            r'\[Critique\](.*?)(?:\[|$)',
            r'Assessment:(.*?)(?:\n\n|$)',
        ]
        
        for marker in markers:
            match = re.search(marker, text, re.DOTALL | re.IGNORECASE)
            if match:
                return match.group(1).strip()
        
        # If no explicit section, return last portion of text
        sentences = text.split('.')
        if len(sentences) > 2:
            return '. '.join(sentences[-3:])
        return text
    
    def _extract_domain_hints(self, passages: List[str]) -> List[str]:
        """Extract domain/category hints from passages for filtering."""
        hints = []
        
        # Common regulatory domain patterns
        domain_patterns = [
            r'(GDPR|HIPAA|SOX|PCI[ -]DSS|DORA|ISO \d+)',
            r'(Article \d+|Section \d+|§\s*\d+)',
            r'(privacy|security|compliance|audit|control)',
        ]
        
        for passage in passages[:5]:
            for pattern in domain_patterns:
                matches = re.findall(pattern, passage, re.IGNORECASE)
                hints.extend(matches)
        
        return list(set(hints))[:5]


class LegalCritiqueAnalyzer(CritiqueAnalyzer):
    """
    Specialized critique analyzer for legal/regulatory domain.
    
    Adds domain-specific patterns for detecting issues in
    regulatory mapping and compliance contexts.
    """
    
    LEGAL_GAP_PATTERNS = [
        r'missing (?:citation|reference) (?:to|for) ([^.]+)',
        r'does not cite ([^.]+)',
        r'no (?:article|section|provision) (?:for|addressing) ([^.]+)',
        r'jurisdiction not specified for ([^.]+)',
        r'regulation version unclear for ([^.]+)',
    ]
    
    LEGAL_CONTRADICTION_PATTERNS = [
        r'conflicts with ([A-Z]+ (?:Article|Section) \d+[^.]*)',
        r'contradicts ([^.]+(?:regulation|directive|act)[^.]*)',
        r'inconsistent with ([^.]+(?:requirement|provision)[^.]*)',
    ]
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Add legal-specific patterns
        self._gap_patterns.extend([
            re.compile(p, re.IGNORECASE) for p in self.LEGAL_GAP_PATTERNS
        ])
        self._contradiction_patterns.extend([
            re.compile(p, re.IGNORECASE) for p in self.LEGAL_CONTRADICTION_PATTERNS
        ])
        
        logger.info("LegalCritiqueAnalyzer initialized with domain patterns")
    
    def _extract_domain_hints(self, passages: List[str]) -> List[str]:
        """Extract legal domain hints with regulatory focus."""
        hints = super()._extract_domain_hints(passages)
        
        # Add specific regulatory frameworks detected
        framework_patterns = [
            r'(GDPR)',
            r'(HIPAA)',
            r'(DORA)',
            r'(SOC \d)',
            r'(ISO \d{5})',
            r'(NIST [A-Z]+)',
            r'(PCI[ -]DSS)',
        ]
        
        for passage in passages:
            for pattern in framework_patterns:
                matches = re.findall(pattern, passage, re.IGNORECASE)
                hints.extend(matches)
        
        return list(set(hints))
