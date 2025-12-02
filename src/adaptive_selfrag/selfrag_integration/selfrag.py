"""
Real Self-RAG Implementation with HuggingFace Models.

This module provides actual Self-RAG evaluation using the official models.
"""

import torch
import numpy as np
from typing import Optional, List, Dict, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM
from loguru import logger


class RealSelfRAGEvaluator:
    """
    Real Self-RAG evaluator using trained models from HuggingFace.

    This implementation loads the actual Self-RAG model and performs
    genuine critique token generation and scoring.
    """

    def __init__(
            self,
            model_name: str = "selfrag/selfrag_llama2_7b",
            device: Optional[str] = None,
            load_in_8bit: bool = False,
            load_in_4bit: bool = False
    ):
        """
        Initialize the real Self-RAG evaluator.

        Args:
            model_name: HuggingFace model identifier
            device: Device to load model on (auto-detect if None)
            load_in_8bit: Use 8-bit quantization (saves memory)
            load_in_4bit: Use 4-bit quantization (saves more memory)
        """
        self.model_name = model_name

        # Determine device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Initializing RealSelfRAGEvaluator")
        logger.info(f"  Model: {model_name}")
        logger.info(f"  Device: {self.device}")
        logger.info(f"  Quantization: {'8-bit' if load_in_8bit else '4-bit' if load_in_4bit else 'None'}")

        # Load tokenizer
        logger.info("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Load model with appropriate quantization
        logger.info("Loading model (this may take a few minutes)...")
        model_kwargs = {
            "torch_dtype": torch.float16,
            "device_map": "auto"
        }

        if load_in_8bit:
            model_kwargs["load_in_8bit"] = True
        elif load_in_4bit:
            model_kwargs["load_in_4bit"] = True

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs
        )
        self.model.eval()

        # Define special critique tokens
        self.critique_tokens = {
            'retrieval': {
                'should_retrieve': '[Retrieval]',
                'no_retrieval': '[No Retrieval]'
            },
            'relevance': {
                'relevant': '[Relevant]',
                'irrelevant': '[Irrelevant]'
            },
            'support': {
                'fully_supported': '[Fully supported]',
                'partially_supported': '[Partially supported]',
                'no_support': '[No support]'
            },
            'utility': {
                5: '[Utility:5]',
                4: '[Utility:4]',
                3: '[Utility:3]',
                2: '[Utility:2]',
                1: '[Utility:1]'
            }
        }

        logger.success("Model loaded successfully!")
        logger.info(f"Model memory footprint: ~{self._get_model_size():.2f} GB")

    def evaluate_query(
            self,
            query: str,
            w_rel: float,
            w_sup: float,
            w_use: float,
            threshold: float,
            passages: Optional[List[str]] = None,
            max_new_tokens: int = 100
    ) -> float:
        """
        Evaluate a query with given weight configuration.

        Args:
            query: Input query string
            w_rel: Weight for relevance token
            w_sup: Weight for support token
            w_use: Weight for utility token
            threshold: Retrieval threshold (not used in scoring, but passed for compatibility)
            passages: Optional retrieved passages for context
            max_new_tokens: Maximum tokens to generate

        Returns:
            Performance score [0, 1] based on weighted critique tokens
        """
        logger.debug(f"Evaluating query: {query[:50]}...")

        # Format input
        input_text = self._format_input(query, passages)

        # Generate with critique tokens
        generated_text, critique_scores = self._generate_with_critique(
            input_text,
            max_new_tokens=max_new_tokens
        )

        # Calculate weighted score
        score = self._calculate_weighted_score(
            critique_scores,
            w_rel=w_rel,
            w_sup=w_sup,
            w_use=w_use
        )

        logger.debug(f"Critique scores: {critique_scores}")
        logger.debug(f"Final score: {score:.3f}")

        return score

    def _format_input(self, query: str, passages: Optional[List[str]] = None) -> str:
        """
        Format input according to Self-RAG template.

        Args:
            query: User query
            passages: Optional retrieved passages

        Returns:
            Formatted prompt string
        """
        if passages and len(passages) > 0:
            # With retrieval
            context = "\n\n".join([f"[{i + 1}] {p}" for i, p in enumerate(passages[:5])])
            prompt = f"### Instruction:\n{query}\n\n### Input:\n{context}\n\n### Response:\n"
        else:
            # Without retrieval
            prompt = f"### Instruction:\n{query}\n\n### Response:\n"

        return prompt

    def _generate_with_critique(
            self,
            input_text: str,
            max_new_tokens: int = 100
    ) -> Tuple[str, Dict[str, float]]:
        """
        Generate response with critique tokens.

        Args:
            input_text: Formatted input prompt
            max_new_tokens: Maximum tokens to generate

        Returns:
            Tuple of (generated_text, critique_scores)
        """
        # Tokenize
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.model.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                output_scores=True,
                return_dict_in_generate=True
            )

        # Decode
        generated_text = self.tokenizer.decode(
            outputs.sequences[0],
            skip_special_tokens=False
        )

        # Extract critique scores
        critique_scores = self._extract_critique_scores(generated_text)

        return generated_text, critique_scores

    def _extract_critique_scores(self, generated_text: str) -> Dict[str, float]:
        """
        Extract and normalize critique scores from generated text.

        Args:
            generated_text: Model output with critique tokens

        Returns:
            Dictionary with normalized scores [0, 1]
        """
        scores = {}

        # Relevance score
        if self.critique_tokens['relevance']['relevant'] in generated_text:
            scores['relevance'] = 1.0
        elif self.critique_tokens['relevance']['irrelevant'] in generated_text:
            scores['relevance'] = 0.0
        else:
            scores['relevance'] = 0.5  # Default if no token found

        # Support score
        if self.critique_tokens['support']['fully_supported'] in generated_text:
            scores['support'] = 1.0
        elif self.critique_tokens['support']['partially_supported'] in generated_text:
            scores['support'] = 0.6
        elif self.critique_tokens['support']['no_support'] in generated_text:
            scores['support'] = 0.0
        else:
            scores['support'] = 0.5  # Default

        # Utility score
        utility_found = False
        for level in range(5, 0, -1):
            if self.critique_tokens['utility'][level] in generated_text:
                scores['utility'] = level / 5.0
                utility_found = True
                break

        if not utility_found:
            scores['utility'] = 0.5  # Default

        # Retrieval decision (for logging, not used in scoring)
        scores['should_retrieve'] = float(
            self.critique_tokens['retrieval']['should_retrieve'] in generated_text
        )

        return scores

    def _calculate_weighted_score(
            self,
            critique_scores: Dict[str, float],
            w_rel: float,
            w_sup: float,
            w_use: float
    ) -> float:
        """
        Calculate weighted performance score.

        Args:
            critique_scores: Dictionary of critique scores
            w_rel: Relevance weight
            w_sup: Support weight
            w_use: Utility weight

        Returns:
            Weighted score [0, 1]
        """
        # Weighted combination
        numerator = (
                w_rel * critique_scores.get('relevance', 0.5) +
                w_sup * critique_scores.get('support', 0.5) +
                w_use * critique_scores.get('utility', 0.5)
        )
        denominator = w_rel + w_sup + w_use

        score = numerator / denominator if denominator > 0 else 0.5

        # Clip to valid range
        return float(np.clip(score, 0.0, 1.0))

    def _get_model_size(self) -> float:
        """Estimate model memory footprint in GB."""
        param_size = sum(p.numel() * p.element_size() for p in self.model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.model.buffers())
        size_gb = (param_size + buffer_size) / (1024 ** 3)
        return size_gb

    def batch_evaluate(
            self,
            queries: List[str],
            w_rel: float,
            w_sup: float,
            w_use: float,
            threshold: float,
            passages_list: Optional[List[List[str]]] = None,
            batch_size: int = 4
    ) -> List[float]:
        """
        Evaluate multiple queries in batches.

        Args:
            queries: List of query strings
            w_rel: Relevance weight
            w_sup: Support weight
            w_use: Utility weight
            threshold: Retrieval threshold
            passages_list: Optional list of passage lists (one per query)
            batch_size: Batch size for processing

        Returns:
            List of performance scores
        """
        logger.info(f"Batch evaluating {len(queries)} queries with batch_size={batch_size}")

        scores = []
        for i in range(0, len(queries), batch_size):
            batch_queries = queries[i:i + batch_size]
            batch_passages = None
            if passages_list:
                batch_passages = passages_list[i:i + batch_size]

            for j, query in enumerate(batch_queries):
                passages = batch_passages[j] if batch_passages else None
                score = self.evaluate_query(
                    query, w_rel, w_sup, w_use, threshold, passages
                )
                scores.append(score)

            logger.debug(f"Processed batch {i // batch_size + 1}/{(len(queries) - 1) // batch_size + 1}")

        logger.success(f"Batch evaluation complete: {len(scores)} scores computed")
        return scores

    def __del__(self):
        """Cleanup when object is destroyed."""
        if hasattr(self, 'model'):
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
