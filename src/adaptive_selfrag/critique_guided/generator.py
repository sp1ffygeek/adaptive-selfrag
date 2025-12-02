"""
Generator Module for Critique-Guided Self-RAG.

Wraps Self-RAG generation with critique token extraction
for use in multi-pass inference.
"""

import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
from loguru import logger


class BaseGenerator(ABC):
    """Abstract base class for generators."""
    
    @abstractmethod
    def generate(
        self,
        query: str,
        passages: List[str],
        **kwargs
    ) -> Tuple[str, Dict[str, float]]:
        """
        Generate answer with critique scores.
        
        Args:
            query: User query
            passages: Retrieved passages
            **kwargs: Additional arguments
            
        Returns:
            Tuple of (answer, critique_scores)
        """
        pass
    
    def __call__(
        self,
        query: str,
        passages: List[str],
        **kwargs
    ) -> Tuple[str, Dict[str, float]]:
        return self.generate(query, passages, **kwargs)


class SelfRAGGenerator(BaseGenerator):
    """
    Generator using Self-RAG model with critique tokens.
    
    Wraps the HuggingFace Self-RAG model and extracts
    critique tokens for multi-pass inference.
    """
    
    # Critique token patterns
    CRITIQUE_TOKENS = {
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
    
    def __init__(
        self,
        model_name: str = "selfrag/selfrag_llama2_7b",
        device: Optional[str] = None,
        load_in_8bit: bool = False,
        load_in_4bit: bool = True,
    ):
        """
        Initialize Self-RAG generator.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use
            load_in_8bit: Use 8-bit quantization
            load_in_4bit: Use 4-bit quantization
        """
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Loading Self-RAG model: {model_name}")
        logger.info(f"  Device: {self.device}")
        logger.info(f"  Quantization: {'4-bit' if load_in_4bit else '8-bit' if load_in_8bit else 'None'}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        model_kwargs = {
            "torch_dtype": torch.float16,
            "device_map": "auto"
        }
        
        if load_in_4bit:
            model_kwargs["load_in_4bit"] = True
        elif load_in_8bit:
            model_kwargs["load_in_8bit"] = True
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs
        )
        self.model.eval()
        
        logger.success("Self-RAG model loaded")
    
    def generate(
        self,
        query: str,
        passages: List[str],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> Tuple[str, Dict[str, float]]:
        """
        Generate answer with Self-RAG critique tokens.
        
        Args:
            query: User query
            passages: Retrieved passages
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Tuple of (answer, critique_scores)
        """
        import torch
        
        # Format prompt
        prompt = self._format_prompt(query, passages)
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(self.model.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else 1.0,
                output_scores=True,
                return_dict_in_generate=True,
            )
        
        # Decode
        generated_text = self.tokenizer.decode(
            outputs.sequences[0],
            skip_special_tokens=False
        )
        
        # Extract answer (remove prompt)
        answer = generated_text[len(prompt):].strip()
        
        # Extract critique scores
        critique_scores = self._extract_critique_scores(generated_text)
        
        return answer, critique_scores
    
    def _format_prompt(
        self,
        query: str,
        passages: List[str]
    ) -> str:
        """Format input prompt for Self-RAG."""
        
        if passages:
            context = "\n\n".join([
                f"[{i+1}] {p}" for i, p in enumerate(passages[:5])
            ])
            prompt = f"### Instruction:\n{query}\n\n### Input:\n{context}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{query}\n\n### Response:\n"
        
        return prompt
    
    def _extract_critique_scores(
        self,
        text: str
    ) -> Dict[str, float]:
        """Extract normalized critique scores from generated text."""
        scores = {}
        
        # Relevance
        if self.CRITIQUE_TOKENS['relevance']['relevant'] in text:
            scores['relevance'] = 1.0
        elif self.CRITIQUE_TOKENS['relevance']['irrelevant'] in text:
            scores['relevance'] = 0.0
        else:
            scores['relevance'] = 0.5
        
        # Support
        if self.CRITIQUE_TOKENS['support']['fully_supported'] in text:
            scores['support'] = 1.0
        elif self.CRITIQUE_TOKENS['support']['partially_supported'] in text:
            scores['support'] = 0.6
        elif self.CRITIQUE_TOKENS['support']['no_support'] in text:
            scores['support'] = 0.0
        else:
            scores['support'] = 0.5
        
        # Utility
        for level in range(5, 0, -1):
            if self.CRITIQUE_TOKENS['utility'][level] in text:
                scores['utility'] = level / 5.0
                break
        else:
            scores['utility'] = 0.5
        
        # Retrieval decision
        scores['should_retrieve'] = float(
            self.CRITIQUE_TOKENS['retrieval']['should_retrieve'] in text
        )
        
        return scores


class LocalLLMGenerator(BaseGenerator):
    """
    Generator using a local LLM with critique prompting.
    
    Works with any instruction-tuned LLM by prompting it
    to include critique in its response.
    """
    
    CRITIQUE_PROMPT = """You are a helpful assistant that provides answers with self-reflection.

Given the query and context, provide:
1. An answer to the query
2. A <critique> section evaluating your answer's:
   - Relevance to the query (1-5)
   - Support from the context (fully/partially/not supported)
   - Utility of the answer (1-5)
   - Any evidence gaps or contradictions

Query: {query}

Context:
{context}

Answer with critique:"""
    
    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
        device: Optional[str] = None,
    ):
        """Initialize local LLM generator."""
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Loading local LLM: {model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        logger.success("Local LLM loaded")
    
    def generate(
        self,
        query: str,
        passages: List[str],
        max_new_tokens: int = 512,
    ) -> Tuple[str, Dict[str, float]]:
        """Generate with critique prompting."""
        import torch
        
        # Format context
        context = "\n\n".join([
            f"[{i+1}] {p}" for i, p in enumerate(passages[:5])
        ]) if passages else "No context provided."
        
        # Format prompt
        prompt = self.CRITIQUE_PROMPT.format(query=query, context=context)
        
        # Generate
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        
        generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = generated[len(prompt):].strip()
        
        # Parse critique from response
        critique_scores = self._parse_critique(answer)
        
        return answer, critique_scores
    
    def _parse_critique(self, text: str) -> Dict[str, float]:
        """Parse critique scores from generated text."""
        scores = {'relevance': 0.5, 'support': 0.5, 'utility': 0.5}
        
        # Try to extract relevance score
        rel_match = re.search(r'relevance[:\s]*(\d)', text, re.IGNORECASE)
        if rel_match:
            scores['relevance'] = int(rel_match.group(1)) / 5.0
        
        # Extract support level
        if 'fully supported' in text.lower():
            scores['support'] = 1.0
        elif 'partially supported' in text.lower():
            scores['support'] = 0.6
        elif 'not supported' in text.lower():
            scores['support'] = 0.0
        
        # Extract utility score
        util_match = re.search(r'utility[:\s]*(\d)', text, re.IGNORECASE)
        if util_match:
            scores['utility'] = int(util_match.group(1)) / 5.0
        
        return scores


class APIGenerator(BaseGenerator):
    """
    Generator using external API (OpenAI, Anthropic, etc.)
    
    Useful when you don't have GPU resources for local models.
    """
    
    CRITIQUE_PROMPT = """Analyze the following query and context, then provide:
1. A direct answer to the query
2. A critique of your answer with:
   - RELEVANCE: Score 1-5 for how well you addressed the query
   - SUPPORT: "fully", "partially", or "not" supported by context
   - UTILITY: Score 1-5 for usefulness
   - GAPS: Any missing information

Query: {query}

Context:
{context}

Format your response as:
ANSWER: [your answer]
CRITIQUE:
- RELEVANCE: [1-5]
- SUPPORT: [fully/partially/not]
- UTILITY: [1-5]
- GAPS: [any gaps]"""
    
    def __init__(
        self,
        client,
        model: str = "gpt-4",
    ):
        """
        Initialize API generator.
        
        Args:
            client: API client (OpenAI, Anthropic, etc.)
            model: Model name
        """
        self.client = client
        self.model = model
        
        logger.info(f"APIGenerator initialized with {model}")
    
    def generate(
        self,
        query: str,
        passages: List[str],
        **kwargs
    ) -> Tuple[str, Dict[str, float]]:
        """Generate using API."""
        
        context = "\n\n".join([
            f"[{i+1}] {p}" for i, p in enumerate(passages[:5])
        ]) if passages else "No context provided."
        
        prompt = self.CRITIQUE_PROMPT.format(query=query, context=context)
        
        # Call API
        if hasattr(self.client, 'chat'):
            # OpenAI style
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1000,
            )
            text = response.choices[0].message.content
        elif hasattr(self.client, 'messages'):
            # Anthropic style
            response = self.client.messages.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1000,
            )
            text = response.content[0].text
        else:
            raise ValueError("Unsupported API client")
        
        # Parse response
        answer, critique_scores = self._parse_response(text)
        
        return answer, critique_scores
    
    def _parse_response(self, text: str) -> Tuple[str, Dict[str, float]]:
        """Parse answer and critique from response."""
        
        # Extract answer
        answer_match = re.search(r'ANSWER:\s*(.*?)(?=CRITIQUE:|$)', text, re.DOTALL)
        answer = answer_match.group(1).strip() if answer_match else text
        
        # Extract scores
        scores = {'relevance': 0.5, 'support': 0.5, 'utility': 0.5}
        
        rel_match = re.search(r'RELEVANCE:\s*(\d)', text)
        if rel_match:
            scores['relevance'] = int(rel_match.group(1)) / 5.0
        
        if 'fully' in text.lower():
            scores['support'] = 1.0
        elif 'partially' in text.lower():
            scores['support'] = 0.6
        elif 'not' in text.lower() and 'support' in text.lower():
            scores['support'] = 0.0
        
        util_match = re.search(r'UTILITY:\s*(\d)', text)
        if util_match:
            scores['utility'] = int(util_match.group(1)) / 5.0
        
        return answer, scores


class MockGenerator(BaseGenerator):
    """Mock generator for testing."""
    
    def __init__(self, critique_sequence: Optional[List[Dict[str, float]]] = None):
        self.critique_sequence = critique_sequence or [
            {'relevance': 0.7, 'support': 0.5, 'utility': 0.6},
            {'relevance': 0.9, 'support': 0.85, 'utility': 0.8},
        ]
        self.call_count = 0
    
    def generate(
        self,
        query: str,
        passages: List[str],
        **kwargs
    ) -> Tuple[str, Dict[str, float]]:
        idx = min(self.call_count, len(self.critique_sequence) - 1)
        scores = self.critique_sequence[idx]
        self.call_count += 1
        
        answer = f"Answer to: {query[:50]}..."
        if passages:
            answer += f" Based on {len(passages)} retrieved passages."
        
        return answer, scores
