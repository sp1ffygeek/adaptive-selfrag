# API Reference

## Dynamic Weight Module

### QueryFeatureExtractor

```python
from adaptive_selfrag.dynamic_weight import QueryFeatureExtractor

extractor = QueryFeatureExtractor(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Get feature vector (396 dimensions)
features = extractor.get_feature_vector(query: str) -> np.ndarray

# Get features as dictionary
features_dict = extractor.extract_features(query: str) -> Dict[str, float]
```

### DynamicWeightPredictor

```python
from adaptive_selfrag.dynamic_weight import DynamicWeightPredictor

# Initialize
predictor = DynamicWeightPredictor(
    input_dim: int = 396,
    hidden_dims: List[int] = [256, 128, 64],
    dropout: float = 0.2
)

# Load trained model
predictor = DynamicWeightPredictor.load(path: str)

# Predict weights
weights = predictor.predict(features: np.ndarray) -> WeightPrediction

# Save model
predictor.save(path: str)
```

### WeightPrediction

```python
from adaptive_selfrag.dynamic_weight import WeightPrediction

@dataclass
class WeightPrediction:
    w_rel: float       # Relevance weight
    w_sup: float       # Support weight
    w_use: float       # Utility weight
    threshold: float   # Retrieval threshold (0-1)
    confidence: float  # Prediction confidence (0-1)
```

---

## Critique-Guided Module

### MultiPassSelfRAG

```python
from adaptive_selfrag.critique_guided import MultiPassSelfRAG, MultiPassConfig

config = MultiPassConfig(
    max_passes: int = 3,
    confidence_threshold: float = 0.7,
    domain: str = "general",  # or "legal"
    enable_answer_patching: bool = True,
    retrieval_top_k: int = 5,
    strict_mode: bool = False,
    use_llm_rewriter: bool = False,
)

pipeline = MultiPassSelfRAG(
    retriever: Callable[[str, int], Tuple[List[str], List[float]]],
    generator: Callable[[str, List[str]], Tuple[str, Dict[str, float]]],
    config: MultiPassConfig = None,
    llm_client: object = None,
)

# Single query
result = pipeline.infer(query: str) -> MultiPassResult

# Batch
results = pipeline.batch_infer(queries: List[str]) -> List[MultiPassResult]
```

### MultiPassResult

```python
@dataclass
class MultiPassResult:
    original_query: str
    final_answer: str
    passes: List[PassResult]
    was_refined: bool
    improvement_score: float
    total_retrievals: int
    
    @property
    def num_passes(self) -> int
    
    @property
    def final_critique(self) -> Optional[CritiqueSignal]
    
    def get_all_passages(self) -> List[str]
```

### CritiqueAnalyzer

```python
from adaptive_selfrag.critique_guided import CritiqueAnalyzer, LegalCritiqueAnalyzer

analyzer = CritiqueAnalyzer(
    confidence_threshold: float = 0.6,
    strict_mode: bool = False
)

# Analyze text
signal = analyzer.analyze(
    generated_text: str,
    critique_scores: Optional[Dict[str, float]] = None
) -> CritiqueSignal

# Decide action
decision = analyzer.decide(
    critique: CritiqueSignal,
    query: str,
    passages: List[str]
) -> RetrievalDecision
```

### CritiqueSignal

```python
@dataclass
class CritiqueSignal:
    category: CritiqueCategory
    confidence: float
    evidence_gaps: List[str]
    contradictions: List[str]
    missing_aspects: List[str]
    raw_text: str
    
    def requires_second_pass(self) -> bool
    def get_recommended_action(self) -> RetrievalAction
```

### CritiqueCategory (Enum)

```python
class CritiqueCategory(Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CONTRADICTED = "contradicted"
    HALLUCINATION_RISK = "hallucination_risk"
    NO_RETRIEVAL_NEEDED = "no_retrieval_needed"
    UNKNOWN = "unknown"
```

### VectorRetriever

```python
from adaptive_selfrag.critique_guided import VectorRetriever

retriever = VectorRetriever(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    passages: Optional[List[str]] = None,
    device: Optional[str] = None,
)

# Add passages
retriever.add_passages(passages: List[str], metadata: Optional[List[Dict]] = None)

# Retrieve
passages, scores = retriever.retrieve(query: str, top_k: int = 5)

# Or as callable
passages, scores = retriever(query, top_k)

# Save/load index
retriever.save(path: str)
retriever = VectorRetriever.load(path: str)
```

### Query Rewriters

```python
from adaptive_selfrag.critique_guided import (
    RuleBasedQueryRewriter,
    LLMQueryRewriter,
    HybridQueryRewriter,
    LegalQueryRewriter,
)

rewriter = RuleBasedQueryRewriter()

refined_query = rewriter.rewrite(
    original_query: str,
    decision: RetrievalDecision,
    passages: List[str],
    answer: str,
) -> str
```

---

## Self-RAG Integration Module

### RealSelfRAGEvaluator

```python
from adaptive_selfrag.selfrag_integration import RealSelfRAGEvaluator

evaluator = RealSelfRAGEvaluator(
    model_name: str = "selfrag/selfrag_llama2_7b",
    device: str = "auto",
    load_in_4bit: bool = True,
)

# Evaluate with specific weights
result = evaluator.evaluate(
    query: str,
    weights: Dict[str, float],  # {'w_rel': 1.0, 'w_sup': 1.0, 'w_use': 0.5}
) -> Dict
```

---

## Training Module

### WeightPredictorTrainer

```python
from adaptive_selfrag.training import WeightPredictorTrainer

trainer = WeightPredictorTrainer(
    model: DynamicWeightPredictor,
    learning_rate: float = 0.001,
    epochs: int = 50,
    batch_size: int = 16,
)

trainer.train(
    train_data: Dataset,
    val_data: Dataset,
    output_dir: str,
)
```

### DataCollector

```python
from adaptive_selfrag.training import DataCollector

collector = DataCollector(evaluator=evaluator)

training_data = collector.collect(
    queries: List[str],
    output_path: str,
)
```
