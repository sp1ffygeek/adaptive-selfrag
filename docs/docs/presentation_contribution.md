# Contribution 2: Critique-Guided Multi-Pass Retrieval

**Adaptive Self-RAG – Part 2**

*10-Minute Presentation*

---

## Slide 1: Recap – Where We Left Off

### Contribution 1: Dynamic Weight Prediction ✓

- Self-RAG uses fixed weights for critique tokens
- We trained a neural network to predict **query-specific weights**
- 396-dimensional features → optimal (w_rel, w_sup, w_use)
- **Result**: 5-10% improvement over fixed baselines

### But there's another limitation...

---

## Slide 2: The Problem

### Self-RAG's Single-Pass Limitation

```
Query → Retrieve → Generate → Critique → Done
                                  ↓
                    "Partially supported"
                    "Insufficient evidence"
                                  ↓
                         ¯\_(ツ)_/¯  (still returns same answer)
```

**Self-RAG generates critiques but doesn't act on them.**

When the model says "I don't have enough evidence," it still returns the answer anyway.

---

## Slide 3: Why This Matters

### Real-World Impact

| Critique Signal | What It Means | Current Behavior |
|-----------------|---------------|------------------|
| "Partially supported" | Missing evidence | Returns incomplete answer |
| "Insufficient evidence" | Can't verify claim | Returns unverified answer |
| "Contradicted" | Sources conflict | Returns confused answer |

### Especially Critical For:
- **Legal/Regulatory domains** – wrong citations have consequences
- **Medical information** – incomplete evidence is dangerous
- **Compliance mapping** – must cite correct articles/sections

---

## Slide 4: Our Solution

### Critique-Guided Second-Pass Retrieval

**Key Insight**: Use critique tokens as a *control signal* for retrieval, not just scoring.

```
Query → Pass 1 → Critique Analysis → Decision
                        ↓
         [If insufficient/partial/contradicted]
                        ↓
              Query Rewriting
                        ↓
         Pass 2 → Better Evidence → Final Answer
```

**The model gets a second chance with a refined query.**

---

## Slide 5: Pipeline Architecture

```
┌────────────────────────────────────────────────────┐
│                     PASS 1                         │
│  Query → Retrieve top-k → Generate → Critique      │
└────────────────────────────────────────────────────┘
                         ↓
┌────────────────────────────────────────────────────┐
│              CRITIQUE ANALYZER                     │
│  • Parse critique tokens                           │
│  • Classify: SUPPORTED | PARTIAL | INSUFFICIENT   │
│  • Extract evidence gaps                           │
└────────────────────────────────────────────────────┘
                         ↓
              ┌─────────────────────┐
              │   SUPPORTED?        │
              │   Yes → Return      │
              │   No  → Continue    │
              └─────────────────────┘
                         ↓
┌────────────────────────────────────────────────────┐
│              QUERY REWRITER                        │
│  • Add emphasis terms from gaps                    │
│  • Apply domain filters                            │
│  • Require authoritative sources                   │
└────────────────────────────────────────────────────┘
                         ↓
┌────────────────────────────────────────────────────┐
│                     PASS 2                         │
│  Refined Query → Retrieve → Regenerate            │
└────────────────────────────────────────────────────┘
```

---

## Slide 6: Critique Categories & Actions

| Category | Detection Pattern | Action |
|----------|------------------|--------|
| **SUPPORTED** | `[Fully supported]` | ✅ Accept answer |
| **PARTIALLY_SUPPORTED** | `[Partially supported]` | 🔄 Rewrite query |
| **INSUFFICIENT_EVIDENCE** | `[No support]`, "cannot find" | 🔄 Expand query |
| **CONTRADICTED** | "contradicts", "conflicts" | 🔄 Strict rewrite |
| **HALLUCINATION_RISK** | `[Utility:1-2]` | 🔄 Strict rewrite |

### Decision Logic:
```python
if critique.category == SUPPORTED:
    return answer  # Done
else:
    refined_query = rewrite(query, critique)
    return second_pass(refined_query)  # Try again
```

---

## Slide 7: Query Rewriting Strategies

### Three Strategies Based on Critique Type:

**1. Standard Rewrite** (Partial Support)
```
Original: "What are GDPR deletion requirements?"
Gaps:     ["article numbers", "retention period"]
     ↓
Refined:  "What are GDPR deletion requirements? 
           including specific article numbers, 
           addressing retention period"
```

**2. Strict Rewrite** (Contradiction)
```
Original: "Can data be processed without consent?"
     ↓
Refined:  "Can data be processed without consent?
           authoritative primary source
           resolving conflict Article 6 vs Article 9"
```

**3. Expand Query** (Insufficient Evidence)
```
Original: "What security controls are required?"
     ↓
Refined:  "What security controls are required?
           or related to technical measures
           including alternatives and related provisions"
```

---

## Slide 8: Example Walkthrough

### Query: "What are GDPR Article 17 deletion requirements?"

**Pass 1:**
- Retrieved: Generic GDPR passages
- Generated: "Data subjects have deletion rights..."
- Critique: `[Partially supported]` – missing specific subsections
- **Decision: Rewrite needed**

**Query Rewriting:**
- Gap detected: "specific article numbers"
- Refined: "GDPR Article 17 deletion requirements including 17(1)(a), 17(3) exceptions"

**Pass 2:**
- Retrieved: Article 17(1)(a), 17(3) passages
- Generated: Complete answer with specific citations
- Critique: `[Fully supported]`
- **Decision: Accept**

**Result:** More accurate, properly cited answer

---

## Slide 9: Legal Domain Specialization

### Why Legal/Regulatory Matters

| Challenge | Our Solution |
|-----------|-------------|
| Must cite correct Article/Section | LegalCritiqueAnalyzer detects missing citations |
| Multiple frameworks (GDPR, HIPAA, DORA) | Auto-detects regulatory framework |
| Conflicting provisions | Strict rewrite requires authoritative source |

### Specialized Components:
- `LegalCritiqueAnalyzer` – Legal-specific critique patterns
- `LegalQueryRewriter` – Adds citation requirements automatically

```python
# Automatically adds:
# "with specific article and section references"
# when regulatory framework detected
```

---

## Slide 10: Summary

### What We Did
Extended Self-RAG with **critique-guided second-pass retrieval**

### Why It Matters
- Self-RAG's critiques are **wasted potential**
- Single-pass retrieval **fails on complex queries**
- Legal/compliance domains **need accurate citations**

### How It Works
1. Analyze critique tokens after generation
2. Detect evidence gaps, contradictions
3. Rewrite query to address gaps
4. Retrieve again with refined query
5. Return better-supported answer

### Key Innovation
**Critique tokens become a control signal for retrieval, not just scoring.**

---

## Slide 11: Two Contributions Together

```
┌─────────────────────────────────────────────────────────────┐
│                    Adaptive Self-RAG                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Contribution 1              Contribution 2                 │
│  ┌─────────────────┐        ┌─────────────────────────┐    │
│  │ Dynamic Weight  │        │ Critique-Guided         │    │
│  │ Prediction      │        │ Multi-Pass Retrieval    │    │
│  │                 │        │                         │    │
│  │ Query → Optimal │        │ Critique → Query Rewrite│    │
│  │ Weights         │        │ → Second Retrieval      │    │
│  └─────────────────┘        └─────────────────────────┘    │
│         ↓                            ↓                      │
│  Better scoring of          Better evidence when            │
│  retrieved passages         first pass insufficient         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Together: Adaptive retrieval that tunes weights AND retries when needed.

---

## Questions?

**Repository:** github.com/yourusername/adaptive-selfrag

**Key Files:**
- `critique_guided/critique_analyzer.py` – Parse critique tokens
- `critique_guided/query_rewriter.py` – Refine queries
- `critique_guided/multi_pass_inference.py` – Pipeline orchestration

---

*Thank you!*
