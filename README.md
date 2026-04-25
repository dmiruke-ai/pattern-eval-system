# Pattern-Based Design & Evaluation System

A minimal implementation of a pattern-aware design framework that uses **retrieval, composition, and evaluation** instead of raw generation.

## 🎯 Core Philosophy

```
Problem → Pattern Retrieval → Pattern Composition → Evaluation → Refinement
```

This system **does NOT generate architectures from scratch**. Instead, it:
- Retrieves relevant patterns from a structured library
- Composes solutions using proven patterns
- Evaluates designs for correctness and safety
- Grounds all outputs in retrieved knowledge

## 📁 Project Structure

```
pattern-eval-system/
├── patterns/
│   ├── schema.py              # Pattern data structure
│   ├── sample_patterns.py     # Sample pattern library
│   └── pattern_library.json   # Serialized patterns
├── retrieval/
│   └── pattern_retrieval.py   # Pattern search & retrieval
├── evaluation/
│   └── evaluator.py           # Aegis-style evaluation
├── api/
│   └── pattern_system.py      # End-to-end workflow
└── CLAUDE_PATTERN_SYSTEM_DIRECTIVE.md  # System specification
```

## 🔧 Components

### 1. Pattern Schema (`patterns/schema.py`)

Defines the structure for design patterns:

```python
{
  "id": "pattern_name",
  "name": "Human-readable name",
  "problem_type": "what problem it solves",
  "components": [],
  "relationships": [],
  "constraints": [],
  "failure_modes": [],
  "tradeoffs": [],
  "implementations": {
    "python": "",
    "go": "",
    "typescript": ""
  }
}
```

**Key Features:**
- Validation of pattern structure
- JSON serialization/deserialization
- Pattern library management

### 2. Pattern Retrieval (`retrieval/pattern_retrieval.py`)

Retrieves relevant patterns based on problem description:

**Input:** Free-form text or code context

**Steps:**
1. Embed input (keyword or semantic)
2. Search pattern library
3. Return top-K patterns with scores

**Output:** Structured pattern set with relevance scores

```python
from pattern_retrieval import PatternRetriever

retriever = PatternRetriever(library, use_simple_matching=True)
results = retriever.retrieve("handle API failures gracefully", top_k=3)
```

### 3. Evaluation Layer (`evaluation/evaluator.py`)

Aegis-style evaluation for pattern compositions:

**Checks:**
- Missing components
- Constraint violations
- Known failure modes
- Pattern incompatibility

**Output:**
```json
{
  "score": 0.75,
  "issues": [...],
  "suggestions": [...],
  "risk_level": "medium"
}
```

### 4. Complete System (`api/pattern_system.py`)

End-to-end workflow orchestration:

```python
from pattern_system import PatternBasedDesignSystem, DesignRequest

system = PatternBasedDesignSystem("patterns/pattern_library.json")

request = DesignRequest(
    problem_description="Build a resilient API client",
    max_patterns=2
)

response = system.design(request)
```

## 🚀 Quick Start

### 1. Create Sample Patterns

```bash
cd patterns
python sample_patterns.py
```

This creates `pattern_library.json` with sample patterns:
- Producer-Consumer Pattern
- Circuit Breaker Pattern
- Retry with Exponential Backoff
- Saga Pattern

### 2. Test Pattern Retrieval

```bash
cd retrieval
python pattern_retrieval.py
```

Example output:
```
Query: I need to handle failures when calling external APIs

1. Circuit Breaker Pattern (score: 0.051)
   Reason: matches problem type 'error_handling'
   Problem type: error_handling
```

### 3. Test Evaluation

```bash
cd evaluation
python evaluator.py
```

Evaluates individual patterns and compositions.

### 4. Run Complete System

```bash
cd api
python pattern_system.py
```

Runs end-to-end design workflow with test cases.

## 📊 Sample Pattern Library

The system includes 4 foundational patterns:

| Pattern | Problem Type | Components | Failure Modes |
|---------|-------------|------------|---------------|
| Producer-Consumer | Concurrency | Producer, Consumer, Queue | Queue overflow, Deadlock |
| Circuit Breaker | Error Handling | Circuit Breaker, State Machine | False positives/negatives |
| Retry w/ Backoff | Error Handling | Retry Logic, Backoff Strategy | Excessive retries |
| Saga | State Management | Orchestrator, Compensations | Partial compensation |

## 🧪 Example Usage

```python
from api.pattern_system import PatternBasedDesignSystem, DesignRequest

# Initialize system
system = PatternBasedDesignSystem("patterns/pattern_library.json")

# Create design request
request = DesignRequest(
    problem_description="Process events asynchronously with error recovery",
    constraints=None,
    max_patterns=3
)

# Generate design
response = system.design(request)

# View results
print(f"Selected: {len(response.selected_patterns)} patterns")
print(f"Evaluation Score: {response.evaluation['score']:.3f}")
print(f"Risk Level: {response.evaluation['risk_level']}")
```

## 🛡️ Evaluation Criteria

The evaluation layer checks:

1. **Completeness**: All pattern components present
2. **Constraints**: Pattern constraints satisfied
3. **Failure Modes**: Known failure modes addressed
4. **Compatibility**: Patterns work together
5. **Implementation**: Error handling, edge cases

Scoring:
- `1.0` - Perfect design
- `0.8-0.9` - Good design, minor issues
- `0.6-0.7` - Workable, some issues
- `< 0.6` - Significant problems

Risk Levels:
- **LOW**: No critical issues
- **MEDIUM**: 1 high or 3+ medium issues
- **HIGH**: 2+ high issues
- **CRITICAL**: Any critical issue

## 🔬 Design Principles

Following the directive:

### ✅ DO:
- Use retrieved patterns as basis for all designs
- Output structured JSON
- Include failure modes and constraints
- Evaluate every design

### ❌ DON'T:
- Invent patterns not in library
- Produce vague architectures
- Skip evaluation
- Over-engineer beyond requirements

## 📝 Adding New Patterns

```python
from patterns.schema import Pattern, PatternImplementation

pattern = Pattern(
    id="my_pattern",
    name="My Pattern Name",
    problem_type="your_problem_type",
    components=["Component1", "Component2"],
    relationships=[
        {"from": "Component1", "to": "Component2", "type": "uses"}
    ],
    constraints=["Must be thread-safe"],
    failure_modes=["Component failure"],
    tradeoffs=["Speed vs accuracy"],
    implementations=PatternImplementation(
        python="# your code here"
    )
)

library.add_pattern(pattern)
library.save("pattern_library.json")
```

## 🎯 Future Enhancements

Potential extensions (not implemented in minimal version):

1. **Advanced Retrieval**
   - Semantic embeddings (sentence-transformers)
   - Vector DB integration (ChromaDB, Pinecone)
   - Hybrid search (keyword + semantic)

2. **Pattern Selection**
   - Constraint-based filtering
   - Compatibility checking
   - Cost-benefit analysis

3. **Composition**
   - Graph-based composition
   - Dependency resolution
   - Automated component mapping

4. **Interpretability**
   - Attention visualization
   - Token attribution
   - Behavioral analysis

5. **Experiments**
   - Agentic degradation testing
   - Sycophancy detection
   - RAG grounding validation

## 📚 References

- See `CLAUDE_PATTERN_SYSTEM_DIRECTIVE.md` for complete specification
- Design patterns based on industry best practices
- Evaluation inspired by Aegis framework principles

## 🤝 Contributing

This is a minimal implementation. To extend:

1. Add patterns to `patterns/sample_patterns.py`
2. Enhance retrieval in `retrieval/pattern_retrieval.py`
3. Add evaluation rules in `evaluation/evaluator.py`
4. Test with `api/pattern_system.py`

## 📄 License

This is a research/educational implementation following the pattern-based design directive.
