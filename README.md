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
├── patterns/                     # Pattern definitions
│   ├── schema.py                 # Pattern data structure
│   ├── sample_patterns.py        # Sample pattern library
│   └── pattern_library.json      # Serialized patterns
├── retrieval/                    # Pattern retrieval
│   ├── pattern_retrieval.py      # Basic retrieval
│   └── semantic_retriever.py     # ✨ Semantic embeddings
├── composition/                  # Pattern composition
│   └── graph_composer.py         # ✨ Graph-based composer
├── evaluation/                   # Design evaluation
│   └── evaluator.py              # Aegis-style evaluation
├── interpretability/             # ✨ LLM interpretability
│   ├── behavioral_analyzer.py    # Hallucination, sycophancy
│   ├── mechanistic_analyzer.py   # Attention, attribution
│   └── interpretability_hooks.py # Integration hooks
├── experiments/                  # ✨ Experiment framework
│   └── experiment_runner.py      # A/B testing
├── dashboard/                    # ✨ Interactive dashboard
│   ├── app.py                    # Streamlit dashboard
│   └── README.md                 # Dashboard docs
├── api/                          # End-to-end workflow
│   └── pattern_system.py         # Main orchestrator
├── run_full_demo.py              # ✨ Comprehensive demo
└── launch_dashboard.sh           # ✨ Quick launch script
```

**✨ New**: Full interpretability framework, semantic retrieval, graph composition, experiments, and interactive dashboard!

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

### Option 1: Interactive Dashboard (Recommended) 🎨

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run comprehensive demo (generates analysis data)
python run_full_demo.py

# 3. Launch interactive dashboard
./launch_dashboard.sh
# Or manually: streamlit run dashboard/app.py
```

**Dashboard opens at**: `http://localhost:8501`

**Features**:
- 📊 Overview with score gauges
- 🔍 Pattern retrieval visualization
- 🔗 Interactive composition graph
- 🧠 Behavioral analysis (hallucination, sycophancy)
- 🧪 Experiment results comparison

### Option 2: Command Line

#### 1. Create Sample Patterns

```bash
cd patterns
python sample_patterns.py
```

This creates `pattern_library.json` with sample patterns:
- Producer-Consumer Pattern
- Circuit Breaker Pattern
- Retry with Exponential Backoff
- Saga Pattern

#### 2. Test Pattern Retrieval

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

#### 3. Test Evaluation

```bash
cd evaluation
python evaluator.py
```

Evaluates individual patterns and compositions.

#### 4. Run Complete System

```bash
# Full demo with interpretability
python run_full_demo.py

# Or basic API demo
cd api
python pattern_system.py
```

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

## 🎯 Features Implemented

### ✅ Advanced Retrieval (`retrieval/semantic_retriever.py`)
- ✓ Semantic embeddings with sentence-transformers (all-MiniLM-L6-v2)
- ✓ Vector DB integration (ChromaDB with in-memory fallback)
- ✓ Hybrid search (70% semantic + 30% keyword)
- ✓ Cosine similarity search with auto-generated explanations

### ✅ Graph Composition (`composition/graph_composer.py`)
- ✓ 4 composition strategies: Sequential, Parallel, Hierarchical, Layered
- ✓ NetworkX-based dependency resolution
- ✓ Cycle detection and graph validation
- ✓ Pattern compatibility checking

### ✅ Interpretability (`interpretability/`)
- ✓ **Behavioral Analysis**: Hallucination detection, sycophancy, constraint validation
- ✓ **Mechanistic Analysis**: Attention patterns (TransformerLens-ready), token attribution
- ✓ **Integration Hooks**: 4 hook points (post-retrieval, post-selection, post-composition, post-evaluation)

### ✅ Experiments (`experiments/experiment_runner.py`)
- ✓ 4 experiment types: Hallucination, Constraint Adherence, Sycophancy, RAG Grounding
- ✓ A/B testing with control/treatment groups
- ✓ Statistical significance testing (p-values)
- ✓ Comprehensive metrics collection

### ✅ Interactive Dashboard (`dashboard/app.py`)
- ✓ Streamlit-based web interface
- ✓ Real-time visualization of all analyses
- ✓ Interactive graph rendering
- ✓ Score gauges and metrics panels

## 🔮 Future Enhancements

Potential next steps:

1. **Production Deployment**
   - FastAPI REST endpoints
   - Authentication and API keys
   - Rate limiting and caching (Redis)

2. **Enhanced Visualizations**
   - Real-time attention heatmaps (BertViz)
   - Activation plots and layer progression
   - 3D graph visualization

3. **Pattern Learning**
   - Learn new patterns from successful designs
   - Automatic pattern discovery from code repositories
   - Transfer learning for domain-specific embeddings

4. **Multi-Model Support**
   - Compare GPT-2, GPT-Neo, LLaMA models
   - Model ensemble for pattern selection
   - Fine-tuning on pattern corpus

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
