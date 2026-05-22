# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **Pattern-Based Design & Evaluation System** that implements pattern-aware design using retrieval, composition, and evaluation instead of raw generation. The system follows the philosophy: `Problem → Pattern Retrieval → Pattern Composition → Evaluation → Refinement`.

## Core Architecture

### End-to-End Workflow

The system orchestrates a complete pattern-based design flow through these layers:

1. **Pattern Schema** (`patterns/schema.py`) - Defines pattern structure with components, relationships, constraints, failure modes, and implementations
2. **Pattern Retrieval** (`retrieval/pattern_retrieval.py`, `retrieval/semantic_retriever.py`) - Retrieves relevant patterns using keyword or semantic search
3. **Pattern Composition** (`composition/graph_composer.py`) - Composes patterns using graph algorithms with 4 strategies (Sequential, Parallel, Hierarchical, Layered)
4. **Evaluation** (`evaluation/evaluator.py`) - Aegis-style evaluation checking completeness, constraints, failure modes, and compatibility
5. **Interpretability** (`interpretability/`) - Behavioral and mechanistic analysis of LLM outputs
6. **API Orchestrator** (`api/pattern_system.py`) - Main system that coordinates all layers

### LLM Integration Architecture

The system integrates LLMs at specific integration points (NOT for generation):

- **Retrieval Reasoning** - Explain why patterns match queries
- **Constraint Validation** - Validate pattern constraints against user requirements
- **Composition Strategy** - Select optimal composition strategy (Sequential/Parallel/Hierarchical/Layered)
- **Evaluation Suggestions** - Generate improvement suggestions based on evaluation

Configuration: `config/llm_config.yaml` (defaults to Ollama with llama3.2:3b)
Supported providers: Ollama (local), Claude CLI, OpenAI

LLM clients use disk-based caching (`diskcache`) to avoid redundant API calls. Cache location: `.llm_cache/`

### Graph Composition System

The `GraphComposer` (`composition/graph_composer.py`) uses NetworkX for:
- Dependency resolution between pattern components
- Cycle detection in composition graphs
- Pattern compatibility checking
- Multi-objective optimization

Four composition strategies available:
- **SEQUENTIAL**: Patterns execute one after another (default)
- **PARALLEL**: Independent patterns execute in parallel
- **HIERARCHICAL**: Nested pattern structure with root/child relationships
- **LAYERED**: Patterns organized in execution layers with cross-layer connections

### Interpretability Framework

Three-layer interpretability system:

1. **Behavioral Analysis** (`interpretability/behavioral_analyzer.py`)
   - Hallucination detection (checks if generated components exist in retrieved patterns)
   - Sycophancy detection (agreement bias)
   - Constraint validation adherence

2. **Mechanistic Analysis** (`interpretability/mechanistic_analyzer.py`)
   - Attention pattern analysis (TransformerLens-ready)
   - Token attribution (Captum)
   - Activation tracing

3. **Integration Hooks** (`interpretability/interpretability_hooks.py`)
   - 4 hook points: post-retrieval, post-selection, post-composition, post-evaluation
   - Allows plugging analyzers into the workflow

## Common Commands

### Setup & Installation

```bash
# Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Running the System

```bash
# Generate sample patterns (run this first!)
cd patterns && python sample_patterns.py

# Test pattern retrieval
cd retrieval && python pattern_retrieval.py

# Test evaluation
cd evaluation && python evaluator.py

# Run complete system workflow
cd api && python pattern_system.py

# Run comprehensive demo with all features
python run_full_demo.py
```

### Interactive Dashboard

```bash
# Quick launch (auto-generates data if missing)
./launch_dashboard.sh

# Or manually:
streamlit run dashboard/app.py
```

Dashboard available at `http://localhost:8501`

### Testing

```bash
# LLM integration test
python test_llm_integration.py

# Multi-model comparison
python test_multiple_models.py

# Phase-specific interpretability tests
python test_phase1_interpretability.py  # Retrieval & selection
python test_phase2_interpretability.py  # Composition
python test_phase3_interpretability.py  # Evaluation

# Real patterns comprehensive test
python test_real_patterns_comprehensive.py
```

## Development Guidelines

### Core Constraints (from CLAUDE_PATTERN_SYSTEM_DIRECTIVE.md)

**MUST:**
- Use retrieved patterns as basis for all designs (never invent patterns)
- Output structured JSON for designs
- Include failure modes and constraints in all patterns
- Evaluate every design using Aegis-style scoring

**MUST NOT:**
- Invent patterns not present in retrieval
- Produce vague or generic architectures
- Skip evaluation
- Over-engineer beyond requirements

### Adding New Patterns

Patterns must follow the schema in `patterns/schema.py`:

```python
from patterns.schema import Pattern, PatternImplementation, PatternLibrary

pattern = Pattern(
    id="unique_pattern_id",
    name="Human Readable Name",
    problem_type="error_handling|concurrency|state_management|...",
    components=["Component1", "Component2"],
    relationships=[
        {"from": "Component1", "to": "Component2", "type": "uses"}
    ],
    constraints=["Must be thread-safe", "Requires timeout configuration"],
    failure_modes=["Queue overflow", "Deadlock"],
    tradeoffs=["Throughput vs Memory", "Latency vs Reliability"],
    implementations=PatternImplementation(
        python="# Python implementation code",
        go="// Go implementation code",
        typescript="// TypeScript implementation code"
    )
)

# Add to library
library = PatternLibrary.load("patterns/pattern_library.json")
library.add_pattern(pattern)
library.save("patterns/pattern_library.json")
```

### Modifying Evaluation Criteria

Evaluation logic in `evaluation/evaluator.py`:

- Severity weights: `low: 0.05, medium: 0.15, high: 0.30, critical: 0.50`
- Risk levels: `LOW` (no critical), `MEDIUM` (1 high or 3+ medium), `HIGH` (2+ high), `CRITICAL` (any critical)
- Score calculation: `score = max(0.0, 1.0 - total_deduction)`

### LLM Configuration

Edit `config/llm_config.yaml` to:
- Enable/disable LLM integration points
- Switch between Ollama/Claude CLI/OpenAI
- Configure model-specific parameters (temperature, max_tokens, timeout)
- Enable/disable caching

Fallback behavior: All LLM integration points gracefully fallback to deterministic methods if LLM unavailable.

### Experiment Framework

Location: `experiments/experiment_runner.py`

Four experiment types implemented:
1. **Hallucination Detection** - Measures invented vs retrieved components
2. **Constraint Adherence** - Validates pattern constraint satisfaction
3. **Sycophancy Detection** - Measures agreement bias
4. **RAG Grounding** - Compares RAG vs no-RAG performance

Each experiment supports A/B testing with statistical significance (p-values).

## File Organization

### Module Import Pattern

Most modules use relative imports with path manipulation:
```python
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'patterns'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
```

This allows running modules from any directory level.

### Output Files

Generated output files (excluded from git):
- `output_*.json` - Analysis results from demos/tests
- `design_output_*.json` - Design outputs from api/pattern_system.py
- `*_results.json` - Test/experiment results
- `*.log` - Execution logs

### Cache Directories

- `.llm_cache/` - Disk cache for LLM responses (persistent across runs)
- `.test_cache/` - Test-specific cache
- `.chroma_*/` - ChromaDB vector store (if using semantic retrieval)

## Key Dependencies

### Core System
- `pydantic>=2.0` - Schema validation
- `networkx>=3.1` - Graph algorithms for composition
- `sentence-transformers>=2.2.0` - Semantic embeddings

### LLM Integration
- `ollama>=0.1.0` - Local LLM integration
- `diskcache>=5.6.3` - LLM response caching
- `pyyaml>=6.0.1` - Config file parsing

### Interpretability
- `torch>=2.0.0` - Deep learning framework
- `transformer-lens>=1.14.0` - Mechanistic interpretability
- `captum>=0.6.0` - Attribution methods
- `bertviz>=1.4.0` - Attention visualization

### Dashboard
- `streamlit>=1.28.0` - Interactive web dashboard
- `plotly>=5.14.0` - Interactive charts

### Optional
- `chromadb>=0.4.0` - Vector database (for semantic retrieval)
- `pygraphviz>=1.11` - Graph visualization

## System Output Format

All design responses follow this structure:

```json
{
  "problem": "problem description",
  "retrieved_patterns": [
    {"id": "...", "name": "...", "score": 0.8, "reasoning": "..."}
  ],
  "selected_patterns": [
    {"id": "...", "name": "...", "problem_type": "...", "score": 0.9}
  ],
  "composition": {
    "nodes": [{"id": "...", "type": "pattern|component", "name": "..."}],
    "edges": [{"from": "...", "to": "...", "type": "contains|flows_to"}],
    "justification": "why this composition works"
  },
  "evaluation": {
    "score": 0.85,
    "issues": [
      {"severity": "medium", "description": "...", "suggestion": "..."}
    ],
    "suggestions": ["..."],
    "risk_level": "low|medium|high|critical"
  }
}
```

## Evaluation Scoring System

- **1.0**: Perfect design, no issues
- **0.8-0.9**: Good design with minor issues
- **0.6-0.7**: Workable design with some concerns
- **< 0.6**: Significant problems requiring attention

## Pattern Library

Current patterns in `patterns/pattern_library.json` (21 total):

- **Concurrency / messaging**: Producer-Consumer, Publish-Subscribe, Request-Response
- **Resilience / error handling**: Circuit Breaker, Retry with Exponential Backoff, Bulkhead, Rate Limiter
- **State / data**: Saga, Event Sourcing, CQRS, Repository, Cache-Aside
- **Distributed systems**: Leader Election, Sharding, Two-Phase Commit, Strangler Fig
- **Behavioral / structural / creational (GoF)**: Observer, Adapter, Decorator, Singleton, Factory

Each pattern includes concrete implementations in Python, Go, and TypeScript.

## Testing Philosophy

Tests follow a phase-based approach:
- **Phase 1**: Retrieval and selection interpretability
- **Phase 2**: Composition interpretability
- **Phase 3**: Evaluation interpretability

Each phase has dedicated integration tests that verify both functionality and interpretability hooks.

---

## Behavioral Guidelines

> Sourced from `karpathy-claude.md`. Bias toward caution over speed; for trivial tasks use judgment.

**1. Think Before Coding** — State assumptions explicitly. If uncertain, ask. If multiple interpretations exist, present them — don't pick silently. If a simpler approach exists, say so.

**2. Simplicity First** — Minimum code that solves the problem. No features beyond what was asked. No abstractions for single-use code. No error handling for impossible scenarios.

**3. Surgical Changes** — Touch only what you must. Don't refactor adjacent code. Match existing style. Remove only imports/vars/functions that YOUR changes made unused.

**4. Goal-Driven Execution** — Transform tasks into verifiable goals. For multi-step tasks state a brief plan with explicit verify steps. The verifier for this project is `pytest` + the phase-based interpretability tests.

## Agent Skills

Skills from `/home/damir/PORTFOLIO/skills/` most useful here:

| Invoke | When to use |
|--------|-------------|
| `/diagnose` | When a retrieval, composition, or evaluation phase produces wrong results |
| `/zoom-out` | When navigating between retrieval → composition → evaluation pipeline layers |
| `/improve-codebase-architecture` | When modules start feeling shallow (interface ≈ implementation) |
| `/tdd` | Adding new pattern types or evaluation criteria |
| `/prototype` | Exploring a new composition strategy or interpretability hook |
| `/handoff` | Before ending a long session — compact context for next agent |
