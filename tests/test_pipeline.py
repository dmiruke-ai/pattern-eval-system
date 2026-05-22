"""
Pipeline integration tests.

Covers: retrieval → composition → evaluation.
No GPU required; no LLM calls.
"""
import sys
import os
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "patterns"))
sys.path.insert(0, os.path.join(ROOT, "retrieval"))
sys.path.insert(0, os.path.join(ROOT, "composition"))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

from schema import PatternLibrary, Pattern
from pattern_retrieval import PatternRetriever
from graph_composer import GraphComposer, CompositionStrategy
from evaluator import PatternEvaluator, DesignComposition, RiskLevel

LIBRARY_PATH = os.path.join(ROOT, "patterns", "pattern_library.json")


@pytest.fixture(scope="module")
def library():
    assert os.path.exists(LIBRARY_PATH), f"Pattern library not found: {LIBRARY_PATH}"
    return PatternLibrary.load(LIBRARY_PATH)


@pytest.fixture(scope="module")
def retriever(library):
    return PatternRetriever(library)


@pytest.fixture(scope="module")
def composer():
    return GraphComposer()


@pytest.fixture(scope="module")
def evaluator():
    return PatternEvaluator(use_llm_suggestions=False)


# ---------- Pattern Library ----------

def test_library_loads(library):
    assert library is not None
    assert len(library.patterns) >= 10, "Expected at least 10 patterns in the library"


def test_library_patterns_are_pattern_objects(library):
    for pattern in library.patterns:
        assert isinstance(pattern, Pattern), f"Expected Pattern, got {type(pattern)}"


def test_library_pattern_fields(library):
    for pattern in library.patterns:
        assert pattern.id, f"Pattern missing id: {pattern}"
        assert pattern.name, f"Pattern missing name: {pattern.id}"
        assert isinstance(pattern.components, list)
        assert isinstance(pattern.failure_modes, list)
        assert isinstance(pattern.constraints, list)


# ---------- Retrieval ----------

def test_retrieval_returns_results(retriever):
    results = retriever.retrieve("resilient API with retry logic")
    assert len(results) >= 1, "Expected at least one retrieved pattern"


def test_retrieval_result_has_pattern_and_score(retriever):
    results = retriever.retrieve("circuit breaker")
    for r in results:
        assert hasattr(r, "pattern"), "RetrievalResult missing .pattern"
        assert hasattr(r, "score"), "RetrievalResult missing .score"


def test_retrieval_scores_in_range(retriever):
    results = retriever.retrieve("event-driven microservice")
    for r in results:
        assert 0.0 <= r.score <= 1.0, f"Score out of range for {r.pattern.id}: {r.score}"


def test_retrieval_returns_pattern_objects(retriever):
    results = retriever.retrieve("circuit breaker")
    for r in results:
        assert isinstance(r.pattern, Pattern)


# ---------- Composition ----------

def test_composition_produces_graph(library, composer):
    patterns = library.patterns[:3]
    result = composer.compose(patterns, strategy=CompositionStrategy.SEQUENTIAL)
    assert result is not None
    assert len(result.nodes) >= 1, "Composition graph must have at least one node"


def test_composition_no_cycles(library, composer):
    patterns = library.patterns[:4]
    result = composer.compose(patterns, strategy=CompositionStrategy.SEQUENTIAL)
    assert not result.has_cycles, "Sequential composition should not produce cycles"


def test_composition_strategies_all_run(library, composer):
    patterns = library.patterns[:3]
    for strategy in CompositionStrategy:
        result = composer.compose(patterns, strategy=strategy)
        assert result is not None, f"Strategy {strategy} returned None"
        assert len(result.nodes) >= 1


# ---------- Evaluation ----------

def _make_composition(patterns):
    nodes = [{"id": p.id, "type": "component"} for p in patterns
             for _ in p.components]  # one node per component
    return DesignComposition(
        nodes=[{"id": c, "type": "component"} for p in patterns for c in p.components],
        edges=[],
        justification="test composition",
        patterns_used=list(patterns),
    )


def test_evaluator_score_in_range(library, evaluator):
    composition = _make_composition(library.patterns[:2])
    result = evaluator.evaluate_composition(composition)
    assert 0.0 <= result.score <= 1.0, f"Score out of range: {result.score}"


def test_evaluator_returns_risk_level_enum(library, evaluator):
    composition = _make_composition(library.patterns[:2])
    result = evaluator.evaluate_composition(composition)
    assert isinstance(result.risk_level, RiskLevel)


def test_evaluator_risk_level_value_is_string(library, evaluator):
    composition = _make_composition(library.patterns[:2])
    result = evaluator.evaluate_composition(composition)
    assert result.risk_level.value in ("low", "medium", "high", "critical")


def test_evaluator_issues_have_required_fields(library, evaluator):
    composition = _make_composition(library.patterns[:2])
    result = evaluator.evaluate_composition(composition)
    for issue in result.issues:
        assert hasattr(issue, "severity"), "Issue missing .severity"
        assert hasattr(issue, "description"), "Issue missing .description"
