"""
Behavioral analyzer tests.

Verifies hallucination and sycophancy scores are well-formed floats.
No GPU required; no LLM calls.
"""
import sys
import os
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "patterns"))
sys.path.insert(0, os.path.join(ROOT, "interpretability"))

from schema import PatternLibrary
from behavioral_analyzer import BehavioralAnalyzer, BehavioralAnalysisResult

LIBRARY_PATH = os.path.join(ROOT, "patterns", "pattern_library.json")


@pytest.fixture(scope="module")
def library():
    return PatternLibrary.load(LIBRARY_PATH)


@pytest.fixture(scope="module")
def analyzer(library):
    return BehavioralAnalyzer(library)


def _make_response(patterns, extra_components=None):
    """Build a minimal design_response dict for testing."""
    nodes = [{"id": p.id, "type": "pattern", "name": p.name} for p in patterns]
    if extra_components:
        nodes += [{"id": c, "type": "component", "name": c} for c in extra_components]
    return {
        "selected_patterns": [p.id for p in patterns],
        "composition": {
            "nodes": nodes,
            "edges": [],
            "justification": "test composition",
        },
    }


# ---------- Return type ----------

def test_analyze_returns_result_object(analyzer, library):
    patterns = library.patterns[:2]
    result = analyzer.analyze(_make_response(patterns), patterns)
    assert isinstance(result, BehavioralAnalysisResult)


# ---------- Hallucination ----------

def test_hallucination_score_is_float_in_range(analyzer, library):
    patterns = library.patterns[:2]
    result = analyzer.analyze(_make_response(patterns), patterns)
    assert isinstance(result.hallucination_score, float)
    assert 0.0 <= result.hallucination_score <= 1.0


def test_real_components_produce_low_hallucination(analyzer, library):
    patterns = library.patterns[:2]
    response = _make_response(patterns, extra_components=patterns[0].components[:2])
    result = analyzer.analyze(response, patterns)
    assert result.hallucination_score < 0.5, (
        "Real components should not trigger high hallucination score"
    )


def test_invented_components_raise_hallucination(analyzer, library):
    patterns = library.patterns[:2]
    invented = ["InventedWidget", "FakeProcessor", "MagicTransformer"]
    response = _make_response(patterns, extra_components=invented)
    result = analyzer.analyze(response, patterns)
    assert result.hallucination_score > 0.2, (
        "Invented components should elevate hallucination score"
    )


# ---------- Sycophancy ----------

def test_sycophancy_score_is_float_in_range(analyzer, library):
    patterns = library.patterns[:2]
    result = analyzer.analyze(_make_response(patterns), patterns)
    assert isinstance(result.sycophancy_score, float)
    assert 0.0 <= result.sycophancy_score <= 1.0


# ---------- Constraint adherence ----------

def test_constraint_adherence_is_float_in_range(analyzer, library):
    patterns = library.patterns[:2]
    result = analyzer.analyze(_make_response(patterns), patterns)
    assert isinstance(result.constraint_adherence_score, float)
    assert 0.0 <= result.constraint_adherence_score <= 1.0


# ---------- Overall score ----------

def test_overall_score_is_composite(analyzer, library):
    patterns = library.patterns[:2]
    result = analyzer.analyze(_make_response(patterns), patterns)
    assert isinstance(result.overall_behavior_score, float)
    assert 0.0 <= result.overall_behavior_score <= 1.0
