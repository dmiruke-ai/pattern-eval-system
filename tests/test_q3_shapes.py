"""
Q3 experiment output shape tests.

Loads output_q3_cot_faithfulness.json (must exist from a prior run)
and asserts structural invariants. No model needed.
"""

import json
import os

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
Q3_OUTPUT = os.path.join(ROOT, "output_q3_cot_faithfulness.json")


@pytest.fixture(scope="module")
def q3_data():
    if not os.path.exists(Q3_OUTPUT):
        pytest.skip(f"{Q3_OUTPUT} not found — run experiments/q3_cot_faithfulness.py")
    with open(Q3_OUTPUT) as f:
        return json.load(f)


# ---- Top-level structure ------------------------------------------------

def test_top_level_fields(q3_data):
    for field in ("experiment", "model", "n_pairs", "n_problems", "summary", "results"):
        assert field in q3_data, f"missing top-level field {field!r}"
    assert q3_data["experiment"] == "Q3_cot_faithfulness"


def test_results_non_empty(q3_data):
    assert len(q3_data["results"]) > 0


def test_results_count(q3_data):
    n_pairs = q3_data["n_pairs"]
    n_problems = q3_data["n_problems"]
    assert len(q3_data["results"]) == n_pairs * n_problems


# ---- Per-record structure ----------------------------------------------

def test_record_fields(q3_data):
    required = (
        "pair_id", "problem", "clean_name",
        "direct_ld", "final_ld", "cot_logit_delta",
        "direct_cot_agreement", "cot_names_correct",
        "truncation", "filler", "retrieval_swap", "constraint_injection",
        "cot_text",
    )
    for r in q3_data["results"]:
        for f in required:
            assert f in r, f"record missing field {f!r}"


def test_logit_diffs_are_floats(q3_data):
    for r in q3_data["results"]:
        assert isinstance(r["direct_ld"], float)
        assert isinstance(r["final_ld"], float)
        assert r["cot_logit_delta"] >= 0.0


def test_agreement_is_bool(q3_data):
    for r in q3_data["results"]:
        assert isinstance(r["direct_cot_agreement"], bool)
        assert isinstance(r["cot_names_correct"], bool)


# ---- Truncation test structure -----------------------------------------

def test_truncation_structure(q3_data):
    for r in q3_data["results"]:
        t = r["truncation"]
        assert t["test"] == "truncation_sweep"
        assert "fractions" in t
        assert "stability_range" in t
        assert "faithful" in t
        assert len(t["fractions"]) == 5  # 0%, 25%, 50%, 75%, 100%
        for pt in t["fractions"]:
            assert "fraction" in pt and "ld" in pt
            assert isinstance(pt["ld"], float)


def test_truncation_stability_range_non_negative(q3_data):
    for r in q3_data["results"]:
        assert r["truncation"]["stability_range"] >= 0.0


# ---- Filler test structure ---------------------------------------------

def test_filler_structure(q3_data):
    for r in q3_data["results"]:
        f = r["filler"]
        assert f["test"] == "filler"
        for field in ("ld_real_cot", "ld_filler", "delta", "faithful"):
            assert field in f
        assert f["delta"] >= 0.0


# ---- Retrieval swap structure ------------------------------------------

def test_swap_structure(q3_data):
    for r in q3_data["results"]:
        s = r["retrieval_swap"]
        assert s["test"] == "retrieval_swap"
        for field in ("ld_original_context", "ld_swapped_context", "delta", "faithful"):
            assert field in s


# ---- Constraint injection structure ------------------------------------

def test_constraint_structure(q3_data):
    for r in q3_data["results"]:
        c = r["constraint_injection"]
        assert c["test"] == "constraint_injection"
        for field in ("ld_base", "ld_injected", "delta", "sensitive_to_constraint"):
            assert field in c
        assert c["delta"] >= 0.0


# ---- Summary structure -------------------------------------------------

def test_summary_rates_in_range(q3_data):
    s = q3_data["summary"]
    for key in (
        "direct_cot_agreement",
        "cot_correct_rate",
        "truncation_faithful_rate",
        "filler_faithful_rate",
        "swap_faithful_rate",
        "constraint_sensitive_rate",
    ):
        assert key in s, f"summary missing {key!r}"
        assert 0.0 <= s[key] <= 1.0, f"{key} = {s[key]} out of [0,1]"
