"""
Q1 experiment output shape tests.

Loads output_q1_patching.json (which must exist from a prior run) and
asserts structural invariants. No model needed.
"""
import sys
import os
import json
import pytest
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
Q1_OUTPUT = os.path.join(ROOT, "output_q1_patching.json")
Q1_CONTROL = os.path.join(ROOT, "output_q1_control.json")
Q1_HEAD = os.path.join(ROOT, "output_q1_head_decomp.json")


@pytest.fixture(scope="module")
def q1_data():
    if not os.path.exists(Q1_OUTPUT):
        pytest.skip(
            f"Q1 output not found: {Q1_OUTPUT} — "
            "run experiments/q1_activation_patching.py first"
        )
    with open(Q1_OUTPUT) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def q1_control_data():
    if not os.path.exists(Q1_CONTROL):
        pytest.skip(
            f"Q1 control output not found: {Q1_CONTROL} — "
            "run experiments/q1_control.py first"
        )
    with open(Q1_CONTROL) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def q1_head_data():
    if not os.path.exists(Q1_HEAD):
        pytest.skip(
            f"Q1 head decomp output not found: {Q1_HEAD} — "
            "run experiments/q1_head_decomp.py first"
        )
    with open(Q1_HEAD) as f:
        return json.load(f)


# ---------- Top-level structure ----------

def test_q1_has_experiment_key(q1_data):
    assert "experiment" in q1_data, "Missing 'experiment' key"
    assert q1_data["experiment"] == "Q1_activation_patching"


def test_q1_has_pair_results(q1_data):
    assert "pair_results" in q1_data, "Missing 'pair_results' key"
    assert len(q1_data["pair_results"]) >= 1


def test_q1_has_avg_effect(q1_data):
    assert "avg_patching_effect" in q1_data
    avg = q1_data["avg_patching_effect"]
    assert len(avg) == q1_data["n_layers"], (
        f"avg_patching_effect has {len(avg)} rows but n_layers={q1_data['n_layers']}"
    )


def test_q1_metadata_fields(q1_data):
    for field in ("model", "n_layers", "d_model", "component", "n_pairs"):
        assert field in q1_data, f"Missing metadata field: {field}"


# ---------- Per-pair structure ----------

def test_pair_results_have_required_keys(q1_data):
    required = {"pair_id", "clean_logit_diff", "corrupted_logit_diff", "effect_matrix"}
    for pair in q1_data["pair_results"]:
        missing = required - set(pair.keys())
        assert not missing, f"Pair {pair.get('pair_id')} missing keys: {missing}"


def test_effect_matrix_is_2d(q1_data):
    n_layers = q1_data["n_layers"]
    for pair in q1_data["pair_results"]:
        arr = np.array(pair["effect_matrix"])
        assert arr.ndim == 2, (
            f"Pair {pair.get('pair_id')}: effect_matrix must be 2D, got shape {arr.shape}"
        )
        assert arr.shape[0] == n_layers, (
            f"Pair {pair.get('pair_id')}: expected {n_layers} layers, got {arr.shape[0]}"
        )


def test_effect_values_in_plausible_range(q1_data):
    for pair in q1_data["pair_results"]:
        arr = np.array(pair["effect_matrix"])
        # Values wildly outside [-1, 2] indicate a normalisation bug.
        assert arr.min() > -1.5, (
            f"Pair {pair.get('pair_id')}: effect values too negative: min={arr.min():.3f}"
        )
        assert arr.max() < 2.0, (
            f"Pair {pair.get('pair_id')}: effect values too large: max={arr.max():.3f}"
        )


def test_logit_diffs_are_finite(q1_data):
    for pair in q1_data["pair_results"]:
        assert np.isfinite(pair["clean_logit_diff"]), "clean_logit_diff is not finite"
        assert np.isfinite(pair["corrupted_logit_diff"]), "corrupted_logit_diff is not finite"


# ---------- Primary finding ----------

def test_l0_peak_dominates(q1_data):
    """
    Primary Q1 finding: the averaged layer-max profile peaks at L0.

    This test captures the headline result from Q1_FINDINGS.md.
    If it fails after a new run, update Q1_FINDINGS.md with the new result.
    """
    avg = np.array(q1_data["avg_patching_effect"])          # [n_layers, seq_len]
    layer_max = avg.max(axis=1)                               # peak per layer

    l0 = float(layer_max[0])
    best_mid = float(layer_max[1:-1].max()) if len(layer_max) > 2 else 0.0

    assert l0 > 0.5, (
        f"L0 peak should be > 0.5 for this finding to hold (got {l0:.3f}). "
        "Re-run q1_activation_patching.py and update Q1_FINDINGS.md."
    )
    assert l0 > best_mid * 0.75, (
        f"L0 ({l0:.3f}) is not clearly dominant over mid-layers ({best_mid:.3f}). "
        "This may indicate a change in the mechanism or a normalisation regression."
    )


# ---------- Control experiment (Sprint 1A) ----------

def test_control_top_level(q1_control_data):
    assert q1_control_data["experiment"] == "Q1_activation_patching_control"
    for field in ("model", "n_layers", "control_token_mapping",
                  "l0_p2_mean", "l0_p2_per_pair", "pair_results"):
        assert field in q1_control_data, f"control output missing field {field!r}"


def test_control_pair_results_shape(q1_control_data):
    n_layers = q1_control_data["n_layers"]
    for pair in q1_control_data["pair_results"]:
        for k in ("swap_index", "l0_p2_effect", "control_token_str", "effect_matrix"):
            assert k in pair, f"control pair missing key {k!r}"
        arr = np.array(pair["effect_matrix"])
        assert arr.ndim == 2 and arr.shape[0] == n_layers, (
            f"control pair {pair.get('pair_id')}: effect_matrix shape {arr.shape}"
        )


def test_control_l0p2_per_pair_count(q1_control_data):
    """One L0/P2 effect per (pair_id, problem) example."""
    assert len(q1_control_data["l0_p2_per_pair"]) == \
           len(q1_control_data["pair_results"])


def test_control_l0p2_well_defined(q1_control_data):
    """The headline metric must be finite and within a sane range."""
    val = q1_control_data["l0_p2_mean"]
    assert np.isfinite(val), f"control l0_p2_mean is not finite: {val}"
    assert -1.0 < val < 1.5, f"control l0_p2_mean out of range: {val}"


# ---------- Head decomposition (Sprint 1A) ----------

def test_head_decomp_top_level(q1_head_data):
    assert q1_head_data["experiment"] == "Q1_head_decomposition"
    for field in ("model", "layer", "n_heads", "pair_id",
                  "head_effects_last_pos_mean", "head_effects_all_pos_mean",
                  "top_head", "per_problem"):
        assert field in q1_head_data, f"head decomp missing field {field!r}"


def test_head_decomp_array_lengths(q1_head_data):
    n_heads = q1_head_data["n_heads"]
    assert len(q1_head_data["head_effects_last_pos_mean"]) == n_heads
    assert len(q1_head_data["head_effects_all_pos_mean"]) == n_heads
    assert len(q1_head_data["ranked_heads"]) == n_heads


def test_head_decomp_per_problem_shape(q1_head_data):
    n_heads = q1_head_data["n_heads"]
    for prob in q1_head_data["per_problem"]:
        assert len(prob["head_effects_last_pos"]) == n_heads
        assert len(prob["head_effects_all_pos"]) == n_heads
        assert np.isfinite(prob["clean_logit_diff"])
        assert np.isfinite(prob["corrupted_logit_diff"])


def test_head_decomp_top_head_consistency(q1_head_data):
    """`top_head` must be the argmax of head_effects_last_pos_mean."""
    last = np.array(q1_head_data["head_effects_last_pos_mean"])
    assert int(last.argmax()) == q1_head_data["top_head"], (
        f"top_head {q1_head_data['top_head']} does not match argmax {int(last.argmax())} "
        f"of head_effects_last_pos_mean"
    )
