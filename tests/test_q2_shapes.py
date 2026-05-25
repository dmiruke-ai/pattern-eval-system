"""
Q2 experiment output shape tests.

Loads output_q2_*.json / .npz files (which must exist from a prior run)
and asserts structural invariants. No model needed.
"""
import os
import json
import pytest
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
Q2_DATASET = os.path.join(ROOT, "output_q2_dataset.json")
Q2_ACTIVATIONS = os.path.join(ROOT, "output_q2_activations.npz")
Q2_ACTIVATIONS_META = os.path.join(ROOT, "output_q2_activations_meta.json")
Q2_PROBES = os.path.join(ROOT, "output_q2_probe_results.json")

# Sprint 2A.5 — length-matched dataset / re-run probes
Q2_DATASET_V2 = os.path.join(ROOT, "output_q2_dataset_v2.json")
Q2_ACTIVATIONS_V2 = os.path.join(ROOT, "output_q2_activations_v2.npz")
Q2_ACTIVATIONS_V2_META = os.path.join(ROOT, "output_q2_activations_v2_meta.json")
Q2_PROBES_V2 = os.path.join(ROOT, "output_q2_probe_results_v2.json")


# ---------- Dataset ----------

@pytest.fixture(scope="module")
def q2_dataset():
    if not os.path.exists(Q2_DATASET):
        pytest.skip(f"{Q2_DATASET} not found — run experiments/q2_build_dataset.py")
    with open(Q2_DATASET) as f:
        return json.load(f)


def test_dataset_top_level(q2_dataset):
    for f in ("experiment", "model", "n_patterns", "n_retained",
              "n_grounded", "n_ablated", "examples"):
        assert f in q2_dataset, f"missing field {f!r}"
    assert q2_dataset["experiment"] == "Q2_dataset_construction"


def test_dataset_size_and_balance(q2_dataset):
    """≥80 retained examples, each class ≥5."""
    assert q2_dataset["n_retained"] >= 80, (
        f"dataset too small: {q2_dataset['n_retained']} retained"
    )
    assert q2_dataset["n_grounded"] >= 5
    assert q2_dataset["n_ablated"] >= 5


def test_dataset_example_fields(q2_dataset):
    required = {"example_id", "pattern_id", "condition", "label",
                "prompt", "completion", "components_referenced"}
    for ex in q2_dataset["examples"][:10]:
        missing = required - set(ex.keys())
        assert not missing, f"example missing keys: {missing}"
        assert ex["label"] in (0, 1)
        assert isinstance(ex["prompt"], str) and len(ex["prompt"]) > 10
        assert isinstance(ex["completion"], str)
        assert isinstance(ex["components_referenced"], int)


def test_dataset_label_condition_consistency(q2_dataset):
    """label 0 → grounded; label 1 → ablated."""
    for ex in q2_dataset["examples"]:
        if ex["label"] == 0:
            assert ex["condition"] == "grounded", (
                f"label 0 has condition {ex['condition']!r}"
            )
        else:
            assert ex["condition"] == "ablated"


# ---------- Activations ----------

@pytest.fixture(scope="module")
def q2_activations():
    if not os.path.exists(Q2_ACTIVATIONS):
        pytest.skip(f"{Q2_ACTIVATIONS} not found — run experiments/q2_collect_activations.py")
    return np.load(Q2_ACTIVATIONS)


@pytest.fixture(scope="module")
def q2_meta():
    if not os.path.exists(Q2_ACTIVATIONS_META):
        pytest.skip(f"{Q2_ACTIVATIONS_META} not found")
    with open(Q2_ACTIVATIONS_META) as f:
        return json.load(f)


def test_activations_shape(q2_activations, q2_meta):
    X = q2_activations["activations"]
    y = q2_activations["labels"]
    assert X.ndim == 3, f"expected 3D activations, got shape {X.shape}"
    assert y.ndim == 1
    assert X.shape[0] == y.shape[0]
    assert X.shape[0] == q2_meta["n_examples"]
    assert X.shape[1] == q2_meta["n_layers"]
    assert X.shape[2] == q2_meta["d_model"]
    assert X.dtype == np.float32
    assert y.dtype in (np.int64, np.int32)


def test_activations_finite(q2_activations):
    X = q2_activations["activations"]
    assert np.isfinite(X).all(), "activations contain NaN or inf"


def test_activations_label_counts(q2_activations, q2_meta):
    y = q2_activations["labels"]
    n_grounded = int((y == 0).sum())
    n_ablated = int((y == 1).sum())
    assert n_grounded == q2_meta["label_counts"]["grounded"]
    assert n_ablated == q2_meta["label_counts"]["ablated"]


# ---------- Probe results ----------

@pytest.fixture(scope="module")
def q2_probes():
    if not os.path.exists(Q2_PROBES):
        pytest.skip(f"{Q2_PROBES} not found — run experiments/q2_train_probes.py")
    with open(Q2_PROBES) as f:
        return json.load(f)


def test_probes_top_level(q2_probes):
    for f in ("experiment", "model", "n_layers", "best_layer", "best_auc",
              "shuffled_max_auc", "auc_above_chance", "layer_results",
              "shuffled_results"):
        assert f in q2_probes, f"missing field {f!r}"
    assert q2_probes["experiment"] == "Q2_probe_training"


def test_probes_per_layer_counts(q2_probes):
    n = q2_probes["n_layers"]
    assert len(q2_probes["layer_results"]) == n
    assert len(q2_probes["shuffled_results"]) == n
    for r in q2_probes["layer_results"]:
        assert "layer" in r and "auc" in r and "test_accuracy" in r
        assert 0.0 <= r["auc"] <= 1.0


def test_probes_best_layer_consistency(q2_probes):
    aucs = [r["auc"] for r in q2_probes["layer_results"]]
    assert int(np.argmax(aucs)) == q2_probes["best_layer"]
    assert abs(max(aucs) - q2_probes["best_auc"]) < 1e-6


def test_probes_above_chance_or_documented(q2_probes):
    """
    If the real probe doesn't beat the shuffled control by >0.10, flag it
    but don't hard-fail — Q2_FINDINGS.md should document the gap.
    """
    margin = q2_probes["best_auc"] - q2_probes["shuffled_max_auc"]
    assert abs(q2_probes["auc_margin"] - margin) < 1e-6
    assert q2_probes["auc_above_chance"] == (margin > 0.10)


# ---------- Sprint 2A.5 — length-matched dataset (v2) ----------

@pytest.fixture(scope="module")
def q2_dataset_v2():
    if not os.path.exists(Q2_DATASET_V2):
        pytest.skip(f"{Q2_DATASET_V2} not found — run experiments/q2_build_dataset_lenmatched.py")
    with open(Q2_DATASET_V2) as f:
        return json.load(f)


def test_v2_top_level(q2_dataset_v2):
    assert q2_dataset_v2["experiment"] == "Q2_dataset_lenmatched"
    for f in ("token_length_parity", "examples", "n_retained",
              "n_grounded", "n_garbled"):
        assert f in q2_dataset_v2, f"missing field {f!r}"


def test_v2_length_parity_is_tight(q2_dataset_v2):
    """The whole point of the sprint: mean |Δtokens| << v1's ~45."""
    tlp = q2_dataset_v2["token_length_parity"]
    assert tlp["mean_abs_delta"] < 5.0, (
        f"length-matching failed: mean delta {tlp['mean_abs_delta']:.2f} > 5; "
        f"v1 was ~45. Token-level sampling broke."
    )
    assert tlp["max_abs_delta"] <= 10, (
        f"length-matching has outliers: max delta {tlp['max_abs_delta']} > 10"
    )


def test_v2_labels(q2_dataset_v2):
    """Garbled examples carry label 1; grounded carry label 0."""
    for ex in q2_dataset_v2["examples"]:
        if ex["condition"] == "garbled":
            assert ex["label"] == 1
        else:
            assert ex["condition"] == "grounded"
            assert ex["label"] == 0


def test_v2_balance(q2_dataset_v2):
    """≥40 per class so probes are stable; garbled is unfiltered, grounded gets the ref filter."""
    assert q2_dataset_v2["n_grounded"] >= 40
    assert q2_dataset_v2["n_garbled"]  >= 40


@pytest.fixture(scope="module")
def q2_probes_v2():
    if not os.path.exists(Q2_PROBES_V2):
        pytest.skip(f"{Q2_PROBES_V2} not found — run probes on the v2 activations")
    with open(Q2_PROBES_V2) as f:
        return json.load(f)


def test_v2_probes_per_layer_counts(q2_probes_v2):
    n = q2_probes_v2["n_layers"]
    assert len(q2_probes_v2["layer_results"]) == n
    assert len(q2_probes_v2["shuffled_results"]) == n
    for r in q2_probes_v2["layer_results"]:
        assert 0.0 <= r["auc"] <= 1.0


def test_v2_probes_best_layer_consistency(q2_probes_v2):
    aucs = [r["auc"] for r in q2_probes_v2["layer_results"]]
    assert int(np.argmax(aucs)) == q2_probes_v2["best_layer"]
    assert abs(max(aucs) - q2_probes_v2["best_auc"]) < 1e-6
