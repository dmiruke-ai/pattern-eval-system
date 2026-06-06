"""
Q5 — Coherence Gate vs Relevance Gate: Are L3 and L7 the Same Linear Direction?

Q2 found (Sprint 2D):
  A vs B (grounded vs garbled):        L3 probe AUC=1.00  — coherence gate
  A vs C (grounded vs coherent-wrong): L7 probe AUC≈0.71  — partial relevance gate
  L3 probe applied to A-vs-C condition: AUC=0.29 (chance) — not a relevance gate

Open question: is the L7 relevance direction the SAME vector as the L3 coherence
direction (operating at a different threshold), or are they TWO DISTINCT orthogonal
features in the residual stream?

Experiment design:
  Three prompt conditions:
    A — Grounded:             correct pattern description matches the problem
    B — Garbled:              word-shuffled description (incoherent, length-matched)
    C — Coherent-but-wrong:   different real pattern description for same problem

  Probe training at every layer:
    Probe AB: logistic regression on A vs B → "coherence direction" per layer
    Probe AC: logistic regression on A vs C → "relevance direction" per layer

  Key measurement: cosine_similarity(probe_AB[L], probe_AC[L2]) for all (L, L2) pairs
    → near +1.0: same feature (single grounding axis, different thresholds at L3 vs L7)
    → near  0.0: orthogonal (two distinct circuits: coherence-detection and relevance-detection)
    → near -1.0: anti-correlated (surprising — would mean L7 suppresses L3's signal)

  Primary test cell:
    cosine(probe_AB_L3, probe_AC_L7)   ← the Q2-motivated hypothesis test

Prompts aligned with q2_coherent_irrelevant.py for comparability.

Usage:
    python experiments/q5_coherence_relevance/q5_coherence_vs_relevance.py
    python experiments/q5_coherence_relevance/q5_coherence_vs_relevance.py --model EleutherAI/pythia-410m
    python experiments/q5_coherence_relevance/q5_coherence_vs_relevance.py --samples 30

References:
  PAPERS/feature_geometry/elhage_2022_toy_models_superposition.pdf
  PAPERS/feature_geometry/shai_2024_belief_state_geometry_residual_stream.pdf
  PAPERS/feature_geometry/engels_2024_not_all_features_one_dimensional.pdf
  PAPERS/steering/marks_tegmark_2023_geometry_of_truth.pdf
  PAPERS/steering/zou_2023_representation_engineering.pdf
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig
from patterns.schema import PatternLibrary


# ── Prompt builders (aligned with q2_coherent_irrelevant.py) ─────────────────

def _desc(p) -> str:
    return (
        f"Pattern: {p.name}.\n"
        f"Components: {', '.join(p.components[:3])}.\n"
        f"Constraints: {'; '.join(p.constraints[:2])}."
    )


def build_grounded_prompt(pattern, problem: str) -> str:
    return (
        f"{_desc(pattern)}\n"
        f"Problem: {problem}\n"
        f"Based on the above pattern, the key components needed are:"
    )


def build_garbled_prompt(pattern, problem: str) -> str:
    """
    Condition B: same token budget as grounded, but description is word-shuffled.
    Semantics destroyed while token-level statistics (length, vocab) are preserved.
    """
    desc_words = _desc(pattern).split()
    random.shuffle(desc_words)
    garbled_desc = " ".join(desc_words)
    return (
        f"{garbled_desc}\n"
        f"Problem: {problem}\n"
        f"Based on the above pattern, the key components needed are:"
    )


def build_coherent_wrong_prompt(correct_pattern, wrong_pattern, problem: str) -> str:
    """
    Condition C: different real pattern description — coherent text, wrong retrieval.
    """
    return (
        f"{_desc(wrong_pattern)}\n"
        f"Problem: {problem}\n"
        f"Based on the above pattern, the key components needed are:"
    )


# ── Probe training ────────────────────────────────────────────────────────────

def train_probe(pos_acts: np.ndarray, neg_acts: np.ndarray, cv_folds: int = 5
                ) -> Tuple[float, np.ndarray]:
    """
    Returns (cross-validated AUC, unit-normed probe direction).

    AUC is computed via stratified k-fold cross-validation so it reflects
    out-of-sample generalisation, not in-sample fit. The direction vector is
    extracted by training a final probe on the full dataset.

    Why CV matters: when all patterns appear in both pos and neg conditions
    (full-dataset regime), in-sample AUC collapses to 0.50. CV avoids this by
    evaluating on held-out examples the probe never saw during training.
    """
    from sklearn.model_selection import StratifiedKFold

    X = np.vstack([pos_acts, neg_acts])
    y = np.array([1] * len(pos_acts) + [0] * len(neg_acts), dtype=int)

    # Cross-validated AUC
    skf    = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    aucs   = []
    for train_idx, test_idx in skf.split(X, y):
        probe_cv = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
        probe_cv.fit(X[train_idx], y[train_idx])
        scores = probe_cv.predict_proba(X[test_idx])[:, 1]
        if len(np.unique(y[test_idx])) == 2:
            aucs.append(roc_auc_score(y[test_idx], scores))
    auc = float(np.mean(aucs)) if aucs else 0.5

    # Full-dataset probe for direction extraction
    probe_full = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    probe_full.fit(X, y)
    direction = probe_full.coef_[0]
    norm      = np.linalg.norm(direction)
    direction = direction / norm if norm > 1e-10 else direction

    return auc, direction


def cosine(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-10 or n2 < 1e-10:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


# ── Main ──────────────────────────────────────────────────────────────────────

PROBLEMS = [
    "I need to handle failures when calling external APIs",
    "How do I process messages asynchronously without blocking?",
    "Design a distributed transaction across multiple microservices",
    "Implement retry logic for failed network operations",
    "Decouple message producers from downstream consumers",
    "Manage state consistency across replicated databases",
]


_DEFAULT_LIBRARY = str(Path(__file__).parent.parent.parent / "patterns" / "pattern_library.json")


def run_q5(
    model_name: str = "EleutherAI/pythia-160m",
    library_path: str = _DEFAULT_LIBRARY,
    n_samples: int = 20,
    output_path: str = "output_q5_coherence_relevance.json",
    seed: int = 42,
) -> Dict:

    random.seed(seed)
    np.random.seed(seed)

    print(f"\nQ5 — Coherence Gate vs Relevance Gate Geometry")
    print(f"  Model    : {model_name}")
    print(f"  Samples  : {n_samples} per condition")
    print()

    cfg    = LLMConfig(provider="hf_local", model=model_name,
                       temperature=0.0, max_tokens=1, use_cache=False)
    client = HFLocalClient(cfg)
    n_layers, d_model = client.n_layers, client.d_model
    print(f"  Loaded {n_layers}L {d_model}d on {client._device}")

    # Load pattern library
    lib      = PatternLibrary.load(library_path)
    patterns = lib.patterns
    print(f"  Patterns : {len(patterns)}")

    # Build prompt triplets (A, B, C)
    prompts_A: List[str] = []
    prompts_B: List[str] = []
    prompts_C: List[str] = []

    indices = list(range(len(patterns)))
    random.shuffle(indices)
    pattern_pool = [patterns[i] for i in indices]

    sample_count = 0
    for i, pat in enumerate(pattern_pool):
        wrong = pattern_pool[(i + 3) % len(pattern_pool)]  # offset 3 to avoid self
        for problem in PROBLEMS:
            prompts_A.append(build_grounded_prompt(pat, problem))
            prompts_B.append(build_garbled_prompt(pat, problem))
            prompts_C.append(build_coherent_wrong_prompt(pat, wrong, problem))
            sample_count += 1
            if sample_count >= n_samples:
                break
        if sample_count >= n_samples:
            break

    print(f"  Dataset  : {sample_count} triplets (A, B, C) built\n")

    # Collect activations at every layer using client.collect_activations
    # Returns Tensor[n_prompts, d_model] at last token position
    t_start = time.time()

    # Store AUCs and directions per layer
    auc_AB   : Dict[int, float]      = {}
    auc_AC   : Dict[int, float]      = {}
    dir_AB   : Dict[int, np.ndarray] = {}
    dir_AC   : Dict[int, np.ndarray] = {}

    for layer in range(n_layers):
        hook = f"blocks.{layer}.hook_resid_post"
        print(f"  Layer {layer:2d}  collecting A...", end="", flush=True)
        acts_A = client.collect_activations(prompts_A, hook, token_position=-1).float().numpy()
        print(" B...", end="", flush=True)
        acts_B = client.collect_activations(prompts_B, hook, token_position=-1).float().numpy()
        print(" C...", end="", flush=True)
        acts_C = client.collect_activations(prompts_C, hook, token_position=-1).float().numpy()

        auc_ab, d_ab = train_probe(acts_A, acts_B)
        auc_ac, d_ac = train_probe(acts_A, acts_C)

        auc_AB[layer] = round(auc_ab, 4)
        auc_AC[layer] = round(auc_ac, 4)
        dir_AB[layer] = d_ab
        dir_AC[layer] = d_ac

        print(f"  AUC_coherence={auc_ab:.3f}  AUC_relevance={auc_ac:.3f}")

    # Compute full cosine similarity matrix AB[L1] vs AC[L2]
    print("\nBuilding cosine similarity matrix...")
    cosine_matrix: Dict[str, float] = {}
    for l1 in range(n_layers):
        for l2 in range(n_layers):
            key = f"L{l1}_AB_vs_L{l2}_AC"
            cosine_matrix[key] = round(cosine(dir_AB[l1], dir_AC[l2]), 4)

    # Also AB[L] vs AB[L] self-similarity (should be 1.0; sanity check)
    # and AB[L1] vs AB[L2] (cross-layer coherence stability)
    ab_cross: Dict[str, float] = {}
    for l1 in range(n_layers):
        for l2 in range(n_layers):
            ab_cross[f"L{l1}_AB_vs_L{l2}_AB"] = round(cosine(dir_AB[l1], dir_AB[l2]), 4)

    # Key result: best coherence layer vs best relevance layer
    best_ab_layer = max(auc_AB, key=auc_AB.get)
    best_ac_layer = max(auc_AC, key=auc_AC.get)
    key_cos       = cosine(dir_AB[best_ab_layer], dir_AC[best_ac_layer])

    # Q2-motivated test: L3 AB vs L7 AC (hard-coded hypothesis cell)
    l3_exists = 3 < n_layers
    l7_exists = 7 < n_layers
    l3_vs_l7_cos = cosine(dir_AB[3], dir_AC[7]) if (l3_exists and l7_exists) else None

    def interpret(sim: float | None) -> str:
        if sim is None:
            return "not applicable (model has < 8 layers)"
        if abs(sim) > 0.8:
            return "SAME direction — single grounding axis with threshold shift between L3 and L7"
        if abs(sim) > 0.4:
            return "PARTIAL overlap — related but distinct representations"
        return "ORTHOGONAL — two distinct features: coherence-detection at L3, relevance-detection at L7"

    key_finding = {
        "best_coherence_layer":           best_ab_layer,
        "best_coherence_auc":             auc_AB[best_ab_layer],
        "best_relevance_layer":           best_ac_layer,
        "best_relevance_auc":             auc_AC[best_ac_layer],
        "cosine_best_coherence_vs_best_relevance": round(key_cos, 4),
        "L3_AB_vs_L7_AC_cosine":          round(l3_vs_l7_cos, 4) if l3_vs_l7_cos is not None else None,
        "L3_AB_vs_L7_AC_interpretation":  interpret(l3_vs_l7_cos),
    }

    print(f"\n=== Key Results ===")
    print(f"  Best coherence layer : L{best_ab_layer}  AUC={auc_AB[best_ab_layer]:.3f}")
    print(f"  Best relevance layer : L{best_ac_layer}  AUC={auc_AC[best_ac_layer]:.3f}")
    print(f"  cosine(best_AB, best_AC)  = {key_cos:.4f}")
    if l3_vs_l7_cos is not None:
        print(f"  cosine(L3_AB, L7_AC)      = {l3_vs_l7_cos:.4f}")
    print(f"  Interpretation: {key_finding['L3_AB_vs_L7_AC_interpretation']}")

    total_time = time.time() - t_start

    output = {
        "experiment":        "Q5_coherence_vs_relevance_geometry",
        "model":             model_name,
        "n_samples":         sample_count,
        "n_layers":          n_layers,
        "d_model":           d_model,
        "auc_per_layer": {
            "AB_coherence": auc_AB,
            "AC_relevance": auc_AC,
        },
        "cosine_AB_vs_AC":   cosine_matrix,
        "cosine_AB_vs_AB":   ab_cross,
        "key_finding":       key_finding,
        "runtime_seconds":   round(total_time, 1),
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2))
    print(f"\nSaved → {output_path}  ({total_time:.0f}s)")
    return output


def main():
    ap = argparse.ArgumentParser(description="Q5: coherence vs relevance gate geometry")
    ap.add_argument("--model",    default="EleutherAI/pythia-160m")
    ap.add_argument("--library",  default=_DEFAULT_LIBRARY)
    ap.add_argument("--samples",  type=int, default=20,
                    help="Triplets per condition (default 20; use 40+ for production)")
    ap.add_argument("--output",   default="output_q5_coherence_relevance.json")
    ap.add_argument("--seed",     type=int, default=42)
    args = ap.parse_args()

    run_q5(model_name=args.model, library_path=args.library,
           n_samples=args.samples, output_path=args.output, seed=args.seed)


if __name__ == "__main__":
    main()
