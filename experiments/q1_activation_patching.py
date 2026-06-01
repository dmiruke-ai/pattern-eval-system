"""
Q1 Experiment: Where does retrieved context enter the residual stream?

Activation patching over all (layer × position) pairs on a dataset of
(clean, corrupted) prompt pairs drawn from the pattern library.

    Clean prompt:     pattern description matches the expected answer
    Corrupted prompt: a different pattern description (wrong retrieval)

Normalised patching effect at (layer L, position P):
    (patched_logit_diff - corrupted_logit_diff) / (clean_logit_diff - corrupted_logit_diff)

    = 0  → patching had no effect (not the causal location)
    = 1  → patching fully restored the clean answer (causal location)

Averaged over N prompt pairs → 2D heatmap (n_layers × seq_len) showing
WHERE in the residual stream the retrieved pattern information is causally used.

Usage:
    python experiments/q1_activation_patching.py
    python experiments/q1_activation_patching.py --model EleutherAI/pythia-410m
    python experiments/q1_activation_patching.py --model EleutherAI/pythia-410m --component resid_post
    python experiments/q1_activation_patching.py --pairs 1  # single pair, fast sanity check

Saves: output_q1_patching.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig

# ------------------------------------------------------------------ #
# Dataset: (clean description, corrupted description, problem prompts)
#
# Prompt template: "Pattern: {desc}. Problem: {problem}. Recommendation:"
#
# Each description is balanced in token count within a pair so that
# the prompts are equal length (verified: 21, 19, 26, 20 tokens).
# ------------------------------------------------------------------ #

PATTERN_PAIRS: List[Dict[str, Any]] = [
    {
        "pair_id": "circuit_vs_retry",
        "clean_name": "Circuit Breaker",
        "clean_desc": "Circuit Breaker (stops calls on failure)",
        "clean_token": " Circuit",
        "corrupted_name": "Retry Backoff",
        "corrupted_desc": "Retry Backoff (retries on failure)",
        "corrupted_token": " Retry",
        "problems": [
            "preventing cascade failures in distributed systems",
            "protecting services from downstream timeouts",
            "isolating a flaky third-party API dependency",
            "keeping a gateway stable when a backend is down",
        ],
    },
    {
        "pair_id": "saga_vs_2pc",
        "clean_name": "Saga",
        "clean_desc": "Saga (events coordinate distributed transactions)",
        "clean_token": " Saga",
        "corrupted_name": "Two Phase Commit",
        "corrupted_desc": "Two Phase Commit (locks across all nodes)",
        "corrupted_token": " Two",
        "problems": [
            "managing multi-step transactions across microservices",
            "handling rollbacks when one service in a chain fails",
            "coordinating cross-service order and payment flows",
            "maintaining consistency without distributed locks",
        ],
    },
    {
        "pair_id": "eventsourcing_vs_cache",
        "clean_name": "Event Sourcing",
        "clean_desc": "Event Sourcing (stores state as a stream of events)",
        "clean_token": " Event",
        "corrupted_name": "Cache Aside",
        "corrupted_desc": "Cache Aside (loads from database on a miss)",
        "corrupted_token": " Cache",
        "problems": [
            "maintaining a full audit trail of all state changes",
            "rebuilding the current state by replaying history",
            "enabling temporal queries over past system states",
            "capturing every domain change for downstream consumers",
        ],
    },
    {
        "pair_id": "producer_vs_pubsub",
        "clean_name": "Producer Consumer",
        "clean_desc": "Producer Consumer (decouples via a bounded queue)",
        "clean_token": " Producer",
        "corrupted_name": "Publish Subscribe",
        "corrupted_desc": "Publish Subscribe (broadcasts events to subscribers)",
        "corrupted_token": " Publish",
        "problems": [
            "buffering work between a fast producer and slow consumer",
            "rate-matching data ingestion with processing pipelines",
            "processing tasks asynchronously from a work queue",
            "decoupling message generation from message handling",
        ],
    },
    {
        "pair_id": "observer_vs_adapter",
        "clean_name": "Observer",
        "clean_desc": "Observer (notifies dependents on subject state change)",
        "clean_token": " Observer",
        "corrupted_name": "Adapter",
        "corrupted_desc": "Adapter (translates one interface to another format)",
        "corrupted_token": " Adapter",
        "problems": [
            "notifying multiple components when shared state changes",
            "keeping UI widgets in sync with an underlying data model",
            "propagating domain events to interested subscribers",
            "decoupling a model from its dependent view components",
        ],
    },
]


def build_prompt(desc: str, problem: str) -> str:
    """Return the standard Q1 prompt string for a pattern description and problem."""
    return f"Pattern: {desc}. Problem: {problem}. Recommendation:"


def run_q1(
    model_name: str = "EleutherAI/pythia-160m",
    component: str = "resid_pre",
    max_pairs: int | None = None,
    output_path: str = "output_q1_patching.json",
) -> Dict[str, Any]:
    """
    Run the Q1 activation-patching experiment and save results to output_path.

    Loads the model, iterates over (clean, corrupted) prompt pairs, runs
    activation patching at every (layer, position), averages the patching
    effects across pairs, and writes JSON output.

    Args:
        model_name:   HuggingFace model ID to load via TransformerLens.
        component:    Residual stream component to patch (e.g. 'resid_pre').
        max_pairs:    Truncate the dataset to this many items (None = all).
        output_path:  Destination file for the JSON results.

    Returns:
        Dict containing averaged patching effect matrix and summary statistics.
    """
    print(f"\nQ1 Experiment — activation patching")
    print(f"  Model:     {model_name}")
    print(f"  Component: {component}")

    cfg = LLMConfig(
        provider="hf_local",
        model=model_name,
        temperature=0.0,
        max_tokens=1,
        use_cache=False,
    )
    client = HFLocalClient(cfg)
    n_layers = client.n_layers
    print(f"  Layers:    {n_layers}   d_model: {client.d_model}")

    # Expand dataset: each pair × its 4 problems
    dataset: List[Dict] = []
    for pair in PATTERN_PAIRS:
        for problem in pair["problems"]:
            dataset.append({
                "pair_id": pair["pair_id"],
                "clean_prompt": build_prompt(pair["clean_desc"], problem),
                "corrupted_prompt": build_prompt(pair["corrupted_desc"], problem),
                "positive_token_str": pair["clean_token"],
                "negative_token_str": pair["corrupted_token"],
                "clean_name": pair["clean_name"],
                "corrupted_name": pair["corrupted_name"],
                "problem": problem,
            })

    if max_pairs is not None:
        dataset = dataset[:max_pairs]

    print(f"  Pairs:     {len(dataset)}")
    print()

    pair_results: List[Dict] = []
    all_effects: List[torch.Tensor] = []
    t_start = time.time()

    for i, item in enumerate(dataset):
        pos_tok = client.get_token_id(item["positive_token_str"])
        neg_tok = client.get_token_id(item["negative_token_str"])

        clean_len = client.to_tokens(item["clean_prompt"]).shape[1]
        corr_len  = client.to_tokens(item["corrupted_prompt"]).shape[1]

        print(f"  [{i+1:2d}/{len(dataset)}] {item['pair_id']} "
              f"pos={item['positive_token_str']!r} neg={item['negative_token_str']!r} "
              f"len={clean_len}/{corr_len}")

        result = client.activation_patch(
            clean_prompt=item["clean_prompt"],
            corrupted_prompt=item["corrupted_prompt"],
            positive_token=pos_tok,
            negative_token=neg_tok,
            component=component,
            batched=False,
        )

        effect = result["patching_effect"]
        all_effects.append(effect)

        pair_results.append({
            "pair_id":            item["pair_id"],
            "problem":            item["problem"],
            "clean_name":         item["clean_name"],
            "corrupted_name":     item["corrupted_name"],
            "clean_logit_diff":   round(result["clean_logit_diff"], 4),
            "corrupted_logit_diff": round(result["corrupted_logit_diff"], 4),
            "max_effect":         round(float(effect.max()), 4),
            "peak_layer":         int((effect.argmax() // effect.shape[1]).item()),
            "peak_position":      int((effect.argmax() % effect.shape[1]).item()),
            "clean_tokens":       result["clean_tokens"],
            "corrupted_tokens":   result["corrupted_tokens"],
            "effect_matrix":      effect.tolist(),
        })

        elapsed = time.time() - t_start
        eta = (elapsed / (i + 1)) * (len(dataset) - i - 1)
        print(f"         clean_ld={result['clean_logit_diff']:+.3f}  "
              f"corr_ld={result['corrupted_logit_diff']:+.3f}  "
              f"max_effect={float(effect.max()):+.3f}  "
              f"peak=L{int((effect.argmax()//effect.shape[1]).item())}P{int((effect.argmax()%effect.shape[1]).item())}  "
              f"ETA {eta:.0f}s")

    # ------------------------------------------------------------------ #
    # Average the patching effect matrices
    # Prompts are crafted to be equal length within each pair but may
    # differ slightly across pairs — truncate to the minimum sequence length.
    # ------------------------------------------------------------------ #
    min_seq = min(e.shape[1] for e in all_effects)
    avg_effect = torch.zeros(n_layers, min_seq)
    for e in all_effects:
        avg_effect += e[:, :min_seq]
    avg_effect /= len(all_effects)

    # Summary statistics per layer (max across positions)
    layer_max = avg_effect.max(dim=1).values.tolist()
    peak_layer = int(avg_effect.max(dim=1).values.argmax().item())
    peak_pos   = int(avg_effect[peak_layer].argmax().item())

    total_time = time.time() - t_start
    print(f"\nDone in {total_time:.1f}s")
    print(f"Peak effect: layer {peak_layer}, position {peak_pos} "
          f"({avg_effect[peak_layer, peak_pos]:.4f})")
    print(f"Layer-max profile: {[round(v, 3) for v in layer_max]}")

    # Reference token list (from first pair — all use same suffix)
    ref_tokens = pair_results[0]["corrupted_tokens"][:min_seq]

    output = {
        "experiment": "Q1_activation_patching",
        "model": model_name,
        "n_layers": n_layers,
        "d_model": client.d_model,
        "component": component,
        "n_pairs": len(dataset),
        "runtime_seconds": round(total_time, 1),
        "avg_patching_effect": avg_effect.tolist(),
        "peak_layer": peak_layer,
        "peak_position": peak_pos,
        "layer_max_profile": [round(v, 4) for v in layer_max],
        "ref_tokens": ref_tokens,
        "pair_results": pair_results,
    }

    Path(output_path).write_text(json.dumps(output, indent=2))
    print(f"\nSaved → {output_path}")
    return output


def main():
    """CLI entry point: parse arguments and invoke run_q1()."""
    ap = argparse.ArgumentParser(description="Q1: activation patching experiment")
    ap.add_argument("--model", default="EleutherAI/pythia-160m",
                    help="TransformerLens model name (default: pythia-160m)")
    ap.add_argument("--component", default="resid_pre",
                    choices=["resid_pre", "resid_post", "attn_out", "mlp_out"],
                    help="Residual stream component to patch (default: resid_pre)")
    ap.add_argument("--pairs", type=int, default=None,
                    help="Limit to first N pairs (default: all 20)")
    ap.add_argument("--output", default="output_q1_patching.json",
                    help="Output JSON path")
    args = ap.parse_args()

    run_q1(
        model_name=args.model,
        component=args.component,
        max_pairs=args.pairs,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
