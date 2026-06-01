"""
Q1 Sprint 1C — Path patching for the L1/last-position unattributed peak.

Background (from Sprint 1A + 1A.5):
  - resid_pre patching at L1/last: 0.937 recovery for Producer-Consumer pair
  - L1 per-head attn patching at last position: ~0 (head decomp result)
  - L0 mlp_out patching at last position: 0.123

Puzzle:
  resid_pre at L1/last = embed[last] + L0_attn_out[last] + L0_mlp_out[last]
  embed[last] is the same ":" token for both prompts (invariant).
  L0_mlp_out[last] accounts for 0.123.
  So L0_attn_out[last] must account for the remaining ~0.80.

Hypothesis: L0 attention at the last position reads back to P2 (the
pattern-name token " Pro" / " Publ") and copies enough of the identity
information to explain the large resid_pre effect at L1/last.

Tests (in order of increasing granularity):
  1. Patch resid_post at L0/last  — baseline sanity check (should ≈ 0.94)
  2. Patch attn_out   at L0/last  — tests the core hypothesis (~0.80 expected)
  3. Patch mlp_out    at L0/last  — cross-check against Sprint 1A.5 (~0.12)
  4. Per-head patch   at L0/last  — which heads carry the attn_out signal?

All patches are position-targeted: only the last-sequence position is replaced
from the clean run; other positions remain corrupted.

Usage:
    python experiments/q1_path_patch.py
    python experiments/q1_path_patch.py --pair producer_vs_pubsub
    python experiments/q1_path_patch.py --pair all

Output: output_q1_path_patch.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig
from experiments.q1_activation_patching import PATTERN_PAIRS, build_prompt


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def logit_diff(logits: torch.Tensor, pos_tok: int, neg_tok: int,
               target_idx: int = -1) -> float:
    """Return the logit difference (positive - negative) at target_idx position."""
    return (logits[0, target_idx, pos_tok] - logits[0, target_idx, neg_tok]).item()


def normalised_recovery(patched_ld: float, corrupted_ld: float,
                        clean_ld: float) -> float:
    """Return the normalised patching recovery: (patched-corrupted)/(clean-corrupted)."""
    denom = clean_ld - corrupted_ld
    if abs(denom) < 1e-8:
        return 0.0
    return (patched_ld - corrupted_ld) / denom


def patch_last_pos(clean_act: torch.Tensor, target_pos: int):
    """
    Return a hook function that replaces position `target_pos` of the activation
    with the clean activation, leaving other positions as-is.
    """
    def hook_fn(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        """Replace target_pos with the clean activation at that position."""
        activation = activation.clone()
        activation[:, target_pos, :] = clean_act[:, target_pos, :].to(activation.device)
        return activation
    return hook_fn


def patch_last_pos_head(clean_act: torch.Tensor, target_pos: int, head: int):
    """
    Hook that replaces hook_z[batch, target_pos, head, :] with the clean value.
    hook_z shape: [batch, seq_len, n_heads, d_head]
    """
    def hook_fn(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        """Replace the z-output of a single head at target_pos with the clean value."""
        activation = activation.clone()
        activation[:, target_pos, head, :] = clean_act[:, target_pos, head, :].to(activation.device)
        return activation
    return hook_fn


# ------------------------------------------------------------------ #
# Core patching runs
# ------------------------------------------------------------------ #

def run_component_patches(
    model,
    clean_tokens: torch.Tensor,
    corrupted_tokens: torch.Tensor,
    clean_cache: Dict[str, torch.Tensor],
    pos_tok: int,
    neg_tok: int,
    target_seq_pos: int,
    layer: int = 0,
) -> Dict[str, float]:
    """
    Patch each component of resid_post at L{layer}/last individually.
    Returns dict of component → normalised recovery.
    """
    with torch.no_grad():
        corrupted_logits = model(corrupted_tokens)
        clean_logits, _ = model.run_with_cache(clean_tokens, names_filter=[])

    c_ld = logit_diff(clean_logits, pos_tok, neg_tok)
    corr_ld = logit_diff(corrupted_logits, pos_tok, neg_tok)

    results: Dict[str, float] = {
        "clean_logit_diff": c_ld,
        "corrupted_logit_diff": corr_ld,
    }

    components = {
        "resid_post": f"blocks.{layer}.hook_resid_post",
        "attn_out":   f"blocks.{layer}.hook_attn_out",
        "mlp_out":    f"blocks.{layer}.hook_mlp_out",
    }

    for comp_name, hook_name in components.items():
        if hook_name not in clean_cache:
            # Re-cache this specific hook
            _, cache = model.run_with_cache(clean_tokens, names_filter=[hook_name])
            clean_act = cache[hook_name].cpu()
        else:
            clean_act = clean_cache[hook_name].cpu()

        hook_fn = patch_last_pos(clean_act, target_seq_pos)
        with torch.no_grad():
            patched_logits = model.run_with_hooks(
                corrupted_tokens,
                fwd_hooks=[(hook_name, hook_fn)],
            )
        p_ld = logit_diff(patched_logits, pos_tok, neg_tok)
        recovery = normalised_recovery(p_ld, corr_ld, c_ld)
        results[comp_name] = recovery

    return results


def run_head_patches(
    model,
    clean_tokens: torch.Tensor,
    corrupted_tokens: torch.Tensor,
    pos_tok: int,
    neg_tok: int,
    target_seq_pos: int,
    layer: int = 0,
) -> Dict[str, Any]:
    """Patch each attention head's z-output at L{layer}/last individually."""
    n_heads = model.cfg.n_heads
    hook_name = f"blocks.{layer}.attn.hook_z"

    with torch.no_grad():
        clean_logits, clean_cache = model.run_with_cache(clean_tokens, names_filter=[hook_name])
        corrupted_logits = model(corrupted_tokens)

    c_ld = logit_diff(clean_logits, pos_tok, neg_tok)
    corr_ld = logit_diff(corrupted_logits, pos_tok, neg_tok)
    clean_z = clean_cache[hook_name].cpu()

    head_results = []
    for h in range(n_heads):
        hook_fn = patch_last_pos_head(clean_z, target_seq_pos, h)
        with torch.no_grad():
            patched_logits = model.run_with_hooks(
                corrupted_tokens,
                fwd_hooks=[(hook_name, hook_fn)],
            )
        p_ld = logit_diff(patched_logits, pos_tok, neg_tok)
        recovery = normalised_recovery(p_ld, corr_ld, c_ld)
        head_results.append({"head": h, "recovery": round(recovery, 4)})

    top_head = max(head_results, key=lambda r: r["recovery"])
    return {
        "head_recoveries": head_results,
        "top_head": top_head["head"],
        "top_head_recovery": top_head["recovery"],
        "n_heads": n_heads,
    }


# ------------------------------------------------------------------ #
# Main experiment
# ------------------------------------------------------------------ #

def run_path_patch(
    pair_id: str = "producer_vs_pubsub",
    layer: int = 0,
    model_name: str = "EleutherAI/pythia-160m",
    output_path: str = "output_q1_path_patch.json",
) -> Dict[str, Any]:
    """
    Run path-patching to decompose the L{layer}/last-position effect into
    resid_post, attn_out, mlp_out, and per-head contributions.

    Args:
        pair_id:     Pattern pair to analyse, or 'all' for all pairs.
        layer:       Layer index to decompose (default 0).
        model_name:  HuggingFace model ID.
        output_path: Destination JSON path.

    Returns:
        Dict with per-problem component recoveries and aggregate summary.
    """
    if pair_id == "all":
        target_pairs = PATTERN_PAIRS
    else:
        target_pairs = [p for p in PATTERN_PAIRS if p["pair_id"] == pair_id]
        if not target_pairs:
            raise ValueError(f"Unknown pair_id {pair_id!r}. "
                             f"Available: {[p['pair_id'] for p in PATTERN_PAIRS]}")

    print(f"\nQ1 Sprint 1C — Path Patching (L0/last decomposition)")
    print(f"  Model : {model_name}")
    print(f"  Layer : L{layer}  (decomposing resid_post at this layer's last position)")
    print(f"  Pairs : {[p['pair_id'] for p in target_pairs]}")
    print()

    cfg = LLMConfig(provider="hf_local", model=model_name,
                    temperature=0.0, max_tokens=1, use_cache=False)
    client = HFLocalClient(cfg)
    model = client._model
    print(f"  Loaded {client.n_layers}L {client.d_model}d on {client._device}\n")

    all_results = []
    t_start = time.time()

    for pair in target_pairs:
        pos_tok = client.get_token_id(pair["clean_token"])
        neg_tok = client.get_token_id(pair["corrupted_token"])
        print(f"--- {pair['pair_id']} "
              f"({pair['clean_name']} vs {pair['corrupted_name']}) ---")

        pair_records = []

        for problem in pair["problems"]:
            clean_prompt = build_prompt(pair["clean_desc"], problem)
            corr_prompt  = build_prompt(pair["corrupted_desc"], problem)

            clean_tok = model.to_tokens(clean_prompt)
            corr_tok  = model.to_tokens(corr_prompt)

            # Align to shorter sequence
            min_len = min(clean_tok.shape[1], corr_tok.shape[1])
            clean_tok = clean_tok[:, :min_len]
            corr_tok  = corr_tok[:, :min_len]
            last_pos  = min_len - 1

            # Cache clean activations for all needed hooks at once
            needed_hooks = [
                f"blocks.{layer}.hook_resid_post",
                f"blocks.{layer}.hook_attn_out",
                f"blocks.{layer}.hook_mlp_out",
                f"blocks.{layer}.attn.hook_z",
            ]
            with torch.no_grad():
                _, clean_cache = model.run_with_cache(
                    clean_tok, names_filter=needed_hooks
                )
            clean_cache_cpu = {k: v.cpu() for k, v in clean_cache.items()}

            # 1. Component patches (resid_post, attn_out, mlp_out at last pos)
            t0 = time.time()
            comp_result = run_component_patches(
                model, clean_tok, corr_tok, clean_cache_cpu,
                pos_tok, neg_tok, last_pos, layer=layer,
            )

            # 2. Per-head patches at last pos
            head_result = run_head_patches(
                model, clean_tok, corr_tok,
                pos_tok, neg_tok, last_pos, layer=layer,
            )
            elapsed = time.time() - t0

            record = {
                "pair_id": pair["pair_id"],
                "problem": problem[:60],
                "layer": layer,
                "last_pos": last_pos,
                "seq_len": min_len,
                "component_recoveries": {
                    k: round(v, 4) if isinstance(v, float) else v
                    for k, v in comp_result.items()
                },
                "head_decomp": head_result,
                "elapsed_s": round(elapsed, 1),
            }
            pair_records.append(record)
            all_results.append(record)

            print(f"  [{problem[:40]:<40s}]  "
                  f"resid_post={comp_result.get('resid_post', 0):.3f}  "
                  f"attn_out={comp_result.get('attn_out', 0):.3f}  "
                  f"mlp_out={comp_result.get('mlp_out', 0):.3f}  "
                  f"top_head=H{head_result['top_head']}({head_result['top_head_recovery']:.3f})")

        # Pair-level averages
        def avg(key):
            """Return the mean component recovery for this key across problems in the current pair."""
            vals = [r["component_recoveries"].get(key, 0) for r in pair_records]
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        print(f"  PAIR AVG — resid_post={avg('resid_post'):.3f}  "
              f"attn_out={avg('attn_out'):.3f}  "
              f"mlp_out={avg('mlp_out'):.3f}")
        print()

    total_time = time.time() - t_start

    # Summary across all pairs
    def avg_all(key):
        """Return the mean component recovery for this key across all pairs and problems."""
        vals = [r["component_recoveries"].get(key, 0) for r in all_results]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    summary = {
        "n_pairs": len(target_pairs),
        "n_problems": len(all_results),
        "layer_decomposed": layer,
        "mean_component_recovery": {
            "resid_post": avg_all("resid_post"),
            "attn_out":   avg_all("attn_out"),
            "mlp_out":    avg_all("mlp_out"),
        },
        "hypothesis": (
            "If attn_out ≈ resid_post and mlp_out is small, then "
            "L0 attention at the last position explains the L1/last resid_pre peak."
        ),
    }

    print("=== Summary ===")
    for comp, val in summary["mean_component_recovery"].items():
        print(f"  {comp:<12s}: {val:.4f}")

    output = {
        "experiment": "Q1_path_patch",
        "model": model_name,
        "layer": layer,
        "pair_ids": [p["pair_id"] for p in target_pairs],
        "summary": summary,
        "results": all_results,
        "runtime_seconds": round(total_time, 1),
    }

    Path(output_path).write_text(json.dumps(output, indent=2))
    print(f"\nSaved → {output_path}  ({total_time:.0f}s)")
    return output


def main():
    """CLI entry point: parse arguments and invoke run_path_patch()."""
    ap = argparse.ArgumentParser(
        description="Q1 path patching: decompose L0/last resid_post into attn+mlp"
    )
    ap.add_argument("--pair", default="producer_vs_pubsub",
                    help="Pair ID to analyse, or 'all'. Default: producer_vs_pubsub")
    ap.add_argument("--layer", type=int, default=0,
                    help="Layer to decompose (default: 0)")
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--output", default="output_q1_path_patch.json")
    args = ap.parse_args()

    run_path_patch(
        pair_id=args.pair,
        layer=args.layer,
        model_name=args.model,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
