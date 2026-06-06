"""
Q4 — Near-Neighbor Confusion: Source Tracing for the L1/Last-Position Anomaly.

Background (from q1_path_patch.py, Sprint 1C):
  - For producer_vs_pubsub, resid_pre at L1/last recovers 0.94 of the clean signal.
  - Component decomposition shows: attn_out at L0/last ≈ 0.80, mlp_out ≈ 0.12.
  - Per-head decomposition found NO dominant head (all heads < 0.15 individually).
  - Puzzle: if no single head dominates, how does L0/attn_out at last equal 0.80?

This experiment traces the SOURCE of the L0/last attn_out signal:

  Test 1 — Attention weight inspection:
    Read blocks.0.attn.hook_pattern to see which source positions the last
    token attends to at L0. Compare producer_vs_pubsub (anomalous) vs
    control pairs (circuit_vs_retry, saga_vs_2pc) to find if P2 (pattern-name
    position) receives anomalously high attention weight in the near-neighbor pair.

  Test 2 — Source position patching:
    For each source position S, patch resid_pre at L0/S from the clean run
    into the corrupted run and measure recovery at the LAST TOKEN logit diff.
    The source position with the highest recovery is where L0/last reads from.

  Test 3 — Attention-sink check:
    Measure attention weight to position 0 (BOS / first token) for anomalous
    vs control pairs. Elevated sink attention in the near-neighbor case would
    support the attention-sink overflow hypothesis (Xiao et al. 2023).

Comparisons:
  Anomalous pair:   producer_vs_pubsub    (near-neighbor: share queue/messaging semantics)
  Control pairs:    circuit_vs_retry      (same category, but different names)
                    saga_vs_2pc           (same category, different names)
                    observer_vs_adapter   (different categories entirely)

Usage:
    python experiments/q4_near_neighbor_anomaly/q4_path_patch_anomaly.py
    python experiments/q4_near_neighbor_anomaly/q4_path_patch_anomaly.py --model EleutherAI/pythia-410m
    python experiments/q4_near_neighbor_anomaly/q4_path_patch_anomaly.py --pair all

References:
  PAPERS/near_neighbor_confusion/goldowsky_dill_2023_path_patching.pdf
  PAPERS/near_neighbor_confusion/mcdougall_2023_copy_suppression.pdf
  PAPERS/near_neighbor_confusion/xiao_2023_attention_sinks_streaming.pdf
  PAPERS/near_neighbor_confusion/wang_2022_ioi_circuit_gpt2.pdf
  PAPERS/near_neighbor_confusion/zhang_nanda_2023_best_practices_activation_patching.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig
from experiments.q1_activation_patching import PATTERN_PAIRS, build_prompt


# ── Helpers ───────────────────────────────────────────────────────────────────

def logit_diff(logits: torch.Tensor, pos_tok: int, neg_tok: int,
               target_idx: int = -1) -> float:
    return (logits[0, target_idx, pos_tok] - logits[0, target_idx, neg_tok]).item()


def normalised(patched: float, corrupted: float, clean: float) -> float:
    denom = clean - corrupted
    return (patched - corrupted) / denom if abs(denom) > 1e-8 else 0.0


# ── Test 1: Attention weight inspection ───────────────────────────────────────

def inspect_attention_weights(
    model,
    clean_tokens: torch.Tensor,
    corrupted_tokens: torch.Tensor,
    layer: int = 0,
) -> Dict[str, Any]:
    """
    Extract attention weights from hooks.
    blocks.{layer}.attn.hook_pattern shape: [batch, n_heads, query_pos, key_pos]
    Returns weights from the LAST query position to all key positions,
    averaged across heads, for both clean and corrupted prompts.
    """
    hook_name = f"blocks.{layer}.attn.hook_pattern"

    results = {}
    for label, tokens in [("clean", clean_tokens), ("corrupted", corrupted_tokens)]:
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens, names_filter=[hook_name])
        # [1, n_heads, seq, seq] → last query position → avg over heads
        pattern = cache[hook_name][0]           # [n_heads, seq, seq]
        last_attn = pattern[:, -1, :]           # [n_heads, seq] — last token attending to all
        mean_attn = last_attn.mean(dim=0).cpu().numpy()  # [seq]
        results[label] = {
            "mean_attn_weights": mean_attn.tolist(),
            "argmax_pos": int(mean_attn.argmax()),
            "pos0_weight": float(mean_attn[0]),     # attention sink weight
            "pos2_weight": float(mean_attn[2]) if len(mean_attn) > 2 else 0.0,  # pattern-name pos
            "per_head": last_attn.cpu().numpy().tolist(),
        }
    return results


# ── Test 2: Source position patching ──────────────────────────────────────────

def source_patch_resid_pre(
    model,
    clean_tokens: torch.Tensor,
    corrupted_tokens: torch.Tensor,
    pos_tok: int,
    neg_tok: int,
    layer: int = 0,
) -> Dict[str, Any]:
    """
    For each source position S, patch resid_pre at (layer, S) from clean into
    corrupted and measure recovery at the last-token logit diff.

    This identifies WHICH position at layer 0 carries the information that
    feeds L0/last attn_out. If P2 (pattern-name) is the dominant source,
    that confirms L0 attention at last reads from P2.
    """
    hook_name = f"blocks.{layer}.hook_resid_pre"
    min_len = min(clean_tokens.shape[1], corrupted_tokens.shape[1])
    clean_tok = clean_tokens[:, :min_len]
    corr_tok  = corrupted_tokens[:, :min_len]

    with torch.no_grad():
        clean_logits, clean_cache = model.run_with_cache(clean_tok, names_filter=[hook_name])
        corr_logits = model(corr_tok)

    clean_ld = logit_diff(clean_logits, pos_tok, neg_tok)
    corr_ld  = logit_diff(corr_logits,  pos_tok, neg_tok)
    clean_act = clean_cache[hook_name].cpu()

    recoveries = []
    for src_pos in range(min_len):
        def make_hook(act, p):
            def hook_fn(activation: torch.Tensor, hook: Any) -> torch.Tensor:
                activation = activation.clone()
                activation[:, p, :] = act[:, p, :].to(activation.device)
                return activation
            return hook_fn

        with torch.no_grad():
            patched = model.run_with_hooks(corr_tok,
                                           fwd_hooks=[(hook_name, make_hook(clean_act, src_pos))])
        p_ld = logit_diff(patched, pos_tok, neg_tok)
        recoveries.append({
            "src_pos": src_pos,
            "recovery": round(normalised(p_ld, corr_ld, clean_ld), 4),
        })

    recoveries_sorted = sorted(recoveries, key=lambda x: abs(x["recovery"]), reverse=True)
    return {
        "clean_ld":  round(clean_ld, 4),
        "corr_ld":   round(corr_ld, 4),
        "recoveries": recoveries,
        "top3_sources": recoveries_sorted[:3],
        "dominant_src": recoveries_sorted[0]["src_pos"],
        "dominant_recovery": recoveries_sorted[0]["recovery"],
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def run_q4(
    pair_id: str = "producer_vs_pubsub",
    layer: int = 0,
    model_name: str = "EleutherAI/pythia-160m",
    output_path: str = "output_q4_path_patch_anomaly.json",
) -> Dict[str, Any]:

    if pair_id == "all":
        target_pairs = PATTERN_PAIRS
    else:
        target_pairs = [p for p in PATTERN_PAIRS if p["pair_id"] == pair_id]
        if not target_pairs:
            raise ValueError(f"Unknown pair_id {pair_id!r}. "
                             f"Available: {[p['pair_id'] for p in PATTERN_PAIRS]}")

    print(f"\nQ4 — Near-Neighbor Source Tracing")
    print(f"  Model : {model_name}")
    print(f"  Layer : L{layer}")
    print(f"  Pairs : {[p['pair_id'] for p in target_pairs]}")
    print()

    cfg = LLMConfig(provider="hf_local", model=model_name,
                    temperature=0.0, max_tokens=1, use_cache=False)
    client = HFLocalClient(cfg)
    model  = client._model
    print(f"  Loaded {client.n_layers}L {client.d_model}d on {client._device}\n")

    str_tokens_cache: Dict[str, List[str]] = {}
    all_results = []
    t_start = time.time()

    for pair in target_pairs:
        pos_tok = client.get_token_id(pair["clean_token"])
        neg_tok = client.get_token_id(pair["corrupted_token"])
        is_anomalous = (pair["pair_id"] == "producer_vs_pubsub")

        print(f"{'[ANOMALOUS]' if is_anomalous else '[CONTROL]'} "
              f"{pair['pair_id']}  ({pair['clean_name']} vs {pair['corrupted_name']})")

        pair_records = []

        for problem in pair["problems"]:
            clean_prompt = build_prompt(pair["clean_desc"],    problem)
            corr_prompt  = build_prompt(pair["corrupted_desc"], problem)

            clean_tok = model.to_tokens(clean_prompt)
            corr_tok  = model.to_tokens(corr_prompt)
            min_len   = min(clean_tok.shape[1], corr_tok.shape[1])
            clean_tok = clean_tok[:, :min_len]
            corr_tok  = corr_tok[:, :min_len]

            # String tokens for readability
            str_toks = model.to_str_tokens(clean_tok[0])

            # Test 1 — Attention weights
            attn = inspect_attention_weights(model, clean_tok, corr_tok, layer)

            # Test 2 — Source position patching
            src = source_patch_resid_pre(model, clean_tok, corr_tok, pos_tok, neg_tok, layer)

            record = {
                "pair_id":       pair["pair_id"],
                "is_anomalous":  is_anomalous,
                "problem":       problem[:60],
                "layer":         layer,
                "seq_len":       min_len,
                "str_tokens":    str_toks,
                "attn_weights":  attn,
                "source_patch":  src,
            }
            pair_records.append(record)
            all_results.append(record)

            # Summary line
            clean_p2  = attn["clean"]["pos2_weight"]
            clean_p0  = attn["clean"]["pos0_weight"]
            dom_src   = src["dominant_src"]
            dom_rec   = src["dominant_recovery"]

            print(f"  [{problem[:40]:<40s}] "
                  f"attn→P0={clean_p0:.3f}  attn→P2={clean_p2:.3f}  "
                  f"dom_src=P{dom_src}({dom_rec:.3f})")

        # Pair-level summary
        mean_p2  = np.mean([r["attn_weights"]["clean"]["pos2_weight"] for r in pair_records])
        mean_p0  = np.mean([r["attn_weights"]["clean"]["pos0_weight"] for r in pair_records])
        dom_srcs = [r["source_patch"]["dominant_src"] for r in pair_records]
        print(f"  PAIR AVG  attn→P0={mean_p0:.3f}  attn→P2={mean_p2:.3f}  "
              f"dominant_sources={dom_srcs}\n")

    total_time = time.time() - t_start

    # Aggregate: anomalous vs control comparison
    anomalous = [r for r in all_results if r["is_anomalous"]]
    controls  = [r for r in all_results if not r["is_anomalous"]]

    def mean_p2_weight(records):
        return np.mean([r["attn_weights"]["clean"]["pos2_weight"] for r in records]) if records else 0.0

    def mean_p0_weight(records):
        return np.mean([r["attn_weights"]["clean"]["pos0_weight"] for r in records]) if records else 0.0

    def dominant_src_counts(records):
        from collections import Counter
        return dict(Counter(r["source_patch"]["dominant_src"] for r in records))

    summary = {
        "anomalous_pair":  "producer_vs_pubsub",
        "n_anomalous":     len(anomalous),
        "n_controls":      len(controls),
        "anomalous": {
            "mean_attn_to_P2": round(float(mean_p2_weight(anomalous)), 4),
            "mean_attn_to_P0": round(float(mean_p0_weight(anomalous)), 4),
            "dominant_src_counts": dominant_src_counts(anomalous),
        },
        "controls": {
            "mean_attn_to_P2": round(float(mean_p2_weight(controls)), 4),
            "mean_attn_to_P0": round(float(mean_p0_weight(controls)), 4),
            "dominant_src_counts": dominant_src_counts(controls),
        },
        "hypothesis_verdict": "",
    }

    # Verdict
    anom_p2 = summary["anomalous"]["mean_attn_to_P2"]
    ctrl_p2  = summary["controls"]["mean_attn_to_P2"]
    anom_dom = summary["anomalous"]["dominant_src_counts"]
    if anom_p2 > ctrl_p2 + 0.05 and anom_dom.get(2, 0) > len(anomalous) // 2:
        verdict = "SUPPORTED: anomalous pair shows elevated attn→P2 and P2 is dominant source. L0/last attends to P2 more in near-neighbor case."
    elif summary["anomalous"]["mean_attn_to_P0"] > summary["controls"]["mean_attn_to_P0"] + 0.05:
        verdict = "ATTENTION-SINK: anomalous pair shows elevated attn→P0 (BOS sink). Sink overflow may explain the L1/last peak."
    else:
        verdict = "INCONCLUSIVE: no clear P2-attention or sink-overflow pattern. Near-neighbor confusion may operate through distributed mechanism."
    summary["hypothesis_verdict"] = verdict

    print("=== Summary ===")
    print(f"  Anomalous mean attn→P2: {anom_p2:.4f}  "
          f"Controls mean attn→P2: {ctrl_p2:.4f}")
    print(f"  Verdict: {verdict}")

    output = {
        "experiment":      "Q4_near_neighbor_source_tracing",
        "model":           model_name,
        "layer":           layer,
        "pair_ids":        [p["pair_id"] for p in target_pairs],
        "summary":         summary,
        "results":         all_results,
        "runtime_seconds": round(total_time, 1),
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2))
    print(f"\nSaved → {output_path}  ({total_time:.0f}s)")
    return output


def main():
    ap = argparse.ArgumentParser(description="Q4: near-neighbor source tracing")
    ap.add_argument("--pair",   default="all",
                    help="Pair ID or 'all'. Default: all (anomalous + 3 controls)")
    ap.add_argument("--layer",  type=int, default=0)
    ap.add_argument("--model",  default="EleutherAI/pythia-160m")
    ap.add_argument("--output", default="output_q4_path_patch_anomaly.json")
    args = ap.parse_args()

    run_q4(pair_id=args.pair, layer=args.layer,
           model_name=args.model, output_path=args.output)


if __name__ == "__main__":
    main()
