"""
Q1 Sprint 1A.5 — MLP patching for the Producer-Consumer pair.

Background (from Sprint 1A head decomp): the original L1/last-position
causal peak for Producer-Consumer vs Publish-Subscribe was 0.937 in the
resid_pre experiment, but per-head attn patching at L0 and L1 contributes
~0 at last position. The signal that arrives in the L1 residual stream
must come from somewhere upstream of L1 attention — and since L0 attention
also adds ~0 at last position, the working hypothesis is that **L0's MLP
at last position aggregates the multi-token pattern name** into the
residual stream.

This script tests that hypothesis directly. It runs `activation_patch`
with `component="mlp_out"` for the 4 Producer-Consumer problems, scanning
all (layer, position) pairs.

  - If L0/P_last is a high-effect cell → confirms the hypothesis.
  - If L0/P2 dominates → the MLP is doing its work right at the token,
    not at the last position. Differently surprising.
  - If the heatmap is diffuse → MLP is not the locus either; have to
    look at MLP at every layer or check `resid_post` − `resid_pre` deltas.

Usage:
    python experiments/q1_mlp_producer.py
Saves: output_q1_mlp_producer.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig
from experiments.q1_activation_patching import PATTERN_PAIRS, build_prompt


def main() -> None:
    """Run mlp_out activation patching for the Producer-Consumer pair and save results."""
    print("\nQ1 Sprint 1A.5 — mlp_out patching for Producer-Consumer pair")

    cfg = LLMConfig(provider="hf_local", model="EleutherAI/pythia-160m",
                    temperature=0.0, max_tokens=1, use_cache=False)
    client = HFLocalClient(cfg)
    n_layers = client.n_layers
    print(f"  Layers: {n_layers}   d_model: {client.d_model}")

    pair = next(p for p in PATTERN_PAIRS if p["pair_id"] == "producer_vs_pubsub")
    pos_tok = client.get_token_id(pair["clean_token"])
    neg_tok = client.get_token_id(pair["corrupted_token"])

    pair_results: List[Dict] = []
    all_effects: List[torch.Tensor] = []
    t0 = time.time()

    for i, problem in enumerate(pair["problems"]):
        clean_prompt = build_prompt(pair["clean_desc"], problem)
        corrupted_prompt = build_prompt(pair["corrupted_desc"], problem)

        print(f"  [{i+1}/4] {problem[:50]}")
        result = client.activation_patch(
            clean_prompt=clean_prompt,
            corrupted_prompt=corrupted_prompt,
            positive_token=pos_tok,
            negative_token=neg_tok,
            component="mlp_out",
            batched=False,
        )
        effect = result["patching_effect"]
        all_effects.append(effect)

        pl = int((effect.argmax() // effect.shape[1]).item())
        pp = int((effect.argmax() % effect.shape[1]).item())
        clean_str = result["clean_tokens"]
        seq_len = effect.shape[1]
        last_pos = seq_len - 1

        pair_results.append({
            "problem":             problem,
            "clean_logit_diff":    round(result["clean_logit_diff"], 4),
            "corrupted_logit_diff": round(result["corrupted_logit_diff"], 4),
            "max_effect":          round(float(effect.max()), 4),
            "peak_layer":          pl,
            "peak_position":       pp,
            "l0_last_effect":      round(float(effect[0, last_pos].item()), 4),
            "l0_p2_effect":        round(float(effect[0, 2].item()), 4),
            "clean_tokens":        clean_str,
            "corrupted_tokens":    result["corrupted_tokens"],
            "effect_matrix":       effect.tolist(),
        })
        print(f"         clean_ld={result['clean_logit_diff']:+.3f}  "
              f"corr_ld={result['corrupted_logit_diff']:+.3f}  "
              f"max={float(effect.max()):+.3f}  peak=L{pl}P{pp}  "
              f"L0/P_last={float(effect[0,last_pos]):+.3f}  "
              f"L0/P2={float(effect[0,2]):+.3f}")

    min_seq = min(e.shape[1] for e in all_effects)
    avg = torch.zeros(n_layers, min_seq)
    for e in all_effects:
        avg += e[:, :min_seq]
    avg /= len(all_effects)

    layer_max = avg.max(dim=1).values.tolist()
    pl = int(avg.max(dim=1).values.argmax().item())
    pp = int(avg[pl].argmax().item())

    print(f"\nDone in {time.time()-t0:.1f}s")
    print(f"Peak effect (mlp_out): L{pl} P{pp} ({avg[pl, pp]:.4f})")
    print(f"L0 last-position avg effect: {avg[0, min_seq-1]:.4f}")
    print(f"L0 P2 avg effect:            {avg[0, 2]:.4f}")
    print(f"Layer-max profile: {[round(v, 3) for v in layer_max]}")

    output = {
        "experiment": "Q1_mlp_producer",
        "model": "EleutherAI/pythia-160m",
        "component": "mlp_out",
        "pair_id": "producer_vs_pubsub",
        "n_layers": n_layers,
        "d_model": client.d_model,
        "n_problems": len(pair["problems"]),
        "runtime_seconds": round(time.time()-t0, 1),
        "avg_patching_effect": avg.tolist(),
        "peak_layer": pl,
        "peak_position": pp,
        "layer_max_profile": [round(v, 4) for v in layer_max],
        "l0_last_avg": round(float(avg[0, min_seq-1].item()), 4),
        "l0_p2_avg":   round(float(avg[0, 2].item()), 4),
        "ref_tokens":  pair_results[0]["corrupted_tokens"][:min_seq],
        "per_problem": pair_results,
    }
    Path("output_q1_mlp_producer.json").write_text(json.dumps(output, indent=2))
    print("\nSaved → output_q1_mlp_producer.json")


if __name__ == "__main__":
    main()
