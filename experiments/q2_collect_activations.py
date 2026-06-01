"""
Q2 Sprint 2B — Activation collection.

For each retained example in output_q2_dataset.json, capture the
residual stream activation BEFORE attention at every layer, evaluated at
the LAST TOKEN of the PROMPT (= the position from which the first output
token is predicted).

Output is a .npz with two arrays:
  activations  Shape [n_examples, n_layers, d_model], dtype float32
  labels       Shape [n_examples], dtype int64 (0=grounded, 1=ablated)

Also writes a small JSON sidecar with metadata (model, example_ids,
pattern_ids) so probes can trace back to the source examples.

Usage:
    python experiments/q2_collect_activations.py
    python experiments/q2_collect_activations.py --dataset output_q2_dataset.json

Saves: output_q2_activations.npz + output_q2_activations_meta.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig


def main():
    """Collect residual-stream activations for every prompt in the Q2 dataset and save as .npz."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="output_q2_dataset.json")
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--output", default="output_q2_activations.npz")
    ap.add_argument("--meta", default="output_q2_activations_meta.json")
    args = ap.parse_args()

    ds = json.load(open(args.dataset))
    examples = ds["examples"]
    print(f"\nQ2 Sprint 2B — activation collection")
    print(f"  Dataset:    {args.dataset}")
    print(f"  Examples:   {len(examples)}")
    print(f"  Model:      {args.model}")

    cfg = LLMConfig(
        provider="hf_local",
        model=args.model,
        temperature=0.0,
        max_tokens=1,
        use_cache=False,
    )
    client = HFLocalClient(cfg)
    n_layers = client.n_layers
    d_model = client.d_model
    hook_names = [f"blocks.{l}.hook_resid_pre" for l in range(n_layers)]
    print(f"  Layers:     {n_layers}   d_model: {d_model}")
    print(f"  Hooks:      {len(hook_names)} (resid_pre per layer)")
    print()

    activations = np.zeros((len(examples), n_layers, d_model), dtype=np.float32)
    labels = np.zeros(len(examples), dtype=np.int64)
    t_start = time.time()

    for i, ex in enumerate(examples):
        cache = client.get_activations(ex["prompt"], hook_names)
        for l, name in enumerate(hook_names):
            # Last token of the prompt
            activations[i, l, :] = cache[name][0, -1, :].numpy()
        labels[i] = ex["label"]

        if (i + 1) % 25 == 0 or i + 1 == len(examples):
            elapsed = time.time() - t_start
            eta = (elapsed / (i + 1)) * (len(examples) - i - 1)
            print(f"  [{i+1:3d}/{len(examples)}] {ex['pattern_id']:22s} "
                  f"{ex['condition']:8s} label={ex['label']} "
                  f"ETA {eta:.0f}s")

    total_time = time.time() - t_start
    print(f"\nDone in {total_time:.1f}s "
          f"(avg {total_time/len(examples)*1000:.0f}ms per example)")
    print(f"activations shape: {activations.shape}")
    print(f"labels shape:      {labels.shape}")
    print(f"label counts:      grounded={int((labels == 0).sum())}  "
          f"ablated={int((labels == 1).sum())}")

    np.savez(args.output, activations=activations, labels=labels)
    print(f"\nSaved → {args.output}  "
          f"({Path(args.output).stat().st_size / 1024 / 1024:.1f} MB)")

    meta = {
        "experiment":  "Q2_activation_collection",
        "model":       args.model,
        "dataset":     args.dataset,
        "n_examples":  len(examples),
        "n_layers":    n_layers,
        "d_model":     d_model,
        "hook":        "blocks.{l}.hook_resid_pre",
        "token_position": "last token of prompt (index -1)",
        "runtime_seconds": round(total_time, 1),
        "label_counts": {"grounded": int((labels == 0).sum()),
                         "ablated":  int((labels == 1).sum())},
        "example_ids":  [int(e["example_id"]) for e in examples],
        "pattern_ids":  [e["pattern_id"] for e in examples],
    }
    Path(args.meta).write_text(json.dumps(meta, indent=2))
    print(f"Saved → {args.meta}")


if __name__ == "__main__":
    main()
