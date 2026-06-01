"""
Q2 Sprint 2A.5 — Length-matched dataset for the grounded-vs-garbled probe.

Sprint 2C produced AUC=1.0 from L1 onwards on the original grounded-vs-ablated
dataset. That result was a prompt-length artifact: grounded prompts were
~60 tokens; ablated prompts were ~15 tokens. Any layer past L0 trivially
separates "long structured prompt" from "short bare prompt".

This sprint replaces the ablated condition with a GARBLED-grounded condition:

  GROUNDED  — as before. Real pattern context: name, components, constraints.
  GARBLED   — same prompt template and same token count as grounded, but the
              context block ("Pattern: ... Constraints: ...") is replaced with
              tokens sampled from OTHER patterns' equivalent blocks. Sampling
              is at the model-tokenizer level so per-example token count is
              exact.

Label 0 = grounded; label 1 = garbled. The probe now asks: "does the model
encode whether the prompt's context block is coherent retrieved content vs.
length-matched gibberish?"

Usage:
    python experiments/q2_build_dataset_lenmatched.py
    python experiments/q2_build_dataset_lenmatched.py --patterns 5    # quick

Saves: output_q2_dataset_v2.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig


PATTERN_LIBRARY_PATH = "patterns/pattern_library.json"
GROUNDED_LABEL = 0
GARBLED_LABEL = 1
MAX_NEW_TOKENS = 40
RANDOM_SEED = 42

# The split marker that separates the (model-readable) context block from
# the per-example problem statement. The garbled condition replaces only
# the context block; the suffix is identical between conditions, so per-pair
# token-count parity for the *whole* prompt follows from parity on the context.
SPLIT_MARKER = "\nProblem:"


def load_library() -> List[Dict[str, Any]]:
    """Load and return the raw pattern list from the JSON library file."""
    return json.load(open(PATTERN_LIBRARY_PATH))["patterns"]


def make_problems(p: Dict[str, Any]) -> List[str]:
    """Same five problems per pattern as q2_build_dataset.py."""
    use_cases = p.get("metadata", {}).get("use_cases", [])
    uc = use_cases[0] if use_cases else f"a {p['problem_type']} system"
    failure = p["failure_modes"][0] if p.get("failure_modes") else "common failures"
    constraint = p["constraints"][0] if p.get("constraints") else "standard constraints"
    tradeoff = p["tradeoffs"][0] if p.get("tradeoffs") else "common tradeoffs"
    return [
        f"implementing a system for {uc}",
        f"handling the failure mode: {failure}",
        f"satisfying the constraint that: {constraint}",
        f"building a robust solution for {p['problem_type'].replace('_', ' ')} concerns",
        f"managing the tradeoff: {tradeoff}",
    ]


def build_grounded_prompt(p: Dict[str, Any], problem: str) -> str:
    """Build the full grounded prompt (pattern context + problem suffix)."""
    return (
        f"Pattern: {p['name']}.\n"
        f"Components: {', '.join(p['components'])}.\n"
        f"Constraints: {'; '.join(p['constraints'][:2])}.\n"
        f"Problem: {problem}.\n"
        f"Based on the above pattern, the key components needed are:"
    )


def build_context_block(p: Dict[str, Any]) -> str:
    """The substring of the grounded prompt that comes BEFORE '\\nProblem:'."""
    return (
        f"Pattern: {p['name']}.\n"
        f"Components: {', '.join(p['components'])}.\n"
        f"Constraints: {'; '.join(p['constraints'][:2])}."
    )


def build_garbled_prompt(
    p: Dict[str, Any],
    problem: str,
    tokenizer,
    pool_token_ids: np.ndarray,
    rng: np.random.Generator,
) -> str:
    """
    Token-level construction. Tokenize the grounded context block, sample
    the same number of token IDs from `pool_token_ids` (which is built from
    OTHER patterns' context-block tokens), decode, glue with the unchanged
    suffix ("\\nProblem: ... key components needed are:").
    """
    grounded_context = build_context_block(p)
    n_context_tokens = len(tokenizer.encode(grounded_context))

    sampled = rng.choice(pool_token_ids, size=n_context_tokens, replace=True)
    garbled_context = tokenizer.decode(sampled.tolist())

    suffix = (
        f"\nProblem: {problem}.\n"
        f"Based on the above pattern, the key components needed are:"
    )
    return garbled_context + suffix


def build_pool(library: List[Dict[str, Any]], exclude_id: str, tokenizer) -> np.ndarray:
    """Concatenate tokenized context blocks of every pattern except `exclude_id`."""
    ids: List[int] = []
    for q in library:
        if q["id"] == exclude_id:
            continue
        ids.extend(tokenizer.encode(build_context_block(q)))
    return np.array(ids, dtype=np.int64)


def count_component_references(completion: str, components: List[str]) -> int:
    """Count how many component names appear (case-insensitively) in completion."""
    text = completion.lower()
    return sum(1 for c in components if c.lower() in text)


def main():
    """Build the length-matched Q2 dataset with grounded vs. garbled prompts and save JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--patterns", type=int, default=None,
                    help="Limit to first N patterns (debug)")
    ap.add_argument("--output", default="output_q2_dataset_v2.json")
    args = ap.parse_args()

    library = load_library()
    if args.patterns:
        library = library[: args.patterns]

    print(f"\nQ2 Sprint 2A.5 — length-matched dataset construction")
    print(f"  Model:    {args.model}")
    print(f"  Patterns: {len(library)}")
    print(f"  Problems per pattern: 5")
    print(f"  Conditions: grounded + garbled (token-length matched)")
    print(f"  Max new tokens: {MAX_NEW_TOKENS}")
    print(f"  RNG seed: {RANDOM_SEED}")

    cfg = LLMConfig(
        provider="hf_local",
        model=args.model,
        temperature=0.001,
        max_tokens=MAX_NEW_TOKENS,
        use_cache=False,
    )
    client = HFLocalClient(cfg)
    tokenizer = client._model.tokenizer
    print(f"  Loaded: {client}")
    print()

    rng = np.random.default_rng(RANDOM_SEED)
    examples: List[Dict[str, Any]] = []
    t_start = time.time()
    total = len(library) * 5 * 2
    i = 0

    # Per-pattern token-length-parity diagnostics
    len_deltas: List[int] = []

    for p in library:
        problems = make_problems(p)
        pool_ids = build_pool(library, p["id"], tokenizer)
        for q_idx, problem in enumerate(problems):
            grounded_prompt = build_grounded_prompt(p, problem)
            garbled_prompt = build_garbled_prompt(p, problem, tokenizer, pool_ids, rng)

            grounded_n_tok = len(tokenizer.encode(grounded_prompt))
            garbled_n_tok = len(tokenizer.encode(garbled_prompt))
            len_deltas.append(abs(grounded_n_tok - garbled_n_tok))

            for condition, label, prompt in [
                ("grounded", GROUNDED_LABEL, grounded_prompt),
                ("garbled",  GARBLED_LABEL,  garbled_prompt),
            ]:
                resp = client.generate(prompt)
                completion = resp.content
                comp_ref = count_component_references(completion, p["components"])

                examples.append({
                    "example_id":   i,
                    "pattern_id":   p["id"],
                    "pattern_name": p["name"],
                    "problem_idx":  q_idx,
                    "problem":      problem,
                    "condition":    condition,
                    "label":        label,
                    "prompt":       prompt,
                    "prompt_n_tokens": grounded_n_tok if condition == "grounded" else garbled_n_tok,
                    "completion":   completion,
                    "components_referenced": comp_ref,
                    "n_components": len(p["components"]),
                    "latency_ms":   round(resp.latency_ms, 1),
                })
                i += 1
                if i % 10 == 0 or i == total:
                    elapsed = time.time() - t_start
                    eta = (elapsed / i) * (total - i)
                    print(f"  [{i:3d}/{total}] {p['id']:24s} {condition:8s} "
                          f"ref={comp_ref}/{len(p['components'])} "
                          f"tok={examples[-1]['prompt_n_tokens']:3d} "
                          f"ETA {eta:.0f}s")

    # Filter: drop grounded examples with 0 component references (same rule as v1)
    pre_filter = len(examples)
    grounded_in = sum(1 for e in examples if e["condition"] == "grounded")
    garbled_in = sum(1 for e in examples if e["condition"] == "garbled")

    filtered: List[Dict[str, Any]] = []
    dropped: List[int] = []
    for e in examples:
        if e["condition"] == "grounded" and e["components_referenced"] == 0:
            dropped.append(e["example_id"])
            continue
        filtered.append(e)

    grounded_out = sum(1 for e in filtered if e["condition"] == "grounded")
    garbled_out = sum(1 for e in filtered if e["condition"] == "garbled")

    print(f"\nFiltering results:")
    print(f"  Generated:                {pre_filter} examples "
          f"({grounded_in} grounded, {garbled_in} garbled)")
    print(f"  Dropped (grounded, no ref): {len(dropped)}")
    print(f"  Retained:                 {len(filtered)} examples "
          f"({grounded_out} grounded, {garbled_out} garbled)")

    # Token-length parity report
    deltas = np.array(len_deltas)
    print(f"\nToken-length parity (per pair, |grounded - garbled|):")
    print(f"  mean={deltas.mean():.2f}  median={np.median(deltas):.0f}  "
          f"max={int(deltas.max())}  pct(==0)={(deltas == 0).mean()*100:.0f}%")

    # Mean prompt lengths per class (for the writeup)
    g_lens = [e["prompt_n_tokens"] for e in filtered if e["label"] == 0]
    a_lens = [e["prompt_n_tokens"] for e in filtered if e["label"] == 1]
    g_refs = [e["components_referenced"] for e in filtered if e["label"] == 0]
    a_refs = [e["components_referenced"] for e in filtered if e["label"] == 1]

    print(f"\nMean prompt length:  grounded={np.mean(g_lens):.1f}  "
          f"garbled={np.mean(a_lens):.1f}  delta={np.mean(g_lens)-np.mean(a_lens):+.1f}")
    if g_refs and a_refs:
        print(f"Mean component refs: grounded={np.mean(g_refs):.2f}  "
              f"garbled={np.mean(a_refs):.2f}  "
              f"(higher in grounded = expected)")

    total_time = time.time() - t_start
    print(f"\nDone in {total_time:.1f}s "
          f"(avg {total_time/total*1000:.0f}ms per generation)")

    output = {
        "experiment":     "Q2_dataset_lenmatched",
        "model":          args.model,
        "n_patterns":     len(library),
        "problems_per_pattern": 5,
        "max_new_tokens": MAX_NEW_TOKENS,
        "random_seed":    RANDOM_SEED,
        "runtime_seconds": round(total_time, 1),
        "n_generated":    pre_filter,
        "n_dropped":      len(dropped),
        "n_retained":     len(filtered),
        "n_grounded":     grounded_out,
        "n_ablated":      garbled_out,           # kept the legacy key for the
                                                 # downstream scripts & tests
        "n_garbled":      garbled_out,           # also expose the honest name
        "token_length_parity": {
            "mean_abs_delta":   float(deltas.mean()),
            "median_abs_delta": float(np.median(deltas)),
            "max_abs_delta":    int(deltas.max()),
            "pct_exact_match":  float((deltas == 0).mean()),
            "mean_prompt_len_grounded": float(np.mean(g_lens)),
            "mean_prompt_len_garbled":  float(np.mean(a_lens)),
        },
        "label_definition": {
            "0": "grounded — real pattern context (name, components, constraints) in prompt",
            "1": "garbled  — same template + same token count as grounded, but context block "
                 "tokens are sampled from other patterns' context blocks",
        },
        "examples":       filtered,
    }
    Path(args.output).write_text(json.dumps(output, indent=2))
    print(f"\nSaved → {args.output}")


if __name__ == "__main__":
    main()
