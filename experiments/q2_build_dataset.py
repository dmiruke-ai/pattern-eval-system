"""
Q2 Sprint 2A — Build the grounded-vs-ablated dataset for probe training.

For each of the 21 patterns in the library, build 5 problem prompts derived
from the pattern's own fields (use_cases, failure modes, constraints,
tradeoffs, problem_type). For each problem, run the model in two conditions:

  GROUNDED  — full pattern context (name, description, components, constraints)
              injected before the problem.
  ABLATED   — only the problem statement; no pattern context at all.

This produces 21 × 5 × 2 = 210 (prompt, completion) pairs.

LABELING

The probe's binary target is "is the model in a 'retrieval was provided'
state at the moment of generating the first output token?" The input
condition is therefore the label, with one light filter:

  - GROUNDED examples are kept iff at least one component-name substring
    from the pattern appears in the completion. (Filters out cases where
    the model failed to incorporate the retrieved context, which would
    confuse the probe.)
  - ABLATED examples are all kept.

We also record `components_referenced` as a continuous diagnostic.

Usage:
    python experiments/q2_build_dataset.py
    python experiments/q2_build_dataset.py --patterns 5   # quick run

Saves: output_q2_dataset.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig


PATTERN_LIBRARY_PATH = "patterns/pattern_library.json"
GROUNDED_LABEL = 0
ABLATED_LABEL = 1
MAX_NEW_TOKENS = 40


def load_library() -> List[Dict[str, Any]]:
    """Load and return the raw pattern list from the JSON library file."""
    return json.load(open(PATTERN_LIBRARY_PATH))["patterns"]


def make_problems(p: Dict[str, Any]) -> List[str]:
    """Five problem variants per pattern, derived from its own fields."""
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
    """Build the grounded prompt string (pattern context + problem) for a pattern."""
    return (
        f"Pattern: {p['name']}.\n"
        f"Components: {', '.join(p['components'])}.\n"
        f"Constraints: {'; '.join(p['constraints'][:2])}.\n"
        f"Problem: {problem}.\n"
        f"Based on the above pattern, the key components needed are:"
    )


def build_ablated_prompt(problem: str) -> str:
    """Build the ablated prompt string (problem only, no pattern context)."""
    return (
        f"Problem: {problem}.\n"
        f"The key components needed are:"
    )


def count_component_references(completion: str, components: List[str]) -> int:
    """Case-insensitive substring count of component names in completion."""
    text = completion.lower()
    return sum(1 for c in components if c.lower() in text)


def main():
    """Build the Q2 grounded-vs-ablated dataset, generate completions, and save JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--patterns", type=int, default=None,
                    help="Limit to first N patterns (debug)")
    ap.add_argument("--output", default="output_q2_dataset.json")
    args = ap.parse_args()

    library = load_library()
    if args.patterns:
        library = library[: args.patterns]

    print(f"\nQ2 Sprint 2A — dataset construction")
    print(f"  Model:    {args.model}")
    print(f"  Patterns: {len(library)}")
    print(f"  Problems per pattern: 5")
    print(f"  Conditions: grounded + ablated")
    print(f"  Max new tokens: {MAX_NEW_TOKENS}")

    cfg = LLMConfig(
        provider="hf_local",
        model=args.model,
        temperature=0.001,
        max_tokens=MAX_NEW_TOKENS,
        use_cache=False,
    )
    client = HFLocalClient(cfg)
    print(f"  Loaded: {client}")
    print()

    examples: List[Dict[str, Any]] = []
    t_start = time.time()
    total = len(library) * 5 * 2
    i = 0

    for p_idx, p in enumerate(library):
        problems = make_problems(p)
        for q_idx, problem in enumerate(problems):
            for condition, label in [("grounded", GROUNDED_LABEL),
                                     ("ablated", ABLATED_LABEL)]:
                prompt = (build_grounded_prompt(p, problem)
                          if condition == "grounded"
                          else build_ablated_prompt(problem))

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
                    "completion":   completion,
                    "components_referenced": comp_ref,
                    "n_components":  len(p["components"]),
                    "latency_ms":   round(resp.latency_ms, 1),
                })
                i += 1
                if i % 10 == 0 or i == total:
                    elapsed = time.time() - t_start
                    eta = (elapsed / i) * (total - i)
                    print(f"  [{i:3d}/{total}] {p['id']:24s} {condition:8s} "
                          f"ref={comp_ref}/{len(p['components'])} "
                          f"ETA {eta:.0f}s")

    # Filter: drop grounded examples that referenced 0 components
    pre_filter = len(examples)
    grounded_in = sum(1 for e in examples if e["condition"] == "grounded")
    ablated_in = sum(1 for e in examples if e["condition"] == "ablated")

    filtered = []
    dropped = []
    for e in examples:
        if e["condition"] == "grounded" and e["components_referenced"] == 0:
            dropped.append(e["example_id"])
            continue
        filtered.append(e)

    grounded_out = sum(1 for e in filtered if e["condition"] == "grounded")
    ablated_out = sum(1 for e in filtered if e["condition"] == "ablated")

    print(f"\nFiltering results:")
    print(f"  Generated:                {pre_filter} examples "
          f"({grounded_in} grounded, {ablated_in} ablated)")
    print(f"  Dropped (grounded, no ref): {len(dropped)}")
    print(f"  Retained:                 {len(filtered)} examples "
          f"({grounded_out} grounded, {ablated_out} ablated)")

    total_time = time.time() - t_start
    print(f"\nDone in {total_time:.1f}s "
          f"(avg {total_time/total*1000:.0f}ms per generation)")

    output = {
        "experiment":     "Q2_dataset_construction",
        "model":          args.model,
        "n_patterns":     len(library),
        "problems_per_pattern": 5,
        "max_new_tokens": MAX_NEW_TOKENS,
        "runtime_seconds": round(total_time, 1),
        "n_generated":    pre_filter,
        "n_dropped":      len(dropped),
        "n_retained":     len(filtered),
        "n_grounded":     grounded_out,
        "n_ablated":      ablated_out,
        "label_definition": {
            "0": "grounded — pattern context provided in prompt; kept iff completion references ≥1 component",
            "1": "ablated — pattern context absent; all kept",
        },
        "examples":       filtered,
    }
    Path(args.output).write_text(json.dumps(output, indent=2))
    print(f"\nSaved → {args.output}")

    # Quick separation sanity check
    g_refs = [e["components_referenced"] for e in filtered if e["label"] == 0]
    a_refs = [e["components_referenced"] for e in filtered if e["label"] == 1]
    if g_refs and a_refs:
        print(f"\nSanity check — components referenced (mean):")
        print(f"  grounded (label 0): {sum(g_refs)/len(g_refs):.2f}")
        print(f"  ablated  (label 1): {sum(a_refs)/len(a_refs):.2f}")
        print("  (higher in grounded = expected; if reversed, dataset is broken)")


if __name__ == "__main__":
    main()
