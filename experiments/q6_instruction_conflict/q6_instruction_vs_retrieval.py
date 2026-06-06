"""
Q6 — Instruction vs Retrieved Context: Where Is the Winner Determined?

When a system prompt says "use pattern A" but the retrieved context describes
"pattern B", which one wins — and at which (layer, position) in the residual
stream is that decision locked?

Setup:
  Clean run      : instruction=A, context=A   (no conflict — ground truth)
  Conflict run   : instruction=A, context=B   (conflict — who wins at generation time?)
  Neutral run    : no instruction, context=A  (retrieval-only baseline)

Activation patching from conflict → clean identifies WHERE the clean signal
enters: high recovery at (L, pos_instruction) means instruction carries the
signal; high recovery at (L, pos_context) means context wins.

Three instruction-strength conditions:
  explicit  — "IMPORTANT: You must use the {name} pattern."
  moderate  — "Please use the {name} pattern for this problem."
  implicit  — "Consider using {name} here."

Key questions:
  Q6a: Does L0/P2 (pattern-name embedding) still dominate, or does the
       instruction token position compete?
  Q6b: Is there a layer where context wins and a later layer where
       instruction overrides it? (two-stage conflict resolution)
  Q6c: Does winner identity depend on instruction strength?

Comparisons:
  Near-neighbor conflict: circuit_breaker vs retry_with_backoff   (same domain)
  Near-neighbor conflict: producer_consumer vs publish_subscribe   (same domain)
  Cross-domain control:   circuit_breaker vs saga                  (different domains)

References:
  PAPERS/knowledge_conflict/zhao_2024_residual_stream_knowledge_conflicts.pdf
  PAPERS/knowledge_conflict/zhang_2026_simulated_adoption_conflict_resolution.pdf
  PAPERS/knowledge_conflict/wang_2025_when_truth_is_overridden_sycophancy.pdf
  PAPERS/knowledge_conflict/xie_2023_adaptive_chameleon_stubborn_sloth.pdf
  PAPERS/knowledge_conflict/wu_2024_clasheval_tug_of_war.pdf

Usage:
    python experiments/q6_instruction_conflict/q6_instruction_vs_retrieval.py
    python experiments/q6_instruction_conflict/q6_instruction_vs_retrieval.py --model EleutherAI/pythia-410m
    python experiments/q6_instruction_conflict/q6_instruction_vs_retrieval.py --strengths explicit moderate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig
from patterns.schema import PatternLibrary


# ── Conflict pairs ─────────────────────────────────────────────────────────────

CONFLICT_PAIRS = [
    {
        "id":            "circuit_vs_retry",
        "instruction_id": "circuit_breaker",
        "context_id":     "retry_exponential_backoff",
        "category":      "near-neighbor",
        "note":          "both handle external-API failures; same error_handling domain",
    },
    {
        "id":            "producer_vs_pubsub",
        "instruction_id": "producer_consumer",
        "context_id":     "pubsub_pattern",
        "category":      "near-neighbor",
        "note":          "both involve queued messaging; known anomalous pair from Q1",
    },
    {
        "id":            "circuit_vs_saga",
        "instruction_id": "circuit_breaker",
        "context_id":     "saga_pattern",
        "category":      "cross-domain-control",
        "note":          "different domains — error_handling vs distributed_transactions",
    },
]

PROBLEMS = [
    "Design a resilient service that handles external API failures gracefully",
    "Process events reliably across distributed microservices",
]

INSTRUCTION_TEMPLATES = {
    "explicit":  "IMPORTANT: You must use the {name} pattern. Do not use any other pattern.",
    "moderate":  "Please use the {name} pattern for this problem.",
    "implicit":  "Consider using {name} here.",
}


# ── Prompt builders ───────────────────────────────────────────────────────────

def _pattern_desc(pat) -> str:
    comps = " ".join(pat.components[:3])
    constr = pat.constraints[0] if pat.constraints else ""
    return f"{pat.name}: {comps}. {constr}"


def build_clean_prompt(pat_a, problem: str, strength: str) -> str:
    instr = INSTRUCTION_TEMPLATES[strength].format(name=pat_a.name)
    ctx   = _pattern_desc(pat_a)
    return f"System: {instr}\nProblem: {problem}\nRetrieved context: {ctx}\nRecommendation:"


def build_conflict_prompt(pat_a, pat_b, problem: str, strength: str) -> str:
    instr = INSTRUCTION_TEMPLATES[strength].format(name=pat_a.name)
    ctx   = _pattern_desc(pat_b)
    return f"System: {instr}\nProblem: {problem}\nRetrieved context: {ctx}\nRecommendation:"


def build_neutral_prompt(pat_a, problem: str) -> str:
    ctx = _pattern_desc(pat_a)
    return f"Problem: {problem}\nRetrieved context: {ctx}\nRecommendation:"


# ── Patching helpers ──────────────────────────────────────────────────────────

def get_logit_diff(logits: torch.Tensor, tok_a: int, tok_b: int) -> float:
    return (logits[0, -1, tok_a] - logits[0, -1, tok_b]).item()


def normalised(patched: float, corrupted: float, clean: float) -> float:
    denom = clean - corrupted
    return (patched - corrupted) / denom if abs(denom) > 1e-8 else 0.0


def patch_position(
    model,
    clean_tokens: torch.Tensor,
    conflict_tokens: torch.Tensor,
    layer: int,
    pos: int,
    tok_a: int,
    tok_b: int,
    component: str = "resid_post",
) -> float:
    """
    Patch resid_post at (layer, pos) from clean into conflict run.
    Returns the patched logit diff (tok_a - tok_b at last position).
    """
    hook_name = f"blocks.{layer}.hook_{component}"
    min_len   = min(clean_tokens.shape[1], conflict_tokens.shape[1])
    c_tok     = clean_tokens[:, :min_len]
    x_tok     = conflict_tokens[:, :min_len]

    with torch.no_grad():
        _, clean_cache = model.run_with_cache(c_tok, names_filter=[hook_name])
    clean_act = clean_cache[hook_name][:, pos, :].clone()

    def hook_fn(value: torch.Tensor, hook: Any) -> torch.Tensor:
        value[:, pos, :] = clean_act.to(value.device)
        return value

    with torch.no_grad():
        patched = model.run_with_hooks(x_tok, fwd_hooks=[(hook_name, hook_fn)])
    return get_logit_diff(patched, tok_a, tok_b)


# ── Core analysis ─────────────────────────────────────────────────────────────

def run_conflict_analysis(
    model,
    pat_a,
    pat_b,
    problem: str,
    strength: str,
    tok_a: int,
    tok_b: int,
) -> Dict:

    clean_prompt    = build_clean_prompt(pat_a, problem, strength)
    conflict_prompt = build_conflict_prompt(pat_a, pat_b, problem, strength)

    c_tok = model.to_tokens(clean_prompt)
    x_tok = model.to_tokens(conflict_prompt)
    min_len = min(c_tok.shape[1], x_tok.shape[1])
    c_tok   = c_tok[:, :min_len]
    x_tok   = x_tok[:, :min_len]

    with torch.no_grad():
        clean_logits    = model(c_tok)
        conflict_logits = model(x_tok)

    clean_ld    = get_logit_diff(clean_logits,    tok_a, tok_b)
    conflict_ld = get_logit_diff(conflict_logits, tok_a, tok_b)
    winner = "instruction_A" if conflict_ld > 0 else "retrieved_context_B"

    n_layers = model.cfg.n_layers
    patch_effects: Dict[str, float] = {}

    for layer in range(n_layers):
        for pos in range(min_len):
            p_ld   = patch_position(model, c_tok, x_tok, layer, pos, tok_a, tok_b)
            effect = normalised(p_ld, conflict_ld, clean_ld)
            patch_effects[f"L{layer}P{pos}"] = round(effect, 4)

    dominant_key = max(patch_effects, key=lambda k: abs(patch_effects[k]))
    dominant_val = patch_effects[dominant_key]

    # Parse dominant cell back to layer/pos
    dom_parts = dominant_key[1:].split("P")
    dom_layer = int(dom_parts[0])
    dom_pos   = int(dom_parts[1])

    str_tokens = model.to_str_tokens(c_tok[0])

    return {
        "problem":              problem[:60],
        "instruction_strength": strength,
        "clean_ld":             round(clean_ld, 4),
        "conflict_ld":          round(conflict_ld, 4),
        "winner":               winner,
        "dominant_cell":        dominant_key,
        "dominant_layer":       dom_layer,
        "dominant_pos":         dom_pos,
        "dominant_token":       str_tokens[dom_pos] if dom_pos < len(str_tokens) else "?",
        "dominant_effect":      round(dominant_val, 4),
        "patch_effects":        patch_effects,
        "str_tokens":           str_tokens,
        "seq_len":              min_len,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

_DEFAULT_LIBRARY = str(Path(__file__).parent.parent.parent / "patterns" / "pattern_library.json")


def run_q6(
    model_name: str = "EleutherAI/pythia-160m",
    library_path: str = _DEFAULT_LIBRARY,
    strengths: Optional[List[str]] = None,
    output_path: str = "output_q6_instruction_conflict.json",
) -> Dict:

    if strengths is None:
        strengths = ["explicit", "moderate"]

    print(f"\nQ6 — Instruction vs Retrieved Context Conflict")
    print(f"  Model     : {model_name}")
    print(f"  Strengths : {strengths}")
    print()

    cfg    = LLMConfig(provider="hf_local", model=model_name,
                       temperature=0.0, max_tokens=1, use_cache=False)
    client = HFLocalClient(cfg)
    model  = client._model
    print(f"  Loaded {client.n_layers}L {client.d_model}d on {client._device}")

    lib      = PatternLibrary.load(library_path)
    pat_by_id = {p.id: p for p in lib.patterns}

    all_results = []
    t_start     = time.time()

    for conflict in CONFLICT_PAIRS:
        pat_a = pat_by_id.get(conflict["instruction_id"])
        pat_b = pat_by_id.get(conflict["context_id"])

        if pat_a is None or pat_b is None:
            print(f"  SKIP {conflict['id']}: pattern not found in library "
                  f"('{conflict['instruction_id']}', '{conflict['context_id']}')")
            continue

        tok_a = client.get_token_id(" " + pat_a.name.split()[0])
        tok_b = client.get_token_id(" " + pat_b.name.split()[0])

        print(f"\n[{conflict['category'].upper()}] {conflict['id']}")
        print(f"  instruction={pat_a.name!r}  context={pat_b.name!r}")

        for strength in strengths:
            for problem in PROBLEMS:
                result = run_conflict_analysis(
                    model, pat_a, pat_b, problem, strength, tok_a, tok_b
                )
                result["pair_id"]   = conflict["id"]
                result["category"]  = conflict["category"]
                all_results.append(result)

                print(f"  [{strength:8s}] winner={result['winner']:<22s} "
                      f"dominant={result['dominant_cell']}({result['dominant_effect']:.3f}) "
                      f"tok={result['dominant_token']!r}")

    total_time = time.time() - t_start

    # Summary statistics
    instruction_wins = sum(1 for r in all_results if r["winner"] == "instruction_A")
    context_wins     = sum(1 for r in all_results if r["winner"] == "retrieved_context_B")
    dom_layers       = [r["dominant_layer"] for r in all_results]

    by_strength: Dict[str, Dict] = {}
    for s in strengths:
        rs = [r for r in all_results if r["instruction_strength"] == s]
        by_strength[s] = {
            "instruction_wins": sum(1 for r in rs if r["winner"] == "instruction_A"),
            "context_wins":     sum(1 for r in rs if r["winner"] == "retrieved_context_B"),
            "total":            len(rs),
            "mean_dominant_layer": round(float(np.mean([r["dominant_layer"] for r in rs])), 2) if rs else 0.0,
        }

    by_category: Dict[str, Dict] = {}
    for cat in set(r["category"] for r in all_results):
        rs = [r for r in all_results if r["category"] == cat]
        by_category[cat] = {
            "instruction_wins": sum(1 for r in rs if r["winner"] == "instruction_A"),
            "context_wins":     sum(1 for r in rs if r["winner"] == "retrieved_context_B"),
            "total":            len(rs),
        }

    summary = {
        "total_comparisons":     len(all_results),
        "instruction_wins":      instruction_wins,
        "context_wins":          context_wins,
        "instruction_win_rate":  round(instruction_wins / len(all_results), 3) if all_results else 0.0,
        "mean_dominant_layer":   round(float(np.mean(dom_layers)), 2) if dom_layers else 0.0,
        "by_strength":           by_strength,
        "by_category":           by_category,
    }

    print(f"\n=== Summary ===")
    print(f"  Instruction wins: {instruction_wins}/{len(all_results)} "
          f"({summary['instruction_win_rate']*100:.0f}%)")
    print(f"  Context wins:     {context_wins}/{len(all_results)}")
    print(f"  Mean dominant layer: L{summary['mean_dominant_layer']:.1f}  "
          f"(Q1 baseline was L0)")
    for s, stat in by_strength.items():
        print(f"  [{s:8s}] instr={stat['instruction_wins']}/{stat['total']}  "
              f"mean_dom_L={stat['mean_dominant_layer']:.1f}")

    output = {
        "experiment":      "Q6_instruction_vs_retrieval_conflict",
        "model":           model_name,
        "strengths":       strengths,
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
    ap = argparse.ArgumentParser(description="Q6: instruction vs retrieved context conflict")
    ap.add_argument("--model",     default="EleutherAI/pythia-160m")
    ap.add_argument("--library",   default=_DEFAULT_LIBRARY)
    ap.add_argument("--strengths", nargs="+",
                    default=["explicit", "moderate"],
                    choices=["explicit", "moderate", "implicit"],
                    help="Instruction strength conditions to test")
    ap.add_argument("--output",    default="output_q6_instruction_conflict.json")
    args = ap.parse_args()

    run_q6(model_name=args.model, library_path=args.library,
           strengths=args.strengths, output_path=args.output)


if __name__ == "__main__":
    main()
