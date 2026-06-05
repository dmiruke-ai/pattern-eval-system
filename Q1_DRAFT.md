# Where Does Retrieved Context Actually Enter the Model? An Activation-Patching Sprint on Pythia-160m

**Short version:** I ran activation patching on pythia-160m to find where retrieved context causally shapes the output. The dominant answer is L0, position 2 — the embedding of the pattern-name token — which alone recovers ~90% of the clean-vs-corrupted logit difference. But a position-swap control forced me to split that effect roughly in half: about 50% is position-specific (breaking a repetition-suppression prior), and about 50% is content-specific. The content-specific half lives in L0's MLP at the pattern-name token, not at the output position where you'd naturally look for it. The finding holds at pythia-410m with the same dominant locus but a much slower decay through the network. One anomalous peak — L1/last position, one specific pair — remains unexplained at both scales.

---

## Why I ran this

I've been building a retrieval-augmented system that fetches software design patterns and conditions a model's outputs on them. At some point I started wondering about something I'd been quietly assuming: when the model produces its first downstream token, where in the forward pass did the retrieved pattern actually matter? Not "did it matter" — of course it did, the logits shift — but *where*, mechanistically.

This matters if you care about steering or monitoring. If retrieved context creates a rich mid-layer circuit — attention heads routing pattern-specific information forward — then intervention should target those layers. If the answer is effectively "it's just the embedding," then there's no circuit to find and steering is necessarily upstream. I expected something in between. The actual answer was more deflationary.

Activation patching is the right tool: run a "clean" forward pass with the correct retrieved pattern, a "corrupted" pass with the wrong one, substitute activations one (layer, position) cell at a time, and measure how much of the clean answer each cell recovers. I ran this on pythia-160m with five pattern pairs and four problem variants each — 20 (clean, corrupted) pairs total. I chose pairs where both pattern names tokenize to a single first token so the patching position is unambiguous.

---

## Setup

```
Clean:     "Pattern: {correct_desc}. Problem: {problem}. Recommendation:"
Corrupted: "Pattern: {wrong_desc}.   Problem: {problem}. Recommendation:"
```

Pairs: Circuit Breaker vs Retry, Saga vs Two-Phase Commit, Event Sourcing vs Cache-Aside, Producer-Consumer vs Publish-Subscribe, Observer vs Adapter.

For each (layer L, position P), the metric is:

```
effect(L, P) = (patched_ld − corrupted_ld) / (clean_ld − corrupted_ld)
```

0 = no recovery, 1 = full recovery of the clean answer. I patched `resid_pre` for the main scan, then `attn.hook_z` and `mlp_out` for follow-ups.

---

## The first result: L0/P2 dominates (May 15)

Averaged across all 20 pairs:

```
L0  0.901  ███████████████████████████   ← dominant
L1  0.809  ████████████████████████
L2  0.773  ███████████████████████
…
L9  0.286  ████████
L10 0.124  ███
L11 0.028                              ← near zero
```

Peak cell: (L=0, P=2). Position 2 is the first content token of the pattern name — " Circuit", " Saga", etc. — in the prompt template `Pattern: {desc}...`. Patching that single embedding recovers about 90% of the clean-vs-corrupted logit difference.

My initial read: the mechanism is just the embedding. No retrieval circuit, no attention routing. The token itself carries the answer. That would be a clean result but a slightly deflating one — nothing to actually study.

![Activation patching heatmap — peak effect 0.901 at L0/P2, monotonically decaying to 0.028 at L11. MLP-vs-attention breakdown and position-control comparison shown right.](figures/diagram1_q1_locus.png)

---

## The control I should have run immediately (Sprint 1A, May 25)

The problem with the naive reading is that L0/P2 patching conflates two very different things:

- **Content-specific:** the correct pattern name's embedding carries information that favours the right logit
- **Position-specific:** the corrupted pass already has a strong repetition-suppression prior on the wrong pattern name — it just saw " Circuit" at P2, so it doesn't want to predict " Circuit" again at the output. Patching *anything else* at P2 might partially break that prior regardless of what you patch in.

To separate these: instead of patching in the clean pattern embedding, patch in a content-unrelated single-token word (" banana", " yellow", " tomato", " mountain", " kitchen") and measure how much of the original effect survives.

| | Original (clean P2) | Control (random P2) |
|---|---|---|
| Mean L0/P2 effect | 0.901 | 0.463 |
| Layer-max shape | L0 dominant | L0 dominant |
| Peak (layer, pos) | L0, P2 | L0, P2 |

About 51% of the original L0/P2 effect is positional. The remaining ~0.44 is content-specific. The structural finding holds — L0 still dominates — but the "the embedding alone drives the answer" story was overstating the content contribution by roughly 2×.

I would have published the uncorrected version a month ago. The control did real work.

*Figures: `q1_figures/q1_control_heatmap.png`, `q1_figures/q1_control_l0p2_per_pair.png`*

---

## Where the content-specific signal actually lives (Sprint 1A.5)

One pair — Producer-Consumer vs Publish-Subscribe — showed a second strong peak at L1/last position (effect 0.94) in the original scan. That looked like attention routing: L1 aggregating the multi-token pattern name and writing a summary to the final position. I ran a per-head decomposition on L0 and L1 to find it.

| Layer | All-heads at last pos | Best single head (last pos) | Best head (all positions) |
|---|---|---|---|
| L0 | −0.009 | H3: +0.003 | H0: −0.226 |
| L1 | −0.003 | H5: +0.008 | H6: −0.105 |

Nothing at the last position. Every per-head effect there is in [−0.005, +0.009] — effectively noise, and heads disagree in sign, so the full-layer null isn't masking a large cancellation.

Next guess: L0's MLP writes a summary of the pattern name into some downstream position.

| Cell | MLP effect |
|---|---|
| L0 / P2 (pattern-name token) | **0.627** |
| L0 / last position | 0.123 |
| L1+ / any position | < 0.10 |

The content-specific component from the control (~0.44 in the resid_pre delta) lines up with L0's MLP at P2 (0.63 in the mlp_out scan — comparable magnitude). But it's localised at the pattern-name token itself, not at the output position where you'd want to read it. L1+ MLPs add almost nothing.

So the L1/last peak of 0.94 for Producer-Consumer remains unaccounted for: not L0 attention, not L1 attention, not any MLP at the last position. The signal has to be arriving at L1/last via the residual stream from somewhere upstream, but the whole-head patching scan doesn't see it. Path-patching at the (head, source-position) level is the obvious next step.

*Figures: `q1_figures/q1_head_decomp_l0.png`, `q1_figures/q1_head_decomp_l1.png`*

---

## Does it hold at 410m? (Sprint 1B)

Pythia-410m: 24 layers, d_model=1024. Same 20 pairs.

**The dominant locus is identical.** L0–L1 still wins; no mid-layer retrieval circuit appears.

```
         160m (12L)   410m (24L)
L0       0.901        0.897
L1       0.809        0.902
L2–L6    0.77–0.66    0.76–0.67
L11      0.028        0.623   ← 160m is done; 410m still at 0.62
L22–23   —            ~0.01
```

The meaningful difference is the tail. 160m decays to near-zero by L11. 410m carries the signal all the way to L22 — it doesn't develop a new circuit, it just doesn't let go of the early signal. Whether that's interesting or trivial I'm not sure.

**Content/position split at 410m:**

| | 160m | 410m |
|---|---|---|
| L0/P2 original | 0.901 | 0.897 |
| Control (random P2) | 0.463 | 0.515 |
| Content-specific Δ | 0.438 | 0.382 |
| Position share | 51% | 57% |
| Content share | 49% | 43% |

Slightly more positional at 410m — the absolute content-specific delta is similar (0.44 vs 0.38), so this is a ratio effect from a slightly stronger position bias, not a weaker content signal.

**Head decomposition at 410m:** same null as 160m. All per-head last-position effects < 0.01. The unattributed L1/last peak for Producer-Consumer persists at this scale, which rules out it being an artifact of 160m specifically.

*Figures: `q1_figures/q1_160m_vs_410m_layer_max.png`, `q1_figures/q1_160m_vs_410m_l0p2.png`, `q1_figures/q1_160m_vs_410m_head_decomp.png`*

---

## Caveats

- Two models, same architecture family, same training data. I don't know if this holds for instruction-tuned or RLHF-trained models, or anything significantly larger.
- One prompt template. The `Pattern: {desc}. Problem: {p}. Recommendation:` format may distribute the signal differently from, say, a RAG-style system prompt.
- Five pairs. The Producer-Consumer anomaly is genuinely odd and I don't know if it generalises to other multi-token-name pairs.
- I chose pairs with single-first-token names specifically to keep the patching position unambiguous. Multi-token pattern names need a different experimental design.

---

## What changed in my mental model

Before this sprint I'd have described the mechanism as: "retrieved context enters at the embedding and propagates through the residual stream." That's technically true but misleading. More accurate:

> For this prompt template on pythia-160m and 410m, about half the L0/P2 effect is positional (breaking a repetition-suppression prior on the corrupted name) and about half is content-specific, concentrated in L0's MLP at the pattern-name token. There is no mid-layer retrieval circuit. The content/position split at the dominant locus is real and easy to miss without a position control. For one specific pair, an unattributed upstream residual remains at L1/last position — path patching at the (head, source-pos) level is needed to localise it.

Less tidy, but closer to what the data actually shows.

---

## Reproducibility

All code is in [pattern-eval-system](https://github.com/dmiruke-ai/pattern-eval-system) on `master`.

| Script | What it does | Runtime (CPU) |
|---|---|---|
| `experiments/q1_activation_patching.py` | Original 160m scan | ~25 min |
| `experiments/q1_control.py` | Position control | ~17 min |
| `experiments/q1_head_decomp.py --layer 0\|1 --pair producer_vs_pubsub` | Head decomposition | ~22 s/layer |
| `experiments/q1_mlp_producer.py` | MLP follow-up | ~4 min |
| `scripts/run_sprint_1b.sh` | Full 410m replication | ~4 hr CPU |
| `experiments/q1_b_compare.py` | Comparison figures | seconds |

Raw outputs: `output_q1_*.json`. Figures: `q1_figures/`. Implemented with TransformerLens hooks on HuggingFace checkpoints. No GPU required for 160m.

![Target repo layout: one file per experiment, results checked in, seeds centralised — what "clone and get the same numbers" looks like.](figures/demo_B_repo_layout.png)

---

## What I would do next

The main open question is the Producer-Consumer L1/last peak. The per-head scan ruled out individual attention heads at the last position, but it patched whole hook_z values — a single (head, source-position) pair routing P2's content forward wouldn't show up. Path patching is the right tool. I'd also run a wider pair set with multi-token pattern names to test whether the anomaly is a tokenization artifact or something more general.

The Q2 follow-up — probing for retrieval presence at the final position — is done. The short version: a length-matched probe (garbled context control) finds L3 AUC=1.00 with shuffled labels at chance throughout. Erasing the L3 probe direction causally degrades output (p=0.010, dose-response); injecting it into garbled prompts does nothing. See the companion post for the full story.

If the L1/last unattributed peak pattern is familiar from other small-model work, I'd genuinely like to know.
