# Combined Research Documents — Q1 through Q6

Each file contains three layers in one document:
1. **Plain-English Explanation** — what was asked, why, what was found (from `docs/beginner_guides/`)
2. **Research Post** — full technical LessWrong-ready draft with all results, tables, and caveats
3. **Fellowship Artifact** — structured evidence sheet with raw numbers and falsifiability conditions

All figures are embedded as relative image references pointing to `../../q*_figures/` and `../../figures/`.

---

## Documents

| File | Q | One-line summary |
|------|---|-----------------|
| [Q1_COMBINED.md](Q1_COMBINED.md) | Q1 | Context enters at L0/P2 (pattern-name token embedding); 50/50 content/position split; scale-invariant |
| [Q2_COMBINED.md](Q2_COMBINED.md) | Q2 | L3 coherence feature (AUC=1.00); causally upstream (p=0.010); steerable but not decodable |
| [Q3_COMBINED.md](Q3_COMBINED.md) | Q3 | Direct/CoT agreement 100%; CoT names correct pattern 6.25%; CoT is post-hoc confabulation |
| [Q4_COMBINED.md](Q4_COMBINED.md) | Q4 | ' Pro' sub-token ambiguity collapses P2 attention 3.4×; scale-invariant; predictive from tokenisation |
| [Q5_COMBINED.md](Q5_COMBINED.md) | Q5 | Coherence AUC=1.00; relevance AUC below chance at all layers; directions geometrically orthogonal |
| [Q6_COMBINED.md](Q6_COMBINED.md) | Q6 | Context wins 67% regardless of instruction strength; resolution at L1.89; P2 ambiguity drives near-neighbor split |

---

## Cross-reference map

```
Q1 (L0/P2 locus)
  └─ anomaly → Q4 (P2 collapse from ' Pro' ambiguity)
                    └─ predicts → Q6 (instruction-context conflict outcome)

Q2 (L3 coherence gate)
  └─ harder question → Q5 (no linear relevance feature)

Q3 (CoT post-hoc confabulation)
  └─ mechanistically predicted by Q1 (answer committed at L0/P2)
```

---

## Figure directories

| Directory | Contents |
|-----------|----------|
| `../../q1_figures/` | 12 PNGs — heatmap, per-pair, control, head decomp, scale comparison, logit lens |
| `../../q2_figures/` | 7 PNGs — AUC vs layer, CBI, FFN/attn decomp, steer-decode matrix, 1.4b scale |
| `../../q3_figures/` | 2 PNGs — faithfulness summary, truncation sweep |
| `../../q4_figures/` | 4 PNGs — P2 attn by pair, attn weights, source recovery, summary table (160m) |
| `../../q4_figures_410m/` | 4 PNGs — same 4 for 410m replication |
| `../../q5_figures/` | 4 PNGs — 40-sample run (overfitting artefact — for comparison only) |
| `../../q5_figures_126cv/` | 4 PNGs — authoritative 126-sample 5-fold CV run |
| `../../q6_figures/` | 4 PNGs — 2-strength run |
| `../../q6_figures_3strengths/` | 4 PNGs — authoritative 3-strength run |
| `../../figures/` | 6 summary diagrams (diagram1–diagram6) |

---

## LessWrong URLs (fill when posted)

| Q | Placeholder | Status |
|---|-------------|--------|
| Q1 | PLACEHOLDER_Q1_LW_URL | Not posted |
| Q2 | PLACEHOLDER_Q2_LW_URL | Not posted |
| Q3 | PLACEHOLDER_Q3_LW_URL | Not posted |
| Q4 | PLACEHOLDER_Q4_LW_URL | Not posted |
| Q5 | PLACEHOLDER_Q5_LW_URL | Not posted |
| Q6 | PLACEHOLDER_Q6_LW_URL | Not posted |

Once Q1 and Q2 are posted, run:
```bash
Q1_URL="https://www.lesswrong.com/posts/..."
Q2_URL="https://www.lesswrong.com/posts/..."
sed -i "s|PLACEHOLDER_Q1_LW_URL|${Q1_URL}|g" Q*_COMBINED.md
sed -i "s|PLACEHOLDER_Q2_LW_URL|${Q2_URL}|g" Q*_COMBINED.md
```
