# Future Work — Research Roadmap

## Immediate Next Steps (Sprints 3–6, 2026)

### Path Patching: L1/Last-Position Anomaly

The Producer-Consumer vs Publish-Subscribe pair shows an unexplained L1/last-position patching peak (0.94) that is not attributable to any attention head or MLP cell at the last position. Path patching — tracing which specific computational path from source token to output token carries the causal signal — is the next experiment.

**Hypothesis**: The signal routes from L0/P2 MLP output, through an attention head (possibly at L1 or later), to the last position. This would be a "lookup-and-route" mechanism: the embedding at P2 identifies the pattern, and a downstream attention head routes that information to the generation position.

**Code**: `experiments/q1_path_patch.py` (in progress)
**Expected output**: `output_q1_path_patch.json` — path-specific effect sizes for each (source_layer, source_pos) → (dest_layer, dest_pos) path.

---

### Q3: CoT Faithfulness in Retrieval-Augmented Design

**Question**: When the model generates chain-of-thought reasoning about pattern selection ("I recommend Circuit Breaker because..."), does that reasoning causally determine the final recommendation, or is the CoT a post-hoc confabulation?

**Method**:
1. **Early-exit test** (Lanham et al. 2023): Generate CoT with and without truncation at different points. If truncating the CoT mid-stream leaves the final answer unchanged, the CoT is not in the causal path.
2. **Activation patching + CoT**: Run patching (clean vs corrupted context) while generating CoT. A patch that changes the *answer* but leaves the *stated reasoning* unchanged is direct evidence of mechanistic unfaithfulness.
3. **Counterfactual reasoning test** (Turpin et al. 2023): Add a biasing hint ("I think it's the Retry pattern") to the prompt. If the model's CoT reasoning agrees with the hint despite the context indicating a different pattern, the CoT is sycophantically unfaithful.

**Why it matters**: If CoT faithfulness fails in RAG settings, then interpretability via inspecting model outputs is unreliable. Mechanical faithfulness (from activations) would be required to understand model behavior.

**Expected outputs**: `experiments/q3_cot_faithfulness.py`, `output_q3_cot_faithfulness.json`, `Q3_FINDINGS.md`

---

### Q1 Scale-Up: Phase Transition in Retrieval Mechanism?

The 160m and 410m results both show L0/P2 dominance. Open question: at what model scale do mid-layer retrieval circuits emerge?

**Experiments**:
- pythia-1.4b (24 layers, d_model=2048) — same 20-pair patching protocol
- pythia-6.9b (32 layers, d_model=4096) — same protocol if compute permits

**Prediction**: At sufficient scale, models develop attention heads that actively read the context block and route relevant information to the answer position — analogous to the IOI circuit in GPT-2 small (Wang et al. 2022) but for retrieval. The layer profile would gain a mid-layer peak, and head attribution would find a specific "context reader" head.

**Falsification condition**: If the L0 embedding dominance persists even at 6.9b, then small pretrained LMs categorically differ from larger models in their retrieval mechanism, and the boundary lies above 6.9b (or does not exist in the pythia family).

---

### Q2 Extensions

**Coherent-but-irrelevant retrieval**: Replace the garbled condition with "context for a different pattern applied to the same problem type." Does the probe still separate? This tests whether the L3 feature encodes "context is task-relevant" vs merely "context is structured text."

**SAE feature correspondence**: The L3 probe direction in pythia-160m may correspond to an interpretable sparse autoencoder feature in a larger model. Inspecting Claude 3 Sonnet SAE features (Templeton et al. 2024) for a "context coherence" feature is a longer-term goal.

**Cross-architecture**: Does the L/depth_ratio (layer 3 / 12 layers = 25%) generalise? In a 32-layer model, would the coherence feature saturate at layer 8 (25%)? Or does it track absolute depth?

---

## Longer-Term Research Questions

### Intervention Asymmetry Across Capabilities

The grounded→garbled null result (you can erase the coherence feature but cannot inject it) is a general phenomenon in steering work. Testing whether this asymmetry holds for other capabilities (factual recall, reasoning steps, instruction following) would characterise the scope of linear feature intervention.

### From Linear Probes to SAE Features

Linear probes show that a feature is *linearly readable* from a direction in activation space. They do not show the feature is *monosemantic* (corresponds to a single clean concept). The natural next step is to project the L3 probe direction onto a trained SAE basis and identify the activated features — this would move from "a direction exists" to "here is what the model represents."

### Multi-Model Context: When Does RAG Fail?

The current work studies a model that has the answer in its context and may or may not use it. A complementary study would examine what happens when the retrieved context is *wrong* (adversarial retrieval) — does the model override its parametric memory in favor of incorrect context? If so, which components carry the "trust the context" signal, and can they be selectively attenuated?

---

## Publication Plan

| Target | Status |
|--------|--------|
| Q1 LessWrong post | Draft complete — `Q1_LESSWRONG_DRAFT.md` |
| Q2 LessWrong post | Draft in progress — `Q2_LESSWRONG_DRAFT.md` |
| Q3 post | Planned after experiment completion |
| Unified arXiv preprint | Q1+Q2+Q3 combined, post-Fellowship |
