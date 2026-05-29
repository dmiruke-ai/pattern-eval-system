# Future Work — Research Roadmap

## Completed (as of May 2026)

| Sprint | Result |
|--------|--------|
| Q1 activation patching (160m + 410m) | L0/P2 dominance, scale-invariant |
| Q2 probing + steering | L3 AUC=1.00, asymmetric causal effect |
| Q2 extensions (logit lens, FFN/attn decomp, steerability-decodability) | L0 MLP = 93.9% effect; L3 direction is "instruction" feature below logit-lens visibility |
| Q3 CoT faithfulness (7-test Lanham battery) | 100% direct/CoT agreement; CoT is post-hoc confabulation |

All three LessWrong drafts posting-ready. Unified narrative: L0/P2 commits the decision → L3 modulates confidence → CoT is post-hoc.

---

## Immediate Next Steps (Q4, 2026)

### Path Patching: L1/Last-Position Anomaly

The Producer-Consumer vs Publish-Subscribe pair shows an unexplained L1/last-position patching peak (0.94) that is not attributable to any attention head or MLP cell at the last position. Path patching — tracing which specific computational path from source token to output token carries the causal signal — is the next experiment.

**Hypothesis**: The signal routes from L0/P2 MLP output, through an attention head (possibly at L1 or later), to the last position. This would be a "lookup-and-route" mechanism: the embedding at P2 identifies the pattern, and a downstream attention head routes that information to the generation position.

**Code**: `experiments/q1_path_patch.py` (in progress)
**Expected output**: `output_q1_path_patch.json` — path-specific effect sizes for each (source_layer, source_pos) → (dest_layer, dest_pos) path.

---

### Q3 Scale Replication: Does CoT Faithfulness Change with Scale?

Q3 found 100% direct/CoT agreement on pythia-160m — but pythia-160m was never trained on CoT data, so incoherent reasoning is expected. The key open question is whether RLHF-trained or instruction-tuned models show a different pattern.

**Experiments**:
- pythia-410m: same 7-test battery. Q1 showed scale-invariance for the patching locus; does Q3 also hold?
- Mistral-7B-Instruct / Llama-3.1-8B-Instruct: test whether models trained to reason show higher CoT naming rates and whether the truncation sweep remains flat.

**Prediction**: The categorical decision (which pattern wins) will remain CoT-decoupled even in instruction-tuned models, because the decision is embedded at L0/P2. The CoT text will be more coherent and name the pattern more often, but will still be post-hoc (the logit is stable before CoT generation begins).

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
| Q1 LessWrong post | POSTING-READY — `Q1_LESSWRONG_DRAFT.md` |
| Q2 LessWrong post | POSTING-READY — `Q2_LESSWRONG_DRAFT.md` |
| Q3 post | POSTING-READY — `Q3_LESSWRONG_DRAFT.md` (post after Q1 + Q2) |
| Unified arXiv preprint | Q1+Q2+Q3 combined, post-Fellowship |
