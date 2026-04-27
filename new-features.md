# New Interpretability Features - Integration Roadmap

**Status**: Planned for Next Session
**Document Created**: April 27, 2026
**Based On**: interpretsbility-docs.md research

---

## Overview

This document outlines new interpretability features to integrate into the pattern-eval-system, based on cutting-edge LLM interpretability research. These features will enhance our understanding of how LLMs select and reason about design patterns.

---

## Quick Integration Roadmap

### Phase 1: Quick Wins (1-2 days) ⚡

#### 1. **Activation Patching** - Immediate causality insights ⭐⭐⭐
**What**: Identify which attention heads/layers are causally responsible for pattern selection

**Why**: Understand *why* the LLM chose specific patterns, not just *what* it chose

**Implementation**:
- Module: `interpretability/activation_patcher.py`
- Extends: `mechanistic_analyzer.py`

**Key Methods**:
```python
class ActivationPatcher:
    def patch_head(self, layer_idx: int, head_idx: int) -> float:
        """
        "Knock out" a specific attention head and measure impact.
        Returns: causal_importance score (0-1)
        """

    def find_critical_heads(self, task: str) -> List[Tuple[int, int, float]]:
        """
        Identify which heads are critical for pattern selection.
        Returns: [(layer, head, importance)]
        """

    def compare_patterns(self, pattern_a: str, pattern_b: str) -> Dict:
        """
        Find which heads differentiate between two patterns.
        """
```

**Use Cases**:
- "Which attention head is responsible for choosing Circuit Breaker over Retry?"
- "What layers are critical for understanding error_handling vs concurrency?"
- "Can we identify a 'pattern selection' circuit?"

**Expected Output**:
```json
{
  "critical_heads": [
    {"layer": 8, "head": 3, "importance": 0.89, "role": "pattern_category_detection"},
    {"layer": 10, "head": 1, "importance": 0.76, "role": "constraint_checking"}
  ],
  "causal_flow": "layer_8_head_3 -> layer_10_head_1 -> final_decision"
}
```

---

#### 2. **Perturbation Studies** - Validate attention scores ⭐⭐⭐
**What**: Systematically remove/mask input features to validate their importance

**Why**: Ensure our attention scores and attributions are actually meaningful

**Implementation**:
- Module: `interpretability/perturbation_analyzer.py`
- Integrates with: `behavioral_analyzer.py`

**Key Methods**:
```python
class PerturbationAnalyzer:
    def ablate_feature(self, feature: str, input_text: str) -> Dict:
        """
        Remove a feature and measure impact on output.
        Returns: {accuracy_drop, confidence_change}
        """

    def mask_study(self, masking_strategy: str) -> List[Dict]:
        """
        Progressive masking: remove features one by one.
        Returns: importance ranking
        """

    def validate_attention_scores(self, attention_map: np.ndarray) -> float:
        """
        Check if high-attention tokens are actually important.
        Returns: faithfulness_score (0-1)
        """
```

**Use Cases**:
- "If we remove the word 'resilient', does it still choose Circuit Breaker?"
- "Are the tokens the model attends to actually important?"
- "What's the minimal input needed for correct pattern selection?"

**Expected Output**:
```json
{
  "feature_importance": [
    {"feature": "resilient", "impact": 0.92, "critical": true},
    {"feature": "API", "impact": 0.45, "critical": false}
  ],
  "minimal_input": "Build resilient system with failures",
  "faithfulness_score": 0.87
}
```

---

#### 3. **Faithfulness Metrics** - Quality assurance ⭐⭐⭐
**What**: Quantitative metrics to validate explanation quality

**Why**: Ensure our interpretability tools are accurate, not just plausible

**Implementation**:
- Module: `interpretability/faithfulness_metrics.py`
- Integrates with: `behavioral_analyzer.py`, `mechanistic_analyzer.py`

**Key Metrics**:
```python
class FaithfulnessValidator:
    def roar_test(self, explanation: TokenAttribution) -> float:
        """
        ROAR (RemOve And Retrain): Remove important features,
        measure accuracy drop.
        Returns: faithfulness_score (0-1)
        """

    def stability_test(self, input_a: str, input_b: str) -> float:
        """
        Test if similar inputs produce similar explanations.
        Returns: stability_score (0-1)
        """

    def simulatability_test(self, explanation: Dict) -> float:
        """
        Can a human predict model output from explanation?
        Returns: simulatability_score (0-1)
        """

    def comprehensive_report(self) -> Dict:
        """
        Full faithfulness assessment across all metrics.
        """
```

**Metrics Implemented**:
1. **ROAR** - Remove important features, measure drop
2. **Stability** - Similar inputs → similar explanations
3. **Sparsity** - Simpler explanations preferred
4. **Simulatability** - Human predictability

**Use Cases**:
- "Are our attention visualizations actually accurate?"
- "Can we trust the token attribution scores?"
- "Quality assurance for interpretability dashboard"

**Expected Output**:
```json
{
  "faithfulness": {
    "roar_score": 0.84,
    "stability_score": 0.91,
    "sparsity_score": 0.76,
    "simulatability_score": 0.82
  },
  "overall_quality": 0.83,
  "recommendations": [
    "Attention scores are reliable",
    "Consider simplifying explanations"
  ]
}
```

---

### Phase 2: Deep Analysis (3-5 days) 🔬

#### 4. **Probing Classifiers** - Test knowledge at layers ⭐⭐
**What**: Test if specific knowledge exists in model layers without explicit generation

**Why**: Understand what the model "knows" vs what it can "say"

**Implementation**:
- Module: `interpretability/probing_classifiers.py`

**Key Methods**:
```python
class PatternProbe:
    def train_probe(self, layer_idx: int, concept: str) -> Probe:
        """
        Train linear probe to extract concept from layer activations.
        Concepts: "requires_relationship", "problem_type", "constraint_satisfied"
        """

    def test_knowledge(self, layer_idx: int, concept: str) -> float:
        """
        Test if layer N understands concept X.
        Returns: accuracy (0-1)
        """

    def knowledge_progression(self, concept: str) -> List[float]:
        """
        Track how concept is learned across layers.
        Returns: [layer_0_acc, layer_1_acc, ..., layer_N_acc]
        """
```

**Use Cases**:
- "Does layer 6 understand pattern dependencies?"
- "At what layer does the model learn 'error_handling' category?"
- "Can we extract constraint knowledge without generation?"

**Research Value**:
- Validate LLM has internalized pattern relationships
- Identify which layers learn which concepts
- Optimize model by focusing on knowledge-rich layers

---

#### 5. **Tuned Lens** - Debug reasoning ⭐⭐
**What**: See what the model is "thinking" at intermediate layers

**Why**: Debug reasoning process, catch errors before final output

**Implementation**:
- Module: `interpretability/tuned_lens.py`

**Key Methods**:
```python
class TunedLens:
    def train_lens(self, model: HookedTransformer):
        """
        Train affine transformation for each layer to decode activations.
        """

    def get_intermediate_predictions(self, prompt: str) -> Dict[int, str]:
        """
        Returns what model is "thinking" at each layer:
        {
            0: "processing input...",
            6: "considering error_handling patterns...",
            12: "final decision: Circuit Breaker"
        }
        """

    def find_decision_layer(self, target_pattern: str) -> int:
        """
        At what layer did the model commit to this pattern?
        """
```

**Use Cases**:
- "At what layer did the LLM decide on Circuit Breaker?"
- "Did the model ever consider alternative patterns?"
- "Where in the reasoning did it go wrong?"

**Debugging Value**:
- Identify reasoning errors early
- Understand decision-making timeline
- Validate pattern selection process

---

#### 6. **SAE for Embeddings** - Discover learned concepts ⭐⭐
**What**: Sparse Autoencoders to disentangle embedding space into monosemantic features

**Why**: Understand what concepts your embedding models have actually learned

**Implementation**:
- Module: `interpretability/sparse_autoencoder.py`

**Key Methods**:
```python
class EmbeddingSAE:
    def train(self, pattern_embeddings: np.ndarray, sparsity: float = 0.05):
        """
        Train SAE on your pattern embeddings.
        """

    def get_monosemantic_features(self) -> List[Feature]:
        """
        Extract clear, singular concepts from embedding space.
        Returns features like: "error_handling", "concurrency",
                               "state_management", "async_processing"
        """

    def visualize_feature_space(self) -> Dict:
        """
        Create 2D visualization of learned feature space.
        """

    def compare_embeddings(self, model_a: str, model_b: str) -> Dict:
        """
        Compare what different embedding models have learned.
        """
```

**Use Cases**:
- "What concepts has sentence-transformers learned about patterns?"
- "How do different embedding models organize pattern space?"
- "Can we identify gaps in embedding coverage?"

**Research Value**:
- Validate embedding model quality
- Discover emergent pattern categories
- Guide embedding model selection

---

### Phase 3: Advanced (1+ week) 🚀

#### 7. **Model Steering** - Control behavior ⭐⭐⭐
**What**: Add direction vectors to activations to control model behavior

**Why**: Force LLM to prefer robust/tested patterns, avoid experimental ones

**Implementation**:
- Module: `interpretability/model_steering.py`

**Key Methods**:
```python
class PatternSteering:
    def extract_steering_vectors(self, concept_pairs: List[Tuple[str, str]]):
        """
        Extract vectors for concepts:
        - (robust, experimental)
        - (simple, complex)
        - (battle-tested, novel)
        """

    def add_robustness_vector(self, activations: torch.Tensor, strength: float = 1.0):
        """
        Steer model toward error-handling patterns.
        """

    def add_simplicity_vector(self, activations: torch.Tensor, strength: float = 1.0):
        """
        Steer model toward simple, proven patterns.
        """

    def steer_away_from(self, concept: str, activations: torch.Tensor):
        """
        Actively avoid certain pattern types.
        """
```

**Use Cases**:
- "Make LLM prefer battle-tested patterns over experimental ones"
- "Force consideration of error-handling in all designs"
- "Bias toward simpler patterns for junior developers"

**Production Value**:
- Controllable pattern recommendations
- Safety through steering (avoid anti-patterns)
- Customizable for different user expertise levels

---

#### 8. **Circuit Discovery** - Map reasoning paths ⭐⭐⭐
**What**: Identify specific "circuits" (attention head sequences) LLM uses for pattern reasoning

**Why**: Understand reusable reasoning paths, optimize model

**Implementation**:
- Module: `interpretability/circuit_discovery.py`

**Key Methods**:
```python
class CircuitDiscovery:
    def find_pattern_selection_circuit(self) -> Circuit:
        """
        Identify attention heads involved in:
        problem_type → pattern_category → specific_pattern

        Example circuit:
        Layer 4, Head 2: Detects problem_type keywords
        Layer 8, Head 5: Maps to pattern_category
        Layer 11, Head 3: Selects specific pattern
        """

    def find_composition_circuit(self) -> Circuit:
        """
        Circuit that checks pattern compatibility.
        """

    def find_constraint_validation_circuit(self) -> Circuit:
        """
        Circuit that validates constraints.
        """

    def visualize_circuit(self, circuit: Circuit) -> GraphViz:
        """
        Create visual representation of discovered circuit.
        """
```

**Use Cases**:
- "What circuit does the LLM use to check pattern constraints?"
- "Can we identify the 'error-handling pattern selection' circuit?"
- "How does the model reason about pattern composition?"

**Research Value**:
- Deep understanding of model reasoning
- Identify reusable computational structures
- Guide model architecture improvements

---

## Recommendation: Start with Top 3 ⭐⭐⭐

### Next Session Priority Order:

**1. Activation Patching** - Most Actionable
- ✅ Immediate insights into causality
- ✅ Works with existing infrastructure
- ✅ Clear, interpretable results
- **Estimated Time**: 3-4 hours
- **Difficulty**: Medium

**2. Model Steering** - Highest Impact
- ✅ Direct control over pattern recommendations
- ✅ Production-ready feature
- ✅ Customizable for different use cases
- **Estimated Time**: 6-8 hours
- **Difficulty**: Medium-Hard

**3. Circuit Discovery** - Best for Understanding
- ✅ Deep insights into reasoning
- ✅ Publishable research findings
- ✅ Guides future improvements
- **Estimated Time**: 8-10 hours
- **Difficulty**: Hard

---

## Integration Points with Existing System

### Current System Has:
✅ `interpretability/behavioral_analyzer.py` - Behavioral metrics
✅ `interpretability/mechanistic_analyzer.py` - Attention, activations, logits
✅ `experiments/experiment_runner.py` - Experiment framework
✅ TransformerLens integration
✅ Dashboard with metrics visualization

### New Features Will Extend:
- **Activation Patching** → Extends `mechanistic_analyzer.py`
- **Perturbation Studies** → Extends `behavioral_analyzer.py`
- **Faithfulness Metrics** → New validation layer
- **Probing Classifiers** → New diagnostic module
- **Tuned Lens** → Extends `mechanistic_analyzer.py`
- **SAE** → New embedding analysis module
- **Model Steering** → New control module
- **Circuit Discovery** → New advanced module

---

## Expected Research Outcomes

### Publications:
1. **Circuit Analysis**: "Identifying Pattern Selection Circuits in LLMs"
2. **Embedding Study**: "What Do Embedding Models Learn About Design Patterns?"
3. **Steering Paper**: "Controllable Pattern Recommendations via Activation Steering"

### Engineering Impact:
1. **Better Debugging**: Understand why LLM makes certain choices
2. **Quality Assurance**: Validate interpretability tools are accurate
3. **Production Control**: Steer model toward safe patterns
4. **Model Optimization**: Identify and optimize critical circuits

### System Improvements:
1. **Dashboard**: Add circuit visualizations, steering controls
2. **API**: Expose steering vectors for customization
3. **Experiments**: New interpretability experiments
4. **Documentation**: Deep-dive into model reasoning

---

## Prerequisites

### Software Requirements:
- ✅ TransformerLens (already installed)
- ✅ PyTorch (already installed)
- ✅ HuggingFace Transformers (already installed)
- ⚠️ May need: `circuitsvis` for circuit visualization
- ⚠️ May need: `einops` (likely already installed)

### Data Requirements:
- ✅ 21-pattern library (already have)
- ✅ LLM integration working (already have)
- ⚠️ May need: Labeled dataset for probing classifiers
- ⚠️ May need: Concept pairs for steering vectors

### Compute Requirements:
- **Phase 1**: Can run on CPU (existing setup OK)
- **Phase 2**: Recommend GPU for training probes/SAE
- **Phase 3**: Strongly recommend GPU for circuit discovery

---

## Success Metrics

### Phase 1 Success:
- [ ] Identify top 3 critical attention heads for pattern selection
- [ ] Validate attention scores with perturbation studies (>0.7 faithfulness)
- [ ] Generate faithfulness report for dashboard

### Phase 2 Success:
- [ ] Train probes with >0.8 accuracy on pattern concepts
- [ ] Generate tuned lens predictions for all layers
- [ ] Discover 5+ monosemantic features in embeddings

### Phase 3 Success:
- [ ] Implement working steering vectors (measurable impact)
- [ ] Map complete pattern selection circuit
- [ ] Publish findings or integrate into production

---

## Questions for Next Session

1. **Hardware**: Do we have GPU access for Phase 2/3?
2. **Priority**: Start with all of Phase 1, or deep-dive on one feature?
3. **Visualization**: Add to Streamlit dashboard or separate tool?
4. **Models**: Test on llama3.2:3b only, or compare across models?
5. **Research**: Aim for publication-quality or production-focused?

---

## Related Documents

- `interpretsbility-docs.md` - Research background
- `interpretability/INTERPRETABILITY_ARCHITECTURE.md` - Current architecture
- `interpretability/mechanistic_analyzer.py` - Existing mechanistic tools
- `interpretability/behavioral_analyzer.py` - Existing behavioral tools
- `SESSION_LOG_2026-04-27.md` - Today's session summary

---

**Status**: Ready for implementation
**Next Session**: Start with Phase 1, Task 1 (Activation Patching)
**Estimated Full Roadmap Completion**: 2-3 weeks
