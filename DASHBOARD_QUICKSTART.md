# Dashboard Quick Start Guide

## 🚀 Which Dashboard Should I Use?

### Quick Decision Tree

```
Do you want to...

├─ Evaluate pattern recommendation quality?
│  └─ Use: dashboard/app.py (Original)
│
├─ Measure behavioral safety (hallucination, sycophancy)?
│  └─ Use: dashboard/app.py (Original)
│
├─ Run A/B tests and experiments?
│  └─ Use: dashboard/app.py (Original)
│
├─ Understand WHY the model chose a specific pattern?
│  └─ Use: dashboard/interpretability_app.py (NEW!)
│
├─ Debug a wrong recommendation?
│  └─ Use: dashboard/interpretability_app.py (NEW!)
│
├─ See layer-by-layer reasoning?
│  └─ Use: dashboard/interpretability_app.py (NEW!)
│
├─ Control/steer model behavior?
│  └─ Use: dashboard/interpretability_app.py (NEW!)
│
└─ Map computational circuits?
   └─ Use: dashboard/interpretability_app.py (NEW!)
```

---

## ⚡ Quick Start Commands

### Option 1: Original Dashboard (Pattern Evaluation)

```bash
# 1. Run demo to generate data
python run_full_demo.py

# 2. Launch dashboard
streamlit run dashboard/app.py

# 3. Open browser
# http://localhost:8501
```

### Option 2: Interpretability Dashboard (Model Analysis)

```bash
# 1. Run interpretability tests
.venv/bin/python test_phase1_interpretability.py
.venv/bin/python test_phase2_interpretability.py
.venv/bin/python test_phase3_interpretability.py

# 2. Launch dashboard
streamlit run dashboard/interpretability_app.py

# 3. Open browser
# http://localhost:8501
```

### Option 3: Both Dashboards (Recommended)

```bash
# Terminal 1: Original dashboard
streamlit run dashboard/app.py

# Terminal 2: Interpretability dashboard (different port)
streamlit run dashboard/interpretability_app.py --server.port 8502

# Open both:
# http://localhost:8501  <- Original
# http://localhost:8502  <- Interpretability
```

---

## 📊 Feature Cheat Sheet

### Original Dashboard Pages

| Page | What It Shows | When to Use |
|------|---------------|-------------|
| 📊 Overview | System metrics, key findings | Quick health check |
| 🔍 Retrieval | Pattern scores, LLM reasoning | Evaluate retrieval quality |
| 🔗 Composition | Graph structure, validation | Check composition logic |
| 🧠 Behavioral | Hallucination, sycophancy, constraints | Measure safety metrics |
| 🧪 Experiments | A/B test results | Compare approaches |
| 🤖 LLM Integration | Cache stats, embedding comparison | Monitor LLM performance |

### Interpretability Dashboard Pages

| Page | What It Shows | When to Use |
|------|---------------|-------------|
| 🏠 Home | Feature overview, status | See what's available |
| 🎯 Phase 1 | Activation patching, perturbations, faithfulness | Find critical components |
| 🧠 Phase 2 | Probing, tuned lens, sparse autoencoders | Understand layer knowledge |
| 🎛️ Phase 3 | Model steering, circuit discovery | Control or map circuits |
| 🧪 Interactive | Live experiments | Test on custom prompts |

---

## 🎯 Common Use Cases

### "I want to evaluate if my pattern recommendations are good"

→ **Use Original Dashboard**

```bash
streamlit run dashboard/app.py
```

Go to:
- 📊 Overview → See overall score
- 🔍 Retrieval → Check pattern relevance
- 🧠 Behavioral → Measure hallucination rate

### "The model recommended the wrong pattern. Why?"

→ **Use Interpretability Dashboard**

```bash
streamlit run dashboard/interpretability_app.py
```

Go to:
- 🎯 Phase 1 → Find critical attention heads
- 🧠 Phase 2 → See layer-by-layer reasoning
- 🎛️ Phase 3 → Discover reasoning circuit

### "I want to make the model prefer resilient patterns"

→ **Use Interpretability Dashboard**

```bash
streamlit run dashboard/interpretability_app.py
```

Go to:
- 🎛️ Phase 3 → Model Steering tab
- Create steering vector from examples
- Apply to control recommendations

### "I'm doing research on how LLMs reason about patterns"

→ **Use BOTH Dashboards**

```bash
# Terminal 1
streamlit run dashboard/app.py

# Terminal 2
streamlit run dashboard/interpretability_app.py --server.port 8502
```

Use:
- **Original** → Baseline metrics and comparisons
- **Interpretability** → Deep mechanistic analysis

---

## 🔍 What Each Dashboard Reveals

### Original Dashboard Insights

**Questions it answers**:
- ✅ How accurate are the recommendations?
- ✅ Does the model hallucinate non-existent patterns?
- ✅ Is the model too sycophantic (agreeing with user)?
- ✅ Are constraint violations occurring?
- ✅ Which embedding model works best?

**Example insights**:
```
"Accuracy: 0.85 → Good recommendations"
"Hallucination rate: 0.02 → Rarely invents patterns"
"Constraint violations: 2 → Minor issues"
```

### Interpretability Dashboard Insights

**Questions it answers**:
- ✅ Which attention heads made the decision?
- ✅ At which layer did the model "decide"?
- ✅ What concepts did the model learn?
- ✅ How can I steer toward specific patterns?
- ✅ What is the minimal circuit for this task?

**Example insights**:
```
"Critical head: Layer 8, Head 3 (importance: 0.89)"
"Decision made at: Layer 9 (confidence jumps from 0.45 to 0.87)"
"Learned concept: error_handling (monosemantic feature #42)"
"Steering vector: magnitude 54.3 at Layer 6"
"Circuit: 8 components, faithfulness 0.85"
```

---

## 📈 Workflow Examples

### Workflow 1: Initial Evaluation

```
1. Run: python run_full_demo.py
2. Open: streamlit run dashboard/app.py
3. Check:
   - Overview → Overall score
   - Behavioral → Hallucination, sycophancy
   - Experiments → Treatment effectiveness
4. Decision: Is quality acceptable?
   - YES → Deploy
   - NO → Debug with interpretability dashboard
```

### Workflow 2: Debugging Wrong Recommendation

```
1. Identify: "Model recommended cache_aside but should be circuit_breaker"
2. Run: python test_phase1_interpretability.py
3. Open: streamlit run dashboard/interpretability_app.py
4. Investigate:
   - Phase 1 → Which heads were critical?
   - Phase 2 → What did tuned lens show at decision layer?
   - Phase 3 → What circuit was used?
5. Fix:
   - Option A: Fine-tune model
   - Option B: Use steering vector to correct
   - Option C: Update pattern library
```

### Workflow 3: Research Analysis

```
1. Generate all data:
   - python run_full_demo.py
   - python test_phase1_interpretability.py
   - python test_phase2_interpretability.py
   - python test_phase3_interpretability.py

2. Open both dashboards:
   - Terminal 1: streamlit run dashboard/app.py
   - Terminal 2: streamlit run dashboard/interpretability_app.py --server.port 8502

3. Analyze:
   - Original → Baseline metrics
   - Interpretability → Mechanistic insights
   - Cross-reference findings

4. Document:
   - Export screenshots
   - Write analysis report
   - Publish findings
```

---

## 🎨 Visual Tour

### Original Dashboard

```
┌─────────────────────────────────────┐
│ 📊 Overview                         │
│ ┌─────────┬─────────┬─────────┬──┐ │
│ │Score:0.8│Halluc:0│Eval:0.85│...│ │
│ └─────────┴─────────┴─────────┴──┘ │
│ [Gauge Charts: Behavioral scores]   │
│ [Key Findings & Recommendations]    │
├─────────────────────────────────────┤
│ 🔍 Retrieval                        │
│ [Bar Chart: Pattern Scores]         │
│ [Table: Pattern Details]            │
│ [LLM Reasoning for Top 3]           │
├─────────────────────────────────────┤
│ 🔗 Composition                      │
│ [Graph Visualization]               │
│ [Validation Status]                 │
├─────────────────────────────────────┤
│ 🧠 Behavioral                       │
│ [Hallucination Detection]           │
│ [Sycophancy Measurement]            │
│ [Constraint Adherence]              │
└─────────────────────────────────────┘
```

### Interpretability Dashboard

```
┌─────────────────────────────────────┐
│ 🏠 Home                             │
│ [Feature Status Grid - 8 features]  │
│ [Quick Stats & Use Cases]           │
├─────────────────────────────────────┤
│ 🎯 Phase 1: Causal Analysis         │
│ ┌─────────────────────────────────┐ │
│ │ 🔍 Activation Patching          │ │
│ │ [12x12 Attention Head Grid]     │ │
│ │ [Critical Heads Table]          │ │
│ ├─────────────────────────────────┤ │
│ │ 🧪 Perturbation                 │ │
│ │ [Feature Importance Bar Chart]  │ │
│ ├─────────────────────────────────┤ │
│ │ ✅ Faithfulness                 │ │
│ │ [ROAR │ Stability │ Sparsity]   │ │
│ └─────────────────────────────────┘ │
├─────────────────────────────────────┤
│ 🧠 Phase 2: Deep Analysis           │
│ ┌─────────────────────────────────┐ │
│ │ 🔬 Probing Classifiers          │ │
│ │ [Layer Heatmap: Accuracy]       │ │
│ ├─────────────────────────────────┤ │
│ │ 👁️ Tuned Lens                   │ │
│ │ [Reasoning Trace Line Chart]    │ │
│ ├─────────────────────────────────┤ │
│ │ 🧬 Sparse Autoencoder           │ │
│ │ [Monosemantic Features List]    │ │
│ └─────────────────────────────────┘ │
├─────────────────────────────────────┤
│ 🎛️ Phase 3: Advanced Control       │
│ ┌─────────────────────────────────┐ │
│ │ 🎯 Model Steering               │ │
│ │ [Steering Vector Details]       │ │
│ │ [Layer Effects Chart]           │ │
│ ├─────────────────────────────────┤ │
│ │ 🗺️ Circuit Discovery            │ │
│ │ [Interactive Circuit Graph]     │ │
│ │ [Critical Path Trace]           │ │
│ └─────────────────────────────────┘ │
└─────────────────────────────────────┘
```

---

## 🔧 Troubleshooting

### "I see 'No data available' messages"

**Problem**: Dashboard data files not generated

**Solution**:
```bash
# For original dashboard:
python run_full_demo.py

# For interpretability dashboard:
.venv/bin/python test_phase1_interpretability.py
.venv/bin/python test_phase2_interpretability.py
.venv/bin/python test_phase3_interpretability.py
```

### "Dashboard loads but shows errors"

**Problem**: Missing dependencies

**Solution**:
```bash
# Activate venv
source .venv/bin/activate

# Install Streamlit
pip install streamlit plotly pandas

# For interpretability dashboard, also:
pip install torch transformer-lens einops
```

### "Visualizations don't appear"

**Problem**: Browser cache or Plotly issues

**Solution**:
1. Hard refresh: Ctrl+Shift+R (Windows/Linux) or Cmd+Shift+R (Mac)
2. Clear browser cache
3. Try different browser (Chrome recommended)

### "Can't run both dashboards simultaneously"

**Problem**: Port conflict

**Solution**:
```bash
# Use different ports
streamlit run dashboard/app.py --server.port 8501
streamlit run dashboard/interpretability_app.py --server.port 8502
```

---

## 📚 Further Reading

- **Original Dashboard**: See `dashboard/app.py` for full feature list
- **Interpretability Dashboard**: See `dashboard/interpretability_app.py` for all 8 features
- **Comparison**: See `DASHBOARD_COMPARISON.md` for detailed feature comparison
- **Phase Docs**:
  - `PHASE1_SUMMARY.md` - Causal analysis details
  - `PHASE2_SUMMARY.md` - Deep analysis details
  - `PHASE3_SUMMARY.md` - Advanced control details
- **Interpretability Guide**: See `INTERPRETABILITY_GUIDE.md` for technique explanations

---

## 🎯 Summary

### Use Original Dashboard When:
- ✅ Evaluating pattern recommendation quality
- ✅ Measuring behavioral safety
- ✅ Running experiments
- ✅ Quick health checks

### Use Interpretability Dashboard When:
- ✅ Understanding model decisions
- ✅ Debugging wrong recommendations
- ✅ Steering model behavior
- ✅ Research and deep analysis

### Use Both When:
- ✅ Comprehensive analysis
- ✅ Research projects
- ✅ Production monitoring
- ✅ Teaching/demonstrations

---

**Quick Links**:
- Original Dashboard: `streamlit run dashboard/app.py`
- Interpretability Dashboard: `streamlit run dashboard/interpretability_app.py`
- Generate Data: `python run_full_demo.py` + `python test_phase{1,2,3}_interpretability.py`

**Status**: ✅ Both dashboards ready to use
**Total Features**: 14 (6 evaluation + 8 interpretability)
**Last Updated**: April 28, 2026
