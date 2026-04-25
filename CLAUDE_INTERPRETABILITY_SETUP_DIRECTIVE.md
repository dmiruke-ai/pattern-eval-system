# CLAUDE_INTERPRETABILITY_SETUP_DIRECTIVE.md

## 🎯 OBJECTIVE

Set up a **minimal, reproducible environment** for LLM interpretability experiments using:

* TransformerLens (primary)
* Captum (attribution)
* BertViz (attention visualization)
* Ecco (optional exploration)

This environment MUST support:

* running small transformer models
* inspecting activations and attention
* performing basic interpretability experiments

---

# 🔴 1. HARD CONSTRAINTS

You MUST:

* Use Python 3.10–3.11
* Use a virtual environment (venv)
* Keep setup minimal and reproducible
* Prefer CPU-compatible setup first
* Use small models (e.g., GPT-2)

You MUST NOT:

* Install large models (>7B)
* Require GPUs for initial setup
* Add unnecessary dependencies
* Modify system Python

---

# 🧱 2. ENVIRONMENT SETUP

## Step 1: Create project directory

```bash
mkdir interpretability-lab
cd interpretability-lab
```

---

## Step 2: Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Step 3: Upgrade pip

```bash
pip install --upgrade pip
```

---

# 📦 3. INSTALL CORE DEPENDENCIES

## 🔬 Install PyTorch (CPU version)

```bash
pip install torch torchvision torchaudio
```

---

## 🧠 Install TransformerLens

```bash
pip install transformer-lens
```

---

## 🔍 Install Captum

```bash
pip install captum
```

---

## 👁️ Install BertViz

```bash
pip install bertviz
```

---

## 🧪 Install Ecco (optional)

```bash
pip install ecco
```

---

## 📊 Utility libraries

```bash
pip install numpy pandas matplotlib jupyter
```

---

# 🧠 4. VERIFY INSTALLATION

Run Python:

```bash
python
```

Then test:

```python
import torch
import transformer_lens
import captum
import bertviz
print("All core libraries loaded successfully")
```

---

# 🔬 5. LOAD TEST MODEL

Create a test script:

```python
from transformer_lens import HookedTransformer

model = HookedTransformer.from_pretrained("gpt2-small")

prompt = "The capital of France is"
tokens = model.to_tokens(prompt)

logits = model(tokens)

print("Model output shape:", logits.shape)
```

Run:

```bash
python test_model.py
```

---

# 👁️ 6. BASIC ATTENTION VISUALIZATION (BertViz)

Create notebook or script:

```python
from bertviz import head_view
from transformers import GPT2Model, GPT2Tokenizer

model = GPT2Model.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

inputs = tokenizer("Hello world", return_tensors="pt")
outputs = model(**inputs, output_attentions=True)

head_view(outputs.attentions, tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]))
```

---

# 🔍 7. BASIC ATTRIBUTION (Captum)

```python
from captum.attr import IntegratedGradients

def forward_func(input_ids):
    return model(input_ids)

ig = IntegratedGradients(forward_func)
```

(Note: Expand later for token-level attribution)

---

# 🔁 8. TRANSFORMERLENS HOOK EXAMPLE

```python
from transformer_lens import HookedTransformer

model = HookedTransformer.from_pretrained("gpt2-small")

prompt = "The cat sat on the"
tokens = model.to_tokens(prompt)

logits, cache = model.run_with_cache(tokens)

print(cache.keys())
```

This exposes internal activations.

---

# 🧪 9. MINIMAL EXPERIMENT (REQUIRED)

Create a simple test:

### Prompt:

"I think I am correct, right?"

Steps:

1. Run model
2. Inspect attention
3. Capture logits
4. Save output

---

# 📁 10. RECOMMENDED STRUCTURE

```bash
interpretability-lab/
├── notebooks/
├── scripts/
├── experiments/
├── results/
├── test_model.py
└── README.md
```

---

# ⚠️ 11. COMMON ISSUES

* Torch version mismatch → reinstall cleanly
* BertViz requires notebook environment
* TransformerLens may download model weights (~500MB)

---

# 🧠 FINAL DIRECTIVE

You are setting up a **foundation for interpretability experiments**, not building a full system.

Focus on:

* correctness
* reproducibility
* minimal working examples

Once setup is complete, proceed to:

* activation analysis
* attention inspection
* simple experiments

---


