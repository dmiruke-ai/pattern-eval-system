# Docker Build & Image Analysis

**Date**: 2026-05-06
**Branch**: `master` at `7ebe42d`
**Scope**: Local Docker build verification, image-size root-cause analysis, LLM provider options.

---

## Summary

The Dockerfile shipped in `7ebe42d` did not build. After two minimal fixes, the image builds and the dashboard runs healthy, but the resulting image is **10.8 GB** — almost entirely GPU-only ML libraries that have no use on CPU-only deployment targets (e.g. AWS Fargate). The LLM layer is independent of the image-size problem: the heavy bytes are *interpretability* tooling, not LLM serving. SiliconFlow can be used as a drop-in OpenAI-compatible provider, but only after a small bug in `llm/openai_client.py` is fixed.

---

## 1. Build Fixes Applied (uncommitted)

### Fix 1 — `requirements.txt`
Removed line 5: `python>=3.10`. This is a Python *interpreter* version constraint, not a pip package. `pip install -r` rejects it:

```
ERROR: Could not find a version that satisfies the requirement python>=3.10 (from versions: none)
ERROR: No matching distribution found for python>=3.10
```

The Dockerfile already pins Python via `FROM python:3.12-slim`, so the constraint was both invalid and redundant.

### Fix 2 — `Dockerfile`
Added `libgraphviz-dev` and `pkg-config` to the apt install step. Without them, `pygraphviz>=1.11` fails to build (no graphviz headers on the slim base image).

```diff
 RUN apt-get update && apt-get install -y --no-install-recommends \
     build-essential \
     curl \
     git \
+    libgraphviz-dev \
+    pkg-config \
     && rm -rf /var/lib/apt/lists/*
```

**Status**: both edits are uncommitted. Recommended commit message:
`Fix Dockerfile build: drop bogus pip pin, add graphviz headers`

---

## 2. Build Verification

```bash
docker build -t pattern-eval-system:test --target production .
```

| Check | Result |
|---|---|
| Build (`--target production`) | exit 0, ~262s |
| Image size | **10.8 GB** |
| Container start | healthy in ~11s |
| Streamlit `/_stcore/health` | 200 OK |
| Streamlit `/` (dashboard) | 200 OK, 5.4 KB HTML |
| Dockerfile lint | 3× cosmetic `FromAsCasing` warnings (`as` vs `AS`) |

Smoke-tested standalone with `docker run -p 18501:8501 …`; not via `docker compose up`, which would also pull Ollama / ChromaDB / nginx and bind ports 80, 443, 8000, 11434.

---

## 3. Image Size Breakdown

### Per-layer (`docker history`)

| Size | Layer |
|---|---|
| **6.71 GB** | `COPY` site-packages from dependencies stage |
| 474 MB | apt build deps (build-essential, graphviz, gcc, …) |
| 41 MB | Python interpreter compile (from base image) |
| 1.4 MB | Application code (`/app`) |
| ~3.5 GB | Buildkit attestation manifests + provenance overhead |

Manifest reports 10.8 GB total; *content* is ~7 GB.

### Inside `site-packages` (top 15 by size)

| Package | Size | Purpose | Useful on Fargate (CPU) |
|---|---:|---|:---:|
| `nvidia/*` | **2.7 GB** | CUDA runtime libs (pulled by torch) | ❌ no GPU |
| `torch` | 1.2 GB | PyTorch | partial — CPU only |
| `triton` | 641 MB | torch GPU compiler | ❌ no GPU |
| `pyarrow` | 153 MB | chromadb transitive | partial |
| `scipy` | 111 MB | sklearn / transformers transitive | yes |
| `transformers` | 101 MB | required by transformer-lens | yes |
| `wandb` | 93 MB | transformer-lens telemetry transitive | ❌ unused |
| `sympy` | 74 MB | torch transitive | ❌ |
| `pandas` | 73 MB | data ops | yes |
| `plotly` | 68 MB | dashboard charts | yes |
| `notebook` | 65 MB | Jupyter | ❌ dev tool |
| `chromadb_rust_bindings` | 57 MB | vector DB | yes if semantic retrieval used |
| `onnxruntime` | 55 MB | inference runtime | partial |
| `statsmodels` | 55 MB | experiment stats | yes |
| `sklearn` | 47 MB | ML utils | yes |

**Key observation**: ~3.34 GB of CUDA-only code in a CPU-only container, plus ~300 MB of dev/notebook tooling. The Streamlit dashboard itself is 30 MB; the application code is 1.4 MB.

---

## 4. LLM Provider Options

The system supports three providers (per `config/llm_config.yaml`): Ollama (local), Claude CLI, OpenAI. Every integration point has `fallback_to_deterministic: true`, so the dashboard works with no LLM at all.

### Option A — Ollama on the host

Run `ollama serve` on the host, point the dashboard container at it.

```yaml
# docker-compose.yml — dashboard service
environment:
  - OLLAMA_HOST=http://host.docker.internal:11434
extra_hosts:
  - "host.docker.internal:host-gateway"   # required on Linux
```

No code changes — the `ollama` Python client honors `OLLAMA_HOST`. Drop the `ollama:` block from compose entirely.

### Option B — SiliconFlow (or any OpenAI-compatible cloud LLM)

SiliconFlow exposes an OpenAI-compatible API. To use it:

1. Set `OPENAI_API_KEY=<siliconflow-key>` and `OPENAI_BASE_URL=<their-v1-endpoint>` (verify exact URL on their dashboard).
2. **Fix required first**: `llm/openai_client.py:75` calls `openai.ChatCompletion.create(...)` — this is openai-SDK v0 syntax. `requirements.txt` pins `openai>=1.0.0`, so the call fails at runtime. Needs ~30-line rewrite to:

```python
from openai import OpenAI
client = OpenAI(api_key=self.api_key, base_url=os.getenv("OPENAI_BASE_URL"))
response = client.chat.completions.create(
    model=self.config.model,
    messages=[{"role": "user", "content": prompt}],
    temperature=...,
    max_tokens=...,
)
content = response.choices[0].message.content
tokens_used = response.usage.total_tokens
```

3. Update `config/llm_config.yaml` to set `default_provider: openai` (and re-tag any per-integration-point `provider: ollama` to `openai`).

### Does dropping Ollama shrink the dashboard image?

**No.** The Ollama service was always a separate image; nothing was ever bundled into the dashboard image. Removing the compose service saves orchestration RAM but zero bytes of dashboard image. Even removing the `ollama` and `openai` Python packages saves <30 MB combined.

---

## 5. Size Reduction Options

| # | Approach | Saves | New size | Trade-off |
|---|---|---:|---:|---|
| 1 | Install `torch` from CPU-only index | ~3.5 GB | ~7 GB | Loses GPU support (no GPU on Fargate anyway) |
| 2 | Above + remove `jupyter`, `notebook`, `ipywidgets`, `wandb`, `pytest`, `black`, `mypy`, `ruff` from requirements | ~3.8 GB | ~6.5 GB | Loses in-container dev tools |
| 3 | Above + `--no-deps` install pinning to skip transitive `sympy` / unused | ~4 GB | ~6.3 GB | Fragile; needs careful pinning |
| 4 | **Split image**: ship "lite" prod image with no interpretability deps; keep current `Dockerfile` for research | ~9 GB | **~1 GB lite** | Interpretability dashboard pages break in lite image — needs verification of which pages import torch/transformer-lens/captum |

**Implementation sketch for option 1** (single Dockerfile change):

```dockerfile
# In the dependencies stage:
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt
```

The CPU-torch wheel is selected first; subsequent transitive resolutions reuse it instead of pulling the CUDA wheel.

---

## 6. Recommendations

| Priority | Action | Effort |
|---|---|---|
| 1 | Commit the two build fixes | 1 min |
| 2 | Update `CLAUDE.md` "Pattern Library" section — claims 4 patterns, library actually has 21 (since commit `da8c50e`) | 1 min |
| 3 | Apply CPU-torch + drop dev tooling → ~6.5 GB image | ~15 min |
| 4 | Decide if interpretability ships in the public dashboard. If not, do the split-image work for ~1 GB prod image. | ~1 hr |
| 5 | Fix `llm/openai_client.py` for openai SDK v1+ if SiliconFlow / any remote OpenAI-compatible provider is desired | ~30 min |
| — | (Skip) Remove the Ollama compose service for size reasons. It doesn't affect dashboard image size. | — |

---

## 7. Loose Ends

- **Uncommitted local edits**: `Dockerfile`, `requirements.txt`. Both are real bug fixes; the committed Dockerfile would not build.
- **Stale claim in `CLAUDE.md`**: section "Pattern Library" lists 4 patterns; library has 21.
- **Stale claim in `SESSION_LOG_2026-04-30.md`**: short-term TODO item "Expand pattern library (4 → 20+)" is already done.
- **Bug in `llm/openai_client.py`**: openai SDK v0 syntax against installed v1+ — silently broken. Activates only when `openai` provider is enabled (currently `enabled: false` in config), which is probably why it hasn't been hit.
- **Dockerfile cosmetic warnings**: `FROM ... as ...` → `FROM ... AS ...` (3 occurrences). Buildkit accepts both; future versions may not.

---

## Commands Used

```bash
# Build
docker build -t pattern-eval-system:test --target production .

# Smoke test
docker run -d --name pattern-eval-test -p 18501:8501 pattern-eval-system:test
curl -sf http://localhost:18501/_stcore/health         # → ok
curl -s -o /dev/null -w "HTTP=%{http_code}\n" http://localhost:18501/   # → 200
docker rm -f pattern-eval-test

# Inspect
docker history pattern-eval-system:test --no-trunc --format 'table {{.Size}}\t{{.CreatedBy}}'
docker run --rm --entrypoint sh pattern-eval-system:test \
  -c 'du -sh /usr/local/lib/python3.12/site-packages/*/ | sort -hr | head -25'
```
