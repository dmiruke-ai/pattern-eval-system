"""
HFLocalClient tests.

Asserts shapes and types — NOT specific values, since model outputs
are non-deterministic and change with weights. Skips automatically if
transformer_lens is not installed or the model has not been downloaded.
"""
import sys
import os
import pytest
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

try:
    from transformer_lens import HookedTransformer
    TL_AVAILABLE = True
except ImportError:
    TL_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not TL_AVAILABLE,
    reason="transformer_lens not installed — skipping HFLocalClient tests"
)

from llm.hf_local_client import HFLocalClient
from llm.config import LLMConfig

MODEL = "EleutherAI/pythia-160m"
PROMPT = "Pattern: Circuit Breaker. Problem: API keeps failing. Recommendation:"


@pytest.fixture(scope="module")
def client():
    cfg = LLMConfig(provider="hf_local", model=MODEL, use_cache=False)
    c = HFLocalClient(cfg)
    if not c.is_available():
        pytest.skip(f"Model {MODEL} not loaded (may need to download weights)")
    return c


# ---------- is_available ----------

def test_is_available(client):
    assert client.is_available() is True


# ---------- n_layers / d_model ----------

def test_n_layers_positive(client):
    assert client.n_layers is not None
    assert client.n_layers > 0


def test_d_model_positive(client):
    assert client.d_model is not None
    assert client.d_model > 0


# ---------- generate ----------

def test_generate_returns_string(client):
    response = client.generate(PROMPT)
    assert response is not None
    assert isinstance(response.content, str)
    assert len(response.content) > 0


# ---------- get_activations ----------

def test_get_activations_shape(client):
    hook_points = [f"blocks.{l}.hook_resid_pre" for l in range(2)]
    activations = client.get_activations(PROMPT, hook_points)
    assert isinstance(activations, dict)
    for hp in hook_points:
        assert hp in activations, f"Missing hook point: {hp}"
        act = activations[hp]
        # Shape: [batch=1, seq_len, d_model]
        assert isinstance(act, torch.Tensor)
        assert act.ndim == 3
        assert act.shape[0] == 1
        assert act.shape[2] == client.d_model


# ---------- logit_lens ----------

def test_logit_lens_returns_dict(client):
    result = client.logit_lens(PROMPT, top_k=3)
    assert isinstance(result, dict)
    assert "layers" in result, f"Expected 'layers' key, got: {list(result.keys())}"
    assert "tokens" in result
    assert len(result["layers"]) == client.n_layers


def test_logit_lens_top_k_entries(client):
    result = client.logit_lens(PROMPT, top_k=3)
    for layer_entry in result["layers"]:
        assert "top_tokens" in layer_entry
        assert "top_probs" in layer_entry
        # top_tokens is [seq_len, top_k] — check last position
        assert len(layer_entry["top_tokens"][-1]) <= 3


# ---------- collect_activations ----------

def test_collect_activations_shape(client):
    prompts = [PROMPT, "Pattern: Retry. Problem: Timeout. Recommendation:"]
    hook_point = "blocks.0.hook_resid_pre"
    result = client.collect_activations(prompts, hook_point)
    assert isinstance(result, torch.Tensor)
    # Shape: [n_prompts, d_model]
    assert result.shape[0] == len(prompts)
    assert result.shape[1] == client.d_model


# ---------- activation_patch ----------

def test_activation_patch_shape(client):
    tok = client._model.tokenizer
    pos_id = client.get_token_id(" Circuit")
    neg_id = client.get_token_id(" Retry")
    corrupted = "Pattern: Retry. Problem: API keeps failing. Recommendation:"

    result = client.activation_patch(
        clean_prompt=PROMPT,
        corrupted_prompt=corrupted,
        positive_token=pos_id,
        negative_token=neg_id,
        component="resid_pre",
    )

    assert "patching_effect" in result
    effect = result["patching_effect"]
    assert isinstance(effect, torch.Tensor)
    assert effect.ndim == 2
    n_layers, _ = effect.shape
    assert n_layers == client.n_layers


def test_activation_patch_normalisation(client):
    pos_id = client.get_token_id(" Circuit")
    neg_id = client.get_token_id(" Retry")
    corrupted = "Pattern: Retry. Problem: API keeps failing. Recommendation:"

    result = client.activation_patch(
        clean_prompt=PROMPT,
        corrupted_prompt=corrupted,
        positive_token=pos_id,
        negative_token=neg_id,
    )

    effect = result["patching_effect"].float()
    # Values should be in a plausible range (not all zero, not all huge)
    assert effect.abs().max() < 10.0, "Patching effect values look unnormalised"
