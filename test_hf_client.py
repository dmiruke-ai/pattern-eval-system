"""
Smoke test for HFLocalClient.

Validates:
  1. Module import and TRANSFORMER_LENS_AVAILABLE flag
  2. Client instantiation and model loading (pythia-1.4b by default)
  3. Text generation via generate()
  4. get_activations() — single forward pass + activation capture
  5. logit_lens() — residual stream decoded at each layer
  6. collect_activations() — batch collection for probing
  7. activation_patch() — full (layer × position) patching grid

Run:
    source .venv/bin/activate
    python test_hf_client.py

The first run downloads ~3 GB of weights from HuggingFace.
Subsequent runs load from cache (~2 sec on CPU).

Set HF_TOKEN env var before running if using gated models (Gemma, Llama).
"""

import sys
import json
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

sys.path.insert(0, ".")

from llm.hf_local_client import HFLocalClient, TRANSFORMER_LENS_AVAILABLE
from llm.base_client import LLMConfig


def header(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def test_import():
    header("1. Import check")
    print(f"TRANSFORMER_LENS_AVAILABLE: {TRANSFORMER_LENS_AVAILABLE}")
    if not TRANSFORMER_LENS_AVAILABLE:
        print("SKIP — transformer_lens not installed.")
        print("Install with:  pip install transformer_lens")
        sys.exit(0)
    print("OK")


def make_client(model: str = "EleutherAI/pythia-160m") -> HFLocalClient:
    """Use pythia-160m for the smoke test — only 320 MB, much faster than 1.4b."""
    cfg = LLMConfig(provider="hf_local", model=model, temperature=0.1, max_tokens=30)
    return HFLocalClient(cfg)


def test_generate(client: HFLocalClient):
    header("2. Text generation")
    prompt = "The circuit breaker pattern is used to"
    print(f"Prompt: {prompt!r}")
    resp = client.generate(prompt, max_tokens=20)
    print(f"Continuation: {resp.content!r}")
    print(f"Tokens used: {resp.tokens_used}  |  Latency: {resp.latency_ms:.0f} ms")
    assert resp.content, "Expected non-empty content"
    print("OK")


def test_get_activations(client: HFLocalClient):
    header("3. get_activations()")
    prompt = "circuit breaker pattern"
    hook_points = ["blocks.0.hook_resid_pre", "blocks.5.hook_resid_post"]
    acts = client.get_activations(prompt, hook_points)
    for name, tensor in acts.items():
        print(f"  {name}: shape {list(tensor.shape)}")
        assert tensor.ndim == 3, f"Expected [1, seq, d_model], got {tensor.shape}"
    print("OK")


def test_logit_lens(client: HFLocalClient):
    header("4. logit_lens()")
    prompt = "The best pattern for resilience is"
    result = client.logit_lens(prompt, top_k=3)
    tokens = result["tokens"]
    layers = result["layers"]
    print(f"  Input tokens: {tokens}")
    print(f"  Layers analyzed: {len(layers)}")
    mid = layers[len(layers) // 2]
    print(f"  Layer {mid['layer']} top predictions at last position:")
    for tok, prob in zip(mid["top_tokens"][-1], mid["top_probs"][-1]):
        print(f"    {tok!r:20s} {prob:.3f}")
    assert len(layers) == client.n_layers
    print("OK")


def test_collect_activations(client: HFLocalClient):
    header("5. collect_activations()")
    prompts = [
        "circuit breaker handles failures",
        "saga pattern manages transactions",
        "observer pattern tracks events",
    ]
    hook_point = f"blocks.{client.n_layers // 2}.hook_resid_post"
    acts = client.collect_activations(prompts, hook_point, token_position=-1)
    print(f"  hook_point: {hook_point}")
    print(f"  Activations shape: {list(acts.shape)}")
    assert acts.shape == (len(prompts), client.d_model), \
        f"Expected [{len(prompts)}, {client.d_model}], got {list(acts.shape)}"
    print("OK")


def test_activation_patch(client: HFLocalClient):
    header("6. activation_patch() — Q1 core method")
    # Clean: prompt with the retrieved pattern present
    clean_prompt = (
        "Pattern: CircuitBreaker. "
        "When the downstream service fails, use the"
    )
    # Corrupted: pattern mention removed
    corrupted_prompt = (
        "When the downstream service fails, use the"
    )

    positive_token = client.get_token_id(" circuit")
    negative_token = client.get_token_id(" retry")
    print(f"  positive_token id: {positive_token}  ('{client._model.tokenizer.decode([positive_token])}')")
    print(f"  negative_token id: {negative_token}  ('{client._model.tokenizer.decode([negative_token])}')")

    result = client.activation_patch(
        clean_prompt=clean_prompt,
        corrupted_prompt=corrupted_prompt,
        positive_token=positive_token,
        negative_token=negative_token,
        component="resid_pre",
        batched=False,  # sequential for reliability in tests
    )

    effect = result["patching_effect"]
    print(f"  Patching effect matrix: {list(effect.shape)}  (n_layers × seq_len)")
    print(f"  clean_logit_diff:      {result['clean_logit_diff']:.4f}")
    print(f"  corrupted_logit_diff:  {result['corrupted_logit_diff']:.4f}")
    print(f"  Max patching effect:   {effect.max().item():.4f}")
    print(f"  Corrupted tokens:      {result['corrupted_tokens']}")

    # Max effect layer
    max_idx = effect.argmax()
    max_layer = (max_idx // effect.shape[1]).item()
    max_pos = (max_idx % effect.shape[1]).item()
    print(f"  Peak at layer {max_layer}, position {max_pos}")

    assert effect.shape[0] == client.n_layers
    print("OK")


def main():
    test_import()

    print("\nLoading model (pythia-160m — ~320 MB, fast smoke test) …")
    client = make_client("EleutherAI/pythia-160m")
    print(client)

    test_generate(client)
    test_get_activations(client)
    test_logit_lens(client)
    test_collect_activations(client)
    test_activation_patch(client)

    print("\n" + "=" * 60)
    print("  All tests passed.")
    print("=" * 60)
    print("\nTo use the full research model (pythia-1.4b), set:")
    print("  config/llm_config.yaml  →  hf_local.model: EleutherAI/pythia-1.4b")


if __name__ == "__main__":
    main()
