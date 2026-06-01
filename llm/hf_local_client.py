"""
HuggingFace Local LLM Client

Wraps transformer_lens.HookedTransformer for text generation AND mechanistic
interpretability. Unlike the other clients (Ollama, OpenAI, Claude CLI), this
one exposes model internals for the three research questions:

  Q1 — activation_patch()       : where does retrieval enter the residual stream?
  Q2 — collect_activations()    : build probe datasets; logit_lens() to watch beliefs form
  Q3 — get_activations()        : hook into any point for CoT faithfulness checks

Recommended models (all supported by TransformerLens out of the box):
  "EleutherAI/pythia-1.4b"   — best TransformerLens support, pre-trained SAEs available
  "google/gemma-2-2b"        — GemmaScope SAEs; heavier, needs HF_TOKEN
  "meta-llama/Llama-3.2-1B"  — compact; needs HF_TOKEN

Set the HF_TOKEN env var for gated models (Gemma, Llama).

Performance note for activation_patch():
  The naive implementation runs O(n_layers × seq_len) forward passes.
  For pythia-1.4b (24 layers) with a 100-token prompt this is ~2,400 passes.
  On CPU (~300ms/pass) that is ~12 min. On GPU (~10ms/pass) ~24 sec.
  Use batched=True (default when GPU is available) to reduce to O(n_layers)
  passes at the cost of seq_len × model-width memory per layer.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

try:
    from transformer_lens import HookedTransformer
    TRANSFORMER_LENS_AVAILABLE = True
except ImportError:
    TRANSFORMER_LENS_AVAILABLE = False
    logging.warning("transformer_lens not installed — HFLocalClient unavailable. "
                    "Install with: pip install transformer_lens")

from llm.base_client import BaseLLMClient, LLMConfig, LLMResponse
from llm.llm_cache import LLMCache

logger = logging.getLogger(__name__)


class HFLocalClient(BaseLLMClient):
    """
    HuggingFace LLM client via TransformerLens HookedTransformer.

    Standard generation interface (compatible with BaseLLMClient) plus
    interpretability-specific methods for mechanistic analysis.
    """

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        self._model: Optional[HookedTransformer] = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._use_batched_patching = torch.cuda.is_available()

        if config.use_cache:
            self.cache = LLMCache(cache_dir=".llm_cache/hf_local")

        if TRANSFORMER_LENS_AVAILABLE:
            self._load_model()

    def _load_model(self) -> None:
        if self._model is not None:
            return

        # TransformerLens 3.x reads HF_TOKEN from the environment automatically.
        # Do NOT pass use_auth_token= — it's removed in transformers 5.x.
        logger.info(f"Loading {self.config.model} on {self._device} …")
        t0 = time.time()

        # Use fp16 on CUDA — 1.4b+ models exceed 6 GB VRAM in fp32.
        # Activation patching correctness is unaffected by dtype.
        _dtype = torch.float16 if self._device == "cuda" else torch.float32

        self._model = HookedTransformer.from_pretrained(
            self.config.model,
            device=self._device,
            dtype=_dtype,
            # Keep raw residual stream — do NOT fold layer norms or center weights,
            # so activation patching acts on the unmodified stream.
            fold_ln=False,
            center_writing_weights=False,
            center_unembed=False,
        )
        self._model.eval()
        elapsed = time.time() - t0
        logger.info(
            f"Loaded {self.config.model} "
            f"({self._model.cfg.n_layers}L {self._model.cfg.d_model}d) "
            f"on {self._device} in {elapsed:.1f}s"
        )

    # ------------------------------------------------------------------ #
    # BaseLLMClient interface
    # ------------------------------------------------------------------ #

    def is_available(self) -> bool:
        """Return True if TransformerLens is installed and the model has been loaded."""
        return TRANSFORMER_LENS_AVAILABLE and self._model is not None

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """Generate text via TransformerLens greedy / temperature sampling."""
        if not self.is_available():
            raise RuntimeError(
                "HFLocalClient: model not loaded. "
                "Install transformer_lens and ensure the model downloaded."
            )

        temperature = kwargs.get("temperature", self.config.temperature)
        max_new_tokens = kwargs.get("max_tokens", self.config.max_tokens)
        # TransformerLens generate() does not support temperature=0.0
        temperature = max(float(temperature), 1e-4)

        t0 = time.time()
        with torch.no_grad():
            tokens = self._model.to_tokens(prompt)
            output = self._model.generate(
                tokens,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                verbose=False,
            )

        latency_ms = (time.time() - t0) * 1000
        new_tokens = output[0, tokens.shape[1]:]
        content = self._model.to_string(new_tokens)

        return LLMResponse(
            content=content,
            model=self.config.model,
            tokens_used=int(new_tokens.shape[0]),
            latency_ms=latency_ms,
            cached=False,
            metadata={"provider": "hf_local", "device": self._device},
        )

    # ------------------------------------------------------------------ #
    # Interpretability methods
    # ------------------------------------------------------------------ #

    def get_activations(
        self,
        prompt: str,
        hook_points: List[str],
    ) -> Dict[str, torch.Tensor]:
        """
        Capture activations at named hook points in a single forward pass.

        Args:
            prompt:      Input text.
            hook_points: TransformerLens hook names, e.g.
                         ['blocks.0.hook_resid_pre', 'blocks.6.hook_attn_out']

        Returns:
            Dict[hook_name → Tensor[1, seq_len, d_model]] on CPU.
        """
        if not self.is_available():
            raise RuntimeError("HFLocalClient: model not loaded")

        with torch.no_grad():
            tokens = self._model.to_tokens(prompt)
            _, cache = self._model.run_with_cache(tokens, names_filter=hook_points)

        return {name: cache[name].detach().cpu() for name in hook_points}

    def activation_patch(
        self,
        clean_prompt: str,
        corrupted_prompt: str,
        positive_token: int,
        negative_token: int,
        target_token_idx: int = -1,
        component: str = "resid_pre",
        batched: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Activation patching over all (layer × position) pairs (Q1 core method).

        For each (layer, position): run the corrupted forward pass with that
        one activation replaced by the clean version, measure how much the
        logit difference recovers.

        Normalised patching effect = (patched_ld - corrupted_ld) / (clean_ld - corrupted_ld)
        Ranges from 0 (patch had no effect) to 1 (patch fully restored clean output).

        Args:
            clean_prompt:      Prompt with retrieved patterns present.
            corrupted_prompt:  Prompt with retrieved patterns removed/replaced.
            positive_token:    Vocab ID of the "correct" answer token.
            negative_token:    Vocab ID of the baseline / wrong token.
            target_token_idx:  Position in the sequence at which to measure
                               logit difference (default -1 = last token, i.e.
                               predicts the first generated token).
            component:         Residual stream component to patch.
                               One of: 'resid_pre', 'resid_post', 'attn_out', 'mlp_out'.
            batched:           If True, run one forward pass per layer (faster,
                               uses more memory). If False, one pass per (layer,
                               position). Default: True on GPU, False on CPU.

        Returns:
            {
              'patching_effect':   Tensor[n_layers, seq_len],  normalised
              'clean_logit_diff':  float,
              'corrupted_logit_diff': float,
              'clean_tokens':      List[str],
              'corrupted_tokens':  List[str],
              'component':         str,
            }

        Note on prompt alignment:
            Patching maps position i in the clean sequence onto position i in
            the corrupted sequence. If prompts differ in length the tails are
            cut to min(len_clean, len_corrupted). Design prompts so the shared
            suffix (the question) is aligned.
        """
        if not self.is_available():
            raise RuntimeError("HFLocalClient: model not loaded")

        if batched is None:
            batched = self._use_batched_patching

        model = self._model
        n_layers = model.cfg.n_layers
        hook_names = [f"blocks.{l}.hook_{component}" for l in range(n_layers)]

        # --- 1. Clean forward pass -----------------------------------------
        with torch.no_grad():
            clean_tokens = model.to_tokens(clean_prompt)
            clean_logits, clean_cache = model.run_with_cache(
                clean_tokens, names_filter=hook_names
            )

        # --- 2. Corrupted forward pass (baseline) --------------------------
        with torch.no_grad():
            corrupted_tokens = model.to_tokens(corrupted_prompt)
            corrupted_logits = model(corrupted_tokens)

        def _ld(logits: torch.Tensor) -> float:
            pos = logits[0, target_token_idx, :]
            return (pos[positive_token] - pos[negative_token]).item()

        clean_ld = _ld(clean_logits)
        corrupted_ld = _ld(corrupted_logits)
        denominator = clean_ld - corrupted_ld

        seq_len = corrupted_tokens.shape[1]
        max_patch_pos = min(seq_len, clean_tokens.shape[1])
        patching_effect = torch.zeros(n_layers, seq_len)

        if len(clean_tokens[0]) != len(corrupted_tokens[0]):
            logger.warning(
                f"activation_patch: clean seq_len={clean_tokens.shape[1]}, "
                f"corrupted seq_len={corrupted_tokens.shape[1]}. "
                f"Patching positions 0..{max_patch_pos - 1} only."
            )

        if batched:
            patching_effect = self._activation_patch_batched(
                corrupted_tokens, clean_cache, hook_names,
                positive_token, negative_token, target_token_idx,
                corrupted_ld, denominator, seq_len, max_patch_pos,
            )
        else:
            patching_effect = self._activation_patch_sequential(
                corrupted_tokens, clean_cache, hook_names,
                positive_token, negative_token, target_token_idx,
                corrupted_ld, denominator, seq_len, max_patch_pos,
            )

        return {
            "patching_effect": patching_effect,
            "clean_logit_diff": clean_ld,
            "corrupted_logit_diff": corrupted_ld,
            "clean_tokens": model.to_str_tokens(clean_tokens[0]),
            "corrupted_tokens": model.to_str_tokens(corrupted_tokens[0]),
            "component": component,
        }

    def _activation_patch_sequential(
        self,
        corrupted_tokens: torch.Tensor,
        clean_cache: Any,
        hook_names: List[str],
        positive_token: int,
        negative_token: int,
        target_token_idx: int,
        corrupted_ld: float,
        denominator: float,
        seq_len: int,
        max_patch_pos: int,
    ) -> torch.Tensor:
        """O(n_layers × seq_len) forward passes. Slow but memory-efficient."""
        model = self._model
        patching_effect = torch.zeros(len(hook_names), seq_len)

        total = len(hook_names) * max_patch_pos
        done = 0
        for layer_idx, hook_name in enumerate(hook_names):
            clean_act = clean_cache[hook_name]  # [1, clean_seq, d_model]

            for pos in range(max_patch_pos):
                def make_hook(act, p):
                    """Return a TransformerLens hook that replaces position p with the clean activation."""
                    def patch_hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
                        """Splice clean activation at position p into the corrupted forward pass."""
                        activation = activation.clone()
                        activation[:, p, :] = act[:, p, :]
                        return activation
                    return patch_hook

                with torch.no_grad():
                    patched_logits = model.run_with_hooks(
                        corrupted_tokens,
                        fwd_hooks=[(hook_name, make_hook(clean_act, pos))],
                    )

                patched_ld = patched_logits[0, target_token_idx, positive_token].item() - \
                             patched_logits[0, target_token_idx, negative_token].item()

                if abs(denominator) > 1e-8:
                    patching_effect[layer_idx, pos] = (patched_ld - corrupted_ld) / denominator

                done += 1
                if done % 100 == 0:
                    logger.debug(f"activation_patch: {done}/{total} passes done")

        return patching_effect

    def _activation_patch_batched(
        self,
        corrupted_tokens: torch.Tensor,
        clean_cache: Any,
        hook_names: List[str],
        positive_token: int,
        negative_token: int,
        target_token_idx: int,
        corrupted_ld: float,
        denominator: float,
        seq_len: int,
        max_patch_pos: int,
    ) -> torch.Tensor:
        """
        O(n_layers) forward passes. One pass per layer with batch_size=max_patch_pos,
        where batch element i patches position i.
        """
        model = self._model
        patching_effect = torch.zeros(len(hook_names), seq_len)

        # Batch of max_patch_pos copies of the corrupted input
        batch_tokens = corrupted_tokens.repeat(max_patch_pos, 1)  # [max_patch_pos, seq_len]

        for layer_idx, hook_name in enumerate(hook_names):
            clean_act = clean_cache[hook_name]  # [1, clean_seq, d_model]

            def make_batch_hook(act):
                """Return a hook that patches position i for batch element i simultaneously."""
                def batch_patch_hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
                    """For each batch element i, replace position i with the clean activation."""
                    # activation: [max_patch_pos, seq_len, d_model]
                    activation = activation.clone()
                    for i in range(max_patch_pos):
                        activation[i, i, :] = act[0, i, :]
                    return activation
                return batch_patch_hook

            with torch.no_grad():
                patched_logits = model.run_with_hooks(
                    batch_tokens,
                    fwd_hooks=[(hook_name, make_batch_hook(clean_act))],
                )
            # patched_logits: [max_patch_pos, seq_len, vocab]
            pos_logits = patched_logits[:, target_token_idx, :]  # [max_patch_pos, vocab]
            patched_lds = (pos_logits[:, positive_token] - pos_logits[:, negative_token]).cpu()

            if abs(denominator) > 1e-8:
                patching_effect[layer_idx, :max_patch_pos] = (patched_lds - corrupted_ld) / denominator

            logger.debug(f"activation_patch (batched): layer {layer_idx}/{len(hook_names)} done")

        return patching_effect

    def logit_lens(self, prompt: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Project residual stream at each layer through the unembedding matrix
        to watch which tokens the model "predicts" as it processes the input.

        Useful for Q2: when does the model commit to hallucinating a component?
        Early commitment (low layers) suggests parametric memory over retrieval.

        Args:
            prompt: Input text.
            top_k:  Top-k tokens to return per (layer, position).

        Returns:
            {
              'tokens': List[str],
              'layers': List[{
                  'layer': int,
                  'top_tokens': List[List[str]],   # [seq_len, top_k]
                  'top_probs':  List[List[float]],  # [seq_len, top_k]
              }]
            }
        """
        if not self.is_available():
            raise RuntimeError("HFLocalClient: model not loaded")

        model = self._model
        n_layers = model.cfg.n_layers
        hook_names = [f"blocks.{l}.hook_resid_post" for l in range(n_layers)]

        with torch.no_grad():
            tokens = model.to_tokens(prompt)
            _, cache = model.run_with_cache(tokens, names_filter=hook_names)

        str_tokens = model.to_str_tokens(tokens[0])
        layers_out = []

        with torch.no_grad():
            for layer_idx in range(n_layers):
                resid = cache[f"blocks.{layer_idx}.hook_resid_post"]  # [1, seq, d_model]
                normed = model.ln_final(resid)                          # apply final ln
                logits = model.unembed(normed)                          # [1, seq, vocab]
                probs = F.softmax(logits[0], dim=-1)                    # [seq, vocab]

                top = probs.topk(top_k, dim=-1)
                top_tokens = [
                    [model.tokenizer.decode([tid.item()]) for tid in row]
                    for row in top.indices
                ]
                top_probs = [[p.item() for p in row] for row in top.values]

                layers_out.append({
                    "layer": layer_idx,
                    "top_tokens": top_tokens,
                    "top_probs": top_probs,
                })

        return {"tokens": str_tokens, "layers": layers_out}

    def collect_activations(
        self,
        prompts: List[str],
        hook_point: str,
        token_position: int = -1,
    ) -> torch.Tensor:
        """
        Collect activations at a fixed hook point for a list of prompts.
        Designed for building probe training datasets (Q2).

        Args:
            prompts:        Input texts.
            hook_point:     E.g. 'blocks.8.hook_resid_post'.
            token_position: Which token position to extract (-1 = last token).

        Returns:
            Tensor[n_prompts, d_model] on CPU.
        """
        if not self.is_available():
            raise RuntimeError("HFLocalClient: model not loaded")

        results = []
        for prompt in prompts:
            with torch.no_grad():
                tokens = self._model.to_tokens(prompt)
                _, cache = self._model.run_with_cache(
                    tokens, names_filter=[hook_point]
                )
            act = cache[hook_point][0, token_position, :]  # [d_model]
            results.append(act.detach().cpu())

        return torch.stack(results)

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    @property
    def n_layers(self) -> Optional[int]:
        """Number of transformer blocks in the loaded model, or None if not loaded."""
        return self._model.cfg.n_layers if self._model else None

    @property
    def d_model(self) -> Optional[int]:
        """Residual stream dimension of the loaded model, or None if not loaded."""
        return self._model.cfg.d_model if self._model else None

    def to_tokens(self, text: str) -> torch.Tensor:
        """Tokenize text and return a 1-D token-ID tensor on the model's device."""
        if not self.is_available():
            raise RuntimeError("HFLocalClient: model not loaded")
        return self._model.to_tokens(text)

    def to_str_tokens(self, text: str) -> List[str]:
        """Tokenize text and return a list of string token representations."""
        if not self.is_available():
            raise RuntimeError("HFLocalClient: model not loaded")
        tokens = self._model.to_tokens(text)
        return self._model.to_str_tokens(tokens[0])

    def get_token_id(self, text: str) -> int:
        """
        Return vocab ID of the first token of `text`.
        Use this to get positive_token / negative_token for activation_patch().

        Example:
            client.get_token_id("circuit")  # → 13198 on pythia-1.4b
        """
        if not self.is_available():
            raise RuntimeError("HFLocalClient: model not loaded")
        tokens = self._model.to_tokens(text, prepend_bos=False)
        return int(tokens[0, 0].item())

    def hook_names_for_component(self, component: str = "resid_pre") -> List[str]:
        """All hook names for a component across all layers."""
        if not self.is_available():
            raise RuntimeError("HFLocalClient: model not loaded")
        return [f"blocks.{l}.hook_{component}" for l in range(self._model.cfg.n_layers)]

    def __repr__(self) -> str:
        status = "loaded" if self._model else "not loaded"
        return (f"HFLocalClient(model={self.config.model}, "
                f"device={self._device}, status={status})")
