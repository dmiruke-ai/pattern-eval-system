"""
HFQuantizedClient — wraps AutoModelForCausalLM with a TransformerLens-compatible
interface for scripts that directly access client._model.

Supports optional 4-bit quantization via BitsAndBytesConfig and instruction-format
chat template wrapping via apply_chat_template.

Used by: experiments/q3_cot_faithfulness.py when --backend hf is passed.
"""
from __future__ import annotations

import torch
from types import SimpleNamespace


class _TLCompatWrapper:
    """
    Mimics the TransformerLens HookedTransformer API surface used by
    q3_cot_faithfulness.py:
      .to_tokens(text)                    → Tensor[1, seq]
      .__call__(toks)                     → Tensor[1, seq, vocab]  (logits)
      .generate(toks, max_new_tokens, …)  → Tensor[1, seq+n]
      .to_string(ids)                     → str
      .cfg.n_layers / .cfg.d_model
    """

    def __init__(self, hf_model, tokenizer, device: str) -> None:
        self._hf = hf_model
        self._tok = tokenizer
        self._device = device
        self.cfg = SimpleNamespace(
            n_layers=hf_model.config.num_hidden_layers,
            d_model=hf_model.config.hidden_size,
        )

    def to_tokens(self, text: str, prepend_bos: bool = True) -> torch.Tensor:
        """Tokenize text and return a [1, seq] token-ID tensor on the model's device."""
        return self._tok(text, return_tensors="pt").input_ids.to(self._device)

    def __call__(self, toks: torch.Tensor) -> torch.Tensor:
        """Run a forward pass and return raw logits as Tensor[1, seq, vocab]."""
        with torch.no_grad():
            return self._hf(toks).logits

    def generate(
        self,
        toks: torch.Tensor,
        max_new_tokens: int = 40,
        temperature: float = 1e-4,
        verbose: bool = False,
    ) -> torch.Tensor:
        """Greedily generate up to max_new_tokens tokens appended to toks."""
        with torch.no_grad():
            return self._hf.generate(
                toks,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._tok.eos_token_id,
            )

    def to_string(self, token_ids) -> str:
        """Decode a token-ID tensor or list to a human-readable string."""
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.squeeze().tolist()
        else:
            ids = list(token_ids)
        if isinstance(ids, int):
            ids = [ids]
        return self._tok.decode(ids, skip_special_tokens=True)


class HFQuantizedClient:
    """
    Drop-in replacement for HFLocalClient in Q3 experiments.
    Loads via AutoModelForCausalLM with optional BitsAndBytesConfig (int4).
    """

    def __init__(
        self,
        model_name: str,
        quantize_4bit: bool = False,
        use_instruct_template: bool = False,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._use_instruct_template = use_instruct_template

        print(f"Loading {model_name} (4bit={quantize_4bit}) on {self._device} …")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        bnb_cfg = None
        if quantize_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_cfg,
            device_map="auto" if quantize_4bit else None,
            torch_dtype=torch.float16 if not quantize_4bit else None,
        )
        if not quantize_4bit:
            hf_model = hf_model.to(self._device)
        hf_model.eval()

        self._model = _TLCompatWrapper(hf_model, tokenizer, self._device)
        self._tokenizer = tokenizer

        self.n_layers = hf_model.config.num_hidden_layers
        self.d_model = hf_model.config.hidden_size

        print(f"  Loaded {self.n_layers}L {self.d_model}d on {self._device}")

    def get_token_id(self, text: str) -> int:
        """Return the vocab ID of the first token produced by encoding text."""
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        return int(ids[0])

    def apply_chat_template(self, prompt: str) -> str:
        """Wrap prompt in the model's chat template if use_instruct_template is True."""
        if not self._use_instruct_template:
            return prompt
        messages = [{"role": "user", "content": prompt}]
        return self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
