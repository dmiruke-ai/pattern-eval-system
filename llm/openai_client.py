"""
OpenAI LLM Client

Client for OpenAI GPT models and any OpenAI-compatible API
(SiliconFlow, Together, vLLM, etc.) via OPENAI_BASE_URL.

Targets the openai SDK v1+ (the v0 ChatCompletion API was removed in v1).
"""

import logging
import os
from typing import Optional

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None  # type: ignore[assignment]
    logging.warning("openai package not available")

from llm.base_client import BaseLLMClient, LLMResponse, LLMConfig
from llm.llm_cache import LLMCache

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OpenAIClient(BaseLLMClient):
    """
    Client for OpenAI and OpenAI-compatible APIs.

    Environment variables:
      OPENAI_API_KEY   API key (required).
      OPENAI_BASE_URL  Override the API endpoint to point at any
                       OpenAI-compatible provider, e.g.
                       https://api.siliconflow.cn/v1
                       (optional; defaults to OpenAI's endpoint).
    """

    def __init__(self, config: LLMConfig):
        super().__init__(config)

        if config.use_cache:
            self.cache = LLMCache()
        else:
            self.cache = None

        self.api_key = os.getenv('OPENAI_API_KEY')
        self.base_url = os.getenv('OPENAI_BASE_URL')  # None ⇒ default OpenAI

        if not self.api_key:
            logger.warning(
                "OPENAI_API_KEY not set. "
                "Set it with: export OPENAI_API_KEY='your-key-here'"
            )

        self._client: Optional["OpenAI"] = None
        if OPENAI_AVAILABLE and self.api_key:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate response from an OpenAI-compatible chat completions endpoint.
        """
        if not OPENAI_AVAILABLE:
            raise RuntimeError("openai package not installed. Install with: pip install openai")

        if not self.api_key or self._client is None:
            raise RuntimeError("OPENAI_API_KEY not set")

        with self._measure_latency() as timer:
            try:
                response = self._client.chat.completions.create(
                    model=self.config.model,
                    messages=[{
                        'role': 'user',
                        'content': prompt,
                    }],
                    temperature=kwargs.get('temperature', self.config.temperature),
                    max_tokens=kwargs.get('max_tokens', self.config.max_tokens),
                    timeout=self.config.timeout,
                )

                content = response.choices[0].message.content or ""

                # usage may be absent on some compatible providers
                tokens_used = getattr(response.usage, 'total_tokens', None) if response.usage else None

                return LLMResponse(
                    content=content,
                    model=self.config.model,
                    tokens_used=tokens_used,
                    latency_ms=timer.latency_ms,
                    cached=False,
                    metadata={
                        'provider': 'openai',
                        'finish_reason': response.choices[0].finish_reason,
                        'response_id': response.id,
                        'base_url': self.base_url,
                    }
                )

            except Exception as e:
                logger.error(f"OpenAI generation failed: {e}")
                raise

    def is_available(self) -> bool:
        """Return True if the openai package is installed and OPENAI_API_KEY is set."""
        return OPENAI_AVAILABLE and self.api_key is not None
