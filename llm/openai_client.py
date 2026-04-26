"""
OpenAI LLM Client

Client for OpenAI GPT models (GPT-4, GPT-3.5-turbo, etc.).
Requires API key - placeholder for future integration.
"""

import logging
import os
from typing import Optional

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logging.warning("openai package not available")

from llm.base_client import BaseLLMClient, LLMResponse, LLMConfig
from llm.llm_cache import LLMCache

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OpenAIClient(BaseLLMClient):
    """
    Client for OpenAI models.

    Requires OPENAI_API_KEY environment variable.
    Models: gpt-4, gpt-4-turbo, gpt-3.5-turbo, etc.
    """

    def __init__(self, config: LLMConfig):
        super().__init__(config)

        if config.use_cache:
            self.cache = LLMCache()
        else:
            self.cache = None

        # Get API key from environment
        self.api_key = os.getenv('OPENAI_API_KEY')

        if not self.api_key:
            logger.warning(
                "OPENAI_API_KEY not set. "
                "Set it with: export OPENAI_API_KEY='your-key-here'"
            )

        if OPENAI_AVAILABLE and self.api_key:
            openai.api_key = self.api_key

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate response from OpenAI model.

        Args:
            prompt: Input prompt
            **kwargs: Additional parameters (temperature, etc.)

        Returns:
            LLMResponse with content and metadata
        """
        if not OPENAI_AVAILABLE:
            raise RuntimeError("openai package not installed. Install with: pip install openai")

        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not set")

        # Measure latency
        with self._measure_latency() as timer:
            try:
                # Call OpenAI API
                response = openai.ChatCompletion.create(
                    model=self.config.model,
                    messages=[{
                        'role': 'user',
                        'content': prompt
                    }],
                    temperature=kwargs.get('temperature', self.config.temperature),
                    max_tokens=kwargs.get('max_tokens', self.config.max_tokens),
                )

                # Extract content
                content = response.choices[0].message.content

                # Extract tokens
                tokens_used = response.usage.total_tokens

                return LLMResponse(
                    content=content,
                    model=self.config.model,
                    tokens_used=tokens_used,
                    latency_ms=timer.latency_ms,
                    cached=False,
                    metadata={
                        'provider': 'openai',
                        'finish_reason': response.choices[0].finish_reason,
                        'response_id': response.id
                    }
                )

            except Exception as e:
                logger.error(f"OpenAI generation failed: {e}")
                raise

    def is_available(self) -> bool:
        """
        Check if OpenAI API is available.

        Returns:
            True if API key is set and package installed, False otherwise
        """
        return OPENAI_AVAILABLE and self.api_key is not None
