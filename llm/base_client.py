"""
Base LLM Client

Abstract base class for all LLM providers (Ollama, Claude CLI, OpenAI).
Provides unified interface for generating responses with caching support.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Standardized LLM response across all providers"""
    content: str
    model: str
    tokens_used: Optional[int] = None
    latency_ms: Optional[float] = None
    cached: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'content': self.content,
            'model': self.model,
            'tokens_used': self.tokens_used,
            'latency_ms': self.latency_ms,
            'cached': self.cached,
            'metadata': self.metadata
        }


@dataclass
class LLMConfig:
    """LLM provider configuration"""
    provider: str  # "ollama", "claude_cli", "openai"
    model: str
    temperature: float = 0.1  # Low for deterministic reasoning
    max_tokens: int = 500
    timeout: int = 30
    enabled: bool = True
    fallback_to_deterministic: bool = True
    use_cache: bool = True

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'provider': self.provider,
            'model': self.model,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'timeout': self.timeout,
            'enabled': self.enabled,
            'fallback_to_deterministic': self.fallback_to_deterministic,
            'use_cache': self.use_cache
        }


class BaseLLMClient(ABC):
    """
    Abstract base class for LLM clients.

    All LLM providers (Ollama, Claude CLI, OpenAI) implement this interface.
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self.cache = None  # Will be initialized by subclasses
        logger.info(f"Initializing {config.provider} client with model {config.model}")

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate response from LLM.

        Args:
            prompt: Input prompt
            **kwargs: Additional provider-specific parameters

        Returns:
            LLMResponse with content and metadata
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """
        Check if LLM provider is available.

        Returns:
            True if provider can be called, False otherwise
        """
        pass

    def generate_with_cache(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate response with caching support.

        Checks cache first, falls back to actual generation if miss.
        """
        if not self.config.use_cache or self.cache is None:
            return self.generate(prompt, **kwargs)

        # Try cache first
        cache_key = self.cache.get_cache_key(prompt, self.config.model)
        cached_response = self.cache.get(cache_key)

        if cached_response:
            cached_response.cached = True
            logger.debug(f"Cache hit for {self.config.provider}")
            return cached_response

        # Cache miss - generate
        response = self.generate(prompt, **kwargs)

        # Store in cache
        if response.content:
            self.cache.set(cache_key, response)

        return response

    def _measure_latency(self):
        """Context manager for measuring latency"""
        class LatencyMeasurer:
            """Context manager that records wall-clock latency in milliseconds."""

            def __init__(self):
                self.start_time = None
                self.latency_ms = None

            def __enter__(self):
                self.start_time = time.time()
                return self

            def __exit__(self, *args):
                self.latency_ms = (time.time() - self.start_time) * 1000

        return LatencyMeasurer()

    def __repr__(self):
        return f"{self.__class__.__name__}(provider={self.config.provider}, model={self.config.model})"
