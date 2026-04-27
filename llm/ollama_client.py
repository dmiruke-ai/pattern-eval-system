"""
Ollama LLM Client

Client for locally-hosted Ollama models (llama3.2:3b, mistral, etc.).
Provides CPU-friendly LLM inference with caching support.
"""

import logging
import subprocess
import time
from typing import Optional

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    logging.warning("ollama package not available")

from llm.base_client import BaseLLMClient, LLMResponse, LLMConfig
from llm.llm_cache import LLMCache

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OllamaClient(BaseLLMClient):
    """
    Client for Ollama models.

    Supports models like:
    - llama3.2:3b (primary, 2GB)
    - mistral:latest (fallback, 4.4GB)
    - llama3.1:latest (fallback, 4.9GB)
    """

    def __init__(self, config: LLMConfig):
        super().__init__(config)

        if config.use_cache:
            self.cache = LLMCache()
        else:
            self.cache = None

        # Check if model is available
        if self.is_available():
            available_models = self._list_available_models()
            if config.model not in available_models:
                logger.warning(
                    f"Model {config.model} not found locally. "
                    f"Available: {available_models}. "
                    f"Run: ollama pull {config.model}"
                )

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate response from Ollama model.

        Args:
            prompt: Input prompt
            **kwargs: Additional parameters (temperature, etc.)

        Returns:
            LLMResponse with content and metadata
        """
        if not OLLAMA_AVAILABLE:
            raise RuntimeError("ollama package not installed")

        if not self.is_available():
            raise RuntimeError("Ollama not running. Start with: ollama serve")

        # Measure latency
        start_time = time.time()
        try:
            # Call Ollama
            response = ollama.chat(
                model=self.config.model,
                messages=[{
                    'role': 'user',
                    'content': prompt
                }],
                options={
                    'temperature': kwargs.get('temperature', self.config.temperature),
                    'num_predict': kwargs.get('max_tokens', self.config.max_tokens),
                }
            )

            # Calculate latency
            latency_ms = (time.time() - start_time) * 1000

            # Extract content
            content = response['message']['content']

            # Extract tokens (if available)
            tokens_used = None
            if 'eval_count' in response:
                tokens_used = response['eval_count']

            return LLMResponse(
                content=content,
                model=self.config.model,
                tokens_used=tokens_used,
                latency_ms=latency_ms,
                cached=False,
                metadata={
                    'provider': 'ollama',
                    'response': response
                }
            )

        except Exception as e:
            logger.error(f"Ollama generation failed: {e}")
            raise

    def is_available(self) -> bool:
        """
        Check if Ollama is available and running.

        Returns:
            True if Ollama can be called, False otherwise
        """
        if not OLLAMA_AVAILABLE:
            return False

        try:
            # Try to list models as a health check
            ollama.list()
            return True
        except Exception as e:
            logger.debug(f"Ollama not available: {e}")
            return False

    def _list_available_models(self) -> list:
        """
        List locally available Ollama models.

        Returns:
            List of model names (e.g., ['llama3.2:3b', 'mistral:latest'])
        """
        if not OLLAMA_AVAILABLE:
            return []

        try:
            models_response = ollama.list()
            # Handle both dict format and Model object format
            if hasattr(models_response, 'models'):
                # New format: ListResponse with models attribute
                return [model.model for model in models_response.models]
            else:
                # Old format: dict with 'models' key
                return [model['name'] for model in models_response.get('models', [])]
        except Exception as e:
            logger.warning(f"Failed to list Ollama models: {e}")
            return []

    def pull_model(self, model: Optional[str] = None) -> bool:
        """
        Pull/download a model from Ollama registry.

        Args:
            model: Model name to pull (default: config.model)

        Returns:
            True if successful, False otherwise
        """
        model_name = model or self.config.model

        try:
            logger.info(f"Pulling model: {model_name}")
            subprocess.run(
                ['ollama', 'pull', model_name],
                check=True,
                capture_output=True,
                timeout=300  # 5 minutes
            )
            logger.info(f"Model {model_name} pulled successfully")
            return True
        except subprocess.TimeoutExpired:
            logger.error(f"Model pull timed out: {model_name}")
            return False
        except subprocess.CalledProcessError as e:
            logger.error(f"Model pull failed: {e}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error pulling model: {e}")
            return False

    def get_model_info(self) -> dict:
        """
        Get information about the configured model.

        Returns:
            Dict with model size, parameters, etc.
        """
        if not OLLAMA_AVAILABLE or not self.is_available():
            return {'error': 'Ollama not available'}

        try:
            # Show model details
            result = subprocess.run(
                ['ollama', 'show', self.config.model],
                capture_output=True,
                text=True,
                timeout=10
            )

            if result.returncode == 0:
                return {'model': self.config.model, 'info': result.stdout}
            else:
                return {'error': result.stderr}

        except Exception as e:
            logger.warning(f"Failed to get model info: {e}")
            return {'error': str(e)}
