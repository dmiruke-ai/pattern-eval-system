"""
LLM Configuration Loader

Loads and manages LLM configuration from YAML files.
Provides factory methods to create LLM clients based on config.
"""

import os
import logging
from typing import Optional, Dict, Any
from pathlib import Path

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    logging.warning("pyyaml not available - using default config")

from llm.base_client import LLMConfig, BaseLLMClient
from llm.ollama_client import OllamaClient
from llm.claude_cli_client import ClaudeCliClient
from llm.openai_client import OpenAIClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMConfigManager:
    """
    Manages LLM configuration and client creation.

    Loads config from YAML and creates appropriate clients.
    """

    def __init__(self, config_path: str = "config/llm_config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from the YAML file, falling back to defaults on error."""
        if not YAML_AVAILABLE:
            logger.warning("pyyaml not available - using default config")
            return self._get_default_config()

        if not Path(self.config_path).exists():
            logger.warning(f"Config file not found: {self.config_path}")
            return self._get_default_config()

        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
                logger.info(f"Loaded LLM config from {self.config_path}")
                return config
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return self._get_default_config()

    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            'default_provider': 'ollama',
            'providers': {
                'ollama': {
                    'enabled': True,
                    'models': {
                        'primary': 'llama3.2:3b',
                        'fallback': 'mistral:latest'
                    },
                    'temperature': 0.1,
                    'max_tokens': 500,
                    'timeout': 30
                },
                'claude_cli': {
                    'enabled': True,
                    'model': 'claude-sonnet-4-5',
                    'temperature': 0.1,
                    'max_tokens': 1000,
                    'timeout': 60
                },
                'openai': {
                    'enabled': False,
                    'model': 'gpt-4',
                    'temperature': 0.1,
                    'max_tokens': 500,
                    'timeout': 30
                }
            },
            'integration_points': {
                'retrieval_reasoning': {
                    'enabled': True,
                    'provider': 'ollama',
                    'model': 'llama3.2:3b'
                },
                'constraint_validation': {
                    'enabled': True,
                    'provider': 'ollama',
                    'model': 'llama3.2:3b'
                },
                'composition_strategy': {
                    'enabled': True,
                    'provider': 'ollama',
                    'model': 'llama3.2:3b'
                },
                'evaluation_suggestions': {
                    'enabled': True,
                    'provider': 'claude_cli',
                    'model': 'claude-sonnet-4-5'
                }
            },
            'cache': {
                'enabled': True,
                'directory': '.llm_cache',
                'expire_seconds': 86400
            }
        }

    def get_client_for_integration_point(
        self,
        integration_point: str
    ) -> Optional[BaseLLMClient]:
        """
        Get LLM client for a specific integration point.

        Args:
            integration_point: One of: retrieval_reasoning, constraint_validation,
                              composition_strategy, evaluation_suggestions

        Returns:
            BaseLLMClient instance or None if disabled/unavailable
        """
        # Get integration point config
        integration_config = self.config.get('integration_points', {}).get(integration_point)

        if not integration_config:
            logger.warning(f"No config for integration point: {integration_point}")
            return None

        if not integration_config.get('enabled', True):
            logger.info(f"Integration point disabled: {integration_point}")
            return None

        # Get provider and model
        provider = integration_config.get('provider')
        model = integration_config.get('model')

        if not provider or not model:
            logger.warning(f"Invalid config for {integration_point}")
            return None

        # Create client
        return self.create_client(provider, model)

    def create_client(
        self,
        provider: str,
        model: Optional[str] = None
    ) -> Optional[BaseLLMClient]:
        """
        Create LLM client for a provider.

        Args:
            provider: Provider name (ollama, claude_cli, openai)
            model: Optional model override

        Returns:
            BaseLLMClient instance or None if unavailable
        """
        # Get provider config
        provider_config = self.config.get('providers', {}).get(provider)

        if not provider_config:
            logger.warning(f"No config for provider: {provider}")
            return None

        if not provider_config.get('enabled', True):
            logger.info(f"Provider disabled: {provider}")
            return None

        # Get model
        if model is None:
            if 'model' in provider_config:
                model = provider_config['model']
            elif 'models' in provider_config:
                model = provider_config['models'].get('primary')

        if not model:
            logger.warning(f"No model specified for provider: {provider}")
            return None

        # Create LLMConfig
        llm_config = LLMConfig(
            provider=provider,
            model=model,
            temperature=provider_config.get('temperature', 0.1),
            max_tokens=provider_config.get('max_tokens', 500),
            timeout=provider_config.get('timeout', 30),
            enabled=True,
            use_cache=self.config.get('cache', {}).get('enabled', True)
        )

        # Create client based on provider
        if provider == 'ollama':
            client = OllamaClient(llm_config)
        elif provider == 'claude_cli':
            client = ClaudeCliClient(llm_config)
        elif provider == 'openai':
            client = OpenAIClient(llm_config)
        else:
            logger.error(f"Unknown provider: {provider}")
            return None

        # Verify client is available
        if not client.is_available():
            logger.warning(f"Client not available: {provider}")
            return None

        return client

    def get_default_client(self) -> Optional[BaseLLMClient]:
        """Get default LLM client"""
        default_provider = self.config.get('default_provider', 'ollama')
        return self.create_client(default_provider)


# Global config manager instance
_config_manager = None


def get_config_manager() -> LLMConfigManager:
    """Return the process-level singleton LLMConfigManager, creating it on first call."""
    global _config_manager
    if _config_manager is None:
        _config_manager = LLMConfigManager()
    return _config_manager


def get_default_llm_client() -> Optional[BaseLLMClient]:
    """Return the default LLM client as configured in llm_config.yaml."""
    return get_config_manager().get_default_client()


def get_llm_client_for(integration_point: str) -> Optional[BaseLLMClient]:
    """Return the LLM client configured for the named integration point, or None if disabled."""
    return get_config_manager().get_client_for_integration_point(integration_point)
