"""
LLM Integration Package

Provides unified interface for multiple LLM providers:
- Ollama (local models: llama3.2:3b, mistral, etc.)
- Claude Code CLI (subprocess integration)
- OpenAI GPT models (API integration)
- HuggingFace local (TransformerLens HookedTransformer — exposes model internals
  for mechanistic interpretability: activation patching, logit lens, probing)

Core components:
- BaseLLMClient: Abstract interface for all providers
- OllamaClient: Local Ollama models
- ClaudeCliClient: Claude via CLI
- OpenAIClient: OpenAI API (requires API key)
- HFLocalClient: HuggingFace model via TransformerLens (interpretability research)
- LLMCache: Disk-based response caching
- PromptTemplates: Centralized prompt templates
"""

from llm.base_client import BaseLLMClient, LLMResponse, LLMConfig
from llm.llm_cache import LLMCache
from llm.ollama_client import OllamaClient
from llm.claude_cli_client import ClaudeCliClient
from llm.openai_client import OpenAIClient
from llm.hf_local_client import HFLocalClient
from llm.prompt_templates import PromptTemplates

__all__ = [
    'BaseLLMClient',
    'LLMResponse',
    'LLMConfig',
    'LLMCache',
    'OllamaClient',
    'ClaudeCliClient',
    'OpenAIClient',
    'HFLocalClient',
    'PromptTemplates',
]
