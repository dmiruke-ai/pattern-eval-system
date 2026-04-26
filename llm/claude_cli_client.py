"""
Claude Code CLI Client

Client for Claude using the claude CLI command.
Uses subprocess to execute claude commands and parse responses.
"""

import logging
import subprocess
import shutil
from typing import Optional

from llm.base_client import BaseLLMClient, LLMResponse, LLMConfig
from llm.llm_cache import LLMCache

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClaudeCliClient(BaseLLMClient):
    """
    Client for Claude Code CLI.

    Executes claude commands via subprocess:
    `claude --message "your prompt here"`
    """

    def __init__(self, config: LLMConfig):
        super().__init__(config)

        if config.use_cache:
            self.cache = LLMCache()
        else:
            self.cache = None

        # Check if claude is available
        if not self.is_available():
            logger.warning("claude CLI not found in PATH")

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate response from Claude via CLI.

        Args:
            prompt: Input prompt
            **kwargs: Additional parameters (ignored for CLI)

        Returns:
            LLMResponse with content and metadata
        """
        if not self.is_available():
            raise RuntimeError("claude CLI not found. Install Claude Code CLI.")

        # Measure latency
        with self._measure_latency() as timer:
            try:
                # Call claude CLI
                result = subprocess.run(
                    ['claude', '--message', prompt],
                    capture_output=True,
                    text=True,
                    timeout=self.config.timeout
                )

                if result.returncode != 0:
                    error_msg = result.stderr or "Unknown error"
                    logger.error(f"Claude CLI error: {error_msg}")
                    raise RuntimeError(f"Claude CLI failed: {error_msg}")

                # Extract content from stdout
                content = result.stdout.strip()

                return LLMResponse(
                    content=content,
                    model=self.config.model,
                    tokens_used=None,  # CLI doesn't provide token count
                    latency_ms=timer.latency_ms,
                    cached=False,
                    metadata={
                        'provider': 'claude_cli',
                        'returncode': result.returncode
                    }
                )

            except subprocess.TimeoutExpired:
                logger.error(f"Claude CLI timeout after {self.config.timeout}s")
                raise RuntimeError(f"Claude CLI timeout ({self.config.timeout}s)")

            except Exception as e:
                logger.error(f"Claude CLI generation failed: {e}")
                raise

    def is_available(self) -> bool:
        """
        Check if claude CLI is available.

        Returns:
            True if claude command exists, False otherwise
        """
        # Check if 'claude' is in PATH
        return shutil.which('claude') is not None

    def get_version(self) -> Optional[str]:
        """
        Get Claude CLI version.

        Returns:
            Version string or None if unavailable
        """
        if not self.is_available():
            return None

        try:
            result = subprocess.run(
                ['claude', '--version'],
                capture_output=True,
                text=True,
                timeout=5
            )

            if result.returncode == 0:
                return result.stdout.strip()
            else:
                return None

        except Exception as e:
            logger.debug(f"Failed to get Claude CLI version: {e}")
            return None
