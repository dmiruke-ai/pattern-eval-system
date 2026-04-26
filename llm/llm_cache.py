"""
LLM Response Cache

Disk-based caching for LLM responses to minimize latency and cost.
Uses diskcache for persistent storage with automatic expiry.
"""

import hashlib
import logging
from typing import Optional
from pathlib import Path

try:
    from diskcache import Cache
    DISKCACHE_AVAILABLE = True
except ImportError:
    DISKCACHE_AVAILABLE = False
    logging.warning("diskcache not available - caching disabled")

from llm.base_client import LLMResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMCache:
    """
    Persistent cache for LLM responses.

    Uses disk storage to cache responses across sessions.
    Cache keys are SHA256 hashes of (model, prompt) tuples.
    """

    def __init__(
        self,
        cache_dir: str = ".llm_cache",
        expire_seconds: int = 86400,  # 24 hours
        max_size_mb: int = 500
    ):
        self.cache_dir = cache_dir
        self.expire_seconds = expire_seconds
        self.max_size_mb = max_size_mb

        if DISKCACHE_AVAILABLE:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            self.cache = Cache(
                cache_dir,
                size_limit=max_size_mb * 1024 * 1024,  # Convert to bytes
            )
            logger.info(f"LLM cache initialized at {cache_dir} (max: {max_size_mb}MB)")
        else:
            self.cache = None
            logger.warning("LLM cache disabled - diskcache not available")

    def get_cache_key(self, prompt: str, model: str) -> str:
        """
        Generate cache key from prompt and model.

        Args:
            prompt: Input prompt
            model: Model name

        Returns:
            SHA256 hash as hex string
        """
        key_string = f"{model}::{prompt}"
        return hashlib.sha256(key_string.encode()).hexdigest()

    def get(self, cache_key: str) -> Optional[LLMResponse]:
        """
        Retrieve response from cache.

        Args:
            cache_key: Cache key from get_cache_key()

        Returns:
            LLMResponse if found, None otherwise
        """
        if not DISKCACHE_AVAILABLE or self.cache is None:
            return None

        try:
            cached_data = self.cache.get(cache_key)
            if cached_data:
                logger.debug(f"Cache hit: {cache_key[:16]}...")
                return cached_data
        except Exception as e:
            logger.warning(f"Cache get error: {e}")

        return None

    def set(self, cache_key: str, response: LLMResponse) -> bool:
        """
        Store response in cache.

        Args:
            cache_key: Cache key from get_cache_key()
            response: LLMResponse to cache

        Returns:
            True if stored successfully, False otherwise
        """
        if not DISKCACHE_AVAILABLE or self.cache is None:
            return False

        try:
            self.cache.set(
                cache_key,
                response,
                expire=self.expire_seconds
            )
            logger.debug(f"Cached response: {cache_key[:16]}...")
            return True
        except Exception as e:
            logger.warning(f"Cache set error: {e}")
            return False

    def clear(self) -> bool:
        """
        Clear all cached responses.

        Returns:
            True if cleared successfully, False otherwise
        """
        if not DISKCACHE_AVAILABLE or self.cache is None:
            return False

        try:
            self.cache.clear()
            logger.info("Cache cleared")
            return True
        except Exception as e:
            logger.warning(f"Cache clear error: {e}")
            return False

    def get_stats(self) -> dict:
        """
        Get cache statistics.

        Returns:
            Dict with size, count, hit rate, etc.
        """
        if not DISKCACHE_AVAILABLE or self.cache is None:
            return {
                'enabled': False,
                'size_mb': 0,
                'count': 0
            }

        try:
            volume = self.cache.volume()
            return {
                'enabled': True,
                'size_mb': volume / (1024 * 1024),
                'count': len(self.cache),
                'max_size_mb': self.max_size_mb,
                'expire_seconds': self.expire_seconds
            }
        except Exception as e:
            logger.warning(f"Cache stats error: {e}")
            return {'enabled': True, 'error': str(e)}

    def __repr__(self):
        stats = self.get_stats()
        return f"LLMCache(enabled={stats.get('enabled', False)}, count={stats.get('count', 0)})"
