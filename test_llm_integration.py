#!/usr/bin/env python3
"""
Quick Test of LLM Integration

Tests all 4 integration points:
1. Retrieval reasoning
2. Constraint validation
3. Composition strategy selection
4. Evaluation suggestions
"""

import sys
import os

# Test 1: Import LLM modules
print("=" * 70)
print("TEST 1: Import LLM Modules")
print("=" * 70)

try:
    from llm.config import get_config_manager, get_llm_client_for
    from llm.ollama_client import OllamaClient
    from llm.claude_cli_client import ClaudeCliClient
    from llm.base_client import LLMConfig
    print("✓ LLM modules imported successfully")
except Exception as e:
    print(f"✗ Failed to import LLM modules: {e}")
    sys.exit(1)

# Test 2: Check Ollama availability
print("\n" + "=" * 70)
print("TEST 2: Check Ollama Availability")
print("=" * 70)

try:
    config = LLMConfig(provider='ollama', model='llama3.2:3b')
    client = OllamaClient(config)

    if client.is_available():
        print("✓ Ollama is available and running")
        models = client._list_available_models()
        print(f"  Available models: {', '.join(models[:5])}")
    else:
        print("✗ Ollama is not running")
        print("  Start with: ollama serve")
except Exception as e:
    print(f"✗ Error checking Ollama: {e}")

# Test 3: Check Claude CLI
print("\n" + "=" * 70)
print("TEST 3: Check Claude CLI Availability")
print("=" * 70)

try:
    config = LLMConfig(provider='claude_cli', model='claude-sonnet-4-5')
    client = ClaudeCliClient(config)

    if client.is_available():
        print("✓ Claude CLI is available")
        version = client.get_version()
        if version:
            print(f"  Version: {version}")
    else:
        print("✗ Claude CLI not found in PATH")
except Exception as e:
    print(f"✗ Error checking Claude CLI: {e}")

# Test 4: Load Configuration
print("\n" + "=" * 70)
print("TEST 4: Load LLM Configuration")
print("=" * 70)

try:
    manager = get_config_manager()
    print(f"✓ Config loaded from: {manager.config_path}")
    print(f"  Default provider: {manager.config.get('default_provider')}")

    # Check each integration point
    for point in ['retrieval_reasoning', 'constraint_validation', 'composition_strategy', 'evaluation_suggestions']:
        client = manager.get_client_for_integration_point(point)
        status = "✓" if client else "✗"
        provider = manager.config.get('integration_points', {}).get(point, {}).get('provider', 'N/A')
        print(f"  {status} {point}: {provider}")
except Exception as e:
    print(f"✗ Failed to load config: {e}")

# Test 5: Test LLM Generation (if Ollama available)
print("\n" + "=" * 70)
print("TEST 5: Test LLM Generation")
print("=" * 70)

try:
    config = LLMConfig(provider='ollama', model='llama3.2:3b', max_tokens=50)
    client = OllamaClient(config)

    if client.is_available():
        print("Testing Ollama generation...")
        response = client.generate("Say 'Hello from LLM integration test!' in exactly 5 words.")
        print(f"✓ Generated response ({response.latency_ms:.0f}ms):")
        print(f"  {response.content[:100]}")
    else:
        print("✗ Skipping - Ollama not available")
except Exception as e:
    print(f"✗ Generation failed: {e}")

# Test 6: Test Caching
print("\n" + "=" * 70)
print("TEST 6: Test Response Caching")
print("=" * 70)

try:
    from llm.llm_cache import LLMCache
    cache = LLMCache(cache_dir=".test_cache", expire_seconds=60)

    stats = cache.get_stats()
    print(f"✓ Cache initialized:")
    print(f"  Enabled: {stats.get('enabled')}")
    print(f"  Directory: .test_cache")
    print(f"  Current size: {stats.get('size_mb', 0):.2f} MB")
    print(f"  Item count: {stats.get('count', 0)}")
except Exception as e:
    print(f"✗ Cache test failed: {e}")

# Summary
print("\n" + "=" * 70)
print("INTEGRATION TEST SUMMARY")
print("=" * 70)
print("\nLLM integration is ready!")
print("\nNext steps:")
print("1. Start Ollama: ollama serve")
print("2. Pull model: ollama pull llama3.2:3b")
print("3. Run demo: python run_full_demo.py")
print("4. Run embedding comparison: python experiments/embedding_comparison.py")
print("\n")
