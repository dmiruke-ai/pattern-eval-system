#!/usr/bin/env python3
"""
Test LLM Integration with Multiple Ollama Models

Compares reasoning quality across different models:
- llama3.2:3b (current)
- mistral:latest
- llama3.1:latest
"""

import sys
import json
import time
from llm.config import LLMConfig
from llm.ollama_client import OllamaClient

# Test prompt
TEST_PROMPT = """Explain how the Circuit Breaker Pattern helps with resilience in distributed systems.

Available Components:
- Circuit Breaker
- Protected Service
- Fallback Handler
- State Machine (Closed/Open/Half-Open)

DO NOT invent components - only reference those listed above.

Provide a concise 2-3 sentence explanation."""

def test_model(model_name):
    """Test a specific Ollama model"""
    print(f"\n{'='*70}")
    print(f"Testing: {model_name}")
    print(f"{'='*70}")

    config = LLMConfig(
        provider='ollama',
        model=model_name,
        max_tokens=200,
        temperature=0.1
    )

    client = OllamaClient(config)

    if not client.is_available():
        print(f"✗ Ollama not running")
        return None

    # Check if model is available
    available_models = client._list_available_models()
    if model_name not in available_models:
        print(f"⚠️  Model {model_name} not available")
        print(f"   Available: {', '.join(available_models[:5])}")
        return None

    print(f"✓ Model available")
    print(f"\nGenerating response...")

    start_time = time.time()
    try:
        response = client.generate(TEST_PROMPT)
        latency = time.time() - start_time

        print(f"\n{'─'*70}")
        print(f"Response ({latency*1000:.0f}ms):")
        print(f"{'─'*70}")
        print(response.content)
        print(f"{'─'*70}")

        return {
            'model': model_name,
            'response': response.content,
            'latency_ms': latency * 1000,
            'tokens_used': response.tokens_used,
            'success': True
        }

    except Exception as e:
        print(f"✗ Error: {e}")
        return {
            'model': model_name,
            'error': str(e),
            'success': False
        }

def main():
    """Run comparison test"""
    print("="*70)
    print("MULTI-MODEL LLM COMPARISON")
    print("="*70)

    models_to_test = [
        'llama3.2:3b',
        'mistral:latest',
        'llama3.1:latest'
    ]

    results = []

    for model in models_to_test:
        result = test_model(model)
        if result:
            results.append(result)

    # Summary
    print(f"\n\n{'='*70}")
    print("COMPARISON SUMMARY")
    print(f"{'='*70}\n")

    successful_results = [r for r in results if r.get('success')]

    if not successful_results:
        print("No successful results to compare")
        return

    print(f"{'Model':<20} {'Latency':<15} {'Tokens':<10} {'Status'}")
    print(f"{'-'*70}")

    for result in results:
        if result.get('success'):
            model = result['model']
            latency = f"{result['latency_ms']:.0f}ms"
            tokens = result.get('tokens_used', 'N/A')
            status = "✓"
        else:
            model = result['model']
            latency = "N/A"
            tokens = "N/A"
            status = f"✗ {result.get('error', 'Unknown error')[:30]}"

        print(f"{model:<20} {latency:<15} {str(tokens):<10} {status}")

    # Response quality comparison
    print(f"\n{'='*70}")
    print("RESPONSE QUALITY ANALYSIS")
    print(f"{'='*70}\n")

    for result in successful_results:
        model = result['model']
        response = result['response']

        # Simple quality metrics
        word_count = len(response.split())
        mentions_components = sum(1 for comp in ['Circuit Breaker', 'Protected Service', 'Fallback Handler', 'State Machine'] if comp in response)

        print(f"{model}:")
        print(f"  Words: {word_count}")
        print(f"  Components mentioned: {mentions_components}/4")
        print(f"  Latency: {result['latency_ms']:.0f}ms")
        print()

    # Save results
    output_file = 'output_model_comparison.json'
    with open(output_file, 'w') as f:
        json.dump({
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'models_tested': len(results),
            'models_successful': len(successful_results),
            'results': results
        }, f, indent=2)

    print(f"Results saved to: {output_file}")

if __name__ == "__main__":
    main()
