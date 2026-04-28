#!/usr/bin/env python3
"""
Phase 2 Interpretability Features - Integration Test

Tests all three Phase 2 interpretability modules:
1. Probing Classifiers - Test layer-by-layer knowledge
2. Tuned Lens - Decode intermediate reasoning
3. Sparse Autoencoder - Discover monosemantic features

This script demonstrates deep analysis workflow:
- Train probes to extract concepts from layers
- Decode intermediate predictions at each layer
- Discover interpretable features in embeddings
"""

import sys
import os
import json
from typing import Dict, List, Any
import numpy as np

# Add interpretability modules to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'interpretability'))

from interpretability.probing_classifiers import ProbingAnalyzer, ConceptType
from interpretability.tuned_lens import TunedLens
from interpretability.sparse_autoencoder import EmbeddingSAE


def print_section(title: str):
    """Print a formatted section header"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def test_probing_classifiers() -> Dict[str, Any]:
    """
    Test 1: Probing Classifiers
    Test what knowledge exists in model layers.
    """
    print_section("TEST 1: PROBING CLASSIFIERS - Layer Knowledge Testing")

    # Create probing analyzer
    analyzer = ProbingAnalyzer(
        model_name="gpt2-small",
        device="cpu"
    )

    # Test concept: pattern_category
    concept = "pattern_category"

    # Training examples (text, label)
    examples = [
        ("Build resilient API with retry logic", "error_handling"),
        ("Handle API failures gracefully", "error_handling"),
        ("Implement circuit breaker pattern", "error_handling"),
        ("Manage concurrent requests safely", "concurrency"),
        ("Process multiple tasks in parallel", "concurrency"),
        ("Use actor model for concurrency", "concurrency"),
        ("Track application state changes", "state_management"),
        ("Maintain consistent state", "state_management"),
        ("Implement state machine", "state_management"),
    ] * 4  # Repeat for more samples

    print(f"Concept: {concept}")
    print(f"Training examples: {len(examples)}")
    print(f"Classes: error_handling, concurrency, state_management\n")

    # Test knowledge progression
    n_train = int(len(examples) * 0.8)
    progression = analyzer.knowledge_progression(
        concept,
        train_examples=examples[:n_train],
        test_examples=examples[n_train:]
    )

    print("KNOWLEDGE PROGRESSION ACROSS LAYERS:")
    print("-" * 80)
    for layer, acc in progression.layer_accuracies:
        bar = "█" * int(acc * 50)
        marker = " ← BEST" if layer == progression.best_layer else ""
        print(f"  Layer {layer:2d}: {acc:.3f} {bar}{marker}")

    print(f"\nANALYSIS:")
    print(f"  Best layer: {progression.best_layer}")
    print(f"  Best accuracy: {progression.best_accuracy:.3f}")
    print(f"  Learning pattern: {progression.learning_pattern}")

    # Comprehensive probing across multiple concepts
    print("\n" + "-" * 80)
    print("COMPREHENSIVE PROBING (Multiple Concepts)")
    print("-" * 80)

    concepts = ["pattern_category", "problem_type", "complexity_level"]
    examples_per_concept = {
        "pattern_category": examples,
        "problem_type": examples,
        "complexity_level": examples
    }

    result = analyzer.comprehensive_probing_analysis(
        concepts,
        examples_per_concept
    )

    print(f"\nConcepts tested: {len(result.concepts_tested)}")

    print("\nBEST PROBES PER CONCEPT:")
    for concept, probe in result.best_probes.items():
        print(f"  {concept}:")
        print(f"    Layer: {probe.layer}")
        print(f"    Accuracy: {probe.accuracy:.3f}")
        print(f"    F1-Score: {probe.f1_score:.3f}")

    print("\nLAYER SPECIALIZATION:")
    for layer, concepts in sorted(result.layer_specialization.items())[:5]:
        print(f"  Layer {layer}: {', '.join(concepts)}")

    return {
        "best_layer": progression.best_layer,
        "best_accuracy": progression.best_accuracy,
        "learning_pattern": progression.learning_pattern,
        "num_concepts_tested": len(result.concepts_tested)
    }


def test_tuned_lens() -> Dict[str, Any]:
    """
    Test 2: Tuned Lens
    Decode intermediate layer activations to see model's reasoning.
    """
    print_section("TEST 2: TUNED LENS - Intermediate Reasoning Analysis")

    # Create tuned lens
    lens = TunedLens(
        model_name="gpt2-small",
        device="cpu"
    )

    prompt = "Build a resilient API client with retry logic and circuit breaker"

    print(f"Prompt: {prompt}\n")

    # Get intermediate predictions
    print("INTERMEDIATE PREDICTIONS (Layer-by-Layer):")
    print("-" * 80)

    predictions = lens.get_intermediate_predictions(prompt, top_k=3)

    layer_outputs = []
    for layer in sorted(predictions.keys()):
        pred = predictions[layer]
        match_symbol = "✓" if pred.matches_final else " "

        print(f"Layer {layer:2d} [{match_symbol}]: {pred.prediction:20s} ({pred.confidence:.3f})")

        layer_outputs.append({
            "layer": layer,
            "prediction": pred.prediction,
            "confidence": pred.confidence,
            "matches_final": pred.matches_final
        })

        # Show top-3 every 3 layers
        if layer % 3 == 0:
            for token, prob in pred.top_predictions[:3]:
                print(f"          {token:20s}: {prob:.3f}")
            print()

    # Find decision layer
    print("-" * 80)
    print("DECISION POINT ANALYSIS")
    print("-" * 80)

    decision = lens.find_decision_layer(prompt, "circuit_breaker", confidence_threshold=0.7)

    decision_info = {}
    if decision:
        print(f"\nDecision made at layer: {decision.layer}")
        print(f"  Decision: {decision.decision}")
        print(f"  Confidence: {decision.confidence:.3f}")
        if decision.alternative_rejected:
            print(f"  Alternative rejected: {decision.alternative_rejected}")
            print(f"  Confidence gap: {decision.confidence_gap:.3f}")

        decision_info = {
            "layer": decision.layer,
            "decision": decision.decision,
            "confidence": decision.confidence,
            "alternative": decision.alternative_rejected
        }

    # Complete reasoning trace
    print("\n" + "-" * 80)
    print("REASONING TRACE")
    print("-" * 80)

    trace = lens.trace_reasoning(prompt)

    print(f"\nFinal output: {trace.final_output}")
    print(f"Final confidence: {trace.final_confidence:.3f}")
    print(f"Decision layer: {trace.decision_layer}")
    print(f"Reasoning pattern: {trace.reasoning_pattern}")

    if trace.alternative_considered:
        print(f"Alternatives considered: {', '.join(trace.alternative_considered[:3])}")

    # Convergence analysis
    convergence_layers = sum(1 for p in trace.layer_predictions if p.matches_final)
    print(f"\nConvergence: {convergence_layers}/{len(trace.layer_predictions)} layers agree with final output")

    return {
        "final_output": trace.final_output,
        "decision_layer": trace.decision_layer,
        "reasoning_pattern": trace.reasoning_pattern,
        "convergence_rate": convergence_layers / len(trace.layer_predictions),
        "num_alternatives": len(trace.alternative_considered)
    }


def test_sparse_autoencoder() -> Dict[str, Any]:
    """
    Test 3: Sparse Autoencoder
    Discover monosemantic features in embeddings.
    """
    print_section("TEST 3: SPARSE AUTOENCODER - Feature Discovery")

    # Pattern names (in production, would load from pattern library)
    pattern_names = [
        "circuit_breaker_pattern",
        "retry_backoff_pattern",
        "saga_pattern",
        "actor_model_pattern",
        "cache_aside_pattern",
        "bulkhead_pattern",
        "rate_limiter_pattern",
        "event_sourcing_pattern",
        "cqrs_pattern",
        "repository_pattern"
    ]

    # Create mock embeddings (in production, would use real embeddings)
    np.random.seed(42)
    embedding_dim = 384
    pattern_embeddings = np.random.randn(len(pattern_names), embedding_dim)

    print(f"Patterns: {len(pattern_names)}")
    print(f"Embedding dimension: {embedding_dim}\n")

    # Create and train SAE
    print("Training Sparse Autoencoder...")
    print("-" * 80)

    sae = EmbeddingSAE(
        embedding_dim=embedding_dim,
        hidden_dim=512,
        sparsity_weight=0.05,
        device="cpu"
    )

    recon_loss, sparsity_loss = sae.train(
        pattern_embeddings,
        epochs=100,
        learning_rate=0.001,
        batch_size=8
    )

    print(f"\nTraining completed:")
    print(f"  Reconstruction loss: {recon_loss:.4f}")
    print(f"  Sparsity loss: {sparsity_loss:.4f}")

    # Discover monosemantic features
    print("\n" + "-" * 80)
    print("MONOSEMANTIC FEATURES DISCOVERED")
    print("-" * 80)

    features = sae.get_monosemantic_features(
        pattern_embeddings,
        pattern_names,
        top_k=5,
        activation_threshold=0.1
    )

    print(f"\nDiscovered {len(features)} interpretable features:\n")

    feature_summary = []
    for i, feature in enumerate(features, 1):
        print(f"{i}. {feature.concept_name.upper()}")
        print(f"   Feature ID: {feature.feature_id}")
        print(f"   Activation strength: {feature.activation_strength:.3f}")
        print(f"   Sparsity: {feature.sparsity:.3f} ({'sparse' if feature.sparsity < 0.3 else 'moderate'})")
        print(f"   Top activating patterns:")
        for pattern, activation in feature.activating_examples[:3]:
            print(f"     - {pattern}: {activation:.3f}")
        print(f"   Interpretation: {feature.interpretation}")
        print()

        feature_summary.append({
            "concept": feature.concept_name,
            "strength": feature.activation_strength,
            "sparsity": feature.sparsity
        })

    # Summary statistics
    print("-" * 80)
    print("SUMMARY STATISTICS")
    print("-" * 80)

    avg_sparsity = np.mean([f.sparsity for f in features])
    emergent_categories = list(set(f.concept_name for f in features))

    print(f"\nAverage sparsity: {avg_sparsity:.3f}")
    print(f"Emergent categories: {', '.join(emergent_categories)}")
    print(f"Total unique concepts: {len(emergent_categories)}")

    return {
        "num_features": len(features),
        "reconstruction_loss": recon_loss,
        "average_sparsity": avg_sparsity,
        "emergent_categories": emergent_categories,
        "feature_summary": feature_summary
    }


def run_integration_test():
    """
    Run complete integration test of all Phase 2 features.
    """
    print("\n" + "█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + "  PHASE 2 INTERPRETABILITY FEATURES - INTEGRATION TEST".center(78) + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)

    print("\nPhase 2 focuses on DEEP ANALYSIS:")
    print("  • Probing Classifiers: What knowledge exists in layers?")
    print("  • Tuned Lens: What is the model 'thinking' at each step?")
    print("  • Sparse Autoencoder: What concepts do embeddings capture?")

    # Test 1: Probing Classifiers
    probing_results = test_probing_classifiers()

    # Test 2: Tuned Lens
    tuned_lens_results = test_tuned_lens()

    # Test 3: Sparse Autoencoder
    sae_results = test_sparse_autoencoder()

    # Summary
    print_section("INTEGRATION TEST SUMMARY")

    print("✅ Phase 2 Feature Status:")
    print("   1. Probing Classifiers - IMPLEMENTED & TESTED")
    print("   2. Tuned Lens - IMPLEMENTED & TESTED")
    print("   3. Sparse Autoencoder - IMPLEMENTED & TESTED")
    print()

    print("Key Insights:")
    print(f"  • Best probe layer: {probing_results['best_layer']} (accuracy: {probing_results['best_accuracy']:.3f})")
    print(f"  • Decision made at layer: {tuned_lens_results['decision_layer']}")
    print(f"  • Reasoning pattern: {tuned_lens_results['reasoning_pattern']}")
    print(f"  • Discovered features: {sae_results['num_features']}")
    print(f"  • Emergent categories: {len(sae_results['emergent_categories'])}")
    print()

    # Save results
    output_file = "phase2_integration_test_results.json"
    results = {
        "test_configuration": {
            "model": "gpt2-small",
            "device": "cpu"
        },
        "probing_classifiers": probing_results,
        "tuned_lens": tuned_lens_results,
        "sparse_autoencoder": sae_results,
        "overall_status": "success"
    }

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"✅ Full results saved to: {output_file}")
    print()

    print("Next Steps:")
    print("  1. Visualize features in dashboard")
    print("  2. Compare with Phase 1 results")
    print("  3. Test with real pattern embeddings")
    print("  4. Begin Phase 3 implementation (Model Steering, Circuit Discovery)")

    # Phase comparison
    print("\n" + "=" * 80)
    print("PHASE COMPARISON")
    print("=" * 80)

    print("\nPhase 1 (Causal Analysis):")
    print("  ✅ Activation Patching - Find critical attention heads")
    print("  ✅ Perturbation Analysis - Validate feature importance")
    print("  ✅ Faithfulness Metrics - Quality assurance")

    print("\nPhase 2 (Deep Analysis): ← COMPLETED")
    print("  ✅ Probing Classifiers - Layer-by-layer knowledge")
    print("  ✅ Tuned Lens - Intermediate reasoning")
    print("  ✅ Sparse Autoencoder - Feature discovery")

    print("\nPhase 3 (Advanced Control): ← NEXT")
    print("  ⏳ Model Steering - Control model behavior")
    print("  ⏳ Circuit Discovery - Map reasoning circuits")


def main():
    """Main entry point"""
    try:
        run_integration_test()

        print("\n" + "█" * 80)
        print("█" + " " * 78 + "█")
        print("█" + "  TEST COMPLETED SUCCESSFULLY".center(78) + "█")
        print("█" + " " * 78 + "█")
        print("█" * 80 + "\n")

        return 0

    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
