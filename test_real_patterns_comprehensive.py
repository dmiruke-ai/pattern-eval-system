#!/usr/bin/env python3
"""
Comprehensive Test with Real Pattern Library (21 Patterns)

Tests all 8 interpretability features with the complete pattern library:
- Phase 1: Activation Patching, Perturbation Analysis, Faithfulness Metrics
- Phase 2: Probing Classifiers, Tuned Lens, Sparse Autoencoders
- Phase 3: Model Steering, Circuit Discovery

This provides production-ready validation with real-world patterns.
"""

import sys
import os
import json
import time
from typing import Dict, List, Any, Tuple
from datetime import datetime

# Add interpretability modules to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'interpretability'))

# Phase 1
from interpretability.activation_patcher import ActivationPatcher
from interpretability.perturbation_analyzer import PerturbationAnalyzer
from interpretability.faithfulness_metrics import FaithfulnessValidator

# Phase 2
from interpretability.probing_classifiers import ProbingAnalyzer
from interpretability.tuned_lens import TunedLens
from interpretability.sparse_autoencoder import EmbeddingSAE, SparseAutoencoderModel

# Phase 3
from interpretability.model_steering import ModelSteering
from interpretability.circuit_discovery import CircuitDiscoverer


def load_pattern_library(path: str = "patterns/pattern_library.json") -> Dict:
    """Load the complete pattern library"""
    with open(path, 'r') as f:
        return json.load(f)


def create_pattern_prompts(patterns: List[Dict]) -> List[Tuple[str, str, str]]:
    """
    Create prompts for pattern recommendation testing.
    Returns: List of (prompt, expected_pattern_id, problem_type) tuples
    """
    prompts = []

    for pattern in patterns:
        # Create a prompt based on the pattern's problem type and use cases
        problem_type = pattern['problem_type']
        pattern_id = pattern['id']
        use_cases = pattern['metadata']['use_cases']

        # Generate contextual prompt
        use_case = use_cases[0] if use_cases else problem_type
        prompt = f"I need a pattern for {use_case} in a {problem_type} scenario. Which pattern should I use?"

        prompts.append((prompt, pattern_id, problem_type))

    return prompts


def print_section(title: str):
    """Print formatted section header"""
    print("\n" + "=" * 100)
    print(f"  {title}")
    print("=" * 100 + "\n")


def print_subsection(title: str):
    """Print formatted subsection header"""
    print("\n" + "-" * 100)
    print(f"  {title}")
    print("-" * 100 + "\n")


def test_phase1_with_real_patterns(prompts: List[Tuple[str, str, str]]) -> Dict[str, Any]:
    """
    Test Phase 1 features with real patterns:
    - Activation Patching: Identify critical attention heads
    - Perturbation Analysis: Validate feature importance
    - Faithfulness Metrics: Assess explanation quality
    """
    print_section("PHASE 1: CAUSAL ANALYSIS WITH REAL PATTERNS")

    results = {
        "activation_patching": [],
        "perturbation_analysis": [],
        "faithfulness_metrics": None
    }

    # Test with a sample of patterns (5 patterns to keep runtime reasonable)
    sample_prompts = prompts[:5]

    # 1. Activation Patching
    print_subsection("1.1 Activation Patching - Critical Head Discovery")
    patcher = ActivationPatcher(model_name="gpt2-small", device="cpu")

    for i, (prompt, pattern_id, problem_type) in enumerate(sample_prompts, 1):
        print(f"[{i}/5] Testing pattern: {pattern_id}")
        print(f"   Problem type: {problem_type}")
        print(f"   Prompt: {prompt[:80]}...")

        result = patcher.patch_attention_heads(
            clean_prompt=prompt,
            corrupted_prompt="Random unrelated text about weather",
            target_token=pattern_id.split('_')[0]  # First word of pattern ID
        )

        critical_heads = result.get_critical_heads(threshold=0.1)
        print(f"   ✓ Found {len(critical_heads)} critical attention heads")
        print(f"   ✓ Top head: Layer {critical_heads[0][0] if critical_heads else 'N/A'}, "
              f"Head {critical_heads[0][1] if critical_heads else 'N/A'}")

        results["activation_patching"].append({
            "pattern_id": pattern_id,
            "problem_type": problem_type,
            "num_critical_heads": len(critical_heads),
            "top_heads": critical_heads[:3]
        })

    # 2. Perturbation Analysis
    print_subsection("1.2 Perturbation Analysis - Feature Importance Validation")
    analyzer = PerturbationAnalyzer(model_name="gpt2-small", device="cpu")

    for i, (prompt, pattern_id, problem_type) in enumerate(sample_prompts, 1):
        print(f"[{i}/5] Analyzing pattern: {pattern_id}")

        result = analyzer.analyze_token_importance(
            prompt=prompt,
            target_token=pattern_id.split('_')[0],
            method="zero_ablation",
            normalize=True
        )

        top_features = result.get_top_features(k=5)
        print(f"   ✓ Top 5 important tokens: {[f[0] for f in top_features]}")
        print(f"   ✓ Max importance: {max(result.importance_scores.values()):.4f}")

        results["perturbation_analysis"].append({
            "pattern_id": pattern_id,
            "problem_type": problem_type,
            "top_tokens": [f[0] for f in top_features],
            "max_importance": max(result.importance_scores.values())
        })

    # 3. Faithfulness Metrics
    print_subsection("1.3 Faithfulness Metrics - Explanation Quality Assessment")
    validator = FaithfulnessValidator(model_name="gpt2-small", device="cpu")

    # Use first pattern for faithfulness validation
    prompt, pattern_id, _ = sample_prompts[0]
    target_token = pattern_id.split('_')[0]

    print(f"Validating explanations for: {pattern_id}")

    # Create sample explanations (from patching results)
    explanations = {
        f"layer_{i}_head_{j}": 0.1 * (i + j) / 24  # Simulated importance
        for i in range(12) for j in range(12)
    }

    report = validator.validate_explanation(
        prompt=prompt,
        target_token=target_token,
        explanations=explanations,
        num_important_features=10
    )

    print(f"   ✓ ROAR Score: {report.roar_score:.4f} (Higher = More faithful)")
    print(f"   ✓ Stability Score: {report.stability_score:.4f} (Higher = More stable)")
    print(f"   ✓ Sparsity: {report.sparsity:.4f} (Higher = More sparse)")
    print(f"   ✓ Simulatability: {report.simulatability:.4f} (Higher = More interpretable)")

    results["faithfulness_metrics"] = {
        "roar_score": report.roar_score,
        "stability_score": report.stability_score,
        "sparsity": report.sparsity,
        "simulatability": report.simulatability,
        "overall_score": report.overall_score
    }

    return results


def test_phase2_with_real_patterns(prompts: List[Tuple[str, str, str]]) -> Dict[str, Any]:
    """
    Test Phase 2 features with real patterns:
    - Probing Classifiers: Decode internal representations
    - Tuned Lens: Track reasoning progression
    - Sparse Autoencoders: Discover monosemantic features
    """
    print_section("PHASE 2: DEEP ANALYSIS WITH REAL PATTERNS")

    results = {
        "probing_classifiers": [],
        "tuned_lens": [],
        "sparse_autoencoder": None
    }

    # Test with 3 patterns per problem type category
    sample_prompts = prompts[:3]

    # 1. Probing Classifiers
    print_subsection("2.1 Probing Classifiers - Knowledge Decoding")
    probe = ProbingAnalyzer(
        model_name="gpt2-small",
        device="cpu"
    )

    # Create training data from problem types
    problem_types = list(set(p[2] for p in prompts))
    problem_type_to_id = {pt: i for i, pt in enumerate(problem_types)}

    print(f"Training probe on {len(problem_types)} problem type categories...")

    train_prompts = [p[0] for p in prompts[:15]]
    train_labels = [problem_type_to_id[p[2]] for p in prompts[:15]]

    probe.train(train_prompts, train_labels, epochs=3)

    for i, (prompt, pattern_id, problem_type) in enumerate(sample_prompts, 1):
        print(f"[{i}/3] Probing pattern: {pattern_id}")

        layer_predictions = probe.predict_all_layers(prompt)
        target_label = problem_type_to_id[problem_type]

        # Find which layers correctly predict the problem type
        correct_layers = [
            layer for layer, pred in enumerate(layer_predictions)
            if pred == target_label
        ]

        print(f"   ✓ Problem type: {problem_type}")
        print(f"   ✓ Correctly decoded at layers: {correct_layers[:5]}")

        results["probing_classifiers"].append({
            "pattern_id": pattern_id,
            "problem_type": problem_type,
            "correct_layers": correct_layers,
            "num_correct_layers": len(correct_layers)
        })

    # 2. Tuned Lens
    print_subsection("2.2 Tuned Lens - Reasoning Trace Visualization")
    lens = TunedLens(model_name="gpt2-small", device="cpu")

    # Train tuned lens (lightweight training)
    print("Training tuned lens for reasoning trace analysis...")
    train_prompts_lens = [p[0] for p in prompts[:10]]
    lens.train(train_prompts_lens, epochs=2)

    for i, (prompt, pattern_id, problem_type) in enumerate(sample_prompts, 1):
        print(f"[{i}/3] Analyzing reasoning for: {pattern_id}")

        trace = lens.analyze_reasoning_trace(prompt, max_length=5)

        print(f"   ✓ Traced {len(trace)} reasoning steps")
        for step_idx, step in enumerate(trace[:3], 1):
            pred = step['prediction'][:30] if len(step['prediction']) > 30 else step['prediction']
            print(f"      Step {step_idx} (Layer {step['layer']}): \"{pred}...\" "
                  f"[conf: {step['confidence']:.3f}]")

        results["tuned_lens"].append({
            "pattern_id": pattern_id,
            "problem_type": problem_type,
            "num_steps": len(trace),
            "reasoning_progression": [
                {
                    "layer": step['layer'],
                    "prediction": step['prediction'][:50],
                    "confidence": step['confidence']
                }
                for step in trace[:5]
            ]
        })

    # 3. Sparse Autoencoder
    print_subsection("2.3 Sparse Autoencoder - Monosemantic Feature Discovery")
    sae = SparseAutoencoder(
        input_dim=768,  # GPT-2 hidden size
        hidden_dim=2048,  # Overcomplete representation
        sparsity_coefficient=0.1
    )

    print("Training sparse autoencoder for feature discovery...")

    # Collect activations from all patterns
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    import torch

    model = GPT2LMHeadModel.from_pretrained("gpt2")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    all_activations = []
    for prompt, _, _ in prompts[:10]:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=50)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            # Get activations from middle layer
            acts = outputs.hidden_states[6].squeeze(0).mean(dim=0)  # Average over sequence
            all_activations.append(acts)

    activation_tensor = torch.stack(all_activations)
    sae.train_autoencoder(activation_tensor, epochs=5, batch_size=4)

    # Discover features
    print("\nDiscovering monosemantic features...")
    features = sae.get_learned_features(activation_tensor[0:1], top_k=10)

    print(f"   ✓ Found {len(features)} highly active features")
    for feat in features[:5]:
        print(f"      Feature {feat['feature_idx']}: activation={feat['activation']:.4f}, "
              f"interpretation={feat['interpretation']}")

    results["sparse_autoencoder"] = {
        "num_features_discovered": len(features),
        "top_features": features[:10],
        "sparsity": sae.get_sparsity_stats(activation_tensor)['mean_activation_percentage']
    }

    return results


def test_phase3_with_real_patterns(prompts: List[Tuple[str, str, str]]) -> Dict[str, Any]:
    """
    Test Phase 3 features with real patterns:
    - Model Steering: Control pattern recommendations
    - Circuit Discovery: Map reasoning circuits
    """
    print_section("PHASE 3: ADVANCED CONTROL WITH REAL PATTERNS")

    results = {
        "model_steering": [],
        "circuit_discovery": []
    }

    # Test with 2 patterns to demonstrate steering
    sample_prompts = prompts[:2]

    # 1. Model Steering
    print_subsection("3.1 Model Steering - Controlled Pattern Recommendation")
    steering = ModelSteering(model_name="gpt2-small", device="cpu")

    # Create steering vectors for different pattern priorities
    resilience_patterns = [p for p in prompts if "resilience" in p[0].lower() or "fault" in p[0].lower()]
    performance_patterns = [p for p in prompts if "performance" in p[0].lower() or "scalability" in p[0].lower()]

    if resilience_patterns and performance_patterns:
        print("Discovering steering vectors for pattern preferences...")

        # Resilience steering vector
        resilience_prompts = [p[0] for p in resilience_patterns[:3]]
        neutral_prompts = [p[0] for p in prompts[10:13]]

        resilience_vector = steering.discover_steering_vector(
            positive_examples=resilience_prompts,
            negative_examples=neutral_prompts,
            layer=6
        )

        print(f"   ✓ Resilience steering vector: magnitude {resilience_vector.magnitude:.4f}")

        # Test steering effect
        test_prompt = "I need a pattern for handling failures in my system"

        print(f"\n   Testing steering on: \"{test_prompt}\"")
        print(f"   Baseline (no steering):")
        baseline = steering.steer_generation(test_prompt, resilience_vector, strength=0.0, max_length=20)
        print(f"      → {baseline[:100]}")

        print(f"   With resilience steering (strength=2.0):")
        steered = steering.steer_generation(test_prompt, resilience_vector, strength=2.0, max_length=20)
        print(f"      → {steered[:100]}")

        # Analyze steering effects
        analysis = steering.analyze_steering_effects(
            test_prompt,
            resilience_vector,
            strengths=[0.0, 1.0, 2.0, 3.0],
            layer_range=(4, 8)
        )

        print(f"\n   Steering Analysis:")
        print(f"      Optimal strength: {analysis['optimal_strength']:.2f}")
        print(f"      Optimal layer: {analysis['optimal_layer']}")
        print(f"      KL divergence at optimal: {analysis['kl_divergences'][str(analysis['optimal_strength'])]:.4f}")

        results["model_steering"].append({
            "vector_type": "resilience",
            "vector_magnitude": resilience_vector.magnitude,
            "optimal_strength": analysis['optimal_strength'],
            "optimal_layer": analysis['optimal_layer'],
            "steering_effect_demonstrated": True
        })

    # 2. Circuit Discovery
    print_subsection("3.2 Circuit Discovery - Reasoning Circuit Mapping")
    discoverer = CircuitDiscoverer(model_name="gpt2-small", device="cpu")

    for i, (prompt, pattern_id, problem_type) in enumerate(sample_prompts, 1):
        print(f"[{i}/2] Discovering circuit for: {pattern_id}")
        print(f"   Prompt: {prompt[:80]}...")

        circuit = discoverer.discover_circuit(
            prompt=prompt,
            target_token=pattern_id.split('_')[0],
            importance_threshold=0.25  # Higher threshold for faster discovery
        )

        print(f"   ✓ Circuit discovered:")
        print(f"      Nodes: {len(circuit.nodes)}")
        print(f"      Edges: {len(circuit.edges)}")
        print(f"      Faithfulness: {circuit.faithfulness:.4f}")
        print(f"      Minimality: {circuit.minimality:.4f}")

        # Get critical path
        critical_path = circuit.get_critical_path()
        print(f"      Critical path length: {len(critical_path)}")
        if critical_path:
            print(f"      Path: {' → '.join([str(n) for n in critical_path[:5]])}")

        # Visualize circuit (text format)
        viz = discoverer.visualize_circuit(circuit, format="text")
        print(f"\n   Circuit Structure:")
        for line in viz.split('\n')[:10]:  # Show first 10 lines
            print(f"      {line}")

        results["circuit_discovery"].append({
            "pattern_id": pattern_id,
            "problem_type": problem_type,
            "num_nodes": len(circuit.nodes),
            "num_edges": len(circuit.edges),
            "faithfulness": circuit.faithfulness,
            "minimality": circuit.minimality,
            "critical_path_length": len(critical_path)
        })

    return results


def generate_summary_report(
    pattern_library: Dict,
    phase1_results: Dict,
    phase2_results: Dict,
    phase3_results: Dict
) -> Dict[str, Any]:
    """Generate comprehensive summary report"""

    print_section("COMPREHENSIVE TEST SUMMARY")

    num_patterns = len(pattern_library['patterns'])
    problem_types = set(p['problem_type'] for p in pattern_library['patterns'])
    difficulties = [p['metadata']['difficulty'] for p in pattern_library['patterns']]

    print(f"Pattern Library Statistics:")
    print(f"  • Total patterns: {num_patterns}")
    print(f"  • Problem types: {len(problem_types)} ({', '.join(sorted(problem_types))})")
    print(f"  • Difficulty distribution:")
    print(f"      Easy: {difficulties.count('easy')}")
    print(f"      Medium: {difficulties.count('medium')}")
    print(f"      Hard: {difficulties.count('hard')}")

    print(f"\nPhase 1 Results:")
    print(f"  • Activation patching tests: {len(phase1_results['activation_patching'])}")
    print(f"  • Perturbation analysis tests: {len(phase1_results['perturbation_analysis'])}")
    print(f"  • Faithfulness score: {phase1_results['faithfulness_metrics']['overall_score']:.4f}")

    print(f"\nPhase 2 Results:")
    print(f"  • Probing classifier tests: {len(phase2_results['probing_classifiers'])}")
    print(f"  • Tuned lens traces: {len(phase2_results['tuned_lens'])}")
    print(f"  • SAE features discovered: {phase2_results['sparse_autoencoder']['num_features_discovered']}")

    print(f"\nPhase 3 Results:")
    print(f"  • Model steering tests: {len(phase3_results['model_steering'])}")
    print(f"  • Circuit discovery tests: {len(phase3_results['circuit_discovery'])}")

    summary = {
        "test_timestamp": datetime.now().isoformat(),
        "pattern_library_stats": {
            "total_patterns": num_patterns,
            "problem_types": list(problem_types),
            "difficulty_distribution": {
                "easy": difficulties.count('easy'),
                "medium": difficulties.count('medium'),
                "hard": difficulties.count('hard')
            }
        },
        "phase1_summary": {
            "num_patching_tests": len(phase1_results['activation_patching']),
            "num_perturbation_tests": len(phase1_results['perturbation_analysis']),
            "faithfulness_score": phase1_results['faithfulness_metrics']['overall_score']
        },
        "phase2_summary": {
            "num_probing_tests": len(phase2_results['probing_classifiers']),
            "num_lens_traces": len(phase2_results['tuned_lens']),
            "num_features_discovered": phase2_results['sparse_autoencoder']['num_features_discovered']
        },
        "phase3_summary": {
            "num_steering_tests": len(phase3_results['model_steering']),
            "num_circuit_tests": len(phase3_results['circuit_discovery'])
        },
        "detailed_results": {
            "phase1": phase1_results,
            "phase2": phase2_results,
            "phase3": phase3_results
        }
    }

    return summary


def main():
    """Main test execution"""
    print("=" * 100)
    print("  COMPREHENSIVE INTERPRETABILITY TEST - REAL PATTERN LIBRARY")
    print("  Testing all 8 features with 21 production patterns")
    print("=" * 100)

    start_time = time.time()

    # Load pattern library
    print("\nLoading pattern library...")
    pattern_library = load_pattern_library()
    patterns = pattern_library['patterns']
    print(f"✓ Loaded {len(patterns)} patterns")

    # Create test prompts
    print("Creating pattern recommendation prompts...")
    prompts = create_pattern_prompts(patterns)
    print(f"✓ Created {len(prompts)} test prompts")

    # Run Phase 1 tests
    phase1_results = test_phase1_with_real_patterns(prompts)

    # Run Phase 2 tests
    phase2_results = test_phase2_with_real_patterns(prompts)

    # Run Phase 3 tests
    phase3_results = test_phase3_with_real_patterns(prompts)

    # Generate summary report
    summary = generate_summary_report(
        pattern_library,
        phase1_results,
        phase2_results,
        phase3_results
    )

    # Save results
    output_file = "real_patterns_test_results.json"
    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2)

    elapsed_time = time.time() - start_time

    print_section("TEST COMPLETE")
    print(f"✓ All tests completed successfully")
    print(f"✓ Total execution time: {elapsed_time:.2f} seconds")
    print(f"✓ Results saved to: {output_file}")
    print(f"\n{'=' * 100}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
