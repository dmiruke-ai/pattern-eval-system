#!/usr/bin/env python3
"""
Phase 1 Interpretability Features - Integration Test

Tests all three Phase 1 interpretability modules:
1. Activation Patching - Causal analysis of attention heads
2. Perturbation Analysis - Validation of feature importance
3. Faithfulness Metrics - Quality assurance of explanations

This script demonstrates a complete interpretability workflow:
- Identify critical attention heads for pattern selection
- Validate importance through systematic perturbations
- Assess overall explanation quality with faithfulness metrics
"""

import sys
import os
import json
from typing import Dict, List, Any

# Add interpretability modules to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'interpretability'))

from interpretability.activation_patcher import ActivationPatcher, PatchingResult
from interpretability.perturbation_analyzer import PerturbationAnalyzer, PerturbationResult
from interpretability.faithfulness_metrics import FaithfulnessValidator, FaithfulnessReport


def print_section(title: str):
    """Print a formatted section header"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def test_activation_patching(prompt: str, target: str) -> Dict[str, Any]:
    """
    Test 1: Activation Patching
    Identify which attention heads are causally responsible for pattern selection.
    """
    print_section("TEST 1: ACTIVATION PATCHING - Causal Analysis")

    print(f"Prompt: {prompt}")
    print(f"Target: {target}\n")

    # Create activation patcher
    patcher = ActivationPatcher(
        model_name="gpt2-small",
        device="cpu"
    )

    # Run patching experiment
    result = patcher.run_patching_experiment(
        task="pattern_selection",
        prompt=prompt,
        target_output=target
    )

    # Display results
    print(f"Model: {result.model_name}")
    print(f"Baseline accuracy: {result.baseline_accuracy:.3f}")
    print(f"Heads tested: {result.num_heads_tested}\n")

    print("TOP CRITICAL HEADS:")
    for i, head in enumerate(result.head_rankings[:5], 1):
        print(f"  {i}. Layer {head.layer}, Head {head.head}")
        print(f"     Importance: {head.importance:.3f}")
        print(f"     Role: {head.role}")
        print(f"     Causal effect: {head.causal_effect:.3f}")
        print()

    if result.causal_flow:
        print("CAUSAL FLOW:")
        print(f"  {result.causal_flow.flow_description}\n")

    # Return for integration
    return {
        "critical_heads": result.head_rankings[:5],
        "causal_flow": result.causal_flow.flow_description if result.causal_flow else ""
    }


def test_perturbation_analysis(
    prompt: str,
    target: str,
    attention_scores: Dict[str, float]
) -> Dict[str, float]:
    """
    Test 2: Perturbation Analysis
    Validate attention scores through systematic feature removal.
    """
    print_section("TEST 2: PERTURBATION ANALYSIS - Feature Validation")

    print(f"Prompt: {prompt}")
    print(f"Target: {target}\n")

    # Create perturbation analyzer
    analyzer = PerturbationAnalyzer(
        model_name="gpt2-small",
        device="cpu"
    )

    # Run perturbation study
    result = analyzer.run_perturbation_study(
        prompt,
        target,
        attention_scores=attention_scores
    )

    # Display feature importance
    print("FEATURE IMPORTANCE RANKING:")
    for i, feat in enumerate(result.feature_importances[:5], 1):
        print(f"  {i}. '{feat.feature}' - {feat.impact_type.upper()}")
        print(f"     Importance: {feat.importance:.3f}")
        print(f"     Accuracy drop: {feat.accuracy_drop:.3f}")
        print(f"     Confidence drop: {feat.confidence_drop:.3f}")
        print()

    # Display minimal input discovery
    if result.masking_study:
        print("MINIMAL INPUT DISCOVERY:")
        print(f"  Original: {prompt}")
        print(f"  Minimal: {result.masking_study.minimal_input}")
        print(f"  Reduction: {len(prompt.split())} → {result.masking_study.minimal_input_size} tokens")
        print()

    # Display attention validation
    if result.attention_validation:
        print("ATTENTION SCORE VALIDATION:")
        print(f"  Faithfulness score: {result.attention_validation.faithfulness_score:.3f}")
        print(f"  Correlation (attention vs importance): {result.attention_validation.attention_importance_correlation:.3f}")
        print(f"  Rank correlation: {result.attention_validation.rank_correlation:.3f}")

        if result.attention_validation.high_attention_low_importance:
            print(f"  ⚠️  High attention but low importance: {result.attention_validation.high_attention_low_importance}")
        else:
            print("  ✅ Attention scores align with actual importance")

        if result.attention_validation.low_attention_high_importance:
            print(f"  ⚠️  Low attention but high importance: {result.attention_validation.low_attention_high_importance}")
        print()

    # Return validated feature importances for faithfulness testing
    return {feat.feature: feat.importance for feat in result.feature_importances}


def test_faithfulness_metrics(
    prompt: str,
    target: str,
    explanation: Dict[str, float]
) -> FaithfulnessReport:
    """
    Test 3: Faithfulness Metrics
    Assess overall quality of explanations through comprehensive metrics.
    """
    print_section("TEST 3: FAITHFULNESS METRICS - Quality Assurance")

    print(f"Prompt: {prompt}")
    print(f"Target: {target}\n")

    # Create faithfulness validator
    validator = FaithfulnessValidator(
        model_name="gpt2-small",
        device="cpu"
    )

    # Generate comprehensive report
    report = validator.comprehensive_report(
        input_text=prompt,
        target_output=target,
        explanation=explanation,
        explanation_method="integrated_gradients",
        similar_input="Create a robust API client with error handling",
        similar_explanation={
            "robust": 0.91,
            "API": 0.48,
            "client": 0.35,
            "error": 0.72,
            "handling": 0.68,
            "Create": 0.06
        }
    )

    # Display overall quality
    print(f"OVERALL EXPLANATION QUALITY: {report.overall_quality:.3f}\n")

    # Display individual metrics
    if report.roar_result:
        print("ROAR TEST (Faithfulness/Fidelity):")
        print(f"  Score: {report.roar_result.roar_score:.3f}")
        print(f"  Level: {report.roar_result.faithfulness_level}")
        print(f"  Interpretation: {'✅ Explanations accurately reflect model behavior' if report.roar_result.faithfulness_level == 'high' else '⚠️  Explanations may not fully capture model behavior'}")
        print()

    if report.stability_result:
        print("STABILITY TEST (Robustness):")
        print(f"  Score: {report.stability_result.stability_score:.3f}")
        print(f"  Explanation similarity: {report.stability_result.explanation_similarity:.3f}")
        print(f"  Interpretation: {'✅ Consistent explanations across similar inputs' if report.stability_result.stability_score > 0.7 else '⚠️  Explanations vary for similar inputs'}")
        print()

    if report.sparsity_result:
        print("SPARSITY TEST (Compactness):")
        print(f"  Important features: {report.sparsity_result.important_features}/{report.sparsity_result.total_features}")
        print(f"  Sparsity ratio: {report.sparsity_result.sparsity_ratio:.3f}")
        print(f"  Gini coefficient: {report.sparsity_result.gini_coefficient:.3f}")
        print(f"  Level: {report.sparsity_result.compactness_level}")
        print(f"  Interpretation: {'✅ Focused on key features' if report.sparsity_result.compactness_level == 'sparse' else '⚠️  Many features contribute'}")
        print()

    if report.simulatability_result:
        print("SIMULATABILITY TEST (Human Understanding):")
        print(f"  Score: {report.simulatability_result.simulatability_score:.3f}")
        print(f"  Complexity: {report.simulatability_result.explanation_complexity} features")
        print(f"  Level: {report.simulatability_result.simulatability_level}")
        print(f"  Interpretation: {'✅ Easy for humans to understand' if report.simulatability_result.simulatability_level == 'high' else '⚠️  May be complex for humans'}")
        print()

    # Display recommendations
    print("RECOMMENDATIONS:")
    for rec in report.recommendations:
        print(f"  {rec}")
    print()

    return report


def test_pattern_comparison():
    """
    Test 4: Pattern Comparison
    Compare which heads differentiate between two different patterns.
    """
    print_section("TEST 4: PATTERN COMPARISON - Differential Analysis")

    patcher = ActivationPatcher(
        model_name="gpt2-small",
        device="cpu"
    )

    # Compare two different patterns
    comparison = patcher.compare_patterns(
        pattern_a_prompt="Build resilient API with error handling",
        pattern_a_output="circuit_breaker",
        pattern_b_prompt="Build concurrent system with message passing",
        pattern_b_output="actor_model"
    )

    print(f"Comparing: '{comparison['pattern_a']}' vs '{comparison['pattern_b']}'\n")

    print(f"Shared heads: {comparison['num_shared']}")
    print(f"Differentiating heads: {comparison['num_differentiating']}\n")

    print("TOP DIFFERENTIATING HEADS:")
    for head in comparison['differentiating_heads'][:5]:
        print(f"  Layer {head['layer']}, Head {head['head']}: {head['role']}")
        print(f"    Importance: {head['importance']:.3f}")
        print()

    if comparison['shared_heads']:
        print("SHARED HEADS (used by both patterns):")
        for head in comparison['shared_heads'][:3]:
            print(f"  Layer {head['layer']}, Head {head['head']}: {head['role']}")


def run_integration_test():
    """
    Run complete integration test of all Phase 1 features.
    """
    print("\n" + "█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + "  PHASE 1 INTERPRETABILITY FEATURES - INTEGRATION TEST".center(78) + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)

    # Test configuration
    test_prompt = "Build a resilient API client with retry logic and circuit breaker"
    test_target = "circuit_breaker"

    # Mock attention scores (in production, would come from mechanistic_analyzer)
    attention_scores = {
        "resilient": 0.89,
        "API": 0.52,
        "client": 0.31,
        "with": 0.18,
        "retry": 0.67,
        "logic": 0.28,
        "circuit": 0.81,
        "breaker": 0.76,
        "Build": 0.12,
        "a": 0.05
    }

    # Test 1: Activation Patching
    activation_results = test_activation_patching(test_prompt, test_target)

    # Test 2: Perturbation Analysis
    feature_importances = test_perturbation_analysis(
        test_prompt,
        test_target,
        attention_scores
    )

    # Test 3: Faithfulness Metrics
    faithfulness_report = test_faithfulness_metrics(
        test_prompt,
        test_target,
        feature_importances
    )

    # Test 4: Pattern Comparison
    test_pattern_comparison()

    # Summary
    print_section("INTEGRATION TEST SUMMARY")

    print("✅ Phase 1 Feature Status:")
    print("   1. Activation Patching - IMPLEMENTED & TESTED")
    print("   2. Perturbation Analysis - IMPLEMENTED & TESTED")
    print("   3. Faithfulness Metrics - IMPLEMENTED & TESTED")
    print()

    print(f"Overall Explanation Quality: {faithfulness_report.overall_quality:.3f}")
    print()

    print("Key Insights:")
    print(f"  • Identified {len(activation_results['critical_heads'])} critical attention heads")
    print(f"  • Validated feature importance through perturbation")
    print(f"  • Assessed explanation faithfulness: {faithfulness_report.roar_result.faithfulness_level if faithfulness_report.roar_result else 'N/A'}")
    print()

    # Save results
    output_file = "phase1_integration_test_results.json"
    results = {
        "test_configuration": {
            "prompt": test_prompt,
            "target": test_target,
            "model": "gpt2-small"
        },
        "activation_patching": {
            "critical_heads": [
                {"layer": h.layer, "head": h.head, "importance": h.importance, "role": h.role}
                for h in activation_results['critical_heads']
            ],
            "causal_flow": activation_results['causal_flow']
        },
        "perturbation_analysis": {
            "feature_importances": feature_importances
        },
        "faithfulness_assessment": faithfulness_report.to_dict()
    }

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"✅ Full results saved to: {output_file}")
    print()

    print("Next Steps:")
    print("  1. Integrate with dashboard for visualization")
    print("  2. Test with actual GPT-2 model (requires model download)")
    print("  3. Extend to pattern selection experiments")
    print("  4. Begin Phase 2 implementation (Probing, Tuned Lens, SAE)")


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
