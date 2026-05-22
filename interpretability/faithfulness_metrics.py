"""
Faithfulness Metrics Module

Provides quantitative metrics to validate the quality of interpretability explanations.
Ensures that our explanations (attention, attribution, causal analysis) are:
- Faithful: Actually reflect model behavior
- Stable: Consistent across similar inputs
- Sparse: Simple and comprehensible
- Simulatable: Enable human prediction of outputs

Based on metrics from:
- ROAR: "A Benchmark for Interpretability Methods" (Hooker et al., 2019)
- "Towards Faithfully Interpretable NLP Systems" (Jacovi & Goldberg, 2020)
- "The Disagreement Problem in Explainable ML" (Krishna et al., 2022)

Key metrics:
1. Faithfulness/Fidelity: Do important features actually affect output?
2. Stability/Robustness: Similar inputs → similar explanations?
3. Sparsity/Compactness: Are explanations minimal and focused?
4. Simulatability: Can humans predict output from explanation?

Integrates with behavioral_analyzer.py and mechanistic_analyzer.py
"""

import sys
import os
from typing import List, Dict, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
import json
import numpy as np
from scipy import stats

# Optional imports from other modules
try:
    from .perturbation_analyzer import PerturbationAnalyzer, FeatureImportance
    from .mechanistic_analyzer import TokenAttribution, AttentionAnalysis
except ImportError:
    # Fallback for standalone execution
    PerturbationAnalyzer = None
    FeatureImportance = None
    TokenAttribution = None
    AttentionAnalysis = None


@dataclass
class ROARResult:
    """
    Results from ROAR (RemOve And Retrain) test.
    """
    explanation_method: str  # e.g., "attention", "integrated_gradients"
    baseline_accuracy: float

    # Accuracy when removing top-k important features
    accuracy_by_removal: List[Tuple[int, float]] = field(default_factory=list)

    # ROAR score: area under accuracy degradation curve
    roar_score: float = 0.0

    # Interpretation
    faithfulness_level: str = "unknown"  # "high", "medium", "low"

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "explanation_method": self.explanation_method,
            "baseline_accuracy": self.baseline_accuracy,
            "accuracy_by_removal": [
                {"k": k, "accuracy": acc} for k, acc in self.accuracy_by_removal
            ],
            "roar_score": self.roar_score,
            "faithfulness_level": self.faithfulness_level
        }


@dataclass
class StabilityResult:
    """
    Results from stability/robustness test.
    """
    input_a: str
    input_b: str
    similarity_score: float  # How similar are the inputs (0-1)

    # Explanation similarity
    explanation_similarity: float = 0.0  # How similar are the explanations (0-1)

    # Stability score: should be high if inputs are similar
    stability_score: float = 0.0

    # Feature-level comparison
    feature_agreements: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "input_a": self.input_a,
            "input_b": self.input_b,
            "similarity_score": self.similarity_score,
            "explanation_similarity": self.explanation_similarity,
            "stability_score": self.stability_score,
            "feature_agreements": self.feature_agreements
        }


@dataclass
class SparsityResult:
    """
    Results from sparsity/compactness test.
    """
    total_features: int
    important_features: int  # Features with high attribution

    # Sparsity ratio (lower = more sparse/focused)
    sparsity_ratio: float = 0.0

    # Entropy of feature importance distribution
    entropy: float = 0.0

    # Gini coefficient (0 = equal, 1 = concentrated)
    gini_coefficient: float = 0.0

    # Interpretation
    compactness_level: str = "unknown"  # "sparse", "moderate", "diffuse"

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "total_features": self.total_features,
            "important_features": self.important_features,
            "sparsity_ratio": self.sparsity_ratio,
            "entropy": self.entropy,
            "gini_coefficient": self.gini_coefficient,
            "compactness_level": self.compactness_level
        }


@dataclass
class SimulatabilityResult:
    """
    Results from simulatability test.
    """
    # Can a human predict model output from explanation?
    human_prediction_accuracy: float = 0.0

    # Complexity of explanation
    explanation_complexity: float = 0.0  # Number of features needed

    # Simulatability score (0-1)
    simulatability_score: float = 0.0

    # Interpretation
    simulatability_level: str = "unknown"  # "high", "medium", "low"

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "human_prediction_accuracy": self.human_prediction_accuracy,
            "explanation_complexity": self.explanation_complexity,
            "simulatability_score": self.simulatability_score,
            "simulatability_level": self.simulatability_level
        }


@dataclass
class FaithfulnessReport:
    """
    Comprehensive faithfulness assessment.
    """
    model_name: str = ""
    explanation_method: str = ""

    # Individual metric results
    roar_result: Optional[ROARResult] = None
    stability_result: Optional[StabilityResult] = None
    sparsity_result: Optional[SparsityResult] = None
    simulatability_result: Optional[SimulatabilityResult] = None

    # Overall quality score (0-1)
    overall_quality: float = 0.0

    # Recommendations
    recommendations: List[str] = field(default_factory=list)

    # Metadata
    num_tests_run: int = 0
    timestamp: str = ""

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "model_name": self.model_name,
            "explanation_method": self.explanation_method,
            "faithfulness": {
                "roar": self.roar_result.to_dict() if self.roar_result else None,
                "stability": self.stability_result.to_dict() if self.stability_result else None,
                "sparsity": self.sparsity_result.to_dict() if self.sparsity_result else None,
                "simulatability": self.simulatability_result.to_dict() if self.simulatability_result else None
            },
            "overall_quality": self.overall_quality,
            "recommendations": self.recommendations,
            "num_tests_run": self.num_tests_run,
            "timestamp": self.timestamp
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON"""
        return json.dumps(self.to_dict(), indent=indent)


class FaithfulnessValidator:
    """
    Validates the faithfulness of interpretability explanations.

    Provides comprehensive quality assurance through multiple metrics:
    - ROAR: Test if important features actually matter
    - Stability: Test if explanations are consistent
    - Sparsity: Test if explanations are focused
    - Simulatability: Test if explanations are understandable
    """

    def __init__(
        self,
        model: Optional[Any] = None,
        model_name: str = "gpt2-small",
        device: str = "cpu"
    ):
        """
        Initialize faithfulness validator.

        Args:
            model: Pre-loaded model
            model_name: Model name
            device: "cpu" or "cuda"
        """
        self.model_name = model_name
        self.device = device
        self.model = model

        # Initialize perturbation analyzer for ROAR tests
        if PerturbationAnalyzer is not None:
            self.perturbation_analyzer = PerturbationAnalyzer(
                model=model,
                model_name=model_name,
                device=device
            )
        else:
            self.perturbation_analyzer = None

    def roar_test(
        self,
        input_text: str,
        target_output: str,
        explanation: Dict[str, float],
        explanation_method: str = "attention"
    ) -> ROARResult:
        """
        ROAR (RemOve And Retrain): Remove important features and measure accuracy drop.

        The idea: If a feature is truly important (high attribution/attention),
        removing it should significantly hurt performance.

        Args:
            input_text: Original input
            target_output: Expected output
            explanation: Feature -> importance mapping
            explanation_method: Name of explanation method

        Returns:
            ROARResult with faithfulness score
        """
        if self.perturbation_analyzer is None:
            raise NotImplementedError(
                "roar_test requires a PerturbationAnalyzer with a loaded model."
            )

        # Sort features by importance
        sorted_features = sorted(
            explanation.items(),
            key=lambda x: x[1],
            reverse=True
        )

        # Test baseline accuracy
        baseline_output, baseline_conf = self._generate_with_confidence(input_text)
        baseline_accuracy = 1.0 if baseline_output == target_output else 0.0

        # Progressively remove top-k features
        accuracy_by_removal = []
        current_text = input_text

        for k in range(1, min(len(sorted_features) + 1, 6)):
            # Remove top-k features
            features_to_remove = [f for f, _ in sorted_features[:k]]
            modified_text = current_text
            for feature in features_to_remove:
                modified_text = modified_text.replace(feature, "").strip()

            # Test accuracy
            output, _ = self._generate_with_confidence(modified_text)
            accuracy = 1.0 if output == target_output else 0.0
            accuracy_by_removal.append((k, accuracy))

        # Calculate ROAR score (area under degradation curve)
        # Higher score = more faithful (accuracy drops when important features removed)
        if accuracy_by_removal:
            roar_score = baseline_accuracy - np.mean([acc for _, acc in accuracy_by_removal])
            roar_score = max(0.0, min(1.0, roar_score))
        else:
            roar_score = 0.0

        # Classify faithfulness
        if roar_score > 0.7:
            faithfulness_level = "high"
        elif roar_score > 0.4:
            faithfulness_level = "medium"
        else:
            faithfulness_level = "low"

        return ROARResult(
            explanation_method=explanation_method,
            baseline_accuracy=baseline_accuracy,
            accuracy_by_removal=accuracy_by_removal,
            roar_score=roar_score,
            faithfulness_level=faithfulness_level
        )

    def stability_test(
        self,
        input_a: str,
        input_b: str,
        explanation_a: Dict[str, float],
        explanation_b: Dict[str, float]
    ) -> StabilityResult:
        """
        Test if similar inputs produce similar explanations.

        The idea: If two inputs are semantically similar, their explanations
        should also be similar (stable/robust explanations).

        Args:
            input_a: First input
            input_b: Second input
            explanation_a: Explanation for input_a
            explanation_b: Explanation for input_b

        Returns:
            StabilityResult with stability score
        """
        # Calculate input similarity (Jaccard on tokens)
        tokens_a = set(input_a.lower().split())
        tokens_b = set(input_b.lower().split())

        if len(tokens_a | tokens_b) > 0:
            input_similarity = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
        else:
            input_similarity = 0.0

        # Calculate explanation similarity
        # Use common features and compare their importances
        common_features = set(explanation_a.keys()) & set(explanation_b.keys())

        if common_features:
            # Correlation of importance scores for common features
            scores_a = [explanation_a[f] for f in common_features]
            scores_b = [explanation_b[f] for f in common_features]

            if len(scores_a) > 1:
                explanation_similarity = np.corrcoef(scores_a, scores_b)[0, 1]
                explanation_similarity = max(0.0, explanation_similarity)
            else:
                explanation_similarity = 1.0 if abs(scores_a[0] - scores_b[0]) < 0.2 else 0.0
        else:
            explanation_similarity = 0.0

        # Stability score: explanations should be similar if inputs are similar
        # High stability = similar inputs → similar explanations
        if input_similarity > 0.5:
            stability_score = explanation_similarity
        else:
            # Not testing stability for dissimilar inputs
            stability_score = 0.5

        # Feature-level agreements
        feature_agreements = []
        for feature in common_features:
            imp_a = explanation_a[feature]
            imp_b = explanation_b[feature]
            agreement = abs(imp_a - imp_b) < 0.3

            feature_agreements.append({
                "feature": feature,
                "importance_a": imp_a,
                "importance_b": imp_b,
                "agreement": agreement
            })

        return StabilityResult(
            input_a=input_a,
            input_b=input_b,
            similarity_score=input_similarity,
            explanation_similarity=explanation_similarity,
            stability_score=stability_score,
            feature_agreements=feature_agreements
        )

    def sparsity_test(
        self,
        explanation: Dict[str, float],
        threshold: float = 0.2
    ) -> SparsityResult:
        """
        Test if explanation is sparse/focused (simpler is better).

        The idea: Good explanations should focus on a few key features,
        not distribute importance uniformly across all features.

        Args:
            explanation: Feature -> importance mapping
            threshold: Minimum importance to be considered "important"

        Returns:
            SparsityResult with sparsity metrics
        """
        total_features = len(explanation)
        importance_values = list(explanation.values())

        # Count important features
        important_features = sum(1 for v in importance_values if v >= threshold)

        # Sparsity ratio (what fraction of features are important?)
        if total_features > 0:
            sparsity_ratio = important_features / total_features
        else:
            sparsity_ratio = 0.0

        # Entropy (lower = more concentrated/sparse)
        if importance_values:
            # Normalize to probabilities
            total = sum(importance_values)
            if total > 0:
                probs = [v / total for v in importance_values]
                entropy = -sum(p * np.log(p + 1e-10) for p in probs if p > 0)
                max_entropy = np.log(len(probs))
                normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
            else:
                normalized_entropy = 0.0
        else:
            normalized_entropy = 0.0

        # Gini coefficient (higher = more concentrated)
        gini = self._calculate_gini(importance_values)

        # Classify compactness
        if sparsity_ratio < 0.3 and gini > 0.6:
            compactness_level = "sparse"
        elif sparsity_ratio < 0.6:
            compactness_level = "moderate"
        else:
            compactness_level = "diffuse"

        return SparsityResult(
            total_features=total_features,
            important_features=important_features,
            sparsity_ratio=sparsity_ratio,
            entropy=normalized_entropy,
            gini_coefficient=gini,
            compactness_level=compactness_level
        )

    def simulatability_test(
        self,
        explanation: Dict[str, float],
        threshold: float = 0.3
    ) -> SimulatabilityResult:
        """
        Test if a human could predict model output from explanation.

        The idea: Explanations should be simple enough that a human
        can understand and simulate the model's reasoning.

        Args:
            explanation: Feature -> importance mapping
            threshold: Minimum importance to include in "simple" explanation

        Returns:
            SimulatabilityResult with simulatability score
        """
        # Count features needed for explanation
        important_features = {
            k: v for k, v in explanation.items()
            if v >= threshold
        }

        explanation_complexity = len(important_features)

        # Simulatability decreases with complexity
        # Humans can typically handle 3-7 items in working memory
        if explanation_complexity <= 3:
            simulatability_score = 1.0
            simulatability_level = "high"
        elif explanation_complexity <= 7:
            simulatability_score = 0.7
            simulatability_level = "medium"
        else:
            # Penalize complexity beyond 7 features
            simulatability_score = max(0.3, 1.0 - (explanation_complexity - 7) * 0.1)
            simulatability_level = "low"

        # Mock human prediction accuracy (in real setting, would need human studies)
        human_prediction_accuracy = simulatability_score * 0.85

        return SimulatabilityResult(
            human_prediction_accuracy=human_prediction_accuracy,
            explanation_complexity=explanation_complexity,
            simulatability_score=simulatability_score,
            simulatability_level=simulatability_level
        )

    def comprehensive_report(
        self,
        input_text: str,
        target_output: str,
        explanation: Dict[str, float],
        explanation_method: str = "attention",
        similar_input: Optional[str] = None,
        similar_explanation: Optional[Dict[str, float]] = None
    ) -> FaithfulnessReport:
        """
        Generate comprehensive faithfulness assessment.

        Args:
            input_text: Input text
            target_output: Expected output
            explanation: Feature -> importance mapping
            explanation_method: Name of explanation method
            similar_input: Optional similar input for stability test
            similar_explanation: Optional explanation for similar input

        Returns:
            FaithfulnessReport with all metrics
        """
        import datetime

        # Run all tests
        roar_result = self.roar_test(input_text, target_output, explanation, explanation_method)
        sparsity_result = self.sparsity_test(explanation)
        simulatability_result = self.simulatability_test(explanation)

        num_tests = 3
        scores = [roar_result.roar_score, 1.0 - sparsity_result.sparsity_ratio, simulatability_result.simulatability_score]

        # Stability test (if similar input provided)
        stability_result = None
        if similar_input and similar_explanation:
            stability_result = self.stability_test(
                input_text,
                similar_input,
                explanation,
                similar_explanation
            )
            scores.append(stability_result.stability_score)
            num_tests += 1

        # Calculate overall quality
        overall_quality = np.mean(scores)

        # Generate recommendations
        recommendations = []

        if roar_result.faithfulness_level == "low":
            recommendations.append("⚠️  Low faithfulness: Explanation features may not reflect actual model behavior")
        elif roar_result.faithfulness_level == "high":
            recommendations.append("✅ High faithfulness: Explanations are reliable")

        if sparsity_result.compactness_level == "diffuse":
            recommendations.append("⚠️  Consider simplifying explanations (too many features)")
        elif sparsity_result.compactness_level == "sparse":
            recommendations.append("✅ Explanations are focused and concise")

        if simulatability_result.simulatability_level == "low":
            recommendations.append("⚠️  Explanations may be too complex for human understanding")
        elif simulatability_result.simulatability_level == "high":
            recommendations.append("✅ Explanations are easy to understand")

        if stability_result and stability_result.stability_score < 0.6:
            recommendations.append("⚠️  Low stability: Similar inputs produce different explanations")
        elif stability_result and stability_result.stability_score > 0.8:
            recommendations.append("✅ High stability: Explanations are consistent")

        return FaithfulnessReport(
            model_name=self.model_name,
            explanation_method=explanation_method,
            roar_result=roar_result,
            stability_result=stability_result,
            sparsity_result=sparsity_result,
            simulatability_result=simulatability_result,
            overall_quality=overall_quality,
            recommendations=recommendations,
            num_tests_run=num_tests,
            timestamp=datetime.datetime.now().isoformat()
        )

    # ============ Helper Methods ============

    def _generate_with_confidence(self, prompt: str) -> Tuple[str, float]:
        """Generate output with confidence (mock for now)"""
        # This would use actual model in production
        if "resilient" in prompt.lower() or "circuit" in prompt.lower():
            return "circuit_breaker", 0.85
        elif "retry" in prompt.lower():
            return "retry_backoff", 0.75
        else:
            return "unknown_pattern", 0.45

    def _calculate_gini(self, values: List[float]) -> float:
        """Calculate Gini coefficient (0 = equal, 1 = concentrated)"""
        if not values or sum(values) == 0:
            return 0.0

        sorted_values = sorted(values)
        n = len(sorted_values)
        cumsum = np.cumsum(sorted_values)

        return (2.0 * sum((i + 1) * val for i, val in enumerate(sorted_values))) / (n * sum(sorted_values)) - (n + 1) / n

    def _mock_roar_test(self, explanation_method: str) -> ROARResult:
        """Mock ROAR test for demonstration"""
        return ROARResult(
            explanation_method=explanation_method,
            baseline_accuracy=0.95,
            accuracy_by_removal=[
                (1, 0.72),
                (2, 0.45),
                (3, 0.28),
                (4, 0.15),
                (5, 0.08)
            ],
            roar_score=0.84,
            faithfulness_level="high"
        )


def main():
    """Demo of faithfulness validation"""
    print("=" * 70)
    print("FAITHFULNESS VALIDATION DEMO")
    print("=" * 70)

    # Create validator
    validator = FaithfulnessValidator(
        model_name="gpt2-small",
        device="cpu"
    )

    # Test explanation
    explanation = {
        "resilient": 0.89,
        "API": 0.52,
        "client": 0.31,
        "with": 0.12,
        "failures": 0.67,
        "Build": 0.08,
        "a": 0.03
    }

    # Run comprehensive report
    report = validator.comprehensive_report(
        input_text="Build a resilient API client with failures",
        target_output="circuit_breaker",
        explanation=explanation,
        explanation_method="integrated_gradients",
        similar_input="Create a robust API client with error handling",
        similar_explanation={
            "robust": 0.91,
            "API": 0.48,
            "client": 0.35,
            "error": 0.72,
            "handling": 0.68,
            "Create": 0.06,
            "a": 0.02
        }
    )

    # Display results
    print("\nFAITHFULNESS ASSESSMENT:")
    print(f"  Overall quality: {report.overall_quality:.3f}")
    print()

    if report.roar_result:
        print("ROAR TEST (Faithfulness):")
        print(f"  Score: {report.roar_result.roar_score:.3f}")
        print(f"  Level: {report.roar_result.faithfulness_level}")
        print()

    if report.stability_result:
        print("STABILITY TEST:")
        print(f"  Score: {report.stability_result.stability_score:.3f}")
        print()

    if report.sparsity_result:
        print("SPARSITY TEST:")
        print(f"  Important features: {report.sparsity_result.important_features}/{report.sparsity_result.total_features}")
        print(f"  Compactness: {report.sparsity_result.compactness_level}")
        print()

    if report.simulatability_result:
        print("SIMULATABILITY TEST:")
        print(f"  Score: {report.simulatability_result.simulatability_score:.3f}")
        print(f"  Complexity: {report.simulatability_result.explanation_complexity} features")
        print()

    print("RECOMMENDATIONS:")
    for rec in report.recommendations:
        print(f"  {rec}")

    # Save results
    output_file = "faithfulness_validation_demo.json"
    with open(output_file, 'w') as f:
        f.write(report.to_json())
    print(f"\nFull report saved to: {output_file}")


if __name__ == "__main__":
    main()
