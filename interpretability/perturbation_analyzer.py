"""
Perturbation Analysis Module

Implements systematic perturbation studies to validate interpretability explanations.
Uses input perturbations (feature removal, masking, substitution) to test if
model's attention scores and attributions are actually meaningful.

Based on techniques from:
- "Attention is not Explanation" (Jain & Wallace, 2019)
- "Attention is not not Explanation" (Wiegreffe & Pinter, 2019)
- ROAR: "Remove and Retrain" (Hooker et al., 2019)

Key capabilities:
- Feature ablation: Remove features and measure impact
- Progressive masking: Iteratively remove features to rank importance
- Attention validation: Check if high-attention tokens are actually important
- Minimal input discovery: Find smallest input that produces correct output
- Counterfactual generation: Test robustness to input changes

Integrates with behavioral_analyzer.py and mechanistic_analyzer.py
"""

import sys
import os
from typing import List, Dict, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
import json
import numpy as np
import re

# TransformerLens imports
try:
    import torch
    import transformer_lens as tl
    from transformer_lens import HookedTransformer
    TRANSFORMERLENS_AVAILABLE = True
except ImportError:
    TRANSFORMERLENS_AVAILABLE = False
    print("Warning: TransformerLens not available. Using mock perturbation analysis.")


@dataclass
class FeatureImportance:
    """
    Importance of a single feature (token/word/phrase).
    """
    feature: str
    importance: float  # 0-1, impact on output when removed
    impact_type: str  # "critical", "important", "minor", "irrelevant"

    # Metrics
    baseline_accuracy: float = 0.0
    ablated_accuracy: float = 0.0
    accuracy_drop: float = 0.0

    # Confidence changes
    baseline_confidence: float = 0.0
    ablated_confidence: float = 0.0
    confidence_drop: float = 0.0

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "feature": self.feature,
            "importance": self.importance,
            "impact_type": self.impact_type,
            "baseline_accuracy": self.baseline_accuracy,
            "ablated_accuracy": self.ablated_accuracy,
            "accuracy_drop": self.accuracy_drop,
            "baseline_confidence": self.baseline_confidence,
            "ablated_confidence": self.ablated_confidence,
            "confidence_drop": self.confidence_drop
        }


@dataclass
class MaskingStudyResult:
    """
    Results from a progressive masking study.
    """
    strategy: str  # "forward", "backward", "random"
    feature_ranking: List[FeatureImportance] = field(default_factory=list)
    minimal_input: str = ""
    minimal_input_size: int = 0

    # Cumulative metrics
    cumulative_drops: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "strategy": self.strategy,
            "feature_ranking": [f.to_dict() for f in self.feature_ranking],
            "minimal_input": self.minimal_input,
            "minimal_input_size": self.minimal_input_size,
            "cumulative_drops": self.cumulative_drops
        }


@dataclass
class AttentionValidation:
    """
    Validation of attention scores against actual feature importance.
    """
    faithfulness_score: float = 0.0  # 0-1, correlation between attention and importance

    # Per-token comparison
    token_comparisons: List[Dict[str, Any]] = field(default_factory=list)

    # Correlation metrics
    attention_importance_correlation: float = 0.0
    rank_correlation: float = 0.0  # Spearman correlation

    # Disagreements
    high_attention_low_importance: List[str] = field(default_factory=list)
    low_attention_high_importance: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "faithfulness_score": self.faithfulness_score,
            "token_comparisons": self.token_comparisons,
            "attention_importance_correlation": self.attention_importance_correlation,
            "rank_correlation": self.rank_correlation,
            "high_attention_low_importance": self.high_attention_low_importance,
            "low_attention_high_importance": self.low_attention_high_importance
        }


@dataclass
class PerturbationResult:
    """
    Complete perturbation analysis result.
    """
    prompt: str
    target_output: str
    model_name: str = ""

    # Feature importance analysis
    feature_importances: List[FeatureImportance] = field(default_factory=list)

    # Masking study
    masking_study: Optional[MaskingStudyResult] = None

    # Attention validation
    attention_validation: Optional[AttentionValidation] = None

    # Summary
    num_critical_features: int = 0
    num_irrelevant_features: int = 0

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "prompt": self.prompt,
            "target_output": self.target_output,
            "model_name": self.model_name,
            "feature_importances": [f.to_dict() for f in self.feature_importances],
            "masking_study": self.masking_study.to_dict() if self.masking_study else None,
            "attention_validation": self.attention_validation.to_dict() if self.attention_validation else None,
            "num_critical_features": self.num_critical_features,
            "num_irrelevant_features": self.num_irrelevant_features
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON"""
        return json.dumps(self.to_dict(), indent=indent)


class PerturbationAnalyzer:
    """
    Performs systematic perturbation studies to validate explanations.

    Perturbation analysis tests if our explanations (attention, attribution)
    are actually faithful by:
    1. Removing features the model supposedly attends to
    2. Checking if the output actually changes
    3. Comparing predicted importance vs actual importance
    """

    def __init__(
        self,
        model: Optional[Any] = None,
        model_name: str = "gpt2-small",
        device: str = "cpu"
    ):
        """
        Initialize perturbation analyzer.

        Args:
            model: Pre-loaded HookedTransformer model
            model_name: Model name to load if model not provided
            device: "cpu" or "cuda"
        """
        self.model_name = model_name
        self.device = device
        self.model = model

        if model is None and TRANSFORMERLENS_AVAILABLE:
            self._load_model()

    def _load_model(self):
        """Load transformer model"""
        try:
            print(f"Loading model: {self.model_name}...")
            self.model = HookedTransformer.from_pretrained(
                self.model_name,
                device=self.device
            )
            print("Model loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load model: {e}")
            print("Using mock analysis instead")

    def ablate_feature(
        self,
        feature: str,
        input_text: str,
        target_output: str,
        ablation_strategy: str = "remove"
    ) -> FeatureImportance:
        """
        Remove a feature and measure impact on output.

        Args:
            feature: The word/token/phrase to ablate
            input_text: Original input text
            target_output: Expected output
            ablation_strategy: How to remove feature
                - "remove": Delete the feature entirely
                - "mask": Replace with [MASK] token
                - "replace": Replace with neutral token (e.g., "thing")

        Returns:
            FeatureImportance object
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            raise NotImplementedError("ablate_feature requires a loaded HookedTransformer.")

        # 1. Baseline (with feature)
        baseline_output, baseline_conf = self._generate_with_confidence(input_text)
        baseline_correct = (baseline_output == target_output)

        # 2. Ablated (without feature)
        ablated_text = self._apply_ablation(input_text, feature, ablation_strategy)
        ablated_output, ablated_conf = self._generate_with_confidence(ablated_text)
        ablated_correct = (ablated_output == target_output)

        # 3. Calculate importance
        accuracy_drop = (1.0 if baseline_correct else 0.0) - (1.0 if ablated_correct else 0.0)
        confidence_drop = baseline_conf - ablated_conf
        importance = max(accuracy_drop, abs(confidence_drop))

        # Classify impact
        if importance > 0.7:
            impact_type = "critical"
        elif importance > 0.3:
            impact_type = "important"
        elif importance > 0.1:
            impact_type = "minor"
        else:
            impact_type = "irrelevant"

        return FeatureImportance(
            feature=feature,
            importance=importance,
            impact_type=impact_type,
            baseline_accuracy=1.0 if baseline_correct else 0.0,
            ablated_accuracy=1.0 if ablated_correct else 0.0,
            accuracy_drop=accuracy_drop,
            baseline_confidence=baseline_conf,
            ablated_confidence=ablated_conf,
            confidence_drop=confidence_drop
        )

    def mask_study(
        self,
        input_text: str,
        target_output: str,
        strategy: str = "backward",
        features: Optional[List[str]] = None
    ) -> MaskingStudyResult:
        """
        Progressive masking: remove features one by one to rank importance.

        Args:
            input_text: Original input
            target_output: Expected output
            strategy: Masking order
                - "forward": Remove from start to end
                - "backward": Remove from end to start
                - "random": Remove in random order
                - "greedy": Remove least important first (iterative)
            features: List of features to test (default: words)

        Returns:
            MaskingStudyResult with ranked features
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            raise NotImplementedError("masking_study requires a loaded HookedTransformer.")

        # Extract features
        if features is None:
            features = input_text.split()

        # Test each feature individually
        feature_scores = []
        for feature in features:
            importance = self.ablate_feature(feature, input_text, target_output)
            feature_scores.append(importance)

        # Sort by importance
        feature_scores.sort(key=lambda f: f.importance, reverse=True)

        # Find minimal input (keep removing least important features)
        minimal_input = input_text
        remaining_features = features.copy()

        for feature in reversed(feature_scores):
            # Try removing this feature
            test_input = minimal_input.replace(feature.feature, "").strip()
            test_output, _ = self._generate_with_confidence(test_input)

            if test_output == target_output:
                # Can remove this feature without breaking output
                minimal_input = test_input
                remaining_features.remove(feature.feature)
            else:
                # This feature is necessary
                break

        return MaskingStudyResult(
            strategy=strategy,
            feature_ranking=feature_scores,
            minimal_input=minimal_input,
            minimal_input_size=len(minimal_input.split()),
            cumulative_drops=[f.importance for f in feature_scores]
        )

    def validate_attention_scores(
        self,
        input_text: str,
        target_output: str,
        attention_scores: Dict[str, float]
    ) -> AttentionValidation:
        """
        Check if high-attention tokens are actually important.

        Args:
            input_text: Input text
            target_output: Expected output
            attention_scores: Token -> attention score mapping

        Returns:
            AttentionValidation with faithfulness metrics
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            raise NotImplementedError("validate_attention requires a loaded HookedTransformer.")

        # Get actual importance through ablation
        feature_importances = {}
        for token in attention_scores.keys():
            importance = self.ablate_feature(token, input_text, target_output)
            feature_importances[token] = importance.importance

        # Compare attention scores vs actual importance
        token_comparisons = []
        high_attn_low_imp = []
        low_attn_high_imp = []

        for token in attention_scores.keys():
            attn = attention_scores[token]
            imp = feature_importances[token]

            token_comparisons.append({
                "token": token,
                "attention_score": attn,
                "actual_importance": imp,
                "agreement": abs(attn - imp) < 0.3
            })

            # Identify disagreements
            if attn > 0.6 and imp < 0.3:
                high_attn_low_imp.append(token)
            elif attn < 0.3 and imp > 0.6:
                low_attn_high_imp.append(token)

        # Calculate correlation
        if len(attention_scores) > 1:
            attn_values = [attention_scores[t] for t in attention_scores.keys()]
            imp_values = [feature_importances[t] for t in attention_scores.keys()]

            correlation = np.corrcoef(attn_values, imp_values)[0, 1]

            # Spearman rank correlation
            from scipy import stats
            rank_corr, _ = stats.spearmanr(attn_values, imp_values)
        else:
            correlation = 0.0
            rank_corr = 0.0

        # Faithfulness score (0-1)
        faithfulness = max(0.0, correlation)

        return AttentionValidation(
            faithfulness_score=faithfulness,
            token_comparisons=token_comparisons,
            attention_importance_correlation=correlation,
            rank_correlation=rank_corr,
            high_attention_low_importance=high_attn_low_imp,
            low_attention_high_importance=low_attn_high_imp
        )

    def run_perturbation_study(
        self,
        input_text: str,
        target_output: str,
        attention_scores: Optional[Dict[str, float]] = None
    ) -> PerturbationResult:
        """
        Run a complete perturbation analysis.

        Args:
            input_text: Input prompt
            target_output: Expected output
            attention_scores: Optional attention scores to validate

        Returns:
            PerturbationResult with complete analysis
        """
        # 1. Feature importance analysis
        features = input_text.split()
        feature_importances = []

        for feature in features:
            importance = self.ablate_feature(feature, input_text, target_output)
            feature_importances.append(importance)

        # Sort by importance
        feature_importances.sort(key=lambda f: f.importance, reverse=True)

        # Count critical vs irrelevant
        num_critical = sum(1 for f in feature_importances if f.impact_type == "critical")
        num_irrelevant = sum(1 for f in feature_importances if f.impact_type == "irrelevant")

        # 2. Masking study
        masking_study = self.mask_study(input_text, target_output, strategy="greedy")

        # 3. Attention validation (if provided)
        attention_validation = None
        if attention_scores:
            attention_validation = self.validate_attention_scores(
                input_text,
                target_output,
                attention_scores
            )

        return PerturbationResult(
            prompt=input_text,
            target_output=target_output,
            model_name=self.model_name,
            feature_importances=feature_importances,
            masking_study=masking_study,
            attention_validation=attention_validation,
            num_critical_features=num_critical,
            num_irrelevant_features=num_irrelevant
        )

    # ============ Helper Methods ============

    def _generate_with_confidence(self, prompt: str) -> Tuple[str, float]:
        """Generate output with confidence score"""
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            # Mock output
            if "resilient" in prompt.lower():
                return "circuit_breaker", 0.85
            else:
                return "retry_backoff", 0.45

        tokens = self.model.to_tokens(prompt)
        logits = self.model(tokens)

        # Get top prediction
        next_token_logits = logits[0, -1, :]
        probs = torch.softmax(next_token_logits, dim=-1)

        top_prob, top_idx = torch.max(probs, dim=-1)
        output = self.model.to_string(top_idx.item())
        confidence = top_prob.item()

        return output, confidence

    def _apply_ablation(
        self,
        text: str,
        feature: str,
        strategy: str
    ) -> str:
        """Apply ablation strategy to remove feature"""
        if strategy == "remove":
            # Simple removal
            return text.replace(feature, "").strip()
        elif strategy == "mask":
            # Replace with [MASK]
            return text.replace(feature, "[MASK]")
        elif strategy == "replace":
            # Replace with neutral word
            return text.replace(feature, "thing")
        else:
            return text.replace(feature, "").strip()

    # ============ Mock Methods ============

    def _mock_ablate_feature(self, feature: str) -> FeatureImportance:
        """Mock feature ablation"""
        # Simulate importance based on keywords
        keywords = ["resilient", "api", "failure", "error", "circuit", "retry"]

        if any(kw in feature.lower() for kw in keywords):
            importance = np.random.uniform(0.6, 0.95)
            impact_type = "critical" if importance > 0.7 else "important"
        else:
            importance = np.random.uniform(0.0, 0.3)
            impact_type = "minor" if importance > 0.1 else "irrelevant"

        return FeatureImportance(
            feature=feature,
            importance=importance,
            impact_type=impact_type,
            baseline_accuracy=0.95,
            ablated_accuracy=max(0.0, 0.95 - importance),
            accuracy_drop=importance,
            baseline_confidence=0.92,
            ablated_confidence=max(0.0, 0.92 - importance * 0.8),
            confidence_drop=importance * 0.8
        )

    def _mock_mask_study(self, strategy: str) -> MaskingStudyResult:
        """Mock masking study"""
        mock_features = [
            FeatureImportance("resilient", 0.92, "critical"),
            FeatureImportance("API", 0.45, "important"),
            FeatureImportance("client", 0.23, "minor"),
            FeatureImportance("Build", 0.08, "irrelevant"),
            FeatureImportance("a", 0.02, "irrelevant")
        ]

        return MaskingStudyResult(
            strategy=strategy,
            feature_ranking=mock_features,
            minimal_input="resilient API client",
            minimal_input_size=3,
            cumulative_drops=[f.importance for f in mock_features]
        )

    def _mock_validate_attention(self) -> AttentionValidation:
        """Mock attention validation"""
        return AttentionValidation(
            faithfulness_score=0.87,
            token_comparisons=[
                {"token": "resilient", "attention_score": 0.89, "actual_importance": 0.92, "agreement": True},
                {"token": "API", "attention_score": 0.52, "actual_importance": 0.45, "agreement": True},
                {"token": "client", "attention_score": 0.31, "actual_importance": 0.23, "agreement": True},
                {"token": "Build", "attention_score": 0.42, "actual_importance": 0.08, "agreement": False}
            ],
            attention_importance_correlation=0.87,
            rank_correlation=0.91,
            high_attention_low_importance=["Build"],
            low_attention_high_importance=[]
        )


def main():
    """Demo of perturbation analysis"""
    print("=" * 70)
    print("PERTURBATION ANALYSIS DEMO")
    print("=" * 70)

    # Create analyzer
    analyzer = PerturbationAnalyzer(
        model_name="gpt2-small",
        device="cpu"
    )

    # Test prompt
    prompt = "Build a resilient API client with retry logic"
    target = "circuit_breaker"

    print(f"\nPrompt: {prompt}")
    print(f"Target: {target}\n")

    # Run perturbation study
    result = analyzer.run_perturbation_study(
        prompt,
        target,
        attention_scores={
            "resilient": 0.89,
            "API": 0.52,
            "client": 0.31,
            "Build": 0.42,
            "with": 0.18,
            "retry": 0.67
        }
    )

    # Display results
    print("FEATURE IMPORTANCE:")
    for feat in result.feature_importances[:5]:
        print(f"  {feat.feature}:")
        print(f"    Importance: {feat.importance:.3f} ({feat.impact_type})")
        print(f"    Accuracy drop: {feat.accuracy_drop:.3f}")
        print()

    if result.masking_study:
        print("MINIMAL INPUT:")
        print(f"  Original: {prompt}")
        print(f"  Minimal: {result.masking_study.minimal_input}")
        print(f"  Size: {len(prompt.split())} → {result.masking_study.minimal_input_size} tokens")
        print()

    if result.attention_validation:
        print("ATTENTION VALIDATION:")
        print(f"  Faithfulness score: {result.attention_validation.faithfulness_score:.3f}")
        print(f"  Correlation: {result.attention_validation.attention_importance_correlation:.3f}")
        if result.attention_validation.high_attention_low_importance:
            print(f"  High attention, low importance: {result.attention_validation.high_attention_low_importance}")
        print()

    # Save results
    output_file = "perturbation_analysis_demo.json"
    with open(output_file, 'w') as f:
        f.write(result.to_json())
    print(f"Full results saved to: {output_file}")


if __name__ == "__main__":
    main()
