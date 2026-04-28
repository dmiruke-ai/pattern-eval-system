"""
Model Steering - Control Model Behavior with Activation Engineering

This module implements activation steering techniques to control pattern recommendation
behavior by adding direction vectors to intermediate activations.

Research Basis:
- Turner et al. (2023) - "Activation Addition: Steering Language Models Without Optimization"
- Li et al. (2023) - "Inference-Time Intervention: Eliciting Truthful Answers from a Language Model"
- Subramani et al. (2022) - "Extracting Latent Steering Vectors from Pretrained Language Models"

Key Techniques:
1. Contrastive Activation Addition - Add difference between positive/negative examples
2. Steering Vector Discovery - Find directions that maximally change behavior
3. Multi-Layer Steering - Apply steering at optimal layers
4. Steering Strength Tuning - Calibrate intervention magnitude

Example Usage:
    ```python
    from interpretability.model_steering import ModelSteering

    # Initialize steering system
    steerer = ModelSteering(model_name="gpt2-small")

    # Discover steering vector for "resilience" concept
    vector = steerer.discover_steering_vector(
        positive_examples=["circuit breaker", "retry with backoff"],
        negative_examples=["simple cache", "basic factory"]
    )

    # Apply steering to recommendation
    steered_output = steerer.steer_generation(
        prompt="Build fault-tolerant API",
        steering_vector=vector,
        layer_range=(6, 9),
        strength=2.0
    )
    ```

Data Structures:
- SteeringVector: Direction in activation space for specific concept
- SteeringResult: Output after applying steering intervention
- SteeringAnalysis: Comprehensive analysis of steering effects
"""

import torch
import numpy as np
from typing import List, Dict, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field, asdict
from collections import defaultdict
import json

# Optional: TransformerLens for real model access
try:
    from transformer_lens import HookedTransformer
    TRANSFORMERLENS_AVAILABLE = True
except ImportError:
    TRANSFORMERLENS_AVAILABLE = False


@dataclass
class SteeringVector:
    """
    A direction vector in activation space that steers model behavior.

    Attributes:
        concept: Concept this vector represents (e.g., "resilience", "error_handling")
        layer: Which layer this vector applies to
        direction: The actual vector (numpy array)
        magnitude: L2 norm of the direction vector
        source_method: How this vector was discovered (contrastive, pca, etc.)
        metadata: Additional information about vector discovery
    """
    concept: str
    layer: int
    direction: np.ndarray
    magnitude: float
    source_method: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "concept": self.concept,
            "layer": self.layer,
            "magnitude": float(self.magnitude),
            "source_method": self.source_method,
            "metadata": self.metadata,
            "direction_shape": self.direction.shape,
            "direction_stats": {
                "mean": float(np.mean(self.direction)),
                "std": float(np.std(self.direction)),
                "min": float(np.min(self.direction)),
                "max": float(np.max(self.direction))
            }
        }


@dataclass
class SteeringResult:
    """
    Result of applying steering intervention to model generation.

    Attributes:
        original_output: Model output without steering
        steered_output: Model output with steering applied
        original_confidence: Confidence in original output
        steered_confidence: Confidence in steered output
        steering_vector: The vector that was applied
        steering_strength: Magnitude of intervention (multiplier)
        layer_range: Which layers steering was applied to
        behavior_shift: Quantified change in behavior
    """
    original_output: str
    steered_output: str
    original_confidence: float
    steered_confidence: float
    steering_vector: SteeringVector
    steering_strength: float
    layer_range: Tuple[int, int]
    behavior_shift: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "original_output": self.original_output,
            "steered_output": self.steered_output,
            "original_confidence": self.original_confidence,
            "steered_confidence": self.steered_confidence,
            "steering_vector": self.steering_vector.to_dict(),
            "steering_strength": self.steering_strength,
            "layer_range": self.layer_range,
            "behavior_shift": self.behavior_shift,
            "steering_success": self.original_output != self.steered_output
        }


@dataclass
class LayerSteeringEffect:
    """Effect of steering at a specific layer."""
    layer: int
    effect_magnitude: float
    output_change: bool
    confidence_delta: float


@dataclass
class SteeringAnalysis:
    """
    Comprehensive analysis of steering effects across layers and strengths.

    Attributes:
        concept: Concept being steered toward
        optimal_layer: Best layer for applying this steering
        optimal_strength: Best steering magnitude
        layer_effects: Per-layer steering effects
        strength_curve: Effect vs strength relationship
        successful_steers: Number of successful interventions
        total_attempts: Total steering attempts
    """
    concept: str
    optimal_layer: int
    optimal_strength: float
    layer_effects: List[LayerSteeringEffect]
    strength_curve: List[Tuple[float, float]]  # (strength, effect)
    successful_steers: int
    total_attempts: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "concept": self.concept,
            "optimal_layer": self.optimal_layer,
            "optimal_strength": self.optimal_strength,
            "layer_effects": [
                {
                    "layer": e.layer,
                    "effect_magnitude": e.effect_magnitude,
                    "output_change": e.output_change,
                    "confidence_delta": e.confidence_delta
                }
                for e in self.layer_effects
            ],
            "strength_curve": self.strength_curve,
            "successful_steers": self.successful_steers,
            "total_attempts": self.total_attempts,
            "success_rate": self.successful_steers / self.total_attempts if self.total_attempts > 0 else 0.0
        }


class ModelSteering:
    """
    Model Steering system for controlling pattern recommendation behavior.

    Implements activation engineering techniques to guide model outputs toward
    desired concepts without retraining or gradient-based optimization.
    """

    def __init__(self, model_name: str = "gpt2-small", device: str = "cpu"):
        """
        Initialize Model Steering system.

        Args:
            model_name: Name of model to load (default: gpt2-small)
            device: Device to run on (cpu/cuda)
        """
        self.model_name = model_name
        self.device = device
        self.model = None
        self.tokenizer = None
        self.n_layers = 12  # Default for GPT-2 small
        self.hidden_dim = 768  # Default for GPT-2 small

        # Steering vector cache
        self.steering_vectors: Dict[str, SteeringVector] = {}

        # Load model if TransformerLens available
        if TRANSFORMERLENS_AVAILABLE:
            self._load_model()

    def _load_model(self):
        """Load model using TransformerLens."""
        try:
            self.model = HookedTransformer.from_pretrained(
                self.model_name,
                device=self.device
            )
            self.n_layers = self.model.cfg.n_layers
            self.hidden_dim = self.model.cfg.d_model
            print(f"Model loaded: {self.model_name} ({self.n_layers} layers, {self.hidden_dim} hidden dim)")
        except Exception as e:
            print(f"Failed to load model: {e}")
            self.model = None

    def discover_steering_vector(
        self,
        positive_examples: List[str],
        negative_examples: List[str],
        layer: Optional[int] = None,
        method: str = "contrastive"
    ) -> SteeringVector:
        """
        Discover steering vector from contrastive examples.

        The steering vector is computed as the difference between average activations
        of positive examples (desired behavior) and negative examples (undesired behavior).

        Args:
            positive_examples: Examples representing desired behavior
            negative_examples: Examples representing undesired behavior
            layer: Which layer to extract from (default: middle layer)
            method: Discovery method (contrastive, pca, gradient)

        Returns:
            SteeringVector containing the discovered direction

        Example:
            ```python
            vector = steerer.discover_steering_vector(
                positive_examples=["circuit breaker", "retry backoff"],
                negative_examples=["simple cache", "basic factory"],
                layer=6
            )
            ```
        """
        if layer is None:
            layer = self.n_layers // 2  # Use middle layer by default

        # Use real model if available, otherwise mock
        if self.model is not None:
            return self._real_discover_steering_vector(
                positive_examples, negative_examples, layer, method
            )
        else:
            return self._mock_discover_steering_vector(
                positive_examples, negative_examples, layer, method
            )

    def _real_discover_steering_vector(
        self,
        positive_examples: List[str],
        negative_examples: List[str],
        layer: int,
        method: str
    ) -> SteeringVector:
        """Discover steering vector using real model."""
        # Get activations for positive examples
        pos_activations = []
        for example in positive_examples:
            tokens = self.model.to_tokens(example)
            _, cache = self.model.run_with_cache(tokens)
            # Get residual stream at specified layer
            act = cache[f"blocks.{layer}.hook_resid_post"][0, -1, :].cpu().numpy()
            pos_activations.append(act)

        # Get activations for negative examples
        neg_activations = []
        for example in negative_examples:
            tokens = self.model.to_tokens(example)
            _, cache = self.model.run_with_cache(tokens)
            act = cache[f"blocks.{layer}.hook_resid_post"][0, -1, :].cpu().numpy()
            neg_activations.append(act)

        # Compute contrastive direction
        pos_mean = np.mean(pos_activations, axis=0)
        neg_mean = np.mean(neg_activations, axis=0)
        direction = pos_mean - neg_mean

        # Normalize
        magnitude = np.linalg.norm(direction)
        direction = direction / (magnitude + 1e-8)

        concept = f"steering_layer{layer}"

        return SteeringVector(
            concept=concept,
            layer=layer,
            direction=direction,
            magnitude=float(magnitude),
            source_method=method,
            metadata={
                "n_positive_examples": len(positive_examples),
                "n_negative_examples": len(negative_examples),
                "positive_examples": positive_examples[:3],  # Store first 3
                "negative_examples": negative_examples[:3]
            }
        )

    def _mock_discover_steering_vector(
        self,
        positive_examples: List[str],
        negative_examples: List[str],
        layer: int,
        method: str
    ) -> SteeringVector:
        """Mock steering vector discovery for CPU-only testing."""
        # Generate random but consistent direction based on examples
        np.random.seed(hash(str(positive_examples + negative_examples)) % 2**32)
        direction = np.random.randn(self.hidden_dim)
        magnitude = np.linalg.norm(direction)
        direction = direction / (magnitude + 1e-8)

        concept = f"steering_layer{layer}"

        return SteeringVector(
            concept=concept,
            layer=layer,
            direction=direction,
            magnitude=float(magnitude),
            source_method=method + "_mock",
            metadata={
                "n_positive_examples": len(positive_examples),
                "n_negative_examples": len(negative_examples),
                "positive_examples": positive_examples[:3],
                "negative_examples": negative_examples[:3]
            }
        )

    def steer_generation(
        self,
        prompt: str,
        steering_vector: SteeringVector,
        layer_range: Optional[Tuple[int, int]] = None,
        strength: float = 1.0,
        max_tokens: int = 20
    ) -> SteeringResult:
        """
        Apply steering intervention to model generation.

        Args:
            prompt: Input prompt to generate from
            steering_vector: Vector to add to activations
            layer_range: Range of layers to apply steering (default: single layer)
            strength: Multiplier for steering magnitude (default: 1.0)
            max_tokens: Maximum tokens to generate

        Returns:
            SteeringResult with original and steered outputs

        Example:
            ```python
            result = steerer.steer_generation(
                prompt="Build fault-tolerant API",
                steering_vector=resilience_vector,
                layer_range=(6, 9),
                strength=2.0
            )
            print(f"Original: {result.original_output}")
            print(f"Steered: {result.steered_output}")
            ```
        """
        if layer_range is None:
            layer_range = (steering_vector.layer, steering_vector.layer + 1)

        # Use real model if available, otherwise mock
        if self.model is not None:
            return self._real_steer_generation(
                prompt, steering_vector, layer_range, strength, max_tokens
            )
        else:
            return self._mock_steer_generation(
                prompt, steering_vector, layer_range, strength, max_tokens
            )

    def _real_steer_generation(
        self,
        prompt: str,
        steering_vector: SteeringVector,
        layer_range: Tuple[int, int],
        strength: float,
        max_tokens: int
    ) -> SteeringResult:
        """Apply steering using real model."""
        # Generate without steering (baseline)
        tokens = self.model.to_tokens(prompt)
        logits_orig = self.model(tokens)
        orig_probs = torch.softmax(logits_orig[0, -1, :], dim=0)
        orig_token = torch.argmax(orig_probs).item()
        orig_output = self.model.tokenizer.decode([orig_token])
        orig_confidence = float(orig_probs[orig_token])

        # Generate with steering
        def steering_hook(activations, hook):
            """Hook to add steering vector to activations."""
            # Add steering vector to all positions
            steering_tensor = torch.from_numpy(
                steering_vector.direction * strength
            ).to(activations.device).float()
            activations[:, :, :] += steering_tensor
            return activations

        # Apply steering to specified layer range
        hooks = []
        for layer in range(layer_range[0], layer_range[1]):
            hook_name = f"blocks.{layer}.hook_resid_post"
            hooks.append((hook_name, steering_hook))

        logits_steered = self.model.run_with_hooks(tokens, fwd_hooks=hooks)
        steered_probs = torch.softmax(logits_steered[0, -1, :], dim=0)
        steered_token = torch.argmax(steered_probs).item()
        steered_output = self.model.tokenizer.decode([steered_token])
        steered_confidence = float(steered_probs[steered_token])

        # Compute behavior shift (KL divergence)
        behavior_shift = float(
            torch.sum(orig_probs * torch.log(orig_probs / (steered_probs + 1e-10) + 1e-10))
        )

        return SteeringResult(
            original_output=orig_output,
            steered_output=steered_output,
            original_confidence=orig_confidence,
            steered_confidence=steered_confidence,
            steering_vector=steering_vector,
            steering_strength=strength,
            layer_range=layer_range,
            behavior_shift=behavior_shift
        )

    def _mock_steer_generation(
        self,
        prompt: str,
        steering_vector: SteeringVector,
        layer_range: Tuple[int, int],
        strength: float,
        max_tokens: int
    ) -> SteeringResult:
        """Mock steering for CPU-only testing."""
        # Simulate steering effect based on strength
        patterns = [
            "circuit_breaker", "retry_backoff", "saga_pattern",
            "actor_model", "event_sourcing", "cache_aside"
        ]

        # Original output (random but consistent)
        np.random.seed(hash(prompt) % 2**32)
        orig_idx = np.random.randint(0, len(patterns))
        orig_output = patterns[orig_idx]
        orig_confidence = 0.6 + 0.2 * np.random.random()

        # Steered output (affected by strength)
        if strength > 1.5:
            # Strong steering changes output
            steered_idx = (orig_idx + 1) % len(patterns)
            steered_output = patterns[steered_idx]
            steered_confidence = 0.7 + 0.2 * np.random.random()
            behavior_shift = 0.4 * strength
        else:
            # Weak steering keeps output but changes confidence
            steered_output = orig_output
            steered_confidence = min(0.95, orig_confidence + 0.1 * strength)
            behavior_shift = 0.1 * strength

        return SteeringResult(
            original_output=orig_output,
            steered_output=steered_output,
            original_confidence=float(orig_confidence),
            steered_confidence=float(steered_confidence),
            steering_vector=steering_vector,
            steering_strength=strength,
            layer_range=layer_range,
            behavior_shift=float(behavior_shift)
        )

    def analyze_steering_effects(
        self,
        prompt: str,
        steering_vector: SteeringVector,
        layer_range: Optional[Tuple[int, int]] = None,
        strength_range: Tuple[float, float] = (0.5, 3.0),
        n_strength_samples: int = 5
    ) -> SteeringAnalysis:
        """
        Analyze steering effects across layers and strengths.

        Tests steering at different layers and strengths to find optimal parameters.

        Args:
            prompt: Input prompt to test on
            steering_vector: Vector to apply
            layer_range: Range of layers to test (default: all)
            strength_range: Range of strengths to test
            n_strength_samples: Number of strength values to test

        Returns:
            SteeringAnalysis with optimal parameters and per-layer effects
        """
        if layer_range is None:
            layer_range = (0, self.n_layers)

        layer_effects = []
        best_effect = 0.0
        optimal_layer = steering_vector.layer

        # Test each layer
        for layer in range(layer_range[0], layer_range[1]):
            # Create vector for this layer
            test_vector = SteeringVector(
                concept=steering_vector.concept,
                layer=layer,
                direction=steering_vector.direction,
                magnitude=steering_vector.magnitude,
                source_method=steering_vector.source_method
            )

            # Test steering
            result = self.steer_generation(
                prompt=prompt,
                steering_vector=test_vector,
                layer_range=(layer, layer + 1),
                strength=1.0
            )

            effect = LayerSteeringEffect(
                layer=layer,
                effect_magnitude=result.behavior_shift,
                output_change=(result.original_output != result.steered_output),
                confidence_delta=result.steered_confidence - result.original_confidence
            )
            layer_effects.append(effect)

            if result.behavior_shift > best_effect:
                best_effect = result.behavior_shift
                optimal_layer = layer

        # Test strength range
        strength_curve = []
        strengths = np.linspace(strength_range[0], strength_range[1], n_strength_samples)
        best_strength = 1.0
        successful_steers = 0

        for strength in strengths:
            result = self.steer_generation(
                prompt=prompt,
                steering_vector=steering_vector,
                layer_range=(optimal_layer, optimal_layer + 1),
                strength=float(strength)
            )
            strength_curve.append((float(strength), result.behavior_shift))
            if result.original_output != result.steered_output:
                successful_steers += 1
                if result.behavior_shift > best_effect:
                    best_effect = result.behavior_shift
                    best_strength = float(strength)

        return SteeringAnalysis(
            concept=steering_vector.concept,
            optimal_layer=optimal_layer,
            optimal_strength=best_strength,
            layer_effects=layer_effects,
            strength_curve=strength_curve,
            successful_steers=successful_steers,
            total_attempts=len(strengths)
        )

    def save_steering_vector(self, vector: SteeringVector, filepath: str):
        """Save steering vector to disk."""
        data = vector.to_dict()
        data["direction"] = vector.direction.tolist()  # Convert to list for JSON

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Saved steering vector to: {filepath}")

    def load_steering_vector(self, filepath: str) -> SteeringVector:
        """Load steering vector from disk."""
        with open(filepath, "r") as f:
            data = json.load(f)

        direction = np.array(data["direction"])

        return SteeringVector(
            concept=data["concept"],
            layer=data["layer"],
            direction=direction,
            magnitude=data["magnitude"],
            source_method=data["source_method"],
            metadata=data.get("metadata", {})
        )


def example_usage():
    """Example usage of Model Steering."""
    print("="*80)
    print("MODEL STEERING - Example Usage")
    print("="*80)

    # Initialize steerer
    steerer = ModelSteering(model_name="gpt2-small")

    # 1. Discover steering vector for "resilience" concept
    print("\n1. Discovering steering vector for 'resilience'...")
    resilience_vector = steerer.discover_steering_vector(
        positive_examples=[
            "circuit breaker pattern",
            "retry with exponential backoff",
            "saga pattern for distributed transactions"
        ],
        negative_examples=[
            "simple cache",
            "basic factory pattern",
            "singleton instance"
        ],
        layer=6
    )
    print(f"   Vector discovered: Layer {resilience_vector.layer}, "
          f"magnitude {resilience_vector.magnitude:.3f}")

    # 2. Apply steering to generation
    print("\n2. Applying steering to generation...")
    result = steerer.steer_generation(
        prompt="Build a fault-tolerant API client",
        steering_vector=resilience_vector,
        layer_range=(6, 9),
        strength=2.0
    )
    print(f"   Original output: {result.original_output} ({result.original_confidence:.3f})")
    print(f"   Steered output: {result.steered_output} ({result.steered_confidence:.3f})")
    print(f"   Behavior shift: {result.behavior_shift:.3f}")

    # 3. Analyze steering effects
    print("\n3. Analyzing steering effects across layers...")
    analysis = steerer.analyze_steering_effects(
        prompt="Build a fault-tolerant API client",
        steering_vector=resilience_vector,
        layer_range=(4, 10),
        strength_range=(0.5, 3.0),
        n_strength_samples=5
    )
    print(f"   Optimal layer: {analysis.optimal_layer}")
    print(f"   Optimal strength: {analysis.optimal_strength:.2f}")
    print(f"   Success rate: {analysis.successful_steers}/{analysis.total_attempts}")

    print("\n" + "="*80)
    print("Example completed successfully!")
    print("="*80)


if __name__ == "__main__":
    example_usage()
