"""
Tuned Lens Module

Implements the Tuned Lens technique to decode intermediate layer activations
and see what the model is "thinking" at each layer before the final output.

Based on research from:
- "Eliciting Latent Predictions from Transformers with the Tuned Lens" (Belrose et al., 2023)
- "Interpreting GPT: The Logit Lens" (nostalgebraist, 2020)

Key capabilities:
- Train affine transformations (tuned lens) for each layer
- Decode intermediate activations to vocabulary space
- Track decision-making across layers
- Identify when model commits to output
- Debug reasoning process

Applications:
- Debug pattern selection reasoning
- Find where model goes wrong
- Identify decision points
- Understand information flow

Integrates with TransformerLens for activation extraction.
"""

import sys
import os
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
import json
import numpy as np

# Machine learning imports
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Using mock tuned lens.")

# TransformerLens imports
try:
    import transformer_lens as tl
    from transformer_lens import HookedTransformer, ActivationCache
    TRANSFORMERLENS_AVAILABLE = True
except ImportError:
    TRANSFORMERLENS_AVAILABLE = False
    print("Warning: TransformerLens not available. Using mock tuned lens.")


@dataclass
class LayerPrediction:
    """
    Prediction at a specific layer.
    """
    layer: int
    top_predictions: List[Tuple[str, float]] = field(default_factory=list)
    prediction: str = ""
    confidence: float = 0.0

    # Analysis
    matches_final: bool = False
    confidence_change: float = 0.0

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "layer": self.layer,
            "prediction": self.prediction,
            "confidence": self.confidence,
            "top_predictions": [
                {"token": tok, "prob": prob}
                for tok, prob in self.top_predictions
            ],
            "matches_final": self.matches_final,
            "confidence_change": self.confidence_change
        }


@dataclass
class ReasoningTrace:
    """
    Complete reasoning trace across layers.
    """
    prompt: str
    final_output: str
    final_confidence: float

    # Layer-by-layer predictions
    layer_predictions: List[LayerPrediction] = field(default_factory=list)

    # Analysis
    decision_layer: int = -1
    alternative_considered: List[str] = field(default_factory=list)
    reasoning_pattern: str = "unknown"

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "prompt": self.prompt,
            "final_output": self.final_output,
            "final_confidence": self.final_confidence,
            "layer_predictions": [p.to_dict() for p in self.layer_predictions],
            "decision_layer": self.decision_layer,
            "alternative_considered": self.alternative_considered,
            "reasoning_pattern": self.reasoning_pattern
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON"""
        return json.dumps(self.to_dict(), indent=indent)


@dataclass
class DecisionPoint:
    """
    Point where model commits to a specific output.
    """
    layer: int
    decision: str
    confidence: float
    alternative_rejected: Optional[str] = None
    confidence_gap: float = 0.0

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "layer": self.layer,
            "decision": self.decision,
            "confidence": self.confidence,
            "alternative_rejected": self.alternative_rejected,
            "confidence_gap": self.confidence_gap
        }


class AffineTransform(nn.Module):
    """
    Learnable affine transformation for tuned lens.

    Maps layer activations to vocabulary space.
    """

    def __init__(self, input_dim: int, output_dim: int):
        """
        Initialize affine transform.

        Args:
            input_dim: Hidden dimension
            output_dim: Vocabulary size
        """
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        """Forward pass"""
        return self.linear(x)


class TunedLens:
    """
    Implements tuned lens to decode intermediate activations.

    Trains an affine transformation for each layer to project
    activations into vocabulary space.
    """

    def __init__(
        self,
        model: Optional[Any] = None,
        model_name: str = "gpt2-small",
        device: str = "cpu"
    ):
        """
        Initialize tuned lens.

        Args:
            model: Pre-loaded HookedTransformer model
            model_name: Model name to load if model not provided
            device: "cpu" or "cuda"
        """
        self.model_name = model_name
        self.device = device
        self.model = model
        self.lenses = {}  # layer -> AffineTransform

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
            print("Using mock tuned lens instead")

    def train_lens(
        self,
        training_prompts: List[str],
        layer_idx: int,
        epochs: int = 10,
        learning_rate: float = 0.001
    ):
        """
        Train affine transformation for a specific layer.

        Args:
            training_prompts: Prompts to train on
            layer_idx: Layer to train lens for
            epochs: Number of training epochs
            learning_rate: Learning rate
        """
        if not TRANSFORMERLENS_AVAILABLE or not TORCH_AVAILABLE or self.model is None:
            print(f"Mock: Training lens for layer {layer_idx}...")
            return

        hidden_dim = self.model.cfg.d_model
        vocab_size = self.model.cfg.d_vocab

        # Initialize lens
        lens = AffineTransform(hidden_dim, vocab_size).to(self.device)
        optimizer = optim.Adam(lens.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        # Training loop
        for epoch in range(epochs):
            total_loss = 0.0

            for prompt in training_prompts:
                tokens = self.model.to_tokens(prompt)
                logits, cache = self.model.run_with_cache(tokens)

                # Get layer activation
                layer_activation = cache[f"blocks.{layer_idx}.hook_resid_post"]

                # Get true next token logits
                true_logits = logits[0, -1, :]

                # Predict with lens
                lens_logits = lens(layer_activation[0, -1, :])

                # Loss: match true logits distribution
                loss = criterion(
                    lens_logits.unsqueeze(0),
                    true_logits.argmax().unsqueeze(0)
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            if epoch % 5 == 0:
                print(f"Epoch {epoch}: Loss = {total_loss / len(training_prompts):.4f}")

        # Store trained lens
        self.lenses[layer_idx] = lens

    def train_all_lenses(
        self,
        training_prompts: List[str],
        epochs: int = 10
    ):
        """
        Train lenses for all layers.

        Args:
            training_prompts: Prompts to train on
            epochs: Number of training epochs
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            print("Mock: Training all lenses...")
            n_layers = 12
        else:
            n_layers = self.model.cfg.n_layers

        print(f"Training lenses for {n_layers} layers...")

        for layer_idx in range(n_layers):
            print(f"\nLayer {layer_idx}:")
            self.train_lens(training_prompts, layer_idx, epochs=epochs)

        print("\nAll lenses trained!")

    def get_intermediate_predictions(
        self,
        prompt: str,
        top_k: int = 5
    ) -> Dict[int, LayerPrediction]:
        """
        Get predictions at each layer.

        Args:
            prompt: Input prompt
            top_k: Number of top predictions to return per layer

        Returns:
            Dictionary mapping layer -> LayerPrediction
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            return self._mock_get_intermediate_predictions(prompt, top_k)

        tokens = self.model.to_tokens(prompt)
        logits, cache = self.model.run_with_cache(tokens)

        # Final prediction
        final_logits = logits[0, -1, :]
        final_probs = torch.softmax(final_logits, dim=-1)
        final_token_idx = final_logits.argmax().item()
        final_output = self.model.to_string(final_token_idx)
        final_confidence = final_probs[final_token_idx].item()

        predictions = {}

        for layer_idx in range(self.model.cfg.n_layers):
            # Get layer activation
            layer_activation = cache[f"blocks.{layer_idx}.hook_resid_post"]
            activation_vector = layer_activation[0, -1, :]

            # Decode with lens (if trained) or use logit lens
            if layer_idx in self.lenses:
                layer_logits = self.lenses[layer_idx](activation_vector)
            else:
                # Logit lens: directly project through unembedding
                layer_logits = self.model.unembed(activation_vector)

            # Get top-k predictions
            layer_probs = torch.softmax(layer_logits, dim=-1)
            top_probs, top_indices = torch.topk(layer_probs, top_k)

            top_predictions = [
                (self.model.to_string(idx.item()), prob.item())
                for idx, prob in zip(top_indices, top_probs)
            ]

            # Create layer prediction
            pred = LayerPrediction(
                layer=layer_idx,
                top_predictions=top_predictions,
                prediction=top_predictions[0][0],
                confidence=top_predictions[0][1],
                matches_final=(top_predictions[0][0] == final_output)
            )

            predictions[layer_idx] = pred

        return predictions

    def find_decision_layer(
        self,
        prompt: str,
        target_pattern: str,
        confidence_threshold: float = 0.7
    ) -> Optional[DecisionPoint]:
        """
        Find at what layer the model committed to a decision.

        Args:
            prompt: Input prompt
            target_pattern: Target output pattern
            confidence_threshold: Minimum confidence to consider "decided"

        Returns:
            DecisionPoint or None if no clear decision
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            return self._mock_find_decision_layer(target_pattern)

        predictions = self.get_intermediate_predictions(prompt)

        # Find first layer where target appears with high confidence
        for layer_idx in sorted(predictions.keys()):
            pred = predictions[layer_idx]

            if pred.prediction == target_pattern and pred.confidence >= confidence_threshold:
                # Found decision point
                # Check if there was an alternative
                alternative = None
                if len(pred.top_predictions) > 1:
                    alternative = pred.top_predictions[1][0]

                confidence_gap = pred.confidence - pred.top_predictions[1][1] if len(pred.top_predictions) > 1 else pred.confidence

                return DecisionPoint(
                    layer=layer_idx,
                    decision=target_pattern,
                    confidence=pred.confidence,
                    alternative_rejected=alternative,
                    confidence_gap=confidence_gap
                )

        return None

    def trace_reasoning(
        self,
        prompt: str
    ) -> ReasoningTrace:
        """
        Generate complete reasoning trace across layers.

        Args:
            prompt: Input prompt

        Returns:
            ReasoningTrace with layer-by-layer predictions
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            return self._mock_trace_reasoning(prompt)

        # Get intermediate predictions
        predictions_dict = self.get_intermediate_predictions(prompt)
        predictions = [predictions_dict[i] for i in sorted(predictions_dict.keys())]

        # Final prediction
        final_pred = predictions[-1]

        # Build trace
        trace = ReasoningTrace(
            prompt=prompt,
            final_output=final_pred.prediction,
            final_confidence=final_pred.confidence,
            layer_predictions=predictions
        )

        # Find decision layer
        for i, pred in enumerate(predictions):
            pred.matches_final = (pred.prediction == final_pred.prediction)

            if pred.matches_final and pred.confidence > 0.5:
                if trace.decision_layer == -1:
                    trace.decision_layer = pred.layer

        # Find alternatives considered
        all_predictions = set()
        for pred in predictions:
            all_predictions.add(pred.prediction)

        trace.alternative_considered = [
            p for p in all_predictions
            if p != final_pred.prediction
        ]

        # Analyze reasoning pattern
        trace.reasoning_pattern = self._analyze_reasoning_pattern(predictions)

        return trace

    def _analyze_reasoning_pattern(
        self,
        predictions: List[LayerPrediction]
    ) -> str:
        """Analyze how reasoning progresses"""
        if not predictions:
            return "unknown"

        final_output = predictions[-1].prediction

        # Count how many layers predicted the final output
        matches = sum(1 for p in predictions if p.prediction == final_output)

        if matches == len(predictions):
            return "consistent"
        elif matches > len(predictions) * 0.7:
            return "mostly_stable"
        elif matches > len(predictions) * 0.3:
            return "converging"
        else:
            return "uncertain"

    # ============ Mock Methods ============

    def _mock_get_intermediate_predictions(
        self,
        prompt: str,
        top_k: int
    ) -> Dict[int, LayerPrediction]:
        """Mock intermediate predictions"""
        predictions = {}

        # Simulate convergence to "circuit_breaker"
        patterns = ["retry", "circuit_breaker", "saga_pattern"]

        for layer in range(12):
            # Gradually converge to circuit_breaker
            if layer < 4:
                pred = "retry"
                conf = 0.4
            elif layer < 8:
                pred = "circuit_breaker"
                conf = 0.5 + (layer - 4) * 0.1
            else:
                pred = "circuit_breaker"
                conf = 0.85

            top_predictions = [
                (pred, conf),
                (patterns[(layer + 1) % 3], 0.3),
                (patterns[(layer + 2) % 3], 0.2)
            ]

            predictions[layer] = LayerPrediction(
                layer=layer,
                top_predictions=top_predictions,
                prediction=pred,
                confidence=conf,
                matches_final=(pred == "circuit_breaker")
            )

        return predictions

    def _mock_find_decision_layer(
        self,
        target_pattern: str
    ) -> DecisionPoint:
        """Mock decision layer finding"""
        return DecisionPoint(
            layer=8,
            decision=target_pattern,
            confidence=0.85,
            alternative_rejected="retry_backoff",
            confidence_gap=0.55
        )

    def _mock_trace_reasoning(
        self,
        prompt: str
    ) -> ReasoningTrace:
        """Mock reasoning trace"""
        predictions = list(self._mock_get_intermediate_predictions(prompt, 3).values())

        return ReasoningTrace(
            prompt=prompt,
            final_output="circuit_breaker",
            final_confidence=0.85,
            layer_predictions=predictions,
            decision_layer=8,
            alternative_considered=["retry_backoff", "saga_pattern"],
            reasoning_pattern="converging"
        )


def main():
    """Demo of tuned lens"""
    print("=" * 70)
    print("TUNED LENS DEMO")
    print("=" * 70)

    # Create tuned lens
    lens = TunedLens(
        model_name="gpt2-small",
        device="cpu"
    )

    # Test prompt
    prompt = "Build a resilient API client with retry logic and circuit breaker"

    print(f"\nPrompt: {prompt}\n")

    # Get intermediate predictions
    print("INTERMEDIATE PREDICTIONS (Layer-by-Layer):")
    print("-" * 70)

    predictions = lens.get_intermediate_predictions(prompt, top_k=3)

    for layer in sorted(predictions.keys()):
        pred = predictions[layer]
        match_symbol = "✓" if pred.matches_final else " "
        print(f"Layer {layer:2d} [{match_symbol}]: {pred.prediction} ({pred.confidence:.3f})")

        if layer % 3 == 0:  # Show top-3 every 3 layers
            for token, prob in pred.top_predictions[:3]:
                print(f"          {token}: {prob:.3f}")
            print()

    # Find decision layer
    print("\n" + "=" * 70)
    print("DECISION POINT ANALYSIS")
    print("=" * 70)

    decision = lens.find_decision_layer(prompt, "circuit_breaker")

    if decision:
        print(f"\nDecision made at layer: {decision.layer}")
        print(f"Decision: {decision.decision}")
        print(f"Confidence: {decision.confidence:.3f}")
        if decision.alternative_rejected:
            print(f"Alternative rejected: {decision.alternative_rejected}")
            print(f"Confidence gap: {decision.confidence_gap:.3f}")

    # Complete reasoning trace
    print("\n" + "=" * 70)
    print("REASONING TRACE")
    print("=" * 70)

    trace = lens.trace_reasoning(prompt)

    print(f"\nFinal output: {trace.final_output}")
    print(f"Final confidence: {trace.final_confidence:.3f}")
    print(f"Decision layer: {trace.decision_layer}")
    print(f"Reasoning pattern: {trace.reasoning_pattern}")

    if trace.alternative_considered:
        print(f"Alternatives considered: {', '.join(trace.alternative_considered)}")

    # Save results
    output_file = "tuned_lens_demo.json"
    with open(output_file, 'w') as f:
        f.write(trace.to_json())
    print(f"\nFull trace saved to: {output_file}")


if __name__ == "__main__":
    main()
