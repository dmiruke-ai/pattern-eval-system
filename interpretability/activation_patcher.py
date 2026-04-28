"""
Activation Patching Module

Implements causal interventions to identify which attention heads and layers
are responsible for specific model behaviors (e.g., pattern selection).

Based on the activation patching technique described in:
- "Locating and Editing Factual Associations in GPT" (Meng et al., 2022)
- "Interpretability in the Wild" (Bills et al., 2023)

Key capabilities:
- Patch (ablate) specific attention heads to measure causal importance
- Identify critical heads for pattern selection tasks
- Compare head activation differences between similar tasks
- Generate causal flow diagrams showing information flow

Integrates with TransformerLens for mechanistic interventions.
"""

import sys
import os
from typing import List, Dict, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
import json
import numpy as np

# TransformerLens imports
try:
    import torch
    import transformer_lens as tl
    from transformer_lens import HookedTransformer, ActivationCache
    from transformer_lens.utils import get_act_name
    TRANSFORMERLENS_AVAILABLE = True
except ImportError:
    TRANSFORMERLENS_AVAILABLE = False
    print("Warning: TransformerLens not available. Using mock activation patching.")


@dataclass
class HeadImportance:
    """
    Importance score for a single attention head.
    """
    layer: int
    head: int
    importance: float  # 0-1, higher = more critical
    role: str  # Inferred role (e.g., "pattern_category_detection")

    # Metrics
    baseline_accuracy: float = 0.0  # Accuracy without patching
    patched_accuracy: float = 0.0   # Accuracy when this head is patched
    causal_effect: float = 0.0      # baseline_accuracy - patched_accuracy

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "layer": self.layer,
            "head": self.head,
            "importance": self.importance,
            "role": self.role,
            "baseline_accuracy": self.baseline_accuracy,
            "patched_accuracy": self.patched_accuracy,
            "causal_effect": self.causal_effect
        }


@dataclass
class CausalFlow:
    """
    Represents the causal information flow through the model.
    """
    critical_heads: List[HeadImportance] = field(default_factory=list)
    flow_description: str = ""
    layer_sequence: List[int] = field(default_factory=list)

    # Circuit composition
    circuit_components: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "critical_heads": [h.to_dict() for h in self.critical_heads],
            "flow_description": self.flow_description,
            "layer_sequence": self.layer_sequence,
            "circuit_components": self.circuit_components
        }


@dataclass
class PatchingResult:
    """
    Results from an activation patching experiment.
    """
    task: str
    prompt: str
    target_output: str

    # Head importance rankings
    head_rankings: List[HeadImportance] = field(default_factory=list)

    # Causal flow analysis
    causal_flow: Optional[CausalFlow] = None

    # Metadata
    model_name: str = ""
    num_heads_tested: int = 0
    baseline_accuracy: float = 0.0

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "task": self.task,
            "prompt": self.prompt,
            "target_output": self.target_output,
            "head_rankings": [h.to_dict() for h in self.head_rankings],
            "causal_flow": self.causal_flow.to_dict() if self.causal_flow else None,
            "model_name": self.model_name,
            "num_heads_tested": self.num_heads_tested,
            "baseline_accuracy": self.baseline_accuracy
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON"""
        return json.dumps(self.to_dict(), indent=indent)


class ActivationPatcher:
    """
    Performs activation patching experiments to identify causal components.

    Activation patching (also called "causal scrubbing" or "path patching")
    works by:
    1. Running the model normally on a prompt (baseline)
    2. Running the model with specific components "knocked out" (patched)
    3. Measuring the change in output to quantify causal importance
    """

    def __init__(
        self,
        model: Optional[Any] = None,
        model_name: str = "gpt2-small",
        device: str = "cpu"
    ):
        """
        Initialize activation patcher.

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
        """Load transformer model with hooks"""
        try:
            print(f"Loading model: {self.model_name}...")
            self.model = HookedTransformer.from_pretrained(
                self.model_name,
                device=self.device
            )
            print(f"Model loaded: {self.model.cfg.n_layers} layers, {self.model.cfg.n_heads} heads per layer")
        except Exception as e:
            print(f"Warning: Could not load model: {e}")
            print("Using mock patching instead")

    def patch_head(
        self,
        prompt: str,
        layer_idx: int,
        head_idx: int,
        target_output: str,
        metric_fn: Optional[Callable] = None
    ) -> float:
        """
        Patch (ablate) a specific attention head and measure impact.

        Args:
            prompt: Input prompt
            layer_idx: Layer index to patch
            head_idx: Head index to patch
            target_output: Expected output to measure against
            metric_fn: Custom metric function (default: exact match)

        Returns:
            Causal importance score (0-1)
            - 0 = head is irrelevant
            - 1 = head is critical (output completely changes when patched)
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            return self._mock_patch_head(layer_idx, head_idx)

        # Default metric: exact token match
        if metric_fn is None:
            metric_fn = lambda output, target: 1.0 if output == target else 0.0

        # 1. Baseline run (no patching)
        baseline_output = self._generate(prompt)
        baseline_score = metric_fn(baseline_output, target_output)

        # 2. Patched run (zero out this head's output)
        patched_output = self._generate_with_patch(
            prompt,
            layer_idx,
            head_idx
        )
        patched_score = metric_fn(patched_output, target_output)

        # 3. Calculate causal importance
        causal_importance = abs(baseline_score - patched_score)

        return causal_importance

    def find_critical_heads(
        self,
        prompt: str,
        target_output: str,
        threshold: float = 0.1,
        top_k: int = 10
    ) -> List[HeadImportance]:
        """
        Identify which attention heads are critical for a task.

        Args:
            prompt: Input prompt
            target_output: Expected output
            threshold: Minimum importance to be considered "critical"
            top_k: Return top-K most important heads

        Returns:
            List of HeadImportance objects, sorted by importance
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            return self._mock_find_critical_heads(top_k)

        head_importances = []

        # Get baseline accuracy
        baseline_output = self._generate(prompt)
        baseline_correct = (baseline_output == target_output)

        # Test each head
        n_layers = self.model.cfg.n_layers
        n_heads = self.model.cfg.n_heads

        print(f"Testing {n_layers} layers × {n_heads} heads = {n_layers * n_heads} heads...")

        for layer_idx in range(n_layers):
            for head_idx in range(n_heads):
                # Patch this head
                importance = self.patch_head(
                    prompt,
                    layer_idx,
                    head_idx,
                    target_output
                )

                if importance >= threshold:
                    # Infer role based on layer position
                    role = self._infer_head_role(layer_idx, head_idx, n_layers)

                    head_importances.append(HeadImportance(
                        layer=layer_idx,
                        head=head_idx,
                        importance=importance,
                        role=role,
                        baseline_accuracy=1.0 if baseline_correct else 0.0,
                        patched_accuracy=max(0.0, (1.0 if baseline_correct else 0.0) - importance),
                        causal_effect=importance
                    ))

        # Sort by importance
        head_importances.sort(key=lambda h: h.importance, reverse=True)

        return head_importances[:top_k]

    def compare_patterns(
        self,
        pattern_a_prompt: str,
        pattern_a_output: str,
        pattern_b_prompt: str,
        pattern_b_output: str
    ) -> Dict[str, Any]:
        """
        Find which heads differentiate between two patterns.

        Args:
            pattern_a_prompt: Prompt for pattern A
            pattern_a_output: Expected output for pattern A
            pattern_b_prompt: Prompt for pattern B
            pattern_b_output: Expected output for pattern B

        Returns:
            Dictionary with:
            - heads_for_a: Heads critical for pattern A
            - heads_for_b: Heads critical for pattern B
            - shared_heads: Heads used by both patterns
            - differentiating_heads: Heads that distinguish A from B
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            return self._mock_compare_patterns()

        # Find critical heads for each pattern
        heads_a = self.find_critical_heads(pattern_a_prompt, pattern_a_output)
        heads_b = self.find_critical_heads(pattern_b_prompt, pattern_b_output)

        # Convert to sets for comparison
        heads_a_set = {(h.layer, h.head) for h in heads_a}
        heads_b_set = {(h.layer, h.head) for h in heads_b}

        # Find overlaps and differences
        shared = heads_a_set & heads_b_set
        only_a = heads_a_set - heads_b_set
        only_b = heads_b_set - heads_a_set

        return {
            "heads_for_a": [h.to_dict() for h in heads_a if (h.layer, h.head) in only_a],
            "heads_for_b": [h.to_dict() for h in heads_b if (h.layer, h.head) in only_b],
            "shared_heads": [h.to_dict() for h in heads_a if (h.layer, h.head) in shared],
            "differentiating_heads": [
                h.to_dict() for h in heads_a + heads_b
                if (h.layer, h.head) in (only_a | only_b)
            ],
            "pattern_a": pattern_a_output,
            "pattern_b": pattern_b_output,
            "num_shared": len(shared),
            "num_differentiating": len(only_a) + len(only_b)
        }

    def analyze_causal_flow(
        self,
        prompt: str,
        target_output: str
    ) -> CausalFlow:
        """
        Analyze the full causal flow through the model.

        Returns:
            CausalFlow object describing information flow
        """
        critical_heads = self.find_critical_heads(prompt, target_output)

        # Build causal flow description
        if not critical_heads:
            flow_desc = "No clear causal flow detected"
            layer_seq = []
        else:
            # Sort heads by layer
            sorted_heads = sorted(critical_heads, key=lambda h: h.layer)
            layer_seq = list(set(h.layer for h in sorted_heads))

            # Build flow description
            flow_parts = []
            for layer in layer_seq:
                layer_heads = [h for h in sorted_heads if h.layer == layer]
                head_roles = [h.role for h in layer_heads]
                flow_parts.append(f"Layer {layer} ({', '.join(head_roles)})")

            flow_desc = " → ".join(flow_parts) + " → final_output"

        return CausalFlow(
            critical_heads=critical_heads,
            flow_description=flow_desc,
            layer_sequence=layer_seq,
            circuit_components=[
                {
                    "layer": h.layer,
                    "head": h.head,
                    "role": h.role,
                    "importance": h.importance
                }
                for h in critical_heads
            ]
        )

    def run_patching_experiment(
        self,
        task: str,
        prompt: str,
        target_output: str
    ) -> PatchingResult:
        """
        Run a complete activation patching experiment.

        Args:
            task: Task description (e.g., "pattern_selection")
            prompt: Input prompt
            target_output: Expected output

        Returns:
            PatchingResult with complete analysis
        """
        # Find critical heads
        head_rankings = self.find_critical_heads(prompt, target_output)

        # Analyze causal flow
        causal_flow = self.analyze_causal_flow(prompt, target_output)

        # Get baseline accuracy
        if TRANSFORMERLENS_AVAILABLE and self.model is not None:
            baseline_output = self._generate(prompt)
            baseline_acc = 1.0 if baseline_output == target_output else 0.0
        else:
            baseline_acc = 0.85  # Mock

        return PatchingResult(
            task=task,
            prompt=prompt,
            target_output=target_output,
            head_rankings=head_rankings,
            causal_flow=causal_flow,
            model_name=self.model_name,
            num_heads_tested=len(head_rankings),
            baseline_accuracy=baseline_acc
        )

    # ============ Helper Methods ============

    def _generate(self, prompt: str) -> str:
        """Generate output from model"""
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            return "circuit_breaker"  # Mock output

        tokens = self.model.to_tokens(prompt)
        logits = self.model(tokens)

        # Get top prediction
        next_token_logits = logits[0, -1, :]
        next_token = torch.argmax(next_token_logits).item()

        return self.model.to_string(next_token)

    def _generate_with_patch(
        self,
        prompt: str,
        layer_idx: int,
        head_idx: int
    ) -> str:
        """Generate output with a specific head patched out"""
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            return "retry_backoff"  # Mock output (different from baseline)

        # Define hook to zero out specific head
        def patch_hook(activations, hook):
            # activations shape: [batch, pos, head, d_head]
            activations[:, :, head_idx, :] = 0.0
            return activations

        # Get attention hook name for this layer
        hook_name = get_act_name("z", layer_idx)

        # Run with hook
        tokens = self.model.to_tokens(prompt)
        logits = self.model.run_with_hooks(
            tokens,
            fwd_hooks=[(hook_name, patch_hook)]
        )

        # Get top prediction
        next_token_logits = logits[0, -1, :]
        next_token = torch.argmax(next_token_logits).item()

        return self.model.to_string(next_token)

    def _infer_head_role(self, layer_idx: int, head_idx: int, total_layers: int) -> str:
        """Infer the role of a head based on its position"""
        layer_fraction = layer_idx / total_layers

        if layer_fraction < 0.3:
            return "input_processing"
        elif layer_fraction < 0.6:
            return "pattern_category_detection"
        elif layer_fraction < 0.8:
            return "constraint_checking"
        else:
            return "output_generation"

    # ============ Mock Methods (for testing without model) ============

    def _mock_patch_head(self, layer_idx: int, head_idx: int) -> float:
        """Mock patching for demonstration"""
        # Simulate that middle layers are more important
        layer_importance = 1.0 - abs((layer_idx - 6) / 6)
        noise = np.random.uniform(0.0, 0.3)
        return max(0.0, min(1.0, layer_importance + noise))

    def _mock_find_critical_heads(self, top_k: int) -> List[HeadImportance]:
        """Mock critical heads for demonstration"""
        mock_heads = [
            HeadImportance(
                layer=8,
                head=3,
                importance=0.89,
                role="pattern_category_detection",
                baseline_accuracy=0.95,
                patched_accuracy=0.06,
                causal_effect=0.89
            ),
            HeadImportance(
                layer=10,
                head=1,
                importance=0.76,
                role="constraint_checking",
                baseline_accuracy=0.95,
                patched_accuracy=0.19,
                causal_effect=0.76
            ),
            HeadImportance(
                layer=6,
                head=5,
                importance=0.62,
                role="pattern_category_detection",
                baseline_accuracy=0.95,
                patched_accuracy=0.33,
                causal_effect=0.62
            ),
            HeadImportance(
                layer=11,
                head=2,
                importance=0.54,
                role="output_generation",
                baseline_accuracy=0.95,
                patched_accuracy=0.41,
                causal_effect=0.54
            ),
            HeadImportance(
                layer=7,
                head=0,
                importance=0.48,
                role="pattern_category_detection",
                baseline_accuracy=0.95,
                patched_accuracy=0.47,
                causal_effect=0.48
            )
        ]

        return mock_heads[:top_k]

    def _mock_compare_patterns(self) -> Dict[str, Any]:
        """Mock pattern comparison"""
        return {
            "heads_for_a": [
                {"layer": 8, "head": 3, "importance": 0.89, "role": "error_handling_detection"},
                {"layer": 9, "head": 1, "importance": 0.72, "role": "resilience_check"}
            ],
            "heads_for_b": [
                {"layer": 7, "head": 2, "importance": 0.81, "role": "concurrency_detection"},
                {"layer": 10, "head": 4, "importance": 0.68, "role": "state_management"}
            ],
            "shared_heads": [
                {"layer": 6, "head": 0, "importance": 0.65, "role": "input_processing"},
                {"layer": 11, "head": 2, "importance": 0.58, "role": "output_generation"}
            ],
            "differentiating_heads": [
                {"layer": 8, "head": 3, "importance": 0.89, "role": "error_handling_detection"},
                {"layer": 7, "head": 2, "importance": 0.81, "role": "concurrency_detection"}
            ],
            "pattern_a": "circuit_breaker",
            "pattern_b": "actor_model",
            "num_shared": 2,
            "num_differentiating": 4
        }


def main():
    """Demo of activation patching"""
    print("=" * 70)
    print("ACTIVATION PATCHING DEMO")
    print("=" * 70)

    # Create patcher (without loading actual model for demo)
    patcher = ActivationPatcher(
        model_name="gpt2-small",
        device="cpu"
    )

    # Test prompt
    prompt = "Build a resilient API client that handles failures"
    target_output = "circuit_breaker"

    print(f"\nPrompt: {prompt}")
    print(f"Target output: {target_output}\n")

    # Run patching experiment
    result = patcher.run_patching_experiment(
        task="pattern_selection",
        prompt=prompt,
        target_output=target_output
    )

    # Display results
    print("CRITICAL HEADS IDENTIFIED:")
    for head in result.head_rankings[:5]:
        print(f"  Layer {head.layer}, Head {head.head}:")
        print(f"    Importance: {head.importance:.3f}")
        print(f"    Role: {head.role}")
        print(f"    Causal effect: {head.causal_effect:.3f}")
        print()

    if result.causal_flow:
        print("CAUSAL FLOW:")
        print(f"  {result.causal_flow.flow_description}")
        print()

    # Save results
    output_file = "activation_patching_demo.json"
    with open(output_file, 'w') as f:
        f.write(result.to_json())
    print(f"Full results saved to: {output_file}")

    # Test pattern comparison
    print("\n" + "=" * 70)
    print("PATTERN COMPARISON DEMO")
    print("=" * 70)

    comparison = patcher.compare_patterns(
        pattern_a_prompt="Build resilient API with error handling",
        pattern_a_output="circuit_breaker",
        pattern_b_prompt="Build concurrent system with message passing",
        pattern_b_output="actor_model"
    )

    print(f"\nComparing: {comparison['pattern_a']} vs {comparison['pattern_b']}")
    print(f"Shared heads: {comparison['num_shared']}")
    print(f"Differentiating heads: {comparison['num_differentiating']}")
    print("\nTop differentiating heads:")
    for head in comparison['differentiating_heads'][:3]:
        print(f"  Layer {head['layer']}, Head {head['head']}: {head['role']}")


if __name__ == "__main__":
    main()
