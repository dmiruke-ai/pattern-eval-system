"""
Probing Classifiers Module

Implements linear probes to test what knowledge exists in model layers.
Probing tests if specific concepts (e.g., "pattern type", "constraint satisfied")
can be extracted from layer activations without explicit generation.

Based on research from:
- "What Does BERT Learn About the Structure of Language?" (Jawahar et al., 2019)
- "A Structural Probe for Finding Syntax in Word Representations" (Hewitt & Manning, 2019)
- "Designing and Interpreting Probes with Control Tasks" (Hewitt & Liang, 2019)

Key capabilities:
- Train linear probes on layer activations
- Test layer-by-layer concept understanding
- Track knowledge progression across layers
- Identify which layers encode which concepts

Concepts tested:
- Pattern category (error_handling, concurrency, etc.)
- Problem type detection
- Constraint satisfaction
- Pattern relationships (requires, conflicts_with)
- Implementation complexity

Integrates with TransformerLens for activation extraction.
"""

import sys
import os
from typing import List, Dict, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
import json
import numpy as np

# Machine learning imports
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available. Using mock probing.")

# TransformerLens imports
try:
    import torch
    import transformer_lens as tl
    from transformer_lens import HookedTransformer, ActivationCache
    from transformer_lens.utils import get_act_name
    TRANSFORMERLENS_AVAILABLE = True
except ImportError:
    TRANSFORMERLENS_AVAILABLE = False
    print("Warning: TransformerLens not available. Using mock probing.")


class ConceptType(Enum):
    """Types of concepts that can be probed."""
    PATTERN_CATEGORY = "pattern_category"
    PROBLEM_TYPE = "problem_type"
    CONSTRAINT_SATISFIED = "constraint_satisfied"
    REQUIRES_RELATIONSHIP = "requires_relationship"
    COMPLEXITY_LEVEL = "complexity_level"
    ERROR_HANDLING = "error_handling"
    CONCURRENCY = "concurrency"
    STATE_MANAGEMENT = "state_management"


@dataclass
class ProbeResult:
    """
    Results from a single probe test.
    """
    layer: int
    concept: str
    accuracy: float
    f1_score: float

    # Detailed metrics
    num_samples: int = 0
    num_classes: int = 0

    # Classification details
    predictions: List[str] = field(default_factory=list)
    true_labels: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "layer": self.layer,
            "concept": self.concept,
            "accuracy": self.accuracy,
            "f1_score": self.f1_score,
            "num_samples": self.num_samples,
            "num_classes": self.num_classes,
            "confusion_matrix": self._compute_confusion_matrix() if self.predictions else None
        }

    def _compute_confusion_matrix(self) -> Dict[str, Dict[str, int]]:
        """Compute confusion matrix"""
        matrix = {}
        for true_label, pred_label in zip(self.true_labels, self.predictions):
            if true_label not in matrix:
                matrix[true_label] = {}
            if pred_label not in matrix[true_label]:
                matrix[true_label][pred_label] = 0
            matrix[true_label][pred_label] += 1
        return matrix


@dataclass
class KnowledgeProgression:
    """
    Tracks how a concept is learned across layers.
    """
    concept: str
    layer_accuracies: List[Tuple[int, float]] = field(default_factory=list)

    # Analysis
    best_layer: int = -1
    best_accuracy: float = 0.0
    learning_pattern: str = "unknown"  # "early", "middle", "late", "distributed"

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "concept": self.concept,
            "layer_accuracies": [
                {"layer": layer, "accuracy": acc}
                for layer, acc in self.layer_accuracies
            ],
            "best_layer": self.best_layer,
            "best_accuracy": self.best_accuracy,
            "learning_pattern": self.learning_pattern
        }


@dataclass
class ProbeTrainingResult:
    """
    Results from training a probe.
    """
    concept: str
    layer: int
    train_accuracy: float
    test_accuracy: float
    probe_weights: Optional[np.ndarray] = None

    # Training details
    num_train_samples: int = 0
    num_test_samples: int = 0
    classes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "concept": self.concept,
            "layer": self.layer,
            "train_accuracy": self.train_accuracy,
            "test_accuracy": self.test_accuracy,
            "num_train_samples": self.num_train_samples,
            "num_test_samples": self.num_test_samples,
            "num_classes": len(self.classes),
            "classes": self.classes
        }


@dataclass
class ProbingAnalysisResult:
    """
    Complete probing analysis result.
    """
    model_name: str = ""
    concepts_tested: List[str] = field(default_factory=list)

    # Per-layer probe results
    probe_results: List[ProbeResult] = field(default_factory=list)

    # Knowledge progression
    progressions: List[KnowledgeProgression] = field(default_factory=list)

    # Summary
    best_probes: Dict[str, ProbeResult] = field(default_factory=dict)
    layer_specialization: Dict[int, List[str]] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "model_name": self.model_name,
            "concepts_tested": self.concepts_tested,
            "probe_results": [p.to_dict() for p in self.probe_results],
            "progressions": [p.to_dict() for p in self.progressions],
            "best_probes": {
                concept: probe.to_dict()
                for concept, probe in self.best_probes.items()
            },
            "layer_specialization": self.layer_specialization
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON"""
        return json.dumps(self.to_dict(), indent=indent)


class LinearProbe:
    """
    A linear probe for extracting concepts from layer activations.

    Uses logistic regression to predict concepts from hidden states.
    """

    def __init__(self, layer_idx: int, concept: str):
        """
        Initialize probe.

        Args:
            layer_idx: Layer to probe
            concept: Concept to extract
        """
        self.layer_idx = layer_idx
        self.concept = concept
        self.classifier = None
        self.classes = []

        if SKLEARN_AVAILABLE:
            # Logistic regression with regularization
            self.classifier = LogisticRegression(
                max_iter=1000,
                random_state=42
            )

    def train(
        self,
        activations: np.ndarray,
        labels: np.ndarray
    ) -> ProbeTrainingResult:
        """
        Train probe on activations.

        Args:
            activations: Shape [num_samples, hidden_dim]
            labels: Shape [num_samples]

        Returns:
            ProbeTrainingResult with training metrics
        """
        if not SKLEARN_AVAILABLE or self.classifier is None:
            return self._mock_train(labels)

        # Split train/test
        X_train, X_test, y_train, y_test = train_test_split(
            activations, labels,
            test_size=0.2,
            random_state=42,
            stratify=labels
        )

        # Train
        self.classifier.fit(X_train, y_train)
        self.classes = list(self.classifier.classes_)

        # Evaluate
        train_acc = self.classifier.score(X_train, y_train)
        test_acc = self.classifier.score(X_test, y_test)

        return ProbeTrainingResult(
            concept=self.concept,
            layer=self.layer_idx,
            train_accuracy=train_acc,
            test_accuracy=test_acc,
            probe_weights=self.classifier.coef_,
            num_train_samples=len(X_train),
            num_test_samples=len(X_test),
            classes=self.classes
        )

    def test(
        self,
        activations: np.ndarray,
        labels: np.ndarray
    ) -> ProbeResult:
        """
        Test probe on new activations.

        Args:
            activations: Shape [num_samples, hidden_dim]
            labels: Shape [num_samples]

        Returns:
            ProbeResult with test metrics
        """
        if not SKLEARN_AVAILABLE or self.classifier is None:
            return self._mock_test(labels)

        # Predict
        predictions = self.classifier.predict(activations)

        # Metrics
        accuracy = accuracy_score(labels, predictions)
        f1 = f1_score(labels, predictions, average='weighted')

        return ProbeResult(
            layer=self.layer_idx,
            concept=self.concept,
            accuracy=accuracy,
            f1_score=f1,
            num_samples=len(labels),
            num_classes=len(self.classes),
            predictions=list(predictions),
            true_labels=list(labels)
        )

    def _mock_train(self, labels: np.ndarray) -> ProbeTrainingResult:
        """Mock training for demonstration"""
        self.classes = list(set(labels))
        return ProbeTrainingResult(
            concept=self.concept,
            layer=self.layer_idx,
            train_accuracy=0.85,
            test_accuracy=0.78,
            num_train_samples=80,
            num_test_samples=20,
            classes=self.classes
        )

    def _mock_test(self, labels: np.ndarray) -> ProbeResult:
        """Mock testing for demonstration"""
        return ProbeResult(
            layer=self.layer_idx,
            concept=self.concept,
            accuracy=0.75,
            f1_score=0.72,
            num_samples=len(labels),
            num_classes=len(set(labels))
        )


class ProbingAnalyzer:
    """
    Coordinates probing experiments across layers and concepts.

    Tests what knowledge exists in model layers by training
    linear classifiers on activations.
    """

    def __init__(
        self,
        model: Optional[Any] = None,
        model_name: str = "gpt2-small",
        device: str = "cpu"
    ):
        """
        Initialize probing analyzer.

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
            print("Using mock probing instead")

    def train_probe(
        self,
        layer_idx: int,
        concept: str,
        examples: List[Tuple[str, str]]
    ) -> ProbeTrainingResult:
        """
        Train a probe to extract a concept from a layer.

        Args:
            layer_idx: Layer to probe
            concept: Concept to extract (e.g., "pattern_category")
            examples: List of (text, label) tuples

        Returns:
            ProbeTrainingResult with training metrics
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            return self._mock_train_probe(layer_idx, concept, examples)

        # Extract activations
        activations = []
        labels = []

        for text, label in examples:
            # Get layer activations
            tokens = self.model.to_tokens(text)
            _, cache = self.model.run_with_cache(tokens)

            # Get residual stream at this layer
            layer_activation = cache[f"blocks.{layer_idx}.hook_resid_post"]

            # Average over sequence (simple pooling)
            pooled = layer_activation[0, :, :].mean(dim=0)

            activations.append(pooled.cpu().numpy())
            labels.append(label)

        activations = np.array(activations)
        labels = np.array(labels)

        # Train probe
        probe = LinearProbe(layer_idx, concept)
        result = probe.train(activations, labels)

        return result

    def test_knowledge(
        self,
        layer_idx: int,
        concept: str,
        train_examples: List[Tuple[str, str]],
        test_examples: List[Tuple[str, str]]
    ) -> ProbeResult:
        """
        Test if layer N understands concept X.

        Args:
            layer_idx: Layer to test
            concept: Concept to test
            train_examples: Training examples (text, label)
            test_examples: Test examples (text, label)

        Returns:
            ProbeResult with test accuracy
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            return self._mock_test_knowledge(layer_idx, concept)

        # Train probe
        probe = LinearProbe(layer_idx, concept)

        # Extract training activations
        train_activations = []
        train_labels = []
        for text, label in train_examples:
            tokens = self.model.to_tokens(text)
            _, cache = self.model.run_with_cache(tokens)
            layer_activation = cache[f"blocks.{layer_idx}.hook_resid_post"]
            pooled = layer_activation[0, :, :].mean(dim=0)
            train_activations.append(pooled.cpu().numpy())
            train_labels.append(label)

        train_activations = np.array(train_activations)
        train_labels = np.array(train_labels)

        # Train
        probe.train(train_activations, train_labels)

        # Extract test activations
        test_activations = []
        test_labels = []
        for text, label in test_examples:
            tokens = self.model.to_tokens(text)
            _, cache = self.model.run_with_cache(tokens)
            layer_activation = cache[f"blocks.{layer_idx}.hook_resid_post"]
            pooled = layer_activation[0, :, :].mean(dim=0)
            test_activations.append(pooled.cpu().numpy())
            test_labels.append(label)

        test_activations = np.array(test_activations)
        test_labels = np.array(test_labels)

        # Test
        result = probe.test(test_activations, test_labels)

        return result

    def knowledge_progression(
        self,
        concept: str,
        train_examples: List[Tuple[str, str]],
        test_examples: List[Tuple[str, str]]
    ) -> KnowledgeProgression:
        """
        Track how concept is learned across layers.

        Args:
            concept: Concept to track
            train_examples: Training examples
            test_examples: Test examples

        Returns:
            KnowledgeProgression showing layer-by-layer accuracy
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            return self._mock_knowledge_progression(concept)

        n_layers = self.model.cfg.n_layers

        progression = KnowledgeProgression(concept=concept)

        # Test each layer
        for layer_idx in range(n_layers):
            result = self.test_knowledge(
                layer_idx,
                concept,
                train_examples,
                test_examples
            )

            progression.layer_accuracies.append((layer_idx, result.accuracy))

            # Track best layer
            if result.accuracy > progression.best_accuracy:
                progression.best_accuracy = result.accuracy
                progression.best_layer = layer_idx

        # Analyze learning pattern
        progression.learning_pattern = self._analyze_learning_pattern(
            progression.layer_accuracies
        )

        return progression

    def comprehensive_probing_analysis(
        self,
        concepts: List[str],
        examples_per_concept: Dict[str, List[Tuple[str, str]]]
    ) -> ProbingAnalysisResult:
        """
        Run comprehensive probing across multiple concepts.

        Args:
            concepts: List of concepts to probe
            examples_per_concept: Dict mapping concept -> examples

        Returns:
            ProbingAnalysisResult with complete analysis
        """
        result = ProbingAnalysisResult(
            model_name=self.model_name,
            concepts_tested=concepts
        )

        # Test each concept
        for concept in concepts:
            examples = examples_per_concept[concept]

            # Split train/test
            n_train = int(len(examples) * 0.8)
            train_examples = examples[:n_train]
            test_examples = examples[n_train:]

            # Get knowledge progression
            progression = self.knowledge_progression(
                concept,
                train_examples,
                test_examples
            )

            result.progressions.append(progression)

            # Track best probe for this concept
            best_probe = ProbeResult(
                layer=progression.best_layer,
                concept=concept,
                accuracy=progression.best_accuracy,
                f1_score=progression.best_accuracy * 0.95,  # Approximation
                num_samples=len(test_examples)
            )
            result.best_probes[concept] = best_probe

        # Analyze layer specialization
        result.layer_specialization = self._analyze_layer_specialization(
            result.progressions
        )

        return result

    def _analyze_learning_pattern(
        self,
        layer_accuracies: List[Tuple[int, float]]
    ) -> str:
        """Analyze when concept is learned"""
        if not layer_accuracies:
            return "unknown"

        n_layers = len(layer_accuracies)
        best_layer = max(layer_accuracies, key=lambda x: x[1])[0]

        if best_layer < n_layers * 0.3:
            return "early"
        elif best_layer < n_layers * 0.7:
            return "middle"
        elif best_layer < n_layers * 0.9:
            return "late"
        else:
            return "final"

    def _analyze_layer_specialization(
        self,
        progressions: List[KnowledgeProgression]
    ) -> Dict[int, List[str]]:
        """Identify which layers specialize in which concepts"""
        specialization = {}

        for progression in progressions:
            layer = progression.best_layer
            concept = progression.concept

            if layer not in specialization:
                specialization[layer] = []

            specialization[layer].append(concept)

        return specialization

    # ============ Mock Methods ============

    def _mock_train_probe(
        self,
        layer_idx: int,
        concept: str,
        examples: List[Tuple[str, str]]
    ) -> ProbeTrainingResult:
        """Mock probe training"""
        labels = list(set(label for _, label in examples))

        # Middle layers perform better
        layer_quality = 1.0 - abs((layer_idx - 6) / 6) * 0.3

        return ProbeTrainingResult(
            concept=concept,
            layer=layer_idx,
            train_accuracy=min(0.95, 0.7 + layer_quality * 0.25),
            test_accuracy=min(0.90, 0.65 + layer_quality * 0.25),
            num_train_samples=int(len(examples) * 0.8),
            num_test_samples=int(len(examples) * 0.2),
            classes=labels
        )

    def _mock_test_knowledge(
        self,
        layer_idx: int,
        concept: str
    ) -> ProbeResult:
        """Mock knowledge test"""
        # Middle layers perform better
        layer_quality = 1.0 - abs((layer_idx - 6) / 6) * 0.3
        accuracy = min(0.90, 0.65 + layer_quality * 0.25)

        return ProbeResult(
            layer=layer_idx,
            concept=concept,
            accuracy=accuracy,
            f1_score=accuracy * 0.95,
            num_samples=20,
            num_classes=3
        )

    def _mock_knowledge_progression(
        self,
        concept: str
    ) -> KnowledgeProgression:
        """Mock knowledge progression"""
        progression = KnowledgeProgression(concept=concept)

        # Simulate learning curve (peaks in middle layers)
        for layer in range(12):
            layer_quality = 1.0 - abs((layer - 6) / 6) * 0.3
            accuracy = min(0.90, 0.65 + layer_quality * 0.25)
            progression.layer_accuracies.append((layer, accuracy))

            if accuracy > progression.best_accuracy:
                progression.best_accuracy = accuracy
                progression.best_layer = layer

        progression.learning_pattern = "middle"

        return progression


def main():
    """Demo of probing classifiers"""
    print("=" * 70)
    print("PROBING CLASSIFIERS DEMO")
    print("=" * 70)

    # Create analyzer
    analyzer = ProbingAnalyzer(
        model_name="gpt2-small",
        device="cpu"
    )

    # Test concept: pattern_category
    concept = "pattern_category"

    # Mock examples (in production, would have real pattern examples)
    examples = [
        ("Build resilient API with retry logic", "error_handling"),
        ("Handle API failures gracefully", "error_handling"),
        ("Manage concurrent requests safely", "concurrency"),
        ("Process multiple tasks in parallel", "concurrency"),
        ("Track application state changes", "state_management"),
        ("Maintain consistent state across components", "state_management"),
    ] * 5  # Repeat for more samples

    print(f"\nConcept: {concept}")
    print(f"Examples: {len(examples)}\n")

    # Test knowledge progression
    n_train = int(len(examples) * 0.8)
    progression = analyzer.knowledge_progression(
        concept,
        train_examples=examples[:n_train],
        test_examples=examples[n_train:]
    )

    print("KNOWLEDGE PROGRESSION ACROSS LAYERS:")
    for layer, acc in progression.layer_accuracies:
        bar = "█" * int(acc * 50)
        print(f"  Layer {layer:2d}: {acc:.3f} {bar}")

    print(f"\nBest layer: {progression.best_layer}")
    print(f"Best accuracy: {progression.best_accuracy:.3f}")
    print(f"Learning pattern: {progression.learning_pattern}")

    # Comprehensive analysis
    print("\n" + "=" * 70)
    print("COMPREHENSIVE PROBING ANALYSIS")
    print("=" * 70)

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

    print("\nCONCEPTS TESTED:")
    for concept in result.concepts_tested:
        print(f"  • {concept}")

    print("\nBEST PROBES:")
    for concept, probe in result.best_probes.items():
        print(f"  {concept}:")
        print(f"    Layer: {probe.layer}")
        print(f"    Accuracy: {probe.accuracy:.3f}")

    print("\nLAYER SPECIALIZATION:")
    for layer, concepts in sorted(result.layer_specialization.items()):
        print(f"  Layer {layer}: {', '.join(concepts)}")

    # Save results
    output_file = "probing_classifiers_demo.json"
    with open(output_file, 'w') as f:
        f.write(result.to_json())
    print(f"\nFull results saved to: {output_file}")


if __name__ == "__main__":
    main()
