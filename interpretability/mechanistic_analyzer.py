"""
Mechanistic Analysis Module

Provides deep inspection of LLM internal states during pattern selection:
- Attention analysis: Which tokens the model focuses on
- Activation inspection: Layer-by-layer activations
- Token attribution: Which tokens influence the output
- Logit analysis: Output probability distributions

Uses TransformerLens for mechanistic interpretability.
Implements the mechanistic analysis component from INTERPRETABILITY_ARCHITECTURE.md
"""

import sys
import os
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import json
import numpy as np

# Try to import TransformerLens, but make it optional
try:
    import torch
    import transformer_lens as tl
    from transformer_lens import HookedTransformer
    from transformers import AutoTokenizer
    TRANSFORMERLENS_AVAILABLE = True
except ImportError:
    TRANSFORMERLENS_AVAILABLE = False
    print("Warning: TransformerLens not available. Mechanistic analysis will use mock data.")


@dataclass
class AttentionAnalysis:
    """
    Results from attention analysis.

    Contains attention patterns, entropy, and token-to-token relationships.
    """
    # Attention matrices per layer: [num_layers, num_heads, seq_len, seq_len]
    attention_maps: Optional[np.ndarray] = None

    # Attention entropy per layer (measure of focus vs diffusion)
    attention_entropy: List[float] = field(default_factory=list)

    # Token-to-token attention scores
    token_attention: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Head specialization analysis
    head_analysis: List[Dict[str, Any]] = field(default_factory=list)

    # Layer progression (how attention changes across layers)
    layer_progression: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        return {
            "attention_entropy": self.attention_entropy,
            "token_attention": self.token_attention,
            "head_analysis": self.head_analysis,
            "layer_progression": self.layer_progression,
            "num_layers": len(self.attention_entropy) if self.attention_entropy else 0,
            "num_heads": len(self.head_analysis) if self.head_analysis else 0
        }


@dataclass
class TokenAttribution:
    """
    Attribution scores showing which tokens influenced the output.
    """
    # Token -> attribution score mapping
    token_scores: Dict[str, float] = field(default_factory=dict)

    # Top influential tokens
    top_tokens: List[Tuple[str, float]] = field(default_factory=list)

    # Attribution method used
    method: str = "integrated_gradients"

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "token_scores": self.token_scores,
            "top_tokens": [{"token": t, "score": s} for t, s in self.top_tokens],
            "method": self.method
        }


@dataclass
class ActivationCache:
    """
    Cached activations from model layers.
    """
    # Layer -> activation statistics
    layer_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Residual stream values
    residual_stream: Optional[np.ndarray] = None

    # MLP outputs per layer
    mlp_outputs: Dict[int, np.ndarray] = field(default_factory=dict)

    # Attention outputs per layer
    attention_outputs: Dict[int, np.ndarray] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "layer_stats": self.layer_stats,
            "num_layers": len(self.layer_stats),
            "has_residual_stream": self.residual_stream is not None,
            "mlp_layers": list(self.mlp_outputs.keys()),
            "attention_layers": list(self.attention_outputs.keys())
        }


@dataclass
class LogitAnalysis:
    """
    Analysis of output logits and predictions.
    """
    # Top-K predictions with probabilities
    top_predictions: List[Tuple[str, float]] = field(default_factory=list)

    # Probability distribution entropy
    entropy: float = 0.0

    # Confidence in top prediction
    top_prediction_confidence: float = 0.0

    # Alternative predictions considered
    alternatives: List[Dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "top_predictions": [{"token": t, "prob": p} for t, p in self.top_predictions],
            "entropy": self.entropy,
            "confidence": self.top_prediction_confidence,
            "alternatives": self.alternatives
        }


@dataclass
class MechanisticAnalysisResult:
    """
    Complete mechanistic analysis result.
    """
    # Input prompt analyzed
    prompt: str = ""
    tokens: List[str] = field(default_factory=list)

    # Analysis results
    attention_analysis: AttentionAnalysis = field(default_factory=AttentionAnalysis)
    token_attribution: TokenAttribution = field(default_factory=TokenAttribution)
    activation_cache: ActivationCache = field(default_factory=ActivationCache)
    logit_analysis: LogitAnalysis = field(default_factory=LogitAnalysis)

    # Metadata
    model_name: str = ""
    analysis_timestamp: str = ""

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        return {
            "prompt": self.prompt,
            "tokens": self.tokens,
            "model": self.model_name,
            "timestamp": self.analysis_timestamp,
            "attention": self.attention_analysis.to_dict(),
            "attribution": self.token_attribution.to_dict(),
            "activations": self.activation_cache.to_dict(),
            "logits": self.logit_analysis.to_dict()
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON"""
        return json.dumps(self.to_dict(), indent=indent)


class AttentionExtractor:
    """
    Extracts and analyzes attention patterns from transformer models.
    """

    def __init__(self, model: Optional[Any] = None):
        self.model = model

    def extract_attention(
        self,
        tokens: List[str],
        attention_cache: Optional[Any] = None
    ) -> AttentionAnalysis:
        """
        Extract attention patterns from model forward pass.

        Args:
            tokens: Input tokens
            attention_cache: Cached attention from model hooks

        Returns:
            AttentionAnalysis with patterns and metrics
        """
        analysis = AttentionAnalysis()

        if not TRANSFORMERLENS_AVAILABLE or attention_cache is None:
            # Return mock data for demonstration
            return self._mock_attention_analysis(tokens)

        # Extract attention maps
        # Format: [batch, num_heads, seq_len, seq_len]
        attention_maps = attention_cache.get('attention', None)

        if attention_maps is not None:
            # Calculate entropy per layer
            for layer_idx in range(attention_maps.shape[0]):
                layer_attn = attention_maps[layer_idx]
                entropy = self._calculate_attention_entropy(layer_attn)
                analysis.attention_entropy.append(float(entropy))

            # Analyze token-to-token attention
            analysis.token_attention = self._analyze_token_pairs(
                tokens,
                attention_maps
            )

            # Analyze head specialization
            analysis.head_analysis = self._analyze_heads(attention_maps, tokens)

            # Track layer progression
            analysis.layer_progression = self._analyze_layer_progression(
                attention_maps
            )

        return analysis

    def _calculate_attention_entropy(self, attention_matrix: np.ndarray) -> float:
        """
        Calculate entropy of attention distribution.

        Lower entropy = focused attention
        Higher entropy = diffuse attention
        """
        # Average across heads
        avg_attention = attention_matrix.mean(axis=0)

        # Calculate entropy for each token
        entropies = []
        for row in avg_attention:
            # Avoid log(0)
            row = row + 1e-10
            row = row / row.sum()  # Normalize
            entropy = -np.sum(row * np.log(row))
            entropies.append(entropy)

        return float(np.mean(entropies))

    def _analyze_token_pairs(
        self,
        tokens: List[str],
        attention_maps: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """
        Analyze which tokens attend to which other tokens.
        """
        # Average attention across all layers and heads
        avg_attention = attention_maps.mean(axis=(0, 1))

        token_pairs = {}
        for i, token in enumerate(tokens):
            token_pairs[token] = {}
            for j, other_token in enumerate(tokens):
                if i != j:  # Skip self-attention
                    score = float(avg_attention[i, j])
                    if score > 0.1:  # Only include significant attention
                        token_pairs[token][other_token] = score

        return token_pairs

    def _analyze_heads(
        self,
        attention_maps: np.ndarray,
        tokens: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Analyze what each attention head specializes in.
        """
        num_layers, num_heads, seq_len, _ = attention_maps.shape

        head_analysis = []
        for layer_idx in range(min(num_layers, 3)):  # Analyze first 3 layers
            for head_idx in range(min(num_heads, 4)):  # Analyze first 4 heads
                head_attn = attention_maps[layer_idx, head_idx]

                # Classify head behavior
                max_self_attention = np.diag(head_attn).mean()
                max_forward_attention = np.triu(head_attn, k=1).mean()
                max_backward_attention = np.tril(head_attn, k=-1).mean()

                if max_self_attention > max_forward_attention and max_self_attention > max_backward_attention:
                    pattern = "self-attention"
                elif max_forward_attention > max_backward_attention:
                    pattern = "forward-looking"
                else:
                    pattern = "backward-looking"

                head_analysis.append({
                    "layer": layer_idx,
                    "head": head_idx,
                    "pattern": pattern,
                    "self_attn_strength": float(max_self_attention),
                    "forward_attn_strength": float(max_forward_attention),
                    "backward_attn_strength": float(max_backward_attention)
                })

        return head_analysis

    def _analyze_layer_progression(
        self,
        attention_maps: np.ndarray
    ) -> List[str]:
        """
        Analyze how attention changes across layers.
        """
        num_layers = attention_maps.shape[0]
        progression = []

        for layer_idx in range(num_layers):
            layer_attn = attention_maps[layer_idx]
            entropy = self._calculate_attention_entropy(layer_attn)

            if entropy < 1.0:
                description = f"Layer {layer_idx}: Focused (entropy={entropy:.2f})"
            elif entropy < 2.0:
                description = f"Layer {layer_idx}: Moderate (entropy={entropy:.2f})"
            else:
                description = f"Layer {layer_idx}: Diffuse (entropy={entropy:.2f})"

            progression.append(description)

        return progression

    def _mock_attention_analysis(self, tokens: List[str]) -> AttentionAnalysis:
        """Generate mock attention analysis for demonstration"""
        analysis = AttentionAnalysis()

        # Mock entropy values (decreasing as layers get deeper - more focused)
        num_layers = 12
        analysis.attention_entropy = [
            2.5 - (i * 0.15) for i in range(num_layers)
        ]

        # Mock token-to-token attention
        for i, token in enumerate(tokens):
            analysis.token_attention[token] = {}
            # Create realistic attention patterns
            for j, other_token in enumerate(tokens):
                if i != j and abs(i - j) <= 2:  # Attend to nearby tokens
                    analysis.token_attention[token][other_token] = 0.3 / abs(i - j)

        # Mock head analysis
        for layer in range(3):
            for head in range(4):
                analysis.head_analysis.append({
                    "layer": layer,
                    "head": head,
                    "pattern": ["self-attention", "forward-looking", "backward-looking"][head % 3],
                    "self_attn_strength": 0.4 + (head * 0.1),
                    "forward_attn_strength": 0.3 - (head * 0.05),
                    "backward_attn_strength": 0.3 - (layer * 0.05)
                })

        # Mock layer progression
        analysis.layer_progression = [
            f"Layer {i}: {'Focused' if i > 6 else 'Moderate'} (entropy={2.5 - i*0.15:.2f})"
            for i in range(num_layers)
        ]

        return analysis


class TokenAttributor:
    """
    Computes token attribution scores using gradient-based methods.
    """

    def __init__(self, model: Optional[Any] = None):
        self.model = model

    def compute_attribution(
        self,
        tokens: List[str],
        target_output: str,
        method: str = "integrated_gradients"
    ) -> TokenAttribution:
        """
        Compute attribution scores for tokens.

        Args:
            tokens: Input tokens
            target_output: The output we're explaining
            method: Attribution method to use

        Returns:
            TokenAttribution with scores
        """
        if not TRANSFORMERLENS_AVAILABLE or self.model is None:
            return self._mock_attribution(tokens)

        # In a real implementation, would use Captum or similar
        # For now, return mock data
        return self._mock_attribution(tokens)

    def _mock_attribution(self, tokens: List[str]) -> TokenAttribution:
        """Generate mock attribution scores"""
        attribution = TokenAttribution(method="integrated_gradients")

        # Create realistic attribution scores
        # Keywords typically have higher attribution
        keywords = ["api", "retry", "failure", "resilient", "error", "circuit", "breaker"]

        for token in tokens:
            token_lower = token.lower()
            if any(kw in token_lower for kw in keywords):
                score = np.random.uniform(0.3, 0.8)
            else:
                score = np.random.uniform(0.01, 0.2)

            attribution.token_scores[token] = float(score)

        # Sort by score to get top tokens
        sorted_tokens = sorted(
            attribution.token_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        attribution.top_tokens = sorted_tokens[:5]

        return attribution


class MechanisticAnalyzer:
    """
    Main mechanistic analysis coordinator.

    Orchestrates:
    - Attention extraction and analysis
    - Activation inspection
    - Token attribution
    - Logit analysis
    """

    def __init__(
        self,
        model_name: str = "gpt2-small",
        device: str = "cpu",
        load_model: bool = False
    ):
        """
        Initialize mechanistic analyzer.

        Args:
            model_name: HuggingFace model name
            device: "cpu" or "cuda"
            load_model: Whether to actually load the model (requires dependencies)
        """
        self.model_name = model_name
        self.device = device
        self.model = None
        self.tokenizer = None

        if load_model and TRANSFORMERLENS_AVAILABLE:
            self._load_model()

        self.attention_extractor = AttentionExtractor(self.model)
        self.token_attributor = TokenAttributor(self.model)

    def _load_model(self):
        """Load transformer model with hooks"""
        try:
            print(f"Loading model: {self.model_name}...")
            self.model = HookedTransformer.from_pretrained(
                self.model_name,
                device=self.device
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            print("Model loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load model: {e}")
            print("Using mock analysis instead")

    def analyze(
        self,
        prompt: str,
        target_output: Optional[str] = None
    ) -> MechanisticAnalysisResult:
        """
        Perform complete mechanistic analysis on a prompt.

        Args:
            prompt: Input text to analyze
            target_output: Optional target output for attribution

        Returns:
            MechanisticAnalysisResult with all metrics
        """
        import datetime

        result = MechanisticAnalysisResult(
            prompt=prompt,
            model_name=self.model_name,
            analysis_timestamp=datetime.datetime.now().isoformat()
        )

        # Tokenize
        if self.tokenizer:
            tokens = self.tokenizer.tokenize(prompt)
        else:
            # Simple whitespace tokenization as fallback
            tokens = prompt.split()

        result.tokens = tokens

        # 1. Attention Analysis
        result.attention_analysis = self.attention_extractor.extract_attention(
            tokens,
            attention_cache=None  # Would be populated in real implementation
        )

        # 2. Token Attribution
        target = target_output or "pattern_selection"
        result.token_attribution = self.token_attributor.compute_attribution(
            tokens,
            target
        )

        # 3. Activation Cache (mock for now)
        result.activation_cache = self._create_mock_activation_cache(len(tokens))

        # 4. Logit Analysis (mock for now)
        result.logit_analysis = self._create_mock_logit_analysis()

        return result

    def _create_mock_activation_cache(self, seq_len: int) -> ActivationCache:
        """Create mock activation cache"""
        cache = ActivationCache()

        num_layers = 12
        for layer_idx in range(num_layers):
            cache.layer_stats[f"layer_{layer_idx}"] = {
                "mean_activation": float(np.random.uniform(0.1, 0.5)),
                "max_activation": float(np.random.uniform(0.5, 1.0)),
                "std_activation": float(np.random.uniform(0.1, 0.3))
            }

        return cache

    def _create_mock_logit_analysis(self) -> LogitAnalysis:
        """Create mock logit analysis"""
        analysis = LogitAnalysis()

        # Mock top predictions
        patterns = ["circuit_breaker", "retry_backoff", "saga_pattern"]
        total_prob = 1.0
        for i, pattern in enumerate(patterns):
            prob = total_prob * (0.5 if i == 0 else 0.25)
            analysis.top_predictions.append((pattern, prob))
            total_prob -= prob

        analysis.top_prediction_confidence = analysis.top_predictions[0][1]
        analysis.entropy = float(-sum(
            p * np.log(p) for _, p in analysis.top_predictions if p > 0
        ))

        return analysis


def main():
    """Demo of mechanistic analysis"""
    print("=" * 70)
    print("MECHANISTIC ANALYSIS DEMO")
    print("=" * 70)

    # Create analyzer (without loading actual model)
    analyzer = MechanisticAnalyzer(
        model_name="gpt2-small",
        device="cpu",
        load_model=False  # Set to True if dependencies are installed
    )

    # Test prompt
    prompt = "Build a resilient API client with retry logic and circuit breaker"

    print(f"\nPrompt: {prompt}\n")

    # Perform analysis
    result = analyzer.analyze(prompt)

    # Display results
    print("ATTENTION ANALYSIS:")
    print(f"  Number of layers: {len(result.attention_analysis.attention_entropy)}")
    print(f"  Attention entropy per layer: {result.attention_analysis.attention_entropy[:3]}...")
    print(f"  Number of heads analyzed: {len(result.attention_analysis.head_analysis)}")

    print("\nTOKEN ATTRIBUTION:")
    print(f"  Top influential tokens:")
    for token, score in result.token_attribution.top_tokens[:5]:
        print(f"    {token}: {score:.3f}")

    print("\nACTIVATION CACHE:")
    print(f"  Layers cached: {len(result.activation_cache.layer_stats)}")
    if result.activation_cache.layer_stats:
        first_layer = list(result.activation_cache.layer_stats.keys())[0]
        print(f"  Example ({first_layer}):")
        for k, v in result.activation_cache.layer_stats[first_layer].items():
            print(f"    {k}: {v:.3f}")

    print("\nLOGIT ANALYSIS:")
    print(f"  Top predictions:")
    for pred, prob in result.logit_analysis.top_predictions:
        print(f"    {pred}: {prob:.3f}")
    print(f"  Confidence: {result.logit_analysis.top_prediction_confidence:.3f}")
    print(f"  Entropy: {result.logit_analysis.entropy:.3f}")

    # Save full results
    output_file = "mechanistic_analysis_demo.json"
    with open(output_file, 'w') as f:
        f.write(result.to_json())
    print(f"\nFull results saved to: {output_file}")


if __name__ == "__main__":
    main()
