"""
Multi-Embedding Comparison Experiment

Compares different embedding models for semantic pattern retrieval:
- sentence-transformers (all-MiniLM-L6-v2) - baseline, 384-dim
- nomic-embed-text (Ollama) - 768-dim
- mxbai-embed-large (Ollama) - 1024-dim

Metrics:
- Retrieval quality (average scores)
- Pattern diversity (unique problem types)
- Latency (embedding generation time)
- Agreement rate (overlap in top-K patterns)
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'patterns'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'retrieval'))

import json
import time
from typing import List, Dict
from dataclasses import dataclass, field
import numpy as np

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    print("Warning: pyyaml not available")

from schema import PatternLibrary
from semantic_retriever import HybridRetriever


@dataclass
class EmbeddingResult:
    """Results for one embedding model"""
    embedding_name: str
    query_results: List[Dict] = field(default_factory=list)
    overall_avg_score: float = 0.0
    diversity_score: float = 0.0
    avg_latency_ms: float = 0.0


class EmbeddingComparisonExperiment:
    """
    Compares retrieval quality across different embedding models.
    """

    def __init__(self, library: PatternLibrary, config_path: str = "config/embedding_config.yaml"):
        self.library = library
        self.config = self._load_config(config_path)
        self.test_queries = self.config.get('experiments', {}).get('test_queries', [])

    def _load_config(self, config_path: str) -> Dict:
        """Load embedding configuration"""
        if not YAML_AVAILABLE or not os.path.exists(config_path):
            return self._get_default_config()

        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            print(f"Failed to load config: {e}")
            return self._get_default_config()

    def _get_default_config(self) -> Dict:
        """Default configuration"""
        return {
            'embeddings': {
                'sentence-transformers': {
                    'enabled': True,
                    'model': 'all-MiniLM-L6-v2',
                    'provider': 'sentence_transformers'
                }
            },
            'experiments': {
                'test_queries': [
                    "Build a resilient API client that handles failures gracefully",
                    "Process large volumes of events asynchronously",
                    "Implement distributed transaction across microservices"
                ],
                'top_k': 5
            }
        }

    def run_comparison(self, top_k: int = 5) -> Dict:
        """
        Run full embedding comparison experiment.

        Args:
            top_k: Number of patterns to retrieve per query

        Returns:
            Dict with comparison results
        """
        print("\n" + "=" * 70)
        print("MULTI-EMBEDDING COMPARISON EXPERIMENT")
        print("=" * 70)

        results = {}
        enabled_embeddings = {
            name: config
            for name, config in self.config.get('embeddings', {}).items()
            if config.get('enabled', True)
        }

        print(f"\nTesting {len(enabled_embeddings)} embedding models:")
        for name in enabled_embeddings:
            print(f"  - {name}")

        print(f"\nQueries to test: {len(self.test_queries)}")
        print(f"Top-K: {top_k}\n")

        # Test each embedding
        for emb_name, emb_config in enabled_embeddings.items():
            print(f"\n{'-' * 70}")
            print(f"Testing: {emb_name}")
            print(f"{'-' * 70}")

            try:
                result = self._test_embedding(emb_name, emb_config, top_k)
                results[emb_name] = result
                print(f"✓ Avg Score: {result.overall_avg_score:.3f}")
                print(f"✓ Diversity: {result.diversity_score:.2f}")
                print(f"✓ Latency: {result.avg_latency_ms:.0f}ms")
            except Exception as e:
                print(f"✗ Failed: {e}")
                continue

        # Analyze results
        print(f"\n{'=' * 70}")
        print("COMPARISON RESULTS")
        print(f"{'=' * 70}\n")

        comparison = self._analyze_results(results)
        self._print_comparison(comparison)

        # Save results
        output_file = self.config.get('experiments', {}).get('output_file', 'output_embedding_comparison.json')
        self._save_results(results, comparison, output_file)

        return comparison

    def _test_embedding(
        self,
        emb_name: str,
        emb_config: Dict,
        top_k: int
    ) -> EmbeddingResult:
        """Test a single embedding model"""
        # Get model configuration
        model = emb_config.get('model')
        provider = emb_config.get('provider', 'sentence_transformers')

        # Create retriever with this embedding
        persist_dir = f".chroma_{emb_name.replace(':', '_')}"

        print(f"  Model: {model}")
        print(f"  Provider: {provider}")
        print(f"  Persist Dir: {persist_dir}")

        retriever = HybridRetriever(
            pattern_library=self.library,
            model_name=model,
            persist_directory=persist_dir,
            use_llm_reasoning=False  # Disable for fair comparison
        )

        # Test on all queries
        query_results = []
        total_latency = 0

        for i, query in enumerate(self.test_queries, 1):
            print(f"  Query {i}/{len(self.test_queries)}: {query[:50]}...")

            start_time = time.time()
            patterns = retriever.retrieve(query, top_k=top_k)
            latency_ms = (time.time() - start_time) * 1000

            total_latency += latency_ms

            query_result = {
                'query': query,
                'patterns': [p.pattern.id for p in patterns],
                'scores': [p.score for p in patterns],
                'avg_score': np.mean([p.score for p in patterns]) if patterns else 0.0,
                'latency_ms': latency_ms
            }

            query_results.append(query_result)

        # Calculate metrics
        overall_avg_score = np.mean([r['avg_score'] for r in query_results])
        avg_latency_ms = total_latency / len(self.test_queries)

        # Calculate diversity (unique problem types)
        all_patterns = set(p for r in query_results for p in r['patterns'])
        diversity_score = len(all_patterns)

        return EmbeddingResult(
            embedding_name=emb_name,
            query_results=query_results,
            overall_avg_score=overall_avg_score,
            diversity_score=diversity_score,
            avg_latency_ms=avg_latency_ms
        )

    def _analyze_results(self, results: Dict[str, EmbeddingResult]) -> Dict:
        """Compare embeddings on multiple metrics"""
        if not results:
            return {}

        # Find best for each metric
        best_avg_score = max(results.items(), key=lambda x: x[1].overall_avg_score)
        best_diversity = max(results.items(), key=lambda x: x[1].diversity_score)
        best_latency = min(results.items(), key=lambda x: x[1].avg_latency_ms)

        # Calculate agreement matrix
        agreement_matrix = self._compute_agreement_matrix(results)

        return {
            'best_avg_score': {
                'embedding': best_avg_score[0],
                'score': best_avg_score[1].overall_avg_score
            },
            'best_diversity': {
                'embedding': best_diversity[0],
                'score': best_diversity[1].diversity_score
            },
            'best_latency': {
                'embedding': best_latency[0],
                'latency_ms': best_latency[1].avg_latency_ms
            },
            'agreement_matrix': agreement_matrix
        }

    def _compute_agreement_matrix(self, results: Dict[str, EmbeddingResult]) -> Dict:
        """Compute pairwise agreement between embeddings"""
        agreement = {}

        embeddings = list(results.keys())

        for i, emb1 in enumerate(embeddings):
            for j, emb2 in enumerate(embeddings):
                if i >= j:
                    continue

                # Calculate overlap in top-K patterns
                total_overlap = 0
                for q_idx in range(len(self.test_queries)):
                    patterns1 = set(results[emb1].query_results[q_idx]['patterns'])
                    patterns2 = set(results[emb2].query_results[q_idx]['patterns'])

                    overlap = len(patterns1.intersection(patterns2))
                    total_overlap += overlap

                avg_overlap = total_overlap / len(self.test_queries)
                agreement[f"{emb1} vs {emb2}"] = avg_overlap

        return agreement

    def _print_comparison(self, comparison: Dict):
        """Print comparison results"""
        print("Best Average Score:")
        print(f"  {comparison['best_avg_score']['embedding']}: {comparison['best_avg_score']['score']:.3f}")

        print("\nBest Diversity:")
        print(f"  {comparison['best_diversity']['embedding']}: {comparison['best_diversity']['score']:.0f} unique patterns")

        print("\nBest Latency:")
        print(f"  {comparison['best_latency']['embedding']}: {comparison['best_latency']['latency_ms']:.0f}ms")

        print("\nAgreement Matrix (avg overlap in top-K):")
        for pair, overlap in comparison['agreement_matrix'].items():
            print(f"  {pair}: {overlap:.1f} patterns")

    def _save_results(self, results: Dict, comparison: Dict, output_file: str):
        """Save results to JSON"""
        output_data = {
            'test_queries': self.test_queries,
            'top_k': self.config.get('experiments', {}).get('top_k', 5),
            'embeddings_tested': list(results.keys()),
            'results': {
                name: {
                    'overall_avg_score': r.overall_avg_score,
                    'diversity_score': r.diversity_score,
                    'avg_latency_ms': r.avg_latency_ms,
                    'query_results': r.query_results
                }
                for name, r in results.items()
            },
            'comparison': comparison
        }

        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=2)

        print(f"\n{'=' * 70}")
        print(f"Results saved to: {output_file}")
        print(f"{'=' * 70}\n")


def main():
    """Run embedding comparison"""
    # Load pattern library
    library_path = "patterns/pattern_library.json"

    print("Loading pattern library...")
    library = PatternLibrary.load(library_path)
    print(f"Loaded {len(library.patterns)} patterns\n")

    # Run experiment
    experiment = EmbeddingComparisonExperiment(library)
    experiment.run_comparison(top_k=5)


if __name__ == "__main__":
    main()
