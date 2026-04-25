"""
Pattern Retrieval System

Implements pattern retrieval using vector embeddings and similarity search.
As per directive: Input -> Embed -> Retrieve Top-K -> Return structured patterns
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'patterns'))

from typing import List, Dict, Optional
import json
import numpy as np
from dataclasses import dataclass
from schema import Pattern, PatternLibrary


@dataclass
class RetrievalResult:
    """Result from pattern retrieval"""
    pattern: Pattern
    score: float
    reasoning: str


class PatternRetriever:
    """
    Retrieves relevant patterns based on input query.

    Uses vector embeddings for semantic search over pattern library.
    Implements the retrieval step from the directive.
    """

    def __init__(self, library: PatternLibrary, use_simple_matching: bool = True):
        """
        Initialize retriever with a pattern library.

        Args:
            library: PatternLibrary to search
            use_simple_matching: If True, use keyword matching (no ML dependencies)
                               If False, use embeddings (requires sentence-transformers)
        """
        self.library = library
        self.use_simple_matching = use_simple_matching
        self.embeddings = None
        self.model = None

        if not use_simple_matching:
            self._initialize_embeddings()

    def _initialize_embeddings(self):
        """Initialize embedding model and compute pattern embeddings"""
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer('all-MiniLM-L6-v2')

            # Compute embeddings for all patterns
            pattern_texts = []
            for pattern in self.library.patterns:
                text = self._pattern_to_text(pattern)
                pattern_texts.append(text)

            self.embeddings = self.model.encode(pattern_texts)

        except ImportError:
            print("Warning: sentence-transformers not installed. Falling back to simple matching.")
            self.use_simple_matching = True

    def _pattern_to_text(self, pattern: Pattern) -> str:
        """Convert pattern to searchable text representation"""
        parts = [
            pattern.name,
            pattern.problem_type,
            " ".join(pattern.components),
            " ".join(pattern.constraints),
            " ".join(pattern.failure_modes),
            " ".join(pattern.metadata.get('tags', []))
        ]
        return " ".join(parts)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.0
    ) -> List[RetrievalResult]:
        """
        Retrieve top-K most relevant patterns for a query.

        Args:
            query: Free-form text describing the problem or code context
            top_k: Number of patterns to retrieve
            min_score: Minimum relevance score threshold

        Returns:
            List of RetrievalResult objects with patterns and scores
        """
        if self.use_simple_matching:
            return self._retrieve_simple(query, top_k, min_score)
        else:
            return self._retrieve_semantic(query, top_k, min_score)

    def _retrieve_simple(
        self,
        query: str,
        top_k: int,
        min_score: float
    ) -> List[RetrievalResult]:
        """Simple keyword-based retrieval"""
        query_lower = query.lower()
        query_terms = set(query_lower.split())

        results = []
        for pattern in self.library.patterns:
            pattern_text = self._pattern_to_text(pattern).lower()
            pattern_terms = set(pattern_text.split())

            # Calculate Jaccard similarity
            if query_terms and pattern_terms:
                intersection = query_terms.intersection(pattern_terms)
                union = query_terms.union(pattern_terms)
                score = len(intersection) / len(union)
            else:
                score = 0.0

            if score >= min_score:
                reasoning = self._generate_reasoning(query, pattern, score)
                results.append(RetrievalResult(
                    pattern=pattern,
                    score=score,
                    reasoning=reasoning
                ))

        # Sort by score descending
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def _retrieve_semantic(
        self,
        query: str,
        top_k: int,
        min_score: float
    ) -> List[RetrievalResult]:
        """Semantic retrieval using embeddings"""
        query_embedding = self.model.encode([query])[0]

        # Compute cosine similarity
        scores = []
        for i, pattern_embedding in enumerate(self.embeddings):
            similarity = np.dot(query_embedding, pattern_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(pattern_embedding)
            )
            scores.append((i, similarity))

        # Sort by similarity
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scores[:top_k]:
            if score >= min_score:
                pattern = self.library.patterns[idx]
                reasoning = self._generate_reasoning(query, pattern, score)
                results.append(RetrievalResult(
                    pattern=pattern,
                    score=score,
                    reasoning=reasoning
                ))

        return results

    def _generate_reasoning(
        self,
        query: str,
        pattern: Pattern,
        score: float
    ) -> str:
        """Generate human-readable reasoning for why pattern was retrieved"""
        reasons = []

        # Check problem type match
        if pattern.problem_type.lower() in query.lower():
            reasons.append(f"matches problem type '{pattern.problem_type}'")

        # Check component matches
        matching_components = [
            c for c in pattern.components
            if c.lower() in query.lower()
        ]
        if matching_components:
            reasons.append(f"contains components: {', '.join(matching_components)}")

        # Check tag matches
        tags = pattern.metadata.get('tags', [])
        matching_tags = [t for t in tags if t.lower() in query.lower()]
        if matching_tags:
            reasons.append(f"relevant tags: {', '.join(matching_tags)}")

        if not reasons:
            reasons.append(f"semantic similarity score: {score:.3f}")

        return "; ".join(reasons)

    def retrieve_structured(
        self,
        query: str,
        top_k: int = 3,
        include_rejected: bool = False
    ) -> Dict:
        """
        Retrieve patterns and return in structured format as per directive.

        Returns:
            {
                "query": original query,
                "retrieved_patterns": [...],
                "rejected_patterns": [...] (if include_rejected=True),
                "retrieval_metadata": {...}
            }
        """
        results = self.retrieve(query, top_k=top_k if not include_rejected else top_k * 2)

        retrieved = results[:top_k]
        rejected = results[top_k:] if include_rejected else []

        return {
            "query": query,
            "retrieved_patterns": [
                {
                    "pattern": r.pattern.to_dict(),
                    "score": r.score,
                    "reasoning": r.reasoning
                }
                for r in retrieved
            ],
            "rejected_patterns": [
                {
                    "pattern": r.pattern.to_dict(),
                    "score": r.score,
                    "reasoning": f"Score too low: {r.score:.3f}"
                }
                for r in rejected
            ],
            "retrieval_metadata": {
                "top_k": top_k,
                "method": "simple_matching" if self.use_simple_matching else "semantic",
                "total_patterns_searched": len(self.library.patterns)
            }
        }


def main():
    """Demo of pattern retrieval"""
    # Load library
    library_path = os.path.join(
        os.path.dirname(__file__),
        '..',
        'patterns',
        'pattern_library.json'
    )
    library = PatternLibrary.load(library_path)

    # Create retriever
    retriever = PatternRetriever(library, use_simple_matching=True)

    # Test queries
    test_queries = [
        "I need to handle failures when calling external APIs",
        "How do I process messages asynchronously?",
        "Distributed transaction across microservices",
        "Retry failed operations with backoff"
    ]

    print("Pattern Retrieval Demo\n" + "=" * 60)

    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 60)

        results = retriever.retrieve(query, top_k=2)

        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result.pattern.name} (score: {result.score:.3f})")
            print(f"   Reason: {result.reasoning}")
            print(f"   Problem type: {result.pattern.problem_type}")


if __name__ == "__main__":
    main()
