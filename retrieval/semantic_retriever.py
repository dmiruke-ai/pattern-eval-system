"""
Semantic Pattern Retrieval System

Advanced retrieval using:
- Semantic embeddings (sentence-transformers)
- Vector similarity search
- Hybrid ranking (keyword + semantic)
- ChromaDB integration for vector storage

Enhances the basic retrieval system with semantic understanding.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'patterns'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import json
import numpy as np
import logging

# LLM Integration
try:
    from llm.config import get_llm_client_for
    from llm.prompt_templates import PromptTemplates
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    logging.warning("LLM integration not available")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import semantic search libraries
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Warning: sentence-transformers not available. Using keyword-based retrieval.")

try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    print("Warning: ChromaDB not available. Using in-memory storage.")

from schema import Pattern, PatternLibrary


@dataclass
class RetrievalResult:
    """
    Result from pattern retrieval with scoring details.
    """
    pattern: Pattern
    score: float  # Overall relevance score (0-1)
    semantic_score: float = 0.0  # Semantic similarity score
    keyword_score: float = 0.0  # Keyword match score
    reasoning: str = ""  # Explanation of why pattern was retrieved

    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "pattern_id": self.pattern.id,
            "pattern_name": self.pattern.name,
            "score": self.score,
            "semantic_score": self.semantic_score,
            "keyword_score": self.keyword_score,
            "reasoning": self.reasoning,
            "metadata": self.metadata
        }


class SemanticEmbedder:
    """
    Creates semantic embeddings for patterns and queries.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu"
    ):
        """
        Initialize embedder.

        Args:
            model_name: SentenceTransformer model name
            device: "cpu" or "cuda"
        """
        self.model_name = model_name
        self.device = device
        self.model = None

        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                print(f"Loading embedding model: {model_name}...")
                self.model = SentenceTransformer(model_name, device=device)
                print("Model loaded successfully")
            except Exception as e:
                print(f"Warning: Could not load embedding model: {e}")

    def embed_pattern(self, pattern: Pattern) -> np.ndarray:
        """
        Create embedding for a pattern.

        Combines pattern name, problem type, components, and constraints.
        """
        # Create rich text representation
        text_parts = [
            pattern.name,
            f"Problem type: {pattern.problem_type}",
            f"Components: {', '.join(pattern.components)}",
            f"Constraints: {', '.join(pattern.constraints[:3])}"  # First 3 constraints
        ]

        text = " | ".join(text_parts)

        return self.embed_text(text)

    def embed_text(self, text: str) -> np.ndarray:
        """Create embedding for arbitrary text"""
        if self.model is None:
            # Return mock embedding
            return self._mock_embedding(text)

        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
        except Exception as e:
            print(f"Warning: Embedding failed: {e}")
            return self._mock_embedding(text)

    def _mock_embedding(self, text: str) -> np.ndarray:
        """Generate deterministic mock embedding based on text"""
        # Use hash of text to generate consistent embedding
        seed = hash(text) % (2**32)
        np.random.seed(seed)
        embedding = np.random.randn(384)  # MiniLM embedding size
        # Normalize
        embedding = embedding / np.linalg.norm(embedding)
        return embedding

    def cosine_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """Calculate cosine similarity between embeddings"""
        if embedding1 is None or embedding2 is None:
            return 0.0

        # Normalize
        embedding1 = embedding1 / (np.linalg.norm(embedding1) + 1e-8)
        embedding2 = embedding2 / (np.linalg.norm(embedding2) + 1e-8)

        # Cosine similarity
        similarity = np.dot(embedding1, embedding2)

        return float(np.clip(similarity, 0.0, 1.0))


class VectorStore:
    """
    Vector storage and retrieval using ChromaDB.
    Falls back to in-memory storage if ChromaDB not available.
    """

    def __init__(
        self,
        collection_name: str = "patterns",
        persist_directory: Optional[str] = None
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None

        # In-memory fallback
        self.embeddings: Dict[str, np.ndarray] = {}
        self.metadata: Dict[str, Dict] = {}

        if CHROMADB_AVAILABLE and persist_directory:
            self._init_chromadb()

    def _init_chromadb(self):
        """Initialize ChromaDB client"""
        try:
            settings = Settings(
                persist_directory=self.persist_directory,
                anonymized_telemetry=False
            )
            self.client = chromadb.Client(settings)

            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Pattern embeddings"}
            )
            print(f"ChromaDB initialized: {self.collection_name}")
        except Exception as e:
            print(f"Warning: ChromaDB initialization failed: {e}")
            self.client = None

    def add(
        self,
        pattern_id: str,
        embedding: np.ndarray,
        metadata: Dict
    ):
        """Add pattern embedding to store"""
        if self.collection:
            # Use ChromaDB
            try:
                self.collection.add(
                    ids=[pattern_id],
                    embeddings=[embedding.tolist()],
                    metadatas=[metadata]
                )
            except Exception as e:
                print(f"Warning: ChromaDB add failed: {e}")
                # Fallback to in-memory
                self.embeddings[pattern_id] = embedding
                self.metadata[pattern_id] = metadata
        else:
            # In-memory storage
            self.embeddings[pattern_id] = embedding
            self.metadata[pattern_id] = metadata

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10
    ) -> List[Tuple[str, float, Dict]]:
        """
        Search for similar patterns.

        Returns: List of (pattern_id, similarity_score, metadata)
        """
        if self.collection:
            # Use ChromaDB
            try:
                results = self.collection.query(
                    query_embeddings=[query_embedding.tolist()],
                    n_results=top_k
                )

                # Format results
                pattern_results = []
                if results['ids'] and results['distances'] and results['metadatas']:
                    for pattern_id, distance, metadata in zip(
                        results['ids'][0],
                        results['distances'][0],
                        results['metadatas'][0]
                    ):
                        # Convert distance to similarity (0-1 scale)
                        similarity = 1.0 / (1.0 + distance)
                        pattern_results.append((pattern_id, similarity, metadata))

                return pattern_results

            except Exception as e:
                print(f"Warning: ChromaDB search failed: {e}")
                # Fallback to in-memory

        # In-memory search
        if not self.embeddings:
            return []

        similarities = []
        for pattern_id, embedding in self.embeddings.items():
            # Calculate cosine similarity
            similarity = np.dot(query_embedding, embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(embedding) + 1e-8
            )
            similarities.append((
                pattern_id,
                float(np.clip(similarity, 0.0, 1.0)),
                self.metadata.get(pattern_id, {})
            ))

        # Sort by similarity and return top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]


class HybridRetriever:
    """
    Hybrid retrieval combining semantic and keyword-based search.
    """

    def __init__(
        self,
        pattern_library: PatternLibrary,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3,
        model_name: str = "all-MiniLM-L6-v2",
        persist_directory: Optional[str] = None,
        use_llm_reasoning: bool = True
    ):
        """
        Initialize hybrid retriever.

        Args:
            pattern_library: Pattern library to search
            semantic_weight: Weight for semantic similarity (0-1)
            keyword_weight: Weight for keyword matching (0-1)
            model_name: SentenceTransformer model name
            persist_directory: Directory for ChromaDB persistence
            use_llm_reasoning: Use LLM for retrieval reasoning (default: True)
        """
        self.library = pattern_library
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight
        self.use_llm_reasoning = use_llm_reasoning

        # Initialize components
        self.embedder = SemanticEmbedder(model_name=model_name)
        self.vector_store = VectorStore(
            collection_name="patterns",
            persist_directory=persist_directory
        )

        # Initialize LLM client for reasoning
        self.llm_client = None
        if use_llm_reasoning and LLM_AVAILABLE:
            try:
                self.llm_client = get_llm_client_for('retrieval_reasoning')
                if self.llm_client:
                    logger.info("LLM reasoning enabled for retrieval")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM client: {e}")

        # Index patterns
        self._index_patterns()

    def _index_patterns(self):
        """Create embeddings and index all patterns"""
        print(f"Indexing {len(self.library.patterns)} patterns...")

        for pattern in self.library.patterns:
            # Create embedding
            embedding = self.embedder.embed_pattern(pattern)

            # Store in vector store
            metadata = {
                "pattern_id": pattern.id,
                "name": pattern.name,
                "problem_type": pattern.problem_type,
                "num_components": len(pattern.components)
            }

            self.vector_store.add(pattern.id, embedding, metadata)

        print("Indexing complete")

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filter_problem_type: Optional[str] = None
    ) -> List[RetrievalResult]:
        """
        Retrieve patterns using hybrid search.

        Args:
            query: Search query
            top_k: Number of results to return
            filter_problem_type: Optional filter by problem type

        Returns:
            List of RetrievalResult sorted by relevance
        """
        results = []

        # 1. Semantic search
        query_embedding = self.embedder.embed_text(query)
        semantic_results = self.vector_store.search(query_embedding, top_k=top_k * 2)

        # 2. Keyword search
        keyword_results = self._keyword_search(query, top_k * 2)

        # 3. Combine and re-rank
        combined_scores = {}

        for pattern_id, semantic_score, metadata in semantic_results:
            combined_scores[pattern_id] = {
                "semantic": semantic_score,
                "keyword": 0.0,
                "metadata": metadata
            }

        for pattern_id, keyword_score in keyword_results:
            if pattern_id in combined_scores:
                combined_scores[pattern_id]["keyword"] = keyword_score
            else:
                combined_scores[pattern_id] = {
                    "semantic": 0.0,
                    "keyword": keyword_score,
                    "metadata": {}
                }

        # Calculate hybrid scores
        for pattern_id in combined_scores:
            semantic = combined_scores[pattern_id]["semantic"]
            keyword = combined_scores[pattern_id]["keyword"]

            # Weighted combination
            hybrid_score = (
                self.semantic_weight * semantic +
                self.keyword_weight * keyword
            )
            combined_scores[pattern_id]["hybrid"] = hybrid_score

        # Sort by hybrid score
        sorted_patterns = sorted(
            combined_scores.items(),
            key=lambda x: x[1]["hybrid"],
            reverse=True
        )

        # Create RetrievalResults
        for pattern_id, scores in sorted_patterns[:top_k]:
            pattern = self.library.get_pattern(pattern_id)
            if pattern is None:
                continue

            # Apply filter if specified
            if filter_problem_type and pattern.problem_type != filter_problem_type:
                continue

            # Generate reasoning
            reasoning = self._generate_reasoning(
                pattern,
                scores["semantic"],
                scores["keyword"],
                query
            )

            result = RetrievalResult(
                pattern=pattern,
                score=scores["hybrid"],
                semantic_score=scores["semantic"],
                keyword_score=scores["keyword"],
                reasoning=reasoning,
                metadata=scores.get("metadata", {})
            )

            results.append(result)

        return results

    def _keyword_search(
        self,
        query: str,
        top_k: int
    ) -> List[Tuple[str, float]]:
        """Perform keyword-based search"""
        query_terms = set(query.lower().split())
        scores = []

        for pattern in self.library.patterns:
            # Create searchable text
            pattern_text = " ".join([
                pattern.name,
                pattern.problem_type,
                " ".join(pattern.components),
                " ".join(pattern.constraints)
            ]).lower()

            pattern_terms = set(pattern_text.split())

            # Calculate overlap
            overlap = query_terms.intersection(pattern_terms)
            score = len(overlap) / len(query_terms) if query_terms else 0.0

            scores.append((pattern.id, score))

        # Sort and return top-k
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def _generate_reasoning(
        self,
        pattern: Pattern,
        semantic_score: float,
        keyword_score: float,
        query: Optional[str] = None
    ) -> str:
        """
        Generate explanation for why pattern was retrieved.

        Tries LLM first if available, falls back to deterministic reasoning.
        """
        # Try LLM reasoning if enabled and available
        if self.use_llm_reasoning and self.llm_client and query:
            try:
                llm_reasoning = self._generate_llm_reasoning(
                    query, pattern, semantic_score, keyword_score
                )
                if llm_reasoning:
                    return llm_reasoning
            except Exception as e:
                logger.debug(f"LLM reasoning failed, using deterministic: {e}")

        # Fallback to deterministic reasoning
        return self._deterministic_reasoning(pattern, semantic_score, keyword_score)

    def _generate_llm_reasoning(
        self,
        query: str,
        pattern: Pattern,
        semantic_score: float,
        keyword_score: float
    ) -> str:
        """Generate LLM-based reasoning"""
        # Create prompt
        prompt = PromptTemplates.format_retrieval_reasoning(
            query=query,
            pattern_name=pattern.name,
            problem_type=pattern.problem_type,
            components=pattern.components,
            semantic_score=semantic_score,
            keyword_score=keyword_score
        )

        # Generate with cache
        response = self.llm_client.generate_with_cache(prompt)
        return response.content.strip()

    def _deterministic_reasoning(
        self,
        pattern: Pattern,
        semantic_score: float,
        keyword_score: float
    ) -> str:
        """Deterministic fallback reasoning"""
        parts = []

        if semantic_score > 0.7:
            parts.append(f"High semantic match ({semantic_score:.2f})")
        elif semantic_score > 0.5:
            parts.append(f"Moderate semantic match ({semantic_score:.2f})")

        if keyword_score > 0.5:
            parts.append(f"Strong keyword overlap ({keyword_score:.2f})")

        if pattern.problem_type:
            parts.append(f"Addresses {pattern.problem_type}")

        return "; ".join(parts) if parts else "Retrieved by hybrid search"


def main():
    """Demo of semantic retrieval"""
    from schema import Pattern

    print("=" * 70)
    print("SEMANTIC RETRIEVAL DEMO")
    print("=" * 70)

    # Create sample library
    library = PatternLibrary()

    patterns_data = [
        {
            "id": "circuit_breaker",
            "name": "Circuit Breaker",
            "problem_type": "error_handling",
            "components": ["Circuit Breaker", "State Machine", "Health Check"],
            "constraints": ["Timeout configuration", "Failure threshold"],
            "failure_modes": ["Stuck open"],
            "tradeoffs": ["Availability vs Latency"]
        },
        {
            "id": "retry_backoff",
            "name": "Retry with Exponential Backoff",
            "problem_type": "error_handling",
            "components": ["Retry Logic", "Backoff Strategy"],
            "constraints": ["Max retry limit"],
            "failure_modes": ["Thundering herd"],
            "tradeoffs": ["Latency vs Reliability"]
        },
        {
            "id": "producer_consumer",
            "name": "Producer-Consumer",
            "problem_type": "concurrency",
            "components": ["Producer", "Consumer", "Queue", "Buffer"],
            "constraints": ["Bounded queue"],
            "failure_modes": ["Queue overflow", "Deadlock"],
            "tradeoffs": ["Throughput vs Memory"]
        },
        {
            "id": "saga_pattern",
            "name": "Saga Pattern",
            "problem_type": "state_management",
            "components": ["Orchestrator", "Local Transactions", "Compensating Transactions"],
            "constraints": ["Idempotent operations"],
            "failure_modes": ["Partial compensation failure"],
            "tradeoffs": ["Consistency vs Availability"]
        }
    ]

    for data in patterns_data:
        pattern = Pattern(**data)
        library.add_pattern(pattern)

    print(f"\nCreated library with {len(library.patterns)} patterns\n")

    # Initialize retriever
    print("Initializing hybrid retriever...")
    retriever = HybridRetriever(
        library,
        semantic_weight=0.7,
        keyword_weight=0.3
    )
    print()

    # Test queries
    queries = [
        "Build resilient API with retry logic",
        "Handle failures gracefully in distributed system",
        "Process events concurrently with multiple workers",
        "Implement distributed transaction across microservices"
    ]

    for i, query in enumerate(queries, 1):
        print("=" * 70)
        print(f"QUERY {i}: {query}")
        print("=" * 70)

        results = retriever.retrieve(query, top_k=3)

        print(f"\nTop {len(results)} Results:\n")

        for rank, result in enumerate(results, 1):
            print(f"{rank}. {result.pattern.name} (ID: {result.pattern.id})")
            print(f"   Overall Score: {result.score:.3f}")
            print(f"   Semantic: {result.semantic_score:.3f} | Keyword: {result.keyword_score:.3f}")
            print(f"   Reasoning: {result.reasoning}")
            print(f"   Problem Type: {result.pattern.problem_type}")
            print()

    # Save example results
    print("=" * 70)
    print("Saving example results...")

    example_results = retriever.retrieve(queries[0], top_k=5)
    output = {
        "query": queries[0],
        "results": [r.to_dict() for r in example_results]
    }

    filename = "semantic_retrieval_results.json"
    with open(filename, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to: {filename}")


if __name__ == "__main__":
    main()
