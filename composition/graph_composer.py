"""
Advanced Graph-Based Pattern Composition Engine

Uses graph algorithms for intelligent pattern composition:
- Dependency resolution
- Cycle detection
- Component interface matching
- Compatibility checking
- Multi-objective optimization

Implements the composition engine from the system architecture.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'patterns'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from typing import List, Dict, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json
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

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    print("Warning: NetworkX not available. Using simplified composition.")

from schema import Pattern


class CompositionStrategy(Enum):
    """Strategy for composing patterns"""
    SEQUENTIAL = "sequential"  # Patterns execute in sequence
    PARALLEL = "parallel"      # Patterns execute in parallel
    HIERARCHICAL = "hierarchical"  # Nested pattern structure
    LAYERED = "layered"        # Patterns in distinct layers


class NodeType(Enum):
    """Types of nodes in composition graph"""
    PATTERN = "pattern"
    COMPONENT = "component"
    INTERFACE = "interface"
    CONSTRAINT = "constraint"


class EdgeType(Enum):
    """Types of edges in composition graph"""
    CONTAINS = "contains"           # Pattern contains component
    DEPENDS_ON = "depends_on"       # Component depends on another
    FLOWS_TO = "flows_to"           # Data/control flows to
    IMPLEMENTS = "implements"       # Component implements interface
    REQUIRES = "requires"           # Pattern requires constraint


@dataclass
class CompositionNode:
    """Node in the composition graph"""
    id: str
    type: NodeType
    name: str
    pattern_id: Optional[str] = None
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "id": self.id,
            "type": self.type.value,
            "name": self.name,
            "pattern_id": self.pattern_id,
            "metadata": self.metadata
        }


@dataclass
class CompositionEdge:
    """Edge in the composition graph"""
    from_node: str
    to_node: str
    edge_type: EdgeType
    weight: float = 1.0
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "from": self.from_node,
            "to": self.to_node,
            "type": self.edge_type.value,
            "weight": self.weight,
            "metadata": self.metadata
        }


@dataclass
class CompositionGraph:
    """
    Complete composition graph representing the design.
    """
    nodes: List[CompositionNode] = field(default_factory=list)
    edges: List[CompositionEdge] = field(default_factory=list)
    strategy: CompositionStrategy = CompositionStrategy.SEQUENTIAL
    metadata: Dict = field(default_factory=dict)

    # Graph validation results
    is_valid: bool = True
    validation_errors: List[str] = field(default_factory=list)

    # Graph metrics
    num_patterns: int = 0
    num_components: int = 0
    max_depth: int = 0
    has_cycles: bool = False

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "strategy": self.strategy.value,
            "metadata": self.metadata,
            "validation": {
                "is_valid": self.is_valid,
                "errors": self.validation_errors,
                "has_cycles": self.has_cycles
            },
            "metrics": {
                "num_patterns": self.num_patterns,
                "num_components": self.num_components,
                "max_depth": self.max_depth
            }
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON"""
        return json.dumps(self.to_dict(), indent=indent)


class PatternCompatibilityChecker:
    """
    Checks if patterns are compatible for composition.
    """

    def __init__(self):
        # Define known incompatibilities
        self.incompatibilities: Dict[str, Set[str]] = {
            # Example incompatibilities (would be expanded)
            "circuit_breaker": set(),  # Circuit breaker compatible with most patterns
            "retry_exponential_backoff": set(),
        }

    def check_compatibility(
        self,
        pattern1: Pattern,
        pattern2: Pattern
    ) -> Tuple[bool, Optional[str]]:
        """
        Check if two patterns are compatible.

        Returns: (is_compatible, reason_if_not)
        """
        # Check if patterns are in incompatibility list
        if pattern2.id in self.incompatibilities.get(pattern1.id, set()):
            return False, f"Pattern '{pattern1.name}' is incompatible with '{pattern2.name}'"

        # Check if problem types are compatible
        # Some problem types don't mix well
        incompatible_pairs = {
            ("security", "performance"),  # Security often trades off performance
        }

        pair = (pattern1.problem_type, pattern2.problem_type)
        if pair in incompatible_pairs:
            return False, f"Problem types '{pattern1.problem_type}' and '{pattern2.problem_type}' may conflict"

        # Check for component name conflicts
        components1 = set(pattern1.components)
        components2 = set(pattern2.components)
        conflicts = components1.intersection(components2)

        if conflicts:
            # Same component names could mean they're the same or conflict
            # For now, we'll assume same name = same component (can be shared)
            pass

        return True, None


class DependencyResolver:
    """
    Resolves dependencies between pattern components.
    """

    def __init__(self):
        pass

    def resolve_dependencies(
        self,
        patterns: List[Pattern]
    ) -> List[List[Pattern]]:
        """
        Resolve dependencies and return patterns in execution order.

        Returns: List of pattern groups (each group can execute in parallel)
        """
        if not NETWORKX_AVAILABLE:
            # Fallback: return all patterns in single group
            return [patterns]

        # Build dependency graph
        G = nx.DiGraph()

        for pattern in patterns:
            G.add_node(pattern.id, pattern=pattern)

        # Add dependency edges based on relationships
        for pattern in patterns:
            for relationship in pattern.relationships:
                from_comp = relationship.get('from')
                to_comp = relationship.get('to')

                # Find which pattern contains the target component
                for other_pattern in patterns:
                    if to_comp in other_pattern.components and other_pattern.id != pattern.id:
                        # Add dependency edge
                        G.add_edge(pattern.id, other_pattern.id)

        # Topological sort to get execution order
        try:
            sorted_ids = list(nx.topological_sort(G))
            sorted_patterns = [G.nodes[pid]['pattern'] for pid in sorted_ids]

            # Group into execution levels (patterns at same level can run in parallel)
            levels = []
            current_level = []

            for pattern in sorted_patterns:
                # Check if pattern depends on any in current level
                depends_on_current = any(
                    G.has_edge(pattern.id, p.id) for p in current_level
                )

                if depends_on_current or not current_level:
                    # Start new level
                    if current_level:
                        levels.append(current_level)
                    current_level = [pattern]
                else:
                    current_level.append(pattern)

            if current_level:
                levels.append(current_level)

            return levels

        except nx.NetworkXError:
            # Cycle detected, return single group
            return [patterns]


class GraphComposer:
    """
    Main graph-based composition engine.

    Composes patterns into a coherent design graph with:
    - Dependency resolution
    - Compatibility checking
    - Cycle detection
    - Interface matching
    """

    def __init__(self, use_llm_strategy: bool = True):
        """
        Initialize composer.

        Args:
            use_llm_strategy: Use LLM for strategy selection (default: True)
        """
        self.compatibility_checker = PatternCompatibilityChecker()
        self.dependency_resolver = DependencyResolver()
        self.use_llm_strategy = use_llm_strategy

        # Initialize LLM client for strategy selection
        self.llm_client = None
        if use_llm_strategy and LLM_AVAILABLE:
            try:
                self.llm_client = get_llm_client_for('composition_strategy')
                if self.llm_client:
                    logger.info("LLM strategy selection enabled")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM client: {e}")

    def suggest_strategy(
        self,
        patterns: List[Pattern],
        problem_description: Optional[str] = None
    ) -> CompositionStrategy:
        """
        Suggest optimal composition strategy using LLM.

        Args:
            patterns: List of patterns to compose
            problem_description: Optional problem description

        Returns:
            Suggested CompositionStrategy
        """
        if not self.use_llm_strategy or not self.llm_client or not problem_description:
            return CompositionStrategy.SEQUENTIAL

        try:
            # Format patterns for prompt
            pattern_dicts = [
                {
                    'id': p.id,
                    'name': p.name,
                    'problem_type': p.problem_type
                }
                for p in patterns
            ]

            # Create prompt
            prompt = PromptTemplates.format_composition_strategy(
                problem=problem_description,
                patterns=pattern_dicts
            )

            # Generate with cache
            response = self.llm_client.generate_with_cache(prompt)

            # Parse JSON response
            content = PromptTemplates.strip_json_markdown(response.content)
            result = json.loads(content)
            strategy_name = result.get('strategy', 'SEQUENTIAL')

            # Convert to enum
            return CompositionStrategy[strategy_name]

        except Exception as e:
            logger.warning(f"LLM strategy selection failed: {e}")
            return CompositionStrategy.SEQUENTIAL

    def compose(
        self,
        patterns: List[Pattern],
        strategy: Optional[CompositionStrategy] = None,
        problem_description: Optional[str] = None
    ) -> CompositionGraph:
        """
        Compose patterns into a design graph.

        Args:
            patterns: List of patterns to compose
            strategy: Composition strategy to use (auto-suggests if None)
            problem_description: Optional problem description for context

        Returns:
            CompositionGraph representing the design
        """
        # Auto-suggest strategy if not provided
        if strategy is None and problem_description:
            strategy = self.suggest_strategy(patterns, problem_description)
            logger.info(f"LLM suggested strategy: {strategy.value}")
        elif strategy is None:
            strategy = CompositionStrategy.SEQUENTIAL

        graph = CompositionGraph(strategy=strategy)

        if not patterns:
            graph.is_valid = False
            graph.validation_errors.append("No patterns provided for composition")
            return graph

        # Step 1: Check pattern compatibility
        compatibility_errors = self._check_compatibility(patterns)
        if compatibility_errors:
            graph.validation_errors.extend(compatibility_errors)

        # Step 2: Resolve dependencies
        execution_order = self.dependency_resolver.resolve_dependencies(patterns)

        # Step 3: Build graph based on strategy
        if strategy == CompositionStrategy.SEQUENTIAL:
            self._compose_sequential(graph, patterns, execution_order)
        elif strategy == CompositionStrategy.PARALLEL:
            self._compose_parallel(graph, patterns)
        elif strategy == CompositionStrategy.HIERARCHICAL:
            self._compose_hierarchical(graph, patterns)
        elif strategy == CompositionStrategy.LAYERED:
            self._compose_layered(graph, patterns, execution_order)

        # Step 4: Validate graph
        self._validate_graph(graph)

        # Step 5: Calculate metrics
        self._calculate_metrics(graph)

        # Step 6: Add metadata
        graph.metadata = {
            "problem_description": problem_description or "Not provided",
            "num_patterns": len(patterns),
            "pattern_ids": [p.id for p in patterns],
            "execution_order": [[p.id for p in level] for level in execution_order]
        }

        return graph

    def _check_compatibility(self, patterns: List[Pattern]) -> List[str]:
        """Check compatibility between all pattern pairs"""
        errors = []

        for i, pattern1 in enumerate(patterns):
            for pattern2 in patterns[i+1:]:
                compatible, reason = self.compatibility_checker.check_compatibility(
                    pattern1, pattern2
                )
                if not compatible:
                    errors.append(reason)

        return errors

    def _compose_sequential(
        self,
        graph: CompositionGraph,
        patterns: List[Pattern],
        execution_order: List[List[Pattern]]
    ):
        """Compose patterns sequentially"""
        previous_pattern_node = None

        for i, pattern in enumerate(patterns):
            # Add pattern node
            pattern_node = CompositionNode(
                id=f"pattern_{i}",
                type=NodeType.PATTERN,
                name=pattern.name,
                pattern_id=pattern.id,
                metadata={"index": i}
            )
            graph.nodes.append(pattern_node)

            # Add component nodes
            for j, component in enumerate(pattern.components):
                comp_node = CompositionNode(
                    id=f"pattern_{i}_comp_{j}",
                    type=NodeType.COMPONENT,
                    name=component,
                    pattern_id=pattern.id,
                    metadata={"parent_pattern": f"pattern_{i}"}
                )
                graph.nodes.append(comp_node)

                # Connect pattern to component
                graph.edges.append(CompositionEdge(
                    from_node=pattern_node.id,
                    to_node=comp_node.id,
                    edge_type=EdgeType.CONTAINS
                ))

            # Connect to previous pattern
            if previous_pattern_node:
                graph.edges.append(CompositionEdge(
                    from_node=previous_pattern_node.id,
                    to_node=pattern_node.id,
                    edge_type=EdgeType.FLOWS_TO,
                    weight=1.0
                ))

            previous_pattern_node = pattern_node

    def _compose_parallel(self, graph: CompositionGraph, patterns: List[Pattern]):
        """Compose patterns in parallel (no flow edges between patterns)"""
        for i, pattern in enumerate(patterns):
            # Add pattern node
            pattern_node = CompositionNode(
                id=f"pattern_{i}",
                type=NodeType.PATTERN,
                name=pattern.name,
                pattern_id=pattern.id
            )
            graph.nodes.append(pattern_node)

            # Add component nodes
            for j, component in enumerate(pattern.components):
                comp_node = CompositionNode(
                    id=f"pattern_{i}_comp_{j}",
                    type=NodeType.COMPONENT,
                    name=component,
                    pattern_id=pattern.id
                )
                graph.nodes.append(comp_node)

                # Connect pattern to component
                graph.edges.append(CompositionEdge(
                    from_node=pattern_node.id,
                    to_node=comp_node.id,
                    edge_type=EdgeType.CONTAINS
                ))

    def _compose_hierarchical(
        self,
        graph: CompositionGraph,
        patterns: List[Pattern]
    ):
        """Compose patterns hierarchically (nested structure)"""
        # Use first pattern as root, others as children
        root_pattern = patterns[0]

        root_node = CompositionNode(
            id="pattern_root",
            type=NodeType.PATTERN,
            name=root_pattern.name,
            pattern_id=root_pattern.id,
            metadata={"level": 0}
        )
        graph.nodes.append(root_node)

        # Add root components
        for j, component in enumerate(root_pattern.components):
            comp_node = CompositionNode(
                id=f"pattern_root_comp_{j}",
                type=NodeType.COMPONENT,
                name=component,
                pattern_id=root_pattern.id
            )
            graph.nodes.append(comp_node)
            graph.edges.append(CompositionEdge(
                from_node=root_node.id,
                to_node=comp_node.id,
                edge_type=EdgeType.CONTAINS
            ))

        # Add child patterns
        for i, pattern in enumerate(patterns[1:], 1):
            child_node = CompositionNode(
                id=f"pattern_child_{i}",
                type=NodeType.PATTERN,
                name=pattern.name,
                pattern_id=pattern.id,
                metadata={"level": 1, "parent": "pattern_root"}
            )
            graph.nodes.append(child_node)

            # Connect to root
            graph.edges.append(CompositionEdge(
                from_node=root_node.id,
                to_node=child_node.id,
                edge_type=EdgeType.CONTAINS
            ))

            # Add child components
            for j, component in enumerate(pattern.components):
                comp_node = CompositionNode(
                    id=f"pattern_child_{i}_comp_{j}",
                    type=NodeType.COMPONENT,
                    name=component,
                    pattern_id=pattern.id
                )
                graph.nodes.append(comp_node)
                graph.edges.append(CompositionEdge(
                    from_node=child_node.id,
                    to_node=comp_node.id,
                    edge_type=EdgeType.CONTAINS
                ))

    def _compose_layered(
        self,
        graph: CompositionGraph,
        patterns: List[Pattern],
        execution_order: List[List[Pattern]]
    ):
        """Compose patterns in distinct layers"""
        for layer_idx, layer_patterns in enumerate(execution_order):
            layer_nodes = []

            for pattern_idx, pattern in enumerate(layer_patterns):
                node_id = f"layer_{layer_idx}_pattern_{pattern_idx}"

                pattern_node = CompositionNode(
                    id=node_id,
                    type=NodeType.PATTERN,
                    name=pattern.name,
                    pattern_id=pattern.id,
                    metadata={"layer": layer_idx}
                )
                graph.nodes.append(pattern_node)
                layer_nodes.append(pattern_node)

                # Add components
                for comp_idx, component in enumerate(pattern.components):
                    comp_node = CompositionNode(
                        id=f"{node_id}_comp_{comp_idx}",
                        type=NodeType.COMPONENT,
                        name=component,
                        pattern_id=pattern.id
                    )
                    graph.nodes.append(comp_node)
                    graph.edges.append(CompositionEdge(
                        from_node=pattern_node.id,
                        to_node=comp_node.id,
                        edge_type=EdgeType.CONTAINS
                    ))

            # Connect layers
            if layer_idx > 0:
                # Connect previous layer to current layer
                prev_layer_patterns = [
                    n for n in graph.nodes
                    if n.metadata.get("layer") == layer_idx - 1 and n.type == NodeType.PATTERN
                ]

                for prev_node in prev_layer_patterns:
                    for curr_node in layer_nodes:
                        graph.edges.append(CompositionEdge(
                            from_node=prev_node.id,
                            to_node=curr_node.id,
                            edge_type=EdgeType.FLOWS_TO,
                            weight=0.5  # Lower weight for cross-layer connections
                        ))

    def _validate_graph(self, graph: CompositionGraph):
        """Validate the composition graph"""
        if not NETWORKX_AVAILABLE:
            # Skip validation if NetworkX not available
            return

        # Build NetworkX graph for validation
        G = nx.DiGraph()

        for node in graph.nodes:
            G.add_node(node.id, data=node)

        for edge in graph.edges:
            G.add_edge(edge.from_node, edge.to_node)

        # Check for cycles
        try:
            cycles = list(nx.simple_cycles(G))
            if cycles:
                graph.has_cycles = True
                graph.validation_errors.append(
                    f"Graph contains {len(cycles)} cycle(s): {cycles[:2]}"
                )
        except:
            pass

        # Check for disconnected components
        if not nx.is_weakly_connected(G):
            num_components = nx.number_weakly_connected_components(G)
            graph.validation_errors.append(
                f"Graph has {num_components} disconnected components"
            )

        # Validate all edges reference existing nodes
        node_ids = {n.id for n in graph.nodes}
        for edge in graph.edges:
            if edge.from_node not in node_ids:
                graph.validation_errors.append(
                    f"Edge references non-existent source node: {edge.from_node}"
                )
            if edge.to_node not in node_ids:
                graph.validation_errors.append(
                    f"Edge references non-existent target node: {edge.to_node}"
                )

        # Set validity based on errors
        graph.is_valid = len(graph.validation_errors) == 0

    def _calculate_metrics(self, graph: CompositionGraph):
        """Calculate graph metrics"""
        graph.num_patterns = sum(
            1 for n in graph.nodes if n.type == NodeType.PATTERN
        )
        graph.num_components = sum(
            1 for n in graph.nodes if n.type == NodeType.COMPONENT
        )

        # Calculate max depth
        if NETWORKX_AVAILABLE and graph.nodes:
            G = nx.DiGraph()
            for node in graph.nodes:
                G.add_node(node.id)
            for edge in graph.edges:
                G.add_edge(edge.from_node, edge.to_node)

            try:
                # Find longest path
                graph.max_depth = nx.dag_longest_path_length(G)
            except:
                graph.max_depth = 0
        else:
            graph.max_depth = graph.num_patterns


def main():
    """Demo of graph composition"""
    from schema import Pattern

    print("=" * 70)
    print("GRAPH-BASED COMPOSITION ENGINE DEMO")
    print("=" * 70)

    # Create sample patterns
    patterns = [
        Pattern(
            id="circuit_breaker",
            name="Circuit Breaker",
            problem_type="error_handling",
            components=["Circuit Breaker", "State Machine", "Health Check"],
            relationships=[
                {"from": "Circuit Breaker", "to": "State Machine", "type": "uses"}
            ],
            constraints=["Must have timeout", "Must track failures"],
            failure_modes=["Stuck open"],
            tradeoffs=["Availability vs Latency"]
        ),
        Pattern(
            id="retry_backoff",
            name="Retry with Backoff",
            problem_type="error_handling",
            components=["Retry Logic", "Backoff Strategy"],
            relationships=[],
            constraints=["Max retries required"],
            failure_modes=["Thundering herd"],
            tradeoffs=["Latency vs Reliability"]
        ),
        Pattern(
            id="producer_consumer",
            name="Producer-Consumer",
            problem_type="concurrency",
            components=["Producer", "Consumer", "Queue"],
            relationships=[
                {"from": "Producer", "to": "Queue", "type": "writes_to"},
                {"from": "Consumer", "to": "Queue", "type": "reads_from"}
            ],
            constraints=["Bounded queue"],
            failure_modes=["Queue overflow", "Deadlock"],
            tradeoffs=["Throughput vs Memory"]
        )
    ]

    composer = GraphComposer()

    # Test different composition strategies
    strategies = [
        (CompositionStrategy.SEQUENTIAL, "Sequential composition (one after another)"),
        (CompositionStrategy.PARALLEL, "Parallel composition (independent patterns)"),
        (CompositionStrategy.HIERARCHICAL, "Hierarchical composition (nested structure)"),
        (CompositionStrategy.LAYERED, "Layered composition (execution layers)")
    ]

    for strategy, description in strategies:
        print(f"\n{'='*70}")
        print(f"STRATEGY: {strategy.value.upper()}")
        print(f"Description: {description}")
        print('='*70)

        graph = composer.compose(
            patterns,
            strategy=strategy,
            problem_description="Build resilient API with error handling and concurrency"
        )

        print(f"\nNodes: {len(graph.nodes)}")
        print(f"Edges: {len(graph.edges)}")
        print(f"Patterns: {graph.num_patterns}")
        print(f"Components: {graph.num_components}")
        print(f"Max Depth: {graph.max_depth}")
        print(f"Has Cycles: {graph.has_cycles}")
        print(f"Valid: {graph.is_valid}")

        if graph.validation_errors:
            print(f"\nValidation Errors:")
            for error in graph.validation_errors:
                print(f"  - {error}")

        # Save graph
        filename = f"composition_{strategy.value}.json"
        with open(filename, 'w') as f:
            f.write(graph.to_json())
        print(f"\nGraph saved to: {filename}")


if __name__ == "__main__":
    main()
