"""
Pattern-Based Design System API

End-to-end workflow: Problem → Pattern Retrieval → Composition → Evaluation
Implements the core philosophy from the directive.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'patterns'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'retrieval'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'evaluation'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from typing import List, Dict, Optional
import json
import logging
from dataclasses import dataclass

from schema import Pattern, PatternLibrary
from pattern_retrieval import PatternRetriever, RetrievalResult
from evaluator import PatternEvaluator, DesignComposition, EvaluationResult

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


@dataclass
class DesignRequest:
    """Request for designing a system"""
    problem_description: str
    constraints: Optional[List[str]] = None
    max_patterns: int = 3


@dataclass
class DesignResponse:
    """Complete design response with evaluation"""
    problem: str
    retrieved_patterns: List[Dict]
    selected_patterns: List[Dict]
    rejected_patterns: List[Dict]
    composition: Optional[Dict]
    evaluation: Dict
    reasoning: str


class PatternBasedDesignSystem:
    """
    Main system that orchestrates the pattern-based design workflow.

    Philosophy: Problem → Pattern Retrieval → Pattern Composition → Evaluation → Refinement
    """

    def __init__(self, library_path: str, use_llm_constraints: bool = True):
        """
        Initialize system with pattern library.

        Args:
            library_path: Path to pattern library JSON
            use_llm_constraints: Use LLM for constraint validation (default: True)
        """
        self.library = PatternLibrary.load(library_path)
        self.retriever = PatternRetriever(self.library, use_simple_matching=True)
        self.evaluator = PatternEvaluator()
        self.use_llm_constraints = use_llm_constraints

        # Initialize LLM client for constraint validation
        self.llm_client = None
        if use_llm_constraints and LLM_AVAILABLE:
            try:
                self.llm_client = get_llm_client_for('constraint_validation')
                if self.llm_client:
                    logger.info("LLM constraint validation enabled")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM client: {e}")

    def design(self, request: DesignRequest) -> DesignResponse:
        """
        Complete design workflow.

        Steps:
        1. Retrieve relevant patterns
        2. Select best patterns based on constraints
        3. Compose into design
        4. Evaluate design
        5. Return structured response
        """

        # Step 1: Retrieve patterns
        retrieval_results = self.retriever.retrieve(
            request.problem_description,
            top_k=request.max_patterns * 2
        )

        # Step 2: Select patterns
        selected, rejected, selection_reasoning = self._select_patterns(
            retrieval_results,
            request.constraints,
            request.max_patterns
        )

        # Step 3: Compose design
        composition = self._compose_design(selected, request.problem_description)

        # Step 4: Evaluate
        evaluation = self.evaluator.evaluate_composition(composition)

        # Build response
        response = DesignResponse(
            problem=request.problem_description,
            retrieved_patterns=[
                {
                    "id": r.pattern.id,
                    "name": r.pattern.name,
                    "score": r.score,
                    "reasoning": r.reasoning
                }
                for r in retrieval_results
            ],
            selected_patterns=[
                {
                    "id": r.pattern.id,
                    "name": r.pattern.name,
                    "problem_type": r.pattern.problem_type,
                    "score": r.score
                }
                for r in selected
            ],
            rejected_patterns=[
                {
                    "id": r.pattern.id,
                    "name": r.pattern.name,
                    "reason": f"Score too low ({r.score:.3f}) or not relevant"
                }
                for r in rejected
            ],
            composition={
                "nodes": composition.nodes,
                "edges": composition.edges,
                "justification": composition.justification
            },
            evaluation=evaluation.to_dict(),
            reasoning=selection_reasoning
        )

        return response

    def _select_patterns(
        self,
        retrieval_results: List[RetrievalResult],
        constraints: Optional[List[str]],
        max_patterns: int
    ) -> tuple[List[RetrievalResult], List[RetrievalResult], str]:
        """
        Select best patterns from retrieval results.

        Applies constraint filtering and scoring.
        Returns: (selected, rejected, reasoning)
        """
        selected = []
        rejected = []
        reasons = []

        for result in retrieval_results:
            # Check constraints
            if constraints:
                constraint_match = self._check_constraints(result.pattern, constraints)
                if not constraint_match:
                    rejected.append(result)
                    continue

            # Select top patterns
            if len(selected) < max_patterns:
                selected.append(result)
                reasons.append(
                    f"Selected '{result.pattern.name}': {result.reasoning}"
                )
            else:
                rejected.append(result)

        reasoning = "; ".join(reasons) if reasons else "No patterns selected"

        return selected, rejected, reasoning

    def _check_constraints(self, pattern: Pattern, constraints: List[str]) -> bool:
        """
        Check if pattern satisfies user constraints.

        Tries LLM validation first if available, falls back to simple matching.
        """
        # Try LLM validation if enabled and available
        if self.use_llm_constraints and self.llm_client:
            try:
                return self._check_constraints_llm(pattern, constraints)
            except Exception as e:
                logger.debug(f"LLM constraint validation failed, using simple matching: {e}")

        # Fallback to simple substring matching
        pattern_text = f"{pattern.name} {pattern.problem_type} {' '.join(pattern.components)}".lower()

        for constraint in constraints:
            constraint_lower = constraint.lower()
            if constraint_lower not in pattern_text:
                return False

        return True

    def _check_constraints_llm(self, pattern: Pattern, constraints: List[str]) -> bool:
        """LLM-based constraint validation"""
        # Create prompt
        prompt = PromptTemplates.format_constraint_validation(
            pattern_name=pattern.name,
            components=pattern.components,
            pattern_constraints=pattern.constraints,
            user_constraints=constraints
        )

        # Generate with cache
        response = self.llm_client.generate_with_cache(prompt)

        # Parse JSON response
        try:
            # Strip markdown code fences if present
            content = PromptTemplates.strip_json_markdown(response.content)
            result = json.loads(content)
            return result.get('satisfies', False)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse LLM JSON response: {e}")
            # Fallback: check if response contains "true" or "satisfies": true
            return 'true' in response.content.lower() and 'satisfies' in response.content.lower()

    def _compose_design(
        self,
        selected_patterns: List[RetrievalResult],
        problem: str
    ) -> DesignComposition:
        """
        Compose selected patterns into a design.

        Creates nodes and edges representing the composed system.
        """
        nodes = []
        edges = []
        patterns_used = []

        # Create nodes from patterns
        for i, result in enumerate(selected_patterns):
            pattern = result.pattern

            # Add main pattern node
            node_id = f"pattern_{i}"
            nodes.append({
                "id": node_id,
                "type": "pattern",
                "pattern": pattern.id,
                "name": pattern.name
            })

            patterns_used.append(pattern)

            # Add component nodes
            for j, component in enumerate(pattern.components[:2]):  # Limit to 2 components per pattern
                comp_id = f"{node_id}_comp_{j}"
                nodes.append({
                    "id": comp_id,
                    "type": "component",
                    "name": component,
                    "parent_pattern": pattern.id
                })

                # Connect pattern to component
                edges.append({
                    "from": node_id,
                    "to": comp_id,
                    "type": "contains"
                })

        # Create edges between patterns (simple chain for now)
        for i in range(len(selected_patterns) - 1):
            edges.append({
                "from": f"pattern_{i}",
                "to": f"pattern_{i+1}",
                "type": "flows_to"
            })

        # Generate justification
        justification = self._generate_justification(selected_patterns, problem)

        return DesignComposition(
            nodes=nodes,
            edges=edges,
            justification=justification,
            patterns_used=patterns_used
        )

    def _generate_justification(
        self,
        selected_patterns: List[RetrievalResult],
        problem: str
    ) -> str:
        """Generate human-readable justification for the composition"""
        parts = [f"To solve: {problem}\n"]

        parts.append(f"Selected {len(selected_patterns)} patterns:\n")

        for i, result in enumerate(selected_patterns, 1):
            pattern = result.pattern
            parts.append(
                f"{i}. {pattern.name} - addresses {pattern.problem_type}; "
                f"{result.reasoning}"
            )

        return "\n".join(parts)

    def explain_design(self, response: DesignResponse) -> str:
        """Generate detailed explanation of the design"""
        lines = []

        lines.append("=" * 70)
        lines.append("PATTERN-BASED DESIGN")
        lines.append("=" * 70)

        lines.append(f"\nPROBLEM:\n{response.problem}\n")

        lines.append(f"RETRIEVED {len(response.retrieved_patterns)} PATTERNS:")
        for p in response.retrieved_patterns[:3]:
            lines.append(f"  - {p['name']} (score: {p['score']:.3f})")

        lines.append(f"\nSELECTED {len(response.selected_patterns)} PATTERNS:")
        for p in response.selected_patterns:
            lines.append(f"  - {p['name']} ({p['problem_type']})")

        lines.append(f"\nCOMPOSITION:")
        lines.append(f"  Nodes: {len(response.composition['nodes'])}")
        lines.append(f"  Edges: {len(response.composition['edges'])}")
        lines.append(f"  Justification: {response.composition['justification'][:100]}...")

        lines.append(f"\nEVALUATION:")
        eval_data = response.evaluation
        lines.append(f"  Score: {eval_data['score']:.3f}")
        lines.append(f"  Risk Level: {eval_data['risk_level']}")
        lines.append(f"  Issues Found: {len(eval_data['issues'])}")

        if eval_data['issues']:
            lines.append("\n  Top Issues:")
            for issue in eval_data['issues'][:3]:
                lines.append(f"    - [{issue['severity']}] {issue['description'][:60]}...")

        if eval_data['suggestions']:
            lines.append("\n  Suggestions:")
            for suggestion in eval_data['suggestions'][:2]:
                lines.append(f"    - {suggestion}")

        lines.append("\n" + "=" * 70)

        return "\n".join(lines)


def main():
    """Demo of complete system"""
    # Initialize system
    library_path = os.path.join(
        os.path.dirname(__file__),
        '..',
        'patterns',
        'pattern_library.json'
    )

    system = PatternBasedDesignSystem(library_path)

    # Test cases
    test_cases = [
        DesignRequest(
            problem_description="Build a resilient API client that handles failures gracefully",
            constraints=None,
            max_patterns=2
        ),
        DesignRequest(
            problem_description="Process large volumes of events asynchronously with error recovery",
            constraints=None,
            max_patterns=3
        ),
        DesignRequest(
            problem_description="Implement distributed order processing across microservices",
            constraints=["distributed", "microservices"],
            max_patterns=2
        )
    ]

    for i, request in enumerate(test_cases, 1):
        print(f"\n\nTEST CASE {i}")
        print("=" * 70)

        response = system.design(request)
        explanation = system.explain_design(response)
        print(explanation)

        # Also save as JSON
        output_file = f"design_output_{i}.json"
        with open(output_file, 'w') as f:
            json.dump({
                "problem": response.problem,
                "selected_patterns": response.selected_patterns,
                "composition": response.composition,
                "evaluation": response.evaluation
            }, f, indent=2)

        print(f"\nFull output saved to: {output_file}")


if __name__ == "__main__":
    main()
