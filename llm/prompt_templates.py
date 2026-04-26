"""
LLM Prompt Templates

Centralized prompt templates for all LLM integration points.
All prompts are grounded in pattern library to prevent hallucination.
"""

from typing import List, Dict


class PromptTemplates:
    """Centralized prompt templates for LLM reasoning"""

    # =========================================================================
    # Integration Point #1: Retrieval Reasoning
    # =========================================================================

    RETRIEVAL_REASONING = """You are analyzing why a design pattern was retrieved for a query.

Query: {query}
Pattern: {pattern_name}
Type: {problem_type}
Components: {components}
Scores: Semantic={semantic_score:.2f}, Keyword={keyword_score:.2f}

Generate a concise 1-2 sentence explanation focusing on which specific
components address the query requirements.

DO NOT invent components - only reference those listed above.

Reasoning:"""

    @classmethod
    def format_retrieval_reasoning(
        cls,
        query: str,
        pattern_name: str,
        problem_type: str,
        components: List[str],
        semantic_score: float,
        keyword_score: float
    ) -> str:
        """Format retrieval reasoning prompt"""
        return cls.RETRIEVAL_REASONING.format(
            query=query,
            pattern_name=pattern_name,
            problem_type=problem_type,
            components=', '.join(components),
            semantic_score=semantic_score,
            keyword_score=keyword_score
        )

    # =========================================================================
    # Integration Point #2: Constraint Validation
    # =========================================================================

    CONSTRAINT_VALIDATION = """Validate if a pattern satisfies user constraints.

Pattern: {pattern_name}
Components: {components}
Pattern Constraints: {pattern_constraints}
User Constraints: {user_constraints}

Analyze if this pattern satisfies ALL user constraints.
Consider the pattern's components and built-in constraints.

Respond ONLY with valid JSON:
{{
  "satisfies": true or false,
  "reasoning": "brief explanation",
  "satisfied": ["constraint1", ...],
  "violated": ["constraint2", ...]
}}"""

    @classmethod
    def format_constraint_validation(
        cls,
        pattern_name: str,
        components: List[str],
        pattern_constraints: List[str],
        user_constraints: List[str]
    ) -> str:
        """Format constraint validation prompt"""
        return cls.CONSTRAINT_VALIDATION.format(
            pattern_name=pattern_name,
            components=', '.join(components),
            pattern_constraints=', '.join(pattern_constraints),
            user_constraints=', '.join(user_constraints)
        )

    # =========================================================================
    # Integration Point #3: Composition Strategy Selection
    # =========================================================================

    COMPOSITION_STRATEGY = """Choose the optimal composition strategy for combining design patterns.

Problem: {problem}

Patterns to Compose:
{patterns}

Available Strategies:
- SEQUENTIAL: Linear pipeline (A → B → C) - use when there's clear data flow
- PARALLEL: Independent execution (A | B | C) - use when patterns address separate concerns
- HIERARCHICAL: Nested structure (Root(Child1, Child2)) - use when one pattern coordinates others
- LAYERED: Dependency-based layers - use when patterns have clear dependencies

Respond with valid JSON:
{{
  "strategy": "SEQUENTIAL" or "PARALLEL" or "HIERARCHICAL" or "LAYERED",
  "reasoning": "1-2 sentence explanation"
}}"""

    @classmethod
    def format_composition_strategy(
        cls,
        problem: str,
        patterns: List[Dict]
    ) -> str:
        """Format composition strategy prompt"""
        # Format patterns list
        pattern_lines = []
        for i, p in enumerate(patterns, 1):
            pattern_lines.append(
                f"{i}. {p['name']} ({p['id']}) - {p.get('problem_type', 'unknown')}"
            )

        patterns_text = '\n'.join(pattern_lines)

        return cls.COMPOSITION_STRATEGY.format(
            problem=problem,
            patterns=patterns_text
        )

    # =========================================================================
    # Integration Point #4: Evaluation Suggestions
    # =========================================================================

    EVALUATION_SUGGESTIONS = """Analyze a design composition and provide actionable improvement suggestions.

Design Score: {score:.2f} / 1.0
Risk Level: {risk_level}
Structure: {num_nodes} nodes, {num_edges} edges
Patterns Used: {patterns}

Issues Found:
{issues}

Generate 2-3 specific, implementable suggestions to improve this design.
Focus on:
1. Addressing the issues listed above
2. Reducing risk level
3. Improving overall design score

Format each suggestion on a new line starting with "-"
Be specific - mention components or patterns by name.

Suggestions:"""

    @classmethod
    def format_evaluation_suggestions(
        cls,
        score: float,
        risk_level: str,
        num_nodes: int,
        num_edges: int,
        patterns: List[str],
        issues: List[Dict]
    ) -> str:
        """Format evaluation suggestions prompt"""
        # Format patterns list
        patterns_text = ', '.join(patterns) if patterns else "None"

        # Format issues list
        issues_lines = []
        for i, issue in enumerate(issues, 1):
            severity = issue.get('severity', 'unknown')
            description = issue.get('description', 'No description')
            issues_lines.append(f"{i}. [{severity.upper()}] {description}")

        issues_text = '\n'.join(issues_lines) if issues_lines else "None"

        return cls.EVALUATION_SUGGESTIONS.format(
            score=score,
            risk_level=risk_level,
            num_nodes=num_nodes,
            num_edges=num_edges,
            patterns=patterns_text,
            issues=issues_text
        )

    # =========================================================================
    # Utility Methods
    # =========================================================================

    @classmethod
    def strip_json_markdown(cls, text: str) -> str:
        """
        Strip markdown code fences from JSON responses.

        Some LLMs wrap JSON in ```json ... ``` blocks.
        """
        text = text.strip()

        # Remove leading ```json or ```
        if text.startswith('```json'):
            text = text[7:]
        elif text.startswith('```'):
            text = text[3:]

        # Remove trailing ```
        if text.endswith('```'):
            text = text[:-3]

        return text.strip()
