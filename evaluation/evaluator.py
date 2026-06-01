"""
Aegis-Style Evaluation Layer

Evaluates pattern compositions for correctness, completeness, and safety.
Produces a numeric score and a structured issue list that drives the final
DesignResponse returned by the API orchestrator.

Scoring formula:
    score = max(0.0, 1.0 - sum(severity_weights for each issue))

Severity weights:
    low      0.05
    medium   0.15
    high     0.30
    critical 0.50

Risk thresholds:
    CRITICAL  any critical issue
    HIGH      >= 2 high issues
    MEDIUM    >= 1 high OR >= 3 medium issues
    LOW       everything else

Key classes:
    PatternEvaluator  — main evaluator; call evaluate_pattern() or
                        evaluate_composition()
    EvaluationResult  — scored result with issues and LLM suggestions
    DesignComposition — input structure: nodes, edges, patterns used

Usage:
    python3 evaluation/evaluator.py   # runs the built-in demo
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'patterns'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from typing import List, Dict, Optional
from dataclasses import dataclass, field
from enum import Enum
import logging
from schema import Pattern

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


class RiskLevel(Enum):
    """Ordered risk levels assigned to an EvaluationResult by _assess_risk()."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class IssueType(Enum):
    """Taxonomy of issues that PatternEvaluator can detect."""
    MISSING_COMPONENT = "missing_component"
    CONSTRAINT_VIOLATION = "constraint_violation"
    KNOWN_FAILURE_MODE = "known_failure_mode"
    PATTERN_INCOMPATIBILITY = "pattern_incompatibility"
    INCOMPLETE_IMPLEMENTATION = "incomplete_implementation"
    MISSING_ERROR_HANDLING = "missing_error_handling"


@dataclass
class Issue:
    """A single problem found during pattern or composition evaluation."""
    type: IssueType
    severity: str          # "low" | "medium" | "high" | "critical"
    description: str
    component: Optional[str] = None   # pattern id this issue originates from
    suggestion: Optional[str] = None  # actionable fix hint


@dataclass
class EvaluationResult:
    """
    Scored result of evaluating a pattern or composition.

    score is in [0.0, 1.0]; 1.0 means no issues found. risk_level is derived
    independently from the issue severity distribution (see _assess_risk).
    """
    score: float                                    # 0.0–1.0
    issues: List[Issue] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    risk_level: RiskLevel = RiskLevel.LOW

    def to_dict(self) -> Dict:
        """Serialize to a JSON-compatible dict for DesignResponse output."""
        return {
            "score": self.score,
            "issues": [
                {
                    "type": issue.type.value,
                    "severity": issue.severity,
                    "description": issue.description,
                    "component": issue.component,
                    "suggestion": issue.suggestion
                }
                for issue in self.issues
            ],
            "suggestions": self.suggestions,
            "risk_level": self.risk_level.value
        }


@dataclass
class DesignComposition:
    """
    Input to evaluate_composition() — a composed design built from one or more patterns.

    nodes and edges mirror the CompositionGraph JSON format so the evaluator
    can be called directly with the GraphComposer output.
    """
    nodes: List[Dict]           # [{"id": "...", "type": "component|pattern", ...}]
    edges: List[Dict]           # [{"from": "node_id", "to": "node_id"}]
    justification: str          # human-readable rationale for the composition
    patterns_used: List[Pattern] = field(default_factory=list)  # Pattern objects to check against


class PatternEvaluator:
    """
    Aegis-style evaluator for individual patterns and composed designs.

    Two entry points:
      evaluate_pattern(pattern)         — checks a single pattern for completeness
      evaluate_composition(composition) — checks a multi-pattern design for
                                          missing components, constraint coverage,
                                          failure-mode awareness, and graph validity

    LLM suggestions are attempted first and fall back to deterministic hints
    if the LLM is unavailable or raises. Severity weights and risk thresholds
    are fixed at construction time (see module docstring for values).
    """

    def __init__(self, use_llm_suggestions: bool = True):
        """
        Args:
            use_llm_suggestions: Attempt LLM-generated improvement suggestions.
                Falls back to deterministic hints if False or LLM unavailable.
        """
        self.severity_weights = {
            "low": 0.05,
            "medium": 0.15,
            "high": 0.30,
            "critical": 0.50
        }
        self.use_llm_suggestions = use_llm_suggestions

        # Initialize LLM client for evaluation suggestions
        self.llm_client = None
        if use_llm_suggestions and LLM_AVAILABLE:
            try:
                self.llm_client = get_llm_client_for('evaluation_suggestions')
                if self.llm_client:
                    logger.info("LLM evaluation suggestions enabled")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM client: {e}")

    def evaluate_pattern(self, pattern: Pattern) -> EvaluationResult:
        """
        Evaluate a single pattern for completeness and implementation quality.

        Checks performed:
          - Schema validity (pattern.validate())
          - Python implementation contains error handling (try/except)
          - Constraints and tradeoffs are documented

        Args:
            pattern: Pattern object from the pattern library.

        Returns:
            EvaluationResult with score, issues, and suggestions.
        """
        issues = []
        suggestions = []

        # Check if pattern is properly defined
        is_valid, validation_errors = pattern.validate()
        if not is_valid:
            for error in validation_errors:
                issues.append(Issue(
                    type=IssueType.MISSING_COMPONENT,
                    severity="high",
                    description=error
                ))

        # Check for missing error handling in implementations
        if pattern.implementations.python:
            if "try" not in pattern.implementations.python and "except" not in pattern.implementations.python:
                issues.append(Issue(
                    type=IssueType.MISSING_ERROR_HANDLING,
                    severity="medium",
                    description="Python implementation lacks explicit error handling",
                    suggestion="Add try-except blocks for robustness"
                ))

        # Check if constraints are documented
        if not pattern.constraints:
            issues.append(Issue(
                type=IssueType.INCOMPLETE_IMPLEMENTATION,
                severity="medium",
                description="No constraints documented",
                suggestion="Document operational constraints and preconditions"
            ))

        # Check if tradeoffs are documented
        if not pattern.tradeoffs:
            suggestions.append("Consider documenting tradeoffs for better decision-making")

        # Calculate score
        score = self._calculate_score(issues)
        risk_level = self._assess_risk(issues)

        return EvaluationResult(
            score=score,
            issues=issues,
            suggestions=suggestions,
            risk_level=risk_level
        )

    def evaluate_composition(self, composition: DesignComposition) -> EvaluationResult:
        """
        Evaluate a multi-pattern composition for structural and semantic correctness.

        Five checks in order:
          1. Missing components — are all pattern components represented as nodes?
          2. Constraint coverage — do the first 3 words of each constraint appear
             in the justification? (lightweight heuristic; not a proof of satisfaction)
          3. Failure-mode awareness — is "mitigation" mentioned in the justification?
             Only one issue raised even if multiple failure modes exist.
          4. Pattern incompatibility — composing >3 patterns of all-distinct types
             raises a low-severity complexity warning.
          5. Graph validity — every edge must reference nodes that exist.

        LLM suggestions are appended after deterministic checks if available.

        Args:
            composition: DesignComposition with nodes, edges, justification,
                         and the list of Pattern objects used.

        Returns:
            EvaluationResult with score, issues list, suggestions, and risk level.
        """
        issues = []
        suggestions = []

        # 1. Check for missing components
        all_components = set()
        for pattern in composition.patterns_used:
            all_components.update(pattern.components)

        implemented_components = {node.get('id') or node.get('type') for node in composition.nodes}

        missing = all_components - implemented_components
        if missing:
            issues.append(Issue(
                type=IssueType.MISSING_COMPONENT,
                severity="high",
                description=f"Missing components from patterns: {', '.join(missing)}",
                suggestion="Ensure all pattern components are represented in the design"
            ))

        # 2. Check for constraint violations
        for pattern in composition.patterns_used:
            for constraint in pattern.constraints:
                # Heuristic: first 3 words of the constraint text are assumed to be
                # the most distinctive — if none appear in the justification, the
                # constraint is likely unaddressed. Full NLP matching is out of scope.
                constraint_terms = constraint.lower().split()
                justification_lower = composition.justification.lower()

                if not any(term in justification_lower for term in constraint_terms[:3]):
                    issues.append(Issue(
                        type=IssueType.CONSTRAINT_VIOLATION,
                        severity="high",
                        description=f"Pattern '{pattern.name}' constraint may not be addressed: {constraint}",
                        component=pattern.id,
                        suggestion="Verify constraint is satisfied in implementation"
                    ))

        # 3. Check for known failure modes
        all_failure_modes = []
        for pattern in composition.patterns_used:
            all_failure_modes.extend([
                (pattern.name, fm) for fm in pattern.failure_modes
            ])

        if all_failure_modes:
            suggestions.append(
                f"Be aware of {len(all_failure_modes)} known failure modes across selected patterns"
            )

            # Check if failure modes are addressed
            for pattern_name, failure_mode in all_failure_modes:
                if "mitigation" not in composition.justification.lower():
                    issues.append(Issue(
                        type=IssueType.KNOWN_FAILURE_MODE,
                        severity="medium",
                        description=f"'{pattern_name}' failure mode: {failure_mode}",
                        suggestion="Consider mitigation strategies for known failure modes"
                    ))
                    break  # Only report once

        # 4. Check for pattern incompatibility
        problem_types = [p.problem_type for p in composition.patterns_used]
        # All-distinct problem types means every pattern solves a fundamentally
        # different concern — high cross-cutting complexity. Shared types imply
        # patterns within the same domain, which tends to compose more cleanly.
        if len(set(problem_types)) == len(problem_types):
            if len(problem_types) > 3:
                issues.append(Issue(
                    type=IssueType.PATTERN_INCOMPATIBILITY,
                    severity="low",
                    description=f"Composing {len(problem_types)} different pattern types may increase complexity",
                    suggestion="Consider simplifying if possible"
                ))

        # 5. Check graph connectivity
        if composition.edges:
            node_ids = {node['id'] for node in composition.nodes}
            for edge in composition.edges:
                if edge['from'] not in node_ids or edge['to'] not in node_ids:
                    issues.append(Issue(
                        type=IssueType.MISSING_COMPONENT,
                        severity="critical",
                        description=f"Edge references non-existent node: {edge}",
                        suggestion="Ensure all edges connect valid nodes"
                    ))

        # Calculate overall score
        score = self._calculate_score(issues)
        risk_level = self._assess_risk(issues)

        # Try LLM suggestions first
        if self.use_llm_suggestions and self.llm_client:
            try:
                llm_suggestions = self._generate_llm_suggestions(
                    score, risk_level, issues, composition
                )
                suggestions.extend(llm_suggestions)
            except Exception as e:
                logger.debug(f"LLM suggestion generation failed: {e}")

        # Add general deterministic suggestions as fallback/complement
        if not suggestions or len(suggestions) < 2:
            if score > 0.8:
                suggestions.append("Design looks solid. Consider adding monitoring and observability.")
            elif score > 0.6:
                suggestions.append("Design is workable but has some issues to address.")
            else:
                suggestions.append("Design has significant issues. Consider reviewing pattern selection.")

        return EvaluationResult(
            score=score,
            issues=issues,
            suggestions=suggestions,
            risk_level=risk_level
        )

    def _generate_llm_suggestions(
        self,
        score: float,
        risk_level: RiskLevel,
        issues: List[Issue],
        composition: 'DesignComposition'
    ) -> List[str]:
        """Call the LLM to generate improvement suggestions; return parsed list."""
        # Format issues for prompt
        issues_dicts = [
            {
                'severity': issue.severity,
                'description': issue.description
            }
            for issue in issues
        ]

        # Create prompt
        prompt = PromptTemplates.format_evaluation_suggestions(
            score=score,
            risk_level=risk_level.value,
            num_nodes=len(composition.nodes),
            num_edges=len(composition.edges),
            patterns=[p.id for p in composition.patterns_used],
            issues=issues_dicts
        )

        # Generate with cache
        response = self.llm_client.generate_with_cache(prompt)

        # Parse suggestions (one per line starting with "- ")
        suggestions = []
        for line in response.content.split('\n'):
            line = line.strip()
            if line.startswith('-'):
                suggestions.append(line.lstrip('- ').strip())

        return suggestions

    def _calculate_score(self, issues: List[Issue]) -> float:
        """Return score in [0.0, 1.0]: 1.0 − sum of per-issue severity weights, floored at 0."""
        if not issues:
            return 1.0

        total_deduction = 0.0
        for issue in issues:
            # Unknown severities default to 0.1 rather than 0 to avoid silently ignoring them
            total_deduction += self.severity_weights.get(issue.severity, 0.1)

        score = max(0.0, 1.0 - total_deduction)
        return round(score, 3)

    def _assess_risk(self, issues: List[Issue]) -> RiskLevel:
        """
        Map issue severity distribution to a RiskLevel.

        Thresholds: CRITICAL = any critical; HIGH = ≥2 high;
        MEDIUM = ≥1 high or ≥3 medium; LOW = everything else.
        Assessed independently from score — a single critical issue yields
        CRITICAL even if the score is still relatively high.
        """
        if not issues:
            return RiskLevel.LOW

        if any(issue.severity == "critical" for issue in issues):
            return RiskLevel.CRITICAL

        high_count = sum(1 for issue in issues if issue.severity == "high")
        medium_count = sum(1 for issue in issues if issue.severity == "medium")

        if high_count >= 2:
            return RiskLevel.HIGH
        elif high_count >= 1 or medium_count >= 3:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW


def main():
    """Demo of evaluation system"""
    from schema import PatternLibrary

    # Load library
    library_path = os.path.join(
        os.path.dirname(__file__),
        '..',
        'patterns',
        'pattern_library.json'
    )
    library = PatternLibrary.load(library_path)

    evaluator = PatternEvaluator()

    print("Pattern Evaluation Demo\n" + "=" * 60)

    # Evaluate individual patterns
    for pattern in library.patterns:
        print(f"\nEvaluating: {pattern.name}")
        print("-" * 60)

        result = evaluator.evaluate_pattern(pattern)

        print(f"Score: {result.score:.3f}")
        print(f"Risk Level: {result.risk_level.value}")
        print(f"Issues: {len(result.issues)}")

        for issue in result.issues[:2]:  # Show first 2 issues
            print(f"  - [{issue.severity}] {issue.description}")

        if result.suggestions:
            print(f"Suggestions: {result.suggestions[0]}")

    # Evaluate a composition
    print("\n\nEvaluating Composition\n" + "=" * 60)

    composition = DesignComposition(
        nodes=[
            {"id": "retry", "type": "component", "pattern": "retry_exponential_backoff"},
            {"id": "circuit_breaker", "type": "component", "pattern": "circuit_breaker"}
        ],
        edges=[
            {"from": "retry", "to": "circuit_breaker"}
        ],
        justification="Combining retry with circuit breaker for resilient API calls",
        patterns_used=[
            library.get_pattern("retry_exponential_backoff"),
            library.get_pattern("circuit_breaker")
        ]
    )

    result = evaluator.evaluate_composition(composition)

    print(f"Composition Score: {result.score:.3f}")
    print(f"Risk Level: {result.risk_level.value}")
    print(f"Total Issues: {len(result.issues)}")

    for issue in result.issues:
        print(f"\n  [{issue.severity.upper()}] {issue.type.value}")
        print(f"  {issue.description}")
        if issue.suggestion:
            print(f"  Suggestion: {issue.suggestion}")


if __name__ == "__main__":
    main()
