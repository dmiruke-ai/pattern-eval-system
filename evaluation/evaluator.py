"""
Aegis-Style Evaluation Layer

Evaluates pattern compositions for correctness, completeness, and safety.
Implements the evaluation requirements from the directive.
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
    """Risk assessment levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class IssueType(Enum):
    """Types of issues that can be detected"""
    MISSING_COMPONENT = "missing_component"
    CONSTRAINT_VIOLATION = "constraint_violation"
    KNOWN_FAILURE_MODE = "known_failure_mode"
    PATTERN_INCOMPATIBILITY = "pattern_incompatibility"
    INCOMPLETE_IMPLEMENTATION = "incomplete_implementation"
    MISSING_ERROR_HANDLING = "missing_error_handling"


@dataclass
class Issue:
    """Represents an issue found during evaluation"""
    type: IssueType
    severity: str  # "low", "medium", "high", "critical"
    description: str
    component: Optional[str] = None
    suggestion: Optional[str] = None


@dataclass
class EvaluationResult:
    """
    Result of evaluating a design.
    Matches the directive specification.
    """
    score: float  # 0.0 to 1.0
    issues: List[Issue] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    risk_level: RiskLevel = RiskLevel.LOW

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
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
    Represents a composed design from patterns.
    Matches the directive specification.
    """
    nodes: List[Dict]  # [{"id": "1", "type": "component", "pattern": "source_pattern"}]
    edges: List[Dict]  # [{"from": "1", "to": "2"}]
    justification: str
    patterns_used: List[Pattern] = field(default_factory=list)


class PatternEvaluator:
    """
    Evaluates pattern-based designs for correctness and safety.

    Implements Aegis-style evaluation as specified in the directive.
    """

    def __init__(self, use_llm_suggestions: bool = True):
        """
        Initialize evaluator.

        Args:
            use_llm_suggestions: Use LLM for generating suggestions (default: True)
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
        """Evaluate a single pattern for completeness"""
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
        Evaluate a composed design made from multiple patterns.

        Checks for:
        - Missing components
        - Constraint violations
        - Known failure modes
        - Pattern incompatibility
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
                # Simple heuristic: check if constraint terms appear in justification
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
        if len(set(problem_types)) == len(problem_types):
            # All different problem types - might be complex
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
        """Generate LLM-based improvement suggestions"""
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
        """
        Calculate score based on issues found.
        Returns value between 0.0 and 1.0
        """
        if not issues:
            return 1.0

        # Deduct points based on severity
        total_deduction = 0.0
        for issue in issues:
            total_deduction += self.severity_weights.get(issue.severity, 0.1)

        score = max(0.0, 1.0 - total_deduction)
        return round(score, 3)

    def _assess_risk(self, issues: List[Issue]) -> RiskLevel:
        """Assess overall risk level based on issues"""
        if not issues:
            return RiskLevel.LOW

        # Check for critical issues
        if any(issue.severity == "critical" for issue in issues):
            return RiskLevel.CRITICAL

        # Count by severity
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
