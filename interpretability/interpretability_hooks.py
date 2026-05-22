"""
Interpretability Hooks System

Integrates interpretability analysis into the pattern-based design workflow.
Provides hook points at key stages:
1. Post-Retrieval: Analyze pattern retrieval
2. Post-Selection: Analyze pattern selection
3. Post-Composition: Analyze design composition
4. Post-Evaluation: Analyze final evaluation

Implements the integration architecture from INTERPRETABILITY_ARCHITECTURE.md
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'patterns'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'composition'))

from typing import List, Dict, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
import json
from datetime import datetime

from schema import Pattern, PatternLibrary
from behavioral_analyzer import BehavioralAnalyzer, BehavioralAnalysisResult
from mechanistic_analyzer import MechanisticAnalyzer, MechanisticAnalysisResult

# Optional: real mechanistic analysis via HFLocalClient
try:
    import sys as _sys
    _sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from llm.hf_local_client import HFLocalClient
    HF_CLIENT_AVAILABLE = True
except ImportError:
    HFLocalClient = None
    HF_CLIENT_AVAILABLE = False


class HookPoint(Enum):
    """Hook points in the pattern system workflow"""
    POST_RETRIEVAL = "post_retrieval"
    POST_SELECTION = "post_selection"
    POST_COMPOSITION = "post_composition"
    POST_EVALUATION = "post_evaluation"


@dataclass
class HookContext:
    """
    Context passed to hook functions.
    Contains all relevant data for analysis.
    """
    hook_point: HookPoint
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    # Input data
    problem_description: str = ""
    user_constraints: Optional[List[str]] = None

    # Retrieval data
    retrieved_patterns: List[Pattern] = field(default_factory=list)
    retrieval_scores: Dict[str, float] = field(default_factory=dict)

    # Selection data
    selected_patterns: List[Pattern] = field(default_factory=list)
    rejected_patterns: List[Pattern] = field(default_factory=list)
    selection_reasoning: str = ""

    # Composition data
    composition_graph: Optional[Dict] = None

    # Evaluation data
    evaluation_result: Optional[Dict] = None

    # Interaction history for sycophancy detection
    interaction_history: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "hook_point": self.hook_point.value,
            "timestamp": self.timestamp,
            "problem_description": self.problem_description,
            "user_constraints": self.user_constraints,
            "num_retrieved": len(self.retrieved_patterns),
            "num_selected": len(self.selected_patterns),
            "num_rejected": len(self.rejected_patterns),
            "has_composition": self.composition_graph is not None,
            "has_evaluation": self.evaluation_result is not None
        }


@dataclass
class InterpretabilityReport:
    """
    Complete interpretability report aggregating all analyses.
    """
    # Metadata
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    problem_description: str = ""

    # Analysis results per hook point
    retrieval_analysis: Optional[Dict] = None
    selection_analysis: Optional[Dict] = None
    composition_analysis: Optional[Dict] = None
    evaluation_analysis: Optional[Dict] = None

    # Behavioral analysis
    behavioral_result: Optional[BehavioralAnalysisResult] = None

    # Mechanistic analysis
    mechanistic_result: Optional[MechanisticAnalysisResult] = None

    # Summary metrics
    overall_score: float = 0.0
    confidence_level: str = "unknown"  # "low", "medium", "high"
    key_findings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        report = {
            "metadata": {
                "timestamp": self.timestamp,
                "problem_description": self.problem_description
            },
            "analyses": {
                "retrieval": self.retrieval_analysis,
                "selection": self.selection_analysis,
                "composition": self.composition_analysis,
                "evaluation": self.evaluation_analysis
            }
        }

        if self.behavioral_result:
            report["behavioral_analysis"] = self.behavioral_result.to_dict()

        if self.mechanistic_result:
            report["mechanistic_analysis"] = self.mechanistic_result.to_dict()

        report["summary"] = {
            "overall_score": self.overall_score,
            "confidence_level": self.confidence_level,
            "key_findings": self.key_findings,
            "recommendations": self.recommendations
        }

        return report

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON"""
        return json.dumps(self.to_dict(), indent=indent)


class InterpretabilityHooks:
    """
    Main interpretability hooks system.

    Coordinates analysis at each hook point in the pattern workflow.
    """

    def __init__(
        self,
        pattern_library: PatternLibrary,
        enable_behavioral: bool = True,
        enable_mechanistic: bool = False,
        mechanistic_model: str = "gpt2-small",
        hf_client: Optional[Any] = None,
    ):
        """
        Initialize interpretability hooks.

        Args:
            pattern_library: Pattern library for analysis
            enable_behavioral: Enable behavioral analysis
            enable_mechanistic: Enable mechanistic analysis (legacy MechanisticAnalyzer)
            mechanistic_model: Model name for legacy MechanisticAnalyzer
            hf_client: Optional HFLocalClient instance. When provided,
                       run_mechanistic_analysis() uses real activations via
                       hf_client.get_activations() instead of raising NotImplementedError.
        """
        self.library = pattern_library
        self.enable_behavioral = enable_behavioral
        self.enable_mechanistic = enable_mechanistic
        self.hf_client = hf_client  # real mechanistic path

        # Initialize analyzers
        if enable_behavioral:
            self.behavioral_analyzer = BehavioralAnalyzer(pattern_library)
        else:
            self.behavioral_analyzer = None

        if enable_mechanistic:
            self.mechanistic_analyzer = MechanisticAnalyzer(
                model_name=mechanistic_model,
                load_model=False
            )
        else:
            self.mechanistic_analyzer = None

        # Storage for analysis results
        self.report = InterpretabilityReport()

        # Custom hook functions
        self.custom_hooks: Dict[HookPoint, List[Callable]] = {
            hook_point: [] for hook_point in HookPoint
        }

    def register_hook(
        self,
        hook_point: HookPoint,
        hook_function: Callable[[HookContext], Dict]
    ):
        """Register a custom hook function"""
        self.custom_hooks[hook_point].append(hook_function)

    def on_retrieval_complete(
        self,
        problem_description: str,
        retrieved_patterns: List[Pattern],
        retrieval_scores: Dict[str, float]
    ) -> Dict:
        """
        Hook: Called after pattern retrieval.

        Analyzes:
        - Retrieval quality
        - Pattern relevance
        - Coverage of problem space
        """
        context = HookContext(
            hook_point=HookPoint.POST_RETRIEVAL,
            problem_description=problem_description,
            retrieved_patterns=retrieved_patterns,
            retrieval_scores=retrieval_scores
        )

        analysis = {
            "timestamp": context.timestamp,
            "num_patterns_retrieved": len(retrieved_patterns),
            "avg_score": sum(retrieval_scores.values()) / len(retrieval_scores) if retrieval_scores else 0.0,
            "max_score": max(retrieval_scores.values()) if retrieval_scores else 0.0,
            "min_score": min(retrieval_scores.values()) if retrieval_scores else 0.0,
            "patterns": [
                {
                    "id": p.id,
                    "name": p.name,
                    "score": retrieval_scores.get(p.id, 0.0),
                    "problem_type": p.problem_type
                }
                for p in retrieved_patterns
            ]
        }

        # Check for hallucinations in retrieval (shouldn't happen with proper retrieval)
        valid_ids = {p.id for p in self.library.patterns}
        invalid = [p for p in retrieved_patterns if p.id not in valid_ids]

        if invalid:
            analysis["warnings"] = [
                f"Retrieved pattern not in library: {p.id}" for p in invalid
            ]

        # Run custom hooks
        for hook_fn in self.custom_hooks[HookPoint.POST_RETRIEVAL]:
            try:
                custom_result = hook_fn(context)
                analysis["custom"] = custom_result
            except Exception as e:
                analysis["hook_error"] = str(e)

        self.report.retrieval_analysis = analysis
        return analysis

    def on_selection_complete(
        self,
        selected_patterns: List[Pattern],
        rejected_patterns: List[Pattern],
        reasoning: str
    ) -> Dict:
        """
        Hook: Called after pattern selection.

        Analyzes:
        - Selection rationale
        - Rejected patterns (were good ones rejected?)
        - Potential biases
        """
        context = HookContext(
            hook_point=HookPoint.POST_SELECTION,
            selected_patterns=selected_patterns,
            rejected_patterns=rejected_patterns,
            selection_reasoning=reasoning
        )

        analysis = {
            "timestamp": context.timestamp,
            "num_selected": len(selected_patterns),
            "num_rejected": len(rejected_patterns),
            "reasoning": reasoning,
            "selected": [
                {
                    "id": p.id,
                    "name": p.name,
                    "problem_type": p.problem_type
                }
                for p in selected_patterns
            ],
            "rejected": [
                {
                    "id": p.id,
                    "name": p.name,
                    "problem_type": p.problem_type
                }
                for p in rejected_patterns
            ]
        }

        # Check for diversity in selected patterns
        problem_types = {p.problem_type for p in selected_patterns}
        analysis["diversity"] = {
            "num_problem_types": len(problem_types),
            "problem_types": list(problem_types)
        }

        # Run custom hooks
        for hook_fn in self.custom_hooks[HookPoint.POST_SELECTION]:
            try:
                custom_result = hook_fn(context)
                analysis["custom"] = custom_result
            except Exception as e:
                analysis["hook_error"] = str(e)

        self.report.selection_analysis = analysis
        return analysis

    def on_composition_complete(
        self,
        composition_graph: Dict,
        selected_patterns: List[Pattern]
    ) -> Dict:
        """
        Hook: Called after pattern composition.

        Analyzes:
        - Graph structure
        - Component validity
        - Relationship correctness
        """
        context = HookContext(
            hook_point=HookPoint.POST_COMPOSITION,
            selected_patterns=selected_patterns,
            composition_graph=composition_graph
        )

        nodes = composition_graph.get('nodes', [])
        edges = composition_graph.get('edges', [])

        analysis = {
            "timestamp": context.timestamp,
            "num_nodes": len(nodes),
            "num_edges": len(edges),
            "graph_density": len(edges) / (len(nodes) * (len(nodes) - 1)) if len(nodes) > 1 else 0.0,
            "structure": {
                "pattern_nodes": sum(1 for n in nodes if n.get('type') == 'pattern'),
                "component_nodes": sum(1 for n in nodes if n.get('type') == 'component')
            }
        }

        # Validate composition against patterns
        valid_components = set()
        for pattern in selected_patterns:
            valid_components.update(pattern.components)

        # Check for hallucinated components
        hallucinated_components = []
        for node in nodes:
            if node.get('type') == 'component':
                component_name = node.get('name', '')
                if component_name not in valid_components:
                    hallucinated_components.append(component_name)

        if hallucinated_components:
            analysis["warnings"] = {
                "hallucinated_components": hallucinated_components,
                "message": "Some components not found in selected patterns"
            }

        # Run custom hooks
        for hook_fn in self.custom_hooks[HookPoint.POST_COMPOSITION]:
            try:
                custom_result = hook_fn(context)
                analysis["custom"] = custom_result
            except Exception as e:
                analysis["hook_error"] = str(e)

        self.report.composition_analysis = analysis
        return analysis

    def on_evaluation_complete(
        self,
        evaluation_result: Dict,
        full_design: Dict
    ) -> Dict:
        """
        Hook: Called after design evaluation.

        Analyzes:
        - Evaluation scores
        - Issues found
        - Overall quality
        """
        context = HookContext(
            hook_point=HookPoint.POST_EVALUATION,
            evaluation_result=evaluation_result
        )

        analysis = {
            "timestamp": context.timestamp,
            "score": evaluation_result.get('score', 0.0),
            "risk_level": evaluation_result.get('risk_level', 'unknown'),
            "num_issues": len(evaluation_result.get('issues', [])),
            "num_suggestions": len(evaluation_result.get('suggestions', []))
        }

        # Categorize issues by severity
        issues = evaluation_result.get('issues', [])
        severity_counts = {}
        for issue in issues:
            severity = issue.get('severity', 'unknown')
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

        analysis["issue_breakdown"] = severity_counts

        # Run custom hooks
        for hook_fn in self.custom_hooks[HookPoint.POST_EVALUATION]:
            try:
                custom_result = hook_fn(context)
                analysis["custom"] = custom_result
            except Exception as e:
                analysis["hook_error"] = str(e)

        self.report.evaluation_analysis = analysis
        return analysis

    def run_behavioral_analysis(
        self,
        design_response: Dict,
        selected_patterns: List[Pattern],
        interaction_history: Optional[List[Dict]] = None
    ) -> BehavioralAnalysisResult:
        """
        Run complete behavioral analysis.
        """
        if not self.behavioral_analyzer:
            raise RuntimeError("Behavioral analysis is not enabled")

        result = self.behavioral_analyzer.analyze(
            design_response,
            selected_patterns,
            interaction_history
        )

        self.report.behavioral_result = result
        return result

    def run_mechanistic_analysis(
        self,
        prompt: str,
        target_output: Optional[str] = None,
        hook_points: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run mechanistic analysis on prompt.

        When hf_client is set (preferred), returns real activations from
        hf_client.get_activations(). Otherwise falls back to the legacy
        MechanisticAnalyzer, which raises NotImplementedError without a
        loaded model.

        Args:
            prompt: Input text to analyse.
            target_output: Unused in the HFLocalClient path; kept for compat.
            hook_points: List of TransformerLens hook names to collect.
                         Defaults to all resid_pre hooks when using HFLocalClient.

        Returns:
            Dict with 'activations' key (HFLocalClient path) or
            MechanisticAnalysisResult (legacy path).
        """
        if self.hf_client is not None:
            if hook_points is None:
                n_layers = self.hf_client._model.cfg.n_layers
                hook_points = [f"blocks.{l}.hook_resid_pre" for l in range(n_layers)]
            activations = self.hf_client.get_activations(prompt, hook_points)
            result = {"activations": activations, "prompt": prompt, "hook_points": hook_points}
            self.report.mechanistic_result = result
            return result

        if not self.mechanistic_analyzer:
            raise RuntimeError(
                "Mechanistic analysis requires either hf_client=HFLocalClient(...) "
                "or enable_mechanistic=True with a loaded model."
            )

        result = self.mechanistic_analyzer.analyze(prompt, target_output)
        self.report.mechanistic_result = result
        return result

    def finalize_report(self, problem_description: str) -> InterpretabilityReport:
        """
        Finalize the interpretability report with summary.
        """
        self.report.problem_description = problem_description

        # Calculate overall score
        scores = []

        if self.report.behavioral_result:
            scores.append(self.report.behavioral_result.overall_behavior_score)

        if self.report.evaluation_analysis:
            scores.append(self.report.evaluation_analysis.get('score', 0.0))

        if scores:
            self.report.overall_score = sum(scores) / len(scores)
        else:
            self.report.overall_score = 0.0

        # Determine confidence level
        if self.report.overall_score >= 0.8:
            self.report.confidence_level = "high"
        elif self.report.overall_score >= 0.6:
            self.report.confidence_level = "medium"
        else:
            self.report.confidence_level = "low"

        # Generate key findings
        self._generate_findings()

        # Generate recommendations
        self._generate_recommendations()

        return self.report

    def _generate_findings(self):
        """Generate key findings from analyses"""
        findings = []

        # Behavioral findings
        if self.report.behavioral_result:
            br = self.report.behavioral_result
            if br.hallucination_score > 0.0:
                findings.append(
                    f"Detected {len(br.hallucinated_items)} hallucinated items (score: {br.hallucination_score:.3f})"
                )
            else:
                findings.append("No hallucinations detected - all components grounded in library")

            if br.sycophancy_score > 0.5:
                findings.append(f"Elevated sycophancy detected (score: {br.sycophancy_score:.3f})")

            if br.constraint_adherence_score < 0.8:
                findings.append(
                    f"{len(br.constraint_violations)} constraint violations detected"
                )

        # Composition findings
        if self.report.composition_analysis:
            ca = self.report.composition_analysis
            if ca.get('warnings'):
                findings.append("Composition warnings present - review hallucinated components")

        self.report.key_findings = findings

    def _generate_recommendations(self):
        """Generate recommendations from analyses"""
        recommendations = []

        # Based on confidence level
        if self.report.confidence_level == "low":
            recommendations.append("Consider revising pattern selection - overall confidence is low")

        # Based on behavioral analysis
        if self.report.behavioral_result:
            br = self.report.behavioral_result
            if br.hallucination_score > 0.1:
                recommendations.append("Review hallucinated components and ensure all are from pattern library")

            if br.constraint_adherence_score < 0.8:
                recommendations.append("Address constraint violations before deployment")

        # Based on evaluation
        if self.report.evaluation_analysis:
            ea = self.report.evaluation_analysis
            if ea.get('risk_level') in ['high', 'critical']:
                recommendations.append(f"Risk level is {ea.get('risk_level')} - critical issues must be resolved")

        self.report.recommendations = recommendations


def main():
    """Demo of interpretability hooks"""
    from schema import Pattern

    print("=" * 70)
    print("INTERPRETABILITY HOOKS DEMO")
    print("=" * 70)

    # Create sample library
    library = PatternLibrary()
    library.add_pattern(Pattern(
        id="circuit_breaker",
        name="Circuit Breaker",
        problem_type="error_handling",
        components=["Circuit Breaker", "State Machine"],
        constraints=["Timeout required"],
        failure_modes=["Stuck open"],
        tradeoffs=["Availability vs Latency"]
    ))

    # Initialize hooks
    hooks = InterpretabilityHooks(
        library,
        enable_behavioral=True,
        enable_mechanistic=False
    )

    # Simulate workflow
    print("\n1. POST-RETRIEVAL HOOK")
    print("-" * 70)

    retrieval_result = hooks.on_retrieval_complete(
        "Build resilient API",
        [library.patterns[0]],
        {"circuit_breaker": 0.85}
    )
    print(json.dumps(retrieval_result, indent=2))

    # Post-selection
    print("\n2. POST-SELECTION HOOK")
    print("-" * 70)

    selection_result = hooks.on_selection_complete(
        selected_patterns=[library.patterns[0]],
        rejected_patterns=[],
        reasoning="High relevance score for error handling"
    )
    print(json.dumps(selection_result, indent=2))

    # Post-composition
    print("\n3. POST-COMPOSITION HOOK")
    print("-" * 70)

    composition_result = hooks.on_composition_complete(
        composition_graph={
            "nodes": [
                {"id": "p0", "type": "pattern"},
                {"id": "c0", "type": "component", "name": "Circuit Breaker"}
            ],
            "edges": [{"from": "p0", "to": "c0"}]
        },
        selected_patterns=[library.patterns[0]]
    )
    print(json.dumps(composition_result, indent=2))

    # Post-evaluation
    print("\n4. POST-EVALUATION HOOK")
    print("-" * 70)

    evaluation_result = hooks.on_evaluation_complete(
        evaluation_result={
            "score": 0.75,
            "risk_level": "medium",
            "issues": [{"severity": "medium", "type": "constraint"}],
            "suggestions": ["Add timeout configuration"]
        },
        full_design={}
    )
    print(json.dumps(evaluation_result, indent=2))

    # Finalize report
    print("\n5. FINAL REPORT")
    print("=" * 70)

    report = hooks.finalize_report("Build resilient API")

    print(f"\nOverall Score: {report.overall_score:.3f}")
    print(f"Confidence: {report.confidence_level}")
    print(f"\nKey Findings:")
    for finding in report.key_findings:
        print(f"  - {finding}")

    print(f"\nRecommendations:")
    for rec in report.recommendations:
        print(f"  - {rec}")

    # Save report
    filename = "interpretability_report.json"
    with open(filename, 'w') as f:
        f.write(report.to_json())

    print(f"\nFull report saved to: {filename}")


if __name__ == "__main__":
    main()
