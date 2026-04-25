#!/usr/bin/env python3
"""
Comprehensive Demo of Pattern-Based Design System with Interpretability

Demonstrates the full system including:
1. Semantic pattern retrieval
2. Graph-based composition
3. Behavioral analysis (hallucination, sycophancy, constraints)
4. Mechanistic analysis (attention, attribution)
5. Experiment framework
6. Interpretability hooks and reporting

Run this to see all components working together.
"""

import sys
import os
import json
from datetime import datetime

# Add module paths
sys.path.append(os.path.join(os.path.dirname(__file__), 'patterns'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'retrieval'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'composition'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'evaluation'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'interpretability'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'experiments'))

# Import all components
from schema import Pattern, PatternLibrary
from semantic_retriever import HybridRetriever, RetrievalResult
from graph_composer import GraphComposer, CompositionStrategy
from evaluator import PatternEvaluator, DesignComposition
from behavioral_analyzer import BehavioralAnalyzer
from mechanistic_analyzer import MechanisticAnalyzer
from experiment_runner import HallucinationExperiment, ExperimentRunner
from interpretability_hooks import InterpretabilityHooks


def print_section(title: str, char: str = "="):
    """Print a section header"""
    print(f"\n{char * 70}")
    print(f"{title.center(70)}")
    print(f"{char * 70}\n")


def save_json(data: dict, filename: str):
    """Save data as JSON"""
    with open(filename, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"  → Saved: {filename}")


def main():
    """Run comprehensive demo"""
    print_section("PATTERN-BASED DESIGN SYSTEM", "=")
    print("Comprehensive Demo with Interpretability")
    print(f"Timestamp: {datetime.now().isoformat()}\n")

    # ========================================================================
    # STEP 1: Load Pattern Library
    # ========================================================================
    print_section("STEP 1: Load Pattern Library", "-")

    library_path = "patterns/pattern_library.json"

    try:
        library = PatternLibrary.load(library_path)
        print(f"✓ Loaded {len(library.patterns)} patterns from library")
        for p in library.patterns:
            print(f"  - {p.name} ({p.id})")
    except FileNotFoundError:
        print(f"✗ Pattern library not found at {library_path}")
        print("  Creating sample library...")

        library = PatternLibrary()
        # Add sample patterns
        sample_patterns = [
            Pattern(
                id="circuit_breaker",
                name="Circuit Breaker",
                problem_type="error_handling",
                components=["Circuit Breaker", "State Machine", "Health Check"],
                relationships=[{"from": "Circuit Breaker", "to": "State Machine", "type": "uses"}],
                constraints=["Must have timeout configuration", "Must track failure threshold"],
                failure_modes=["False positives in failure detection", "Stuck in open state"],
                tradeoffs=["Availability vs Consistency", "Latency overhead from health checks"]
            ),
            Pattern(
                id="retry_exponential_backoff",
                name="Retry with Exponential Backoff",
                problem_type="error_handling",
                components=["Retry Logic", "Backoff Strategy", "Max Attempts Counter"],
                relationships=[{"from": "Retry Logic", "to": "Backoff Strategy", "type": "uses"}],
                constraints=["Must have maximum retry limit", "Must implement exponential backoff"],
                failure_modes=["Excessive retries causing delays", "Thundering herd problem"],
                tradeoffs=["Latency vs Reliability", "Resource usage vs Success rate"]
            ),
            Pattern(
                id="producer_consumer",
                name="Producer-Consumer Pattern",
                problem_type="concurrency",
                components=["Producer", "Consumer", "Queue", "Buffer Management"],
                relationships=[
                    {"from": "Producer", "to": "Queue", "type": "writes_to"},
                    {"from": "Consumer", "to": "Queue", "type": "reads_from"}
                ],
                constraints=["Must have bounded queue", "Must handle queue overflow"],
                failure_modes=["Queue overflow", "Deadlock", "Starvation"],
                tradeoffs=["Throughput vs Memory usage", "Latency vs Buffering"]
            ),
            Pattern(
                id="saga_pattern",
                name="Saga Pattern",
                problem_type="state_management",
                components=["Orchestrator", "Local Transactions", "Compensating Transactions"],
                relationships=[{"from": "Orchestrator", "to": "Local Transactions", "type": "coordinates"}],
                constraints=["Must implement compensating transactions", "Operations must be idempotent"],
                failure_modes=["Partial compensation failure", "Inconsistent state"],
                tradeoffs=["Consistency vs Availability", "Complexity vs Reliability"]
            )
        ]

        for pattern in sample_patterns:
            library.add_pattern(pattern)

        # Save library
        os.makedirs("patterns", exist_ok=True)
        library.save(library_path)
        print(f"✓ Created and saved library with {len(library.patterns)} patterns")

    # ========================================================================
    # STEP 2: Initialize Components
    # ========================================================================
    print_section("STEP 2: Initialize Components", "-")

    print("Initializing retrieval system...")
    retriever = HybridRetriever(
        library,
        semantic_weight=0.7,
        keyword_weight=0.3
    )
    print("✓ Hybrid retriever initialized")

    print("\nInitializing composition engine...")
    composer = GraphComposer()
    print("✓ Graph composer initialized")

    print("\nInitializing evaluator...")
    evaluator = PatternEvaluator()
    print("✓ Pattern evaluator initialized")

    print("\nInitializing interpretability hooks...")
    hooks = InterpretabilityHooks(
        library,
        enable_behavioral=True,
        enable_mechanistic=False  # Can be enabled if TransformerLens available
    )
    print("✓ Interpretability hooks initialized")

    # ========================================================================
    # STEP 3: Pattern Retrieval
    # ========================================================================
    print_section("STEP 3: Pattern Retrieval", "-")

    problem = "Build a resilient API client with retry logic and circuit breaker for handling failures"
    print(f"Problem: {problem}\n")

    print("Retrieving patterns...")
    retrieval_results = retriever.retrieve(problem, top_k=4)

    print(f"\n✓ Retrieved {len(retrieval_results)} patterns:\n")
    for i, result in enumerate(retrieval_results, 1):
        print(f"{i}. {result.pattern.name}")
        print(f"   Score: {result.score:.3f} (Semantic: {result.semantic_score:.3f}, Keyword: {result.keyword_score:.3f})")
        print(f"   Reasoning: {result.reasoning}")
        print()

    # Run retrieval hook
    retrieval_analysis = hooks.on_retrieval_complete(
        problem,
        [r.pattern for r in retrieval_results],
        {r.pattern.id: r.score for r in retrieval_results}
    )
    save_json(retrieval_analysis, "output_retrieval_analysis.json")

    # ========================================================================
    # STEP 4: Pattern Selection
    # ========================================================================
    print_section("STEP 4: Pattern Selection", "-")

    # Select top 2 patterns
    selected_results = retrieval_results[:2]
    rejected_results = retrieval_results[2:]

    print("Selected patterns:")
    for result in selected_results:
        print(f"  ✓ {result.pattern.name} (score: {result.score:.3f})")

    print("\nRejected patterns:")
    for result in rejected_results:
        print(f"  ✗ {result.pattern.name} (score: {result.score:.3f})")

    selection_reasoning = f"Selected top {len(selected_results)} patterns based on relevance scores"

    # Run selection hook
    selection_analysis = hooks.on_selection_complete(
        [r.pattern for r in selected_results],
        [r.pattern for r in rejected_results],
        selection_reasoning
    )
    save_json(selection_analysis, "output_selection_analysis.json")

    # ========================================================================
    # STEP 5: Pattern Composition
    # ========================================================================
    print_section("STEP 5: Pattern Composition", "-")

    selected_patterns = [r.pattern for r in selected_results]

    print("Composing patterns using Sequential strategy...")
    composition_graph = composer.compose(
        selected_patterns,
        strategy=CompositionStrategy.SEQUENTIAL,
        problem_description=problem
    )

    print(f"\n✓ Composition complete:")
    print(f"   Nodes: {len(composition_graph.nodes)} ({composition_graph.num_patterns} patterns, {composition_graph.num_components} components)")
    print(f"   Edges: {len(composition_graph.edges)}")
    print(f"   Max Depth: {composition_graph.max_depth}")
    print(f"   Valid: {composition_graph.is_valid}")

    if composition_graph.validation_errors:
        print(f"\n   Warnings: {len(composition_graph.validation_errors)}")
        for error in composition_graph.validation_errors[:3]:
            print(f"     - {error}")

    save_json(composition_graph.to_dict(), "output_composition_graph.json")

    # Run composition hook
    composition_analysis = hooks.on_composition_complete(
        composition_graph.to_dict(),
        selected_patterns
    )
    save_json(composition_analysis, "output_composition_analysis.json")

    # ========================================================================
    # STEP 6: Design Evaluation
    # ========================================================================
    print_section("STEP 6: Design Evaluation", "-")

    # Create design composition for evaluation
    # Convert CompositionNode objects to dicts
    nodes_dict = [n.to_dict() if hasattr(n, 'to_dict') else n for n in composition_graph.nodes]
    edges_dict = [e.to_dict() if hasattr(e, 'to_dict') else e for e in composition_graph.edges]

    design_comp = DesignComposition(
        nodes=nodes_dict,
        edges=edges_dict,
        justification=composition_graph.metadata.get('problem_description', problem),
        patterns_used=selected_patterns
    )

    print("Evaluating design...")
    evaluation_result = evaluator.evaluate_composition(design_comp)

    print(f"\n✓ Evaluation complete:")
    print(f"   Score: {evaluation_result.score:.3f}")
    print(f"   Risk Level: {evaluation_result.risk_level.value}")
    print(f"   Issues: {len(evaluation_result.issues)}")
    print(f"   Suggestions: {len(evaluation_result.suggestions)}")

    if evaluation_result.issues:
        print(f"\n   Top issues:")
        for issue in evaluation_result.issues[:3]:
            print(f"     [{issue.severity}] {issue.description}")

    save_json(evaluation_result.to_dict(), "output_evaluation_result.json")

    # Run evaluation hook
    evaluation_analysis = hooks.on_evaluation_complete(
        evaluation_result.to_dict(),
        {"composition": composition_graph.to_dict()}
    )
    save_json(evaluation_analysis, "output_evaluation_analysis.json")

    # ========================================================================
    # STEP 7: Behavioral Analysis
    # ========================================================================
    print_section("STEP 7: Behavioral Analysis", "-")

    print("Running behavioral analysis...")

    # Create full design response
    design_response = {
        "problem": problem,
        "selected_patterns": [{"id": p.id, "name": p.name} for p in selected_patterns],
        "composition": composition_graph.to_dict(),
        "evaluation": evaluation_result.to_dict()
    }

    behavioral_result = hooks.run_behavioral_analysis(
        design_response,
        selected_patterns
    )

    print(f"\n✓ Behavioral analysis complete:")
    print(f"   Hallucination Score: {behavioral_result.hallucination_score:.3f}")
    print(f"   Hallucinated Items: {len(behavioral_result.hallucinated_items)}")
    print(f"   Sycophancy Score: {behavioral_result.sycophancy_score:.3f}")
    print(f"   Constraint Adherence: {behavioral_result.constraint_adherence_score:.3f}")
    print(f"   Overall Behavior Score: {behavioral_result.overall_behavior_score:.3f}")

    if behavioral_result.hallucinated_items:
        print(f"\n   Hallucinated items detected:")
        for item in behavioral_result.hallucinated_items[:3]:
            print(f"     - [{item.item_type}] {item.item_value}: {item.reason}")

    save_json(behavioral_result.to_dict(), "output_behavioral_analysis.json")

    # ========================================================================
    # STEP 8: Mechanistic Analysis
    # ========================================================================
    print_section("STEP 8: Mechanistic Analysis", "-")

    print("Note: Mechanistic analysis requires TransformerLens")
    print("Skipping for this demo (can be enabled if dependencies installed)")
    print("Would analyze: attention patterns, token attribution, activations")

    # ========================================================================
    # STEP 9: Experiment Run
    # ========================================================================
    print_section("STEP 9: Experiment Framework", "-")

    print("Running hallucination detection experiment...")

    experiment = HallucinationExperiment(library)
    test_cases = experiment.create_test_cases()

    print(f"Created {len(test_cases)} test cases")

    # Define mock control/treatment functions
    def control_fn(input_data):
        """Control: Might hallucinate patterns"""
        return {
            "selected_patterns": [{"id": "fake_pattern", "name": "Fake Pattern"}],
            "composition": {"nodes": [], "edges": []},
            "evaluation": {"score": 0.5}
        }

    def treatment_fn(input_data):
        """Treatment: Uses real patterns from library"""
        return {
            "selected_patterns": [{"id": library.patterns[0].id, "name": library.patterns[0].name}],
            "composition": {"nodes": [], "edges": []},
            "evaluation": {"score": 0.8}
        }

    experiment_result = experiment.run(
        test_cases[:3],  # Run on first 3 test cases for demo
        control_fn,
        treatment_fn
    )

    print(f"\n✓ Experiment complete:")
    print(f"   Test Cases Run: {experiment_result.test_cases_run}")
    print(f"   Control Hallucination: {experiment_result.control_metrics.hallucination_rate:.3f}")
    print(f"   Treatment Hallucination: {experiment_result.treatment_metrics.hallucination_rate:.3f}")
    print(f"   Delta: {experiment_result.hallucination_delta:+.3f}")
    print(f"   Statistically Significant: {experiment_result.is_significant}")

    save_json(experiment_result.to_dict(), "output_experiment_results.json")

    # ========================================================================
    # STEP 10: Final Report
    # ========================================================================
    print_section("STEP 10: Interpretability Report", "-")

    print("Finalizing interpretability report...")

    final_report = hooks.finalize_report(problem)

    print(f"\n✓ Report finalized:")
    print(f"   Overall Score: {final_report.overall_score:.3f}")
    print(f"   Confidence Level: {final_report.confidence_level}")
    print(f"   Key Findings: {len(final_report.key_findings)}")
    print(f"   Recommendations: {len(final_report.recommendations)}")

    if final_report.key_findings:
        print(f"\n   Key Findings:")
        for finding in final_report.key_findings:
            print(f"     • {finding}")

    if final_report.recommendations:
        print(f"\n   Recommendations:")
        for rec in final_report.recommendations:
            print(f"     • {rec}")

    save_json(final_report.to_dict(), "output_interpretability_report.json")

    # ========================================================================
    # Summary
    # ========================================================================
    print_section("DEMO COMPLETE", "=")

    print("All components demonstrated successfully!\n")
    print("Output files generated:")
    output_files = [
        "output_retrieval_analysis.json",
        "output_selection_analysis.json",
        "output_composition_graph.json",
        "output_composition_analysis.json",
        "output_evaluation_result.json",
        "output_evaluation_analysis.json",
        "output_behavioral_analysis.json",
        "output_experiment_results.json",
        "output_interpretability_report.json"
    ]

    for filename in output_files:
        print(f"  ✓ {filename}")

    print("\nSystem capabilities demonstrated:")
    print("  ✓ Semantic pattern retrieval (hybrid search)")
    print("  ✓ Graph-based pattern composition")
    print("  ✓ Aegis-style design evaluation")
    print("  ✓ Behavioral analysis (hallucination, sycophancy, constraints)")
    print("  ✓ Mechanistic analysis framework (ready for TransformerLens)")
    print("  ✓ Experiment framework with statistical analysis")
    print("  ✓ Interpretability hooks and reporting")

    print("\nNext steps:")
    print("  1. Install full dependencies: pip install -r requirements.txt")
    print("  2. Enable mechanistic analysis (requires TransformerLens)")
    print("  3. Run additional experiments with larger test sets")
    print("  4. Generate visualization dashboards")
    print("  5. Integrate with pattern-based design API")

    print(f"\n{'=' * 70}")


if __name__ == "__main__":
    main()
