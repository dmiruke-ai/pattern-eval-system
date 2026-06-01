#!/usr/bin/env python3
"""
Simple example demonstrating the pattern-based design workflow.

Usage: python example.py
"""

import sys
import os

# Add paths
sys.path.append('patterns')
sys.path.append('retrieval')
sys.path.append('evaluation')
sys.path.append('api')

from pattern_system import PatternBasedDesignSystem, DesignRequest
import json


def main():
    """Run the pattern-based design workflow example and print results to stdout."""
    print("=" * 70)
    print("PATTERN-BASED DESIGN SYSTEM - Example")
    print("=" * 70)
    print()

    # Initialize system
    print("Initializing system...")
    system = PatternBasedDesignSystem("patterns/pattern_library.json")
    print(f"✓ Loaded {len(system.library.patterns)} patterns")
    print()

    # Example problem
    problem = "Build a resilient service that processes API requests with retry logic and circuit breaking"

    print(f"Problem: {problem}")
    print()

    # Create design request
    request = DesignRequest(
        problem_description=problem,
        max_patterns=2
    )

    # Generate design
    print("Step 1: Retrieving relevant patterns...")
    response = system.design(request)
    print(f"✓ Retrieved {len(response.retrieved_patterns)} patterns")
    print()

    print("Step 2: Selecting best patterns...")
    for pattern in response.selected_patterns:
        print(f"  ✓ {pattern['name']} ({pattern['problem_type']})")
    print()

    print("Step 3: Composing design...")
    print(f"  ✓ Created {len(response.composition['nodes'])} nodes")
    print(f"  ✓ Created {len(response.composition['edges'])} edges")
    print()

    print("Step 4: Evaluating design...")
    eval_result = response.evaluation
    print(f"  Score: {eval_result['score']:.3f}")
    print(f"  Risk Level: {eval_result['risk_level']}")
    print(f"  Issues: {len(eval_result['issues'])}")
    print()

    if eval_result['issues']:
        print("Top Issues:")
        for issue in eval_result['issues'][:3]:
            print(f"  - [{issue['severity']}] {issue['description'][:60]}...")
        print()

    if eval_result['suggestions']:
        print("Suggestions:")
        for suggestion in eval_result['suggestions']:
            print(f"  - {suggestion}")
        print()

    # Save output
    output_file = "example_output.json"
    with open(output_file, 'w') as f:
        json.dump({
            "problem": response.problem,
            "selected_patterns": response.selected_patterns,
            "composition": response.composition,
            "evaluation": response.evaluation,
            "reasoning": response.reasoning
        }, f, indent=2)

    print(f"Full design saved to: {output_file}")
    print()

    print("=" * 70)
    print("Key Principles:")
    print("  1. Problem → Pattern Retrieval")
    print("  2. Pattern Composition")
    print("  3. Evaluation")
    print("  4. Refinement")
    print()
    print("All outputs are grounded in retrieved patterns, not generated.")
    print("=" * 70)


if __name__ == "__main__":
    main()
