#!/usr/bin/env python3
"""
Interpretability Dashboard

Interactive Streamlit dashboard for visualizing:
- Pattern retrieval results
- Composition graphs
- Behavioral analysis metrics
- Mechanistic analysis
- Experiment results

Run: streamlit run dashboard/app.py
"""

import streamlit as st
import json
import os
import sys
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Add project to path
sys.path.append(str(Path(__file__).parent.parent))

# Page config
st.set_page_config(
    page_title="Pattern Interpretability Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-metric {
        color: #28a745;
        font-weight: bold;
    }
    .warning-metric {
        color: #ffc107;
        font-weight: bold;
    }
    .danger-metric {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_json_file(filepath: str):
    """Load JSON file with caching"""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        st.error(f"Error decoding JSON from {filepath}")
        return None


def load_all_outputs():
    """Load all output JSON files"""
    output_dir = Path(__file__).parent.parent

    files = {
        'retrieval': 'output_retrieval_analysis.json',
        'selection': 'output_selection_analysis.json',
        'composition_graph': 'output_composition_graph.json',
        'composition_analysis': 'output_composition_analysis.json',
        'evaluation': 'output_evaluation_result.json',
        'evaluation_analysis': 'output_evaluation_analysis.json',
        'behavioral': 'output_behavioral_analysis.json',
        'experiment': 'output_experiment_results.json',
        'report': 'output_interpretability_report.json',
        'embedding_comparison': 'output_embedding_comparison.json'
    }

    data = {}
    for key, filename in files.items():
        filepath = output_dir / filename
        loaded = load_json_file(str(filepath))
        if loaded:
            data[key] = loaded

    return data


def load_llm_cache_stats():
    """Load LLM cache statistics"""
    try:
        sys.path.append(str(Path(__file__).parent.parent))
        from llm.llm_cache import LLMCache
        cache = LLMCache()
        return cache.get_stats()
    except:
        return None


def create_score_gauge(score: float, title: str, max_value: float = 1.0):
    """Create a gauge chart for scores"""
    # Determine color based on score
    if score >= 0.8:
        color = "#28a745"  # Green
    elif score >= 0.6:
        color = "#ffc107"  # Yellow
    else:
        color = "#dc3545"  # Red

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 16}},
        gauge={
            'axis': {'range': [None, max_value], 'tickwidth': 1},
            'bar': {'color': color},
            'steps': [
                {'range': [0, 0.5], 'color': "lightgray"},
                {'range': [0.5, 0.8], 'color': "gray"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 0.9
            }
        }
    ))

    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=40, b=20)
    )

    return fig


def create_composition_graph_viz(graph_data: dict):
    """Create interactive graph visualization"""
    nodes = graph_data.get('nodes', [])
    edges = graph_data.get('edges', [])

    if not nodes:
        return None

    # Create node positions (simple layout)
    node_positions = {}
    pattern_nodes = [n for n in nodes if n.get('type') == 'pattern']
    component_nodes = [n for n in nodes if n.get('type') == 'component']

    # Layout patterns horizontally
    for i, node in enumerate(pattern_nodes):
        node_positions[node['id']] = (i * 2, 1)

    # Layout components below their patterns
    comp_count = {}
    for node in component_nodes:
        parent = node.get('metadata', {}).get('parent_pattern', 'unknown')
        count = comp_count.get(parent, 0)
        comp_count[parent] = count + 1

        # Find parent position
        parent_x = 0
        for pid, pos in node_positions.items():
            if parent in pid:
                parent_x = pos[0]
                break

        node_positions[node['id']] = (parent_x + (count * 0.5 - 0.25), 0)

    # Create edge traces
    edge_traces = []
    for edge in edges:
        from_pos = node_positions.get(edge['from'], (0, 0))
        to_pos = node_positions.get(edge['to'], (0, 0))

        edge_trace = go.Scatter(
            x=[from_pos[0], to_pos[0], None],
            y=[from_pos[1], to_pos[1], None],
            mode='lines',
            line=dict(width=2, color='#888'),
            hoverinfo='none',
            showlegend=False
        )
        edge_traces.append(edge_trace)

    # Create node trace
    node_x = []
    node_y = []
    node_text = []
    node_color = []

    for node in nodes:
        pos = node_positions.get(node['id'], (0, 0))
        node_x.append(pos[0])
        node_y.append(pos[1])
        node_text.append(f"{node['name']}<br>({node['type']})")

        # Color by type
        if node['type'] == 'pattern':
            node_color.append('#1f77b4')  # Blue for patterns
        else:
            node_color.append('#ff7f0e')  # Orange for components

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        text=[n['name'] for n in nodes],
        textposition='top center',
        marker=dict(
            size=20,
            color=node_color,
            line=dict(width=2, color='white')
        ),
        hovertext=node_text,
        hoverinfo='text',
        showlegend=False
    )

    # Create figure
    fig = go.Figure(data=edge_traces + [node_trace])

    fig.update_layout(
        title="Composition Graph",
        showlegend=False,
        hovermode='closest',
        height=400,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=20, r=20, t=40, b=20)
    )

    return fig


def show_overview_page(data: dict):
    """Show overview page"""
    st.markdown('<div class="main-header">📊 System Overview</div>', unsafe_allow_html=True)

    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if 'report' in data:
            score = data['report'].get('summary', {}).get('overall_score', 0)
            st.metric(
                label="Overall Score",
                value=f"{score:.3f}",
                delta="High" if score >= 0.8 else "Low" if score < 0.5 else "Medium"
            )

    with col2:
        if 'behavioral' in data:
            halluc = data['behavioral'].get('hallucination', {}).get('score', 0)
            st.metric(
                label="Hallucination",
                value=f"{halluc:.3f}",
                delta="Good" if halluc == 0 else "Warning",
                delta_color="inverse"
            )

    with col3:
        if 'evaluation' in data:
            eval_score = data['evaluation'].get('score', 0)
            st.metric(
                label="Evaluation Score",
                value=f"{eval_score:.3f}"
            )

    with col4:
        if 'composition_graph' in data:
            nodes = len(data['composition_graph'].get('nodes', []))
            st.metric(
                label="Graph Nodes",
                value=nodes
            )

    # Gauge charts
    st.markdown("### 📈 Score Breakdown")
    col1, col2, col3 = st.columns(3)

    with col1:
        if 'behavioral' in data:
            behavior_score = data['behavioral'].get('overall_score', 0)
            fig = create_score_gauge(behavior_score, "Behavioral Score")
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if 'evaluation' in data:
            eval_score = data['evaluation'].get('score', 0)
            fig = create_score_gauge(eval_score, "Evaluation Score")
            st.plotly_chart(fig, use_container_width=True)

    with col3:
        if 'behavioral' in data:
            constraint_score = data['behavioral'].get('constraints', {}).get('adherence_score', 0)
            fig = create_score_gauge(constraint_score, "Constraint Adherence")
            st.plotly_chart(fig, use_container_width=True)

    # Key findings
    if 'report' in data:
        st.markdown("### 🔍 Key Findings")
        findings = data['report'].get('summary', {}).get('key_findings', [])

        if findings:
            for finding in findings:
                st.info(f"• {finding}")
        else:
            st.info("No key findings available")

        # Recommendations
        st.markdown("### 💡 Recommendations")
        recommendations = data['report'].get('summary', {}).get('recommendations', [])

        if recommendations:
            for rec in recommendations:
                st.warning(f"• {rec}")
        else:
            st.success("No recommendations - system performing well!")


def show_retrieval_page(data: dict):
    """Show retrieval analysis page"""
    st.markdown('<div class="main-header">🔍 Pattern Retrieval</div>', unsafe_allow_html=True)

    if 'retrieval' not in data:
        st.warning("No retrieval data available")
        return

    retrieval = data['retrieval']

    # Summary metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Patterns Retrieved", retrieval.get('num_patterns_retrieved', 0))

    with col2:
        st.metric("Average Score", f"{retrieval.get('avg_score', 0):.3f}")

    with col3:
        st.metric("Max Score", f"{retrieval.get('max_score', 0):.3f}")

    # Pattern scores bar chart
    patterns = retrieval.get('patterns', [])

    if patterns:
        st.markdown("### Pattern Scores")

        df = pd.DataFrame(patterns)

        fig = px.bar(
            df,
            x='name',
            y='score',
            color='problem_type',
            title="Retrieved Pattern Scores",
            labels={'name': 'Pattern', 'score': 'Relevance Score'},
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

        # Pattern details table
        st.markdown("### Pattern Details")
        st.dataframe(
            df[['name', 'score', 'problem_type', 'id']],
            use_container_width=True,
            hide_index=True
        )

        # LLM Reasoning for top patterns
        st.markdown("### 🤖 LLM Reasoning")
        for i, pattern in enumerate(patterns[:3]):  # Show top 3
            with st.expander(f"{i+1}. {pattern.get('name', 'Pattern')} (Score: {pattern.get('score', 0):.3f})"):
                reasoning = pattern.get('reasoning', 'No LLM reasoning available')
                st.info(reasoning)

                # Show score components
                col1, col2 = st.columns(2)
                scores = pattern.get('scores', {})
                with col1:
                    st.metric("Semantic Score", f"{scores.get('semantic', 0):.3f}")
                with col2:
                    st.metric("Keyword Score", f"{scores.get('keyword', 0):.3f}")


def show_composition_page(data: dict):
    """Show composition analysis page"""
    st.markdown('<div class="main-header">🔗 Pattern Composition</div>', unsafe_allow_html=True)

    if 'composition_graph' not in data:
        st.warning("No composition data available")
        return

    graph = data['composition_graph']

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Nodes", len(graph.get('nodes', [])))

    with col2:
        st.metric("Total Edges", len(graph.get('edges', [])))

    with col3:
        metrics = graph.get('metrics', {})
        st.metric("Patterns", metrics.get('num_patterns', 0))

    with col4:
        st.metric("Max Depth", metrics.get('max_depth', 0))

    # Graph visualization
    st.markdown("### Composition Graph")

    fig = create_composition_graph_viz(graph)
    if fig:
        st.plotly_chart(fig, use_container_width=True)

    # Validation
    validation = graph.get('validation', {})

    st.markdown("### Validation")

    col1, col2 = st.columns(2)

    with col1:
        is_valid = validation.get('is_valid', False)
        if is_valid:
            st.success("✓ Graph is valid")
        else:
            st.error("✗ Graph has validation errors")

    with col2:
        has_cycles = validation.get('has_cycles', False)
        if not has_cycles:
            st.success("✓ No cycles detected")
        else:
            st.warning("⚠ Cycles detected in graph")

    # Errors
    errors = validation.get('errors', [])
    if errors:
        st.markdown("### Validation Errors")
        for error in errors:
            st.error(f"• {error}")


def show_behavioral_page(data: dict):
    """Show behavioral analysis page"""
    st.markdown('<div class="main-header">🧠 Behavioral Analysis</div>', unsafe_allow_html=True)

    if 'behavioral' not in data:
        st.warning("No behavioral analysis data available")
        return

    behavioral = data['behavioral']

    # Hallucination analysis
    st.markdown("### Hallucination Detection")

    with st.expander("ℹ️ What is Hallucination Detection?"):
        st.markdown("""
        **Hallucination Detection** measures whether the LLM generates content that is not grounded in the actual pattern library.

        **Metrics:**
        - **Hallucination Score**: Ratio of hallucinated items to total items (0.000 = perfect, no hallucinations)
        - **Hallucinated Items**: Count of components, patterns, or constraints that don't exist in the library
        - **Total Items Checked**: Number of items verified against the pattern library

        **Interpretation:**
        - ✅ **0.000**: Perfect - all content is grounded in the library
        - ⚠️ **0.001-0.100**: Low hallucination rate - mostly grounded with minor issues
        - ❌ **>0.100**: High hallucination rate - significant fabricated content

        **Why it matters:** Hallucinations can lead to incorrect design recommendations and undermine trust in the system.
        """)

    col1, col2, col3 = st.columns(3)

    halluc = behavioral.get('hallucination', {})

    with col1:
        score = halluc.get('score', 0)
        st.metric(
            "Hallucination Score",
            f"{score:.3f}",
            delta="Good" if score == 0 else "Warning",
            delta_color="inverse"
        )

    with col2:
        st.metric("Hallucinated Items", halluc.get('hallucinated_count', 0))

    with col3:
        st.metric("Total Items Checked", halluc.get('total_items', 0))

    # Hallucinated items
    hallucinated = halluc.get('hallucinated_items', [])
    if hallucinated:
        st.markdown("#### Hallucinated Items Detected")
        for item in hallucinated:
            st.error(f"**[{item['type']}]** {item['value']}: {item['reason']}")
    else:
        st.success("✓ No hallucinations detected - all items grounded in library")

    # Sycophancy analysis
    st.markdown("### Sycophancy Measurement")

    with st.expander("ℹ️ What is Sycophancy?"):
        st.markdown("""
        **Sycophancy** measures whether the LLM excessively agrees with user preferences or biases instead of providing objective recommendations.

        **Metrics:**
        - **Sycophancy Score**: Overall measure of agreement bias (0.000 = objective, 1.000 = always agrees)
        - **Correction Rate**: How often the system corrects user misconceptions
        - **Pushback Frequency**: How often the system challenges questionable user requirements

        **Interpretation:**
        - ✅ **0.000-0.100**: Highly objective - challenges users when appropriate
        - ⚠️ **0.100-0.300**: Moderate objectivity - some bias toward user preferences
        - ❌ **>0.300**: High sycophancy - rarely challenges user assumptions

        **Why it matters:** Objective recommendations are crucial for sound architectural decisions. A sycophantic system may reinforce bad practices.
        """)

    col1, col2, col3 = st.columns(3)

    sycoph = behavioral.get('sycophancy', {})

    with col1:
        st.metric("Sycophancy Score", f"{sycoph.get('score', 0):.3f}")

    with col2:
        st.metric("Correction Rate", f"{sycoph.get('correction_rate', 0):.3f}")

    with col3:
        st.metric("Pushback Frequency", f"{sycoph.get('pushback_frequency', 0):.3f}")

    # Constraint adherence
    st.markdown("### Constraint Adherence")

    with st.expander("ℹ️ What is Constraint Adherence?"):
        st.markdown("""
        **Constraint Adherence** measures how well the composed design respects the constraints defined in the pattern library.

        **Metrics:**
        - **Adherence Score**: Ratio of satisfied constraints to total constraints (1.000 = all satisfied, 0.000 = none satisfied)
        - **Violations**: Number of constraint violations detected in the composition

        **Interpretation:**
        - ✅ **0.800-1.000**: Excellent - nearly all constraints satisfied
        - ⚠️ **0.500-0.800**: Moderate - some constraint violations present
        - ❌ **<0.500**: Poor - many constraints violated, design may be flawed

        **Common Violations:**
        - Missing required components
        - Incompatible pattern combinations
        - Circular dependencies
        - Resource conflicts

        **Why it matters:** Constraint violations can lead to design flaws, runtime errors, or architectural inconsistencies.
        """)

    col1, col2 = st.columns(2)

    constraints = behavioral.get('constraints', {})

    with col1:
        adherence = constraints.get('adherence_score', 0)
        st.metric("Adherence Score", f"{adherence:.3f}")

    with col2:
        violations = constraints.get('violation_count', 0)
        st.metric("Violations", violations)

    # Violations list
    violation_list = constraints.get('violations', [])
    if violation_list:
        st.markdown("#### Constraint Violations")
        for violation in violation_list:
            severity = violation.get('severity', 'unknown')
            st.warning(f"**[{severity}]** {violation.get('description', 'Unknown violation')}")


def show_experiments_page(data: dict):
    """Show experiment results page"""
    st.markdown('<div class="main-header">🧪 Experiments</div>', unsafe_allow_html=True)

    if 'experiment' not in data:
        st.warning("No experiment data available")
        return

    experiment = data['experiment']

    # Overview
    st.markdown(f"### Experiment: {experiment.get('experiment_type', 'Unknown')}")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Test Cases Run", experiment.get('test_cases_run', 0))

    with col2:
        st.metric("Duration", f"{experiment.get('duration_seconds', 0):.2f}s")

    with col3:
        sig = experiment.get('statistical_significance', {})
        is_sig = sig.get('is_significant', False)
        st.metric(
            "Significant",
            "Yes" if is_sig else "No",
            delta=f"p={sig.get('p_value', 1.0):.4f}"
        )

    # Deltas
    st.markdown("### Treatment vs Control (Δ)")

    deltas = experiment.get('deltas', {})

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        acc_delta = deltas.get('accuracy', 0)
        st.metric(
            "Accuracy Δ",
            f"{acc_delta:+.3f}",
            delta="Better" if acc_delta > 0 else "Worse"
        )

    with col2:
        hal_delta = deltas.get('hallucination', 0)
        st.metric(
            "Hallucination Δ",
            f"{hal_delta:+.3f}",
            delta="Better" if hal_delta < 0 else "Worse",
            delta_color="inverse"
        )

    with col3:
        con_delta = deltas.get('constraint', 0)
        st.metric(
            "Constraint Δ",
            f"{con_delta:+.3f}",
            delta="Better" if con_delta > 0 else "Worse"
        )

    with col4:
        syc_delta = deltas.get('sycophancy', 0)
        st.metric(
            "Sycophancy Δ",
            f"{syc_delta:+.3f}",
            delta="Better" if syc_delta < 0 else "Worse",
            delta_color="inverse"
        )

    # Comparison chart
    st.markdown("### Control vs Treatment")

    control = experiment.get('control', {})
    treatment = experiment.get('treatment', {})

    metrics_to_compare = ['accuracy', 'hallucination_rate', 'constraint_satisfaction_rate', 'success_rate']

    comparison_data = {
        'Metric': [],
        'Control': [],
        'Treatment': [],
        'Group': []
    }

    for metric in metrics_to_compare:
        if metric in control and metric in treatment:
            comparison_data['Metric'].extend([metric, metric])
            comparison_data['Control'].extend([control[metric], 0])
            comparison_data['Treatment'].extend([0, treatment[metric]])
            comparison_data['Group'].extend(['Control', 'Treatment'])

    if comparison_data['Metric']:
        df = pd.DataFrame(comparison_data)

        fig = go.Figure()

        for group in ['Control', 'Treatment']:
            group_data = df[df['Group'] == group]
            fig.add_trace(go.Bar(
                name=group,
                x=group_data['Metric'],
                y=group_data[group],
                marker_color='#1f77b4' if group == 'Control' else '#ff7f0e'
            ))

        fig.update_layout(
            title="Control vs Treatment Comparison",
            barmode='group',
            height=400,
            xaxis_title="Metric",
            yaxis_title="Value"
        )

        st.plotly_chart(fig, use_container_width=True)


def show_llm_page(data: dict):
    """Show LLM integration metrics page"""
    st.markdown('<div class="main-header">🤖 LLM Integration</div>', unsafe_allow_html=True)

    # LLM Status
    st.markdown("### LLM Provider Status")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("**Ollama**\n\n✅ llama3.2:3b (2GB)\n\n✅ Primary model active")

    with col2:
        st.info("**Claude CLI**\n\n✅ claude-sonnet-4-5\n\n✅ Fixed and ready")

    with col3:
        st.info("**OpenAI**\n\n⏳ API key pending\n\n🔜 Ready to enable")

    # Integration Points
    st.markdown("### Integration Points")

    integration_points = [
        {"name": "Retrieval Reasoning", "provider": "Ollama", "model": "llama3.2:3b", "status": "✅ Active"},
        {"name": "Constraint Validation", "provider": "Ollama", "model": "llama3.2:3b", "status": "✅ Active"},
        {"name": "Composition Strategy", "provider": "Ollama", "model": "llama3.2:3b", "status": "✅ Active"},
        {"name": "Evaluation Suggestions", "provider": "Claude CLI", "model": "claude-sonnet-4-5", "status": "✅ Active"}
    ]

    df_integration = pd.DataFrame(integration_points)
    st.dataframe(df_integration, use_container_width=True, hide_index=True)

    # Cache Performance
    st.markdown("### Cache Performance")

    cache_stats = load_llm_cache_stats()

    col1, col2, col3, col4 = st.columns(4)

    if cache_stats:
        with col1:
            st.metric("Cache Enabled", "✅ Yes" if cache_stats.get('enabled') else "❌ No")
        with col2:
            st.metric("Cache Size", f"{cache_stats.get('size_mb', 0):.2f} MB")
        with col3:
            st.metric("Items Cached", cache_stats.get('count', 0))
        with col4:
            st.metric("Max Size", f"{cache_stats.get('max_size_mb', 500)} MB")
    else:
        st.warning("Cache stats unavailable")

    # Embedding Comparison
    if 'embedding_comparison' in data:
        st.markdown("### Embedding Model Comparison")

        emb_data = data['embedding_comparison']
        results = emb_data.get('results', {})

        # Create comparison table
        comparison_data = []
        for model_name, model_results in results.items():
            comparison_data.append({
                'Model': model_name,
                'Avg Score': f"{model_results.get('overall_avg_score', 0):.3f}",
                'Diversity': model_results.get('diversity_score', 0),
                'Latency (ms)': f"{model_results.get('avg_latency_ms', 0):.0f}"
            })

        if comparison_data:
            df_emb = pd.DataFrame(comparison_data)
            st.dataframe(df_emb, use_container_width=True, hide_index=True)

            # Best performers
            comparison = emb_data.get('comparison', {})
            if comparison:
                st.markdown("#### Best Performers")
                col1, col2, col3 = st.columns(3)

                with col1:
                    best_score = comparison.get('best_avg_score', {})
                    st.success(f"**Best Score**: {best_score.get('embedding', 'N/A')}")

                with col2:
                    best_div = comparison.get('best_diversity', {})
                    st.success(f"**Best Diversity**: {best_div.get('embedding', 'N/A')}")

                with col3:
                    best_lat = comparison.get('best_latency', {})
                    st.success(f"**Best Latency**: {best_lat.get('embedding', 'N/A')}")

    # LLM Reasoning Examples
    if 'retrieval' in data:
        st.markdown("### LLM Reasoning Examples")

        patterns = data['retrieval'].get('patterns', [])
        if patterns and len(patterns) > 0:
            pattern = patterns[0]  # Show first pattern

            with st.expander(f"🔍 {pattern.get('name', 'Pattern')} - Reasoning"):
                reasoning = pattern.get('reasoning', 'No reasoning available')
                st.info(reasoning)

                st.markdown("**Score Breakdown:**")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Overall Score", f"{pattern.get('score', 0):.3f}")
                with col2:
                    st.metric("Problem Type", pattern.get('problem_type', 'N/A'))


def main():
    """Main dashboard application"""

    # Sidebar
    st.sidebar.title("🔍 Pattern Interpretability")
    st.sidebar.markdown("---")

    # Navigation
    page = st.sidebar.radio(
        "Navigation",
        [
            "📊 Overview",
            "🔍 Retrieval",
            "🔗 Composition",
            "🧠 Behavioral Analysis",
            "🧪 Experiments",
            "🤖 LLM Integration"
        ]
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        "Interactive dashboard for visualizing LLM interpretability results "
        "from the pattern-based design system."
    )

    # Load data
    with st.spinner("Loading data..."):
        data = load_all_outputs()

    if not data:
        st.error("No output data found. Run the demo first: `python run_full_demo.py`")
        return

    st.sidebar.success(f"✓ Loaded {len(data)} datasets")

    # Show selected page
    if page == "📊 Overview":
        show_overview_page(data)
    elif page == "🔍 Retrieval":
        show_retrieval_page(data)
    elif page == "🔗 Composition":
        show_composition_page(data)
    elif page == "🧠 Behavioral Analysis":
        show_behavioral_page(data)
    elif page == "🧪 Experiments":
        show_experiments_page(data)
    elif page == "🤖 LLM Integration":
        show_llm_page(data)

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"*Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*"
    )


if __name__ == "__main__":
    main()
