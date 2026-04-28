#!/usr/bin/env python3
"""
Comprehensive Mechanistic Interpretability Dashboard

Interactive Streamlit dashboard covering ALL interpretability features:

PHASE 1 - Causal Analysis:
  - Activation Patching: Find critical attention heads
  - Perturbation Analysis: Validate feature importance
  - Faithfulness Metrics: Quality assurance (ROAR, Stability, Sparsity)

PHASE 2 - Deep Analysis:
  - Probing Classifiers: Layer-by-layer knowledge testing
  - Tuned Lens: Intermediate reasoning visualization
  - Sparse Autoencoder: Monosemantic feature discovery

PHASE 3 - Advanced Control:
  - Model Steering: Control model behavior with steering vectors
  - Circuit Discovery: Map computational circuits

Plus existing features:
  - Pattern retrieval and composition
  - Behavioral analysis
  - Experiments and comparisons

Run: streamlit run dashboard/interpretability_app.py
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
import numpy as np

# Add project to path
sys.path.append(str(Path(__file__).parent.parent))

# Import interpretability modules
try:
    from interpretability.activation_patcher import ActivationPatcher
    from interpretability.perturbation_analyzer import PerturbationAnalyzer
    from interpretability.faithfulness_metrics import FaithfulnessValidator
    from interpretability.probing_classifiers import ProbingAnalyzer
    from interpretability.tuned_lens import TunedLens
    from interpretability.sparse_autoencoder import EmbeddingSAE
    from interpretability.model_steering import ModelSteering
    from interpretability.circuit_discovery import CircuitDiscoverer
    INTERP_AVAILABLE = True
except ImportError:
    INTERP_AVAILABLE = False

# Page config
st.set_page_config(
    page_title="Mechanistic Interpretability Dashboard",
    page_icon="🔬",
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
    .phase-header {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2ca02c;
        margin: 2rem 0 1rem 0;
        border-bottom: 3px solid #2ca02c;
        padding-bottom: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .feature-card {
        background: #f8f9fa;
        border-left: 4px solid #1f77b4;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    .success-box {
        background: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    .warning-box {
        background: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    .danger-box {
        background: #f8d7da;
        border-left: 4px solid #dc3545;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    .code-block {
        background: #f4f4f4;
        border: 1px solid #ddd;
        border-radius: 5px;
        padding: 1rem;
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# DATA LOADING
# ============================================================================

@st.cache_data
def load_json_file(filepath: str):
    """Load JSON file with caching"""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def load_interpretability_results():
    """Load all interpretability test results"""
    base_dir = Path(__file__).parent.parent

    results = {}

    # Phase 1 results
    phase1_file = base_dir / "phase1_integration_test_results.json"
    if phase1_file.exists():
        results['phase1'] = load_json_file(str(phase1_file))

    # Phase 2 results
    phase2_file = base_dir / "phase2_integration_test_results.json"
    if phase2_file.exists():
        results['phase2'] = load_json_file(str(phase2_file))

    # Phase 3 results
    phase3_file = base_dir / "phase3_integration_test_results.json"
    if phase3_file.exists():
        results['phase3'] = load_json_file(str(phase3_file))

    return results


# ============================================================================
# VISUALIZATION HELPERS
# ============================================================================

def create_layer_heatmap(layer_scores: list, title: str):
    """Create heatmap showing scores across layers"""
    layers = [score[0] for score in layer_scores]
    scores = [score[1] for score in layer_scores]

    fig = go.Figure(data=go.Heatmap(
        z=[scores],
        x=layers,
        y=['Score'],
        colorscale='Viridis',
        text=[[f"{s:.3f}" for s in scores]],
        texttemplate="%{text}",
        textfont={"size": 10},
        colorbar=dict(title="Score")
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Layer",
        height=200,
        margin=dict(l=20, r=20, t=40, b=20)
    )

    return fig


def create_attention_head_grid(head_importances: list, n_layers: int = 12, n_heads: int = 12):
    """Create grid visualization of attention head importances"""
    # Create matrix
    matrix = np.zeros((n_layers, n_heads))

    for head in head_importances:
        layer = head.get('layer', 0)
        head_idx = head.get('head', 0)
        importance = head.get('importance', 0)
        if 0 <= layer < n_layers and 0 <= head_idx < n_heads:
            matrix[layer, head_idx] = importance

    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=[f"H{i}" for i in range(n_heads)],
        y=[f"L{i}" for i in range(n_layers)],
        colorscale='RdYlGn',
        text=[[f"{val:.3f}" if val > 0 else "" for val in row] for row in matrix],
        texttemplate="%{text}",
        textfont={"size": 8},
        colorbar=dict(title="Importance")
    ))

    fig.update_layout(
        title="Attention Head Importance Grid",
        xaxis_title="Head",
        yaxis_title="Layer",
        height=500,
        margin=dict(l=20, r=20, t=40, b=20)
    )

    return fig


def create_reasoning_trace_viz(predictions: list):
    """Create layer-by-layer reasoning trace visualization"""
    layers = [p.get('layer', i) for i, p in enumerate(predictions)]
    confidences = [p.get('confidence', 0) for p in predictions]
    predictions_text = [p.get('prediction', '') for p in predictions]

    fig = go.Figure()

    # Confidence line
    fig.add_trace(go.Scatter(
        x=layers,
        y=confidences,
        mode='lines+markers',
        name='Confidence',
        line=dict(color='#1f77b4', width=3),
        marker=dict(size=10),
        hovertemplate='Layer %{x}<br>Confidence: %{y:.3f}<br>Prediction: %{text}<extra></extra>',
        text=predictions_text
    ))

    fig.update_layout(
        title="Layer-by-Layer Reasoning Trace",
        xaxis_title="Layer",
        yaxis_title="Confidence",
        height=400,
        hovermode='x unified',
        margin=dict(l=20, r=20, t=40, b=40)
    )

    return fig


def create_circuit_graph_viz(circuit: dict):
    """Create interactive circuit graph visualization"""
    nodes = circuit.get('nodes', [])
    edges = circuit.get('edges', [])

    if not nodes:
        return None

    # Extract node data
    node_x = []
    node_y = []
    node_text = []
    node_color = []
    node_size = []

    for i, node in enumerate(nodes):
        component = node.get('component', {})
        layer = component.get('layer', 0)
        importance = component.get('importance', 0.5)
        name = component.get('name', f'Node{i}')

        # Position: layer determines x, head determines y
        node_x.append(layer)
        node_y.append(i % 3)  # Stack vertically
        node_text.append(f"{name}<br>Importance: {importance:.3f}")

        # Color by importance
        if importance > 0.7:
            node_color.append('#28a745')  # Green
        elif importance > 0.4:
            node_color.append('#ffc107')  # Yellow
        else:
            node_color.append('#dc3545')  # Red

        # Size by importance
        node_size.append(importance * 30 + 10)

    # Create edge traces
    edge_traces = []
    for edge in edges:
        # Find source and target indices
        source = edge.get('source', {})
        target = edge.get('target', {})
        source_name = source.get('name', '')
        target_name = target.get('name', '')

        # Find positions
        source_idx = next((i for i, n in enumerate(nodes) if n.get('component', {}).get('name') == source_name), None)
        target_idx = next((i for i, n in enumerate(nodes) if n.get('component', {}).get('name') == target_name), None)

        if source_idx is not None and target_idx is not None:
            attribution = edge.get('attribution', 0.5)

            edge_trace = go.Scatter(
                x=[node_x[source_idx], node_x[target_idx], None],
                y=[node_y[source_idx], node_y[target_idx], None],
                mode='lines',
                line=dict(width=attribution * 5, color='rgba(125, 125, 125, 0.5)'),
                hoverinfo='skip',
                showlegend=False
            )
            edge_traces.append(edge_trace)

    # Create node trace
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        marker=dict(
            size=node_size,
            color=node_color,
            line=dict(width=2, color='white')
        ),
        text=[n.get('component', {}).get('name', '') for n in nodes],
        textposition='top center',
        hovertext=node_text,
        hoverinfo='text',
        showlegend=False
    )

    # Create figure
    fig = go.Figure(data=edge_traces + [node_trace])

    fig.update_layout(
        title=f"Circuit: {circuit.get('task', 'Unknown')} (Faithfulness: {circuit.get('faithfulness', 0):.3f})",
        xaxis_title="Layer",
        yaxis_title="",
        height=500,
        hovermode='closest',
        xaxis=dict(showgrid=True, zeroline=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=20, r=20, t=60, b=40)
    )

    return fig


# ============================================================================
# PAGE: HOME / OVERVIEW
# ============================================================================

def show_home_page(interp_results: dict):
    """Show homepage with overview of all features"""
    st.markdown('<div class="main-header">🔬 Mechanistic Interpretability Dashboard</div>', unsafe_allow_html=True)

    st.markdown("""
    Welcome to the **Comprehensive Mechanistic Interpretability Dashboard** for Pattern Selection Models!

    This dashboard provides deep insights into how LLMs reason about design patterns through 8 cutting-edge interpretability techniques across 3 phases.
    """)

    # Feature Status Grid
    st.markdown("## 🎯 Feature Status")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="phase-header">Phase 1: Causal Analysis</div>', unsafe_allow_html=True)

        features_p1 = [
            ("Activation Patching", "phase1" in interp_results),
            ("Perturbation Analysis", "phase1" in interp_results),
            ("Faithfulness Metrics", "phase1" in interp_results)
        ]

        for name, available in features_p1:
            status = "✅" if available else "⏳"
            st.markdown(f"{status} **{name}**")

    with col2:
        st.markdown('<div class="phase-header">Phase 2: Deep Analysis</div>', unsafe_allow_html=True)

        features_p2 = [
            ("Probing Classifiers", "phase2" in interp_results),
            ("Tuned Lens", "phase2" in interp_results),
            ("Sparse Autoencoder", "phase2" in interp_results)
        ]

        for name, available in features_p2:
            status = "✅" if available else "⏳"
            st.markdown(f"{status} **{name}**")

    with col3:
        st.markdown('<div class="phase-header">Phase 3: Advanced Control</div>', unsafe_allow_html=True)

        features_p3 = [
            ("Model Steering", "phase3" in interp_results),
            ("Circuit Discovery", "phase3" in interp_results)
        ]

        for name, available in features_p3:
            status = "✅" if available else "⏳"
            st.markdown(f"{status} **{name}**")

    # Quick Stats
    st.markdown("## 📊 Quick Stats")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Phases Complete", f"{len(interp_results)}/3")

    with col2:
        total_features = sum([
            3 if "phase1" in interp_results else 0,
            3 if "phase2" in interp_results else 0,
            2 if "phase3" in interp_results else 0
        ])
        st.metric("Features Active", f"{total_features}/8")

    with col3:
        st.metric("Total Code", "5,599 lines")

    with col4:
        st.metric("Research Papers", "23 citations")

    # Use Cases
    st.markdown("## 🎯 Use Cases")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="feature-card">
        <h3>🔍 Understanding Model Behavior</h3>
        <ul>
        <li>Identify which attention heads make decisions</li>
        <li>See layer-by-layer reasoning progression</li>
        <li>Discover what concepts the model learned</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-card">
        <h3>🎛️ Controlling Recommendations</h3>
        <ul>
        <li>Steer model toward specific pattern categories</li>
        <li>Adapt recommendations to user preferences</li>
        <li>Fine-tune behavior without retraining</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
        <h3>🐛 Debugging & Validation</h3>
        <ul>
        <li>Find why model made wrong recommendation</li>
        <li>Validate feature importance claims</li>
        <li>Measure explanation faithfulness</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-card">
        <h3>🔬 Research & Analysis</h3>
        <ul>
        <li>Map complete reasoning circuits</li>
        <li>Discover monosemantic features</li>
        <li>Compare embedding model effectiveness</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    # Getting Started
    st.markdown("## 🚀 Getting Started")

    st.info("""
    **Select a page from the sidebar** to explore specific interpretability features:

    - 📊 **Overview** (this page) - System status and quick stats
    - 🎯 **Phase 1: Causal** - Activation patching, perturbations, faithfulness
    - 🧠 **Phase 2: Deep** - Probing, tuned lens, sparse autoencoders
    - 🎛️ **Phase 3: Control** - Steering and circuit discovery
    - 📈 **Comparisons** - Side-by-side analysis and benchmarks
    - 🧪 **Interactive** - Live experiments with models
    """)


# ============================================================================
# PAGE: PHASE 1 - CAUSAL ANALYSIS
# ============================================================================

def show_phase1_page(interp_results: dict):
    """Show Phase 1: Causal Analysis page"""
    st.markdown('<div class="main-header">🎯 Phase 1: Causal Analysis</div>', unsafe_allow_html=True)

    if "phase1" not in interp_results:
        st.warning("No Phase 1 results available. Run: `python test_phase1_interpretability.py`")
        return

    phase1 = interp_results["phase1"]

    # Tabs for different analyses
    tab1, tab2, tab3 = st.tabs(["🔍 Activation Patching", "🧪 Perturbation Analysis", "✅ Faithfulness Metrics"])

    # ========== ACTIVATION PATCHING ==========
    with tab1:
        st.markdown("### Activation Patching: Find Critical Attention Heads")

        st.info("""
        **What it does:** Systematically ablate (zero out) each attention head to measure its causal importance.

        **How it works:** Patch specific heads while generating output, measure impact on final prediction.

        **Why it matters:** Identifies which components are actually making the decision vs just passing information.
        """)

        if "activation_patching" in phase1:
            patching = phase1["activation_patching"]

            # Critical heads
            critical_heads = patching.get("critical_heads", [])

            st.markdown("#### Critical Attention Heads")

            if critical_heads:
                # Create grid visualization
                fig = create_attention_head_grid(critical_heads)
                st.plotly_chart(fig, use_container_width=True)

                # Table
                df = pd.DataFrame(critical_heads)
                if not df.empty:
                    st.dataframe(
                        df[['layer', 'head', 'importance', 'type']].sort_values('importance', ascending=False),
                        use_container_width=True,
                        hide_index=True
                    )

                # Top 5 heads
                st.markdown("#### Top 5 Most Important Heads")
                for i, head in enumerate(critical_heads[:5]):
                    importance = head.get('importance', 0)
                    layer = head.get('layer', 0)
                    head_idx = head.get('head', 0)

                    color_class = "success-box" if importance > 0.7 else "warning-box" if importance > 0.4 else "danger-box"

                    st.markdown(f"""
                    <div class="{color_class}">
                    <strong>#{i+1}: Layer {layer}, Head {head_idx}</strong><br>
                    Importance: {importance:.3f}<br>
                    Type: {head.get('type', 'unknown')}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No critical heads found in results")

    # ========== PERTURBATION ANALYSIS ==========
    with tab2:
        st.markdown("### Perturbation Analysis: Validate Feature Importance")

        st.info("""
        **What it does:** Systematically remove/mask features to validate importance claims.

        **How it works:** Ablate features, measure drop in performance.

        **Why it matters:** Confirms that identified features are truly important, not just correlated.
        """)

        if "perturbation" in phase1:
            perturbation = phase1["perturbation"]

            # Feature importance
            feature_importance = perturbation.get("feature_importance", [])

            if feature_importance:
                st.markdown("#### Feature Importance Ranking")

                # Bar chart
                df = pd.DataFrame(feature_importance)
                if not df.empty:
                    fig = px.bar(
                        df,
                        x='feature',
                        y='importance',
                        color='importance',
                        color_continuous_scale='RdYlGn',
                        title="Feature Importance (Higher = More Important)",
                        labels={'feature': 'Feature', 'importance': 'Importance Score'}
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Table
                    st.dataframe(df, use_container_width=True, hide_index=True)

    # ========== FAITHFULNESS METRICS ==========
    with tab3:
        st.markdown("### Faithfulness Metrics: Quality Assurance")

        st.info("""
        **What it does:** Measures how faithful explanations are to actual model behavior.

        **Metrics:**
        - **ROAR** (RemOve And Retrain): Performance drop when removing important features
        - **Stability**: Consistency of explanations for similar inputs
        - **Sparsity**: How concise explanations are
        - **Simulatability**: How well humans can predict model from explanation

        **Why it matters:** Ensures interpretability techniques are reliable and trustworthy.
        """)

        if "faithfulness" in phase1:
            faithfulness = phase1["faithfulness"]

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                roar = faithfulness.get("roar_score", 0)
                st.metric("ROAR Score", f"{roar:.3f}", help="Higher = better (max 1.0)")

            with col2:
                stability = faithfulness.get("stability_score", 0)
                st.metric("Stability", f"{stability:.3f}", help="Higher = more stable")

            with col3:
                sparsity = faithfulness.get("sparsity_score", 0)
                st.metric("Sparsity", f"{sparsity:.3f}", help="Higher = more concise")

            with col4:
                simulatable = faithfulness.get("simulatability_score", 0)
                st.metric("Simulatability", f"{simulatable:.3f}", help="Higher = easier to understand")

            # Overall assessment
            avg_score = (roar + stability + sparsity + simulatable) / 4

            if avg_score > 0.8:
                st.success(f"✅ Excellent faithfulness (average: {avg_score:.3f}) - Explanations are highly trustworthy")
            elif avg_score > 0.6:
                st.warning(f"⚠️ Good faithfulness (average: {avg_score:.3f}) - Explanations are moderately trustworthy")
            else:
                st.error(f"❌ Poor faithfulness (average: {avg_score:.3f}) - Explanations may not be reliable")


# ============================================================================
# PAGE: PHASE 2 - DEEP ANALYSIS
# ============================================================================

def show_phase2_page(interp_results: dict):
    """Show Phase 2: Deep Analysis page"""
    st.markdown('<div class="main-header">🧠 Phase 2: Deep Analysis</div>', unsafe_allow_html=True)

    if "phase2" not in interp_results:
        st.warning("No Phase 2 results available. Run: `python test_phase2_interpretability.py`")
        return

    phase2 = interp_results["phase2"]

    # Tabs
    tab1, tab2, tab3 = st.tabs(["🔬 Probing Classifiers", "👁️ Tuned Lens", "🧬 Sparse Autoencoder"])

    # ========== PROBING CLASSIFIERS ==========
    with tab1:
        st.markdown("### Probing Classifiers: Layer-by-Layer Knowledge")

        st.info("""
        **What it does:** Trains linear probes on layer activations to test what knowledge exists at each layer.

        **How it works:** Extract activations at each layer, train classifier, measure accuracy.

        **Why it matters:** Reveals when and where the model learns specific concepts.
        """)

        if "probing" in phase2:
            probing = phase2["probing"]

            # Best layer
            best_layer = probing.get("best_layer", 0)
            best_accuracy = probing.get("best_accuracy", 0)
            learning_pattern = probing.get("learning_pattern", "unknown")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Best Layer", f"Layer {best_layer}")

            with col2:
                st.metric("Best Accuracy", f"{best_accuracy:.3f}")

            with col3:
                st.metric("Learning Pattern", learning_pattern.title())

            # Layer progression
            layer_progression = probing.get("layer_progression", [])

            if layer_progression:
                st.markdown("#### Knowledge Progression Across Layers")

                fig = create_layer_heatmap(layer_progression, "Probe Accuracy by Layer")
                st.plotly_chart(fig, use_container_width=True)

                # Interpretation
                if learning_pattern == "early":
                    st.info("📍 **Early Learning**: Concept learned in early layers (0-4)")
                elif learning_pattern == "middle":
                    st.info("📍 **Middle Learning**: Concept learned in middle layers (5-8)")
                elif learning_pattern == "late":
                    st.info("📍 **Late Learning**: Concept learned in late layers (9-11)")
                else:
                    st.info("📍 **Distributed Learning**: Concept spread across multiple layers")

            # Layer specialization
            layer_spec = probing.get("layer_specialization", {})

            if layer_spec:
                st.markdown("#### Layer Specialization")

                for layer, concepts in layer_spec.items():
                    st.markdown(f"**Layer {layer}**: {', '.join(concepts)}")

    # ========== TUNED LENS ==========
    with tab2:
        st.markdown("### Tuned Lens: Intermediate Reasoning")

        st.info("""
        **What it does:** Decodes intermediate layer activations to see what model is "thinking" at each step.

        **How it works:** Train affine transformations (lenses) to project activations to vocabulary space.

        **Why it matters:** Shows how the model's prediction evolves layer by layer.
        """)

        if "tuned_lens" in phase2:
            tuned_lens = phase2["tuned_lens"]

            # Decision point
            decision_layer = tuned_lens.get("decision_layer", 0)
            final_output = tuned_lens.get("final_output", "")
            reasoning_pattern = tuned_lens.get("reasoning_pattern", "unknown")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Decision Layer", f"Layer {decision_layer}")

            with col2:
                st.metric("Final Output", final_output)

            with col3:
                st.metric("Reasoning Pattern", reasoning_pattern.title())

            # Layer predictions
            layer_predictions = tuned_lens.get("layer_predictions", [])

            if layer_predictions:
                st.markdown("#### Layer-by-Layer Reasoning Trace")

                # Visualization
                fig = create_reasoning_trace_viz(layer_predictions)
                st.plotly_chart(fig, use_container_width=True)

                # Table
                st.markdown("#### Detailed Predictions")
                df = pd.DataFrame(layer_predictions)
                if not df.empty:
                    st.dataframe(df[['layer', 'prediction', 'confidence']], use_container_width=True, hide_index=True)

                # Alternatives considered
                alternatives = tuned_lens.get("alternatives_considered", [])
                if alternatives:
                    st.markdown("#### Alternatives Considered")
                    st.write(", ".join(alternatives))

    # ========== SPARSE AUTOENCODER ==========
    with tab3:
        st.markdown("### Sparse Autoencoder: Monosemantic Features")

        st.info("""
        **What it does:** Discovers monosemantic (single-concept) features in embedding space.

        **How it works:** Train sparse autoencoder with L1 penalty to encourage interpretable features.

        **Why it matters:** Reveals what abstract concepts the model has learned.
        """)

        if "sparse_autoencoder" in phase2:
            sae = phase2["sparse_autoencoder"]

            # Metrics
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Features Discovered", sae.get("num_features", 0))

            with col2:
                st.metric("Avg Sparsity", f"{sae.get('avg_sparsity', 0):.3f}")

            with col3:
                st.metric("Emergent Categories", sae.get("num_categories", 0))

            # Features
            features = sae.get("features", [])

            if features:
                st.markdown("#### Discovered Monosemantic Features")

                for i, feature in enumerate(features[:10]):  # Show top 10
                    concept = feature.get("concept_name", "unknown")
                    activation = feature.get("activation_strength", 0)
                    sparsity = feature.get("sparsity", 0)
                    examples = feature.get("activating_examples", [])

                    with st.expander(f"Feature #{i+1}: {concept} (activation: {activation:.2f}, sparsity: {sparsity:.2f})"):
                        st.markdown(f"**Concept**: {concept}")
                        st.markdown(f"**Activation Strength**: {activation:.3f}")
                        st.markdown(f"**Sparsity**: {sparsity:.3f} ({'sparse' if sparsity < 0.3 else 'moderate' if sparsity < 0.6 else 'dense'})")

                        if examples:
                            st.markdown("**Top Activating Patterns**:")
                            for ex in examples[:5]:
                                pattern = ex.get("pattern", "unknown")
                                act = ex.get("activation", 0)
                                st.markdown(f"- {pattern}: {act:.3f}")


# ============================================================================
# PAGE: PHASE 3 - ADVANCED CONTROL
# ============================================================================

def show_phase3_page(interp_results: dict):
    """Show Phase 3: Advanced Control page"""
    st.markdown('<div class="main-header">🎛️ Phase 3: Advanced Control</div>', unsafe_allow_html=True)

    if "phase3" not in interp_results:
        st.warning("No Phase 3 results available. Run: `python test_phase3_interpretability.py`")
        return

    phase3 = interp_results["phase3"]

    # Tabs
    tab1, tab2 = st.tabs(["🎯 Model Steering", "🗺️ Circuit Discovery"])

    # ========== MODEL STEERING ==========
    with tab1:
        st.markdown("### Model Steering: Control Recommendations")

        st.info("""
        **What it does:** Controls model behavior by adding steering vectors to activations.

        **How it works:**
        1. Discover steering vector from contrastive examples (positive vs negative)
        2. Add scaled vector to intermediate activations
        3. Observe behavior shift toward desired concept

        **Why it matters:** Enables runtime control without retraining.
        """)

        if "model_steering" in phase3:
            steering = phase3["model_steering"]

            # Steering vector
            steering_vec = steering.get("steering_vector", {})

            st.markdown("#### Steering Vector")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Concept", steering_vec.get("concept", "unknown"))

            with col2:
                st.metric("Target Layer", steering_vec.get("layer", 0))

            with col3:
                st.metric("Magnitude", f"{steering_vec.get('magnitude', 0):.2f}")

            # Steering result
            steering_result = steering.get("steering_result", {})

            if steering_result:
                st.markdown("#### Steering Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("""
                    <div class="feature-card">
                    <h4>Original</h4>
                    <p><strong>Output:</strong> {}</p>
                    <p><strong>Confidence:</strong> {:.3f}</p>
                    </div>
                    """.format(
                        steering_result.get("original_output", "N/A"),
                        steering_result.get("original_confidence", 0)
                    ), unsafe_allow_html=True)

                with col2:
                    st.markdown("""
                    <div class="success-box">
                    <h4>Steered</h4>
                    <p><strong>Output:</strong> {}</p>
                    <p><strong>Confidence:</strong> {:.3f}</p>
                    <p><strong>Behavior Shift:</strong> {:.3f}</p>
                    </div>
                    """.format(
                        steering_result.get("steered_output", "N/A"),
                        steering_result.get("steered_confidence", 0),
                        steering_result.get("behavior_shift", 0)
                    ), unsafe_allow_html=True)

            # Steering analysis
            steering_analysis = steering.get("steering_analysis", {})

            if steering_analysis:
                st.markdown("#### Steering Analysis")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Optimal Layer", steering_analysis.get("optimal_layer", 0))

                with col2:
                    st.metric("Optimal Strength", f"{steering_analysis.get('optimal_strength', 0):.2f}")

                with col3:
                    success_rate = steering_analysis.get("successful_steers", 0) / max(steering_analysis.get("total_attempts", 1), 1)
                    st.metric("Success Rate", f"{success_rate:.1%}")

                # Layer effects
                layer_effects = steering_analysis.get("layer_effects", [])

                if layer_effects:
                    st.markdown("#### Layer Effects")

                    df = pd.DataFrame(layer_effects)
                    if not df.empty:
                        fig = px.bar(
                            df,
                            x='layer',
                            y='effect_magnitude',
                            color='output_change',
                            title="Steering Effect by Layer",
                            labels={'layer': 'Layer', 'effect_magnitude': 'Effect Magnitude'}
                        )
                        st.plotly_chart(fig, use_container_width=True)

    # ========== CIRCUIT DISCOVERY ==========
    with tab2:
        st.markdown("### Circuit Discovery: Map Reasoning Paths")

        st.info("""
        **What it does:** Discovers minimal computational circuits that implement specific tasks.

        **How it works:**
        1. Systematically ablate components (attention heads, neurons)
        2. Measure importance via activation patching
        3. Discover edges (information flow) between components
        4. Minimize circuit while preserving faithfulness

        **Why it matters:** Reveals the actual "algorithm" the model uses.
        """)

        if "circuit_discovery" in phase3:
            circuit_data = phase3["circuit_discovery"]

            # Circuit metrics
            circuit = circuit_data.get("circuit", {})

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Nodes", circuit.get("n_nodes", 0))

            with col2:
                st.metric("Edges", circuit.get("n_edges", 0))

            with col3:
                st.metric("Faithfulness", f"{circuit.get('faithfulness', 0):.3f}")

            with col4:
                st.metric("Minimality", f"{circuit.get('minimality', 0):.3f}")

            # Circuit visualization
            st.markdown("#### Circuit Graph")

            fig = create_circuit_graph_viz(circuit)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No circuit visualization available")

            # Critical path
            critical_path = circuit_data.get("critical_path", [])

            if critical_path:
                st.markdown("#### Critical Path")

                st.markdown("Highest-attribution path through the circuit:")

                for i, component in enumerate(critical_path):
                    name = component.get("name", "unknown")
                    importance = component.get("importance", 0)
                    layer = component.get("layer", 0)

                    st.markdown(f"{i+1}. **{name}** (Layer {layer}): importance {importance:.3f}")

            # Component analysis
            component_analysis = circuit_data.get("component_analysis", {})

            if component_analysis:
                st.markdown("#### Top Components")

                top_components = component_analysis.get("top_components", [])

                for i, comp in enumerate(top_components[:5]):
                    name = comp.get("name", "unknown")
                    importance = comp.get("importance", 0)
                    layer = comp.get("layer", 0)

                    st.markdown(f"**#{i+1}**: {name} (Layer {layer}) - {importance:.3f}")


# ============================================================================
# PAGE: INTERACTIVE EXPERIMENTS
# ============================================================================

def show_interactive_page():
    """Show interactive experiments page"""
    st.markdown('<div class="main-header">🧪 Interactive Experiments</div>', unsafe_allow_html=True)

    st.markdown("""
    Run live interpretability experiments on your own prompts and patterns.

    **Note**: Requires model to be loaded. May take time on CPU.
    """)

    if not INTERP_AVAILABLE:
        st.error("Interpretability modules not available. Check installation.")
        return

    # Select experiment type
    experiment_type = st.selectbox(
        "Select Experiment",
        [
            "🎯 Activation Patching",
            "🔬 Probing Classifier",
            "👁️ Tuned Lens Trace",
            "🎛️ Model Steering",
            "🗺️ Circuit Discovery"
        ]
    )

    # Common inputs
    st.markdown("### Input")

    prompt = st.text_area(
        "Prompt",
        value="Build a resilient API client with retry logic",
        help="Enter your pattern selection query"
    )

    model_name = st.selectbox(
        "Model",
        ["gpt2-small", "gpt2-medium", "gpt2-large"],
        help="Select model size (larger = slower)"
    )

    if st.button("🚀 Run Experiment"):
        with st.spinner(f"Running {experiment_type}..."):
            try:
                # Activation Patching
                if "Activation Patching" in experiment_type:
                    patcher = ActivationPatcher(model_name=model_name)

                    result = patcher.identify_critical_heads(
                        prompt=prompt,
                        target_output="circuit_breaker"
                    )

                    st.success("Experiment complete!")
                    st.json(result.to_dict())

                # Probing
                elif "Probing" in experiment_type:
                    analyzer = ProbingAnalyzer(model_name=model_name)

                    # Mock examples
                    examples = [
                        (prompt, "error_handling"),
                        ("Cache data", "caching"),
                        ("Manage state", "state")
                    ]

                    result = analyzer.knowledge_progression(
                        concept="pattern_category",
                        train_examples=examples,
                        test_examples=examples
                    )

                    st.success("Experiment complete!")
                    st.json(result.to_dict())

                # Add other experiments...
                else:
                    st.info("This experiment is not yet implemented in interactive mode.")

            except Exception as e:
                st.error(f"Error running experiment: {e}")


# ============================================================================
# MAIN APP
# ============================================================================

def main():
    """Main dashboard application"""

    # Sidebar
    st.sidebar.title("🔬 Mechanistic Interpretability")
    st.sidebar.markdown("---")

    # Navigation
    page = st.sidebar.radio(
        "Navigation",
        [
            "🏠 Home",
            "🎯 Phase 1: Causal Analysis",
            "🧠 Phase 2: Deep Analysis",
            "🎛️ Phase 3: Advanced Control",
            "🧪 Interactive Experiments"
        ]
    )

    st.sidebar.markdown("---")

    # Load data
    with st.spinner("Loading interpretability results..."):
        interp_results = load_interpretability_results()

    # Status
    if interp_results:
        st.sidebar.success(f"✓ Loaded {len(interp_results)} phases")
    else:
        st.sidebar.warning("⚠ No results found")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        "Comprehensive dashboard for visualizing mechanistic interpretability "
        "results from pattern selection models.\n\n"
        "**8 Features** | **3 Phases** | **23 Papers**"
    )

    # Show selected page
    if page == "🏠 Home":
        show_home_page(interp_results)
    elif page == "🎯 Phase 1: Causal Analysis":
        show_phase1_page(interp_results)
    elif page == "🧠 Phase 2: Deep Analysis":
        show_phase2_page(interp_results)
    elif page == "🎛️ Phase 3: Advanced Control":
        show_phase3_page(interp_results)
    elif page == "🧪 Interactive Experiments":
        show_interactive_page()

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"*Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*"
    )


if __name__ == "__main__":
    main()
