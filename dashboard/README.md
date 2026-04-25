# Interpretability Dashboard

Interactive web dashboard for visualizing LLM interpretability results from the pattern-based design system.

## Features

### 📊 Overview Page
- **Key Metrics**: Overall score, hallucination rate, evaluation score
- **Score Gauges**: Visual indicators for behavioral, evaluation, and constraint scores
- **Key Findings**: Automated findings from analysis
- **Recommendations**: System-generated recommendations

### 🔍 Retrieval Page
- **Pattern Scores**: Bar chart of retrieved pattern relevance scores
- **Summary Metrics**: Number of patterns, average/max scores
- **Pattern Details**: Table with pattern names, scores, types

### 🔗 Composition Page
- **Interactive Graph**: Visual representation of pattern composition
- **Graph Metrics**: Node count, edge count, max depth
- **Validation Status**: Graph validity, cycle detection
- **Error Display**: Validation errors if present

### 🧠 Behavioral Analysis Page
- **Hallucination Detection**: Score, hallucinated items list
- **Sycophancy Measurement**: Score, correction rate, pushback frequency
- **Constraint Adherence**: Adherence score, violations list

### 🧪 Experiments Page
- **Experiment Overview**: Test cases, duration, statistical significance
- **Delta Metrics**: Treatment vs Control comparison
- **Comparison Charts**: Visual comparison of metrics

## Installation

### 1. Install Dependencies

```bash
# From project root
pip install streamlit plotly pandas
```

Or install all dashboard dependencies:

```bash
pip install -r requirements.txt
```

### 2. Run the Demo

First, generate analysis data:

```bash
python run_full_demo.py
```

This creates output JSON files in the project root.

### 3. Launch Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## Usage

### Navigation

Use the sidebar to navigate between pages:
- **Overview**: High-level system metrics
- **Retrieval**: Pattern retrieval analysis
- **Composition**: Graph composition visualization
- **Behavioral**: Hallucination, sycophancy, constraints
- **Experiments**: A/B testing results

### Auto-Refresh

The dashboard auto-loads data on startup. To refresh:
1. Re-run `python run_full_demo.py`
2. Refresh the dashboard browser tab (Streamlit auto-reloads)

### Data Sources

The dashboard loads from these JSON files:
- `output_retrieval_analysis.json`
- `output_selection_analysis.json`
- `output_composition_graph.json`
- `output_composition_analysis.json`
- `output_evaluation_result.json`
- `output_evaluation_analysis.json`
- `output_behavioral_analysis.json`
- `output_experiment_results.json`
- `output_interpretability_report.json`

## Screenshots

### Overview Page
- Score gauges showing behavioral, evaluation, and constraint metrics
- Key findings and recommendations

### Retrieval Page
- Bar chart of pattern relevance scores
- Color-coded by problem type

### Composition Page
- Interactive graph with nodes (patterns/components) and edges (relationships)
- Blue nodes = patterns, Orange nodes = components

### Behavioral Page
- Hallucination detection results
- Sycophancy metrics
- Constraint violations

### Experiments Page
- Control vs Treatment comparison
- Statistical significance indicators
- Delta metrics

## Development

### Adding New Visualizations

1. Edit `dashboard/app.py`
2. Add new page function: `def show_my_page(data: dict):`
3. Add to navigation in `main()`
4. Create Plotly charts for visualization

### Custom Styling

CSS is embedded in the app. Modify the `st.markdown()` section at the top of `app.py`.

### Performance

- Data loading is cached with `@st.cache_data`
- Streamlit auto-reloads on file changes during development

## Troubleshooting

### "No output data found"

**Solution**: Run the demo first:
```bash
python run_full_demo.py
```

### Port already in use

**Solution**: Use a different port:
```bash
streamlit run dashboard/app.py --server.port 8502
```

### Module import errors

**Solution**: Ensure you're running from project root:
```bash
# From pattern-eval-system/
streamlit run dashboard/app.py
```

## Architecture

```
Dashboard (Streamlit)
    ↓
Load JSON Files
    ↓
Parse & Transform
    ↓
Plotly Visualizations
    ↓
Interactive Display
```

### Technology Stack

- **Streamlit**: Web framework
- **Plotly**: Interactive charts
- **Pandas**: Data manipulation
- **Python**: Core logic

## Configuration

### Streamlit Config

Create `.streamlit/config.toml` for custom settings:

```toml
[server]
port = 8501
enableCORS = false

[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
font = "sans serif"
```

## API Reference

### Main Functions

- `load_json_file(filepath)`: Load and cache JSON file
- `load_all_outputs()`: Load all output files
- `create_score_gauge(score, title)`: Create gauge chart
- `create_composition_graph_viz(graph_data)`: Create graph visualization
- `show_*_page(data)`: Display specific page

## Contributing

To add new features:

1. Add visualization to appropriate page function
2. Update this README
3. Test with `streamlit run dashboard/app.py`
4. Submit changes

## License

Part of the pattern-eval-system project.

---

**Version**: 1.0
**Last Updated**: April 25, 2026
