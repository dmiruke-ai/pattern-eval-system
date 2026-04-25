#!/bin/bash
# Launch Interpretability Dashboard
#
# Usage: ./launch_dashboard.sh
#
# This script:
# 1. Checks if output files exist
# 2. Runs demo if needed
# 3. Launches Streamlit dashboard

set -e

echo "========================================="
echo "  Pattern Interpretability Dashboard"
echo "========================================="
echo ""

# Check if output files exist
if [ ! -f "output_interpretability_report.json" ]; then
    echo "⚠️  Output files not found"
    echo "📊 Running demo to generate data..."
    echo ""
    python3 run_full_demo.py
    echo ""
    echo "✅ Demo complete"
    echo ""
fi

echo "🚀 Launching dashboard..."
echo "📍 URL: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop"
echo ""

# Launch Streamlit
streamlit run dashboard/app.py
