#!/usr/bin/env bash
# Sprint 2A.5 — run 2B (activations) + 2C (probes) on the v2 length-matched dataset.
# Idempotent: skips a step if its output already exists.

set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p logs q2_figures

if [[ ! -s output_q2_dataset_v2.json ]]; then
    echo "ERROR: output_q2_dataset_v2.json missing — run q2_build_dataset_lenmatched.py first"
    exit 1
fi

if [[ ! -s output_q2_activations_v2.npz ]]; then
    echo "→ q2_collect_activations (v2)"
    python experiments/q2_collect_activations.py \
        --dataset output_q2_dataset_v2.json \
        --output  output_q2_activations_v2.npz \
        --meta    output_q2_activations_v2_meta.json \
        2>&1 | tee logs/q2_collect_v2.log
else
    echo "✓ output_q2_activations_v2.npz exists; skipping 2B"
fi

if [[ ! -s output_q2_probe_results_v2.json ]]; then
    echo "→ q2_train_probes (v2)"
    python experiments/q2_train_probes.py \
        --activations output_q2_activations_v2.npz \
        --meta        output_q2_activations_v2_meta.json \
        --output      output_q2_probe_results_v2.json \
        --figure      q2_figures/q2_auc_vs_layer_v2.png \
        --concept     grounded_vs_garbled \
        2>&1 | tee logs/q2_probes_v2.log
else
    echo "✓ output_q2_probe_results_v2.json exists; skipping 2C"
fi

echo
echo "Sprint 2A.5 probe run complete."
