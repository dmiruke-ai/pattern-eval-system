#!/usr/bin/env bash
# Sprint 1B — full replication of Sprint 1A on pythia-410m.
#
# Four runs (~4 hr CPU total). Logs go to logs/.
# Resume-safe: each step short-circuits if its output JSON already exists.
#
# Usage:
#   ./scripts/run_sprint_1b.sh                 (full 20 pairs)
#   PAIRS=8 ./scripts/run_sprint_1b.sh         (subset, debug)

set -euo pipefail

MODEL="${MODEL:-EleutherAI/pythia-410m}"
SUFFIX="${SUFFIX:-410m}"
PAIRS_ARG=""
if [[ -n "${PAIRS:-}" ]]; then
    PAIRS_ARG="--pairs ${PAIRS}"
fi

mkdir -p logs

cd "$(dirname "$0")/.."

run () {
    local name="$1" out="$2"
    shift 2
    if [[ -s "${out}" ]]; then
        echo "  ✓ ${out} already present; skipping ${name}"
        return
    fi
    local log="logs/${name}.log"
    echo "  → ${name}  (log: ${log})"
    local t0=$(date +%s)
    python "$@" 2>&1 | tee "${log}"
    local t1=$(date +%s)
    echo "    (${name} done in $((t1 - t0))s)"
}

echo "Sprint 1B — model=${MODEL}  suffix=${SUFFIX}  pairs=${PAIRS:-all}"
echo

run "q1b_patching"  "output_q1_patching_${SUFFIX}.json" \
    experiments/q1_activation_patching.py --model "${MODEL}" \
        --output "output_q1_patching_${SUFFIX}.json" ${PAIRS_ARG}

run "q1b_control"   "output_q1_control_${SUFFIX}.json" \
    experiments/q1_control.py --model "${MODEL}" \
        --output "output_q1_control_${SUFFIX}.json" ${PAIRS_ARG}

run "q1b_head_L0"   "output_q1_head_decomp_${SUFFIX}_L0.json" \
    experiments/q1_head_decomp.py --model "${MODEL}" --layer 0 \
        --pair producer_vs_pubsub \
        --output "output_q1_head_decomp_${SUFFIX}_L0.json"

run "q1b_head_L1"   "output_q1_head_decomp_${SUFFIX}_L1.json" \
    experiments/q1_head_decomp.py --model "${MODEL}" --layer 1 \
        --pair producer_vs_pubsub \
        --output "output_q1_head_decomp_${SUFFIX}_L1.json"

echo
echo "Generating comparison figures..."
python experiments/q1_b_compare.py

echo
echo "Sprint 1B complete."
