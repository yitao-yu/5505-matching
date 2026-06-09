#!/bin/bash
set -e

MODES=("natural" "fgsm" "pgd" "pgd_cw")

for mode in "${MODES[@]}"; do
    echo ""
    echo "============================================================"
    echo "Training: $mode"
    echo "============================================================"
    python train.py --mode "$mode"
done
