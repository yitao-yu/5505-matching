#!/bin/bash
set -e

MODELS=("natural" "fgsm" "pgd" "pgd_cw")
ATTACKS=("natural" "fgsm" "pgd" "cw")

for model in "${MODELS[@]}"; do
    for attack in "${ATTACKS[@]}"; do
        echo ""
        echo "============================================================"
        echo "Model: $model  |  Attack: $attack"
        echo "============================================================"
        if [ "$attack" = "natural" ]; then
            python evaluate.py --model "$model"
        else
            # python evaluate_attack.py --model "$model" --attack "$attack" --full-candidates
            python evaluate_attack.py --model "$model" --attack "$attack"
        fi
    done
done
