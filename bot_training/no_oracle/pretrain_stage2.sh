#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p runs
python3 -c 'from auction_engine import native; native()'
train_seed() {
    local seed="$1" output="runs/C-$1.pt"
    local resume=()
    for budget in 12288 30720 50176; do
        python3 -u bot_training/no_oracle/train.py --variant C --games "$budget" --seed "$seed" --output "$output" "${resume[@]}"
        cp "$output" "runs/C-$seed-$budget.pt"
        resume=(--resume)
    done
}
export -f train_seed
printf '%s\n' 6121601 6121602 6121603 6121641 6121642 |
    xargs -n1 -P3 bash -c 'train_seed "$0" > "runs/base-$0.log" 2>&1'
