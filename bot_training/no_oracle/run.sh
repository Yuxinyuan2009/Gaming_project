#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs
run_train() {
    python3 -u bot_training/no_oracle/train.py "$@"
}
for rooms in 128 256; do
    for threads in 1 2 4; do
        /usr/bin/time -f 'peak_kib=%M elapsed=%e cpu=%P' python3 -u bot_training/no_oracle/train.py \
          --variant E --rooms "$rooms" --threads "$threads" --games 1536 \
          --output "runs/bench-${rooms}-${threads}.pt" > "runs/bench-${rooms}-${threads}.log" 2>&1
    done
done
pids=()
for variant in A C D E; do
    games=50176
    if [[ "$variant" == E ]]; then games=300032; fi
    (
        /usr/bin/time -f 'peak_kib=%M elapsed=%e cpu=%P' python3 -u bot_training/no_oracle/train.py \
            --variant "$variant" --games "$games" --output "runs/${variant}.pt"
        checkpoint="runs/${variant}.pt"
        if [[ "$variant" == E ]]; then checkpoint=runs/E.best.pt; fi
        python3 -u bot_training/no_oracle/evaluate.py "$checkpoint"
    ) > "runs/${variant}.log" 2>&1 &
    pids+=("$!")
done
(
    /usr/bin/time -f 'peak_kib=%M elapsed=%e cpu=%P' python3 -u bot_training/no_oracle/train.py \
        --variant D --games 50176 --value-loss mse --output runs/D-mse.pt
    python3 -u bot_training/no_oracle/evaluate.py runs/D-mse.pt
) > runs/D-mse.log 2>&1 &
pids+=("$!")
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ "$status" == 0 ]]; then
    bash bot_training/no_oracle/finish.sh
fi
exit "$status"
