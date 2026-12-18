#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
while [[ ! -s runs/E.best.eval.json ]]; do sleep 15; done
python3 bot_training/no_oracle/export.py runs/E.best.pt runs/arena_export
python3 -u bot_training/no_oracle/duel.py runs/arena_export
python3 bot_training/no_oracle/summarize.py
tar -czf runs/no_oracle_artifacts.tgz.tmp -C runs E.pt E.best.pt E.best.eval.json A.eval.json C.eval.json D.eval.json D-mse.eval.json training.json arena_export
mv runs/no_oracle_artifacts.tgz.tmp runs/no_oracle_artifacts.tgz
