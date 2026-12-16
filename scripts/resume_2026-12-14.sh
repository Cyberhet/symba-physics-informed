#!/bin/bash
# Resume after the 14 Dec pause: the unfinished QED random GPU run first, then the queue
# (QED flavor on the CPU at once, QCD once the GPU run ends). Finished runs are skipped.
cd "$(dirname "$0")/.." || exit 1
pgrep -f "run_experiments.py|queue_2026-12-14.sh" > /dev/null && { echo "already running, nothing started"; exit 1; }
PYTHONUNBUFFERED=1 nohup .venv/bin/python scripts/run_experiments.py --theory QED --device mps --only A4_full A0_vanilla --splits random --model 256,8,3,3,1024 --lr 3e-4 --epochs 300 --patience 1000 --save-models --out results/big_ckpt >> results/logs/big_qed_ckpt.log 2>&1 < /dev/null &
export GPU_JOB=$!
nohup caffeinate -dims scripts/queue_2026-12-14.sh >> results/logs/queue_2026-12-14.log 2>&1 < /dev/null &
echo "resumed: GPU job $GPU_JOB, queue $!"
