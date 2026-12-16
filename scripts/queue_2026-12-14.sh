#!/bin/bash
# Unattended queue: runs the remaining steps with no session attached.
#   1. CPU job 13863 ends -> A4_full held-out flavor on the CPU, saving weights
#   2. GPU job 17491 ends -> QCD A4_full random split on the GPU, saving weights
#   3. every saved model is scored with symmetry voting (nice 10), one at a time
#   4. a summary is written to results/big_ckpt/summary.txt
# Guard: stops only the QCD job if memory pressure is critical.
cd "$(dirname "$0")/.." || exit 1
CPU_JOB=${CPU_JOB:-}; GPU_JOB=${GPU_JOB:-}; FLAVOR=; QCD=
ARGS="--model 256,8,3,3,1024 --lr 3e-4 --epochs 300 --patience 1000 --save-models --out results/big_ckpt"
FAILED=results/logs/queue_2026-12-14_failed_scoring.txt; : > $FAILED
export PYTHONUNBUFFERED=1
say() { echo "$(date '+%F %T') $*"; }
alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null; }
guard() {  # kernel level 4 = critical
  while alive "$1"; do
    [ "$(sysctl -n kern.memorystatus_vm_pressure_level)" -ge 4 ] && { kill "$1"; say "GUARD stopped QCD job $1: memory pressure critical"; return; }
    sleep 10
  done
}
say "queue started, waiting for $CPU_JOB (CPU) and $GPU_JOB (GPU)"
while true; do
  if [ -z "$FLAVOR" ] && ! alive $CPU_JOB; then
    nohup .venv/bin/python scripts/run_experiments.py --theory QED --device cpu --threads "$(sysctl -n hw.perflevel0.physicalcpu)" --only A4_full --splits flavor $ARGS >> results/logs/big_qed_flavor_ckpt.log 2>&1 < /dev/null &
    FLAVOR=$!; say "started QED flavor CPU job $FLAVOR"
  fi
  if [ -z "$QCD" ] && ! alive $GPU_JOB; then
    nohup .venv/bin/python scripts/run_experiments.py --theory QCD --device mps --only A4_full --splits random $ARGS >> results/logs/big_qcd_random_ckpt.log 2>&1 < /dev/null &
    QCD=$!; say "started QCD GPU job $QCD"; guard $QCD &
  fi
  # note job state before scoring, so a model saved meanwhile is scored on the next pass
  finished=0; [ -n "$FLAVOR" ] && [ -n "$QCD" ] && ! alive $FLAVOR && ! alive $QCD && finished=1
  for c in results/big_ckpt/checkpoints/*.pt; do
    j=results/big_ckpt/tta/$(basename "$c" .pt).json
    [ -e "$j" ] || grep -qxF "$c" $FAILED && continue
    sleep 5
    OMP_NUM_THREADS=4 nice -n 10 .venv/bin/python scripts/eval_tta.py --ckpts "$c" --out results/big_ckpt/tta --device cpu
    [ -e "$j" ] || { echo "$c" >> $FAILED; say "scoring FAILED for $c"; }
  done
  [ $finished = 1 ] && break
  sleep 30
done
.venv/bin/python - > results/big_ckpt/summary.txt <<'P'
import glob, json, os
for d in ("big", "big_ckpt"):
    print(f"== results/{d}")
    for p in sorted(glob.glob(f"results/{d}/A*.json")):
        t = dict(json.load(open(p))["test"])
        v = f"results/{d}/tta/{os.path.basename(p)}"
        if os.path.exists(v):
            t.update(json.load(open(v))["test"])
        print(os.path.basename(p)[:-5], " ".join(f"{k}={r['summary']['numeq']:.3f}" for k, r in t.items()), f"n={t['greedy']['summary']['n']}")
P
cat results/big_ckpt/summary.txt; say "queue DONE"
