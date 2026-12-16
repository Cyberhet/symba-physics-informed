#!/bin/bash
# Start the final training, or continue it from where it stopped. Safe to run any time.
#
#   bash start.sh          start / continue (keeps running after you close the terminal)
#   bash start.sh status   how far it is, and the scores so far
#   bash start.sh stop     stop it; run "bash start.sh" later to continue
#
# Finished runs are skipped. An unfinished run continues from its last save
# (every 5 epochs). Results: results/final    Logs: results/logs/final.log
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT" || exit 1
PY="$ROOT/.venv/bin/python"
OUT="${SYMBA_OUT:-results/final}"
LOG=results/logs/final.log
MSG=results/logs/start.log
PIDFILE="$OUT/start.pid"
MODEL="${SYMBA_MODEL:-256,8,3,3,1024}"
export PYTHONUNBUFFERED=1 PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "$OUT" results/logs

say() { echo "$(date '+%F %T') $*"; }
finished() { ls "$OUT"/A*.json 2>/dev/null | wc -l | tr -d ' '; }
running() {  # matched by pid AND name, so a reused pid never counts
  local p; p=$(cat "$PIDFILE" 2>/dev/null) || return 1
  [ -n "$p" ] && ps -p "$p" -o command= 2>/dev/null | grep -q "start.sh _run"
}
other_job() { pgrep -f "queue_2026-12-14.sh|scripts/run_experiments.py" > /dev/null; }

job() {  # tries again if it crashes; each try continues from the last save
  local n rc
  for n in 1 2 3; do
    "$PY" "$ROOT/scripts/run_experiments.py" --final --device "$GPU" --model "$MODEL" --lr 3e-4 \
      --patience 1000 --save-models --out "$OUT" "$@" >> "$LOG" 2>&1
    rc=$?
    [ $rc = 0 ] && return 0
    say "crashed (exit $rc, try $n of 3): $* - see $LOG"
    sleep 5
  done
  return 1
}

run_all() {
  local ok=1 qed="--theory QED --batch 8 --epochs ${SYMBA_EPOCHS:-300}"
  local qcd="--theory QCD --batch 8 --epochs ${SYMBA_EPOCHS:-300} --eval-every 20"
  GPU=$("$PY" -c 'import torch; print("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")')
  say "started on $GPU, $(finished) runs already finished"
  say "PART 1: the runs that decide the comparison"
  job $qed --seeds 42 --splits random --only A6_final A0_vanilla || ok=0
  job $qed --splits groupfold --only A6_final || ok=0
  job $qcd --seeds 42 --splits random --only A6_final || ok=0
  job $qed --splits groupfold --only A0_vanilla || ok=0
  say "PART 1 DONE"
  say "PART 2: more seeds and the ablation"
  job $qed || ok=0
  job $qcd --splits random --only A6_final A4_full || ok=0
  say "PART 2 DONE"
  say "PART 3: the fair QCD vanilla baseline (slow)"
  job $qcd --seeds 42 --splits random --only A0_vanilla || ok=0
  if [ $ok = 1 ]; then say "ALL DONE: $(finished) runs finished"
  else say "STOPPED EARLY: $(finished) runs finished. Run 'bash start.sh' again."; fi
}

status() {
  if running; then echo "RUNNING"; elif other_job; then echo "RUNNING (started by another script)"; else echo "NOT RUNNING"; fi
  echo "Finished: $(finished) of 69 runs"
  [ -f "$MSG" ] && echo "Last message: $(tail -1 "$MSG")"
  if running && [ -f "$LOG" ]; then
    echo "Now: $(grep -a '^\[A[0-9].*split=' "$LOG" | tail -1 | cut -c1-60)"
    echo "     $(tail -1 "$LOG" | cut -c1-90)"
  fi
  [ "$(finished)" -gt 0 ] && { echo; "$PY" scripts/final_report.py --runs "$OUT"; }
  return 0
}

case "${1:-start}" in
  start)
    if running || other_job; then echo "Already running, nothing started."; echo; status; exit 0; fi
    [ -x "$PY" ] || { echo "No Python environment at .venv. Create it with:"; echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"; exit 1; }
    ls data/raw/QED*.txt data/raw/QCD*.txt > /dev/null 2>&1 || { echo "Data files are missing from data/raw/"; exit 1; }
    "$PY" -c 'import torch, sympy, numpy' || { echo "Packages are missing. Run: .venv/bin/pip install -r requirements.txt"; exit 1; }
    awake=""; command -v caffeinate > /dev/null && awake="caffeinate -is"
    nohup $awake bash "$ROOT/start.sh" _run >> "$MSG" 2>&1 < /dev/null &
    sleep 4
    if running; then echo "Started. You can close this window; keep the Mac plugged in with the lid open."
    else echo "It did not start. Last messages:"; tail -5 "$MSG"; exit 1; fi
    echo; status; echo; echo "Check: bash start.sh status     Stop: bash start.sh stop" ;;
  _run)
    echo $$ > "$PIDFILE"
    trap 'exit 143' TERM INT
    run_all; rm -f "$PIDFILE" ;;
  status) status ;;
  stop)
    running && kill "$(cat "$PIDFILE")" 2>/dev/null
    pkill -f "$ROOT/scripts/run_experiments.py"
    sleep 3; running && kill -9 "$(cat "$PIDFILE")" 2>/dev/null
    pkill -9 -f "$ROOT/scripts/run_experiments.py"; rm -f "$PIDFILE"
    echo "Stopped. Run 'bash start.sh' to continue." ;;
  *) echo "Use: bash start.sh [status|stop]"; exit 1 ;;
esac
