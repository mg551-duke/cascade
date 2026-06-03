#!/usr/bin/env bash
# Status dashboard for the unattended multi-GPU Cascade long run.
# Usage: bash scripts/longrun_status.sh [run_root]
set -u

ROOT="${1:-runs/longrun}"

echo "==================================================================="
echo " Cascade long-run status   $(date '+%Y-%m-%d %H:%M:%S')"
echo " run root: $ROOT"
echo "==================================================================="

if pgrep -fa run_cascade_sweep >/dev/null 2>&1; then
  echo "sweep orchestrator: RUNNING (pid $(pgrep -f run_cascade_sweep | head -1))"
else
  echo "sweep orchestrator: NOT running"
fi
echo "active train procs: $(pgrep -f train_cascade.py | wc -l)"
echo

echo "--- GPUs (index | mem used | util) ---"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null || echo "nvidia-smi unavailable"
echo

echo "--- per-run progress ---"
printf "%-44s %10s %12s %8s %10s\n" "run" "step" "shots/s" "eval?" "ckpts"
for d in "$ROOT"/*/; do
  [ -d "$d" ] || continue
  name="$(basename "$d")"
  log="$d/train_log.jsonl"
  step="-"; ss="-"
  if [ -f "$log" ]; then
    last="$(tail -1 "$log" 2>/dev/null || true)"
    step="$(echo "$last" | grep -o '"step": [0-9]*' | grep -o '[0-9]*' || echo '-')"
    ss="$(echo "$last" | grep -o '"shots_s": [0-9.]*' | grep -o '[0-9.]*' | cut -d. -f1 || echo '-')"
    if grep -q training_complete "$log" 2>/dev/null; then step="${step} (done)"; fi
  fi
  evald="no"; [ -f "$d/eval.jsonl" ] && evald="yes"
  ckpts="$(ls "$d"/checkpoint_*.pt 2>/dev/null | wc -l)"
  printf "%-44s %10s %12s %8s %10s\n" "$name" "$step" "$ss" "$evald" "$ckpts"
done
echo

if [ -f "$ROOT/sweep_summary.json" ]; then
  echo "--- sweep_summary.json (sweep finished) ---"
  python3 -c "import json; d=json.load(open('$ROOT/sweep_summary.json')); print('ok',d['num_ok'],'failed',d['num_failed']); [print(' ',j['name'],'->',('OK' if j['ok'] else j['failed_step'])) for j in d['jobs']]" 2>/dev/null || cat "$ROOT/sweep_summary.json"
  echo
fi

echo "--- to fit surface Lambda (needs >=4 surface distances evaluated) ---"
echo "  .venv/bin/python scripts/compare_cascade_results.py $ROOT/surface_*/eval.jsonl --output $ROOT/surface_lambda_compare.json"
echo "--- to compare vs MWPM/BP-OSD on a finished checkpoint ---"
echo "  .venv/bin/python scripts/compare_decoders.py --checkpoint $ROOT/surface_d9_l9_h128/checkpoint_last.pt --device cuda --output $ROOT/surface_d9_compare.jsonl"
