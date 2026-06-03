#!/usr/bin/env bash
# Resume the 3 stopped circuit-level BB long-runs to total_steps=80000, then
# eval (waterfall) + BP-OSD compare. One detached job per GPU (setsid+nohup),
# so the runs survive terminal/SSH disconnects. ~44h wall-clock in parallel.
#
# Usage:  bash scripts/resume_bb_circuit_longruns.sh
# Status: bash scripts/longrun_status.sh   (or tail runs/longrun/<name>/resume.log)
set -u
cd "$(dirname "$0")/.."                       # repo root
PY="$PWD/.venv/bin/python"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# name : gpu : latest_checkpoint_step (resume point)
JOBS=(
  "bb72_circuit_level_l6_h512:0:20000"
  "bb144_gross_circuit_level_l14_h512:1:18000"
  "bb288_double_gross_circuit_level_l18_h512:2:16000"
)

launched=0
for spec in "${JOBS[@]}"; do
  name="${spec%%:*}"; rest="${spec#*:}"; gpu="${rest%%:*}"; ck="${rest##*:}"
  dir="runs/longrun/$name"
  cfg="configs/cascade/longrun/$name.yaml"
  ckpt="$dir/checkpoint_${ck}.pt"
  log="$dir/resume.log"
  if [[ ! -f "$ckpt" ]]; then
    echo "SKIP $name: resume checkpoint $ckpt not found"; continue
  fi
  if [[ ! -f "$cfg" ]]; then
    echo "SKIP $name: config $cfg not found"; continue
  fi
  echo "=== launching $name on GPU $gpu (resume from checkpoint_${ck}.pt) ==="
  CUDA_VISIBLE_DEVICES="$gpu" setsid nohup bash -c "
    echo \"[\$(date)] RESUME train $name from $ckpt\" && \
    $PY scripts/train_cascade.py --config $cfg --output-dir $dir --device cuda \
        --resume-checkpoint $ckpt --no-torch-compile && \
    echo \"[\$(date)] EVAL $name\" && \
    $PY scripts/eval_cascade.py --checkpoint $dir/checkpoint_last.pt \
        --output-path $dir/eval.jsonl --device cuda && \
    echo \"[\$(date)] COMPARE (BP-OSD) $name\" && \
    $PY scripts/compare_decoders.py --checkpoint $dir/checkpoint_last.pt --device cuda \
        --output $dir/baseline_compare.jsonl --max-shots 50000 --max-errors 2000 ; \
    echo \"[\$(date)] DONE $name (rc=\$?)\"
  " >> "$log" 2>&1 &
  echo "    pid=$! log=$log"
  launched=$((launched+1))
done
echo "Launched $launched/3 resume jobs on GPUs 0,1,2 (target step 80000)."
