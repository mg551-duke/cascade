#!/usr/bin/env python3
"""Run Cascade train/eval jobs in parallel across multiple GPUs.

Examples:
  # Surface distance sweep on all visible GPUs (one run per GPU):
  python scripts/run_cascade_sweep.py \
      --config-glob 'configs/cascade/paper/surface_rotated_d*_l*_h128.yaml' \
      --compare-baseline

  # Preview the planned commands without launching anything:
  python scripts/run_cascade_sweep.py --configs configs/cascade/surface_rotated_d3.yaml --dry-run
"""
from cascade.sweep import main


if __name__ == "__main__":
    main()
