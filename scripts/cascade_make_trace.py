#!/usr/bin/env python3
"""Build a Cascade decoder visualization trace bundle from a trained checkpoint.

Example:
  python scripts/cascade_make_trace.py \
      --checkpoint runs/codecap/surface_d5/checkpoint_last.pt \
      --code-id surface_rotated_d5 --code-family surface \
      --output-dir runs/viz/surface_d5 --num-samples 8 \
      --logical-evidence-mode final_head_on_each_layer --render
"""
from cascade.visualization.cli import make_trace_main


if __name__ == "__main__":
    make_trace_main()
