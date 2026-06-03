#!/usr/bin/env python3
"""Fit post-hoc diagnostic logical probes on frozen Cascade features.

A logical probe is a small classifier trained on the frozen hidden states of a
layer to predict the true logical observable flips. It is a diagnostic readout
("post-hoc probe logical evidence"), NOT the decoder's native output.

Example:
  python scripts/cascade_fit_logical_probes.py \
      --checkpoint runs/codecap/surface_d5/checkpoint_last.pt \
      --code-id surface_rotated_d5 \
      --output-path runs/viz/probes/surface_d5_logical.pt \
      --p 0.08 --num-train-samples 40000 --num-val-samples 4000
"""
from cascade.visualization.cli import fit_logical_probes_main


if __name__ == "__main__":
    fit_logical_probes_main()
