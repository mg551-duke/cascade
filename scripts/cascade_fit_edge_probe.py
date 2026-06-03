#!/usr/bin/env python3
"""Fit post-hoc diagnostic edge probes on frozen Cascade features.

An edge probe is a small per-data-qubit classifier trained on the frozen hidden
states of a layer to predict whether each data qubit carries an error (or is in
a canonical recovery). It is a diagnostic readout ("post-hoc probe edge
evidence"), NOT the decoder's native belief, and it feeds the soft residual
defect visualization.

Example:
  python scripts/cascade_fit_edge_probe.py \
      --checkpoint runs/codecap/surface_d5/checkpoint_last.pt \
      --code-id surface_rotated_d5 \
      --output-path runs/viz/probes/surface_d5_edge.pt \
      --p 0.08 --edge-target true_error --num-train-samples 40000
"""
from cascade.visualization.cli import fit_edge_probe_main


if __name__ == "__main__":
    fit_edge_probe_main()
