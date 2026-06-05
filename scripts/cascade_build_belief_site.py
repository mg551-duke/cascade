#!/usr/bin/env python3
"""Build a relay-style "belief on the embedding" data file (and optional static
viewer site) from a trained Cascade checkpoint + a frozen diagnostic edge probe.

The viewer animates the POST-HOC edge-probe per-qubit error belief across network
DEPTH (depth plays the role BP's iteration plays in relay). It is a diagnostic
readout on frozen features, not the decoder's internal belief.

Example:
  python scripts/cascade_build_belief_site.py \
      --checkpoint runs/codecap/surface_d5/checkpoint_last.pt \
      --code-id surface_rotated_d5 \
      --edge-probe runs/viz/probes/surface_d5_edge.pt \
      --output runs/viz/belief/data/surface_d5.json \
      --site-dir runs/viz/belief --p 0.08 --num-samples 12
"""
from cascade.visualization.cli import build_belief_site_main


if __name__ == "__main__":
    build_belief_site_main()
