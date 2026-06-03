#!/usr/bin/env python3
"""Render static PNG frames (and an HTML index) from a Cascade trace bundle.

Example:
  python scripts/cascade_render_trace.py --bundle-dir runs/viz/surface_d5
"""
from cascade.visualization.cli import render_trace_main


if __name__ == "__main__":
    render_trace_main()
