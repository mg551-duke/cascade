# Cascade Decoder Reproduction

This repository implements a standalone `cascade` Python package inspired by
Gu, Bonilla Ataides, Lukin, and Yelin, "Scalable Neural Decoders for Practical
Fault-Tolerant Quantum Computation" (arXiv:2604.08358).

Cascade predicts logical observable flips from detector-event bits. It does not
emit native physical Pauli corrections. Visualization utilities can export
feature-map diagnostics and representative recoveries, but those are explicitly
diagnostic artifacts rather than decoder outputs.

`cascade` is the canonical package. `qldpc_bench.decoders.cascade` is provided
as a compatibility shim so this standalone repo can later be imported by
benchmarking code without moving the implementation into `qldpc_bench`.

## What Is Implemented

- Rotated surface-code memory tasks generated with `stim.Circuit.generated`.
- Surface detector-coordinate tensorization into `[B, C, T, X, Y]`.
- Surface logical-support readout with Stim schedule-derived detector/check to
  data-qubit scatter weights.
- Bivariate bicycle/Gross-code CSS matrix generation over GF(2).
- BB code-capacity data generation with logical-label computation.
- Geometry-aware surface `Conv3d` with optional depthwise-spatial mode, and
  factorized BB Tanner torus convolutions.
- Cascade bottleneck residual network with learned binary-event embedding and
  logical-observable logits.
- Learned BB check-to-data readout scatter before logical-support pooling, with a
  fixed-scatter legacy mode for old checkpoints.
- Muon plus Lion optimizer grouping, cosine schedule, EMA weights, and bf16-aware training loop.
- Training JSON logs include per-observable BCE, per-observable error rates/counts,
  block error, positive prediction counts, LR, grad norm, throughput, and memory;
  the same records are persisted as `train_log.jsonl` beside each checkpoint.
- Local reproduction summaries preserve paired training-log and evaluation
  diagnostics, including loss movement, positive prediction counts, confidence
  curves, reliability bins, latency, and provenance.
- Training supports inline sampling or multiprocessing data workers via
  `train.num_data_workers` / `--num-data-workers`.
- Evaluation metrics, confidence/postselection summaries with accepted/discarded
  counts, reliability bins, and JSONL/CSV output. Eval rows include no-flip
  baseline, positive prediction counts, per-observable raw counts,
  per-observable failure rates, block and per-cycle intervals, experiment/code
  identifiers, model/optimizer provenance, EMA provenance, and data-source
  provenance.
- `sinter.Decoder`-compatible adapter for bit-packed detector input, including
  surface and BB circuit-level model-backed tensorization, pickle-safe
  checkpoint use, and DEM shape validation.
- Checkpoint provenance with git state, geometry ids, Stim noise kwargs and circuit hashes, BB matrix hashes, and compile-safe model state.
- Trace export, profile/export scripts, configs, and focused tests. Profiling
  reports cold/warm latency, samples/s, parameter count, MAC estimates, and
  activation-memory estimates with fp32/bf16/fp16 and `torch.compile` switches.

## Import Paths

```python
from cascade.model import CascadeNet
from cascade.sinter_adapter import CascadeSinterDecoder

# Compatibility path for benchmark integration:
from qldpc_bench.decoders.cascade import CascadeNet as BenchCascadeNet
```

## Known Deviations From Paper-Scale Runs

The paper does not provide public trained weights or full author implementation details. This
package therefore reproduces the public algorithmic structure and training/evaluation recipe,
but it does not hard-code paper results. BB circuit-level mode uses an auditable public
7-CNOT-round Bravyi schedule as a Stim fallback, not private Cascade author circuits.
Triton kernels are exposed as a clean hook and currently fall back to PyTorch.
Install `.[gpu]` on supported Linux GPU hosts to make Triton importable; forcing
`model.bb_conv_backend: triton` fails loudly until a validated Cascade BB kernel
is registered.
The experiment configs enable a local MuP-compatible width-scaling path for
readout initialization, readout logits, and hidden-matrix learning rates, but
the authors' exact MuP base-shape file and trained weights are not public.

## Quick Start

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Surface-code smoke training:

```bash
python scripts/train_cascade.py \
  --config configs/cascade/surface_rotated_d3.yaml \
  --total-steps 200 \
  --batch-size 64 \
  --output-dir runs/surface_d3_smoke
```

Resume a longer run from a checkpoint:

```bash
python scripts/train_cascade.py \
  --config configs/cascade/bb72.yaml \
  --total-steps 80000 \
  --output-dir runs/bb72_resumed \
  --resume-checkpoint runs/bb72/checkpoint_40000.pt
```

Evaluate a checkpoint:

```bash
python scripts/eval_cascade.py \
  --checkpoint runs/surface_d3_smoke/checkpoint_last.pt \
  --p-values 0.007 \
  --max-shots 1000
```

Compare actual eval outputs against the public paper targets:

```bash
python scripts/compare_cascade_results.py runs/reproduction_smoke/summary.json
```

The comparator reports `missing`, `mismatch`, `inconclusive`, or `match` and
refuses to treat tiny smoke runs as paper-scale evidence. When metric intervals
are available, a `match` also requires the interval upper bound to clear the
target. Surface-code comparison fits the distance-scaling suppression factor
`Lambda` at `p=0.002`, so a single-distance surface smoke run is reported as
`inconclusive` instead of being mistaken for paper-scale evidence.

Fit a power-law exponent and interval estimate from a multi-p eval output:

```bash
python scripts/analyze_cascade_scaling.py \
  runs/bb72_circuit_level_full_round/eval_raw.jsonl \
  --experiment bb72_circuit_level_full_round \
  --code bb72
```

BB code-capacity smoke training:

```bash
python scripts/train_cascade.py \
  --config configs/cascade/bb72.yaml \
  --total-steps 200 \
  --batch-size 64 \
  --output-dir runs/bb72_smoke
```

BB circuit-level smoke training:

```bash
python scripts/train_cascade.py \
  --config configs/cascade/bb72_circuit_level.yaml \
  --total-steps 120 \
  --batch-size 32 \
  --bootstrap-steps 4 \
  --anneal-steps 4 \
  --output-dir runs/bb72_circuit_level_smoke \
  --adamw-fallback
```

For very short smoke runs, scheduler overrides are useful because the paper-scale
defaults use a 1000-step warmup and 50000-step cosine decay:

When `--total-steps` overrides a paper-scale config and `--bootstrap-steps` /
`--anneal-steps` are omitted, the training CLI scales the paper curriculum stage
ratios to the shorter run. Explicit curriculum flags still take precedence.

```bash
python scripts/train_cascade.py \
  --config configs/cascade/bb72_circuit_level_full_round_smoke.yaml \
  --total-steps 240 \
  --batch-size 16 \
  --bootstrap-p 0.0001 \
  --target-p 0.001 \
  --bootstrap-steps 4 \
  --anneal-steps 4 \
  --warmup-steps 20 \
  --cosine-steps 240 \
  --bb-readout-scatter learned \
  --output-dir runs/bb72_full_round_smoke \
  --adamw-fallback
```

Paper-scale runs use batch size 3328, 80000 training steps, EMA weights, and GPU mixed
precision. The largest reported models require H100-scale compute; this repo keeps smoke
configs small enough to run locally.

Run the local reproduction smoke suite:

```bash
python scripts/run_cascade_experiments.py --output-root runs/reproduction_smoke --device cpu
```

Add tiny BB144/BB288 rows at the public target p-grid for comparator plumbing:

```bash
python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_target_rows \
  --device cpu \
  --max-shots 16 \
  --include-paper-target-smoke
```

Add full-round BB144/BB288 circuit-level smoke rows too:

```bash
python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_circuit_target_rows \
  --device cpu \
  --max-shots 4 \
  --include-paper-target-smoke \
  --include-paper-target-circuit-smoke
```

Add a rotated surface-code `memory_x` smoke row so both surface memory bases are
covered:

```bash
python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_surface_memory_x \
  --device cpu \
  --max-shots 4 \
  --include-surface-memory-x-smoke
```

Add tiny surface d=7/11/15/19 rows at the public `p=0.002` Lambda p-grid:

```bash
python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_surface_lambda \
  --device cpu \
  --max-shots 4 \
  --include-surface-lambda-smoke
```

Add short learned d3/d5 surface rows at the same Lambda p-grid:

```bash
python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_surface_learned_scaling \
  --device cpu \
  --max-shots 4096 \
  --include-surface-learned-scaling-smoke \
  --experiment surface_d3_learned_scaling \
  --experiment surface_d5_learned_scaling
```

Add the BB72 `R=d=6` full-round circuit-level smoke row:

```bash
python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_full_round_smoke \
  --device cpu \
  --max-shots 256 \
  --include-bb72-full-round-smoke
```

Add the longer BB72 `R=d=6` Muon+Lion learned-readout smoke row:

```bash
python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_bb72_muon_lion \
  --device cpu \
  --max-shots 2048 \
  --include-bb72-muon-lion-smoke \
  --experiment bb72_circuit_level_full_round_muon_lion
```

Paper-scale reference configs live under `configs/cascade/paper/`. They encode
80k-step, batch-3328 runs, paper-target p-grids, MuP-compatible scaling, and
metadata about the public figure target and reported hardware. They also include
surface d=15 data-level depolarizing scaling-study configs at `p=13%`. These configs
are intended for H100/H200-class runs, not local smoke testing:

```bash
python scripts/train_cascade.py \
  --config configs/cascade/paper/bb144_gross_circuit_level_l14_h512.yaml
```

The current evidence and paper comparison are tracked in
`docs/decoders/reproduction_status.md`.

For a fresh GitHub clone, cluster setup, and a continuation prompt for Windsurf
or another coding agent, see `docs/CLUSTER_WINDSURF_HANDOFF.md`.

The implementation is released under the MIT license; see `LICENSE`.
