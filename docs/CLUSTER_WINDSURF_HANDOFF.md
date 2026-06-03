# Cluster And Windsurf Handoff

This document is the continuation brief for a fresh GitHub clone, a cluster
checkout, or another coding agent. The active objective is still open:

> Build a faithful Cascade decoder reproduction, using the same public tools,
> software stack, and algorithmic behavior described in Gu et al., "Scalable
> Neural Decoders for Practical Fault-Tolerant Quantum Computation"
> (arXiv:2604.08358), then train/evaluate until the measured results can be
> compared against the public paper targets.

The current repository is a standalone `cascade` package. The
`qldpc_bench.decoders.cascade` path is a compatibility shim only.

## What To Commit

Commit these paths:

```text
.gitignore
LICENSE
README.md
pyproject.toml
cascade/
configs/
docs/
scripts/
src/
tests/
```

Do not commit local experiment artifacts:

```text
.venv/
runs/
outputs/
artifacts/
wandb/
*.pt
*.pth
*.ckpt
*.onnx
slurm-*.out
slurm-*.err
```

If a run result is important, copy the high-level conclusion into
`docs/decoders/reproduction_status.md` and keep the raw checkpoint/log bundle in
cluster scratch storage or a separate release artifact.

## Fresh Clone Setup

CPU/dev setup:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
pip install -e ".[dev]"
pytest
python -m compileall -q cascade src scripts
```

Linux GPU setup with optional Triton import support:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
pip install -e ".[dev,gpu]"
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
PY
pytest
```

If the cluster provides PyTorch through a module, load that module first and
then install this repo editable without replacing the cluster CUDA build unless
the site documentation says to.

## Import Verification

Run this after every fresh clone or packaging change:

```bash
python - <<'PY'
import cascade
import qldpc_bench.decoders.cascade as bench
from qldpc_bench.decoders.cascade.config import CascadeModelConfig

print(cascade.__file__)
print(cascade.CascadeNet is bench.CascadeNet)
print(CascadeModelConfig.__module__)
PY
```

Expected shape of the output:

```text
.../cascade/__init__.py
True
cascade.config
```

## Current Reproduction Status

The implementation is runnable end to end, but it has not reproduced the paper
numbers yet. The latest full local verification before this handoff was:

```text
82 passed
python -m compileall -q cascade src scripts
```

Important current evidence is recorded in
`docs/decoders/reproduction_status.md`. In short:

- A 2000-step CPU surface d=3 run beats the no-flip baseline at `p=0.002` and
  `p=0.007` when evaluating the raw checkpoint.
- Very short EMA runs lag badly because EMA decay is `0.9998`; use `--no-ema`
  for short diagnostics, but use EMA for true paper-scale runs.
- Short learned d=3/d=5 surface scaling beats no-flip but fails the paper
  distance trend. The current fitted Lambda is far below the public
  `Lambda ~= 8.4` target.
- BB72 full-round circuit-level Muon+Lion smoke runs execute and beat no-flip
  in places, but they are still many orders of magnitude from the BB144/BB288
  public targets.
- BB circuit-level circuits use the auditable public Bravyi 7-CNOT-round
  schedule fallback. The private author circuit schedule and trained weights
  are not public.

## CPU Smoke Commands

Run the default smoke suite:

```bash
python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_smoke \
  --device cpu \
  --max-shots 8
```

Run comparator plumbing at the paper target p-grid:

```bash
python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_target_rows \
  --device cpu \
  --max-shots 8 \
  --include-paper-target-smoke \
  --include-paper-target-circuit-smoke \
  --include-bb72-full-round-smoke

python scripts/compare_cascade_results.py \
  runs/reproduction_target_rows/summary.json \
  --output runs/reproduction_target_rows/paper_compare.json
```

Run the learned surface d=3/d=5 Lambda diagnostic:

```bash
python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_surface_learned_scaling \
  --device cpu \
  --max-shots 4096 \
  --include-surface-learned-scaling-smoke \
  --experiment surface_d3_learned_scaling \
  --experiment surface_d5_learned_scaling
```

## Cluster Run Pattern

Use scratch for output. Example:

```bash
export CASCADE_RUN_ROOT="${SCRATCH:-$PWD/runs}/cascade"
mkdir -p "$CASCADE_RUN_ROOT"
```

Surface scaling diagnostic:

```bash
python scripts/run_cascade_experiments.py \
  --output-root "$CASCADE_RUN_ROOT/surface_scaling" \
  --device cuda \
  --max-shots 4096 \
  --include-surface-learned-scaling-smoke \
  --experiment surface_d3_learned_scaling \
  --experiment surface_d5_learned_scaling
```

BB72 full-round Muon+Lion diagnostic:

```bash
python scripts/run_cascade_experiments.py \
  --output-root "$CASCADE_RUN_ROOT/bb72_muon_lion" \
  --device cuda \
  --max-shots 2048 \
  --include-bb72-muon-lion-smoke \
  --experiment bb72_circuit_level_full_round_muon_lion
```

Paper reference configs live in `configs/cascade/paper/`. They encode
80k-step, batch-3328 runs, paper-facing model widths/depths, MuP-compatible
scaling metadata, and public target p-grids. These are intended for H100/H200
class jobs, not local smoke tests.

Example BB144 paper-scale launch:

```bash
python scripts/train_cascade.py \
  --config configs/cascade/paper/bb144_gross_circuit_level_l14_h512.yaml \
  --output-dir "$CASCADE_RUN_ROOT/paper_bb144_gross_l14_h512" \
  --device cuda
```

Example surface d=15 paper-scale launch:

```bash
python scripts/train_cascade.py \
  --config configs/cascade/paper/surface_rotated_d15_l15_h128.yaml \
  --output-dir "$CASCADE_RUN_ROOT/paper_surface_d15_l15_h128" \
  --device cuda
```

Evaluate a trained checkpoint:

```bash
python scripts/eval_cascade.py \
  --checkpoint "$CASCADE_RUN_ROOT/paper_bb144_gross_l14_h512/checkpoint_last.pt" \
  --p-values 0.001 \
  --max-shots 1000000 \
  --max-errors 10000 \
  --batch-size 4096 \
  --output-path "$CASCADE_RUN_ROOT/paper_bb144_gross_l14_h512/eval.jsonl" \
  --device cuda
```

Compare measured rows against public targets:

```bash
python scripts/compare_cascade_results.py \
  "$CASCADE_RUN_ROOT/paper_bb144_gross_l14_h512/eval.jsonl" \
  --output "$CASCADE_RUN_ROOT/paper_bb144_gross_l14_h512/paper_compare.json"
```

## Multi-GPU Sweep Orchestration

The reproduction needs many independent runs (surface distance sweep for the
Lambda fit; several BB code sizes). Each run fits on one GPU, so the most
efficient use of the 8x A100 node is one job per GPU in parallel.
`scripts/run_cascade_sweep.py` (backed by `cascade/sweep.py`) distributes jobs
across GPUs with a slot queue, pins each via `CUDA_VISIBLE_DEVICES`, chains
train -> eval -> optional baseline compare, captures per-job logs, keeps going
if a job fails, and writes `sweep_summary.json`.

Preview the plan without launching anything (recommended first):

```bash
python scripts/run_cascade_sweep.py \
  --config-glob 'configs/cascade/paper/surface_rotated_d*_l*_h128.yaml' \
  --gpus 0,1,2,3 --eval-p-values 0.002 --compare-baseline --dry-run
```

Launch the surface Lambda distance sweep (one run per GPU, EMA eval, MWPM
head-to-head per distance):

```bash
python scripts/run_cascade_sweep.py \
  --config-glob 'configs/cascade/paper/surface_rotated_d*_l*_h128.yaml' \
  --gpus 0,1,2,3 \
  --output-root "$CASCADE_RUN_ROOT/surface_lambda_sweep" \
  --eval-p-values 0.002 --max-shots 100000000 \
  --compare-baseline
```

Launch the BB circuit-level sweep across code sizes (BP-OSD head-to-head):

```bash
python scripts/run_cascade_sweep.py \
  --configs \
    configs/cascade/paper/bb72_circuit_level_l6_h512.yaml \
    configs/cascade/paper/bb144_gross_circuit_level_l14_h512.yaml \
    configs/cascade/paper/bb288_double_gross_circuit_level_l18_h512.yaml \
  --gpus 0,1,2 \
  --output-root "$CASCADE_RUN_ROOT/bb_circuit_sweep" \
  --max-shots 100000000 --compare-baseline
```

Notes:

- `--jobs-per-gpu N` packs N runs onto each GPU when models are small enough.
- Extra training flags pass through with `=` syntax to protect leading dashes,
  e.g. `--extra-train-arg=--adamw-fallback`.
- Per-config `eval.p_values` from the YAML are used unless `--eval-p-values`
  overrides them; `--no-ema` is for short diagnostics only.

## Unattended Long Run (8x A100, surface Lambda ladder + BB)

`configs/cascade/longrun/*.yaml` are the configs used for the multi-hour
unattended reproduction run on this node. They are paper-recipe (80k steps,
bf16, L=d, MuP) with `torch_compile: false` (robustness) and per-distance batch
sizes tuned to fit 80GB (measured peak memory, not the d^2 estimate):

| config | batch | measured peak | ~80k-step ETA |
| --- | --- | --- | --- |
| surface d3/d5/d7 | 3328 | 2 / 8 / 23 GB | 1.2 / 2.5 / 8 h |
| surface d9 | 3328 | 55 GB | ~19 h |
| surface d11 | 1664 | 55 GB | ~20 h |
| surface d13 | 768 | ~48 GB | ~17 h |
| surface d15 | 512 | ~54 GB | ~19 h |
| bb72 (L6,H512) | 1024 | 48 GB | ~2 days |
| bb144 / bb288 | 128 / 32 | fits | queued, very slow |

BB H=512 at paper batch 3328 **OOMs on 80GB** (needs H200/141GB); the long-run
BB configs use small batches (documented deviation) and bb144/bb288 are queued
behind the surface ladder.

Launch (detached so it survives logout; `expandable_segments` cuts fragmentation
OOM risk):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup \
  .venv/bin/python scripts/run_cascade_sweep.py \
  --configs \
    configs/cascade/longrun/surface_d3_l3_h128.yaml \
    configs/cascade/longrun/surface_d5_l5_h128.yaml \
    configs/cascade/longrun/surface_d7_l7_h128.yaml \
    configs/cascade/longrun/surface_d9_l9_h128.yaml \
    configs/cascade/longrun/surface_d11_l11_h128.yaml \
    configs/cascade/longrun/surface_d13_l13_h128.yaml \
    configs/cascade/longrun/surface_d15_l15_h128.yaml \
    configs/cascade/longrun/bb72_circuit_level_l6_h512.yaml \
    configs/cascade/longrun/bb144_gross_circuit_level_l14_h512.yaml \
    configs/cascade/longrun/bb288_double_gross_circuit_level_l18_h512.yaml \
  --gpus 0,1,2,3,4,5,6,7 --output-root runs/longrun > runs/longrun/sweep.out 2>&1 &
```

Monitor at any time (steps, shots/s, eval/checkpoint status, GPUs):

```bash
bash scripts/longrun_status.sh
```

When the surface ladder has >=4 distances evaluated, fit Lambda (target >= 8.4
at p=0.002) and compare against the public target:

```bash
.venv/bin/python scripts/compare_cascade_results.py \
  runs/longrun/surface_*/eval.jsonl \
  --output runs/longrun/surface_lambda_compare.json
```

Head-to-head vs MWPM on a finished surface checkpoint (same sampled shots):

```bash
.venv/bin/python scripts/compare_decoders.py \
  --checkpoint runs/longrun/surface_d9_l9_h128/checkpoint_last.pt \
  --device cuda --output runs/longrun/surface_d9_compare.jsonl
```

Per-run periodic checkpoints land every 2000 steps (`checkpoint_<step>.pt`), so
runs that have not finished training can still be evaluated/resumed. Resume a
run with `scripts/train_cascade.py --resume-checkpoint <path>`.

## Known Deviations And Risks

- No author checkpoint weights or full author implementation are public.
- BB circuit-level mode uses a public Bravyi schedule fallback, not private
  Cascade author circuits.
- The strict `model.bb_conv_backend: triton` path intentionally fails until a
  validated custom Cascade BB kernel is registered. `triton_auto` records the
  backend choice and falls back to PyTorch when needed.
- The comparator rejects tiny or statistically weak runs as paper evidence.
  Treat smoke runs as plumbing and regression tests only.
- Short-run EMA can look worse than raw checkpoints because the paper EMA decay
  is tuned for long 80k-step training.

## Windsurf Continuation Prompt

Use this prompt when handing the repository to Windsurf or another coding
agent:

```text
You are continuing a Cascade decoder reproduction for Gu et al.,
"Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation"
(arXiv:2604.08358).

Keep `cascade` as the canonical standalone package. Keep
`qldpc_bench.decoders.cascade` as a compatibility shim only. Do not hard-code
paper results. Every claimed improvement must be measured with eval JSONL/CSV
outputs, no-flip baselines, confidence/reliability diagnostics, and
`scripts/compare_cascade_results.py`.

First run:
  pip install -e ".[dev]"
  pytest
  python -m compileall -q cascade src scripts
  python - <<'PY'
  import cascade
  import qldpc_bench.decoders.cascade as bench
  from qldpc_bench.decoders.cascade.config import CascadeModelConfig
  print(cascade.CascadeNet is bench.CascadeNet)
  print(CascadeModelConfig.__module__)
  PY

Current status is in docs/decoders/reproduction_status.md. The repo is runnable
but has not reproduced the public paper targets yet. Continue by scaling real
training on GPU, preserving provenance and comparator outputs.

Recommended next loop:
1. Run longer learned surface d=3/d=5/d=7 scaling at p=0.002 on GPU and check
   fitted Lambda. If Lambda is still below target, inspect readout/support
   tensorization, training curriculum, and model capacity before scaling
   further.
2. Run paper surface d=7/d=11/d=15/d=19 reference configs with EMA and compare
   against Lambda ~= 8.4.
3. Run BB72, then BB144/BB288 circuit-level Muon+Lion paper configs. Compare
   P_L/cycle at the public target p-grid.
4. If BB remains far from target, audit the circuit-level schedule, logical
   label generation, check-to-data readout scatter, MuP width scaling, and
   optimizer grouping.
5. Only replace the public Bravyi BB circuit fallback if an auditable
   author-equivalent schedule becomes available.
6. Validate any Triton kernel against the PyTorch reference before enabling
   strict `model.bb_conv_backend: triton`.
```

## GitHub Push Commands

After creating the empty GitHub repository:

```bash
git status --short
git add .gitignore LICENSE README.md pyproject.toml cascade configs docs scripts src tests
git commit -m "Add Cascade decoder reproduction package"
git branch -M main
git remote add origin git@github.com:<you>/<repo>.git
git push -u origin main
```

If the remote already exists, replace the `git remote add` line with:

```bash
git remote set-url origin git@github.com:<you>/<repo>.git
```
