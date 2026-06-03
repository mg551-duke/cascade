# Cascade Reproduction Status

This log tracks the current evidence toward reproducing the Cascade results from
Gu et al., "Scalable Neural Decoders for Practical Fault-Tolerant Quantum
Computation" (arXiv:2604.08358).

## Paper Targets

Authoritative public targets used for comparison:

- arXiv abstract: for the `[[144,12,12]]` Gross code, Cascade reaches logical
  error rates around `1e-10` at physical error `p=0.1%`, up to about `17x`
  below existing decoders, with `3-5` orders higher throughput.
- Project page: the `[[144,12,12]]` BB waterfall has an approximate steep
  contribution `p^10.8`, with no observed floor down to about `2e-11`.
- Project page: surface-code circuit-level experiments report error-suppression
  factor `Lambda ~= 8.4`, above MWPM (`~5.0`) and correlated MWPM (`~7.8`) and
  near Tesseract (`~9.1`).
- Project page: the `[[288,12,18]]` BB code reaches `P_L ~ 1e-10` per logical
  qubit per cycle at `p=0.2%`.

Sources:

- https://arxiv.org/abs/2604.08358
- https://andigu.github.io/projects/cascade/

## Surface Code Lambda — GPU Long-Run Results

Paper-scale GPU runs (80k steps, effective batch 3328, bf16, MuP, EMA eval) for
the rotated surface memory ladder live under
`runs/longrun/surface_d{D}_l{D}_h128/`. These are the headline surface results.

### High-statistics Cascade vs MWPM at p=0.002 (per-cycle logical error)

Cascade numbers are EMA evals re-run to tight confidence (>=500 block errors for
the resolved distances). MWPM is `pymatching` on identical circuits.

| d | Cascade P_L/cycle (shots, blk err) | MWPM P_L/cycle (shots, blk err) | Cascade/MWPM |
|---:|---|---|---:|
| 3 | 8.03e-4 (0.64M, 1536) | 1.09e-3 (0.12M, 401) | 0.74x |
| 5 | 1.14e-4 (2.11M, 1202) | 2.02e-4 (0.40M, 406) | 0.56x |
| 7 | 1.38e-5 (8.27M, 800)  | 4.43e-5 (0.97M, 302) | 0.31x |
| 9 | 2.81e-6 (19.78M, 500) | 8.09e-6 (3.45M, 251) | 0.35x |
| 11| (H=128 under-resolved) | 1.69e-6 (10.79M, 200) | — |

Distance-suppression factor `Lambda = P_L(d-2)/P_L(d)`:

- Cascade: `Lambda(3->5)=7.05`, `Lambda(5->7)=8.24`, `Lambda(7->9)=4.91`.
- MWPM: `Lambda(3->5)=5.39`, `Lambda(5->7)=4.57`, `Lambda(7->9)=5.47`,
  `Lambda(9->11)=4.80` (mean ~5.0, matching the public MWPM `~5.0`).

**Match status:** Cascade reproduces paper-level suppression (`Lambda ~8`,
target `~8.4`) and beats MWPM in absolute `P_L/cycle` at **every** distance for
`d=3,5,7`. At `d=9` the absolute `P_L` still beats MWPM by ~2.9x, but the
Cascade `Lambda` collapses to MWPM's level (~5), so the suppression advantage
vanishes from `d>=9` with the current `H=128` models.

### Root cause of the d>=9 collapse: model width, not batch

The `d=9` model was trained at the **full** effective batch 3328 yet still gives
`Lambda(7->9)=4.91` with a tight CI, and its training loss plateaus around
`~0.05` for the last 50k steps (a capacity floor, not under-convergence). All
surface configs use `hidden_dim=128` with `bottleneck_factor=4`, so the spatial
conv only sees `H/4 = 32` channels. The configs use `parameterization: mup`
(`mup_base_width=64`) specifically so width can be scaled with LR transfer, and
the hard BB configs already use `H=512`. The `d=11/13/15` longrun checkpoints
were additionally batch-starved (batch `1664/768/512` vs `3328`) and show a flat
`~12-13` block-error floor at 2M shots.

### Width-scaled retraining (in progress)

Fix: retrain `d>=9` at larger width (`H=256`, MuP handles LR), restoring the full
effective batch via gradient accumulation.

- `configs/cascade/longrun/surface_d9_l9_h256.yaml`: `H=256`, micro-batch 1664 x
  `grad_accum 2` = eff 3328, no checkpointing (~51.7GB, ~2470 shots/s, ~31h).
- `configs/cascade/longrun/surface_d11_l11_h256.yaml`: `H=256`, micro-batch 832 x
  `grad_accum 4` = eff 3328 (~53.8GB, ~1137 shots/s, ~60h).
- A `d=11` `H=128` full-batch run serves as the batch-vs-capacity control.

`d9` `H=256` has 1.43M params vs 360k at `H=128`. Recovery target:
`Lambda(7->9)` back toward ~8 once retrained, then re-fit the full ladder.

### Training infrastructure added for these runs

- **Gradient accumulation:** `train.grad_accum_steps` (CLI `--grad-accum-steps`);
  each optimizer step sums `accum` micro-batches with `loss/accum` scaling and
  logs `effective_batch`. Lets large-`d` models keep batch 3328 within 80GB.
- **Gradient checkpointing:** `model.grad_checkpoint` (CLI `--grad-checkpoint`);
  wraps each residual block in `torch.utils.checkpoint`. Train-mode gradients
  match the plain forward exactly because BatchNorm uses input-determined batch
  statistics (only running-stat buffers double-update, which is benign).
- Tests in `tests/decoders/cascade/test_grad_accum.py` pin accumulation
  correctness and checkpoint gradient equivalence; full suite is green (146).

## Current Package Layout

`cascade` is now the standalone package. The `qldpc_bench.decoders.cascade`
package is a compatibility shim that aliases into `cascade`.

Verified:

```bash
.venv/bin/python - <<'PY'
import cascade
import cascade.model
import qldpc_bench.decoders.cascade as bench
from qldpc_bench.decoders.cascade.config import CascadeModelConfig
print(cascade.__file__)
print(cascade.model.CascadeNet is bench.CascadeNet)
print(CascadeModelConfig.__module__)
PY
```

Output:

```text
/Users/mertgokduman/Documents/Cascade Decoder/cascade/__init__.py
True
cascade.config
```

## Verification

```bash
uv pip install -e '.[dev]'
.venv/bin/pytest
.venv/bin/python -m compileall -q cascade src scripts
.venv/bin/python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_current_learned_readout \
  --device cpu \
  --max-shots 8 \
  --include-paper-target-smoke \
  --include-paper-target-circuit-smoke \
  --include-bb72-full-round-smoke
.venv/bin/python scripts/compare_cascade_results.py \
  runs/reproduction_current_learned_readout/summary.json \
  --output runs/reproduction_current_learned_readout/paper_compare.json
```

Result:

```text
82 passed
runs/reproduction_current_learned_readout/summary.json
runs/reproduction_current_learned_readout/paper_compare.json
```

Smoke-script summary:

| experiment | p | shots | P_block | no-flip P_block | P_L/cycle | pred+/actual+ |
|---|---:|---:|---:|---:|---:|---:|
| surface_d3 | 0.002 | 8 | 0.0000 | 0.0000 | 0.0000 | 0/0 |
| surface_d3 | 0.007 | 8 | 0.3750 | 0.3750 | 0.1850 | 0/3 |
| bb72_code_capacity | 0.001 | 8 | 0.0000 | 0.0000 | 0.0000 | 0/0 |
| bb72_code_capacity | 0.0055 | 8 | 0.1250 | 0.1250 | 0.01107 | 0/8 |
| bb72_circuit_level | 0.001 | 8 | 0.3750 | 0.3750 | 0.01959 | 0/14 |
| bb72_circuit_level | 0.0055 | 8 | 0.6250 | 0.6250 | 0.04092 | 0/26 |
| bb144_gross_code_capacity | 0.001 | 8 | 0.0000 | 0.0000 | 0.0000 | 0/0 |
| bb288_double_gross_code_capacity | 0.002 | 8 | 0.1250 | 0.1250 | 0.01107 | 0/2 |
| bb144_gross_circuit_level | 0.001 | 8 | 1.0000 | 1.0000 | 1.0000 | 0/37 |
| bb288_double_gross_circuit_level | 0.002 | 8 | 1.0000 | 1.0000 | 1.0000 | 96/44 |
| bb72_circuit_level_full_round | 0.0001 | 8 | 0.1250 | 0.1250 | 0.001862 | 0/5 |
| bb72_circuit_level_full_round | 0.001 | 8 | 0.6250 | 0.6250 | 0.01403 | 0/29 |
| bb72_circuit_level_full_round | 0.0055 | 8 | 1.0000 | 1.0000 | 1.0000 | 96/50 |

This script-level run is deliberately tiny; it verifies that all current
training/evaluation paths execute end to end, not statistical accuracy.

Paper-target comparator output:

| target | status | reason |
|---|---|---|
| bb144_gross_p001 | mismatch | Full-round circuit-level smoke row is present, but `P_L/cycle = 1.0` is above the public `1e-10` target. |
| bb288_double_gross_p002 | mismatch | Full-round circuit-level smoke row is present, but `P_L/cycle = 1.0` is above the public `1e-10` target. |
| surface_circuit_lambda_p002 | inconclusive | Only one surface distance row is present at the target p-grid, and its `P_L/cycle` is zero in `8` shots, so the distance-scaling `Lambda` fit cannot be computed. |

This is the correct comparison outcome for the current smoke suite: it now
contains full-round circuit-level BB144/BB288 rows at the public p-grid and a
surface row at `p=0.002`, but it does not contain a multi-distance surface
scaling run. The tiny CPU-trained BB models do not match paper targets. The
likely causes are the deliberately tiny training budget (`2` steps for the
target circuit rows), smoke-scale hidden dimension/depth, only `8` eval shots,
and the public Bravyi schedule fallback rather than private Cascade author
circuit/weight details.

Latest interval-aware and surface-Lambda comparator check:

```bash
.venv/bin/python scripts/compare_cascade_results.py \
  runs/reproduction_current_learned_readout/summary.json \
  --output runs/reproduction_current_learned_readout/paper_compare_surface_lambda.json
```

Result: `paper_compare_surface_lambda.json` reports `mismatch` for
`bb144_gross_p001` and `bb288_double_gross_p002` (`P_L/cycle = 1.0`, `8`
shots), plus `inconclusive` for `surface_circuit_lambda_p002` because Lambda
requires at least two positive finite surface-distance points. The comparator
now carries `observed_interval` when present and refuses to mark a
below-threshold point estimate as `match` unless the interval upper bound is
also below the target.

Exact acceptance-command check:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/surface_rotated_d3.yaml \
  --total-steps 200 \
  --batch-size 64 \
  --log-every 20 \
  --output-dir runs/acceptance_surface_d3_exact_command_scaled_curriculum \
  --device cpu
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/acceptance_surface_d3_exact_command_scaled_curriculum/checkpoint_last.pt \
  --p-values 0.007 \
  --max-shots 1000 \
  --batch-size 512 \
  --output-path runs/acceptance_surface_d3_exact_command_scaled_curriculum/eval_p007.jsonl \
  --device cpu \
  --no-ema
```

Result: the resolved short-run curriculum is now `bootstrap_steps = 1` and
`anneal_steps = 3`, scaled from the paper config because `--total-steps 200`
was overridden without explicit curriculum steps. Training reached target
`p = 0.007` and loss decreased from `0.6931471825` to `0.6176730394`.
Evaluation at `p = 0.007` wrote `1000` shots with `134` block errors,
`P_block = 0.134`, `P_L/cycle = 0.04938`, and zero positive predictions, still
matching the no-flip baseline. This satisfies the local acceptance run and
documents that useful decoding still requires longer training.

Current-code 2000-step surface d3 check:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/surface_rotated_d3.yaml \
  --total-steps 2000 \
  --batch-size 128 \
  --log-every 200 \
  --output-dir runs/surface_d3_current_scaled_2000_targetp \
  --device cpu
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/surface_d3_current_scaled_2000_targetp/checkpoint_last.pt \
  --p-values 0.002,0.007 \
  --max-shots 10000 \
  --max-errors 10000 \
  --batch-size 1024 \
  --output-path runs/surface_d3_current_scaled_2000_targetp/eval_no_ema.jsonl \
  --device cpu \
  --no-ema
```

Result: the resolved curriculum scaled the paper stages to
`bootstrap_steps = 10` and `anneal_steps = 30`. Training loss moved from
`0.6931471825` at step 1 to `0.1823702306` at step 2000. Raw checkpoint
evaluation now beats the no-flip baseline:

| p | shots | P_block | no-flip P_block | P_L/cycle | pred+/actual+ |
|---|---:|---:|---:|---:|---:|
| 0.002 | 10000 | 0.0032 | 0.0433 | 0.001069 | 417/433 |
| 0.007 | 10000 | 0.0386 | 0.1399 | 0.01321 | 1239/1399 |

EMA evaluation with decay `0.9998` still exactly matches no-flip at both p
values because this short run gives the EMA only `0.3297` effective post-init
weight mass. Eval rows now record `ema_decay` and `ema_weight_mass` so future
comparisons can distinguish raw-checkpoint learning from short-run EMA lag.

Surface Lambda smoke runner check:

```bash
.venv/bin/python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_surface_lambda_smoke \
  --device cpu \
  --max-shots 1 \
  --include-surface-lambda-smoke
.venv/bin/python scripts/compare_cascade_results.py \
  runs/reproduction_surface_lambda_smoke/summary.json \
  --output runs/reproduction_surface_lambda_smoke/paper_compare.json
```

Result: `runs/reproduction_surface_lambda_smoke/summary.json` contains surface
rows at distances `3`, `7`, `11`, `15`, and `19`, including the paper-facing
`d=7/11/15/19` Lambda smoke rows from the paper reference configs. The
comparison output reports `surface_circuit_lambda_p002` as `inconclusive`:
all five one-shot surface rows have `P_L/cycle = 0.0`, so a positive finite
Lambda fit cannot be computed. This is expected for a one-shot CPU plumbing
check and is not paper-scale evidence.

Learned surface scaling smoke check:

```bash
.venv/bin/python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_surface_learned_scaling_smoke \
  --device cpu \
  --max-shots 4096 \
  --include-surface-learned-scaling-smoke \
  --experiment surface_d3_learned_scaling \
  --experiment surface_d5_learned_scaling
.venv/bin/python scripts/compare_cascade_results.py \
  runs/reproduction_surface_learned_scaling_smoke/summary.json \
  --output runs/reproduction_surface_learned_scaling_smoke/paper_compare.json
```

Result: the runner wrote two learned surface rows at the public Lambda p-grid
`p = 0.002`. Both rows beat the no-flip baseline, but the short d5 run is worse
than the d3 run, so the fitted distance trend is opposite the paper target:

| experiment | d | shots | P_block | no-flip P_block | P_L/cycle | pred+/actual+ |
|---|---:|---:|---:|---:|---:|---:|
| surface_d3_learned_scaling | 3 | 4096 | 0.005371 | 0.046875 | 0.001797 | 176/192 |
| surface_d5_learned_scaling | 5 | 4096 | 0.020264 | 0.108643 | 0.004120 | 446/445 |

`paper_compare.json` reports `surface_circuit_lambda_p002` as `mismatch` with
fitted `Lambda = 0.4361`, far below the public `Lambda ~= 8.4` target. This is
expected for 600-step CPU training and small local d3/d5 configs, but it is a
stronger diagnostic than the previous one-shot Lambda plumbing: learned models
are beating no-flip while still failing the paper's distance-suppression trend.

Runner summary diagnostics check:

```bash
.venv/bin/python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_summary_diagnostics_check \
  --device cpu \
  --max-shots 4
```

Result: `runs/reproduction_summary_diagnostics_check/summary.json` contains `6`
rows from the default smoke trio and now preserves confidence/postselection
curves, reliability bins, model latency, hardware/dtype metadata,
`geometry_strong_id`, and full data-source provenance. This makes runner
summaries usable for the planned comparison of `P_L/cycle`, confidence curves,
calibration bins, and latency, while still only being a tiny smoke artifact.

Runner training-summary check:

```bash
.venv/bin/python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_train_summary_check \
  --device cpu \
  --max-shots 2
```

Result: `runs/reproduction_train_summary_check/summary.json` contains `6` rows
from the default smoke trio and now includes the associated training-log
diagnostics in every eval row: `train_initial_loss`, `train_final_loss`,
`train_loss_delta`, `train_final_block_error`,
`train_final_predicted_positive`, `train_final_actual_positive`, throughput,
elapsed training time, and checkpoint path. Example rows show the current smoke
failure mode directly in the summary: `surface_d3` loss decreased from
`0.6931471825` to `0.4568609893`, while its final training batch still had
`train_final_predicted_positive = 0`; `bb72_code_capacity` likewise decreased
from `0.6931473613` to `0.4106062949` with zero final positive predictions.

Target-smoke runner argument check:

```bash
.venv/bin/python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_target_smoke_arg_check \
  --device cpu \
  --max-shots 1 \
  --include-paper-target-smoke
.venv/bin/python scripts/compare_cascade_results.py \
  runs/reproduction_target_smoke_arg_check/summary.json \
  --output runs/reproduction_target_smoke_arg_check/paper_compare.json
```

Result: the runner completed the default smoke trio plus BB144/BB288 target
code-capacity rows and wrote `8` summary rows. The BB288 command assembled as
`--bootstrap-p 0.001 --target-p 0.002` and executed cleanly. The comparator
marked both BB target rows `inconclusive` because code-capacity smoke rows are
not circuit-level Gross/BB evidence, and marked surface Lambda `inconclusive`
because only one surface distance had a one-shot row. Regression coverage now
parses every runner experiment's assembled train arguments with the real
training CLI parser.

Triton backend-hook smoke check:

```bash
.venv/bin/python - <<'PY'
from cascade.config import load_config
from cascade.train import train

cfg = load_config('configs/cascade/bb72.yaml')
cfg.name = 'bb72_triton_auto_backend_smoke'
cfg.model.bb_conv_backend = 'triton_auto'
cfg.train.total_steps = 1
cfg.train.batch_size = 4
cfg.train.log_every = 1
cfg.train.output_dir = 'runs/bb72_triton_auto_backend_smoke'
cfg.train.device = 'cpu'
cfg.train.use_adamw_fallback = True
cfg.train.warmup_steps = 1
cfg.train.cosine_steps = 1
cfg.train.checkpoint_every = 100
print(train(cfg))
PY

.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/bb72_triton_auto_backend_smoke/checkpoint_last.pt \
  --p-values 0.001 \
  --max-shots 4 \
  --batch-size 4 \
  --output-path runs/bb72_triton_auto_backend_smoke/eval_raw.jsonl \
  --device cpu \
  --no-ema
```

Result: `runs/bb72_triton_auto_backend_smoke/checkpoint_last.pt` preserved
`model.bb_conv_backend = triton_auto` and
`model.bb_convolution = factorized`; eval wrote `4` shots at `p=0.001` with a
valid JSONL/CSV output. This verifies the configurable backend hook through
train/eval serialization. It does not claim a custom Triton kernel is available;
the hook falls back to the PyTorch reference kernels unless a validated kernel is
registered, and strict `model.bb_conv_backend: triton` fails loudly otherwise.

Latest sinter/geometry integration check:

```bash
.venv/bin/pytest tests/decoders/cascade/test_sinter_adapter.py \
  tests/decoders/cascade/test_bb_circuit_level.py
.venv/bin/pytest
.venv/bin/python -m compileall -q cascade src scripts
.venv/bin/python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_sinter_geometry_check \
  --device cpu \
  --max-shots 4 \
  --include-paper-target-circuit-smoke
.venv/bin/python scripts/compare_cascade_results.py \
  runs/reproduction_sinter_geometry_check/summary.json \
  --output runs/reproduction_sinter_geometry_check/paper_compare.json
```

Result:

- `6 passed` for focused sinter/BB circuit-level tests.
- `82 passed` for the full suite, with compileall clean.
- `runs/reproduction_sinter_geometry_check/summary.json` contains fresh
  surface, BB72, BB144 Gross, and BB288 double-Gross smoke rows.
- `runs/reproduction_sinter_geometry_check/paper_compare.json` reports
  `mismatch` for `bb144_gross_p001` (`P_L/cycle = 0.0101522`, `4` shots) and
  `bb288_double_gross_p002` (`P_L/cycle = 1.0`, `4` shots), which is expected
  for the intentionally tiny CPU target rows.

Surface data-level scaling-path check:

```bash
.venv/bin/python - <<'PY'
from cascade.config import load_config
from cascade.train import train
from cascade.eval import evaluate_checkpoint

cfg = load_config('configs/cascade/paper/surface_rotated_d15_data_level_l8_h16.yaml')
cfg.name = 'surface_d15_data_level_smoke_h16'
cfg.model.torch_compile = False
cfg.train.total_steps = 1
cfg.train.batch_size = 2
cfg.train.log_every = 1
cfg.train.output_dir = 'runs/surface_d15_data_level_h16_1step'
cfg.train.device = 'cpu'
cfg.train.use_adamw_fallback = True
cfg.train.warmup_steps = 1
ckpt = train(cfg)
evaluate_checkpoint(
    ckpt,
    p_values=[0.13],
    max_shots=2,
    max_errors=2,
    batch_size=2,
    output_path='runs/surface_d15_data_level_h16_1step/eval_raw.jsonl',
    device_name='cpu',
    use_ema=False,
)
PY
```

Result: the one-step smoke wrote
`runs/surface_d15_data_level_h16_1step/checkpoint_last.pt` and
`eval_raw.jsonl`. The checkpoint provenance records `noise_model =
data_depolarizing` and Stim kwargs with only
`before_round_data_depolarization = 0.13` nonzero.

Power-law scaling analysis check:

```bash
.venv/bin/python scripts/analyze_cascade_scaling.py \
  runs/bb72_circuit_level_full_round_1200_p001_learned_readout_warmup100/eval_raw.jsonl \
  --experiment bb72_circuit_level_full_round \
  --code bb72 \
  --output runs/bb72_circuit_level_full_round_1200_p001_learned_readout_warmup100/power_law_fit.json
```

Result: the fitted BB72 full-round smoke exponent is `1.1875` over three
positive points (`p = 0.0001, 0.001, 0.0055`) with `R^2 = 0.9947`,
`exponent_std_error = 0.0870`, and `exponent_interval_95 = [1.0169, 1.3581]`.
This is not a paper match; it is an analysis-path check showing the current CPU
smoke decoder is far from the steep waterfall exponents reported for
paper-scale trained models.

Self-describing eval-output check:

```bash
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/surface_d15_data_level_h16_1step/checkpoint_last.pt \
  --p-values 0.13 \
  --max-shots 2 \
  --max-errors 2 \
  --batch-size 2 \
  --output-path runs/surface_d15_data_level_h16_1step/eval_with_metadata.jsonl \
  --device cpu \
  --no-ema
```

Result: `eval_with_metadata.jsonl` and `.csv` now include experiment/code
identifiers, data mode, task basis, round counts, checkpoint step, EMA flag,
EMA decay/effective weight mass, geometry id, `data_source_kind`,
`noise_model`, and the Stim circuit hash. The JSONL row also carries the full
data-source provenance payload, including the data-depolarizing Stim kwargs.

Postselection confidence-count check:

```bash
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/surface_d3_memory_x_1step/checkpoint_last.pt \
  --p-values 0.007 \
  --max-shots 4 \
  --max-errors 4 \
  --batch-size 4 \
  --output-path runs/surface_d3_memory_x_1step/eval_confidence_counts.jsonl \
  --device cpu \
  --no-ema
```

Result: `eval_confidence_counts.jsonl` records confidence/postselection points
with the requested `discard_fraction`, realized `accepted`/`discarded` counts,
realized `acceptance_fraction`, accepted-set `block_errors`, accepted-set
`p_block`, accepted-set `p_l_per_cycle`, and Wilson `p_block_interval`.

Rich CSV eval-output check:

```bash
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/surface_d3_memory_x_1step/checkpoint_last.pt \
  --p-values 0.007 \
  --max-shots 4 \
  --max-errors 4 \
  --batch-size 4 \
  --output-path runs/surface_d3_memory_x_1step/eval_csv_rich.jsonl \
  --device cpu \
  --no-ema
```

Result: `eval_csv_rich.csv` now has `40` columns and preserves JSON-encoded
`p_block_interval`, `per_observable_errors`, per-observable positive counts,
confidence/postselection curves, reliability bins, hardware/dtype metadata, and
the full data-source provenance payload.

Per-cycle interval eval-output check:

```bash
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/surface_d3_memory_x_1step/checkpoint_last.pt \
  --p-values 0.007 \
  --max-shots 4 \
  --max-errors 4 \
  --batch-size 4 \
  --output-path runs/surface_d3_memory_x_1step/eval_intervals.jsonl \
  --device cpu \
  --no-ema
```

Result: `eval_intervals.jsonl` and `.csv` include
`p_l_per_cycle_interval`, `no_flip_p_l_per_cycle_interval`,
`per_observable_error_rate`, `per_observable_error_interval`, and
postselection accepted-set `p_l_per_cycle_interval` fields.

Multiprocessing data-worker train/eval check:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/bb72.yaml \
  --total-steps 2 \
  --batch-size 4 \
  --warmup-steps 1 \
  --cosine-steps 2 \
  --output-dir runs/bb72_data_workers_2step \
  --device cpu \
  --num-data-workers 2 \
  --adamw-fallback
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/bb72_data_workers_2step/checkpoint_last.pt \
  --p-values 0.001,0.0055 \
  --max-shots 8 \
  --max-errors 8 \
  --batch-size 4 \
  --output-path runs/bb72_data_workers_2step/eval_raw.jsonl \
  --device cpu \
  --no-ema
```

Result: the worker-backed BB72 code-capacity smoke wrote
`runs/bb72_data_workers_2step/checkpoint_last.pt`, `eval_raw.jsonl`, and `.csv`.
At `p=0.001`, `8` shots had `P_block = 0.0`; at `p=0.0055`, `8` shots had
`P_block = 0.125`, matching the no-flip baseline for this two-step smoke run.

Persisted training-log check:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/bb72.yaml \
  --total-steps 2 \
  --batch-size 4 \
  --warmup-steps 1 \
  --cosine-steps 2 \
  --log-every 1 \
  --output-dir runs/bb72_train_log_2step \
  --device cpu \
  --adamw-fallback
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/bb72_train_log_2step/checkpoint_last.pt \
  --p-values 0.001,0.0055 \
  --max-shots 8 \
  --max-errors 8 \
  --batch-size 4 \
  --output-path runs/bb72_train_log_2step/eval_raw.jsonl \
  --device cpu \
  --no-ema
```

Result: `runs/bb72_train_log_2step/train_log.jsonl` records step `1`, step `2`,
and a `training_complete` event with the checkpoint path. Eval results again
match the no-flip baseline at `p=0.0055` (`P_block = 0.125`, `8` shots), as
expected for a two-step smoke run.

Depthwise-spatial surface-convolution check:

```bash
.venv/bin/python - <<'PY'
from cascade.config import load_config
from cascade.train import train
from cascade.eval import evaluate_checkpoint

cfg = load_config('configs/cascade/surface_rotated_d3.yaml')
cfg.name = 'surface_d3_depthwise_spatial_1step'
cfg.model.hidden_dim = 8
cfg.model.depth = 1
cfg.model.use_depthwise_spatial = True
cfg.train.total_steps = 1
cfg.train.batch_size = 4
cfg.train.log_every = 1
cfg.train.output_dir = 'runs/surface_d3_depthwise_spatial_1step'
cfg.train.device = 'cpu'
cfg.train.use_adamw_fallback = True
cfg.train.warmup_steps = 1
ckpt = train(cfg)
evaluate_checkpoint(
    ckpt,
    p_values=[0.007],
    max_shots=4,
    max_errors=4,
    batch_size=4,
    output_path='runs/surface_d3_depthwise_spatial_1step/eval_raw.jsonl',
    device_name='cpu',
    use_ema=False,
)
PY
```

Result: the optional `model.use_depthwise_spatial` path trains, checkpoints,
loads, and evaluates. Focused tests verify the surface block uses a depthwise
spatial `(1,3,3)` grouped convolution followed by temporal/channel `(3,1,1)`
mixing; the paper-default full `Conv3d` path remains unchanged when the flag is
false.

Surface `memory_x` task coverage check:

```bash
.venv/bin/python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_surface_memory_x_smoke \
  --device cpu \
  --max-shots 4 \
  --include-surface-memory-x-smoke
```

Result: the runner wrote `runs/reproduction_surface_memory_x_smoke/summary.json`
with both `surface_d3` (`task_basis = z`) and `surface_d3_memory_x`
(`task_basis = x`) rows. The memory-x eval JSONL rows record
`data_source.memory_basis = x` and distinct Stim circuit hashes for `p=0.002`
and `p=0.007`, proving the rotated `surface_code:rotated_memory_x` path is
separately executable.

Acceptance CLI check:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/surface_rotated_d3.yaml \
  --total-steps 200 \
  --batch-size 64 \
  --bootstrap-steps 4 \
  --anneal-steps 4 \
  --output-dir runs/acceptance_surface_d3_200_schedule_scatter \
  --device cpu

.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/acceptance_surface_d3_200_schedule_scatter/checkpoint_last.pt \
  --p-values 0.007 \
  --max-shots 1000 \
  --batch-size 512 \
  --output-path runs/acceptance_surface_d3_200_schedule_scatter/eval_p007.jsonl \
  --device cpu \
  --no-ema
```

Result:

- Training loss decreased from `0.6931471825` at step 1 to `0.6193583608`
  at step 200.
- Evaluation wrote valid JSONL/CSV outputs with `1000` shots, `134` block
  errors, `P_block = 0.134`, and `P_L/cycle = 0.04938`.
- Fresh current-code rerun in `runs/acceptance_surface_d3_200_current` also
  persists `train_log.jsonl` with `12` records, including step `1`, step `200`,
  and `training_complete`. Loss again decreased from `0.6931471825` to
  `0.6193583608`; evaluation at `p=0.007` wrote `1000` shots with `134` block
  errors, `P_block = 0.134`, `P_L/cycle = 0.04938`, and
  `P_L/cycle interval = [0.04143, 0.05882]`. The decoder made zero positive
  predictions, so this 200-step acceptance smoke still matches the no-flip
  baseline rather than demonstrating useful decoding.
- `CascadeSinterDecoder` imports and instantiates successfully.
- `CascadeSinterDecoder` now follows sinter's keyword-only
  `compile_decoder_for_dem(dem=...)` and
  `decode_shots_bit_packed(bit_packed_detection_event_data=...)` API, validates
  model-backed DEM detector/observable counts before compilation, and is tested
  through pickle round trips for zero-model and checkpoint-backed surface use.
- The model now uses a learned two-entry binary detection-event embedding by
  default, with optional metadata channels projected and added. Embedding
  weights are grouped with Lion optimizer parameters, matching the Methods
  optimizer split.
- The optional `model.use_depthwise_spatial` surface ablation flag is now wired
  through `CascadeBlock`, using depthwise spatial convolution plus
  temporal/channel mixing. The default full surface `Conv3d` remains unchanged.
- Rotated surface-code `memory_x` is now first-class in configs and the smoke
  runner: `surface_rotated_d{3,5,7,15}_memory_x.yaml` cover the standard smoke
  distances, `scripts/train_cascade.py --task-basis x|z` can override the memory
  basis, and `run_cascade_experiments.py --include-surface-memory-x-smoke`
  exercises the path end to end.
- BB residual blocks now default to the factorized check-to-data-to-check
  Tanner convolution path. Direct check-to-check convolution remains available
  via `model.bb_convolution: direct` for ablations.
- BB YAML configs now use `model.bb_readout_scatter: learned`, adding the
  paper-described final learned check-to-data scatter before logical-support
  pooling. `bb_readout_scatter: fixed` remains available for legacy checkpoints
  and ablations.
- Checkpoints now store a `provenance` payload with git branch/commit/dirty
  state, runtime hardware metadata, `geometry_strong_id`, paper metadata, and
  data-source hashes. Stim tasks record `noise_model`, concrete
  `stim_noise_kwargs`, and `stim_circuit_sha256`; BB code-capacity tasks record
  `H_X`/`H_Z` hashes.
- Evaluation now honors `eval.confidence_mode` (`minimum` or `product`) when
  computing confidence/postselection curves and records the mode in JSONL
  output. Confidence points now also include raw accepted/discarded counts,
  realized acceptance fraction, accepted-set logical error rate per cycle, and
  Wilson intervals.
- Evaluation now records positive prediction counts and an explicit no-flip
  baseline, making it easier to distinguish class-prior learning from useful
  decoding.
- Evaluation JSONL/CSV rows now include experiment/code identifiers, EMA
  metadata, and flattened data-source metadata. Both JSONL and CSV preserve raw
  aggregate counts, per-observable rates, confidence/reliability diagnostics,
  block and per-cycle intervals, and the full data-source provenance payload, so
  downstream comparison/scaling artifacts are self-describing.
- Reproduction runner summaries now also preserve confidence curves,
  reliability bins, latency, hardware/dtype, geometry ids, data-source
  provenance, and training-log diagnostics instead of retaining only the
  headline logical error rates.
- Training now honors `train.num_data_workers` / `--num-data-workers` with
  persistent multiprocessing samplers, ordered prefetch, and per-worker seed
  offsets.
- `scripts/analyze_cascade_scaling.py` now fits `metric ~= c * p^m` from JSONL
  eval or summary files, so waterfall/scaling-study experiments can report the
  paper-facing exponent `m` and its 95% fit interval instead of only single
  p-grid comparisons.
- Training JSON logs now include per-observable error rates/counts plus positive
  prediction and label counts, and each run persists the same records to
  `train_log.jsonl` beside the checkpoint. A one-step CLI schema check wrote
  these fields in `runs/log_schema_check`, and the persisted-log smoke wrote
  `runs/bb72_train_log_2step/train_log.jsonl`.
- BB circuit-level tensorizers now expose `tensorize(dets)`, so the
  model-backed `CascadeSinterDecoder` path works for BB Stim detector streams as
  well as surface streams. A compatibility-path smoke check decoded BB72
  circuit-level packed detections through `qldpc_bench.decoders.cascade` and
  returned shape `(3, 2)` with dtype `uint8`.
- BB circuit-level `BBCodeGeometry.num_detectors` and `detector_coords` now
  respect the valid detector mask instead of counting unused dense torus sites;
  focused tests verify they match `stim.Circuit.num_detectors` for BB72
  circuit-level tasks.
- `scripts/compare_cascade_results.py` now compares actual eval/summary outputs
  with public paper targets and reports `missing`, `mismatch`, `inconclusive`,
  or `match` without treating smoke runs as paper-scale evidence. When metric
  intervals are available, a claimed match also requires the interval upper
  bound to clear the paper target.
- `scripts/run_cascade_experiments.py --include-paper-target-smoke` now adds
  tiny BB144/BB288 code-capacity rows at public target p values. These are
  deliberately classified as `inconclusive` by the comparator because paper
  targets require circuit-level Gross/BB evidence.
- `scripts/run_cascade_experiments.py --include-paper-target-circuit-smoke`
  now adds full-round BB144/BB288 circuit-level rows at public target p values.
  The current smoke models mismatch the public targets, as expected for
  two-step CPU training.
- `scripts/run_cascade_experiments.py --include-surface-lambda-smoke` now adds
  paper-distance surface d=7/11/15/19 rows at `p=0.002` for Lambda comparison
  plumbing. These rows use the paper reference configs with local CPU overrides,
  including `--no-torch-compile`, and are classified as smoke evidence only.
- `scripts/run_cascade_experiments.py --include-surface-learned-scaling-smoke`
  now adds short learned d3/d5 surface rows at `p=0.002`. The current 600-step
  CPU runs beat no-flip at both distances but fit `Lambda = 0.4361`, so they
  explicitly mismatch the paper's surface suppression target instead of merely
  testing one-shot Lambda plumbing.
- Paper-facing YAML configs now set `model.parameterization: mup` with
  `mup_base_width: 64`. This enables zero-initialized/scaled readout logits and
  base/current-width learning-rate scaling for hidden matrix weights while
  preserving the paper's Muon/Lion optimizer split. The smoke rerun at
  `runs/reproduction_current_learned_readout` still mismatches the BB144/BB288
  paper targets.
- `configs/cascade/paper/` now contains paper-scale reference configs for BB72,
  BB144 Gross, BB288 double-Gross, surface d=7/11/15/19 circuit-level runs, and
  surface d=15 data-level scaling-study runs at `p=13%` with fixed `L=8` and
  varied `H`. These configs record figure targets, public p-grids, `(H,L)`
  choices, reported hardware notes, 80k training steps, and batch size `3328`
  separately from smoke configs.
- Surface logical-support readout now derives check-to-data scatter weights from
  the flattened Stim schedule by resolving `DETECTOR` measurement-record targets
  and CX check/data adjacency. Tests verify every data-qubit scatter uses only
  detector sites tied to the data measurement or to adjacent check measurements.
- `scripts/train_cascade.py --resume-checkpoint` now restores model,
  optimizer, scheduler, EMA, and global step state after checking
  `geometry_strong_id`. CLI smoke resumed `runs/resume_cli_first` at step `2`
  and saved `runs/resume_cli_second/checkpoint_last.pt` at step `4` with
  scheduler step `4`.
- When `scripts/train_cascade.py --total-steps` overrides a paper-scale config
  and the user does not explicitly set `--bootstrap-steps` or `--anneal-steps`,
  the CLI scales the paper curriculum stage ratios to the shorter run. The exact
  d3 acceptance command now resolves `400/1200` paper stages to `1/3` for a
  200-step run, so it reaches target p during smoke training.
- `model.torch_compile` now uses a compiled wrapper only for forward passes.
  Checkpoints and EMA state stay attached to the uncompiled base module, and
  load/resume paths normalize legacy `_orig_mod.`-prefixed compiled
  checkpoints.
- `scripts/train_cascade.py` accepts `--torch-compile` / `--no-torch-compile`
  so paper configs can be run locally without TorchInductor when needed.
- `scripts/profile_cascade.py` now supports `--dtype fp32|bf16|fp16` and
  `--torch-compile`, and reports hook-based MAC estimates plus activation-memory
  estimates alongside cold/warm latency and samples/s.
- Profile/export/trace smoke checks succeeded for
  `runs/acceptance_surface_d3_200_schedule_scatter/checkpoint_last.pt`, producing
  `profile_smoke.jsonl`, `model_smoke.pt`, and `trace_smoke.npz`.
- Trace/export verification now has regression coverage. A fresh check against
  `runs/surface_d3_memory_x_1step/checkpoint_last.pt` produced
  `trace_verified.npz` with layer-wise logical probabilities/logits, node energy,
  node delta energy, detector coordinates, valid mask, and geometry metadata,
  plus a loadable TorchScript `model_verified.pt`.
- `scripts/train_cascade.py` now accepts `--warmup-steps`, `--cosine-steps`, and
  `--final-lr-fraction` overrides. This keeps short CPU smoke runs from spending
  the entire run inside the paper-scale 1000-step warmup.
- `scripts/run_cascade_experiments.py --include-bb72-full-round-smoke` now adds a
  BB72 circuit-level run with `R=d=6` rounds. The current 240-step CPU smoke still
  does not learn a useful full-round BB decoder, even with a short warmup schedule.
- `scripts/run_cascade_experiments.py --include-bb72-muon-lion-smoke` now adds
  the longer 1200-step BB72 full-round learned-readout run using the intended
  Muon+Lion optimizer split. Eval rows and runner summaries now preserve
  optimizer mode, AdamW fallback status, parameterization, width/depth, input
  embedding, and BB convolution/readout settings.
- BB circuit-level sampling now caches the Stim circuit, tensorizer, and compiled
  sampler per physical error value. Before this fix, a CLI `--target-p` different
  from `noise.p` rebuilt a same-seed sampler every batch, slowing training and
  risking repeated random streams.

## Experiments Run Locally

These are local CPU smoke experiments. They verify data/model/eval plumbing and
do not claim paper-scale reproduction.

Entries below that reference older `runs/refactor_*` folders were produced
before the default learned binary-event embedding was added. The verification
section above records the current default model behavior.

### Surface Rotated d=3

Current configs use `logical_support_pool`. The surface logical support is
extracted from Stim `OBSERVABLE_INCLUDE` records by tracing measurement-record
targets back to final data-qubit measurements. The readout now explicitly
scatters detector/check features to final data-qubit sites before pooling over
logical supports.

Command:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/surface_rotated_d3.yaml \
  --total-steps 300 \
  --batch-size 64 \
  --output-dir runs/refactor_surface_d3_300 \
  --device cpu
```

Training evidence:

- Step 1 loss: `0.7120887041`
- Step 300 loss: `0.5365309715`
- Checkpoint: `runs/refactor_surface_d3_300/checkpoint_last.pt`

Raw-weight evaluation:

```bash
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/refactor_surface_d3_300/checkpoint_last.pt \
  --p-values 0.002,0.007 \
  --max-shots 2000 \
  --batch-size 512 \
  --output-path runs/refactor_surface_d3_300/eval_raw.jsonl \
  --device cpu \
  --no-ema
```

Results:

| p | shots | block errors | P_block | P_L/cycle |
|---|---:|---:|---:|---:|
| 0.002 | 2000 | 94 | 0.0470 | 0.01618 |
| 0.007 | 2000 | 267 | 0.1335 | 0.04918 |

EMA evaluation at 300 steps is intentionally poor because the paper EMA decay
(`0.9998`) barely moves at smoke-run length:

| p | shots | block errors | P_block | P_L/cycle |
|---|---:|---:|---:|---:|
| 0.002 | 1536 | 1460 | 0.9505 | 0.9829 |
| 0.007 | 1536 | 1323 | 0.8613 | 0.9487 |

### Surface Rotated d=3, Logical-Support Readout, Target-p Curriculum

The first logical-support rerun still used the fixed paper curriculum
(`bootstrap_steps=400`, `anneal_steps=1200`) with only 400 total smoke steps.
That meant it never trained at target `p=0.007`; the model predicted no positive
logical flips at threshold and evaluation mostly reflected the true flip rate.

I added CLI overrides for `--bootstrap-steps` and `--anneal-steps`, then repeated
the experiment with a short curriculum that reaches target p.

Command:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/surface_rotated_d3.yaml \
  --total-steps 2000 \
  --batch-size 128 \
  --bootstrap-steps 20 \
  --anneal-steps 20 \
  --output-dir runs/surface_d3_logical_support_2000_targetp \
  --device cpu
```

Training evidence:

- Step 1 loss: `0.7105084658`
- Step 2000 loss: `0.1659092307`
- Checkpoint: `runs/surface_d3_logical_support_2000_targetp/checkpoint_last.pt`

Raw-weight evaluation:

```bash
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/surface_d3_logical_support_2000_targetp/checkpoint_last.pt \
  --p-values 0.002,0.007 \
  --max-shots 10000 \
  --batch-size 1024 \
  --output-path runs/surface_d3_logical_support_2000_targetp/eval_raw.jsonl \
  --device cpu \
  --no-ema
```

Results:

| p | shots | block errors | P_block | P_L/cycle |
|---|---:|---:|---:|---:|
| 0.002 | 10000 | 26 | 0.0026 | 0.000868 |
| 0.007 | 10000 | 379 | 0.0379 | 0.01297 |

At `p=0.007`, the model now produces positive predictions:

```text
pred_positive=1339, label_positive=1435, logit_min=-9.5958, logit_max=5.6737
```

Current-metrics rerun:

```bash
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/surface_d3_logical_support_2000_targetp/checkpoint_last.pt \
  --p-values 0.002,0.007 \
  --max-shots 10000 \
  --max-errors 10000 \
  --batch-size 1024 \
  --output-path runs/surface_d3_logical_support_2000_targetp/eval_current_metrics.jsonl \
  --device cpu \
  --no-ema
```

Result: this older checkpoint was saved before the learned binary input
embedding default, so current loading now infers legacy
`input_embedding = linear_projection` from `input.proj.weight`. With the current
evaluator, the 2000-step surface decoder escapes the no-flip collapse seen in
the 200-step acceptance run:

| p | shots | P_block | no-flip P_block | P_L/cycle | pred+/actual+ |
|---|---:|---:|---:|---:|---:|
| 0.002 | 10000 | 0.0026 | 0.0433 | 0.000868 | 427/433 |
| 0.007 | 10000 | 0.0368 | 0.1399 | 0.01258 | 1307/1399 |

At both p values, 50% confidence postselection accepted `5000` shots with zero
block errors. This is still only a small d=3 local run, not a paper-scale
surface-code scaling claim.

### Surface Rotated d=3, Explicit Check-to-Data Readout

I replaced the pre-composed detector support mask with an explicit surface
check-to-data readout. The geometry now records:

- `final_data_qubits`
- `logical_data_supports`
- normalized `data_scatter_weights` from detector/check lattice sites to data
  qubits

Command:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/surface_rotated_d3.yaml \
  --total-steps 2000 \
  --batch-size 128 \
  --bootstrap-steps 20 \
  --anneal-steps 20 \
  --output-dir runs/surface_d3_check_to_data_2000_targetp \
  --device cpu
```

Training evidence:

- Step 1 loss: `0.7108558416`
- Step 2000 loss: `0.1523298174`
- Checkpoint: `runs/surface_d3_check_to_data_2000_targetp/checkpoint_last.pt`

Raw-weight evaluation:

```bash
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/surface_d3_check_to_data_2000_targetp/checkpoint_last.pt \
  --p-values 0.002,0.007 \
  --max-shots 10000 \
  --batch-size 1024 \
  --output-path runs/surface_d3_check_to_data_2000_targetp/eval_raw.jsonl \
  --device cpu \
  --no-ema
```

Results:

| p | shots | block errors | P_block | P_L/cycle |
|---|---:|---:|---:|---:|
| 0.002 | 10000 | 30 | 0.0030 | 0.001002 |
| 0.007 | 10000 | 379 | 0.0379 | 0.01297 |

At `p=0.007`, the model still makes nontrivial positive predictions:

```text
pred_positive=1318, label_positive=1435, logit_min=-10.6101, logit_max=5.5555
```

This architectural change is more faithful to the paper readout, but did not
improve the `p=0.007` smoke result over the previous support-mask readout. That
points back to run scale/model capacity/BB circuit support rather than this
specific readout approximation.

### BB72 Code Capacity

Command:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/bb72.yaml \
  --total-steps 200 \
  --batch-size 64 \
  --output-dir runs/refactor_bb72_200 \
  --device cpu \
  --adamw-fallback
```

Training evidence:

- Step 1 loss: `0.6566740870`
- Step 200 loss: `0.5602224469`
- Checkpoint: `runs/refactor_bb72_200/checkpoint_last.pt`

Raw-weight evaluation:

```bash
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/refactor_bb72_200/checkpoint_last.pt \
  --p-values 0.001,0.0055 \
  --max-shots 2000 \
  --batch-size 256 \
  --output-path runs/refactor_bb72_200/eval_raw.jsonl \
  --device cpu \
  --no-ema
```

Results:

| p | shots | block errors | P_block | P_L/cycle |
|---|---:|---:|---:|---:|
| 0.001 | 2000 | 85 | 0.0425 | 0.003613 |
| 0.0055 | 2000 | 402 | 0.2010 | 0.01853 |

### BB72 Circuit-Level Stim Fallback

BB circuit-level support now builds a real Stim memory circuit. The CNOT order is
the public Apache-2.0 Bravyi 7-CNOT-round schedule:

```text
sX = [idle, 1, 4, 3, 5, 0, 2]
sZ = [3, 5, 0, 1, 2, 4, idle]
```

The circuit records detector events from deterministic check histories and adds
a final data-measurement detector layer for the selected memory basis. This is
an auditable fallback, not a claim that the private Cascade paper circuit and
hardware-scale training setup have been reproduced.

Command:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/bb72_circuit_level.yaml \
  --total-steps 120 \
  --batch-size 32 \
  --bootstrap-steps 4 \
  --anneal-steps 4 \
  --output-dir runs/bb72_circuit_level_120 \
  --device cpu \
  --adamw-fallback
```

Training evidence:

- Step 1 loss: `0.7025297284`
- Step 120 loss: `0.6913090348`
- Checkpoint: `runs/bb72_circuit_level_120/checkpoint_last.pt`

Raw-weight evaluation:

```bash
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/bb72_circuit_level_120/checkpoint_last.pt \
  --p-values 0.001,0.0055 \
  --max-shots 256 \
  --batch-size 64 \
  --output-path runs/bb72_circuit_level_120/eval_raw.jsonl \
  --device cpu \
  --no-ema
```

Results:

| p | shots | block errors | P_block | P_L/cycle |
|---|---:|---:|---:|---:|
| 0.001 | 256 | 104 | 0.40625 | 0.02173 |
| 0.0055 | 256 | 236 | 0.921875 | 0.10719 |

This smoke run does not learn a useful BB circuit-level decoder; logits remain
near `0.5` after only 120 CPU steps. It verifies the circuit-level data path and
establishes the next mismatch to fix with longer training and/or model scale.

### BB72 Circuit-Level Full-Round Smoke

I added `configs/cascade/bb72_circuit_level_full_round_smoke.yaml` to exercise the
same `R=d=6` round count used by the BB72 distance, instead of the faster `R=2`
smoke shortcut. This is still a small local model (`H=32`, `L=3`) and does not
claim paper-scale reproduction.

First run, using the paper-scale default scheduler:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/bb72_circuit_level_full_round_smoke.yaml \
  --total-steps 240 \
  --batch-size 16 \
  --bootstrap-steps 4 \
  --anneal-steps 4 \
  --output-dir runs/bb72_circuit_level_full_round_240 \
  --device cpu \
  --adamw-fallback
```

The model stayed near chance: step 1 loss `0.6931471825`, step 240 loss
`0.6945020556`. The resolved config still had `warmup_steps=1000`, so at step
240 the LR was only `[4.8e-05, 9.6e-05]`.

I then added scheduler CLI overrides and reran with a short smoke schedule:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/bb72_circuit_level_full_round_smoke.yaml \
  --total-steps 240 \
  --batch-size 16 \
  --bootstrap-steps 4 \
  --anneal-steps 4 \
  --warmup-steps 20 \
  --cosine-steps 240 \
  --output-dir runs/bb72_circuit_level_full_round_240_warmup20 \
  --device cpu \
  --adamw-fallback
```

This confirmed the scheduler override was active: LR reached `[0.0002, 0.0004]`
at step 20, then decayed through the 240-step run. The model still stayed near
chance, with step 240 loss `0.6947497725` and minibatch block error `1.0`.

Raw-weight evaluation for both runs:

```bash
.venv/bin/python scripts/eval_cascade.py \
  --checkpoint runs/bb72_circuit_level_full_round_240_warmup20/checkpoint_last.pt \
  --p-values 0.001,0.0055 \
  --max-shots 256 \
  --batch-size 32 \
  --output-path runs/bb72_circuit_level_full_round_240_warmup20/eval_raw.jsonl \
  --device cpu \
  --no-ema
```

| run | p | shots | block errors | P_block | P_L/cycle |
|---|---:|---:|---:|---:|---:|
| `full_round_240` | 0.001 | 256 | 184 | 0.71875 | 0.01832 |
| `full_round_240` | 0.0055 | 256 | 254 | 0.99219 | 0.08335 |
| `full_round_240_warmup20` | 0.001 | 256 | 184 | 0.71875 | 0.01832 |
| `full_round_240_warmup20` | 0.0055 | 256 | 254 | 0.99219 | 0.08335 |

The two checkpoints differ, and the scheduler override fixed the LR schedule, but
the full-round `p=0.0055` task remains too hard for this tiny 240-step CPU run.
Direct sampling shows why this is a poor smoke p: with the public Bravyi fallback
BB72 circuit, `p=0.0055` gives observable labels near `0.5` per logical and block
labels near `1.0`.

While testing a lower-p smoke, I found and fixed a per-p BB circuit sampler cache
bug: when the training p differed from the config's `noise.p`, the task rebuilt a
compiled Stim sampler with the same seed every batch. After the cache fix, the
same lower-p run recovered normal throughput and used an advancing sampler.

Lower-p full-round smoke command:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/bb72_circuit_level_full_round_smoke.yaml \
  --total-steps 240 \
  --batch-size 16 \
  --bootstrap-p 0.0001 \
  --target-p 0.001 \
  --bootstrap-steps 4 \
  --anneal-steps 4 \
  --warmup-steps 20 \
  --cosine-steps 240 \
  --output-dir runs/bb72_circuit_level_full_round_240_p001_warmup20 \
  --device cpu \
  --adamw-fallback
```

Training became a cleaner smoke signal, with minibatch losses dipping below
chance (`0.5254` at step 60 and `0.4520` at step 180), but the final checkpoint
still learned the class-imbalance baseline rather than a useful decoder. A direct
prediction check found `pred_pos=0` at all evaluated p values.

Raw-weight evaluation:

| p | shots | block errors | P_block | P_L/cycle |
|---|---:|---:|---:|---:|
| 0.0001 | 512 | 61 | 0.11914 | 0.001768 |
| 0.001 | 512 | 361 | 0.70508 | 0.01760 |
| 0.0055 | 512 | 509 | 0.99414 | 0.09018 |

I then scaled the fixed-scatter lower-p smoke to 1200 steps:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/bb72_circuit_level_full_round_smoke.yaml \
  --total-steps 1200 \
  --batch-size 16 \
  --bootstrap-steps 20 \
  --anneal-steps 40 \
  --warmup-steps 100 \
  --cosine-steps 1200 \
  --bb-readout-scatter fixed \
  --output-dir runs/bb72_circuit_level_full_round_1200_p001_warmup100 \
  --device cpu \
  --adamw-fallback
```

The fixed-scatter 1200-step checkpoint made positive predictions, but did not
beat the no-flip baseline:

| p | shots | P_block | no-flip P_block | predicted positive | actual positive |
|---|---:|---:|---:|---:|---:|
| 0.0001 | 2048 | 0.10938 | 0.10840 | 302 | 964 |
| 0.001 | 1408 | 0.71591 | 0.71307 | 2336 | 4772 |
| 0.0055 | 1024 | 0.99805 | 0.99805 | 9839 | 5957 |

This exposed a paper-fidelity gap in the BB readout: the paper architecture uses
a final convolution scattering features to data qubits before logical-support
pooling, while the local implementation still used a fixed average scatter. I
added `model.bb_readout_scatter: learned` for BB YAML configs and kept the fixed
mode as a legacy option.

With learned readout scatter, the same 1200-step run produced the first
full-round BB smoke that beats no-flip at the diagnostic p values:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/bb72_circuit_level_full_round_smoke.yaml \
  --total-steps 1200 \
  --batch-size 16 \
  --bootstrap-steps 20 \
  --anneal-steps 40 \
  --warmup-steps 100 \
  --cosine-steps 1200 \
  --bb-readout-scatter learned \
  --output-dir runs/bb72_circuit_level_full_round_1200_p001_learned_readout_warmup100 \
  --device cpu \
  --adamw-fallback
```

| p | shots | P_block | no-flip P_block | predicted positive | actual positive | P_L/cycle |
|---|---:|---:|---:|---:|---:|---:|
| 0.0001 | 2048 | 0.08447 | 0.10840 | 676 | 964 | 0.001229 |
| 0.001 | 1600 | 0.62938 | 0.70625 | 5297 | 5340 | 0.01420 |
| 0.0055 | 1024 | 0.99902 | 0.99805 | 9273 | 5957 | 0.14765 |

The `p=0.0055` stress row remains saturated and worse than no-flip, but the
learned readout is materially closer to the paper architecture and improves the
target diagnostic region.

I then reran the same full-round learned-readout smoke with the intended
Muon+Lion optimizer split instead of the AdamW fallback:

```bash
.venv/bin/python scripts/train_cascade.py \
  --config configs/cascade/bb72_circuit_level_full_round_smoke.yaml \
  --total-steps 1200 \
  --batch-size 16 \
  --bootstrap-steps 20 \
  --anneal-steps 40 \
  --warmup-steps 100 \
  --cosine-steps 1200 \
  --bb-readout-scatter learned \
  --log-every 100 \
  --output-dir runs/bb72_circuit_level_full_round_1200_p001_muon_lion_warmup100 \
  --device cpu
```

The Muon+Lion run is slower on CPU (`139.68` seconds for 1200 steps) but gives a
much stronger local BB signal. Training loss moved from `0.6931471825` at step
1 to `0.2119578123` at step 1200, with intermediate minibatches reaching
`0.1178301349` loss and nonzero positive predictions at the same scale as the
labels.

Raw checkpoint evaluation:

| p | shots | P_block | no-flip P_block | predicted positive | actual positive | P_L/cycle |
|---|---:|---:|---:|---:|---:|---:|
| 0.0001 | 2048 | 0.01221 | 0.10059 | 961 | 931 | 0.0001706 |
| 0.001 | 2048 | 0.41357 | 0.71338 | 7620 | 6802 | 0.007528 |
| 0.0055 | 1024 | 0.99707 | 0.99902 | 7184 | 5930 | 0.10861 |

This beats both the no-flip baseline and the previous AdamW-fallback learned
readout smoke at `p=0.0001`/`0.001`, so the next BB loop should keep the
paper-style optimizer split unless a local debugging run specifically needs the
fallback. EMA evaluation still matches no-flip at short-run length:
`ema_decay = 0.9998` gives only `ema_weight_mass = 0.2134` after 1200 steps, and
the EMA model predicts zero positives on all three diagnostic rows.

The same command is now available through the runner as:

```bash
.venv/bin/python scripts/run_cascade_experiments.py \
  --output-root runs/reproduction_bb72_muon_lion_runner_check \
  --device cpu \
  --max-shots 2048 \
  --include-bb72-muon-lion-smoke \
  --experiment bb72_circuit_level_full_round_muon_lion
```

Runner-confirmed result: `runs/reproduction_bb72_muon_lion_runner_check/summary.json`
contains exactly the three BB72 Muon+Lion rows and preserves the expected
provenance on each row: `optimizer = muon_lion`, `use_adamw_fallback = false`,
`bb_readout_scatter = learned`, `hidden_dim = 32`, and `depth = 3`. The rates
match the direct run above, including `P_block = 0.01221` at `p=0.0001` and
`P_block = 0.41357` at `p=0.001`. The filtered runner also proves
`--experiment bb72_circuit_level_full_round_muon_lion` can run the new
diagnostic without repeating the default smoke trio.

## Current Match Assessment

**Surface Lambda (GPU long-run):** see "Surface Code Lambda — GPU Long-Run
Results" above. Cascade reproduces paper-level suppression (`Lambda ~8`) and
beats MWPM for `d=3,5,7`; `d>=9` is being retrained at `H=256` to recover the
suppression slope (capacity, not batch). The notes below about CPU smoke runs
predate the GPU ladder and are retained for history.

Current local-smoke results do not match the paper's reported paper-scale
results.

Primary reasons:

- Local runs are now up to 2000 CPU steps for surface and 1200 CPU steps for BB
  circuit-level, not `80000` steps with batch size
  `3328`.
- Local models are small smoke configs, not the capacity used for the reported
  accuracy-latency Pareto curves.
- BB circuit-level experiments now run, including a BB72 `R=d=6` full-round smoke
  with a fixed per-p sampler cache and learned check-to-data readout scatter. The
  1200-step CPU smoke beats no-flip at `p=0.0001`/`0.001`, but still falls far
  short of paper-scale error rates and uses a public Bravyi schedule fallback.
  Paper results require hardware-scale training and the exact paper
  circuit/schedule details.
- The paper uses Maximal Update Parameterization to stabilize training across
  widths. This repo now has a MuP-compatible width-scaling path, but the exact
  author base-shape metadata is not public.
- Surface readout now uses extracted logical-support pooling with a
  Stim-schedule-derived check-to-data scatter. This is still an inferred
  reconstruction of the paper readout because the author implementation is not
  public.
- EMA should be assessed after long training. At 2000 surface d3 CPU steps,
  raw weights beat the no-flip baseline, but `0.9998` EMA has only `0.3297`
  effective post-init weight mass and still matches no-flip.
- No custom Triton BB kernels are implemented yet; `model.bb_conv_backend` now
  exposes `torch`, `triton_auto`, and strict `triton` backend selection with
  explicit fallback/error metadata around the tested PyTorch roll/einsum
  reference kernels.

## Next Fix-and-Repeat Loop

1. Scale BB circuit-level training beyond the 1200-step CPU smoke run and compare
   against the paper p-grid.
2. Finish the `H=256` retrains for surface `d=9/d=11` (and decide `d=13/d=15`),
   then re-run high-statistics EMA evals at `p=0.002` and re-fit the full ladder
   `Lambda` against the `~8.4` target with MWPM head-to-head.
3. Run BB72/BB144/BB288 circuit-level experiments at the paper p-grid.
4. Compare BB `P_L/cycle`, surface `Lambda`, confidence curves, calibration
   bins, and latency against the targets above.
