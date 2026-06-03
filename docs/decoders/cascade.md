# Cascade Decoder

This implementation follows the public description of Cascade from
"Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation"
(arXiv:2604.08358). It is a decoder from detector-event bits to logical
observable flips:

The standalone `cascade` package is canonical. The
`qldpc_bench.decoders.cascade` import path is a compatibility shim for future
benchmark integration.

```text
detection events
  -> geometry tensorizer
  -> h^0 input embedding
  -> L bottleneck residual geometry-convolution blocks
  -> check-to-data scatter
  -> logical-support pooling
  -> MLP logits for logical observable flips
```

It does not output a physical Pauli correction.

## Mathematical Form

For a batch of detector events `d`, the tensorizer maps bits to a geometry-aware
tensor `x`. The network computes

```text
h^0 = embed(x_event) + project(x_metadata)
h^(l+1) = mask * (h^l + F_l(h^l) / sqrt(2L))
logits = readout(h^L)
```

By default, channel 0 is embedded with a learned two-entry binary event
embedding, matching the paper's event-bit embedding. Optional metadata channels
such as the valid-site mask are projected and added to that representation. A
`linear_projection` input mode remains available for ablations and backward
compatibility.

Each block `F_l` is

```text
BN -> SiLU -> pointwise H to H/4
BN -> SiLU -> code-specific convolution
BN -> SiLU -> pointwise H/4 to H
```

For surface-code ablations, `model.use_depthwise_spatial: true` replaces the
full surface `Conv3d` inside each block with a depthwise spatial `(1,k,k)`
convolution followed by temporal/channel `(k,1,1)` mixing. This keeps the
paper-default full `3x3x3` convolution unchanged when the flag is false.

Training uses `BCEWithLogitsLoss` averaged over logical observables.

## Surface Codes

Surface memory experiments use `stim.Circuit.generated` with
`surface_code:rotated_memory_x` or `surface_code:rotated_memory_z`. Circuit-level
noise sets these four Stim arguments to `p` unless explicitly overridden:

- `after_clifford_depolarization`
- `before_round_data_depolarization`
- `before_measure_flip_probability`
- `after_reset_flip_probability`

The standard surface configs are `memory_z` tasks by default, matching the
historical local smoke path. Separate `surface_rotated_d*_memory_x.yaml` configs
and the runner flag `--include-surface-memory-x-smoke` exercise `memory_x` as a
separate decoder task, as required by the reproduction spec.

Detector coordinates are read with `circuit.get_detector_coordinates()` and
compressed into `[T, X, Y]` axes. The input tensor has shape `[B, C, T, X, Y]`,
where channel 0 is the detection-event bit and channel 1 is the valid detector
mask metadata. Invalid lattice sites are zeroed after the input embedding and
after every model block.

For logical-support readout, final data-qubit supports are traced from
`OBSERVABLE_INCLUDE` measurement-record targets. Check-to-data scatter weights
are derived from the flattened Stim schedule: `DETECTOR` record targets are
resolved back to measured qubits, CX pairs define check/data adjacency, and each
final data qubit pools detector sites that either include that data measurement
or include an adjacent check measurement.

Surface convolution is standard `torch.nn.Conv3d` with kernel `(3,3,3)` by
default.

## BB/Gross Codes

Built-in bivariate bicycle specs:

- `bb72`: `ell=6, m=6, a=(3,1,2), b=(3,1,2)`, expected `[[72,12,6]]`
- `bb144_gross`: `ell=12, m=6, a=(3,1,2), b=(3,1,2)`, expected `[[144,12,12]]`
- `bb288_double_gross`: `ell=12, m=12, a=(3,2,7), b=(3,1,2)`, expected `[[288,12,18]]`

The CSS matrices are generated as

```text
H_X = [A | B]
H_Z = [B^T | A^T]
```

with all arithmetic over GF(2). Tests assert `H_X H_Z^T = 0` and the expected
number of logical qubits. Logical support representatives are computed from
`null(H_Z) / row(H_X)` and `null(H_X) / row(H_Z)`.

BB code-capacity mode directly samples data-qubit errors, computes the CSS
syndrome, and labels logical flips using the computed logical supports.

BB circuit-level mode builds a Stim memory circuit with data qubits plus X/Z
check ancillas. The CNOT ordering uses the public 7-CNOT-round schedule from the
Apache-2.0 `sbravyi/BivariateBicycleCodes` repository:

```text
sX = [idle, 1, 4, 3, 5, 0, 2]
sZ = [3, 5, 0, 1, 2, 4, idle]
```

For a selected memory basis, deterministic check histories become detector
events, final data measurements add a final detector layer, and computed logical
operators define `OBSERVABLE_INCLUDE` outputs.

Compiled BB circuit samplers are cached per physical error value along with their
matching tensorizers, so curriculum or CLI p-overrides use advancing random
streams instead of recompiling same-seed samplers every batch.

BB torus convolutions default to the factorized check-to-data-to-check Tanner
path described by the paper. Each bipartite step uses Tanner-graph edges and
two temporal offsets for the default three-step temporal receptive field. A
direct check-to-check reference convolution is still implemented for ablations;
its receptive field is derived from the Tanner graph and tests assert it matches
the factorized path. `model.bb_conv_backend` selects `torch`, `triton_auto`, or
strict `triton`; the current Triton hook records backend provenance and falls
back to the PyTorch reference kernels unless a supported custom kernel is
registered.

BB logical-support readout now defaults in YAML configs to
`model.bb_readout_scatter: learned`, a learned final check-to-data Tanner
convolution before pooling over each logical support. The legacy fixed average
scatter remains available with `bb_readout_scatter: fixed` so older checkpoints
without the learned readout weights can still be loaded.

## Training Recipe

The default optimizer grouping matches the paper description:

- Muon for matrix-valued convolution/projection weights
- Lion for biases, normalization parameters, embeddings, and readout layers

The scheduler uses 1000-step linear warmup and 50000-step cosine decay to 10%
of peak LR. Defaults are Muon LR `3e-3`, Lion LR `2e-4`, weight decay `3e-3`,
EMA decay `0.9998`, bf16 mixed precision on CUDA, gradient clipping, batch size
`3328`, and `80000` steps.

The training CLI can override the schedule with `--warmup-steps`,
`--cosine-steps`, and `--final-lr-fraction`. These flags are mainly for smoke
runs; paper-scale reference configs keep the default 1000/50000-step schedule.
If `--total-steps` is shortened and curriculum stages are not explicitly
overridden, the CLI scales the config's bootstrap/anneal stage ratios to the
shorter run so local smoke commands still reach target p.
For BB readout ablations, the CLI can also override `model.bb_readout_scatter`
with `--bb-readout-scatter fixed|learned`.

Training logs are JSON objects with step, p, loss, per-observable BCE,
per-observable error rates/counts, minibatch block error, positive prediction and
label counts, LR, finite gradient norm, throughput, and GPU memory. They are
printed to stdout and persisted to `train_log.jsonl` in the run output
directory, followed by a `training_complete` event with the final checkpoint.
The CLI can override logging cadence with `--log-every`.

Training samples data inline by default. Setting `train.num_data_workers > 0`
or passing `--num-data-workers` to the CLI starts persistent spawned worker
processes. The trainer prefetches future curriculum steps, consumes results in
step order, and offsets each worker seed from the base training seed so workers
do not duplicate the same sampler stream.

Paper-facing YAML configs set `model.parameterization: mup`, with
`mup_base_width: 64`. In that mode the final readout layer is zero-initialized
by default, readout logits are scaled by `mup_base_width / hidden_dim`, and
hidden matrix learning rates are scaled by the same base/current width factor.
This follows the public MuP guidance that hidden-weight learning rates are
adjusted by the inverse width multiplier while keeping the paper's Muon/Lion
optimizer split.

Paper-scale reference configs live in `configs/cascade/paper/`. They keep the
local smoke configs separate from expensive 80k-step, batch-3328 runs and add a
`paper` metadata block with the public figure target, metric, p-grid, reported
hardware, and model-size evidence. In addition to circuit-level surface and BB
targets, they include the paper's surface d=15 data-level depolarizing
scaling-study setting with fixed `L=8`, varied `H`, and training `p=13%`.
Checkpoints copy this metadata into `provenance.paper` and also store runtime
metadata including platform, Python, PyTorch, selected device, CUDA
availability, and accelerator name when available.

The curriculum trains at `bootstrap_p`, linearly anneals to `target_p`, and then
trains at the target. The first two stages default to 2% of the full 80000-step
recipe.

Checkpoints store reproducibility provenance: git branch/commit/dirty state,
runtime metadata, the geometry strong id, paper metadata, and a data-source
hash. Stim-backed surface and BB circuit-level runs record the selected noise
model, concrete Stim noise kwargs, and `stim_circuit_sha256`; BB code-capacity
runs record the `H_X` and `H_Z` matrix hashes. If `model.torch_compile` is enabled, the trainer keeps the uncompiled
base module as the checkpoint/EMA owner and uses the compiled wrapper only for
forward passes, so saved model and EMA keys remain portable. Loading and resume
also normalize legacy `_orig_mod.`-prefixed compiled checkpoints.

Training can resume from a saved checkpoint with `--resume-checkpoint`. Resume
restores model weights, optimizer state, scheduler step, EMA shadow weights, and
the saved global step. The trainer checks the checkpoint `geometry_strong_id`
against the current config before continuing, so a run cannot silently resume on
a different circuit/code geometry.

## Evaluation

Evaluation predicts flips with `logits > 0`, counts block failures, per-observable
failures, confidence/postselection curves, and reliability bins. The per-cycle
logical error estimate is

```text
P_L = (1 - (2*(1-P_block)^(1/k) - 1)^(1/R)) / 2
```

where `k` is the number of logical observables and `R` is the number of rounds.
JSONL and CSV outputs store raw counts as well as rates, including
per-observable error counts and rates, positive prediction counts, Wilson block
intervals, transformed per-cycle logical-rate intervals, confidence/postselection
curves, reliability bins, and a no-flip baseline for diagnosing whether a run is
beating the trivial class-prior decoder. Nested CSV fields are JSON-encoded so
the file remains table-shaped without dropping the benchmark-facing raw
aggregates. Eval rows are self-describing: they include experiment name, code
identifier, code family, data mode, task basis, model width/depth,
parameterization, input embedding, BB convolution/readout choices, optimizer
mode, distance, round counts, checkpoint step, EMA usage, EMA decay/effective
weight mass, geometry id, data-source kind, noise model, and Stim circuit hash
when available. JSONL and CSV rows both preserve the full
data-source provenance payload.

Confidence/postselection uses `eval.confidence_mode`. `minimum` ranks shots by
the least confident logical observable; `product` ranks by the product of
per-observable confidences. The selected mode is written into JSONL output and
can be overridden from the evaluation CLI with `--confidence-mode`. Each JSONL
confidence-curve point records the requested `discard_fraction`, realized
`accepted`/`discarded` counts, realized `acceptance_fraction`, accepted-set
`block_errors`, accepted-set `p_block`, accepted-set `p_l_per_cycle`, and a
Wilson `p_block_interval` plus transformed `p_l_per_cycle_interval`. On tiny
smoke evals, the requested discard fraction can round to the same accepted count
as a nearby curve point; the raw counts are the authoritative realized
postselection size.

## Sinter Integration

`CascadeSinterDecoder` can compile zero-model or model-backed decoders for
bit-packed detector input. Surface and BB circuit-level tensorizers both expose a
generic `tensorize(dets)` method, so checkpoint-backed decoders can unpack
little-endian detector data, run batched inference, and repack predicted logical
observable flips as little-endian bytes. The adapter follows sinter's
keyword-only decoder API, validates DEM detector/observable counts against the
loaded tensorizer/model before returning a compiled decoder, and supports
pickle-safe checkpoint-backed use. Tests cover deterministic output, `uint8`
shape, BB circuit-level tensorization, checkpoint-backed surface decoding, and
shot counts not divisible by the decoder batch size.

## Baseline Decoders

`cascade.baselines` provides classical reference decoders so the paper's central
"beats existing decoders" claim can be tested directly. Both decode from the
exact same Stim circuit / detector-error-model (DEM) as Cascade, so a
head-to-head on **identical sampled shots** is possible.

- **MWPM** (`MwpmDecoder`) wraps `pymatching.Matching.from_detector_error_model`
  on the graphlike (`decompose_errors=True`) DEM. It is the surface-code
  baseline. MWPM is not applied to BB/qLDPC codes because their errors are not
  graphlike.
- **BP-OSD** (`BpOsdDecoder`) wraps `ldpc`'s belief-propagation + ordered-
  statistics decoder. The DEM is flattened to a GF(2) check matrix, observable
  matrix, and per-error priors via `dem_to_matrices`. It is the BB/qLDPC
  baseline (circuit-level via DEM, code-capacity via the CSS check matrix).
  Default config: `bp_method="product_sum"`, `max_iter=30`, `osd_method="osd_cs"`,
  `osd_order=7` (overridable on the CLI and recorded in output rows).

`scripts/compare_decoders.py` (module `cascade.baselines.main`) samples one set
of shots per `p` and decodes them with every requested decoder. Passing
`--checkpoint` adds a `cascade` decoder that tensorizes the same shots and runs
the trained model, so each row is directly comparable. Output JSONL rows reuse
the evaluation schema (`p_block`, `p_l_per_cycle`, Wilson `p_block_interval`,
transformed `p_l_per_cycle_interval`, and a `no_flip_*` baseline), so the
existing `compare_cascade_results.py` and `analyze_cascade_scaling.py` tooling
can consume baseline rows (including surface `Lambda` fits for MWPM). Install the
decoders with `pip install -e '.[baselines]'`.

## Multi-GPU Sweep Orchestration

`cascade.sweep` (CLI `scripts/run_cascade_sweep.py`) runs many independent
train/eval jobs in parallel across GPUs, which is how the reproduction produces
a surface distance sweep (for the `Lambda` fit) or several BB code sizes
efficiently. Each run fits on one GPU, so the scheduler assigns one job per GPU
slot (via a queue), pins it with `CUDA_VISIBLE_DEVICES`, and chains
`train -> eval -> optional compare_decoders` for that config. It captures
per-job logs (`sweep_job.log`), continues past individual failures, and writes a
machine-readable `sweep_summary.json`.

- `build_job_steps` is a pure function returning the exact `(env, [(step, argv)])`
  per job, so the plan is unit-tested and `--dry-run` prints it without executing.
- `run_sweep` bounds concurrency to `len(gpus) * jobs_per_gpu`; the per-GPU runner
  is injectable, so scheduling, GPU reuse, and failure handling are tested without
  real GPUs or subprocesses.
- `jobs_from_configs` builds one job per config (name from the config stem) and
  applies shared overrides (`--total-steps`, `--batch-size`, `--eval-p-values`,
  `--max-shots`, `--no-ema`, `--compare-baseline`, repeatable `--extra-train-arg`).

See `docs/CLUSTER_WINDSURF_HANDOFF.md` for the surface-Lambda and BB sweep launch
commands.

## Profiling And Export

`scripts/profile_cascade.py` measures cold-start latency, warm latency,
samples/s, parameter count, MAC estimates, and activation-memory estimates for
each requested batch size. It supports `--dtype fp32|bf16|fp16` and
`--torch-compile`; fp16 profiling requires CUDA, while bf16 uses CPU or CUDA
autocast when available. MAC counts are hook-based estimates for PyTorch
`Conv3d`, `Linear`, and the BB torus/Tanner convolution modules, so native
PyTorch checkpoints remain canonical for exact model state.

## Paper Comparison

`scripts/compare_cascade_results.py` reads JSONL eval files or JSON summary
files and compares actual measured rows against the public paper targets listed
in `cascade.compare.PAPER_TARGETS` and `cascade.compare.PAPER_SURFACE_TARGETS`.
It reports:

- `missing` when the result file does not contain the target code/p-grid row.
- `mismatch` when the measured rate is above the target.
- `inconclusive` when the measured rate is below target but the run has too few
  shots to justify a paper-scale claim.
- `match` only when the metric is below target and the configured minimum-shot
  gate is met. If an interval field such as `p_l_per_cycle_interval` is present,
  the interval upper bound must also be below target before the comparator will
  call the result a match.

For the surface-code target, the comparator fits
`log(P_L/cycle) = a - ((d+1)/2) log(Lambda)` across surface distances at
`p=0.002` and compares the fitted suppression factor against the public
`Lambda ~= 8.4` target.

`scripts/run_cascade_experiments.py --include-paper-target-smoke` adds tiny
BB144/BB288 code-capacity rows at the public target p-grid. These rows are
useful for testing comparison plumbing, but the comparator marks them
`inconclusive` because the public BB targets require circuit-level Gross/BB
evidence.

`--include-surface-lambda-smoke` adds tiny surface-code rows at d=7, d=11,
d=15, and d=19 using the paper reference configs with local CPU overrides and
`--no-torch-compile`. These rows exercise the public `p=0.002` Lambda comparison
path without claiming paper-scale accuracy.

`--include-surface-learned-scaling-smoke` adds short learned d3/d5 surface rows
at `p=0.002`. This is not a paper-distance Lambda run, but it is useful for
testing whether local trained surface models beat no-flip and whether the Lambda
comparator reacts correctly to the observed distance trend.

`scripts/analyze_cascade_scaling.py` fits power laws of the form
`metric ~= c * p^m` from JSONL eval files or JSON summaries. This is the
paper-facing analysis needed for waterfall and scaling-study rows that report an
error-suppression exponent rather than only a single p-grid point. When there
are at least three positive finite points, the output also includes ordinary
least-squares `exponent_std_error`, `intercept_std_error`, and
`exponent_interval_95` fields. For raw eval JSONL files without an `experiment`
field, pass `--experiment` as fallback metadata before filtering by `--code`.

`--include-paper-target-circuit-smoke` additionally runs full-round BB144/BB288
circuit-level smoke rows using small CPU-friendly models. These rows are
comparable in code family, p-grid, and circuit-level data mode, but they are
still not paper-scale training runs.

`--include-bb72-full-round-smoke` adds a BB72 circuit-level smoke with `R=d=6`
rounds. It is useful for checking full-round circuit/data plumbing before
launching expensive BB runs.

`--include-bb72-muon-lion-smoke` adds the longer BB72 `R=d=6` learned-readout
smoke that uses the intended Muon+Lion optimizer split instead of the AdamW
fallback. It is slower on CPU, but it is the preferred local BB diagnostic before
scaling toward paper-size runs. Use `--experiment NAME` to run only one named
experiment from the assembled default/optional set.

## Visualization

A faithful, semantically-honest visualization stack for trained Cascade decoders
(trace extraction, diagnostic probes, representative recovery, attribution,
static rendering, and a relay-compatible web bundle) is documented separately in
[`cascade_visualization.md`](cascade_visualization.md).

## Known Deviations

- No author weights or author code are bundled.
- BB circuit-level scheduling uses an auditable public 7-CNOT-round Bravyi
  schedule, not private Cascade author circuits or trained weights.
- Triton backend selection is explicit (`torch`, `triton_auto`, strict
  `triton`), but no custom Triton BB kernel is registered yet; PyTorch
  roll/einsum remains the canonical reference implementation.
- A MuP-compatible width-scaling path is implemented for Cascade configs, but
  the exact author base-shape metadata is not public. The local base width is
  therefore explicit in config (`mup_base_width`) and recorded in checkpoints.
- Surface logical-support pooling now uses Stim schedule-derived detector/check
  to data-qubit scatter weights, not just detector-coordinate nearest neighbors.
  This remains an inferred reconstruction of the paper readout because the
  authors' exact implementation is not public.
- Paper-scale numerical claims are not hard-coded. Reproduce them by running
  actual training/evaluation at the required model sizes and compute budget.
