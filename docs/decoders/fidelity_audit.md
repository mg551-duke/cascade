# Cascade Reproduction — Fidelity Audit

This document maps every implemented component of the `cascade` package to the
source detail it reproduces, and records a fidelity verdict for each. It is the
M1 deliverable of the paper-reproduction effort.

## Source Of Truth & Method

Per the agreed plan, ground truth is:

1. The repository specification in `docs/decoders/cascade.md` (the public
   description distilled from Gu et al., *Scalable Neural Decoders for Practical
   Fault-Tolerant Quantum Computation*, arXiv:2604.08358).
2. My own knowledge of the paper, used only to corroborate (1).

Because the authors did **not** release weights, training circuits, or the exact
readout/MuP base-shape, some details are **underspecified**. Those are flagged
below (U1–U6) and are reproduced as *auditable, behavior-equivalent*
reconstructions rather than bit-exact copies. Where exact fidelity is
impossible, we fall back to **behavioral proxies** (beats MWPM/BP-OSD, correct
distance/waterfall scaling) as the acceptance evidence.

Verdict legend:

- **Faithful** — matches the documented paper recipe; pinned by a test.
- **Faithful (inferred)** — matches the documented recipe, but a sub-detail is
  underspecified and reconstructed auditable.
- **Deviation** — knowingly differs from the (private) author artifact.

## Architecture

| Component | Source detail | Repo location | Verdict | Pinned by |
|---|---|---|---|---|
| Input: 2-entry binary event embedding + metadata projection | cascade.md "learned two-entry binary event embedding ... metadata channels ... projected and added" | `model.py:SurfaceInputEmbedding`, `BBInputEmbedding` | Faithful | `test_model_shapes.py` |
| Residual update `h^(l+1)=mask*(h^l + F_l(h^l)/√(2L))` | cascade.md "Mathematical Form" | `model.py:CascadeNet.forward`, `residual_scale` | Faithful | `test_fidelity.py::test_paper_residual_scale_is_inverse_sqrt_two_depth`, `::test_invalid_lattice_sites_are_masked_to_zero` |
| Block `F_l`: BN→SiLU→pointwise H→H/4, BN→SiLU→conv, BN→SiLU→pointwise H/4→H | cascade.md "Each block F_l is" | `model.py:CascadeBlock` | Faithful | `test_fidelity.py::test_block_bottleneck_structure_matches_paper` |
| Surface conv = `Conv3d(3,3,3)` | cascade.md "standard torch.nn.Conv3d with kernel (3,3,3)" | `convs.py:SurfaceConv3d` | Faithful | `test_convs.py::test_surface_conv_preserves_shape` |
| BB conv = factorized check→data→check Tanner torus conv, 3 temporal offsets | cascade.md "factorized check-to-data-to-check Tanner path" | `convs.py:BBFactorizedTorusConv` | Faithful | `test_convs.py::test_bb_direct_and_factorized_receptive_fields_match` |
| Readout: check→data scatter + logical-support pooling + MLP | cascade.md pipeline + "logical-support pooling -> MLP" | `model.py:SurfaceLogicalReadout`, `BBLogicalReadout` | Faithful (inferred, see U1) | `test_fidelity.py::test_surface_default_readout_is_logical_support_pool` |
| Loss = `BCEWithLogitsLoss` over observables | cascade.md "Training uses BCEWithLogitsLoss" | `train.py` | Faithful | `test_training_smoke.py` |

## Training Recipe

| Component | Source detail | Repo location | Verdict | Pinned by |
|---|---|---|---|---|
| Muon for matrix conv/projection weights; Lion for bias/norm/embedding/readout | cascade.md "default optimizer grouping" | `optim.py:split_muon_lion_named_parameters` | Faithful | `test_fidelity.py::test_muon_lion_partition_matches_paper_grouping`, `test_optim.py` |
| 1000-step linear warmup, 50000-step cosine to 10% | cascade.md "scheduler uses 1000-step ... cosine decay to 10%" | `optim.py:CascadeLRScheduler` | Faithful | `test_fidelity.py::test_scheduler_warmup_then_cosine_to_final_fraction` |
| Defaults: Muon 3e-3, Lion 2e-4, wd 3e-3, EMA 0.9998, bf16, clip, batch 3328, 80k steps | cascade.md "Defaults are ..." | `config.py:TrainConfig` | Faithful | config dataclass defaults |
| Curriculum: bootstrap_p → linear anneal → target_p | cascade.md "trains at bootstrap_p, linearly anneals ... then target" | `config.py:curriculum_p` | Faithful | `test_fidelity.py::test_curriculum_p_bootstrap_anneal_target_stages` |
| MuP: zero-init readout, logits scaled base/width, hidden-matrix LR scaled | cascade.md "model.parameterization: mup ... scaled by base/current width" | `model.py:MupReadoutLinear`, `optim.py:mup_learning_rate_scale` | Faithful (inferred, see U3) | `test_optim.py::test_mup_scales_hidden_matrix_learning_rates`, `test_model_shapes.py` |

## Data Generation

| Component | Source detail | Repo location | Verdict | Pinned by |
|---|---|---|---|---|
| Surface: Stim `rotated_memory_x/z`, 4 circuit-depolarizing args = p | cascade.md "Surface Codes" | `surface.py:SurfaceStimTask`, `config.py:NoiseConfig` | Faithful | `test_surface_tensorizer.py` |
| BB CSS `H_X=[A|B]`, `H_Z=[B^T|A^T]`, GF(2), k check | cascade.md "BB/Gross Codes" | `bb.py:bb_css_matrices`, `BBCodeGeometry` | Faithful | `test_bb_geometry.py` |
| BB code-capacity sampling + logical labels | cascade.md "directly samples data-qubit errors" | `bb.py:BBCodeCapacityTask` | Faithful | `test_bb_geometry.py` |
| BB circuit-level syndrome-extraction schedule | cascade.md "public 7-CNOT-round ... Bravyi" | `bb.py:build_bb_circuit_level_circuit` | **Deviation (see U2)** | `test_sinter_adapter.py` |

## Evaluation

| Component | Source detail | Repo location | Verdict | Pinned by |
|---|---|---|---|---|
| Predict `logits>0`; block + per-observable failures | cascade.md "Evaluation" | `metrics.py:aggregate_counts_with_confidence_mode` | Faithful | `test_metrics.py` |
| `P_L/cycle = (1 - (2(1-P_block)^(1/k) - 1)^(1/R))/2` | cascade.md "Evaluation" formula | `metrics.py:logical_error_per_cycle` | Faithful | `test_fidelity.py::test_logical_error_per_cycle_*` |
| Wilson intervals, confidence/postselection, reliability bins | cascade.md "Evaluation" | `metrics.py` | Faithful | `test_metrics.py` |
| Power-law / Lambda scaling fits | cascade.md "Paper Comparison" | `scaling.py`, `compare.py` | Faithful | `test_scaling.py`, `test_compare.py` |

## Underspecified Details (flagged, reconstructed auditable)

- **U1 — Surface logical-support readout scatter.** The paper's exact
  check/data→logical pooling is not public. Repo derives scatter weights from the
  flattened Stim schedule (`DETECTOR` record targets → measured qubits, CX
  adjacency). *Impact:* may cap absolute accuracy; validated behaviorally by
  beating MWPM (M4).
- **U2 — BB syndrome-extraction circuit.** Author circuits are private. Repo uses
  the Apache-2.0 Bravyi 7-CNOT schedule. *Impact:* absolute BB `P_L` differs from
  the author circuit; validated by beating BP-OSD on the **same** circuit (M5).
- **U3 — MuP base-shape.** Exact author base-shape file not public; repo uses an
  explicit `mup_base_width` recorded in checkpoints.
- **U4 — Per-figure model sizes (L, H).** Extended-data implies `L≈d`, `H≤512`;
  `configs/cascade/paper/` encodes best-effort sizes.
- **U5 — Baseline decoder configs.** Paper's MWPM/correlated-MWPM/Tesseract/BP-OSD
  settings are not all specified. M2 implements auditable baselines in
  `cascade.baselines`: MWPM via `pymatching` (graphlike DEM) for surface, and
  BP-OSD via `ldpc` (`product_sum`, `max_iter=30`, `osd_cs`, `osd_order=7`) for
  BB. Both decode the *same* Stim DEM/circuit as Cascade. Correlated-MWPM and
  Tesseract are not reproduced; the comparison is against MWPM (surface) and
  BP-OSD (BB), which are the decoders the paper's headline claims target.
- **U6 — Triton BB kernel.** Throughput claims use a custom kernel; repo ships a
  provenance-recording hook with a PyTorch reference fallback.

## Deviations Summary

The only knowing deviation that affects *measured numbers* is **U2** (BB
circuit). **U1** is an inferred-but-auditable reconstruction. All other items are
configuration/throughput concerns that do not change decoder correctness. None
of the deviations hard-code or fake paper results.

## Behavioral-Fidelity Acceptance Strategy

Because U1/U2 prevent bit-exact reproduction, fidelity is accepted via:

1. **Structure tests** (this file's "Pinned by" column) — the recipe is exactly
   the documented one.
2. **Beats-baseline** — Cascade must beat MWPM (surface) and BP-OSD (BB) on
   identical shots/circuits (M2/M4/M5).
3. **Correct scaling** — surface `Lambda ≥ 8.4` and BB waterfall exponent
   consistent with the paper (M4/M5), with extrapolation explicitly labeled.

## Reproducing The Audit

```bash
. .venv/bin/activate
pytest tests/decoders/cascade/test_fidelity.py -v   # M1 fidelity locks
pytest tests/decoders/cascade                        # full decoder suite
```
