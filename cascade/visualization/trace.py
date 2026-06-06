"""Trace extraction from a trained Cascade checkpoint.

``CascadeTraceExtractor`` loads a trained model, calibrates per-layer feature
statistics on a small sample, then produces a :class:`CascadeTrace` per sample
containing learned-feature summaries and (optionally) layer-wise logical
evidence. It never retrains the decoder and never changes the model's outputs.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..eval import load_model_from_checkpoint
from ..train import resolve_device
from .config import VisualizationConfig
from .directional_flow import directional_flow_surface
from .hooks import BlockActivationCapture
from .representative_recovery import build_representative_recovery
from .metrics import (
    LayerCalibration,
    binary_uncertainty,
    fit_layer_calibration,
    node_delta_energy,
    node_energy,
    project_pca3,
)
from .schema import (
    ARTIFACT_TYPE,
    SCHEMA_VERSION,
    SEMANTIC_WARNINGS,
    CascadeTrace,
    LayerTrace,
)


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return ""
    return h.hexdigest()


def _repo_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return ""


def select_layers(num_layers: int, cfg: VisualizationConfig) -> List[int]:
    if cfg.layer_selection == "custom" and cfg.custom_layers:
        return [i for i in cfg.custom_layers if 0 <= i < num_layers]
    if cfg.layer_selection == "every_n":
        step = max(1, int(cfg.every_n))
        return list(range(0, num_layers, step))
    # "all" and "blocks" both cover every residual-stream checkpoint here.
    return list(range(num_layers))


class CascadeTraceExtractor:
    def __init__(self, viz: VisualizationConfig):
        self.viz = viz
        self.device = resolve_device(viz.device)
        self.config, self.source, self.model, self.state = load_model_from_checkpoint(
            viz.checkpoint_path, self.device, use_ema=viz.use_ema
        )
        self.model.eval()
        self.code_family = self.config.model.code_family
        self.num_blocks = len(list(self.model.blocks))
        self.num_layers = self.num_blocks + 1
        self.selected = select_layers(self.num_layers, viz)
        self.valid_mask = _to_numpy(self.model.valid_mask)[0, 0]  # [*spatial]
        self.calibrations: Dict[int, LayerCalibration] = {}
        self.logical_probe = None  # populated by attach_logical_probe (M4)
        self.edge_probe = None  # populated by attach_edge_probe (M6)
        self._missing: List[str] = []
        # Per-qubit Pauli type (0=I,1=X,2=Y,3=Z) for the most recent depolarizing
        # draw; None for the native bit-flip channel.
        self._last_pauli: Optional[np.ndarray] = None

    # -- sampling ---------------------------------------------------------- #
    def _p(self) -> Optional[float]:
        if self.viz.p is not None:
            return float(self.viz.p)
        return float(self.config.noise.p)

    def _draw_depolarizing_bb(self, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample a depolarizing (correlated X/Y/Z) code-capacity batch for a BB
        code and return ``(syndrome, labels, detectable_component)``.

        Each qubit is I w.p. 1-p, else X/Y/Z each w.p. p/3. The basis-z decoder
        detects the Z-component (Y or Z) via the X-checks; the basis-x decoder
        detects the X-component (X or Y). The full Pauli type is stashed in
        ``self._last_pauli`` so the viewer can overlay which true errors are
        basis-visible (decoded) versus basis-invisible (handled by the other
        basis), and which are Y (correlated across both bases)."""
        from cascade.bb import gf2_vector_matmul

        task = self.source.task
        geom = task.geometry
        basis = getattr(task, "basis", "z")
        nq = int(geom.spec.n)
        p = float(self._p() or 0.0)
        rng = getattr(task, "rng", None) or np.random.default_rng(self.viz.seed)
        hit = rng.random((n, nq)) < p
        which = rng.integers(1, 4, size=(n, nq))  # 1=X, 2=Y, 3=Z
        pauli = np.where(hit, which, 0).astype(np.uint8)
        if basis == "z":
            detectable = ((pauli == 2) | (pauli == 3)).astype(np.uint8)  # Y or Z
            syndrome = gf2_vector_matmul(detectable, geom.hx)
            labels = gf2_vector_matmul(detectable, geom.logicals.logical_x)
        else:
            detectable = ((pauli == 1) | (pauli == 2)).astype(np.uint8)  # X or Y
            syndrome = gf2_vector_matmul(detectable, geom.hz)
            labels = gf2_vector_matmul(detectable, geom.logicals.logical_z)
        self._last_pauli = pauli
        return (
            np.asarray(syndrome, dtype=bool),
            np.asarray(labels, dtype=bool),
            detectable.astype(bool),
        )

    def draw_samples(self, n: int) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Return (syndrome_bits [n, D], observables_true [n, O] | None, true_error | None)."""
        self._last_pauli = None
        if self.viz.sample_source == "npz" and self.viz.sample_path:
            data = np.load(self.viz.sample_path, allow_pickle=True)
            syndrome = np.asarray(data["syndrome"], dtype=bool)[:n]
            obs = np.asarray(data["observables_true"], dtype=bool)[:n] if "observables_true" in data else None
            err = np.asarray(data["true_error"], dtype=bool)[:n] if "true_error" in data else None
            return syndrome, obs, err
        if self.viz.noise_channel == "depolarizing":
            if self.code_family != "bb":
                raise NotImplementedError(
                    "depolarizing belief sampling is currently implemented for BB codes only"
                )
            return self._draw_depolarizing_bb(n)
        task = self.source.task
        out = task.sample(n, self._p())
        if len(out) == 3:  # code-capacity: (syndrome, labels, errors)
            syndrome, labels, errors = out
            return np.asarray(syndrome, dtype=bool), np.asarray(labels, dtype=bool), np.asarray(errors, dtype=bool)
        dets, obs = out
        return np.asarray(dets, dtype=bool), np.asarray(obs, dtype=bool), None

    def _tensorize(self, syndrome: np.ndarray) -> torch.Tensor:
        inputs = self.source.tensorizer.tensorize(np.asarray(syndrome, dtype=bool))
        x = torch.from_numpy(inputs).to(device=self.device, dtype=torch.float32)
        if x.ndim == 5:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        return x

    @torch.no_grad()
    def _forward_capture(
        self, x: torch.Tensor
    ) -> Tuple[np.ndarray, List[np.ndarray], List[Optional[np.ndarray]]]:
        with BlockActivationCapture(self.model) as cap:
            logits = self.model(x)
            hidden = [_to_numpy(h) for h in cap.layer_hidden_states()]
            deltas = [None if d is None else _to_numpy(d) for d in cap.block_deltas()]
            self._missing = list(dict.fromkeys(self._missing + cap.missing))
        return _to_numpy(logits), hidden, deltas

    # -- calibration ------------------------------------------------------- #
    @torch.no_grad()
    def calibrate(self, num_samples: Optional[int] = None) -> None:
        n = num_samples or max(64, min(512, self.viz.num_samples * 8))
        syndrome, _, _ = self.draw_samples(n)
        x = self._tensorize(syndrome)
        _, hidden, _ = self._forward_capture(x)
        for layer in self.selected:
            if layer < len(hidden):
                self.calibrations[layer] = fit_layer_calibration(
                    hidden[layer], self.valid_mask, fit_pca=self.viz.save_node_pca3
                )

    def attach_logical_probe(self, probe) -> None:
        self.logical_probe = probe

    def attach_edge_probe(self, probe) -> None:
        self.edge_probe = probe

    def _maybe_load_edge_probe(self):
        if self.edge_probe is not None:
            return self.edge_probe
        if self.viz.save_edge_probe and self.viz.edge_probe_path:
            from .edge_probe import EdgeProbe

            self.edge_probe = EdgeProbe.load(self.viz.edge_probe_path, self)
        return self.edge_probe

    # -- per-layer logical evidence --------------------------------------- #
    @torch.no_grad()
    def _layer_logits(self, hidden_torch: List[torch.Tensor]) -> Optional[List[np.ndarray]]:
        mode = self.viz.logical_evidence_mode
        if mode == "final_only":
            return None
        if mode == "posthoc_logical_probe" and self.logical_probe is None:
            # Fall back to applying the final head, when shape-compatible.
            mode = "final_head_on_each_layer"
        if mode == "posthoc_logical_probe" and self.logical_probe is not None:
            return [self.logical_probe.logits_for_layer(layer, hidden_torch[layer]) for layer in self.selected]
        if mode in ("final_head_on_each_layer", "native_auxiliary_heads"):
            out = []
            for layer in self.selected:
                logits = self.model.readout(hidden_torch[layer], self.model.valid_mask)
                out.append(_to_numpy(logits))
            return out
        return None

    # -- geometry + manifest ---------------------------------------------- #
    def geometry_dict(self) -> dict:
        from .surface_view import surface_geometry_dict
        from .bb_view import bb_geometry_dict

        if self.code_family == "bb":
            return bb_geometry_dict(self.source.geometry)
        return surface_geometry_dict(self.source.geometry, self.source)

    def _evidence_label(self) -> str:
        mode = self.viz.logical_evidence_mode
        if mode == "posthoc_logical_probe" and self.logical_probe is not None:
            return "post-hoc probe logical evidence"
        if mode == "final_head_on_each_layer":
            return "final readout applied to intermediate representation"
        if mode == "native_auxiliary_heads":
            return "native auxiliary logical evidence"
        return "final decision only"

    def manifest(self, available_fields: dict, geometry: dict) -> dict:
        prov = self.source.provenance(self._p()) if hasattr(self.source, "provenance") else {}
        return {
            "artifact_type": ARTIFACT_TYPE,
            "schema_version": SCHEMA_VERSION,
            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "repo_commit": _repo_commit(),
            "checkpoint_path": str(self.viz.checkpoint_path),
            "checkpoint_sha256": _sha256_file(self.viz.checkpoint_path),
            "model_config": self.config.model.__dict__,
            "visualization_config": self.viz.__dict__,
            "code_id": self.viz.code_id,
            "code_family": self.code_family,
            "data_mode": self.config.model.data_mode,
            "circuit_hash": prov.get("stim_circuit_sha256", ""),
            "geometry_hash": geometry.get("geometry_hash", getattr(self.source.geometry, "strong_id", "")),
            "noise_model": {"model": self.config.noise.model, "p": self._p(), "provenance": prov},
            "layer_indices": list(self.selected),
            "logical_evidence_mode": self.viz.logical_evidence_mode,
            "logical_evidence_label": self._evidence_label(),
            "available_fields": available_fields,
            "missing_fields": list(self._missing),
            "semantic_warnings": list(SEMANTIC_WARNINGS),
        }

    # -- main entry -------------------------------------------------------- #
    @torch.no_grad()
    def extract(self) -> List[CascadeTrace]:
        if not self.calibrations and (self.viz.save_node_energy or self.viz.save_node_pca3):
            self.calibrate()
        n = self.viz.num_samples
        syndrome, obs_true, true_error = self.draw_samples(n)
        pauli_types = self._last_pauli  # [n, n_data] of 0/1/2/3 for depolarizing, else None
        x = self._tensorize(syndrome)

        with BlockActivationCapture(self.model) as cap:
            final_logits_t = self.model(x)
            hidden_torch = cap.layer_hidden_states()
            deltas_torch = cap.block_deltas()
            conv_inputs_torch = cap.conv_inputs()
            self._missing = list(dict.fromkeys(self._missing + cap.missing))

        final_logits = _to_numpy(final_logits_t)
        if final_logits.ndim == 1:
            final_logits = final_logits.reshape(-1, 1)
        final_probs = 1.0 / (1.0 + np.exp(-final_logits))
        final_pred = final_logits > 0

        hidden = [_to_numpy(h) for h in hidden_torch]
        deltas = [None if d is None else _to_numpy(d) for d in deltas_torch]
        try:
            layer_logits = self._layer_logits(hidden_torch)
        except Exception:
            layer_logits = None
            self._missing.append("logical_probs")

        geometry = self.geometry_dict()
        detector_sites = np.asarray(geometry.get("detector_sites", []), dtype=np.int64)

        # Directional feature flow (single-tap decomposition of the geometry conv).
        flow_by_layer: Dict[int, list] = {}
        if self.viz.save_directional_flow and self.code_family == "surface":
            blocks = list(self.model.blocks)
            for layer in self.selected:
                if 1 <= layer < len(conv_inputs_torch) and conv_inputs_torch[layer] is not None:
                    res = directional_flow_surface(
                        blocks[layer - 1].conv,
                        conv_inputs_torch[layer],
                        detector_sites,
                        self.valid_mask,
                        self.viz.save_topk_messages,
                        self.device,
                    )
                    if res is not None:
                        flow_by_layer[layer] = res

        # Representative recovery overlay: r_vis = r_base(s) XOR L_flip(lambda_hat).
        base_rec = rep_final = rep_logical = rep_by_layer = None
        rep_valid = False
        if self.viz.save_representative_recovery and self.viz.base_recovery_backend != "none":
            rep = None
            try:
                rep = build_representative_recovery(
                    self.source, self.config, self._p(), self.viz.base_recovery_backend
                )
            except Exception:
                self._missing.append("representative_recovery")
            if rep is not None and rep.available:
                try:
                    lam = final_pred.astype(np.uint8)
                    rep_final, base_rec, rep_logical, base_class = rep.representative_batch(syndrome, lam)
                    rep_valid = rep.validate(syndrome, lam, rep_final)
                    if layer_logits is not None:
                        rep_by_layer = np.zeros((n, len(self.selected), rep.num_data), dtype=np.uint8)
                        for li in range(len(self.selected)):
                            class_li = (np.asarray(layer_logits[li]) > 0).astype(np.uint8)
                            rep_by_layer[:, li, :] = rep.recovery_for_class(base_rec, base_class, class_li)
                    if not rep_valid:
                        self._missing.append("representative_recovery_invalid")
                except Exception:
                    base_rec = rep_final = rep_logical = rep_by_layer = None
                    self._missing.append("representative_recovery")

        # Edge probe + soft residual defects (post-hoc diagnostic readouts).
        edge_probs_by_layer: Dict[int, np.ndarray] = {}
        residual_by_layer: Dict[int, np.ndarray] = {}
        if self.viz.save_edge_probe:
            edge_probe = None
            try:
                edge_probe = self._maybe_load_edge_probe()
            except Exception:
                self._missing.append("edge_probe")
            if edge_probe is not None:
                from .edge_probe import edge_detector_sites

                edge_probe.bind(edge_detector_sites(self.source, self.config), self.device)
                for layer in self.selected:
                    if layer < len(hidden_torch):
                        ep = edge_probe.edge_probs_for_layer(layer, hidden_torch[layer])
                        if ep is not None:
                            edge_probs_by_layer[layer] = ep
                            if self.viz.save_soft_residual_defects:
                                residual_by_layer[layer] = edge_probe.residual_defect(ep, syndrome)

        # Logical-decision attribution (saliency). Requires grad, so re-enable it
        # inside this otherwise no-grad extraction pass.
        attribution_by_layer: Dict[int, np.ndarray] = {}
        if self.viz.save_attribution and self.viz.attribution_method != "none":
            try:
                from .attribution import compute_attribution

                with torch.enable_grad():
                    attribution_by_layer = compute_attribution(
                        self.model,
                        x,
                        self.selected,
                        detector_sites,
                        num_obs=int(final_logits.shape[1]),
                        method=self.viz.attribution_method,
                        target=self.viz.attribution_target,
                        observable_index=self.viz.attribution_observable_index,
                        steps=self.viz.integrated_gradients_steps,
                    )
            except Exception:
                attribution_by_layer = {}
                self._missing.append("node_attribution")

        available = {
            "node_energy": self.viz.save_node_energy,
            "node_delta_energy": self.viz.save_node_delta_energy,
            "node_pca3": self.viz.save_node_pca3 and any(
                self.calibrations.get(l) is not None and self.calibrations[l].pca_components is not None
                for l in self.selected
            ),
            "logical_probs": layer_logits is not None,
            "top_messages": bool(flow_by_layer),
            "edge_probe_prob": bool(edge_probs_by_layer),
            "soft_residual_defect_prob": bool(residual_by_layer),
            "node_attribution": bool(attribution_by_layer),
            "representative_recovery": bool(rep_final is not None and rep_valid),
            "true_error": true_error is not None,
        }
        manifest = self.manifest(available, geometry)

        # Precompute per-layer node fields for the whole batch.
        energy_by_layer: Dict[int, np.ndarray] = {}
        delta_by_layer: Dict[int, np.ndarray] = {}
        pca_by_layer: Dict[int, Optional[np.ndarray]] = {}
        for layer in self.selected:
            calib = self.calibrations.get(layer)
            if self.viz.save_node_energy and layer < len(hidden):
                energy_by_layer[layer] = node_energy(hidden[layer], calib, self.valid_mask)
            if self.viz.save_node_delta_energy and layer < len(deltas) and deltas[layer] is not None:
                delta_by_layer[layer] = node_delta_energy(deltas[layer], calib, self.valid_mask)
            if self.viz.save_node_pca3 and calib is not None:
                pca_by_layer[layer] = project_pca3(hidden[layer], calib, self.valid_mask)

        traces: List[CascadeTrace] = []
        for i in range(n):
            layers: List[LayerTrace] = []
            for li, layer in enumerate(self.selected):
                ne = energy_by_layer.get(layer)
                de = delta_by_layer.get(layer)
                pc = pca_by_layer.get(layer)
                logits_layer = layer_logits[li][i] if layer_logits is not None else None
                probs_layer = None
                entropy = margin = None
                pred_class = None
                if logits_layer is not None:
                    probs_layer = 1.0 / (1.0 + np.exp(-np.asarray(logits_layer, dtype=np.float64)))
                    ent, mar = binary_uncertainty(probs_layer.reshape(1, -1))
                    entropy, margin = float(ent[0]), float(mar[0])
                    pred_class = (np.asarray(logits_layer) > 0).astype(np.int8)
                ep = edge_probs_by_layer.get(layer)
                resid = residual_by_layer.get(layer)
                attr = attribution_by_layer.get(layer)
                layers.append(
                    LayerTrace(
                        layer_index=int(layer),
                        layer_name="input_embedding" if layer == 0 else f"residual_block_{layer - 1}",
                        node_energy=None if ne is None else _gather_nodes(ne[i], detector_sites),
                        node_delta_energy=None if de is None else _gather_nodes(de[i], detector_sites),
                        node_pca3=None if pc is None else _gather_nodes(pc[i], detector_sites),
                        logical_logits=None if logits_layer is None else np.asarray(logits_layer, dtype=np.float32),
                        logical_probs=None if probs_layer is None else probs_layer.astype(np.float32),
                        logical_entropy=entropy,
                        logical_margin=margin,
                        predicted_logical_class=pred_class,
                        top_messages=(flow_by_layer[layer][i] if layer in flow_by_layer else None),
                        edge_probe_prob=None if ep is None else ep[i].astype(np.float32),
                        soft_residual_defect_prob=None if resid is None else resid[i].astype(np.float32),
                        node_attribution=None if attr is None else attr[i].astype(np.float32),
                    )
                )
            sample = {
                "syndrome": syndrome[i].astype(np.uint8),
                "observables_true": None if obs_true is None else obs_true[i].astype(np.uint8),
                "observables_pred": final_pred[i].astype(np.uint8),
                "logits_final": final_logits[i].astype(np.float32),
                "probs_final": final_probs[i].astype(np.float32),
                "true_error": None if true_error is None else true_error[i].astype(np.uint8),
                "pauli_types": None if pauli_types is None else pauli_types[i].astype(np.uint8),
                "base_recovery": None if base_rec is None else base_rec[i].astype(np.uint8),
                "representative_recovery_final": None if rep_final is None else rep_final[i].astype(np.uint8),
                "predicted_logical_representative": None if rep_logical is None else rep_logical[i].astype(np.uint8),
                "representative_recovery_by_layer": None if rep_by_layer is None else rep_by_layer[i].astype(np.uint8),
                "sample_source": self.viz.sample_source,
                "physical_error_rate": self._p(),
                "seed": int(self.viz.seed),
            }
            traces.append(CascadeTrace(manifest=manifest, geometry=geometry, sample=sample, layers=layers))
        return traces


def _gather_nodes(field: np.ndarray, detector_sites: np.ndarray) -> np.ndarray:
    """Gather a dense spatial field ``[*spatial(, k)]`` at detector node sites.

    Returns ``[num_detectors(, k)]`` so node arrays align with detector_coords.
    """
    if detector_sites.size == 0:
        return field.reshape(-1) if field.ndim == len(field.shape) else field
    idx = tuple(detector_sites[:, d] for d in range(detector_sites.shape[1]))
    return field[idx]
