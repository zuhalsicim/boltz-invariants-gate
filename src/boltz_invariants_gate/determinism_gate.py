"""Gate 3: Template unit-vector normalization and seed-determinism invariants.

Catches:
- Wrong-axis normalization of template direction vectors in ``TemplateModule``
  and ``TemplateV2Module`` (Boltz #747), where ``norm`` on the trailing
  singleton dimension of ``(..., 3, 1)`` reduces each coordinate to ``+/-1``
  (yielding L2 norm ``sqrt(3)`` instead of ``1``), as well as transposed-axis
  normalization and non-orthonormal template frames.
- Solo-vs-batch prediction drift under fixed ``--seed`` (Boltz #740), measured
  via raw coordinate max-abs-diff, raw RMSD, Kabsch-aligned conformational
  RMSD, and confidence/pLDDT drift.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from boltz_invariants_gate.geometry_gate import StructureData, parse_structure_file
from boltz_invariants_gate.models import GateReport, Violation

TEMPLATE_GATE_NAME = "template_unit_vector_gate"
DETERMINISM_GATE_NAME = "seed_determinism_gate"


def compute_template_unit_vectors(
    frame_rot: ArrayLike,
    frame_t: ArrayLike,
    ca_coords: ArrayLike,
    *,
    buggy_axis: bool = False,
) -> NDArray[np.float64]:
    """Compute pairwise C-alpha unit direction vectors in local template frames.

    Matches Boltz ``TemplateModule`` / ``TemplateV2Module`` geometry:
    ``vector[..., i, j, :, 0] = R_j^T (ca_i - t_j)``.

    Parameters
    ----------
    frame_rot:
        Rotation matrices of shape ``(..., N, 3, 3)``.
    frame_t:
        Frame translations of shape ``(..., N, 3)``.
    ca_coords:
        Template C-alpha coordinates of shape ``(..., N, 3)``.
    buggy_axis:
        When False (correct), normalizes along the 3D coordinate axis
        (``axis=-2`` on ``(..., N, N, 3, 1)``), giving ``||u||_2 == 1``.
        When True, reproduces Boltz #747 by normalizing along ``axis=-1``
        before squeezing the trailing singleton dimension, collapsing non-zero
        components to ``+/-1`` with L2 norm ``sqrt(3)``.
    """
    rot = np.asarray(frame_rot, dtype=np.float64)
    trans = np.asarray(frame_t, dtype=np.float64)
    coords = np.asarray(ca_coords, dtype=np.float64)

    if rot.ndim < 3 or rot.shape[-2:] != (3, 3):
        msg = f"frame_rot must have shape (..., N, 3, 3), got {rot.shape}."
        raise ValueError(msg)
    if trans.ndim < 2 or trans.shape[-1] != 3:
        msg = f"frame_t must have shape (..., N, 3), got {trans.shape}."
        raise ValueError(msg)
    if coords.shape != trans.shape:
        msg = f"ca_coords shape {coords.shape} must match frame_t shape {trans.shape}."
        raise ValueError(msg)

    # Expand to broadcast (..., i, j, 3, 1) matching trunkv2.py lines 320-326.
    rot_t = np.swapaxes(np.expand_dims(rot, axis=-4), -1, -2)  # (..., 1, N, 3, 3)
    t_col = np.expand_dims(np.expand_dims(trans, axis=-3), axis=-1)  # (..., 1, N, 3, 1)
    ca_col = np.expand_dims(np.expand_dims(coords, axis=-2), axis=-1)  # (..., N, 1, 3, 1)

    vector = np.matmul(rot_t, ca_col - t_col)  # (..., N, N, 3, 1)
    norm_axis = -1 if buggy_axis else -2
    norm = np.linalg.norm(vector, axis=norm_axis, keepdims=True)
    safe_denom = np.where(norm > 0.0, norm, 1.0)
    unit_vector = np.where(norm > 0.0, vector / safe_denom, np.zeros_like(vector))
    result: NDArray[np.float64] = np.squeeze(unit_vector, axis=-1)
    return result


def validate_template_unit_vectors(
    unit_vectors: ArrayLike,
    *,
    pair_mask: ArrayLike | None = None,
    frame_rot: ArrayLike | None = None,
    frame_mask: ArrayLike | None = None,
    atol: float = 1e-4,
) -> GateReport:
    """Verify template direction vectors are unit-normalized along the 3D vector axis."""
    u = np.asarray(unit_vectors, dtype=np.float64)
    violations: list[Violation] = []

    if u.ndim < 2 or u.shape[-1] != 3:
        return GateReport(
            gate=TEMPLATE_GATE_NAME,
            passed=False,
            violations=(
                Violation(
                    code="TEMPLATE_UNIT_VECTOR_BAD_SHAPE",
                    gate=TEMPLATE_GATE_NAME,
                    issue_ref="jwohlwend/boltz#747",
                    message=(
                        f"Expected unit_vectors with trailing 3D axis (..., 3), "
                        f"got shape {u.shape}."
                    ),
                ),
            ),
        )

    if not np.all(np.isfinite(u)):
        bad = int(np.sum(~np.all(np.isfinite(u), axis=-1)))
        violations.append(
            Violation(
                code="TEMPLATE_UNIT_VECTOR_NON_FINITE",
                gate=TEMPLATE_GATE_NAME,
                issue_ref="jwohlwend/boltz#747",
                message=f"Template unit_vectors contain {bad} non-finite 3D entries.",
                details={"non_finite_count": bad},
            )
        )
        return GateReport(
            gate=TEMPLATE_GATE_NAME,
            passed=False,
            violations=tuple(violations),
            metrics={"checked_vectors": 0},
        )

    # Validate optional frame rotation matrices R in SO(3).
    frames_checked = 0
    if frame_rot is not None:
        rot = np.asarray(frame_rot, dtype=np.float64)
        if rot.ndim < 3 or rot.shape[-2:] != (3, 3):
            violations.append(
                Violation(
                    code="TEMPLATE_FRAME_BAD_SHAPE",
                    gate=TEMPLATE_GATE_NAME,
                    message=f"Expected frame_rot shape (..., N, 3, 3), got {rot.shape}.",
                )
            )
        elif not np.all(np.isfinite(rot)):
            violations.append(
                Violation(
                    code="TEMPLATE_FRAME_NON_FINITE",
                    gate=TEMPLATE_GATE_NAME,
                    message="Template frame_rot contains NaN or Inf values.",
                )
            )
        else:
            fmask = (
                np.asarray(frame_mask, dtype=bool)
                if frame_mask is not None
                else np.ones(rot.shape[:-2], dtype=bool)
            )
            active_rot = rot[fmask]
            frames_checked = int(active_rot.shape[0])
            if frames_checked > 0:
                eye = np.eye(3, dtype=np.float64)
                rtr = np.matmul(np.swapaxes(active_rot, -1, -2), active_rot)
                ortho_err = np.linalg.norm(rtr - eye, ord="fro", axis=(-2, -1))
                max_ortho_err = float(np.max(ortho_err))
                if max_ortho_err > atol:
                    bad_frames = int(np.sum(ortho_err > atol))
                    violations.append(
                        Violation(
                            code="TEMPLATE_FRAME_NON_ORTHONORMAL",
                            gate=TEMPLATE_GATE_NAME,
                            message=(
                                f"{bad_frames}/{frames_checked} template frames violate "
                                f"R^T R = I (max Frobenius error {max_ortho_err:.3e} > {atol:.1e})."
                            ),
                            details={
                                "bad_frame_count": bad_frames,
                                "max_ortho_error": max_ortho_err,
                            },
                        )
                    )
                dets = np.linalg.det(active_rot)
                max_det_err = float(np.max(np.abs(dets - 1.0)))
                if max_det_err > atol:
                    bad_det = int(np.sum(np.abs(dets - 1.0) > atol))
                    violations.append(
                        Violation(
                            code="TEMPLATE_FRAME_IMPROPER_DET",
                            gate=TEMPLATE_GATE_NAME,
                            message=(
                                f"{bad_det}/{frames_checked} template frames have det(R) != +1 "
                                f"(max |det(R) - 1| = {max_det_err:.3e})."
                            ),
                            details={
                                "bad_frame_count": bad_det,
                                "max_det_error": max_det_err,
                            },
                        )
                    )

    # Determine active vectors to check (exclude self-pairs i==j on square pair grids).
    spatial_shape = u.shape[:-1]
    if pair_mask is not None:
        active_mask = np.asarray(pair_mask, dtype=bool)
        if active_mask.shape != spatial_shape:
            violations.append(
                Violation(
                    code="TEMPLATE_MASK_SHAPE_MISMATCH",
                    gate=TEMPLATE_GATE_NAME,
                    message=(
                        f"pair_mask shape {active_mask.shape} does not match "
                        f"unit_vectors grid shape {spatial_shape}."
                    ),
                )
            )
            return GateReport(
                gate=TEMPLATE_GATE_NAME,
                passed=False,
                violations=tuple(violations),
            )
    else:
        active_mask = np.ones(spatial_shape, dtype=bool)
        if u.ndim >= 3 and u.shape[-2] == u.shape[-3]:
            n_tok = u.shape[-2]
            diag = np.eye(n_tok, dtype=bool)
            active_mask = np.broadcast_to(~diag, spatial_shape).copy()

    norms = np.linalg.norm(u, axis=-1)
    nonzero_mask = active_mask & (norms > 0.0)
    active_vecs = u[nonzero_mask]
    active_norms = norms[nonzero_mask]

    checked_vectors = int(active_norms.shape[0])
    if checked_vectors == 0:
        return GateReport(
            gate=TEMPLATE_GATE_NAME,
            passed=all(v.severity != "error" for v in violations),
            violations=tuple(violations),
            metrics={
                "checked_vectors": 0,
                "frames_checked": frames_checked,
                "max_norm_error": 0.0,
            },
        )

    norm_errors = np.abs(active_norms - 1.0)
    max_norm_error = float(np.max(norm_errors))
    mean_norm = float(np.mean(active_norms))

    if max_norm_error > atol:
        bad_count = int(np.sum(norm_errors > atol))
        # Signature 1 (exact Boltz #747): componentwise sign collapse where |u_k| in {0, 1}
        # and L2 norm equals sqrt(2) or sqrt(3).
        abs_comps = np.abs(active_vecs)
        is_sign_like = np.all((abs_comps < atol) | (np.abs(abs_comps - 1.0) < atol), axis=-1)
        sign_collapsed_count = int(np.sum(is_sign_like & (active_norms > 1.0 + atol)))

        # Signature 2: normalized along axis=-2 (across tokens) instead of axis=-1 (3D vector).
        cross_axis_norm = np.linalg.norm(u, axis=-2)
        cross_axis_is_unit = u.shape[-2] > 1 and bool(
            np.all(np.abs(cross_axis_norm[cross_axis_norm > 0.0] - 1.0) < atol)
        )

        if sign_collapsed_count > 0:
            violations.append(
                Violation(
                    code="TEMPLATE_UNIT_VECTOR_WRONG_AXIS_SIGN_COLLAPSE",
                    gate=TEMPLATE_GATE_NAME,
                    location="unit_vectors",
                    issue_ref="jwohlwend/boltz#747",
                    message=(
                        f"{sign_collapsed_count}/{checked_vectors} template vectors collapsed "
                        f"to componentwise +/-1 signs (mean ||u||_2 = {mean_norm:.4f}, "
                        f"max |norm - 1| = {max_norm_error:.4f}); indicates normalization along "
                        f"the trailing singleton axis instead of the 3D vector axis."
                    ),
                    details={
                        "checked_vectors": checked_vectors,
                        "sign_collapsed_count": sign_collapsed_count,
                        "mean_norm": round(mean_norm, 6),
                        "max_norm_error": round(max_norm_error, 6),
                    },
                )
            )
        elif cross_axis_is_unit:
            violations.append(
                Violation(
                    code="TEMPLATE_UNIT_VECTOR_WRONG_AXIS_TRANSPOSED",
                    gate=TEMPLATE_GATE_NAME,
                    location="unit_vectors",
                    issue_ref="jwohlwend/boltz#747",
                    message=(
                        f"Template vectors are unit-normalized along axis=-2 instead of "
                        f"the 3D vector axis=-1 ({bad_count}/{checked_vectors} vectors fail "
                        f"||u||_2 = 1; max error {max_norm_error:.4f})."
                    ),
                    details={
                        "checked_vectors": checked_vectors,
                        "bad_count": bad_count,
                        "mean_norm": round(mean_norm, 6),
                        "max_norm_error": round(max_norm_error, 6),
                    },
                )
            )
        else:
            violations.append(
                Violation(
                    code="TEMPLATE_UNIT_VECTOR_NORM_DRIFT",
                    gate=TEMPLATE_GATE_NAME,
                    location="unit_vectors",
                    issue_ref="jwohlwend/boltz#747",
                    message=(
                        f"{bad_count}/{checked_vectors} template direction vectors violate "
                        f"||u||_2 = 1 (mean norm {mean_norm:.4f}, "
                        f"max |norm - 1| = {max_norm_error:.4e} > {atol:.1e})."
                    ),
                    details={
                        "checked_vectors": checked_vectors,
                        "bad_count": bad_count,
                        "mean_norm": round(mean_norm, 6),
                        "max_norm_error": round(max_norm_error, 6),
                    },
                )
            )

    passed = all(v.severity != "error" for v in violations)
    return GateReport(
        gate=TEMPLATE_GATE_NAME,
        passed=passed,
        violations=tuple(violations),
        metrics={
            "checked_vectors": checked_vectors,
            "frames_checked": frames_checked,
            "mean_norm": round(mean_norm, 6),
            "max_norm_error": round(max_norm_error, 6),
        },
    )


def kabsch_rmsd(coords_a: ArrayLike, coords_b: ArrayLike) -> float:
    """Compute exact optimal rigid-body (proper SE(3) rotation) Kabsch RMSD."""
    a = np.asarray(coords_a, dtype=np.float64)
    b = np.asarray(coords_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        msg = f"Expected matching (N, 3) coordinate arrays, got {a.shape} and {b.shape}."
        raise ValueError(msg)
    if a.shape[0] == 0:
        return 0.0

    a_centered = a - np.mean(a, axis=0, keepdims=True)
    b_centered = b - np.mean(b, axis=0, keepdims=True)

    cov = a_centered.T @ b_centered
    u, _, vt = np.linalg.svd(cov)
    d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    a_aligned = a_centered @ rot.T
    diff = a_aligned - b_centered
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _extract_coords_and_keys(
    obj: StructureData | str | Path | ArrayLike,
) -> tuple[NDArray[np.float64], tuple[tuple[str, int, str], ...] | None]:
    if isinstance(obj, StructureData):
        return obj.coords, tuple(a.key for a in obj.atoms)
    if isinstance(obj, (str, Path)):
        parsed = parse_structure_file(obj)
        return parsed.coords, tuple(a.key for a in parsed.atoms)
    arr = np.asarray(obj, dtype=np.float64)
    return arr, None


def validate_seed_determinism(
    solo: StructureData | str | Path | ArrayLike,
    batch: StructureData | str | Path | ArrayLike,
    *,
    solo_confidence: Mapping[str, Any] | ArrayLike | None = None,
    batch_confidence: Mapping[str, Any] | ArrayLike | None = None,
    max_coord_abs_diff: float = 1e-4,
    max_rmsd: float = 1e-4,
    max_kabsch_rmsd: float = 1e-4,
    max_confidence_abs_diff: float = 1e-4,
    require_frame_identity: bool = True,
) -> GateReport:
    """Compare solo-run vs folder/batch-run predictions under identical seeds.

    Catches Boltz #740 where passing a folder of inputs with ``--seed`` causes
    order-dependent RNG state drift compared to predicting the same target alone.
    """
    coords_a, keys_a = _extract_coords_and_keys(solo)
    coords_b, keys_b = _extract_coords_and_keys(batch)
    violations: list[Violation] = []

    if coords_a.ndim != 2 or coords_a.shape[1] != 3 or coords_b.ndim != 2 or coords_b.shape[1] != 3:
        return GateReport(
            gate=DETERMINISM_GATE_NAME,
            passed=False,
            violations=(
                Violation(
                    code="DETERMINISM_BAD_COORD_SHAPE",
                    gate=DETERMINISM_GATE_NAME,
                    issue_ref="jwohlwend/boltz#740",
                    message=(
                        f"Expected (N, 3) coordinates for both runs, "
                        f"got {coords_a.shape} and {coords_b.shape}."
                    ),
                ),
            ),
        )

    if coords_a.shape[0] != coords_b.shape[0]:
        return GateReport(
            gate=DETERMINISM_GATE_NAME,
            passed=False,
            violations=(
                Violation(
                    code="DETERMINISM_ATOM_COUNT_MISMATCH",
                    gate=DETERMINISM_GATE_NAME,
                    issue_ref="jwohlwend/boltz#740",
                    message=(
                        f"Solo run has {coords_a.shape[0]} atoms while batch run has "
                        f"{coords_b.shape[0]} atoms."
                    ),
                    details={
                        "solo_atoms": int(coords_a.shape[0]),
                        "batch_atoms": int(coords_b.shape[0]),
                    },
                ),
            ),
        )

    if keys_a is not None and keys_b is not None and keys_a != keys_b:
        first_diff = next(
            i for i, (ka, kb) in enumerate(zip(keys_a, keys_b, strict=True)) if ka != kb
        )
        violations.append(
            Violation(
                code="DETERMINISM_ATOM_ORDER_MISMATCH",
                gate=DETERMINISM_GATE_NAME,
                location=f"atom[{first_diff}]",
                issue_ref="jwohlwend/boltz#740",
                message=(
                    f"Atom ordering diverged at index {first_diff}: "
                    f"solo={keys_a[first_diff]} vs batch={keys_b[first_diff]}."
                ),
                details={
                    "first_diff_index": first_diff,
                    "solo_atom": list(keys_a[first_diff]),
                    "batch_atom": list(keys_b[first_diff]),
                },
            )
        )

    diff = coords_a - coords_b
    coord_max_abs = float(np.max(np.abs(diff))) if coords_a.shape[0] > 0 else 0.0
    raw_rmsd = (
        float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))) if coords_a.shape[0] > 0 else 0.0
    )
    aligned_rmsd = kabsch_rmsd(coords_a, coords_b)

    if aligned_rmsd > max_kabsch_rmsd:
        violations.append(
            Violation(
                code="DETERMINISM_CONFORMATION_DRIFT",
                gate=DETERMINISM_GATE_NAME,
                location="coordinates",
                issue_ref="jwohlwend/boltz#740",
                message=(
                    f"Solo vs batch prediction diverged conformationally under fixed seed "
                    f"(Kabsch RMSD {aligned_rmsd:.4f} A > {max_kabsch_rmsd:.4f} A; "
                    f"raw RMSD {raw_rmsd:.4f} A)."
                ),
                details={
                    "kabsch_rmsd": round(aligned_rmsd, 6),
                    "raw_rmsd": round(raw_rmsd, 6),
                    "max_coord_abs_diff": round(coord_max_abs, 6),
                    "threshold": max_kabsch_rmsd,
                },
            )
        )
    elif require_frame_identity and (coord_max_abs > max_coord_abs_diff or raw_rmsd > max_rmsd):
        violations.append(
            Violation(
                code="DETERMINISM_COORD_DRIFT",
                gate=DETERMINISM_GATE_NAME,
                location="coordinates",
                issue_ref="jwohlwend/boltz#740",
                message=(
                    f"Solo vs batch coordinates drifted under fixed seed "
                    f"(max abs diff {coord_max_abs:.4e} A, raw RMSD {raw_rmsd:.4e} A; "
                    f"Kabsch RMSD {aligned_rmsd:.4e} A)."
                ),
                details={
                    "raw_rmsd": round(raw_rmsd, 6),
                    "kabsch_rmsd": round(aligned_rmsd, 6),
                    "max_coord_abs_diff": round(coord_max_abs, 6),
                    "max_coord_abs_threshold": max_coord_abs_diff,
                    "max_rmsd_threshold": max_rmsd,
                },
            )
        )

    # Compare optional confidence metrics / pLDDT arrays.
    conf_max_abs: float | None = None
    if solo_confidence is not None or batch_confidence is not None:
        if solo_confidence is None or batch_confidence is None:
            violations.append(
                Violation(
                    code="DETERMINISM_CONFIDENCE_MISSING",
                    gate=DETERMINISM_GATE_NAME,
                    location="confidence",
                    issue_ref="jwohlwend/boltz#740",
                    message="Both solo_confidence and batch_confidence must be provided together.",
                )
            )
        elif isinstance(solo_confidence, Mapping) and isinstance(batch_confidence, Mapping):
            common_keys = sorted(set(solo_confidence.keys()) & set(batch_confidence.keys()))
            missing_keys = sorted(set(solo_confidence.keys()) ^ set(batch_confidence.keys()))
            if missing_keys:
                violations.append(
                    Violation(
                        code="DETERMINISM_CONFIDENCE_KEYS_MISMATCH",
                        gate=DETERMINISM_GATE_NAME,
                        location="confidence",
                        issue_ref="jwohlwend/boltz#740",
                        message=f"Confidence payloads have mismatched keys: {missing_keys}.",
                        details={"mismatched_keys": missing_keys},
                    )
                )
            max_seen = 0.0
            for key in common_keys:
                va = solo_confidence[key]
                vb = batch_confidence[key]
                if isinstance(va, (int, float, np.number)) and isinstance(
                    vb, (int, float, np.number)
                ):
                    delta = abs(float(va) - float(vb))
                    max_seen = max(max_seen, delta)
                    if delta > max_confidence_abs_diff:
                        violations.append(
                            Violation(
                                code="DETERMINISM_CONFIDENCE_DRIFT",
                                gate=DETERMINISM_GATE_NAME,
                                location=f"confidence.{key}",
                                issue_ref="jwohlwend/boltz#740",
                                message=(
                                    f"Confidence metric '{key}' drifted by {delta:.4e} "
                                    f"(solo={float(va):.6f}, batch={float(vb):.6f}; "
                                    f"threshold {max_confidence_abs_diff:.1e})."
                                ),
                                details={
                                    "metric": key,
                                    "solo": float(va),
                                    "batch": float(vb),
                                    "abs_diff": delta,
                                },
                            )
                        )
                elif isinstance(va, (list, tuple, np.ndarray)) and isinstance(
                    vb, (list, tuple, np.ndarray)
                ):
                    arr_a = np.asarray(va, dtype=np.float64)
                    arr_b = np.asarray(vb, dtype=np.float64)
                    if arr_a.shape != arr_b.shape:
                        violations.append(
                            Violation(
                                code="DETERMINISM_CONFIDENCE_SHAPE_MISMATCH",
                                gate=DETERMINISM_GATE_NAME,
                                location=f"confidence.{key}",
                                issue_ref="jwohlwend/boltz#740",
                                message=(
                                    f"Confidence array '{key}' shape mismatch: "
                                    f"{arr_a.shape} vs {arr_b.shape}."
                                ),
                            )
                        )
                    elif arr_a.size > 0:
                        delta = float(np.max(np.abs(arr_a - arr_b)))
                        max_seen = max(max_seen, delta)
                        if delta > max_confidence_abs_diff:
                            violations.append(
                                Violation(
                                    code="DETERMINISM_CONFIDENCE_DRIFT",
                                    gate=DETERMINISM_GATE_NAME,
                                    location=f"confidence.{key}",
                                    issue_ref="jwohlwend/boltz#740",
                                    message=(
                                        f"Confidence array '{key}' drifted by max {delta:.4e} "
                                        f"(threshold {max_confidence_abs_diff:.1e})."
                                    ),
                                    details={"metric": key, "max_abs_diff": delta},
                                )
                            )
            conf_max_abs = max_seen
        else:
            arr_a = np.asarray(solo_confidence, dtype=np.float64)
            arr_b = np.asarray(batch_confidence, dtype=np.float64)
            if arr_a.shape != arr_b.shape:
                violations.append(
                    Violation(
                        code="DETERMINISM_CONFIDENCE_SHAPE_MISMATCH",
                        gate=DETERMINISM_GATE_NAME,
                        location="confidence",
                        issue_ref="jwohlwend/boltz#740",
                        message=f"Confidence shape mismatch: {arr_a.shape} vs {arr_b.shape}.",
                    )
                )
            elif arr_a.size > 0:
                conf_max_abs = float(np.max(np.abs(arr_a - arr_b)))
                if conf_max_abs > max_confidence_abs_diff:
                    violations.append(
                        Violation(
                            code="DETERMINISM_CONFIDENCE_DRIFT",
                            gate=DETERMINISM_GATE_NAME,
                            location="confidence",
                            issue_ref="jwohlwend/boltz#740",
                            message=(
                                f"Confidence values drifted by max {conf_max_abs:.4e} "
                                f"(threshold {max_confidence_abs_diff:.1e})."
                            ),
                            details={"max_abs_diff": conf_max_abs},
                        )
                    )

    passed = all(v.severity != "error" for v in violations)
    return GateReport(
        gate=DETERMINISM_GATE_NAME,
        passed=passed,
        violations=tuple(violations),
        metrics={
            "atom_count": int(coords_a.shape[0]),
            "raw_rmsd": round(raw_rmsd, 6),
            "kabsch_rmsd": round(aligned_rmsd, 6),
            "max_coord_abs_diff": round(coord_max_abs, 6),
            "max_confidence_abs_diff": (
                round(conf_max_abs, 6) if conf_max_abs is not None else None
            ),
        },
    )
