"""Tests for Gate 3: template unit-vector normalization and seed determinism."""

from __future__ import annotations

import numpy as np

from boltz_invariants_gate.determinism_gate import (
    compute_template_unit_vectors,
    kabsch_rmsd,
    validate_seed_determinism,
    validate_template_unit_vectors,
)
from tests.fixtures import (
    atoms_to_structure,
    build_canonical_l_helix_atoms,
    build_valid_template_frames,
)


def test_valid_template_unit_vectors_and_frames_pass() -> None:
    rots, trans, ca = build_valid_template_frames(num_tokens=10, seed=7)
    unit_vecs = compute_template_unit_vectors(rots, trans, ca, buggy_axis=False)

    report = validate_template_unit_vectors(unit_vecs, frame_rot=rots)
    assert report.passed is True
    assert report.violations == ()
    assert abs(report.metrics["mean_norm"] - 1.0) < 1e-5
    assert report.metrics["max_norm_error"] < 1e-5


def test_wrong_axis_singleton_normalization_detected() -> None:
    """Boltz #747: normalizing along trailing singleton axis collapses vectors to +/-1."""
    rots, trans, ca = build_valid_template_frames(num_tokens=8, seed=11)
    buggy_vecs = compute_template_unit_vectors(rots, trans, ca, buggy_axis=True)

    report = validate_template_unit_vectors(buggy_vecs, frame_rot=rots)
    assert report.passed is False
    assert any(v.code == "TEMPLATE_UNIT_VECTOR_WRONG_AXIS_SIGN_COLLAPSE" for v in report.violations)
    assert abs(report.metrics["mean_norm"] - np.sqrt(3.0)) < 1e-4
    assert all(v.issue_ref == "jwohlwend/boltz#747" for v in report.violations)


def test_wrong_axis_transposed_normalization_detected() -> None:
    """Catch normalizing across the token axis (axis=-2) instead of the 3D vector axis."""
    rng = np.random.default_rng(19)
    raw = rng.normal(size=(1, 6, 6, 3))
    norms_wrong_axis = np.linalg.norm(raw, axis=-2, keepdims=True)
    bad = raw / norms_wrong_axis

    report = validate_template_unit_vectors(bad)
    assert report.passed is False
    assert any(v.code == "TEMPLATE_UNIT_VECTOR_WRONG_AXIS_TRANSPOSED" for v in report.violations)


def test_improper_template_frame_reflection_detected() -> None:
    rots, trans, ca = build_valid_template_frames(num_tokens=5, seed=3)
    unit_vecs = compute_template_unit_vectors(rots, trans, ca, buggy_axis=False)
    bad_rots = rots.copy()
    bad_rots[0, 2, :, 0] *= -1.0  # det = -1 (reflection)

    report = validate_template_unit_vectors(unit_vecs, frame_rot=bad_rots)
    assert report.passed is False
    assert any(v.code == "TEMPLATE_FRAME_IMPROPER_DET" for v in report.violations)


def test_seed_determinism_identical_runs_pass() -> None:
    struct = atoms_to_structure(build_canonical_l_helix_atoms())
    conf = {"confidence_score": 0.9125, "ptm": 0.884, "plddt": [92.5, 91.0, 90.2]}
    report = validate_seed_determinism(
        struct,
        struct,
        solo_confidence=conf,
        batch_confidence=dict(conf),
    )
    assert report.passed is True
    assert report.metrics["raw_rmsd"] == 0.0
    assert report.metrics["kabsch_rmsd"] == 0.0
    assert report.metrics["max_confidence_abs_diff"] == 0.0


def test_seed_determinism_batch_conformational_and_confidence_drift_detected() -> None:
    """Boltz #740: folder/batch RNG drift alters coordinates and confidence under same seed."""
    struct = atoms_to_structure(build_canonical_l_helix_atoms())
    rng = np.random.default_rng(123)
    drifted_coords = struct.coords + rng.normal(scale=0.35, size=struct.coords.shape)

    solo_conf = {"confidence_score": 0.91, "plddt": [92.0, 91.0, 90.0]}
    batch_conf = {"confidence_score": 0.84, "plddt": [85.0, 88.0, 82.0]}

    report = validate_seed_determinism(
        struct.coords,
        drifted_coords,
        solo_confidence=solo_conf,
        batch_confidence=batch_conf,
    )
    assert report.passed is False
    codes = {v.code for v in report.violations}
    assert "DETERMINISM_CONFORMATION_DRIFT" in codes
    assert "DETERMINISM_CONFIDENCE_DRIFT" in codes
    assert report.metrics["kabsch_rmsd"] > 0.1


def test_kabsch_rmsd_distinguishes_rigid_rotation_from_conformation_drift() -> None:
    struct = atoms_to_structure(build_canonical_l_helix_atoms())
    angle = np.deg2rad(47.0)
    rot_z = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rotated = struct.coords @ rot_z.T + np.array([4.0, -2.5, 1.2])
    assert kabsch_rmsd(struct.coords, rotated) < 1e-12

    # Strict frame-identity check flags the rigid shift, while conformational-only mode passes.
    strict_report = validate_seed_determinism(
        struct.coords,
        rotated,
        require_frame_identity=True,
    )
    assert strict_report.passed is False
    assert any(v.code == "DETERMINISM_COORD_DRIFT" for v in strict_report.violations)

    frame_invariant_report = validate_seed_determinism(
        struct.coords,
        rotated,
        require_frame_identity=False,
    )
    assert frame_invariant_report.passed is True
