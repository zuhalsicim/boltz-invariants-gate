"""Tests for Gate 1: Boltz input schema, constraint bounds, and MSA pairing."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

from boltz_invariants_gate.schema_gate import (
    validate_boltz_schema,
    validate_boltz_yaml_file,
    validate_msa_pairing,
)
from tests.fixtures import build_valid_boltz_schema, simulate_boltz_msa_pairing


def test_valid_boltz_schema_passes() -> None:
    schema = build_valid_boltz_schema()
    report = validate_boltz_schema(schema)
    assert report.passed is True
    assert report.violations == ()
    assert report.metrics["chain_count"] == 3
    assert report.metrics["constraint_count"] == 3


def test_valid_boltz_yaml_file_passes(tmp_path: Path) -> None:
    yaml_path = tmp_path / "valid.yaml"
    yaml_path.write_text(yaml.safe_dump(build_valid_boltz_schema()), encoding="utf-8")
    report = validate_boltz_yaml_file(yaml_path)
    assert report.passed is True
    assert report.error_count == 0


def test_pocket_residue_out_of_range_detected() -> None:
    """Boltz #757 / PR #758: out-of-range 1-based pocket residue indices must fail."""
    schema = build_valid_boltz_schema()
    # Chain A has length 6; 0 and 99 are both out of 1..6.
    schema["constraints"][0]["pocket"]["contacts"] = [["A", 0], ["A", 99]]
    report = validate_boltz_schema(schema)
    assert report.passed is False
    codes = [v.code for v in report.violations]
    assert codes == ["POCKET_RESIDUE_OUT_OF_RANGE", "POCKET_RESIDUE_OUT_OF_RANGE"]
    assert all(v.issue_ref == "jwohlwend/boltz#757" for v in report.violations)


def test_pocket_bool_and_float_residue_index_rejected() -> None:
    """Boltz #758 guard: Python bool is a subclass of int and must be rejected."""
    schema = build_valid_boltz_schema()
    schema["constraints"][0]["pocket"]["contacts"] = [["A", True], ["A", 2.5]]
    report = validate_boltz_schema(schema)
    assert report.passed is False
    assert [v.code for v in report.violations] == [
        "POCKET_INVALID_RESIDUE_INDEX",
        "POCKET_INVALID_RESIDUE_INDEX",
    ]


def test_contact_residue_out_of_range_detected() -> None:
    schema = build_valid_boltz_schema()
    schema["constraints"][1]["contact"]["token1"] = ["A", 7]
    report = validate_boltz_schema(schema)
    assert report.passed is False
    assert any(v.code == "CONTACT_RESIDUE_OUT_OF_RANGE" for v in report.violations)


def test_bond_unknown_atom_and_out_of_range_detected() -> None:
    schema = build_valid_boltz_schema()
    # Residue 4 in AVLGVA is GLY, which has no CB atom.
    schema["constraints"][2]["bond"]["atom1"] = ["A", 4, "CB"]
    schema["constraints"][2]["bond"]["atom2"] = ["A", 10, "N"]
    report = validate_boltz_schema(schema)
    assert report.passed is False
    codes = {v.code for v in report.violations}
    assert "BOND_UNKNOWN_ATOM_NAME" in codes
    assert "BOND_RESIDUE_OUT_OF_RANGE" in codes


def test_duplicate_chain_and_mixed_msa_detected() -> None:
    schema = copy.deepcopy(build_valid_boltz_schema())
    schema["sequences"].append({"protein": {"id": "A", "sequence": "AVLGVA", "msa": "custom.a3m"}})
    schema["sequences"].append({"protein": {"id": "C", "sequence": "MKT"}})
    report = validate_boltz_schema(schema)
    assert report.passed is False
    codes = {v.code for v in report.violations}
    assert "SCHEMA_DUPLICATE_CHAIN_ID" in codes
    assert "SCHEMA_MISMATCHED_ENTITY_MSA" in codes
    assert "SCHEMA_MIXED_MSA_MODE" in codes


def test_msa_pairing_clean_passes() -> None:
    pairing = simulate_boltz_msa_pairing(buggy_visited=False)
    report = validate_msa_pairing(pairing, msa_lengths={0: 4, 1: 4})
    assert report.passed is True
    assert report.metrics["duplicate_emissions"] == 0


def test_msa_pairing_buggy_visited_set_detected() -> None:
    """Boltz #732: buggy visited set emits already-paired sequences a second time."""
    pairing = simulate_boltz_msa_pairing(buggy_visited=True)
    report = validate_msa_pairing(pairing, msa_lengths={0: 4, 1: 4})
    assert report.passed is False
    codes = {v.code for v in report.violations}
    assert "MSA_DUPLICATE_CHAIN_SEQUENCE" in codes
    assert report.metrics["duplicate_emissions"] >= 4
    assert any(v.issue_ref == "jwohlwend/boltz#732" for v in report.violations)


def test_msa_pairing_numpy_matrix_support() -> None:
    clean = np.array([[0, 0], [1, 1], [2, -1], [-1, 2]], dtype=np.int64)
    assert validate_msa_pairing(clean, chain_ids=["A", "B"]).passed is True

    corrupted = np.array([[0, 0], [1, 1], [1, 2]], dtype=np.int64)
    report = validate_msa_pairing(corrupted, chain_ids=["A", "B"])
    assert report.passed is False
    assert any(v.code == "MSA_DUPLICATE_CHAIN_SEQUENCE" for v in report.violations)
