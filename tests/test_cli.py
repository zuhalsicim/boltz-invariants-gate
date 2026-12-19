"""End-to-end CLI tests emitting JSON and Markdown verdicts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from boltz_invariants_gate.cli import main
from boltz_invariants_gate.determinism_gate import compute_template_unit_vectors
from tests.fixtures import (
    atoms_to_structure,
    build_canonical_l_helix_atoms,
    build_valid_boltz_schema,
    build_valid_template_frames,
    inject_d_amino_acid_flip,
    simulate_boltz_msa_pairing,
    structure_to_mmcif,
)


def _write_chiral_spec(path: Path) -> None:
    payload = [
        {
            "center": ["B", 1, "C2"],
            "neighbors": [
                ["B", 1, "O1"],
                ["B", 1, "N1"],
                ["B", 1, "C3"],
                ["B", 1, "C4"],
            ],
            "expected_sign": 1,
            "label": "B:LIG1:C2",
        }
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_cli_full_pass_emits_json_and_markdown(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    yaml_path = tmp_path / "input.yaml"
    yaml_path.write_text(yaml.safe_dump(build_valid_boltz_schema()), encoding="utf-8")

    pairing_path = tmp_path / "pairing.json"
    pairing_path.write_text(
        json.dumps(simulate_boltz_msa_pairing(buggy_visited=False)),
        encoding="utf-8",
    )

    struct = atoms_to_structure(build_canonical_l_helix_atoms())
    cif_path = tmp_path / "pred.cif"
    cif_path.write_text(structure_to_mmcif(struct), encoding="utf-8")

    chiral_path = tmp_path / "chiral.json"
    _write_chiral_spec(chiral_path)

    rots, trans, ca = build_valid_template_frames(num_tokens=6)
    unit_vecs = compute_template_unit_vectors(rots, trans, ca, buggy_axis=False)
    npz_path = tmp_path / "template.npz"
    np.savez(npz_path, unit_vectors=unit_vecs, frame_rot=rots)

    conf_path = tmp_path / "conf.json"
    conf_path.write_text(json.dumps({"confidence_score": 0.92}), encoding="utf-8")

    json_out = tmp_path / "verdict.json"
    md_out = tmp_path / "verdict.md"

    exit_code = main(
        [
            "--yaml",
            str(yaml_path),
            "--msa-pairing",
            str(pairing_path),
            "--structure",
            str(cif_path),
            "--chiral-spec",
            str(chiral_path),
            "--template-npz",
            str(npz_path),
            "--solo",
            str(cif_path),
            "--batch",
            str(cif_path),
            "--solo-confidence",
            str(conf_path),
            "--batch-confidence",
            str(conf_path),
            "--format",
            "json",
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["verdict"] == "PASS"
    assert parsed["gate_count"] == 5
    assert parsed["error_count"] == 0
    assert json.loads(json_out.read_text(encoding="utf-8")) == parsed
    md_text = md_out.read_text(encoding="utf-8")
    assert "# Boltz Invariants Gate Verdict: PASS" in md_text


def test_cli_detects_multi_gate_failures_and_returns_exit_1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_schema = build_valid_boltz_schema()
    bad_schema["constraints"][0]["pocket"]["contacts"] = [["A", 99]]
    yaml_path = tmp_path / "bad.yaml"
    yaml_path.write_text(yaml.safe_dump(bad_schema), encoding="utf-8")

    clean_struct = atoms_to_structure(build_canonical_l_helix_atoms())
    flipped_struct = inject_d_amino_acid_flip(clean_struct, chain_id="A", res_seq=2)
    cif_path = tmp_path / "flipped.cif"
    cif_path.write_text(structure_to_mmcif(flipped_struct), encoding="utf-8")

    rots, trans, ca = build_valid_template_frames(num_tokens=6)
    buggy_vecs = compute_template_unit_vectors(rots, trans, ca, buggy_axis=True)
    npz_path = tmp_path / "buggy_template.npz"
    np.savez(npz_path, unit_vectors=buggy_vecs, frame_rot=rots)

    exit_code = main(
        [
            "--yaml",
            str(yaml_path),
            "--structure",
            str(cif_path),
            "--template-npz",
            str(npz_path),
            "--format",
            "markdown",
        ]
    )
    assert exit_code == 1
    out = capsys.readouterr().out
    assert "# Boltz Invariants Gate Verdict: FAIL" in out
    assert "POCKET_RESIDUE_OUT_OF_RANGE" in out
    assert "CHIRALITY_D_AMINO_ACID_FLIP" in out
    assert "TEMPLATE_UNIT_VECTOR_WRONG_AXIS_SIGN_COLLAPSE" in out
