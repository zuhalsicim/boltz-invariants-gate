"""Command-line interface for running Boltz invariant gates."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from boltz_invariants_gate.determinism_gate import (
    validate_seed_determinism,
    validate_template_unit_vectors,
)
from boltz_invariants_gate.geometry_gate import (
    AtomKey,
    ChiralCenterSpec,
    validate_structure_geometry,
)
from boltz_invariants_gate.models import GateReport, SuiteReport
from boltz_invariants_gate.schema_gate import validate_boltz_yaml_file, validate_msa_pairing


def _parse_atom_key(raw: Sequence[Any]) -> AtomKey:
    if len(raw) != 3:
        msg = f"Expected [chain_id, res_seq, atom_name], got {raw!r}."
        raise ValueError(msg)
    return (str(raw[0]), int(raw[1]), str(raw[2]))


def _load_chiral_specs(path: Path) -> list[ChiralCenterSpec]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        msg = "Chiral spec JSON must be a list of chiral center objects."
        raise ValueError(msg)
    specs: list[ChiralCenterSpec] = []
    for item in payload:
        center = _parse_atom_key(item["center"])
        raw_neighbors = item["neighbors"]
        if len(raw_neighbors) == 3:
            neighbors: (
                tuple[AtomKey, AtomKey, AtomKey] | tuple[AtomKey, AtomKey, AtomKey, AtomKey]
            ) = (
                _parse_atom_key(raw_neighbors[0]),
                _parse_atom_key(raw_neighbors[1]),
                _parse_atom_key(raw_neighbors[2]),
            )
        elif len(raw_neighbors) == 4:
            neighbors = (
                _parse_atom_key(raw_neighbors[0]),
                _parse_atom_key(raw_neighbors[1]),
                _parse_atom_key(raw_neighbors[2]),
                _parse_atom_key(raw_neighbors[3]),
            )
        else:
            msg = f"Chiral center requires 3 or 4 neighbors, got {len(raw_neighbors)}."
            raise ValueError(msg)
        raw_sign = int(item["expected_sign"])
        if raw_sign not in (-1, 1):
            msg = f"expected_sign must be +1 or -1, got {raw_sign}."
            raise ValueError(msg)
        specs.append(
            ChiralCenterSpec(
                center=center,
                neighbors=neighbors,
                expected_sign=cast(Literal[-1, 1], raw_sign),
                label=item.get("label"),
                min_abs_volume=float(item.get("min_abs_volume", 0.30)),
            )
        )
    return specs


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``boltz-gate``."""
    parser = argparse.ArgumentParser(
        prog="boltz-gate",
        description="Deterministic pre- and post-inference invariant gates for Boltz workflows.",
    )
    parser.add_argument(
        "--yaml",
        type=Path,
        default=None,
        help="Path to a Boltz input YAML file (Gate 1: schema and constraint bounds).",
    )
    parser.add_argument(
        "--msa-pairing",
        type=Path,
        default=None,
        help="Path to a JSON or NPY paired-MSA assignment table (Gate 1: deduplication).",
    )
    parser.add_argument(
        "--structure",
        type=Path,
        default=None,
        help="Path to an mmCIF or PDB structure (Gate 2: chirality, bonds, clashes).",
    )
    parser.add_argument(
        "--chiral-spec",
        type=Path,
        default=None,
        help="Optional JSON list of sp3 tetrahedral ChiralCenterSpec entries for Gate 2.",
    )
    parser.add_argument(
        "--template-npz",
        type=Path,
        default=None,
        help="Path to an NPZ archive with 'unit_vectors' (Gate 3: template axis normalization).",
    )
    parser.add_argument(
        "--solo",
        type=Path,
        default=None,
        help="Solo-run mmCIF/PDB prediction for seed-determinism comparison (Gate 3).",
    )
    parser.add_argument(
        "--batch",
        type=Path,
        default=None,
        help="Batch/folder-run mmCIF/PDB prediction for seed-determinism comparison (Gate 3).",
    )
    parser.add_argument(
        "--solo-confidence",
        type=Path,
        default=None,
        help="Optional JSON confidence payload for the solo run.",
    )
    parser.add_argument(
        "--batch-confidence",
        type=Path,
        default=None,
        help="Optional JSON confidence payload for the batch run.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format printed to stdout (default: markdown).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional file path to write the JSON verdict report.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional file path to write the Markdown verdict report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run requested invariant gates and return 0 on PASS, 1 on FAIL, 2 on CLI usage error."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if (args.solo is None) != (args.batch is None):
        parser.error("--solo and --batch must be provided together.")

    reports: list[GateReport] = []

    if args.yaml is not None:
        reports.append(validate_boltz_yaml_file(args.yaml))

    if args.msa_pairing is not None:
        if args.msa_pairing.suffix.lower() == ".npy":
            arr = np.load(args.msa_pairing)
            reports.append(validate_msa_pairing(arr))
        else:
            raw_pairing = json.loads(args.msa_pairing.read_text(encoding="utf-8"))
            reports.append(validate_msa_pairing(raw_pairing))

    if args.structure is not None:
        specs = _load_chiral_specs(args.chiral_spec) if args.chiral_spec is not None else []
        reports.append(validate_structure_geometry(args.structure, chiral_centers=specs))

    if args.template_npz is not None:
        with np.load(args.template_npz) as data:
            unit_vectors = data["unit_vectors"]
            pair_mask = data.get("pair_mask")
            frame_rot = data.get("frame_rot")
            frame_mask = data.get("frame_mask")
        reports.append(
            validate_template_unit_vectors(
                unit_vectors,
                pair_mask=pair_mask,
                frame_rot=frame_rot,
                frame_mask=frame_mask,
            )
        )

    if args.solo is not None and args.batch is not None:
        solo_conf = (
            json.loads(args.solo_confidence.read_text(encoding="utf-8"))
            if args.solo_confidence is not None
            else None
        )
        batch_conf = (
            json.loads(args.batch_confidence.read_text(encoding="utf-8"))
            if args.batch_confidence is not None
            else None
        )
        reports.append(
            validate_seed_determinism(
                args.solo,
                args.batch,
                solo_confidence=solo_conf,
                batch_confidence=batch_conf,
            )
        )

    if not reports:
        parser.error(
            "Provide at least one gate input (--yaml, --msa-pairing, --structure, "
            "--template-npz, or --solo/--batch)."
        )

    suite = SuiteReport(reports=tuple(reports))
    json_text = suite.to_json() + "\n"
    md_text = suite.to_markdown()

    if args.json_out is not None:
        args.json_out.write_text(json_text, encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.write_text(md_text, encoding="utf-8")

    sys.stdout.write(json_text if args.format == "json" else md_text)
    return 0 if suite.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
