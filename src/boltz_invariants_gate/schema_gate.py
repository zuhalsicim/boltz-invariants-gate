"""Gate 1: Boltz input schema, constraint bounds, and MSA pairing invariants.

Catches:
- Out-of-range or non-integer 1-based residue indices in pocket, contact, bond,
  and modification specs (Boltz #757 / PR #758).
- Duplicate chain IDs, mixed auto/custom MSAs, invalid ligand specs, and invalid
  affinity or template references matching ``boltz.data.parse.schema``.
- Duplicate sequence emissions per chain in paired MSA tables caused by broken
  visited-set matching (Boltz #732).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from boltz_invariants_gate.models import GateReport, Violation

GATE_NAME = "schema_gate"

PROTEIN_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYBXZJUO")
DNA_ALPHABET = frozenset("ACGTN")
RNA_ALPHABET = frozenset("ACGUN")

ONE_TO_THREE_AA: dict[str, str] = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}

STANDARD_AA_HEAVY_ATOMS: dict[str, frozenset[str]] = {
    "ALA": frozenset({"N", "CA", "C", "O", "CB"}),
    "ARG": frozenset({"N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"}),
    "ASN": frozenset({"N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"}),
    "ASP": frozenset({"N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"}),
    "CYS": frozenset({"N", "CA", "C", "O", "CB", "SG"}),
    "GLN": frozenset({"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"}),
    "GLU": frozenset({"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"}),
    "GLY": frozenset({"N", "CA", "C", "O"}),
    "HIS": frozenset({"N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"}),
    "ILE": frozenset({"N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"}),
    "LEU": frozenset({"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"}),
    "LYS": frozenset({"N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"}),
    "MET": frozenset({"N", "CA", "C", "O", "CB", "CG", "SD", "CE"}),
    "PHE": frozenset({"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"}),
    "PRO": frozenset({"N", "CA", "C", "O", "CB", "CG", "CD"}),
    "SER": frozenset({"N", "CA", "C", "O", "CB", "OG"}),
    "THR": frozenset({"N", "CA", "C", "O", "CB", "OG1", "CG2"}),
    "TRP": frozenset(
        {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"}
    ),
    "TYR": frozenset({"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"}),
    "VAL": frozenset({"N", "CA", "C", "O", "CB", "CG1", "CG2"}),
}


@dataclass(frozen=True)
class ChainSpec:
    """Normalized representation of a chain declared in a Boltz YAML input."""

    chain_id: str
    entity_type: str
    sequence: str | None
    num_residues: int
    modified_positions: frozenset[int]
    entity_copy_count: int
    ligand_kind: str | None = None


def _is_strict_int(value: Any) -> bool:
    """Return True for genuine integer values (excluding bool)."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _normalize_msa_value(raw_msa: Any) -> Any:
    """Normalize omitted/null/empty MSA entries to 0 (Boltz auto-MSA sentinel)."""
    if raw_msa is None or raw_msa == "":
        return 0
    return raw_msa


def _validate_positive_number(
    value: Any,
    *,
    code: str,
    location: str,
    violations: list[Violation],
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.number))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        violations.append(
            Violation(
                code=code,
                gate=GATE_NAME,
                location=location,
                message=f"Expected a positive finite number, got {value!r}.",
                details={"value": value},
            )
        )


def _validate_token_spec(
    raw_spec: Any,
    *,
    chains: Mapping[str, ChainSpec],
    location: str,
    prefix: str,
    issue_ref: str,
    violations: list[Violation],
) -> None:
    """Validate a Boltz constraint token pair ``[chain_id, residue_index_or_atom_name]``."""
    if not isinstance(raw_spec, (list, tuple)) or len(raw_spec) != 2:
        violations.append(
            Violation(
                code=f"{prefix}_MALFORMED_TOKEN",
                gate=GATE_NAME,
                location=location,
                issue_ref=issue_ref,
                message=f"Expected [chain_id, residue_index_or_atom_name], got {raw_spec!r}.",
            )
        )
        return

    chain_name, token_val = raw_spec
    if not isinstance(chain_name, str) or chain_name not in chains:
        violations.append(
            Violation(
                code="CONSTRAINT_UNKNOWN_CHAIN",
                gate=GATE_NAME,
                location=location,
                issue_ref=issue_ref,
                message=f"Chain {chain_name!r} is not declared in sequences.",
                details={"chain_id": chain_name},
            )
        )
        return

    chain = chains[chain_name]
    if chain.entity_type == "ligand":
        if not isinstance(token_val, str) or not token_val.strip():
            violations.append(
                Violation(
                    code=f"{prefix}_INVALID_ATOM_NAME",
                    gate=GATE_NAME,
                    location=location,
                    issue_ref=issue_ref,
                    message=(
                        f"Non-polymer chain {chain_name!r} requires a non-empty atom name, "
                        f"got {token_val!r}."
                    ),
                    details={"chain_id": chain_name, "token": token_val},
                )
            )
        return

    if not _is_strict_int(token_val):
        violations.append(
            Violation(
                code=f"{prefix}_INVALID_RESIDUE_INDEX",
                gate=GATE_NAME,
                location=location,
                issue_ref=issue_ref,
                message=(
                    f"Polymer chain {chain_name!r} requires a 1-based integer residue index, "
                    f"got {token_val!r}."
                ),
                details={"chain_id": chain_name, "residue_index": token_val},
            )
        )
        return

    res_idx = int(token_val)
    if res_idx < 1 or res_idx > chain.num_residues:
        violations.append(
            Violation(
                code=f"{prefix}_RESIDUE_OUT_OF_RANGE",
                gate=GATE_NAME,
                location=location,
                issue_ref=issue_ref,
                message=(
                    f"Residue index {res_idx} is out of range for chain {chain_name!r} "
                    f"(length {chain.num_residues}; expected 1..{chain.num_residues})."
                ),
                details={
                    "chain_id": chain_name,
                    "residue_index": res_idx,
                    "chain_length": chain.num_residues,
                },
            )
        )


def _validate_bond_atom_spec(
    raw_spec: Any,
    *,
    chains: Mapping[str, ChainSpec],
    location: str,
    violations: list[Violation],
) -> None:
    """Validate a Boltz bond atom triple ``[chain_id, res_idx, atom_name]``."""
    if not isinstance(raw_spec, (list, tuple)) or len(raw_spec) != 3:
        violations.append(
            Violation(
                code="BOND_MALFORMED_ATOM_SPEC",
                gate=GATE_NAME,
                location=location,
                message=f"Expected [chain_id, res_idx, atom_name], got {raw_spec!r}.",
            )
        )
        return

    chain_name, res_val, atom_name = raw_spec
    if not isinstance(chain_name, str) or chain_name not in chains:
        violations.append(
            Violation(
                code="CONSTRAINT_UNKNOWN_CHAIN",
                gate=GATE_NAME,
                location=location,
                message=f"Chain {chain_name!r} is not declared in sequences.",
                details={"chain_id": chain_name},
            )
        )
        return

    chain = chains[chain_name]
    if not _is_strict_int(res_val):
        violations.append(
            Violation(
                code="BOND_INVALID_RESIDUE_INDEX",
                gate=GATE_NAME,
                location=location,
                message=f"Bond residue index must be a 1-based integer, got {res_val!r}.",
                details={"chain_id": chain_name, "residue_index": res_val},
            )
        )
        return

    res_idx = int(res_val)
    if res_idx < 1 or res_idx > chain.num_residues:
        violations.append(
            Violation(
                code="BOND_RESIDUE_OUT_OF_RANGE",
                gate=GATE_NAME,
                location=location,
                issue_ref="jwohlwend/boltz#757",
                message=(
                    f"Bond residue index {res_idx} is out of range for chain {chain_name!r} "
                    f"(length {chain.num_residues}; expected 1..{chain.num_residues})."
                ),
                details={
                    "chain_id": chain_name,
                    "residue_index": res_idx,
                    "chain_length": chain.num_residues,
                },
            )
        )
        return

    if not isinstance(atom_name, str) or not atom_name.strip():
        violations.append(
            Violation(
                code="BOND_INVALID_ATOM_NAME",
                gate=GATE_NAME,
                location=location,
                message=f"Bond atom name must be a non-empty string, got {atom_name!r}.",
                details={"chain_id": chain_name, "residue_index": res_idx},
            )
        )
        return

    atom_clean = atom_name.strip()
    if (
        chain.entity_type == "protein"
        and chain.sequence is not None
        and res_idx not in chain.modified_positions
    ):
        aa_letter = chain.sequence[res_idx - 1].upper()
        three_letter = ONE_TO_THREE_AA.get(aa_letter)
        if three_letter is not None:
            valid_atoms = STANDARD_AA_HEAVY_ATOMS[three_letter]
            if atom_clean not in valid_atoms:
                violations.append(
                    Violation(
                        code="BOND_UNKNOWN_ATOM_NAME",
                        gate=GATE_NAME,
                        location=location,
                        message=(
                            f"Atom {atom_clean!r} is not a standard heavy atom of "
                            f"{three_letter} at {chain_name}:{res_idx}."
                        ),
                        details={
                            "chain_id": chain_name,
                            "residue_index": res_idx,
                            "residue_name": three_letter,
                            "atom_name": atom_clean,
                        },
                    )
                )


def validate_boltz_schema(schema: Mapping[str, Any]) -> GateReport:
    """Validate a parsed Boltz input YAML dictionary against Boltz invariants."""
    violations: list[Violation] = []

    version = schema.get("version", 1)
    if version != 1 or isinstance(version, bool):
        violations.append(
            Violation(
                code="SCHEMA_INVALID_VERSION",
                gate=GATE_NAME,
                location="version",
                message=f"Unsupported Boltz schema version {version!r}; expected 1.",
                details={"version": version},
            )
        )

    sequences = schema.get("sequences")
    if not isinstance(sequences, list) or len(sequences) == 0:
        violations.append(
            Violation(
                code="SCHEMA_MISSING_SEQUENCES",
                gate=GATE_NAME,
                location="sequences",
                message="Boltz input must define a non-empty 'sequences' list.",
            )
        )
        return GateReport(
            gate=GATE_NAME,
            passed=False,
            violations=tuple(violations),
            metrics={"chain_count": 0, "constraint_count": 0},
        )

    chains: dict[str, ChainSpec] = {}
    entity_msa: dict[str, Any] = {}
    entity_chain_ids: dict[tuple[str, str], list[str]] = {}
    is_msa_custom = False
    is_msa_auto = False

    # Pass 1: count copies per entity so affinity validation knows multi-copy ligands.
    raw_entries: list[tuple[int, str, Mapping[str, Any], list[str], str]] = []
    for idx, entry in enumerate(sequences):
        loc = f"sequences[{idx}]"
        if not isinstance(entry, Mapping) or len(entry) != 1:
            violations.append(
                Violation(
                    code="SCHEMA_MALFORMED_SEQUENCE_ENTRY",
                    gate=GATE_NAME,
                    location=loc,
                    message="Each entry in 'sequences' must be a single-key entity mapping.",
                )
            )
            continue

        entity_type = str(next(iter(entry.keys()))).lower()
        body = entry[next(iter(entry.keys()))]
        if entity_type not in {"protein", "dna", "rna", "ligand"}:
            violations.append(
                Violation(
                    code="SCHEMA_INVALID_ENTITY_TYPE",
                    gate=GATE_NAME,
                    location=loc,
                    message=f"Unsupported entity type {entity_type!r}.",
                    details={"entity_type": entity_type},
                )
            )
            continue

        if not isinstance(body, Mapping):
            violations.append(
                Violation(
                    code="SCHEMA_MALFORMED_ENTITY_BODY",
                    gate=GATE_NAME,
                    location=f"{loc}.{entity_type}",
                    message=f"Entity body for {entity_type!r} must be a mapping.",
                )
            )
            continue

        raw_ids = body.get("id")
        if isinstance(raw_ids, str):
            chain_ids = [raw_ids]
        elif isinstance(raw_ids, list) and all(isinstance(x, str) and x for x in raw_ids):
            chain_ids = list(raw_ids)
        else:
            violations.append(
                Violation(
                    code="SCHEMA_INVALID_CHAIN_ID",
                    gate=GATE_NAME,
                    location=f"{loc}.{entity_type}.id",
                    message=f"Expected chain ID string or list of strings, got {raw_ids!r}.",
                )
            )
            continue

        if not chain_ids:
            violations.append(
                Violation(
                    code="SCHEMA_INVALID_CHAIN_ID",
                    gate=GATE_NAME,
                    location=f"{loc}.{entity_type}.id",
                    message="Chain ID list must not be empty.",
                )
            )
            continue

        entity_key_seq = ""
        if entity_type in {"protein", "dna", "rna"}:
            seq_val = body.get("sequence")
            if not isinstance(seq_val, str) or not seq_val.strip():
                violations.append(
                    Violation(
                        code="SCHEMA_EMPTY_SEQUENCE",
                        gate=GATE_NAME,
                        location=f"{loc}.{entity_type}.sequence",
                        message=f"Polymer entity {entity_type!r} requires a non-empty sequence.",
                    )
                )
                continue
            entity_key_seq = seq_val
        else:
            has_smiles = "smiles" in body and body["smiles"] is not None
            has_ccd = "ccd" in body and body["ccd"] is not None
            if has_smiles and has_ccd:
                violations.append(
                    Violation(
                        code="SCHEMA_LIGAND_SPEC_CONFLICT",
                        gate=GATE_NAME,
                        location=f"{loc}.ligand",
                        message="Ligand cannot specify both 'smiles' and 'ccd'.",
                    )
                )
                continue
            if not has_smiles and not has_ccd:
                violations.append(
                    Violation(
                        code="SCHEMA_LIGAND_MISSING_SPEC",
                        gate=GATE_NAME,
                        location=f"{loc}.ligand",
                        message="Ligand must specify exactly one of 'smiles' or 'ccd'.",
                    )
                )
                continue
            entity_key_seq = str(body["smiles"]) if has_smiles else str(body["ccd"])

        entity_chain_ids.setdefault((entity_type, entity_key_seq), []).extend(chain_ids)
        raw_entries.append((idx, entity_type, body, chain_ids, entity_key_seq))

    # Pass 2: detailed per-entity checks and ChainSpec registration.
    for idx, entity_type, body, chain_ids, entity_key_seq in raw_entries:
        loc = f"sequences[{idx}].{entity_type}"
        copy_count = len(entity_chain_ids[(entity_type, entity_key_seq)])
        modified_positions: set[int] = set()
        num_residues = 1
        sequence_str: str | None = None
        ligand_kind: str | None = None

        if entity_type in {"protein", "dna", "rna"}:
            sequence_str = str(body["sequence"])
            num_residues = len(sequence_str)
            alphabet = (
                PROTEIN_ALPHABET
                if entity_type == "protein"
                else DNA_ALPHABET
                if entity_type == "dna"
                else RNA_ALPHABET
            )
            bad_chars = sorted({ch for ch in sequence_str.upper() if ch not in alphabet})
            if bad_chars:
                violations.append(
                    Violation(
                        code="SCHEMA_INVALID_SEQUENCE_CHAR",
                        gate=GATE_NAME,
                        location=f"{loc}.sequence",
                        message=(
                            f"Invalid {entity_type} sequence characters: {', '.join(bad_chars)}."
                        ),
                        details={"invalid_chars": bad_chars},
                    )
                )

            mods = body.get("modifications", [])
            if mods is not None:
                if not isinstance(mods, list):
                    violations.append(
                        Violation(
                            code="SCHEMA_MALFORMED_MODIFICATIONS",
                            gate=GATE_NAME,
                            location=f"{loc}.modifications",
                            message="Expected 'modifications' to be a list.",
                        )
                    )
                else:
                    for mod_idx, mod in enumerate(mods):
                        mod_loc = f"{loc}.modifications[{mod_idx}]"
                        if not isinstance(mod, Mapping):
                            violations.append(
                                Violation(
                                    code="SCHEMA_MALFORMED_MODIFICATIONS",
                                    gate=GATE_NAME,
                                    location=mod_loc,
                                    message="Each modification must be a mapping.",
                                )
                            )
                            continue
                        pos = mod.get("position")
                        ccd_code = mod.get("ccd")
                        if not isinstance(ccd_code, str) or not ccd_code.strip():
                            violations.append(
                                Violation(
                                    code="SCHEMA_MODIFICATION_INVALID_CCD",
                                    gate=GATE_NAME,
                                    location=mod_loc,
                                    message="Modification requires a non-empty 'ccd' string.",
                                )
                            )
                        if not _is_strict_int(pos):
                            violations.append(
                                Violation(
                                    code="SCHEMA_MODIFICATION_INVALID_INDEX",
                                    gate=GATE_NAME,
                                    location=mod_loc,
                                    issue_ref="jwohlwend/boltz#757",
                                    message=(
                                        f"Modification position must be a 1-based integer, "
                                        f"got {pos!r}."
                                    ),
                                )
                            )
                        else:
                            assert pos is not None
                            pos_int = int(pos)
                            if pos_int < 1 or pos_int > num_residues:
                                violations.append(
                                    Violation(
                                        code="SCHEMA_MODIFICATION_OUT_OF_RANGE",
                                        gate=GATE_NAME,
                                        location=mod_loc,
                                        issue_ref="jwohlwend/boltz#757",
                                        message=(
                                            f"Modification position {pos_int} is out of range "
                                            f"for sequence length {num_residues} "
                                            f"(expected 1..{num_residues})."
                                        ),
                                        details={
                                            "position": pos_int,
                                            "chain_length": num_residues,
                                        },
                                    )
                                )
                            else:
                                modified_positions.add(pos_int)

            if entity_type == "protein":
                msa_val = _normalize_msa_value(body.get("msa", 0))
                if sequence_str in entity_msa and entity_msa[sequence_str] != msa_val:
                    violations.append(
                        Violation(
                            code="SCHEMA_MISMATCHED_ENTITY_MSA",
                            gate=GATE_NAME,
                            location=f"{loc}.msa",
                            message=(
                                "Identical protein sequences must share the same MSA setting."
                            ),
                            details={
                                "expected_msa": entity_msa[sequence_str],
                                "found_msa": msa_val,
                            },
                        )
                    )
                else:
                    entity_msa[sequence_str] = msa_val

                if msa_val == 0:
                    is_msa_auto = True
                elif msa_val != "empty":
                    is_msa_custom = True
        else:
            if body.get("cyclic", False):
                violations.append(
                    Violation(
                        code="SCHEMA_LIGAND_CYCLIC_UNSUPPORTED",
                        gate=GATE_NAME,
                        location=f"{loc}.cyclic",
                        message="The 'cyclic' flag is not supported for ligand chains.",
                    )
                )
            if "smiles" in body and body["smiles"] is not None:
                ligand_kind = "smiles"
                if not isinstance(body["smiles"], str) or not body["smiles"].strip():
                    violations.append(
                        Violation(
                            code="SCHEMA_EMPTY_LIGAND_SMILES",
                            gate=GATE_NAME,
                            location=f"{loc}.smiles",
                            message="Ligand 'smiles' must be a non-empty string.",
                        )
                    )
                num_residues = 1
            else:
                ligand_kind = "ccd"
                ccd_val = body["ccd"]
                if isinstance(ccd_val, str):
                    if not ccd_val.strip():
                        violations.append(
                            Violation(
                                code="SCHEMA_EMPTY_LIGAND_CCD",
                                gate=GATE_NAME,
                                location=f"{loc}.ccd",
                                message="Ligand 'ccd' code must be non-empty.",
                            )
                        )
                    num_residues = 1
                elif isinstance(ccd_val, list) and len(ccd_val) > 0:
                    num_residues = len(ccd_val)
                else:
                    violations.append(
                        Violation(
                            code="SCHEMA_EMPTY_LIGAND_CCD",
                            gate=GATE_NAME,
                            location=f"{loc}.ccd",
                            message="Ligand 'ccd' must be a non-empty string or list of codes.",
                        )
                    )
                    num_residues = 1

        for chain_id in chain_ids:
            if chain_id in chains:
                violations.append(
                    Violation(
                        code="SCHEMA_DUPLICATE_CHAIN_ID",
                        gate=GATE_NAME,
                        location=f"{loc}.id",
                        message=f"Duplicate chain ID {chain_id!r} declared in sequences.",
                        details={"chain_id": chain_id},
                    )
                )
                continue
            chains[chain_id] = ChainSpec(
                chain_id=chain_id,
                entity_type=entity_type,
                sequence=sequence_str,
                num_residues=num_residues,
                modified_positions=frozenset(modified_positions),
                entity_copy_count=copy_count,
                ligand_kind=ligand_kind,
            )

    if is_msa_custom and is_msa_auto:
        violations.append(
            Violation(
                code="SCHEMA_MIXED_MSA_MODE",
                gate=GATE_NAME,
                location="sequences",
                message="Cannot mix custom MSA paths and auto-generated MSAs in one input.",
            )
        )

    # Validate properties (affinity)
    properties = schema.get("properties", [])
    affinity_binders: list[str] = []
    if properties is not None:
        if not isinstance(properties, list):
            violations.append(
                Violation(
                    code="SCHEMA_MALFORMED_PROPERTIES",
                    gate=GATE_NAME,
                    location="properties",
                    message="Expected 'properties' to be a list.",
                )
            )
        else:
            for p_idx, prop in enumerate(properties):
                prop_loc = f"properties[{p_idx}]"
                if not isinstance(prop, Mapping) or len(prop) != 1:
                    violations.append(
                        Violation(
                            code="SCHEMA_MALFORMED_PROPERTIES",
                            gate=GATE_NAME,
                            location=prop_loc,
                            message="Each property entry must be a single-key mapping.",
                        )
                    )
                    continue
                prop_type = str(next(iter(prop.keys()))).lower()
                if prop_type == "affinity":
                    aff_body = prop[next(iter(prop.keys()))]
                    binder = aff_body.get("binder") if isinstance(aff_body, Mapping) else None
                    if not isinstance(binder, str):
                        violations.append(
                            Violation(
                                code="SCHEMA_AFFINITY_INVALID_BINDER",
                                gate=GATE_NAME,
                                location=f"{prop_loc}.affinity.binder",
                                message="Affinity binder must be a single chain ID string.",
                            )
                        )
                    elif binder not in chains:
                        violations.append(
                            Violation(
                                code="SCHEMA_AFFINITY_UNKNOWN_BINDER",
                                gate=GATE_NAME,
                                location=f"{prop_loc}.affinity.binder",
                                message=f"Affinity binder {binder!r} not found in sequences.",
                            )
                        )
                    else:
                        chain_spec = chains[binder]
                        if chain_spec.entity_type != "ligand":
                            violations.append(
                                Violation(
                                    code="SCHEMA_AFFINITY_NON_LIGAND",
                                    gate=GATE_NAME,
                                    location=f"{prop_loc}.affinity.binder",
                                    message=(
                                        f"Affinity binder {binder!r} has type "
                                        f"{chain_spec.entity_type!r}; expected 'ligand'."
                                    ),
                                )
                            )
                        elif chain_spec.entity_copy_count > 1:
                            violations.append(
                                Violation(
                                    code="SCHEMA_AFFINITY_MULTI_COPY",
                                    gate=GATE_NAME,
                                    location=f"{prop_loc}.affinity.binder",
                                    message=(
                                        f"Cannot compute affinity for multi-copy ligand {binder!r}."
                                    ),
                                )
                            )
                        elif chain_spec.num_residues > 1:
                            violations.append(
                                Violation(
                                    code="SCHEMA_AFFINITY_MULTI_RESIDUE",
                                    gate=GATE_NAME,
                                    location=f"{prop_loc}.affinity.binder",
                                    message=(
                                        f"Cannot compute affinity for multi-residue ligand "
                                        f"{binder!r}."
                                    ),
                                )
                            )
                        affinity_binders.append(binder)

    if len(set(affinity_binders)) > 1:
        violations.append(
            Violation(
                code="SCHEMA_MULTIPLE_AFFINITY_LIGANDS",
                gate=GATE_NAME,
                location="properties",
                message="Only one affinity ligand is supported per Boltz input.",
                details={"binders": sorted(set(affinity_binders))},
            )
        )

    # Validate constraints (pocket, contact, bond)
    constraints = schema.get("constraints", [])
    constraint_count = 0
    if constraints is not None:
        if not isinstance(constraints, list):
            violations.append(
                Violation(
                    code="SCHEMA_MALFORMED_CONSTRAINTS",
                    gate=GATE_NAME,
                    location="constraints",
                    message="Expected 'constraints' to be a list.",
                )
            )
        else:
            constraint_count = len(constraints)
            for c_idx, constraint in enumerate(constraints):
                c_loc = f"constraints[{c_idx}]"
                if not isinstance(constraint, Mapping):
                    violations.append(
                        Violation(
                            code="CONSTRAINT_MALFORMED",
                            gate=GATE_NAME,
                            location=c_loc,
                            message="Each constraint entry must be a mapping.",
                        )
                    )
                    continue

                if "pocket" in constraint:
                    pocket = constraint["pocket"]
                    if not isinstance(pocket, Mapping):
                        violations.append(
                            Violation(
                                code="POCKET_MALFORMED",
                                gate=GATE_NAME,
                                location=f"{c_loc}.pocket",
                                message="Pocket constraint body must be a mapping.",
                            )
                        )
                        continue
                    binder = pocket.get("binder")
                    if not isinstance(binder, str) or binder not in chains:
                        violations.append(
                            Violation(
                                code="POCKET_UNKNOWN_BINDER",
                                gate=GATE_NAME,
                                location=f"{c_loc}.pocket.binder",
                                issue_ref="jwohlwend/boltz#757",
                                message=f"Pocket binder {binder!r} is not declared in sequences.",
                            )
                        )
                    if "max_distance" in pocket:
                        _validate_positive_number(
                            pocket["max_distance"],
                            code="POCKET_INVALID_MAX_DISTANCE",
                            location=f"{c_loc}.pocket.max_distance",
                            violations=violations,
                        )
                    contacts = pocket.get("contacts")
                    if not isinstance(contacts, list) or len(contacts) == 0:
                        violations.append(
                            Violation(
                                code="POCKET_EMPTY_CONTACTS",
                                gate=GATE_NAME,
                                location=f"{c_loc}.pocket.contacts",
                                issue_ref="jwohlwend/boltz#757",
                                message=(
                                    "Pocket constraint must define a non-empty 'contacts' list."
                                ),
                            )
                        )
                    else:
                        for k_idx, contact in enumerate(contacts):
                            _validate_token_spec(
                                contact,
                                chains=chains,
                                location=f"{c_loc}.pocket.contacts[{k_idx}]",
                                prefix="POCKET",
                                issue_ref="jwohlwend/boltz#757",
                                violations=violations,
                            )

                elif "contact" in constraint:
                    contact_body = constraint["contact"]
                    if not isinstance(contact_body, Mapping):
                        violations.append(
                            Violation(
                                code="CONTACT_MALFORMED",
                                gate=GATE_NAME,
                                location=f"{c_loc}.contact",
                                message="Contact constraint body must be a mapping.",
                            )
                        )
                        continue
                    if "max_distance" in contact_body:
                        _validate_positive_number(
                            contact_body["max_distance"],
                            code="CONTACT_INVALID_MAX_DISTANCE",
                            location=f"{c_loc}.contact.max_distance",
                            violations=violations,
                        )
                    for field_name in ("token1", "token2"):
                        if field_name not in contact_body:
                            violations.append(
                                Violation(
                                    code="CONTACT_MISSING_TOKEN",
                                    gate=GATE_NAME,
                                    location=f"{c_loc}.contact.{field_name}",
                                    issue_ref="jwohlwend/boltz#757",
                                    message=f"Contact constraint is missing '{field_name}'.",
                                )
                            )
                        else:
                            _validate_token_spec(
                                contact_body[field_name],
                                chains=chains,
                                location=f"{c_loc}.contact.{field_name}",
                                prefix="CONTACT",
                                issue_ref="jwohlwend/boltz#757",
                                violations=violations,
                            )

                elif "bond" in constraint:
                    bond_body = constraint["bond"]
                    if not isinstance(bond_body, Mapping):
                        violations.append(
                            Violation(
                                code="BOND_MALFORMED",
                                gate=GATE_NAME,
                                location=f"{c_loc}.bond",
                                message="Bond constraint body must be a mapping.",
                            )
                        )
                        continue
                    for field_name in ("atom1", "atom2"):
                        if field_name not in bond_body:
                            violations.append(
                                Violation(
                                    code="BOND_MISSING_ATOM",
                                    gate=GATE_NAME,
                                    location=f"{c_loc}.bond.{field_name}",
                                    message=f"Bond constraint is missing '{field_name}'.",
                                )
                            )
                        else:
                            _validate_bond_atom_spec(
                                bond_body[field_name],
                                chains=chains,
                                location=f"{c_loc}.bond.{field_name}",
                                violations=violations,
                            )

                else:
                    violations.append(
                        Violation(
                            code="CONSTRAINT_UNKNOWN_TYPE",
                            gate=GATE_NAME,
                            location=c_loc,
                            message=(f"Unsupported constraint keys: {sorted(constraint.keys())}."),
                        )
                    )

    # Validate templates
    templates = schema.get("templates", [])
    protein_chains = {cid for cid, spec in chains.items() if spec.entity_type == "protein"}
    if templates is not None:
        if not isinstance(templates, list):
            violations.append(
                Violation(
                    code="SCHEMA_MALFORMED_TEMPLATES",
                    gate=GATE_NAME,
                    location="templates",
                    message="Expected 'templates' to be a list.",
                )
            )
        else:
            for t_idx, tmpl in enumerate(templates):
                t_loc = f"templates[{t_idx}]"
                if not isinstance(tmpl, Mapping):
                    violations.append(
                        Violation(
                            code="TEMPLATE_MALFORMED",
                            gate=GATE_NAME,
                            location=t_loc,
                            message="Each template entry must be a mapping.",
                        )
                    )
                    continue
                if "cif" not in tmpl and "pdb" not in tmpl:
                    violations.append(
                        Violation(
                            code="TEMPLATE_MISSING_PATH",
                            gate=GATE_NAME,
                            location=t_loc,
                            message="Template entry must specify 'cif' or 'pdb'.",
                        )
                    )
                t_chains = tmpl.get("chain_id")
                t_template_ids = tmpl.get("template_id")
                if t_chains is not None:
                    chain_list = [t_chains] if isinstance(t_chains, str) else t_chains
                    if not isinstance(chain_list, list):
                        violations.append(
                            Violation(
                                code="TEMPLATE_INVALID_CHAIN_ID",
                                gate=GATE_NAME,
                                location=f"{t_loc}.chain_id",
                                message="Template 'chain_id' must be a string or list of strings.",
                            )
                        )
                    else:
                        for cid in chain_list:
                            if cid not in protein_chains:
                                violations.append(
                                    Violation(
                                        code="TEMPLATE_NON_PROTEIN_CHAIN",
                                        gate=GATE_NAME,
                                        location=f"{t_loc}.chain_id",
                                        message=(
                                            f"Template chain {cid!r} is not a declared "
                                            f"protein chain."
                                        ),
                                    )
                                )
                        if t_template_ids is not None:
                            tid_list = (
                                [t_template_ids]
                                if isinstance(t_template_ids, str)
                                else t_template_ids
                            )
                            if isinstance(tid_list, list) and len(tid_list) != len(chain_list):
                                violations.append(
                                    Violation(
                                        code="TEMPLATE_CHAIN_COUNT_MISMATCH",
                                        gate=GATE_NAME,
                                        location=t_loc,
                                        message=(
                                            f"Number of template_ids ({len(tid_list)}) does not "
                                            f"match number of chain_ids ({len(chain_list)})."
                                        ),
                                    )
                                )
                if tmpl.get("force", False):
                    if "threshold" not in tmpl:
                        violations.append(
                            Violation(
                                code="TEMPLATE_FORCE_MISSING_THRESHOLD",
                                gate=GATE_NAME,
                                location=f"{t_loc}.threshold",
                                message="Template with force=true must specify 'threshold'.",
                            )
                        )
                    else:
                        _validate_positive_number(
                            tmpl["threshold"],
                            code="TEMPLATE_INVALID_THRESHOLD",
                            location=f"{t_loc}.threshold",
                            violations=violations,
                        )

    passed = all(v.severity != "error" for v in violations)
    return GateReport(
        gate=GATE_NAME,
        passed=passed,
        violations=tuple(violations),
        metrics={
            "chain_count": len(chains),
            "constraint_count": constraint_count,
        },
    )


def validate_boltz_yaml_file(path: str | Path) -> GateReport:
    """Load and validate a Boltz YAML file from disk."""
    yaml_path = Path(path)
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        return GateReport(
            gate=GATE_NAME,
            passed=False,
            violations=(
                Violation(
                    code="SCHEMA_INVALID_ROOT",
                    gate=GATE_NAME,
                    location=str(yaml_path),
                    message="Boltz YAML root document must be a mapping.",
                ),
            ),
            metrics={"chain_count": 0, "constraint_count": 0},
        )
    return validate_boltz_schema(raw)


def validate_msa_pairing(
    pairing_rows: Sequence[Mapping[Any, int]] | NDArray[np.integer[Any]],
    *,
    chain_ids: Sequence[Any] | None = None,
    msa_lengths: Mapping[Any, int] | None = None,
    allow_query_index: bool = True,
) -> GateReport:
    """Verify paired MSA row assignments contain no duplicate sequence emissions.

    Catches Boltz #732, where a malformed ``visited`` set in ``construct_paired_msa``
    leaves already-paired ``(chain_id, seq_idx)`` entries in ``available[chain_id]``,
    causing the same sequence index to appear again in later unpaired/gap-fill rows.
    """
    violations: list[Violation] = []

    rows: list[dict[Any, int]] = []
    if isinstance(pairing_rows, np.ndarray):
        if pairing_rows.ndim != 2:
            return GateReport(
                gate="msa_pairing_gate",
                passed=False,
                violations=(
                    Violation(
                        code="MSA_INVALID_PAIRING_SHAPE",
                        gate="msa_pairing_gate",
                        issue_ref="jwohlwend/boltz#732",
                        message=(
                            f"Expected 2D pairing matrix (n_rows, n_chains), "
                            f"got shape {pairing_rows.shape}."
                        ),
                    ),
                ),
            )
        cols = list(chain_ids) if chain_ids is not None else list(range(int(pairing_rows.shape[1])))
        if len(cols) != int(pairing_rows.shape[1]):
            return GateReport(
                gate="msa_pairing_gate",
                passed=False,
                violations=(
                    Violation(
                        code="MSA_CHAIN_COUNT_MISMATCH",
                        gate="msa_pairing_gate",
                        issue_ref="jwohlwend/boltz#732",
                        message=(
                            f"chain_ids length ({len(cols)}) does not match pairing columns "
                            f"({pairing_rows.shape[1]})."
                        ),
                    ),
                ),
            )
        for r_idx in range(int(pairing_rows.shape[0])):
            rows.append(
                {cols[c_idx]: int(pairing_rows[r_idx, c_idx]) for c_idx in range(len(cols))}
            )
    else:
        for row in pairing_rows:
            rows.append({k: int(v) for k, v in row.items()})

    seen_per_chain: dict[tuple[Any, int], list[int]] = {}
    seen_rows: dict[tuple[tuple[Any, int], ...], int] = {}

    for r_idx, row in enumerate(rows):
        canonical_row = tuple(sorted((str(k), v) for k, v in row.items()))
        if any(v >= 0 for _, v in canonical_row):
            if canonical_row in seen_rows:
                violations.append(
                    Violation(
                        code="MSA_DUPLICATE_PAIRING_ROW",
                        gate="msa_pairing_gate",
                        location=f"row[{r_idx}]",
                        issue_ref="jwohlwend/boltz#732",
                        message=(
                            f"Pairing row {r_idx} is an exact duplicate of row "
                            f"{seen_rows[canonical_row]}."
                        ),
                        details={
                            "first_row": seen_rows[canonical_row],
                            "duplicate_row": r_idx,
                        },
                    )
                )
            else:
                seen_rows[canonical_row] = r_idx

        for cid, seq_idx in row.items():
            if seq_idx == -1:
                continue
            if seq_idx < -1:
                violations.append(
                    Violation(
                        code="MSA_NEGATIVE_SEQ_IDX",
                        gate="msa_pairing_gate",
                        location=f"row[{r_idx}].chain[{cid}]",
                        issue_ref="jwohlwend/boltz#732",
                        message=f"Invalid negative sequence index {seq_idx} (gap sentinel is -1).",
                        details={"chain_id": cid, "row": r_idx, "seq_idx": seq_idx},
                    )
                )
                continue
            if not allow_query_index and seq_idx == 0:
                continue
            if msa_lengths is not None and cid in msa_lengths and seq_idx >= msa_lengths[cid]:
                violations.append(
                    Violation(
                        code="MSA_OUT_OF_RANGE_SEQ_IDX",
                        gate="msa_pairing_gate",
                        location=f"row[{r_idx}].chain[{cid}]",
                        message=(
                            f"Sequence index {seq_idx} exceeds MSA length {msa_lengths[cid]} "
                            f"for chain {cid!r}."
                        ),
                        details={
                            "chain_id": cid,
                            "row": r_idx,
                            "seq_idx": seq_idx,
                            "msa_length": msa_lengths[cid],
                        },
                    )
                )
            seen_per_chain.setdefault((cid, seq_idx), []).append(r_idx)

    duplicate_emissions = 0
    for (cid, seq_idx), row_indices in sorted(
        seen_per_chain.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])
    ):
        if len(row_indices) > 1:
            duplicate_emissions += len(row_indices) - 1
            violations.append(
                Violation(
                    code="MSA_DUPLICATE_CHAIN_SEQUENCE",
                    gate="msa_pairing_gate",
                    location=f"chain[{cid}].seq[{seq_idx}]",
                    issue_ref="jwohlwend/boltz#732",
                    message=(
                        f"Chain {cid!r} sequence index {seq_idx} emitted {len(row_indices)} "
                        f"times across rows {row_indices}."
                    ),
                    details={
                        "chain_id": cid,
                        "seq_idx": seq_idx,
                        "rows": row_indices,
                    },
                )
            )

    passed = all(v.severity != "error" for v in violations)
    return GateReport(
        gate="msa_pairing_gate",
        passed=passed,
        violations=tuple(violations),
        metrics={
            "row_count": len(rows),
            "duplicate_emissions": duplicate_emissions,
        },
    )
