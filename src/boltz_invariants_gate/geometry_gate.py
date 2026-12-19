"""Gate 2: 3D stereochemistry, backbone geometry, and steric clash invariants.

Includes a zero-dependency pure-Python/NumPy mmCIF and PDB coordinate parser
and verifies:
- L-amino acid C-alpha chirality via exact signed tetrahedral volume
  ``det([N - CA, C - CA, CB - CA])`` and improper torsion ``(CA, N, C, CB)``
  (catching D-amino acid flips such as Boltz #710).
- General sp3 tetrahedral chiral centers via oriented signed determinant
  ``det([v1 - v0, v2 - v0, v3 - v0])`` against reference stereochemistry
  (catching ligand chiral inversions such as Boltz #736).
- Backbone covalent and peptide bond lengths (``N-CA``, ``CA-C``, ``C-O``,
  ``C(i)-N(i+1)``) against Engh-Huber physical tolerances.
- Vectorized pairwise non-bonded heavy-atom steric clashes and intra-residue
  atom collapses.
"""

from __future__ import annotations

import shlex
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from boltz_invariants_gate.models import GateReport, Violation

GATE_NAME = "geometry_gate"

CHIRAL_L_AMINO_ACIDS = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    }
)

STANDARD_AMINO_ACIDS = CHIRAL_L_AMINO_ACIDS | frozenset({"GLY"})

# Adjacent residue peptide junction 1-2 and 1-3 pairs excluded from non-bonded clashes.
ADJACENT_PEPTIDE_EXCLUDED_PAIRS = frozenset(
    {
        ("C", "N"),
        ("CA", "N"),
        ("O", "N"),
        ("C", "CA"),
        ("C", "CD"),  # Proline ring closure next to peptide nitrogen
    }
)

# Ideal Engh & Huber backbone bond lengths in Angstroms.
IDEAL_N_CA = 1.458
IDEAL_CA_C = 1.525
IDEAL_C_O = 1.231
IDEAL_PEPTIDE_C_N = 1.329

AtomKey = tuple[str, int, str]


@dataclass(frozen=True)
class AtomRecord:
    """Single parsed atomic coordinate record from mmCIF or PDB."""

    record_type: str
    atom_id: int
    atom_name: str
    res_name: str
    chain_id: str
    res_seq: int
    element: str
    x: float
    y: float
    z: float
    b_factor: float = 0.0
    model_num: int = 1

    @property
    def key(self) -> AtomKey:
        """Return the ``(chain_id, res_seq, atom_name)`` lookup tuple."""
        return (self.chain_id, self.res_seq, self.atom_name)


@dataclass(frozen=True)
class StructureData:
    """Parsed 3D biomolecular structure with vectorized coordinates."""

    atoms: tuple[AtomRecord, ...]
    coords: NDArray[np.float64]
    source: str = "<memory>"

    def atom_index_map(self) -> dict[AtomKey, int]:
        """Map ``(chain_id, res_seq, atom_name)`` to atom array index."""
        return {atom.key: idx for idx, atom in enumerate(self.atoms)}

    def residue_groups(self) -> dict[tuple[str, int], tuple[str, dict[str, int]]]:
        """Group atom indices by ``(chain_id, res_seq)`` -> ``(res_name, {atom_name: idx})``."""
        groups: dict[tuple[str, int], tuple[str, dict[str, int]]] = {}
        for idx, atom in enumerate(self.atoms):
            rk = (atom.chain_id, atom.res_seq)
            if rk not in groups:
                groups[rk] = (atom.res_name, {})
            groups[rk][1][atom.atom_name] = idx
        return groups


@dataclass(frozen=True)
class ChiralCenterSpec:
    """Specification for a tetrahedral sp3 chiral center invariant.

    When ``neighbors`` has 3 atoms ``(n1, n2, n3)`` (e.g. implicit 4th hydrogen),
    the oriented volume is ``det([v1 - v0, v2 - v0, v3 - v0])`` where ``v0`` is
    the chiral center coordinate.
    When ``neighbors`` has 4 atoms ``(n1, n2, n3, n4)``, the oriented volume is
    ``det([v1 - v4, v2 - v4, v3 - v4])`` (equivalently looking down ``center -> n4``).
    """

    center: AtomKey
    neighbors: tuple[AtomKey, AtomKey, AtomKey] | tuple[AtomKey, AtomKey, AtomKey, AtomKey]
    expected_sign: Literal[-1, 1]
    label: str | None = None
    min_abs_volume: float = 0.30


def compute_signed_tetrahedral_volume(
    origin: NDArray[np.float64],
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
    p3: NDArray[np.float64],
) -> float:
    """Return signed parallelepiped volume ``det([p1 - origin, p2 - origin, p3 - origin])``."""
    mat = np.stack([p1 - origin, p2 - origin, p3 - origin], axis=0)
    return float(np.linalg.det(mat))


def compute_dihedral_deg(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
    p3: NDArray[np.float64],
) -> float:
    """Return the signed IUPAC dihedral angle in degrees in ``[-180, 180]``."""
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm == 0.0:
        return 0.0
    b1_unit = b1 / b1_norm
    v = b0 - float(np.dot(b0, b1_unit)) * b1_unit
    w = b2 - float(np.dot(b2, b1_unit)) * b1_unit
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_unit, v), w))
    return float(np.rad2deg(np.arctan2(y, x)))


def _infer_element_from_atom_name(atom_name: str) -> str:
    letters = "".join(ch for ch in atom_name.strip() if ch.isalpha())
    return letters[0].upper() if letters else "C"


def _parse_int_or_default(token: str, default: int) -> int:
    if token in {".", "?"}:
        return default
    try:
        return int(token)
    except ValueError:
        return default


def _parse_float_or_default(token: str, default: float) -> float:
    if token in {".", "?"}:
        return default
    try:
        return float(token)
    except ValueError:
        return default


def parse_mmcif_text(
    text: str,
    *,
    model_num: int = 1,
    source: str = "<mmcif>",
) -> StructureData:
    """Parse ``_atom_site`` coordinates from mmCIF text using pure Python and NumPy."""
    lines = text.splitlines()
    atoms: list[AtomRecord] = []
    i = 0
    n_lines = len(lines)

    while i < n_lines:
        stripped = lines[i].strip()
        if stripped != "loop_":
            i += 1
            continue

        i += 1
        headers: list[str] = []
        while i < n_lines and lines[i].strip().startswith("_"):
            headers.append(lines[i].strip().split()[0])
            i += 1

        if not headers or not all(h.startswith("_atom_site.") for h in headers):
            continue

        col_idx = {h: idx for idx, h in enumerate(headers)}
        num_cols = len(headers)

        def _get_col(
            row: list[str],
            *candidates: str,
            default: str = ".",
            lookup: dict[str, int] = col_idx,
        ) -> str:
            for cand in candidates:
                idx = lookup.get(cand)
                if idx is not None and idx < len(row):
                    val = row[idx]
                    if val not in {".", "?"}:
                        return val
            return default

        row_buffer: list[str] = []
        while i < n_lines:
            raw_line = lines[i].strip()
            if (
                not raw_line
                or raw_line.startswith("#")
                or raw_line == "loop_"
                or raw_line.startswith("_")
                or raw_line.startswith("data_")
            ):
                break
            tokens = shlex.split(raw_line, posix=True)
            row_buffer.extend(tokens)
            while len(row_buffer) >= num_cols:
                row = row_buffer[:num_cols]
                row_buffer = row_buffer[num_cols:]

                rec_model = _parse_int_or_default(
                    _get_col(row, "_atom_site.pdbx_PDB_model_num", default="1"),
                    1,
                )
                if rec_model != model_num:
                    continue

                alt_id = _get_col(row, "_atom_site.label_alt_id", default=".")
                if alt_id not in {".", "?", "A"}:
                    continue

                record_type = _get_col(row, "_atom_site.group_PDB", default="ATOM")
                atom_id = _parse_int_or_default(
                    _get_col(row, "_atom_site.id", default=str(len(atoms) + 1)),
                    len(atoms) + 1,
                )
                atom_name = _get_col(
                    row,
                    "_atom_site.label_atom_id",
                    "_atom_site.auth_atom_id",
                    default="X",
                ).strip()
                res_name = _get_col(
                    row,
                    "_atom_site.label_comp_id",
                    "_atom_site.auth_comp_id",
                    default="UNK",
                ).strip()
                chain_id = _get_col(
                    row,
                    "_atom_site.label_asym_id",
                    "_atom_site.auth_asym_id",
                    default="A",
                ).strip()
                res_seq = _parse_int_or_default(
                    _get_col(
                        row,
                        "_atom_site.label_seq_id",
                        "_atom_site.auth_seq_id",
                        default="1",
                    ),
                    1,
                )
                element = _get_col(
                    row,
                    "_atom_site.type_symbol",
                    default=_infer_element_from_atom_name(atom_name),
                ).upper()
                x = float(_get_col(row, "_atom_site.Cartn_x", default="0.0"))
                y = float(_get_col(row, "_atom_site.Cartn_y", default="0.0"))
                z = float(_get_col(row, "_atom_site.Cartn_z", default="0.0"))
                b_factor = _parse_float_or_default(
                    _get_col(row, "_atom_site.B_iso_or_equiv", default="0.0"),
                    0.0,
                )
                atoms.append(
                    AtomRecord(
                        record_type=record_type,
                        atom_id=atom_id,
                        atom_name=atom_name,
                        res_name=res_name,
                        chain_id=chain_id,
                        res_seq=res_seq,
                        element=element,
                        x=x,
                        y=y,
                        z=z,
                        b_factor=b_factor,
                        model_num=rec_model,
                    )
                )
            i += 1

    coords = (
        np.array([[a.x, a.y, a.z] for a in atoms], dtype=np.float64)
        if atoms
        else np.zeros((0, 3), dtype=np.float64)
    )
    return StructureData(atoms=tuple(atoms), coords=coords, source=source)


def parse_pdb_text(
    text: str,
    *,
    model_num: int = 1,
    source: str = "<pdb>",
) -> StructureData:
    """Parse ``ATOM`` / ``HETATM`` records from PDB text using pure Python and NumPy."""
    atoms: list[AtomRecord] = []
    current_model = 1

    for line in text.splitlines():
        record = line[:6].strip()
        if record == "MODEL":
            parts = line.split()
            if len(parts) >= 2:
                current_model = _parse_int_or_default(parts[1], current_model)
            continue
        if record == "ENDMDL":
            if current_model == model_num and atoms:
                break
            continue
        if record not in {"ATOM", "HETATM"} or current_model != model_num:
            continue
        if len(line) < 54:
            continue

        alt_loc = line[16:17].strip()
        if alt_loc not in {"", "A"}:
            continue

        atom_id = _parse_int_or_default(line[6:11].strip(), len(atoms) + 1)
        atom_name = line[12:16].strip()
        res_name = line[17:20].strip()
        chain_id = line[21:22].strip() or "A"
        res_seq = _parse_int_or_default(line[22:26].strip(), 1)
        x = float(line[30:38].strip())
        y = float(line[38:46].strip())
        z = float(line[46:54].strip())
        b_factor = _parse_float_or_default(line[60:66].strip(), 0.0) if len(line) >= 66 else 0.0
        elem_field = line[76:78].strip() if len(line) >= 78 else ""
        element = elem_field.upper() if elem_field else _infer_element_from_atom_name(atom_name)

        atoms.append(
            AtomRecord(
                record_type=record,
                atom_id=atom_id,
                atom_name=atom_name,
                res_name=res_name,
                chain_id=chain_id,
                res_seq=res_seq,
                element=element,
                x=x,
                y=y,
                z=z,
                b_factor=b_factor,
                model_num=current_model,
            )
        )

    coords = (
        np.array([[a.x, a.y, a.z] for a in atoms], dtype=np.float64)
        if atoms
        else np.zeros((0, 3), dtype=np.float64)
    )
    return StructureData(atoms=tuple(atoms), coords=coords, source=source)


def parse_structure_file(path: str | Path, *, model_num: int = 1) -> StructureData:
    """Parse an mmCIF (``.cif`` / ``.mmcif``) or PDB (``.pdb`` / ``.ent``) file."""
    struct_path = Path(path)
    text = struct_path.read_text(encoding="utf-8")
    suffix = struct_path.suffix.lower()
    if suffix in {".cif", ".mmcif"} or "_atom_site." in text:
        return parse_mmcif_text(text, model_num=model_num, source=str(struct_path))
    return parse_pdb_text(text, model_num=model_num, source=str(struct_path))


def spec_from_reference_structure(
    structure: StructureData,
    *,
    center: AtomKey,
    neighbors: tuple[AtomKey, AtomKey, AtomKey] | tuple[AtomKey, AtomKey, AtomKey, AtomKey],
    label: str | None = None,
    min_abs_volume: float = 0.30,
) -> ChiralCenterSpec:
    """Derive a ``ChiralCenterSpec`` directly from a trusted reference conformer."""
    idx_map = structure.atom_index_map()
    if len(neighbors) == 3:
        origin = structure.coords[idx_map[center]]
        p1 = structure.coords[idx_map[neighbors[0]]]
        p2 = structure.coords[idx_map[neighbors[1]]]
        p3 = structure.coords[idx_map[neighbors[2]]]
    else:
        origin = structure.coords[idx_map[neighbors[3]]]
        p1 = structure.coords[idx_map[neighbors[0]]]
        p2 = structure.coords[idx_map[neighbors[1]]]
        p3 = structure.coords[idx_map[neighbors[2]]]
    vol = compute_signed_tetrahedral_volume(origin, p1, p2, p3)
    if abs(vol) < min_abs_volume:
        msg = (
            f"Reference chiral center {center} has near-zero volume ({vol:.4f} A^3); "
            "cannot establish stereochemical sign."
        )
        raise ValueError(msg)
    sign: Literal[-1, 1] = 1 if vol > 0.0 else -1
    return ChiralCenterSpec(
        center=center,
        neighbors=neighbors,
        expected_sign=sign,
        label=label,
        min_abs_volume=min_abs_volume,
    )


def check_amino_acid_chirality(
    structure: StructureData,
    *,
    min_signed_volume: float = 0.50,
    min_improper_deg: float = 15.0,
    max_improper_deg: float = 55.0,
) -> tuple[list[Violation], int]:
    """Verify L-stereochemistry at C-alpha for all non-glycine standard amino acids."""
    violations: list[Violation] = []
    checked = 0
    groups = structure.residue_groups()

    for (chain_id, res_seq), (res_name, atom_map) in sorted(groups.items()):
        if res_name not in CHIRAL_L_AMINO_ACIDS:
            continue
        if not {"N", "CA", "C", "CB"}.issubset(atom_map.keys()):
            continue

        checked += 1
        p_n = structure.coords[atom_map["N"]]
        p_ca = structure.coords[atom_map["CA"]]
        p_c = structure.coords[atom_map["C"]]
        p_cb = structure.coords[atom_map["CB"]]

        signed_vol = compute_signed_tetrahedral_volume(p_ca, p_n, p_c, p_cb)
        improper_deg = compute_dihedral_deg(p_ca, p_n, p_c, p_cb)
        loc = f"{chain_id}:{res_name}{res_seq}:CA"

        if signed_vol < -min_signed_volume:
            violations.append(
                Violation(
                    code="CHIRALITY_D_AMINO_ACID_FLIP",
                    gate=GATE_NAME,
                    location=loc,
                    issue_ref="jwohlwend/boltz#710",
                    message=(
                        f"Residue {res_name} at {chain_id}:{res_seq} has D-stereochemistry "
                        f"(signed volume {signed_vol:.3f} A^3, improper {improper_deg:.1f} deg; "
                        f"expected L-amino acid volume > +{min_signed_volume:.2f} A^3)."
                    ),
                    details={
                        "chain_id": chain_id,
                        "res_seq": res_seq,
                        "res_name": res_name,
                        "signed_volume": round(signed_vol, 6),
                        "improper_deg": round(improper_deg, 3),
                    },
                )
            )
        elif abs(signed_vol) <= min_signed_volume:
            violations.append(
                Violation(
                    code="CHIRALITY_PLANAR_CA",
                    gate=GATE_NAME,
                    location=loc,
                    issue_ref="jwohlwend/boltz#710",
                    message=(
                        f"Residue {res_name} at {chain_id}:{res_seq} has flattened C-alpha "
                        f"geometry (signed volume {signed_vol:.3f} A^3, "
                        f"improper {improper_deg:.1f} deg)."
                    ),
                    details={
                        "chain_id": chain_id,
                        "res_seq": res_seq,
                        "res_name": res_name,
                        "signed_volume": round(signed_vol, 6),
                        "improper_deg": round(improper_deg, 3),
                    },
                )
            )
        elif not (min_improper_deg <= improper_deg <= max_improper_deg):
            violations.append(
                Violation(
                    code="CHIRALITY_IMPROPER_DISTORTED",
                    gate=GATE_NAME,
                    location=loc,
                    issue_ref="jwohlwend/boltz#710",
                    message=(
                        f"Residue {res_name} at {chain_id}:{res_seq} has distorted C-alpha "
                        f"improper torsion {improper_deg:.1f} deg "
                        f"(expected [{min_improper_deg:.1f}, {max_improper_deg:.1f}] deg)."
                    ),
                    details={
                        "chain_id": chain_id,
                        "res_seq": res_seq,
                        "res_name": res_name,
                        "signed_volume": round(signed_vol, 6),
                        "improper_deg": round(improper_deg, 3),
                    },
                )
            )

    return violations, checked


def check_chiral_centers(
    structure: StructureData,
    chiral_centers: Sequence[ChiralCenterSpec],
) -> tuple[list[Violation], int]:
    """Verify general sp3 tetrahedral chiral centers against expected oriented volume signs."""
    violations: list[Violation] = []
    idx_map = structure.atom_index_map()
    checked = 0

    for spec in chiral_centers:
        c_chain, c_res, c_atom = spec.center
        loc = spec.label or f"{c_chain}:{c_res}:{c_atom}"
        required: tuple[AtomKey, ...] = (spec.center, *spec.neighbors)
        missing = [key for key in required if key not in idx_map]
        if missing:
            violations.append(
                Violation(
                    code="CHIRALITY_ATOM_MISSING",
                    gate=GATE_NAME,
                    location=loc,
                    issue_ref="jwohlwend/boltz#736",
                    message=f"Missing chiral center or substituent atoms: {missing}.",
                    details={"missing_atoms": [list(k) for k in missing]},
                )
            )
            continue

        checked += 1
        if len(spec.neighbors) == 3:
            origin = structure.coords[idx_map[spec.center]]
            p1 = structure.coords[idx_map[spec.neighbors[0]]]
            p2 = structure.coords[idx_map[spec.neighbors[1]]]
            p3 = structure.coords[idx_map[spec.neighbors[2]]]
        else:
            origin = structure.coords[idx_map[spec.neighbors[3]]]
            p1 = structure.coords[idx_map[spec.neighbors[0]]]
            p2 = structure.coords[idx_map[spec.neighbors[1]]]
            p3 = structure.coords[idx_map[spec.neighbors[2]]]

        vol = compute_signed_tetrahedral_volume(origin, p1, p2, p3)
        if abs(vol) < spec.min_abs_volume:
            violations.append(
                Violation(
                    code="CHIRALITY_CENTER_FLATTENED",
                    gate=GATE_NAME,
                    location=loc,
                    issue_ref="jwohlwend/boltz#736",
                    message=(
                        f"Chiral center {loc} is flattened "
                        f"(|det|={abs(vol):.3f} A^3 < {spec.min_abs_volume:.3f} A^3)."
                    ),
                    details={
                        "signed_volume": round(vol, 6),
                        "expected_sign": spec.expected_sign,
                        "min_abs_volume": spec.min_abs_volume,
                    },
                )
            )
        elif (vol > 0.0 and spec.expected_sign < 0) or (vol < 0.0 and spec.expected_sign > 0):
            violations.append(
                Violation(
                    code="CHIRALITY_CENTER_INVERTED",
                    gate=GATE_NAME,
                    location=loc,
                    issue_ref="jwohlwend/boltz#736",
                    message=(
                        f"Chiral center {loc} has inverted stereochemistry "
                        f"(signed volume {vol:.3f} A^3; expected sign {spec.expected_sign:+d})."
                    ),
                    details={
                        "signed_volume": round(vol, 6),
                        "expected_sign": spec.expected_sign,
                    },
                )
            )

    return violations, checked


def check_backbone_bonds(
    structure: StructureData,
    *,
    bond_tolerance: float = 0.15,
) -> tuple[list[Violation], int]:
    """Verify intra-residue backbone and inter-residue peptide bond lengths."""
    violations: list[Violation] = []
    checked = 0
    groups = structure.residue_groups()

    by_chain: dict[str, list[tuple[int, str, dict[str, int]]]] = {}
    for (chain_id, res_seq), (res_name, atom_map) in sorted(groups.items()):
        if res_name in STANDARD_AMINO_ACIDS:
            by_chain.setdefault(chain_id, []).append((res_seq, res_name, atom_map))

    intra_specs = (
        ("N", "CA", IDEAL_N_CA),
        ("CA", "C", IDEAL_CA_C),
        ("C", "O", IDEAL_C_O),
    )

    for chain_id, residues in by_chain.items():
        residues.sort(key=lambda item: item[0])
        for idx, (res_seq, res_name, atom_map) in enumerate(residues):
            for a1, a2, ideal in intra_specs:
                if a1 in atom_map and a2 in atom_map:
                    checked += 1
                    dist = float(
                        np.linalg.norm(
                            structure.coords[atom_map[a1]] - structure.coords[atom_map[a2]]
                        )
                    )
                    if abs(dist - ideal) > bond_tolerance:
                        violations.append(
                            Violation(
                                code="BACKBONE_BOND_OUT_OF_RANGE",
                                gate=GATE_NAME,
                                location=f"{chain_id}:{res_name}{res_seq}:{a1}-{a2}",
                                issue_ref="jwohlwend/boltz#710",
                                message=(
                                    f"Backbone bond {a1}-{a2} in {chain_id}:{res_name}{res_seq} "
                                    f"is {dist:.3f} A "
                                    f"(ideal {ideal:.3f} +/- {bond_tolerance:.2f} A)."
                                ),
                                details={
                                    "chain_id": chain_id,
                                    "res_seq": res_seq,
                                    "res_name": res_name,
                                    "bond": f"{a1}-{a2}",
                                    "distance": round(dist, 4),
                                    "ideal": ideal,
                                    "tolerance": bond_tolerance,
                                },
                            )
                        )

            if idx + 1 < len(residues):
                next_seq, next_name, next_map = residues[idx + 1]
                if next_seq == res_seq + 1 and "C" in atom_map and "N" in next_map:
                    checked += 1
                    dist = float(
                        np.linalg.norm(
                            structure.coords[atom_map["C"]] - structure.coords[next_map["N"]]
                        )
                    )
                    if abs(dist - IDEAL_PEPTIDE_C_N) > bond_tolerance:
                        violations.append(
                            Violation(
                                code="PEPTIDE_BOND_OUT_OF_RANGE",
                                gate=GATE_NAME,
                                location=(
                                    f"{chain_id}:{res_name}{res_seq}:C-{next_name}{next_seq}:N"
                                ),
                                issue_ref="jwohlwend/boltz#710",
                                message=(
                                    f"Peptide bond C({res_seq})-N({next_seq}) in chain "
                                    f"{chain_id} is {dist:.3f} A "
                                    f"(ideal {IDEAL_PEPTIDE_C_N:.3f} +/- {bond_tolerance:.2f} A)."
                                ),
                                details={
                                    "chain_id": chain_id,
                                    "res_seq_1": res_seq,
                                    "res_seq_2": next_seq,
                                    "distance": round(dist, 4),
                                    "ideal": IDEAL_PEPTIDE_C_N,
                                    "tolerance": bond_tolerance,
                                },
                            )
                        )

    return violations, checked


def check_steric_clashes(
    structure: StructureData,
    *,
    clash_cutoff: float = 2.0,
    intra_residue_floor: float = 0.90,
    covalent_bonds: Iterable[tuple[AtomKey, AtomKey]] = (),
) -> tuple[list[Violation], float | None]:
    """Detect severe non-bonded heavy-atom steric clashes and intra-residue overlaps."""
    heavy_indices = [
        idx for idx, atom in enumerate(structure.atoms) if atom.element not in {"H", "D"}
    ]
    if len(heavy_indices) < 2:
        return [], None

    heavy_atoms = [structure.atoms[idx] for idx in heavy_indices]
    coords = structure.coords[heavy_indices]
    diff = coords[:, None, :] - coords[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=-1)

    explicit_bonds: set[frozenset[AtomKey]] = {frozenset((a, b)) for a, b in covalent_bonds}
    violations: list[Violation] = []
    min_nonbonded: float | None = None

    n_heavy = len(heavy_atoms)
    tri_i, tri_j = np.triu_indices(n_heavy, k=1)
    pair_dists = dist_mat[tri_i, tri_j]

    # Pre-filter pairs below clash_cutoff to avoid Python loop overhead on distant atoms.
    close_mask = pair_dists < clash_cutoff
    close_indices = np.flatnonzero(close_mask)

    for flat_idx in close_indices:
        i = int(tri_i[flat_idx])
        j = int(tri_j[flat_idx])
        dist = float(pair_dists[flat_idx])
        ai = heavy_atoms[i]
        aj = heavy_atoms[j]

        if frozenset((ai.key, aj.key)) in explicit_bonds:
            continue

        same_chain = ai.chain_id == aj.chain_id
        same_residue = same_chain and ai.res_seq == aj.res_seq

        if same_residue:
            if dist < intra_residue_floor:
                violations.append(
                    Violation(
                        code="INTRA_RESIDUE_OVERLAP",
                        gate=GATE_NAME,
                        location=(
                            f"{ai.chain_id}:{ai.res_name}{ai.res_seq}:{ai.atom_name}-{aj.atom_name}"
                        ),
                        issue_ref="jwohlwend/boltz#710",
                        message=(
                            f"Severe intra-residue overlap between {ai.atom_name} and "
                            f"{aj.atom_name} in {ai.chain_id}:{ai.res_name}{ai.res_seq} "
                            f"({dist:.3f} A < {intra_residue_floor:.2f} A)."
                        ),
                        details={
                            "atom1": list(ai.key),
                            "atom2": list(aj.key),
                            "distance": round(dist, 4),
                            "threshold": intra_residue_floor,
                        },
                    )
                )
            continue

        # Exclude adjacent peptide junction 1-2 and 1-3 pairs.
        if (
            same_chain
            and aj.res_seq == ai.res_seq + 1
            and (ai.atom_name, aj.atom_name) in ADJACENT_PEPTIDE_EXCLUDED_PAIRS
        ):
            continue
        if (
            same_chain
            and ai.res_seq == aj.res_seq + 1
            and (aj.atom_name, ai.atom_name) in ADJACENT_PEPTIDE_EXCLUDED_PAIRS
        ):
            continue

        # Exclude physical disulfide bridges (CYS SG - CYS SG ~ 2.03 A).
        if (
            ai.res_name == "CYS"
            and aj.res_name == "CYS"
            and ai.atom_name == "SG"
            and aj.atom_name == "SG"
            and 1.80 <= dist <= 2.25
        ):
            continue

        if min_nonbonded is None or dist < min_nonbonded:
            min_nonbonded = dist

        violations.append(
            Violation(
                code="STERIC_CLASH_SEVERE",
                gate=GATE_NAME,
                location=(
                    f"{ai.chain_id}:{ai.res_name}{ai.res_seq}:{ai.atom_name}--"
                    f"{aj.chain_id}:{aj.res_name}{aj.res_seq}:{aj.atom_name}"
                ),
                issue_ref="jwohlwend/boltz#710",
                message=(
                    f"Severe non-bonded steric clash between "
                    f"{ai.chain_id}:{ai.res_name}{ai.res_seq}:{ai.atom_name} and "
                    f"{aj.chain_id}:{aj.res_name}{aj.res_seq}:{aj.atom_name} "
                    f"({dist:.3f} A < {clash_cutoff:.2f} A)."
                ),
                details={
                    "atom1": list(ai.key),
                    "atom2": list(aj.key),
                    "distance": round(dist, 4),
                    "cutoff": clash_cutoff,
                },
            )
        )

    # If no pairs were below clash_cutoff, still compute minimum non-bonded distance for reporting.
    if min_nonbonded is None:
        non_same_res = [
            float(pair_dists[k])
            for k in range(len(pair_dists))
            if not (
                heavy_atoms[int(tri_i[k])].chain_id == heavy_atoms[int(tri_j[k])].chain_id
                and abs(heavy_atoms[int(tri_i[k])].res_seq - heavy_atoms[int(tri_j[k])].res_seq)
                <= 1
            )
        ]
        if non_same_res:
            min_nonbonded = min(non_same_res)

    return violations, min_nonbonded


def validate_structure_geometry(
    structure: StructureData | str | Path,
    *,
    chiral_centers: Sequence[ChiralCenterSpec] = (),
    min_signed_volume: float = 0.50,
    bond_tolerance: float = 0.15,
    clash_cutoff: float = 2.0,
    intra_residue_floor: float = 0.90,
    covalent_bonds: Iterable[tuple[AtomKey, AtomKey]] = (),
) -> GateReport:
    """Run the complete Gate 2 3D stereochemistry and physical geometry suite."""
    struct = structure if isinstance(structure, StructureData) else parse_structure_file(structure)

    if len(struct.atoms) == 0:
        return GateReport(
            gate=GATE_NAME,
            passed=False,
            violations=(
                Violation(
                    code="GEOMETRY_EMPTY_STRUCTURE",
                    gate=GATE_NAME,
                    location=struct.source,
                    message="Parsed structure contains zero atoms.",
                ),
            ),
            metrics={"atom_count": 0},
        )

    violations: list[Violation] = []

    if not np.all(np.isfinite(struct.coords)):
        bad_count = int(np.sum(~np.all(np.isfinite(struct.coords), axis=1)))
        violations.append(
            Violation(
                code="GEOMETRY_NON_FINITE_COORDS",
                gate=GATE_NAME,
                location=struct.source,
                message=f"Structure contains {bad_count} atoms with NaN or Inf coordinates.",
                details={"non_finite_atoms": bad_count},
            )
        )
        return GateReport(
            gate=GATE_NAME,
            passed=False,
            violations=tuple(violations),
            metrics={"atom_count": len(struct.atoms)},
        )

    aa_violations, aa_checked = check_amino_acid_chirality(
        struct,
        min_signed_volume=min_signed_volume,
    )
    center_violations, centers_checked = check_chiral_centers(struct, chiral_centers)
    bond_violations, bonds_checked = check_backbone_bonds(
        struct,
        bond_tolerance=bond_tolerance,
    )
    clash_violations, min_nonbonded = check_steric_clashes(
        struct,
        clash_cutoff=clash_cutoff,
        intra_residue_floor=intra_residue_floor,
        covalent_bonds=covalent_bonds,
    )

    violations.extend(aa_violations)
    violations.extend(center_violations)
    violations.extend(bond_violations)
    violations.extend(clash_violations)

    passed = all(v.severity != "error" for v in violations)
    metrics: dict[str, Any] = {
        "atom_count": len(struct.atoms),
        "residue_count": len(struct.residue_groups()),
        "chiral_residues_checked": aa_checked,
        "chiral_centers_checked": centers_checked,
        "backbone_bonds_checked": bonds_checked,
        "clash_count": len(clash_violations),
        "min_nonbonded_distance": round(min_nonbonded, 4) if min_nonbonded is not None else None,
    }
    return GateReport(
        gate=GATE_NAME,
        passed=passed,
        violations=tuple(violations),
        metrics=metrics,
    )
