"""Canonical physical fixtures and adversarial corruptors for all Boltz failure modes."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numpy.typing import NDArray

from boltz_invariants_gate.geometry_gate import (
    AtomRecord,
    ChiralCenterSpec,
    StructureData,
)


def _nerf_place(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    c: NDArray[np.float64],
    bond_len: float,
    bond_angle_deg: float,
    dihedral_deg: float,
) -> NDArray[np.float64]:
    """Place atom D given A-B-C using Natural Extension Reference Frame (NeRF)."""
    bc = c - b
    bc_unit = bc / np.linalg.norm(bc)
    ab = b - a
    n = np.cross(ab, bc_unit)
    n_unit = n / np.linalg.norm(n)
    m = np.cross(n_unit, bc_unit)

    theta = np.deg2rad(180.0 - bond_angle_deg)
    phi = np.deg2rad(dihedral_deg)
    d_local = bond_len * np.array(
        [
            np.cos(theta),
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
        ],
        dtype=np.float64,
    )
    frame = np.column_stack([bc_unit, m, n_unit])
    out: NDArray[np.float64] = np.asarray(c + frame @ d_local, dtype=np.float64)
    return out


def _place_l_cbeta(
    p_n: NDArray[np.float64],
    p_ca: NDArray[np.float64],
    p_c: NDArray[np.float64],
    *,
    bond_len: float = 1.521,
) -> NDArray[np.float64]:
    """Place an ideal tetrahedral L-amino acid C-beta atom from (N, CA, C).

    Guarantees exact positive signed tetrahedral volume det([N-CA, C-CA, CB-CA]) > 0
    and improper torsion dihedral(CA, N, C, CB) ~ +34 deg.
    """
    u_n = (p_n - p_ca) / np.linalg.norm(p_n - p_ca)
    u_c = (p_c - p_ca) / np.linalg.norm(p_c - p_ca)
    bisector = u_n + u_c
    bisector_unit = bisector / np.linalg.norm(bisector)
    normal = np.cross(u_n, u_c)
    normal_unit = normal / np.linalg.norm(normal)

    # For ideal tetrahedral geometry around CA:
    # u_cb . u_n = u_cb . u_c = cos(109.47 deg) = -1/3.
    # Let u_cb = alpha * bisector_unit + beta * normal_unit.
    # Since u_n . bisector_unit = cos(theta_NC / 2), alpha = (-1/3) / cos(theta_NC / 2).
    cos_half = float(np.dot(u_n, bisector_unit))
    alpha = (-1.0 / 3.0) / cos_half
    beta = float(np.sqrt(max(0.0, 1.0 - alpha * alpha)))
    # det([u_n, u_c, u_cb]) = (u_n x u_c) . u_cb = ||u_n x u_c|| * beta > 0 -> L-chirality.
    u_cb = alpha * bisector_unit + beta * normal_unit
    out: NDArray[np.float64] = np.asarray(p_ca + bond_len * u_cb, dtype=np.float64)
    return out


def build_canonical_l_helix_atoms(
    residues: tuple[str, ...] = ("ALA", "VAL", "LEU", "GLY", "VAL", "ALA"),
    *,
    chain_id: str = "A",
    include_ligand: bool = True,
) -> list[AtomRecord]:
    """Construct a physically exact right-handed L-alpha-helix with optional tetrahedral ligand."""
    phi_deg = -57.0
    psi_deg = -47.0
    omega_deg = 180.0

    # Anchor residue 1 backbone (N1, CA1, C1).
    n1 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    ca1 = np.array([1.458, 0.0, 0.0], dtype=np.float64)
    ang_ncac = np.deg2rad(111.2)
    c1 = ca1 + 1.525 * np.array([-np.cos(ang_ncac), np.sin(ang_ncac), 0.0], dtype=np.float64)

    backbone: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = [
        (n1, ca1, c1)
    ]

    for _ in range(1, len(residues)):
        prev_n, prev_ca, prev_c = backbone[-1]
        next_n = _nerf_place(prev_n, prev_ca, prev_c, 1.329, 116.2, psi_deg)
        next_ca = _nerf_place(prev_ca, prev_c, next_n, 1.458, 121.7, omega_deg)
        next_c = _nerf_place(prev_c, next_n, next_ca, 1.525, 111.2, phi_deg)
        backbone.append((next_n, next_ca, next_c))

    atoms: list[AtomRecord] = []
    atom_serial = 1

    for idx, res_name in enumerate(residues):
        p_n, p_ca, p_c = backbone[idx]
        if idx + 1 < len(residues):
            next_n = backbone[idx + 1][0]
            p_o = _nerf_place(next_n, p_ca, p_c, 1.231, 120.8, 180.0)
        else:
            p_o = _nerf_place(p_n, p_ca, p_c, 1.231, 120.8, psi_deg + 180.0)

        res_seq = idx + 1
        for aname, elem, pos in (
            ("N", "N", p_n),
            ("CA", "C", p_ca),
            ("C", "C", p_c),
            ("O", "O", p_o),
        ):
            atoms.append(
                AtomRecord(
                    record_type="ATOM",
                    atom_id=atom_serial,
                    atom_name=aname,
                    res_name=res_name,
                    chain_id=chain_id,
                    res_seq=res_seq,
                    element=elem,
                    x=float(pos[0]),
                    y=float(pos[1]),
                    z=float(pos[2]),
                    b_factor=92.5,
                )
            )
            atom_serial += 1

        if res_name != "GLY":
            p_cb = _place_l_cbeta(p_n, p_ca, p_c)
            atoms.append(
                AtomRecord(
                    record_type="ATOM",
                    atom_id=atom_serial,
                    atom_name="CB",
                    res_name=res_name,
                    chain_id=chain_id,
                    res_seq=res_seq,
                    element="C",
                    x=float(p_cb[0]),
                    y=float(p_cb[1]),
                    z=float(p_cb[2]),
                    b_factor=91.0,
                )
            )
            atom_serial += 1

    if include_ligand:
        # Place an ideal sp3 tetrahedral chiral ligand well separated from the helix.
        origin = np.array([15.0, 15.0, 15.0], dtype=np.float64)
        scale = 1.54 / np.sqrt(3.0)
        lig_atoms = (
            ("C2", "C", origin),
            ("O1", "O", origin + scale * np.array([1.0, 1.0, 1.0])),
            ("N1", "N", origin + scale * np.array([1.0, -1.0, -1.0])),
            ("C3", "C", origin + scale * np.array([-1.0, 1.0, -1.0])),
            ("C4", "C", origin + scale * np.array([-1.0, -1.0, 1.0])),
        )
        for aname, elem, pos in lig_atoms:
            atoms.append(
                AtomRecord(
                    record_type="HETATM",
                    atom_id=atom_serial,
                    atom_name=aname,
                    res_name="LIG",
                    chain_id="B",
                    res_seq=1,
                    element=elem,
                    x=float(pos[0]),
                    y=float(pos[1]),
                    z=float(pos[2]),
                    b_factor=88.0,
                )
            )
            atom_serial += 1

    return atoms


def atoms_to_structure(atoms: list[AtomRecord], *, source: str = "<fixture>") -> StructureData:
    """Wrap a list of AtomRecord entries into a StructureData object."""
    coords = np.array([[a.x, a.y, a.z] for a in atoms], dtype=np.float64)
    return StructureData(atoms=tuple(atoms), coords=coords, source=source)


def structure_to_mmcif(structure: StructureData, *, block_name: str = "boltz_fixture") -> str:
    """Serialize a StructureData instance into Boltz-compatible mmCIF format."""
    lines = [
        f"data_{block_name}",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_PDB_model_num",
    ]
    for atom in structure.atoms:
        lines.append(
            f"{atom.record_type} {atom.atom_id} {atom.element} {atom.atom_name} . "
            f"{atom.res_name} {atom.chain_id} {atom.res_seq} "
            f"{atom.x:.4f} {atom.y:.4f} {atom.z:.4f} {atom.b_factor:.2f} {atom.model_num}"
        )
    return "\n".join(lines) + "\n"


def structure_to_pdb(structure: StructureData) -> str:
    """Serialize a StructureData instance into standard PDB fixed-column format."""
    lines: list[str] = []
    for atom in structure.atoms:
        aname = f" {atom.atom_name:<3}" if len(atom.atom_name) < 4 else atom.atom_name[:4]
        lines.append(
            f"{atom.record_type:<6}{atom.atom_id:>5d} {aname} {atom.res_name:>3} "
            f"{atom.chain_id[0]}{atom.res_seq:>4d}    "
            f"{atom.x:8.3f}{atom.y:8.3f}{atom.z:8.3f}  1.00{atom.b_factor:6.2f}"
            f"          {atom.element:>2}"
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


def default_ligand_chiral_spec() -> ChiralCenterSpec:
    """Return the exact sp3 ChiralCenterSpec for ligand C2 in the canonical fixture."""
    # For O1=(1,1,1), N1=(1,-1,-1), C3=(-1,1,-1), C4=(-1,-1,1):
    # det([O1-C4, N1-C4, C3-C4]) = +16 * scale^3 > 0.
    return ChiralCenterSpec(
        center=("B", 1, "C2"),
        neighbors=(("B", 1, "O1"), ("B", 1, "N1"), ("B", 1, "C3"), ("B", 1, "C4")),
        expected_sign=1,
        label="B:LIG1:C2",
    )


def inject_d_amino_acid_flip(
    structure: StructureData,
    *,
    chain_id: str = "A",
    res_seq: int = 2,
) -> StructureData:
    """Reflect CB across the (N, CA, C) plane to convert an L-residue to D (Boltz #710)."""
    idx_map = structure.atom_index_map()
    p_n = structure.coords[idx_map[(chain_id, res_seq, "N")]]
    p_ca = structure.coords[idx_map[(chain_id, res_seq, "CA")]]
    p_c = structure.coords[idx_map[(chain_id, res_seq, "C")]]
    cb_idx = idx_map[(chain_id, res_seq, "CB")]
    p_cb = structure.coords[cb_idx]

    normal = np.cross(p_n - p_ca, p_c - p_ca)
    normal_unit = normal / np.linalg.norm(normal)
    v_cb = p_cb - p_ca
    v_cb_reflected = v_cb - 2.0 * float(np.dot(v_cb, normal_unit)) * normal_unit
    new_cb = p_ca + v_cb_reflected

    atoms = list(structure.atoms)
    old = atoms[cb_idx]
    atoms[cb_idx] = AtomRecord(
        record_type=old.record_type,
        atom_id=old.atom_id,
        atom_name=old.atom_name,
        res_name=old.res_name,
        chain_id=old.chain_id,
        res_seq=old.res_seq,
        element=old.element,
        x=float(new_cb[0]),
        y=float(new_cb[1]),
        z=float(new_cb[2]),
        b_factor=old.b_factor,
        model_num=old.model_num,
    )
    return atoms_to_structure(atoms, source="<d_flip>")


def inject_ligand_chiral_inversion(
    structure: StructureData,
    *,
    chain_id: str = "B",
    res_seq: int = 1,
    center_atom: str = "C2",
) -> StructureData:
    """Invert all ligand atoms across the chiral center plane z -> 2*z0 - z (Boltz #736)."""
    idx_map = structure.atom_index_map()
    z0 = float(structure.coords[idx_map[(chain_id, res_seq, center_atom)]][2])
    atoms: list[AtomRecord] = []
    for atom in structure.atoms:
        if atom.chain_id == chain_id and atom.res_seq == res_seq:
            atoms.append(
                AtomRecord(
                    record_type=atom.record_type,
                    atom_id=atom.atom_id,
                    atom_name=atom.atom_name,
                    res_name=atom.res_name,
                    chain_id=atom.chain_id,
                    res_seq=atom.res_seq,
                    element=atom.element,
                    x=atom.x,
                    y=atom.y,
                    z=2.0 * z0 - atom.z,
                    b_factor=atom.b_factor,
                    model_num=atom.model_num,
                )
            )
        else:
            atoms.append(atom)
    return atoms_to_structure(atoms, source="<chiral_inverted_ligand>")


def build_valid_boltz_schema() -> dict[str, Any]:
    """Return a clean Boltz v1 YAML schema with protein, RNA, ligand, and valid constraints."""
    return {
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": "AVLGVA",
                    "msa": "empty",
                }
            },
            {
                "rna": {
                    "id": "R",
                    "sequence": "GCAU",
                }
            },
            {
                "ligand": {
                    "id": "B",
                    "smiles": "C[C@H](O)N",
                }
            },
        ],
        "constraints": [
            {
                "pocket": {
                    "binder": "B",
                    "contacts": [["A", 1], ["A", 2], ["A", 6]],
                    "max_distance": 6.0,
                }
            },
            {
                "contact": {
                    "token1": ["A", 2],
                    "token2": ["B", "C2"],
                    "max_distance": 5.0,
                }
            },
            {
                "bond": {
                    "atom1": ["A", 1, "C"],
                    "atom2": ["A", 2, "N"],
                }
            },
        ],
        "properties": [
            {
                "affinity": {
                    "binder": "B",
                }
            }
        ],
    }


def simulate_boltz_msa_pairing(*, buggy_visited: bool) -> list[dict[int, int]]:
    """Reproduce Boltz ``construct_paired_msa`` visited-set logic (Boltz #732).

    When ``buggy_visited=True``, uses the exact buggy comprehension from
    ``featurizerv2.py:324`` where ``visited`` stores ``(taxon, (chain_id, seq_idx))``
    instead of ``(chain_id, seq_idx)``, causing paired sequences to be emitted again.
    """
    chain_ids = [0, 1]
    msa_lengths = {0: 4, 1: 4}
    # Taxon 101 matches (chain 0, seq 1) with (chain 1, seq 1).
    # Taxon 202 matches (chain 0, seq 2) with (chain 1, seq 2).
    taxonomy_map: list[tuple[int, list[tuple[int, int]]]] = [
        (101, [(0, 1), (1, 1)]),
        (202, [(0, 2), (1, 2)]),
    ]

    if buggy_visited:
        # Exact Boltz #732 bug: ``c`` is the taxon ID, ``s`` is the (chain_id, seq_idx) tuple.
        visited: set[Any] = {(c, s) for c, items in taxonomy_map for s in items}
    else:
        visited = {(cid, seq_idx) for _, items in taxonomy_map for cid, seq_idx in items}

    available = {
        c: deque(i for i in range(1, msa_lengths[c]) if (c, i) not in visited) for c in chain_ids
    }

    pairing: list[dict[int, int]] = [dict.fromkeys(chain_ids, 0)]
    for _, pairs in taxonomy_map:
        row: dict[int, int] = {}
        for cid, seq_idx in pairs:
            row[cid] = seq_idx
        for cid in chain_ids:
            if cid not in row:
                row[cid] = available[cid].popleft() if available[cid] else -1
        pairing.append(row)

    max_left = max(len(q) for q in available.values())
    for _ in range(max_left):
        row = {}
        for cid in chain_ids:
            row[cid] = available[cid].popleft() if available[cid] else -1
        pairing.append(row)

    return pairing


def build_valid_template_frames(
    num_tokens: int = 8,
    *,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Generate valid SO(3) template rotation matrices, translations, and C-alpha coords."""
    rng = np.random.default_rng(seed)
    rots = np.zeros((1, num_tokens, 3, 3), dtype=np.float64)
    for i in range(num_tokens):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0.0:
            q[:, 0] *= -1.0
        rots[0, i] = q
    trans = rng.normal(scale=10.0, size=(1, num_tokens, 3))
    ca = trans + rng.normal(scale=0.5, size=(1, num_tokens, 3))
    return rots, trans, ca
