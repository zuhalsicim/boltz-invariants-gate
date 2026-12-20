"""Tests for Gate 2: mmCIF/PDB parsing, L/D chirality, sp3 chirality, bonds, and clashes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from boltz_invariants_gate.geometry_gate import (
    AtomRecord,
    compute_dihedral_deg,
    compute_signed_tetrahedral_volume,
    parse_mmcif_text,
    parse_pdb_text,
    parse_structure_file,
    spec_from_reference_structure,
    validate_structure_geometry,
)
from tests.fixtures import (
    atoms_to_structure,
    build_canonical_l_helix_atoms,
    default_ligand_chiral_spec,
    inject_d_amino_acid_flip,
    inject_ligand_chiral_inversion,
    structure_to_mmcif,
    structure_to_pdb,
)


def test_canonical_l_helix_and_ligand_pass_mmcif_and_pdb(tmp_path: Path) -> None:
    struct = atoms_to_structure(build_canonical_l_helix_atoms())
    chiral_spec = default_ligand_chiral_spec()

    mmcif_path = tmp_path / "canonical.cif"
    mmcif_path.write_text(structure_to_mmcif(struct), encoding="utf-8")
    pdb_path = tmp_path / "canonical.pdb"
    pdb_path.write_text(structure_to_pdb(struct), encoding="utf-8")

    for path in (mmcif_path, pdb_path):
        parsed = parse_structure_file(path)
        report = validate_structure_geometry(parsed, chiral_centers=[chiral_spec])
        assert report.passed is True, report.violations
        assert report.metrics["chiral_residues_checked"] == 5  # 6 residues minus 1 GLY
        assert report.metrics["chiral_centers_checked"] == 1
        assert report.metrics["clash_count"] == 0


def test_d_valine_chirality_flip_detected() -> None:
    """Boltz #710: L-VAL -> D-VAL stereochemical inversion must be caught."""
    struct = atoms_to_structure(build_canonical_l_helix_atoms())
    flipped = inject_d_amino_acid_flip(struct, chain_id="A", res_seq=2)

    report = validate_structure_geometry(flipped)
    assert report.passed is False
    codes = [v.code for v in report.violations]
    assert "CHIRALITY_D_AMINO_ACID_FLIP" in codes
    flip_violation = next(v for v in report.violations if v.code == "CHIRALITY_D_AMINO_ACID_FLIP")
    assert flip_violation.location == "A:VAL2:CA"
    assert flip_violation.issue_ref == "jwohlwend/boltz#710"
    assert flip_violation.details["signed_volume"] < 0.0
    assert flip_violation.details["improper_deg"] < 0.0


def test_ligand_sp3_chiral_inversion_detected() -> None:
    """Boltz #736: sp3 chiral center inversion in SMILES ligand must be caught."""
    clean = atoms_to_structure(build_canonical_l_helix_atoms())
    ref_spec = spec_from_reference_structure(
        clean,
        center=("B", 1, "C2"),
        neighbors=(("B", 1, "O1"), ("B", 1, "N1"), ("B", 1, "C3"), ("B", 1, "C4")),
        label="B:LIG1:C2",
    )
    assert validate_structure_geometry(clean, chiral_centers=[ref_spec]).passed is True

    inverted = inject_ligand_chiral_inversion(clean)
    report = validate_structure_geometry(inverted, chiral_centers=[ref_spec])
    assert report.passed is False
    assert any(v.code == "CHIRALITY_CENTER_INVERTED" for v in report.violations)
    inv_v = next(v for v in report.violations if v.code == "CHIRALITY_CENTER_INVERTED")
    assert inv_v.location == "B:LIG1:C2"
    assert inv_v.issue_ref == "jwohlwend/boltz#736"


def test_ligand_sp3_flattened_center_detected() -> None:
    clean = atoms_to_structure(build_canonical_l_helix_atoms())
    ref_spec = default_ligand_chiral_spec()
    # Flatten all ligand atoms into the z = 15.0 plane.
    atoms = [
        AtomRecord(
            record_type=a.record_type,
            atom_id=a.atom_id,
            atom_name=a.atom_name,
            res_name=a.res_name,
            chain_id=a.chain_id,
            res_seq=a.res_seq,
            element=a.element,
            x=a.x,
            y=a.y,
            z=15.0 if a.chain_id == "B" else a.z,
            b_factor=a.b_factor,
            model_num=a.model_num,
        )
        for a in clean.atoms
    ]
    flattened = atoms_to_structure(atoms)
    report = validate_structure_geometry(flattened, chiral_centers=[ref_spec])
    assert report.passed is False
    assert any(v.code == "CHIRALITY_CENTER_FLATTENED" for v in report.violations)


def test_stretched_peptide_bond_and_steric_clash_detected() -> None:
    """Boltz #710: distorted peptide bond lengths and severe heavy-atom clashes fail."""
    clean = atoms_to_structure(build_canonical_l_helix_atoms())
    atoms = list(clean.atoms)

    # Stretch residue 3 N away from residue 2 C to break peptide bond C(2)-N(3),
    # and move ligand C2 right onto residue 1 CA to inject a severe steric clash.
    idx_map = clean.atom_index_map()
    res1_ca = clean.coords[idx_map[("A", 1, "CA")]]
    for i, a in enumerate(atoms):
        if a.chain_id == "A" and a.res_seq == 3 and a.atom_name == "N":
            atoms[i] = AtomRecord(
                record_type=a.record_type,
                atom_id=a.atom_id,
                atom_name=a.atom_name,
                res_name=a.res_name,
                chain_id=a.chain_id,
                res_seq=a.res_seq,
                element=a.element,
                x=a.x + 1.5,
                y=a.y,
                z=a.z,
                b_factor=a.b_factor,
            )
        elif a.chain_id == "B" and a.atom_name == "C4":
            atoms[i] = AtomRecord(
                record_type=a.record_type,
                atom_id=a.atom_id,
                atom_name=a.atom_name,
                res_name=a.res_name,
                chain_id=a.chain_id,
                res_seq=a.res_seq,
                element=a.element,
                x=float(res1_ca[0] + 0.8),
                y=float(res1_ca[1]),
                z=float(res1_ca[2]),
                b_factor=a.b_factor,
            )

    corrupted = atoms_to_structure(atoms)
    report = validate_structure_geometry(corrupted)
    assert report.passed is False
    codes = {v.code for v in report.violations}
    assert "PEPTIDE_BOND_OUT_OF_RANGE" in codes
    assert "BACKBONE_BOND_OUT_OF_RANGE" in codes
    assert "STERIC_CLASH_SEVERE" in codes


def test_mmcif_and_pdb_parsers_roundtrip_coordinates() -> None:
    struct = atoms_to_structure(build_canonical_l_helix_atoms())
    from_cif = parse_mmcif_text(structure_to_mmcif(struct))
    from_pdb = parse_pdb_text(structure_to_pdb(struct))
    assert len(from_cif.atoms) == len(struct.atoms)
    assert len(from_pdb.atoms) == len(struct.atoms)
    assert np.allclose(from_cif.coords, struct.coords, atol=1e-3)
    assert np.allclose(from_pdb.coords, struct.coords, atol=1e-2)


def test_three_neighbor_implicit_hydrogen_chiral_center_detected() -> None:
    clean = atoms_to_structure(build_canonical_l_helix_atoms())
    spec_3 = spec_from_reference_structure(
        clean,
        center=("B", 1, "C2"),
        neighbors=(("B", 1, "O1"), ("B", 1, "N1"), ("B", 1, "C3")),
        label="B:LIG1:C2_3n",
    )
    assert validate_structure_geometry(clean, chiral_centers=[spec_3]).passed is True

    inverted = inject_ligand_chiral_inversion(clean)
    report = validate_structure_geometry(inverted, chiral_centers=[spec_3])
    assert report.passed is False
    assert any(v.code == "CHIRALITY_CENTER_INVERTED" for v in report.violations)


def test_disulfide_bridge_not_flagged_as_clash() -> None:
    atoms = [
        AtomRecord("ATOM", 1, "SG", "CYS", "A", 1, "S", 0.0, 0.0, 0.0),
        AtomRecord("ATOM", 2, "SG", "CYS", "A", 10, "S", 2.03, 0.0, 0.0),
    ]
    report = validate_structure_geometry(atoms_to_structure(atoms))
    assert report.passed is True
    assert report.metrics["clash_count"] == 0


def test_intra_residue_atom_collapse_detected() -> None:
    atoms = [
        AtomRecord("HETATM", 1, "C1", "LIG", "B", 1, "C", 0.0, 0.0, 0.0),
        AtomRecord("HETATM", 2, "C2", "LIG", "B", 1, "C", 0.25, 0.0, 0.0),
    ]
    report = validate_structure_geometry(atoms_to_structure(atoms))
    assert report.passed is False
    assert any(v.code == "INTRA_RESIDUE_OVERLAP" for v in report.violations)


def test_fischer_cip_l_alanine_sign_and_full_3d_mirror_d_alanine() -> None:
    """Verify CIP (2S) Fischer L-alanine has positive volume and 3D mirror D-alanine fails."""
    # Fischer projection of L-alanine with CA at origin:
    # Horizontal substituents (-NH2 left: -x, -H right: +x) point toward viewer (+z);
    # Vertical substituents (-COOH top: +y, -CH3/CB bottom: -y) point away (-z).
    s = 1.0 / np.sqrt(3.0)
    p_ca = np.zeros(3, dtype=np.float64)
    p_n = 1.458 * np.array([-np.sqrt(2.0 / 3.0), 0.0, s], dtype=np.float64)
    p_c = 1.525 * np.array([0.0, np.sqrt(2.0 / 3.0), -s], dtype=np.float64)
    p_cb = 1.521 * np.array([0.0, -np.sqrt(2.0 / 3.0), -s], dtype=np.float64)

    vol_l = compute_signed_tetrahedral_volume(p_ca, p_n, p_c, p_cb)
    imp_l = compute_dihedral_deg(p_ca, p_n, p_c, p_cb)
    assert vol_l > 2.0
    assert imp_l > 25.0

    nx, ny, nz = (float(v) for v in p_n)
    cx, cy, cz = (float(v) for v in p_c)
    bx, by, bz = (float(v) for v in p_cb)
    l_ala = atoms_to_structure(
        [
            AtomRecord("ATOM", 1, "N", "ALA", "A", 1, "N", nx, ny, nz),
            AtomRecord("ATOM", 2, "CA", "ALA", "A", 1, "C", 0.0, 0.0, 0.0),
            AtomRecord("ATOM", 3, "C", "ALA", "A", 1, "C", cx, cy, cz),
            AtomRecord("ATOM", 4, "CB", "ALA", "A", 1, "C", bx, by, bz),
        ]
    )
    assert validate_structure_geometry(l_ala).passed is True

    # True 3D mirror reflection (x, y, z) -> (-x, y, z) yields mirror D-alanine
    # while preserving all bond lengths and bond angles identically.
    d_ala = atoms_to_structure(
        [
            AtomRecord(
                a.record_type,
                a.atom_id,
                a.atom_name,
                a.res_name,
                a.chain_id,
                a.res_seq,
                a.element,
                -a.x,
                a.y,
                a.z,
            )
            for a in l_ala.atoms
        ]
    )
    d_report = validate_structure_geometry(d_ala)
    assert d_report.passed is False
    assert [v.code for v in d_report.violations] == ["CHIRALITY_D_AMINO_ACID_FLIP"]
    assert d_report.violations[0].details["signed_volume"] == -round(vol_l, 6)
