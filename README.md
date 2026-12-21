> **Archived note:** Active development moved into [invaria v1.1.0](https://github.com/zuhalsicim/invaria) (`bio.structure_stereochemistry` and `invaria.adapters.astera`).

# boltz-invariants-gate

Deterministic pre-inference and post-inference verification gates for [Boltz](https://github.com/jwohlwend/boltz) biomolecular structure prediction workflows.

Structure prediction pipelines fail silently when an out-of-range residue index is dropped during parsing, a template direction vector is normalized along the wrong tensor axis, a chiral center flips to its mirror image, or batch execution drifts away from solo execution under the same random seed. This package runs fast, pure-Python and NumPy checks around those boundaries with zero GPU dependency.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
boltz-gate --help
```

## Gates and Upstream Failure Modes

| Gate | Module | Checked Invariants | Upstream Reference |
| :--- | :--- | :--- | :--- |
| Input schema and constraints | `schema_gate.py` | 1-based polymer residue bounds in `pocket`, `contact`, `bond`, and `modifications`, strict integer validation (rejecting booleans), chain ID uniqueness, MSA mode consistency, ligand and affinity specs | [`jwohlwend/boltz#757`](https://github.com/jwohlwend/boltz/issues/757), fixed in [`jwohlwend/boltz#758`](https://github.com/jwohlwend/boltz/pull/758) |
| MSA pairing deduplication | `schema_gate.py` | Detects duplicate `(chain_id, seq_idx)` sequence emissions across paired and unpaired rows caused by mismatched visited-set keys | [`jwohlwend/boltz#732`](https://github.com/jwohlwend/boltz/issues/732) |
| 3D stereochemistry and geometry | `geometry_gate.py` | Pure-Python/NumPy mmCIF and PDB parser, L-amino acid C-alpha chirality via signed tetrahedral volume `det([N - CA, C - CA, CB - CA])` and improper torsion `(CA, N, C, CB)`, general sp3 tetrahedral chiral center determinant verification, Engh-Huber backbone and peptide bond tolerances, and vectorized non-bonded heavy-atom clash detection | [`jwohlwend/boltz#710`](https://github.com/jwohlwend/boltz/issues/710), [`jwohlwend/boltz#736`](https://github.com/jwohlwend/boltz/issues/736) |
| Template unit-vector frames | `determinism_gate.py` | Verifies `||u||_2 == 1` along the 3D vector axis, flags componentwise `+/-1` sign collapse (`||u||_2 == sqrt(3)`) from singleton-axis normalization and transposed-axis normalization, and checks `SO(3)` rotation frame orthonormality | [`jwohlwend/boltz#747`](https://github.com/jwohlwend/boltz/issues/747) |
| Seed determinism | `determinism_gate.py` | Compares solo-run and batch/folder-run structures under identical `--seed` settings via raw coordinate max-abs-diff, raw RMSD, Kabsch-aligned conformational RMSD, and confidence or pLDDT drift | [`jwohlwend/boltz#740`](https://github.com/jwohlwend/boltz/issues/740) |

## Installation

```bash
pip install -e ".[dev]"
```

Runtime dependencies are only `numpy` and `PyYAML`.

## CLI Usage

Run any combination of gates and emit a Markdown or JSON verdict report:

```bash
boltz-gate \
  --yaml input.yaml \
  --msa-pairing pairing.json \
  --structure prediction.cif \
  --chiral-spec chiral_centers.json \
  --template-npz template_features.npz \
  --solo solo_pred.cif \
  --batch batch_pred.cif \
  --solo-confidence solo_conf.json \
  --batch-confidence batch_conf.json \
  --format markdown \
  --json-out verdict.json
```

Exit codes:

- `0`: all executed gates passed.
- `1`: at least one gate reported an error violation.
- `2`: invalid CLI arguments.

## Python API

```python
from boltz_invariants_gate import (
    SuiteReport,
    validate_boltz_yaml_file,
    validate_seed_determinism,
    validate_structure_geometry,
    validate_template_unit_vectors,
)

reports = (
    validate_boltz_yaml_file("input.yaml"),
    validate_structure_geometry("prediction.cif"),
    validate_seed_determinism("solo_pred.cif", "batch_pred.cif"),
)
suite = SuiteReport(reports=reports)
print(suite.to_markdown())
```

## Verification

```bash
ruff check src tests
ruff format --check src tests
mypy src tests
pytest -v
```

The test suite builds canonical physical fixtures (a right-handed L-alpha-helix with Engh-Huber bond geometry, an sp3 tetrahedral ligand, valid Boltz YAML inputs, deduplicated paired MSAs, and `SO(3)` template frames) alongside adversarial fixtures that inject each upstream failure mode directly.

## Scope and Limits

- Verifies deterministic Boltz v1 input-schema invariants, paired-MSA sequence deduplication, standard L-amino acid C-alpha chirality, caller-specified sp3 tetrahedral ligand centers, Engh-Huber backbone bond tolerances, heavy-atom steric clashes, `SO(3)` template unit-vector frames, and fixed-seed coordinate reproducibility using only Python and NumPy.
- Automatic SMILES-to-3D CIP stereocenter assignment without an explicit `ChiralCenterSpec`, full force-field energy minimization, rotamer library scoring, and intentionally engineered D-peptide residues require external cheminformatics tools (`RDKit` or `OpenMM`) or explicit residue exclusions.

## License

MIT
