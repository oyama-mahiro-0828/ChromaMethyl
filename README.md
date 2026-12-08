# ChromaMethyl — submission summary (no audit)

Packed: 2026-12-07 on the F: portable drive.

## What this package is

A self-contained summary of the ChromaMethyl submission assets:

- processed data used by the manuscript and figure source data,
- research code and current analysis scripts,
- final model checkpoints,
- model input/output specification and usage examples.

**Audit material is deliberately excluded**: no `*audit*` files, no boundary-audit
tables, no audit scripts. The package is for the main manuscript and model release,
not for the operational-boundary audit record.

## Top level

```
01_Data_404_atlas/         404-donor OOF atlas (processed)
02_Data_normal_panel/      chr10 normal-panel truth/predictions and 4-arm arrays
03_External/               external calibration assets
04_Models/                 final .pt checkpoints (7 files)
05_Source_Data/            Source Data workbook
06_Figure_Source/          plotting source data / PDB structures
07_Code/                   research code, configs, result tables
08_Analysis_Code/          current figure + external-validation analysis scripts (incl. v34_3_pipeline/)
09_Model_Usage/            model card, tensor shapes, load/inference recipes
README_MAIN.md              this file
MANIFEST.csv                file inventory (188 files, SHA256 prefixes)
```

## Quick start

1. Read `09_Model_Usage/MODEL_USAGE.md`.
2. Check `04_Models/README.md` for checkpoint roles.
3. Use `07_Code/README.md` for environment and baseline commands.
4. Data files are processed arrays, not raw multi-TB consortium data.

## Important boundaries

- This package contains the main-model assets and main analyses only.
- It does **not** include audit tables or audit-only evaluations.
- `fair_melody_300k.pt` is intentionally absent (third-party Melody-derived weight,
  license check required before redistribution).
- Raw ENCODE/TCGA/BLUEPRINT data are not redistributed; accessions are in
  `07_Code/docs/data_availability.md`.

## Source package

Derived from `F:\ChromaMethyl_NC_release_20261130`, with audit files removed and
analysis code added.
