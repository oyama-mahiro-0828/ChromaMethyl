# ChromaMethyl GitHub upload manifest

Date: 2026-11-13. Scope: what to publish, where, and what must stay out of the repository.

## Repository layout

```
chromamethyl/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── environment.yml
├── .gitignore
├── configs/
│   ├── m3_300k.yaml
│   ├── m0_300k.yaml
│   └── evaluation.yaml
├── src/chromamethyl/
│   ├── model.py
│   ├── data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── baselines.py
│   └── metrics.py
├── scripts/
│   ├── download_data.sh
│   ├── prepare_assets.py
│   ├── train_m0_m3.sh
│   ├── eval_benchmark.sh
│   ├── eval_external.sh
│   ├── eval_pancreas.sh
│   ├── run_ablation.sh
│   ├── make_figures.sh
│   └── build_manuscript.sh
├── data/
│   ├── README.md
│   ├── manifest.tsv
│   ├── metadata/
│   └── checksums/
├── checkpoints/            # Git LFS or release assets, not plain Git
├── results/
│   ├── benchmark/
│   ├── external/
│   ├── ablations/
│   └── figures/
├── docs/
│   ├── model_card.md
│   ├── data_availability.md
│   ├── reproduction.md
│   └── validation_routes.md
└── tests/
    ├── test_model_forward.py
    ├── test_metrics.py
    └── test_data_shapes.py
```

## Code to include (curated, not all 258 legacy scripts)

| Function | Source now | GitHub destination |
|---|---|---|
| Core model / training loop | `analysis/代码总览_20261109/00_core_model/dense_train.py` | `src/chromamethyl/model.py`, `train.py` |
| Batch/window loader | `analysis/代码总览_20261109/00_core_model/paper_batch_loader.py` | `src/chromamethyl/data.py` |
| Window sampling | `analysis/train_support/sampling_scope.py` | `src/chromamethyl/data.py` |
| Train M0/M3 | `analysis/remote/train_m0_dna_160.py`, `train_m1_atac_160.py`, `train_ssm.py` | `src/chromamethyl/train.py`, `scripts/train_m0_m3.sh` |
| Benchmark inference | `analysis/remote/infer_chr89_39.py`, `eval_cpu_chr89.py` | `scripts/eval_benchmark.sh` |
| Full tiling eval | `analysis/remote/eval_full_tiling_batch.py`, `eval_official_full_tiling.py` | `src/chromamethyl/evaluate.py` |
| External EPIC eval | `analysis/remote/evaluate_second_pair.py`, `predict_epic_cpg.py` | `scripts/eval_external.sh` |
| Pancreatic α/β eval | `analysis/remote/predict_pancreas_alpha_beta_cpu.py` | `scripts/eval_pancreas.sh` |
| ARID1A / HELLS perturbation | `analysis/remote/predict_arid1a_gpu.py`, `predict_hells_gpu.py` | `scripts/run_ablation.sh` (negative results documented separately) |
| Input ablation | `analysis/remote/infer_chr89_conditions.py` | `scripts/run_ablation.sh` |
| Baselines | `analysis/remote/run_fixed_baselines.py`, `simple_chromatin_baselines.py`, `compare_wreath.py` | `src/chromamethyl/baselines.py` |
| Per-track heatmap | `analysis/improvements_20261113/make_per_track_heatmap.py` | `scripts/make_figures.sh` |
| Manuscript build | `analysis/build_pdfbase_docx.py` | `scripts/build_manuscript.sh` |
| Reference audit | `analysis/audit_refs.py` | `tests/test_references.py` |
| Data prep | `analysis/parse_pancreas_alpha_beta.py`, `analysis/remote/make_compact_chr89_assets.py` | `scripts/prepare_assets.py` |

Do **not** copy the whole `analysis/remote/` directory. It contains 258 one-off scripts, debug probes and old experiments.

## Checkpoints

| File | Size | Action |
|---|---:|---|
| `analysis/compact_assets/clean_300k.pt` | 18.6 MB | GitHub Release or LFS |
| `analysis/M3_seed31_300k.pt` | 18.6 MB | GitHub Release or LFS |
| `submission_bundle_20261110/checkpoints/M0_seed31_300k.pt` | 18.6 MB | GitHub Release or LFS |
| `submission_bundle_20261110/checkpoints/M0_seed32_300k.pt` | 18.6 MB | GitHub Release or LFS |
| `submission_bundle_20261110/checkpoints/M3_seed31_300k.pt` | 18.6 MB | GitHub Release or LFS |
| `submission_bundle_20261110/checkpoints/M3_seed32_300k.pt` | 18.6 MB | GitHub Release or LFS |

Do not commit checkpoints as plain Git objects if the repository should stay small. Use **Git LFS** or a **GitHub Release** with SHA256SUMS.

## Data to upload to GitHub

Only small metadata and manifests:

- `data/manifest.tsv` with accession, URL, assay, sample count, checksum.
- `data/metadata/` sample sheets, track order, chromosome splits.
- `data/checksums/` SHA256 for downloaded files.
- small result tables (`results/**/*.json`, `*.csv`) that reproduce figures.
- source-data CSVs for figures.

## Data that stays external

| Dataset | Access | Why not in GitHub |
|---|---|---|
| GSE186458 methylation/chromatin atlas | GEO | large raw/processed assets |
| GSE166844 B/monocyte EPIC | GEO | external data; cite accession |
| GSE110554 B/monocyte EPIC | GEO | external data |
| Zenodo 18656854 pancreatic α/β WGBS | Zenodo | 1.4 GB |
| GSE320262 / GSE320258 / GSE320261 ARID1A | GEO | raw bigWigs/WGBS |
| GSE48472 liver/pancreas | GEO | external data |
| GSE68456 cord blood | GEO | supplementary only |
| Melody-MT-39 checkpoint | released resource | external baseline |

Never upload:

- EGA/BLUEPRINT controlled data;
- GTEx individual-level data;
- any file containing credentials, SSH hosts, passwords, or API keys;
- `D:\cloud_bundle\remote.py` or any remote-execution wrapper;
- internal logs, `_project_progress.json`, run directories, or abandoned checkpoints.

## Results and figures

Include:

- benchmark JSON/CSV for Table 1 and Table 2;
- condition-ablation JSON for Table 6;
- external-pair CSV for GSE166844, GSE110554, pancreatic α/β;
- per-track table and heatmap source data;
- final `figures/*.pdf` and `*.png` plus source data;
- manuscript DOCX/PDF and `ChromaMethyl_CommsBio_v2_20261111.md`.

## Reproduction entry points

```bash
# 1. data
bash scripts/download_data.sh
python scripts/prepare_assets.py --assets-dir ./assets

# 2. training
bash scripts/train_m0_m3.sh --config configs/m0_300k.yaml
bash scripts/train_m0_m3.sh --config configs/m3_300k.yaml

# 3. benchmark
bash scripts/eval_benchmark.sh --checkpoint checkpoints/M3_seed31_300k.pt

# 4. external
bash scripts/eval_external.sh
bash scripts/eval_pancreas.sh

# 5. ablation
bash scripts/run_ablation.sh

# 6. figures and manuscript
bash scripts/make_figures.sh
bash scripts/build_manuscript.sh
```

## Before publishing

- [ ] Replace hard-coded `/root/rivermind-data/...` paths with config/env variables.
- [ ] Move `dense_train.py` model classes into `src/chromamethyl/model.py`.
- [ ] Add `requirements.txt` and pin PyTorch/CUDA versions.
- [ ] Add a smoke test that runs one forward pass on a tiny tensor.
- [ ] Add `CITATION.cff` and choose code license (MIT or BSD-3).
- [ ] Confirm data licenses allow redistribution; do not relicense GEO/Zenodo data.
- [ ] Add SHA256SUMS for checkpoints and large assets.
- [ ] Create a GitHub Release `v1.0.0` and archive it on Zenodo for a DOI.
- [ ] Verify no secrets in `git grep` before the first push.
