# ChromaMethyl

A compact chromatin-informed model for cell-type DNA methylation.

ChromaMethyl predicts 39 cell-type methylation tracks from a 10-kb DNA window using four DNA channels and four chromatin tracks (accessibility, H3K27ac, H3K4me1, H3K27me3). The model has 1,541,399 parameters and was trained for 300,000 steps.

The manuscript's main claim is a division of labor: **sequence sets the methylation set point; chromatin supplies the cell-type contrast.** The repository contains the research code, evaluation scripts, selected result tables, checkpoints (release assets), and the manuscript source.

## Status

This is a research-code snapshot accompanying the manuscript. It is not a polished software library. Some scripts contain original project paths and assume the Melody data assets described in `docs/reproduction.md`; edit the `PROJECT`/`ROOT` constants or set the documented environment variables before running.

## Repository layout

```
src/chromamethyl/      reference model and batch-loading code
scripts/               training, evaluation, ablation and figure scripts
configs/               model/training/evaluation settings
data/                  data manifest and small metadata only
results/               selected result tables used by the manuscript
figures/               selected figure files and source data
docs/                  data availability, model card, reproduction
tests/                 lightweight utility tests
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The model was trained with PyTorch on one GPU. CPU inference is possible but slower. `pyBigWig` is required only for raw BigWig processing; processed assets can be used without it.

## Data

Raw and processed public data are not redistributed here. See `data/manifest.tsv` and `docs/data_availability.md` for accessions and URLs.

Key resources:

- GSE186458: methylation and chromatin atlas used for training.
- GSE166844 and GSE110554: external B/monocyte EPIC cohorts.
- Zenodo 18656854: sorted pancreatic α/β WGBS.
- GSE320262, GSE320258 and GSE320261: ARID1A WGBS, ATAC and CUT&Tag.
- GSE48472: liver/pancreas.
- GSE68456: cord-blood supplementary cohort.

Controlled-access data (EGA/BLUEPRINT) are not included.

## Checkpoints

The checkpoints are distributed as GitHub Release assets, not as plain Git objects:

- `clean_300k.pt` — production model.
- `M3_seed31_300k.pt`, `M3_seed32_300k.pt` — matched chromatin arms.
- `M0_seed31_300k.pt`, `M0_seed32_300k.pt` — matched DNA-only arms.

See `checkpoints/README.md` for SHA256 values and expected tensor keys.

## Minimal commands

```bash
# inspect a checkpoint
python scripts/inspect_checkpoint.py --checkpoint /path/to/M3_seed31_300k.pt

# benchmark inference on chr8/9 windows
python scripts/infer_chr89_39.py --checkpoint /path/to/M3_seed31_300k.pt

# benchmark metrics
python scripts/eval_cpu_chr89.py --model M3 --output results/benchmark/chr89_m3.json

# external pancreatic α/β
python scripts/predict_pancreas_alpha_beta_cpu.py \
  --csv data/metadata/pancreas_alpha_beta_chr10.csv \
  --output results/external/pancreas_predictions.csv
```

The scripts preserve the original research interfaces; see `docs/reproduction.md` for the full order and expected inputs.

## Results included

- `results/benchmark/` — chr8/9 and full-tiling metrics.
- `results/external/` — GSE166844, GSE110554, pancreatic α/β tables.
- `results/ablations/` — DNA-only/chromatin-only, mark-dropout, condition ablation.
- `results/negative/` — HELLS perturbation, caQTL/meQTL pilot and GWAS enrichment, kept for transparency.

## Manuscript

- `manuscript/ChromaMethyl_Final_v62_20261113.docx`
- `manuscript/ChromaMethyl_Final_v62_20261113.pdf`
- `manuscript/ChromaMethyl_CommsBio_v2_20261111.md`

## Citation

See `CITATION.cff`. Please cite the manuscript and the associated DOI.

## License

Code: MIT. Data and model weights retain the licenses of their original repositories; see `docs/data_availability.md`. No controlled-access data are redistributed.

## Contact

Open an issue for questions about the code or data manifest.
