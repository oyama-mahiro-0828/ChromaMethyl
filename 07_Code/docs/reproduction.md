# Reproduction notes

## Environment

- Python 3.10
- PyTorch 2.x with CUDA for training
- One 24-GB GPU was sufficient for the reported training and inference
- CPU inference is supported but slower

## 1. Data and assets

Download the accessions in `data/manifest.tsv`.

Build the 100-bp assets:

```bash
python scripts/make_compact_chr89_assets.py --help
```

The original project used:

- hg38 FASTA and `.fai`
- 39 BigWig tracks for ATAC, H3K27ac, H3K4me1 and H3K27me3
- chromosome splits: train chr1-7, chr11-22, chrX; validation chr10; test chr8/9

## 2. Training

```bash
python scripts/train_m0_dna_160.py
python scripts/train_m1_atac_160.py
```

The paper's production model is the full chromatin arm (M3); M0 is the matched DNA-only control. The scripts preserve the original interfaces and expect the project asset manifest to be configured at the top of the file.

## 3. Benchmark

```bash
python scripts/infer_chr89_39.py
python scripts/eval_cpu_chr89.py --model M3 --output results/benchmark/chr89_m3.json
python scripts/eval_full_tiling_batch.py --model M3 --output results/benchmark/full_m3.json
python scripts/eval_fair_per_track.py --checkpoint /path/to/fair_melody_300k.pt --split sample_test --output results/benchmark/fair_per_track_chr89.json
python scripts/eval_fair_per_track.py --checkpoint /path/to/fair_melody_300k.pt --split sample_valid --output results/benchmark/fair_per_track_chr10.json
python scripts/eval_fair_per_track.py --checkpoint /path/to/fair_melody_300k.pt --split full_tiling --output results/benchmark/fair_per_track_full.json
```

## 4. External data

```bash
python scripts/evaluate_second_pair.py
python scripts/predict_pancreas_alpha_beta_cpu.py \
  --csv data/metadata/pancreas_alpha_beta_chr10.csv \
  --output results/external/pancreas_predictions.csv
```

## 5. Ablations

```bash
python scripts/infer_chr89_conditions.py
python scripts/run_fixed_baselines.py
python scripts/simple_chromatin_baselines.py
```

## 6. Figures and manuscript

```bash
python scripts/make_per_track_heatmap.py
python scripts/build_manuscript.py
python scripts/audit_refs.py
```

## Expected outputs

- `results/benchmark/per_track_table.csv`
- `results/ablations/condition_ablation_full.json`
- `results/external/pancreas_eval.json`
- `figures/per_track_heatmap.png`
- `manuscript/ChromaMethyl_Final_v15_20261113.docx`

## Important

The scripts are a research snapshot. Paths to the original assets are project-specific and must be edited or supplied through the documented constants. No credentials are included.
