# Scripts

The scripts are a curated subset of the research code. They preserve the original command-line interfaces and dataset assumptions.

| Script | Purpose |
|---|---|
| `train_m0_dna_160.py` | matched DNA-only arm |
| `train_m1_atac_160.py` | matched chromatin arm |
| `infer_chr89_39.py` | chr8/9 benchmark inference |
| `eval_cpu_chr89.py` | chr8/9 metrics |
| `eval_full_tiling_batch.py` | full-tiling metrics |
| `evaluate_second_pair.py` | granulocyte/monocyte external pair |
| `predict_pancreas_alpha_beta_cpu.py` | sorted pancreatic α/β inference |
| `predict_arid1a_gpu.py` | ARID1A perturbation inference |
| `infer_chr89_conditions.py` | DNA-only/chromatin-only/mark-drop ablation |
| `run_fixed_baselines.py` | affine and ridge baselines |
| `simple_chromatin_baselines.py` | simple chromatin baselines |
| `compare_wreath.py` | Wreath subset comparison |
| `make_per_track_heatmap.py` | Figure 2i source |
| `build_manuscript.py` | DOCX/PDF manuscript build |
| `audit_refs.py` | reference/citation audit |

Before running, edit the `PROJECT`/`ROOT` constants at the top of each script or set the paths described in `docs/reproduction.md`.
