# Current analysis code

The scripts here are the current manuscript-stage analyses, separate from the
legacy `07_Code/analysis_current/` snapshot. They are not audit scripts.

## Figure assembly

- `assemble_fig6_v28_final.py` — final Fig. 6 (180 × 235 mm), a/b/c preserved,
  d+f / e+g bottom linkage.
- `build_fig6_v27_layout.py` — earlier Fig. 6 layout draft (kept for traceability).
- `assemble_fig5_v28_final.py` — final Fig. 5 (180 × 194 mm), a–d unchanged,
  full-width e added.
- `make_fig5e_schematic.py` — vector Fig. 5e HNF4A cis-coupling schematic.
- `assemble_main_figures_180mm.py` — PyMuPDF panel assembler used by v27/v28.

## External / normal-panel analyses

- `cscc_build_wsl.py`, `cscc_build_p2.py`, `cscc_pan5_local.py` — cSCC 850K/ATAC
  external pilot (P1/P2; negative, not in manuscript).
- `hcc_pan5.py` — HCC WGBS/ATAC external pilot.
- `hcc_extract_wsl.py` — bigWig extraction used by the HCC pilot.
- `gse99215_full_pilot.py`, `gse99215_8ch1.py` — GSE99215 technical pilot.
- `rescue_450k_noise.py`, `rescue_450k_v2.py` — 450K noise/rescue diagnostics.
- `build_icr_inputs_wsl.py` — ICR window construction.
- `cscc_pan5_local.py` uses the frozen pan-cancer 5ch checkpoint and reports
  Spearman / sign / top-quartile enrichment.

## Notes

- Paths inside scripts are project-absolute by design. Edit the `BASE`/`ROOT`
  constants or run from the original project mount.
- External pilots are deliberately **not** manuscript claims: cSCC and HCC
  public paired data were too sparse or negative; GSE99215 was technically
  uninterpretable.
- Audit outputs are excluded from this package.
