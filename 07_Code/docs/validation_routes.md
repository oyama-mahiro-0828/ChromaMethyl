# Chromatin validation routes: data search and pilot results

Date: 2026-11-13. Scope: route 1 (public chromatin perturbation with methylation readout) and route 2 (caQTL/hQTL–meQTL). Only results that survive the pre-specified direction test should enter the manuscript.

## Route 1: public perturbation

### ARID1A (existing)

- NUGC4 ARID1A KO vs WT; ATAC, H3K27me3, WGBS.
- Model prediction on 5,000 chr10 bins: predicted Δ vs observed Δ Spearman **0.113** (95% CI 0.022–0.184), direction **0.550**.
- Status: weak; Supplementary anchor only.


### ARID1A matched-control refinement

- 5,000 bins; controls matched on wild-type ATAC and methylation deciles.
- Accessibility-lost: observed effect **-0.0007**, predicted effect **+0.0101** (opposite sign).
- Accessibility-gained: observed effect **-0.0022**, predicted effect **-0.0126** (same sign, 6x larger).
- Overall predicted vs observed Spearman **0.113**.
- Status: still not a positive directional validation; keep as Supplementary anchor only.
### HELLS (new)

- GSE241688 (WGBS) and GSE250465 (ATAC): human iPSC-derived definitive endoderm, WT vs HELLS KO.
- Model track: Small-int-Epithelial proxy; only ATAC was replaced; H3K27ac, H3K4me1 and H3K27me3 were reference.
- 5,000 chr10 bins: predicted Δ vs observed Δ Spearman **−0.233**, direction **0.671**, predicted Δ SD 0.0015 vs observed 0.090.
- Status: **negative**; do not use.

### SMCHD1 (screened, not usable)

- GSE251747 (ChIP: H3K27ac, H3K4me1, H3K27me3, H3K9me3) and GSE251751 (WGBS).
- WGBS contains WT clones only in the public series; KO methylation is not available in the same processed release.
- Status: not usable without new KO WGBS.

### Other screened datasets

- GSE104781: mouse KMT2D KO, H3K4me1 ChIP + WGBS; mouse, not compatible with the human 39-track model.
- GSE165239: human ARID1A KO methylation; no matched ATAC/H3K27ac in the same processed series.
- GSE301412 / GSE301410: SMARCB1 ATRT WGBS; no matched chromatin perturbation input.
- GSE336418: SMARCB1-inducible rhabdoid tumor methylation array; no matched chromatin tracks.
- GSE239471: KMT2 family perturbation; no WGBS.
- GSE308630 / GSE308469: MLL4 complex; ChIP/RNA but no WGBS.

## Route 2: caQTL–meQTL

### Data used

- CASCADE monocyte caQTL summary stats (Zenodo 7375095; cMono, hg19).
- GTEx whole-blood meQTL effects already parsed in `meqtl_gtex_m3_predictions.jsonl` (1,334 SNP–CpG pairs, hg38).
- hg19→hg38 liftOver for CASCADE positions; allele matching; Q < 0.05.

### Pilot result

- 63 matched caQTL rows; 58 unique SNPs after strongest-peak collapse.
- caQTL effect vs meQTL effect Spearman **−0.693**; sign concordance **0.655**.
- All selected caQTL effects were positive, indicating that the CASCADE `Effect_size` field is not a signed allele effect in the form needed for directional colocalization.
- Status: **not usable** for a directional claim. Full monocyte meQTL summary statistics and matched LD are required; the public Zhang release available here contains tested CpG lists and FDR-filtered results, not the full nominal SNP–CpG table.
- BLUEPRINT hQTL/meQTL is controlled-access (EGA), so it cannot be used without an approved data request.

## Decision

- Do not add route 1 or route 2 results to the main manuscript.
- Keep ARID1A as an observational functional anchor; keep meQTL as a Supplementary boundary.
- A defensible causal/functional claim needs either:
  1. a perturbation with matched chromatin and methylation that passes the direction test, or
  2. controlled-access full caQTL/meQTL summary statistics plus LD for colocalization, or
  3. a wet-lab degron/rescue experiment.
### Additional SMARCB1 / MORC2 screen

- GSE124903, GSE218111/218112/218115, GSE218385: SMARCB1 re-expression or loss with ATAC/ChIP/RNA, but no matched WGBS/EPIC methylation readout.
- GSE301412/GSE301410: SMARCB1 ATRT WGBS; no matched chromatin perturbation input.
- GSE336418: SMARCB1-inducible methylation array; no matched ATAC/histone tracks.
- GSE304546: MORC2 WGBS + CUT&RUN; chromatin marks are H3K4me3/H3K9me3 and the cell model is neural, not one of the 39 reference tracks; not a clean model-compatible test.
- No human dataset combines a chromatin perturbation, the four model marks, and matched WGBS/EPIC in a track represented by the model.
