# Data directory

This directory contains only small metadata and manifests. Raw methylation, chromatin and genotype data are not redistributed.

- `manifest.tsv`: accessions, assays, roles and URLs.
- `metadata/`: track order, chr10 pancreatic α/β CpG table, ARID1A bin table.
- `checksums/`: SHA256 values for distributed files.

## Access rules

- GEO datasets are subject to the GEO terms and the original study licenses.
- Zenodo 18656854 is CC-BY-4.0.
- BLUEPRINT EGAD00001005199 is controlled access and is not included.
- GTEx individual-level data are not included.

## Minimal data needed to rerun inference

1. hg38 FASTA and `.fai`.
2. 100-bp chromatin assets for the 39 tracks (ATAC, H3K27ac, H3K4me1, H3K27me3).
3. A checkpoint from the release assets.
4. The evaluation windows/CpG table.

The original asset manifest is `metadata/asset_track_order.json`; the full processed assets are distributed separately because of size.
