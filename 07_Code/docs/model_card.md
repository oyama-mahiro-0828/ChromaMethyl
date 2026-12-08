# Model card

## Model

ChromaMethyl is a compact convolutional/transformer encoder-decoder that predicts 39 cell-type methylation tracks from a 10-kb DNA window and four chromatin tracks.

| Field | Value |
|---|---|
| Parameters | 1,541,399 |
| Training steps | 300,000 |
| Input | 160 channels: 4 DNA + 4 x 39 chromatin |
| Chromatin bin | 100 bp |
| Output | 39 tracks at base resolution |
| Training chromosomes | chr1-7, chr11-22, chrX |
| Validation | chr10 |
| Held-out test | chr8, chr9 |

## Intended use

- Research use in DNA methylation prediction.
- Cell-type contrast ranking and candidate prioritization.
- Atlas extension when target-cell chromatin is available.

## Out-of-scope use

- Clinical diagnosis or treatment decisions.
- Causal claims without matched perturbation or genetic validation.
- Cell types outside the 39 reference tracks without retraining or explicit transfer validation.

## Limitations

- Chromatin inputs are reference tracks, not donor-matched measurements.
- ARID1A is an observational anchor; the model prediction is weak.
- meQTL and GWAS enrichment analyses were negative or not usable and are reported separately.
- The 8-to-1 variant requires target-cell chromatin; it is not a transcriptome-only model.

## Ethical and data notes

No controlled-access or individual-level data are redistributed. See `docs/data_availability.md`.
