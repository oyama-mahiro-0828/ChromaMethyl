# ChromaMethyl benchmark card

## Scope

- Benchmark: chr8/9 SAMPLE_TEST.
- Windows: 1,935.
- Tracks: 39.
- CpGs with finite values for all compared models: 210,401.
- Models: M0, M3, released Melody-MT-39 (1M).
- No test-set tuning; checkpoints fixed before evaluation.

## Primary metrics

- Per-track Spearman, AUC and MAE at CpG C/G bases with the track validity mask.
- Macro values are the unweighted mean over 39 tracks.

## Two-axis control

- Mean axis: for each CpG, take the cross-track mean; correlate predicted and observed means across CpGs.
- Contrast axis: for each CpG and track, subtract the cross-track mean; correlate predicted and observed deviations across CpG-track pairs.
- Contrast macro: compute the contrast correlation per track, then average over 39 tracks.

## Two-axis result

| Model | Mean Spearman | Mean MAE | Contrast pooled | Contrast macro |
|---|---:|---:|---:|---:|
| M0 | 0.8414 | 0.1133 | 0.4121 | 0.3649 |
| M3 | 0.9005 | 0.0861 | 0.5172 | 0.4836 |
| Melody 1M | 0.8545 | 0.0959 | 0.5033 | 0.4666 |

No ranking reversal: M3 > Melody > M0 on both axes. The two-axis control is supportive, not a claim that macro accuracy hides a different ranking.

## Fair baseline

- Released Melody: 1,000,000 reported optimization steps.
- Fair Melody: 300,000 steps, seed 32, one pre-specified contract, no hyperparameter sweep.
- Validation plateau: 0.6628 at 270k, 0.6631 at 280k, 0.6623 at 290k, 0.6624 at 300k.
- Fair retrain is a budget-matched comparator, not a replacement for the released 1M checkpoint.

## Files

- `results/benchmark/two_axis.json`
- `results/benchmark/per_track_table.csv`
- `results/benchmark/fair_per_track_chr89.json`
- `scripts/eval_two_axis.py`
- `docs/two_axis_report.md`
