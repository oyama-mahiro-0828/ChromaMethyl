# Two-axis audit: M0/M3/Melody, with Wreath scope check

Date: 2026-11-13.

## Scope

- Windows: 1,935 chr8/9 SAMPLE_TEST windows.
- Sites: 330,895 CpGs.
- Tracks: 39.
- Models: M0, M3, released Melody (1M steps).
- Wreath: excluded from the 39-track two-axis because it predicts only B and monocyte at 730 chr10 probes with 2,048-bp single-site input. It cannot be placed on the same windows without a different benchmark definition.

## Metric definitions

For each CpG site `s` and track `t`:

- truth `Y[s,t]`;
- prediction `P[s,t]`;
- site mean `Ybar[s] = mean_t Y[s,t]`, `Pbar[s] = mean_t P[s,t]`;
- mean component: `Pbar` vs `Ybar` across sites;
- contrast component: `P[s,t] - Pbar[s]` vs `Y[s,t] - Ybar[s]` across site-track pairs;
- contrast macro: per-track contrast Spearman, then mean over 39 tracks.

Sites with all three model means finite: 210,401.
Filled site-track values: 8,164,963.

## Results

| Model | Mean Spearman | Mean MAE | Contrast Spearman (pooled) | Contrast Spearman (macro 39 tracks) |
|---|---:|---:|---:|---:|
| M0 | 0.8414 | 0.1133 | 0.4121 | 0.3649 |
| M3 | **0.9005** | **0.0861** | **0.5172** | **0.4836** |
| Melody | 0.8545 | 0.0959 | 0.5033 | 0.4666 |

## Interpretation

1. **No ranking reversal.**  
   M3 > Melody > M0 on both axes. The audit does **not** support the claim that macro accuracy hides a different cell-type-contrast ranking.

2. **Contrast is harder than the mean for every model.**  
   M0 drops from 0.841 to 0.412; M3 from 0.900 to 0.517; Melody from 0.855 to 0.503.

3. **M3 vs M0 is a two-axis gain.**  
   Mean +0.059, contrast +0.105. The contrast gain is larger than the mean gain, which supports the M0/M3 contrast story.

4. **M3 vs Melody is mostly a mean gain.**  
   Mean +0.046, contrast +0.014. The contrast advantage over the released Melody checkpoint is small. The paper should not imply that M3's advantage over Melody is mainly cell-type contrast.

5. **Melody vs M0 is mostly a contrast gain.**  
   Mean +0.013, contrast +0.091. This is consistent with a stronger contrast signal in Melody than in the DNA-only arm, but not with a unique M3 contrast advantage over Melody.

## Wreath

Wreath cannot enter the same two-axis table:

- 730 probes, chr10;
- B and monocyte only;
- 2,048-bp single-site input, not 10-kb multi-track windows.

Existing Wreath comparison on the 730-probe subset:

| Model | MAE (B−mono) | Direction accuracy |
|---|---:|---:|
| M3 | **0.1628** | **0.7871** |
| Wreath | 0.1661 | 0.7252 |

Wreath does not beat M3 on this subset. It is a separate scope, not a fourth row in the 39-track audit.

## Decision

- Do not write "average accuracy is not cell-type accuracy" from these data.
- Do not add a two-axis broad-interest claim.
- Keep the M0/M3 contrast result and the 39/39 per-track result.
- If the Melody comparison is discussed, use the mean/contrast split: M3 is better on both, but the Melody contrast gap is small.
