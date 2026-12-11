## Colab quickstart

[Open ChromaMethyl_Quickstart.ipynb in Colab](https://colab.research.google.com/github/oyama-mahiro-0828/ChromaMethyl/blob/main/09_Model_Usage/ChromaMethyl_Quickstart.ipynb)

# ChromaMethyl Model Usage

## Released Checkpoints

All seven checkpoints in `04_Models/` are PyTorch archives containing the exact `model` state dictionary and training metadata:

| File | Trainable params | Input tensor | Output tensor | Role |
|---|---:|---|---|---|
| `M0_seed31_300k.pt` | 1,541,399 | `160 × 10,000` (4 DNA + 156 zeroed) | `39 × 10,000` | Matched DNA-only normal-panel control |
| `M3_seed31_300k.pt` | 1,541,399 | `160 × 10,000` (4 DNA + 4×39 chromatin) | `39 × 10,000` | Four-mark normal-panel model |
| `clean_300k.pt` | 1,541,399 | `160 × 10,000` (4 DNA + 4×39 chromatin) | `39 × 10,000` | Production normal-panel model (`chr8/9/10` held out) |
| `8ch1_unseen_shared_s31_300k.pt` | 309,707 | `8 × 10,000` (4 DNA + 4 target marks) | `1 × 10,000` | Zero-shot cell-type-agnostic transfer (seed 31) |
| `8ch1_unseen_shared_s32_300k.pt` | 309,707 | `8 × 10,000` (4 DNA + 4 target marks) | `1 × 10,000` | Zero-shot cell-type-agnostic transfer (seed 32) |
| `pan_cancer_4ch_best.pt` | 1,192,139 | `4 × 10,000` (4 DNA) | `1 × 10,000` | Pan-cancer DNA-only control |
| `pan_cancer_5ch_best.pt` | 1,194,315 | `5 × 10,000` (4 DNA + 1 bulk ATAC) | `1 × 10,000` | Pan-cancer single-modality tumour ATAC model |

Input window length is fixed at 10,000 bp. Local chromatin tracks binned at 100-bp resolution are piecewise-constantly upsampled (×100) to 1-bp resolution before channel concatenation with one-hot GRCh38 DNA sequence (A/C/G/T).

## Quickstart Inference

```python
import sys, torch
sys.path.insert(0, "07_Code/src")
from chromamethyl import load_checkpoint

model, meta = load_checkpoint("04_Models/M3_seed31_300k.pt", device="cpu")
x = torch.zeros(1, meta["in_channels"], 10000)
x[:, 0, :] = 1.0  # one-hot DNA (plus chromatin channels for M3/5ch/8ch->1)
with torch.no_grad():
    out = model(x)
    logits = out[0] if isinstance(out, (tuple, list)) else out
    beta = torch.sigmoid(logits)  # shape: [1, 10000, 39]
```

To verify all seven checkpoints end-to-end with `strict=True`:

```bash
python 07_Code/scripts/predict_demo.py --all 04_Models
```

## Tensor & Normalization Contract

- **Normal panel (`M0`, `M3`, `clean_300k`)**:
  - DNA: `[B, 4, 10000]`, one-hot A/C/G/T.
  - Chromatin (`M3` / `clean_300k`): `[B, 156, 10000]` = 4 marks × 39 tracks concatenated with DNA to `[B, 160, 10000]`.
  - Matched `M0` control uses the identical `[B, 160, 10000]` input shape with channels `4:160` deterministically zeroed.
  - Output: `[B, 10000, 39]` base-resolution logits; apply `torch.sigmoid` for methylation $\hat{\beta}$.
- **Zero-shot transfer (`8ch1_unseen_shared_s31/s32_300k.pt`)**: `[B, 8, 10000] -> [B, 10000, 1]`.
- **Pan-cancer (`pan_cancer_4ch_best.pt` / `pan_cancer_5ch_best.pt`)**: `[B, 4, 10000]` or `[B, 5, 10000] -> [B, 10000, 1]`.
- **Pan-cancer ATAC normalization**: Log-transform raw ATAC signal via $\tilde{x} = \log(1 + \max(x, 0))$, standardize using fold-specific training-only $(\mu_{\mathrm{train}}, \sigma_{\mathrm{train}})$ for strict 5-fold OOF or pooled 23-cancer training-only statistics (`POOLED_23`: $\mu = 1.1944, \sigma = 0.8680$) for zero-shot LOCO / external WGBS transfer, and clip to `[-10, 10]`.

## Key Reproduction Entry Points

- `07_Code/scripts/predict_demo.py` — End-to-end checkpoint load and forward-pass verification across all 7 checkpoints
- `07_Code/scripts/inspect_checkpoint.py` — Checkpoint tensor & metadata inspection
- `07_Code/scripts/infer_chr89_39.py` & `07_Code/scripts/eval_cpu_chr89.py` — Held-out `chr8/9` evaluation
- `08_Analysis_Code/equal_input_baselines/` — Equal-input LODO Ridge/HistGBM normal-organ and normal-panel baselines
- `07_Code/docs/reproduction.md` — Full benchmark reproduction notes
