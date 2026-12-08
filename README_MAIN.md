# ChromaMethyl

**Local chromatin state recovers cell-state-specific DNA methylation across human tissues, individuals and cancers.**

[![Release v1.0.0](https://img.shields.io/badge/release-v1.0.0-blue)](https://github.com/oyama-mahiro-0828/ChromaMethyl/releases/tag/v1.0.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-green)](#2-environment-setup)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0%2B-orange)](#2-environment-setup)

This repository contains the official ChromaMethyl model architecture, checkpoint loader, inference demo, unit tests, and benchmark/analysis scripts. All trained model checkpoints (`04_Models/`, 7 `.pt` files) and processed evaluation arrays (`01_Data_404_atlas/`, `02_Data_normal_panel/`, `03_External/`, `05_Source_Data/`, `06_Figure_Source/`) are distributed in the **`v1.0.0` GitHub Release** (`ChromaMethyl_Submission_20261207.zip`, 1.49 GiB).

---

## Quickstart Tutorial (Step-by-Step for Reviewers)

Follow these five steps to download the code, data, and checkpoints and verify end-to-end inference in under 5 minutes.

### 1. Clone the repository

```bash
git clone https://github.com/oyama-mahiro-0828/ChromaMethyl.git
cd ChromaMethyl
```

### 2. Environment setup

Create a Python 3.10+ environment (conda or venv) and install dependencies:

```bash
# Option A: pip
pip install -r 07_Code/requirements.txt

# Option B: conda
conda env create -f 07_Code/environment.yml
conda activate chromamethyl
```

*(Optional: for running unit tests, ensure `pytest` is installed: `pip install pytest`.)*

### 3. Download checkpoints and processed data (`v1.0.0`)

Download **`ChromaMethyl_Submission_20261207.zip`** (1.49 GiB) from the [v1.0.0 Release page](https://github.com/oyama-mahiro-0828/ChromaMethyl/releases/tag/v1.0.0) and extract it so that `04_Models/` (and the data folders `01_Data_404_atlas/`, `02_Data_normal_panel/`, `03_External/`) sit at the repository root:

```bash
# Example (Linux/macOS; on Windows, extract via Explorer or Expand-Archive)
curl -L -o ChromaMethyl_Submission_20261207.zip \
  https://github.com/oyama-mahiro-0828/ChromaMethyl/releases/download/v1.0.0/ChromaMethyl_Submission_20261207.zip
unzip -q ChromaMethyl_Submission_20261207.zip -d _release_tmp
mv _release_tmp/ChromaMethyl_Submission_20261207/04_Models ./04_Models
# Optional: move processed data folders if running full dataset benchmarks
mv _release_tmp/ChromaMethyl_Submission_20261207/01_Data_404_atlas ./
mv _release_tmp/ChromaMethyl_Submission_20261207/02_Data_normal_panel ./
mv _release_tmp/ChromaMethyl_Submission_20261207/03_External ./
```

After extraction, `04_Models/` contains all **7 released PyTorch checkpoints**:
- `M0_seed31_300k.pt` (1,541,399 params, `160 x 10,000` input with chromatin channels zeroed -> `10,000 x 39`)
- `M3_seed31_300k.pt` (1,541,399 params, `160 x 10,000` -> `10,000 x 39`)
- `clean_300k.pt` (1,541,399 params, `160 x 10,000` -> `10,000 x 39`, `chr8/9/10` held out)
- `8ch1_unseen_shared_s31_300k.pt` & `8ch1_unseen_shared_s32_300k.pt` (309,707 params, `8 x 10,000` -> `10,000 x 1`)
- `pan_cancer_4ch_best.pt` (1,192,139 params, `4 x 10,000` -> `10,000 x 1`)
- `pan_cancer_5ch_best.pt` (1,194,315 params, `5 x 10,000` -> `10,000 x 1`)

### 4. Verify unit tests & all 7 checkpoints end-to-end

Run the unit tests and the `strict=True` checkpoint forward-pass verification across all 7 `.pt` files (runs on CPU in ~3 seconds):

```bash
# 1) Unit tests (expected: 3 passed)
PYTHONPATH=07_Code/src pytest 07_Code/tests -v

# 2) Load & run a 10-kb forward pass on every checkpoint
python 07_Code/scripts/predict_demo.py --all 04_Models
```

Expected output from `predict_demo.py`:

```text
[OK] 8ch1_unseen_shared_s31_300k.pt   | C_in=  8 | d= 64 | T= 1 | params=309,707 | out=(1, 10000, 1) | mean_beta=0.1178
[OK] 8ch1_unseen_shared_s32_300k.pt   | C_in=  8 | d= 64 | T= 1 | params=309,707 | out=(1, 10000, 1) | mean_beta=0.1080
[OK] clean_300k.pt                    | C_in=160 | d=128 | T=39 | params=1,541,399 | out=(1, 10000, 39) | mean_beta=0.1346
[OK] M0_seed31_300k.pt                | C_in=160 | d=128 | T=39 | params=1,541,399 | out=(1, 10000, 39) | mean_beta=0.1795
[OK] M3_seed31_300k.pt                | C_in=160 | d=128 | T=39 | params=1,541,399 | out=(1, 10000, 39) | mean_beta=0.1381
[OK] pan_cancer_4ch_best.pt           | C_in=  4 | d=128 | T= 1 | params=1,192,139 | out=(1, 10000, 1) | mean_beta=0.1107
[OK] pan_cancer_5ch_best.pt           | C_in=  5 | d=128 | T= 1 | params=1,194,315 | out=(1, 10000, 1) | mean_beta=0.3608
```

### 5. Minimal Python inference example

```python
import sys
import torch

sys.path.insert(0, "07_Code/src")
from chromamethyl import load_checkpoint

# Load any released checkpoint (auto-infers architecture & strict=True)
model, meta = load_checkpoint("04_Models/M3_seed31_300k.pt", device="cpu")

# Input: [batch, C_in, 10000] = 4 one-hot DNA channels + chromatin channels
x = torch.zeros(1, meta["in_channels"], 10000, dtype=torch.float32)
x[:, 0, :] = 1.0  # example one-hot DNA; append 100-bp repeat-expanded chromatin

with torch.no_grad():
    out = model(x)
    logits = out[0] if isinstance(out, (tuple, list)) else out
    beta = torch.sigmoid(logits)  # [1, 10000, 39] base-resolution methylation
```

For pan-cancer `5ch` ATAC-seq normalization, raw signal $x$ is log-transformed via $\tilde{x} = \log(1 + \max(x, 0))$, standardized using fold-specific training-only $(\mu_{\mathrm{train}}, \sigma_{\mathrm{train}})$ or pooled 23-cancer training statistics (`POOLED_23`: $\mu = 1.1944, \sigma = 0.8680$), and clipped to `[-10, 10]`. See [`09_Model_Usage/MODEL_USAGE.md`](09_Model_Usage/MODEL_USAGE.md) for the full tensor contract.

---

## Repository Structure

| Path | Contents |
|---|---|
| `07_Code/src/` | Core model architecture (`dense_base_arm.py`, `melody_next/`) & `chromamethyl.load_checkpoint` |
| `07_Code/scripts/` | Inference (`predict_demo.py`, `infer_chr89_39.py`), evaluation (`eval_cpu_chr89.py`), and training scripts |
| `07_Code/tests/` | Unit tests (`test_config.py`, `test_metrics.py`) |
| `08_Analysis_Code/` | Pan-cancer, equal-input Ridge/HistGBM baselines (`equal_input_baselines/`), and downstream analysis |
| `09_Model_Usage/` | Detailed tensor & normalization specification (`MODEL_USAGE.md`) |
| `MANIFEST.csv` | Complete file manifest of the `v1.0.0` release bundle |
