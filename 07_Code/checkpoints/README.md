# Checkpoints

Checkpoints are distributed as GitHub Release assets or via Git LFS, not as plain Git objects.

| File | Parameters | Steps | Role |
|---|---:|---:|---|
| `clean_300k.pt` | 1,541,399 | 300,000 | production model |
| `M3_seed31_300k.pt` | 1,541,399 | 300,000 | matched chromatin arm |
| `M3_seed32_300k.pt` | 1,541,399 | 300,000 | matched chromatin arm, second seed |
| `M0_seed31_300k.pt` | 1,541,399 | 300,000 | matched DNA-only arm |
| `M0_seed32_300k.pt` | 1,541,399 | 300,000 | matched DNA-only arm, second seed |

Expected checkpoint keys: `model`, `step`, and optimizer metadata. Load with:

```python
import torch
ckpt = torch.load("M3_seed31_300k.pt", map_location="cpu", weights_only=False)
state = ckpt["model"]
```

SHA256 values are in `SHA256SUMS.txt` after the release is assembled.
