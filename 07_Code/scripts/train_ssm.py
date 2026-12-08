"""Train the SSM variant: replace region Transformer layers with BiSSM blocks."""
import sys

import torch.nn as nn

sys.path.insert(0, "/root/rivermind-data/melody/experiments/paper_alignment_20261023")
sys.path.insert(0, "/root")
import dense_train as dt
from ssm_arm import BiSSMBlock

dt.TRAIN = {f"chr{i}" for i in range(1, 8)} | {f"chr{i}" for i in range(11, 23)} | {"chrX"}
dt.FORBIDDEN = {"chr8", "chr9", "chr10", "chrY"}

_orig = dt._build_arm


def build_ssm(arm, d_model, dilated):
    model = _orig(arm, d_model, dilated)
    if arm == "e_base_atac_histone3":
        dim = model.encoder.stem.out_channels
        model.encoder.layers = nn.ModuleList([BiSSMBlock(dim) for _ in range(2)])
        print(f"[ssm] replaced region transformer with 2 BiSSM blocks dim={dim}", flush=True)
    return model


dt._build_arm = build_ssm
print(f"[ssm] TRAIN={sorted(dt.TRAIN)}", flush=True)
dt.main()
