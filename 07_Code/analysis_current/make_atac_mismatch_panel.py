"""Draft Fig. 4 ATAC donor-mismatch panel from AML swap results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = Path('/root/ctcf_aid/atac_mismatch_aml.json')
d = json.loads(Path('analysis/atac_mismatch_aml.json').read_text())
labels = ['Correct\nATAC', 'Mismatched\nATAC', 'zero-ATAC', '4ch']
keys = ['correct', 'mismatch_mean', 'zero', '4ch']
vals = [d['mean_correct'], d['mean_mismatch'], d['mean_zero'], d['mean_4ch']]
per = d['per_donor']
err = []
for k in keys:
    a = np.array([v[k] for v in per.values()], dtype=float)
    err.append(float(np.std(a, ddof=1) / np.sqrt(len(a))))

fig, ax = plt.subplots(figsize=(3.2, 2.3), dpi=300)
cols = ['#2C7FB8', '#F16913', '#BDBDBD', '#807DBA']
x = np.arange(len(vals))
ax.bar(x, vals, yerr=err, capsize=2.5, color=cols, edgecolor='white', linewidth=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 0.012, f'{v:.3f}', ha='center', va='bottom', fontsize=6)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6)
ax.set_ylabel('Macro Spearman (AML, n = 12)', fontsize=6)
ax.set_ylim(0.30, 0.52)
ax.tick_params(labelsize=6, length=2)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.set_title('Donor ATAC swap retains 90.7% of gain', fontsize=6.5, pad=3)
ax.text(0.5, 0.50, 'mean ± s.e.m.', transform=ax.transAxes, fontsize=5, ha='center', color='#555555')
fig.tight_layout(pad=0.2)
for ext in ('png', 'pdf'):
    fig.savefig(f'E:/antigravity/melody/figures_pub/out/Fig4_ATAC_mismatch_panel.{ext}', bbox_inches='tight')
print('saved')
