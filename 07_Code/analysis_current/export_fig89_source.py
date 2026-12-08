"""Export current Fig. 8/9 numerical source data from caches."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('E:/antigravity/melody/ChromaMethyl_BioRender_SourceData')
OUT = Path('E:/antigravity/melody/out')
V64 = Path('F:/ChromaMethyl_data_20261119/02_processed/v64_arrays')

# Fig. 8 A-C: dinucleotide grammar
g = np.load(OUT / 'dinuc_grammar_8ctx.npz', allow_pickle=True)
rows = []
for ci, ctx in enumerate(g['ctx_names']):
    for di, dinuc in enumerate(g['dinucs']):
        for oi, off in enumerate(g['offsets']):
            rows.append({'context': str(ctx), 'dinuc': str(dinuc), 'offset_bp': int(off),
                         'mean_logit_4ch': float(g['mean_4ch'][ci, di, oi]),
                         'mean_logit_5ch': float(g['mean_5ch'][ci, di, oi]),
                         'count': int(g['counts'][ci, di, oi])})
pd.DataFrame(rows).to_csv(ROOT / 'Fig8/Fig8abc_dinuc_grammar_long.csv', index=False)

# Fig. 8 D-I: paired development summary (per model x track)
p = np.load(V64 / 'paired_dev_v1.npz', allow_pickle=True)
names = [str(x) for x in p['model_names']]
tracks = [str(x) for x in p['track_names']]
rows = []
for mi, name in enumerate(names):
    for ti, tr in enumerate(tracks):
        pred = p['predictions'][mi, :, ti]; obs = p['observed'][:, ti]
        ok = p['valid'][:, ti] & np.isfinite(pred) & np.isfinite(obs)
        if ok.sum() < 20:
            continue
        rows.append({'model': name, 'track': tr, 'n_sites': int(ok.sum()),
                     'mean_pred': float(pred[ok].mean()), 'mean_obs': float(obs[ok].mean()),
                     'mae': float(np.mean(np.abs(pred[ok] - obs[ok])))})
pd.DataFrame(rows).to_csv(ROOT / 'Fig8/Fig8defghi_paired_dev_summary.csv', index=False)

# Fig. 9: 65 ATAC-only predictions + locus tracks
z = np.load(OUT / 'extfig6_data.npz', allow_pickle=True)
pd.DataFrame({'observed': z['y_po'], 'predicted': z['pred_po'], 'posterior': z['prob_po']}).to_csv(
    ROOT / 'Fig9/Fig9b_65_atac_only_predictions.csv', index=False)
rows = []
for gene in ['FOXA1', 'ESR1', 'ERBB2', 'GATA3', 'HNF4A']:
    obs = z[f'{gene}_obs']; oof = z[f'{gene}_oof']
    for i, (a, b) in enumerate(zip(obs, oof)):
        rows.append({'gene': gene, 'site_index': i, 'observed_450K': float(a), 'OOF_prediction': float(b)})
pd.DataFrame(rows).to_csv(ROOT / 'Fig9/Fig9cd_locus_predictions.csv', index=False)
print('saved Fig8/Fig9 source CSVs')
