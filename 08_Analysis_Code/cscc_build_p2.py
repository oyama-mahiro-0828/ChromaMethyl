import numpy as np, pandas as pd, pyBigWig
BASE='/mnt/e/cscc'
wins=pd.read_csv('/mnt/e/nc_revision_inputs/chr10_1020_windows.csv'); N=len(wins)
starts=wins.start.values; ends=wins.end.values; chrom=wins.chrom.iloc[0]
ann=pd.read_csv('/mnt/f/GrandScope_data/tcga_atlas_v404/cpg_annotations.tsv.gz',sep='\t',usecols=['probe_id','chrom','pos'])
ann=ann[ann.chrom=='chr10'].drop_duplicates('probe_id')
def beta(path):
    d=pd.read_csv(path,usecols=['IlmnID','beta_value']).dropna(); return d.set_index('IlmnID')['beta_value']
cscc=beta(f'{BASE}/204676970095/204676970095_R04C01_processed.csv')
norm=beta(f'{BASE}/204667540033/204667540033_R05C01_processed.csv')
m=ann[ann.probe_id.isin(cscc.index) & ann.probe_id.isin(norm.index)].copy()
m['b_cscc']=m.probe_id.map(cscc); m['b_norm']=m.probe_id.map(norm)
m=m.sort_values('pos'); m=pd.merge_asof(m,wins.sort_values('start'),left_on='pos',right_on='start',direction='backward')
m=m[(m.pos>=m.start)&(m.pos<m.end)].drop_duplicates('pos')
pw=m.window_id.astype(int).values; po=(m.pos-m.start).astype(int).values
def atac(path):
 b=pyBigWig.open(path); ac=chrom if chrom in b.chroms() else chrom.replace('chr',''); out=np.zeros((N,100),np.float32)
 for i,(st,en) in enumerate(zip(starts,ends)):
  v=b.stats(ac,int(st),int(en),nBins=100,type='mean'); out[i]=np.nan_to_num(np.asarray(v,np.float32),nan=0.0).clip(0)
 b.close(); return out
ac=atac(f'{BASE}/GSM8517623_ATAC_cSCC_P2.bw'); an=atac(f'{BASE}/GSM8517626_ATAC_Normal_P2.bw')
np.save(f'{BASE}/p2_atac_cscc.npy',ac); np.save(f'{BASE}/p2_atac_normal.npy',an); np.save(f'{BASE}/p2_probe_win.npy',pw); np.save(f'{BASE}/p2_probe_off.npy',po)
np.save(f'{BASE}/p2_beta_cscc.npy',m.b_cscc.values.astype(np.float32)); np.save(f'{BASE}/p2_beta_normal.npy',m.b_norm.values.astype(np.float32))
print('probes',len(m),'atac',ac.mean(),an.mean())
