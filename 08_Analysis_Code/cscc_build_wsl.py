import csv
import numpy as np
import pandas as pd
import pyBigWig

BASE='/mnt/e/cscc'
wins=pd.read_csv('/mnt/e/nc_revision_inputs/chr10_1020_windows.csv'); N=len(wins)
starts=wins.start.values; ends=wins.end.values; chrom=wins.chrom.iloc[0]
# 450K annotation
ann=pd.read_csv('/mnt/f/GrandScope_data/tcga_atlas_v404/cpg_annotations.tsv.gz',sep='\t',usecols=['probe_id','chrom','pos'])
ann=ann[ann.chrom=='chr10'].drop_duplicates('probe_id')
# processed beta
def beta(path):
    d=pd.read_csv(path,usecols=['IlmnID','beta_value']); d=d.dropna(); return d.set_index('IlmnID')['beta_value']
cscc=beta(f'{BASE}/204667540033/204667540033_R01C01_processed.csv')
norm=beta(f'{BASE}/204667540033/204667540033_R04C01_processed.csv')
m=ann[ann.probe_id.isin(cscc.index) & ann.probe_id.isin(norm.index)].copy()
m['b_cscc']=m.probe_id.map(cscc); m['b_norm']=m.probe_id.map(norm)
# map to windows
m=m.sort_values('pos')
m=pd.merge_asof(m,wins.sort_values('start'),left_on='pos',right_on='start',direction='backward')
m=m[(m.pos>=m.start)&(m.pos<m.end)].drop_duplicates('pos')
probe_win=m.window_id.astype(int).values; probe_off=(m.pos-m.start).astype(int).values
print('probes',len(m),'beta ranges',m[['b_cscc','b_norm']].describe().to_dict())
# ATAC
def atac(path):
    b=pyBigWig.open(path); ac=chrom if chrom in b.chroms() else chrom.replace('chr','')
    out=np.zeros((N,100),np.float32)
    for i,(st,en) in enumerate(zip(starts,ends)):
        v=b.stats(ac,int(st),int(en),nBins=100,type='mean')
        out[i]=np.nan_to_num(np.asarray(v,np.float32),nan=0.0).clip(0)
    b.close(); return out
a_cscc=atac(f'{BASE}/GSM8517621_ATAC_cSCC_P1.bw'); a_norm=atac(f'{BASE}/GSM8517625_ATAC_Normal_P1.bw')
np.save(f'{BASE}/atac_cscc.npy',a_cscc); np.save(f'{BASE}/atac_normal.npy',a_norm)
np.save(f'{BASE}/probe_win.npy',probe_win); np.save(f'{BASE}/probe_off.npy',probe_off)
np.save(f'{BASE}/beta_cscc.npy',m.b_cscc.values.astype(np.float32)); np.save(f'{BASE}/beta_normal.npy',m.b_norm.values.astype(np.float32))
print('atac means',a_cscc.mean(),a_norm.mean())
