import csv, numpy as np, pandas as pd, pyBigWig
from pathlib import Path

BASE=Path("/mnt/e/hcc")
WIN=Path("/mnt/e/nc_revision_inputs/chr10_1020_windows.csv")
wins=pd.read_csv(WIN); N=len(wins)
starts=wins.start.values; ends=wins.end.values; chrom=wins.chrom.iloc[0]
print("windows",N)

# 450K probes mapped to local chr10 windows
ann=pd.read_csv("/mnt/f/GrandScope_data/tcga_atlas_v404/cpg_annotations.tsv.gz",sep="\t",usecols=["chrom","pos"])
ann=ann[ann.chrom=="chr10"].sort_values("pos")
m=pd.merge_asof(ann, wins.sort_values("start"), left_on="pos", right_on="start", direction="backward")
m=m[(m.pos>=m.start)&(m.pos<m.end)].drop_duplicates("pos")
probe_pos=m.pos.values.astype(np.int64); probe_win=m.window_id.values.astype(int); probe_off=(m.pos-m.start).values.astype(int)
print("450K chr10 probes",len(probe_pos))

def atac(path):
    bw=pyBigWig.open(str(path)); out=np.zeros((N,100),np.float32)
    achrom=chrom.replace("chr","")
    for i,(st,en) in enumerate(zip(starts,ends)):
        v=bw.stats(achrom,int(st),int(en),nBins=100,type="mean")
        out[i]=np.nan_to_num(np.asarray(v,np.float32),nan=0.0).clip(0)
    bw.close(); return out

def wgbs(path):
    bw=pyBigWig.open(str(path)); out=np.full(len(probe_pos),np.nan,np.float32)
    wchrom=chrom.replace("chr","")
    # query each 450K CpG; bigWig may store 1-bp values
    for i,p in enumerate(probe_pos):
        try:
            v=bw.values(wchrom,int(p),int(p)+1)
            if v and v[0] is not None and np.isfinite(v[0]): out[i]=float(v[0])
        except Exception: pass
    bw.close(); return out

for pid in [1]:
    for side,gsm_a,gsm_w in [
        ("P",f"GSM{8506989+pid:07d}" if False else None,None),
    ]:
        pass

# explicit GSM mapping
atac_gsm={1:("GSM8506990","GSM8506991"),2:("GSM8506992","GSM8506993"),3:("GSM8506994","GSM8506995"),4:("GSM8506996","GSM8506997")}
wgbs_gsm={1:("GSM8682553","GSM8682554"),2:("GSM8682555","GSM8682556"),3:("GSM8682557","GSM8682558"),4:("GSM8682559","GSM8682560")}
for pid in [1]:
    for j,side in enumerate(["P","T"]):
        a=atac(BASE/f"{atac_gsm[pid][j]}_ATAC_Cs+_{pid}_{side}_hg38.bw")
        w=wgbs(BASE/f"{wgbs_gsm[pid][j]}_WGBS_Cs+_{side}_{pid}.bsmap.bw")
        np.save(BASE/f"atac_{pid}_{side}.npy",a)
        np.save(BASE/f"wgbs_{pid}_{side}.npy",w)
        print(pid,side,"atac",a.shape,float(a.mean()),"wgbs",int(np.isfinite(w).sum()),flush=True)
np.save(BASE/"probe_win.npy",probe_win); np.save(BASE/"probe_off.npy",probe_off); np.save(BASE/"probe_pos.npy",probe_pos)
