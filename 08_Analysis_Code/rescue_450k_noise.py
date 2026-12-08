import numpy as np, pandas as pd
from scipy.stats import spearmanr
from pathlib import Path

BASE=Path(r"E:\gse99215")
# paired predictions from full pilot
df=pd.read_csv(r"E:\ChromaMethyl_6GOLD_20261201\GSE99215_full_pilot_20261203\gse99215_full_pilot_paired.csv")
# 450K annotation: window_id + window_offset
ann=pd.read_csv(r"F:\GrandScope_data\tcga_atlas_v404\cpg_annotations.tsv.gz",sep="\t",usecols=["window_id","window_offset","chrom","pos"])
ann=ann[ann.chrom=="chr10"].drop_duplicates(["window_id","window_offset"])
key=set(zip(ann.window_id.astype(int), ann.window_offset.astype(int)))
df["is450k"]=[ (int(w),int(o)) in key for w,o in zip(df.win,df.off) ]
print("all",len(df),"450k",int(df.is450k.sum()))

def stats(sub):
    if len(sub)<20 or sub.d5.std()<1e-9: return {"n":len(sub)}
    r=spearmanr(sub.d5,sub.dobs)
    return {"n":int(len(sub)),"spearman":float(r.statistic),"p":float(r.pvalue),
            "sign":float((np.sign(sub.d5)==np.sign(sub.dobs)).mean()),
            "mae":float(np.abs(sub.d5-sub.dobs).mean())}
for label,sub in [("all",df),("450k",df[df.is450k])]:
    q=sub.d5.abs().quantile(.75); qo=sub.dobs.abs().quantile(.75)
    enr=float((sub[sub.d5.abs()>=q].dobs.abs()>=qo).mean()/max((sub.dobs.abs()>=qo).mean(),1e-9))
    print(label,stats(sub),"enrich",enr)

# noise ceiling: beta replicate correlations at shared hg19 CpGs
def load(path):
    z=np.load(path); return {(int(w),int(p)):float(b) for w,p,b in zip(z["win"],z["pos"],z["beta"])}
for cond, a, b in [("WT","full_wgbs_WT1.npz","full_wgbs_WT2.npz"),("KO","full_wgbs_KO1.npz","full_wgbs_KO2.npz")]:
    x=load(BASE/a); y=load(BASE/b); k=set(x)&set(y)
    xv=np.array([x[i] for i in k]); yv=np.array([y[i] for i in k])
    print("noise",cond,"n",len(k),"beta_rho",float(spearmanr(xv,yv).statistic),"mean_absdiff",float(np.abs(xv-yv).mean()))
# 4-way delta reproducibility
w1=load(BASE/"full_wgbs_WT1.npz"); w2=load(BASE/"full_wgbs_WT2.npz"); k1=load(BASE/"full_wgbs_KO1.npz"); k2=load(BASE/"full_wgbs_KO2.npz")
k=set(w1)&set(w2)&set(k1)&set(k2)
d1=np.array([k1[i]-w1[i] for i in k]); d2=np.array([k2[i]-w2[i] for i in k])
print("delta_rep n",len(k),"rho",float(spearmanr(d1,d2).statistic),"mean_absdiff",float(np.abs(d1-d2).mean()))
