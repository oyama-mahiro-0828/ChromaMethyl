import numpy as np, pandas as pd
from scipy.stats import spearmanr
from pathlib import Path
BASE=Path(r"E:\gse99215")
df=pd.read_csv(r"E:\ChromaMethyl_6GOLD_20261201\GSE99215_full_pilot_20261203\gse99215_full_pilot_paired.csv")
wins=pd.read_csv(r"E:\nc_revision_inputs\chr10_1020_windows.csv")[["chrom","start","end","window_id"]]
wins=wins[wins.chrom=="chr10"].sort_values("start").reset_index(drop=True)
ann=pd.read_csv(r"F:\GrandScope_data\tcga_atlas_v404\cpg_annotations.tsv.gz",sep="\t",usecols=["chrom","pos"])
ann=ann[(ann.chrom=="chr10")].sort_values("pos")
m=pd.merge_asof(ann, wins, left_on="pos", right_on="start", direction="backward")
m=m[(m.pos>=m.start)&(m.pos<m.end)]
m["off"]=m.pos-m.start
key=set(zip(m.window_id.astype(int),m.off.astype(int)))
df["is450k"]=[(int(w),int(o)) in key for w,o in zip(df.win,df.off)]
print("450K chr10 probes",len(m),"paired",len(df),"450k_paired",int(df.is450k.sum()))
def stats(sub):
    if len(sub)<20 or sub.d5.std()<1e-9: return {"n":len(sub)}
    r=spearmanr(sub.d5,sub.dobs)
    return {"n":int(len(sub)),"spearman":float(r.statistic),"p":float(r.pvalue),
            "sign":float((np.sign(sub.d5)==np.sign(sub.dobs)).mean()),
            "mae":float(np.abs(sub.d5-sub.dobs).mean())}
for label,sub in [("all",df),("450k",df[df.is450k])]:
    if len(sub)==0: print(label,{"n":0}); continue
    q=sub.d5.abs().quantile(.75); qo=sub.dobs.abs().quantile(.75)
    enr=float((sub[sub.d5.abs()>=q].dobs.abs()>=qo).mean()/max((sub.dobs.abs()>=qo).mean(),1e-9))
    print(label,stats(sub),"enrich",enr)
