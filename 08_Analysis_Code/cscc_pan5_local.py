import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
CODE=Path(r"D:\Users\user\Documents\deepseek-harness\default-workspace\melody\analysis\new_instance_code_20261108\runtime_source")
sys.path.insert(0,str(CODE))
from dense_base_arm import BaseDecoderArmV2
from melody_next.model import MelodyNextConfig
BASE=Path(r"E:\cscc"); CKPT=Path(r"F:\ChromaMethyl_NC_release_20261130\04_Models\pan_cancer_5ch_best.pt")
MU,SD=1.1884984125079119,0.8537481144851147
dna=np.load(r"E:\nc_revision_inputs\chr10_dna_onehot.npz")["dna"].astype(np.float32); N=len(dna)
ck=torch.load(CKPT,map_location="cpu",weights_only=False)
m=BaseDecoderArmV2(MelodyNextConfig(dna_channels=5),n_track=1); m.load_state_dict(ck["model"]); m.eval()
def norm(a): return ((np.log1p(np.clip(a,0,None))-MU)/SD).astype(np.float32)
@torch.no_grad()
def pred(a):
    out=[]
    for st in range(0,N,16):
        en=min(st+16,N); d=torch.from_numpy(dna[st:en])
        x=torch.cat([d,torch.from_numpy(a[st:en])[:,None,:].repeat_interleave(100,2)],1)
        y=m(x)
        if isinstance(y,(tuple,list)): y=y[0]
        out.append(torch.sigmoid(y).squeeze(1).numpy())
    return np.concatenate(out,0)
def run(tag):
    pw=np.load(BASE/f"{tag}probe_win.npy"); po=np.load(BASE/f"{tag}probe_off.npy")
    bn=np.load(BASE/f"{tag}beta_normal.npy"); bc=np.load(BASE/f"{tag}beta_cscc.npy")
    an=norm(np.load(BASE/f"{tag}atac_normal.npy")); ac=norm(np.load(BASE/f"{tag}atac_cscc.npy"))
    pn=pred(an); pc=pred(ac)
    rows=[]
    for k,(w,o) in enumerate(zip(pw,po)):
        if not (0<=int(o)<10000): continue
        if not (np.isfinite(bn[k]) and np.isfinite(bc[k])): continue
        rows.append((int(w),int(o),float(bn[k]),float(bc[k]),float(pn[w,o]),float(pc[w,o])))
    df=pd.DataFrame(rows,columns=["win","off","obs_norm","obs_cscc","pred_norm","pred_cscc"])
    df["dobs"]=df.obs_cscc-df.obs_norm; df["dpred"]=df.pred_cscc-df.pred_norm
    r=spearmanr(df.dpred,df.dobs); res={"n":len(df),"spearman":float(r.statistic),"p":float(r.pvalue),"sign":float((np.sign(df.dpred)==np.sign(df.dobs)).mean()),"mae":float(np.abs(df.dpred-df.dobs).mean())}
    q=df.dpred.abs().quantile(.75); qo=df.dobs.abs().quantile(.75); res["top25_enrichment"]=float((df[df.dpred.abs()>=q].dobs.abs()>=qo).mean()/max((df.dobs.abs()>=qo).mean(),1e-9))
    print(tag,json.dumps(res,indent=2)); df.to_csv(BASE/f"{tag}pan5_paired.csv",index=False); return res
out={}
out["P1"]=run("")
out["P2"]=run("p2_")
json.dump(out,open(BASE/"cscc_p1p2_metrics.json","w"),indent=2)
