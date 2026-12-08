import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
sys.path.insert(0,"/root/eq")
from dense_base_arm import BaseDecoderArmV2
from melody_next.model import MelodyNextConfig
ROOT=Path("/root/eq"); DEV="cuda" if torch.cuda.is_available() else "cpu"
MU,SD=1.1884984125079119,0.8537481144851147
dna=np.load(ROOT/"data/chr10_dna_onehot.npz")["dna"].astype(np.float32); N=len(dna)
probe_win=np.load(ROOT/"hcc/probe_win.npy"); probe_off=np.load(ROOT/"hcc/probe_off.npy")
def atac(a): return ((np.log1p(np.clip(a,0,None))-MU)/SD).astype(np.float32)
p=atac(np.load(ROOT/"hcc/atac_1_P.npy")); t=atac(np.load(ROOT/"hcc/atac_1_T.npy"))
wp=np.load(ROOT/"hcc/wgbs_1_P.npy"); wt=np.load(ROOT/"hcc/wgbs_1_T.npy")
@torch.no_grad()
def pred(a):
    ck=torch.load(ROOT/"ckpt/pan_cancer_5ch_best.pt",map_location="cpu",weights_only=False)
    m=BaseDecoderArmV2(MelodyNextConfig(dna_channels=5),n_track=1).to(DEV); m.load_state_dict(ck["model"]); m.eval()
    out=[]
    for st in range(0,N,16):
        en=min(st+16,N); d=torch.from_numpy(dna[st:en]).to(DEV)
        x=torch.cat([d,torch.from_numpy(a[st:en])[:,None,:].repeat_interleave(100,2).to(DEV)],1)
        y=m(x)
        if isinstance(y,(tuple,list)): y=y[0]
        out.append(torch.sigmoid(y).squeeze(1).cpu().numpy())
    return np.concatenate(out,0)
pp=pred(p); pt=pred(t)
mask=np.isfinite(wp)&np.isfinite(wt)
print("finite P/T",int(mask.sum()),flush=True)
idx=np.where(mask)[0]
rows=[]
for k in idx:
    w=int(probe_win[k]); o=int(probe_off[k])
    if not (0<=o<10000): continue
    rows.append((k,w,o,float(wp[k]),float(wt[k]),float(pp[w,o]),float(pt[w,o])))
df=pd.DataFrame(rows,columns=["probe","win","off","obs_p","obs_t","pred_p","pred_t"])
df["dobs"]=df.obs_t-df.obs_p; df["dpred"]=df.pred_t-df.pred_p
print(df.head())
if len(df)>=20:
    r=spearmanr(df.dpred,df.dobs); res={"n":len(df),"spearman":float(r.statistic),"p":float(r.pvalue),"sign":float((np.sign(df.dpred)==np.sign(df.dobs)).mean()),"mae":float(np.abs(df.dpred-df.dobs).mean())}
else: res={"n":len(df)}
print(json.dumps(res,indent=2)); (ROOT/"hcc_pan5_metrics.json").write_text(json.dumps(res,indent=2)); df.to_csv(ROOT/"hcc_pan5_paired.csv",index=False)
