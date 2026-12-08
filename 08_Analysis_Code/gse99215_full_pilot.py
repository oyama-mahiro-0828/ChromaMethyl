"""chr10 full-replicate pilot: GSE99215 primed hESC 3 WT vs 3 KO ATAC, 2 vs 2 WGBS."""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from pyliftover import LiftOver
from scipy.stats import spearmanr

sys.path.insert(0, "/root/eq")
from dense_base_arm import BaseDecoderArmV2
from melody_next.model import MelodyNextConfig

ROOT = Path("/root/eq"); DEV = "cuda" if torch.cuda.is_available() else "cpu"
W = 10000; MU, SD = 1.1884984125079119, 0.8537481144851147
dna = np.load(ROOT/"data/chr10_dna_onehot.npz")["dna"].astype(np.float32)
win = pd.read_csv(ROOT/"chr10_1020_windows_hg19_clean.csv").iloc[:len(dna)].reset_index(drop=True)
N = len(dna)
at = np.load(ROOT/"gse99215/full_atac_mean.npz")
wt = ((np.log1p(np.clip(at["WT"],0,None))-MU)/SD).astype(np.float32)
ko = ((np.log1p(np.clip(at["KO"],0,None))-MU)/SD).astype(np.float32)
lo = LiftOver(str(ROOT/"hg19ToHg38.over.chain"))

def load_obs(path):
    z=np.load(path); out={}
    for w,p,b in zip(z["win"],z["pos"],z["beta"]):
        hit=lo.convert_coordinate("chr10",int(p))
        if not hit: continue
        off=int(hit[0][1])-int(win.loc[int(w),"start_hg38"])
        if 0<=off<W: out[(int(w),off)]=float(b)
    return out

def mean_dict(paths):
    ds=[load_obs(p) for p in paths]; keys=set.intersection(*[set(d) for d in ds])
    return {k:float(np.mean([d[k] for d in ds])) for k in keys}, {i:len(set(ds[i])&keys) for i in range(len(ds))}

obs_wt,_=mean_dict([ROOT/"gse99215/full_wgbs_WT1.npz",ROOT/"gse99215/full_wgbs_WT2.npz"])
obs_ko,_=mean_dict([ROOT/"gse99215/full_wgbs_KO1.npz",ROOT/"gse99215/full_wgbs_KO2.npz"])
print("obs",len(obs_wt),len(obs_ko),flush=True)

@torch.no_grad()
def predict(ckpt, atac, ch):
    ck=torch.load(ROOT/"ckpt"/ckpt,map_location="cpu",weights_only=False)
    m=BaseDecoderArmV2(MelodyNextConfig(dna_channels=ch),n_track=1).to(DEV); m.load_state_dict(ck["model"]); m.eval()
    out=[]
    for st in range(0,N,16):
        en=min(st+16,N); d=torch.from_numpy(dna[st:en]).to(DEV)
        if ch==5:
            a=torch.from_numpy(atac[st:en])[:,None,:].repeat_interleave(100,2).to(DEV); x=torch.cat([d,a],1)
        else: x=d
        y=m(x)
        if isinstance(y,(tuple,list)): y=y[0]
        out.append(torch.sigmoid(y).squeeze(1).cpu().numpy())
    return np.concatenate(out,0)

p_wt=predict("pan_cancer_5ch_best.pt",wt,5); p_ko=predict("pan_cancer_5ch_best.pt",ko,5)
p4_wt=predict("pan_cancer_4ch_best.pt",wt,4); p4_ko=predict("pan_cancer_4ch_best.pt",ko,4)
rows=[]
for k in sorted(set(obs_wt)&set(obs_ko)):
    i,off=k; rows.append((i,off,obs_wt[k],obs_ko[k],float(p_wt[i,off]),float(p_ko[i,off]),float(p4_wt[i,off]),float(p4_ko[i,off])))
df=pd.DataFrame(rows,columns=["win","off","obs_wt","obs_ko","p5_wt","p5_ko","p4_wt","p4_ko"])
df["dobs"]=df.obs_ko-df.obs_wt; df["d5"]=df.p5_ko-df.p5_wt; df["d4"]=df.p4_ko-df.p4_wt

def st(sub,pred):
    if len(sub)<20 or sub[pred].std()<1e-9: return {"n":len(sub)}
    r=spearmanr(sub[pred],sub.dobs)
    return {"n":int(len(sub)),"spearman":float(r.statistic),"p":float(r.pvalue),"sign":float((np.sign(sub[pred])==np.sign(sub.dobs)).mean()),"mae":float(np.abs(sub[pred]-sub.dobs).mean())}
res={"all_5ch":st(df,"d5"),"all_4ch":st(df,"d4")}
q=df.d5.abs().quantile(.75); qobs=df.dobs.abs().quantile(.75)
res["top25_enrichment"]=float((df[df.d5.abs()>=q].dobs.abs()>=qobs).mean()/max((df.dobs.abs()>=qobs).mean(),1e-9))
datac=np.abs(ko-wt).mean(0); hi=np.where(datac>=np.quantile(datac,.75))[0]; loidx=np.where(datac<=np.quantile(datac,.25))[0]
res["high_datac"]=st(df[np.isin((df.off//100).astype(int),hi)],"d5"); res["low_datac"]=st(df[np.isin((df.off//100).astype(int),loidx)],"d5")
print(json.dumps(res,indent=2),flush=True)
(ROOT/"gse99215_full_pilot_metrics.json").write_text(json.dumps(res,indent=2)); df.to_csv(ROOT/"gse99215_full_pilot_paired.csv",index=False)
