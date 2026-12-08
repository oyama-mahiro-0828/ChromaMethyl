import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from pyliftover import LiftOver
from scipy.stats import spearmanr

sys.path.insert(0, "/root/eq")
from dense_base_arm import BaseDecoderArmV2
from melody_next.model import MelodyNextConfig
ROOT=Path("/root/eq"); DEV="cuda" if torch.cuda.is_available() else "cpu"; W=10000
MU,SD=1.1884984125079119,0.8537481144851147
dna=np.load(ROOT/"data/chr10_dna_onehot.npz")["dna"].astype(np.float32)
win=pd.read_csv(ROOT/"chr10_1020_windows_hg19_clean.csv").iloc[:len(dna)].reset_index(drop=True); N=len(dna)
at=np.load(ROOT/"gse99215/full_atac_mean.npz")
def norm_atac(a): return ((np.log1p(np.clip(a,0,None))-MU)/SD).astype(np.float32)
def norm_mark(a):
    x=np.log1p(np.clip(a,0,None)); return ((x-x.mean())/(x.std()+1e-6)).astype(np.float32)
wt=norm_atac(at["WT"]); ko=norm_atac(at["KO"])
marks={n:norm_mark(np.load(ROOT/f"gse99215/{n}_chr10.npy")) for n in ["H3K27ac","H3K4me1","H3K27me3"]}
print("marks", {k:v.shape for k,v in marks.items()}, flush=True)
lo=LiftOver(str(ROOT/"hg19ToHg38.over.chain"))
def load_obs(path):
    z=np.load(path); out={}
    for w,p,b in zip(z["win"],z["pos"],z["beta"]):
        hit=lo.convert_coordinate("chr10",int(p))
        if not hit: continue
        off=int(hit[0][1])-int(win.loc[int(w),"start_hg38"])
        if 0<=off<W: out[(int(w),off)]=float(b)
    return out
def mean_dict(paths):
    ds=[load_obs(p) for p in paths]; keys=set.intersection(*[set(d) for d in ds]); return {k:float(np.mean([d[k] for d in ds])) for k in keys}
obs_wt=mean_dict([ROOT/"gse99215/full_wgbs_WT1.npz",ROOT/"gse99215/full_wgbs_WT2.npz"])
obs_ko=mean_dict([ROOT/"gse99215/full_wgbs_KO1.npz",ROOT/"gse99215/full_wgbs_KO2.npz"])
print("obs",len(obs_wt),len(obs_ko),flush=True)

@torch.no_grad()
def predict(atac):
    ck=torch.load(ROOT/"ckpt/8ch1_s31.pt",map_location="cpu",weights_only=False)
    m=BaseDecoderArmV2(MelodyNextConfig(dna_channels=8,d_model=64),n_track=1).to(DEV)
    m.load_state_dict(ck["model"]); m.eval(); out=[]
    for st in range(0,N,16):
        en=min(st+16,N); d=torch.from_numpy(dna[st:en]).to(DEV)
        a=torch.from_numpy(atac[st:en])[:,None,:].repeat_interleave(100,2).to(DEV)
        hs=[torch.from_numpy(marks[n][st:en])[:,None,:].repeat_interleave(100,2).to(DEV) for n in ["H3K27ac","H3K4me1","H3K27me3"]]
        x=torch.cat([d,a]+hs,1)
        y=m(x)
        if isinstance(y,(tuple,list)): y=y[0]
        out.append(torch.sigmoid(y).squeeze(1).cpu().numpy())
    return np.concatenate(out,0)
p_wt=predict(wt); p_ko=predict(ko)
rows=[]
for k in sorted(set(obs_wt)&set(obs_ko)):
    i,off=k; rows.append((i,off,obs_wt[k],obs_ko[k],float(p_wt[i,off]),float(p_ko[i,off])))
df=pd.DataFrame(rows,columns=["win","off","obs_wt","obs_ko","pred_wt","pred_ko"])
df["dobs"]=df.obs_ko-df.obs_wt; df["d8"]=df.pred_ko-df.pred_wt
def st(sub):
    if len(sub)<20 or sub.d8.std()<1e-9: return {"n":len(sub)}
    r=spearmanr(sub.d8,sub.dobs)
    return {"n":int(len(sub)),"spearman":float(r.statistic),"p":float(r.pvalue),"sign":float((np.sign(sub.d8)==np.sign(sub.dobs)).mean()),"mae":float(np.abs(sub.d8-sub.dobs).mean())}
res={"all_8ch":st(df)}
q=df.d8.abs().quantile(.75); qo=df.dobs.abs().quantile(.75)
res["top25_enrichment"]=float((df[df.d8.abs()>=q].dobs.abs()>=qo).mean()/max((df.dobs.abs()>=qo).mean(),1e-9))
print(json.dumps(res,indent=2),flush=True)
(ROOT/"gse99215_8ch1_metrics.json").write_text(json.dumps(res,indent=2)); df.to_csv(ROOT/"gse99215_8ch1_paired.csv",index=False)
