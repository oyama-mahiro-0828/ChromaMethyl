import numpy as np, json
z=np.load('/root/recal_boot_test.npz')
Y=z['truth']; M0=z['m0']; M3=z['m3']; G=z['gbm']; R=z['ridge']; blk=z['block']
ub=np.unique(blk); rng=np.random.default_rng(13)
idx_by={b:np.where(blk==b)[0] for b in ub}
irr=[]; ret=[]
for i in range(400):
    choice=rng.choice(ub,size=len(ub),replace=True)
    idx=np.concatenate([idx_by[b] for b in choice])
    y=Y[idx]
    def cm(p):
        ybar=y.mean(1); pbar=p[idx].mean(1)
        return float((((p[idx]-pbar[:,None])-(y-ybar[:,None]))**2).mean())
    m0=cm(M0); m3=cm(M3); g=cm(G)
    gain=m0-m3
    if gain>0:
        r=(m0-g)/gain
        ret.append(r); irr.append(1-r)
out={"n_sites":int(len(Y)),"n_blocks":int(len(ub)),"boot":len(irr),
     "irreducible_mean":float(np.mean(irr)),"irreducible_ci95": [float(np.percentile(irr,2.5)),float(np.percentile(irr,97.5))],
     "retention_mean":float(np.mean(ret)),"retention_ci95":[float(np.percentile(ret,2.5)),float(np.percentile(ret,97.5))],
     "note":"block bootstrap over test 1-Mb blocks; A20; M0/M3/GBM"}
print(json.dumps(out,indent=2))
open('/root/recal_boot_ci.json','w').write(json.dumps(out,indent=2))
