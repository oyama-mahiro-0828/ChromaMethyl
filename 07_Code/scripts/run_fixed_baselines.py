"""CPU-only chr7 fit -> freeze -> fixed full-A chr10 evaluation, affine then ridge."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from simple_chromatin_baselines import fit_affine,predict_affine,fit_ridge,predict_ridge,error_components,FEATURE_NAMES,RIDGE_LAMBDA
from baseline_features import chromatin_features,gc_values


def evaluation_context(pos,length,window=10000):
    pos=np.asarray(pos,dtype=np.int64)
    start=pos//window*window
    start=np.where(pos%window==window-1,pos-window//2,start)
    if length%window:start=np.where(pos>=length//window*window-1,length-window,start)
    return start


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False);os.nice(10)
    t0=time.monotonic();status={'phase':'initializing','deep_training_started':False,'external_B_accessed':False}
    def save(**kw):
        status.update(kw);status['elapsed_seconds']=time.monotonic()-t0
        (out/'status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
    save()
    try:
        from ambiguity_a_pipeline import PROJECT,M0,M3,EXPECTED,SelectedBigWigs,sha256
        from spatial_sensitivity_a import blocks,bootstrap
        sys.path.insert(0,str(PROJECT/'experiments/paper_alignment_20261023'))
        import torch
        import pyBigWig
        import dense_train as dt
        from sampling_scope import read_fai
        from paper_batch_loader import PaperAlignedBatcher
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        base=PROJECT/'analysis/full_a_20261106'
        prior=json.loads((base/'full_chr10/summary.json').read_text())
        tracks=np.array([dt.TRACKS.index(name) for name in prior['A_tracks']])
        if len(tracks)!=20 or len(set(tracks))!=20:raise ValueError('A20 order invalid')
        hashes={'m0':sha256(M0),'m3':sha256(M3)}
        if hashes!=EXPECTED:raise ValueError('checkpoint hash mismatch')
        batcher=PaperAlignedBatcher(dt.ASSETS,dt.ORDERED39,mode='train',seed=5)
        for i in tracks:
            if len({dt.TRACKS[i].split('_')[0],batcher.track_order[i],Path(batcher.bigwigs[i]).name.split('_')[0]})!=1:raise ValueError('track identity mismatch')
        selected=SelectedBigWigs([batcher.bigwigs[i] for i in tracks],pyBigWig.open);batcher.features=selected
        arrays=[];metas=[]
        for attr,file in [('ATAC','atac_100bp'),('HISTONE','histone_100bp_filled'),('HISTONE2','histone_H3K4me1_filled'),('HISTONE3','histone_H3K27me3_filled')]:
            a=np.load(PROJECT/'assets/extra'/(file+'.npy'),mmap_mode='r');m=json.loads((PROJECT/'assets/extra'/(file+'.json')).read_text())
            setattr(dt,attr+'_ARR',a);setattr(dt,attr+'_META',m);arrays.append(a);metas.append(m)
        def model(path):
            ck=torch.load(path,map_location='cpu',weights_only=True)
            if ck['step']!=300000:raise ValueError('not final300k')
            obj=dt._build_arm('e_base_atac_histone3',128,False);obj.load_state_dict(ck['model'],strict=True)
            return obj.eval()
        m0,m3=model(M0),model(M3)
        lengths=read_fai(dt.FAI);l7=int(lengths['chr7']);l10=int(lengths['chr10'])
        starts=np.arange(l7//10000,dtype=np.int64)*10000
        starts=starts[np.floor(np.linspace(0,len(starts)-1,min(1000,len(starts)))).astype(int)]
        np.save(out/'chr7_windows.npy',starts)
        manifest={'fit_chromosome':'chr7','evaluation_chromosome':'chr10','track_names':prior['A_tracks'],
                  'checkpoint_sha256':hashes,'feature_names':FEATURE_NAMES,'ridge_lambda':RIDGE_LAMBDA,
                  'backend':'CPU float32; torch intra/inter-op1; no autocast','torch_version':torch.__version__,
                  'script_sha256':sha256(Path(__file__)),'baseline_sha256':sha256(Path(__file__).with_name('simple_chromatin_baselines.py')),
                  'features_sha256':sha256(Path(__file__).with_name('baseline_features.py')),
                  'stage3_sha256':sha256(Path('/root/run_m1m5.sh')),'external_B_accessed':False}
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
        training={k:[] for k in ('pos','truth','valid','pred_m0')}
        save(phase='chr7_M0_inference',windows_total=len(starts),windows_done=0)
        with torch.inference_mode():
            for j,start in enumerate(starts):
                seq,y,v,cp,_=dt.load_sample(batcher,'chr7',int(start),int(start)+10000,'mask')
                cp=cp[(cp<9999)];cp=cp[v[:,cp].any(0)]
                if len(cp):
                    x=torch.from_numpy(seq.T.copy())[None];x[:,4:]=0
                    p=torch.sigmoid(m0(x)[0][0]).numpy()[cp][:,tracks]
                    for key,value in {'pos':start+cp,'truth':y[:,cp].T,'valid':v[:,cp].T,'pred_m0':p}.items():training[key].append(value)
                if (j+1)%50==0:save(windows_done=j+1)
        train={k:np.concatenate(v) for k,v in training.items()};del training
        train_chrom=np.full(len(train['pos']),'chr7')
        np.savez_compressed(out/'chr7_training.npz',**train,chrom=train_chrom,track_indices=tracks)
        affine=fit_affine(train['pred_m0'],train['truth'],train['valid'],train_chrom)
        np.savez(out/'affine_frozen.npz',**affine);affine_sha=sha256(out/'affine_frozen.npz')
        (out/'affine_freeze.json').write_text(json.dumps({'fit_chromosome':'chr7','state_sha256':affine_sha,
                'n_train':affine['n_train'].tolist(),'test_labels_used_in_fit':False},indent=2))
        save(phase='affine_frozen',n_chr7_sites=len(train['pos']),affine_sha256=affine_sha)
        # Open full A observations only after the affine state is frozen. They never enter fitting.
        reference=base/'full_chr10/a_discovery.npz'
        if sha256(reference)!='b8c7f4708e26796f273871689303dda6136ecdfaad196b15182cbca2de918d9e':raise ValueError('full A hash changed')
        with np.load(reference,allow_pickle=False) as z:
            pos=z['pos'];truth=z['truth_A'];valid=z['valid_A'];context=z['window_idx']
        n=len(pos);order=np.argsort(pos)
        p0=np.lib.format.open_memmap(out/'chr10_m0_cpu.npy',mode='w+',dtype='float32',shape=truth.shape);p0[:]=np.nan
        p3=np.lib.format.open_memmap(out/'chr10_m3_cpu.npy',mode='w+',dtype='float32',shape=truth.shape);p3[:]=np.nan
        reused=np.zeros(n,dtype=bool)
        old=base/'mechanism_cpu_2000_v1'
        oldstatus=json.loads((old/'status.json').read_text());oldsum=json.loads((old/'intact/summary.json').read_text())
        if not oldstatus['complete'] or oldsum['checkpoint_sha256']!=hashes or oldsum['requested_device']!='cpu':raise ValueError('CPU reuse provenance mismatch')
        with np.load(old/'intact/a_discovery.npz',allow_pickle=False) as z:
            ix=order[np.searchsorted(pos[order],z['pos'])]
            for a,b in [(pos[ix],z['pos']),(truth[ix],z['truth_A']),(valid[ix],z['valid_A']),(context[ix],z['window_idx'])]:np.testing.assert_allclose(a,b,rtol=0,atol=0,equal_nan=True)
            p0[ix]=z['pred_dna_A'];p3[ix]=z['pred_full_A'];reused[ix]=True
        groups_start=evaluation_context(pos,l10)
        # Numerical provenance check before reusing the earlier CPU prefix.
        check_start=int(groups_start[np.flatnonzero(reused)[0]])
        check_ix=np.flatnonzero(reused & (groups_start==check_start));check_cp=pos[check_ix]-check_start
        check_seq,_,_,_,_=dt.load_sample(batcher,'chr10',check_start,check_start+10000,'mask')
        with torch.inference_mode():
            xx=torch.from_numpy(check_seq.T.copy())[None];xx0=xx.clone();xx0[:,4:]=0
            np.testing.assert_array_equal(torch.sigmoid(m0(xx0)[0][0]).numpy()[check_cp][:,tracks],p0[check_ix])
            np.testing.assert_array_equal(torch.sigmoid(m3(xx)[0][0]).numpy()[check_cp][:,tracks],p3[check_ix])
        save(cpu_prefix_check='bitwise_pass',cpu_prefix_check_sites=len(check_ix))
        remaining=np.flatnonzero(~reused);remaining=remaining[np.argsort(groups_start[remaining],kind='stable')]
        splits=np.r_[0,1+np.flatnonzero(np.diff(groups_start[remaining])),len(remaining)]
        save(phase='chr10_same_CPU_cache',reused_sites=int(reused.sum()),contexts_total=len(splits)-1,contexts_done=0)
        with torch.inference_mode():
            for j,(a,b) in enumerate(zip(splits[:-1],splits[1:])):
                ix=remaining[a:b];start=int(groups_start[ix[0]]);cp=pos[ix]-start
                seq,y,v,allcp,_=dt.load_sample(batcher,'chr10',start,start+10000,'mask')
                if not np.isin(cp,allcp).all():raise ValueError('context reconstruction lost CpG')
                np.testing.assert_allclose(y[:,cp].T,truth[ix],rtol=0,atol=0,equal_nan=True)
                np.testing.assert_array_equal(v[:,cp].T,valid[ix])
                x=torch.from_numpy(seq.T.copy())[None];x0=x.clone();x0[:,4:]=0
                p0[ix]=torch.sigmoid(m0(x0)[0][0]).numpy()[cp][:,tracks]
                p3[ix]=torch.sigmoid(m3(x)[0][0]).numpy()[cp][:,tracks]
                if (j+1)%100==0:p0.flush();p3.flush();save(contexts_done=j+1)
        p0.flush();p3.flush();selected.close();del m0,m3
        if not np.isfinite(p0).all() or not np.isfinite(p3).all():raise ValueError('incomplete CPU cache')
        block_ids,_=blocks(pos,context,l10)
        baseline=error_components(p0,truth,valid);full=error_components(p3,truth,valid)
        def report(name,pred):
            err=error_components(pred,truth,valid);rows={}
            for key in err:
                gain=bootstrap(baseline[key]-err[key],block_ids)[0]
                gap=bootstrap(err[key]-full[key],block_ids)[0]
                gain.pop('conditional_on_fixed_matching',None);gap.pop('conditional_on_fixed_matching',None)
                rows[key]={'MSE':float(err[key].mean()),'gain_vs_M0':gain,'excess_error_vs_M3':gap}
            result={'name':name,'n_sites':n,'n_tracks':20,'fit_chromosome':'chr7','evaluation_chromosome':'chr10',
                    'components':rows,'same_positions_and_mask':True,'same_CPU_backend':True,'external_B_accessed':False}
            (out/(name+'_evaluation.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
            return result
        report('M0',p0);report('M3',p3)
        report('affine',predict_affine(p0,affine))
        if sha256(out/'affine_frozen.npz')!=affine_sha:raise ValueError('affine state changed')
        save(phase='affine_evaluated_ridge_chr7_features')
        def features(chrom,positions):
            length=int(lengths[chrom]);offsets=[m['offsets'][chrom] for m in metas]
            gc=gc_values(positions,length,batcher.genome,lambda genome,s,e:dt.get_seq(genome,chrom,s,e))
            for start in range(0,len(positions),1024):
                end=min(start+1024,len(positions));feat=chromatin_features(positions[start:end],length,arrays,offsets,tracks)
                yield start,end,np.concatenate([feat,np.broadcast_to(gc[start:end,None,None],(end-start,20,1))],axis=2)
        train_features=np.empty((len(train['pos']),20,13),dtype=np.float64)
        for a,b,f in features('chr7',train['pos']):train_features[a:b]=f
        ridge=fit_ridge(train['pred_m0'],train['truth'],train['valid'],train_features,train_chrom)
        del train_features
        np.savez(out/'ridge_frozen.npz',**ridge);ridge_sha=sha256(out/'ridge_frozen.npz')
        (out/'ridge_freeze.json').write_text(json.dumps({'fit_chromosome':'chr7','state_sha256':ridge_sha,
                'lambda':RIDGE_LAMBDA,'test_labels_used_in_fit':False},indent=2))
        save(phase='ridge_frozen_chr10_prediction',ridge_sha256=ridge_sha)
        pr=np.lib.format.open_memmap(out/'chr10_ridge.npy',mode='w+',dtype='float64',shape=truth.shape)
        for a,b,f in features('chr10',pos):
            pr[a:b]=predict_ridge(p0[a:b],f,ridge)
            if a%102400==0:save(ridge_sites_done=b)
        pr.flush();report('ridge',pr)
        if sha256(out/'ridge_frozen.npz')!=ridge_sha:raise ValueError('ridge state changed')
        if sha256(Path('/root/run_m1m5.sh'))!=manifest['stage3_sha256']:raise ValueError('stage3 script changed externally')
        save(phase='complete',n_sites=n)
    except Exception as exc:
        save(phase='failed',error=repr(exc));raise


if __name__=='__main__':main()
