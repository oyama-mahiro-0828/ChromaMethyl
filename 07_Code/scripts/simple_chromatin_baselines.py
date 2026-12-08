"""Train-side affine and fixed ridge baselines. No deep-model training or GPU use.

Data contract: prediction/target/valid [CpG, track]; features [CpG, track, feature].
Each feature schema, track order and coordinate convention must match on both sides.
"""
import numpy as np

FEATURE_NAMES = tuple(f'{mark}_{stat}_1001bp' for mark in
                      ('ATAC','H3K27ac','H3K4me1','H3K27me3') for stat in ('mean','q25','q75')) + ('GC_101bp',)
RIDGE_LAMBDA = 0.001


def local_features(chromatin_bp, dna_bp, track_indices):
    """Consume absolute-coordinate, edge-clipped contexts already expanded per bp.

    chromatin_bp: [<=1001 bp, 4 marks, 39 tracks]; dna_bp: [<=101 bp, A/C/G/T].
    Caller must fetch across inference-window boundaries, not truncate to those windows.
    """
    x=np.asarray(chromatin_bp,dtype=float);dna=np.asarray(dna_bp,dtype=float)
    if x.ndim!=3 or x.shape[1:]!=(4,39) or not 0<len(x)<=1001:
        raise ValueError('expected genomic chromatin context')
    if dna.ndim!=2 or dna.shape[1]!=4 or not 0<len(dna)<=101:
        raise ValueError('expected genomic DNA context')
    if not np.isfinite(x).all() or not np.isfinite(dna).all():raise ValueError('nonfinite context')
    if not np.all((dna==0)|(dna==1)) or not np.all(dna.sum(1)<=1):raise ValueError('expected one-hot DNA, zero rows allowed')
    indices=np.asarray(track_indices,dtype=int)
    if len(np.unique(indices))!=len(indices) or np.any(indices<0) or np.any(indices>=39):
        raise ValueError('invalid track indices')
    selected=x[:,:,indices]
    stats=np.stack([selected.mean(0),np.quantile(selected,.25,axis=0,method='linear'),
                    np.quantile(selected,.75,axis=0,method='linear')],axis=1)
    # [mark, stat, track] -> [track, mark*stat], matching FEATURE_NAMES.
    result=stats.transpose(2,0,1).reshape(len(indices),12)
    gc=float((dna[:,1]+dna[:,2]).sum()/len(dna))
    return np.column_stack((result,np.full(len(indices),gc)))


def check_training_chromosomes(chrom):
    if set(np.asarray(chrom).astype(str).tolist()) != {'chr7'}:
        raise ValueError('fitting is locked to chr7; evaluation chromosomes forbidden')


def check_arrays(pred, truth, valid):
    pred,truth=np.asarray(pred,dtype=float),np.asarray(truth,dtype=float)
    valid=np.asarray(valid,dtype=bool)
    if pred.ndim!=2 or pred.shape!=truth.shape or pred.shape!=valid.shape:
        raise ValueError('expected identically shaped [CpG, track] arrays')
    if not np.isfinite(pred[valid]).all() or not np.isfinite(truth[valid]).all():
        raise ValueError('nonfinite valid observations')
    return pred,truth,valid


def fit_affine(pred,truth,valid,chrom):
    pred,truth,valid=check_arrays(pred,truth,valid)
    if len(chrom)!=len(pred):raise ValueError('chrom length mismatch')
    check_training_chromosomes(chrom)
    coef=[];counts=[]
    for t in range(pred.shape[1]):
        keep=valid[:,t];x=pred[keep,t];y=truth[keep,t]
        if len(x)<2:raise ValueError('too few training observations')
        # Constant predictor has no identifiable slope; deterministic intercept-only fallback.
        if np.ptp(x)<=1e-12: b=np.array([y.mean(),0.0])
        else:b=np.linalg.lstsq(np.column_stack((np.ones(len(x)),x)),y,rcond=None)[0]
        coef.append(b);counts.append(len(x))
    return {'coef':np.array(coef),'n_train':np.array(counts)}


def predict_affine(pred,state):
    pred=np.asarray(pred,dtype=float)
    if pred.ndim!=2 or pred.shape[1]!=len(state['coef']):raise ValueError('track mismatch')
    return np.clip(state['coef'][:,0]+pred*state['coef'][:,1],0,1)


def fit_ridge(pred,truth,valid,features,chrom):
    pred,truth,valid=check_arrays(pred,truth,valid)
    if len(chrom)!=len(pred):raise ValueError('chrom length mismatch')
    check_training_chromosomes(chrom)
    features=np.asarray(features,dtype=float)
    if features.shape!=(*pred.shape,len(FEATURE_NAMES)):
        raise ValueError('fixed 13-feature schema required')
    coefs=[];means=[];scales=[];counts=[]
    for t in range(pred.shape[1]):
        keep=valid[:,t];x=features[keep,t];r=truth[keep,t]-pred[keep,t]
        if len(x)<20 or not np.isfinite(x).all():raise ValueError('invalid training features')
        mu=x.mean(0);sd=x.std(0);sd=np.where(sd<1e-12,1,sd)
        z=np.column_stack((np.ones(len(x)),(x-mu)/sd))
        penalty=np.eye(z.shape[1])*RIDGE_LAMBDA;penalty[0,0]=0
        # Mean squared residual objective + fixed lambda ||beta||^2; intercept unpenalized.
        beta=np.linalg.solve(z.T@z/len(z)+penalty,z.T@r/len(z))
        coefs.append(beta);means.append(mu);scales.append(sd);counts.append(len(x))
    return {'coef':np.array(coefs),'mean':np.array(means),'scale':np.array(scales),'n_train':np.array(counts)}


def predict_ridge(pred,features,state):
    pred=np.asarray(pred,dtype=float);features=np.asarray(features,dtype=float)
    if features.shape!=(*pred.shape,len(FEATURE_NAMES)) or pred.shape[1]!=len(state['coef']):
        raise ValueError('feature/track mismatch')
    z=(features-state['mean'][None,:,:])/state['scale'][None,:,:]
    r=state['coef'][:,0]+np.einsum('ntf,tf->nt',z,state['coef'][:,1:])
    return np.clip(pred+r,0,1)


def error_components(pred,truth,valid):
    pred,truth,valid=check_arrays(pred,truth,valid)
    n=valid.sum(1)
    if np.any(n==0):raise ValueError('empty valid-track set')
    residual=np.where(valid,pred-truth,0)
    average=residual.sum(1)/n
    mean_level=average**2
    contrast=np.where(valid,(residual-average[:,None])**2,0).sum(1)/n
    total=(residual**2).sum(1)/n
    np.testing.assert_allclose(total,mean_level+contrast,rtol=1e-12,atol=1e-14)
    return {'total':total,'mean_level':mean_level,'contrast':contrast}
