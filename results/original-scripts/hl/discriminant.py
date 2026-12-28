"""Development-only candidate LDA/QDA. No neural model, gradient optimization or class-specific weights.

Added after seeing the V2 holdout. Evaluate only by cross-fitting on development unless
the pre-specified progression threshold is met. Discriminants can promote alternatives
outside the first choice of both base classifiers.
"""
from dataflow import *
from heads import parts,aggregate,fuse
from rerank import VIEWS,WEIGHTS,fixed_components,bonus62
from dense import normalized
import json

def examples(p,aux,freq):
    ids=np.argsort(-aux,axis=1,kind='stable')[:,:5]
    z,r=fixed_components(p,ids,freq)
    dense=normalized(aux)
    ref=z+.4*dense
    idx=np.argsort(-ref,axis=1,kind='stable')[:,:25]
    ii=np.arange(len(idx))[:,None]
    def read(x):return x[ii,idx]
    def cols(x):
        raw=read(x)
        delta=raw-x.max(1,keepdims=True)
        return [raw,delta,(delta==0).astype(float)]
    feats=cols(z)+cols(dense)+[read(bonus62(ids)),read(r)-r.max(1,keepdims=True)]
    for v in p:feats+=cols(fuse(v,.5,1.25,1.25,freq))
    g=aggregate(p,WEIGHTS)
    feats.extend([read(g[1]+g[3]),read(g[0]+g[2]),(freq[0][idx]+freq[1][idx])/2])
    features=np.stack(feats,axis=-1).astype(np.float64)
    return idx,features,read(ref)
def learn(train,target,cols,quadratic):
    # Use all correct and top five incorrect candidate positions, no true class ids in features.
    keep=target|(np.arange(target.shape[1])[None,:]<5)
    x=train[keep,:cols]
    y=target[keep]
    means=[x[y==k].mean(0) for k in range(2)]
    cov=[np.cov(x[y==k].T) for k in range(2)]
    pooled=(cov[1]+cov[0])/2
    matrices=[]
    for k in range(2):
        m=(1-quadratic)*pooled+quadratic*cov[k]+.1*np.diag(np.diag(pooled)+.00001)
        matrices.append(np.linalg.inv(m))
    return means,matrices
def predict(x,params):
    means,inv=params
    def d(j):
        r=x[:,:,:len(means[j])]-means[j]
        return np.sum((r@inv[j])*r,axis=-1)
    return (d(0)-d(1))*.5
def study():
    from evaldev import labels
    f=[get('head','freq'+str(j)) for j in range(2)]
    q=get('dev','fresh62')
    p=[parts('dev',v+'-float') for v in VIEWS]
    ids,x,ref=examples(p,q,f)
    y=labels('dev')
    target=ids==y[:,None]
    base=fixed_components(p,np.argsort(-q,axis=1,kind='stable')[:,:5],f)[1]
    h=(base.argmax(1)==y)
    fold=np.arange(len(y))%5
    runs=[]
    for k in [8,17,20]:
        for qda in [0.,.25,.75]:
            oof=np.empty_like(ref,dtype=float)
            for j in range(5):
                tr=fold!=j
                params=learn(x[tr],target[tr],k,qda)
                oof[~tr]=predict(x[~tr],params)
            for mix in [.25,1.]:
                z=(1-mix)*ref+mix*oof
                ranked=np.take_along_axis(ids,np.argsort(-z,axis=1,kind='stable'),1)
                a=ranked[:,0]==y
                plus=int((a&~h).sum());minus=int((h&~a).sum())
                result=dict(features=k,quadratic=qda,weight=mix,n1=int(a.sum()),n5=int((ranked[:,:5]==y[:,None]).any(1).sum()),gained=plus,lost=minus)
                runs.append(result)
    # Require >=1 percentage point and a gain in excess of two standard errors on dev.
    best=max(runs,key=lambda r:(r['n1'],r['n5']))
    diff=best['gained']-best['lost']
    progress=bool(diff>=20 and diff>2*np.sqrt(best['gained']+best['lost']))
    print('rank OOF reference',h.sum(),'best',best,'advance',progress)
    (OUT/'discriminant.json').write_text(json.dumps(dict(trials=runs,reference=int(h.sum()),best=best,advance=progress),indent=2))
if __name__=='__main__':study()
