"""Cross-fitted, class-agnostic least-squares ranking. No gradient training."""
import numpy as np
from heads import aggregate,fuse
VIEWS=('base','sal72','full')
WEIGHTS=(.50,.30,.20)
RANK62=np.array([1.,.60,.42,.30,.22],dtype='f')
def bonus62(ids,k=1000):
    x=np.zeros((len(ids),k),dtype='f')
    x[np.arange(len(x))[:,None],ids]=RANK62
    return x
def fixed_components(parts,ids,freq):
    p=aggregate(parts,WEIGHTS)
    a=fuse(p,.5,1.25,1.25,freq)
    return a,a+bonus62(ids)
def events(parts,ids,freq):
    # Each candidate receives information only from this image and fixed parameters.
    pre,score=fixed_components(parts,ids,freq)
    k=25
    top=np.argpartition(-score,k,axis=1)[:,:k]
    g=np.arange(len(score))[:,None]
    top=top[g,np.argsort(-score[g,top],axis=1)]
    features=[]
    def read(z):return z[g,top]
    for p in parts:
        z0,r0,z1,r1=[read(z) for z in p]
        features.extend([(z0+z1)/2,(r0+r1)/2])
    b=bonus62(ids)
    aux=read(b)
    features.extend([-(freq[0][top]+freq[1][top])/2,aux,(aux==1).astype('f'),(aux>0).astype('f')])
    raw=np.stack(features,axis=2)
    view=raw[:,:,:6:2]+raw[:,:,1:6:2]
    vmax=view.max(1,keepdims=True)
    extras=np.stack([view.std(-1),np.maximum(view-vmax+1,0).mean(2),
                     (view==vmax).mean(2),read(pre)*aux,read(pre)*raw[:,:,6],
                     raw[:,:,1:6:2].std(2),np.minimum(0,read(pre)-3)],axis=2)
    return top,np.concatenate([raw,extras],axis=2),score
def fit(ids,features,y,lam=0.1,depth=10):
    """Compare the correct class to up to ten hard alternatives per training image."""
    truth=y[:,None]==ids
    covered=truth.any(axis=1)
    j=truth.argmax(axis=1)
    x=features[:,:,:depth].astype(np.float64)
    x=x[covered]
    idx=j[covered]
    d=x[np.arange(len(x)),idx,None,:]-x[:,:10,:]
    w=np.array([1.,.7,.5,.35,.25,.18,.13,.1,.08,.06])[None,:]*(np.arange(10)[None,:]!=idx[:,None])
    w=w/w.sum(1,keepdims=True)
    z=d.reshape(-1,depth)
    gram=z.T@(z*w.reshape(-1,1))
    rhs=z.T@w.ravel()
    a=np.linalg.solve(gram+lam*np.diag(np.maximum(np.diag(gram),1.)),rhs)
    return a/a[0]
def apply_fit(ids,x,coef):
    return x[:,:,:len(coef)]@np.asarray(coef,dtype='f')
def study():
    from evaldev import labels,parts,archived62,get
    import csv,json
    from pathlib import Path
    y=labels('dev')
    freq=[get('head','freq'+str(j)) for j in range(2)]
    data=[parts('dev',s+'-float') for s in VIEWS]
    ids,x,score=events(data,archived62('dev'),freq)
    fold=np.arange(len(y))%5
    trials=[]
    print('Fixed',int((ids[:,0]==y).sum()))
    for d in [8,10,17]:
        for reg in [.01,.1,.5]:
            out=np.zeros_like(ids)
            for j in range(5):
                mask=fold==j
                a=fit(ids[~mask],x[~mask],y[~mask],reg,d)
                z=apply_fit(ids[mask],x[mask],a)
                out[mask]=np.take_along_axis(ids[mask],np.argsort(-z),1)
            a=fit(ids,x,y,reg,d)
            summary=dict(d=d,reg=reg,oof_top1=int((out[:,0]==y).sum()),
                         oof_top5=int((out[:,:5]==y[:,None]).any(1).sum()),coefficients=a.tolist())
            trials.append(summary)
            print(d,reg,summary['oof_top1'],summary['oof_top5'],a.round(3))
    from dataflow import OUT
    (OUT/'fit.json').write_text(json.dumps(trials,indent=2))
if __name__=='__main__': study()

