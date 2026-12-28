"""Per-image analytic final- and development-head scores. No labels or other rows."""
import numpy as np
from dataflow import get, save, OUT

def normalize(z):
    return z/z.std(1,keepdim=True).clamp_min(1.e-8)

def pack(x,heads):
    from extract import M,t
    values=[]
    for j,h in enumerate(heads):
        z=normalize(x[:,j])
        delta=.25*M.score_ratio(z,h,4.)
        values.extend([z,delta])
    return t.stack(values,dim=1)
def cache(s,tags):
    global M,t
    import torch as t
    from extract import load_heads,M
    m,heads=load_heads()
    for j,h in enumerate(heads):
        save('head','freq'+str(j),h['freq'].flatten().cpu().numpy())
    for tag in tags:
        if (OUT/(s+'-'+tag+'-pack.npy')).exists():continue
        assert np.all(get(s,tag.split('-')[0]+'-done'))
        a=get(s,tag)
        o=np.empty((len(a),4,1000),np.float32)
        for i in range(0,len(a),64):
            x=t.tensor(a[i:i+64],device='cuda')
            o[i:i+64]=pack(x,heads).cpu().numpy()
        save(s,tag+'-pack',o)
        print('cached',tag,len(o),flush=True)
def parts(s,tag):
    a=get(s,tag+'-pack')
    return [a[:,i] for i in range(4)]
def fuse(p,h=.4,d=1.,f=1.,frequencies=None):
    if frequencies is None:
        frequencies=[get('head','freq'+str(j)) for j in range(2)]
    z0,r0,z1,r1=p
    return (1-h)*(z0+d*r0-f*frequencies[0])+h*(z1+d*r1-f*frequencies[1])
def aggregate(arrays,weights):
    return [sum(w*z for w,z in zip(weights,xyz) if w) for xyz in zip(*arrays)]
if __name__=='__main__':
    import sys
    cache(sys.argv[1],sys.argv[2:])


