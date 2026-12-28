"""Frozen evaluation. Cache only the 5 predictions per row of each arm for offline verification."""
from dataflow import *
from evaldev import parts,archived62,add62
from heads import fuse,aggregate
from rerank import VIEWS,WEIGHTS,bonus62,fixed_components
from dense import dense_score
from transductive import calibrate,_offset
import json

def top(x):
    assert np.isfinite(x).all()
    return np.argsort(-x,axis=1,kind='stable')[:,:5].astype(np.int16)
def rank_prior(ids):
    q=np.full((len(ids),1000),-8.,np.float32)
    q[np.arange(len(q))[:,None],ids]=[0,-.85,-1.30,-1.65,-1.90]
    return q+_offset(q,1.)[0]
def chunks(n):
    for i in range(0,n,1024):
        yield slice(i,min(i+1024,n))
def evaluate(s):
    for tag in (*VIEWS,'fresh62'):
        assert get(s,tag+'-done').all(),tag
    param=json.loads((OUT/'dense_selection.json').read_text())['selected']
    r=records(s)
    n=len(r)
    data=[parts(s,v+'-float') for v in VIEWS]
    fresh=get(s,'fresh62')
    freq=[get('head','freq'+str(j)) for j in range(2)]
    pred={}
    for dest,src in [('original63','hl'),('resnet18','resnet18')]:
        pred[dest]=np.array([[row[src+'_'+str(j)] for j in range(1,6)] for row in r],np.int16)
    pred['archive62']=archived62(s).astype(np.int16)
    score,two,dense=[np.empty((n,1000),np.float32) for _ in range(3)]
    def store(tag,a):
        if tag not in pred:pred[tag]=np.empty((n,5),np.int16)
        pred[tag][sl]=top(a)
    for sl in chunks(n):
        p=[[z[sl] for z in view] for view in data]
        q=fresh[sl]
        store('fresh62',q)
        ids=pred['fresh62'][sl]
        pre,main=fixed_components(p,ids,freq)
        base=fuse(p[0],0,1,1,freq)
        store('float63',base)
        store('base62',base+bonus62(ids))
        store('sal_single',fuse(p[1],0,1,1,freq))
        store('views_single',fuse(aggregate(p,WEIGHTS),0,1,1,freq))
        store('views_both',pre)
        store('independent_archive',pre+bonus62(pred['archive62'][sl]))
        score[sl]=main
        store('independent',main)
        b,a=[fuse(v,.3,1.25,1.10,freq) for v in p[:2]]
        two[sl]=add62(.67*b+.33*a,ids,[1.25,.7,.5,.36,.25])
        store('two_views',two[sl])
        dense[sl]=dense_score(pre,q,param)
        store('dense',dense[sl])
    del data
    print(s,'independent rows ready',n,flush=True)
    def batch(tag,z):
        pred[tag]=np.vstack([top(z[j]) for j in chunks(n)])
    for tag in ('balanced_soft','balanced_ipf'):batch(tag,calibrate(score,tag))
    del score
    batch('two_balanced_ipf',calibrate(two,'balanced_ipf'))
    del two
    batch('dense_balanced_ipf',calibrate(dense,'balanced_ipf'))
    del dense
    for tag in ('independent','resnet18'):batch('rank_prior_'+tag,rank_prior(pred[tag]))
    manifest=json.loads((RECORDS/'manifest.json').read_text())
    seen=set(manifest['valid' if s=='valid' else 'v2']['files'])
    for name,k in pred.items():
        assert k.shape==(n,5) and k.min()>=0 and k.max()<1000
        assert (np.diff(np.sort(k,axis=1),axis=1)!=0).all()
    with (OUT/(s+'-predictions.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['filename','sha256','true_class','training_overlap']+[tag+'_'+str(j) for tag in pred for j in range(1,6)])
        for i,row in enumerate(r):
            w.writerow([row['filename'],row['sha256'],row['true_class'],int(row['filename'] in seen)]+[int(v) for k in pred.values() for v in k[i]])
    print(s,'written',len(pred),'methods',flush=True)
if __name__=='__main__':
    for s in sys.argv[1:] or ['dev','test','valid']:evaluate(s)
