"""Development-only scoring. Never uses a neural model as input."""
from dataflow import *
from heads import parts, fuse, aggregate
import json, sys,gzip
def labels(s):
    return np.array([int(r['true_class']) for r in records(s)])
def archived62(s):
    dataset='v2' if s in ('dev','test') else 'valid'
    path=ROOT/f'bnn/imagenet/6.2/evaluation/{dataset}.csv.gz'
    if not path.exists():path=BASE.parent/'6.2/evaluation'/f'{dataset}.csv.gz'
    with gzip.open(path,'rt') as f:
        by={r['filename']:[int(r['pred'+str(j)]) for j in range(1,6)] for r in csv.DictReader(f)}
    return np.array([by[r['filename']] for r in records(s)])
def add62(z,p62,coef):
    z=z.copy()
    z[np.arange(len(z))[:,None],p62]+=np.asarray(coef,dtype=np.float32)
    return z
def acc(x,y):
    return round(100*float(np.mean(x.argmax(axis=1)==y)),5)
def short(x,y):
    k=x[np.arange(len(y)),y,None]
    rank=(x>k).sum(1)
    return [round(100*float(np.mean(rank<j)),4) for j in [1,5]]
def candidates(s):
    return [p.name[len(s)+1:-len('-pack.npy')] for p in sorted(OUT.glob(s+'-*-pack.npy'))]
if __name__=='__main__':
    y=labels('dev')
    p62=archived62('dev')
    print('single image with two compressed heads. cols=final, 75/25, equal, 25/75, choice')
    for tag in candidates('dev'):
        p=parts('dev',tag)
        z=fuse(p,.45)
        print(tag,*[acc(fuse(p,h),y) for h in [0,.25,.5,.75,1]],'top5',short(z,y)[1],'62mix',*[acc(add62(z,p62,np.array([1,.63,.42,.30,.20])*b),y) for b in [.5,1,1.5,2,2.5]])
    tags=[v for v in candidates('dev') if v.endswith('-float')]
    base=parts('dev','base-float')
    b=fuse(base)
    for tag in tags:
        if tag=='base-float':continue
        z=fuse(parts('dev',tag))
        print('mix with',tag,*[acc((1-h)*b+h*z,y) for h in [.15,.25,.35,.45,.55]])

