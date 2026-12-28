"""Recompute all 6.2 predictions. Expose pre-topk scores and move the PIL work out of CUDA capture.

The published code stays unchanged on disk. Only use on the pinned upstream version.
"""
from dataflow import *
import torch as t
import json,time,types
t.set_grad_enabled(False)
t.set_num_threads(1)
def split_predictor():
    d=ROOT/'bnn/imagenet/6.2/model'
    path=d/'model.py'
    src=path.read_text(encoding='utf8')
    assert hashlib.sha256(src.encode()).hexdigest()=='321ce226ef7e702ca84eb4d7dff617f99aa66a8c06a65b40137841bc679027d8'
    a=src.index('            _,pics=descmod.render(rgb,config)')
    b=src.index('            if spatial is None:',a)
    src=src[:a]+'            pics,spare=rgb[:-1],rgb[-1]\n'+src[b:]
    src=src.replace('return scores[0].topk(5).indices.tolist()', 'return scores[0]')
    module=types.ModuleType('packed_split')
    exec(compile(src,str(path),'exec'),module.__dict__)
    core=module.load(d)
    cfg=json.loads((d/'features.json').read_text())
    imports=module._importer(d)
    m=imports('fusion_features')
    # new_tensor(weights) implicitly synchronizes. Hoist only the constant allocation.
    pool=imports('pooling')
    text=(d/'pooling.py').read_text()
    assert text.count('x.new_tensor(weights)')==1
    store={}
    def const(x,weights):
        key=tuple(weights),x.dtype,x.device
        if key not in store: store[key]=x.new_tensor(weights)
        return store[key]
    scope={'_constant':const}
    exec(text.replace('x.new_tensor(weights)','_constant(x,weights)'),scope)
    pool.combine=scope['combine']
    e=cfg['extra_view']
    assert cfg['fusion'] and cfg['batched_decisions'] and e['gap'] is None and not e.get('guide')
    def prepare(im):
        x=np.array(im)
        _,pics=m.render(x,cfg)
        _,spare=m.photo_views(x,[e['view']],e['resolution'])
        return [p[None] for p in pics]+[spare]
    return prepare,core
class Captured:
    def __init__(self,core):
        self.graphs={}
        self.stream=t.cuda.Stream()
        self.pool=t.cuda.graph_pool_handle()
        self.f=core
    @t.inference_mode()
    def __call__(self,arrays):
        k=tuple(x.shape for x in arrays)
        if k not in self.graphs:
            a=[t.from_numpy(x.copy()).cuda() for x in arrays]
            cur=t.cuda.current_stream()
            self.stream.wait_stream(cur)
            with t.cuda.stream(self.stream):
                for _ in range(3): check=self.f(a)
            cur.wait_stream(self.stream)
            t.cuda.synchronize()
            t.cuda.empty_cache()
            graph=t.cuda.CUDAGraph()
            with t.cuda.graph(graph,pool=self.pool,stream=self.stream):
                out=self.f(a)
            graph.replay()
            err=(out-check).abs().max().item()
            print('capture',k[0],err,'max alloc GB',round(t.cuda.max_memory_allocated()/1e9,3),flush=True)
            if not err<1.e-5:raise ValueError("CUDA graph difference")
            self.graphs[k]=(a,graph,out)
        a,g,out=self.graphs[k]
        for v,x in zip(a,arrays):v.copy_(t.from_numpy(x))
        g.replay()
        return out
@t.inference_mode()
def refresh(splits):
    prepare,f=split_predictor()
    model=Captured(f)
    for s in splits:
        rows=records(s)
        n=len(rows)
        path=OUT/(s+'-fresh62.npy')
        flags=OUT/(s+'-fresh62-done.npy')
        done=np.load(flags) if flags.exists() else np.zeros(n,bool)
        if done.all():continue
        if path.exists():
            arr=np.lib.format.open_memmap(path,mode='r+')
            assert arr.shape==(n,1000)
        else:
            assert not done.any()
            arr=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(n,1000))
        ids=np.flatnonzero(~done)
        start=time.monotonic()
        def checkpoint():
            arr.flush()
            save(s,'fresh62-done',done)
            print(s,'v62',int(done.sum()),n,round((len(ids)-n+int(done.sum()))/(time.monotonic()-start),2),'im/s',flush=True)
        for ii,(i,a) in enumerate(prefetch(s,[rows[j] for j in ids],prepare)):
            val=model(a).cpu().numpy()
            if not np.isfinite(val).all():raise ValueError('bad scores')
            arr[ids[i]]=val
            done[ids[i]]=True
            if (ii+1)%1000==0 or ii+1==100:checkpoint()
        assert done.all()
        checkpoint()
        audit=OUT/(s+'-audit62.csv')
        if audit.exists():
            by={r['filename']:i for i,r in enumerate(rows)}
            samples=list(csv.DictReader(audit.open()))
            scores=t.tensor(arr[[by[r['filename']] for r in samples]],device='cuda')
            direct=np.array([[int(r['fresh'+str(i)]) for i in range(1,6)] for r in samples])
            used=scores.topk(5).indices.cpu().numpy()
            print(s,'matching direct top1 and top5',int((direct[:,0]==used[:,0]).sum()),int((direct==used).all(1).sum()),len(direct),flush=True)
if __name__=='__main__':refresh(sys.argv[1:] or ['dev','test','valid'])
