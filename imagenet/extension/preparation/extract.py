"""Extract independent per-image scores from the fixed 6.3 Fisher statistics."""
from dataflow import *
import argparse, time, json, math
import torch as t
base=ROOT/'bnn/imagenet/6.3'
sys.path[:0]=[str(base/'model'),str(base/'training/start'),str(base.parent/'6.2/model')]
import model as M
from views import salient_position
t.set_num_threads(1)
t.set_grad_enabled(False)
t.manual_seed(0)
def load_heads():
    m=M.load(base/'model')
    alt=base/'training/choice/data.pt'
    assert hashlib.sha256(alt.read_bytes()).hexdigest()=='286d4ced0b5c6e146535dc7565384b6bf6a1a500706a95cf53963fcfff3df068'
    assert hashlib.sha256((base/'model/data.pt').read_bytes()).hexdigest()=='a4464d7572c30c4390dc0676ef354e207d60446f52ada644ebe590c4a21ff001'
    c,d,par=t.load(alt,map_location='cuda',weights_only=True)
    assert c==m.cfg and d.keys()==m.d.keys() and all(t.equal(d[k],x) for k,x in m.d.items())
    return m,[m.par,par]
def prepare_view(im,view):
    if view=='base':return M.rectangle(im,480)
    if view.startswith('center'):return M.rectangle(im,480,float(view[6:])/100)
    if view.startswith('sal'):
        zoom=float(view[3:])/100
        px,py=salient_position(im,zoom)
        w,h=im.size
        x,y=round((1-zoom)*w*px),round((1-zoom)*h*py)
        return M.rectangle(im.crop((x,y,x+round(w*zoom),y+round(h*zoom))),480)
    if view=='square':
        w,h=im.size;u=min(w,h);x=(w-u)/2;y=(h-u)/2
        return np.asarray(im.resize((480,480),Image.Resampling.BILINEAR,box=(x,y,x+u,y+u)))
    if view=='full':
        w,h=im.size
        return np.asarray(im.resize((480,480),Image.Resampling.BILINEAR))
    raise ValueError(view)
def transform(u,mode):
    if mode=='int8':return M.code(u).float()
    if mode in ['up','down','powr','powl']:
        x=u.view(len(u),992,241)
        if mode in ['up','down']:
            x=x*x.norm(dim=-1,keepdim=True).clamp_min(1e-7).pow(.25 if mode=='up' else -.25)
        else:
            n=x.norm(dim=-1,keepdim=True).clamp_min(1e-7)
            y=x.sign()*x.abs().pow(1.2 if mode=='powr' else .8)
            x=y*n/y.norm(dim=-1,keepdim=True).clamp_min(1e-7)
        u=M.unit(x.flatten(1))
    x=u*(16*math.sqrt(u.size(1)))
    return x if mode=='unclip' else x.clamp_(-127,127)
def compute(u,heads,ws,mode):
    x=transform(u,mode)
    z=[]
    for par,w in zip(heads,ws):
        q=M.unit(x-par['center']).half()
        raw=t.mm(q,w.T,out_dtype=t.float32)*par['gain']
        z.append(raw)
    return t.stack(z,dim=1)
@t.inference_mode()
def run(a):
    m,heads=load_heads()
    ws=[M.expand(h) for h in heads]
    if a.eager:fn=M.weights
    else:
        from posterior import weights as fn
    graph=None
    if a.graph:
        from accelerate import GraphBatch
        if a.modes!=['float']: raise ValueError('Graph run supports float only')
        graph=GraphBatch(m,heads,ws,fn,a.batch)
        graph(t.zeros((a.batch,480,720,3),device='cuda',dtype=t.uint8))
    print('Fisher',m.cfg,'GPU',t.cuda.get_device_name(),'batch',a.batch,flush=True)
    for split in a.split:
        rows=records(split)
        n=len(rows)
        for view in a.views:
            modes=a.modes if view=='base' else a.modes[:1]
            arrays={}
            donefile=OUT/(split+'-'+view+'-done.npy')
            for mode in modes:
                path=OUT/(split+'-'+view+'-'+mode+'.npy')
                if path.exists():
                    arr=np.lib.format.open_memmap(path,mode='r+')
                    assert arr.shape==(n,2,1000)
                else:
                    if donefile.exists():raise ValueError('Use fresh caches for new modes')
                    arr=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(n,2,1000))
                arrays[mode]=arr
            done=np.load(donefile) if donefile.exists() else np.zeros(n,bool)
            if done.all():continue
            ids=np.flatnonzero(~done)
            buckets=defaultdict(list)
            start=time.monotonic()
            def checkpoint():
                for arr in arrays.values():arr.flush()
                save(split,view+'-done',done)
                count=len(ids)-n+int(done.sum())
                print(split,view,int(done.sum()),n,round(count/(time.monotonic()-start),1),'im/s',round(t.cuda.max_memory_allocated()/1e9,2),'GB',flush=True)
            def emit(batch):
                idx=[ids[k] for k,_ in batch]
                rgb=t.from_numpy(np.stack([x for _,x in batch])).cuda()
                if graph is not None:
                    out=graph(rgb).unsqueeze(0).cpu().numpy()
                else:
                    u=M.observe(rgb,m.cfg,m.d,m.axes,fn)
                    out=t.stack([compute(u,heads,ws,mode) for mode in modes]).cpu().numpy()
                if not np.isfinite(out).all():raise ValueError('nonfinite scores')
                for mode,data in zip(modes,out):arrays[mode][idx]=data
                prev=done.sum()
                done[idx]=True
                if done.sum()//1000>prev//1000:checkpoint()
                batch.clear()
            for i,x in prefetch(split,[rows[j] for j in ids],lambda im:prepare_view(im,view)):
                b=buckets[x.shape]
                b.append((i,x))
                if len(b)>=a.batch:emit(b)
            for b in buckets.values():
                if b:emit(b)
            assert done.all()
            checkpoint()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split',nargs='+',default=['dev'])
    p.add_argument('--views',nargs='+',default=['base','sal72','center86'])
    p.add_argument('--modes',nargs='+',default=['float'])
    p.add_argument('--batch',type=int,default=6)
    p.add_argument('--eager',action='store_true')
    p.add_argument('--graph',action='store_true')
    run(p.parse_args())

