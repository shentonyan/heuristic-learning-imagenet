import sys,numpy as np, torch as t,time,glob
from PIL import Image
sys.path.insert(0,'runtime/bnn/imagenet/6.3/model')
import model as M
t.set_num_threads(1)
t.set_grad_enabled(False)
m=M.load('runtime/bnn/imagenet/6.3/model')
print(m.cfg)
f=glob.glob('runtime/v2/*val/0/*.jpeg')[0]
print(f)
p=np.array(Image.open(f).convert('RGB'))
print(m(p))
def bench(fn,n):
    for _ in range(3): a=fn()
    t.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(n): a=fn()
    t.cuda.synchronize()
    print((time.perf_counter()-start)/n,'peak GiB', t.cuda.max_memory_allocated()/2**30,'out',a)
bench(lambda:m(p),24)
w=M.expand(m.par)
for b in [1,2,4]:
    x=t.from_numpy(M.rectangle(Image.fromarray(p),480).copy()).cuda().unsqueeze(0).repeat(b,1,1,1)
    @t.inference_mode()
    def test():
        u=M.observe(x,m.cfg,m.d,m.axes)
        q=M.unit(M.code(u).float()-m.par['center']).half()
        scores=M.rank(t.mm(q,w.T,out_dtype=t.float32)*m.par['gain'],m.par,m.cfg)
        return scores.topk(5).indices.tolist()[0]
    bench(test,12)
