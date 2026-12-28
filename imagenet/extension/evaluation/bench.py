import torch as t,sys, time
from pathlib import Path
t.set_num_threads(1);t.set_grad_enabled(False)
p=Path("runtime/bnn/imagenet/6.3")
sys.path[:0]=[str(p/"model"),str(p/"training/start")]
import model as M, posterior as P
m=M.load(p/"model")
x=t.randint(0,255,(4,480,640,3),dtype=t.uint8,device='cuda')
u=M.observe(x,m.cfg,m.d,m.axes,P.weights)
print('triton loaded',u.shape,flush=True)
if (p/'training/choice/data.pt').stat().st_size>60000000:
 c,d,h=t.load(p/'training/choice/data.pt',weights_only=True,map_location='cuda')
 print('choice',c,all(t.equal(d[k],v) for k,v in m.d.items()))
for b in (4,6):
 z=x[:1].expand(b,-1,-1,-1).contiguous()
 t.cuda.reset_peak_memory_stats()
 for j in range(5): a=M.observe(z,m.cfg,m.d,m.axes,P.weights)
 t.cuda.synchronize();st=time.monotonic()
 for j in range(20): a=M.observe(z,m.cfg,m.d,m.axes,P.weights)
 t.cuda.synchronize();print('B',b,'FPS',20*b/(time.monotonic()-st),'memGB',t.cuda.max_memory_allocated()/1e9,flush=True)
