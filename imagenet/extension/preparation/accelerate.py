"""CUDA graph replay for equal-shape crops. Captures only matrix and elementwise ops."""
import torch as t
from extract import compute, M
class GraphBatch:
    def __init__(self,m,heads,ws,fn,batch=6):
        self.m,self.heads,self.ws,self.fn=m,heads,ws,fn
        self.n=batch
        self.graphs={}
        self.pool=t.cuda.graph_pool_handle()
        self.stream=t.cuda.Stream()
    def standard(self,x):
        u=M.observe(x,self.m.cfg,self.m.d,self.m.axes,self.fn)
        return compute(u,self.heads,self.ws,'float')
    @t.inference_mode()
    def __call__(self,x):
        if len(x)!=self.n: return self.standard(x)
        k=tuple(x.shape)
        if k not in self.graphs:
            cur=t.cuda.current_stream()
            a=x.clone()
            self.stream.wait_stream(cur)
            with t.cuda.stream(self.stream):
                for _ in range(3): check=self.standard(a)
            cur.wait_stream(self.stream)
            t.cuda.synchronize()
            t.cuda.empty_cache()
            graph=t.cuda.CUDAGraph()
            with t.cuda.graph(graph,pool=self.pool,stream=self.stream):
                out=self.standard(a)
            graph.replay()
            if (check-out).abs().max().item()>1.e-5: raise ValueError("CUDA graph mismatch")
            self.graphs[k]=(a,graph,out)
            print('Captured',k,'allocated and reserved GB',round(t.cuda.memory_allocated()/1e9,2),round(t.cuda.memory_reserved()/1e9,2),flush=True)
        a,g,v=self.graphs[k]
        a.copy_(x)
        g.replay()
        return v.clone()
if __name__=='__main__':
    import time
    from extract import load_heads
    import posterior
    m,h=load_heads()
    w=[M.expand(p) for p in h]
    graph=GraphBatch(m,h,w,posterior.weights)
    for shape in [(480,640),(480,720),(480,480),(480,640)]:
        x=t.randint(0,256,(6,*shape,3),dtype=t.uint8,device='cuda')
        v=graph(x)
        print(shape,'maxdiff',(v-graph.standard(x)).abs().max().item())
        t.cuda.synchronize();st=time.monotonic()
        for k in range(25): graph(x)
        t.cuda.synchronize();print('fps',150/(time.monotonic()-st),t.cuda.memory_reserved()/1e9,flush=True)

