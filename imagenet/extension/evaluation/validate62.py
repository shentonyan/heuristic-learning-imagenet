"""Audit cached 6.2 predictions against fresh inference from image pixels."""
from dataflow import *
from evaldev import archived62
import importlib.util,torch as t,time,json
t.set_grad_enabled(False)
t.set_num_threads(1)
def aux():
    d=ROOT/'bnn/imagenet/6.2/model'
    spec=importlib.util.spec_from_file_location('auxiliary_62',d/'model.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load(d)
if __name__=='__main__':
    st=time.monotonic()
    mod=aux()
    print('6.2 loaded',mod.resident_bytes,flush=True)
    for s,count in [('dev',100),('test',100),('valid',100)]:
        rows=records(s)[:count]
        p=archived62(s)
        r=[]
        for i,x in prefetch(s,rows,lambda im:np.array(im)):
            ids=mod(x)
            r.append([rows[i]['filename'],*ids,*p[i],int(ids[0]==p[i,0]),int(list(ids)==list(p[i]))])
            if len(r)%25==0:print(s,'audited',len(r),round(time.monotonic()-st,2),flush=True)
        print(s,len(r),sum(j[-2] for j in r),sum(j[-1] for j in r),flush=True)
        with (OUT/(s+'-audit62.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['filename']+['fresh'+str(j) for j in range(1,6)]+['cached'+str(j) for j in range(1,6)]+['same_first','same_order']); w.writerows(r)

