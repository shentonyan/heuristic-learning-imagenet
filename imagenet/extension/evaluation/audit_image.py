"""Direct end-to-end check. No input from results is used for inference."""
from dataflow import *
import json,time
def audit(s,count,predict,dense=False):
    rows=records(s)[:count]
    if s=='valid':
        target=next(r for r in records('valid') if r['filename']=='ILSVRC2012_val_00019877.JPEG')
        if target not in rows:rows.append(target)
    direct=[]
    for i,x in prefetch(s,rows,lambda im:np.array(im)):
        st=time.perf_counter()
        fresh=predict(x)
        elapsed=time.perf_counter()-st
        direct.append([rows[i]['filename'],*fresh,round(elapsed*1000,3)])
        if len(direct)%25==0:print(s,'images',len(direct),flush=True)
    assert len(direct)==len(rows)
    with (OUT/(s+('-direct-dense.csv' if dense else '-direct.csv'))).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['filename']+['class'+str(j) for j in range(1,6)]+['elapsed_ms'])
        w.writerows(direct)
def check(s,dense=False):
    method='dense' if dense else 'independent'
    with (OUT/(s+'-predictions.csv')).open() as f:
        pred={r['filename']:[int(r[method+'_'+str(j)]) for j in range(1,6)] for r in csv.DictReader(f)}
    with (OUT/(s+('-direct-dense.csv' if dense else '-direct.csv'))).open() as f:
        rows=list(csv.DictReader(f))
    matched=np.array([[int(r['class'+str(j)]) for j in range(1,6)]==pred[r['filename']] for r in rows])
    same=sum(int(r['class1'])==pred[r['filename']][0] for r in rows)
    print(method,s,'direct vs optimized',same,int(matched.sum()),'out of',len(rows),flush=True)
if __name__=='__main__':
    dense='--dense' in sys.argv
    if '--check' in sys.argv:
        for s in ('dev','test','valid'):check(s,dense)
    else:
        from classify import Classifier
        predict=Classifier(dense=dense)
        for s in ('dev','test','valid'):audit(s,100,predict,dense)
