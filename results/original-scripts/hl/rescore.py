"""Independent scoring from the included CSVs. Requires only Python 3 + NumPy."""
from pathlib import Path
import numpy as np
import os,sys,csv,json
OUT=Path(os.getenv('HL_CACHE',Path(__file__).resolve().parent/'cache'))
def read(s):
    with (OUT/(s+'-predictions.csv')).open(newline='') as f:
        r=csv.reader(f)
        fields=next(r)
        methods=[k[:-2] for k in fields[4::5]]
        assert fields[4:]==[m+'_'+str(j) for m in methods for j in range(1,6)]
        ids=[];items=[];raw=[]
        for a,b,*z in r:
            ids.append(a);items.append(b);raw.append(np.array(z,dtype=np.int16))
    assert len(ids)==len(set(ids))==dict(valid=50000,test=8000,dev=2000)[s]
    arr=np.asarray(raw)
    y=arr[:,0]
    assert (np.bincount(y,minlength=1000)==len(y)//1000).all()
    p=arr[:,2:].reshape(len(arr),len(methods),5)
    assert p.min()>=0 and p.max()<1000 and (np.diff(np.sort(p,axis=-1),axis=-1)>0).all()
    return y,arr[:,1].astype(bool),dict(zip(methods,p.transpose(1,0,2))),items
def paired(a,b,y,ci=True):
    win=int((a&~b).sum());loss=int((b&~a).sum())
    out=dict(gained=win,lost=loss,net=win-loss,both_right=int((a&b).sum()),both_wrong=int((~a&~b).sum()),pp=100*(win-loss)/len(a))
    if ci:
        den=np.bincount(y)
        assert len(den)==1000 and den.min()==den.max()
        per=np.bincount(y,weights=a.astype(float)-b)/den*100
        rng=np.random.default_rng(1701)
        boot=np.concatenate([per[rng.integers(1000,size=(250,1000))].mean(1) for _ in range(40)])
        out.update(ci95_pp=np.quantile(boot,[.025,.975]).tolist(),classes_better=int((per>0).sum()),classes_worse=int((per<0).sum()))
    return out
def score(s):
    y,overlap,p,items=read(s)
    n=len(y)
    hits={m:((k[:,0]==y),(k==y[:,None]).any(1)) for m,k in p.items()}
    result={'split':s,'n':n,'unique_sha256':len(set(items)),'overlap':int(overlap.sum())}
    result['accuracy']={}
    for m,(a,b) in hits.items():
        result['accuracy'][m]=dict(n1=int(a.sum()),n5=int(b.sum()),top1=100*int(a.sum())/n,top5=100*int(b.sum())/n)
        print(s,m,int(a.sum()),round(100*a.mean(),4),round(100*b.mean(),4))
    comparisons=[('independent','original63'),('independent','resnet18'),('independent','base62'),('independent','views_both'),
                 ('views_both','original63'),('base62','original63'),('dense','original63'),('dense','resnet18'),('dense','independent'),
                 ('rank_prior_independent','rank_prior_resnet18'),('balanced_ipf','independent'),('balanced_ipf','resnet18'),
                 ('dense_balanced_ipf','resnet18'),('independent','independent_archive')]
    result['paired']={}
    for a,b in comparisons:
        r=paired(hits[a][0],hits[b][0],y)
        r['top5']=paired(hits[a][1],hits[b][1],y,False)
        result['paired'][a+'__'+b]=r
    short={}
    for a,b in [('archive62','fresh62'),('independent_archive','independent')]:
        same=p[a]==p[b]
        short[a+'__'+b]=dict(top1=int(same[:,0].sum()),top5_ordered=int(same.all(1).sum()))
    result['matching']=short
    result['overlap_excluded']={'n':int((~overlap).sum()),'hits':{k:int(a[~overlap].sum()) for k,(a,_) in hits.items()}}
    result['complementarity']={}
    for arm in ('independent','dense','views_both','original63'):
        a,b=hits[arm]
        c=hits['resnet18'][0]
        gap=(~a)&c
        result['complementarity'][arm]=dict(cnn_only=int(gap.sum()),truth_in_2_to_5=int((gap&b).sum()),missing_top5=int((gap&~b).sum()))
    a,b,c=hits['original63'][0],hits['fresh62'][0],hits['resnet18'][0]
    result['oracle']={'neither':int((~a&~b).sum()),'both':int((a&b).sum()),'only63':int((a&~b).sum()),
        'only62':int((b&~a).sum()),'ideal_top1':100*int((a|b).sum())/n,
        'minimum_correct_choices_for_win':int(c.sum()-(a&b).sum()+1),'informative_disagreements':int((a^b).sum())}
    result['minimum_net_additional_for_win']={m:int(c.sum()-h[0].sum()+1) for m,h in hits.items()}
    (OUT/(s+'-summary.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
    for m in ('original63','resnet18'):print('independent vs',m,result['paired']['independent__'+m])
    return set(items)
if __name__=='__main__':
    rows={s:score(s) for s in sys.argv[1:] or ['dev','test','valid']}
    if 'dev' in rows and 'test' in rows:
        print('exact byte overlap dev and test',len(rows['dev']&rows['test']))
