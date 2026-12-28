"""Offline scoring of this audit's CSVs. Python 3.10+, standard library only."""
from pathlib import Path
import argparse, csv, gzip, json, statistics, math, random, re
from collections import Counter

MODELS=('hl','alexnet','resnet18')

def check(test,msg):
    if not test: raise ValueError(msg)

def top(row,prefix):
    p=tuple(int(row[prefix+str(j)]) for j in range(1,6))
    check(len(set(p))==5 and 0<=min(p) and max(p)<1000,'Invalid top 5')
    return p

def pair(a,b):
    win=sum(x and not y for x,y in zip(a,b))
    lose=sum(y and not x for x,y in zip(a,b))
    n=len(a)
    return dict(both=sum(a)-win,only_first=win,only_second=lose,neither=n-sum(a)-lose,
                diff_pp=round(100*(win-lose)/n,5))

def split_report(base,split):
    n=50000 if split=='valid' else 10000
    reps=n//1000
    table={}
    with (base/'runs'/f'{split}.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            k=row['filename']
            check(k not in table and re.fullmatch('[0-9a-f]{64}',row['sha256']),k)
            table[k]=row
    keys=sorted(table)
    check(len(table)==n,'Incomplete run')
    if split=='valid':
        check(keys==[f'ILSVRC2012_val_{i:08}.JPEG' for i in range(1,n+1)],'Filenames')
    y=[int(table[k]['true_class']) for k in keys]
    check(Counter(y)==Counter({j:reps for j in range(1000)}),'Class counts')
    if split=='v2': check(all(int(k.split('/')[0])==i for k,i in zip(keys,y)),'Class folder')
    pred={m:[top(table[k],m+'_') for k in keys] for m in MODELS}
    archive=base/'bnn/imagenet/6.3/evaluation'/f'{split}.csv.gz'
    if not archive.exists(): archive=base/'reference'/f'{split}.csv.gz'
    changed={}
    with gzip.open(archive,'rt') as f:
        ref={}
        for row in csv.DictReader(f):
            k=row['filename']
            check(k not in ref and row['true_class']==table[k]['true_class'],k)
            if row['sha256']!=table[k]['sha256']:
                check(k=='ILSVRC2012_val_00019877.JPEG' and row['sha256']=='ac2d4ba96d9b7c5b9f28a5c116479e8288425ad240f02d8b2439a56102ab8c86'
                      and table[k]['sha256']=='75413aece0dc58bcd9d4b89f664ab04cee3ade28317d81aeace455029e0000ba',k)
                changed[k]={'local':table[k]['sha256'],'reference':row['sha256']}
            ref[k]=top(row,'pred')
    check(ref.keys()==table.keys(),'Archive coverage')
    pred['published']=[ref[k] for k in keys]
    report=dict(n=n,unique_sha256=len(set(table[k]['sha256'] for k in keys)),models={},paired={},classes={})
    report['different_sha256']=changed
    if changed:
        ix=[i for i,k in enumerate(keys) if k not in changed]
        report['same_bytes_only']={'n':len(ix),'hits':{m:sum(p[i][0]==y[i] for i in ix) for m,p in pred.items()}}
    for m,p in pred.items():
        a=sum(i==x[0] for i,x in zip(y,p))
        b=sum(i in x for i,x in zip(y,p))
        report['models'][m]=dict(top1=a,top5=b,top1_pct=round(a*100/n,5),top5_pct=round(b*100/n,5))
    if (base/'manifest.json').exists():
        overlaps=set(json.loads((base/'manifest.json').read_text())[split]['files'])
        check(overlaps<=table.keys(),'Unknown file in overlap list')
        report['overlap']={'files':len(overlaps),'distinct_hashes':len({table[k]['sha256'] for k in overlaps})}
        for part,keep in [('exclude_matches',False),('only_matches',True)]:
            ix=[i for i,k in enumerate(keys) if (k in overlaps)==keep]
            if not ix: continue
            results={'n':len(ix)}
            for m in MODELS:
                hits=sum(pred[m][i][0]==y[i] for i in ix)
                results[m]={'top1':hits,'top1_pct':round(hits*100/len(ix),5)}
            report['overlap'][part]=results
    for size in (1,5):
        hits={m:[i in x[:size] for i,x in zip(y,p)] for m,p in pred.items()}
        counts={m:Counter(i for i,v in zip(y,ok) if v) for m,ok in hits.items()}
        report['classes'][f'top{size}']=[[counts[m][j] for m in MODELS] for j in range(1000)]
        for m in ('alexnet','resnet18','published'):
            res=pair(hits['hl'],hits[m])
            diffs=[100*(counts['hl'][i]-counts[m][i])/reps for i in range(1000)]
            check(abs(statistics.mean(diffs)-res['diff_pp'])<1e-6,'Pairing mismatch')
            se=statistics.stdev(diffs)/math.sqrt(1000)
            res.update(class_wins=sum(v>0 for v in diffs),class_ties=diffs.count(0),
                       class_losses=sum(v<0 for v in diffs),
                       approx_class_ci95_pp=[round(res['diff_pp']+z*se,3) for z in (-1.96,1.96)])
            report['paired'][f'top{size}_hl_vs_{m}']=res
    report['published_agreement']={
        'same_first':sum(x[0]==z[0] for x,z in zip(pred['hl'],pred['published'])),
        'same_five_ordered':sum(x==z for x,z in zip(pred['hl'],pred['published'])),
        'same_five_set':sum(set(x)==set(z) for x,z in zip(pred['hl'],pred['published']))}
    test_path=base/'runs'/f'{split}_single.csv'
    if test_path.is_file():
        with test_path.open(newline='') as f: rows=list(csv.DictReader(f))
        ordered=keys.copy()
        random.Random(1701).shuffle(ordered)
        first=set(ordered[:500])
        diag={k for k,x,z,i in zip(keys,pred['hl'],pred['published'],y) if x[0]!=z[0] or (i in x)!=(i in z)}-first
        check(len(rows)==1500+len(diag),'Unexpected single audit count')
        report['single']={}
        for m in MODELS:
            for sel,which in [('random',first),('diagnostic',diag if m=='hl' else set())]:
                rows_m=[r for r in rows if r['model']==m and r['selection']==sel]
                check(len(rows_m)==len(which) and {r['filename'] for r in rows_m}==which,'Invalid single audit')
                if not which: continue
                first_eq=five_eq=hit1_eq=hit5_eq=pub1_eq=0
                top1_s=top1_b=0
                times=[]
                for row in rows_m:
                    k=row['filename']
                    z=top(row,'single_')
                    x=top(table[k],m+'_')
                    i=int(table[k]['true_class'])
                    first_eq+=x[0]==z[0]
                    five_eq+=x==z
                    hit1_eq+=(x[0]==i)==(z[0]==i)
                    hit5_eq+=(i in x)==(i in z)
                    pub1_eq+=ref[k][0]==z[0]
                    top1_s+=z[0]==i
                    top1_b+=x[0]==i
                    times.append(int(row['latency_ns'])/1e6)
                res=dict(n=len(rows_m),single_hits=top1_s,batch_hits=top1_b,same_first=first_eq,same_five_ordered=five_eq,
                         same_hit1=hit1_eq,same_hit5=hit5_eq)
                if m=='hl': res['same_first_as_published']=pub1_eq
                if sel=='random':
                    res.update(median_ms=round(statistics.median(times),3),
                               p95_ms=round(statistics.quantiles(times,n=100,method='inclusive')[94],3))
                report['single'][m+'_'+sel]=res
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--split',nargs='+',choices=['valid','v2'],default=['valid','v2'])
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    full={k:split_report(a.root,k) for k in a.split}
    if a.output: a.output.write_text(json.dumps(full,indent=2),encoding='utf-8')
    for report in full.values(): report.pop('classes')
    print(json.dumps(full,indent=2))
