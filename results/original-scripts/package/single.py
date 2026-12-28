"""Audit the batching wrapper with the repository's single-RGB inference entry points."""
import argparse, csv, io, sys, time, json, random
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import torch
import numpy as np
from PIL import Image, ImageFile
from run_images import readmeta, inputs, check, sha, input_sha

def pred(row, prefix):
    return [int(row[prefix+str(j)]) for j in range(1,6)]

def run(root, splits):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    ImageFile.LOAD_TRUNCATED_IMAGES=True
    sys.path.insert(0,str((root/'bnn/imagenet').resolve()))
    import evaluate
    torch.hub.set_dir(str((root/'torch/hub').resolve()))
    names={'hl':'6.3','alexnet':'alexnet','resnet18':'resnet18'}
    models={k:evaluate.load(SimpleNamespace(model=v,weights=None),torch,np,Image) for k,v in names.items()}
    for split in splits:
        meta,target=readmeta(root,split)
        with (root/'runs'/f'{split}.csv').open(newline='') as f:
            batch={r['filename']:r for r in csv.DictReader(f)}
        check(batch.keys()==target.keys(),'incomplete batch output')
        ordered=sorted(target)
        random.Random(1701).shuffle(ordered)
        sample=set(ordered[:500])
        # In addition to the 500, re-run every disagreement on top-1 or top-5 correctness.
        extra=set()
        for k,r in batch.items():
            x=pred(r,'hl_')
            y=pred(meta[k],'pred')
            if x[0]!=y[0] or ((target[k] in x)!=(target[k] in y)):
                extra.add(k)
        needed=sample|extra
        print(split,'random',len(sample),'additional',len(extra-sample),flush=True)
        files={}
        for k,b in inputs(root,split,target,set(target)-needed):
            check(sha(b)==input_sha(k,meta[k]),k)
            files[k]=b
        check(files.keys()==needed,'missing image')
        def decode(k):
            with Image.open(io.BytesIO(files[k])) as im:
                return np.array(im.convert('RGB'))
        rows=[]
        for label,model in models.items():
            for k in ordered[:80]:
                model(decode(k))
            for k in ordered:
                if k not in sample and not (label=='hl' and k in extra): continue
                rgb=decode(k)
                torch.cuda.synchronize()
                start=time.perf_counter_ns()
                result=model(rgb)
                torch.cuda.synchronize()
                ns=time.perf_counter_ns()-start
                check(len(set(result))==5 and min(result)>=0 and max(result)<1000,k)
                rows.append([k,label,'random' if k in sample else 'diagnostic',*result,ns])
            print(split,label,'done',flush=True)
        dest=root/'runs'/f'{split}_single.csv'
        with dest.open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['filename','model','selection',*[f'single_{i}' for i in range(1,6)],'latency_ns'])
            w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--split',nargs='+',choices=['valid','v2'],default=['v2','valid'])
    a=p.parse_args()
    run(a.root,a.split)
