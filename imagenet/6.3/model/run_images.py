"""Run Weng's ImageNet 6.3 policy and TorchVision V1 baselines on matching RGB bytes."""
import argparse, csv, gzip, hashlib, io, sys, tarfile, time, json
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import PIL
from PIL import Image, ImageFile
import torch as t
import torchvision as tv

def check(ok, why):
    if not ok: raise ValueError(why)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def input_sha(k, row):
    if k=='ILSVRC2012_val_00019877.JPEG':
        check(row['sha256']=='ac2d4ba96d9b7c5b9f28a5c116479e8288425ad240f02d8b2439a56102ab8c86','Unexpected reference version')
        # Original CMYK JPEG from the validation tar verified against TorchVision's checksum.
        return '75413aece0dc58bcd9d4b89f664ab04cee3ade28317d81aeace455029e0000ba'
    return row['sha256']

def setup(root):
    t.set_num_threads(1)
    t.manual_seed(0)
    t.set_grad_enabled(False)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    folder = root/'bnn/imagenet/6.3/model'
    check(sha((folder/'data.pt').read_bytes())=='a4464d7572c30c4390dc0676ef354e207d60446f52ada644ebe590c4a21ff001','6.3 weight file')
    sys.path.insert(0, str(folder.resolve()))
    global M
    import model as M
    return M.load(folder)

def readmeta(root, split):
    with gzip.open(root/f'bnn/imagenet/6.3/evaluation/{split}.csv.gz','rt') as f:
        meta = {r['filename']:r for r in csv.DictReader(f)}
    if split=='valid':
        data=(root/'labels/tf-val.txt').read_bytes()
        check(sha(data)=='313fc3f23c864dde9183c9a368809065765dd1b657a6904fded44e3e46d34604','labels')
        lines=data.decode().splitlines()
        codes={w:i for i,w in enumerate(sorted(set(lines)))}
        target={f'ILSVRC2012_val_{i:08}.JPEG':codes[w] for i,w in enumerate(lines,1)}
    else:
        target={p.parent.name+'/'+p.name:int(p.parent.name) for p in (root/'v2/imagenetv2-matched-frequency-format-val').glob('*/*.jpeg')}
    check(len(target)==(50000 if split=='valid' else 10000) and target.keys()==meta.keys(),'file list mismatch')
    for k,r in meta.items():
        check(target[k]==int(r['true_class']),k)
    return meta,target

def inputs(root,split,target,skip):
    if split=='v2':
        base=root/'v2/imagenetv2-matched-frequency-format-val'
        for name in sorted(target):
            if name not in skip: yield name,(base/name).read_bytes()
    else:
        with tarfile.open(root/'val.tar','r:') as tf:
            for member in tf:
                if member.isfile() and member.name not in skip:
                    yield member.name,tf.extractfile(member).read()

def prefetch(source,fn):
    with ThreadPoolExecutor(max_workers=4) as pool:
        q=deque()
        for k,b in source:
            q.append(pool.submit(fn,k,b))
            if len(q)>=64: yield q.popleft().result()
        while q: yield q.popleft().result()

def networks(root):
    nets=[]
    for builder,wt,digest in (
        (tv.models.alexnet,tv.models.AlexNet_Weights.IMAGENET1K_V1,'7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02'),
        (tv.models.resnet18,tv.models.ResNet18_Weights.IMAGENET1K_V1,'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec')):
        path=root/'weights'/wt.url.split('/')[-1]
        if not path.is_file():
            path.parent.mkdir(exist_ok=True)
            t.hub.download_url_to_file(wt.url,str(path),hash_prefix=digest)
        check(sha(path.read_bytes())==digest,str(path))
        net=builder(weights=None)
        net.load_state_dict(t.load(path,weights_only=True,map_location='cpu'))
        nets.append(net.eval().cuda().to(memory_format=t.channels_last))
    tr=tv.models.AlexNet_Weights.IMAGENET1K_V1.transforms()
    check(repr(tr)==repr(tv.models.ResNet18_Weights.IMAGENET1K_V1.transforms()),'transforms')
    return nets,tr

@t.inference_mode()
def run(args):
    root=args.root
    m=setup(root)
    nets,tr=networks(root)
    w=M.expand(m.par)
    env=dict(python=sys.version,torch=t.__version__,cuda=t.version.cuda,gpu=t.cuda.get_device_name(),torchvision=tv.__version__,numpy=np.__version__,pillow=PIL.__version__,batch=args.batch,transform=repr(tr))
    print(env,flush=True)
    out=root/'runs'
    out.mkdir(exist_ok=True)
    (out/'env.json').write_text(json.dumps(env,indent=2))
    for split in args.split:
        if split=='valid':
            while (root/'val.tar').stat().st_size<6744924160:
                print('Waiting for complete val.tar',flush=True)
                time.sleep(10)
        meta,target=readmeta(root,split)
        path=out/(split+'.csv')
        seen=set()
        if path.exists():
            with path.open(newline='') as f:
                for r in csv.DictReader(f):
                    check(r['filename'] not in seen and r['resnet18_5'] is not None,'resume')
                    seen.add(r['filename'])
        def decode(k,b):
            check(sha(b)==input_sha(k,meta[k]),'SHA256 '+k)
            with Image.open(io.BytesIO(b)) as raw:
                im=raw.convert('RGB')
                return k,M.rectangle(im,m.cfg['sizes'][0]),tr(im)
        start=time.monotonic()
        offset=len(seen)
        last=offset//500
        buckets=defaultdict(list)
        ready=[]
        with path.open('a',newline='') as f:
            writer=csv.writer(f)
            if not offset: writer.writerow(['filename','true_class','sha256']+[f'{name}_{i}' for name in ('hl','alexnet','resnet18') for i in range(1,6)])
            def flush():
                nonlocal last
                if not ready: return
                batch=t.stack([z[1] for z in ready]).cuda().contiguous(memory_format=t.channels_last)
                preds=[net(batch).topk(5).indices for net in nets]
                scores=t.cat([t.cat([z[2] for z in ready]),*preds],dim=1).tolist()
                for (k,_,_),s in zip(ready,scores):
                    check(k not in seen,k)
                    seen.add(k)
                    writer.writerow([k,target[k],input_sha(k,meta[k]),*s])
                ready.clear()
                f.flush()
                if len(seen)//500>last or len(seen)==len(meta):
                    last=len(seen)//500
                    dt=time.monotonic()-start
                    print(split,len(seen),round(dt,1),'s',round((len(seen)-offset)/dt,2),'images/s',round(t.cuda.max_memory_allocated()/2**30,2),'GiB',flush=True)
            def emit(items):
                x=t.from_numpy(np.stack([v[1] for v in items])).cuda()
                u=M.observe(x,m.cfg,m.d,m.axes)
                q=M.unit(M.code(u).float()-m.par['center']).half()
                raw=t.mm(q,w.T,out_dtype=t.float32)*m.par['gain']
                score=M.rank(raw,m.par,m.cfg)
                check(score.isfinite().all().item(),'nonfinite discriminant')
                indices=score.topk(5).indices
                ready.extend((k,ten,indices[j:j+1]) for j,(k,_,ten) in enumerate(items))
                items.clear()
                if len(ready)>=32: flush()
            for item in prefetch(inputs(root,split,target,seen.copy()),decode):
                items=buckets[item[1].shape]
                items.append(item)
                if len(items)==args.batch: emit(items)
            for items in buckets.values():
                if items: emit(items)
            flush()
            check(seen==meta.keys(),'incomplete')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--split',nargs='+',choices=['valid','v2'],default=['v2','valid'])
    run(p.parse_args())
