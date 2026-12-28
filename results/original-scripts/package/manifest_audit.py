"""Check shared model components and exact JPEG overlap using released training metadata."""
import json, csv, gzip, hashlib, argparse
from pathlib import Path
import numpy as np
import torch

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
root=parser.parse_args().root
version=root/'bnn/imagenet/6.3'
prep=version/'preparation'
train=version/'training'
def check(ok,why):
    if not ok: raise ValueError(why)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
origin=json.loads((prep/'origin.json').read_bytes())
for filename,key in [('train-files.npz','filename_and_digest_export_sha256'),('final.npz','full_index_sha256')]:
    check(sha(prep/filename)==origin[key],filename)
with np.load(prep/'train-files.npz',allow_pickle=False) as f:
    names,hashes=f['filename'],f['sha256']
with np.load(prep/'final.npz',allow_pickle=False) as f:
    y,fit,dev,extra=[f[k] for k in ('y','fit','dev','extra')]
order=np.load(train/'order.npy',allow_pickle=False)
check(np.array_equal(np.sort(order[:16000]),np.sort(dev)) and
      np.array_equal(np.sort(order[16000:]),np.sort(fit)),'development assignment')
check(len(names)==len(y)==len(hashes)==1281167 and
      np.array_equal(np.sort(np.r_[order,extra]),np.arange(len(y))),'training assignment')
with (version/'evaluation/classes.csv').open() as f:
    wnids={int(r['class_id']):r['wnid'].encode() for r in csv.DictReader(f)}
check(all(name[:9]==wnids[int(c)] for name,c in zip(names,y)),'training class mismatch')
cfg,d,par=torch.load(version/'model/data.pt',map_location='cpu',weights_only=True)
base,fixed=torch.load(train/'observation.pt',map_location='cpu',weights_only=True)
check(all(cfg[k]==v for k,v in base.items()),'dictionary configuration')
check(d.keys()==fixed.keys() and all(torch.equal(x,fixed[k]) and x.dtype==fixed[k].dtype for k,x in d.items()),'dictionary')
torch.set_num_threads(1)
dim=d['mu'].shape[0]*(1+2*d['mu'].shape[1])
check(dim==par['center'].numel()==239072,'descriptor dimensions')
check(par['other'].shape==(1000,512) and not torch.any(par['other']==torch.arange(1000)[:,None]),'reranking')
report=dict(n=len(y),classes=len(set(y.tolist())),fit=len(fit),dev=len(dev),extra=len(extra),disjoint_partitions=True,
            training_filename_labels_match=True,dictionary_tensors_identical=len(d),dim=dim,
            config=cfg,params_bytes=(version/'model/data.pt').stat().st_size,
            model_sha256=sha(version/'model/data.pt'),frozen_dictionary_sha256=sha(train/'observation.pt'),
            persian_cat_other_class_ids=par['other'][283,:5].tolist(),manifests=origin)
lookup={}
for split in ('valid','v2'):
    with gzip.open(version/f'evaluation/{split}.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            digest=row['sha256']
            if row['filename']=='ILSVRC2012_val_00019877.JPEG':
                digest='75413aece0dc58bcd9d4b89f664ab04cee3ade28317d81aeace455029e0000ba'
            lookup.setdefault(bytes.fromhex(digest),[]).append((split,row['filename'],int(row['true_class'])))
rows=[]
for i,h in enumerate(hashes):
    if targets:=lookup.get(h.tobytes()):
        for split,file,label in targets:
            rows.append((split,file,label,names[i].decode('ascii'),int(y[i])))
for s in ('valid','v2'):
    part={r[1] for r in rows if r[0]==s}
    same={r[1] for r in rows if r[0]==s and r[2]==r[4]}
    report[s]={'exact_training_overlap':len(part),'including_same_label':len(same),'files':sorted(part)}
(root/'manifest.json').write_text(json.dumps(report,indent=2))
for s in ('valid','v2'): report[s].pop('files')
print(json.dumps(report,indent=2))
