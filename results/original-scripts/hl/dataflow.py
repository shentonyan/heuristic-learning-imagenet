"""Build stratified splits and verify original JPEG bytes. No class ids passed to classifier."""
from pathlib import Path
import sys,os,io,hashlib,csv,tarfile
import numpy as np
from PIL import Image, ImageFile
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(os.getenv('HL_ROOT',Path(__file__).resolve().parent.parent))
OUT=Path(os.getenv('HL_CACHE',ROOT/'hl/cache'))
OUT.mkdir(exist_ok=True,parents=True)
ImageFile.LOAD_TRUNCATED_IMAGES=True
def key(row):
    return hashlib.sha256(('hl-split-1:'+row['sha256']).encode()).digest()
def records(s):
    if s not in ['dev','test','valid','probe','rest']:raise ValueError(s)
    isval=s in ('valid','probe','rest')
    with (ROOT/'runs'/('valid.csv' if isval else 'v2.csv')).open(newline='') as f:
        data=list(csv.DictReader(f))
    by=defaultdict(list)
    for r in data:by[int(r['true_class'])].append(r)
    assert len(by)==1000 and all(len(v)==(50 if isval else 10) for v in by.values())
    pieces={'dev':slice(0,2),'test':slice(2,None),'valid':slice(None),'probe':slice(0,10),'rest':slice(10,None)}
    return sorted([r for v in by.values() for r in sorted(v,key=key)[pieces[s]]],key=key)
def stream(s,rows):
    if s in ('dev','test'):
        base=ROOT/'v2/imagenetv2-matched-frequency-format-val'
        for i,r in enumerate(rows):yield i,(base/r['filename']).read_bytes()
    else:
        idx={r['filename']:i for i,r in enumerate(rows)}
        with tarfile.open(ROOT/'val.tar','r:') as tar:
            for m in tar:
                if m.name in idx:yield idx[m.name],tar.extractfile(m).read()
def prefetch(s,rows,fn):
    def read(i,b):
        if hashlib.sha256(b).hexdigest()!=rows[i]['sha256']:raise ValueError(i)
        with Image.open(io.BytesIO(b)) as im:
            return i,fn(im.convert('RGB'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        q=deque()
        for i,b in stream(s,rows):
            q.append(pool.submit(read,i,b))
            if len(q)>=48:yield q.popleft().result()
        while q:yield q.popleft().result()
def save(s,tag,arr):
    file=OUT/(s+'-'+tag+'.npy')
    tmp=file.with_suffix('.part')
    with tmp.open('wb') as f:np.save(f,arr,allow_pickle=False)
    tmp.replace(file)
def get(s,tag):
    return np.load(OUT/(s+'-'+tag+'.npy'),allow_pickle=False,mmap_mode='r')

