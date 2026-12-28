from pathlib import Path
import gzip,csv,hashlib,tarfile,io,json
from PIL import Image
import sys
p=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path('runtime').resolve()
refs={r['filename']:r for r in csv.DictReader(gzip.open(p/'bnn/imagenet/6.3/evaluation/valid.csv.gz','rt'))}
diff={}
with tarfile.open(p/'val.tar','r:') as f:
    for k,m in enumerate(f):
        b=f.extractfile(m).read()
        r=refs.pop(m.name)
        digest=hashlib.sha256(b).hexdigest()
        if digest!=r['sha256']:
            im=Image.open(io.BytesIO(b))
            rec={'published':r['sha256'],'official':digest,'size':len(b),'format':im.format,'mode':im.mode,'dimensions':im.size,'label':r['true_class']}
            diff[m.name]=rec
            print(m.name,rec,flush=True)
            if len(diff)<6:(p/m.name).write_bytes(b)
    print('checked',k+1,'missing',len(refs),'diff',len(diff),flush=True)
(p/'hash_diff.json').write_text(json.dumps(diff,indent=2))
