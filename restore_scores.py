"""Fetch and reconstruct the exact NPY files in order. Standard library and GitHub CLI."""
import argparse,subprocess,hashlib,json,gzip,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent
spec=json.loads((root/'results/score-archive.json').read_text())
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(2**20):h.update(b)
    return h.hexdigest()
def valid(p,x):
    return p.is_file() and p.stat().st_size==x['size'] and digest(p)==x['sha256']
def simple(name):
    if Path(name).name!=name or '/' in name or '\\' in name:raise ValueError(name)
    return name
def download(x):
    name=simple(x['name']);p=a.parts/name
    if valid(p,x):return
    if a.offline:raise ValueError('Missing or corrupt asset: '+name)
    for _ in range(3):
        cmd=['gh','release','download',spec['release'],'--repo',spec['repository'],'--pattern',name,'--dir',str(a.parts),'--clobber']
        if subprocess.run(cmd).returncode==0 and valid(p,x):return
    raise ValueError('Download failed: '+name)
def unpack():
    parts=iter(spec['parts'])
    buffer=memoryview(b'')
    for item in spec['files']:
        output=a.dest/simple(item['name'])
        if output.exists() and not valid(output,item):raise ValueError('Refusing to overwrite '+str(output))
        need=item['size']
        tmp=output.with_name(output.name+'.restoring')
        with tmp.open('wb') as f:
            while need:
                if not buffer:
                    part=next(parts)
                    buffer=memoryview(gzip.decompress((a.parts/part['name']).read_bytes()))
                    if len(buffer)!=part['raw_size']:raise ValueError(part['name'])
                n=min(len(buffer),need)
                f.write(buffer[:n])
                buffer=buffer[n:];need-=n
        if not valid(tmp,item):raise ValueError(item['name'])
        if output.exists():tmp.unlink()
        else:tmp.replace(output)
        print('Verified',item['name'])
    if buffer or next(parts,None) is not None:raise ValueError('Unexpected trailing bytes')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parts',type=Path,default=root/'runtime/parts')
    parser.add_argument('--dest',type=Path,default=root/'imagenet/extension/evaluation')
    parser.add_argument('--offline',action='store_true')
    a=parser.parse_args()
    a.parts.mkdir(parents=True,exist_ok=True);a.dest.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(download,spec['parts']))
    unpack()
    print('Reconstructed',len(spec['files']),'files with matching SHA-256.')
