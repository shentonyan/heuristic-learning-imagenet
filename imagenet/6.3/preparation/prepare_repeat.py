"""Create an isolated repeat folder from locally obtained data archives.
The program downloads pinned code, metadata, and parameters, never the ImageNet images.
"""
import argparse, hashlib, os, re, shutil, subprocess, tarfile, urllib.request
from pathlib import Path
from labels.recount import LABELS_URL, LABELS_SHA256
COMMIT="aac624e3ac3682996f44d6da2a541bda2cda7ade"
REPO="https://github.com/Trinkle23897/beating-neural-nets.git"
LFS="imagenet/6.3/model/data.pt,imagenet/6.3/preparation/final.npz,imagenet/6.3/preparation/train-files.npz,imagenet/6.3/training/observation.pt,imagenet/6.3/training/order.npy"
FILES={
    "alexnet-owt-7be5be79.pth":"7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
    "resnet18-f37072fd.pth":"f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
}
def verify(path,expected):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(4*1024*1024):
            h.update(chunk)
    if h.hexdigest()!=expected: raise ValueError(f"SHA256 mismatch: {path}")

def download(url,path,expected):
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        partial=path.with_suffix(path.suffix+".part")
        with urllib.request.urlopen(url,timeout=90) as response,partial.open("wb") as f:
            shutil.copyfileobj(response,f)
        verify(partial,expected)
        partial.replace(path)
    verify(path,expected)

def link_or_copy(src,dest,expected):
    verify(src,expected)
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        try:
            os.link(src,dest)
        except OSError:
            shutil.copyfile(src,dest)
    if not src.samefile(dest): verify(dest,expected)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val",type=Path,required=True,help="Original ILSVRC2012_img_val.tar")
    p.add_argument("--v2",type=Path,required=True,help="Original imagenetv2-matched-frequency.tar.gz")
    p.add_argument("--dest",type=Path,default=Path("fresh"))
    a=p.parse_args()
    dest=a.dest.resolve()
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'runs').exists(): raise ValueError('Choose a new destination without prior runs')
    link_or_copy(a.val.resolve(),dest/'val.tar','c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0')
    verify(a.v2,'f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c')
    folder=dest/'v2'
    if not (folder/'.ok').exists():
        n=0
        with tarfile.open(a.v2,"r:*") as tf:
            for e in tf:
                if e.isdir():continue
                if not e.isfile() or not re.fullmatch(r'imagenetv2-matched-frequency-format-val/[0-9]{1,3}/[0-9a-f]{40}\.jpeg',e.name):
                    raise ValueError(e.name)
                file=folder/e.name
                file.parent.mkdir(exist_ok=True,parents=True)
                if not file.exists():
                    with file.open('xb') as f: shutil.copyfileobj(tf.extractfile(e),f)
                n+=1
        if n!=10000: raise ValueError('Unexpected V2 count')
        (folder/'.ok').write_text('10000')
    env=dict(os.environ,GIT_LFS_SKIP_SMUDGE="1",GIT_TERMINAL_PROMPT="0")
    def git(*args):
        subprocess.run(["git",*args],cwd=dest,env=env,check=True)
    if not (dest/'bnn').exists():
        git("clone","-c","core.autocrlf=false","--filter=blob:none","--no-checkout","--sparse",REPO,"bnn")
    git("-C","bnn","sparse-checkout","set","imagenet")
    git("-C","bnn","checkout","--detach",COMMIT)
    env.pop('GIT_LFS_SKIP_SMUDGE')
    git("-C","bnn","lfs","pull","-I",LFS)
    download(LABELS_URL,dest/'labels/tf-val.txt',LABELS_SHA256)
    for name,digest in FILES.items():
        path=dest/'weights'/name
        download('https://download.pytorch.org/models/'+name,path,digest)
        link_or_copy(path,dest/'torch/hub/checkpoints'/name,digest)
    print("Ready",dest)
if __name__=="__main__": main()

