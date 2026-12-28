"""Create an isolated repeat folder from locally obtained data archives.
The program downloads pinned code, metadata, and parameters, never the ImageNet images.
"""
import argparse, hashlib, os, re, shutil, subprocess, tarfile, urllib.request
from pathlib import Path

COMMIT="aac624e3ac3682996f44d6da2a541bda2cda7ade"
REPO="https://github.com/Trinkle23897/beating-neural-nets.git"
LFS="imagenet/6.3/model/data.pt,imagenet/6.3/training/choice/data.pt,imagenet/6.2/model/*.npz,imagenet/6.2/evaluation/*.csv.gz"
def verify(path,expected):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(4*1024*1024):
            h.update(chunk)
    if h.hexdigest()!=expected: raise ValueError(f"SHA256 mismatch: {path}")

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
    p.add_argument("--val",type=Path,help="Original ILSVRC2012_img_val.tar")
    p.add_argument("--v2",type=Path,help="Original imagenetv2-matched-frequency.tar.gz")
    a=p.parse_args()
    dest=Path(os.environ.get('HL_ROOT',Path(__file__).resolve().parents[3]/'runtime')).resolve()
    dest.mkdir(exist_ok=True,parents=True)
    if bool(a.val)!=bool(a.v2):p.error('Pass both archives or neither.')
    if a.val:
        prepare_images(dest,a)
    env=dict(os.environ,GIT_LFS_SKIP_SMUDGE="1",GIT_TERMINAL_PROMPT="0")
    def git(*args):
        subprocess.run(["git",*args],cwd=dest,env=env,check=True)
    if not (dest/'bnn').exists():
        git("clone","-c","core.autocrlf=false","--filter=blob:none","--no-checkout","--sparse",REPO,"bnn")
        git("-C","bnn","sparse-checkout","set","imagenet")
        git("-C","bnn","checkout","--detach",COMMIT)
    else:
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=dest/'bnn',text=True).strip()
        if head!=COMMIT: raise ValueError('Use a new destination for the pinned version')
    env.pop("GIT_LFS_SKIP_SMUDGE")
    git("-C","bnn","lfs","pull","-I",LFS)
    print("Ready",dest)

def prepare_images(dest,a):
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

if __name__=="__main__":main()
