"""Replay the CPU score fusion from restored score arrays without loading images or models."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile
here=Path(__file__).resolve().parent
evaluation=here/'imagenet/extension/evaluation'
source=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else evaluation
spec=json.loads((here/'results/score-archive.json').read_text())
def sha(p):
    dig=hashlib.sha256()
    with p.open('rb') as f:
        while block:=f.read(2**20):dig.update(block)
    return dig.hexdigest()
with tempfile.TemporaryDirectory(dir=source) as folder:
    out=Path(folder)
    for item in spec['files']:
        p=source/item['name']
        if sha(p)!=item['sha256']:raise ValueError(p)
        os.link(p,out/p.name)
    env={**os.environ,'HL_CACHE':str(out),'HL_ROOT':str(out),'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'}
    for task in ('dense','evaluate_hl','rescore'):
        subprocess.run([sys.executable,str(here/'imagenet/run.py'),task],env=env,cwd=here,check=True)
    for s in ('dev','test','valid'):
        f=s+'-predictions.csv'
        if sha(out/f)!=sha(evaluation/f):raise ValueError('Predictions differ for '+s)
        f=s+'-summary.json'
        if json.loads((out/f).read_text())!=json.loads((evaluation/f).read_text()):raise ValueError('Summaries differ for '+s)
        print('Matched all 19 variants:',s)

