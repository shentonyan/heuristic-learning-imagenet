"""Verify file integrity, image pairings, recomputed scores and direct inference audits."""
from pathlib import Path
import hashlib,csv,json,os,sys,subprocess,tempfile,shutil
base=Path(__file__).resolve().parent
b=base/'imagenet/6.3/evaluation'
e=base/'imagenet/extension/evaluation'
def require(ok,msg):
    if not ok:raise RuntimeError(str(msg))
def read(p):return json.loads(p.read_text(encoding='utf8'))
def check_files():
    for row in (base/'SHA256SUMS').read_text().splitlines():
        expected,f=row.split('  ',1)
        require(hashlib.sha256((base/f).read_bytes()).hexdigest()==expected,f)
    require(hashlib.sha256((e.parent/'training/plan.json').read_bytes()).hexdigest()==read(e.parent/'training/addendum.json')['plan_sha256'],'Frozen protocol')
    print('Checksums and frozen plan verified.')
def match():
    for dataset,splits in [('valid',['valid']),('v2',['dev','test'])]:
        with (b/'runs'/f'{dataset}.csv').open() as f:
            records={r['filename']:r for r in csv.DictReader(f)}
        seen=set()
        for s in splits:
            current=set()
            with (e/f'{s}-predictions.csv').open() as f:
                for row in csv.DictReader(f):
                    ref=records.pop(row['filename'])
                    require(all(row[k]==ref[k] for k in ('sha256','true_class')),s)
                    current.add(row['sha256'])
                    for j in '12345':
                        require(row['original63_'+j]==ref['hl_'+j] and row['resnet18_'+j]==ref['resnet18_'+j],row['filename'])
            require(not seen.intersection(current),'Overlapping development and test images')
            seen.update(current)
        require(not records,dataset)
    print('All 60,000 image records and baseline predictions matched.')
def main():
    check_files();match()
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        env={**os.environ,'HL_CACHE':d,'PYTHONDONTWRITEBYTECODE':'1'}
        def run(script,*args):
            r=subprocess.run([sys.executable,str(script),*args],env=env,cwd=base,check=True,stdout=subprocess.PIPE,text=True)
            return r.stdout
        run(b/'score.py','--output',tmp/'summary.json')
        require(read(tmp/'summary.json')==read(b/'summary.json'),'Replication score mismatch')
        for f in e.glob('*.csv'):shutil.copyfile(f,tmp/f.name)
        run(e/'rescore.py')
        for split in ['dev','test','valid']:
            name=split+'-summary.json'
            require(read(tmp/name)==read(e/name),name)
            print(split, {k:v['n1'] for k,v in read(e/name)['accuracy'].items() if k in ('original63','independent','dense','resnet18')})
        for flags in [[],['--dense']]:
            print(run(base/'imagenet/run.py','audit_image','--check',*flags).strip())
    print('Offline replication and extension results verified.')
if __name__=='__main__':main()
