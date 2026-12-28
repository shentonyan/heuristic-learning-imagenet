"""Optional runner for overlapped extraction and packing."""
import time
from dataflow import OUT, get
import subprocess, sys
from pathlib import Path

for s in ('test','valid'):
    for v in ('base','sal72','full'):
        path=OUT/(s+'-'+v+'-done.npy')
        while not (path.exists() and get(s,v+'-done').all()):
            time.sleep(8)
    subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('heads.py')),s,'base-float','sal72-float','full-float'],check=True)
    print('packed',s,flush=True)
