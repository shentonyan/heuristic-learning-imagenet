"""Launch a stage with the same module search path on Windows and Linux."""
from pathlib import Path
import sys,runpy
base=Path(__file__).resolve().parent/'extension'
dirs=[base/n for n in ['preparation','model','training','evaluation']]
stages={p.stem:p for d in dirs for p in d.glob('*.py')}
if len(sys.argv)<2 or sys.argv[1] not in stages:
    print('Usage: python imagenet/run.py STAGE [arguments]')
    print('Available:',', '.join(sorted(stages)))
    sys.exit(0 if sys.argv[1:]==['--help'] else 1)
stage=stages[sys.argv.pop(1)]
sys.path[:0]=list(map(str,dirs))
runpy.run_path(str(stage),run_name='__main__')
