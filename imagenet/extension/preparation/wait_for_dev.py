from heads import *
from dataflow import *
import time
for view in ['sal72','center86','square','sal55','full']:
    while not (OUT/('dev-'+view+'-done.npy')).exists() or not get('dev',view+'-done').all(): time.sleep(2)
    cache('dev',[view+'-float'])
    from evaldev import acc,short,labels
    y=labels('dev')
    z=fuse(parts('dev',view+'-float'))
    b=fuse(parts('dev','base-float'))
    print(view,short(z,y),[acc((1-h)*b+h*z,y) for h in [.15,.25,.35,.45,.55]],flush=True)
