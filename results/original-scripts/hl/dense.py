"""A separate development-only extension using all 1000 auxiliary responses."""
from dataflow import get,OUT
from rerank import fixed_components,VIEWS
import numpy as np,json

def normalized(x):
    return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1e-8)
def dense_score(pre,x,r):
    return pre+r*normalized(x)
def select():
    from evaldev import parts,labels,short,archived62
    assert get('dev','fresh62-done').all()
    f=[get('head','freq'+str(j)) for j in range(2)]
    q=get('dev','fresh62')
    data=[parts('dev',v+'-float') for v in VIEWS]
    p=np.argsort(-q,axis=1,kind='stable')[:,:5]
    pre,x=fixed_components(data,p,f)
    y=labels('dev')
    print('dev 6.2',short(q,y),'three-view',short(pre,y),'with ranks',short(x,y))
    grid=[]
    for ratio in [.1,.2,.3,.4,.5,.6,.7,.8,.9,1,1.25]:
        o=dense_score(pre,q,ratio)
        grid.append([ratio,*short(o,y)])
    print('dev dense',grid)
    winner=max(grid,key=lambda r:(r[1],r[2],-r[0]))
    print('chosen on dev',winner)
    (OUT/'dense_selection.json').write_text(json.dumps(dict(trials=grid,selected=winner[0],criterion='higher dev Top1 then higher dev Top5 then smaller multiplier'),indent=2))
if __name__=='__main__':select()
