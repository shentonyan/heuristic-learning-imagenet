"""Development experiments, not evaluation on either held-out set."""
from evaldev import *
from transductive import candidates as batch_rules
import itertools
def partfit():
    y=labels('dev')
    q=archived62('dev')
    tags=['base','sal72','center86','sal55','square','full']
    views={k:parts('dev',k+'-float') for k in tags}
    recipes=[(1,0,0,0,0,0),(.65,.35,0,0,0,0),(.7,0,.3,0,0,0),(.75,0,0,.25,0,0),(.65,0,0,0,.35,0),(.65,0,0,0,0,.35),(.5,.3,.2,0,0,0),(.5,.3,0,.2,0,0),(.5,.3,0,0,.2,0),(.5,.3,0,0,0,.2),(.4,.2,.15,.1,.1,.05)]
    result=[]
    freq=[np.array(get('head','freq'+str(j))) for j in range(2)]
    print('scores: plain / with 6.2; average over head and reranking settings',flush=True)
    for weights in recipes:
        a=aggregate(views.values(),weights)
        rows=[]
        for h,d,f in itertools.product([0,.30,.50],[1,1.25],[1,1.25]):
            z=fuse(a,h,d,f,freq)
            for b in [0,1,1.5]:
                v=add62(z,q,b*np.array([1,.60,.42,.30,.22])) if b else z
                p=acc(v,y)
                rows.append(p)
                result.append([weights,h,d,f,b,p])
        stat=np.array(rows).reshape(-1,3)
        print(weights,stat.mean(0).round(3),stat.max(0),flush=True)
    json.dump(result,open(OUT/'tuning.json','w'))
    print('mean by parameter')
    for i,name in enumerate(['head','density','frequency','v62'],1):
        print(name,{k:round(np.mean([r[-1] for r in result if r[i]==k]),3) for k in sorted(set(r[i] for r in result))})
    print('top',sorted(result,key=lambda r:-r[-1])[:6])
if __name__=='__main__':partfit()

