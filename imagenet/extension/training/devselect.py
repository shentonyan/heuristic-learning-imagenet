from evaldev import *
from rerank import fixed_components,VIEWS
from transductive import candidates as calib
from neighbors import build,bonus,apply
y=labels('dev')
f=[get("head","freq"+str(j)) for j in range(2)]
a,q=fixed_components([parts('dev',v+'-float') for v in VIEWS],archived62('dev'),f)
print('fused 63',short(a,y),'single',short(q,y))
for tag,z in calib(q,balanced=True):print(tag,short(z,y))
for k in (3,8,16):
 g=build(q,k=16)
 print('graph',k,[short(apply(q,bonus(q,g,k=k),strength=d),y) for d in [.125,.25,.5,1]])
print('frozen references',[(m,np.mean([r[m+'_1']==r['true_class'] for r in records('dev')])) for m in ['hl','resnet18']])
