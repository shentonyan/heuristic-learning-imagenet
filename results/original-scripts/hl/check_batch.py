from evaldev import *
from transductive import candidates as calib
import neighbors
y=labels("dev")
b=fuse(parts("dev","base-float"),.3,1.25,1.1)
a=fuse(parts("dev","sal72-float"),.3,1.25,1.1)
p=archived62("dev")
for x in [b,.67*b+.33*a,add62(.67*b+.33*a,p,[1.25,.7,.5,.36,.25])]:
 print('direct',short(x,y))
 for name,z in calib(x,balanced=True):
    print(name,short(z,y))
 graph=neighbors.build(x)
 for k in (3,8,16):
    ctx=neighbors.bonus(x,graph,k=k)
    print('neighbors',k,[acc(neighbors.apply(x,ctx,strength=g),y) for g in (.125,.25,.5,1)])
