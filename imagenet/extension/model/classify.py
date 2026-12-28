"""One-image demonstration, independent of labels, filenames, other images and stored predictions."""
from dataflow import RECORDS
import numpy as np
from PIL import Image
import argparse,json
from extract import M,t,load_heads,prepare_view,compute
from heads import pack
from rerank import VIEWS,fixed_components
from validate62 import aux
import posterior

class Classifier:
    @t.inference_mode()
    def __init__(self,dense=False):
        self.model,self.h=load_heads()
        self.ws=[M.expand(h) for h in self.h]
        self.freq=[h['freq'].flatten().cpu().numpy() for h in self.h]
        self.dense=dense
        if dense:
            from refresh62 import split_predictor
            self.prepare,self.core=split_predictor()
        else:
            self.aux=aux()
    @t.inference_mode()
    def __call__(self,rgb):
        assert rgb.dtype==np.uint8 and rgb.ndim==3 and rgb.shape[2]==3
        im=Image.fromarray(rgb)
        m=self.model
        data=[]
        for v in VIEWS:
            x=t.from_numpy(prepare_view(im,v).copy()).cuda().unsqueeze(0)
            u=M.observe(x,m.cfg,m.d,m.axes,posterior.weights)
            a=pack(compute(u,self.h,self.ws,'float'),self.h).cpu().numpy()
            data.append([a[:,j] for j in range(4)])
        if self.dense:
            from dense import dense_score
            from heads import aggregate,fuse
            from rerank import WEIGHTS
            a=self.core([t.from_numpy(x.copy()).cuda() for x in self.prepare(im)]).cpu().numpy()[None,:]
            pre=fuse(aggregate(data,WEIGHTS),.5,1.25,1.25,self.freq)
            z=dense_score(pre,a,.4)
        else:
            aux_ids=np.asarray(self.aux(rgb))[None,:]
            _,z=fixed_components(data,aux_ids,self.freq)
        assert np.isfinite(z).all()
        return np.argsort(-z[0],kind='stable')[:5].tolist()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dense',action='store_true',help='Use the exploratory all-class score rule instead of rank bonuses')
    p.add_argument('images',nargs='+')
    a=p.parse_args()
    names=json.loads((RECORDS/'classes.json').read_text(encoding='utf8'))
    predict=Classifier(dense=a.dense)
    for image in a.images:
        with Image.open(image) as im:
            top=predict(np.asarray(im.convert('RGB')))
        print(json.dumps({'image':image,'class_ids':top,'english_names':[names[j] for j in top]},ensure_ascii=False),flush=True)
