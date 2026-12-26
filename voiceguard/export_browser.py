"""Export selected trained detector into portable browser artifacts."""
import json,shutil,struct
from pathlib import Path
import numpy as np,torch,joblib
from .inference import Detector
from .audio import filters,WINDOW,features
def main():
    out=Path('browser/dist/models');out.mkdir(parents=True,exist_ok=True)
    d=Detector()
    for k in ['decision','metrics','speaker_metrics','scdf_metrics']:
        p=Path('artifacts')/(k+'.json')
        if p.exists():shutil.copy(p,out)
    if d.cnn:
        torch.onnx.export(d.cnn,torch.zeros(1,2,64,199),out/'cnn.onnx',input_names=['image'],output_names=['logit'],opset_version=17)
    counts=[]; buf=bytearray(); part=0
    if d.rf:
        for est in d.rf.estimators_:
            t=est.tree_;n=t.node_count;counts.append(n)
            # rows: left,right,feature,threshold,probability. IEEE floats preserve the tree traversal.
            a=np.empty(n,dtype=[('l','<i4'),('r','<i4'),('f','<i4'),('t','<f4'),('p','<f4')])
            a['l']=t.children_left;a['r']=t.children_right;a['f']=t.feature;a['t']=t.threshold
            a['p']=t.value[:,0,1]/t.value[:,0,:].sum(axis=1)
            raw=a.tobytes()
            if len(buf)+len(raw)>8*1024*1024:
                (out/f'rf-{part}.bin').write_bytes(buf);buf=bytearray();part+=1
            buf.extend(raw)
        if buf:(out/f'rf-{part}.bin').write_bytes(buf);part+=1
    (out/'rf.json').write_text(json.dumps({'counts':counts,'parts':part}))
    (out/'filters.bin').write_bytes(np.concatenate([WINDOW.ravel(),filters(True).ravel(),filters(False).ravel()]).astype('<f4').tobytes())
    rng=np.random.default_rng(42);x=rng.normal(0,.05,64000).astype('<f4');im,vec=features(x);p=d.scores(im[None],vec[None])[0]
    Path('browser/parity-input.bin').write_bytes(x.tobytes())
    Path('browser/parity-result.json').write_text(json.dumps({'score':float(p),'vector':vec.tolist(),'image':im.flatten().tolist()}))
    e=Path('browser/ecapa.onnx')
    if e.exists():
        n=0
        with e.open('rb') as f:
            while chunk:=f.read(8*1024*1024):
                (out/f'ecapa-{n}.bin').write_bytes(chunk);n+=1
        (out/'ecapa.json').write_text(json.dumps({'parts':n}))
if __name__=='__main__':main()
