"""Compare pretrained AASIST-L on a held-out subset. Never select on this test."""
import json
from pathlib import Path
import numpy as np,torch
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from .prepare import tar_items
from .audio import decode,features
from .inference import Detector
from vendor.aasist.models.AASIST import Model
def main():
    torch.set_num_threads(2);p=Path('vendor/aasist')
    model=Model(json.loads((p/'config/AASIST-L.conf').read_text())['model_config'])
    model.load_state_dict(torch.load(p/'models/weights/AASIST-L.pth',map_location='cpu',weights_only=True));model.eval()
    d=Path('data');samples={0:[],1:[]}
    for uid,spk,attack,y,raw in tar_items([d/'asv5-test-aa.partial.tar'],d/'asv5_protocols.tar','test'):
        if len(samples[y])<150:samples[y].append(decode(raw))
        if all(len(v)==150 for v in samples.values()):break
    y=[];a=[];spec=[];vec=[]
    for label,xs in samples.items():
        for x in xs:
            z=np.resize(x,64600) if len(x)<64600 else x[:64600]
            with torch.inference_mode():_,logits=model(torch.tensor(z[None,:],dtype=torch.float32));a.append(torch.softmax(logits,dim=1)[0,0].item())
            i,v=features(x);spec.append(i);vec.append(v);y.append(label)
    pred=Detector().scores(np.stack(spec),np.stack(vec))
    result={'status':'measured','samples':len(y),'source':'First 150 genuine and 150 spoof clips from held-out ASVspoof 5 eval archive prefix','aasist_l':{'roc_auc':roc_auc_score(y,a),'balanced_accuracy':balanced_accuracy_score(y,np.array(a)>=.5)},'custom_ensemble':{'roc_auc':roc_auc_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred>=.5)},'limitation':'Small order-dependent subset; AASIST-L weights pretrained on ASVspoof 2019; neither chosen on this test.'}
    Path('artifacts/aasist_metrics.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':main()
