import argparse,json,random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,roc_curve,balanced_accuracy_score,accuracy_score
from .prepare import tar_items
from .audio import decode,quality
from .speaker import load_speaker,embedding,cosine,MODEL_ID,REVISION

def run(split,root,model,seed=42,max_speakers=160):
    groups=defaultdict(list)
    for uid,sp,attack,label,raw in tar_items(sorted(root.glob(f"asv5-{split}-*.partial.tar")),root/"asv5_protocols.tar",split):
        if label!=0:continue
        x=decode(raw,max_seconds=180)
        if quality(x)["usable"]:groups[sp].append((uid,x))
    rng=random.Random(seed);eligible=[s for s,v in groups.items() if len(v)>=2];rng.shuffle(eligible);eligible=eligible[:max_speakers]
    embs={s:[embedding(model,x) for _,x in rng.sample(groups[s],min(3,len(groups[s])))] for s in eligible}
    pos=[];neg=[]
    for s,vs in embs.items():
        for i in range(len(vs)):
            for j in range(i+1,len(vs)):pos.append(cosine(vs[i],vs[j]))
    for _ in pos:
        s,t=rng.sample(eligible,2);neg.append(cosine(rng.choice(embs[s]),rng.choice(embs[t])))
    print(split,"speakers",len(eligible),"positive pairs",len(pos),"negative",len(neg),flush=True)
    return np.r_[np.ones(len(pos)),np.zeros(len(neg))],np.array(pos+neg),len(eligible),sum(map(len,embs.values()))
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="data");p.add_argument("--artifacts",default="artifacts");p.add_argument("--max-speakers",type=int,default=120);a=p.parse_args()
    torch.set_num_threads(2);root=Path(a.data);out=Path(a.artifacts);m=load_speaker(out/"ecapa")
    y,s,n,nclips=run("dev",root,m,max_speakers=a.max_speakers)
    fpr,tpr,ts=roc_curve(y,s);i=int(np.argmin(np.abs(fpr-(1-tpr))));threshold=float(ts[i])
    # Separately report a high-specificity match threshold for product use.
    strict=[float(t) for t in ts if np.isfinite(t) and t<=1 and (s[y==0]>=t).mean()<=.05]
    match=max(threshold,min(strict)) if strict else 1.01
    diff=min(threshold,float(np.quantile(s[y==1],.05)))
    y2,s2,n2,nclips2=run("test",root,m,seed=43,max_speakers=a.max_speakers)
    fpr2,tpr2,_=roc_curve(y2,s2);i2=int(np.argmin(np.abs(fpr2-(1-tpr2))))
    record={"status":"measured","model":MODEL_ID,"revision":REVISION,
       "dev":{"speakers":n,"recordings":nclips,"pairs":len(y),"eer_approx":float((fpr[i]+1-tpr[i])/2)},
       "test":{"speakers":n2,"recordings":nclips2,"pairs":len(y2),"roc_auc":float(roc_auc_score(y2,s2)),
               "balanced_accuracy_at_dev_eer_threshold":float(balanced_accuracy_score(y2,s2>=threshold)),
               "accuracy_at_dev_eer_threshold":float(accuracy_score(y2,s2>=threshold)),
               "eer_approx":float((fpr2[i2]+1-tpr2[i2])/2),
               "false_match_at_strict_threshold":float((s2[y2==0]>=match).mean()),
               "true_match_at_strict_threshold":float((s2[y2==1]>=match).mean())},
       "dev_eer_threshold":threshold,"match_threshold":match,"different_threshold":diff,
       "limitation":"Sampled genuine speech pairs from ASVspoof 5 dev/eval archive prefixes; correlated pairs; not a full SASV benchmark."}
    (out/"speaker_metrics.json").write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2),flush=True)
if __name__=="__main__":main()
