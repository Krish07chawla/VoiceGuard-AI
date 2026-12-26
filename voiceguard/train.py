"""Run independently trained baseline and CNN; choose on dev, report on fixed test."""
import argparse, json, random, time, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import joblib
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from scipy.special import expit,logit
from .model import SpectralCNN
from .audio import PREPROCESS_VERSION

def seed_all(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def read_split(cache,split,augment=False):
    folders=[]
    total=0
    entries=[("asv19",f"asv19-{split}"),("asv5",f"asv5-{split}")]
    if split=="train" and augment:entries.append(("asv5","asv5-augment"))
    for source,name in entries:
        folder=cache/name
        manifest=json.loads((folder/"manifest.json").read_text())
        assert manifest["preprocessing"]==PREPROCESS_VERSION
        folders.append((source,folder,manifest))
        total+=manifest["recordings"]
    d=None; at=0
    for source,folder,manifest in folders:
        for file in manifest["chunks"]:
            with np.load(folder/file,allow_pickle=False) as n:
                k=len(n["y"])
                if d is None:
                    d={key:np.empty((total,*n[key].shape[1:]),dtype=n[key].dtype) for key in ("images","vectors","y")}
                    for key in ("uid","speaker","attack","sha256"):d[key]=np.empty(total,dtype="<U80")
                    d["source"]=np.empty(total,dtype="<U8")
                for key in ("images","vectors","y","uid","attack","sha256"): d[key][at:at+k]=n[key]
                d["speaker"][at:at+k]=np.char.add(source+":",n["speaker"])
                d["source"][at:at+k]=source;at+=k
    assert at==total
    return d
def subset(d,idx): return {k:v[idx] for k,v in d.items()}
def split_dev(d):
    rng=np.random.default_rng(72); select=[]; cal=[]
    for src in np.unique(d["source"]):
        idx=np.flatnonzero(d["source"]==src)
        sp=np.unique(d["speaker"][idx]);rng.shuffle(sp)
        kept=set(sp[:max(1,len(sp)//2)])
        select.extend(i for i in idx if d["speaker"][i] in kept)
        cal.extend(i for i in idx if d["speaker"][i] not in kept)
    return subset(d,np.array(select)),subset(d,np.array(cal))
def audit(train,dev,test):
    out={}
    for a,b,ad,bd in [("train","dev",train,dev),("train","test",train,test),("dev","test",dev,test)]:
        sp=len(set(ad["speaker"]) & set(bd["speaker"]))
        hashes=len(set(ad["sha256"]) & set(bd["sha256"]))
        out[f"{a}_{b}"]={"source_scoped_speaker_id_overlap":sp,"identical_file_sha256_overlap":hashes}
        if sp or hashes:raise RuntimeError(f"Leakage check failed: {out}")
    return out
def weights(d):
    groups=[(s,int(y)) for s,y in zip(d["source"],d["y"])]
    counts=Counter(groups)
    w=np.array([1/counts[g] for g in groups]);return w/w.mean()
def metrics(y,s,threshold=.5):
    pred=(s>=threshold).astype(int)
    fpr,tpr,_=roc_curve(y,s)
    ix=int(np.argmin(np.abs(fpr-(1-tpr))))
    cm=confusion_matrix(y,pred,labels=[0,1])
    return {"n":int(len(y)),"real":int((y==0).sum()),"fake":int((y==1).sum()),
            "accuracy":float(accuracy_score(y,pred)),
            "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "precision_fake":float(precision_score(y,pred,zero_division=0)),
            "recall_fake":float(recall_score(y,pred,zero_division=0)),
            "f1_fake":float(f1_score(y,pred,zero_division=0)),
            "roc_auc":float(roc_auc_score(y,s)),
            "eer_approx":float((fpr[ix]+1-tpr[ix])/2),
            "confusion_matrix":cm.tolist()}
def per_domain(d,s,threshold=.5):
    result={}
    for src in np.unique(d["source"]):
        m=d["source"]==src
        result[str(src)]=metrics(d["y"][m],s[m],threshold)
    return result
def score_selection(d,s):
    return float(np.mean([m["roc_auc"] for m in per_domain(d,s).values()]))
class ClipDataset(Dataset):
    def __init__(self,d,augment=False,w=None):self.images=d["images"];self.y=d["y"];self.augment=augment;self.w=w
    def __len__(self):return len(self.y)
    def __getitem__(self,i):
        x=torch.from_numpy(self.images[i].astype(np.float32))
        if self.augment:
            # Same small time/frequency masks across both classes; no extra labels.
            if random.random()<.25:
                t=random.randrange(x.shape[-1]-8);x[...,t:t+8]=-1
            if random.random()<.15:
                f=random.randrange(x.shape[-2]-4);x[:,f:f+4,:]=-1
        y=torch.tensor(self.y[i],dtype=torch.float32)
        return (x,y,torch.tensor(self.w[i],dtype=torch.float32)) if self.w is not None else (x,y)
def cnn_scores(model,d,device,batch):
    model.eval();out=[]
    with torch.inference_mode():
        for x,y in DataLoader(ClipDataset(d),batch_size=batch,shuffle=False,num_workers=0):
            z=model(x.to(device).contiguous(memory_format=torch.channels_last))
            out.append(z.cpu().numpy())
    return np.concatenate(out)
def thresholds(d,score):
    # conservative per-corpus thresholds, at least 0.8 evidence for "likely" label.
    # Target on calibration only; realized test behavior is reported separately.
    real_candidates=np.unique(np.r_[0.,score,.2])
    fake_candidates=np.unique(np.r_[.8,score,1.])
    low=[t for t in real_candidates if t<=.2 and all(((score[(d["source"]==s)&(d["y"]==1)]<=t).mean()<=.05) for s in np.unique(d["source"]))]
    high=[t for t in fake_candidates if t>=.8 and all(((score[(d["source"]==s)&(d["y"]==0)]>=t).mean()<=.05) for s in np.unique(d["source"]))]
    return float(max(low) if low else -1),float(min(high) if high else 2)
def selective(d,s,lo,hi):
    result={}
    for src in np.unique(d["source"]):
        m=d["source"]==src; y=d["y"][m]; a=s[m]
        result[str(src)]={"n":len(y),"conclusive_coverage":float(((a<=lo)|(a>=hi)).mean()),
                         "fake_pass_rate":float((a[y==1]<=lo).mean()),
                         "real_flag_rate":float((a[y==0]>=hi).mean()),
                         "correct_real_pass_rate":float((a[y==0]<=lo).mean()),
                         "correct_fake_flag_rate":float((a[y==1]>=hi).mean())}
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",default="data/cache");p.add_argument("--out",default="artifacts")
    p.add_argument("--epochs",type=int,default=8);p.add_argument("--batch-size",type=int,default=96);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--device",default="auto");p.add_argument("--seed",type=int,default=42)
    p.add_argument("--augment",action="store_true");args=p.parse_args();seed_all(args.seed);torch.set_num_threads(args.workers)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else "cpu" if args.device=="auto" else args.device)
    print("Training device:",device,flush=True)
    cache=Path(args.cache);out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    train=read_split(cache,"train",args.augment);dev=read_split(cache,"dev");test=read_split(cache,"test")
    leakage=audit(train,dev,test)
    sel,cal=split_dev(dev)
    print("Actual clips",[(n,len(d["y"]),dict(Counter(d["source"]))) for n,d in [("train",train),("select",sel),("calibrate",cal),("test",test)]],flush=True)
    w=weights(train)
    t=time.time()
    rf=RandomForestClassifier(n_estimators=220,max_depth=24,min_samples_leaf=2,max_features="sqrt",random_state=args.seed,n_jobs=args.workers)
    rf.fit(train["vectors"],train["y"],sample_weight=w)
    joblib.dump(rf,out/"random_forest.joblib",compress=3)
    rf_sel=rf.predict_proba(sel["vectors"])[:,1]
    print("RF validation macro AUC",score_selection(sel,rf_sel),"s",time.time()-t,flush=True)
    model=SpectralCNN().to(device,memory_format=torch.channels_last);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    criterion=nn.BCEWithLogitsLoss(reduction="none")
    loader=DataLoader(ClipDataset(train,augment=True,w=w),batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(args.seed),num_workers=0)
    hist=[]; best=-1; bad=0
    for epoch in range(args.epochs):
        tic=time.time();model.train(); losses=[]
        for x,y,weight in loader:
            x=x.to(device).contiguous(memory_format=torch.channels_last);y=y.to(device);weight=weight.to(device)
            opt.zero_grad(set_to_none=True);z=model(x);loss=(criterion(z,y)*weight).mean()
            loss.backward();opt.step();losses.append(loss.item())
        val=expit(cnn_scores(model,sel,device,args.batch_size));auc=score_selection(sel,val)
        rec={"epoch":epoch+1,"loss":float(np.mean(losses)),"dev_macro_auc":auc,"seconds":round(time.time()-tic,2)}
        hist.append(rec);print(json.dumps(rec),flush=True)
        if auc>best+1e-4:
            best=auc;bad=0;torch.save(model.state_dict(),out/"cnn.pt")
        else:bad+=1
        (out/"training_history.json").write_text(json.dumps(hist,indent=2))
        if bad>=3:break
    model.load_state_dict(torch.load(out/"cnn.pt",map_location=device,weights_only=True))
    cnn_sel=expit(cnn_scores(model,sel,device,args.batch_size))
    # Fixed candidate set; no test split used for model selection.
    proposals={"rf":rf_sel,"cnn":cnn_sel,"ensemble":.5*rf_sel+.5*cnn_sel}
    winner=max(proposals,key=lambda k:score_selection(sel,proposals[k]))
    def raw(d):
        r=rf.predict_proba(d["vectors"])[:,1];c=expit(cnn_scores(model,d,device,args.batch_size))
        return {"rf":r,"cnn":c,"ensemble":.5*r+.5*c}
    cal_scores=raw(cal)
    calibrator=LogisticRegression(C=1,random_state=args.seed)
    calibrator.fit(logit(np.clip(cal_scores[winner],1e-5,1-1e-5)).reshape(-1,1),cal["y"],sample_weight=weights(cal))
    a=float(calibrator.coef_[0,0]);b=float(calibrator.intercept_[0])
    # A negative slope would indicate failed calibration and must not invert class semantics silently.
    if a<=0:a,b=1.,0.
    calibrate=lambda s:expit(a*logit(np.clip(s,1e-5,1-1e-5))+b)
    cs=calibrate(cal_scores[winner]);lo,hi=thresholds(cal,cs)
    chosen={"selected":winner,"calibration":{"slope":a,"intercept":b,"distribution":"equal source/class weight; not a real-world prevalence probability"},
            "genuine_max_synthetic_score":lo,"synthetic_min_synthetic_score":hi,"preprocessing":PREPROCESS_VERSION}
    (out/"decision.json").write_text(json.dumps(chosen,indent=2))
    test_scores=raw(test)
    calibrated=calibrate(test_scores[winner])
    result={"status":"measured","seed":args.seed,"device":str(device),"elapsed_seconds":round(time.time()-t,2),
            "training_examples":int(len(train["y"])),"train_recordings":int(sum(not str(x).endswith("-channel") for x in train["uid"])),"augmented_examples":int(sum(str(x).endswith("-channel") for x in train["uid"])),"selection_recordings":len(sel["y"]),"calibration_recordings":len(cal["y"]),
            "test_recordings":len(test["y"]),"leakage_checks":leakage,
            "source_counts":{name:{src:{str(k):int(v) for k,v in Counter(d["y"][d["source"]==src]).items()} for src in np.unique(d["source"])} for name,d in [("train",train),("selection",sel),("calibration",cal),("test",test)]},
            "validation_model_comparison":{k:per_domain(sel,v) for k,v in proposals.items()},
            "test_model_comparison":{k:per_domain(test,v) for k,v in test_scores.items()},
            "selected":chosen,"selected_test":per_domain(test,calibrated),
            "calibration_selective":selective(cal,cs,lo,hi),"test_selective":selective(test,calibrated,lo,hi),
            "test_attack_recall_at_half":{f"{src}:{a}":float((calibrated[(test["source"]==src)&(test["attack"]==a)&(test["y"]==1)]>=.5).mean()) for src in np.unique(test["source"]) for a in np.unique(test["attack"][(test["source"]==src)&(test["y"]==1)])},
            "training_history":hist}
    (out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"selected":winner,"test":result["selected_test"],"selective":result["test_selective"]},indent=2),flush=True)
if __name__=="__main__":main()
