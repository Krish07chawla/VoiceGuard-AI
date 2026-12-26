"""External, untouched SCDF 2025 evaluation on explicitly sampled public shards."""
import json,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,roc_curve
from .audio import decode,features
from .inference import Detector

def stats(y,p,lo,hi):
    y=np.asarray(y);p=np.asarray(p)
    d={"n":len(y),"genuine":int(sum(y==0)),"synthetic":int(sum(y==1))}
    if len(set(y))==2:
        f,t,_=roc_curve(y,p);i=np.argmin(np.abs(f-(1-t)))
        d.update(roc_auc=float(roc_auc_score(y,p)),balanced_accuracy=float(balanced_accuracy_score(y,p>=.5)),eer_approx=float((f[i]+1-t[i])/2),fake_pass_rate=float(np.mean(p[y==1]<=lo)),real_flag_rate=float(np.mean(p[y==0]>=hi)))
    d["conclusive_coverage"]=float(np.mean((p<=lo)|(p>=hi)))
    return d

def main():
    root=Path(sys.argv[1]);d=Detector();lo=d.config["genuine_max_synthetic_score"];hi=d.config["synthetic_min_synthetic_score"]
    rng=np.random.default_rng(42);groups=defaultdict(list);images=[];vectors=[];metadata=[]
    def flush():
        if not images:return
        scores=d.scores(np.stack(images),np.stack(vectors))
        for (y,lang,tool),p in zip(metadata,scores):groups[(lang,tool)].append((y,float(p)))
        images.clear();vectors.clear();metadata.clear()
    for path in sorted(root.glob("scdf-*.parquet")):
        if "labels" in path.name:continue
        f=pq.ParquetFile(path);counts=defaultdict(int)
        for batch in f.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                n=row["notes"];n=json.loads(n) if isinstance(n,str) else n
                y=int(row["label"]);lang=n.get("lang","unknown");tool=n.get("tool_name","unknown") or "genuine";assert y==int(n["is_fake"])
                # SCDF label convention is checked against notes for real.
                k=(y,lang,tool)
                if counts[k]>=200:continue
                try:
                    a,b=features(decode(row["audio"]["bytes"]));images.append(a);vectors.append(b);metadata.append((y,lang,tool));counts[k]+=1
                    if len(images)>=64:flush()
                except Exception as e:print("decode error",str(e)[:120],flush=True)
        print(path.name,dict(counts),flush=True)
    flush()
    allpairs=[q for v in groups.values() for q in v]
    if len(set(y for y,p in allpairs))!=2:raise RuntimeError("SCDF needs both labels")
    languages=defaultdict(list)
    for (lang,tool),v in groups.items():languages[lang]+=v
    result={"status":"measured","source":"SCDF 2025, eight explicitly sampled shards; first 200 per shard/language/tool/label; not training data","revision":"98d549bbe56edd0842756110991836dba6f63031","overall":stats(*zip(*allpairs),lo,hi),"languages":{k:stats(*zip(*v),lo,hi) for k,v in languages.items()},"groups":{str(k):stats(*zip(*v),lo,hi) for k,v in groups.items()}}
    Path("artifacts/scdf_metrics.json").write_text(json.dumps(result,indent=2));print(json.dumps(result["overall"],indent=2))
if __name__=="__main__":main()
