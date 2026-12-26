"""Production inference. Missing weights or metrics fail closed, never fabricate scores."""
import json,os,time
from pathlib import Path
from functools import lru_cache
import joblib
import numpy as np
import torch
from scipy.special import expit,logit
from .audio import decode,features,quality,windows,PREPROCESS_VERSION
from .model import SpectralCNN
from .speaker import load_speaker,embedding,cosine

ROOT=Path(os.environ.get("VOICEGUARD_ARTIFACTS",Path(__file__).resolve().parent.parent/"artifacts"))

class Detector:
    def __init__(self,root=ROOT):
        self.root=Path(root)
        self.config=json.loads((self.root/"decision.json").read_text())
        self.metrics=json.loads((self.root/"metrics.json").read_text())
        if self.config["preprocessing"]!=PREPROCESS_VERSION or self.metrics.get("status")!="measured":
            raise RuntimeError("Unvalidated model")
        torch.set_num_threads(min(4,os.cpu_count() or 1))
        self.rf=joblib.load(self.root/"random_forest.joblib") if self.config["selected"] in ("rf","ensemble") else None
        self.cnn=None
        if self.config["selected"] in ("cnn","ensemble"):
            self.cnn=SpectralCNN()
            self.cnn.load_state_dict(torch.load(self.root/"cnn.pt",map_location="cpu",weights_only=True))
            self.cnn.eval()
    def scores(self,images,vectors):
        r=self.rf.predict_proba(vectors)[:,1] if self.rf is not None else None
        c=None
        if self.cnn is not None:
            with torch.inference_mode(): c=torch.sigmoid(self.cnn(torch.from_numpy(images))).numpy()
        v=r if c is None else c if r is None else .5*(r+c)
        a=self.config["calibration"]
        return expit(a["slope"]*logit(np.clip(v,1e-5,1-1e-5))+a["intercept"])
    def detect(self,x):
        tic=time.perf_counter();q=quality(x)
        result={"quality":q,"synthetic_score":None,"genuine_score":None,"label":"insufficient_quality",
                "model":self.config["selected"],"warning":"Research aid. Not proof of human origin or identity.",
                "thresholds":{"genuine_max_synthetic":self.config["genuine_max_synthetic_score"],"synthetic_min_synthetic":self.config["synthetic_min_synthetic_score"]}}
        if not q["usable"]:return result
        # The deployed decision uses the same center crop as held-out benchmark.
        # Other segments are visible as unvalidated diagnostic evidence; disagreement vetoes a pass.
        images=[];vectors=[]
        im,vec=features(x);images.append(im);vectors.append(vec)
        for start in windows(x):
            if start is None or start==(len(x)-64000)//2:continue
            a,b=features(x,start);images.append(a);vectors.append(b)
        scores=self.scores(np.stack(images),np.stack(vectors));score=float(scores[0])
        lo=self.config["genuine_max_synthetic_score"];hi=self.config["synthetic_min_synthetic_score"]
        result.update(synthetic_score=round(score,6),genuine_score=round(1-score,6),
                      label="likely_synthetic" if score>=hi else "likely_genuine" if score<=lo else "inconclusive",
                      segment_scores=[round(float(v),6) for v in scores],
                      spectrogram=np.round(im[0,:,::2],3).tolist(),
                      elapsed_ms=round((time.perf_counter()-tic)*1000,1))
        if result["label"]=="likely_genuine" and any(v>=hi for v in scores[1:]):
            result["label"]="inconclusive";result["warning"]+=" Other audio windows disagree."
        return result

@lru_cache(maxsize=1)
def detector():
    from .v3 import V3Detector
    return V3Detector(ROOT)

@lru_cache(maxsize=1)
def speaker():
    import onnxruntime as ort
    metrics=json.loads((ROOT/"speaker_metrics.json").read_text())
    if metrics.get("status")!="measured":raise RuntimeError("Speaker threshold not validated")
    base=ROOT.parent/"browser"/"dist"/"models"
    manifest=json.loads((base/"ecapa.json").read_text())
    weights=b"".join((base/f"ecapa-{i}.bin").read_bytes() for i in range(manifest["parts"]))
    options=ort.SessionOptions();options.intra_op_num_threads=min(4,os.cpu_count() or 1);options.inter_op_num_threads=1
    return ort.InferenceSession(weights,options,providers=["CPUExecutionProvider"]),metrics

def speaker_embedding(model,x):
    x=np.asarray(x,dtype=np.float32)
    if len(x)>128000:
        at=(len(x)-128000)//2;x=x[at:at+128000]
    a=model.run(["embedding"],{"wave":x[None,:]})[0].reshape(-1)
    norm=np.linalg.norm(a)
    if not np.isfinite(norm) or norm<1e-9:raise RuntimeError("Invalid speaker embedding")
    return a/norm

def compare(a,b):
    d=detector();ref=d.detect(a);probe=d.detect(b)
    result={"reference":ref,"probe":probe,"cosine_similarity":None,"speaker_assessment":"not_evaluated","combined":"inconclusive",
            "warning":"Voice similarity cannot establish legal identity. Always independently verify important requests."}
    if not(ref["quality"]["usable"] and probe["quality"]["usable"]):return result
    m,metrics=speaker()
    s=cosine(speaker_embedding(m,a),speaker_embedding(m,b));match=metrics["match_threshold"];diff=metrics["different_threshold"]
    ident="likely_same" if s>=match else "likely_different" if s<=diff else "inconclusive"
    result.update(cosine_similarity=round(s,6),speaker_assessment=ident, thresholds={"match":match,"different":diff})
    if ref["label"]!="likely_genuine":result["combined"]="untrusted_reference"
    elif probe["label"]=="likely_synthetic":result["combined"]="suspected_clone" if ident=="likely_same" else "suspected_synthetic"
    elif probe["label"]=="likely_genuine" and ident=="likely_same":result["combined"]="likely_genuine_match"
    elif probe["label"]=="likely_genuine" and ident=="likely_different":result["combined"]="likely_different_speaker"
    return result
