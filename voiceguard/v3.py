"""Actual compact checkpoint exported to ONNX. No neural weights trained in this module."""
from __future__ import annotations
import hashlib,json,os,threading,time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.special import expit
from .audio import features,quality

N=64600

def sample_windows(x):
    x=np.asarray(x,dtype=np.float32)
    if len(x)==0:raise ValueError('Empty audio')
    if len(x)<=N:return np.resize(x,N)[None,:]
    end=len(x)-N
    starts=np.linspace(0,end,int(np.ceil(end/(N//2)))+1,dtype=int)
    return np.stack([x[i:i+N] for i in starts])

def decision(raw,cfg):
    s=np.asarray(raw,dtype=np.float64)
    if not len(s) or not np.isfinite(s).all():raise RuntimeError('Invalid model output')
    cal=cfg['calibration'];p=float(expit(cal['slope']*np.median(s)+cal['intercept']))
    scores=expit(cal['slope']*s+cal['intercept'])
    lo,hi=cfg['genuine_max_synthetic'],cfg['synthetic_min_synthetic']
    label='likely_synthetic' if p>=hi else 'likely_genuine' if p<=lo and not np.any(scores>=hi) else 'inconclusive'
    return label,p,scores

class V3Detector:
    def __init__(self,root):
        self.root=Path(root);self.config=json.loads((self.root/'decision-v3.json').read_text())
        self.metrics=json.loads((self.root/'metrics-v3.json').read_text())
        if self.config.get('version')!=3 or self.metrics.get('status')!='measured':raise RuntimeError('Unvalidated detector')
        asset=self.config['asset'];file=self.root/'ishiki-int8.onnx'
        if not file.is_file():
            # Reassemble the exact same shipped browser weights, without a second download.
            base=self.root.parent/'browser'/'dist'/'models';parts=[base/f'ishiki-{i}.bin' for i in range(asset['parts'])]
            if not all(p.is_file() for p in parts):raise FileNotFoundError('Detector weights missing')
            hashobj=hashlib.sha256();tmp=file.with_suffix('.tmp')
            try:
                with tmp.open('wb') as out:
                    for part in parts:
                        b=part.read_bytes();hashobj.update(b);out.write(b)
                if hashobj.hexdigest()!=asset['sha256'] or tmp.stat().st_size!=asset['bytes']:raise RuntimeError('Model checksum mismatch')
                tmp.replace(file)
            finally:
                tmp.unlink(missing_ok=True)
        if file.stat().st_size!=asset['bytes']:raise RuntimeError('Model byte length mismatch')
        with file.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=asset['sha256']:raise RuntimeError('Model checksum mismatch')
        options=ort.SessionOptions();options.intra_op_num_threads=min(4,os.cpu_count() or 1);options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(file),options,providers=['CPUExecutionProvider']);self.lock=threading.Lock()
    def detect(self,x):
        q=quality(x);warning='Detection is a screening aid, not proof of human origin or identity.'
        result={'quality':q,'label':'insufficient_quality','model':'Ishiki 86.8M · INT8 / VoiceGuard v3','synthetic_score':None,'genuine_score':None,'warning':warning}
        if not q['usable']:return result
        started=time.monotonic();samples=sample_windows(x)
        with self.lock:
            raw=[self.session.run(None,{'wave':w[None,:]})[0].reshape(-1)[0] for w in samples]
        label,p,scores=decision(raw,self.config)
        if label=='inconclusive':warning+=' Evidence is insufficient or inconsistent for a conclusive verdict.'
        im,_=features(x)
        result.update(label=label,synthetic_score=p,genuine_score=1-p,segment_scores=scores.tolist(),warning=warning,
                      thresholds={'genuine_max_synthetic':self.config['genuine_max_synthetic'],'synthetic_min_synthetic':self.config['synthetic_min_synthetic']},
                      spectrogram=np.round(im[0,:,::2],3).tolist(),elapsed_ms=1000*(time.monotonic()-started))
        return result
