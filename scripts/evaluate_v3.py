"""Reproduce score calibration/benchmark from a labeled JSON manifest and local 16 kHz float32 PCM.

Manifest entries: fname (relative PCM file), label ("bonafide" or "spoof"), optional speaker, uid, attack.
Use the supplied, separately selected development subset; never fit on eval or personal audio.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import onnxruntime as ort
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,roc_curve
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from voiceguard.v3 import sample_windows,decision
from voiceguard.audio import quality

def collect(manifest,pcm,model):
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(model),options,providers=['CPUExecutionProvider'])
    rows=json.loads(manifest.read_text());results=[]
    for r in rows:
        x=np.fromfile(pcm/r['fname'],dtype='<f4')
        if not len(x) or not np.all(np.isfinite(x)):raise ValueError(f'Invalid PCM {r["fname"]}')
        s=[float(session.run(None,{'wave':w[None]})[0].reshape(-1)[0]) for w in sample_windows(x)]
        results.append({**r,'score':float(np.median(s)),'scores':s,'quality':quality(x)['usable']})
    return results

def evaluate(rows,cfg):
    result=[]
    for r in rows:
        label,p,scores=decision(r['scores'],cfg)
        result.append({**r,'synthetic_score':p,'assessment':label if r['quality'] else 'insufficient_quality'})
    y=np.array([r['label']=='spoof' for r in result]);p=np.array([r['synthetic_score'] for r in result]);d=np.array([r['assessment'] for r in result]);f,t,_=roc_curve(y,p);i=np.argmin(abs(f-1+t))
    return {'n':len(y),'real':int(sum(~y)),'fake':int(sum(y)),'balanced_accuracy':float(balanced_accuracy_score(y,p>=.5)),
            'roc_auc':float(roc_auc_score(y,p)),'eer_approx':float((f[i]+1-t[i])/2),
            'coverage':float(np.isin(d,['likely_genuine','likely_synthetic']).mean()),
            'fake_pass_count':int(sum(y&(d=='likely_genuine'))),'real_flag_count':int(sum(~y&(d=='likely_synthetic'))),
            'inconclusive':int(sum(d=='inconclusive')),'quality_rejected':int(sum(d=='insufficient_quality'))}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--pcm',type=Path,required=True);ap.add_argument('--model',type=Path,required=True);ap.add_argument('--config',type=Path,default=Path('artifacts/decision-v3.json'));ap.add_argument('--fit-development',action='store_true');ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    cfg=json.loads(args.config.read_text())
    with args.model.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=cfg['asset']['sha256']:raise RuntimeError('Nonmatching model')
    rows=collect(args.manifest,args.pcm,args.model)
    if args.fit_development:
        if any(r.get('partition')!='calibration' for r in rows):raise ValueError('Only explicit calibration partition may be used for fit')
        lr=LogisticRegression(class_weight='balanced',C=.5).fit(np.array([r['score'] for r in rows])[:,None],[r['label']=='spoof' for r in rows])
        cfg['calibration']={'slope':float(lr.coef_[0,0]),'intercept':float(lr.intercept_[0])}
        print('Development calibration (not a test):',cfg['calibration'])
    report={'metrics':evaluate(rows,cfg),'config':cfg,'recordings':rows}
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report['metrics'],indent=2))
