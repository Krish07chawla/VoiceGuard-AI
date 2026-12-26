import io,sys
from pathlib import Path
import soundfile as sf
import numpy as np
from fastapi.testclient import TestClient
from voiceguard.api import app
if len(sys.argv)!=3:raise SystemExit('Provide two public licensed PCM samples (real and synthetic) as args')
def wave(p):
    x=np.fromfile(p,dtype='<f4');f=io.BytesIO();sf.write(f,x,16000,format='WAV',subtype='FLOAT');return f.getvalue()
with TestClient(app) as c:
    assert c.get('/health').json()['status']=='ready'
    assert c.get('/api/v1/metrics').json()['status']=='measured'
    for p in sys.argv[1:]:
        r=c.post('/api/v1/detect',files={'file':('clip.wav',wave(p),'audio/wav')})
        assert r.status_code==200,r.text
        d=r.json();assert 0<=d['synthetic_score']<=1 and abs(d['synthetic_score']+d['genuine_score']-1)<1e-6
        print('API public sample',Path(p).name,d['label'],d['synthetic_score'],flush=True)
    a=wave(sys.argv[1])
    r=c.post('/api/v1/verify',files={'reference':('a.wav',a),'probe':('b.wav',a)})
    assert r.status_code==200,r.text;assert r.json()['cosine_similarity']>.999
    print('API identical speaker pair verified',flush=True)
    r=c.post('/api/v1/report',files={'file':('a.wav',a)});assert r.status_code==200 and r.content.startswith(b'%PDF')
    r=c.post('/api/v1/scam',json={'transcript':'Urgent transfer money and give me your OTP'});assert r.status_code==200 and len(r.json()['indicators'])>=2
    assert c.post('/api/v1/detect',files={'file':('bad.wav',b'garbage')}).status_code==422
    f=io.BytesIO();sf.write(f,np.zeros(32000,dtype=np.float32),16000,format='WAV')
    assert c.post('/api/v1/detect',files={'file':('silent.wav',f.getvalue())}).json()['label']=='insufficient_quality'
    print('API upload, detection, verification, report, scam, corrupt-file and silence smoke tests passed')
