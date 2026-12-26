import io
from pathlib import Path
from fastapi.testclient import TestClient
from voiceguard.api import app
from voiceguard.prepare import tar_items
from voiceguard.audio import decode,quality
import soundfile as sf,numpy as np
d=Path('data');samples={}
for uid,spk,attack,y,raw in tar_items([d/'asv5-test-aa.partial.tar'],d/'asv5_protocols.tar','test'):
    if y not in samples and quality(decode(raw))['usable']:samples[y]=raw
    if len(samples)==2:break
assert len(samples)==2
c=TestClient(app)
assert c.get('/health').json()['status']=='ready'
assert c.get('/api/v1/metrics').json()['status']=='measured'
for label,raw in samples.items():
    r=c.post('/api/v1/detect',files={'file':('clip.flac',raw,'audio/flac')})
    assert r.status_code==200,r.text;print('Detect expected label',label,'result',r.json()['label'],'score',r.json()['synthetic_score'],flush=True)
    # A valid model can make errors; do not test by demanding correct predictions.
    assert 0<=r.json()['synthetic_score']<=1
raw=samples[0]
r=c.post('/api/v1/verify',files={'reference':('a.flac',raw),'probe':('b.flac',raw)})
assert r.status_code==200,r.text;print('Compare identical recording',r.json()['cosine_similarity'],flush=True);assert r.json()['cosine_similarity']>.999
r=c.post('/api/v1/report',files={'file':('a.flac',raw)});assert r.status_code==200 and r.content.startswith(b'%PDF')
r=c.post('/api/v1/scam',json={'transcript':'Urgently transfer money and tell me your OTP'});assert r.status_code==200 and len(r.json()['indicators'])>=2
assert c.post('/api/v1/detect',files={'file':('bad.mp3',b'garbage')}).status_code==422
b=io.BytesIO();sf.write(b,np.zeros(32000,dtype=np.float32),16000,format='WAV')
assert c.post('/api/v1/detect',files={'file':('silent.wav',b.getvalue())}).json()['label']=='insufficient_quality'
print('API smoke tests passed',flush=True)
