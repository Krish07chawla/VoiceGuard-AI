import json
from pathlib import Path
import numpy as np
from voiceguard.v3 import decision,sample_windows
from voiceguard.audio import quality
cfg=json.loads(Path('artifacts/decision-v3.json').read_text())
def raw(p):
    return (np.log(p/(1-p))-cfg['calibration']['intercept'])/cfg['calibration']['slope']
assert decision([raw(.05)],cfg)[0]=='likely_genuine'
assert decision([raw(.95)],cfg)[0]=='likely_synthetic'
assert decision([raw(.5)],cfg)[0]=='inconclusive'
assert decision([raw(.05),raw(.05),raw(.95)],cfg)[0]=='inconclusive'
for n in [32000,64600,64601,180000,960000]:
    x=np.arange(n,dtype=np.float32);w=sample_windows(x)
    assert w.shape[1]==64600 and w[0,0]==0 and (n<=64600 or w[-1,-1]==n-1)
assert not quality(np.zeros(32000,dtype=np.float32))['usable']
assert not quality(np.ones(32000,dtype=np.float32))['usable']
print('Python decision, window coverage, and quality tests passed')
