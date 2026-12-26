import torch, numpy as np, json, os
from pathlib import Path
from torch import nn
import torch.nn.functional as F
from .speaker import load_speaker
class WaveECAPA(nn.Module):
    def __init__(self,m):
        super().__init__()
        s=m.mods.compute_features.compute_STFT
        w=s.window
        w=F.pad(w,((s.n_fft-len(w))//2,(s.n_fft-len(w)+1)//2))
        omega=2*np.pi*torch.arange(s.n_fft//2+1,dtype=torch.float64)[:,None]*torch.arange(s.n_fft,dtype=torch.float64)[None,:]/s.n_fft
        self.register_buffer('dft',torch.cat([omega.cos(),-omega.sin()]).float()[:,None,:]*w[None,None,:])
        self.n=s.n_fft;self.hop=s.hop_length;self.padding=s.pad_mode
        self.fb=m.mods.compute_features.compute_fbanks
        self.net=m.mods.embedding_model
    def forward(self,x):
        x=F.pad(x[:,None,:],(self.n//2,self.n//2),mode=self.padding)
        st=F.conv1d(x,self.dft,stride=self.hop)
        a,b=st.chunk(2,dim=1);p=(a*a+b*b).transpose(1,2)
        f=self.fb(p);f=f-f.mean(dim=1,keepdim=True)
        return self.net(f,None).squeeze(1)
def main():
    torch.set_num_threads(2);m=load_speaker(Path('artifacts/ecapa'));w=WaveECAPA(m).eval()
    x=torch.randn(1,32000)*.1
    with torch.no_grad():
        y=m.encode_batch(x).squeeze(1);z=w(x);print("wrapper parity",F.cosine_similarity(y,z).item(),flush=True)
    assert F.cosine_similarity(y,z).item()>.999
    torch.onnx.export(w,x,'browser/ecapa.onnx',input_names=['wave'],output_names=['embedding'],dynamic_axes={'wave':{1:'samples'}},opset_version=17)
    import onnxruntime as ort
    sess=ort.InferenceSession('browser/ecapa.onnx',providers=['CPUExecutionProvider'],sess_options=ort.SessionOptions())
    for n in [32000,64000,112000]:
        x=torch.randn(1,n)*.1
        with torch.no_grad(): y=m.encode_batch(x).squeeze(1).numpy()
        z=sess.run(None,{'wave':x.numpy()})[0]
        sim=float(np.sum(y*z)/np.linalg.norm(y)/np.linalg.norm(z));print(n,sim,flush=True);assert sim>.998
if __name__=='__main__':main()
