"""Portable fixed-window export of the published compact Ishiki model.
No changes to weights or scoring; replace complex STFT with real DFT convolution.
"""
from pathlib import Path
import sys,shutil,re,time
import torch,numpy as np
from torch import nn
import torch.nn.functional as F
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--checkpoint',type=Path,required=True,help='Pinned upstream model.safetensors')
parser.add_argument('--out-dir',type=Path,required=True)
args=parser.parse_args()
root=args.out_dir.resolve();root.mkdir(parents=True,exist_ok=True)
dst=root/'ishiki-export'
shutil.copytree(Path(__file__).resolve().parents[1]/'vendor/ishiki-export',dst,dirs_exist_ok=True)
if not (dst/'model.safetensors').exists():(dst/'model.safetensors').symlink_to(args.checkpoint.resolve())
torch.set_num_threads(4);sys.path.insert(0,str(dst))
from inference import create_predictor
predict=create_predictor(str(dst),device='cpu',batch_size=1)
class Wrapper(nn.Module):
    def __init__(self,predict):
        super().__init__();self.predict=predict
        seen=set()
        def visit(fn):
            if id(fn) in seen:return
            seen.add(id(fn))
            if getattr(fn,'__closure__',None):
                for name,cell in zip(fn.__code__.co_freevars,fn.__closure__):
                    obj=cell.cell_contents
                    if isinstance(obj,nn.Module):
                        self.add_module('module_'+name,obj)
                    elif isinstance(obj,torch.Tensor):
                        self.register_buffer('buffer_'+name,obj)
                    elif callable(obj) and hasattr(obj,'__closure__'):visit(obj)
        visit(predict)
    def forward(self,x):return self.predict(x)
m=Wrapper(predict).eval().requires_grad_(False)
x=torch.from_numpy(np.random.default_rng(947).normal(0,0.02,(1,64600)).astype(np.float32))
print('tensor parity score',m(x),flush=True)
onnx_path=str(root/'ishiki-fp32.onnx')
with torch.no_grad():torch.onnx.export(m,x,onnx_path,input_names=['wave'],output_names=['spoof_score'],opset_version=17,do_constant_folding=True)
print('exported',Path(onnx_path).stat().st_size,flush=True)
