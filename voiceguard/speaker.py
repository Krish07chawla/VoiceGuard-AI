"""Pretrained ECAPA-TDNN; thresholds are independently calibrated on true pairs."""
import numpy as np
import torch
from pathlib import Path
from .audio import SR
MODEL_ID="speechbrain/spkrec-ecapa-voxceleb"
REVISION="0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"

def load_speaker(savedir):
    from speechbrain.inference.speaker import EncoderClassifier
    savedir=Path(savedir)
    source=str(savedir.resolve()) if all((savedir/p).is_file() for p in ["hyperparams.yaml","embedding_model.ckpt","mean_var_norm_emb.ckpt","classifier.ckpt","label_encoder.txt"]) else MODEL_ID
    # When loading local hyperparams, use a separate runtime directory to avoid self-linking.
    target=str(savedir.parent/"ecapa-runtime") if source!=MODEL_ID else str(savedir)
    return EncoderClassifier.from_hparams(source=source,savedir=target,revision=REVISION,overrides={"pretrained_path":source} if source!=MODEL_ID else {},run_opts={"device":"cpu"})

def embedding(model, samples):
    # Limit to 8s for latency; do not zero-pad unrelated speakers to equal length.
    x=np.asarray(samples,dtype=np.float32)
    if len(x)<SR*2:raise ValueError("Speaker matching requires at least two seconds")
    if len(x)>SR*8:
        st=(len(x)-SR*8)//2;x=x[st:st+SR*8]
    with torch.inference_mode():
        z=model.encode_batch(torch.from_numpy(x.copy()).unsqueeze(0)).squeeze().cpu().numpy()
    return z/np.maximum(np.linalg.norm(z),1e-9)

def cosine(a,b):return float(np.clip(np.dot(a,b),-1,1))
