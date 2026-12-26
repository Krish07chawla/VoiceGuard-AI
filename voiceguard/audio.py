"""Shared deterministic preprocessing for training and inference."""
import io
import math
import subprocess
from functools import lru_cache

import numpy as np
from scipy import signal, fft
from scipy.fft import dct
import soundfile as sf

SR=16000
CLIP_SECONDS=4
CLIP_SAMPLES=SR*CLIP_SECONDS
N_FFT=512
HOP=320
BANDS=64
FRAMES=1+(CLIP_SAMPLES-N_FFT)//HOP
PREPROCESS_VERSION="v2-mel-linear-mfcc-16k-4s-512-320-64"

def decode(raw, max_seconds=60):
    """Decode bytes, downmix and resample. ffmpeg handles MP3/M4A/WebM."""
    if not raw:
        raise ValueError("Empty audio")
    try:
        with sf.SoundFile(io.BytesIO(raw)) as f:
            sr=f.samplerate
            if sr < 4000 or sr > 192000 or f.channels > 16:
                raise ValueError("Unsupported sampling rate or channels")
            if len(f)/sr > max_seconds:
                raise ValueError(f"Recording exceeds {max_seconds} seconds")
            arr=f.read(dtype="float32", always_2d=True).mean(axis=1)
        if sr != SR:
            g=math.gcd(sr,SR)
            arr=signal.resample_poly(arr,SR//g,sr//g)
    except (sf.LibsndfileError, RuntimeError):
        cmd=["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-threads","1",
             "-i","pipe:0","-t",str(max_seconds+1),"-vn","-ac","1","-ar",str(SR),
             "-f","f32le","pipe:1"]
        result=subprocess.run(cmd,input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=25,check=False)
        if result.returncode!=0:
            raise ValueError("Unreadable or unsupported audio")
        arr=np.frombuffer(result.stdout,dtype="<f4")
        if len(arr)>SR*max_seconds: raise ValueError(f"Recording exceeds {max_seconds} seconds")
    arr=np.asarray(arr,dtype=np.float32)
    if not len(arr) or not np.isfinite(arr).all(): raise ValueError("Invalid audio samples")
    return arr

def quality(x):
    seconds=len(x)/SR
    rms=float(np.sqrt(np.mean(x*x)))
    clip_fraction=float(np.mean(np.abs(x)>=.995))
    n=len(x)//320
    energy=np.sqrt(np.mean(x[:n*320].reshape(n,320)**2,axis=1)) if n else np.array([rms])
    active=float(np.mean(energy>max(0.002,float(np.max(energy))*.05)))
    reasons=[]
    if seconds<2: reasons.append("At least two seconds of audio required")
    if rms<.002 or active<.15: reasons.append("Too quiet or mostly silent")
    if clip_fraction>.03: reasons.append("Severe clipping")
    return {"duration_seconds":round(seconds,3),"rms":round(rms,6),
            "active_frame_fraction":round(active,4),"clipping_fraction":round(clip_fraction,5),
            "usable":not reasons,"warnings":reasons,
            "note":"Energy-based checks; not a speech or noise classifier."}

def segment(x, start=None):
    if len(x)>=CLIP_SAMPLES:
        at=(len(x)-CLIP_SAMPLES)//2 if start is None else min(max(int(start),0),len(x)-CLIP_SAMPLES)
        return x[at:at+CLIP_SAMPLES]
    return np.pad(x,(0,CLIP_SAMPLES-len(x)))

@lru_cache(maxsize=2)
def filters(mel):
    freq=np.linspace(0,SR/2,N_FFT//2+1,dtype=np.float32)
    hz=lambda m:700*(10**(m/2595)-1)
    mel_fn=lambda f:2595*np.log10(1+f/700)
    centers=hz(np.linspace(mel_fn(0),mel_fn(SR/2),BANDS+2)) if mel else np.linspace(0,SR/2,BANDS+2)
    f=np.maximum(0,np.minimum((freq[None,:]-centers[:-2,None])/(centers[1:-1,None]-centers[:-2,None]),
                           (centers[2:,None]-freq[None,:])/(centers[2:,None]-centers[1:-1,None])))
    f/=np.maximum(f.sum(axis=1,keepdims=True),1e-10)
    return f.astype(np.float32)

WINDOW=signal.windows.hann(400,sym=False).astype(np.float32)
WINDOW=np.pad(WINDOW,(56,56))

def features(x, start=None):
    """Return 2x64xFRAMES image and fixed-vector features for random forest."""
    x=segment(x,start)
    frames=np.lib.stride_tricks.sliding_window_view(x,N_FFT)[::HOP]
    power=np.abs(fft.rfft(frames*WINDOW,axis=-1))**2
    logbands=[]
    for mel in (True,False):
        p=power @ filters(mel).T
        db=10*np.log10(np.maximum(p,1e-10))
        db=np.maximum(db-db.max(),-80)
        logbands.append(db.astype(np.float32))
    # 2 channels preserve both perceptually-spaced and linear spectral details.
    image=np.stack([b.T/40+1 for b in logbands]).astype(np.float32)
    # MFCC, LFCC and first-order temporal variation. Exclude pure padding frames for stats.
    active=power.sum(axis=1)>1e-8
    if not active.any(): active[:]=True
    coeff=[]
    for b in logbands:
        c=dct(b,type=2,axis=1,norm="ortho")[:,:32]
        use=c[active]; delta=np.diff(c,axis=0)[active[1:] & active[:-1]]
        if len(delta)==0: delta=np.zeros((1,32),dtype=np.float32)
        coeff.extend([use.mean(axis=0),use.std(axis=0),np.abs(delta).mean(axis=0)])
    vector=np.concatenate(coeff).astype(np.float32)
    return image,vector

def windows(x,limit=7):
    if len(x)<=CLIP_SAMPLES: return [None]
    n=min(limit,max(1,int(np.ceil((len(x)-CLIP_SAMPLES)/(SR*2)))+1))
    return list(np.linspace(0,len(x)-CLIP_SAMPLES,n,dtype=int))
