"""Generate training-only channel variants; use identical transforms in both classes."""
import argparse, hashlib, json, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import signal
from .audio import decode,features,PREPROCESS_VERSION,SR
from .prepare import tar_items
from collections import Counter
def convert(item):
    uid,sp,attack,label,raw=item
    x=decode(raw,max_seconds=180)
    rng=np.random.default_rng(int(hashlib.sha256(uid.encode()).hexdigest()[:8],16))
    mode=int(rng.integers(0,4))
    if mode in (0,1):
        # Simulate narrow-band and low-bitrate channels (not a codec implementation).
        factor=2 if mode==0 else 3
        x=signal.resample_poly(signal.resample_poly(x,1,factor),factor,1).astype(np.float32)
        x=np.round(np.clip(x,-1,1)*(127 if mode==0 else 511))/(127 if mode==0 else 511)
    elif mode==2:
        # Band limitation and mild reverberation.
        sos=signal.butter(4,[150,3500],btype="bandpass",fs=SR,output="sos")
        x=signal.sosfilt(sos,x).astype(np.float32);delay=240
        if len(x)>delay:x[delay:]+=x[:-delay]*.18
    else:
        # Moderate background noise and gain.
        noise=rng.normal(0,1,len(x)).astype(np.float32)
        rms=np.sqrt(np.mean(x*x));x=x+noise*rms/(10**(float(rng.uniform(18,30))/20))
        x*=float(rng.uniform(.6,1.2))
    x=np.clip(x,-1,1).astype(np.float32);im,vec=features(x)
    return uid+"-channel",sp,attack,label,hashlib.sha256(raw).hexdigest(),im.astype(np.float16),vec,mode
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="data");p.add_argument("--workers",type=int,default=6);a=p.parse_args()
    root=Path(a.data);out=root/"cache"/"asv5-augment";out.mkdir(exist_ok=True,parents=True)
    cnt=Counter();modes=Counter();chunks=[]; rows=[]
    # All genuine originals plus deterministic ~1/3 spoof sample.
    src=tar_items(sorted(root.glob("asv5-train-*.partial.tar")),root/"asv5_protocols.tar","train")
    source=(r for r in src if r[3]==0 or int(hashlib.sha256(r[0].encode()).hexdigest()[:8],16)%3==0)
    def flush():
        fn=out/f"chunk-{len(chunks):04d}.npz"
        np.savez(fn,uid=np.array([r[0] for r in rows]),speaker=np.array([r[1] for r in rows]),attack=np.array([r[2] for r in rows]),
          y=np.array([r[3] for r in rows]),sha256=np.array([r[4] for r in rows]),images=np.stack([r[5] for r in rows]),vectors=np.stack([r[6] for r in rows]))
        chunks.append(fn.name);rows.clear()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        while True:
            batch=list(itertools.islice(source,128))
            if not batch:break
            for r in ex.map(convert,batch,chunksize=4):
                rows.append(r);cnt[str(r[3])]+=1;modes[str(r[7])]+=1
                if len(rows)>=512:flush()
                if sum(cnt.values())%2000==0:print(sum(cnt.values()),flush=True)
    if rows:flush()
    metadata={"source":"asv5","split":"train","recordings":sum(cnt.values()),"class_counts":dict(cnt),"transform_counts":dict(modes),"chunks":chunks,
              "preprocessing":PREPROCESS_VERSION,"note":"Channel-augmented training variants only; not unique utterances or real codecs."}
    (out/"manifest.json").write_text(json.dumps(metadata,indent=2));print(metadata,flush=True)
if __name__=="__main__":main()
