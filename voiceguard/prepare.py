"""Create feature caches from verified public corpus bytes and official splits."""
import argparse, hashlib, io, json, os, tarfile, time
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .audio import decode, features, PREPROCESS_VERSION

LABEL={"bonafide":0,"spoof":1}

def transform(item):
    uid,speaker,attack,label,raw=item
    try:
        x=decode(raw,max_seconds=180)
        if len(x)<800 or not np.isfinite(x).all():
            return None
        im,vec=features(x)
        return uid,speaker,attack,label,hashlib.sha256(raw).hexdigest(),im.astype(np.float16),vec
    except (ValueError,RuntimeError,OverflowError) as e:
        return (uid,str(e))

def parquet_items(path, split, limit):
    import pyarrow.parquet as pq
    p=pq.ParquetFile(path)
    # Choose samples by class + synthesis method across the entire split, never by a prefix.
    if limit:
        meta=p.read(columns=["key","system_id"]).to_pandas()
        groups=meta.groupby(["key","system_id"],dropna=False)
        rng=np.random.default_rng(42); ids=[]
        for g,df in groups:
            k=min(len(df),max(1,round(limit*len(df)/len(meta))))
            ids.extend(rng.choice(df.index,k,replace=False).tolist())
        selected=set(ids)
    else: selected=None
    index=0
    for batch in p.iter_batches(batch_size=128,columns=["speaker_id","audio_file_name","system_id","key","audio"]):
        for row in batch.to_pylist():
            i=index;index+=1
            if selected is not None and i not in selected:continue
            key=row["key"]
            label=int(key) if isinstance(key,int) else LABEL[key]
            audio=row["audio"]
            if audio.get("bytes") is None:raise RuntimeError("Missing embedded audio bytes")
            yield row["audio_file_name"],row["speaker_id"],str(row["system_id"]),label,audio["bytes"]

def tar_items(paths, protocol, split):
    names={"train":"ASVspoof5.train.tsv","dev":"ASVspoof5.dev.track_1.tsv","test":"ASVspoof5.eval.track_1.tsv"}
    with tarfile.open(protocol) as p:
        rows={a[1]:(a[0],a[-3],LABEL[a[-2]]) for line in p.extractfile(names[split]) if (a:=line.decode().split()) and len(a)==10}
    for path in paths:
        with tarfile.open(path,"r:") as t:
            # Some files are intentionally byte-range prefixes, not complete archives.
            # The final truncated member is never decoded or counted.
            try:
                for member in t:
                    if not member.isfile() or not member.name.endswith(".flac"):continue
                    uid=Path(member.name).stem
                    if uid not in rows:continue
                    if member.offset_data+member.size>path.stat().st_size:break
                    speaker,attack,label=rows[uid]
                    raw=t.extractfile(member).read()
                    if len(raw)==member.size:yield uid,speaker,attack,label,raw
            except (tarfile.ReadError,EOFError):
                if ".partial." not in path.name:raise

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",choices=["asv19","asv5"],required=True)
    p.add_argument("--split",choices=["train","dev","test"],required=True)
    p.add_argument("--output",default="data/cache")
    p.add_argument("--data",default="data")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--limit",type=int,default=0)
    args=p.parse_args()
    d=Path(args.data);out=Path(args.output)/f"{args.source}-{args.split}";out.mkdir(parents=True,exist_ok=True)
    if args.source=="asv19":
        paths=[d/f"asv19-{args.split}.parquet"]
        items=parquet_items(paths[0],args.split,args.limit)
    else:
        paths=sorted(d.glob(f"asv5-{args.split}-*.partial.tar"))
        if not paths:raise FileNotFoundError("No complete range downloads available")
        items=tar_items(paths,d/"asv5_protocols.tar",args.split)
    # Chunk cache prevents memory growth and provides recoverable audit evidence.
    t=time.time(); chunks=[];meta=[]; images=[];vecs=[]; errors=[]; seen=set()
    def flush():
        if not meta:return
        fn=out/f"chunk-{len(chunks):04d}.npz"
        np.savez(fn,images=np.stack(images),vectors=np.stack(vecs),
                  uid=np.array([r[0] for r in meta]),speaker=np.array([r[1] for r in meta]),
                  attack=np.array([r[2] for r in meta]),y=np.array([r[3] for r in meta],dtype=np.int64),
                  sha256=np.array([r[4] for r in meta]))
        chunks.append(fn.name);meta.clear();images.clear();vecs.clear()
    counts=Counter(); attack_counts=Counter(); speakers=set(); total=0
    # Executor.map in Python versions below 3.14 queues all items: use bounded batches.
    import itertools
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        while True:
            batch=list(itertools.islice(items,128))
            if not batch:break
            for r in ex.map(transform,batch,chunksize=4):
                if r is None:errors.append("too short");continue
                if len(r)==2:errors.append(list(r));continue
                uid,speaker,attack,label,sha,im,vec=r
                if uid in seen:raise ValueError(f"duplicate ID: {uid}")
                seen.add(uid); meta.append((uid,speaker,attack,label,sha));images.append(im);vecs.append(vec)
                counts[str(label)]+=1;attack_counts[attack]+=1;speakers.add(speaker);total+=1
                if len(meta)>=512:flush()
                if total%1000==0:print(args.source,args.split,total,"clips",round(time.time()-t,1),"s",flush=True)
    flush()
    if len(counts)!=2:raise ValueError(f"Both classes required: {counts}")
    manifest={"source":args.source,"split":args.split,"preprocessing":PREPROCESS_VERSION,
              "recordings":total,"class_counts":dict(counts),"attacks":dict(attack_counts),
              "speakers":len(speakers),"files":[{"name":x.name,"bytes":x.stat().st_size} for x in paths],
              "chunks":chunks,"decode_errors":len(errors),"error_examples":errors[:20],
              "sampling":"official split; stratified by label and attack" if args.limit else "all complete records in supplied files",
              "seconds":round(time.time()-t,2)}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2),flush=True)
if __name__=="__main__":main()
