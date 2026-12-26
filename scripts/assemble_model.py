from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
cfg=json.loads((root/'artifacts/decision-v3.json').read_text());a=cfg['asset']
file=root/'artifacts/ishiki-int8.onnx';tmp=file.with_suffix('.tmp')
try:
    with tmp.open('wb') as f:
        for i in range(a['parts']):f.write((root/'browser/dist/models'/f'ishiki-{i}.bin').read_bytes())
    with tmp.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    if sha!=a['sha256'] or tmp.stat().st_size!=a['bytes']:raise RuntimeError('Model asset verification failed')
    tmp.replace(file)
    print('Verified and assembled',file)
finally:tmp.unlink(missing_ok=True)
