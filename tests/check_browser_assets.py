"""Check that published inference assets match the pinned release manifest."""
from pathlib import Path
import hashlib
import json
root = Path(__file__).resolve().parents[1] / 'browser' / 'dist'
models = root / 'models'
config = json.loads((models / 'decision.json').read_text())
asset = config['asset']
h = hashlib.sha256()
size = 0
for i in range(asset['parts']):
    data = (models / f'ishiki-{i}.bin').read_bytes()
    h.update(data)
    size += len(data)
assert size == asset['bytes'], (size, asset['bytes'])
assert h.hexdigest() == asset['sha256'], h.hexdigest()
parts = json.loads((models / 'ecapa.json').read_text())['parts']
assert all((models / f'ecapa-{i}.bin').stat().st_size > 0 for i in range(parts))
assert (root / 'vendor' / 'ort-wasm-simd-threaded.wasm').stat().st_size > 0
print(f'PASS: pinned detector checksum ({size:,} bytes), {parts} ECAPA parts and WebAssembly runtime')
