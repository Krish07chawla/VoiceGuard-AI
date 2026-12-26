#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
base=https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/SCDF/resolve/98d549bbe56edd0842756110991836dba6f63031/data
for i in 0 6 23 36 40 49 58 75; do
 printf -v shard '%05d' "$i"
 [[ -f "data/scdf-$i.parquet" ]] || python scripts/download.py "$base/test-$shard-of-00086.parquet" "data/scdf-$i.parquet"
done
python -m voiceguard.eval_scdf data
