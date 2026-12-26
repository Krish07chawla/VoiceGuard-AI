#!/usr/bin/env bash
# Run in project root. Downloads labelled benchmarks from pinned dataset revisions.
set -euo pipefail
mkdir -p data
base19=https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA/resolve/aea92dd83a9c56e070c0b1e9f02e7c0d96216a4c/data
base5=https://huggingface.co/datasets/jungjee/asvspoof5/resolve/5d4b1565bc0e3e79343af0b5eacc0ea395405d59
get(){ [[ -f "$2" ]] || python scripts/download.py "$@"; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
get "$base5/ASVspoof5_protocols.tar" data/asv5_protocols.tar
for code in aa ab ac ad ae; do
 case "$code" in aa) size=536870912;; ab|ac) size=1073741824;; ad|ae) size=2147483648;; esac
 get "$base5/flac_T_$code.tar" "data/asv5-train-$code.partial.tar" "$size"
done
get "$base5/flac_D_aa.tar" data/asv5-dev-aa.partial.tar 268435456
get "$base5/flac_E_aa.tar" data/asv5-test-aa.partial.tar 536870912
for split in train dev test; do python -m voiceguard.prepare --source asv5 --split "$split" --workers 4; done
for split in train dev test; do
 case "$split" in train) hf=train;lim=0;; dev) hf=validation;lim=6000;; test) hf=test;lim=8000;; esac
 get "$base19/$hf-00000-of-00001.parquet" "data/asv19-$split.parquet"
 python -m voiceguard.prepare --source asv19 --split "$split" --limit "$lim" --workers 4
 # Keep downloaded data unless you choose to remove it to recover disk space.
done
