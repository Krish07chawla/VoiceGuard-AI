# VoiceGuard AI
**Audio authenticity screening and speaker verification** — an experimental ML system with a privacy-first browser interface and a fully independent Python API.

> Scores are model evidence, not proof of identity or authenticity. A voice may sound natural and still be synthetic. The system may abstain.

## Project at a glance
- Custom Random Forest using MFCC/LFCC summary and delta features, and a two-channel depthwise spectral CNN trained on **59,310 distinct recordings**.
- ASVspoof 2019 LA and ASVspoof 5 (2024): real labels, class/source-balanced loss, disjoint source-scoped speaker identities and distinct audio hashes across splits.
- Separate development model selection, calibration and held-out evaluation. A 72,932-example augmentation experiment was actually trained; it lost on the predeclared development criterion, so the original model was retained.
- Independent external challenge: sampled SCDF 2025, including XTTSv2, OpenVoice v2, F5-TTS and DDDM-VC.
- ECAPA-TDNN pretrained speaker embeddings; cosine similarity threshold selected on development genuine pairs.
- Portable ONNX/WASM inference and random forest tree traversal in JavaScript, with actual weights. No audio upload in browser mode.
- FastAPI server; audio file upload, live mic, four-second streaming screens, waveform, spectrogram, combined assessment, PDF, transcript scam assistant, model benchmark dashboard, self-hostable developer API. Browser format support is device-dependent.

## Measured results (not a guaranteed accuracy)
| Held-out test | Clips | Balanced accuracy @ 0.5 | ROC-AUC | Approx. EER |
| --- | ---: | ---: | ---: | ---: |
| ASVspoof 2019 LA | 8,002 | 82.74% | 93.15% | 14.64% |
| ASVspoof 5 | 4,352 | 64.86% | 72.39% | 35.77% |
| SCDF 2025 sampled | 3,578 | 86.29% | 98.98% | 2.81% |

The SCDF subset comprises 750 bona fide and 2,828 synthetic recordings in five languages; it is **not the entire corpus**. Sampling is order-dependent across eight selected shards. SCDF is acoustically different from realistic in-the-wild telephone calls. The observed 0% empirical fake-pass rate applies only to this sampled test and strict abstention policy (60.96% conclusive coverage); it is not a promise of safety.

On modern ASVspoof 5, the selective policy had 37.78% conclusive coverage, 5.96% fake pass rate and 7.79% real flag rate. The project therefore avoids forcing a binary label on low-evidence cases. AASIST-L was benchmarked on a matched 300-clip ASVspoof 5 subset: balanced accuracy 56.0% vs 62.33% for the custom ensemble. It is a benchmark, not a deployed detector.

Speaker verification: 312 held-out genuine speech pairs from 100 speakers; 96.79% balanced accuracy, approximate EER 3.85%. Pairs are correlated and this is not a full spoof-aware speaker verification benchmark.

## Run locally (VS Code)
Python 3.12 recommended. Install FFmpeg on your operating system and ensure it is on PATH.
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
uvicorn voiceguard.api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 and http://127.0.0.1:8000/docs. The selected model weights are included. ECAPA files are included as local copies; they are loaded only on comparison.

Docker:
```bash
docker build -t voiceguard .
docker run --rm -p 7860:7860 voiceguard
```
The browser build is independently deployable to static HTTPS hosting from **browser/dist**. Try locally with `python -m http.server 8000 --directory browser/dist`. First use downloads models; ECAPA takes ~81 MB plus runtime. Microphone permission is needed for recording; model inference stays on-device.

## API
```bash
curl -X POST http://127.0.0.1:8000/api/v1/detect -F "file=@recording.wav"
curl -X POST http://127.0.0.1:8000/api/v1/verify -F "reference=@reference.wav" -F "probe=@probe.wav"
curl http://127.0.0.1:8000/api/v1/metrics
```
POST /api/v1/report returns PDF. POST /api/v1/scam accepts JSON transcript. Optional OPENAI_API_KEY enables transcript-only LLM help with explicit consent. No API token is needed for acoustic inference or rules-based scam screening. Never place tokens in frontend code.

## Reproduce training (Colab or Linux)
Read source dataset licenses and permitted uses before downloading. Allow substantial disk space (15–25 GB or more); do not commit raw audio.
```bash
bash scripts/prepare_data.sh
python -m voiceguard.train --epochs 8 --batch-size 96 --workers 4 --out artifacts/reproduced
# optional second experiment:
python -m voiceguard.augment --workers 4
python -m voiceguard.train --augment --epochs 7 --out artifacts/augmented-reproduced
bash scripts/evaluate_scdf.sh
```
Train on Colab GPU if assigned; `--device auto` uses CUDA when available. The delivered weights were trained on CPU. See docs/manifests and logs for actual corpus counts and runs. Reproducibility can vary with library versions and GPU kernels.

## Architecture
16 kHz mono → quality gates → 4 s centre crop → 512-point periodic-window STFT (20 ms hop) → 64-band log-mel and linear filters. RF uses 192-dimensional MFCC/LFCC features; CNN learns spectral patterns. Average their scores, then use logistic calibration. Choice and thresholds were fitted on separate development portions, not on test data. Run the ECAPA speaker branch independently; fuse its match with authenticity evidence only if the reference is likely genuine. Otherwise flag an untrusted reference.

**Sigmoid** maps one binary logit to [0,1]; BCEWithLogitsLoss is stable because it combines sigmoid and log loss internally. Two-class softmax is valid but unnecessary here; tanh is [-1,1] and does not directly express a binary probability. Loss weights counter class/source imbalance without duplicating scarce original clips. Data augmentation is an experiment, not new unique recordings.

## Limits & next steps
- ASVspoof 5 is an actual archive-prefix subset, not all of its very large corpus. SCDF is independently sampled. Neither benchmark proves real-world performance.
- Deepfake-Eval-2024 requires authorized access and is intended for evaluation, not training. Apply through the authors, evaluate only after access.
- Hindi/Punjabi audio can be uploaded; no independently labelled Hindi or Punjabi test set was obtained. Do not claim validated language performance.
- Some browser codecs or mobile devices may not support decoding or large WASM memory. The Python API uses FFmpeg for broader compatibility.
- Browser four-second windows are experimental near-real-time screening, not a hard real-time system. Public REST service requires a separate CPU host.
- No raw dataset or personal voice recording is bundled. Model sources and licenses remain credited (see docs/SOURCES.md).
- Not for automated financial, forensic or legal decisions. Verify important requests independently.

### Browser extension (unpacked development build)
Run `python scripts/build_extension.py`, then Chrome → Extensions → Developer mode → Load unpacked → `extension-build/`. This creates an offline workbench opened by clicking the extension icon. It does not silently record browser tabs or calls. Extension-store publishing and validation on Chrome are still pending.

### Interview preparation
See docs/INTERVIEW.md. Review and run the project before representing what you personally implemented.
