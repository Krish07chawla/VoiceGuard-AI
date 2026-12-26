# VoiceGuard AI v3
**Audio authenticity screening and speaker verification** with a private browser workbench and self-hostable FastAPI service.

This is a research-grade portfolio project with a measured release policy. It is not a certified forensic system or a guarantee of authenticity.

## What changed
VoiceGuard v2's custom Random Forest + SpectralCNN, trained on 59,310 distinct recordings across ASVspoof 2019 and ASVspoof 5, is retained as a reproducible baseline. Its limited modern-spoof performance motivated the upgrade.

V3 evaluates several pretrained speech detectors, selects the compact Ishiki Labs 86.8M checkpoint, exports its frozen scoring pipeline to ONNX and dynamically quantizes MatMul/Gemm weights to INT8. It fits a **new logistic calibration** on 202 labeled ASVspoof 5 development recordings selected by speaker. Neural weights are sourced from the published checkpoint, **not trained from scratch by this project**. Development records may overlap the checkpoint's own training/development sources; the fresh evaluation subset is separate.

The web model is SHA-256-pinned (artifacts/decision-v3.json). Browser WebAssembly and Python ONNX Runtime execute identical fixed-window weights; overlapping 64,600-sample windows cover the entire recording. The median raw score is calibrated. Likely genuine requires calibrated synthetic score ≤0.20 with no strongly synthetic window; likely synthetic requires median score ≥0.80. Middle-band or conflicting evidence is inconclusive. Bad audio receives no score. Scores reflect evidence, not verified real-world probabilities.

## Features
- Upload WAV, MP3, M4A, FLAC and WebM (browser codec support varies), microphone recording and bounded live screening.
- Authenticity assessment, waveform, log-mel spectrogram, window evidence and basic signal-quality checks.
- Two-voice comparison using SpeechBrain ECAPA-TDNN embeddings and cosine similarity. A combined result requires a likely genuine reference.
- PDF report; transcript scam indicators; responsive interface; measured model dashboard.
- Local REST API + OpenAPI; unpacked Chrome extension. Static hosted edition runs in the browser and **does not expose a public REST endpoint**.
- No raw corpus audio, personal audio, credentials or API tokens included.

## Run locally in VS Code
Python 3.12, FFmpeg installed on PATH.

    python -m venv .venv
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn voiceguard.api:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000 and http://127.0.0.1:8000/docs. First detection reassembles and checks the 112,343,148-byte ONNX model from packaged browser shards. First speaker verification loads the identical bundled ECAPA ONNX model used by the browser. For standalone evaluation before starting the API, run python scripts/assemble_model.py.

Docker:

    docker build -t voiceguard .
    docker run --rm -p 7860:7860 voiceguard

Browser-only inference:

    python -m http.server 8000 --directory browser/dist

Open http://127.0.0.1:8000. First analysis downloads the detector (~107 MiB) and runtime; comparison also loads ECAPA (~80 MiB). Detection runs in a Web Worker. Low-memory phones may fail cleanly rather than silently use a weaker model.

## REST API

    curl -X POST http://127.0.0.1:8000/api/v1/detect -F "file=@recording.wav"
    curl -X POST http://127.0.0.1:8000/api/v1/verify -F "reference=@reference.wav" -F "probe=@probe.wav"
    curl http://127.0.0.1:8000/api/v1/metrics

POST /api/v1/report returns PDF. POST /api/v1/scam accepts JSON transcript. Optional server-only OPENAI_API_KEY enables transcript-only assistance with explicit consent. Acoustic inference needs no ChatGPT API token.

## Measured upgrade

| Same 400 ASVspoof 5 eval recordings | V2 | V3 |
|---|---:|---:|
| Balanced accuracy (binary threshold 0.5) | 61.00% | 92.75% |
| ROC-AUC | 67.66% | 99.02% |
| EER approx. | 41.00% | 4.50% |
| Conclusive coverage | 34.50% | 90.50% |
| Synthetic clips passed as genuine | 15/200 | 6/200 |
| Genuine clips flagged synthetic | 18/200 | 3/200 |
| Inconclusive | 262/400 | 38/400 |

## Evaluation and reproducibility
evaluation/ contains exact sample manifests and recording-level scores; no raw audio. artifacts/metrics-v3.json contains measured metrics and comparison on the same test subset. See docs/V3-EVALUATION.md.
- ASVspoof 5 eval: balanced 400-recording sample from complete entries in a 256 MiB prefix of archive E_ac, selected with seed 29126. Not a full test-corpus evaluation.
- Hindi/Punjabi: separate-source FLEURS (real) and IndicSynth (fake) research pilot. Different recording conditions and data sources limit interpretation, not a matched corpus. Binary balanced accuracy: Hindi 81.25%, Punjabi 76.25%; false genuine acceptance 8/40 and 10/40 synthetic clips respectively. Language-specific production readiness is **not established**.
- Speaker: independently sampled 312 genuine-speech pairs from 100 speakers, 96.79% balanced accuracy and approximate 3.85% EER. Pairs correlate; not a full spoof-aware speaker verification benchmark.

Original v2 training scripts remain (docs/README-v2-baseline.md). For v3, reproduce score fitting with:

    python -m scripts.evaluate_v3 --manifest evaluation/calibration-manifest.json --pcm PATH_TO_PCM --model artifacts/ishiki-int8.onnx --fit-development --output calibration-reproduction.json
    python -m scripts.evaluate_v3 --manifest evaluation/fresh.json --pcm PATH_TO_PCM --model artifacts/ishiki-int8.onnx --output test-reproduction.json

Prepare 16 kHz mono little-endian float32 PCM using published corpora and IDs in manifests. scripts/export_ishiki_reference.py documents conversion from pinned checkpoint; scripts/quantize_ishiki.py documents per-tensor INT8 conversion. Export requires torch, safetensors and onnx. Reproducibility can vary across library versions/hardware.

## Why logistic calibration?
Sigmoid maps one raw score to [0,1] after a fitted affine transform. Balanced logistic regression fits slope and intercept on development labels only. For v2 training, BCEWithLogitsLoss is numerically stable, equivalent to binary log loss on sigmoid logits; two-output softmax is also valid but unnecessary for a single binary logit. Tanh maps to [-1,1], not a direct binary probability. A large dataset helps only if labels, splits, class coverage and challenge diversity are sound.

## Deployment and limitations
Static site deploys on HTTPS hosting; audio stays on device. Local API requires separate CPU infrastructure, HTTPS, authentication, rate limiting, resource monitoring and security review before external production usage. Included development rate limit is not distributed protection. Browser extension: run python scripts/build_extension.py then load extension-build/ in Chrome developer mode. Store publishing and broad device validation are pending.

No detector can promise zero errors. Unseen generators, telephony, codecs, background sound, non-speech, languages and adversarial edits can defeat classifiers. Near-real-time screening is device-dependent, not a hard real-time guarantee. Independently verify urgent and financial requests. Use data only with authorization and proper dataset licenses. Review the code and provenance before presenting it to interviewers.
