<div align="center">

# VoiceGuard AI

### Find the matching voice. Screen suspicious audio. Keep recordings on-device.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20VoiceGuard-087f80?style=for-the-badge&logo=netlify&logoColor=white)](https://voiceguard-ai-o84v.netlify.app/)
[![Release](https://img.shields.io/badge/Release-v3.2-18354a?style=for-the-badge)](#project-overview)
[![Inference](https://img.shields.io/badge/Inference-ONNX%20Runtime%20Web-3458a2?style=for-the-badge)](#architecture)

**[Try the live website](https://voiceguard-ai-o84v.netlify.app/) · [Watch the feature test](#feature-testing-video) · [Watch the problem story](#problem-story-video) · [Run locally](#run-locally)**

</div>

---

## Project overview

VoiceGuard AI is a browser-based audio-forensics research workbench for comparing voice recordings and screening possible synthetic speech. A person can upload a single trusted reference, submit up to **50 questioned recordings**, and receive ranked speaker-similarity results. A separate detector evaluates evidence of audio synthesis, and a transcript-based assistant highlights common scam indicators.

The website runs its acoustic models locally using WebAssembly and ONNX Runtime. Voice recordings do not need to be sent to a remote inference service. The first analysis downloads the models; subsequent analyses reuse the loaded models in the browser session.

> **Research and decision support, not identity proof or a certified forensic system.** A cloned voice can resemble its target in a speaker verifier, and a modern synthetic voice can evade the detector. Always independently verify sensitive requests.

## Video demos

Click a preview or video link to open the original MP4 directly. Depending on your browser, it will play or download; open the downloaded file to watch it. Both originals are also in the [media folder](media/).

### Feature testing video

[![Play the live feature-testing walkthrough](media/feature-testing-preview.jpg)](https://raw.githubusercontent.com/Krish07chawla/VoiceGuard-AI/main/media/feature-testing.mp4)

**[Watch or download the full test video (3:20)](https://raw.githubusercontent.com/Krish07chawla/VoiceGuard-AI/main/media/feature-testing.mp4)** · [Open website](https://voiceguard-ai-o84v.netlify.app/)

Recorded against the actual Netlify deployment. The walkthrough shows genuine model results, including a known synthetic recording that the detector misclassified. It covers the speaker-matching workflow, batch capacity, animated progress, file formats, detector reports, Hindi and Punjabi samples, virtual microphone, live screening, scam assessment, benchmarks and mobile layout. It is a captioned screen recording without narration.

<details>
<summary><strong>Video chapters</strong></summary>

| Time (approx.) | What is demonstrated |
|---|---|
| 0:08 | Reference upload and multi-file speaker match |
| 0:17 | Live processing progress and estimated time |
| 0:30 | Ranked similarity results and CSV export |
| 0:40 | 50-file limit and cancellation |
| 0:53 | Genuine WAV audio detection |
| 1:16 | PDF report, waveform and spectrogram |
| 1:24 | Known synthetic Muse AI false negative |
| 1:36 | M4A codec support and silence rejection |
| 1:56 | Hindi and Punjabi genuine speech samples |
| 2:14 | Virtual microphone recording and live screening |
| 2:45 | Scam assistant and benchmark dashboard |
| 3:02 | Responsive mobile layout |

</details>

### Problem story video

[<img src="media/problem-story-preview.jpg" width="230" alt="Watch the VoiceGuard AI problem-story video">](https://raw.githubusercontent.com/Krish07chawla/VoiceGuard-AI/main/media/problem-story.mp4)

**[Watch the problem and use-case video (1:15)](https://raw.githubusercontent.com/Krish07chawla/VoiceGuard-AI/main/media/problem-story.mp4)**

This illustrative dramatization explains why cloned-voice scams and unfamiliar audio are a problem, and how speaker matching and audio screening could assist a human reviewer. The depicted police investigation, mock app graphics and example confidence scores are fictional: they are **not** actual law-enforcement outcomes or evaluation results. The first video is the evidence of the real implementation.

## The problem and the approach

| Problem | VoiceGuard AI approach |
|---|---|
| A familiar-sounding voice is no guarantee of identity | Compare speaker embeddings with a trusted, consented reference |
| Searching multiple recordings manually is slow | Batch process up to 50 recordings, rank similarities and allow playback |
| Cloned voices can sound convincingly human | Provide calibrated authenticity evidence and an inconclusive outcome when appropriate |
| Silence, poor quality and compression can mislead analysis | Gate low-quality recordings before model inference |
| Voice scams exploit urgency and trust | Flag transcript indicators and recommend independent verification |
| Voice is sensitive biometric information | Process audio locally in the browser; do not require a remote speech API |

## Key features

| Capability | Implementation |
|---|---|
| **Batch speaker matching (primary feature)** | One trusted reference, up to 50 candidates, cosine similarity, ranked results, CSV export |
| Progress and cancellation | Actual processed-file count, liquid-fill percentage, estimated remaining time, stop after current recording |
| Audio authenticity screening | Ishiki compact detector, overlapping windows, calibrated synthetic/genuine scores |
| Audio input | WAV, MP3, M4A, FLAC and WebM, subject to browser codec support; microphone recording |
| Live screening | Bounded streaming analysis windows; not hard real-time or continuous identity verification |
| Signal analysis | Seekable waveform, log-Mel spectrogram, silence and clipping checks |
| Language pilot | Experimental Hindi and Punjabi evaluation, disclosed separately |
| Reporting | Downloadable PDF detector report and speaker-match CSV |
| Scam assistant | Local transcript rules for pressure, transfers, credentials and secrecy |
| Performance dashboard | Recorded benchmarks, coverage, false accepts, false flags and limitations |
| Responsive UI | Desktop and mobile layouts; desktop recommended for model memory and download size |

## Architecture

```mermaid
flowchart TD
    A[Audio upload or microphone] --> B[Web Audio decoding and 16 kHz mono]
    B --> C{Quality checks}
    C -->|Insufficient| D[Reject audio / no score]
    C -->|Usable| E[Browser Web Worker]
    E --> F[ECAPA-TDNN speaker embeddings]
    E --> G[Ishiki 86.8M INT8 detector]
    F --> H[Cosine similarity against reference]
    H --> I[Rank up to 50 candidates and export CSV]
    G --> J[Overlapping windows + median score]
    J --> K[Logistic calibration + evidence policy]
    K --> L[Genuine / synthetic / inconclusive and PDF]
    B --> M[Waveform and log-Mel spectrogram]
    N[User-entered transcript] --> O[Local scam rules]
```

### Models and engineering

| Component | Purpose |
|---|---|
| SpeechBrain ECAPA-TDNN | Pretrained 192-dimensional speaker embeddings; cosine similarity |
| Ishiki-Deepfake-0.5 compact | Pretrained Wav2Vec2-XLS-R/AASIST-derived speech anti-spoofing checkpoint (86.8M parameters) |
| INT8 ONNX conversion | Reduces the detector asset from roughly 354 MB to 112 MB; CPU/WebAssembly inference |
| Logistic calibration | Fits a slope and intercept on 202 development recordings; applies sigmoid to an aggregated raw score |
| Random Forest + SpectralCNN (v2) | Separately trained baseline retained for historical experiments and reproducibility |

The published neural weights are **pretrained**, not trained from scratch by this project. Project work includes the v2 training pipeline, comparison of pretrained detectors, ONNX export and INT8 optimization, calibration, benchmark evaluation, browser UI, report generation, and deployment. See [evaluation notes](docs/V3-EVALUATION.md) and [model and corpus sources](docs/SOURCES.md).

<details>
<summary><strong>Why cosine similarity, sigmoid and abstention?</strong></summary>

Cosine similarity measures the direction of two speaker-embedding vectors, rather than loudness. It is not a probability of identity. Scores are ranked from highest to lowest using a development-selected pairwise threshold of approximately 0.334. That threshold has not been calibrated for 50-way identity searches.

The detector analyzes overlapping 64,600-sample (~4.04 s) windows, calculates the median raw synthetic score, then applies a fitted sigmoid. A single logit is sufficient for binary score calibration; two-logit softmax is also valid, whereas tanh produces values in [-1, 1], not directly a bounded synthetic score. A low median alone is not enough: a strongly synthetic window can veto a genuine decision.

- Likely genuine: calibrated synthetic score ≤ 0.20 without conflicting strong synthetic evidence.
- Likely synthetic: median calibrated synthetic score ≥ 0.80.
- Inconclusive: intermediate/conflicting evidence; insufficient-quality audio receives no score.

</details>

## Measured performance

### Speaker verification — primary workflow

| Metric | Held-out pair subset |
|---|---:|
| Evaluated pairs | 312 |
| Balanced accuracy | **96.79%** |
| ROC-AUC | 97.63% |
| Equal error rate (approx.) | 3.85% |

The subset contains correlated genuine-speech pairs from sampled ASVspoof 5 recordings. It is not a full spoof-aware speaker-recognition evaluation, nor a guarantee of identity. See [speaker metrics](browser/dist/models/speaker_metrics.json).

### Deepfake detection — research benchmark

Evaluated on the **same 400 ASVspoof 5 evaluation recordings** (200 genuine, 200 synthetic):

| Metric | V2 trained baseline | V3 calibrated pretrained model |
|---|---:|---:|
| Binary balanced accuracy at 0.5 | 61.00% | **92.75%** |
| ROC-AUC | 67.66% | **99.02%** |
| Approx. EER | 41.00% | **4.50%** |
| Conclusive coverage | 34.50% | 90.50% |
| Synthetic clips incorrectly passed as genuine | 15 / 200 | 6 / 200 |
| Genuine clips incorrectly flagged synthetic | 18 / 200 | 3 / 200 |
| Inconclusive | 262 / 400 | 38 / 400 |

These numbers come from a sampled archive prefix, not the full official ASVspoof 5 evaluation corpus; they must not be generalized to unseen generators. [Recorded evaluation and calibration](browser/dist/models/metrics-v3.json).

<details>
<summary><strong>Hindi and Punjabi — exploratory testing</strong></summary>

| Pilot | Clips | Balanced accuracy | Synthetic clips passed as genuine |
|---|---:|---:|---:|
| Hindi | 80 | 81.25% | 8 / 40 |
| Punjabi | 80 | 76.25% | 10 / 40 |

Genuine FLEURS and synthetic IndicSynth samples are from different sources, so source/recording confounds limit interpretation. IndicSynth was used for non-commercial research evaluation, not training; raw clips are not redistributed. Language-specific production readiness has not been established.

</details>

### Actual website test results

A live browser test used separate LibriSpeech utterances from two speakers, one silent file, a known synthetic Muse AI clip, and FLEURS language samples. Predictions were not edited.

| Test | Observed result |
|---|---|
| Same speaker (two independent utterances) | Ranked 1 and 2; cosine similarities 0.833 and 0.798 |
| Different speaker (three clips) | All below pairwise threshold (0.094, 0.088, 0.083) |
| Silent clip | Skipped; no speaker embedding / authenticity verdict |
| Capacity and stop control | 50 accepted, 51st rejected; canceled after 3 of 50 processed |
| Genuine English WAV/M4A | Likely genuine |
| Known Muse AI-generated MP3 | **False negative: 99.9% genuine score** |
| Genuine Hindi and Punjabi examples | Likely genuine (one clip each; not a language benchmark) |
| Microphone/live screening | Successful with a virtual microphone playing a known clip |
| Exports and UI | PDF/CSV downloaded, waveform/spectrogram, scam rules, dashboard, responsive layout checked |

[Full recorded test output](docs/demo-test-results.json) · [Example speaker CSV](docs/demo-speaker-results.csv) · [Example detector PDF](docs/demo-detector-report.pdf)

## Technology stack

- **Frontend:** HTML, CSS, JavaScript, Web Audio API, MediaRecorder, Canvas, Web Workers
- **Browser inference:** ONNX Runtime Web / WebAssembly
- **Model experiments:** Python, PyTorch, scikit-learn, ONNX, FFmpeg
- **Speaker model:** ECAPA-TDNN / SpeechBrain
- **Deepfake model:** Ishiki-Deepfake-0.5 compact / calibrated INT8 ONNX
- **Deployment:** Netlify static HTTPS hosting (Vercel configuration also provided)

## Run locally

No API token, GPU or paid backend is required for the public browser edition. Use Python 3.10+ to serve static files from the repository root:

```bash
git clone https://github.com/Krish07chawla/VoiceGuard-AI.git
cd VoiceGuard-AI
python -m http.server 8000 --directory browser/dist
```

Open [localhost:8000](http://localhost:8000). Prefer desktop Chrome or Edge; microphone permission is required only for recording/live screening. Do not open `index.html` by double-clicking it (`file://` prevents some browser APIs). First loading may take time: roughly 107 MiB for detection and 80 MiB for speaker embeddings, plus the runtime. The model shards are included so a local run does not need third-party inference APIs.

To verify the speaker batch UI with Node.js 18+ from the repository root:

```bash
node tests/batch-ui.cjs
```

This is a mocked unit-style regression test of selection, ranking UI, cancellation and progress; the feature video demonstrates real inference separately.

<details>
<summary><strong>Optional research and local backend workflow</strong></summary>

The Python research package, baseline artifacts, evaluation manifests and local FastAPI harness are included for reproducibility. These are not publicly exposed by the Netlify website. Earlier local experiments have a different interface and include an experimental extension; neither is required for the current website. See [research setup and reproduction](docs/RESEARCH-README.md) for dependencies and commands. Dataset audio must be obtained under the original licenses; the repository does not redistribute corpora or private recordings. Model export uses the pinned upstream checkpoints.

</details>

## Repository structure

```text
VoiceGuard-AI/
├── browser/dist/        # Current deployed static frontend + split model assets
│   ├── index.html       # Speaker-first UI with four core areas
│   ├── batch.js         # Batch selection, progress, ranking, CSV export
│   ├── browser-api.js   # Local decoding, model logic and reports
│   ├── inference-worker.js
│   ├── models/          # Bundled ONNX shards and measured metrics
│   ├── licenses/        # Third-party model/runtime notices
│   └── vendor/          # ONNX Runtime Web
├── voiceguard/          # Python training, preprocessing and research inference
├── scripts/             # Dataset preparation, export, quantization, evaluation
├── artifacts/           # V2 trained weights, calibration and benchmark metrics
├── evaluation/          # Evaluation manifests and recorded scores (no raw audio)
├── tests/               # Regression and research tests
├── docs/                # Provenance, methodology, interview guide, demo outputs
├── media/               # Both videos and clickable previews
├── netlify.toml         # Publish browser/dist
└── vercel.json          # Alternate static host configuration
```

## Limitations and next steps

- A cloned voice may match the reference speaker; matching does not prove authenticity.
- The detector is vulnerable to domain shift from unseen TTS/voice-conversion generators, codecs and recording conditions, demonstrated by the Muse AI false negative.
- Scores are evidence signals, not calibrated probabilities in the real world. False positives and false negatives remain possible.
- Benchmark numbers reflect subsets, not production accuracy; evaluate on held-out generators, speakers, languages, devices and matched genuine/synthetic corpora before production use.
- The browser has no public developer API. Historical research code is preserved separately, and further deployment/security review would be needed for a production service.
- Only analyze recordings you have permission to use. Verify suspicious money or credential requests through a known channel.

## Sources and credits

- [Ishiki Labs — Ishiki-Deepfake-0.5](https://huggingface.co/ishiki-labs/ishiki-deepfake-0.5) (MIT, pinned compact checkpoint).
- [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (Apache-2.0, pinned checkpoint).
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT).
- [ASVspoof](https://www.asvspoof.org/), [FLEURS](https://huggingface.co/datasets/google/fleurs), [IndicSynth](https://huggingface.co/datasets/vdivyasharma/IndicSynth), [LibriSpeech](https://www.openslr.org/12) for research/demo data under their respective terms.
- [Third-party notices](browser/dist/licenses/sources.txt) and [full source notes](docs/SOURCES.md). Model licenses remain with their respective providers.

---

<div align="center">

**VoiceGuard AI — audio evidence, not certainty.**

[Launch the live demo](https://voiceguard-ai-o84v.netlify.app/) · [Watch the testing video](https://raw.githubusercontent.com/Krish07chawla/VoiceGuard-AI/main/media/feature-testing.mp4) · [View the problem story](https://raw.githubusercontent.com/Krish07chawla/VoiceGuard-AI/main/media/problem-story.mp4)

</div>
