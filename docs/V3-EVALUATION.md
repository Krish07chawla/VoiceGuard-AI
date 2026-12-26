# V3 evaluation protocol

## Model provenance and selection
- Published compact Ishiki-Deepfake-0.5, 86.8M, MIT, pinned revision e318dc00cb9f4595dc688e54b1d276eee927bc79. Upstream card lists Wav2Vec2-XLS-R + AASIST initialization and corpus data; the v3 neural checkpoint is not originally trained by this project.
- Previous custom RF+CNN and two other pretrained candidates were screened on a 198-recording speaker-disjoint selection portion of a 400-recording ASVspoof 5 dev sample. Compact Ishiki gave AUC 1.0 there. Upstream training/dev overlap is possible; selection score is not a test-performance claim.
- A separate 202-recording development partition was fit with class-balanced logistic regression, C=0.5 using all windows. After compression, calibration refit from INT8 output on the same partition. Fixed policy: synthetic ≥0.80, genuine ≤0.20 unless a window ≥0.80, else inconclusive. Neither test nor private user's recording was used for fitting.
- Exact 112,343,148-byte model SHA256 recorded in artifact config and verified on loading. Per-tensor quantization chosen after per-channel kernel incompatibility was identified.
- Browser uses actual ONNX Runtime WASM and a Web Worker; smoke test on labeled genuine and synthetic clips, silence rejection, same-audio embedding parity. Chrome QA used generated non-speech fixture only to check execution, not accuracy.

## Corpora/sampling
- ASVspoof 5: https://www.asvspoof.org/; data mirror https://huggingface.co/datasets/jungjee/asvspoof5 (see original corpus license). Eval E_ac prefix (256 MiB) had 455 complete bona fide and 1,712 complete spoof entries; 200 per class sampled without replacement (seed 29126); protocol IDs and labels in fresh.json. This narrow sample is not representative of all attacks or speakers.
- FLEURS Hindi and Punjabi test archives, pinned revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd, CC BY 4.0. Genuine files sampled using seed 12346; 72 eligible per language obtained; final pilot sampled 40 from each class per language with seed 41926.
- IndicSynth (https://huggingface.co/datasets/vdivyasharma/IndicSynth), CC BY-NC 4.0, synthetic rows taken from 12 evenly spaced offsets ×6 rows per language, 72 eligible each; 40 sampled per language at pilot stage. Different corpus sources, speakers, attacks and recording conditions. Separate-source stress pilot, not language-specific production accuracy. No raw material or model fitting on IndicSynth included.
- Personal audio: regression check only; excluded from training/calibration and public outputs. No private recording or private score bundled.

## Metrics
Binary decision at calibrated score 0.5 yields balanced accuracy, AUC and approximate EER; not the product decision. Selective coverage is fraction receiving a conclusive verdict. Fake-pass rate is known fake receiving likely-genuine over all labeled fake; real-flag rate is known genuine receiving likely-synthetic over all labeled genuine. Inconclusive and insufficient-quality are not counted correct. Counts are empirical, not guarantees.
