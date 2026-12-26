# Technical interview guide — VoiceGuard v3

**Architecture:** decoded 16 kHz mono → basic quality gates → overlapping 64,600-sample windows → compact pretrained Ishiki (XLS-R + AASIST-derived) ONNX INT8 score → median raw score → fitted sigmoid calibration → evidence thresholds and disagreement veto. A separate ECAPA-TDNN ONNX model produces normalized speaker embeddings; cosine similarity and authenticity are combined only when the reference is likely genuine.

**What did the project train?** The v2 Random Forest and SpectralCNN were trained on 59,310 distinct labeled recordings. A channel-augmented CNN experiment was also trained but did not outperform the baseline on development selection. V3 does not claim that the 86.8M neural checkpoint was trained from scratch: it is a published pretrained model. New work consists of candidate comparison, ONNX conversion, dynamic INT8 quantization, development-only logistic calibration, independent evaluation, browser/APIs and integration.

**Why did we replace v2?** On exactly 400 new ASVspoof 5 eval recordings, v2 had 61.0% balanced accuracy and 34.5% conclusive coverage. V3 reached 92.75% and 90.5%. Fake-genuine passes dropped from 15/200 to 6/200 and genuine-fake flags from 18/200 to 3/200. 38 recordings remained inconclusive. This is subset performance, not a guarantee.

**Why sigmoid rather than softmax or tanh?** One raw classifier logit is sufficient for binary evidence. Sigmoid maps it to [0,1], two-class softmax with two logits is equivalent in representational power, and tanh maps to [-1,1]. In v2, BCEWithLogitsLoss combines stable sigmoid and binary cross-entropy. In v3, logistic regression fits slope/intercept to raw logit with balanced class weights; sigmoid transforms the affine score. The score is not a verified real-world probability.

**Why class weighting and balanced accuracy?** Original training contains 6,019 genuine and 53,291 spoof clips. Class/source weighting gives minority classes a controlled share of the loss. Balanced accuracy averages real and fake recall rather than allowing majority-class accuracy to dominate. Speaker-disjoint splits and duplicate checks prevent direct leakage.

**What are the limitations?** Domain shift. The Hindi/Punjabi separate-source pilot returned 81.25% and 76.25% balanced accuracy and passed 8/40 and 10/40 synthetic clips, respectively. Different class data sources can confound a detector. No claim of language-specific production accuracy is appropriate. Obtain consented matched real/fake pairs, evaluate new generators and realistic codecs and use fresh held-out corpora for a later threshold revision.

**Why abstain?** There is a meaningful cost to both falsely accusing a human recording and letting a deepfake pass. Fixed boundaries at 0.20 and 0.80 and a strong contradictory window veto make uncertainty visible rather than forcing misleading decisions. Full test reporting includes both coverage and error counts.

**How does browser deployment work?** ONNX converts the model to a portable graph and WebAssembly executes the same 112,343,148-byte INT8 weights on-device inside a worker. Model shards are verified by SHA-256. First load is large, and some phones lack enough memory; exceptions must not result in fabricated scores or silent downgrade. A local API uses the same ONNX model.

**Why not ChatGPT API?** Acoustic authenticity is an audio-specific classification problem. General conversational language-model access is not needed to analyze waveforms, and using a remote API would add recurring costs and privacy concerns. Optional transcript-only scam guidance is a separate, opt-in server feature.

**Next steps for real production:** external cross-corpus benchmarking (including Deepfake-Eval-2024 after permission), matched Hindi/Punjabi collection, generator/channel holdouts, independent security/privacy review, deployment of authenticated and metered CPU/GPU API, latency and accessibility testing on representative phones, drift monitoring, and a human review escalation path. Never promise zero errors.
