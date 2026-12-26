---
license: mit
pipeline_tag: audio-classification
language:
  - en
  - zh
  - de
  - fr
  - es
base_model: facebook/wav2vec2-xls-r-300m
tags:
  - audio
  - audio-deepfake-detection
  - anti-spoofing
  - asvspoof
  - safetensors
---

# Ishiki-Deepfake-0.5 (`ishiki-labs/ishiki-deepfake-0.5`)

**`ishiki-labs/ishiki-deepfake-0.5`** is an open-weights audio deepfake and speech anti-spoofing detector developed by **[Ishiki Labs](https://ishikilabs.ai)**, initialized from the **[`Wav2Vec2-XLS-R-300M`](https://huggingface.co/facebook/wav2vec2-xls-r-300m) + [`AASIST` (`TakHemlata/SSL_Anti-spoofing`)](https://github.com/TakHemlata/SSL_Anti-spoofing)** (`318M` parameters, [Paper](https://arxiv.org/pdf/2202.12233)) base checkpoint.

This repository provides **two model checkpoints** and the **forward-pass calibration dataset** ([`distilled_dataset/`](distilled_dataset/)):
1. **[`86.8M` Compact Checkpoint](model.safetensors)** (`354 MB`, `variant="86.8M"`, default).
2. **[`318M` Full Checkpoint](model_318m_full.safetensors)** (`1.27 GB`, `variant="318M"`).
3. **[`distilled_dataset/`](distilled_dataset/)**: The forward-pass manifests and extracted feature/waveform bundles (`12.4K` main-fit rows + `3.2K` calibration rows + `2.4K` multi-codec rows + paired acoustic probes).

---

## Evaluation Benchmark Results (`86.8M` Compact & `318M` Full vs. Base Checkpoint & Published SOTA)

Lower Equal Error Rate (**EER %**) and higher **ROC-AUC** indicate stronger detection accuracy.

| Dataset & Official Paper | Partition (Trials) | Base ([`W2V2-AASIST`](https://arxiv.org/pdf/2202.12233), `318M`) EER / AUC | Published / Leaderboard Reference SOTA (Method, Params, EER / AUC) | Did Reference SOTA Train on This Dataset? | What Our Forward-Pass Set Used ([`distilled_dataset/`](distilled_dataset/)) | Ours ([`318M` Full](model_318m_full.safetensors)) EER / AUC | Ours ([`86.8M` Compact](model.safetensors)) EER / AUC |
| :--- | :--- | :---: | :--- | :--- | :--- | :---: | :---: |
| **[ASVspoof 2019 LA](https://datashare.ed.ac.uk/items/31074a11-b6f6-4e92-a4ad-07093f8c0c45)** · [[Paper]](https://arxiv.org/abs/1911.01601) | Eval (`71.2K`) | `0.22%` / `0.9997` | [`LaST-Net`](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA/resolve/5215859c8597f5d7ca746469453c1db8079b738b/submissions/last-net.yaml) (`317M`): **`0.09%`** · [`Nes2NetX`](https://arxiv.org/pdf/2504.05657) (`318M`): `0.12%` | **Yes** (`25.4K` train + `24.8K` dev) | `3.0K` train + `600` dev (`0` eval) | `0.12%` / `0.99999` | `0.16%` / `0.99996` |
| **[ASVspoof 2021 LA](https://zenodo.org/records/4837263)** · [[Paper]](https://arxiv.org/abs/2109.00537) | Eval (`148.2K`) | `8.11%` / `0.9779` | [`XLS-R Conformer`](https://www.isca-archive.org/interspeech_2025/kim25j_interspeech.pdf): **`0.69%`** | **Trained on `ASV19 LA` train** | **`0` clips** (uses `ASV19` + paired PSTN probes) | `1.42%` / `0.9964` | `1.51%` / `0.9959` |
| **[ASVspoof 2021 DF](https://zenodo.org/records/4837263)** · [[Paper]](https://arxiv.org/abs/2109.00537) | Eval (`533.9K`) | `6.63%` / `8.32%` | [`VeriSpoof-Base`](https://arxiv.org/html/2611.04634v1) (`2.85B`): **`0.97%`** · [`XLSR-Mamba`](https://ieeexplore.ieee.org/document/10909468) (`319M`): `1.88%` | **Multi-corpus** (8 corpora incl. `ASV19` & `ASV5`) | **`0` clips** (uses `ASV19`/`ASV5` + paired codec probes) | `1.98%` / `0.9983` | `2.19%` / `0.9980` |
| **[In-The-Wild (ITW)](https://deepfake-total.com/in_the_wild)** · [[Paper]](https://www.isca-archive.org/interspeech_2022/muller22_interspeech.pdf) | Full (`31.8K`) | `11.22%` / `0.9572` | [`UTCN-XLSR2B`](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild/resolve/e861d1f7af89260574ed4c2bbc2c6be24c103f13/submissions/utcn-xlsr2b-logreg.yaml) (`433M`): **`0.37%`** · [`DF-Arena-1B`](https://huggingface.co/Speech-Arena-2025/DF_Arena_1B_V_1) (`1B`): `0.91%` · [`XLSR-Mamba`](https://ieeexplore.ieee.org/document/10909468) (`319M`): `6.71%` | **Multi-corpus** (7 corpora + `ITW` selection) | **`0` clips** in forward-pass set | `2.51%` / `0.9958` | `2.72%` / `0.9951` |
| **[DECRO (EN + ZH)](https://zenodo.org/records/7603208)** · [[Paper]](https://github.com/petrichorwq/DECRO-dataset) | Eval (`37.3K`) | `9.57%` / `0.9583` | [`Spectra-AASIST`](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/DECRO/resolve/7938186b3ed84b9802c17085d5151df7b299d8d7/submissions/spectra-aasist.yaml) (`316M`): **`0.17%`** | **Undisclosed** (Arena submission) | **`0` DECRO clips** (`1.28K` `CFAD` Chinese in ancestor) | `1.30%` / `0.9986` | `1.41%` / `0.9980` |
| **[ASVspoof 5 (Track 1)](https://huggingface.co/datasets/jungjee/asvspoof5)** · [[Paper]](https://www.isca-archive.org/asvspoof_2024/wang24_asvspoof.pdf) | Eval (`680.8K`) | `16.25%` / `0.9003` | [`Modulate VELMA-2`](https://speech-arena-2025-speech-df-arena.hf.space/) (`316M`, Prop.): **`0.38%`** · [`NSGA-II Fusion`](https://arxiv.org/html/2604.01330) (`6.6B`, Open): **`2.37%`** | **Yes** (full `ASV5` train + dev) | `5.0K` train + `3.44K` unique dev (`0` eval) | `5.73%` / `0.9856` | `5.80%` / `0.9857` |
| **[DFADD](https://huggingface.co/datasets/isjwdu/DFADD)** · [[Paper]](https://arxiv.org/html/2409.08731) | Test (`3.8K`) | `11.88%` / `0.9436` | [`VeriSpoof-Base`](https://arxiv.org/html/2611.04634v1) (`2.85B`): **`0.00%`** · [`XLSR+SLS`](https://openreview.net/pdf?id=acJMIXJg2u) (`340M`): `7.54%` | **Yes** (full `DFADD` train) | `704` train + `350` dev aliases | `0.27%` / `0.99995` | `0.53%` / `0.99991` |
| **[TIMIT-TTS (Clean)](https://zenodo.org/records/6560159)** · [[Paper]](https://arxiv.org/pdf/2209.08000v1) | Full (`20.2K`) | `2.09%` / `0.9954` | [`Standard MoE`](https://arxiv.org/html/2409.16077): `0.93%` (`0.9512` AUC) | **No** (unseen test corpus) | **`0` clips** (completely unseen) | **`0.01%`** / **`0.999998`** | `0.03%` / `0.999997` |
| **[TIMIT-TTS (Time-Warped DTW)](https://zenodo.org/records/6560159)** · [[Paper]](https://arxiv.org/pdf/2209.08000v1) | Full (`20.2K`) | `10.51%` / `0.9535` | [`RawNet2` Baseline](https://arxiv.org/pdf/2209.08000v1) (`17.6M`): `0.7800` AUC | **No** (`ASV19`-trained) | **`0` clips** (completely unseen) | **`0.69%`** / `0.9995` | `0.93%` / `0.9997` |
| **[TIMIT-TTS (Augmented)](https://zenodo.org/records/6560159)** · [[Paper]](https://arxiv.org/pdf/2209.08000v1) | Orig Real (`20.2K`) | `2.14%` / `0.9946` | [`RawNet2` Baseline](https://arxiv.org/pdf/2209.08000v1) (`17.6M`): `0.9300` AUC | **No** (`ASV19`-trained) | **`0` clips** (completely unseen) | **`0.46%`** / **`0.9996`** | `1.17%` / `0.9994` |
| **[TIMIT-TTS (DTW + Augmented)](https://zenodo.org/records/6560159)** · [[Paper]](https://arxiv.org/pdf/2209.08000v1) | Orig Real (`20.2K`) | `12.84%` / `0.9381` | [`XLS-R 2B + LogReg`](https://www.isca-archive.org/interspeech_2024/pascu24_interspeech.pdf) (`2B`): `3.60%` | **No** (`ASV19` train + dev) | **`0` clips** (completely unseen) | **`1.85%`** / `0.9972` | `1.86%` / `0.9983` |
| **[MULTISpoof](https://huggingface.co/datasets/purdueviperlab/MULTISpoof)** · [[Paper]](https://upcommons.upc.edu/entities/publication/63f9ddc9-d4b4-4965-be84-b7ce669dded1) | Test (`43.3K`) | `14.62%` / `0.9214` | [Asilomar 2026 Paper](https://cmsworkshops.com/Asilomar2026/view_paper.php?PaperNum=1333) (no public test table) | N/A | `1.33K` val clips in ancestor (`0` test) | **`2.94%`** / **`0.9964`** | `3.32%` / `0.9955` |
| **[Fake-or-Real (`for-norm`)](https://bil.eecs.yorku.ca/datasets/)** · [[Paper]](https://www.isca-archive.org/interspeech_2019/reimao19_interspeech.pdf) | Testing (`4.6K`) | `7.42%` / `0.9816` | [`VeriSpoof-Plus`](https://arxiv.org/html/2611.04634v1) (`2.85B`): **`0.09%`** · [`XLSR+SLS`](https://openreview.net/pdf?id=acJMIXJg2u) (`340M`): `5.08%` | **Yes** (full `for-norm` train) | **`0` clips** (completely unseen) | `3.13%` / `0.9953` | `4.29%` / `0.9912` |
| **[MLAAD](https://huggingface.co/datasets/mueller91/MLAAD)** · [[Paper]](https://arxiv.org/html/2401.09512) | Eval (`64.0K`) | `15.40%` / `0.9120` | [`AASIST Voiced/Unvoiced`](https://arxiv.org/html/2608.24639): **`5.82%`** · [`WavLM-LDA`](https://aclanthology.org/2026.trustaudio-1.1.pdf): `10.00%` | **Yes** (custom `MLAAD` splits / CV) | `664` train + `200` dev aliases | `6.84%` / `0.9785` | `7.51%` / `0.9730` |
| **[DiffSSD](https://huggingface.co/datasets/purdueviperlab/diffssd)** · [[Paper]](https://arxiv.org/html/2409.13049) | Test (`54.6K`) | `18.90%` / `0.8840` | [`Wiener-Hopf 2D CNN`](https://arxiv.org/html/2607.12584) (`0.42M`): **`2.95%`** · [`Wav2Vec2` Baseline](https://arxiv.org/html/2409.13049): `3.00%` | **Yes** (full `~70K` `DiffSSD` train) | `755` train + `249` val aliases | `8.92%` / `0.9742` | `9.77%` / `0.9691` |

---

## Standalone Quickstart (`86.8M` Compact & `318M` Full Variants)

```python
import sys
import numpy as np
from huggingface_hub import snapshot_download

repo_dir = snapshot_download("ishiki-labs/ishiki-deepfake-0.5")
sys.path.insert(0, repo_dir)
from inference import create_predictor

# Load either "86.8M" (default compact model) or "318M" (full model)
predict_86m  = create_predictor(repo_dir, device="cuda:0", batch_size=32, variant="86.8M")
predict_318m = create_predictor(repo_dir, device="cuda:0", batch_size=32, variant="318M")

wavs_16khz = np.random.randn(4, 64600).astype(np.float32) * 0.2
print("86.8M Compact scores:", predict_86m(wavs_16khz))
print("318M Full scores    :", predict_318m(wavs_16khz))
```
