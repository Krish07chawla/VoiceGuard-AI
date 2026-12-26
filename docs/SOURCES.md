# Data, model and code sources

- ASVspoof 2019 Logical Access, official challenge: https://www.asvspoof.org/index2019.html ; converted public data at https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA pinned aea92dd83a9c56e070c0b1e9f02e7c0d96216a4c. Train full 25,380, dev/test sampled using seed 42 and class/attack proportions.
- ASVspoof 5 (2024), official challenge https://www.asvspoof.org/ ; https://huggingface.co/datasets/jungjee/asvspoof5 pinned 5d4b1565bc0e3e79343af0b5eacc0ea395405d59. Protocol matches original IDs. 33,930 train, 1,916 dev, 4,352 evaluation; complete audio members in explicit byte ranges. Respect source terms.
- SCDF (2025) DOI 10.5281/zenodo.16744845; CC0 dataset: https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/SCDF pinned 98d549bbe56edd0842756110991836dba6f63031. Test only, eight shards. No training.
- Deepfake-Eval-2024: https://github.com/nickmmas/Deepfake-Eval-2024 ; requires access approval. Evaluation only; no data used.
- AASIST: https://github.com/clovaai/aasist ; official pretrained AASIST-L model, MIT license retained under vendor/aasist.
- ECAPA-TDNN: https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb revision 0f99f2d0ebe89ac095bcc5903c4dd8f72b367286, Apache-2.0. Speaker model is pretrained; not claimed as custom-trained.
- ONNX Runtime Web 1.22.0: https://github.com/microsoft/onnxruntime ; MIT notice under browser/dist/licenses.

Do not distribute source corpus audio or attempt to bypass access restrictions. Model records and aggregated metrics are shipped.

## V3 deployment
- Ishiki Labs ishiki-labs/ishiki-deepfake-0.5, revision e318dc00cb9f4595dc688e54b1d276eee927bc79, MIT per source model card. Source https://huggingface.co/ishiki-labs/ishiki-deepfake-0.5. V3 uses pretrained weights; export, quantization, calibration and evaluation are project integration.
- FLEURS (CC BY 4.0) and IndicSynth (CC BY-NC 4.0) used for research stress testing, not training.
