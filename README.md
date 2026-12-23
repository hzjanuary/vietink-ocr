# VietInk OCR

An experimental Vietnamese document OCR adaptation of DeepSeek-OCR 2. This project studies **recognition accuracy and reading order**, not general-purpose language generation.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hzjanuary/vietink-ocr/blob/main/notebooks/vietink_ocr_3b_pilot.ipynb)

## Research status

**Pilot in evaluation.** A real LoRA adapter was trained on a single NVIDIA Tesla T4 (15 GiB). These are paired measurements on **16 synthetic development pages**, not real-world benchmark scores.

| Metric | Base | LoRA |
|---|---:|---:|
| Character error rate (micro) | 65.09% | 0.48% |
| Word error rate (micro) | 83.04% | 2.07% |
| Exact marker reading order (4 two-column pages) | 2/4 | 4/4 |

The held-out synthetic test and separate real-scan diagnostic are being evaluated. Model weights are not public yet; results will be documented separately.

## Reproduce

1. Open the notebook on a Colab GPU runtime.
2. Inspect the pinned dependency and base-model revision; the notebook downloads public weights and uses upstream model code. 
3. Generate the original synthetic Vietnamese corpus (192 training, 24 development, 24 test).
4. Measure the base checkpoint, train the adapter, and evaluate both models with the same prompt, resolution and generation limit. The test split must not guide tuning.
5. Save the adapter and measured artifacts. The external benchmark is optional for reproduction; its source images/text are not redistributed.

The pilot used 48 optimizer steps, LoRA rank 16, roughly 86.3 million trainable parameters, and FP16 training. The format uses the pinned upstream OCR2 vision collator; the adapter requires the base model and is **not** a standalone 3B checkpoint.

### Limitations

The training data is synthetic and small, layout families are shared across splits, and the development improvement may reflect adaptation to the generator. CER/WER use NFC and whitespace normalization (Vietnamese accents preserved). Do not rely on it for grades, official documents, legal text, or other high-stakes decisions without independent validation.

## Credits and license

- Base model: [unsloth/DeepSeek-OCR-2](https://huggingface.co/unsloth/DeepSeek-OCR-2), pinned revision `5a79b7d84e82a025160ee8d4ebf200c251fcd85c` (Apache-2.0; originally DeepSeek).
- Training recipe and the reproduced vision collator: [Unsloth notebooks](https://github.com/unslothai/notebooks/blob/721738b629b5d21611784e593df3d7350a33a536/nb/Deepseek_OCR_2_(3B).ipynb) (LGPL-3.0).
- Source notebook: LGPL-3.0; see [LICENSE](LICENSE) and [COPYING](COPYING). The original generated synthetic corpus and its manifests, when distributed, are released under CC0-1.0.
- Real-scan diagnostic: [nrl-ai/vn-ocr-documents-eval](https://huggingface.co/datasets/nrl-ai/vn-ocr-documents-eval), pinned revision `36f3060fd7628937c77c1b1e2a95892f24f562e0`. Not used for training.
