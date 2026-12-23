# VietInk OCR

An experimental Vietnamese document OCR adaptation of DeepSeek-OCR 2. This project studies **recognition accuracy and reading order**, not general-purpose language generation.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hzjanuary/vietink-ocr/blob/main/notebooks/vietink_ocr_3b_pilot.ipynb)

## Research status

**Experimental research pilot.** The initial run trained a LoRA adapter on a single NVIDIA Tesla T4 (15 GiB). Its temporary runtime failed before the original checkpoint was transferred. A second run using the same pinned source and configuration successfully uploaded its actual adapter and is now [public on Hugging Face](https://huggingface.co/hzjanuary/VietInk-OCR-3B). The current repository preserves both runs separately; the measurements below are from the **initial run**, and are not real-world benchmark scores.

| Metric | Base | LoRA |
|---|---:|---:|
| Character error rate (micro) | 65.09% | 0.48% |
| Word error rate (micro) | 83.04% | 2.07% |
| Exact marker reading order (4 two-column pages) | 2/4 | 4/4 |

### Held-out synthetic test (24 pages)

| Metric | Base | LoRA |
|---|---:|---:|
| Character error rate (micro) | 160.35% | 0.75% |
| Word error rate (micro) | 204.02% | 1.55% |
| Exact marker reading order (6 two-column pages) | 0/6 | 6/6 |

One base-model output repeated text excessively, heavily inflating aggregate errors. CER/WER may exceed 100% because insertions are counted. The adapter-disabled development control matched the original base prediction exactly. This is a synthetic test with new text and a held-out font, not a test of unseen layout families. See [measured results](results/synthetic_test_summary.json).

### Partial real-scan diagnostic

Two of three preselected public real scans finished paired evaluation; the third adapter inference was interrupted within the pilot budget. No aggregate real-world benchmark is claimed. Per-page CER (base → adapter): **265.25% → 65.93%**, **66.98% → 42.29%**. Both remain far too high for dependable document extraction, despite improvement. See [partial results](results/real_scan_partial.json). The retraining checkpoint is public as an experimental adapter, not a validated exam-grade model. Deployment to an exam-grading application is not recommended on this evidence.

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

## Retraining checkpoint

A second 48-step run on a T4 finished with training loss 0.075809 in 521.24 seconds. The 345,908,528-byte adapter was uploaded and verified by size, then downloaded and SHA-256 verified; PEFT reload succeeded. See [retraining provenance](results/retraining_summary.json). The first run's numbers must not be attributed to the new checkpoint without measuring it.

### Fresh checkpoint diagnostic (4 held-out synthetic pages)

| Metric | Base | Downloaded LoRA |
|---|---:|---:|
| Micro CER | 77.15% | 3.41% |
| Micro WER | 97.46% | 4.66% |
| Exact marker reading order (one two-column page) | 0/1 | 1/1 |

The same uploaded file was downloaded, SHA-256 verified, and loaded as a separate PEFT adapter. This fixed first-four-page smoke test covers one page per template, all clean images. It is not a full 24-page test or an external benchmark. See [fresh checkpoint results](results/fresh_checkpoint_smoke.json). Public model revision: `1bc9dbaac360de437253d23c5e822cf0da2bfc86`.

**Download:** [hzjanuary/VietInk-OCR-3B](https://huggingface.co/hzjanuary/VietInk-OCR-3B). This is a 346 MB LoRA adapter, not a standalone 3B model. Load the pinned base as described in the notebook.
