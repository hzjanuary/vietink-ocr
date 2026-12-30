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

### Partial real-document diagnostic (initial checkpoint)

Two of three preselected public government-document pages finished paired evaluation; the third adapter inference was interrupted within the pilot budget. One completed page is a native signed scan from chinhphu.vn; the other is a born-digital Hanoi PDF rasterized at 200 dpi by the dataset creator. The incomplete page is also a Hanoi rasterized PDF. The upstream generator uses the same scan-method label for both groups, so classification is based on the documented original source domain ([upstream provenance](https://github.com/nrl-ai/nom-vn/blob/2c99458ff55d7aa6b8c97398e2f0b1282efbcb73/benchmarks/data/vn_documents_ocr_v2/README.md#why-image-only-pdfs)). No aggregate real-world benchmark is claimed. Per-page CER (base → adapter): **265.25% → 65.93%**, **66.98% → 42.29%**. Both remain far too high for dependable document extraction, despite improvement. See [partial results](results/real_scan_partial.json). The retraining checkpoint is public as an experimental adapter, not a validated exam-grade model. Deployment to an exam-grading application is not recommended on this evidence.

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
- Real-document diagnostic: [nrl-ai/vn-ocr-documents-eval](https://huggingface.co/datasets/nrl-ai/vn-ocr-documents-eval), pinned revision `36f3060fd7628937c77c1b1e2a95892f24f562e0`. Not used for training.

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

## External government-document holdout

The six previously unevaluated pages in the pinned **same** external corpus are now frozen by ID and image SHA-256, with the pinned upstream reference metadata also checksum-verified before parsing in [the manifest](research/holdout_manifest.json). The immutable upstream metadata bytes retrieved at the pinned revision on 30 Dec have normalized character/word counts matching all six archived Tesseract pages; this checksum is a new reproduction guard, not proof of the exact bytes used in the historical run. The three earlier diagnostic IDs remain excluded even though the third adapter prediction never finished. This is document-held-out evaluation, **not** a new corpus or source-domain-disjoint test. Five pages are native scans and one is a born-digital rasterized page. Do not adjust the model or prompt after looking at these labels.

- [Colab evaluation notebook](https://colab.research.google.com/github/hzjanuary/vietink-ocr/blob/main/notebooks/vietink_external_holdout.ipynb): compares the pinned base and SHA-verified public retraining adapter without any further training. This recipe has not yet produced new model measurements.
- [Evaluation CLI](research/external_eval.py): downloads only the six pinned checksummed pages to an external work directory, scores text with NFC/whitespace-normalized CER and WER, reports strata separately, and suppresses aggregate metrics for incomplete strata. Source text and predictions are never included in its report. The optional Tesseract CPU comparator is a separate engine, not a VietInk model upgrade.

### Resumable GPU protocol (offline-validated; model execution pending)

The notebook now caps the **actual bound receiver of `infer`**, which may differ from the outer PEFT wrapper. Each successful page requires observed generation evidence (the pinned upstream request of 8192 tokens intercepted at 2048) and a verified base or active released-adapter state. The original `generate` is restored even on failure. This is checked using forwarding stubs in offline CI; it does not establish that a real GPU run has completed or that the previous interruption was caused by the cap.

Each completed page is reduced to an atomic redacted shard and offered for immediate browser download. Keep the shards locally before the runtime expires. To resume, set `RESUME_UPLOAD=True` in the notebook and select only these shard JSON files. Match the exact code revision, GPU, package versions, frozen dataset, image and reference fingerprints, model revisions and settings. Conflicting duplicates and missing cap evidence are rejected; old unverified reports are not valid shards. Use the offline aggregator on a folder containing only the exported page shards:

```bash
python research/sharded_eval.py /path/to/redacted-shards > paired_report.json
```

It computes micro CER/WER from summed edit counts and reference lengths only when **both** model stages complete the same entire stratum. No document text, output predictions or weights are included. An incomplete run must not be described as a paired benchmark. There are no new GPU accuracy or throughput measurements from this protocol change.

### Measured CPU comparator (2026-12-25)

Tesseract 5.5.0 with pinned `tessdata_fast` Vietnamese and English files, OEM 1, PSM 3 and the same 1600px longest-side cap completed all six frozen holdout documents on a shared cloud CPU. No predictions were used for fitting or choosing this setting.

| Provenance | Completed | Micro CER | Micro WER |
|---|---:|---:|---:|
| Native signed scans | 5/5 | 10.87% | 20.31% |
| Born-digital PDF rasterized at 200 dpi | 1/1 | 10.97% | 16.94% |

This is a useful independent-engine reference on previously unmeasured documents in the same corpus, not a directly paired comparison against VietInk's earlier two-page diagnostic, a new model checkpoint, or evidence of a universal accuracy level. The single born-digital observation is especially limited. See [redacted measured report](results/external_holdout_tesseract_cpu.json).

To reproduce the comparator (Python with Pillow and Tesseract 5.5.0 installed):

```bash
python research/external_eval.py prepare --out /tmp/vietink-external
mkdir -p /tmp/vietink-tessdata
for lang in vie eng osd; do
  curl --fail --location --output "/tmp/vietink-tessdata/${lang}.traineddata" \
    "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/87416418657359cb625c412a48b6e1d6d41c29bd/${lang}.traineddata"
done
python research/external_eval.py tesseract --references /tmp/vietink-external/references.json \
  --tessdata /tmp/vietink-tessdata --out /tmp/vietink-tesseract.json
```

Compare the recorded language-file checksums before interpreting differences. The raw downloads and references stay outside the repository.

An independent cross-corpus follow-up should use a licensed non-government document benchmark with group-by-source/document holdout and human-verified transcription. One candidate is the [public MDPBench evaluation split](https://huggingface.co/datasets/Delores-Lin/MDPBench/tree/b17f061400103313fd92094395b82e0bf9fcf386), including Vietnamese digital and photographed pages; verify per-document permissions, source overlap, ground-truth format and official scoring before choosing a fixed subset. Do not use its private evaluation split or train on its benchmark. The gated VieDocOCR-Benchmark and research-only handwriting sets are not downloaded or used here.
