"""Frozen government-document holdout. Pure-Python scoring; network opt-in."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import time
import unicodedata
from urllib.parse import urlparse
from urllib.request import urlopen

MANIFEST = Path(__file__).with_name("holdout_manifest.json")
ROOT = Path(__file__).resolve().parents[1]


def load_manifest():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if not re.fullmatch(r"[0-9a-f]{64}", manifest.get("metadata_sha256", "")):
        raise ValueError("Missing or invalid frozen metadata checksum")
    ids = [row["id"] for row in manifest["holdout"]]
    if len(ids) != 6 or len(set(ids)) != 6 or set(ids) & set(manifest["excluded_prior_diagnostic"]):
        raise ValueError("Holdout must contain the frozen six documents, disjoint from the earlier diagnostic IDs")
    if not all(re.fullmatch(r"[a-z0-9_]+", x) for x in ids):
        raise ValueError("Invalid document ID")
    return manifest


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def edits(reference, prediction):
    """Levenshtein distance on codepoints or word tokens, O(min(m,n)) memory."""
    if len(reference) < len(prediction):
        reference, prediction = prediction, reference
    prev = list(range(len(prediction) + 1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
        prev = current
    return prev[-1]


def score_page(reference, prediction):
    ref, pred = normalize(reference), normalize(prediction)
    if not ref:
        raise ValueError("Empty reference text")
    ref_words, pred_words = ref.split(), pred.split()
    ce, we = edits(ref, pred), edits(ref_words, pred_words)
    return {"char_errors": ce, "char_reference": len(ref), "word_errors": we,
            "word_reference": len(ref_words), "CER": ce / len(ref), "WER": we / len(ref_words)}


def score_holdout(records, predictions, manifest):
    """Fail closed on unsupported IDs; report missing predictions, never exclude silently."""
    expected = {row["id"]: row for row in manifest["holdout"]}
    ref = {}
    for row in records:
        if row["id"] not in expected or row["id"] in ref:
            raise ValueError("Unexpected or duplicate reference ID")
        ref[row["id"]] = row
    if set(ref) != set(expected):
        raise ValueError("Reference set does not match frozen holdout")
    pred = {}
    for row in predictions:
        if row["id"] not in expected or row["id"] in pred:
            raise ValueError("Unexpected or duplicate prediction ID")
        pred[row["id"]] = row
    pages = []
    for doc_id in expected:
        p = pred.get(doc_id)
        item = {"id": doc_id, "source_kind": expected[doc_id]["source_kind"]}
        if p is None:
            item["status"] = "missing"
        elif p.get("status", "ok") != "ok":
            if p["status"] not in {"error", "timeout", "interrupted"}:
                raise ValueError("Unknown prediction status")
            item["status"] = p["status"]
        else:
            if not isinstance(p.get("prediction"), str):
                raise ValueError("Successful prediction needs text")
            item.update(status="ok", **score_page(ref[doc_id]["text"], p["prediction"]))
            if "seconds" in p:
                seconds = p["seconds"]
                if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
                    raise ValueError("Invalid duration")
                item["seconds"] = seconds
        pages.append(item)
    groups = {}
    for stratum in sorted({r["source_kind"] for r in pages}):
        group = [r for r in pages if r["source_kind"] == stratum]
        done = [r for r in group if r["status"] == "ok"]
        metrics = {"expected": len(group), "completed": len(done)}
        if len(group) == len(done):
            metrics.update(
                micro_CER=sum(r["char_errors"] for r in done) / sum(r["char_reference"] for r in done),
                micro_WER=sum(r["word_errors"] for r in done) / sum(r["word_reference"] for r in done),
                macro_CER=sum(r["CER"] for r in done) / len(done),
            )
        else:
            metrics.update(micro_CER=None, micro_WER=None, macro_CER=None)
        groups[stratum] = metrics
    return {"dataset": manifest["dataset"], "revision": manifest["revision"], "scope": manifest["scope"],
            "expected": len(pages), "completed": sum(r["status"] == "ok" for r in pages),
            "groups": groups, "pages": pages}


def get_bytes(url, max_bytes, timeout=60):
    with urlopen(url, timeout=timeout) as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Download exceeds bounded size")
    return data


def prepare(out, manifest):
    from PIL import Image
    out = out.resolve()
    if out == ROOT or ROOT in out.parents:
        raise ValueError("Keep downloaded source content and predictions outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"https://huggingface.co/datasets/{manifest['dataset']}/resolve/{manifest['revision']}/real/"
    metadata = get_bytes(prefix + "metadata.jsonl", 128 * 1024)
    if hashlib.sha256(metadata).hexdigest() != manifest["metadata_sha256"]:
        raise ValueError("Metadata checksum does not match frozen manifest")
    rows = [json.loads(line) for line in metadata.splitlines() if line.strip()]
    by_id = {r["doc_id"]: r for r in rows}
    if len(rows) != 9 or len(by_id) != 9:
        raise ValueError("Pinned upstream metadata must contain nine unique documents")
    if set(by_id) != {row["id"] for row in manifest["holdout"]} | set(manifest["excluded_prior_diagnostic"]):
        raise ValueError("Upstream metadata does not match the frozen split")
    records = []
    for row in manifest["holdout"]:
        meta = by_id[row["id"]]
        host = urlparse(meta["source_url"]).hostname or ""
        if not host.endswith("." + row["source_domain"]) or not meta["license"].startswith("Public Domain"):
            raise ValueError("Unexpected source provenance or license")
        name = row["id"] + "_p1.png"
        if meta["file_name"] != name:
            raise ValueError("Unexpected image name")
        image = get_bytes(prefix + name, 5 * 1024 * 1024)
        if hashlib.sha256(image).hexdigest() != row["sha256"]:
            raise ValueError("Image checksum does not match frozen manifest")
        im = Image.open(io.BytesIO(image)).convert("RGB")
        im.thumbnail((manifest["longest_side_cap"],) * 2, Image.Resampling.LANCZOS)
        im.save(out / name)
        records.append({"id": row["id"], "image": str(out / name), "text": meta["text"]})
    (out / "references.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {len(records)} checksum-verified pages outside the repo")


def run_tesseract(records, tessdata, timeout=60):
    results = []
    for page in records:
        start = time.perf_counter()
        try:
            process = subprocess.run(
                ["tesseract", page["image"], "stdout", "--tessdata-dir", str(tessdata),
                 "-l", "vie+eng", "--oem", "1", "--psm", "3"],
                capture_output=True, check=True, text=True, timeout=timeout,
            )
            results.append({"id": page["id"], "status": "ok", "prediction": process.stdout,
                            "seconds": time.perf_counter() - start})
        except subprocess.TimeoutExpired:
            results.append({"id": page["id"], "status": "timeout"})
        except subprocess.CalledProcessError:
            results.append({"id": page["id"], "status": "error"})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score"); p.add_argument("--references", type=Path, required=True); p.add_argument("--predictions", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("tesseract"); p.add_argument("--references", type=Path, required=True); p.add_argument("--tessdata", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest()
    if args.command == "prepare":
        prepare(args.out, manifest)
        return
    records = json.loads(args.references.read_text(encoding="utf-8"))
    if args.command == "tesseract":
        predictions = run_tesseract(records, args.tessdata)
    else:
        predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    result = score_holdout(records, predictions, manifest)
    if args.command == "tesseract":
        result["engine"] = subprocess.run(["tesseract", "--version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]
        result["settings"] = {"languages": "vie+eng", "oem": 1, "psm": 3, "timeout_seconds": 60,
                              "longest_side_cap": manifest["longest_side_cap"],
                              "traineddata_sha256": {lang: hashlib.sha256((args.tessdata / f"{lang}.traineddata").read_bytes()).hexdigest()
                                                    for lang in ("vie", "eng", "osd") if (args.tessdata / f"{lang}.traineddata").is_file()}}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("expected", "completed", "groups")}, indent=2))


if __name__ == "__main__":
    main()
