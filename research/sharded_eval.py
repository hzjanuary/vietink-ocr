"""Model-free generation-cap probe and redacted, resumable holdout shards.

No model, network or accelerator dependencies. A shard is a successfully
completed page, not a progress log. Partial paired strata never get scores.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from external_eval import load_manifest, normalize, score_page

BASE = "unsloth/DeepSeek-OCR-2"
BASE_REV = "5a79b7d84e82a025160ee8d4ebf200c251fcd85c"
ADAPTER = "hzjanuary/VietInk-OCR-3B"
ADAPTER_REV = "1bc9dbaac360de437253d23c5e822cf0da2bfc86"
ADAPTER_SHA = "2a37ea9ddc5898398434ae1818f2c08c6d6f2b481c974069d784a64c76e89d39"
SETTINGS = {"prompt": "<image>\nFree OCR. ", "base_size": 1024, "image_size": 768,
            "crop_mode": True, "max_new_tokens": 2048, "longest_side_cap": 1600}
STAGES = ("base", "released_adapter")
COUNTS = ("char_errors", "char_reference", "word_errors", "word_reference")
PACKAGES = ("torch", "unsloth", "transformers", "peft", "Pillow", "huggingface_hub")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def receiver_infer(model):
    infer = model.infer
    owner = getattr(infer, "__self__", None)
    if owner is None or not callable(getattr(owner, "generate", None)):
        raise RuntimeError("Cannot resolve the bound infer receiver")
    return owner, infer


@contextmanager
def bounded_infer(model, cap=2048):
    """Intercept the receiver called by infer, not the outer PEFT wrapper.

    Restore the exact previous instance state, including the absence of an
    override, on every exit. Probe each page separately; no evidence is reused.
    """
    owner, infer = receiver_infer(model)
    namespace = vars(owner)
    had_override = "generate" in namespace
    previous = namespace.get("generate")
    original = owner.generate
    calls = []

    def bounded(*args, **kwargs):
        requested = kwargs.get("max_new_tokens")
        if type(requested) is not int or requested <= 0:
            raise RuntimeError("Unexpected generation limit; cannot prove cap")
        effective = min(cap, requested)
        calls.append({"requested": requested, "effective": effective})
        kwargs["max_new_tokens"] = effective
        return original(*args, **kwargs)

    if type(cap) is not int or cap <= 0:
        raise ValueError("Invalid generation cap")
    setattr(owner, "generate", bounded)
    try:
        if owner.generate is not bounded:
            raise RuntimeError("Failed to install generation cap on infer receiver")
        yield infer, calls
    finally:
        if had_override:
            setattr(owner, "generate", previous)
        else:
            delattr(owner, "generate")


def verify_stage(model, stage, peft_type, model_status):
    """Check real PEFT state and that infer runs on its adapted base receiver."""
    owner, _ = receiver_infer(model)
    if stage == "base":
        if isinstance(model, peft_type) or owner is not model:
            raise RuntimeError("Base inference is not the expected unwrapped receiver")
        return "base"
    if stage != "released_adapter" or not isinstance(model, peft_type):
        raise RuntimeError("Expected the explicitly loaded released adapter")
    if model.get_base_model() is not owner:
        raise RuntimeError("PEFT infer receiver differs from the model with injected adapter layers")
    status = model_status(model)
    if (status.enabled is not True or list(status.active_adapters) != ["default"]
            or status.merged_adapters != [] or list(status.available_adapters) != ["default"]
            or status.num_adapter_layers <= 0):
        raise RuntimeError("PEFT adapter is absent, inactive, merged or inconsistent")
    config = model.peft_config["default"]
    if config.inference_mode is not True:
        raise RuntimeError("Expected the released adapter in inference mode")
    return "default"


def validate_meta(meta, manifest):
    if set(meta) != {"repo_commit", "dataset_revision", "base", "base_revision",
                     "adapter", "adapter_revision", "adapter_sha256", "gpu",
                     "packages", "inference_settings"}:
        raise ValueError("Unexpected run metadata fields")
    expected = {"dataset_revision": manifest["revision"], "base": BASE,
                "base_revision": BASE_REV, "adapter": ADAPTER,
                "adapter_revision": ADAPTER_REV, "adapter_sha256": ADAPTER_SHA,
                "inference_settings": SETTINGS}
    if any(meta[k] != value for k, value in expected.items()):
        raise ValueError("Incompatible model, dataset or inference settings")
    if not re.fullmatch(r"[0-9a-f]{40}", meta["repo_commit"]):
        raise ValueError("Invalid research revision")
    # Restrict metadata to short package/GPU version strings; never serialize
    # arbitrary model objects, local file paths or exception text.
    def safe_string(value):
        return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9 ._+()-]{1,120}", value))
    if not safe_string(meta["gpu"]) or set(meta["packages"]) != set(PACKAGES):
        raise ValueError("Invalid runtime metadata")
    if not all(safe_string(v) for v in meta["packages"].values()):
        raise ValueError("Invalid package versions")


def page_identity(page, manifest):
    expected = {p["id"]: p for p in manifest["holdout"]}
    doc = expected[page["id"]]
    reference = normalize(page["text"])
    return {"id": doc["id"], "source_kind": doc["source_kind"],
            "source_sha256": doc["sha256"], "prepared_sha256": sha256_file(page["image"]),
            "reference_sha256": hashlib.sha256(reference.encode()).hexdigest(),
            "char_reference": len(reference), "word_reference": len(reference.split())}


def make_shard(page, prediction, seconds, stage, active, calls, meta, manifest):
    counts = score_page(page["text"], prediction)
    shard = {"schema": 1, "stage": stage, "active_adapter": active,
             "run_meta": meta, "run_sha256": digest(meta), "page": page_identity(page, manifest),
             "generation": calls, "counts": {k: counts[k] for k in COUNTS}, "seconds": seconds}
    validate_shard(shard, manifest, meta)
    return shard


def validate_shard(shard, manifest, meta):
    if set(shard) != {"schema", "stage", "active_adapter", "run_meta", "run_sha256",
                      "page", "generation", "counts", "seconds"} or shard["schema"] != 1:
        raise ValueError("Invalid shard schema")
    validate_meta(meta, manifest)
    if shard["run_meta"] != meta or shard["run_sha256"] != digest(meta):
        raise ValueError("Incompatible shard runtime provenance")
    stage = shard["stage"]
    if stage not in STAGES or shard["active_adapter"] != ("base" if stage == "base" else "default"):
        raise ValueError("Invalid shard model stage")
    page = shard["page"]
    expected = {p["id"]: p for p in manifest["holdout"]}
    if set(page) != {"id", "source_kind", "source_sha256", "prepared_sha256", "reference_sha256",
                     "char_reference", "word_reference"}:
        raise ValueError("Unexpected shard page fields")
    if page["id"] not in expected:
        raise ValueError("Unsupported page")
    row = expected[page["id"]]
    if page["source_kind"] != row["source_kind"] or page["source_sha256"] != row["sha256"]:
        raise ValueError("Invalid source provenance")
    if any(not re.fullmatch(r"[0-9a-f]{64}", page[k])
           for k in ("prepared_sha256", "reference_sha256")):
        raise ValueError("Invalid prepared image or reference hash")
    calls = shard["generation"]
    cap = meta["inference_settings"]["max_new_tokens"]
    if not isinstance(calls, list) or not calls or not any(
            isinstance(c, dict) and c.get("requested") == 8192 for c in calls):
        raise ValueError("No observed upstream 8192-token request")
    if any(set(c) != {"requested", "effective"} or type(c["requested"]) is not int
           or type(c["effective"]) is not int or c["requested"] <= 0
           or c["effective"] != min(cap, c["requested"]) for c in calls):
        raise ValueError("Unverified generation cap")
    counts = shard["counts"]
    if (set(counts) != set(COUNTS) or any(type(v) is not int or v < 0 for v in counts.values())
            or min(counts["char_reference"], counts["word_reference"]) <= 0
            or counts["word_reference"] > counts["char_reference"]
            or any(type(page[k]) is not int or counts[k] != page[k]
                   for k in ("char_reference", "word_reference"))):
        raise ValueError("Invalid numerical score counts")
    seconds = shard["seconds"]
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid duration")


def merge_shards(shards, manifest, meta, identities=None):
    """Identical duplicates are idempotent; conflicting duplicates fail closed."""
    index = {}
    seen_pages = {}
    for shard in shards:
        validate_shard(shard, manifest, meta)
        page = shard["page"]
        doc_id = page["id"]
        ref = tuple(shard["counts"][k] for k in ("char_reference", "word_reference"))
        signature = (page, ref)
        if identities is not None and page != identities[doc_id]:
            raise ValueError("Shard does not match the freshly prepared page identity")
        if doc_id in seen_pages and seen_pages[doc_id] != signature:
            raise ValueError("Conflicting page identity or reference counts")
        seen_pages[doc_id] = signature
        key = shard["stage"], doc_id
        if key in index and index[key] != shard:
            raise ValueError("Conflicting duplicate shard")
        index[key] = shard
    return index


def load_shards(directory, manifest, meta, identities=None):
    return merge_shards((json.loads(p.read_text(encoding="utf-8"))
                         for p in Path(directory).glob("*.json")), manifest, meta, identities)


def save_shard(directory, shard, manifest, meta):
    """Atomic file write with fsync; never replace a different completed shard."""
    validate_shard(shard, manifest, meta)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{shard['stage']}--{shard['page']['id']}.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != shard:
            raise ValueError("Conflicting completed shard on disk")
        return path
    fd, name = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(shard, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # No-clobber publication, rather than an overwrite on a racing writer.
        try:
            os.link(name, path)
        except FileExistsError:
            if json.loads(path.read_text(encoding="utf-8")) != shard:
                raise ValueError("Conflicting completed shard on disk")
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        Path(name).unlink(missing_ok=True)
    return path


def paired_report(index, manifest, meta):
    index = merge_shards(index.values(), manifest, meta)
    groups = {}
    for kind in sorted({r["source_kind"] for r in manifest["holdout"]}):
        ids = [r["id"] for r in manifest["holdout"] if r["source_kind"] == kind]
        paired = [i for i in ids if all((s, i) in index for s in STAGES)]
        group = {"expected": len(ids), "paired": len(paired), "stages": {}}
        for stage in STAGES:
            done = [index[stage, i]["counts"] for i in ids if (stage, i) in index]
            result = {"completed": len(done), "micro_CER": None, "micro_WER": None,
                      "macro_CER": None}
            if len(paired) == len(ids):
                result.update(micro_CER=sum(p["char_errors"] for p in done) / sum(p["char_reference"] for p in done),
                              micro_WER=sum(p["word_errors"] for p in done) / sum(p["word_reference"] for p in done),
                              macro_CER=sum(p["char_errors"]/p["char_reference"] for p in done)/len(done))
            group["stages"][stage] = result
        groups[kind] = group
    return {"run_meta": meta, "run_sha256": digest(meta), "dataset": manifest["dataset"],
            "revision": manifest["revision"], "groups": groups}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    args = parser.parse_args()
    files = sorted(args.shards.glob("*.json"))
    if not files:
        parser.error("No completed page shards found")
    meta = json.loads(files[0].read_text(encoding="utf-8"))["run_meta"]
    manifest = load_manifest()
    index = load_shards(args.shards, manifest, meta)
    print(json.dumps(paired_report(index, manifest, meta), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
