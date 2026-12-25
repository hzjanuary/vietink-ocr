"""Offline tests for the actual infer receiver and redacted restart protocol."""
import ast
import contextlib
import copy
import os
import time
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import sharded_eval as run
from external_eval import load_manifest


class Receiver:
    def generate(self, **kw):
        return kw["max_new_tokens"]

    def infer(self):
        return self.generate(max_new_tokens=8192)


class Wrapper:
    """PEFT-like forwarding of a method bound to the inner model."""
    def __init__(self):
        self.inner = Receiver()
        self.peft_config = {"default": SimpleNamespace(inference_mode=True)}

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def get_base_model(self):
        return self.inner


class CapTests(unittest.TestCase):
    def test_actual_receiver_intercept_and_restore_class_method(self):
        model = Wrapper()
        with run.bounded_infer(model) as (infer, calls):
            self.assertEqual(infer(), 2048)
            self.assertEqual(calls, [{"requested": 8192, "effective": 2048}])
            self.assertNotIn("generate", vars(model))
        self.assertNotIn("generate", vars(model.inner))
        self.assertEqual(model.infer(), 8192)

    def test_restore_existing_override_even_when_infer_raises(self):
        model = Wrapper()
        original = lambda **kw: kw["max_new_tokens"]
        model.inner.generate = original
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            with run.bounded_infer(model) as (infer, calls):
                self.assertEqual(infer(), 2048)
                raise RuntimeError("test failure")
        self.assertIs(model.inner.generate, original)
        self.assertEqual(model.infer(), 8192)

    def test_reject_unbound_and_missing_request(self):
        with self.assertRaises(RuntimeError):
            with run.bounded_infer(SimpleNamespace(infer=lambda: None)):
                pass
        model = Wrapper()
        with self.assertRaises(RuntimeError):
            with run.bounded_infer(model):
                model.inner.generate()
        self.assertNotIn("generate", vars(model.inner))

    def test_active_adapter_provenance(self):
        model = Wrapper()
        status = SimpleNamespace(enabled=True, active_adapters=["default"],
                                 merged_adapters=[], available_adapters=["default"],
                                 num_adapter_layers=1)
        self.assertEqual(run.verify_stage(model, "released_adapter", Wrapper, lambda _: status), "default")
        self.assertEqual(run.verify_stage(model.inner, "base", Wrapper, lambda _: None), "base")
        with self.assertRaises(RuntimeError):
            run.verify_stage(model, "base", Wrapper, lambda _: status)
        for attr, bad in (("enabled", False), ("active_adapters", []),
                          ("merged_adapters", ["default"]), ("num_adapter_layers", 0)):
            invalid = copy.copy(status)
            setattr(invalid, attr, bad)
            with self.assertRaises(RuntimeError):
                run.verify_stage(model, "released_adapter", Wrapper, lambda _: invalid)
        model.get_base_model = lambda: Receiver()
        with self.assertRaises(RuntimeError):
            run.verify_stage(model, "released_adapter", Wrapper, lambda _: status)


class ShardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.image = self.folder / "prepared.bin"
        self.image.write_bytes(b"synthetic fixture")
        self.manifest = load_manifest()
        self.meta = {"repo_commit": "a"*40, "dataset_revision": self.manifest["revision"],
                     "base": run.BASE, "base_revision": run.BASE_REV,
                     "adapter": run.ADAPTER, "adapter_revision": run.ADAPTER_REV,
                     "adapter_sha256": run.ADAPTER_SHA, "gpu": "test mock",
                     "packages": {p: "test" for p in run.PACKAGES},
                     "inference_settings": dict(run.SETTINGS)}
        self.records = [{"id": row["id"], "text": "private fixture reference" + (" x"*i),
                         "image": self.image} for i, row in enumerate(self.manifest["holdout"])]
        self.identities = {p["id"]: run.page_identity(p, self.manifest) for p in self.records}
        self.calls = [{"requested": 8192, "effective": 2048}]

    def shard(self, stage, i=0, prediction="private fixture prediction"):
        return run.make_shard(self.records[i], prediction, 1.25, stage,
                              "base" if stage == "base" else "default",
                              self.calls, self.meta, self.manifest)

    def test_resumable_atomic_redacted_idempotent(self):
        shard = self.shard("base")
        path = run.save_shard(self.folder, shard, self.manifest, self.meta)
        self.assertEqual(run.save_shard(self.folder, shard, self.manifest, self.meta), path)
        self.assertEqual(run.load_shards(self.folder, self.manifest, self.meta, self.identities),
                         {("base", shard["page"]["id"]): shard})
        text = path.read_text()
        self.assertNotIn("private fixture", text)
        self.assertNotIn(str(self.image), text)
        self.assertNotIn("prediction", text)
        self.assertFalse(list(self.folder.glob("*.tmp")))

    def test_conflicts_and_metadata_rejected(self):
        shard = self.shard("base")
        conflicting = copy.deepcopy(shard)
        conflicting["seconds"] = 3
        with self.assertRaises(ValueError):
            run.merge_shards([shard, conflicting], self.manifest, self.meta)
        run.save_shard(self.folder, shard, self.manifest, self.meta)
        with self.assertRaises(ValueError):
            run.save_shard(self.folder, conflicting, self.manifest, self.meta)
        self.assertEqual(run.merge_shards([shard, shard], self.manifest, self.meta),
                         {("base", shard["page"]["id"]): shard})
        for mutate in (
            lambda s: s["page"].update(source_sha256="0"*64),
            lambda s: s.update(run_sha256="0"*64),
            lambda s: s["generation"][0].update(effective=8192),
            lambda s: s.update(generation=[]),
            lambda s: s.update(active_adapter="default"),
            lambda s: s.update(prediction="private fixture"),
            lambda s: s["counts"].update(char_errors=-1),
        ):
            invalid = copy.deepcopy(shard)
            mutate(invalid)
            with self.assertRaises(ValueError):
                run.merge_shards([invalid], self.manifest, self.meta)
        altered = copy.deepcopy(self.meta)
        altered["gpu"] = "other mock"
        with self.assertRaises(ValueError):
            run.load_shards(self.folder, self.manifest, altered)
        paired = self.shard("released_adapter")
        paired["page"]["reference_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            run.merge_shards([shard, paired], self.manifest, self.meta)
        with self.assertRaises(ValueError):
            run.merge_shards([paired], self.manifest, self.meta, self.identities)

    def test_partial_strata_suppressed_both_stages_and_micro_sums(self):
        shards = [self.shard(stage, i) for stage in run.STAGES for i in range(6)]
        partial = run.merge_shards(shards[:-1], self.manifest, self.meta)
        report = run.paired_report(partial, self.manifest, self.meta)["groups"]
        scans = report["native_signed_scan"]
        self.assertEqual(scans["paired"], 4)
        self.assertEqual(scans["stages"]["base"]["completed"], 5)
        for stage in run.STAGES:
            self.assertIsNone(scans["stages"][stage]["micro_CER"])
            self.assertIsNone(scans["stages"][stage]["micro_WER"])
        full = run.paired_report(run.merge_shards(shards, self.manifest, self.meta),
                                 self.manifest, self.meta)["groups"]["native_signed_scan"]
        for stage in run.STAGES:
            rows = [s["counts"] for s in shards if s["stage"] == stage and
                    s["page"]["source_kind"] == "native_signed_scan"]
            self.assertAlmostEqual(full["stages"][stage]["micro_CER"],
                                   sum(p["char_errors"] for p in rows)/sum(p["char_reference"] for p in rows))
            self.assertAlmostEqual(full["stages"][stage]["micro_WER"],
                                   sum(p["word_errors"] for p in rows)/sum(p["word_reference"] for p in rows))

    def test_notebook_evaluate_exercises_real_dispatch_and_download(self):
        notebook = json.loads((ROOT/"notebooks/vietink_external_holdout.ipynb").read_text())
        cell = ast.parse("".join(notebook["cells"][5]["source"]))
        function = next(node for node in cell.body if isinstance(node, ast.FunctionDef) and node.name == "evaluate")
        code = compile(ast.Module(body=[function], type_ignores=[]), "<notebook evaluate>", "exec")
        class Stub(Receiver):
            def eval(self):
                pass
            def infer(self, *_args, **_kwargs):
                self.generate(max_new_tokens=8192)
                return "private fixture prediction"
        model = Stub()
        downloads = []
        env = dict(vars(run))
        env.update(FastVisionModel=SimpleNamespace(for_inference=lambda _: None),
                   PeftModel=Wrapper, get_model_status=lambda _: None,
                   SHARDS=self.folder, OUT=self.folder, manifest=self.manifest, meta=self.meta,
                   identities=self.identities, records=self.records[:1], tokenizer=None,
                   files=SimpleNamespace(download=downloads.append),
                   torch=SimpleNamespace(inference_mode=contextlib.nullcontext),
                   redirect_stdout=contextlib.redirect_stdout, redirect_stderr=contextlib.redirect_stderr,
                   os=os, time=time)
        exec(code, env)
        env["evaluate"](model, "base")
        self.assertEqual(len(downloads), 1)
        shard = json.loads(Path(downloads[0]).read_text())
        self.assertEqual(shard["generation"], self.calls)
        self.assertNotIn("generate", vars(model))
        env["evaluate"](model, "base")
        self.assertEqual(len(downloads), 1)
        env["SHARDS"] = self.folder / "unobserved"
        model.infer = Stub().infer
        # This receiver differs from the model; base provenance must fail.
        with self.assertRaises(RuntimeError):
            env["evaluate"](model, "base")
        self.assertFalse(env["SHARDS"].exists())

    def test_cli_real_entrypoint(self):
        for stage in run.STAGES:
            run.save_shard(self.folder, self.shard(stage), self.manifest, self.meta)
        completed = subprocess.run([sys.executable, str(ROOT/"research/sharded_eval.py"),
                                    str(self.folder)], capture_output=True, text=True, check=True)
        report = json.loads(completed.stdout)["groups"]
        self.assertEqual(report["born_digital_rasterized_200dpi"]["paired"], 1)
        self.assertEqual(report["native_signed_scan"]["paired"], 0)
        self.assertNotIn("private fixture", completed.stdout)


if __name__ == "__main__":
    unittest.main()
