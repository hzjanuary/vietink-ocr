"""Frozen external evaluation: test invariants and pure metric semantics offline."""
import importlib.util
import json
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("external_eval", ROOT / "research/external_eval.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ExternalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.manifest = module.load_manifest()
        self.records = [{"id": r["id"], "text": "Tiếng Việt"} for r in self.manifest["holdout"]]
        self.predictions = [{"id": r["id"], "prediction": "Tiếng Việt"} for r in self.records]

    def test_frozen_source_strata(self):
        self.assertEqual(len(self.manifest["holdout"]), 6)
        kinds = [r["source_kind"] for r in self.manifest["holdout"]]
        self.assertEqual(kinds.count("native_signed_scan"), 5)
        self.assertEqual(kinds.count("born_digital_rasterized_200dpi"), 1)
        original = json.loads((ROOT / "results/real_scan_partial.json").read_text())
        prior = {r["id"] for r in original["paired"] + original["unpaired"]}
        self.assertEqual(prior, set(self.manifest["excluded_prior_diagnostic"]))
        self.assertFalse(prior & {r["id"] for r in self.manifest["holdout"]})
        self.assertEqual([r["source_kind"] for r in original["paired"]], [
            "native_signed_scan", "born_digital_rasterized_200dpi"])
        self.assertEqual(original["unpaired"][0]["source_kind"], "born_digital_rasterized_200dpi")
        self.assertEqual(original["paired"][0]["base_CER"], 2.6525)
        self.assertEqual(original["paired"][0]["adapted_CER"], .6593)
        self.assertEqual(original["paired"][1]["base_CER"], .6698)
        self.assertEqual(original["paired"][1]["adapted_CER"], .4229)

    def test_metadata_checksum_precedes_parsing_and_image_fetch(self):
        import sys
        import types
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "holdout"
            # Different metadata has no opportunity to parse JSON or fetch images.
            fake_pil = types.ModuleType("PIL")
            fake_pil.Image = None
            with patch.dict(sys.modules, {"PIL": fake_pil}), patch.object(
                    module, "get_bytes", return_value=b"not frozen metadata") as fetch:
                with self.assertRaisesRegex(ValueError, "Metadata checksum"):
                    module.prepare(out, self.manifest)
                self.assertEqual(fetch.call_count, 1)
                self.assertTrue(fetch.call_args.args[0].endswith("/real/metadata.jsonl"))
                self.assertEqual(list(out.iterdir()), [])
        self.assertRegex(self.manifest["metadata_sha256"], r"^[0-9a-f]{64}$")

    def test_nfc_whitespace_and_diacritics(self):
        self.assertEqual(module.score_page("Tie\u0302\u0301ng  Việt", "Tiếng\nViệt")["CER"], 0)
        self.assertGreater(module.score_page("Tiếng Việt", "Tieng Viet")["CER"], 0)
        self.assertEqual(module.score_page("abc", "")["CER"], 1)
        self.assertGreater(module.score_page("a", "aaaa")["CER"], 1)
        self.assertEqual(module.score_page("một hai", "một ba")["WER"], .5)

    def test_complete_report_is_redacted_and_separate_strata(self):
        result = module.score_holdout(self.records, self.predictions, self.manifest)
        self.assertEqual(result["completed"], 6)
        self.assertEqual(result["groups"]["native_signed_scan"]["micro_CER"], 0)
        self.assertEqual(result["groups"]["born_digital_rasterized_200dpi"]["micro_CER"], 0)
        self.assertNotIn("Tiếng Việt", json.dumps(result, ensure_ascii=False))
        self.assertNotIn("reference", result["pages"][0])
        self.assertNotIn("prediction", result["pages"][0])

    def test_missing_page_is_not_silently_dropped(self):
        result = module.score_holdout(self.records, self.predictions[:-1], self.manifest)
        self.assertEqual(result["completed"], 5)
        self.assertIsNone(result["groups"]["native_signed_scan"]["micro_CER"])
        self.assertEqual(result["groups"]["born_digital_rasterized_200dpi"]["micro_CER"], 0)
        self.assertEqual(result["pages"][-1]["status"], "missing")
        errors = self.predictions[:-1] + [{"id": self.predictions[-1]["id"], "status": "timeout"}]
        self.assertEqual(module.score_holdout(self.records, errors, self.manifest)["pages"][-1]["status"], "timeout")

    def test_measured_comparator_contains_complete_counted_pages(self):
        report = json.loads((ROOT / "results/external_holdout_tesseract_cpu.json").read_text())
        self.assertEqual(report["completed"], 6)
        self.assertEqual(report["expected"], 6)
        self.assertEqual(report["revision"], self.manifest["revision"])
        self.assertEqual({page["id"] for page in report["pages"]}, {row["id"] for row in self.manifest["holdout"]})
        for kind, group in report["groups"].items():
            pages = [p for p in report["pages"] if p["source_kind"] == kind]
            self.assertEqual(group["completed"], len(pages))
            self.assertAlmostEqual(group["micro_CER"], sum(p["char_errors"] for p in pages) / sum(p["char_reference"] for p in pages))
            self.assertAlmostEqual(group["micro_WER"], sum(p["word_errors"] for p in pages) / sum(p["word_reference"] for p in pages))
            self.assertTrue(all(p["status"] == "ok" for p in pages))
            self.assertTrue(all("prediction" not in p and "text" not in p for p in pages))

    def test_reject_duplicate_or_unexpected_ids(self):
        with self.assertRaises(ValueError):
            module.score_holdout(self.records, self.predictions + [self.predictions[0]], self.manifest)
        with self.assertRaises(ValueError):
            module.score_holdout(self.records, self.predictions + [{"id": "unexpected", "prediction": ""}], self.manifest)
        with self.assertRaises(ValueError):
            module.score_holdout(self.records[:-1], self.predictions, self.manifest)


if __name__ == "__main__":
    unittest.main()
