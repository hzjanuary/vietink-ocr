"""Offline consistency checks for the research artifacts. No GPU or network."""
import ast
import json
import math
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))

class ResearchArtifactTests(unittest.TestCase):
    def test_notebook_is_valid_python_and_has_no_saved_outputs(self):
        for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
            book = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(book["nbformat"], 4)
            code = [c for c in book["cells"] if c["cell_type"] == "code"]
            self.assertGreater(len(code), 0)
            for i, cell in enumerate(code):
                source = cell["source"]
                if isinstance(source, list):
                    source = "".join(source)
                ast.parse(source, filename=f"{path.name} cell {i}")
                self.assertEqual(cell.get("outputs", []), [])
                # Reject accidentally embedded literal HF credentials, not secret names.
                self.assertIsNone(re.search(r"hf_[A-Za-z0-9]{25,}", source))

    def test_checkpoint_and_smoke_are_consistent(self):
        train = load("results/retraining_summary.json")
        smoke = load("results/fresh_checkpoint_smoke.json")
        checkpoint = train["checkpoint"]
        self.assertEqual(checkpoint["repo"], "hzjanuary/VietInk-OCR-3B")
        self.assertRegex(checkpoint["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(checkpoint["sha256"], smoke["checkpoint_sha256"])
        self.assertEqual(checkpoint["revision"], smoke["uploaded_revision"])
        self.assertRegex(smoke["model_public_revision"], r"^[0-9a-f]{40}$")
        self.assertGreater(checkpoint["bytes"], 0)
        self.assertGreater(train["training"]["completed_steps"], 0)
        self.assertTrue(smoke["download_checksum_verified"])
        self.assertTrue(smoke["fresh_adapter_reload_verified"])
        pairs = smoke["paired"]
        self.assertEqual(len(pairs), smoke["adapted"]["samples"])
        self.assertEqual(len({p["id"] for p in pairs}), len(pairs))
        self.assertEqual(smoke["baseline"]["samples"], smoke["adapted"]["samples"])

    def test_reports_preserve_paired_counts_and_real_scan_scope(self):
        for path in ("development_summary", "synthetic_test_summary", "fresh_checkpoint_smoke"):
            report = load(f"results/{path}.json")
            self.assertEqual(report["baseline"]["samples"], report["adapted"]["samples"])
            for method in ("baseline", "adapted"):
                for metric in ("micro_CER", "micro_WER", "macro_CER"):
                    n = report[method][metric]
                    self.assertTrue(math.isfinite(n) and n >= 0)
                self.assertGreaterEqual(report[method]["reading_order_exact"], 0)
                self.assertLessEqual(report[method]["reading_order_exact"], 1)
        real = load("results/real_scan_partial.json")
        self.assertTrue(real["unpaired"])
        for row in real["unpaired"]:
            self.assertIsNone(row["adapted_CER"])
            self.assertIsNone(row["adapted_WER"])

if __name__ == "__main__":
    unittest.main()
