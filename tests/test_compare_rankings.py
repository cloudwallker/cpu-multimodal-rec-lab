import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_rankings.py"


class ComparisonTests(unittest.TestCase):
    def test_reordered_cohort_cutoff_empty_rankings_and_incompatible_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            a.write_text(json.dumps([{"user": 1, "items": [2, 3, 4]}, {"user": 0, "items": []}]))
            b.write_text(json.dumps([{"user": 0, "items": []}, {"user": 1, "items": [3, 2, 5]}]))
            cmd = [sys.executable, str(SCRIPT), str(a), str(b)]
            for k, expected in [(1, 0.0), (2, 1.0), (3, 0.5)]:
                result = json.loads(subprocess.check_output([*cmd, "--k", str(k)]))
                self.assertEqual(result, {"k": k, "users": 2, "identical_order": 1,
                                          "users_with_items": 1, "mean_jaccard": expected})
            b.write_text("[]")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            a.write_text("[]")
            self.assertIsNone(json.loads(subprocess.check_output(cmd))["mean_jaccard"])
