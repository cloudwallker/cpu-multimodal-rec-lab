import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_rankings.py"


class ComparisonTests(unittest.TestCase):
    def test_movement_distinguishes_rank_and_set_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            for path, rows in [(a, [[1, 2], [], [], [1]]), (b, [[2, 1], [1], [], [2]])]:
                path.write_text(json.dumps([dict(user=i, items=x) for i, x in enumerate(rows)]))
            result = json.loads(subprocess.check_output([sys.executable, str(SCRIPT), str(a),
                                                        str(b), "--movement", "--explain", "3"]))
            self.assertEqual(result["movement"], {"reordered_only": 1, "membership_changed": 2})
            self.assertEqual(result["users_with_items"], 3)
            self.assertEqual(len(result["changes"]), 3)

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

    def test_explain_limits_details_without_changing_aggregate(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            left = {9: [2, 3], 7: [], 4: [8], 2: [1, 2, 3], 0: [1, 2, 9]}
            right = {9: [3, 2], 7: [2], 4: [], 2: [2, 3], 0: [1, 2]}
            for file, data in ((a, left), (b, right)):
                file.write_text(json.dumps([{"user": u, "items": items} for u, items in data.items()]),
                                encoding="utf-8-sig")
            cmd = [sys.executable, str(SCRIPT), str(a), str(b), "--k", "2"]
            result = json.loads(subprocess.check_output([*cmd, "--explain", "10"]))
            changes = result.pop("changes")
            self.assertEqual(result, json.loads(subprocess.check_output(cmd)))
            self.assertEqual([row["user"] for row in changes], [4, 7, 2, 9])
            self.assertEqual(changes[2]["added"], [3])
            self.assertEqual(changes[2]["removed"], [1])
            self.assertEqual(changes[2]["moved"], [{"item": 2, "from": 2, "to": 1}])
            self.assertEqual(changes[3]["jaccard"], 1.0)
            self.assertEqual(len(changes[3]["moved"]), 2)
            limited = json.loads(subprocess.check_output([*cmd, "--explain", "2"]))
            self.assertEqual(limited["changes"], changes[:2])
            self.assertEqual(subprocess.run([*cmd, "--explain", "-1"], capture_output=True).returncode, 2)

    def test_exposure_counts_users_per_item_at_cutoff_and_limits_only_details(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            for path, rankings in [(a, [[1, 3, 9], [1, 2], [5, 4]]),
                                   (b, [[2, 3], [2], [4, 5, 1]])]:
                path.write_text(json.dumps([{"user": u, "items": v} for u, v in enumerate(rankings)]))
            cmd = [sys.executable, str(SCRIPT), str(a), str(b), "--k", "2", "--explain", "1"]
            output = json.loads(subprocess.check_output([*cmd, "--exposure", "1"]))
            self.assertEqual(output.pop("exposure"), {
                "distinct_before": 5, "distinct_after": 4, "new_items": 0, "lost_items": 1,
                "changed_items": 2, "largest_changes": [
                    {"item": 1, "before": 2, "after": 0, "delta": -2}
                ]})
            self.assertEqual(output, json.loads(subprocess.check_output(cmd)))
            self.assertEqual(subprocess.run([*cmd, "--exposure", "-1"], capture_output=True).returncode, 2)
            a.write_text(json.dumps([{"user": 0, "items": [2]}]))
            b.write_text(json.dumps([{"user": 0, "items": [1]}]))
            shifts = json.loads(subprocess.check_output([*cmd, "--exposure", "5"]))["exposure"]
            self.assertEqual([r["item"] for r in shifts["largest_changes"]], [1, 2])
            self.assertEqual(shifts["new_items"], 1)
