import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).parents[1] / "scripts" / "run_offline_extension.py"
spec = importlib.util.spec_from_file_location("offline", SCRIPT)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)


class OfflineContractTests(unittest.TestCase):
    def rows(self, preds):
        gold = ["supported", "partially_supported", "not_supported"]
        return [{"parent_id": f"p{i}", "gold_label": gold[i], "prediction": p} for i, p in enumerate(preds)]

    def test_metrics_and_binary_collapse(self):
        m = mod.metrics(self.rows(["supported", "partially_supported", None]))
        self.assertEqual(m["n"], 3); self.assertEqual(m["valid"], 2); self.assertEqual(m["invalid_or_missing"], 1)
        self.assertIn("binary_macro_f1", m); self.assertEqual(len(m["confusion_matrix"]), 4)

    def test_duplicate_detection(self):
        with self.assertRaises(ValueError): mod.index([{"parent_id": "x"}, {"parent_id": "x"}])

    def test_tie_priority_and_null_votes(self):
        a = mod.index(self.rows(["supported", None, "not_supported"]))
        b = mod.index(self.rows(["partially_supported", "not_supported", None]))
        out = mod.plurality({"a": a, "b": b}, ["p0", "p1", "p2"])
        self.assertEqual(out[0]["prediction"], "partially_supported")
        self.assertEqual(out[1]["valid_votes"], 1)

    def test_exact_mcnemar(self):
        rows = [{"a_correct": True, "b_correct": False}, {"a_correct": False, "b_correct": True}]
        result = mod.mcnemar(rows)
        self.assertEqual(result["b_baseline_only_correct"], 1); self.assertEqual(result["c_new_only_correct"], 1)


if __name__ == "__main__": unittest.main()
