"""Tests for the read-only S3.04 analysis module on synthetic tables (no course data, no private paths)."""
import hashlib
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as A  # noqa: E402
import evaluation as E  # noqa: E402
import metrics as M  # noqa: E402
from test_bootstrap import p1a_table, with_scores  # noqa: E402


class TestComparisons(unittest.TestCase):
    def setUp(self):
        base = p1a_table(seed=3, sep=1.0)
        rng = np.random.default_rng(9)
        better = with_scores(base, base["label_binary"] * 2.5 + rng.normal(size=len(base)))
        self.b = {("NEW", "p1a"): SimpleNamespace(table=better), ("REF", "p1a"): SimpleNamespace(table=base)}

    def test_interval_row_matches_the_shared_bootstrap_and_reading_rule(self):
        r = A.paired(self.b, "NEW", "REF", "p1a", B_=200, seed=5)
        direct = E.paired_table_bootstrap(self.b["NEW", "p1a"].table, self.b["REF", "p1a"].table, "p1a", B=200, seed=5)
        row = A.interval_row(r, "NEW", "REF", "registered", rule="directional")
        self.assertEqual(row["delta_pp"], 100 * direct["delta"])
        self.assertEqual((row["ci_low_pp"], row["ci_high_pp"]), (100 * direct["ci_low"], 100 * direct["ci_high"]))
        self.assertAlmostEqual(row["relative_change_pct"], 100 * direct["delta"] / direct["endpoint_ref"])
        self.assertEqual(row["decision"], M.read_delta_ci(direct["ci_low"], direct["ci_high"]))
        self.assertEqual(row["decision"], "evidence for")          # the new scores separate the classes better
        self.assertEqual(row["n_valid"] + row["n_invalid"], 200)

    def test_two_sided_rule_and_unit_rows(self):
        r = A.paired(self.b, "REF", "NEW", "p1a", B_=200, seed=5)
        row = A.interval_row(r, "REF", "NEW", "registered", rule="two-sided")
        self.assertEqual(row["decision"], "supports (M_new worse)")
        unit = A.interval_row(r, "REF", "NEW", "descriptive", unit="dac")
        self.assertEqual((unit["cell"], unit["n_units"]), ("p1a dac", 1))
        self.assertNotIn("decision", unit)

    def test_heterogeneity_flags_a_unit_reversal(self):
        per = {u: {"eer_new": .1, "eer_ref": .2, "delta": d, "ci_low": lo, "ci_high": hi, "ci_status": "ok",
                   "n_valid": 10, "n_invalid": 0, "n_real": 85, "n_fake": 85}
               for u, d, lo, hi in (("dac", -.3, -.4, -.2), ("funcodec", -.2, -.3, -.1), ("speech_tokenizer", .1, .05, .2))}
        res = {"registered": {"H1": {"delta_pp": -13.3, "per_codec": per},
                              "H1b": {"delta_pp": -1.0, "per_codec": per}, "H2": {"delta_pp": -1.0, "per_codec": per}},
               "descriptive": [], "exploratory": [], "per_unit_descriptive": []}
        h = A.heterogeneity(res, pairs=(("M2", "M0"),))
        self.assertEqual(h.set_index("unit")["reversal"].to_dict(), {"dac": False, "funcodec": False, "speech_tokenizer": True})
        self.assertEqual(h.set_index("unit").loc["speech_tokenizer", "side"], "above 0")


class TestUnchangedAndDegeneracy(unittest.TestCase):
    def test_json_diff_skips_only_book_keys(self):
        a = {"units": {"repeat0": {"eer": {"value": 0.1}, "mailabs_false_alarm_by_book": {"x": 1},
                                   "appendix_c": {"mailabs_real_flagged_per_narrator_book": {"a": 1}, "A12": 3}}}}
        b = json.loads(json.dumps(a))
        b["units"]["repeat0"]["mailabs_false_alarm_by_book"] = {"y": 2}
        b["units"]["repeat0"]["appendix_c"]["mailabs_real_flagged_per_narrator_book"] = {"b": 2}
        self.assertEqual(A.json_diff(a, b), [])
        b["units"]["repeat0"]["appendix_c"]["A12"] = 4
        b["units"]["repeat0"]["eer"]["value"] = 0.2
        self.assertEqual(sorted(A.json_diff(a, b)), [("units", "repeat0", "appendix_c", "A12"),
                                                     ("units", "repeat0", "eer", "value")])

    def _table(self, raw):
        n = len(raw)
        return pd.DataFrame({"group": "g", "task": "g/fold0", "subset": "eval", "raw": raw, "aligned": np.asarray(raw) - .3,
                             "label_binary": [0, 1] * (n // 2)})

    def _record(self, **over):
        r = {"group": "g", "task": "g/fold0", "tau": .3, "iqr": .2, "n_oof_real": 100, "n_oof_fake": 0,
             "n_train_real": 100, "n_fit_final": 100, "fit_info": {"gamma_value": 1 / 1536, "n_support_vectors": 7,
                                                                   "n_features": 1536}}
        r.update(over)
        return r

    def test_healthy_scores_are_not_degenerate(self):
        d = A.m3_degeneracy(self._table(np.linspace(0, 1, 40)), [self._record()])
        self.assertFalse(d["degenerate"])
        self.assertEqual(set(d["flagged"].values()), {0})

    def test_each_criterion_fires(self):
        cases = {"D1_nonfinite": (np.r_[np.nan, np.linspace(0, 1, 39)], {}),
                 "D2_constant_or_near_constant": (np.r_[np.zeros(30), np.linspace(1, 2, 10)], {}),
                 "D3_collapsed_variance": (np.linspace(0, 1, 40), {"iqr": 0.0}),
                 "D4_failed_fit": (np.linspace(0, 1, 40), {"fit_info": {"gamma_value": 1e-3, "n_support_vectors": 0}}),
                 "too_few_heldout_real": (np.linspace(0, 1, 40), {"n_oof_real": 19})}
        for name, (raw, over) in cases.items():
            d = A.m3_degeneracy(self._table(raw), [self._record(**over)])
            self.assertEqual(d["flagged"][name], 1, name)
            self.assertTrue(d["degenerate"], name)

    def test_performance_below_chance_is_not_degeneracy(self):
        t = self._table(np.linspace(0, 1, 40))
        t["raw"] = np.where(t["label_binary"] == 1, -t["raw"], t["raw"])   # inverted ranking, still healthy scores
        self.assertFalse(A.m3_degeneracy(t, [self._record()])["degenerate"])


class TestDescriptiveMetrics(unittest.TestCase):
    def setUp(self):
        self.t = pd.DataFrame({
            "group": ["d1"] * 6 + ["d1"] * 3, "subset": ["eval"] * 6 + ["mailabs"] * 3,
            "dataset": ["CodecFake"] * 6 + ["M-AILABS"] * 3, "label_binary": [0, 0, 0, 1, 1, 1, 0, 0, 0],
            "aligned": [-1, -.5, .2, .3, -.1, 1, .5, -.5, -.2], "speaker_id": ["s"] * 6 + ["n1"] * 3,
            "source_group_id": [f"CodecFake:x{i}" for i in range(6)]
            + ["M-AILABS:somebook_02_reader_64kb_f000001.wav", "M-AILABS:somebook_03_f000002.wav",
               "M-AILABS:other_04_f000003.wav"]})

    def test_real_recall_is_one_minus_the_false_alarm_rate(self):
        rr = A.real_recall(self.t)["units"]["d1"]
        self.assertEqual((rr["all"]["k"], rr["all"]["n"]), (2, 3))
        self.assertEqual((rr["auxiliary_mailabs"]["k"], rr["auxiliary_mailabs"]["n"]), (2, 3))
        fa = M.rate((self.t.query("subset == 'eval' and label_binary == 0")["aligned"] >= 0).sum(), 3)
        self.assertAlmostEqual(rr["all"]["rate"], 1 - fa["rate"])

    def test_book_table_has_books_not_file_names(self):
        b = A.book_false_alarms(self.t, subset="mailabs")["d1"]
        self.assertEqual(sorted(b), ["n1 / other", "n1 / somebook"])
        self.assertNotIn(".wav", json.dumps(b))
        self.assertEqual((b["n1 / somebook"]["k"], b["n1 / somebook"]["n"]), (1, 2))

    def test_transfer_summary_and_offset(self):
        s = A.transfer_summary(self.t).iloc[0]
        self.assertEqual((s["miss"]["k"], s["false_alarm"]["k"], s["mailabs_false_alarm"]["k"]), (1, 1, 1))
        self.assertEqual(s["real_recall"]["k"] + s["false_alarm"]["k"], 3)
        self.assertIsNone(A.eer_point_offset([0, 0], [1, 2]))

    def test_error_overlap_counts_partition_each_class(self):
        a = p1a_table(seed=1)
        b = with_scores(a, -a["aligned"].to_numpy())
        o = A.error_overlap(a, b)
        self.assertTrue(((o["both"] + o["only_a"] + o["only_b"] + o["neither"]) == o["n"]).all())
        self.assertTrue(np.allclose(o["spearman_scores"], -1))


class TestM3RecordAuditAndEndpoints(unittest.TestCase):
    def test_record_audit_reports_alignment_counts_and_gamma(self):
        recs = [{"task": f"g/fold{k}", "tau": .3 + k / 10, "n_oof_fake": 0, "n_fit_final": 100, "n_train_real": 100,
                 "n_oof_real": 100, "chosen_params": {"nu": .05, "gamma": "scale"},
                 "oof_real_stats_by_dataset": {"A": {"median": -.2}, "B": {"median": .1}},
                 "fit_info": {"gamma_value": 1 / 16, "n_features": 16, "n_support_vectors": 9}} for k in range(2)]
        raw = np.linspace(-1, 1, 8)
        t = pd.DataFrame({"task": ["g/fold0"] * 4 + ["g/fold1"] * 4, "raw": raw})
        t["aligned"] = t["raw"] - t["task"].map({"g/fold0": .3, "g/fold1": .4})
        a = A.m3_record_audit(SimpleNamespace(table=t, thresholds=recs))
        self.assertEqual(a["max_abs_aligned_minus_raw_minus_tau"], 0.0)
        self.assertTrue(a["tau_above_every_dataset_oof_real_median"] and a["n_oof_fake_all_zero"] and a["fit_counts_consistent"])
        self.assertEqual(a["gamma_times_n_features_range"], [1.0, 1.0])
        self.assertAlmostEqual(a["support_vector_fraction_range"][0], 0.09)
        recs[1]["n_oof_fake"] = 3
        self.assertFalse(A.m3_record_audit(SimpleNamespace(table=t, thresholds=recs))["n_oof_fake_all_zero"])

    def test_ranks_order_by_eer(self):
        e = pd.DataFrame({"model": ["a", "b", "a", "b"], "cell": ["p1a", "p1a", "p0cv", "p0cv"], "eer": [.3, .1, .1, .2]})
        self.assertEqual(A.ranks(e), {"p1a": ["b", "a"], "p0cv": ["a", "b"]})


class TestCentroidAndIntegrity(unittest.TestCase):
    def test_centroid_distance_tracks_a_distance_score(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(60, 8)).astype(np.float32)
        pool = pd.DataFrame({"uid": [f"u{i}" for i in range(60)], "label_binary": [0] * 40 + [0, 1] * 10})
        task = SimpleNamespace(name="r/fold0", train=np.arange(40), eval=np.arange(40, 60))
        mu, sd = X[:40].mean(0), X[:40].std(0)
        dist = np.sqrt((((X[40:] - mu) / sd) ** 2).sum(1))
        table = pd.DataFrame({"task": "r/fold0", "subset": "eval", "uid": pool["uid"][40:].to_numpy(),
                              "label_binary": pool["label_binary"][40:].to_numpy(), "raw": dist})
        rec = [{"task": "r/fold0", "fit_info": {"gamma_value": 1 / 8}}]
        d = A.centroid_diagnostics(X, pool, [task], table, rec, max_pairs=500).iloc[0]
        self.assertAlmostEqual(d["spearman_dist_vs_raw_all"], 1.0)
        self.assertEqual(d["n_real_train"], 40)
        self.assertGreater(d["gamma_x_median_sq"], 0)

    def test_verify_frozen_detects_changes_and_writable_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            f = out / "stage3_runs" / "b1" / "scores.csv"
            f.parent.mkdir(parents=True)
            f.write_text("x\n")
            man = out / "manifest_s3-03.json"
            man.write_text(json.dumps({"runs": [{"folder": "b1", "files_sha256": {
                "scores.csv": hashlib.sha256(b"x\n").hexdigest()}}]}))
            expected = hashlib.sha256(man.read_bytes()).hexdigest()
            self.assertEqual(A.verify_frozen(out, expected)["writable_entries"], 3)   # stage3_runs, b1, scores.csv
            for p in (f, f.parent, f.parent.parent):
                os.chmod(p, os.stat(p).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            try:
                self.assertTrue(A.verify_frozen(out, expected)["ok"])
                self.assertFalse(A.verify_frozen(out, "0" * 64)["ok"])
            finally:
                for p in (f.parent.parent, f.parent, f):
                    os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)


if __name__ == "__main__":
    unittest.main()
