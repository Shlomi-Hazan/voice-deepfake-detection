"""Tests for the table-level paired component bootstrap, coverage checks and protocol endpoints."""
import sys
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluation as E  # noqa: E402
import metrics as M  # noqa: E402


def p1a_table(seed=0, sep=1.0, pairs=85, comp_size=5, fake_comp_only=None):
    """A P1a-shaped table: 3 codec units x 5 folds, 85 pairs per codec, Real sources shared across units."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in E.CODECS:
        for i in range(pairs):
            comp = f"cf{i // comp_size}"
            fold = i % 5
            for label, uid in ((0, f"real{i}"), (1, f"{u}_fake{i}")):
                is_fake = label == 1 and (fake_comp_only is None or comp == fake_comp_only)
                y = 1 if is_fake else (0 if label == 0 else None)
                if y is None:
                    continue
                rows.append({"protocol": "p1a", "group": u, "task": f"codec={u}/fold{fold}", "subset": "eval",
                             "uid": uid, "dataset": "CodecFake", "label_binary": y, "component": comp,
                             "generator": u if y else "bonafide", "speaker_id": f"s{i % 7}", "source_group_id": f"src{i}"})
    t = pd.DataFrame(rows)
    t["aligned"] = t["label_binary"] * sep + rng.normal(size=len(t))
    t["aligned_iqr"] = t["aligned"] / 1.7
    return t


def with_scores(t, scores):
    out = t.copy()
    out["aligned"] = scores
    out["aligned_iqr"] = scores / 2.0
    return out


def p0_table(seed=0):
    """A small P0-CV-like table with ASVspoof5, CodecFake and M-AILABS rows in 3 repeats (partial sizes)."""
    rng = np.random.default_rng(seed)
    rows = []
    clips = []
    for ds, n_comp in (("ASVspoof5", 30), ("CodecFake", 12), ("M-AILABS", 3)):
        for c in range(n_comp):
            for j in range(4):
                y = 0 if ds == "M-AILABS" else j % 2
                clips.append((f"{ds}:{c}:{j}", ds, f"{ds[:2]}{c}", y))
    for r in range(3):
        for k, (uid, ds, comp, y) in enumerate(clips):
            rows.append({"protocol": "p0cv", "group": f"repeat{r}", "task": f"repeat{r}/fold{k % 5}", "subset": "eval",
                         "uid": uid, "dataset": ds, "label_binary": y, "component": comp})
    t = pd.DataFrame(rows)
    t["aligned"] = t["label_binary"] * 1.2 + rng.normal(size=len(t)) + 0.8 * (t["dataset"] == "M-AILABS")
    t["aligned_iqr"] = t["aligned"] / 1.3
    return t


class SpySampler(E.UniqueComponentSampler):
    draws = []

    def draw(self, rng):
        m = super().draw(rng)
        SpySampler.draws.append(m.copy())
        return m


class TestTableBootstrap(unittest.TestCase):
    def test_identical_models_give_zero_in_every_replicate(self):
        t = p1a_table()
        r = E.paired_table_bootstrap(t, t, "p1a", B=200, keep_replicates=True)
        self.assertEqual(r["delta"], 0.0)
        self.assertTrue(all(d == 0 for d in r["replicates"]["delta"]))
        self.assertEqual((r["ci_low"], r["ci_high"]), (0.0, 0.0))
        self.assertEqual(r["n_valid"] + r["n_invalid"], 200)
        self.assertEqual(r["scope"], "complete protocol")

    def test_one_draw_per_replicate_shared_by_all_units_and_both_models(self):
        ref = p1a_table(seed=1)
        new = with_scores(ref, ref["aligned"].to_numpy() + np.random.default_rng(7).normal(0, 0.8, len(ref)))
        SpySampler.draws = []
        r = E.paired_table_bootstrap(new, ref, "p1a", B=6, sampler_factory=SpySampler, keep_replicates=True)
        self.assertEqual(len(SpySampler.draws), 6)                          # once per replicate, not per unit/model
        m = E.match_tables(new, ref, "p1a")
        sampler = E.UniqueComponentSampler(m["dataset"], m["component"])
        code = sampler.codes(m["dataset"], m["component"])
        for b, mult in enumerate(SpySampler.draws):
            w = mult[code]
            per_unit = []
            for u in E.CODECS:
                idx = np.flatnonzero((m["group"] == u).to_numpy())
                rep = np.repeat(idx, w[idx])                                # the SAME multiplicities for both models
                y = m["label_binary"].to_numpy()[rep]
                per_unit.append(M.eer_metric(y, m["aligned_new"].to_numpy()[rep]).value
                                - M.eer_metric(y, m["aligned_ref"].to_numpy()[rep]).value)
                self.assertAlmostEqual(r["replicates"]["per_unit"][u][b], per_unit[-1], places=12)
            self.assertAlmostEqual(r["replicates"]["delta"][b], np.mean(per_unit), places=12)
        # a component's clips move together: Real sources shared by the three units get one weight
        self.assertEqual(sampler.blocks[0].size, len(set(m["component"])))

    def test_deterministic_for_a_fixed_seed(self):
        ref = p1a_table(seed=2)
        new = with_scores(ref, ref["aligned"].to_numpy() * 0.5 + np.random.default_rng(3).normal(size=len(ref)))
        a = E.paired_table_bootstrap(new, ref, "p1a", B=150, seed=20261219)
        b = E.paired_table_bootstrap(new, ref, "p1a", B=150, seed=20261219)
        c = E.paired_table_bootstrap(new, ref, "p1a", B=150, seed=1)
        self.assertEqual(a, b)
        self.assertNotEqual((a["ci_low"], a["ci_high"]), (c["ci_low"], c["ci_high"]))
        self.assertEqual(a["seed"], 20261219)

    def test_known_delta_is_inside_the_ci(self):
        # population EER of a unit-variance Gaussian pair with separation d is Phi(-d/2)
        ref = p1a_table(seed=4, sep=0.0)
        new = p1a_table(seed=5, sep=2.0)
        known = norm.cdf(-1.0) - 0.5
        r = E.paired_table_bootstrap(new, ref, "p1a", B=400)
        self.assertLess(r["ci_low"], known)
        self.assertGreater(r["ci_high"], known)
        self.assertLess(r["ci_high"], 0)

    def test_invalid_replicates_are_counted_and_flagged(self):
        # every codec's fakes sit in one component: resamples that miss it leave a unit with no Fake
        ref = p1a_table(seed=6, fake_comp_only="cf3")
        new = with_scores(ref, ref["aligned"].to_numpy() + 0.1)
        r = E.paired_table_bootstrap(new, ref, "p1a", B=300, require_complete=False)   # 90 clips per unit: partial
        self.assertGreater(r["n_invalid"], 0)
        self.assertEqual(r["n_valid"] + r["n_invalid"], 300)
        self.assertTrue(r["ci_status"].startswith("unreliable"))
        for u in E.CODECS:
            self.assertEqual(r["per_unit"][u]["n_valid"] + r["per_unit"][u]["n_invalid"], 300)

    def test_single_unit_reproduces_the_pooled_function(self):
        t = p1a_table(seed=8)
        t = t[t["group"] == "dac"]
        new = with_scores(t, t["aligned"].to_numpy() + np.random.default_rng(1).normal(0, 0.7, len(t)))
        r = E.paired_table_bootstrap(new, t, "p1a", B=200, seed=11, require_complete=False)
        m = E.match_tables(new, t, "p1a")
        old = M.paired_bootstrap_delta_eer(m["label_binary"], m["aligned_new"], m["aligned_ref"], m["component"],
                                           m["dataset"], B=200, seed=11)
        self.assertAlmostEqual(r["delta"], old["delta_eer"], places=12)
        self.assertAlmostEqual(r["ci_low"], old["ci_low"], places=12)
        self.assertAlmostEqual(r["ci_high"], old["ci_high"], places=12)

    def test_iqr_sensitivity_scores_are_supported(self):
        ref = p1a_table(seed=9)
        new = with_scores(ref, ref["aligned"].to_numpy() + np.random.default_rng(2).normal(0, 1, len(ref)))
        new["aligned_iqr"] = new["aligned"] * np.where(new["group"] == "dac", 3.0, 1.0)   # scale differs by unit only
        a = E.paired_table_bootstrap(new, ref, "p1a", B=50, score="aligned")
        b = E.paired_table_bootstrap(new, ref, "p1a", B=50, score="aligned_iqr")
        self.assertEqual(b["score"], "aligned_iqr")
        self.assertAlmostEqual(a["delta"], b["delta"], places=12)       # EER per unit is scale-invariant
        with self.assertRaises(ValueError):
            E.paired_table_bootstrap(new, ref, "p1a", B=5, score="raw")


class TestMatching(unittest.TestCase):
    def test_row_order_does_not_matter(self):
        ref = p1a_table(seed=3)
        new = with_scores(ref, ref["aligned"].to_numpy() + 0.3 * np.random.default_rng(0).normal(size=len(ref)))
        a = E.paired_table_bootstrap(new, ref, "p1a", B=40)
        b = E.paired_table_bootstrap(new.sample(frac=1, random_state=1), ref.sample(frac=1, random_state=2), "p1a", B=40)
        self.assertEqual(a, b)

    def test_duplicate_missing_and_mismatched_keys_are_rejected(self):
        ref = p1a_table()
        with self.assertRaises(ValueError):
            E.match_tables(pd.concat([ref, ref.iloc[:1]]), ref, "p1a")
        with self.assertRaises(ValueError):
            E.match_tables(ref.iloc[1:], ref, "p1a")
        bad = ref.copy()
        bad.loc[bad.index[0], "label_binary"] = 1 - bad.loc[bad.index[0], "label_binary"]
        with self.assertRaises(ValueError):
            E.match_tables(bad, ref, "p1a")
        bad = ref.copy()
        bad.loc[bad.index[0], "component"] = "elsewhere"
        with self.assertRaises(ValueError):
            E.match_tables(bad, ref, "p1a")

    def test_uid_alone_is_not_the_key(self):
        # the same Real uid appears in all three codec units; matching keeps them apart
        ref = p1a_table()
        m = E.match_tables(ref, ref, "p1a")
        self.assertEqual(len(m), len(ref))
        self.assertGreater(m["uid"].duplicated().sum(), 0)


class TestCoverageAndScope(unittest.TestCase):
    def test_partial_tables_are_refused_for_real_comparisons(self):
        t = p1a_table()
        part = t[t["group"] != "dac"]
        with self.assertRaises(E.IncompleteProtocol):
            E.paired_table_bootstrap(part, part, "p1a", B=5)
        r = E.paired_table_bootstrap(part, part, "p1a", B=5, require_complete=False)
        self.assertTrue(r["scope"].startswith("PARTIAL"))
        s = E.summary(part, "p1a")
        self.assertFalse(s["complete_protocol"])
        self.assertIn("not a protocol result", s["notice"])

    def test_smoke_label_is_never_a_protocol_result(self):
        t = p1a_table()
        t.insert(0, "run_label", "smoke")
        self.assertFalse(E.coverage(t, "p1a")["complete"])
        with self.assertRaises(E.IncompleteProtocol):
            E.paired_table_bootstrap(t, t, "p1a", B=5)
        t["run_label"] = "stage3"
        self.assertTrue(E.coverage(t, "p1a")["complete"])

    def test_complete_p1a_table_passes_coverage(self):
        cov = E.coverage(p1a_table(), "p1a")
        self.assertTrue(cov["complete"], cov["problems"])
        self.assertTrue(E.summary(p1a_table(), "p1a")["complete_protocol"])

    def test_missing_task_is_detected(self):
        t = p1a_table()
        t = t[t["task"] != "codec=dac/fold0"]
        self.assertFalse(E.coverage(t, "p1a")["complete"])

    def test_p2_mailabs_rows_never_enter_the_endpoint(self):
        rng = np.random.default_rng(0)
        rows = []
        for g, ds in (("ASVspoof5->CodecFake", "CodecFake"), ("CodecFake->ASVspoof5", "ASVspoof5")):
            for i in range(510):
                rows.append({"protocol": "p2", "group": g, "task": g, "subset": "eval", "uid": f"{ds}{i}",
                             "dataset": ds, "label_binary": i % 2, "component": f"{ds}{i // 6}"})
        t = pd.DataFrame(rows)
        t["aligned"] = t["label_binary"] + rng.normal(size=len(t))
        t["aligned_iqr"] = t["aligned"]
        aux = pd.DataFrame([{"protocol": "p2", "group": g, "task": g, "subset": "mailabs", "uid": f"ma{i}",
                             "dataset": "M-AILABS", "label_binary": 0, "component": f"ma{i % 3}",
                             "aligned": 50.0, "aligned_iqr": 50.0}
                            for g in ("ASVspoof5->CodecFake", "CodecFake->ASVspoof5") for i in range(240)])
        full = pd.concat([t, aux], ignore_index=True)
        new = full.copy()
        new["aligned"] = new["aligned"] + 0.2 * rng.normal(size=len(new))
        new["aligned_iqr"] = new["aligned"]
        a = E.paired_table_bootstrap(new, full, "p2", B=60)
        b = E.paired_table_bootstrap(new[new["subset"] == "eval"], full[full["subset"] == "eval"], "p2", B=60)
        self.assertEqual(a, b)
        self.assertTrue(a["endpoint_is_descriptive"])
        self.assertEqual(set(a["per_unit"]), {"ASVspoof5->CodecFake", "CodecFake->ASVspoof5"})
        self.assertTrue(E.coverage(full, "p2")["complete"])
        self.assertIn("descriptive", E.summary(full, "p2")["notice_p2"])

    def test_core_only_comparison_excludes_mailabs(self):
        t = p0_table()
        new = with_scores(t, t["aligned"].to_numpy() + np.random.default_rng(4).normal(0, 0.5, len(t)))
        full = E.paired_table_bootstrap(new, t, "p0cv", B=40, require_complete=False)
        core = E.paired_table_bootstrap(new, t, "p0cv", B=40, require_complete=False, core_only=True)
        self.assertEqual(full["n_components"] - core["n_components"], 3)
        self.assertEqual(full["per_unit"]["repeat0"]["n_real"] - core["per_unit"]["repeat0"]["n_real"], 12)
        s = E.summary(t, "p0cv")
        self.assertIn("mean_pooled_eer_over_repeats_asvspoof5_codecfake_only", s)
        self.assertIn("mean_pooled_eer_over_repeats_iqr_sensitivity_asvspoof5_codecfake_only", s)


class TestRuntime(unittest.TestCase):
    def test_p1a_sized_table_is_fast_enough(self):
        ref = p1a_table(seed=10)
        new = with_scores(ref, ref["aligned"].to_numpy() + np.random.default_rng(5).normal(size=len(ref)))
        t0 = time.perf_counter()
        E.paired_table_bootstrap(new, ref, "p1a", B=100)
        per_replicate = (time.perf_counter() - t0) / 100
        self.assertLess(per_replicate * M.DEFAULT_BOOTSTRAP_B, 120.0)          # B=2000 under ~2 minutes


if __name__ == "__main__":
    unittest.main(verbosity=2)
