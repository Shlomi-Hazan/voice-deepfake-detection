"""Tests for the shared experiment engine, feature cache, models and protocol evaluation (synthetic data)."""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402
import evaluation  # noqa: E402
import features  # noqa: E402
import metrics as M  # noqa: E402
import models  # noqa: E402
import splits  # noqa: E402
from dev_data import AllowlistError, DevelopmentAllowlist, prepare_pool  # noqa: E402
from test_splits import synthetic_raw  # noqa: E402


def synthetic_X(pool, seed=0, dim=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(len(pool), dim))
    X[:, 0] += 1.5 * pool["label_binary"].to_numpy()
    X[:, 1] += 0.7 * (pool["dataset"] == "CodecFake").to_numpy()
    return X.astype(np.float32)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = prepare_pool(synthetic_raw())
        cls.allow = DevelopmentAllowlist(cls.pool["uid"])
        cls.X = synthetic_X(cls.pool)
        cls.p0 = splits.p0cv_tasks(cls.pool, splits.generate_p0cv(cls.pool, 7), 0)

    def run_one(self, task=None, X=None, spec=models.M0_STAGE3, pool=None):
        pool = self.pool if pool is None else pool
        task = task or self.p0[0]
        return engine.run_task(pool, self.X if X is None else X, task, spec, self.allow, "repeat0", 0)


class TestFoldLocalPreprocessing(Base):
    def test_scaler_is_fit_on_training_rows_only(self):
        tr, ev = self.p0[0].train, self.p0[0].eval
        model = models.BinaryLR(C=1.0).fit(self.X[tr], self.pool["label_binary"].to_numpy()[tr])
        scaler = model.pipe.named_steps["standardscaler"]
        np.testing.assert_allclose(scaler.mean_, self.X[tr].mean(axis=0), rtol=1e-5)
        self.assertFalse(np.allclose(scaler.mean_, self.X[ev].mean(axis=0), rtol=1e-3))
        model.score(self.X[ev])                                    # scoring does not refit
        np.testing.assert_allclose(scaler.mean_, self.X[tr].mean(axis=0), rtol=1e-5)

    def test_score_direction_higher_means_fake(self):
        tr, ev = self.p0[0].train, self.p0[0].eval
        y = self.pool["label_binary"].to_numpy()
        model = models.BinaryLR(C=1.0).fit(self.X[tr], y[tr])
        s = model.score(self.X[ev])
        self.assertGreater(s[y[ev] == 1].mean(), s[y[ev] == 0].mean())
        self.assertLess(M.eer_metric(y[ev], s).value, 0.35)
        np.testing.assert_allclose(1 / (1 + np.exp(-s)), model.score_proba(self.X[ev]), atol=1e-9)


class TestInnerOuterSeparation(Base):
    def test_inner_cv_only_ever_sees_outer_training_rows(self):
        seen = []
        original = engine.inner_assignment

        def spy(sub, seed, real_only):
            seen.append(set(sub["uid"]))
            return original(sub, seed, real_only)
        engine.inner_assignment = spy
        try:
            task = self.p0[0]
            self.run_one(task)
        finally:
            engine.inner_assignment = original
        train_uids = set(self.pool.iloc[task.train]["uid"])
        eval_uids = set(self.pool.iloc[task.eval]["uid"])
        self.assertEqual(seen, [train_uids])
        self.assertTrue(train_uids.isdisjoint(eval_uids))

    def test_inner_folds_never_split_a_component_and_are_deterministic(self):
        sub = self.pool.iloc[self.p0[0].train]
        a = engine.inner_assignment(sub, 123, False)
        b = engine.inner_assignment(sub, 123, False)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(engine.assignment_hash(sub["uid"], a), engine.assignment_hash(sub["uid"], b))
        self.assertTrue((pd.Series(a).groupby(sub["component"].to_numpy()).nunique() == 1).all())
        self.assertEqual(set(a), set(range(engine.INNER_SPLITS)))

    def test_threshold_cannot_depend_on_outer_test_features_or_scores(self):
        task = self.p0[0]
        rows_a, rec_a = self.run_one(task)
        X2 = self.X.copy()
        X2[task.eval] = np.random.default_rng(99).normal(5, 3, size=X2[task.eval].shape)     # perturb outer test
        rows_b, rec_b = self.run_one(task, X=X2)
        self.assertEqual(rec_a.tau, rec_b.tau)
        self.assertEqual(rec_a.iqr, rec_b.iqr)
        self.assertEqual(rec_a.chosen_params, rec_b.chosen_params)
        self.assertEqual(rec_a.inner_assignment_sha256, rec_b.inner_assignment_sha256)
        self.assertFalse(np.allclose(rows_a["raw"], rows_b["raw"]))                          # the scores did change

    def test_outer_test_uids_outside_allowlist_are_refused(self):
        smaller = DevelopmentAllowlist(self.pool["uid"].iloc[1:])
        task = splits.Task("p0cv", "x", self.p0[0].train, np.append(self.p0[0].eval, 0))
        with self.assertRaises(AllowlistError):
            engine.run_task(self.pool, self.X, task, models.M0_STAGE3, smaller, "g")


class TestTuning(Base):
    def test_grid_is_the_contract_grid_and_selection_is_inner_cv(self):
        self.assertEqual([g["C"] for g in models.M0_STAGE3.grid], [0.01, 0.1, 1.0, 10.0])
        _, rec = self.run_one()
        self.assertEqual(len(rec.grid_results), 4)
        best = min(g["inner_eer"] for g in rec.grid_results)
        self.assertEqual(rec.inner_oof_eer, best)
        self.assertIn(rec.chosen_params, [g["params"] for g in rec.grid_results])

    def test_ties_keep_the_earlier_setting(self):
        spec = models.ModelSpec("tie", "binary", ({"C": 1.0}, {"C": 1.0}), lambda **p: models.BinaryLR(**p),
                                "inner_cv_eer", "inner_cv_eer_point", "any")
        _, rec = self.run_one(spec=spec)
        self.assertEqual(rec.grid_results[0]["inner_eer"], rec.grid_results[1]["inner_eer"])
        self.assertEqual(rec.chosen_params, {"C": 1.0})

    def test_aligned_scores_are_raw_minus_tau_and_iqr_variant(self):
        rows, rec = self.run_one()
        self.assertEqual(rows["raw"].dtype, np.float64)          # float32 features must not leak float32 arithmetic into pooling
        np.testing.assert_allclose(rows["aligned"], rows["raw"] - rec.tau)
        np.testing.assert_allclose(rows["aligned_iqr"], (rows["raw"] - rec.tau) / rec.iqr)


class RecordingOC(models.OCPureSVM):
    seen = []

    def fit(self, X, y=None):
        RecordingOC.seen.append(np.asarray(X).copy())
        return super().fit(X, y)


class TestOneClassRealOnly(Base):
    spec = models.ModelSpec("oc", "oneclass", ({"nu": 0.1, "gamma": "scale"},), lambda **p: RecordingOC(**p),
                            "fixed", "real_p95_inner_cv", "any")

    def test_model_refuses_fake_labels(self):
        with self.assertRaises(ValueError):
            models.OCPureSVM().fit(self.X[:10], np.array([0, 1] * 5))

    def test_every_fit_receives_only_real_training_rows(self):
        RecordingOC.seen = []
        task = self.p0[0]
        self.run_one(task, spec=self.spec)
        y = self.pool["label_binary"].to_numpy()
        allowed = {r.tobytes() for r in self.X[task.train][y[task.train] == 0]}
        fake_rows = {r.tobytes() for r in self.X[task.train][y[task.train] == 1]}
        self.assertGreaterEqual(len(RecordingOC.seen), 6)                 # 5 inner folds + final model
        for fit_X in RecordingOC.seen:
            rows = {r.tobytes() for r in fit_X.astype(np.float32)}
            self.assertTrue(rows <= allowed)
            self.assertTrue(rows.isdisjoint(fake_rows))

    def test_threshold_and_scores_do_not_depend_on_training_fakes(self):
        task = self.p0[0]
        y = self.pool["label_binary"].to_numpy()
        rows_a, rec_a = self.run_one(task, spec=self.spec)
        X2 = self.X.copy()
        fakes = task.train[y[task.train] == 1]
        X2[fakes] = np.random.default_rng(3).normal(size=X2[fakes].shape)       # destroy all training Fake information
        rows_b, rec_b = self.run_one(task, X=X2, spec=self.spec)
        self.assertEqual(rec_a.tau, rec_b.tau)
        np.testing.assert_allclose(rows_a["raw"], rows_b["raw"])

    def test_threshold_is_real_quantile_rule(self):
        _, rec = self.run_one(spec=self.spec)
        self.assertTrue(np.isfinite(rec.tau))
        self.assertEqual(rec.chosen_params, {"nu": 0.1, "gamma": "scale"})

    def test_multiple_settings_for_oneclass_rejected(self):
        bad = models.ModelSpec("oc", "oneclass", ({"nu": 0.1}, {"nu": 0.2}), lambda **p: models.OCPureSVM(**p),
                               "fixed", "real_p95_inner_cv", "any")
        with self.assertRaises(ValueError):
            self.run_one(spec=bad)

    def test_ocpure_scaler_is_fit_on_real_only(self):
        task = self.p0[0]
        y = self.pool["label_binary"].to_numpy()
        real = task.train[y[task.train] == 0]
        m = models.OCPureSVM().fit(self.X[real], None)
        np.testing.assert_allclose(m.scaler.mean_, self.X[real].mean(axis=0), rtol=1e-5)


class TestReproducibilityAndRecords(Base):
    def run_full(self, X=None):
        return engine.run_experiment(self.pool, self.X if X is None else X, self.p0, models.M0_STAGE3, self.allow,
                                     label="smoke", protocol="p0cv", extractor_info={"name": "synthetic"},
                                     feature_sha256=features.matrix_sha256(self.X))

    def test_same_inputs_same_everything(self):
        a, b = self.run_full(), self.run_full()
        pd.testing.assert_frame_equal(a.table, b.table)
        self.assertEqual(a.config["run_id"], b.config["run_id"])
        self.assertEqual(a.config["inner_cv"], b.config["inner_cv"])

    def test_changed_features_change_the_run_id(self):
        a = self.run_full()
        X2 = self.X.copy()
        X2[0, 0] += 1.0
        b = engine.run_experiment(self.pool, X2, self.p0, models.M0_STAGE3, self.allow, label="smoke", protocol="p0cv",
                                  extractor_info={"name": "synthetic"}, feature_sha256=features.matrix_sha256(X2))
        self.assertNotEqual(a.config["run_id"], b.config["run_id"])

    def test_config_records_inner_cv_assignment_hashes_for_every_task(self):
        cfg = self.run_full().config
        per_task = cfg["inner_cv"]["per_task"]
        self.assertEqual(set(per_task), {t.name for t in self.p0})
        for rec in per_task.values():
            self.assertRegex(rec["assignment_sha256"], r"^[0-9a-f]{64}$")
        self.assertFalse(cfg["inner_cv"]["pinned"])
        self.assertIn("scikit_learn", cfg["inner_cv"])
        self.assertEqual(cfg["environment"], splits.versions())

    def test_label_is_validated_and_smoke_output_is_marked(self):
        with self.assertRaises(ValueError):
            engine.run_experiment(self.pool, self.X, self.p0[:1], models.M0_STAGE3, self.allow, label="final", protocol="p0cv")
        run = self.run_full()
        evals = evaluation.evaluate("p0cv", run.table)
        with tempfile.TemporaryDirectory() as d:
            folder = engine.save_run(run, d, evals)
            self.assertEqual(sorted(p.name for p in folder.iterdir()),
                             ["config.json", "metrics.json", "scores.csv", "thresholds.json"])
            self.assertIn("NOT a result", json.loads((folder / "metrics.json").read_text())["notice"])
            self.assertIn("smoke", folder.name)


class TestThresholdDiagnostics(Base):
    def test_per_task_tau_and_oof_counts_are_recorded(self):
        run = engine.run_experiment(self.pool, self.X, self.p0, models.M0_STAGE3, self.allow, label="smoke", protocol="p0cv")
        d = engine.threshold_diagnostics(run.records)
        y = self.pool["label_binary"].to_numpy()
        for t in self.p0:
            rec = d["per_task"][t.name]
            self.assertEqual(rec["n_oof_real"], int((y[t.train] == 0).sum()))
            self.assertEqual(rec["n_oof_fake"], int((y[t.train] == 1).sum()))
            self.assertEqual(rec["group"], "repeat0")
        g = d["by_group"]["repeat0"]
        taus = [r.tau for r in run.records]
        self.assertEqual(g["n_tasks"], 5)
        self.assertAlmostEqual(g["tau_min"], min(taus))
        self.assertAlmostEqual(g["tau_max"], max(taus))

    def test_oneclass_counts_only_real(self):
        spec = models.ModelSpec("oc", "oneclass", ({"nu": 0.1, "gamma": "scale"},), lambda **p: models.OCPureSVM(**p),
                                "fixed", "real_p95_inner_cv", "any")
        _, rec = self.run_one(spec=spec)
        y = self.pool["label_binary"].to_numpy()
        self.assertEqual(rec.n_oof_real, int((y[self.p0[0].train] == 0).sum()))
        self.assertEqual(rec.n_oof_fake, 0)


class TestEvaluation(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        tasks = [t for r in range(2) for t in splits.p0cv_tasks(
            cls.pool, splits.generate_p0cv(cls.pool, splits.SEEDS[r]), r)]
        cls.res = engine.run_experiment(cls.pool, cls.X, tasks, models.M0_STAGE3, cls.allow, label="smoke", protocol="p0cv")

    def test_p0cv_pooled_eer_per_repeat_and_mean(self):
        ev = evaluation.evaluate("p0cv", self.res.table)
        self.assertEqual(set(ev["units"]), {"repeat0", "repeat1"})
        eers = [ev["units"][u]["eer"]["value"] for u in ev["units"]]
        self.assertTrue(all(0 <= e <= 1 for e in eers))
        self.assertAlmostEqual(ev["summary"]["mean_pooled_eer_over_repeats"]["value"], np.mean(eers))
        self.assertIn("per_fold_eer_sensitivity", ev["units"]["repeat0"])

    def test_pooled_eer_equals_direct_computation_on_aligned_scores(self):
        t = self.res.table[(self.res.table["group"] == "repeat0") & (self.res.table["subset"] == "eval")]
        ev = evaluation.evaluate("p0cv", self.res.table)
        self.assertEqual(ev["units"]["repeat0"]["eer"]["value"], M.eer_metric(t["label_binary"], t["aligned"]).value)

    def test_realonly_dataset_eer_is_undefined_with_reason(self):
        ev = evaluation.evaluate("p0cv", self.res.table)
        ma = ev["units"]["repeat0"]["eer_by_dataset"]["M-AILABS"]
        self.assertIsNone(ma["value"])
        self.assertIn("no Fake", ma["undefined_reason"])

    def test_mean_over_units_is_undefined_if_any_unit_is_undefined(self):
        out = evaluation.mean_of({"a": {"value": 0.1}, "b": {"value": None}})
        self.assertIsNone(out["value"])
        self.assertIn("b", out["undefined_reason"])

    def test_appendix_c_metrics_keep_counts(self):
        sub = self.res.table[(self.res.table["group"] == "repeat0") & (self.res.table["subset"] == "eval")]
        c = evaluation.appendix_c_metrics(sub)
        n_pairs = (sub["dataset"] == "CodecFake").sum() // 2
        self.assertEqual(c["codecfake_pairs_same_decision"]["n"], n_pairs)
        self.assertEqual(c["codecfake_fakes_missed"]["n"], n_pairs)
        self.assertEqual(c["A12_fakes_missed"]["n"], (sub["generator"] == "A12").sum())
        self.assertTrue(c["mailabs_real_flagged_per_narrator_book"])

    def test_book_is_inferred_from_the_source_file_name(self):
        self.assertEqual(evaluation.book_of("M-AILABS:book_a_21_f000001.wav"), "book_a")

    def test_error_balance_reports_dominant_type(self):
        sub = self.res.table[(self.res.table["group"] == "repeat0") & (self.res.table["subset"] == "eval")]
        eb = evaluation.clip_level_metrics(sub)["error_balance"]
        self.assertIn(eb["dominant"], ("miss", "false_alarm", "balanced"))


class TestBookOf(unittest.TestCase):
    """Post-run reporting correction: the book is the text before the first ``_<number>_``."""

    def test_plain_and_multi_word_titles(self):
        self.assertEqual(evaluation.book_of("M-AILABS:book_a_21_f000001.wav"), "book_a")
        self.assertEqual(evaluation.book_of("M-AILABS:long_title_book_07_f000123.wav"), "long_title_book")
        self.assertEqual(evaluation.book_of("booktitle_3_f000009.wav"), "booktitle")

    def test_extra_tokens_between_chapter_and_frame(self):
        # the form <book>_<chapter>_<token>_<token>_f<frame>.wav, which the old suffix rule left whole
        self.assertEqual(evaluation.book_of("M-AILABS:somebook_03_reader_64kb_f000011.wav"), "somebook")
        self.assertEqual(evaluation.book_of("M-AILABS:somebook_12_reader_64kb_f000106.wav"), "somebook")

    def test_name_without_a_chapter_number_is_returned_whole(self):
        self.assertEqual(evaluation.book_of("M-AILABS:0_5.wav"), "0_5.wav")

    def test_per_book_false_alarms_group_both_name_forms(self):
        names = ["somebook_02_reader_64kb_f000001.wav", "somebook_10_reader_64kb_f000002.wav",
                 "other_book_05_f000003.wav", "other_book_06_f000004.wav", "other_book_06_f000005.wav"]
        sub = pd.DataFrame({"dataset": "M-AILABS", "label_binary": 0, "generator": "bonafide",
                            "speaker_id": "narrator_x", "source_group_id": [f"M-AILABS:{n}" for n in names],
                            "aligned": [0.5, -0.5, 0.1, -0.1, -0.2], "aligned_iqr": [0.5, -0.5, 0.1, -0.1, -0.2]})
        by_book = evaluation.clip_level_metrics(sub)["mailabs_false_alarm_by_book"]
        self.assertEqual(sorted(by_book), ["other_book", "somebook"])
        self.assertEqual((by_book["somebook"]["k"], by_book["somebook"]["n"]), (1, 2))
        self.assertEqual((by_book["other_book"]["k"], by_book["other_book"]["n"]), (1, 3))
        per_nb = evaluation.appendix_c_metrics(sub)["mailabs_real_flagged_per_narrator_book"]
        self.assertEqual(sorted(per_nb), ["narrator_x / other_book", "narrator_x / somebook"])


class TestProtocolPaths(Base):
    def test_p1a_p1b_p2_run_end_to_end(self):
        for protocol, tasks in (("p1a", splits.p1a_tasks(self.pool, splits.generate_p1a(self.pool))[:5]),
                                ("p1b", splits.p1b_tasks(self.pool, splits.generate_p1b(self.pool))[:5]),
                                ("p2", splits.p2_tasks(self.pool))):
            run = engine.run_experiment(self.pool, self.X, tasks, models.M0_STAGE3, self.allow, label="smoke", protocol=protocol)
            ev = evaluation.evaluate(protocol, run.table, bootstrap_B=20, bootstrap_seed=1)
            self.assertTrue(ev["units"])
            if protocol == "p2":
                for unit in ev["units"].values():
                    self.assertIn("mailabs_false_alarm_rate", unit["fixed_threshold_transfer"])
                    ftt = unit["fixed_threshold_transfer"]
                    self.assertEqual(ftt["mailabs_false_alarm_rate"]["n"], 60)
                    for key in ("mailabs_false_alarm_by_narrator", "mailabs_false_alarm_by_book"):
                        self.assertTrue(ftt[key])
                        self.assertEqual(sum(v["n"] for v in ftt[key].values()), 60)          # counts next to rates
                        self.assertEqual(sum(v["k"] for v in ftt[key].values()), ftt["mailabs_false_alarm_rate"]["k"])
            if protocol == "p1b":
                self.assertIn("eer_bootstrap_ci", next(iter(ev["units"].values())))

    def test_p2_mailabs_is_scored_but_never_trained_on(self):
        for t in splits.p2_tasks(self.pool):
            self.assertNotIn("M-AILABS", set(self.pool.iloc[t.train]["dataset"]))
            self.assertTrue(set(t.extra_eval["mailabs"]).isdisjoint(t.train))


class TestFeatures(unittest.TestCase):
    class Dummy(features.FeatureExtractor):
        name = "dummy"
        calls = 0

        def __init__(self, dim=3):
            self.dim = dim

        def config(self):
            return {"dim": self.dim}

        def extract(self, path):
            type(self).calls += 1
            return np.full(self.dim, float(Path(path).stat().st_size))

    def make_pool(self, folder, n=4):
        rows = []
        for i in range(n):
            (folder / f"c{i}.wav").write_bytes(b"x" * (i + 1))
            rows.append({"audio_sha256": f"sha{i}", "audio_path": f"c{i}.wav"})
        return pd.DataFrame(rows)

    def test_cache_hits_and_key_invalidation(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as c:
            data, cache = Path(d), Path(c)
            pool = self.make_pool(data)
            self.Dummy.calls = 0
            X1 = features.build_matrix(pool, self.Dummy(3), data, cache)
            self.assertEqual(self.Dummy.calls, 4)
            X2 = features.build_matrix(pool, self.Dummy(3), data, cache)
            self.assertEqual(self.Dummy.calls, 4)                       # served from cache
            np.testing.assert_array_equal(X1, X2)
            self.assertEqual(X1.dtype, np.float32)
            features.build_matrix(pool, self.Dummy(5), data, cache)     # different config -> different key
            self.assertEqual(self.Dummy.calls, 8)
            self.assertNotEqual(self.Dummy(3).key(), self.Dummy(5).key())

    def test_missing_audio_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            pool = pd.DataFrame([{"audio_sha256": "s", "audio_path": "nope.wav"}])
            with self.assertRaises(FileNotFoundError):
                features.build_matrix(pool, self.Dummy(), d)

    def test_mfcc_extractor_config_is_the_stage1_one(self):
        c = features.MFCCMeanStd().config()
        self.assertEqual((c["sr_hz"], c["n_mfcc"], c["n_fft"], c["hop_length"]), (16000, 20, 400, 160))


class TestSealedTest(unittest.TestCase):
    def test_no_new_module_can_name_the_test_split(self):
        for name in ("engine", "evaluation", "features", "models", "metrics", "m0_historical", "run_experiment", "splits", "dev_data"):
            code = (SRC / f"{name}.py").read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"""["']test(\.csv)?["']|test\.csv""", code.replace("Internal Test file", "")), name)

    def test_registry_has_only_m0_to_m4_and_the_lr_models_share_the_budget(self):
        self.assertEqual(set(models.REGISTRY), {"M0", "M1", "M2", "M3", "M4"})
        self.assertEqual(models.REGISTRY["M3"].kind, "oneclass")
        m0 = models.REGISTRY["M0"]
        for mid, feat in (("M1", "cqcc_mean_std"), ("M2", "wav2vec2_base_l1-12avg_mean_std")):
            m = models.REGISTRY[mid]
            self.assertEqual((m0.grid, m0.selection, m0.threshold_rule, m0.kind), (m.grid, m.selection, m.threshold_rule, m.kind))
            self.assertEqual(m.features, feat)
            self.assertIn(m.features, features.EXTRACTORS)
        self.assertEqual(m0.features, "mfcc_mean_std")
        self.assertEqual([g["C"] for g in m0.grid], [0.01, 0.1, 1.0, 10.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
