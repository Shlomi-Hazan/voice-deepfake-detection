"""Tests for M3 (OC-Pure: One-Class SVM on the M2 features), on synthetic data only.

Two parts of the chain are kept apart:
  * the frozen OUTER protocol construction (``splits``): it uses labels and components to build
    the tasks, and is the same for every model;
  * the Real-only MODEL-TRAINING chain of M3 (``engine.run_task`` with a one-class spec): scaler,
    One-Class SVM, inner CV, tau and IQR. Given a fixed outer task, nothing about the Fake training
    rows (features, presence, generator metadata) may change anything in this chain.
"""
import importlib.metadata as md
import platform
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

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
import run_experiment  # noqa: E402
import splits  # noqa: E402
from dev_data import DevelopmentAllowlist, prepare_pool  # noqa: E402
from test_splits import synthetic_raw  # noqa: E402

M2_KEY = "f099afd9f952930e"
M2_KEY_ENV = {"torch": "2.16.0", "transformers": "5.27.1", "huggingface_hub": "2.8.0", "librosa": "0.11.0",
              "soxr": "1.1.0", "soundfile": "0.14.0", "numpy": "2.4.6"}


def installed(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def synthetic_X(pool, seed=0, dim=16):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(len(pool), dim))
    X[:, :3] += 2.0 * pool["label_binary"].to_numpy()[:, None]         # Fake rows are shifted
    X[:, 3] += 0.7 * (pool["dataset"] == "CodecFake").to_numpy()
    return X.astype(np.float32)


class Recorder:
    """Factory that keeps every OCPureSVM it builds (the last one is the final model of the task)."""

    def __init__(self):
        self.models = []

    def __call__(self, **p):
        m = models.OCPureSVM(**p)
        self.models.append(m)
        return m


class RecordingScaler(models.StandardScaler):
    seen = []

    def fit(self, X, y=None, sample_weight=None):
        RecordingScaler.seen.append(np.asarray(X).copy())
        return super().fit(X, y, sample_weight)


class RecordingSVM(models.OneClassSVM):
    seen = []

    def fit(self, X, y=None, sample_weight=None):
        RecordingSVM.seen.append(np.asarray(X).copy())
        return super().fit(X, y, sample_weight=sample_weight)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = prepare_pool(synthetic_raw())
        cls.allow = DevelopmentAllowlist(cls.pool["uid"])
        cls.X = synthetic_X(cls.pool)
        cls.y = cls.pool["label_binary"].to_numpy()
        cls.p0 = splits.p0cv_tasks(cls.pool, splits.generate_p0cv(cls.pool, 7), 0)
        cls.p1a = splits.p1a_tasks(cls.pool, splits.generate_p1a(cls.pool))[:5]

    def spec(self, factory=None):
        s = models.M3_STAGE3
        if factory is None:
            return s
        return models.ModelSpec(s.model_id, s.kind, s.grid, factory, s.selection, s.threshold_rule, s.features,
                                s.requires_cached_features)

    def run_m3(self, task=None, X=None, pool=None, spec=None):
        return engine.run_task(self.pool if pool is None else pool, self.X if X is None else X, task or self.p0[0],
                               spec or self.spec(), self.allow, "g", 0)


class TestDefinition(Base):
    def test_m3_is_ocpure_with_fixed_contract_hyperparameters(self):
        s = models.REGISTRY["M3"]
        self.assertEqual((s.kind, s.selection, s.threshold_rule), ("oneclass", "fixed", "real_p95_inner_cv"))
        self.assertEqual(s.grid, ({"nu": 0.05, "gamma": "scale"},))
        m = s.factory(**s.grid[0])
        self.assertIsInstance(m, models.OCPureSVM)
        p = m.estimator_params()["one_class_svm"]
        self.assertEqual((p["kernel"], p["nu"], p["gamma"]), ("rbf", 0.05, "scale"))
        defaults = models.OneClassSVM().get_params()                      # every other parameter is the library default
        for k in ("tol", "shrinking", "cache_size", "max_iter", "degree", "coef0", "verbose"):
            self.assertEqual(p[k], defaults[k], k)

    def test_score_is_minus_decision_function_and_fakes_score_higher(self):
        rng = np.random.default_rng(0)
        real = rng.normal(size=(300, 10))
        fake = rng.normal(loc=1.5, size=(200, 10))
        m = models.OCPureSVM().fit(real[:200], None)
        test = np.vstack([real[200:], fake])
        np.testing.assert_array_equal(m.score(test), -m.svm.decision_function(m.scaler.transform(test)))
        s = m.score(test)
        self.assertGreater(s[100:].mean(), s[:100].mean())

    def test_gamma_scale_is_computed_on_the_scaled_real_rows(self):
        rng = np.random.default_rng(1)
        Xr = rng.normal(loc=3, scale=5, size=(120, 24))
        m = models.OCPureSVM().fit(Xr, None)
        Z = m.scaler.transform(Xr)
        self.assertAlmostEqual(m.fit_info()["gamma_value"], 1.0 / (Z.shape[1] * Z.var()), places=12)
        self.assertAlmostEqual(m.fit_info()["gamma_value"], 1.0 / 24, places=6)   # standardised: X.var() is 1

    def test_fake_label_in_fit_is_refused(self):
        with self.assertRaises(ValueError):
            models.OCPureSVM().fit(self.X[:10], np.array([0] * 9 + [1]))


class TestFakeIndependence(Base):
    """Fixed outer task, Real membership, Real components and evaluation inputs; only Fake training rows vary."""

    def fitted(self, task=None, X=None, pool=None):
        rec = Recorder()
        rows, record = self.run_m3(task, X, pool, self.spec(rec))
        final = rec.models[-1]
        return rows, record, final

    def assert_identical(self, a, b):
        rows_a, rec_a, fin_a = a
        rows_b, rec_b, fin_b = b
        np.testing.assert_array_equal(fin_a.scaler.mean_, fin_b.scaler.mean_)
        np.testing.assert_array_equal(fin_a.scaler.scale_, fin_b.scaler.scale_)
        np.testing.assert_array_equal(fin_a.svm.support_vectors_, fin_b.svm.support_vectors_)
        np.testing.assert_array_equal(fin_a.svm.dual_coef_, fin_b.svm.dual_coef_)
        np.testing.assert_array_equal(fin_a.svm.intercept_, fin_b.svm.intercept_)
        self.assertEqual(fin_a.svm._gamma, fin_b.svm._gamma)
        self.assertEqual(rec_a.tau, rec_b.tau)
        self.assertEqual(rec_a.iqr, rec_b.iqr)
        self.assertEqual(rec_a.inner_assignment_sha256, rec_b.inner_assignment_sha256)
        self.assertEqual((rec_a.n_fit_final, rec_a.n_oof_real), (rec_b.n_fit_final, rec_b.n_oof_real))
        ev_a, ev_b = rows_a[rows_a["subset"] == "eval"], rows_b[rows_b["subset"] == "eval"]
        np.testing.assert_array_equal(ev_a["uid"].to_numpy(), ev_b["uid"].to_numpy())
        for col in ("raw", "aligned", "aligned_iqr"):
            np.testing.assert_array_equal(ev_a[col].to_numpy(), ev_b[col].to_numpy())

    def fake_train(self, task):
        return task.train[self.y[task.train] == 1]

    def test_changing_fake_training_features_changes_nothing(self):
        for task in (self.p0[0], self.p1a[0]):
            X2 = self.X.copy()
            fk = self.fake_train(task)
            X2[fk] = np.random.default_rng(5).normal(40, 9, size=X2[fk].shape).astype(np.float32)
            self.assert_identical(self.fitted(task), self.fitted(task, X=X2))

    def test_removing_fake_training_rows_changes_nothing(self):
        for task in (self.p0[0], self.p1a[0]):
            real_only = splits.Task(task.protocol, task.name, task.train[self.y[task.train] == 0], task.eval,
                                    task.extra_eval, task.meta)
            self.assertLess(len(real_only.train), len(task.train))
            self.assert_identical(self.fitted(task), self.fitted(real_only))

    def test_changing_fake_generator_metadata_changes_nothing(self):
        task = self.p0[0]
        pool2 = self.pool.copy()
        fk = self.fake_train(task)
        pool2.loc[pool2.index[fk], "generator"] = "XX"
        pool2.loc[pool2.index[fk], "stratum"] = pool2["dataset"].iloc[fk] + "|Fake|XX"
        self.assert_identical(self.fitted(task), self.fitted(task, pool=pool2))

    def test_scaler_and_svm_only_ever_receive_real_training_rows(self):
        task = self.p0[0]
        RecordingScaler.seen, RecordingSVM.seen = [], []
        with mock.patch.object(models, "StandardScaler", RecordingScaler), \
                mock.patch.object(models, "OneClassSVM", RecordingSVM):
            self.run_m3(task)
        real_tr = task.train[self.y[task.train] == 0]
        allowed = {r.tobytes() for r in self.X[real_tr]}
        forbidden = {r.tobytes() for r in self.X[self.fake_train(task)]} | {r.tobytes() for r in self.X[task.eval]}
        self.assertEqual(len(RecordingScaler.seen), engine.INNER_SPLITS + 1)       # 5 inner models + final model
        self.assertEqual(len(RecordingSVM.seen), engine.INNER_SPLITS + 1)
        for fit_X in RecordingScaler.seen:
            rows = {r.tobytes() for r in fit_X.astype(np.float32)}
            self.assertTrue(rows <= allowed)
            self.assertTrue(rows.isdisjoint(forbidden))
        self.assertEqual(len(RecordingScaler.seen[-1]), len(real_tr))              # the final fit sees every Real row
        self.assertEqual({r.tobytes() for r in RecordingScaler.seen[-1].astype(np.float32)}, allowed)
        for fit_X in RecordingSVM.seen:                                             # scaled rows: count only
            self.assertLess(len(fit_X), len(task.train))


class TestThreshold(Base):
    def test_tau_is_the_95th_percentile_of_pooled_inner_oof_real_scores(self):
        for task in (self.p0[0], self.p1a[0]):
            _, rec = self.run_m3(task)
            real = task.train[self.y[task.train] == 0]
            sub = self.pool.iloc[real]
            folds = engine.inner_assignment(sub, engine.derive_seed("inner", task.protocol, task.name), real_only=True)
            oof = np.full(len(real), np.nan)
            for k in range(engine.INNER_SPLITS):
                m = models.OCPureSVM(nu=0.05, gamma="scale").fit(self.X[real][folds != k], None)
                oof[folds == k] = m.score(self.X[real][folds == k])
            self.assertEqual(rec.tau, float(np.quantile(oof.astype(float), 0.95, method="linear")))
            self.assertEqual(rec.iqr, float(np.percentile(oof, 75) - np.percentile(oof, 25)))
            self.assertEqual(rec.n_oof_real, len(real))
            self.assertEqual(rec.n_oof_fake, 0)
            self.assertEqual(rec.n_oof_real_by_dataset, sub["dataset"].value_counts().sort_index().to_dict())
            ds = sub["dataset"].to_numpy()
            expected = {d: {"n": int((ds == d).sum()), "median": float(np.median(oof[ds == d])),
                            "iqr": float(np.percentile(oof[ds == d], 75) - np.percentile(oof[ds == d], 25))}
                        for d in sorted(set(ds))}
            self.assertEqual(rec.oof_real_stats_by_dataset, expected)
            rows, _ = self.run_m3(task)
            np.testing.assert_allclose(rows["aligned"], rows["raw"] - rec.tau)

    def test_minimum_count_is_20(self):
        self.assertEqual(M.real_quantile_min_count(), 20)
        rng = np.random.default_rng(0)
        self.assertTrue(np.isfinite(M.real_quantile_threshold(rng.normal(size=20))))
        with self.assertRaisesRegex(M.Undefined, "19 Real scores < 20"):
            M.real_quantile_threshold(rng.normal(size=19))

    def test_too_few_real_training_clips_gives_an_undefined_threshold_with_reason(self):
        real_asv = np.flatnonzero((self.pool["dataset"] == "ASVspoof5").to_numpy() & (self.y == 0))[:15]
        task = splits.Task("p0cv", "tiny", real_asv, self.p0[0].eval[:20])
        with self.assertRaisesRegex(M.Undefined, "15 Real scores < 20 needed"):
            self.run_m3(task)


class TestPerDatasetDiagnostics(unittest.TestCase):
    def test_count_median_iqr_and_small_groups(self):
        s = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0])
        d = np.array(["A", "A", "A", "A", "A", "B", "B"])
        out = engine.real_oof_stats_by_dataset(s, d)
        self.assertEqual(out["A"], {"n": 5, "median": 3.0, "iqr": 2.0})
        self.assertEqual(out["B"], {"n": 2, "median": 15.0, "iqr": None})            # fewer than 4: IQR undefined

    def test_diagnostics_do_not_change_the_threshold(self):
        rng = np.random.default_rng(0)
        s = rng.normal(size=300)
        d = np.repeat(["ASVspoof5", "CodecFake", "M-AILABS"], 100)
        tau_before = M.real_quantile_threshold(s)
        engine.real_oof_stats_by_dataset(s, d)
        self.assertEqual(M.real_quantile_threshold(s), tau_before)


class TestDeterminismAndGrouping(Base):
    def test_inner_folds_never_split_a_component(self):
        for task in (*self.p0, *self.p1a):
            sub = self.pool.iloc[task.train[self.y[task.train] == 0]]
            f = engine.inner_assignment(sub, engine.derive_seed("inner", task.protocol, task.name), real_only=True)
            self.assertTrue((pd.Series(f).groupby(sub["component"].to_numpy()).nunique() == 1).all())

    def test_repeated_runs_are_identical(self):
        rows_a, rec_a = self.run_m3()
        rows_b, rec_b = self.run_m3()
        pd.testing.assert_frame_equal(rows_a, rows_b)
        self.assertEqual(rec_a.to_dict(), rec_b.to_dict())


class TestRunMetadata(Base):
    def run_exp(self, spec, tasks=None):
        return engine.run_experiment(self.pool, self.X, tasks or self.p0, spec, self.allow, label="smoke",
                                     protocol="p0cv", extractor_info={"name": "synthetic"})

    def test_m3_records_fixed_hyperparameters_and_no_eer_selection(self):
        cfg = self.run_exp(models.M3_STAGE3).config
        sel = cfg["selection"]
        self.assertTrue(sel["tuning"].startswith("none"))
        self.assertFalse(sel["eer_based_selection"])
        self.assertIsNone(sel["metric"])
        self.assertNotIn("smaller C", str(sel))
        self.assertEqual(sel["estimator_params"]["one_class_svm"]["tol"], 0.001)
        self.assertEqual(sel["threshold"]["min_real_oof"], 20)
        self.assertEqual(sel["threshold"]["numpy_quantile_method"], "linear")
        self.assertIn("no guarantee on unseen evaluation data", sel["threshold"]["target"])
        for t in self.p0:
            c = sel["fit_counts_per_task"][t.name]
            n_real = int((self.y[t.train] == 0).sum())
            self.assertEqual(c["n_outer_train"], len(t.train))
            self.assertEqual(c["n_outer_train_real"], n_real)
            self.assertEqual(c["n_fit_final"], n_real)
            self.assertEqual(c["n_oof_real"], n_real)
            self.assertLess(c["n_fit_final"], c["n_outer_train"])

    def test_binary_selection_metadata_is_unchanged(self):
        for spec in (models.M0_STAGE3, models.M2_STAGE3):
            self.assertEqual(self.run_exp(spec, self.p0[:1]).config["selection"],
                             {"grid": [{"C": c} for c in models.LR_C_GRID],
                              "metric": "inner-CV pooled OOF EER, ties keep the smaller C"})

    M3_ONLY_KEYS = {"tuning", "eer_based_selection", "fake_labels_used", "estimator_params", "threshold",
                    "fit_counts_per_task", "real_oof_diagnostics_per_task", "real_oof_diagnostics_note"}
    TOP_LEVEL_KEYS = {"schema", "label", "protocol", "model", "tasks", "pool", "features", "protocol_assignments",
                      "inner_cv", "thresholds", "selection", "chosen_per_task", "environment", "git", "run_id"}

    @staticmethod
    def all_keys(obj):
        if isinstance(obj, dict):
            return set(obj) | set().union(*(TestRunMetadata.all_keys(v) for v in obj.values()))
        if isinstance(obj, list):
            return set().union(*(TestRunMetadata.all_keys(v) for v in obj)) if obj else set()
        return set()

    def test_m0_m1_m2_m4_configs_contain_no_m3_specific_keys(self):
        for mid in ("M0", "M1", "M2", "M4"):
            spec = models.REGISTRY[mid]
            for protocol, tasks in (("p0cv", self.p0[:2]), ("p1a", self.p1a[:2])):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    run = engine.run_experiment(self.pool, self.X, tasks, spec, self.allow, label="smoke",
                                                protocol=protocol, extractor_info={"name": "synthetic"})
                cfg = run.config
                self.assertEqual(set(cfg), self.TOP_LEVEL_KEYS, mid)
                self.assertEqual(cfg["selection"], {"grid": [{"C": c} for c in models.LR_C_GRID],
                                                    "metric": "inner-CV pooled OOF EER, ties keep the smaller C"})
                self.assertEqual(self.all_keys(cfg) & self.M3_ONLY_KEYS, set(), mid)
                self.assertTrue(all(r.oof_real_stats_by_dataset is None for r in run.records))
        m3 = self.run_exp(models.M3_STAGE3, self.p0[:1]).config                     # the guard is not vacuous
        self.assertEqual(self.M3_ONLY_KEYS - self.all_keys(m3), set())

    def test_plumbing_check_verifies_real_only_fit_counts(self):
        run = self.run_exp(models.M3_STAGE3)
        self.assertEqual(run_experiment._plumbing_checks("p0cv", self.p0, run, self.pool), [])
        run.records[0].n_fit_final += 1
        self.assertTrue(run_experiment._plumbing_checks("p0cv", self.p0, run, self.pool))

    def test_diagnostics_report_tau_iqr_and_real_oof_counts_per_dataset(self):
        d = engine.threshold_diagnostics(self.run_exp(models.M3_STAGE3).records)
        for t in self.p0:
            r = d["per_task"][t.name]
            self.assertTrue(np.isfinite(r["tau"]) and r["iqr"] > 0)
            self.assertEqual(sum(r["n_oof_real_by_dataset"].values()), r["n_oof_real"])
            self.assertEqual(r["n_oof_fake"], 0)


class Dummy(features.FeatureExtractor):
    name = "wav2vec2_base_l1-12avg_mean_std"
    calls = 0

    def config(self):
        return {"dim": 4}

    def extract(self, path):
        type(self).calls += 1
        return np.full(4, float(Path(path).stat().st_size))


class TestCacheSharingWithM2(unittest.TestCase):
    def test_m2_and_m3_resolve_to_the_same_extractor_and_cache_key(self):
        m2, m3 = models.REGISTRY["M2"], models.REGISTRY["M3"]
        self.assertEqual(m3.features, m2.features)
        self.assertTrue(m3.requires_cached_features)
        self.assertFalse(m2.requires_cached_features)
        k2, k3 = features.EXTRACTORS[m2.features]().key(), features.EXTRACTORS[m3.features]().key()
        self.assertEqual(k2, k3)
        env = {n: installed(n) for n in M2_KEY_ENV}
        if env == M2_KEY_ENV and f"{platform.system()}-{platform.machine()}" == "Darwin-arm64":
            self.assertEqual(k3, M2_KEY)

    def make(self, folder, n=5):
        rows = []
        for i in range(n):
            (folder / f"c{i}.wav").write_bytes(b"x" * (i + 1))
            rows.append({"audio_sha256": f"sha{i}", "audio_path": f"c{i}.wav"})
        return pd.DataFrame(rows)

    def test_m3_on_a_warm_m2_cache_performs_zero_extractions(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as c, \
                mock.patch.dict(features.EXTRACTORS, {Dummy.name: Dummy}):
            pool = self.make(Path(d))
            Dummy.calls = 0
            X2, _, s2 = run_experiment.load_features(models.REGISTRY["M2"], pool, d, Path(c))
            self.assertEqual((Dummy.calls, s2["extracted"]), (5, 5))
            X3, _, s3 = run_experiment.load_features(models.REGISTRY["M3"], pool, d, Path(c))
            self.assertEqual(Dummy.calls, 5)                                       # no extraction for M3
            self.assertEqual((s3["extracted"], s3["from_cache"]), (0, 5))
            np.testing.assert_array_equal(X2, X3)

    def test_m3_stops_on_a_missing_or_incomplete_cache_without_extracting(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as c, \
                mock.patch.dict(features.EXTRACTORS, {Dummy.name: Dummy}):
            pool = self.make(Path(d))
            Dummy.calls = 0
            with self.assertRaises(features.FeatureCacheIncomplete):
                run_experiment.load_features(models.REGISTRY["M3"], pool, d, Path(c))
            run_experiment.load_features(models.REGISTRY["M2"], pool.iloc[:3], d, Path(c))   # partial M2 cache
            calls = Dummy.calls
            with self.assertRaisesRegex(features.FeatureCacheIncomplete, "2 of 5 clips missing"):
                run_experiment.load_features(models.REGISTRY["M3"], pool, d, Path(c))
            self.assertEqual(Dummy.calls, calls)

    def test_inconsistent_cache_is_refused(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as c:
            pool = self.make(Path(d), 2)
            ex = Dummy()
            features.FeatureCache(c).save(ex, {"sha0": np.zeros(4), "sha1": np.array([0.0, np.nan, 0, 0])})
            with self.assertRaisesRegex(features.FeatureCacheIncomplete, "non-finite"):
                features.build_matrix(pool, ex, d, c, require_cached=True)

    def test_m0_m1_m2_definitions_are_unchanged(self):
        self.assertEqual(features.MFCCMeanStd().key(), "ff3aa9d74d89091e")
        lr = {"kind": "binary", "grid": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)], "selection": "inner_cv_eer",
              "threshold_rule": "inner_cv_eer_point"}
        for mid, feat in (("M0", "mfcc_mean_std"), ("M1", "cqcc_mean_std"), ("M2", "wav2vec2_base_l1-12avg_mean_std")):
            self.assertEqual(models.REGISTRY[mid].describe(), {"model_id": mid, **lr, "features": feat})
            self.assertFalse(models.REGISTRY[mid].requires_cached_features)
        if (installed("librosa"), installed("scipy"), installed("soxr")) == ("0.11.0", "1.17.1", "1.1.0"):
            self.assertEqual(features.CQCCMeanStd().key(), "d40e835d0b4778a2")


class TestBootstrapCompatibility(Base):
    def tables(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m2 = engine.run_experiment(self.pool, self.X, self.p1a, models.M2_STAGE3, self.allow, label="smoke",
                                       protocol="p1a").table
        m3 = engine.run_experiment(self.pool, self.X, self.p1a, models.M3_STAGE3, self.allow, label="smoke",
                                   protocol="p1a").table
        return m2, m3

    def test_m3_table_has_the_m2_schema_and_pairs_with_it(self):
        m2, m3 = self.tables()
        self.assertEqual(list(m2.columns), list(m3.columns))
        self.assertEqual(dict(m2.dtypes), dict(m3.dtypes))
        r = evaluation.paired_table_bootstrap(m3, m2, "p1a", require_complete=False, B=50, seed=1)
        self.assertIsNotNone(r["delta"])
        self.assertEqual(r["n_valid"] + r["n_invalid"], 50)
        self.assertTrue(r["scope"].startswith("PARTIAL"))

    def test_smoke_tables_are_refused_as_protocol_results(self):
        m2, m3 = self.tables()
        with self.assertRaises(evaluation.IncompleteProtocol):
            evaluation.paired_table_bootstrap(m3, m2, "p1a", B=10)
        self.assertTrue(any("only 'stage3' runs" in p for p in evaluation.coverage(m3, "p1a")["problems"]))


if __name__ == "__main__":
    unittest.main()
