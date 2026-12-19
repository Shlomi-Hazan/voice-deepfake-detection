"""Tests for the development pool, protocol splits, leakage checks and the hash guard.

Synthetic fixtures are used wherever possible. Tests that need the private data run only
when DATA_DIR is set (they skip otherwise). The Internal Test file is never opened.

Run from the repository root:  python -m unittest discover -s stage3-results/tests -v
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import dev_data  # noqa: E402
import splits  # noqa: E402
from dev_data import ASV_SYSTEMS, CODECS, AllowlistError, DevelopmentAllowlist, prepare_pool  # noqa: E402

HAVE_DATA = bool(os.environ.get("DATA_DIR")) and Path(os.environ.get("DATA_DIR", "")).is_dir()


def synthetic_raw() -> pd.DataFrame:
    """A small pool with the same structure as the development pool (3 datasets, 11 generators)."""
    rows = []
    for gi, g in enumerate(ASV_SYSTEMS):
        for j in range(30):
            n = gi * 30 + j
            rows.append((f"ASVspoof5:F{n}", "ASVspoof5", 1, f"S{n // 2}", f"ASVspoof5:F{n}", g))
    for n in range(120):
        rows.append((f"ASVspoof5:R{n}", "ASVspoof5", 0, f"R{n // 2}", f"ASVspoof5:R{n}", "bonafide"))
    for ci, c in enumerate(CODECS):
        for i in range(30):
            p = ci * 30 + i
            spk, src = f"sp{p % 20}", f"CodecFake:{p}.wav"
            rows.append((f"CodecFake:{p}:real", "CodecFake", 0, spk, src, "bonafide"))
            rows.append((f"CodecFake:{p}:fake", "CodecFake", 1, spk, src, c))
    for m in range(3):
        for i in range(20):
            rows.append((f"M-AILABS:{m}:{i}", "M-AILABS", 0, f"narr{m}", f"M-AILABS:{m}_{i}.wav", "bonafide"))
    return pd.DataFrame(rows, columns=["uid", "dataset", "label_binary", "speaker_id",
                                       "source_group_id", "generator_or_attack"])


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = prepare_pool(synthetic_raw())
        cls.allow = DevelopmentAllowlist(cls.pool["uid"])
        cls.folds = {
            "p0cv": splits.generate_p0cv(cls.pool, splits.SEEDS[0]),
            "p1a": splits.generate_p1a(cls.pool),
            "p1b": splits.generate_p1b(cls.pool),
        }


class TestAllowlist(Synthetic):
    def test_allowed_and_blocked(self):
        self.allow.assert_allowed(self.pool["uid"])
        with self.assertRaises(AllowlistError):
            self.allow.assert_allowed(["CodecFake:999:fake"])

    def test_task_with_uid_outside_allowlist_is_rejected(self):
        smaller = DevelopmentAllowlist(self.pool["uid"].iloc[1:])      # first uid removed
        task = splits.p0cv_tasks(self.pool, self.folds["p0cv"], 0)[0]
        checks = splits.validate_task(self.pool, task, smaller)
        self.assertTrue(any(not c.ok and "allowlist" in c.name for c in checks))

    def test_only_development_roles_can_be_opened(self):
        self.assertEqual(dev_data.DEV_ROLES, ("train", "validation"))
        for module in (dev_data, splits):
            code = Path(module.__file__).read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"""["']test(\.csv)?["']""", code), module.__name__)

    def test_duplicate_uid_rejected(self):
        raw = synthetic_raw()
        raw.loc[1, "uid"] = raw.loc[0, "uid"]
        with self.assertRaises(ValueError):
            prepare_pool(raw)


class TestComponents(Synthetic):
    def test_components_merge_shared_speakers_not_across_datasets(self):
        p = self.pool
        for ds, expect in (("ASVspoof5", 120 // 2 + 240 // 2), ("CodecFake", 20), ("M-AILABS", 3)):
            self.assertEqual(p.loc[p["dataset"] == ds, "component"].nunique(), expect, ds)
        self.assertTrue(set(p.loc[p["dataset"] == "CodecFake", "component"]).isdisjoint(
            p.loc[p["dataset"] == "ASVspoof5", "component"]))

    def test_same_speaker_id_in_two_datasets_does_not_link(self):
        raw = synthetic_raw()
        raw.loc[raw["dataset"] == "M-AILABS", "speaker_id"] = "sp0"       # collides with a CodecFake id
        comp = prepare_pool(raw)
        self.assertEqual(comp.loc[comp["dataset"] == "M-AILABS", "component"].nunique(), 1)
        self.assertTrue(set(comp.loc[comp["dataset"] == "M-AILABS", "component"]).isdisjoint(
            comp.loc[comp["dataset"] == "CodecFake", "component"]))


class TestDeterminismAndSerialization(Synthetic):
    def test_same_seed_same_hash_different_seed_different_hash(self):
        a = splits.assignment_sha256(self.pool, splits.generate_p0cv(self.pool, 7))
        b = splits.assignment_sha256(self.pool, splits.generate_p0cv(self.pool, 7))
        c = splits.assignment_sha256(self.pool, splits.generate_p0cv(self.pool, 8))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_serialization_format(self):
        folds = np.array([0, 1, -1])
        pool = pd.DataFrame({"uid": ["b", "a", "c"]})
        data = splits.serialize_assignment(pool, folds)
        self.assertEqual(data, b"uid,fold\na,1\nb,0\n")                 # sorted by uid, unassigned dropped, LF
        self.assertEqual(splits.assignment_sha256(pool, folds), hashlib.sha256(data).hexdigest())

    def test_all_clips_assigned_p0cv_and_subsets(self):
        self.assertTrue((self.folds["p0cv"] >= 0).all())
        self.assertTrue(((self.folds["p1a"] >= 0) == (self.pool["dataset"] == "CodecFake")).all())
        self.assertTrue(((self.folds["p1b"] >= 0) == (self.pool["dataset"] == "ASVspoof5")).all())


class TestLeakage(Synthetic):
    def test_all_protocol_tasks_pass_every_check(self):
        assignments = {n: splits.Assignment(n, splits.generate(n, self.pool), "", "generated")
                       for n in splits.ALL_ASSIGNMENTS}
        bad = [c for c in splits.run_checks(self.pool, self.allow, assignments) if not c.ok]
        self.assertEqual(bad, [])

    def test_group_split_across_folds_is_detected(self):
        folds = self.folds["p0cv"].copy()
        comp = self.pool["component"].to_numpy()
        i = next(i for i in range(len(comp)) if (comp == comp[i]).sum() > 1)
        j = next(j for j in range(len(comp)) if j != i and comp[j] == comp[i])
        folds[j] = (folds[i] + 1) % splits.N_SPLITS
        bad = [c for t in splits.p0cv_tasks(self.pool, folds, 0) for c in splits.validate_task(self.pool, t, self.allow) if not c.ok]
        self.assertTrue(any("speaker" in c.name or "component" in c.name for c in bad))

    def test_grouped_folds_never_split_a_component(self):
        s = pd.Series(self.folds["p0cv"]).groupby(self.pool["component"].to_numpy()).nunique()
        self.assertTrue((s == 1).all())


class TestHeldOutExclusion(Synthetic):
    def test_p1a_train_has_no_heldout_codec_and_eval_is_that_codec(self):
        for t in splits.p1a_tasks(self.pool, self.folds["p1a"]):
            c = t.meta["held_out_codec"]
            self.assertFalse((self.pool.iloc[t.train]["generator"] == c).any())
            self.assertEqual(set(self.pool.iloc[t.eval].loc[lambda d: d["label_binary"] == 1, "generator"]), {c})

    def test_p1b_train_has_no_heldout_system(self):
        for t in splits.p1b_tasks(self.pool, self.folds["p1b"]):
            s = t.meta["held_out_system"]
            self.assertFalse((self.pool.iloc[t.train]["generator"] == s).any())

    def test_leaking_a_heldout_fake_into_train_is_detected(self):
        t = splits.p1a_tasks(self.pool, self.folds["p1a"])[0]
        leak = self.pool.index[(self.pool["generator"] == t.meta["held_out_codec"])
                               & ~self.pool.index.isin(t.eval)][0]
        broken = splits.Task(t.protocol, t.name, np.sort(np.append(t.train, leak)), t.eval, meta=t.meta)
        checks = splits.validate_task(self.pool, broken, self.allow)
        self.assertTrue(any(not c.ok and "held-out codec absent" in c.name for c in checks))

    def test_p1a_train_contains_other_datasets_in_full_and_other_codecs(self):
        t = splits.p1a_tasks(self.pool, self.folds["p1a"])[0]
        tr = self.pool.iloc[t.train]
        self.assertEqual((tr["dataset"] == "ASVspoof5").sum(), (self.pool["dataset"] == "ASVspoof5").sum())
        self.assertEqual((tr["dataset"] == "M-AILABS").sum(), (self.pool["dataset"] == "M-AILABS").sum())
        self.assertTrue(set(CODECS) - {t.meta["held_out_codec"]} <= set(tr["generator"]))


class TestPairIntegrity(Synthetic):
    def test_broken_pair_raises(self):
        raw = synthetic_raw()
        raw = raw[raw["uid"] != "CodecFake:0:real"]
        with self.assertRaises(ValueError):
            splits.codecfake_pairs(prepare_pool(raw))

    def test_pair_clips_share_a_fold(self):
        cf = self.pool[self.pool["dataset"] == "CodecFake"]
        per_pair = pd.Series(self.folds["p1a"][cf.index]).groupby(cf["source_group_id"].to_numpy()).nunique()
        self.assertTrue((per_pair == 1).all())


class TestCoverage(Synthetic):
    def test_every_eval_clip_scored_once_and_missing_task_detected(self):
        tasks = splits.p1a_tasks(self.pool, self.folds["p1a"])
        self.assertTrue(all(c.ok for c in splits.validate_protocol_coverage(self.pool, "p1a", tasks)))
        short = [t for t in tasks if not (t.meta["held_out_codec"] == "dac" and t.meta["fold"] == 0)]
        self.assertTrue(any(not c.ok for c in splits.validate_protocol_coverage(self.pool, "p1a", short)))

    def test_p0cv_and_p1b_coverage(self):
        t0 = [t for r in range(len(splits.SEEDS)) for t in splits.p0cv_tasks(
            self.pool, splits.generate_p0cv(self.pool, splits.SEEDS[r]), r)]
        self.assertTrue(all(c.ok for c in splits.validate_protocol_coverage(self.pool, "p0cv", t0)))
        t1 = splits.p1b_tasks(self.pool, self.folds["p1b"])
        self.assertTrue(all(c.ok for c in splits.validate_protocol_coverage(self.pool, "p1b", t1)))


class TestP2(Synthetic):
    def test_directions_and_dataset_restrictions(self):
        tasks = splits.p2_tasks(self.pool)
        self.assertEqual([t.name for t in tasks], ["ASVspoof5->CodecFake", "CodecFake->ASVspoof5"])
        for t in tasks:
            self.assertNotIn("M-AILABS", set(self.pool.iloc[t.train]["dataset"]))
            self.assertNotIn("M-AILABS", set(self.pool.iloc[t.eval]["dataset"]))
            ma = self.pool.iloc[t.extra_eval["mailabs"]]
            self.assertTrue((ma["dataset"] == "M-AILABS").all() and (ma["label_binary"] == 0).all())
            self.assertTrue(all(c.ok for c in splits.validate_task(self.pool, t, self.allow)))


class TestGuard(Synthetic):
    """resolve_assignment: hash-based guard with frozen-file fallback."""

    def pinned(self, folds):
        return {"assignments": {"p1b": {"sha256": splits.assignment_sha256(self.pool, folds),
                                         "frozen_file": "p1b_test.csv"}}}

    def test_matching_hash_uses_generated(self):
        a = splits.resolve_assignment("p1b", self.pool, self.pinned(self.folds["p1b"]), frozen_dir=None)
        self.assertEqual(a.source, "generated")

    def test_mismatch_falls_back_to_verified_frozen_file(self):
        other = splits.generate_p1b(self.pool, seed=1)
        self.assertFalse(np.array_equal(other, self.folds["p1b"]))
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "p1b_test.csv").write_bytes(splits.serialize_assignment(self.pool, other))
            a = splits.resolve_assignment("p1b", self.pool, self.pinned(other), frozen_dir=d)
        self.assertEqual(a.source, "frozen")
        self.assertTrue(np.array_equal(a.folds, other))

    def test_mismatch_without_frozen_files_raises_with_versions(self):
        pinned = self.pinned(splits.generate_p1b(self.pool, seed=1))
        with self.assertRaises(splits.AssignmentMismatch) as ctx:
            splits.resolve_assignment("p1b", self.pool, pinned, frozen_dir=None)
        self.assertIn("scikit-learn", str(ctx.exception))
        self.assertIn("numpy", str(ctx.exception))
        self.assertIn("pandas", str(ctx.exception))

    def test_tampered_frozen_file_is_rejected(self):
        other = splits.generate_p1b(self.pool, seed=1)
        data = bytearray(splits.serialize_assignment(self.pool, other))
        data[-2] = ord("0") if data[-2] != ord("0") else ord("1")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "p1b_test.csv").write_bytes(bytes(data))
            with self.assertRaises(splits.AssignmentMismatch):
                splits.resolve_assignment("p1b", self.pool, self.pinned(other), frozen_dir=d)

    def test_frozen_file_with_wrong_uids_is_rejected(self):
        with self.assertRaises(splits.AssignmentMismatch):
            splits.parse_assignment_bytes(b"uid,fold\nx,0\n", self.pool, "p1b")


class TestCommittedGuard(unittest.TestCase):
    def test_hashes_must_be_tracked_and_unmodified(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a],  # noqa: E731
                                            check=True, capture_output=True)
            git("init", "-q")
            f = repo / "protocol_hashes.json"
            f.write_text("{}\n")
            with self.assertRaises(splits.ProtocolBlocked):          # untracked
                splits.ensure_hashes_committed(repo, f)
            git("add", "protocol_hashes.json")
            git("commit", "-q", "-m", "x")
            splits.ensure_hashes_committed(repo, f)                  # committed: passes
            f.write_text('{"a": 1}\n')
            with self.assertRaises(splits.ProtocolBlocked):          # modified
                splits.ensure_hashes_committed(repo, f)

    def test_build_tasks_p1_requires_committed_hashes(self):
        pool = prepare_pool(synthetic_raw())
        folds = splits.generate_p1a(pool)
        a = {"p1a": splits.Assignment("p1a", folds, "", "generated")}
        original = splits.ensure_hashes_committed
        try:
            def blocked(*_a, **_k):
                raise splits.ProtocolBlocked("blocked")
            splits.ensure_hashes_committed = blocked
            with self.assertRaises(splits.ProtocolBlocked):
                splits.build_tasks(pool, "p1a", a)
            self.assertTrue(splits.build_tasks(pool, "p1a", a, require_committed=False))
        finally:
            splits.ensure_hashes_committed = original


class TestPinnedHashesMatchContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hashes = splits.load_hashes()["assignments"]
        cls.contract = splits.CONTRACT_FILE.read_text(encoding="utf-8")

    def test_p0cv_hashes_equal_contract_section_11(self):
        section = self.contract.split("## 11.")[1].split("## 12.")[0]
        for name in splits.P0CV_NAMES:
            self.assertIn(self.hashes[name]["sha256"], section, name)

    def test_p1_hashes_equal_contract_once_pinned_there(self):
        section = self.contract.split("## 11.")[1].split("## 12.")[0]
        pinned = [n for n in ("p1a", "p1b") if self.hashes[n]["sha256"] in section]
        if not pinned:
            self.skipTest("contract section 11 does not list the P1a/P1b hashes yet (update pending approval)")
        self.assertEqual(pinned, ["p1a", "p1b"])

    def test_json_has_no_uids_or_paths(self):
        text = json.dumps(self.hashes)
        self.assertNotRegex(text, r"(?i)/(users|home|private)/|ASVspoof5:|CodecFake:|M-AILABS:")


@unittest.skipUnless(HAVE_DATA, "DATA_DIR not set: private-data tests skipped")
class TestRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool, cls.allow = dev_data.load_development_pool()
        cls.hashes = splits.load_hashes()

    def test_pool_is_exactly_the_development_split_and_counts_match_the_audit(self):
        self.assertEqual(len(self.pool), 1260)
        self.assertEqual(set(self.pool["role"]), {"train", "validation"})
        self.assertEqual(dev_data.verify_expected_counts(self.pool), [])

    def test_generator_reproduces_pinned_hashes_in_the_split_environment(self):
        same_env = {k: v for k, v in splits.versions().items() if k != "python"} == \
                   {k: v for k, v in self.hashes["generated_with"].items() if k != "python"}
        for name in splits.ALL_ASSIGNMENTS:
            digest = splits.assignment_sha256(self.pool, splits.generate(name, self.pool))
            pinned = self.hashes["assignments"][name]["sha256"]
            if digest != pinned and not same_env:
                self.skipTest(f"not the split-generation environment ({splits.versions_text()}); use frozen files")
            self.assertEqual(digest, pinned, name)

    def test_frozen_files_verify_by_sha256(self):
        folder = os.environ.get("FROZEN_ASSIGNMENTS_DIR")
        if not folder:
            self.skipTest("FROZEN_ASSIGNMENTS_DIR not set")
        for name in splits.ALL_ASSIGNMENTS:
            spec = self.hashes["assignments"][name]
            data = (Path(folder) / spec["frozen_file"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), spec["sha256"], name)
            folds = splits.parse_assignment_bytes(data, self.pool, name)
            self.assertEqual(int((folds >= 0).sum()), spec["rows"])

    def test_resolve_assignment_works_in_any_environment_with_frozen_files(self):
        if not os.environ.get("FROZEN_ASSIGNMENTS_DIR"):
            self.skipTest("FROZEN_ASSIGNMENTS_DIR not set")
        assignments = {n: splits.resolve_assignment(n, self.pool, self.hashes) for n in splits.ALL_ASSIGNMENTS}
        bad = [c for c in splits.run_checks(self.pool, self.allow, assignments) if not c.ok]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
