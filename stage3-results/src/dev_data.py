"""Development pool: strict UID allowlist, grouping components and expected-count checks.

The development pool is P0 Train + Validation (1,260 clips) and nothing else.
This module opens ONLY ``train.csv`` and ``validation.csv``: those two file names are the
only ones it can construct, so the Internal Test file cannot be reached through it
(Evaluation Contract v1.0 section 1 and section 7).

The derived columns (generator, stratum, speaker/source nodes, connected components)
follow the approved feasibility audit
(``tools/data-prep/validation/audit_stage2_protocol_feasibility_v1.py``) exactly: the
component id is the union-find root, and its string value matters because the fold
splitter orders groups by it.

Convention (project-wide): label_binary 1 = Fake, 0 = Real.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_data import CONTRACT, MASTER_MANIFEST, sha256_file  # noqa: E402
from config import REPO_ROOT, get_data_dir, get_splits_dir  # noqa: E402

DEV_ROLES = ("train", "validation")              # the only split files this module can open
COURSE_DATASETS = ("ASVspoof5", "CodecFake", "M-AILABS")
ASV_SYSTEMS = tuple(f"A{i:02d}" for i in range(9, 17))
CODECS = ("dac", "funcodec", "speech_tokenizer")
GENERATORS = ASV_SYSTEMS + CODECS
EXPECTED_POOL = 1260
FEASIBILITY_SUMMARY = REPO_ROOT / "stage2-design" / "feasibility" / "stage2_feasibility_summary.json"
REQUIRED_COLUMNS = ("uid", "dataset", "label_binary", "speaker_id", "source_group_id", "generator_or_attack")


class AllowlistError(RuntimeError):
    """A uid outside the 1,260-clip development allowlist was requested."""


class DevelopmentAllowlist:
    """Immutable set of development uids. Every uid-level operation must pass through it."""

    def __init__(self, uids):
        self._uids = frozenset(str(u) for u in uids)
        if not self._uids:
            raise ValueError("empty allowlist")

    def __len__(self):
        return len(self._uids)

    def __contains__(self, uid):
        return str(uid) in self._uids

    @property
    def uids(self):
        return self._uids

    def assert_allowed(self, uids, what="uids"):
        extra = sorted(set(map(str, uids)) - self._uids)
        if extra:
            raise AllowlistError(f"{len(extra)} {what} outside the development allowlist (first: {extra[0]!r})")


def _union_find_components(spk_nodes, src_nodes):
    """Union-find over (dataset|speaker) and (dataset|source group); returns the root per row.

    Identical to the audit: rows are processed in order, ``parent[find(a)] = find(b)``,
    with path halving. The root string is the component id.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(spk_nodes, src_nodes):
        parent[find(a)] = find(b)
    return [find(a) for a in spk_nodes]


def prepare_pool(raw: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns to a raw split frame (generic: also used with synthetic fixtures)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    pool = raw.reset_index(drop=True).copy()
    for col in ("uid", "dataset", "speaker_id", "source_group_id", "generator_or_attack"):
        pool[col] = pool[col].astype(str)
    pool["label_binary"] = pool["label_binary"].astype(int)
    if not pool["label_binary"].isin([0, 1]).all():
        raise ValueError("label_binary must be 0 or 1")
    if (pool["speaker_id"] == "").any() or (pool["source_group_id"] == "").any():
        raise ValueError("empty speaker_id or source_group_id")
    if pool["uid"].duplicated().any():
        raise ValueError("duplicate uid")
    pool["generator"] = np.where(pool["label_binary"] == 1, pool["generator_or_attack"], "Real")
    pool["cls"] = np.where(pool["label_binary"] == 1, "Fake", "Real")
    pool["spk_node"] = pool["dataset"] + "|spk|" + pool["speaker_id"]       # dataset-namespaced
    pool["src_node"] = pool["dataset"] + "|src|" + pool["source_group_id"]
    pool["stratum"] = pool["dataset"] + "|" + pool["cls"] + "|" + pool["generator"]
    pool["component"] = _union_find_components(pool["spk_node"], pool["src_node"])
    return pool


def load_development_pool(data_dir=None, splits_dir=None):
    """Load the 1,260-clip pool. Returns (pool, allowlist). Stops on any integrity failure."""
    data_dir = Path(data_dir) if data_dir else get_data_dir()
    splits_dir = Path(splits_dir) if splits_dir else get_splits_dir()
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    if sha256_file(data_dir / MASTER_MANIFEST) != contract["master_sha256"]:
        raise RuntimeError("Master manifest does not match the pinned SHA-256.")
    frames = []
    for role in DEV_ROLES:
        path = splits_dir / f"{role}.csv"
        if sha256_file(path) != contract["split_files_sha256"][f"{role}.csv"]:
            raise RuntimeError(f"{role}.csv does not match the pinned SHA-256.")
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        frame["role"] = role
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    allowlist = DevelopmentAllowlist(raw["uid"])
    if len(raw) != EXPECTED_POOL or len(allowlist) != EXPECTED_POOL:
        raise RuntimeError(f"expected {EXPECTED_POOL} development clips, got {len(raw)}")
    if raw.groupby("uid")["role"].nunique().max() != 1:
        raise RuntimeError("a uid appears in both train and validation")
    if set(raw["dataset"]) != set(COURSE_DATASETS):
        raise RuntimeError("the development pool must hold the three course datasets only")
    pool = prepare_pool(raw)
    allowlist.assert_allowed(pool["uid"], "pool uids")
    if set(pool.loc[pool["label_binary"] == 1, "generator"]) != set(GENERATORS):
        raise RuntimeError("unexpected set of spoofing systems in the pool")
    return pool, allowlist


def component_summary(pool: pd.DataFrame) -> dict:
    """Per-dataset component statistics (same fields as the audit summary)."""
    out = {}
    for ds, sub in pool.groupby("dataset"):
        g = sub.groupby("component")
        out[ds] = {
            "clips": int(len(sub)),
            "components": int(g.ngroups),
            "largest_component_clips": int(g.size().max()),
            "components_with_both_real_and_fake": int((g["label_binary"].nunique() > 1).sum()),
        }
    return out


def verify_expected_counts(pool: pd.DataFrame, summary_path=FEASIBILITY_SUMMARY) -> list:
    """Compare the pool with the committed feasibility summary. Returns a list of mismatches."""
    ref = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    problems = []
    got = component_summary(pool)
    for ds, expect in ref["components"].items():
        if got.get(ds) != expect:
            problems.append(f"components[{ds}]: expected {expect}, got {got.get(ds)}")
    c1 = ref["C"]["C1"]
    for ds, key in (("ASVspoof5", "ASVspoof5->CodecFake"), ("CodecFake", "CodecFake->ASVspoof5")):
        expect = c1[key]["source"]
        sub = pool[pool["dataset"] == ds]
        have = {"real": int((sub["label_binary"] == 0).sum()), "fake": int((sub["label_binary"] == 1).sum())}
        if have != expect:
            problems.append(f"labels[{ds}]: expected {expect}, got {have}")
    ma = pool[pool["dataset"] == "M-AILABS"]
    have = {"real": int((ma["label_binary"] == 0).sum()), "fake": int((ma["label_binary"] == 1).sum())}
    if have != c1["M-AILABS_real_only_false_alarm_target"]:
        problems.append(f"labels[M-AILABS]: expected {c1['M-AILABS_real_only_false_alarm_target']}, got {have}")
    if int(ma["speaker_id"].nunique()) != c1["M-AILABS_narrators"]:
        problems.append("M-AILABS narrator count differs")
    cf_fake = pool[(pool["dataset"] == "CodecFake") & (pool["label_binary"] == 1)]
    pairs = {c: int((cf_fake["generator"] == c).sum()) for c in CODECS}
    if pairs != ref["B"]["B1"]["pairs_per_codec"]:
        problems.append(f"pairs per codec: expected {ref['B']['B1']['pairs_per_codec']}, got {pairs}")
    asv_fake = pool[(pool["dataset"] == "ASVspoof5") & (pool["label_binary"] == 1)]
    pooled = {s: int((asv_fake["generator"] == s).sum()) for s in ASV_SYSTEMS}
    expect_pooled = {s: d["test_fakes_pooled"] for s, d in ref["B"]["B4"].items()}
    if pooled != expect_pooled:
        problems.append(f"ASVspoof5 fakes per system: expected {expect_pooled}, got {pooled}")
    return problems
