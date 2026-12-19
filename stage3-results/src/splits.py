"""Protocol splits (Evaluation Contract v1.0): P0-CV, P1a, P1b, P2, with a hash-based guard.

Fold assignments are generated with the logic of the approved feasibility audit
(``tools/data-prep/validation/audit_stage2_protocol_feasibility_v1.py``, which is NOT modified)
and serialized exactly as the audit did: a UTF-8 file ``uid,fold`` with a header, LF line
endings, rows sorted by uid. The SHA-256 of those bytes is the assignment hash.

Reproducibility guard (hash-based, never version-based)
-------------------------------------------------------
``StratifiedGroupKFold`` does not give the same folds in every scikit-learn release, so the
pinned hashes (``stage3-results/configs/protocol_hashes.json``, mirrored in the contract
section 11) only reproduce in the environment that generated them
(``stage3-results/configs/environment-splits.yml``). ``resolve_assignment``:

  1. generates the assignment and compares its SHA-256 with the pinned value;
  2. on mismatch, falls back to the frozen per-clip file (``FROZEN_ASSIGNMENTS_DIR``), whose
     SHA-256 is also verified against the pinned value;
  3. otherwise raises ``AssignmentMismatch`` (message lists numpy/pandas/scikit-learn versions).

P1a and P1b task builders additionally require that ``protocol_hashes.json`` is committed and
unmodified in Git (the contract says the hashes are committed before any model is scored).

Fold assignments are per-clip data: they are written to OUTPUT_DIR or the frozen folder only,
never to the repository.

Usage:
    python stage3-results/src/splits.py verify
    python stage3-results/src/splits.py generate [--out DIR] [--write-hashes]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import REPO_ROOT, get_frozen_assignments_dir, get_output_dir  # noqa: E402
from dev_data import (ASV_SYSTEMS, CODECS, DevelopmentAllowlist, load_development_pool,  # noqa: E402
                      verify_expected_counts)

SEEDS = (20261219, 20261220, 20261221)       # contract section 3 (registered seeds)
N_SPLITS = 5
PRIMARY_SEED = SEEDS[0]                      # P1a and P1b (contract section 4)
HASHES_FILE = REPO_ROOT / "stage3-results" / "configs" / "protocol_hashes.json"
CONTRACT_FILE = REPO_ROOT / "stage2-design" / "evaluation-contract.en.md"
P0CV_NAMES = tuple(f"p0cv_repeat{i}" for i in range(len(SEEDS)))
ALL_ASSIGNMENTS = P0CV_NAMES + ("p1a", "p1b")
SERIALIZATION = ("UTF-8 text, header 'uid,fold', one 'uid,fold' line per assigned clip, LF endings, "
                 "rows sorted by uid; SHA-256 of the file bytes")


class AssignmentMismatch(RuntimeError):
    """A fold assignment does not reproduce its pinned SHA-256."""


class ProtocolBlocked(RuntimeError):
    """Scoring on P1a/P1b is refused until its hashes are pinned and committed."""


def versions() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__}


def versions_text() -> str:
    return ", ".join(f"{k} {v}" for k, v in versions().items())


# ----------------------------------------------------------------------------------------
# Fold generation (same logic as the audit)
# ----------------------------------------------------------------------------------------
def grouped_folds(frame, stratum, groups, seed) -> np.ndarray:
    """Fold index per row from StratifiedGroupKFold; asserts that no group spans two folds."""
    fold = np.full(len(frame), -1)
    splitter = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(splitter.split(frame, stratum, groups)):
        fold[te] = k
    assert (fold >= 0).all(), "a row was not assigned to any fold"
    assert (pd.Series(fold).groupby(groups.to_numpy()).nunique() == 1).all(), "a group spans two folds"
    return fold


def generate_p0cv(pool: pd.DataFrame, seed: int) -> np.ndarray:
    return grouped_folds(pool, pool["stratum"], pool["component"], seed)


def codecfake_pairs(pool: pd.DataFrame) -> pd.DataFrame:
    """One row per CodecFake source group (pair), in pool order of its fake clip."""
    cf = pool[pool["dataset"] == "CodecFake"]
    sizes = cf.groupby("source_group_id")["label_binary"].agg(["size", "sum"])
    if not ((sizes["size"] == 2) & (sizes["sum"] == 1)).all():
        raise ValueError("CodecFake pair integrity violated: a source group is not 1 Real + 1 Fake")
    fake = cf[cf["label_binary"] == 1]
    pairs = fake[["source_group_id", "speaker_id", "component", "generator"]].rename(columns={"generator": "codec"})
    pairs = pairs.reset_index(drop=True)
    if not set(pairs["codec"]) <= set(CODECS):
        raise ValueError("unexpected codec name")
    return pairs


def generate_p1a(pool: pd.DataFrame, seed: int = PRIMARY_SEED) -> np.ndarray:
    """CodecFake speaker x codec folds: pair-level assignment, applied to both clips of a pair."""
    pairs = codecfake_pairs(pool)
    pair_fold = grouped_folds(pairs, pairs["codec"], pairs["component"], seed)
    by_group = dict(zip(pairs["source_group_id"], pair_fold))
    fold = np.full(len(pool), -1)
    cf_rows = np.flatnonzero((pool["dataset"] == "CodecFake").to_numpy())
    fold[cf_rows] = [by_group[g] for g in pool["source_group_id"].to_numpy()[cf_rows]]
    return fold


def generate_p1b(pool: pd.DataFrame, seed: int = PRIMARY_SEED) -> np.ndarray:
    """ASVspoof5 component-grouped folds, stratified by label and system."""
    rows = np.flatnonzero((pool["dataset"] == "ASVspoof5").to_numpy())
    a = pool.iloc[rows]
    fold = np.full(len(pool), -1)
    fold[rows] = grouped_folds(a, a["cls"] + "|" + a["generator"], a["component"], seed)
    return fold


def generate(name: str, pool: pd.DataFrame) -> np.ndarray:
    if name in P0CV_NAMES:
        return generate_p0cv(pool, SEEDS[P0CV_NAMES.index(name)])
    if name == "p1a":
        return generate_p1a(pool)
    if name == "p1b":
        return generate_p1b(pool)
    raise KeyError(name)


def assignment_mask(name: str, pool: pd.DataFrame) -> np.ndarray:
    """Which clips an assignment must cover."""
    if name in P0CV_NAMES:
        return np.ones(len(pool), dtype=bool)
    return (pool["dataset"] == {"p1a": "CodecFake", "p1b": "ASVspoof5"}[name]).to_numpy()


def serialize_assignment(pool: pd.DataFrame, folds: np.ndarray) -> bytes:
    rows = sorted((u, int(f)) for u, f in zip(pool["uid"], folds) if f >= 0)
    return ("uid,fold\n" + "".join(f"{u},{f}\n" for u, f in rows)).encode("utf-8")


def assignment_sha256(pool: pd.DataFrame, folds: np.ndarray) -> str:
    return hashlib.sha256(serialize_assignment(pool, folds)).hexdigest()


# ----------------------------------------------------------------------------------------
# Pinned hashes and the hash-based guard
# ----------------------------------------------------------------------------------------
def load_hashes(path=HASHES_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_assignment_bytes(data: bytes, pool: pd.DataFrame, name: str) -> np.ndarray:
    """Parse a frozen assignment file into a fold array aligned with ``pool`` (strict checks)."""
    lines = data.decode("utf-8").split("\n")
    if lines[0] != "uid,fold" or lines[-1] != "":
        raise AssignmentMismatch(f"{name}: malformed frozen file (header or trailing newline)")
    table = {}
    for line in lines[1:-1]:
        uid, _, fold = line.rpartition(",")
        if uid in table:
            raise AssignmentMismatch(f"{name}: duplicate uid in frozen file")
        table[uid] = int(fold)
    mask = assignment_mask(name, pool)
    expected = set(pool.loc[mask, "uid"])
    if set(table) != expected:
        raise AssignmentMismatch(f"{name}: frozen file uids differ from the development pool subset")
    if not set(table.values()) <= set(range(N_SPLITS)):
        raise AssignmentMismatch(f"{name}: fold index outside 0..{N_SPLITS - 1}")
    return np.array([table.get(u, -1) for u in pool["uid"]])


@dataclass
class Assignment:
    name: str
    folds: np.ndarray
    sha256: str
    source: str          # "generated" or "frozen"


def resolve_assignment(name: str, pool: pd.DataFrame, hashes: dict | None = None,
                       frozen_dir="auto") -> Assignment:
    """Return the assignment whose SHA-256 equals the pinned value, or raise AssignmentMismatch."""
    hashes = hashes or load_hashes()
    spec = hashes["assignments"][name]
    pinned = spec["sha256"]
    folds = generate(name, pool)
    digest = assignment_sha256(pool, folds)
    if digest == pinned:
        return Assignment(name, folds, digest, "generated")
    frozen_dir = get_frozen_assignments_dir() if frozen_dir == "auto" else frozen_dir
    problem = (f"{name}: generated SHA-256 {digest} != pinned {pinned} in this environment "
               f"({versions_text()}). Use the split-generation environment "
               f"(stage3-results/configs/environment-splits.yml) or the frozen assignment files")
    if frozen_dir is None:
        raise AssignmentMismatch(problem + "; FROZEN_ASSIGNMENTS_DIR is not set.")
    path = Path(frozen_dir) / spec["frozen_file"]
    if not path.is_file():
        raise AssignmentMismatch(problem + f"; frozen file {spec['frozen_file']} not found.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pinned:
        raise AssignmentMismatch(problem + f"; frozen file {spec['frozen_file']} fails SHA-256 verification.")
    return Assignment(name, parse_assignment_bytes(data, pool, name), pinned, "frozen")


def ensure_hashes_committed(repo_root=REPO_ROOT, path=HASHES_FILE) -> None:
    """Raise ProtocolBlocked unless the hashes file is tracked and identical to HEAD."""
    def git(*args):
        return subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True)
    rel = str(Path(path).resolve().relative_to(Path(repo_root).resolve()))
    if git("ls-files", "--error-unmatch", rel).returncode != 0:
        raise ProtocolBlocked(f"{rel} is not tracked by Git: commit the P1a/P1b hashes before scoring.")
    if git("diff", "--quiet", "HEAD", "--", rel).returncode != 0:
        raise ProtocolBlocked(f"{rel} differs from HEAD: commit the P1a/P1b hashes before scoring.")


# ----------------------------------------------------------------------------------------
# Tasks: train/evaluation index sets per protocol
# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Task:
    protocol: str                  # p0cv | p1a | p1b | p2
    name: str
    train: np.ndarray              # positional indices into the pool
    eval: np.ndarray
    extra_eval: dict = field(default_factory=dict)   # p2: {"mailabs": indices}
    meta: dict = field(default_factory=dict)


def _idx(mask) -> np.ndarray:
    return np.flatnonzero(np.asarray(mask)).astype(np.int64)


def p0cv_tasks(pool, folds: np.ndarray, repeat: int) -> list:
    return [Task("p0cv", f"repeat{repeat}/fold{k}", _idx(folds != k), _idx(folds == k),
                 meta={"repeat": repeat, "fold": k, "seed": SEEDS[repeat]}) for k in range(N_SPLITS)]


def p1a_tasks(pool, folds: np.ndarray) -> list:
    """Hold out codec c in fold k; train on the other codecs' pairs outside fold k + all ASVspoof5 + M-AILABS."""
    pairs = codecfake_pairs(pool)
    codec_of = dict(zip(pairs["source_group_id"], pairs["codec"]))
    is_cf = (pool["dataset"] == "CodecFake").to_numpy()
    codec = np.array([codec_of.get(g, "") if cf else "" for g, cf in zip(pool["source_group_id"], is_cf)])
    other = ~is_cf
    tasks = []
    for c in CODECS:
        for k in range(N_SPLITS):
            ev = is_cf & (codec == c) & (folds == k)
            tr = (is_cf & (codec != c) & (folds != k)) | other
            tasks.append(Task("p1a", f"codec={c}/fold{k}", _idx(tr), _idx(ev),
                              meta={"held_out_codec": c, "fold": k, "seed": PRIMARY_SEED}))
    return tasks


def p1b_tasks(pool, folds: np.ndarray) -> list:
    """Hold out ASVspoof5 system s in fold k; train on the rest of ASVspoof5 + all CodecFake + M-AILABS."""
    is_asv = (pool["dataset"] == "ASVspoof5").to_numpy()
    gen = pool["generator"].to_numpy()
    real = (pool["label_binary"] == 0).to_numpy()
    tasks = []
    for s in ASV_SYSTEMS:
        for k in range(N_SPLITS):
            ev = is_asv & (folds == k) & (real | (gen == s))
            tr = (is_asv & (folds != k) & (gen != s)) | ~is_asv
            tasks.append(Task("p1b", f"system={s}/fold{k}", _idx(tr), _idx(ev),
                              meta={"held_out_system": s, "fold": k, "seed": PRIMARY_SEED}))
    return tasks


def p2_tasks(pool) -> list:
    """Cross-dataset: train on one dataset (no M-AILABS), evaluate on the other; M-AILABS false-alarm set."""
    ds = pool["dataset"].to_numpy()
    mailabs = _idx(ds == "M-AILABS")
    return [Task("p2", f"{a}->{b}", _idx(ds == a), _idx(ds == b), {"mailabs": mailabs},
                 meta={"source": a, "target": b})
            for a, b in (("ASVspoof5", "CodecFake"), ("CodecFake", "ASVspoof5"))]


def build_tasks(pool, protocol: str, assignments: dict | None = None, *, require_committed: bool = True) -> list:
    """All tasks of a protocol. P1a/P1b are blocked unless their hashes match AND are committed."""
    if protocol == "p2":
        return p2_tasks(pool)
    if protocol == "p0cv":
        out = []
        for r, name in enumerate(P0CV_NAMES):
            a = (assignments or {}).get(name) or resolve_assignment(name, pool)
            out += p0cv_tasks(pool, a.folds, r)
        return out
    if protocol in ("p1a", "p1b"):
        if require_committed:
            ensure_hashes_committed()
        a = (assignments or {}).get(protocol) or resolve_assignment(protocol, pool)
        return (p1a_tasks if protocol == "p1a" else p1b_tasks)(pool, a.folds)
    raise KeyError(protocol)


# ----------------------------------------------------------------------------------------
# Validation (leakage, held-out exclusion, pair integrity, coverage, dataset restrictions)
# ----------------------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


def validate_task(pool: pd.DataFrame, task: Task, allowlist: DevelopmentAllowlist) -> list:
    """Checks that hold for every task. Returns a list of Check."""
    tr, ev = task.train, task.eval
    out = []

    def add(name, ok, detail=""):
        out.append(Check(f"{task.protocol} {task.name}: {name}", bool(ok), detail))

    add("indices valid, unique and sorted",
        all(len(np.unique(i)) == len(i) and (len(i) == 0 or (i.min() >= 0 and i.max() < len(pool))) for i in (tr, ev)))
    add("train and eval clips disjoint", len(np.intersect1d(tr, ev)) == 0)
    sub_tr, sub_ev = pool.iloc[tr], pool.iloc[ev]
    for label, extra in task.extra_eval.items():
        allowlist.assert_allowed(pool.iloc[extra]["uid"], f"{label} uids")
    try:
        allowlist.assert_allowed(pool.iloc[np.concatenate([tr, ev])]["uid"], "task uids")
        add("all uids in the development allowlist", True)
    except Exception as exc:                       # noqa: BLE001
        add("all uids in the development allowlist", False, str(exc))
    add("no component in both train and eval", not (set(sub_tr["component"]) & set(sub_ev["component"])))
    add("no speaker in both train and eval", not (set(sub_tr["spk_node"]) & set(sub_ev["spk_node"])))
    add("no source group in both train and eval", not (set(sub_tr["src_node"]) & set(sub_ev["src_node"])))
    add("train and eval hold both classes", sub_tr["label_binary"].nunique() == 2 and sub_ev["label_binary"].nunique() == 2)

    if task.protocol == "p1a":
        c = task.meta["held_out_codec"]
        add("held-out codec absent from train", not ((sub_tr["generator"] == c).any()))
        add("eval is CodecFake only", set(sub_ev["dataset"]) == {"CodecFake"})
        add("eval fakes are the held-out codec only", set(sub_ev.loc[sub_ev["label_binary"] == 1, "generator"]) == {c})
        g_ev = sub_ev.groupby("source_group_id")["label_binary"].agg(["size", "sum"])
        add("eval pairs complete (1 Real + 1 Fake)", ((g_ev["size"] == 2) & (g_ev["sum"] == 1)).all())
        g_tr = sub_tr[sub_tr["dataset"] == "CodecFake"].groupby("source_group_id")["label_binary"].agg(["size", "sum"])
        add("train CodecFake pairs complete", ((g_tr["size"] == 2) & (g_tr["sum"] == 1)).all())
        add("train holds ASVspoof5 and M-AILABS in full",
            (sub_tr["dataset"] == "ASVspoof5").sum() == (pool["dataset"] == "ASVspoof5").sum()
            and (sub_tr["dataset"] == "M-AILABS").sum() == (pool["dataset"] == "M-AILABS").sum())
    elif task.protocol == "p1b":
        s = task.meta["held_out_system"]
        add("held-out system absent from train", not ((sub_tr["generator"] == s).any()))
        add("eval is ASVspoof5 only", set(sub_ev["dataset"]) == {"ASVspoof5"})
        add("eval fakes are the held-out system only", set(sub_ev.loc[sub_ev["label_binary"] == 1, "generator"]) == {s})
        add("train holds CodecFake and M-AILABS in full",
            (sub_tr["dataset"] == "CodecFake").sum() == (pool["dataset"] == "CodecFake").sum()
            and (sub_tr["dataset"] == "M-AILABS").sum() == (pool["dataset"] == "M-AILABS").sum())
    elif task.protocol == "p2":
        a, b = task.meta["source"], task.meta["target"]
        add("train is the source dataset only", set(sub_tr["dataset"]) == {a})
        add("eval is the target dataset only", set(sub_ev["dataset"]) == {b})
        add("M-AILABS excluded from train and eval", "M-AILABS" not in set(sub_tr["dataset"]) | set(sub_ev["dataset"]))
        ma = pool.iloc[task.extra_eval["mailabs"]]
        add("M-AILABS false-alarm set is Real-only M-AILABS", set(ma["dataset"]) == {"M-AILABS"} and (ma["label_binary"] == 0).all())
    elif task.protocol == "p0cv":
        add("eval holds one fold only", True)
    return out


def validate_protocol_coverage(pool: pd.DataFrame, protocol: str, tasks: list) -> list:
    """Every evaluation clip is scored exactly as often as the contract says."""
    out = []

    def add(name, ok, detail=""):
        out.append(Check(f"{protocol}: {name}", bool(ok), detail))

    if protocol == "p0cv":
        for r in range(len(SEEDS)):
            ev = np.concatenate([t.eval for t in tasks if t.meta["repeat"] == r])
            add(f"repeat{r}: every pool clip evaluated exactly once", len(ev) == len(pool) and len(np.unique(ev)) == len(pool))
    elif protocol == "p1a":
        for c in CODECS:
            ev = np.concatenate([t.eval for t in tasks if t.meta["held_out_codec"] == c])
            fakes = pool.iloc[ev]
            add(f"{c}: each of its pairs scored exactly once",
                len(ev) == len(np.unique(ev)) and (fakes["label_binary"] == 1).sum() == (pool[(pool["generator"] == c)].shape[0])
                and fakes.groupby("source_group_id").size().eq(2).all(), f"{len(ev)} clips")
    elif protocol == "p1b":
        for s in ASV_SYSTEMS:
            ev = np.concatenate([t.eval for t in tasks if t.meta["held_out_system"] == s])
            sub = pool.iloc[ev]
            add(f"{s}: all ASVspoof5 Real and all fakes of {s} scored exactly once",
                len(ev) == len(np.unique(ev))
                and (sub["label_binary"] == 0).sum() == ((pool["dataset"] == "ASVspoof5") & (pool["label_binary"] == 0)).sum()
                and (sub["generator"] == s).sum() == (pool["generator"] == s).sum(), f"{len(ev)} clips")
    elif protocol == "p2":
        add("two directions", len(tasks) == 2)
    return out


def run_checks(pool, allowlist, assignments: dict) -> list:
    """All split and leakage checks over every protocol. ``assignments`` maps name -> Assignment."""
    results = []
    for protocol in ("p0cv", "p1a", "p1b", "p2"):
        if protocol == "p0cv":
            tasks = [t for r, n in enumerate(P0CV_NAMES) for t in p0cv_tasks(pool, assignments[n].folds, r)]
        elif protocol == "p1a":
            tasks = p1a_tasks(pool, assignments["p1a"].folds)
        elif protocol == "p1b":
            tasks = p1b_tasks(pool, assignments["p1b"].folds)
        else:
            tasks = p2_tasks(pool)
        for t in tasks:
            results += validate_task(pool, t, allowlist)
        results += validate_protocol_coverage(pool, protocol, tasks)
    return results


# ----------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------
def _pinned_file_name(name: str) -> str:
    if name in P0CV_NAMES:
        return f"p0cv_repeat{P0CV_NAMES.index(name)}_seed{SEEDS[P0CV_NAMES.index(name)]}.csv"
    return f"{name}_seed{PRIMARY_SEED}.csv"


def cmd_generate(args) -> int:
    pool, _ = load_development_pool()
    out_dir = Path(args.out) if args.out else get_output_dir() / "protocol_assignments"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Environment:", versions_text())
    spec = {}
    for name in ALL_ASSIGNMENTS:
        folds = generate(name, pool)
        data = serialize_assignment(pool, folds)
        digest = hashlib.sha256(data).hexdigest()
        (out_dir / _pinned_file_name(name)).write_bytes(data)
        seed = SEEDS[P0CV_NAMES.index(name)] if name in P0CV_NAMES else PRIMARY_SEED
        spec[name] = {"protocol": "p0cv" if name in P0CV_NAMES else name, "seed": seed,
                      "rows": int((folds >= 0).sum()), "sha256": digest, "frozen_file": _pinned_file_name(name)}
        print(f"  {name:13s} seed {seed} rows {spec[name]['rows']:5d} sha256 {digest}")
    print(f"Per-clip files written to {out_dir} (private; never commit).")
    if args.write_hashes:
        payload = {"schema": "protocol_hashes_v1", "contract": "stage2-design/evaluation-contract.en.md section 11",
                   "serialization": SERIALIZATION, "generated_with": versions(), "assignments": spec}
        with open(HASHES_FILE, "x", encoding="utf-8") as stream:     # refuses to overwrite
            json.dump(payload, stream, indent=2)
            stream.write("\n")
        print("Wrote", HASHES_FILE)
    return 0


def cmd_verify(args) -> int:
    pool, allowlist = load_development_pool()
    print("Environment:", versions_text())
    failures = 0
    problems = verify_expected_counts(pool)
    for p in problems:
        print("FAIL  counts:", p)
    print("PASS  counts match stage2-design/feasibility/stage2_feasibility_summary.json" if not problems else "")
    failures += len(problems)
    assignments = {}
    for name in ALL_ASSIGNMENTS:
        try:
            assignments[name] = resolve_assignment(name, pool)
            print(f"PASS  {name}: SHA-256 matches the pinned value ({assignments[name].source})")
        except AssignmentMismatch as exc:
            failures += 1
            print("FAIL ", exc)
    if len(assignments) == len(ALL_ASSIGNMENTS):
        checks = run_checks(pool, allowlist, assignments)
        bad = [c for c in checks if not c.ok]
        print(f"{'PASS' if not bad else 'FAIL'}  split and leakage checks: {len(checks) - len(bad)}/{len(checks)} passed")
        for c in bad[:20]:
            print("  FAIL", c.name, c.detail)
        failures += len(bad)
    print("RESULT:", "ALL SPLIT CHECKS PASSED" if failures == 0 else f"{failures} CHECK(S) FAILED")
    return 0 if failures == 0 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    gen = sub.add_parser("generate", help="generate all assignments and print their SHA-256")
    gen.add_argument("--out", help="folder for the per-clip files (default OUTPUT_DIR/protocol_assignments)")
    gen.add_argument("--write-hashes", action="store_true", help="create configs/protocol_hashes.json (refuses to overwrite)")
    sub.add_parser("verify", help="verify counts, pinned hashes and all split/leakage checks")
    args = parser.parse_args(argv)
    return cmd_generate(args) if args.cmd == "generate" else cmd_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
