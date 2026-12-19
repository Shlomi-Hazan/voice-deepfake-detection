#!/usr/bin/env python3
"""Stage 2 protocol feasibility diagnostic (COUNTS ONLY, read-only).

PLANNING DIAGNOSTIC, NOT A LOCKED PROTOCOL. It answers three questions with counts:

  A. P0-CV : can the 1,260-clip development pool support repeated speaker/source-grouped
             5-fold CV with enough Real/Fake, generators and M-AILABS in every fold?
  B. P1    : can unseen spoofing systems be held out (CodecFake leave-one-codec-out in two
             variants, ASVspoof5 leave-one-system-out) without speaker/source leakage?
  C. P2    : cross-dataset counts, exact duplicates and speaker-id overlap across datasets,
             and what local metadata says about provenance (ASVspoof5 Real vs M-AILABS).

No feature extraction, no model, no scores, no EER. Nothing here selects a model.

Development pool = train.csv + validation.csv of the frozen P0 split (1,260 clips).
The Internal Test split file is never opened, hashed or listed: only the two file names
"train.csv" and "validation.csv" are ever constructed, and every row used is asserted to be
in the allowlist of pool uids.

Convention (project-wide): label_binary 1 = fake, 0 = real.
Dependencies: pandas, numpy, scikit-learn (the other scripts in this folder are stdlib-only).

Usage (from the repository root):
    export DATA_DIR=/absolute/path/to/Recordings      # see stage3-results/src/config.py
    python stage3-results/src/check_data.py            # must pass first
    python tools/data-prep/validation/audit_stage2_protocol_feasibility_v1.py

Outputs go ONLY to OUTPUT_DIR (git-ignored): per-repeat fold assignments (per-clip, private,
never commit) and an aggregate summary (.md and .json, counts only, no uids).
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "stage3-results" / "src"))
from check_data import CONTRACT, MASTER_MANIFEST, sha256_file  # noqa: E402
from config import get_data_dir, get_output_dir, get_splits_dir  # noqa: E402

# ----------------------------------------------------------------------------------------
# Pre-registered constants (written before any fold was generated)
# ----------------------------------------------------------------------------------------
PREREG_SEEDS = (20261219, 20261220, 20261221)   # Check A repeats; B3/B4 use the first one
N_SPLITS = 5
EXPECTED_POOL = 1260
COURSE_DATASETS = ("ASVspoof5", "CodecFake", "M-AILABS")
ASV_SYSTEMS = tuple(f"A{i:02d}" for i in range(9, 17))
CODECS = ("dac", "funcodec", "speech_tokenizer")
GENERATORS = ASV_SYSTEMS + CODECS
# Heuristic thresholds used ONLY for the verdict lines (planning aids, not statistical tests)
MIN_POOLED_FAKES_PER_SYSTEM = 25
MIN_TRAIN_PAIRS_PER_OTHER_CODEC = 20
STRICT_REMOVAL_LIMIT_PCT = 50.0
MIN_FOLD_FAKES_PER_SYSTEM = 3
ARI_SIMILAR = 0.5
PROVENANCE_KEYWORDS = ("url", "book", "reader", "narrator", "librivox", "corpus", "title", "author")


# ----------------------------------------------------------------------------------------
# Loading (pool only) and grouping
# ----------------------------------------------------------------------------------------
def load_pool():
    """Read train.csv + validation.csv only. Returns (pool, data_dir, splits_dir)."""
    data_dir, splits_dir = get_data_dir(), get_splits_dir()
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    frames = []
    for role in ("train", "validation"):                # the ONLY two split files ever opened
        path = splits_dir / f"{role}.csv"
        if sha256_file(path) != contract["split_files_sha256"][f"{role}.csv"]:
            raise SystemExit(f"{role}.csv does not match the pinned SHA-256: stop.")
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        frame["role"] = role
        frames.append(frame)
    pool = pd.concat(frames, ignore_index=True)
    manifest = data_dir / MASTER_MANIFEST
    if sha256_file(manifest) != contract["master_sha256"]:
        raise SystemExit("Master manifest does not match the pinned SHA-256: stop.")

    allow = set(pool["uid"])
    assert len(pool) == EXPECTED_POOL and len(allow) == EXPECTED_POOL, "pool size / duplicate uid"
    assert pool.groupby("uid")["role"].nunique().max() == 1, "uid in both train and validation"
    assert set(pool["dataset"]) == set(COURSE_DATASETS), "pool must hold the 3 course datasets only"
    assert (pool["speaker_id"] != "").all() and (pool["source_group_id"] != "").all()
    pool["label_binary"] = pool["label_binary"].astype(int)
    pool["generator"] = np.where(pool["label_binary"] == 1, pool["generator_or_attack"], "Real")
    assert set(pool.loc[pool["label_binary"] == 1, "generator"]) == set(GENERATORS)
    pool["cls"] = np.where(pool["label_binary"] == 1, "Fake", "Real")
    # speaker/source nodes are dataset-namespaced, so equal ids in two corpora never merge
    pool["spk_node"] = pool["dataset"] + "|spk|" + pool["speaker_id"]
    pool["src_node"] = pool["dataset"] + "|src|" + pool["source_group_id"]
    pool["stratum"] = pool["dataset"] + "|" + pool["cls"] + "|" + pool["generator"]
    pool["component"] = components(pool)
    return pool, allow, data_dir


def components(pool):
    """Union-find over (dataset|speaker) and (dataset|source group): one id per component."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(pool["spk_node"], pool["src_node"]):
        parent[find(a)] = find(b)
    return pd.Series([find(a) for a in pool["spk_node"]], index=pool.index)


def component_summary(pool):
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


def grouped_folds(frame, stratum, groups, seed):
    """Fold index (0..N_SPLITS-1) per row, StratifiedGroupKFold; asserts group disjointness."""
    fold = np.full(len(frame), -1)
    splitter = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(splitter.split(frame, stratum, groups)):
        fold[te] = k
    assert (fold >= 0).all()
    assert (pd.Series(fold).groupby(groups.to_numpy()).nunique() == 1).all(), "a group spans two folds"
    return fold


def rf(sub):
    return {"real": int((sub["label_binary"] == 0).sum()), "fake": int((sub["label_binary"] == 1).sum())}


# ----------------------------------------------------------------------------------------
# Check A
# ----------------------------------------------------------------------------------------
def check_a(pool, out_dir):
    repeats, assignments = [], []
    for r, seed in enumerate(PREREG_SEEDS):
        fold = grouped_folds(pool, pool["stratum"], pool["component"], seed)
        assignments.append(fold)
        order = pool.assign(fold=fold).sort_values("uid")
        path = out_dir / f"stage2_feasibility_P0CV_repeat{r}_seed{seed}.csv"
        with open(path, "w", encoding="utf-8", newline="\n") as stream:
            stream.write("uid,fold\n")
            stream.writelines(f"{u},{f}\n" for u, f in zip(order["uid"], order["fold"]))
        folds = []
        for k in range(N_SPLITS):
            sub = pool[fold == k]
            folds.append({
                "fold": k, "n": int(len(sub)), **rf(sub),
                "per_dataset": {ds: rf(sub[sub["dataset"] == ds]) for ds in COURSE_DATASETS},
                "fakes_per_generator": {g: int((sub["generator"] == g).sum()) for g in GENERATORS},
                "mailabs_narrators": int(sub.loc[sub["dataset"] == "M-AILABS", "speaker_id"].nunique()),
            })
        repeats.append({"repeat": r, "seed": seed, "assignment_sha256": sha256_file(path), "folds": folds})
    ari = {f"repeat{i}_vs_repeat{j}": round(float(adjusted_rand_score(assignments[i], assignments[j])), 4)
           for i, j in combinations(range(len(assignments)), 2)}
    zero_gen = [(rp["repeat"], f["fold"], g) for rp in repeats for f in rp["folds"]
                for g, c in f["fakes_per_generator"].items() if c == 0]
    no_mailabs = [(rp["repeat"], f["fold"]) for rp in repeats for f in rp["folds"] if f["mailabs_narrators"] == 0]
    return {"repeats": repeats, "adjusted_rand_index": ari,
            "flag_folds_with_zero_fakes_of_a_generator": zero_gen, "flag_folds_without_mailabs": no_mailabs}


# ----------------------------------------------------------------------------------------
# Check B
# ----------------------------------------------------------------------------------------
def codecfake_pairs(pool):
    """One row per CodecFake source group (pair): speaker, component, codec of its fake."""
    cf = pool[pool["dataset"] == "CodecFake"]
    bad = cf.groupby("source_group_id").apply(
        lambda g: not (len(g) == 2 and sorted(g["label_binary"]) == [0, 1]))
    fake = cf[cf["label_binary"] == 1].set_index("source_group_id")
    pairs = fake[["speaker_id", "component", "generator"]].rename(columns={"generator": "codec"})
    return cf, pairs, bad


def check_b(pool):
    seed = PREREG_SEEDS[0]
    cf, pairs, bad = codecfake_pairs(pool)
    res = {}

    # B1: pair integrity
    sizes = Counter(cf.groupby("source_group_id").size())
    codec_speakers = {c: set(pairs.loc[pairs["codec"] == c, "speaker_id"]) for c in CODECS}
    res["B1"] = {
        "source_groups": int(cf["source_group_id"].nunique()),
        "clips_per_source_group": {str(k): int(v) for k, v in sorted(sizes.items())},
        "source_groups_not_1real_1fake": int(bad.sum()),
        "pairs_per_codec": {c: int((pairs["codec"] == c).sum()) for c in CODECS},
        "speakers_per_codec": {c: len(s) for c, s in codec_speakers.items()},
        "speakers_shared_between_codec_pairs": {f"{a}&{b}": len(codec_speakers[a] & codec_speakers[b])
                                                for a, b in combinations(CODECS, 2)},
        "speakers_in_all_three_codecs": len(set.intersection(*codec_speakers.values())),
        "speakers_total": int(cf["speaker_id"].nunique()),
    }

    # B2: strict leave-one-codec-out with speaker removal
    b2 = {}
    for c in CODECS:
        test_groups = set(pairs.index[pairs["codec"] == c])
        test = cf[cf["source_group_id"].isin(test_groups)]
        test_spk = set(test["speaker_id"])
        cand = cf[~cf["source_group_id"].isin(test_groups)]
        keep = cand[~cand["speaker_id"].isin(test_spk)]
        assert not (set(keep["speaker_id"]) & test_spk)
        remaining = {}
        for o in (x for x in CODECS if x != c):
            grp = set(pairs.index[pairs["codec"] == o])
            remaining[o] = rf(keep[keep["source_group_id"].isin(grp)])
        b2[c] = {"test": rf(test), "test_speakers": len(test_spk),
                 "training_candidates_clips": int(len(cand)), "training_remaining_clips": int(len(keep)),
                 "training_remaining_per_other_codec": remaining,
                 "pct_codecfake_training_removed": round(100 * (1 - len(keep) / len(cand)), 1),
                 "pct_of_all_codecfake_pool_removed_or_held_out": round(100 * (1 - len(keep) / len(cf)), 1)}
    res["B2"] = b2

    # B3: speaker-group x codec on CodecFake components (pair level)
    pf = pairs.reset_index()
    pf["fold"] = grouped_folds(pf, pf["codec"], pf["component"], seed)
    b3, tot = {}, {}
    for c in CODECS:
        rows = []
        for k in range(N_SPLITS):
            te = pf[(pf["codec"] == c) & (pf["fold"] == k)]
            tr = pf[(pf["codec"] != c) & (pf["fold"] != k)]
            assert not (set(te["speaker_id"]) & set(tr["speaker_id"])), "speaker leak in B3"
            rows.append({"fold": k, "test_pairs": int(len(te)),
                         "train_pairs_per_other_codec": {o: int(((tr["codec"] == o)).sum())
                                                         for o in CODECS if o != c},
                         "train_clips": int(2 * len(tr))})
        b3[c] = {"per_fold": rows, "test_pairs_pooled": int(sum(r["test_pairs"] for r in rows)),
                 "mean_train_clips": round(float(np.mean([r["train_clips"] for r in rows])), 1),
                 "min_test_pairs_fold": int(min(r["test_pairs"] for r in rows)),
                 "max_test_pairs_fold": int(max(r["test_pairs"] for r in rows))}
        tot[c] = b3[c]["test_pairs_pooled"]
    assert tot == res["B1"]["pairs_per_codec"], "B3 pooled test must cover each pair of codec c once"
    res["B3"] = b3

    # B4: ASVspoof5 leave-one-system-out, component-grouped folds
    a = pool[pool["dataset"] == "ASVspoof5"].copy()
    a["fold"] = grouped_folds(a, a["cls"] + "|" + a["generator"], a["component"], seed)
    b4 = {}
    for s in ASV_SYSTEMS:
        per_fold, overlaps = [], 0
        for k in range(N_SPLITS):
            te = a[(a["fold"] == k) & ((a["label_binary"] == 0) | (a["generator"] == s))]
            tr = a[(a["fold"] != k) & (a["generator"] != s)]
            overlap = len((set(te["speaker_id"]) | set(te["source_group_id"]))
                          & (set(tr["speaker_id"]) | set(tr["source_group_id"])))
            overlaps += overlap
            per_fold.append({"fold": k, "test": rf(te), "train": rf(tr), "speaker_or_source_overlap": overlap})
        fk = [p["test"]["fake"] for p in per_fold]
        rl = [p["test"]["real"] for p in per_fold]
        b4[s] = {"test_fakes_pooled": int(sum(fk)), "test_real_pooled": int(sum(rl)),
                 "test_fakes_per_fold_min": min(fk), "test_fakes_per_fold_max": max(fk),
                 "test_real_per_fold_min": min(rl), "test_real_per_fold_max": max(rl),
                 "train_clips_mean": round(float(np.mean([sum(p["train"].values()) for p in per_fold])), 1),
                 "speaker_or_source_overlap_total": int(overlaps), "per_fold": per_fold}
    res["B4"] = b4
    res["B_assumption"] = ("Clips of the other datasets (ASVspoof5/M-AILABS for B2-B3, CodecFake/M-AILABS "
                           "for B4) may be added to training as-is: speaker nodes are dataset-namespaced, "
                           "so a speaker id never links two corpora. Cross-corpus identity is NOT "
                           "established (see C3/C4).")
    res["B_seed"] = seed
    return res


# ----------------------------------------------------------------------------------------
# Check C
# ----------------------------------------------------------------------------------------
def provenance_columns(data_dir, pool, allow):
    """Header-level look at local metadata (no downloads, no online search)."""
    man = pd.read_csv(data_dir / MASTER_MANIFEST, dtype=str, keep_default_na=False)
    man = man[man["uid"].isin(allow)]                      # allowlist: pool rows only
    assert set(man["uid"]) == allow and len(man) == EXPECTED_POOL
    sel = {"ASVspoof5 bonafide": man[(man["dataset"] == "ASVspoof5") & (man["label_binary"] == "0")],
           "M-AILABS": man[man["dataset"] == "M-AILABS"]}
    fields = {}
    for name, sub in sel.items():
        fields[name] = {col: {"nonempty": int((sub[col] != "").sum()), "distinct": int(sub[col].nunique())}
                        for col in man.columns if (sub[col] != "").any()}
    keyword_cols = [c for c in man.columns if any(k in c.lower() for k in PROVENANCE_KEYWORDS)]
    mailabs = man[man["dataset"] == "M-AILABS"]
    narrators = int(mailabs["speaker_id"].nunique())
    book_like = int(mailabs["source_id"].str.replace(r"_\d+_f\d+\.wav$", "", regex=True).nunique())
    # headers of the crop manifests referenced by the pool (header line only, no rows)
    crop_headers = {}
    for rel in sorted(set(man["source_manifest_path"]) - {""}):
        path = data_dir / rel
        if path.is_file():
            crop_headers[rel] = path.open(encoding="utf-8-sig").readline().strip().split(",")
    extra_cols = sorted({c for h in crop_headers.values() for c in h
                         if any(k in c.lower() for k in PROVENANCE_KEYWORDS)})
    return {"master_manifest_columns": list(man.columns), "fields_nonempty": fields,
            "provenance_keyword_columns_in_master": keyword_cols,
            "provenance_keyword_columns_in_crop_manifests": extra_cols,
            "mailabs_narrators_in_pool": narrators,
            "mailabs_book_like_prefixes_in_pool_inferred_from_filename": book_like,
            "asvspoof5_bonafide_clips_in_pool": int(len(sel["ASVspoof5 bonafide"])),
            "asvspoof5_bonafide_speaker_ids_in_pool": int(sel["ASVspoof5 bonafide"]["speaker_id"].nunique()),
            "asvspoof5_bonafide_source_sha256_nonempty": int((sel["ASVspoof5 bonafide"]["source_sha256"] != "").sum()),
            "mailabs_source_sha256_nonempty": int((mailabs["source_sha256"] != "").sum())}


def check_c(pool, data_dir, allow):
    res = {}
    cnt = {ds: rf(pool[pool["dataset"] == ds]) for ds in COURSE_DATASETS}
    res["C1"] = {"ASVspoof5->CodecFake": {"source": cnt["ASVspoof5"], "target": cnt["CodecFake"]},
                 "CodecFake->ASVspoof5": {"source": cnt["CodecFake"], "target": cnt["ASVspoof5"]},
                 "M-AILABS_real_only_false_alarm_target": cnt["M-AILABS"],
                 "M-AILABS_narrators": int(pool.loc[pool["dataset"] == "M-AILABS", "speaker_id"].nunique())}

    dup = pool.groupby("audio_sha256")["dataset"].nunique()
    res["C2"] = {"audio_sha256_shared_across_datasets": int((dup > 1).sum()),
                 "audio_sha256_duplicated_within_pool": int((pool["audio_sha256"].value_counts() > 1).sum())}

    raw = pool.assign(raw=pool["speaker_id"].str.split(":").str[-1]).groupby("raw")["dataset"].agg(set)
    shared = {k: sorted(v) for k, v in raw.items() if len(v) > 1}
    res["C3"] = {"raw_speaker_ids_in_more_than_one_dataset": len(shared),
                 "ids_and_datasets": dict(sorted(shared.items())[:20]),
                 "note": "Equal ids across corpora may be coincidental; equality is not identity."}

    prov = provenance_columns(data_dir, pool, allow)
    res["C4"] = prov
    explicit = prov["provenance_keyword_columns_in_master"] + prov["provenance_keyword_columns_in_crop_manifests"]
    res["C4"]["reader_overlap_asvspoof5_vs_mailabs_determinable_locally"] = bool(
        explicit and prov["asvspoof5_bonafide_source_sha256_nonempty"] > 0)
    res["C4"]["reader_overlap_reasoning"] = (
        "ASVspoof5 bonafide rows carry an anonymised speaker code and no reader/book/URL/source hash "
        f"(source_sha256 non-empty for {prov['asvspoof5_bonafide_source_sha256_nonempty']} of "
        f"{prov['asvspoof5_bonafide_clips_in_pool']}); M-AILABS rows carry a narrator name and a "
        "book-like filename but no mapping to ASVspoof5 codes exists locally. Explicit provenance columns found: "
        f"{explicit or 'none'}.")
    return res


# ----------------------------------------------------------------------------------------
# Verdicts and report
# ----------------------------------------------------------------------------------------
def verdicts(A, B, C):
    v = {}
    zero, noma = A["flag_folds_with_zero_fakes_of_a_generator"], A["flag_folds_without_mailabs"]
    ari = max(A["adjusted_rand_index"].values())
    bad_class = [f for r in A["repeats"] for f in r["folds"] if f["real"] == 0 or f["fake"] == 0]
    if bad_class:
        v["A"] = ("NOT_FEASIBLE", "a fold has no Real or no Fake clips")
    elif zero or noma or ari > ARI_SIMILAR:
        why = []
        if zero:
            why.append(f"{len(zero)} fold(s) lack a generator")
        if noma:
            why.append(f"{len(noma)} of {len(PREREG_SEEDS) * N_SPLITS} folds have no M-AILABS (only "
                       f"{C['C1']['M-AILABS_narrators']} narrators in the pool)")
        if ari > ARI_SIMILAR:
            why.append(f"repeats overlap (max ARI {ari})")
        v["A"] = ("FEASIBLE_WITH_LIMITS", "; ".join(why))
    else:
        v["A"] = ("FEASIBLE", "all folds hold Real, Fake, every generator and M-AILABS; repeats differ")

    strict = B["B2"]
    min_pairs = min(min(x["real"] for x in d["training_remaining_per_other_codec"].values()) for d in strict.values())
    max_removed = max(d["pct_codecfake_training_removed"] for d in strict.values())
    alt_ok = all(d["min_test_pairs_fold"] > 0 for d in B["B3"].values())
    leaks = sum(d["speaker_or_source_overlap_total"] for d in B["B4"].values())
    min_pooled = min(d["test_fakes_pooled"] for d in B["B4"].values())
    min_fold = min(d["test_fakes_per_fold_min"] for d in B["B4"].values())
    if min_pairs < MIN_TRAIN_PAIRS_PER_OTHER_CODEC or max_removed > STRICT_REMOVAL_LIMIT_PCT:
        v["P1a"] = ("FEASIBLE_WITH_LIMITS" if alt_ok else "NOT_FEASIBLE",
                    f"B2 strict loses up to {max_removed}% of CodecFake training data "
                    f"(min Real pairs left per other codec {min_pairs}); B3 keeps speaker separation")
    else:
        v["P1a"] = ("FEASIBLE", f"B2 strict loses at most {max_removed}% of CodecFake training data")
    b2_mean = np.mean([d["training_remaining_clips"] for d in strict.values()])
    b3_mean = np.mean([d["mean_train_clips"] for d in B["B3"].values()])
    v["P1a_variant"] = ("B3" if b3_mean > b2_mean else "B2",
                        f"mean training clips B2 strict {b2_mean:.0f} vs B3 {b3_mean:.0f} per held-out codec "
                        "(both keep speakers disjoint by construction; B3 trains 5 models per codec)")
    if leaks:
        v["P1b"] = ("NOT_FEASIBLE", f"{leaks} speaker/source overlaps between ASVspoof5 train and test")
    elif min_pooled < MIN_POOLED_FAKES_PER_SYSTEM or min_fold < MIN_FOLD_FAKES_PER_SYSTEM:
        v["P1b"] = ("FEASIBLE_WITH_LIMITS", f"0 overlaps, but few test fakes per system (pooled min {min_pooled}, "
                    f"per-fold min {min_fold}); report counts and treat per-system EER as high variance")
    else:
        v["P1b"] = ("FEASIBLE", f"0 overlaps; pooled test fakes per system >= {min_pooled}")

    dup, sh = C["C2"]["audio_sha256_shared_across_datasets"], C["C3"]["raw_speaker_ids_in_more_than_one_dataset"]
    limits = []
    if dup:
        limits.append(f"{dup} identical audio hashes across datasets")
    if sh:
        limits.append(f"{sh} speaker-id strings shared across datasets (maybe coincidental)")
    if not C["C4"]["reader_overlap_asvspoof5_vs_mailabs_determinable_locally"]:
        limits.append("ASVspoof5-Real vs M-AILABS reader overlap cannot be determined from local metadata")
    v["P2"] = ("FEASIBLE_WITH_LIMITS" if limits else "FEASIBLE",
               "counts support both directions; " + ("; ".join(limits) if limits else "no overlap signals"))
    return v


def render(A, B, C, comp, V, hashes):
    L = ["# Stage 2 protocol feasibility (counts only; planning diagnostic, not a locked protocol)", "",
         f"Pool: train.csv + validation.csv of frozen P0 ({EXPECTED_POOL} clips). Seeds: {list(PREREG_SEEDS)}.", "",
         "## Grouping components (speaker + source union-find)", "",
         "| dataset | clips | components | largest | components with Real and Fake |", "|---|---|---|---|---|"]
    L += [f"| {d} | {s['clips']} | {s['components']} | {s['largest_component_clips']} | "
          f"{s['components_with_both_real_and_fake']} |" for d, s in comp.items()]
    L += ["", "## A. P0-CV", ""]
    for rp in A["repeats"]:
        L += [f"Repeat {rp['repeat']} (seed {rp['seed']}), assignment SHA-256 `{rp['assignment_sha256']}`", "",
              "| fold | n | Real | Fake | ASV5 R/F | CF R/F | MA R | narr | min fakes/gen |", "|---|---|---|---|---|---|---|---|---|"]
        for f in rp["folds"]:
            pdc = f["per_dataset"]
            L.append(f"| {f['fold']} | {f['n']} | {f['real']} | {f['fake']} | {pdc['ASVspoof5']['real']}/{pdc['ASVspoof5']['fake']} | "
                     f"{pdc['CodecFake']['real']}/{pdc['CodecFake']['fake']} | {pdc['M-AILABS']['real']} | "
                     f"{f['mailabs_narrators']} | {min(f['fakes_per_generator'].values())} |")
        L.append("")
    L += [f"Adjusted Rand index between repeats: {A['adjusted_rand_index']}", "",
          f"Folds with 0 fakes of a generator: {A['flag_folds_with_zero_fakes_of_a_generator'] or 'none'}",
          f"Folds without M-AILABS (repeat, fold): {A['flag_folds_without_mailabs'] or 'none'}", "",
          "## B. P1", "", f"Assumption: {B['B_assumption']}", "", "### B1 CodecFake pair integrity", "",
          "```json", json.dumps(B["B1"], indent=1), "```", "", "### B2 strict leave-one-codec-out", "",
          "| held-out | test R/F | test speakers | train remaining clips | % CF training removed | remaining per other codec (R/F) |",
          "|---|---|---|---|---|---|"]
    for c, d in B["B2"].items():
        rem = ", ".join(f"{o}: {x['real']}/{x['fake']}" for o, x in d["training_remaining_per_other_codec"].items())
        L.append(f"| {c} | {d['test']['real']}/{d['test']['fake']} | {d['test_speakers']} | {d['training_remaining_clips']} | "
                 f"{d['pct_codecfake_training_removed']} | {rem} |")
    L += ["", f"### B3 speaker-group x codec (seed {B['B_seed']})", "",
          "| held-out | test pairs per fold | pooled | mean train clips | train pairs per other codec per fold |", "|---|---|---|---|---|"]
    for c, d in B["B3"].items():
        L.append(f"| {c} | {[r['test_pairs'] for r in d['per_fold']]} | {d['test_pairs_pooled']} | {d['mean_train_clips']} | "
                 f"{[list(r['train_pairs_per_other_codec'].values()) for r in d['per_fold']]} |")
    L += ["", "### B4 ASVspoof5 leave-one-system-out", "",
          "| system | pooled test fakes | pooled test Real | fakes/fold min-max | Real/fold min-max | mean train clips | overlaps |",
          "|---|---|---|---|---|---|---|"]
    for s, d in B["B4"].items():
        L.append(f"| {s} | {d['test_fakes_pooled']} | {d['test_real_pooled']} | {d['test_fakes_per_fold_min']}-"
                 f"{d['test_fakes_per_fold_max']} | {d['test_real_per_fold_min']}-{d['test_real_per_fold_max']} | "
                 f"{d['train_clips_mean']} | {d['speaker_or_source_overlap_total']} |")
    L += ["", "## C. P2 and documented overlap", "", "```json", json.dumps(C, indent=1), "```", "",
          "## Verdicts (heuristic thresholds are constants at the top of the script)", ""]
    L += [f"- **{k}**: {s} ({why})" for k, (s, why) in V.items()]
    L += ["", "Assignment hashes to pin in the evaluation contract:", ""]
    L += [f"- repeat {r} seed {seed}: `{h}`" for r, (seed, h) in enumerate(hashes)]
    return "\n".join(L) + "\n"


def main() -> int:
    pool, allow, data_dir = load_pool()
    out_dir = get_output_dir()
    assert not (set(pool["uid"]) - allow)
    comp = component_summary(pool)
    A, B, C = check_a(pool, out_dir), check_b(pool), check_c(pool, data_dir, allow)
    V = verdicts(A, B, C)
    hashes = [(r["seed"], r["assignment_sha256"]) for r in A["repeats"]]
    summary = {"schema": "stage2_protocol_feasibility_v1", "pool_clips": EXPECTED_POOL, "seeds": list(PREREG_SEEDS),
               "components": comp, "A": A, "B": B, "C": C,
               "verdicts": {k: {"verdict": s, "reason": why} for k, (s, why) in V.items()}}
    text = render(A, B, C, comp, V, hashes)
    (out_dir / "stage2_feasibility_summary.md").write_text(text, encoding="utf-8")
    (out_dir / "stage2_feasibility_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(text)
    print(f"Written to {out_dir} (git-ignored; fold assignments are per-clip: never commit).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
