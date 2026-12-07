"""Where does the M0 baseline fail, and are its errors concentrated?

EXPLORATORY analysis. Uses Train + Validation only. Never pass test.csv.

Inputs (no audio needed):
  train.csv, validation.csv            frozen P0 split files
  train_validation_features.npz        40 MFCC features saved by the M0 notebook
  acoustic_per_file_v1.csv (optional)  loudness / silence measurements from the EDA

Usage:
  python m0_error_analysis.py --input FOLDER_WITH_THE_FILES --out OUTPUT_FOLDER

Two views of the same model configuration (M0 is not changed or tuned):
  validation  official M0: fitted on Train, scored on the 260 Validation clips.
              The threshold is the Validation EER point (descriptive).
  crossval    5-fold speaker-grouped CV over the 1,260 Train+Validation clips, so
              every clip is scored by a model that never saw its speaker. The
              threshold of each fold comes from an inner CV on its training part.

Convention: label 1 = fake, higher score = more fake.
Outputs contain per-clip rows: keep them private, never commit them.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
N_PERM = 5000


def make_m0():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=2000, random_state=SEED))


def eer_point(y, score):
    """Return (approximate EER, threshold) at the ROC point where FPR is closest to FNR."""
    fpr, tpr, thr = roc_curve(y, score, drop_intermediate=False)
    i = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return float((fpr[i] + 1 - tpr[i]) / 2), float(thr[i])


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def load(folder):
    frames = []
    for name in ("train", "validation"):
        frame = pd.read_csv(folder / f"{name}.csv")
        frame["split"] = name
        frames.append(frame)
    meta = pd.concat(frames, ignore_index=True)
    meta["uid"] = meta["uid"].astype(str)
    npz = np.load(folder / "train_validation_features.npz")
    X = np.vstack([npz["X_train"], npz["X_validation"]])
    uid = np.concatenate([npz["train_uid"], npz["validation_uid"]]).astype(str)
    y = np.concatenate([npz["y_train"], npz["y_validation"]])
    if list(uid) != list(meta["uid"]) or not np.array_equal(y, meta["label_binary"]):
        raise SystemExit("Feature file and split CSVs do not match (uid/label order).")
    if meta["speaker_id"].isna().any():
        raise SystemExit("Missing speaker_id: cannot build speaker-grouped folds.")
    meta["class"] = np.where(meta["label_binary"] == 1, "Fake", "Real")
    meta["speaker"] = meta["dataset"] + "|" + meta["speaker_id"].astype(str)
    meta["generator"] = np.where(meta["label_binary"] == 1,
                                 meta["generator_or_attack"].astype(str), "Real")
    meta["stratum"] = meta["dataset"] + " " + meta["class"]
    source = meta["dataset"] + "|" + meta["source_group_id"].astype(str)
    if meta.groupby(source)["speaker"].nunique().max() > 1:
        raise SystemExit("A source group spans several speakers: group by components instead.")
    return meta, X


def grouped_folds(meta, seed):
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    return splitter.split(meta, meta["stratum"], meta["speaker"])


def grouped_scores(meta, X):
    y = meta["label_binary"].to_numpy()
    score, threshold = np.full(len(y), np.nan), np.full(len(y), np.nan)
    fold = np.full(len(y), -1)
    for k, (tr, te) in enumerate(grouped_folds(meta, SEED)):
        inner = np.full(len(tr), np.nan)
        for a, b in grouped_folds(meta.iloc[tr], SEED + 1):
            inner[b] = make_m0().fit(X[tr[a]], y[tr[a]]).predict_proba(X[tr[b]])[:, 1]
        threshold[te] = eer_point(y[tr], inner)[1]
        score[te] = make_m0().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        fold[te] = k
    return score, threshold, fold


def rate_table(df, column):
    g = df.groupby(["stratum", column])["error"].agg(n="size", errors="sum").reset_index()
    g["error_rate"] = g["errors"] / g["n"]
    g["ci_low"], g["ci_high"] = wilson(g["errors"], g["n"])
    return g.sort_values(["stratum", "error_rate"], ascending=[True, False])


def concentration_p(df, column, rng):
    """Permutation test: are errors spread over `column` more unevenly than chance?

    Error flags are shuffled inside each dataset x class stratum, so differences
    between datasets or between Real and Fake cannot create the effect.
    """
    err = df["error"].to_numpy(float)
    strata = [np.flatnonzero(df["stratum"] == s) for s in df["stratum"].unique()]
    base = np.empty(len(df))
    for idx in strata:
        base[idx] = err[idx].mean()
    codes, names = pd.factorize(df[column].astype(str))
    n = np.bincount(codes, minlength=len(names))

    def stat(e):
        return float((np.bincount(codes, e - base, len(names)) ** 2 / n).sum())

    observed, hits = stat(err), 0
    for _ in range(N_PERM):
        shuffled = err.copy()
        for idx in strata:
            shuffled[idx] = rng.permutation(err[idx])
        hits += stat(shuffled) >= observed - 1e-12
    return (hits + 1) / (N_PERM + 1)


def codec_pairs(df):
    """CodecFake: the same recording as Real and as Fake, scored by the same fold model."""
    d = df[df["dataset"] == "CodecFake"]
    wide = d.pivot_table(index="source_group_id", columns="class", values="score").dropna()
    info = d[d["class"] == "Fake"].set_index("source_group_id")[["generator", "speaker"]]
    return wide.join(info)


def acoustic_contrast(df, columns):
    """Errors versus correct clips inside each stratum. Benjamini-Hochberg corrected."""
    rows = []
    for stratum, g in df.groupby("stratum"):
        for c in columns:
            bad, ok = g.loc[g["error"], c].dropna(), g.loc[~g["error"], c].dropna()
            if min(len(bad), len(ok)) < 8:
                continue
            u, p = mannwhitneyu(bad, ok)
            rows.append([stratum, c, len(bad), len(ok), bad.median(), ok.median(),
                         u / (len(bad) * len(ok)), p])
    out = pd.DataFrame(rows, columns=["stratum", "feature", "n_error", "n_correct",
                                      "median_error", "median_correct", "auc", "p"])
    if len(out):
        out = out.sort_values("p").reset_index(drop=True)
        q = out["p"] * len(out) / (out.index + 1)
        out["q_bh"] = q[::-1].cummin()[::-1].clip(upper=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pd.set_option("display.width", 160, "display.max_rows", 200, "display.max_columns", 20)

    meta, X = load(args.input)
    y = meta["label_binary"].to_numpy()
    known = {"uid", "dataset", "label_binary", "speaker_id", "source_group_id", "split",
             "generator_or_attack", "class", "speaker", "generator", "stratum"}
    # Any other small categorical column (codec condition, gender, language...) is checked too.
    extra = [c for c in meta.columns if c not in known and 2 <= meta[c].nunique() <= 30]

    acoustic_cols = []
    acoustic_file = args.input / "acoustic_per_file_v1.csv"
    if acoustic_file.is_file():
        ac = pd.read_csv(acoustic_file)
        ac["uid"] = ac["uid"].astype(str)
        acoustic_cols = [c for c in ("rms", "peak", "crest_factor_db", "near_full_pct",
                                     "zero_sample_pct", "active_energy_pct",
                                     "longest_low_energy_s", "window_rms_mean",
                                     "window_rms_std") if c in ac.columns]
        meta = meta.drop(columns=[c for c in acoustic_cols if c in meta.columns])
        meta = meta.merge(ac[["uid"] + acoustic_cols], on="uid", how="left", validate="1:1")
        extra = [c for c in extra if c not in acoustic_cols]

    is_val = (meta["split"] == "validation").to_numpy()
    val = meta[is_val].copy()
    val["score"] = make_m0().fit(X[~is_val], y[~is_val]).predict_proba(X[is_val])[:, 1]
    eer, thr = eer_point(y[is_val], val["score"])
    val["threshold"] = thr
    print(f"Validation EER {eer:.2%} (reference 30.00%), threshold {thr:.3f}")

    cv = meta.copy()
    cv["score"], cv["threshold"], cv["fold"] = grouped_scores(meta, X)
    per_fold = [eer_point(g["label_binary"], g["score"])[0] for _, g in cv.groupby("fold")]
    print("Grouped-CV EER per fold:", " ".join(f"{e:.1%}" for e in per_fold))

    for name, df in (("validation", val), ("crossval", cv)):
        df["predicted"] = np.where(df["score"] >= df["threshold"], "Fake", "Real")
        df["error"] = df["predicted"] != df["class"]
        df["margin"] = (df["score"] - df["threshold"]).abs()
        errors = df[df["error"]].sort_values("margin", ascending=False)
        errors.to_csv(args.out / f"{name}_errors.csv", index=False)
        df.to_csv(args.out / f"{name}_all_scores.csv", index=False)
        print(f"\n===== {name}: {len(errors)} errors / {len(df)} clips =====")
        for col in ["stratum", "generator", "speaker"] + extra:
            table = (rate_table(df.assign(all="all"), "all") if col == "stratum"
                     else rate_table(df, col))
            table.to_csv(args.out / f"{name}_by_{col}.csv", index=False)
            if col != "speaker":
                print(f"\n-- by {col}\n{table.round(3).to_string(index=False)}")

    print("\n===== Are errors concentrated? (crossval, permutation p-values) =====")
    print("Exploratory: p-values in this block are not corrected for multiple tests.")
    fakes = cv[cv["class"] == "Fake"]
    for ds, g in fakes.groupby("dataset"):
        print(f"{ds} Fake, by generator: p={concentration_p(g, 'generator', rng):.4f}")
    for stratum, g in cv.groupby("stratum"):
        sizes = g["speaker"].value_counts()
        repeated = g[g["speaker"].isin(sizes[sizes >= 2].index)].copy()
        # Every speaker sits in one fold, so shuffle inside folds: otherwise a fold
        # with an unlucky model or threshold would look like a "speaker effect".
        repeated["stratum"] += "|fold" + repeated["fold"].astype(str)
        if len(repeated) == 0 or repeated.groupby("fold")["speaker"].nunique().max() < 2:
            print(f"{stratum}, by speaker: not testable (too few speakers); see the table")
            continue
        print(f"{stratum}, by speaker: p={concentration_p(repeated, 'speaker', rng):.4f} "
              f"({repeated['speaker'].nunique()} speakers with 2+ clips, "
              f"median {int(repeated['speaker'].value_counts().median())} clips)")

    pairs = codec_pairs(cv)
    if len(pairs) >= 10:
        pairs.to_csv(args.out / "codecfake_pairs.csv")
        rho = spearmanr(pairs["Real"], pairs["Fake"])[0]
        wins = pairs["Fake"] > pairs["Real"]
        print(f"\n===== CodecFake pairs (same recording, Real vs Fake): {len(pairs)} =====")
        print(f"Spearman correlation of the two scores: {rho:.2f} "
              "(high = the score mostly follows the speaker/recording, not the forgery)")
        print(f"Fake scored above its own Real: {wins.mean():.1%} (chance 50%)")
        print(wins.groupby(pairs["generator"]).agg(["size", "mean"]).round(3).to_string())

    if acoustic_cols:
        contrast = acoustic_contrast(cv, acoustic_cols)
        contrast.to_csv(args.out / "crossval_acoustic_contrast.csv", index=False)
        print("\n===== Errors vs correct clips, acoustic measurements (top 15) =====")
        print("auc > 0.5: the value is higher in the errors")
        print(contrast.head(15).round(4).to_string(index=False))

    # Most confident official Validation errors, each next to a confident correct clip
    # from the same dataset, class and (for fakes) spoofing system.
    rows, used = [], set()
    ranked = val[val["error"]].sort_values("margin", ascending=False)
    for _, e in ranked.groupby("stratum").head(6).sort_values("stratum").iterrows():
        rows.append({"role": "ERROR", **e})
        match = val[~val["error"] & (val["stratum"] == e["stratum"])
                    & (val["generator"] == e["generator"]) & ~val["uid"].isin(used)]
        if len(match):
            m = match.sort_values("margin", ascending=False).iloc[0]
            used.add(m["uid"])
            rows.append({"role": "correct match", **m})
    cols = [c for c in ("role", "stratum", "generator", "speaker_id", "score", "threshold",
                        "audio_path", "uid") if c == "role" or c in val.columns]
    listen = pd.DataFrame(rows)[cols]
    listen["what_i_hear"] = ""
    listen.to_csv(args.out / "listening_list.csv", index=False, encoding="utf-8-sig")
    print(f"\nListening list: {len(listen)} clips. Outputs are per-clip data: keep them private.")


if __name__ == "__main__":
    main()
