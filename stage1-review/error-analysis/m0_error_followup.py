"""Follow-up checks behind the M0 error analysis (exploratory; Train + Validation only).

Run m0_error_analysis.py first. Usage:
  python m0_error_followup.py --input FOLDER --data-dir DATA_DIR

--input    same folder as m0_error_analysis.py, plus (see README.md) asv_crop.csv,
           mailabs_selection.csv and codecfake_crop.csv. Rows that are not in
           Train/Validation are never used.
--data-dir optional: adds the check on real audio, for the clips listed (audio_path, one
           per line) in FOLDER/audio_check.txt. Clip names stay out of the public repo.
Every result is printed; nothing per-clip is written.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dct, idct
from scipy.stats import fisher_exact, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import m0_error_analysis as base

SPLITS = range(100, 130)   # 30 random speaker-grouped splits
# VCTK speaker gender, from https://gist.github.com/proger/566d0303f41967235dfa0cee03ce0eb5
MALE = set("226 227 232 237 241 243 245 246 247 252 254 255 256 258 259 270 272 274 275 279 281 "
           "284 285 298 302 304 311 316 334 345 347 360 363 364 376".split())


def title(text):
    print(f"\n===== {text} =====")


def cv_run(meta, X, seed):
    base.SEED = seed
    score, thr, fold = base.grouped_scores(meta, X)
    base.SEED = 42
    d = meta.copy()
    d["score"], d["fold"], d["called_fake"] = score, fold, score >= thr
    d["error"] = d["called_fake"] != (d["label_binary"] == 1)
    d["logit"] = np.log(score / (1 - score))
    return d


def fold_eer(d):
    return np.mean([base.eer_point(g["label_binary"], g["score"])[0] for _, g in d.groupby("fold")])


def grouped_auc(X, y, groups, make, seeds):
    out = []
    for s in seeds:
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, groups):
            if len(set(y[te])) == 2:
                m = make().fit(X[tr], y[tr])
                p = (m.decision_function(X[te]) if hasattr(m, "decision_function")
                     else m.predict_proba(X[te])[:, 1])
                out.append(roc_auc_score(y[te], p))
    return np.mean(out)


def balanced_lr():
    return base.make_m0().set_params(logisticregression__class_weight="balanced")


def mel_centres():
    top = 15 + 27 * np.log(8) / np.log(6.4)
    m = np.linspace(0, top, 130)
    return np.where(m >= 15, 1000 * np.exp(np.log(6.4) / 27 * (m - 15)), m * 200 / 3)


def envelope(X):
    """Average log-mel spectrum (dB) implied by the 20 mean MFCCs."""
    full = np.zeros((len(X), 128))
    full[:, :20] = X[:, :20]
    return idct(full, axis=1, norm="ortho")


def quartiles(df, column, label):
    g = df.groupby(pd.qcut(df[column], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"]), observed=True)
    print(f"{label}: " + ", ".join(f"{k} {int(v['called_fake'].sum())}/{len(v)}" for k, v in g))


def mfcc_stats(audio):
    """NumPy copy of librosa 0.11 mfcc(n_mfcc=20, n_fft=400, hop_length=160), mean + std."""
    hz, f = mel_centres(), np.linspace(0, 8000, 201)
    d, r = np.diff(hz), hz[:, None] - f
    fb = np.maximum(0, np.minimum(-r[:-2] / d[:-1, None], r[2:] / d[1:, None]))
    fb *= (2 / (hz[2:] - hz[:-2]))[:, None]
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, 200), 400)[::160] * win
    db = 10 * np.log10(np.maximum(1e-10, np.abs(np.fft.rfft(frames, axis=1)) ** 2 @ fb.T))
    c = dct(np.maximum(db, db.max() - 80), axis=1, norm="ortho")[:, :20]
    return np.r_[c.mean(0), c.std(0)]


def change_bass(audio, db):
    spec = np.fft.rfft(audio)
    spec[np.fft.rfftfreq(len(audio), 1 / 16000) < 300] *= 10 ** (db / 20)
    return np.fft.irfft(spec, len(audio))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path)
    a = ap.parse_args()
    meta, X = base.load(a.input)
    ac = pd.read_csv(a.input / "acoustic_per_file_v1.csv")
    meta = meta.merge(ac[["uid", "active_energy_pct"]], on="uid", how="left", validate="1:1")
    meta["clip"] = meta["uid"].str.split(":").str[1]
    y = meta["label_binary"].to_numpy()
    asv, cod = (meta["dataset"] == "ASVspoof5").to_numpy(), (meta["dataset"] == "CodecFake").to_numpy()
    gen, spk = meta["generator"].to_numpy(), meta["speaker"].to_numpy()

    title("1. Stability over 30 splits: mean (min-max)")
    runs, rows = [cv_run(meta, X, s) for s in SPLITS], []
    for d in runs:
        fake = d[d["label_binary"] == 1]
        row = {f"missed {k}": v for k, v in fake.groupby("generator")["error"].mean().items()}
        w = d[cod].pivot(index="source_group_id", columns="class", values=["called_fake", "score"])
        row["pairs with the same decision"] = (w["called_fake"]["Real"] == w["called_fake"]["Fake"]).mean()
        row["pairs: fake scored above real"] = (w["score"]["Fake"] > w["score"]["Real"]).mean()
        row["EER"] = fold_eer(d)
        rows.append(row)
    for name, v in pd.DataFrame(rows).items():
        print(f"{name}: {v.mean():.3f} ({v.min():.3f}-{v.max():.3f})")
    no_c0 = [i for i in range(40) if i not in (0, 20)]
    print(f"EER without c0: {np.mean([fold_eer(cv_run(meta, X[:, no_c0], s)) for s in SPLITS]):.3f}")

    title("2. Detector trained on one spoofing system only (AUC)")
    real = X[asv & (y == 0)]
    for g in sorted(set(gen[asv & (y == 1)])):
        k = asv & ((y == 0) | (gen == g))
        shift = np.abs((X[gen == g].mean(0) - real.mean(0)) / real.std(0))
        print(f"{g}: AUC {grouped_auc(X[k], y[k], spk[k], balanced_lr, range(20)):.2f}, "
              f"features shifted by more than 0.5 SD: {(shift > 0.5).sum()}/40")
    others = {"RBF SVM": lambda: make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
              "random forest": lambda: RandomForestClassifier(300, class_weight="balanced",
                                                              n_jobs=-1, random_state=0)}
    for name, make in others.items():
        for g in ("A12", "A14", "A16"):
            k = asv & ((y == 0) | (gen == g))
            print(f"{name}, {g}: AUC {grouped_auc(X[k], y[k], spk[k], make, range(10)):.2f}")
    pair_codec = meta["source_group_id"].map(
        meta[cod & (y == 1)].set_index("source_group_id")["generator"]).to_numpy()
    for g in ("dac", "funcodec", "speech_tokenizer"):
        k = cod & (pair_codec == g)
        print(f"{g}: AUC {grouped_auc(X[k], y[k], spk[k], balanced_lr, range(20)):.2f}")

    title("3. CodecFake: speaker effect versus forgery effect")
    idx = meta[cod].reset_index().pivot(index="source_group_id", columns="class", values="index")
    R, F, who = X[idx["Real"]], X[idx["Fake"]], spk[idx["Real"]]
    per = pd.DataFrame(R / R.std(0)).groupby(who)
    print(f"between-speaker SD (mean of 40 features): {per.mean()[per.size() >= 4].std().mean():.2f}")
    m = base.make_m0().fit(X, y)
    w = m[-1].coef_[0] / m[0].scale_
    for g in ("dac", "funcodec", "speech_tokenizer"):
        k = pair_codec[idx["Real"]] == g
        print(f"{g}: mean |fake-real| shift {np.abs(((F - R) / R.std(0))[k].mean(0)).mean():.2f} SD, "
              f"score shift {((F - R) @ w)[k].mean():.2f}")
    centred = X.copy()
    for s in set(spk[cod]):
        centred[spk == s] -= X[spk == s].mean(0)
    k = np.flatnonzero(cod & (meta.groupby("speaker")["uid"].transform("size") >= 8).to_numpy())
    res = []
    for s in range(30):
        e = [[], []]
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(k, y[k], spk[k]):
            for j, A in enumerate((X, centred)):
                p = base.make_m0().fit(A[k[tr]], y[k[tr]]).predict_proba(A[k[te]])[:, 1]
                e[j].append(base.eer_point(y[k[te]], p)[0])
        res.append(np.mean(e, axis=1))
    res = np.array(res)
    print(f"CodecFake-only EER: raw {res[:, 0].mean():.3f}, speaker mean removed {res[:, 1].mean():.3f}, "
          f"better in {(res[:, 1] < res[:, 0]).sum()}/30 splits ({len(k)} clips, {len(set(spk[k]))} speakers)")

    d = cv_run(meta, X, 42)   # the split used for all counts in the report
    d["mean_logit"] = np.mean([r["logit"] for r in runs], axis=0)
    env, hz = envelope(X), mel_centres()[1:-1]
    d["bass"] = env[:, hz < 300].mean(1) - env.mean(1)

    title("4. M-AILABS: same narrator, different books")
    sel = pd.read_csv(a.input / "mailabs_selection.csv")
    b = d.reset_index().merge(sel[["sample_id", "book", "source_file"]], left_on="clip", right_on="sample_id")
    for key, g in b.groupby(["speaker_id", "book"]):
        print(f"{key[0]} / {key[1]}: called fake {g['called_fake'].sum()}/{len(g)}")
    e = b[b["speaker_id"] == "elizabeth_klett"]
    je, Z = (e["book"] == "jane_eyre").to_numpy(int), X[e["index"]]
    chapter = (e["book"] + e["source_file"].str.extract(r"_(\d+)_f")[0]).to_numpy()
    print(f"book recognised from mean MFCC, unseen chapters: AUC "
          f"{grouped_auc(Z[:, :20], je, chapter, base.make_m0, range(10)):.2f}")
    low = envelope(Z)[:, hz < 150].mean(1)
    print(f"Jane Eyre minus Wives and Daughters below 150 Hz: {low[je == 1].mean() - low[je == 0].mean():.1f} dB")
    tr = spk != "M-AILABS|elizabeth_klett"
    m = base.make_m0().fit(X[tr], y[tr])
    part = (Z[je == 1].mean(0) - Z[je == 0].mean(0)) * m[-1].coef_[0] / m[0].scale_
    print(f"share of the score gap from mean MFCC: {part[:20].sum() / part.sum():.0%}")

    title("5. Real clips called fake, by quartile")
    for s in ("ASVspoof5 Real", "CodecFake Real"):
        quartiles(d[d["stratum"] == s], "bass", f"{s}, level below 300 Hz")
    quartiles(d[d["stratum"] == "ASVspoof5 Real"], "active_energy_pct", "ASVspoof5 Real, active windows")

    title("6. Gender")
    crop = pd.read_csv(a.input / "asv_crop.csv").set_index("audio_id")
    d["gender"] = np.where(asv, d["clip"].map(crop["gender"]),
                           np.where(d["speaker_id"].astype(str).str[1:].isin(MALE), "M", "F"))
    for s, g in d[asv | cod].groupby("stratum"):
        t = g.groupby("gender")["error"].agg(["sum", "size"])
        print(f"{s} errors: F {t.loc['F', 'sum']}/{t.loc['F', 'size']}, M {t.loc['M', 'sum']}/{t.loc['M', 'size']}")
    t = pd.crosstab(*(d.loc[asv & (y == 0), c] for c in ("gender", "error")))
    print(f"ASVspoof5 Real, Fisher p = {fisher_exact(t)[1]:.2f}")
    p = d[cod & (y == 0)].groupby(["speaker", "gender"])["mean_logit"].mean().reset_index()
    diff = lambda g: p["mean_logit"][g == "M"].mean() - p["mean_logit"][g == "F"].mean()
    rng, obs = np.random.default_rng(0), diff(p["gender"].to_numpy())
    perm = [abs(diff(rng.permutation(p["gender"].to_numpy()))) >= abs(obs) for _ in range(5000)]
    print(f"CodecFake Real, speaker-level permutation p = {np.mean(perm):.2f}")

    title("7. Checked, no clear explanation found")
    tag = d["clip"].map(crop["codec_condition"])   # official name: ATTACK_TAG (adaptation condition)
    print("missed by adaptation condition:", d[asv & (y == 1)].groupby(tag)["error"].mean().round(2).to_dict())
    d["duration"] = d["clip"].map(crop["source_duration_sec"])
    cc = pd.read_csv(a.input / "codecfake_crop.csv").set_index("output_filename")["source_frames"]
    d.loc[cod, "duration"] = d["audio_path"].str.split("/").str[-1].map(cc) / 16000
    for s, g in d[asv | cod].groupby("stratum"):
        print(f"{s}: source duration vs score, Spearman {spearmanr(g['duration'], g['mean_logit'])[0]:.2f}")
    keep, out = asv | cod, []
    for s in range(100, 120):
        base.SEED = s
        for tr, te in base.grouped_folds(meta, s):
            row = []
            for t in (tr, tr[keep[tr]]):
                m = base.make_m0().fit(X[t], y[t])
                row += [base.eer_point(y[q], m.predict_proba(X[q])[:, 1])[0] for q in (te[asv[te]], te[cod[te]])]
            out.append(row)
    base.SEED = 42
    o = np.mean(out, axis=0)
    print(f"EER with / without M-AILABS in training: ASVspoof5 {o[0]:.3f} / {o[2]:.3f}, "
          f"CodecFake {o[1]:.3f} / {o[3]:.3f}")

    if a.data_dir:
        title("8. Real audio filtered below 300 Hz: fake score")
        from scipy.io import wavfile
        for path in (a.input / "audio_check.txt").read_text().split():
            i = int(np.flatnonzero(meta["audio_path"] == path)[0])
            x = wavfile.read(a.data_dir / path)[1] / 32768.0
            assert np.abs(mfcc_stats(x) - X[i]).max() < 0.05, "MFCC does not match the saved features"
            m = base.make_m0().fit(X[spk != spk[i]], y[spk != spk[i]])
            s = [m.predict_proba(mfcc_stats(change_bass(x, g))[None])[0, 1] for g in (0, 6, -6)]
            print(f"{gen[i]} ({meta['dataset'][i]}): original {s[0]:.2f}, +6 dB {s[1]:.2f}, -6 dB {s[2]:.2f}")


if __name__ == "__main__":
    main()
