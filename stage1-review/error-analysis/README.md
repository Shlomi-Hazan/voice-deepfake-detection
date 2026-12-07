# M0 baseline: error analysis

Where the Stage 1 baseline (M0) fails, and why. **Exploratory**: the hypotheses were formed after looking at the results and need separate confirmation. Only Train and Validation were used; the Internal Test split was not opened and M0 was not changed.

Full report: [`Voice_Deepfake_M0_Error_Analysis_Stage1_EN.pdf`](Voice_Deepfake_M0_Error_Analysis_Stage1_EN.pdf).

## Method

- **Validation:** the official M0, 78 errors in 260 clips (EER 30.00%), at the Validation EER threshold.
- **Cross-validation:** the same configuration in 5 speaker-grouped folds over the 1,260 Train + Validation clips, 373 errors. The threshold of each fold comes from its training part. Percentages below are from this view.

## Main findings

| Question | Result |
|---|---|
| One class? | No: 32% of fakes missed, 28% of real clips flagged |
| One dataset? | Yes: CodecFake has 58% of the errors but 40% of the clips |
| Specific spoofing systems? | Yes: A12 and A16 are 40 of the 46 missed ASVspoof5 fakes |
| Specific speakers? | In CodecFake, yes. The other two datasets cannot answer this |

1. **Speaker outweighs forgery (CodecFake).** In 80% of the Real/Fake pairs both versions got the same decision. Removing each speaker's mean lowers the CodecFake-only EER from 36% to 29%. This is a diagnostic, not a usable fix.
2. **A12 looks real to mean/std MFCC.** Detectors trained only on A12 (logistic regression, SVM, random forest) are no better than chance. Only 32 clips.
3. **One model for all fakes.** A detector trained only on A16 reaches AUC 0.97, but M0 misses 48% of A16.

Open hypotheses: recording conditions (same narrator: 21/40 clips flagged in one book, 1/40 in another), strong low frequencies, continuous sound or noise, and gender (not statistically supported).

## Files

| File | Purpose |
|---|---|
| `m0_error_analysis.py` | Lists the errors; tables by dataset, system and speaker |
| `m0_error_followup.py` | All follow-up checks and the 30-split stability test |

## Reproduce

Copy these files from the private data folder into one local folder outside the repository:

| Name to use | Source file |
|---|---|
| `train.csv`, `validation.csv` | Frozen P0 split (never `test.csv`) |
| `train_validation_features.npz` | Output of the M0 notebook |
| `acoustic_per_file_v1.csv` | EDA output |
| `asv_crop.csv` | ASVspoof5 `crop_manifest_4s_center_v1.csv` |
| `mailabs_selection.csv` | M-AILABS `selection_manifest.csv` |
| `codecfake_crop.csv` | CodecFake `crop_manifest_4s_paired_center_v1.csv` |

```bash
cd stage1-review/error-analysis
python m0_error_analysis.py --input FOLDER --out ../results/_local/error-analysis
python m0_error_followup.py --input FOLDER
```

Per-clip outputs stay in `stage1-review/results/_local/` (git-ignored). Never commit them.

## Note on ASVspoof5 metadata

The manifests name one column `codec_condition` (AC1-AC3). According to the [dataset README](https://huggingface.co/datasets/jungjee/asvspoof5/blob/main/README.txt) this is `ATTACK_TAG`, the attacker adaptation condition, not audio compression.

Analysis and code were prepared with Claude; the listening was done by the team.
