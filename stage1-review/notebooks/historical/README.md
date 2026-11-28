# Historical notebooks (not for submission)

Kept unchanged (except that the local absolute path in saved outputs was replaced by `$DATA_DIR`) so the work stays traceable.
The official baseline is [`../stage1_m0_academic_baseline.ipynb`](../stage1_m0_academic_baseline.ipynb).

| Notebook | Status |
|---|---|
| `stage1_m0_reproducible_validation.ipynb` | Code-equivalent predecessor of the official notebook (same M0 code and results; no ROC figure, no written interpretation). Its header text ("New, unexecuted notebook") is outdated. |
| `stage1_m0_baseline.ipynb` | First M0 draft. Its per-dataset EER used an approximate "closest ROC point" rule (CodecFake 41.11%); superseded by the interpolated 44.44%. Overall results (EER 30.00%, AUC 0.7982) are identical. |

These notebooks locate the data by walking up from the working directory to a `Recordings/_integration/...` folder, so they do not run from inside this repository. They are not part of the reproduction path.
