# Data

The course data (1,520 WAV clips + `train.csv`) is for use within the course only
and is **not** committed (see `.gitignore`).

Sources: ASVspoof 5, CodecFake, M-AILABS.

## Expected layout (local only)
```
data/
├── train.csv
├── audio/        # all training WAV files
└── test/         # released only before the presentations; never used for training,
                  # pseudo-labeling, manual labeling, or label lookup
```

## Research data used by the Stage 1 code (`DATA_DIR`)
The code does not read from `data/`. It reads from a folder named by the `DATA_DIR` environment variable
(see `stage3-results/configs/paths.example.yaml`), laid out like the team's `Recordings` folder:
`ASVspoof5/`, `CodecFake/`, `M-AILABS/`, `MLAAD-tiny/`, `PhonemeDF/` (4-second 16 kHz crops and sources) and
`_integration/` (manifests and the frozen split CSVs). Its contents are private and never committed.
Note: the 1,520 course clips used in Stage 1 are team-prepared 4-second crops; the layout in the section above describes the files as originally distributed by the course.
Licenses of the five datasets: ASVspoof 5 (ODC-By 1.0), CodecFake (CC BY 4.0, built on VCTK, CC BY 4.0), M-AILABS (BSD-style), MLAAD-tiny (CC BY-NC 4.0 for the synthetic part; non-commercial use only), PhonemeDF (CC BY 4.0). Cite all sources in reports.
