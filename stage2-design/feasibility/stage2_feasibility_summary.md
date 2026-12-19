# Stage 2 protocol feasibility (counts only; planning diagnostic, not a locked protocol)

Pool: train.csv + validation.csv of frozen P0 (1260 clips). Seeds: [20261219, 20261220, 20261221].

## Grouping components (speaker + source union-find)

| dataset | clips | components | largest | components with Real and Fake |
|---|---|---|---|---|
| ASVspoof5 | 510 | 376 | 2 | 134 |
| CodecFake | 510 | 73 | 20 | 73 |
| M-AILABS | 240 | 3 | 80 | 0 |

## A. P0-CV

Repeat 0 (seed 20261219), assignment SHA-256 `c6f91207008c8aaa7484d676db99c3042245b3ffbcf9952cf3f0704d44c90f8d`

| fold | n | Real | Fake | ASV5 R/F | CF R/F | MA R | narr | min fakes/gen |
|---|---|---|---|---|---|---|---|---|
| 0 | 184 | 91 | 93 | 52/54 | 39/39 | 0 | 0 | 5 |
| 1 | 379 | 273 | 106 | 53/46 | 60/60 | 160 | 2 | 3 |
| 2 | 195 | 100 | 95 | 53/48 | 47/47 | 0 | 0 | 3 |
| 3 | 204 | 94 | 110 | 42/58 | 52/52 | 0 | 0 | 3 |
| 4 | 298 | 192 | 106 | 55/49 | 57/57 | 80 | 1 | 3 |

Repeat 1 (seed 20261220), assignment SHA-256 `6f686c76683bd896f81d454bc40561c3936e9c0acea374405841e631a39de35e`

| fold | n | Real | Fake | ASV5 R/F | CF R/F | MA R | narr | min fakes/gen |
|---|---|---|---|---|---|---|---|---|
| 0 | 354 | 261 | 93 | 52/44 | 49/49 | 160 | 2 | 2 |
| 1 | 184 | 90 | 94 | 50/54 | 40/40 | 0 | 0 | 4 |
| 2 | 315 | 195 | 120 | 49/54 | 66/66 | 80 | 1 | 4 |
| 3 | 183 | 91 | 92 | 53/54 | 38/38 | 0 | 0 | 2 |
| 4 | 224 | 113 | 111 | 51/49 | 62/62 | 0 | 0 | 4 |

Repeat 2 (seed 20261221), assignment SHA-256 `abe2f32bef5e65b817c8de572436bd171ea58076753f8114014d42e3cdff1cdd`

| fold | n | Real | Fake | ASV5 R/F | CF R/F | MA R | narr | min fakes/gen |
|---|---|---|---|---|---|---|---|---|
| 0 | 286 | 184 | 102 | 48/46 | 56/56 | 80 | 1 | 2 |
| 1 | 306 | 188 | 118 | 48/58 | 60/60 | 80 | 1 | 3 |
| 2 | 286 | 177 | 109 | 43/55 | 54/54 | 80 | 1 | 4 |
| 3 | 180 | 94 | 86 | 60/52 | 34/34 | 0 | 0 | 3 |
| 4 | 202 | 107 | 95 | 56/44 | 51/51 | 0 | 0 | 4 |

Adjusted Rand index between repeats: {'repeat0_vs_repeat1': 0.051, 'repeat0_vs_repeat2': 0.0612, 'repeat1_vs_repeat2': 0.0407}

Folds with 0 fakes of a generator: none
Folds without M-AILABS (repeat, fold): [(0, 0), (0, 2), (0, 3), (1, 1), (1, 3), (1, 4), (2, 3), (2, 4)]

## B. P1

Assumption: Clips of the other datasets (ASVspoof5/M-AILABS for B2-B3, CodecFake/M-AILABS for B4) may be added to training as-is: speaker nodes are dataset-namespaced, so a speaker id never links two corpora. Cross-corpus identity is NOT established (see C3/C4).

### B1 CodecFake pair integrity

```json
{
 "source_groups": 255,
 "clips_per_source_group": {
  "2": 255
 },
 "source_groups_not_1real_1fake": 0,
 "pairs_per_codec": {
  "dac": 85,
  "funcodec": 85,
  "speech_tokenizer": 85
 },
 "speakers_per_codec": {
  "dac": 49,
  "funcodec": 48,
  "speech_tokenizer": 47
 },
 "speakers_shared_between_codec_pairs": {
  "dac&funcodec": 31,
  "dac&speech_tokenizer": 31,
  "funcodec&speech_tokenizer": 31
 },
 "speakers_in_all_three_codecs": 22,
 "speakers_total": 73
}
```

### B2 strict leave-one-codec-out

| held-out | test R/F | test speakers | train remaining clips | % CF training removed | remaining per other codec (R/F) |
|---|---|---|---|---|---|
| dac | 85/85 | 49 | 120 | 64.7 | funcodec: 28/28, speech_tokenizer: 32/32 |
| funcodec | 85/85 | 48 | 122 | 64.1 | dac: 31/31, speech_tokenizer: 30/30 |
| speech_tokenizer | 85/85 | 47 | 100 | 70.6 | dac: 25/25, funcodec: 25/25 |

### B3 speaker-group x codec (seed 20261219)

| held-out | test pairs per fold | pooled | mean train clips | train pairs per other codec per fold |
|---|---|---|---|---|
| dac | [16, 26, 12, 9, 22] | 85 | 272.0 | [[64, 64], [65, 62], [74, 74], [78, 75], [59, 65]] |
| funcodec | [21, 20, 11, 7, 26] | 85 | 272.0 | [[69, 64], [59, 62], [73, 74], [76, 75], [63, 65]] |
| speech_tokenizer | [21, 23, 11, 10, 20] | 85 | 272.0 | [[69, 64], [59, 65], [73, 74], [76, 78], [63, 59]] |

### B4 ASVspoof5 leave-one-system-out

| system | pooled test fakes | pooled test Real | fakes/fold min-max | Real/fold min-max | mean train clips | overlaps |
|---|---|---|---|---|---|---|
| A09 | 30 | 255 | 3-10 | 46-55 | 384.0 | 0 |
| A10 | 35 | 255 | 5-11 | 46-55 | 380.0 | 0 |
| A11 | 31 | 255 | 2-11 | 46-55 | 383.2 | 0 |
| A12 | 32 | 255 | 5-9 | 46-55 | 382.4 | 0 |
| A13 | 30 | 255 | 3-9 | 46-55 | 384.0 | 0 |
| A14 | 36 | 255 | 4-9 | 46-55 | 379.2 | 0 |
| A15 | 32 | 255 | 4-10 | 46-55 | 382.4 | 0 |
| A16 | 29 | 255 | 3-11 | 46-55 | 384.8 | 0 |

## C. P2 and documented overlap

```json
{
 "C1": {
  "ASVspoof5->CodecFake": {
   "source": {
    "real": 255,
    "fake": 255
   },
   "target": {
    "real": 255,
    "fake": 255
   }
  },
  "CodecFake->ASVspoof5": {
   "source": {
    "real": 255,
    "fake": 255
   },
   "target": {
    "real": 255,
    "fake": 255
   }
  },
  "M-AILABS_real_only_false_alarm_target": {
   "real": 240,
   "fake": 0
  },
  "M-AILABS_narrators": 3
 },
 "C2": {
  "audio_sha256_shared_across_datasets": 0,
  "audio_sha256_duplicated_within_pool": 0
 },
 "C3": {
  "raw_speaker_ids_in_more_than_one_dataset": 0,
  "ids_and_datasets": {},
  "note": "Equal ids across corpora may be coincidental; equality is not identity."
 },
 "C4": {
  "master_manifest_columns": [
   "uid",
   "dataset",
   "label",
   "label_binary",
   "audio_path",
   "audio_sha256",
   "sample_id",
   "source_group_id",
   "speaker_group_id",
   "speaker_id",
   "generator_or_attack",
   "language",
   "pair_id",
   "source_id",
   "crop_policy",
   "qa_flags",
   "manual_excess_silence",
   "source_sha256",
   "source_manifest_path",
   "source_manifest_row"
  ],
  "fields_nonempty": {
   "ASVspoof5 bonafide": {
    "uid": {
     "nonempty": 255,
     "distinct": 255
    },
    "dataset": {
     "nonempty": 255,
     "distinct": 1
    },
    "label": {
     "nonempty": 255,
     "distinct": 1
    },
    "label_binary": {
     "nonempty": 255,
     "distinct": 1
    },
    "audio_path": {
     "nonempty": 255,
     "distinct": 255
    },
    "audio_sha256": {
     "nonempty": 255,
     "distinct": 255
    },
    "sample_id": {
     "nonempty": 255,
     "distinct": 255
    },
    "source_group_id": {
     "nonempty": 255,
     "distinct": 255
    },
    "speaker_group_id": {
     "nonempty": 255,
     "distinct": 255
    },
    "speaker_id": {
     "nonempty": 255,
     "distinct": 255
    },
    "generator_or_attack": {
     "nonempty": 255,
     "distinct": 1
    },
    "source_id": {
     "nonempty": 255,
     "distinct": 255
    },
    "crop_policy": {
     "nonempty": 255,
     "distinct": 1
    },
    "source_manifest_path": {
     "nonempty": 255,
     "distinct": 1
    },
    "source_manifest_row": {
     "nonempty": 255,
     "distinct": 255
    }
   },
   "M-AILABS": {
    "uid": {
     "nonempty": 240,
     "distinct": 240
    },
    "dataset": {
     "nonempty": 240,
     "distinct": 1
    },
    "label": {
     "nonempty": 240,
     "distinct": 1
    },
    "label_binary": {
     "nonempty": 240,
     "distinct": 1
    },
    "audio_path": {
     "nonempty": 240,
     "distinct": 240
    },
    "audio_sha256": {
     "nonempty": 240,
     "distinct": 240
    },
    "sample_id": {
     "nonempty": 240,
     "distinct": 240
    },
    "source_group_id": {
     "nonempty": 240,
     "distinct": 240
    },
    "speaker_group_id": {
     "nonempty": 240,
     "distinct": 3
    },
    "speaker_id": {
     "nonempty": 240,
     "distinct": 3
    },
    "generator_or_attack": {
     "nonempty": 240,
     "distinct": 1
    },
    "language": {
     "nonempty": 240,
     "distinct": 2
    },
    "source_id": {
     "nonempty": 240,
     "distinct": 240
    },
    "crop_policy": {
     "nonempty": 240,
     "distinct": 1
    },
    "qa_flags": {
     "nonempty": 12,
     "distinct": 3
    },
    "source_sha256": {
     "nonempty": 240,
     "distinct": 240
    },
    "source_manifest_path": {
     "nonempty": 240,
     "distinct": 1
    },
    "source_manifest_row": {
     "nonempty": 240,
     "distinct": 240
    }
   }
  },
  "provenance_keyword_columns_in_master": [],
  "provenance_keyword_columns_in_crop_manifests": [
   "book"
  ],
  "mailabs_narrators_in_pool": 3,
  "mailabs_book_like_prefixes_in_pool_inferred_from_filename": 24,
  "asvspoof5_bonafide_clips_in_pool": 255,
  "asvspoof5_bonafide_speaker_ids_in_pool": 255,
  "asvspoof5_bonafide_source_sha256_nonempty": 0,
  "mailabs_source_sha256_nonempty": 240,
  "reader_overlap_asvspoof5_vs_mailabs_determinable_locally": false,
  "reader_overlap_reasoning": "ASVspoof5 bonafide rows carry an anonymised speaker code and no reader/book/URL/source hash (source_sha256 non-empty for 0 of 255); M-AILABS rows carry a narrator name and a book-like filename but no mapping to ASVspoof5 codes exists locally. Explicit provenance columns found: ['book']."
 }
}
```

## Verdicts (heuristic thresholds are constants at the top of the script)

- **A**: FEASIBLE_WITH_LIMITS (8 of 15 folds have no M-AILABS (only 3 narrators in the pool))
- **P1a**: FEASIBLE_WITH_LIMITS (B2 strict loses up to 70.6% of CodecFake training data (min Real pairs left per other codec 25); B3 keeps speaker separation)
- **P1a_variant**: B3 (mean training clips B2 strict 114 vs B3 272 per held-out codec (both keep speakers disjoint by construction; B3 trains 5 models per codec))
- **P1b**: FEASIBLE_WITH_LIMITS (0 overlaps, but few test fakes per system (pooled min 29, per-fold min 2); report counts and treat per-system EER as high variance)
- **P2**: FEASIBLE_WITH_LIMITS (counts support both directions; ASVspoof5-Real vs M-AILABS reader overlap cannot be determined from local metadata)

Assignment hashes to pin in the evaluation contract:

- repeat 0 seed 20261219: `c6f91207008c8aaa7484d676db99c3042245b3ffbcf9952cf3f0704d44c90f8d`
- repeat 1 seed 20261220: `6f686c76683bd896f81d454bc40561c3936e9c0acea374405841e631a39de35e`
- repeat 2 seed 20261221: `abe2f32bef5e65b817c8de572436bd171ea58076753f8114014d42e3cdff1cdd`
