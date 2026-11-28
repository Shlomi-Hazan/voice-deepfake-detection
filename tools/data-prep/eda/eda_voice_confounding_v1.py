#!/usr/bin/env python3
"""Exploratory voice deepfake confounding audit (standard library only).

Input: Recordings/_integration/manifests/master_manifest_v1.csv and
       Recordings/_integration/eda/acoustic/acoustic_per_file_v1.csv
No ML training. Univariate AUC is an IN-SAMPLE descriptive rank statistic;
no test-set estimate, no claims of generalization, no independence assumption.
Read-only by default; --write saves outputs without overwriting existing files.
"""

import argparse
import os
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_MASTER_SHA = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
FEATURES = ('rms', 'peak', 'crest_factor_db', 'near_full_pct',
            'zero_sample_pct', 'active_energy_pct',
            'longest_low_energy_s', 'window_rms_mean', 'window_rms_std')
DATASET_ORDER = ('ASVspoof5', 'CodecFake', 'M-AILABS', 'MLAAD-tiny', 'PhonemeDF')


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_csv(p):
    with p.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def safe_float(x):
    if x is None or x == '':
        return None
    y = float(x)
    if not math.isfinite(y):
        raise ValueError(f'Non-finite feature: {x}')
    return y


def auc_rank(pos, neg):
    """Mann-Whitney AUC, ties valued at 0.5, scores higher -> spoof."""
    if not pos or not neg:
        return None
    values = [(x, 1) for x in pos] + [(x, 0) for x in neg]
    values.sort(key=lambda x: x[0])
    rank_pos = 0.0
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[j][0] == values[i][0]:
            j += 1
        rank = ((i + 1) + j) / 2
        rank_pos += rank * sum(is_positive for _, is_positive in values[i:j])
        i = j
    npos = len(pos)
    nneg = len(neg)
    return (rank_pos - npos * (npos + 1) / 2) / (npos * nneg)


def median_or_none(x):
    return statistics.median(x) if x else None


def save_csv(path, rows, fields):
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(os.environ.get('DATA_DIR') or '.'))
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()
    root = args.root.resolve()
    master_path = root / '_integration/manifests/master_manifest_v1.csv'
    acoustic_path = root / '_integration/eda/acoustic/acoustic_per_file_v1.csv'
    outdir = root / '_integration/eda'
    outputs = (
        outdir / 'confounding/confounding_univariate_auc_v1.csv',
        outdir / 'confounding/confounding_within_source_v1.csv',
        outdir / 'confounding/confounding_summary_v1.json',
    )
    print('=== UNIFIED VOICE CONFOUNDING AUDIT v1 ===')
    print('Root:', root)
    print('Mode:', 'WRITE' if args.write else 'READ-ONLY DRY RUN')
    if digest(master_path) != EXPECTED_MASTER_SHA:
        raise ValueError('Master manifest SHA differs from fixed v1 baseline')
    print('Master SHA-256:', EXPECTED_MASTER_SHA)
    print('Acoustic SHA-256:', digest(acoustic_path))
    master = load_csv(master_path)
    acoustic = load_csv(acoustic_path)
    if len(master) != 3310 or len(acoustic) != 3310:
        raise ValueError(f'Unexpected record counts: master={len(master)}, acoustic={len(acoustic)}')
    required_master = {'uid', 'dataset', 'label', 'source_group_id', 'audio_sha256'}
    required_acoustic = {'uid', 'dataset', 'label', *FEATURES}
    if not required_master.issubset(master[0]) or not required_acoustic.issubset(acoustic[0]):
        raise ValueError('Missing required master/acoustic columns')
    by_uid = {}
    for a in acoustic:
        uid = a['uid']
        if uid in by_uid:
            raise ValueError(f'Duplicate acoustic uid: {uid}')
        by_uid[uid] = a
    by_dataset = defaultdict(list)
    for m in master:
        uid = m['uid']
        if uid not in by_uid:
            raise ValueError(f'Missing acoustic UID: {uid}')
        a = by_uid.pop(uid)
        if (m['dataset'], m['label']) != (a['dataset'], a['label']):
            raise ValueError(f'Dataset/label mismatch: {uid}')
        if m['label'] not in ('bonafide', 'spoof'):
            raise ValueError(f'Unexpected class: {m["label"]}')
        row = {'uid': uid, 'dataset': m['dataset'], 'label': m['label'],
               'source_group_id': m['source_group_id']}
        row.update({col: safe_float(a[col]) for col in FEATURES})
        by_dataset[m['dataset']].append(row)
    if by_uid:
        raise ValueError(f'Extra acoustic UIDs: {len(by_uid)}')
    if set(by_dataset) != set(DATASET_ORDER):
        raise ValueError('Unexpected dataset names')

    result = []
    within = []
    for ds in DATASET_ORDER:
        rows = by_dataset[ds]
        n_real = sum(r['label'] == 'bonafide' for r in rows)
        n_fake = len(rows)-n_real
        print(f'\n{ds}: real={n_real}, fake={n_fake}, source_groups={len(set(r["source_group_id"] for r in rows))}')
        for feat in FEATURES:
            good_real = [r[feat] for r in rows if r['label']=='bonafide' and r[feat] is not None]
            good_fake = [r[feat] for r in rows if r['label']=='spoof' and r[feat] is not None]
            auc = auc_rank(good_fake, good_real)
            direction = ('higher_in_spoof' if auc >= .5 else 'lower_in_spoof') if auc is not None else 'not_estimable'
            result.append({
                'dataset': ds, 'feature': feat, 'real_n': len(good_real), 'fake_n': len(good_fake),
                'real_median': median_or_none(good_real), 'fake_median': median_or_none(good_fake),
                'auc_higher_means_spoof': auc,
                'auc_best_direction_descriptive': max(auc, 1-auc) if auc is not None else None,
                'direction_of_larger_values': direction,
                'interpretation': 'descriptive_in_sample_not_model_performance' if auc is not None else 'single_class',
            })
        # Only valid source-linked pairs/groups; group means 1 real + >=1 fakes.
        groups = defaultdict(list)
        for r in rows:
            groups[r['source_group_id']].append(r)
        valid = []
        for group_id, group in groups.items():
            real = [r for r in group if r['label'] == 'bonafide']
            fake = [r for r in group if r['label'] == 'spoof']
            if len(real) == 1 and fake:
                valid.append((group_id, real[0], fake))
        for feat in FEATURES:
            diffs=[]
            for _,real,fakes in valid:
                if real[feat] is None or any(f[feat] is None for f in fakes):
                    continue
                diffs.append(statistics.fmean(f[feat] for f in fakes)-real[feat])
            within.append({
                'dataset': ds, 'feature': feat, 'eligible_source_groups': len(valid),
                'usable_source_groups':len(diffs),
                'median_spoof_minus_real':median_or_none(diffs),
                'fraction_sources_fake_higher':sum(d>0 for d in diffs)/len(diffs) if diffs else None,
                'fraction_sources_exact_tie':sum(d==0 for d in diffs)/len(diffs) if diffs else None,
                'method': 'per_source_mean_fake_minus_single_real',
            })
        rank = [r for r in result if r['dataset'] == ds and r['auc_best_direction_descriptive'] is not None]
        rank.sort(key=lambda x: -x['auc_best_direction_descriptive'])
        if rank:
            print('  Highest descriptive univariate separations (NOT held-out performance):')
            for row in rank[:4]:
                print(f'   {row["feature"]:24s} AUC_best={row["auc_best_direction_descriptive"]:.3f} direction={row["direction_of_larger_values"]}')
        else:
            print('  No within-dataset Real/Fake AUC: single-class dataset')
        print('  Matched source groups for paired analysis:', len(valid))

    summary = {
        'status': 'PASS_CONFOUNDING_DESCRIPTIVE',
        'master_sha256': EXPECTED_MASTER_SHA,
        'acoustic_sha256': digest(acoustic_path),
        'rows':len(master), 'features':list(FEATURES),
        'dataset_counts': {ds:dict(Counter(r['label'] for r in by_dataset[ds])) for ds in DATASET_ORDER},
        'important_limitations': [
            'Exploratory in-sample univariate AUC is NOT model performance, nor a train/test estimate.',
            'No predictions, thresholds, or classifiers have been fitted.',
            'Observations sharing source_group_id are dependent; AUC does not account for this dependence.',
            'Only within-dataset AUC computed; M-AILABS is Real-only and cannot be evaluated for this statistic.',
            'Within-source differences average fake variants before comparing to the one Real recording.',
            'Energy activity is not VAD or phonetic alignment.',
            'No claim that an observed difference is causally due to synthetic generation.',
        ],
    }
    print('\nStatus: PASS_CONFOUNDING_DESCRIPTIVE')
    if args.write:
        if any(p.exists() for p in outputs):
            raise FileExistsError(f'Refusing to overwrite existing files: {[str(p) for p in outputs if p.exists()]}')
        outdir.mkdir(parents=True, exist_ok=True)
        save_csv(outputs[0], result, ['dataset','feature','real_n','fake_n','real_median','fake_median','auc_higher_means_spoof','auc_best_direction_descriptive','direction_of_larger_values','interpretation'])
        save_csv(outputs[1], within, ['dataset','feature','eligible_source_groups','usable_source_groups','median_spoof_minus_real','fraction_sources_fake_higher','fraction_sources_exact_tie','method'])
        with outputs[2].open('x', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
            f.write('\n')
        for p in outputs:
            print('Saved:', p, 'SHA-256:', digest(p))
    else:
        print('DRY RUN PASS: no files written. Use --write to save 3 reports.')

if __name__ == '__main__':
    main()
