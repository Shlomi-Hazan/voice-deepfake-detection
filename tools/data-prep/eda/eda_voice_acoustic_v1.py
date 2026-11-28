#!/usr/bin/env python3
"""Unified acoustic EDA for the five prepared 4s PCM16 datasets.

Read-only by default; --write saves two CSVs and one JSON beneath
Recordings/_integration/eda. Uses Python standard library only.
Fixed identical thresholds for all datasets; energy is NOT speech VAD.
"""

import argparse
import os
import array
import csv
import hashlib
import json
import math
import statistics
import sys
import wave
from collections import defaultdict
from pathlib import Path

EXPECTED_MASTER_SHA = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
SR = 16000
FRAMES = 64000
WIN = 320                   # 20ms, non-overlapping
ACTIVE_RMS_THRESHOLD = 0.01  # absolute normalized RMS
NEAR_FULL_THRESHOLD = 0.99
FIELDS = [
    'uid', 'dataset', 'label', 'generator_or_attack', 'audio_path',
    'rms', 'peak', 'mean_amplitude', 'crest_factor_db',
    'near_full_pct', 'zero_sample_pct', 'active_energy_pct',
    'longest_low_energy_s', 'window_rms_mean', 'window_rms_std',
]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def metrics(path):
    with wave.open(str(path), 'rb') as f:
        fmt = (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes(), f.getcomptype())
        if fmt != (SR, 1, 2, FRAMES, 'NONE'):
            raise ValueError(f'Unexpected WAV format: {path} {fmt}')
        pcm = f.readframes(FRAMES)
        if f.readframes(1):
            raise ValueError(f'Unexpected extra frames: {path}')
    if len(pcm) != FRAMES * 2:
        raise ValueError(f'Incomplete PCM payload: {path}')
    values = array.array('h')
    values.frombytes(pcm)
    if sys.byteorder != 'little':
        values.byteswap()
    sum_squares = 0
    sum_samples = 0
    peak = 0
    near_full = 0
    zeros = 0
    active = 0
    max_low = 0
    curr_low = 0
    window_rms = []
    for i in range(0, FRAMES, WIN):
        block = values[i:i+WIN]
        sq = 0
        for x in block:
            sq += x*x
            sum_samples += x
            ax = abs(x)
            if ax > peak:
                peak = ax
            near_full += ax >= 32440  # >= approx 0.99 full scale
            zeros += x == 0
        sum_squares += sq
        wrms = math.sqrt(sq / WIN) / 32768.0
        window_rms.append(wrms)
        is_active = wrms > ACTIVE_RMS_THRESHOLD
        active += is_active
        curr_low = 0 if is_active else curr_low + 1
        max_low = max(max_low, curr_low)
    rms = math.sqrt(sum_squares / FRAMES) / 32768.0
    peak_norm = peak / 32768.0
    return {
        'rms': rms,
        'peak': peak_norm,
        'mean_amplitude': (sum_samples / FRAMES) / 32768.0,
        'crest_factor_db': 20 * math.log10(peak_norm / rms) if rms and peak_norm else None,
        'near_full_pct': 100 * near_full / FRAMES,
        'zero_sample_pct': 100 * zeros / FRAMES,
        'active_energy_pct': 100 * active / len(window_rms),
        'longest_low_energy_s': max_low * WIN / SR,
        'window_rms_mean': statistics.fmean(window_rms),
        'window_rms_std': statistics.pstdev(window_rms),
    }


def describe(arr):
    s = sorted(arr)
    if not s:
        return {'min':None,'median':None,'max':None,'mean':None,'p10':None,'p90':None}
    def pct(q):
        k = (len(s)-1)*q
        a = math.floor(k)
        b = math.ceil(k)
        return s[a] + (s[b]-s[a])*(k-a)
    return {'min':s[0], 'p10':pct(.1), 'median':pct(.5), 'mean':statistics.fmean(s), 'p90':pct(.9), 'max':s[-1]}


def write_csv(path, cols, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(os.environ.get('DATA_DIR') or '.'))
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    master = root / '_integration/manifests/master_manifest_v1.csv'
    outdir = root / '_integration/eda'
    outputs = [outdir / 'acoustic/acoustic_per_file_v1.csv', outdir / 'acoustic/acoustic_by_dataset_label_v1.csv', outdir / 'acoustic/acoustic_summary_v1.json']
    print('=== UNIFIED VOICE ACOUSTIC EDA v1 ===', flush=True)
    print('Root:', root)
    print('Mode:', 'WRITE' if args.write else 'READ-ONLY DRY RUN')
    if not master.is_file():
        raise FileNotFoundError(master)
    digest = sha(master)
    print('Master SHA-256:', digest)
    if digest != EXPECTED_MASTER_SHA:
        raise ValueError('Master manifest SHA-256 mismatch; refusing to proceed')
    if args.write and any(p.exists() for p in outputs):
        raise FileExistsError('An output already exists; refusing to overwrite')
    with master.open(newline='',encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    if len(records) != 3310:
        raise ValueError('Master manifest does not contain 3310 rows')
    print('Files:',len(records),'| Uniform activity threshold:',ACTIVE_RMS_THRESHOLD, '| Window:',WIN/SR,'seconds',flush=True)
    computed=[]
    for i, row in enumerate(records,1):
        rel=Path(row['audio_path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'Unsafe path for {row["uid"]}')
        path=root / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        # Both the original master and the acoustic analysis remain reproducible.
        if sha(path) != row['audio_sha256']:
            raise ValueError(f'Audio SHA-256 mismatch for {row["uid"]}: {path}')
        computed.append({**{k:row[k] for k in FIELDS[:5]}, **metrics(path)})
        if i%250==0 or i==len(records):
            print(f'{i}/{len(records)} audio files verified and analyzed',flush=True)
    buckets=defaultdict(list)
    for row in computed:
        buckets[(row['dataset'],row['label'])].append(row)
    aggs=[]
    print('\n=== DATASET x LABEL (uniform measurement) ===')
    for (ds,label),rows in sorted(buckets.items()):
        rms=describe([r['rms'] for r in rows]); active=describe([r['active_energy_pct'] for r in rows]); low=describe([r['longest_low_energy_s'] for r in rows])
        near=sum(r['near_full_pct']>0 for r in rows)
        result={
            'dataset':ds,'label':label,'n':len(rows),
            'rms_median':rms['median'],'rms_p10':rms['p10'],'rms_p90':rms['p90'],
            'peak_median':describe([r['peak'] for r in rows])['median'],
            'active_energy_pct_median':active['median'],
            'active_energy_pct_p10':active['p10'],
            'active_energy_pct_p90':active['p90'],
            'longest_low_energy_s_median':low['median'],
            'longest_low_energy_s_p90':low['p90'],
            'near_full_nonzero_files':near,
            'mean_amplitude_abs_median':describe([abs(r['mean_amplitude']) for r in rows])['median'],
        }
        aggs.append(result)
        print(f'{ds:12} {label:8} n={len(rows):4} rms_med={rms["median"]:.4f} active_med={active["median"]:.1f}% low_run_p90={low["p90"]:.2f}s near_full_files={near}')
    summary={
        'status':'PASS_ACOUSTIC_EDA',
        'master_sha256':digest,
        'audio_files_analyzed':len(computed),
        'definitions':{
            'all_waveforms':'16kHz mono PCM16, exactly 64000 samples (4s)',
            'rms':'sqrt(mean(sample^2)) / 32768; no normalization applied',
            'peak':'max(abs(sample)) / 32768',
            'near_full_pct':'fraction of samples with absolute 16-bit amplitude >=32440 multiplied by 100; proxy, not confirmed clipping',
            'zero_sample_pct':'fraction of exactly zero-valued samples multiplied by 100',
            'active_energy_pct':'fraction of nonoverlapping 20ms windows with RMS > 0.01 multiplied by 100; energy heuristic, NOT VAD',
            'longest_low_energy_s':'longest contiguous run of 20ms windows at or below 0.01 RMS',
            'crest_factor_db':'20*log10(peak/rms)',
        },
        'dataset_label_aggregates':aggs,
        'limitations':['Audio has been center-cropped or pair-center-cropped; distributions describe these 4-second crops, not full source recordings.', 'Fixed energy threshold is not speech detection and is sensitive to recording volume.', 'Near-full-scale amplitudes are not proof of clipping.', 'Dataset differences may be confounded with generators, speakers, language and recording conditions.', 'No acoustic perceptual duplicate or speaker verification performed.'],
    }
    if not args.write:
        print('\nDRY RUN PASS: no files written. Use --write to save 3 reports.')
    else:
        outdir.mkdir(parents=True,exist_ok=True)
        write_csv(outputs[0],FIELDS,computed)
        write_csv(outputs[1],list(aggs[0]),aggs)
        with outputs[2].open('x',encoding='utf-8') as f:
            json.dump(summary,f,indent=2,ensure_ascii=False)
            f.write('\n')
        for path in outputs:
            print('Saved:',path.relative_to(root),'sha256='+sha(path))
    print('Status: PASS_ACOUSTIC_EDA',flush=True)

if __name__=='__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, wave.Error) as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}',file=sys.stderr)
        raise SystemExit(1)
