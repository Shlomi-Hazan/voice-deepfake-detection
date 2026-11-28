#!/usr/bin/env python3
"""Read-only full-waveform QA of 300 selected CodecFake real/fake pairs.

From the CodecFake directory:
    python3 audit_codecfake_pairs.py

Creates CSV and JSON reports in codecfake_sample/qa/. Never modifies audio,
source ZIPs, pair manifest or extracted WAV files.
Requires numpy, soundfile (python3 -m pip install numpy soundfile).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path('codecfake_sample')
MANIFEST = ROOT / 'pair_manifest.csv'
AUDIO = ROOT / 'wav_original_pairs'
REPORT = ROOT / 'qa'
TARGET_RATE = 16000
TARGET_LENGTH = TARGET_RATE * 4
HOP = 320  # 20 ms, for rough energy envelope only
MAX_LAG_FRAMES = 10  # plus/minus 200 ms


def metrics(path):
    audio, sr = sf.read(str(path), dtype='float32', always_2d=True)
    if audio.ndim != 2 or audio.shape[1] != 1:
        raise ValueError('Not mono')
    if sr != TARGET_RATE:
        raise ValueError(f'Not 16kHz: {sr}')
    a = audio[:, 0]
    if len(a) < TARGET_LENGTH:
        raise ValueError(f'Too short: {len(a)/sr:.3f}s')
    if not np.all(np.isfinite(a)):
        raise ValueError('Non-finite samples')
    abs_a = np.abs(a)
    peak = float(np.max(abs_a))
    rms = float(np.sqrt(np.mean(a.astype(np.float64)**2)))
    fraction = float(np.mean(abs_a >= .999))
    nframes = len(a) // HOP
    envelope = np.sqrt(np.mean(a[:nframes*HOP].reshape(-1, HOP).astype(np.float64)**2, axis=1))
    # We use energy as a proxy for activity, NOT as definitive speech detection.
    start = (len(a) - TARGET_LENGTH)//2
    crop = a[start:start+TARGET_LENGTH]
    crop_rms = float(np.sqrt(np.mean(crop.astype(np.float64)**2)))
    frame = crop.reshape(-1, HOP).astype(np.float64)
    frame_rms = np.sqrt(np.mean(frame**2, axis=1))
    activity_threshold = max(0.005, 0.02 * max(float(envelope.max()), 1e-9))
    active_fraction = float(np.mean(frame_rms >= activity_threshold))
    return {
        'seconds': len(a)/sr, 'frames': len(a), 'rms': rms,
        'peak': peak, 'near_full_fraction': fraction,
        'center_crop_rms': crop_rms,
        'center_crop_energy_active_fraction': active_fraction,
        'envelope': envelope,
    }


def estimate_envelope_lag(x, y):
    # Rough diagnostic: codec resynthesis can alter envelopes; high correlation
    # is suggestive, and low correlation is NOT proof of bad pairing.
    n = min(len(x), len(y))
    x = np.log1p(100*x[:n]); y = np.log1p(100*y[:n])
    x -= x.mean(); y -= y.mean()
    max_lag = min(MAX_LAG_FRAMES, n//4)
    out = []
    for lag in range(-max_lag, max_lag+1):
        if lag < 0:
            a, b = x[-lag:], y[:n+lag]
        elif lag > 0:
            a, b = x[:n-lag], y[lag:]
        else:
            a, b = x, y
        den = np.linalg.norm(a)*np.linalg.norm(b)
        corr = float(np.dot(a,b)/den) if den > 1e-12 else float('nan')
        if np.isfinite(corr):
            out.append((corr, lag))
    if not out:
        return None, None
    corr, lag = max(out)
    return round(corr, 5), lag * (HOP / TARGET_RATE)


def main():
    if not MANIFEST.is_file():
        raise SystemExit(f'Missing manifest: {MANIFEST}')
    if not AUDIO.is_dir():
        raise SystemExit(f'Missing audio folder: {AUDIO}')
    with MANIFEST.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 300:
        raise SystemExit(f'Expected 300 manifest pairs; got {len(rows)}')
    pair_ids = [r['pair_id'] for r in rows]
    source_ids = [r['source_id'] for r in rows]
    if len(set(pair_ids)) != 300 or len(set(source_ids)) != 300:
        raise SystemExit('Duplicate pair_id/source_id in manifest')
    expected_files = [r[x] for r in rows for x in ('real_output','fake_output')]
    if len(expected_files) != 600 or len(set(expected_files)) != 600:
        raise SystemExit('Duplicate filenames in manifest')
    actual = {p.name for p in AUDIO.glob('*.wav')}
    missing = sorted(set(expected_files)-actual)
    extras = sorted(actual-set(expected_files))
    output = []
    errors = []
    for i, r in enumerate(rows, 1):
        try:
            real = metrics(AUDIO / r['real_output'])
            fake = metrics(AUDIO / r['fake_output'])
            corr, lag = estimate_envelope_lag(real['envelope'], fake['envelope'])
            # Inspect rather than gate if abs timing differs; low energy correlation
            # can occur with correct codec resynthesis.
            output.append({
                'pair_id': r['pair_id'], 'source_id': r['source_id'],
                'speaker_id': r['speaker_id'], 'codec': r['codec'],
                'real_duration_s': round(real['seconds'], 4),
                'fake_duration_s': round(fake['seconds'], 4),
                'duration_difference_ms': round(1000*abs(real['seconds']-fake['seconds']), 2),
                'real_rms': round(real['rms'], 6), 'fake_rms': round(fake['rms'], 6),
                'real_peak': round(real['peak'], 6), 'fake_peak': round(fake['peak'], 6),
                'real_near_full_pct': round(100*real['near_full_fraction'], 5),
                'fake_near_full_pct': round(100*fake['near_full_fraction'], 5),
                'real_center_rms': round(real['center_crop_rms'], 6),
                'fake_center_rms': round(fake['center_crop_rms'], 6),
                'real_center_energy_active_pct': round(100*real['center_crop_energy_active_fraction'], 2),
                'fake_center_energy_active_pct': round(100*fake['center_crop_energy_active_fraction'], 2),
                'envelope_corr_best_pm_200ms': corr,
                'estimated_envelope_lag_ms': None if lag is None else round(1000*lag, 1),
                'review_flag': (corr is None or corr < .50 or abs(lag or 0) > .08 or
                                min(real['center_crop_energy_active_fraction'], fake['center_crop_energy_active_fraction']) < .4),
            })
        except Exception as exc:
            errors.append({'pair_id':r['pair_id'], 'reason':str(exc)})
        if i % 50 == 0:
            print(f'{i}/300 pairs fully decoded and measured', flush=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    csvpath = REPORT / 'pair_audio_qa.csv'
    if output:
        with csvpath.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(output[0]))
            writer.writeheader(); writer.writerows(output)
    def distribution(field):
        vals = [r[field] for r in output if isinstance(r[field], (int,float)) and r[field] is not None]
        return {'min':round(float(np.min(vals)),3), 'median':round(float(np.median(vals)),3),
                'max':round(float(np.max(vals)),3)} if vals else None
    report = {
        'status': 'PASS' if len(output) == 300 and not errors and not missing and not extras else 'REVIEW',
        'manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        'manifest_pairs':len(rows), 'expected_audio_files':len(expected_files),
        'actual_wav_files':len(actual), 'missing_files': missing[:20],
        'unexpected_files':extras[:20], 'fully_decoded_pairs':len(output),
        'decode_errors':errors[:20],
        'codec_counts':dict(Counter(r['codec'] for r in output)),
        'unique_speakers':len(set(r['speaker_id'] for r in output)),
        'real_rms':distribution('real_rms'), 'fake_rms':distribution('fake_rms'),
        'real_center_energy_active_pct':distribution('real_center_energy_active_pct'),
        'fake_center_energy_active_pct':distribution('fake_center_energy_active_pct'),
        'duration_difference_ms':distribution('duration_difference_ms'),
        'envelope_correlation':distribution('envelope_corr_best_pm_200ms'),
        'estimated_lag_ms':distribution('estimated_envelope_lag_ms'),
        'pairs_flagged_for_manual_review':sum(bool(r['review_flag']) for r in output),
        'flagged_examples':[r['pair_id'] for r in output if r['review_flag']][:20],
        'notes': ['PASS confirms full decoding, required format and manifest-file correspondence; not phonetic alignment.',
                  'Envelope correlations and energy-activity fractions are HEURISTICS for prioritizing manual review, NOT pass/fail criteria.',
                  'No clipping repair, normalization, trimming, resampling, or audio writes performed.',
                  'Do not rerun prepare_codecfake_pairs.py --extract or overwrite the manifest.']
    }
    jsonpath = REPORT / 'pair_audio_qa_summary.json'
    jsonpath.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n=== CODECFAKE FULL PAIR QA ===')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f'\nPer-pair CSV: {csvpath}\nSummary JSON: {jsonpath}')

if __name__ == '__main__':
    main()
