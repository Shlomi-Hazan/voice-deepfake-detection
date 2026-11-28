#!/usr/bin/env python3
"""Reproducible 4-second center cropping for the selected M-AILABS sample.

Usage, from the M-AILABS folder:
  python3 convert_mailabs_4s.py --dry-run
  python3 convert_mailabs_4s.py

Requires numpy and soundfile. Does not modify any original WAV, selection manifest,
or existing QA report. Refuses to overwrite crop outputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path('mailabs_sample')
MANIFEST = ROOT / 'selection_manifest.csv'
QA_CSV = ROOT / 'qa' / 'audio_qa.csv'
QA_SUMMARY = ROOT / 'qa' / 'audio_qa_summary.json'
SOURCE = ROOT / 'wav_original'
DEST = ROOT / 'wav_4s_center_v1'
CROP_CSV = ROOT / 'crop_manifest_4s_center_v1.csv'
CROP_SUMMARY = ROOT / 'crop_summary_4s_center_v1.json'
SR = 16000
N = SR * 4
FIELDS = ['sample_id', 'label', 'locale', 'speaker', 'book', 'source_file',
          'source_wav', 'crop_wav', 'source_frames', 'crop_start_sample',
          'crop_end_sample_exclusive', 'crop_start_s', 'crop_end_s',
          'crop_frames', 'crop_rms', 'crop_peak', 'crop_near_full_fraction',
          'qa_issue', 'source_sha256']


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    if not path.is_file():
        raise RuntimeError(f'Missing required file: {path}')
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def main(dry_run):
    records = read_csv(MANIFEST)
    qa_rows = read_csv(QA_CSV)
    if len(records) != 320 or len({r['sample_id'] for r in records}) != 320:
        raise RuntimeError('Selection manifest must contain 320 unique sample IDs')
    qa = {r['sample_id']: r for r in qa_rows}
    if len(qa) != 320 or set(qa) != {r['sample_id'] for r in records}:
        raise RuntimeError('QA does not correspond to all 320 selected files')
    if not QA_SUMMARY.is_file():
        raise RuntimeError(f'Missing QA summary: {QA_SUMMARY}')
    qa_summary = json.loads(QA_SUMMARY.read_text(encoding='utf-8'))
    selection_hash = sha256(MANIFEST)
    if qa_summary.get('status') != 'PASS_FULL_DECODE' or qa_summary.get('source_manifest_sha256') != selection_hash:
        raise RuntimeError('QA summary is not PASS or selection manifest checksum differs')
    if {p.name for p in SOURCE.glob('*.wav')} != {r['sample_id']+'.wav' for r in records}:
        raise RuntimeError('Source WAV directory does not exactly match selection manifest')
    if DEST.exists() or CROP_CSV.exists() or CROP_SUMMARY.exists():
        raise RuntimeError('Crop outputs already exist; refusing to overwrite')

    results = []
    # Dry run performs all checks and computes crop statistics, but writes nothing.
    # Actual run performs the same validation before writing each crop.
    if not dry_run:
        DEST.mkdir(parents=True, exist_ok=False)
    try:
        for i, r in enumerate(records, 1):
            sid = r['sample_id']
            p = SOURCE / f'{sid}.wav'
            info = sf.info(p)
            if info.samplerate != SR or info.channels != 1 or info.frames < N:
                raise RuntimeError(f'Invalid source audio format: {p}')
            if info.frames != int(r['source_frames']):
                raise RuntimeError(f'Source frame count differs from selection manifest: {p}')
            x, sr = sf.read(p, dtype='float32', always_2d=False)
            if sr != SR or x.ndim != 1 or len(x) != info.frames or not np.isfinite(x).all():
                raise RuntimeError(f'Full decode failed or nonfinite samples: {p}')
            source_hash = sha256(p)
            if qa[sid]['source_sha256'] != source_hash:
                raise RuntimeError(f'Source WAV differs from QA checksum: {p}')
            start = (len(x)-N)//2
            end = start+N
            y = x[start:end]
            if len(y) != N:
                raise RuntimeError(f'Invalid crop length for {sid}')
            if abs(start/SR-float(qa[sid]['center_start_s'])) > (1/SR + 0.000001):
                raise RuntimeError(f'Center start differs from QA: {sid}')
            out = DEST / f'{sid}.wav'
            if not dry_run:
                sf.write(out, y, SR, subtype='PCM_16', format='WAV')
                result_info = sf.info(out)
                if (result_info.samplerate != SR or result_info.channels != 1
                    or result_info.frames != N or result_info.subtype != 'PCM_16'):
                    raise RuntimeError(f'Written WAV verification failed: {out}')
            results.append({
                'sample_id': sid, 'label': r['label'], 'locale': r['locale'],
                'speaker': r['speaker'], 'book': r['book'], 'source_file': r['source_file'],
                'source_wav': str(p), 'crop_wav': str(out), 'source_frames': len(x),
                'crop_start_sample': start, 'crop_end_sample_exclusive': end,
                'crop_start_s': f'{start/SR:.6f}', 'crop_end_s': f'{end/SR:.6f}',
                'crop_frames': N,
                'crop_rms': f'{float(np.sqrt(np.mean(y.astype(np.float64)**2))):.8f}',
                'crop_peak': f'{float(np.max(np.abs(y))):.8f}',
                'crop_near_full_fraction': f'{float(np.mean(np.abs(y)>=0.999)):.9f}',
                'qa_issue': qa[sid]['issue'], 'source_sha256': source_hash,
            })
            if i % 40 == 0:
                print(f'{i}/320 files {"validated" if dry_run else "written"}', flush=True)
        summary = {
            'status': 'dry_run' if dry_run else 'complete',
            'source_manifest_sha256': selection_hash,
            'crop_policy': 'center_4s_v1',
            'files': len(results),
            'labels': dict(Counter(r['label'] for r in results)),
            'speakers': dict(Counter(r['speaker'] for r in results)),
            'books': len({(r['speaker'], r['book']) for r in results}),
            'sample_rate': SR,
            'channels': 1,
            'output_subtype': 'PCM_16',
            'samples_per_file': N,
            'min_crop_rms': min(float(r['crop_rms']) for r in results),
            'max_crop_near_full_fraction': max(float(r['crop_near_full_fraction']) for r in results),
            'qa_flagged_retained': sum(bool(r['qa_issue']) for r in results),
            'note': 'QA flags retained for future EDA; speech reviewed by user for five priority clips. No normalization, resampling, denoising or VAD.',
        }
        if not dry_run:
            with CROP_CSV.open('x', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(results)
            CROP_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        print('\n=== M-AILABS 4-SECOND CENTER CROP ===')
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if dry_run:
            print('\nDRY RUN: no files written.')
        else:
            print(f'\nWAV directory: {DEST}\nCrop manifest: {CROP_CSV}\nSummary: {CROP_SUMMARY}')
    except Exception:
        # Keep partial outputs visible for diagnosis; never remove or overwrite originals.
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Validate all 320 inputs and crop windows without writing')
    args = parser.parse_args()
    try:
        main(args.dry_run)
    except Exception as exc:
        raise SystemExit(f'ERROR: {exc}')
