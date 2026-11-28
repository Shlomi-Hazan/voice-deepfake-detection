#!/usr/bin/env python3
"""Produce a reproducible four-second ASVspoof5 subset from the repaired 600 FLACs.

Run in the ASVspoof5 directory:
    python3 convert_asvspoof5_4s.py --dry-run
    python3 convert_asvspoof5_4s.py

Never touches source FLACs or original manifests. Requires numpy, soundfile.
Crop policy v1: centered 64,000-sample segment; no resampling, VAD,
normalization, denoising, random selection, or padding. All classes identical.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

SR = 16000
N = 64000
SOURCE = Path('asvspoof5_sample')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dry-run', action='store_true', help='Validate and report, without writing WAV files')
    args = ap.parse_args()
    manifest = SOURCE / 'selection_manifest_final.csv'
    flac_dir = SOURCE / 'flac'
    wav_dir = SOURCE / 'wav_4s_center_v1'
    report = SOURCE / 'crop_manifest_4s_center_v1.csv'
    summary = SOURCE / 'crop_summary_4s_center_v1.json'

    if not manifest.is_file():
        sys.exit(f'Missing repaired manifest: {manifest}')
    with manifest.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    if 'audio_id' not in fieldnames or 'label' not in fieldnames:
        sys.exit(f'Unexpected manifest columns: {fieldnames}')
    ids = [r['audio_id'] for r in rows]
    if len(rows) != 600 or len(set(ids)) != 600:
        sys.exit('Expected exactly 600 distinct IDs in final manifest')
    if collections.Counter(r['label'] for r in rows) != {'bonafide': 300, 'spoof': 300}:
        sys.exit('Unexpected class distribution')
    actual = {p.stem for p in flac_dir.glob('*.flac')}
    if actual != set(ids):
        sys.exit(f'Source FLAC / manifest mismatch: missing={len(set(ids)-actual)}, extra={len(actual-set(ids))}')
    if not args.dry_run and (wav_dir.exists() or report.exists() or summary.exists()):
        sys.exit('Output exists. Refusing to overwrite. Use --dry-run to inspect.')

    if not args.dry_run:
        wav_dir.mkdir(parents=True, exist_ok=False)

    output = []
    for index, row in enumerate(rows, 1):
        ident = row['audio_id']
        src = flac_dir / f'{ident}.flac'
        audio, sr = sf.read(src, dtype='float64', always_2d=False)
        if audio.ndim != 1 or sr != SR or len(audio) < N:
            sys.exit(f'Invalid source: {src}, shape={audio.shape}, sr={sr}')
        if not np.isfinite(audio).all():
            sys.exit(f'Non-finite audio in {src}')
        start = (len(audio) - N) // 2
        segment = audio[start:start + N]
        if len(segment) != N:
            sys.exit(f'Bad crop for {ident}')
        rms = float(np.sqrt(np.mean(segment * segment)))
        peak = float(np.max(np.abs(segment)))
        near_full_fraction = float(np.mean(np.abs(segment) >= 0.999))
        dst = wav_dir / f'{ident}.wav'
        if not args.dry_run:
            # Standard signed 16-bit PCM for reproducible downstream ingest.
            sf.write(dst, segment, SR, subtype='PCM_16', format='WAV')
            info = sf.info(dst)
            if info.frames != N or info.samplerate != SR or info.channels != 1 or info.subtype != 'PCM_16':
                sys.exit(f'Output QA failed: {dst}')
        output.append({**row,
            'source_file': src.as_posix(),
            'processed_file': dst.as_posix(),
            'source_frames': len(audio),
            'source_duration_sec': f'{len(audio)/SR:.6f}',
            'crop_start_sample': start,
            'crop_end_sample_exclusive': start + N,
            'crop_start_sec': f'{start/SR:.6f}',
            'crop_end_sec': f'{(start+N)/SR:.6f}',
            'crop_policy': 'center_4s_v1',
            'processed_rms': f'{rms:.8f}',
            'processed_peak': f'{peak:.8f}',
            'processed_near_full_fraction': f'{near_full_fraction:.8f}',
        })
        if index % 100 == 0:
            print(f'{index}/600 validated' if args.dry_run else f'{index}/600 written', flush=True)

    details = {
        'status': 'dry_run' if args.dry_run else 'complete',
        'source_manifest_sha256': sha256(manifest),
        'crop_policy': 'center_4s_v1',
        'sample_rate': SR,
        'samples_per_file': N,
        'num_files': len(output),
        'labels': dict(collections.Counter(r['label'] for r in output)),
        'no_resampling_or_normalization': True,
        'max_crop_near_full_fraction': max(float(r['processed_near_full_fraction']) for r in output),
        'rms_min': min(float(r['processed_rms']) for r in output),
        'rms_median': float(np.median([float(r['processed_rms']) for r in output])),
        'rms_max': max(float(r['processed_rms']) for r in output),
    }
    if not args.dry_run:
        fields = list(output[0].keys())
        with report.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(output)
        summary.write_text(json.dumps(details, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('=== FOUR-SECOND CROPPING QA ===')
    print(json.dumps(details, indent=2))
    if not args.dry_run:
        print(f'WAV directory: {wav_dir}\nCrop manifest: {report}\nSummary: {summary}')
    else:
        print('DRY RUN: no files modified.')

if __name__ == '__main__':
    main()
