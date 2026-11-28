#!/usr/bin/env python3
"""Full-decode, read-only-by-default QA for the selected PhonemeDF sample.

Run from the PhonemeDF directory. Use --save after reviewing stdout.
No audio is modified, and nothing is discarded automatically.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
import wave
from array import array
from collections import Counter
from pathlib import Path

EXPECTED_MANIFEST_SHA256 = '58947bd9afb103070044a25e75cbc41f0f4c5f207fb4c3034ab9fa0b77d654ac'
COLS = [
    ('real', 'real_path'),
    ('MeloTTS', 'MeloTTS_path'),
    ('XTTSv2', 'XTTSv2_path'),
    ('ChatterboxVC', 'ChatterboxVC_path'),
    ('StarGANVC', 'StarGANVC_path'),
]
SR = 16000
CROP = 64000
WIN = 320   # 20 ms
ENERGY_THRESHOLD = 0.01  # fixed amplitude threshold, heuristic only


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pcm_metrics(blob):
    vals = array('h')
    vals.frombytes(blob)
    if sys.byteorder != 'little':
        vals.byteswap()
    if len(vals) != CROP:
        raise ValueError(f'Center crop has {len(vals)} samples, expected {CROP}')
    sq = sum(x * x for x in vals)
    peak = max(abs(x) for x in vals)
    near_full = sum(abs(x) >= 32700 for x in vals)
    window_rms = []
    for i in range(0, CROP, WIN):
        piece = vals[i:i + WIN]
        window_rms.append(math.sqrt(sum(v*v for v in piece) / len(piece)) / 32768)
    active = [v >= ENERGY_THRESHOLD for v in window_rms]
    longest, current = 0, 0
    for is_active in active:
        current = 0 if is_active else current + 1
        longest = max(longest, current)
    return {
        'center_rms': round(math.sqrt(sq / CROP) / 32768, 8),
        'center_peak': round(peak / 32768, 8),
        'center_near_full_pct': round(100 * near_full / CROP, 5),
        'center_energy_active_pct': round(100 * sum(active) / len(active), 2),
        'center_longest_low_energy_s': round(longest * WIN / SR, 3),
    }


def inspect_audio(path):
    file_hash = sha256(path)
    with wave.open(str(path), 'rb') as wav:
        if wav.getcomptype() != 'NONE':
            raise ValueError(f'Compressed WAV: {wav.getcomptype()}')
        sr, nch, width, frames = (wav.getframerate(), wav.getnchannels(),
                                  wav.getsampwidth(), wav.getnframes())
        if (sr, nch, width) != (SR, 1, 2):
            raise ValueError(f'Unexpected WAV format: sr={sr}, channels={nch}, width={width}')
        if frames < CROP:
            raise ValueError(f'Only {frames} frames (< {CROP})')
        # Read and verify the entire decoded PCM stream.
        decoded = 0
        while True:
            chunk = wav.readframes(65536)
            if not chunk:
                break
            if len(chunk) % (nch * width):
                raise ValueError('Incomplete decoded PCM frame')
            decoded += len(chunk) // (nch * width)
        if decoded != frames:
            raise ValueError(f'Incomplete decoded stream: {decoded}/{frames} frames')
        start = (frames - CROP) // 2
        wav.rewind()
        wav.setpos(start)
        center_blob = wav.readframes(CROP)
    if len(center_blob) != CROP * 2:
        raise ValueError('Center crop cannot be read in full')
    return {
        'source_sha256': file_hash,
        'sample_rate': sr, 'channels': nch, 'sample_width_bytes': width,
        'frames': frames, 'duration_s': round(frames/sr, 6),
        'crop_start_sample': start, 'crop_end_sample_exclusive': start+CROP,
        'crop_start_s': round(start/sr, 6),
        **pcm_metrics(center_blob),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', action='store_true', help='Save QA CSV and JSON (never modify audio).')
    args = parser.parse_args()
    base = Path('phonemedf_sample/raw')
    manifest = base/'metadata/selection_manifest.csv'
    audio_base = base/'audio'
    if not manifest.is_file():
        parser.error(f'Manifest missing: {manifest}. Run from PhonemeDF directory.')
    actual_hash = sha256(manifest)
    if actual_hash != EXPECTED_MANIFEST_SHA256:
        parser.error(f'Manifest SHA-256 mismatch: {actual_hash}')
    with manifest.open(newline='', encoding='utf-8-sig') as f:
        selection = list(csv.DictReader(f))
    if len(selection) != 200:
        parser.error(f'Expected 200 sources, found {len(selection)}')
    if len({r['source_id'] for r in selection}) != 200:
        parser.error('Source IDs are not unique')
    if len({r['sample_id'] for r in selection}) != 200:
        parser.error('Sample IDs are not unique')
    files = []
    for row in selection:
        if row['source_id'].split('-')[0] != row['speaker_id']:
            parser.error(f"Speaker mismatch for {row['source_id']}")
        for label, col in COLS:
            rel = Path(row[col])
            if rel.is_absolute() or '..' in rel.parts or rel.suffix.lower() != '.wav':
                parser.error(f'Unsafe or incorrect audio path: {rel}')
            if rel.stem != row['source_id']:
                parser.error(f"Audio source key mismatch: {row['sample_id']}, {col}")
            files.append((row, label, rel, audio_base/rel))
    if len({str(path) for _,_,_,path in files}) != 1000:
        parser.error('Expected 1000 unique source audio paths')
    print('=== PHONEMEDF FULL AUDIO QA ===', flush=True)
    print('Manifest SHA-256:', actual_hash, flush=True)
    print('Sources: 200 | WAVs: 1000 | Systems: 4 | Speakers:',
          len({r['speaker_id'] for r in selection}), flush=True)
    report = []
    errors = []
    flagged = set()
    issue_counts = Counter()
    source_counts = Counter()
    for i, (row, label, rel, path) in enumerate(files, 1):
        try:
            if not path.is_file():
                raise FileNotFoundError(str(path))
            info = inspect_audio(path)
            issues = []
            if info['center_energy_active_pct'] < 40:
                issues.append('low_energy_activity')
            if info['center_longest_low_energy_s'] >= 1:
                issues.append('long_low_energy_run')
            if info['center_rms'] < 0.01:
                issues.append('low_center_rms')
            if info['center_near_full_pct'] > 1 or info['center_peak'] >= 0.999:
                issues.append('near_full_scale')
            for issue in issues:
                issue_counts[f'{label}:{issue}'] += 1
            if issues:
                flagged.add(row['sample_id'])
            report.append({
                'sample_id': row['sample_id'], 'source_id': row['source_id'],
                'speaker_id': row['speaker_id'], 'label': 'bonafide' if label == 'real' else 'spoof',
                'system': label, 'audio_path': 'audio/' + rel.as_posix(),
                **info, 'review_issues': ';'.join(issues),
            })
            source_counts[label] += 1
        except Exception as exc:
            errors.append({'sample_id': row['sample_id'], 'system': label,
                           'audio_path': str(path), 'error': str(exc)})
        if i % 100 == 0:
            print(f'{i}/1000 audio files fully decoded and checked', flush=True)
    status = 'PASS_FULL_DECODE' if not errors and len(report) == 1000 else 'FAIL_AUDIO_QA'
    summary = {
        'status': status, 'selection_manifest_sha256': actual_hash,
        'sources': 200, 'expected_audio_files': 1000, 'audio_files_checked': len(report),
        'system_counts': dict(sorted(source_counts.items())),
        'sample_rate': SR, 'channels': 1, 'sample_width_bytes': 2,
        'target_crop_samples': CROP, 'crop_method_proposed': 'independent_center',
        'flagged_sources_for_review': len(flagged),
        'flagged_sample_ids': sorted(flagged),
        'review_issue_counts': dict(sorted(issue_counts.items())),
        'decode_errors': errors,
        'note': 'Energy flags are heuristics, not speech detection. No waveform alignment proven. No cropping or audio modification performed.',
    }
    print('\n=== RESULT ===')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.save:
        if errors:
            print('\nNot saving QA while errors remain. Inspect failures first.')
            raise SystemExit(1)
        out_dir = Path('phonemedf_sample/qa')
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_file = out_dir/'audio_qa_v1.csv'
        json_file = out_dir/'audio_qa_summary_v1.json'
        if csv_file.exists() or json_file.exists():
            parser.error('QA output already exists; refusing to overwrite.')
        with csv_file.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)
        json_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        print('\nSaved:', csv_file)
        print('Saved:', json_file)
        print('QA CSV SHA-256:', sha256(csv_file))
    else:
        print('\nREAD-ONLY RUN: no files written. Use --save after reviewing.')
    if errors:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
