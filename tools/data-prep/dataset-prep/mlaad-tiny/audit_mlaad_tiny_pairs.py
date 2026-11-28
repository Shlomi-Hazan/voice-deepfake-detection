#!/usr/bin/env python3
"""Full WAV decode / signal QA for a fixed MLAAD-tiny 395-pair selection.

Run from MLAAD-tiny root, where fake/, original/, mlaad_sample/ exist.
Read-only on audio and selection manifests. Writes only under mlaad_sample/qa/.
Python 3.11 standard library only.
"""
import argparse
import audioop
import csv
import hashlib
import json
import math
import sys
import wave
from collections import Counter
from pathlib import Path

EXPECTED_MANIFEST_SHA256 = '2a25810d787c36b83d933e95327e6ae5ceee1d5b4207d19f5f6cd9c04f06f8b5'
TARGET_SR = 16000
TARGET_FRAMES = TARGET_SR * 4
FRAME = TARGET_SR // 50  # 20 ms


def inspect_wav(path: Path):
    """Decode the complete PCM WAV and report full and central four-second signal metrics."""
    digest = hashlib.sha256()
    with path.open('rb') as f:
        # Hash original file, including its RIFF header and any extra chunks.
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    with wave.open(str(path), 'rb') as wf:
        sr, channels, width, frames = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
        encoding = wf.getcomptype()
        if (sr, channels, width, encoding) != (TARGET_SR, 1, 2, 'NONE'):
            raise ValueError(f'unexpected audio format: sr={sr}, channels={channels}, width={width}, compression={encoding}')
        if frames < TARGET_FRAMES:
            raise ValueError(f'too short: {frames} < {TARGET_FRAMES} samples')
        raw = wf.readframes(frames)
        if len(raw) != frames * width * channels:
            raise ValueError(f'incomplete decoded audio: expected {frames * width * channels} bytes, got {len(raw)}')
        if wf.readframes(1):
            raise ValueError('unexpected decoded samples after declared frame count')
    # This is uncompressed PCM. Decode validation means reading all audio samples
    # and checking format/length. Speech intelligibility is NOT established.
    start = (frames - TARGET_FRAMES) // 2
    cropped = raw[start * 2:(start + TARGET_FRAMES) * 2]
    rms = audioop.rms(cropped, 2) / 32768.0
    peak = audioop.max(cropped, 2) / 32768.0
    # Use a 20ms energy envelope as a REVIEW HEURISTIC, not VAD.
    frame_rms = [audioop.rms(cropped[i:i + FRAME * 2], 2) / 32768.0
                 for i in range(0, len(cropped), FRAME * 2)]
    relative_threshold = max(0.005, 0.15 * max(frame_rms, default=0))
    is_active = [x >= relative_threshold for x in frame_rms]
    active_pct = 100 * sum(is_active) / max(1, len(is_active))
    longest = run = 0
    for active in is_active:
        run = 0 if active else run + 1
        longest = max(longest, run)
    # audios may have peaks at +/-32768. Near-full threshold: >=32700.
    near_full = 0
    for j in range(0, len(cropped), 2):
        sample = int.from_bytes(cropped[j:j+2], 'little', signed=True)
        near_full += abs(sample) >= 32700
    return {
        'source_sha256': digest.hexdigest(),
        'duration_s': round(frames / sr, 8),
        'frames': frames,
        'crop_start_sample': start,
        'crop_end_sample_exclusive': start + TARGET_FRAMES,
        'crop_start_s': round(start / sr, 8),
        'crop_rms': round(rms, 8),
        'crop_peak': round(peak, 8),
        'crop_near_full_pct': round(100 * near_full / TARGET_FRAMES, 6),
        'crop_energy_active_pct': round(active_pct, 2),
        'crop_longest_low_energy_s': round(longest * FRAME / sr, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--dry-run', action='store_true', help='Validate and print; write no QA files')
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = root / 'mlaad_sample/pair_manifest.csv'
    summary_path = root / 'mlaad_sample/selection_summary.json'
    if not manifest.is_file() or not summary_path.is_file():
        parser.error('Missing selected manifest or selection summary')
    data = manifest.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    selected_summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if digest != EXPECTED_MANIFEST_SHA256 or selected_summary.get('manifest_sha256') != digest:
        raise SystemExit(f'Manifest mismatch! Computed {digest}; expected {EXPECTED_MANIFEST_SHA256}. Refusing QA.')
    with manifest.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 395 or len({r['pair_id'] for r in rows}) != 395:
        raise SystemExit('Expected 395 distinct pair IDs')
    if len({r['source_key'] for r in rows}) != 395:
        raise SystemExit('Non-unique source keys!')
    if Counter(r['language'] for r in rows) != {'en':320, 'de':75}:
        raise SystemExit('Language distribution changed')
    if len({(r['language'],r['generator']) for r in rows}) != 79:
        raise SystemExit('Group count changed')
    if any(n != 5 for n in Counter((r['language'],r['generator']) for r in rows).values()):
        raise SystemExit('Group quotas changed')

    checked = {}
    records = []
    errors = []
    for i, r in enumerate(rows, 1):
        entry = dict(pair_id=r['pair_id'], language=r['language'], generator=r['generator'],
                     source_key=r['source_key'], real_wav=r['real_wav'], fake_wav=r['fake_wav'])
        pair_issues = []
        for kind in ('real', 'fake'):
            rel = Path(r[f'{kind}_wav'])
            path = (root / rel).resolve()
            if not path.is_relative_to(root):
                errors.append(f'{r["pair_id"]} {kind}: path escapes dataset root')
                continue
            try:
                if path not in checked:
                    checked[path] = inspect_wav(path)
                props = checked[path]
                for k, v in props.items():
                    entry[f'{kind}_{k}'] = v
                if props['crop_energy_active_pct'] < 40:
                    pair_issues.append(f'{kind}_low_energy_activity')
                if props['crop_longest_low_energy_s'] >= 1.5:
                    pair_issues.append(f'{kind}_long_low_energy_run')
                if props['crop_near_full_pct'] >= 0.1:
                    pair_issues.append(f'{kind}_near_full_samples')
            except (ValueError, FileNotFoundError, wave.Error, OSError, EOFError) as e:
                errors.append(f'{r["pair_id"]} {kind}: {e}')
        if 'real_duration_s' in entry and 'fake_duration_s' in entry:
            entry['duration_difference_ms'] = round(1000 * abs(entry['real_duration_s'] - entry['fake_duration_s']), 3)
        entry['review_issues'] = ';'.join(pair_issues)
        records.append(entry)
        if i % 50 == 0 or i == len(rows):
            print(f'{i}/{len(rows)} pairs fully read')

    status = 'PASS_FULL_DECODE' if not errors else 'FAIL'
    all_rms = [r[f'{kind}_crop_rms'] for r in records for kind in ('real', 'fake') if f'{kind}_crop_rms' in r]
    issues = Counter(issue for r in records for issue in r['review_issues'].split(';') if issue)
    result = {
        'status': status,
        'source_manifest_sha256': digest,
        'pairs': len(rows),
        'expected_audio_files': 790,
        'unique_audio_paths_read': len(checked),
        'groups':79,
        'languages': {'de':75, 'en':320},
        'sample_rate':TARGET_SR,
        'channels':1,
        'source_sample_width_bytes':2,
        'target_crop_samples':TARGET_FRAMES,
        'decode_errors':errors[:30],
        'min_center_rms':min(all_rms, default=None),
        'max_center_near_full_pct':max((r[f'{kind}_crop_near_full_pct'] for r in records for kind in ('real','fake') if f'{kind}_crop_near_full_pct' in r), default=None),
        'flagged_pairs_for_review':sum(bool(r['review_issues']) for r in records),
        'review_issue_counts':dict(sorted(issues.items())),
        'flagged_pair_ids':[r['pair_id'] for r in records if r['review_issues']],
        'note':'PASS means complete PCM read and format/length checks, not proven speech quality or real/fake waveform alignment. No resampling, normalization, audio writing or crop performed. Every member will be cropped independently unless alignment is separately established.'
    }
    print('\n=== MLAAD-TINY FULL PAIR AUDIO QA ===')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit('QA FAIL: please review errors before continuing; no reports written')
    if args.dry_run:
        print('DRY RUN: no QA files written')
        return
    outdir = root / 'mlaad_sample/qa'
    outdir.mkdir(parents=True, exist_ok=True)
    csvpath = outdir / 'pair_audio_qa.csv'
    jsonpath = outdir / 'pair_audio_qa_summary.json'
    if csvpath.exists() or jsonpath.exists():
        raise SystemExit('Refusing to overwrite existing QA outputs; add --dry-run to rerun checks')
    fieldnames = list(records[0].keys())
    with csvpath.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)
    jsonpath.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('QA CSV:', csvpath)
    print('QA summary:', jsonpath)


if __name__ == '__main__':
    main()
