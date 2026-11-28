#!/usr/bin/env python3
"""Create immutable 4-second independent center crops from QA-approved MLAAD-tiny.
Run from MLAAD-tiny root. Standard library only (Python >=3.9).
Default: validation-only dry run. --write creates new files; never overwrites.
"""
import argparse
import csv
import hashlib
import json
import re
import wave
from collections import Counter
from pathlib import Path

EXPECTED_SELECTION_SHA = '2a25810d787c36b83d933e95327e6ae5ceee1d5b4207d19f5f6cd9c04f06f8b5'
RATE, FRAMES, WIDTH = 16000, 64000, 2


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('.'))
    ap.add_argument('--write', action='store_true', help='Create final WAVs and crop metadata after validation')
    args = ap.parse_args()
    root = args.root.resolve()
    base = root / 'mlaad_sample'
    selection = base / 'pair_manifest.csv'
    selection_summary = base / 'selection_summary.json'
    qa = base / 'qa/pair_audio_qa.csv'
    qa_summary = base / 'qa/pair_audio_qa_summary.json'
    for path in (selection, selection_summary, qa, qa_summary):
        if not path.is_file():
            ap.error(f'Missing required file: {path}')

    selection_sha = sha256(selection)
    selection_info = json.loads(selection_summary.read_text(encoding='utf-8'))
    qa_info = json.loads(qa_summary.read_text(encoding='utf-8'))
    if not (selection_sha == EXPECTED_SELECTION_SHA == selection_info.get('manifest_sha256')
            == qa_info.get('source_manifest_sha256')):
        raise SystemExit('Selection/QA manifest SHA-256 mismatch. No files written.')
    if qa_info.get('status') != 'PASS_FULL_DECODE' or qa_info.get('decode_errors'):
        raise SystemExit('Full source audio QA is not PASS. No files written.')

    selected, reviewed = load_csv(selection), load_csv(qa)
    if len(selected) != len(reviewed) or len(selected) != 395:
        raise SystemExit('Expected exactly 395 selected and 395 QA rows.')
    qa_by_id = {r['pair_id']: r for r in reviewed}
    if len(qa_by_id) != 395 or len({r['source_key'] for r in selected}) != 395:
        raise SystemExit('Duplicate QA IDs or selected sources.')
    if Counter(r['language'] for r in selected) != {'en': 320, 'de': 75}:
        raise SystemExit('Unexpected language distribution.')
    group_counts = Counter((r['language'], r['generator']) for r in selected)
    if len(group_counts) != 79 or set(group_counts.values()) != {5}:
        raise SystemExit('Generator/language quotas changed.')

    target = base / 'wav_4s_center_v1'
    crop_manifest = base / 'crop_manifest_4s_center_v1.csv'
    crop_summary = base / 'crop_summary_4s_center_v1.json'
    if target.exists() or crop_manifest.exists() or crop_summary.exists():
        raise SystemExit('Output already exists; refusing to overwrite. No files written.')

    # Preflight EVERYTHING before creating output directories or files.
    work = []
    for r in selected:
        pid = r['pair_id']
        if not re.fullmatch(r'ML_\d{4}', pid):
            raise SystemExit(f'Unsafe pair ID: {pid}')
        q = qa_by_id.get(pid)
        if q is None or any(r[k] != q[k] for k in ('pair_id','language','generator','source_key','real_wav','fake_wav')):
            raise SystemExit(f'Manifest/QA mismatch: {pid}')
        for kind in ('real', 'fake'):
            source = (root / r[f'{kind}_wav']).resolve()
            if not source.is_relative_to(root) or not source.is_file():
                raise SystemExit(f'Missing or unsafe source: {pid} {kind}')
            start = int(q[f'{kind}_crop_start_sample'])
            end = int(q[f'{kind}_crop_end_sample_exclusive'])
            if start < 0 or end - start != FRAMES:
                raise SystemExit(f'Bad crop boundaries: {pid} {kind}')
            with wave.open(str(source), 'rb') as wf:
                fmt = (wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getcomptype())
                total = wf.getnframes()
            if fmt != (RATE, 1, WIDTH, 'NONE') or end > total:
                raise SystemExit(f'Bad WAV header/bounds: {pid} {kind}')
            if start != (total - FRAMES) // 2 or total != int(q[f'{kind}_frames']):
                raise SystemExit(f'QA/sample count mismatch: {pid} {kind}')
            actual_sha = sha256(source)
            if actual_sha != q[f'{kind}_source_sha256']:
                raise SystemExit(f'SOURCE SHA-256 MISMATCH: {pid} {kind}')
            rel_out = f'mlaad_sample/wav_4s_center_v1/{pid}_{kind}.wav'
            work.append((r, q, kind, source, start, rel_out, actual_sha))

    print('=== MLAAD-TINY 4-SECOND CROP PRECHECK ===')
    print('Selection SHA-256:', selection_sha)
    print('QA status:', qa_info['status'])
    print('Pairs:', len(selected), '| Files:', len(work), '| Groups:', len(group_counts))
    print('Languages:', dict(Counter(r['language'] for r in selected)))
    print('Flagged pairs retained:', sum(bool(q['review_issues']) for q in reviewed))
    print('Method: independent center crop; 64000 samples; 16kHz; mono; PCM16')
    if not args.write:
        print('DRY RUN: validated files and hashes; no files written. Use --write to crop.')
        return

    target.mkdir(parents=True, exist_ok=False)
    output_records = []
    for i, (r, q, kind, source, start, rel_out, source_sha) in enumerate(work, 1):
        with wave.open(str(source), 'rb') as wf:
            wf.setpos(start)
            raw = wf.readframes(FRAMES)
        if len(raw) != FRAMES * WIDTH:
            raise SystemExit(f'Short PCM read after precheck: {r["pair_id"]} {kind}')
        destination = root / rel_out
        with destination.open('xb') as output_file:
            with wave.open(output_file, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(WIDTH)
                wf.setframerate(RATE)
                wf.writeframes(raw)
        with wave.open(str(destination), 'rb') as wf:
            if (wf.getnframes(), wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) != (FRAMES, RATE, 1, 2):
                raise SystemExit(f'Invalid written output: {destination}')
        output_records.append({
            'pair_id': r['pair_id'], 'label': 'bonafide' if kind == 'real' else 'spoof',
            'language': r['language'], 'generator': r['generator'], 'source_key': r['source_key'],
            'source_wav': r[f'{kind}_wav'], 'source_sha256': source_sha,
            'crop_wav': rel_out, 'crop_sha256': sha256(destination),
            'crop_start_sample': start, 'crop_end_sample_exclusive': start + FRAMES,
            'crop_start_s': f'{start / RATE:.8f}', 'crop_frames': FRAMES,
            'crop_sr': RATE, 'crop_channels': 1, 'crop_bit_depth': 16,
            'qa_review_issues': q['review_issues'],
            'manual_listening_review': 'passed_priority_subset' if r['pair_id'] in {
                'ML_0030','ML_0063','ML_0091','ML_0021','ML_0110','ML_0151','ML_0154','ML_0023'
            } else 'not_individually_reviewed',
        })
        if i % 100 == 0 or i == len(work):
            print(f'{i}/{len(work)} crops created and checked', flush=True)

    fields = list(output_records[0])
    with crop_manifest.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(output_records)
    summary = {
        'status': 'PASS_CROPS_CREATED', 'pairs': 395, 'wavs': len(output_records),
        'real': 395, 'fake': 395, 'sample_rate': RATE, 'channels': 1,
        'bit_depth': 16, 'frames_per_wav': FRAMES,
        'crop_method': 'independent_center',
        'selection_manifest_sha256': selection_sha,
        'qa_csv_sha256': sha256(qa),
        'crop_manifest_sha256': sha256(crop_manifest),
        'manual_review_scope': '8 selected flagged pairs listened to by project researcher; remaining 45 flagged pairs retained for EDA',
        'note': 'Source-paired metadata does not imply time-aligned speech. Crops are independent.',
    }
    with crop_summary.open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print('\n=== RESULT ===')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print('Crop manifest:', crop_manifest)
    print('Crop summary:', crop_summary)


if __name__ == '__main__':
    main()
