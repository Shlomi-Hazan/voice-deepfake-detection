#!/usr/bin/env python3
"""Reproducible 4-second independent-center crops for the selected PhonemeDF sample.

Run from the local PhonemeDF directory:
    python3 crop_phonemedf_4s.py          # preflight (read only)
    python3 crop_phonemedf_4s.py --write  # create the 1000 crops and manifest

Requires only the Python standard library. Never overwrites preexisting outputs.
Manual review concerns are retained, not silently discarded or corrected.
"""
import argparse
import csv
import hashlib
import json
import wave
from collections import Counter
from pathlib import Path

SELECTION_SHA = '58947bd9afb103070044a25e75cbc41f0f4c5f207fb4c3034ab9fa0b77d654ac'
QA_SHA = '4fde0a9d89137d63d57b543ef108ff47dc2eb6614dc552402c4a81f7a05a3765'
SR, FRAMES, WIDTH, CHANNELS = 16000, 64000, 2, 1
SYSTEM_ORDER = ('real', 'MeloTTS', 'XTTSv2', 'ChatterboxVC', 'StarGANVC')
REVIEWED_EXCESS_SILENCE = {
    ('PD_0166', 'ChatterboxVC'),
    ('PD_0060', 'StarGANVC'),
    ('PD_0083', 'StarGANVC'),
}


def sha256(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(p):
    with p.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def inspected_source(p):
    with wave.open(str(p), 'rb') as w:
        if w.getcomptype() != 'NONE':
            raise ValueError(f'Compressed WAV not supported: {p}')
        sr, channels, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        if (sr, channels, width) != (SR, CHANNELS, WIDTH) or frames < FRAMES:
            raise ValueError(f'Format or duration changed: {p} | {sr}, {channels}, {width}, {frames}')
        start = (frames - FRAMES) // 2
    return frames, start


def crop_one(source, dest, start):
    with wave.open(str(source), 'rb') as r:
        r.setpos(start)
        data = r.readframes(FRAMES)
    if len(data) != FRAMES * WIDTH:
        raise RuntimeError(f'Unexpected incomplete crop: {source}')
    with dest.open('xb') as output_file:
        with wave.open(output_file, 'wb') as w:
            w.setnchannels(CHANNELS)
            w.setsampwidth(WIDTH)
            w.setframerate(SR)
            w.writeframes(data)
    with wave.open(str(dest), 'rb') as check:
        if (check.getframerate(), check.getnchannels(), check.getsampwidth(), check.getnframes()) != (SR, CHANNELS, WIDTH, FRAMES):
            raise RuntimeError(f'Invalid output WAV: {dest}')
        check_data = check.readframes(FRAMES)
        if check_data != data:
            raise RuntimeError(f'Output PCM differs from original crop: {dest}')
    return sha256(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write', action='store_true', help='Write verified crops and audit outputs')
    args = ap.parse_args()

    base = Path('phonemedf_sample')
    selection_file = base/'raw/metadata/selection_manifest.csv'
    qa_file = base/'qa/audio_qa_v1.csv'
    qa_summary_file = base/'qa/audio_qa_summary_v1.json'
    for p in (selection_file, qa_file, qa_summary_file):
        if not p.is_file():
            ap.error(f'Required file missing: {p} (run from PhonemeDF directory)')
    if sha256(selection_file) != SELECTION_SHA:
        ap.error('Selection manifest SHA-256 mismatch')
    if sha256(qa_file) != QA_SHA:
        ap.error('QA CSV SHA-256 mismatch')
    qa_summary = json.loads(qa_summary_file.read_text(encoding='utf-8'))
    if qa_summary.get('status') != 'PASS_FULL_DECODE' or qa_summary.get('selection_manifest_sha256') != SELECTION_SHA:
        ap.error('QA summary status or selection hash invalid')

    selection = read_csv(selection_file)
    qa_rows = read_csv(qa_file)
    if len(selection) != 200 or len(qa_rows) != 1000:
        ap.error('Unexpected manifest or QA row count')
    if len({r['sample_id'] for r in selection}) != 200 or len({r['source_id'] for r in selection}) != 200:
        ap.error('Duplicate sample IDs or source IDs')
    qa_map = {(r['sample_id'], r['system']): r for r in qa_rows}
    if len(qa_map) != 1000:
        ap.error('QA rows contain duplicate IDs')

    items = []
    seen_paths = set()
    seen_dest = set()
    for rec in selection:
        sid, source_id, speaker_id = rec['sample_id'], rec['source_id'], rec['speaker_id']
        if source_id.split('-')[0] != speaker_id:
            ap.error(f'Speaker/source mismatch: {sid}')
        for system in SYSTEM_ORDER:
            q = qa_map.get((sid, system))
            if q is None or q['source_id'] != source_id or q['speaker_id'] != speaker_id:
                ap.error(f'QA entry missing/mismatched: {sid} / {system}')
            from_selection = Path(rec['real_path' if system == 'real' else system + '_path'])
            from_qa = Path(q['audio_path'])
            if from_selection.is_absolute() or '..' in from_selection.parts or from_qa != Path('audio') / from_selection:
                ap.error(f'Unsafe or mismatched paths: {sid} / {system}')
            source = base/'raw'/from_qa
            if not source.is_file():
                ap.error(f'Missing audio: {source}')
            frames, start = inspected_source(source)
            if (frames != int(q['frames']) or start != int(q['crop_start_sample']) or
                    start + FRAMES != int(q['crop_end_sample_exclusive'])):
                ap.error(f'QA crop position mismatch: {sid} / {system}')
            if sha256(source) != q['source_sha256']:
                ap.error(f'Source SHA mismatch: {sid} / {system}')
            # Name separates source and system, and avoids accidental case/path conflicts.
            filename = f'{sid}_{system}.wav'
            if str(source) in seen_paths or filename in seen_dest:
                ap.error('Duplicate source or target path')
            seen_paths.add(str(source))
            seen_dest.add(filename)
            items.append((sid, source_id, speaker_id, system, source, start, frames, filename, q))
    if len(items) != 1000:
        ap.error('Expected 1000 unique audio files')

    dest_dir = base/'wav_4s_center_v1'
    manifest = base/'crop_manifest_4s_center_v1.csv'
    summary_file = base/'crop_summary_4s_center_v1.json'
    print('=== PHONEMEDF 4-SECOND CROP PRECHECK ===')
    print('Selection SHA-256:', SELECTION_SHA)
    print('QA CSV SHA-256:', QA_SHA)
    print('QA status:', qa_summary['status'])
    print('Sources: 200 | Files: 1000 | Speakers:', len({r['speaker_id'] for r in selection}))
    print('Systems:', dict(Counter(it[3] for it in items)))
    print('Crop: independent center, 64000 samples, 16kHz, mono, PCM16')
    print('QA flagged sources retained:', qa_summary.get('flagged_sources_for_review'))
    print('Three manually flagged excerpts retained (no selective recropping).')
    if not args.write:
        print('DRY RUN: all 1000 original files and SHA-256 verified; no files written.')
        return

    if manifest.exists() or summary_file.exists() or dest_dir.exists():
        ap.error('Output already exists; refusing to overwrite. Inspect existing outputs before rerunning.')
    dest_dir.mkdir(parents=True, exist_ok=False)
    results = []
    for i, (sid, source_id, speaker_id, system, source, start, frames, filename, q) in enumerate(items, 1):
        dest = dest_dir/filename
        digest = crop_one(source, dest, start)
        results.append({
            'sample_id': sid,
            'source_id': source_id,
            'speaker_id': speaker_id,
            'label': 'bonafide' if system == 'real' else 'spoof',
            'system': system,
            'source_wav': source.as_posix(),
            'crop_wav': dest.as_posix(),
            'source_sha256': q['source_sha256'],
            'crop_sha256': digest,
            'source_frames': frames,
            'crop_start_sample': start,
            'crop_end_sample_exclusive': start + FRAMES,
            'crop_start_s': f'{start/SR:.6f}',
            'crop_frames': FRAMES,
            'crop_duration_s': '4.000000',
            'crop_method': 'independent_center',
            'qa_review_issues': q['review_issues'],
            'manual_excess_silence': str((sid, system) in REVIEWED_EXCESS_SILENCE).lower(),
            'manual_listen_status': ('excess_silence_in_center' if (sid, system) in REVIEWED_EXCESS_SILENCE
                                     else 'not_individually_confirmed'),
        })
        if i % 100 == 0:
            print(f'{i}/1000 crops created and verified', flush=True)
    with manifest.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary = {
        'status': 'PASS_CROPS_CREATED', 'sources': 200, 'audio_files': 1000,
        'real': 200, 'fake': 800, 'speakers': len({r['speaker_id'] for r in selection}),
        'systems': dict(sorted(Counter(it[3] for it in items).items())),
        'sample_rate': SR, 'channels': CHANNELS, 'bit_depth': 16,
        'frames_per_wav': FRAMES, 'crop_method': 'independent_center',
        'selection_manifest_sha256': SELECTION_SHA, 'qa_csv_sha256': QA_SHA,
        'crop_manifest_sha256': sha256(manifest),
        'flagged_sources_retained': qa_summary.get('flagged_sources_for_review'),
        'manual_excess_silence_center_crop': sorted(f'{sid}:{system}' for sid, system in REVIEWED_EXCESS_SILENCE),
        'manual_review_note': '15 priority samples were listened to; 3 had excessive silence in the center. Alternative windows sounded good but are not used in this unbiased fixed-center version.',
        'warning': 'All five audio versions share a source ID but are NOT necessarily waveform-aligned. Silence/energy artifacts remain available for EDA and sensitivity tests. Phoneme alignments were not downloaded.',
    }
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print('\n=== RESULT ===')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print('Crop manifest:', manifest)
    print('Crop summary:', summary_file)


if __name__ == '__main__':
    main()
