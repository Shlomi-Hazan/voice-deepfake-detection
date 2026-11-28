#!/usr/bin/env python3
"""Integrate five already-prepared 4-second voice anti-spoofing datasets.

Read-only by default. Use --write to create Recordings/_integration/ manifests.
Standard library only; no modification of existing audio or manifests.
"""

import argparse
import os
import csv
import hashlib
import json
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

DATASETS = {
    'ASVspoof5': ('ASVspoof5', 'asvspoof5_sample/crop_manifest_4s_center_v1.csv', 600),
    'CodecFake': ('CodecFake', 'codecfake_sample/crop_manifest_4s_paired_center_v1.csv', 600),
    'M-AILABS': ('M-AILABS', 'mailabs_sample/crop_manifest_4s_center_v1.csv', 320),
    'MLAAD-tiny': ('MLAAD-tiny', 'mlaad_sample/crop_manifest_4s_center_v1.csv', 790),
    'PhonemeDF': ('PhonemeDF', 'phonemedf_sample/crop_manifest_4s_center_v1.csv', 1000),
}
FIELDNAMES = [
    'uid', 'dataset', 'label', 'label_binary', 'audio_path', 'audio_sha256',
    'sample_id', 'source_group_id', 'speaker_group_id', 'speaker_id',
    'generator_or_attack', 'language', 'pair_id', 'source_id',
    'crop_policy', 'qa_flags', 'manual_excess_silence', 'source_sha256',
    'source_manifest_path', 'source_manifest_row',
]

def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def first(row, *fields):
    for field in fields:
        value = (row.get(field) or '').strip()
        if value:
            return value
    return ''

def normalized_label(value):
    norm = value.strip().lower()
    if norm in ('bonafide', 'bona-fide', 'real', 'genuine'):
        return 'bonafide', 0
    if norm in ('spoof', 'fake', 'synthetic'):
        return 'spoof', 1
    raise ValueError(f'Unknown label: {value!r}')

def resolve_audio(ds_root, ds, row):
    rel_field = {
        'ASVspoof5': 'processed_file', 'CodecFake': 'output_filename',
        'M-AILABS': 'crop_wav', 'MLAAD-tiny': 'crop_wav', 'PhonemeDF': 'crop_wav',
    }[ds]
    rel_value = first(row, rel_field)
    if not rel_value:
        raise ValueError(f'Missing {rel_field} in {ds}')
    rel = Path(rel_value)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError(f'Unsafe audio path: {rel_value}')
    crop_folder = {
        'ASVspoof5': 'asvspoof5_sample/wav_4s_center_v1',
        'CodecFake': 'codecfake_sample/wav_4s_paired_center_v1',
        'M-AILABS': 'mailabs_sample/wav_4s_center_v1',
        'MLAAD-tiny': 'mlaad_sample/wav_4s_center_v1',
        'PhonemeDF': 'phonemedf_sample/wav_4s_center_v1',
    }[ds]
    # Crop manifests use different conventions: dataset-root-relative
    # in some datasets, basename-only in others.
    options = [ds_root / rel, ds_root / crop_folder / rel]
    if len(rel.parts) == 1:
        options.append(ds_root / crop_folder / rel.name)
    valid = list(dict.fromkeys(x for x in options if x.is_file()))
    if not valid:
        raise FileNotFoundError(f'{ds}: {rel_value} (checked {[str(x) for x in options]})')
    if len(valid) > 1 and len({x.resolve() for x in valid}) > 1:
        raise ValueError(f'Ambiguous path for {ds} {rel_value}: {valid}')
    return valid[0]

def convert(ds, row, index, root, manifest_rel):
    ds_root = root / DATASETS[ds][0]
    label, binary = normalized_label(first(row, 'label'))
    audio = resolve_audio(ds_root, ds, row)
    if ds == 'ASVspoof5':
        sid = first(row, 'audio_id') or Path(first(row, 'processed_file')).stem
        source = sid
        speaker = first(row, 'speaker_id')
        pair = ''
        generator = first(row, 'attack_id') if binary else 'bonafide'
        language = ''
        policy = 'independent_center'
        flags = ''
        raw_sha = ''
        manual = ''
    elif ds == 'CodecFake':
        pair = first(row, 'pair_id')
        sid = f'{pair}:{label}'
        source = first(row, 'source_id') or pair
        speaker = first(row, 'speaker_id')
        generator = first(row, 'codec') if binary else 'bonafide'
        language = ''
        policy = 'paired_center'
        flags = ''
        raw_sha = ''
        manual = ''
    elif ds == 'M-AILABS':
        sid = first(row, 'sample_id')
        speaker = first(row, 'speaker')
        source = first(row, 'source_file') or sid
        pair = ''
        generator = 'bonafide'
        language = first(row, 'locale')
        policy = 'independent_center'
        flags = first(row, 'qa_issue')
        raw_sha = first(row, 'source_sha256')
        manual = ''
    elif ds == 'MLAAD-tiny':
        pair = first(row, 'pair_id')
        sid = f'{pair}:{label}'
        source = first(row, 'source_key') or pair
        speaker = '' # source_key contains speaker-like tokens, but not a verified speaker ID
        generator = first(row, 'generator') if binary else 'bonafide'
        language = first(row, 'language')
        policy = 'independent_center'
        flags = first(row, 'qa_review_issues')
        raw_sha = first(row, 'source_sha256')
        manual = first(row, 'manual_listening_review')
    else:
        sid = first(row, 'sample_id')
        source = first(row, 'source_id')
        speaker = first(row, 'speaker_id')
        pair = source
        generator = first(row, 'system') if binary else 'bonafide'
        language = 'en' # dataset is derived from English LibriSpeech samples
        policy = first(row, 'crop_method') or 'independent_center'
        flags = first(row, 'qa_review_issues')
        raw_sha = first(row, 'source_sha256')
        manual = first(row, 'manual_excess_silence')
    if not sid or not source:
        raise ValueError(f'Missing ID for {ds} row {index}: {sid!r}, {source!r}')
    if ds in ('CodecFake', 'MLAAD-tiny') and not pair:
        raise ValueError(f'Missing pair_id for {ds} row {index}')
    with wave.open(str(audio), 'rb') as wav:
        fmt = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes(), wav.getcomptype())
    if fmt != (16000, 1, 2, 64000, 'NONE'):
        raise ValueError(f'Unexpected WAV format {ds} {sid}: {fmt}')
    audio_sha = digest(audio)
    expected = first(row, 'crop_sha256')
    if expected and audio_sha != expected:
        raise ValueError(f'Crop SHA mismatch: {ds} {sid} {audio}')
    return {
        'uid': f'{ds}:{sid}:{first(row, "system")}' if ds == 'PhonemeDF' else f'{ds}:{sid}',
        'dataset': ds, 'label': label,
        'label_binary': binary,
        'audio_path': audio.relative_to(root).as_posix(), 'audio_sha256': audio_sha,
        'sample_id': sid, 'source_group_id': f'{ds}:{source}',
        'speaker_group_id': f'{ds}:{speaker}' if speaker else '',
        'speaker_id': speaker, 'generator_or_attack': generator,
        'language': language, 'pair_id': pair, 'source_id': source,
        'crop_policy': policy, 'qa_flags': flags,
        'manual_excess_silence': manual, 'source_sha256': raw_sha,
        'source_manifest_path': manifest_rel.as_posix(), 'source_manifest_row': index + 2,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(os.environ.get('DATA_DIR') or '.'),
                        help='Parent folder containing five dataset directories')
    parser.add_argument('--write', action='store_true', help='Create _integration output only when all validation succeeds')
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    print('=== UNIFIED VOICE DATASET MASTER MANIFEST PRECHECK ===')
    print('Root:', root)
    print('Mode:', 'WRITE' if args.write else 'READ-ONLY DRY RUN')
    output_dir = root / '_integration'
    output_csv = output_dir / 'manifests' / 'master_manifest_v1.csv'
    output_json = output_dir / 'reports' / 'master_summary_v1.json'
    if args.write and (output_csv.exists() or output_json.exists()):
        raise FileExistsError('Refusing to overwrite existing master v1 files')
    combined = []
    manifest_hashes = {}
    for ds, (folder, filename, expected) in DATASETS.items():
        manifest_rel = Path(folder) / filename
        manifest_file = root / manifest_rel
        if not manifest_file.is_file():
            raise FileNotFoundError(manifest_file)
        records = read_csv(manifest_file)
        if len(records) != expected:
            raise ValueError(f'{ds}: expected {expected} rows, got {len(records)}')
        manifest_hashes[ds] = digest(manifest_file)
        for index, row in enumerate(records):
            combined.append(convert(ds, row, index, root, manifest_rel))
        labels = Counter(r['label'] for r in combined if r['dataset'] == ds)
        print(f'{ds:12} rows={len(records):4} labels={dict(labels)} crop_manifest_sha256={manifest_hashes[ds]}', flush=True)
    if len(combined) != 3310:
        raise ValueError(f'Expected 3310 records; got {len(combined)}')
    for key in ('uid', 'audio_path'):
        vals = [r[key] for r in combined]
        if len(vals) != len(set(vals)):
            duplicates = [(v, n) for v, n in Counter(vals).items() if n > 1]
            raise ValueError(f'Duplicate {key} detected: {duplicates[:10]} (groups={len(duplicates)})')
    counts = Counter((r['dataset'], r['label']) for r in combined)
    expected_counts = {
        ('ASVspoof5', 'bonafide'): 300, ('ASVspoof5', 'spoof'): 300,
        ('CodecFake', 'bonafide'): 300, ('CodecFake', 'spoof'): 300,
        ('M-AILABS', 'bonafide'): 320, ('M-AILABS', 'spoof'): 0,
        ('MLAAD-tiny', 'bonafide'): 395, ('MLAAD-tiny', 'spoof'): 395,
        ('PhonemeDF', 'bonafide'): 200, ('PhonemeDF', 'spoof'): 800,
    }
    for k, wanted in expected_counts.items():
        if counts[k] != wanted:
            raise ValueError(f'Unexpected count {k}: got {counts[k]}, expected {wanted}')
    # Relationship-level checks: 300 pairs in CodecFake; 395 in MLAAD; 200 five-version groups in PhonemeDF.
    for ds, size, num_groups in [('CodecFake', 2, 300), ('MLAAD-tiny', 2, 395), ('PhonemeDF', 5, 200)]:
        groups = defaultdict(list)
        for row in combined:
            if row['dataset'] == ds:
                groups[row['source_group_id']].append(row)
        if len(groups) != num_groups or any(len(v) != size for v in groups.values()):
            raise ValueError(f'{ds}: unexpected group cardinality')
        if any(sum(r['label'] == 'bonafide' for r in rows) != 1 for rows in groups.values()):
            raise ValueError(f'{ds}: some groups lack exactly one bona fide sample')
    by_sha = defaultdict(list)
    for row in combined:
        by_sha[row['audio_sha256']].append(row)
    duplicate_groups = [v for v in by_sha.values() if len(v) > 1]
    duplicate_label_conflicts = [v for v in duplicate_groups if len({r['label'] for r in v}) > 1]
    # Duplicates are a review finding, not silently discarded.
    print('\n=== INTEGRITY SUMMARY ===')
    print('Total:', len(combined), '| bona fide:', sum(r['label']=='bonafide' for r in combined),
          '| spoof:', sum(r['label']=='spoof' for r in combined))
    print('Unique audio SHA-256:', len(by_sha), '| duplicate SHA groups:', len(duplicate_groups),
          '| conflicting-label duplicate groups:', len(duplicate_label_conflicts))
    print('Speaker IDs missing:', sum(not r['speaker_id'] for r in combined),
          '(MLAAD speaker identity not inferred from path)')
    print('Cropped WAV format: all 16000 Hz, mono, PCM16, 64000 frames')
    if duplicate_groups:
        for v in duplicate_groups[:10]:
            print('DUPLICATE CONTENT:', [(r['uid'], r['label']) for r in v])
    summary = {
        'status': 'PASS_MASTER_VALIDATION', 'recordings': len(combined),
        'bonafide': sum(r['label']=='bonafide' for r in combined),
        'spoof': sum(r['label']=='spoof' for r in combined),
        'class_encoding': {'bonafide': 0, 'spoof': 1},
        'sample_rate': 16000, 'channels': 1, 'bit_depth': 16,
        'samples_per_file': 64000, 'manifest_sha256_by_dataset': manifest_hashes,
        'counts_by_dataset_label': {ds: dict(Counter(r['label'] for r in combined if r['dataset']==ds)) for ds in DATASETS},
        'audio_duplicate_sha_groups': [[r['uid'] for r in rows] for rows in duplicate_groups],
        'duplicate_label_conflict_groups': [[r['uid'] for r in rows] for rows in duplicate_label_conflicts],
        'warnings': [
            'Within-dataset source grouping enforced for CodecFake, MLAAD and PhonemeDF. Speaker/source leakage across datasets has NOT yet been ruled out.',
            'Independent-center clips belonging to one source are not necessarily waveform aligned.',
            'M-AILABS is real-only; dataset-origin confounding must be considered in evaluation.',
            'QA flags are preserved where present, not harmonized across datasets.',
            'PhonemeDF three excessive-silence center crops retained for sensitivity analyses.',
            'MLAAD speaker_id intentionally left blank rather than inferred without verification.',
            'ASVspoof5 per-row source grouping is not a guarantee of speaker-disjoint splitting; use speaker_group_id where available.',
        ],
    }
    if args.write:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(combined)
        summary['master_manifest_sha256'] = digest(output_csv)
        with output_json.open('x', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
            f.write('\n')
        print('Saved:', output_csv)
        print('Saved:', output_json)
        print('Master CSV SHA-256:', summary['master_manifest_sha256'])
    else:
        print('DRY RUN PASS: no files created or changed')
    print('Status:', summary['status'])

if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, csv.Error, wave.Error) as err:
        print(f'ERROR: {type(err).__name__}: {err}', file=sys.stderr)
        sys.exit(1)
