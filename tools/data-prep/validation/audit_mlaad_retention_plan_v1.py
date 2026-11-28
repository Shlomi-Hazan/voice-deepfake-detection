#!/usr/bin/env python3
"""Read-only MLAAD-tiny source-retention and cleanup planning (NO deletion).
Run from Recordings: python3 _integration/scripts/validation/audit_mlaad_retention_plan_v1.py --root .
"""
import argparse
import os
import csv
import hashlib
from collections import Counter
from pathlib import Path

EXPECTED_MASTER_SHA = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
AUDIO_SUFFIXES = {'.wav', '.flac'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f'Missing or unsafe CSV: {path}')
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def safe_path(base, relative):
    p = Path(relative)
    if p.is_absolute() or not p.parts or any(seg in ('..', '.') for seg in p.parts):
        raise RuntimeError(f'Unsafe relative path: {relative}')
    out = base / p
    # Reject symbolic links in every component of candidate path, not just leaf
    current = base
    for seg in p.parts:
        current = current / seg
        if current.is_symlink():
            raise RuntimeError(f'Symlink in path: {current}')
    if not out.is_file():
        raise RuntimeError(f'Missing file: {out}')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default=os.environ.get('DATA_DIR') or '.')
    args = ap.parse_args()
    root = Path(args.root).expanduser().resolve()
    dataset = root / 'MLAAD-tiny'
    manifest = root / '_integration/manifests/master_manifest_v1.csv'
    crop_csv = dataset / 'mlaad_sample/crop_manifest_4s_center_v1.csv'
    pair_csv = dataset / 'mlaad_sample/pair_manifest.csv'
    print('=== MLAAD-TINY RETENTION PLAN v1 ===')
    print('Mode: READ ONLY; NO FILES MODIFIED OR DELETED')
    print('Root:', root)
    if not dataset.is_dir() or dataset.is_symlink():
        raise RuntimeError('Dataset folder missing or symlinked')
    master_sha = digest(manifest)
    if master_sha != EXPECTED_MASTER_SHA:
        raise RuntimeError(f'Master manifest SHA unexpected: {master_sha}')
    master = read_csv(manifest)
    if len(master) != 3310:
        raise RuntimeError('Master manifest unexpected row count')
    active = [row for row in master if row['dataset'] == 'MLAAD-tiny']
    crops = read_csv(crop_csv)
    pairs = read_csv(pair_csv)
    if (len(active), len(crops), len(pairs)) != (790, 790, 395):
        raise RuntimeError(f'Unexpected counts: master={len(active)}, crop={len(crops)}, pairs={len(pairs)}')

    active_paths = {r['audio_path'] for r in active}
    if len(active_paths) != 790:
        raise RuntimeError('Repeated active audio_path in master')
    crop_paths = {'MLAAD-tiny/' + r['crop_wav'] for r in crops}
    if active_paths != crop_paths:
        raise RuntimeError('Crop manifest and master audio paths differ')

    # Verify source+crop SHA for all 790 rows, including the 790 selected original WAVs.
    source_rel = set()
    labels = Counter()
    crop_count = 0
    print('Verifying 790 original-source hashes and 790 crop hashes...')
    for r in crops:
        src = r['source_wav']
        if not src.startswith(('original/', 'fake/')) or Path(src).suffix.lower() != '.wav':
            raise RuntimeError(f'Unexpected source WAV: {src}')
        src_path = safe_path(dataset, src)
        crop_path = safe_path(dataset, r['crop_wav'])
        if digest(src_path) != r['source_sha256'].lower():
            raise RuntimeError(f'Source hash mismatch: {src}')
        if digest(crop_path) != r['crop_sha256'].lower():
            raise RuntimeError(f'Crop hash mismatch: {r["crop_wav"]}')
        if src in source_rel:
            raise RuntimeError(f'Duplicate selected source path: {src}')
        source_rel.add(src)
        labels[r['label']] += 1
        crop_count += 1
    if labels != Counter({'bonafide': 395, 'spoof': 395}):
        raise RuntimeError(f'Unexpected labels: {labels}')

    # Confirm all 395 paired manifest source references are protected.
    paired_source_rel = set()
    for r in pairs:
        for key in ('real_wav', 'fake_wav'):
            val = r[key]
            safe_path(dataset, val)
            paired_source_rel.add(val)
    if paired_source_rel != source_rel:
        raise RuntimeError('Pair manifest references and crop source paths differ')

    all_wavs = set()
    for sub in ('original', 'fake'):
        folder = dataset / sub
        if not folder.is_dir() or folder.is_symlink():
            raise RuntimeError(f'Unexpected dataset directory: {folder}')
        for p in folder.rglob('*'):
            if p.suffix.lower() not in AUDIO_SUFFIXES:
                continue
            if p.is_symlink() or not p.is_file():
                raise RuntimeError(f'Unsafe audio file: {p}')
            all_wavs.add(p.relative_to(dataset).as_posix())
    if not source_rel <= all_wavs:
        raise RuntimeError('One or more selected original sources not found in original/fake')
    candidates = sorted(all_wavs - source_rel)
    counts = Counter(p.split('/')[0] for p in candidates)
    sizes = Counter()
    for rel in candidates:
        sizes[rel.split('/')[0]] += (dataset / rel).stat().st_size
    print('\n=== PROTECTED ===')
    print(f'Active MLAAD 4-second WAVs: {crop_count} (verified SHA-256)')
    print(f'Selected original WAV sources: {len(source_rel)} (verified SHA-256)')
    print('Paired source relationships: 395/395 matched')
    print('Protected metadata: both manifests, preparation scripts, dataset LICENSE and provenance files (no non-audio is touched)')
    print('\n=== CANDIDATES FOR LATER REVIEW — NO DELETION ===')
    print(f'Unselected source audio under original/ and fake/: {len(candidates)}')
    for sub in ('original', 'fake'):
        print(f'  {sub}: {counts[sub]} files | {sizes[sub]/(1024**3):.3f} GiB')
    print(f'Total candidate bytes: {sum(sizes.values())} ({sum(sizes.values())/(1024**3):.3f} GiB)')
    print('Sample candidate paths:')
    for p in candidates[:8]:
        print('  ', 'MLAAD-tiny/' + p)
    print('\nSCOPE: This plan covers ONLY unselected audio under MLAAD-tiny/original and MLAAD-tiny/fake.')
    print('Other files, .cache, metadata, training WAVs, scripts and manifests are NOT candidates here.')
    print('WARNING: Deleting these files removes local unselected corpus content and the ability to resample without reacquiring it.')
    print('Status: PASS_MLAAD_RETENTION_PLAN_READ_ONLY')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, KeyError, ValueError) as exc:
        print('Status: FAIL_MLAAD_RETENTION_PLAN')
        raise SystemExit(str(exc))
