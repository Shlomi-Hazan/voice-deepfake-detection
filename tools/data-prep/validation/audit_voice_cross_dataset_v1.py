#!/usr/bin/env python3
"""Read-only, metadata-based cross-dataset overlap and leakage risk audit.

Designed for Recordings/_integration/manifests/master_manifest_v1.csv.
No audio is read or modified. This cannot prove speaker or content disjointness.
"""

import argparse
import os
import csv
import hashlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

EXPECTED_SHA = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
EXPECTED_DATASETS = {'ASVspoof5', 'CodecFake', 'M-AILABS', 'MLAAD-tiny', 'PhonemeDF'}

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def cross_groups(rows, field, min_datasets=2):
    groups = defaultdict(list)
    for r in rows:
        key = r[field].strip()
        if key:
            groups[key].append(r)
    return {key: vals for key, vals in groups.items()
            if len({r['dataset'] for r in vals}) >= min_datasets}

def print_groups(title, groups, max_groups=8):
    print(f'\n{title}: {len(groups)} key(s) shared between datasets')
    for key, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:max_groups]:
        dsets = sorted({r['dataset'] for r in items})
        print(f'  {key[:100]!r} -> datasets={dsets}, rows={len(items)}, example_uids={[r["uid"] for r in items[:3]]}')
    if len(groups) > max_groups:
        print(f'  ... {len(groups)-max_groups} more keys omitted from display')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(os.environ.get('DATA_DIR') or '.'))
    args=ap.parse_args()
    root=args.root.expanduser().resolve()
    manifest=root/'_integration/manifests/master_manifest_v1.csv'
    if not manifest.is_file():
        ap.error(f'Not found: {manifest}')
    actual=sha256(manifest)
    if actual != EXPECTED_SHA:
        raise ValueError(f'Master manifest SHA changed: {actual} (expected {EXPECTED_SHA}); do not use this audit without reviewing the changes')
    with manifest.open(newline='', encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=3310 or {r['dataset'] for r in rows}!=EXPECTED_DATASETS:
        raise ValueError('Unexpected master row count or dataset list')
    if len({r['uid'] for r in rows})!=len(rows):
        raise ValueError('Non-unique UID')
    print('=== CROSS-DATASET LEAKAGE / CONFOUND AUDIT (READ-ONLY) ===')
    print('Root:',root)
    print('Manifest:',manifest)
    print('SHA-256:',actual)
    print('Rows:',len(rows))
    print('\n=== DATASET × LABEL ===')
    for ds in sorted(EXPECTED_DATASETS):
        members=[r for r in rows if r['dataset']==ds]
        labels=Counter(r['label'] for r in members)
        spk={r['speaker_id'] for r in members if r['speaker_id']}
        print(f'{ds:12} n={len(members):4} bonafide={labels["bonafide"]:4} spoof={labels["spoof"]:4} speaker_ids={len(spk):3} speaker_missing={sum(not r["speaker_id"] for r in members):3} qa_flagged_rows={sum(bool(r["qa_flags"]) for r in members):3}')
    print('\n=== INTERNAL GROUP RELATIONSHIPS ===')
    for ds in sorted(EXPECTED_DATASETS):
        members=[r for r in rows if r['dataset']==ds]
        sources=defaultdict(list)
        for r in members:
            sources[r['source_group_id']].append(r)
        dist=Counter(len(v) for v in sources.values())
        mixed=sum(len({r['label'] for r in v})>1 for v in sources.values())
        print(f'{ds:12} source_groups={len(sources):4} size_distribution={dict(sorted(dist.items()))} mixed_label_groups={mixed}')
    print('\n=== CROSS-DATASET METADATA EVIDENCE ===')
    print('Source SHA refers to original full audio where known. A match is strong evidence of shared original bytes; absence is NOT proof of source independence.')
    print_groups('Exact source_sha256',cross_groups(rows,'source_sha256'))
    print_groups('Exact cropped audio_sha256',cross_groups(rows,'audio_sha256'))
    print('Speaker IDs are local to datasets; direct matches between namespaces are candidates only, not verified identity.')
    print_groups('Exact unnamespaced speaker_id (weak evidence)',cross_groups(rows,'speaker_id'))
    print_groups('Exact unnamespaced source_id (weak evidence)',cross_groups(rows,'source_id'))
    # Some shared sources may be represented only as audio-file basename; this is weak and intentionally a separate test.
    basename_groups=defaultdict(list)
    for r in rows:
        name=Path(r['audio_path']).name.lower()
        basename_groups[name].append(r)
    cross_basename={key: vals for key,vals in basename_groups.items() if len({r['dataset'] for r in vals})>=2}
    print_groups('Exact processed WAV basename (weak evidence)',cross_basename)
    print('\n=== MODEL-EVALUATION WARNINGS ===')
    print('1. M-AILABS supplies only bonafide recordings: dataset-origin shortcuts can inflate metrics.')
    print('2. MLAAD-tiny has no verified speaker_id for 790 rows: speaker-disjoint split cannot be certified from this manifest.')
    print('3. ASVspoof5, CodecFake, MLAAD-tiny, PhonemeDF contain within-source groups; source_group_id must not cross train/val/test.')
    print('4. Cross-dataset speaker ID mismatch cannot rule out identical human speakers. Additional provenance/audio similarity checks are required.')
    print('5. Overlaps of source SHA and crop SHA are sufficient for concern when found, but their absence does not eliminate near-duplicates.')
    print('\nStatus: METADATA_AUDIT_COMPLETE (not proof of no leakage)')
    print('No files created, changed or removed.')

if __name__=='__main__':
    main()
