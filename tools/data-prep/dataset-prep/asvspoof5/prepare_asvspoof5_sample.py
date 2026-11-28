#!/usr/bin/env python3
"""Plan a reproducible ASVspoof5 dev sample, optionally extract only selected FLACs.

Usage (from directory containing protocol archive and three audio .tar files):
  python3 prepare_asvspoof5_sample.py
  python3 prepare_asvspoof5_sample.py --extract

No external Python packages needed. Does not modify source archives.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import random
import shutil
import tarfile
from pathlib import Path

ARCHIVES = ('flac_D_aa.tar', 'flac_D_ab.tar', 'flac_D_ac.tar')
ATTACKS = tuple(f'A{i:02d}' for i in range(9, 17))
HEADER = ['speaker_id', 'audio_id', 'gender', 'field_4', 'field_5', 'field_6',
          'codec_condition', 'attack_id', 'label', 'field_10']

def load_protocol(path):
    with tarfile.open(path, 'r:gz') as archive:
        stream = archive.extractfile('ASVspoof5.dev.track_1.tsv')
        if stream is None:
            raise RuntimeError('Missing development protocol')
        rows = []
        for n, line in enumerate(io.TextIOWrapper(stream, encoding='utf-8'), 1):
            p = line.strip().split()
            if len(p) != 10:
                raise ValueError(f'Line {n}: expected 10 fields, got {len(p)}')
            rows.append(dict(zip(HEADER, p)))
        return rows

def pick_balanced(candidates, count, rng, use_speakers=None):
    """Greedy balanced per speaker and codec; deterministic randomized tie-breaking."""
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    use_speakers = collections.Counter(use_speakers or {})
    chosen = []
    channel_counts = collections.Counter()
    used_ids = set()
    while len(chosen) < count:
        valid = [r for r in shuffled if r['audio_id'] not in used_ids]
        if not valid:
            raise ValueError(f'Only {len(chosen)} eligible rows for requested {count}')
        best = min(valid, key=lambda r: (
            use_speakers[r['speaker_id']], channel_counts[r['codec_condition']]))
        chosen.append(best)
        used_ids.add(best['audio_id'])
        use_speakers[best['speaker_id']] += 1
        channel_counts[best['codec_condition']] += 1
    return chosen, use_speakers

def make_sample(rows, seed):
    rng = random.Random(seed)
    selected = []
    speaker_usage = collections.Counter()
    for i, attack in enumerate(ATTACKS):
        n = 38 if i < 4 else 37
        pool = [r for r in rows if r['label'] == 'spoof' and r['attack_id'] == attack]
        take, speaker_usage = pick_balanced(pool, n, rng, speaker_usage)
        selected.extend(take)
    bona = [r for r in rows if r['label'] == 'bonafide']
    # Prefer distinct bona fide speakers, including speakers present among spoof selections.
    # Real and spoof speaker overlap is allowed; no sample is duplicated.
    rng.shuffle(bona)
    fake_speakers = set(r['speaker_id'] for r in selected)
    bona.sort(key=lambda r: (r['speaker_id'] not in fake_speakers))
    selected_real, _ = pick_balanced(bona, 300, rng)
    selected.extend(selected_real)
    rng.shuffle(selected)
    assert len(selected) == len(set(r['audio_id'] for r in selected)) == 600
    assert collections.Counter(r['label'] for r in selected) == {'bonafide': 300, 'spoof': 300}
    return selected

def write_plan(selected, directory, seed):
    dest = directory / 'asvspoof5_sample'
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / 'selection_manifest.csv'
    fields = HEADER + ['source_archive_member', 'selected_seed']
    with manifest.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(selected, key=lambda x: x['audio_id']):
            w.writerow({**r, 'source_archive_member': f"flac_D/{r['audio_id']}.flac", 'selected_seed': seed})
    stats = {
        'seed': seed,
        'sample_size': len(selected),
        'labels': dict(collections.Counter(r['label'] for r in selected)),
        'attack_counts': dict(sorted(collections.Counter(r['attack_id'] for r in selected if r['label']=='spoof').items())),
        'unique_speakers_total': len(set(r['speaker_id'] for r in selected)),
        'unique_speakers_real': len(set(r['speaker_id'] for r in selected if r['label']=='bonafide')),
        'unique_speakers_fake': len(set(r['speaker_id'] for r in selected if r['label']=='spoof')),
        'codec_condition_counts': dict(sorted(collections.Counter(r['codec_condition'] for r in selected).items())),
        'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'important_note': 'Sample selection is not a speaker-disjoint train/test split. Preserve provenance and group by speaker/original if constructing splits.'
    }
    summary = dest / 'selection_summary.json'
    summary.write_text(json.dumps(stats, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    return manifest, summary, stats

def extract_selected(directory, selected):
    wanted = {f"flac_D/{r['audio_id']}.flac": r['audio_id'] for r in selected}
    outdir = directory / 'asvspoof5_sample' / 'flac'
    outdir.mkdir(parents=True, exist_ok=True)
    found = set()
    for name in ARCHIVES:
        archive_path = directory / name
        if not archive_path.is_file():
            raise FileNotFoundError(f'Missing archive: {archive_path}')
        count = 0
        print(f'Reading {name}...', flush=True)
        with tarfile.open(archive_path, 'r|') as tar:
            for member in tar:
                if not member.isfile() or member.name not in wanted:
                    continue
                if member.name in found:
                    raise RuntimeError(f'Duplicate found in TAR: {member.name}')
                f = tar.extractfile(member)
                if f is None:
                    raise RuntimeError(f'Cannot read {member.name}')
                output = outdir / (wanted[member.name] + '.flac')
                with output.open('wb') as dst:
                    shutil.copyfileobj(f, dst)
                found.add(member.name)
                count += 1
        print(f'  Extracted {count} selected FLAC files')
    missing = set(wanted) - found
    if missing:
        raise RuntimeError(f'Missing {len(missing)} selected audio files; first: {sorted(missing)[:5]}')
    actual = list(outdir.glob('*.flac'))
    if len(actual) != 600:
        raise RuntimeError(f'Output has {len(actual)} FLAC files, expected 600. Check old files in output folder.')
    print(f'PASS: {len(found)} / 600 files extracted into {outdir}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory', type=Path, default=Path.cwd(), help='Directory containing archives')
    ap.add_argument('--seed', type=int, default=20261113)
    ap.add_argument('--extract', action='store_true', help='Extract only chosen FLACs (default: plan only)')
    args = ap.parse_args()
    directory = args.directory.expanduser().resolve()
    proto = directory / 'ASVspoof5_protocols.tar.gz'
    if not proto.is_file():
        raise SystemExit(f'Protocol archive not found: {proto}')
    rows = load_protocol(proto)
    sample = make_sample(rows, args.seed)
    manifest, summary, stats = write_plan(sample, directory, args.seed)
    print('=== SAMPLE PLAN ===')
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f'Manifest: {manifest}\nSummary:  {summary}')
    if args.extract:
        extract_selected(directory, sample)
    else:
        print('DRY RUN: No audio extracted. Run with --extract to extract selected FLACs.')

if __name__ == '__main__':
    main()
