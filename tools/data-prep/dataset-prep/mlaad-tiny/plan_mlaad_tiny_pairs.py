#!/usr/bin/env python3
"""Deterministic, read-only MLAAD-tiny pairing plan; save only on --save-plan.
Run from MLAAD-tiny directory, alongside fake/ and original/.
"""
import argparse
import csv
import hashlib
import io
import json
import random
import wave
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261113
QUOTA = 5


def wav_info(path):
    try:
        with wave.open(str(path), 'rb') as f:
            sr = f.getframerate()
            ch = f.getnchannels()
            nframes = f.getnframes()
            return sr, ch, nframes, nframes / sr
    except (OSError, EOFError, wave.Error, ZeroDivisionError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--save-plan', action='store_true', help='Write selection manifest and summary; never alter audio')
    ap.add_argument('--root', default='.', help='MLAAD-tiny directory')
    ap.add_argument('--core-manifest', default='../M-AILABS/mailabs_sample/selection_manifest.csv')
    args = ap.parse_args()
    root = Path(args.root).resolve()
    core_path = Path(args.core_manifest).resolve()
    if not core_path.is_file():
        ap.error(f'Core manifest missing: {core_path}')

    with core_path.open(newline='', encoding='utf-8-sig') as f:
        core_rows = list(csv.DictReader(f))
    core_sources = {r['original_member'].strip().removeprefix('./') for r in core_rows}
    if len(core_sources) != 320:
        raise SystemExit(f'Expected 320 unique core sources, found {len(core_sources)}')

    groups = defaultdict(list)
    rejection = Counter()
    header_cache = {}
    metas = sorted(root.glob('fake/*/*/meta.csv'))
    if not metas:
        raise SystemExit('No fake/*/*/meta.csv files found')
    for meta in metas:
        lang, gen = meta.parts[-3], meta.parent.name
        group = (lang, gen)
        # Make sure every metadata group is represented even when no candidates survive.
        groups[group]
        with meta.open(encoding='utf-8-sig', newline='') as f:
            first = f.readline().rstrip('\r\n')
            if not first.startswith('path|original_file|'):
                raise SystemExit(f'Unexpected metadata header in {meta}')
            for lineno, line in enumerate(f, 2):
                parts = line.rstrip('\r\n').split('|', 2)
                if len(parts) < 3:
                    rejection['malformed_metadata'] += 1
                    continue
                fake_rel, source = (p.strip().removeprefix('./') for p in parts[:2])
                if not source.startswith(('en_UK/by_book/', 'en_US/by_book/', 'de_DE/by_book/')):
                    rejection['unexpected_source_path'] += 1
                    continue
                fake_path = root / fake_rel
                real_rel = f'original/{lang}/{Path(source).name}'
                real_path = root / real_rel
                if source in core_sources:
                    rejection['core_overlap'] += 1
                    continue
                if not fake_path.is_file() or not real_path.is_file():
                    rejection['missing_pair'] += 1
                    continue
                if fake_path.resolve() not in header_cache:
                    header_cache[fake_path.resolve()] = wav_info(fake_path)
                if real_path.resolve() not in header_cache:
                    header_cache[real_path.resolve()] = wav_info(real_path)
                fi = header_cache[fake_path.resolve()]
                ri = header_cache[real_path.resolve()]
                if fi is None or ri is None:
                    rejection['header_error'] += 1
                    continue
                if min(fi[3], ri[3]) < 4:
                    rejection['short'] += 1
                    continue
                if fi[1] != 1 or ri[1] != 1:
                    rejection['not_mono'] += 1
                    continue
                if fi[0] != 16000 or ri[0] != 16000:
                    rejection['unexpected_sample_rate'] += 1
                    continue
                groups[group].append(dict(language=lang, generator=gen,
                                          source_key=source, fake_wav=fake_rel,
                                          real_wav=real_rel, fake_duration_s=fi[3],
                                          real_duration_s=ri[3],
                                          fake_sr=fi[0], real_sr=ri[0]))

    if len(groups) != 79:
        raise SystemExit(f'Expected 79 groups, found {len(groups)}')
    for group, candidates in groups.items():
        if len(candidates) < QUOTA:
            raise SystemExit(f'Insufficient candidates for {group}: {len(candidates)}')

    # Bipartite matching: each of 395 slots must get a unique source recording.
    # Order the scarce groups first. Randomized candidate order uses a fixed seed.
    rng = random.Random(SEED)
    ordered_groups = sorted(groups, key=lambda g: (len(groups[g]), g))
    slots = []
    options = []
    for g in ordered_groups:
        candidates = sorted(groups[g], key=lambda r: (r['source_key'], r['fake_wav']))
        rng.shuffle(candidates)
        # metadata should have one candidate per source per generator; choose first
        unique = {}
        for record in candidates:
            unique.setdefault(record['source_key'], record)
        if len(unique) < QUOTA:
            raise SystemExit(f'Not enough unique source keys in group {g}')
        for i in range(QUOTA):
            slots.append((g, i))
            options.append(list(unique.values()))

    source_to_slot = {}
    slot_to_record = {}

    def assign(slot, seen):
        for rec in options[slot]:
            source = rec['source_key']
            if source in seen:
                continue
            seen.add(source)
            incumbent = source_to_slot.get(source)
            if incumbent is None or assign(incumbent, seen):
                source_to_slot[source] = slot
                slot_to_record[slot] = rec
                return True
        return False

    for slot in range(len(slots)):
        if not assign(slot, set()):
            raise SystemExit('Could not match 395 distinct sources. Adjust quotas or selection policy.')

    selected = [slot_to_record[i] for i in range(len(slots))]
    selected.sort(key=lambda r: (r['language'], r['generator'], r['source_key']))
    if len(selected) != 395 or len({r['source_key'] for r in selected}) != 395:
        raise SystemExit('Selection uniqueness failure')
    if any(r['source_key'] in core_sources for r in selected):
        raise SystemExit('Core source overlap detected')

    cols = ['pair_id', 'language', 'generator', 'source_key', 'real_wav', 'fake_wav',
            'real_duration_s', 'fake_duration_s', 'real_sr', 'fake_sr', 'selection_seed']
    rows = []
    for i, r in enumerate(selected, 1):
        rows.append(dict(pair_id=f'ML_{i:04}', language=r['language'], generator=r['generator'],
                         source_key=r['source_key'], real_wav=r['real_wav'], fake_wav=r['fake_wav'],
                         real_duration_s=f"{r['real_duration_s']:.8f}",
                         fake_duration_s=f"{r['fake_duration_s']:.8f}",
                         real_sr=r['real_sr'], fake_sr=r['fake_sr'], selection_seed=SEED))
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=cols, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    contents = out.getvalue()
    digest = hashlib.sha256(contents.encode('utf-8')).hexdigest()
    summary = {
        'status': 'plan_saved_no_audio_modified' if args.save_plan else 'dry_run_no_files_written',
        'seed': SEED, 'groups': len(groups), 'pairs': len(rows),
        'fake': len(rows), 'unique_real': len({r['source_key'] for r in rows}),
        'languages': dict(Counter(r['language'] for r in rows)),
        'group_quotas': {f'{k[0]}/{k[1]}': sum(1 for r in rows if (r['language'], r['generator']) == k) for k in sorted(groups)},
        'valid_candidates': sum(len(v) for v in groups.values()),
        'rejections': dict(sorted(rejection.items())),
        'core_source_overlap': 0,
        'manifest_sha256': digest,
        'note': 'Header-only eligibility; requires full decode QA. Source linkage does not guarantee waveform alignment.'
    }
    print('=== MLAAD-TINY DISTINCT-SOURCE SAMPLE PLAN ===')
    print(json.dumps({k:v for k,v in summary.items() if k != 'group_quotas'}, indent=2, ensure_ascii=False))
    print('Group counts:', dict(Counter((r['language'] for r in rows))))
    if args.save_plan:
        dest = root / 'mlaad_sample'
        dest.mkdir(exist_ok=True)
        man_path = dest / 'pair_manifest.csv'
        sum_path = dest / 'selection_summary.json'
        if man_path.exists() or sum_path.exists():
            raise SystemExit('Output exists: refusing overwrite of selection manifest/summary')
        man_path.write_text(contents, encoding='utf-8')
        sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'Manifest: {man_path}')
        print(f'Summary: {sum_path}')
    else:
        print('DRY RUN: no files written. Use --save-plan after reviewing this output.')

if __name__ == '__main__':
    main()
