#!/usr/bin/env python3
"""Read-only group-label feasibility for Document B. Never writes a split or contract.

Run from Recordings:
  python3 _integration/scripts/validation/audit_voice_protocol_feasibility_v2.py --root .
"""
import argparse
import os
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

PIN = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
COURSE = ('ASVspoof5', 'CodecFake', 'M-AILABS')

class DSU:
    def __init__(self, n):
        self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[b] = a

def components(rows):
    uf = DSU(len(rows))
    sources, speakers = {}, {}
    for i, r in enumerate(rows):
        src = r['source_group_id'].strip()
        if not src:
            raise ValueError('Missing source group at ' + r['uid'])
        if src in sources:
            uf.union(i, sources[src])
        else:
            sources[src] = i
        spk = r['speaker_id'].strip()
        if spk:
            if spk in speakers:
                uf.union(i, speakers[spk])
            else:
                speakers[spk] = i
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[uf.find(i)].append(r)
    return list(groups.values())

def count_labels(rows):
    c = Counter(int(r['label_binary']) for r in rows)
    return f'{c[0]}R/{c[1]}F'

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default=os.environ.get('DATA_DIR') or '.')
    args = ap.parse_args()
    manifest = Path(args.root).expanduser().resolve() / '_integration/manifests/master_manifest_v1.csv'
    if not manifest.is_file() or manifest.is_symlink():
        raise SystemExit('BLOCK: master manifest missing or symlink')
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != PIN:
        raise SystemExit('BLOCK: master manifest SHA mismatch')
    with manifest.open(newline='', encoding='utf-8-sig') as f:
        rd = csv.DictReader(f)
        needed = {'uid', 'dataset', 'label_binary', 'source_group_id', 'speaker_id', 'generator_or_attack'}
        if not needed <= set(rd.fieldnames or []):
            raise SystemExit('BLOCK: required columns missing')
        data = list(rd)
    rows = [r for r in data if r['dataset'] in COURSE]
    if len(data) != 3310 or len(rows) != 1520 or len({r['uid'] for r in rows}) != 1520:
        raise SystemExit('BLOCK: unexpected row counts or duplicate UIDs')
    if any(r['label_binary'] not in ('0','1') for r in rows):
        raise SystemExit('BLOCK: invalid class label')
    print('=== DOCUMENT B — GROUP/LABEL SPLIT FEASIBILITY v2 ===')
    print('Mode: READ ONLY; no splits, models or contract written')
    print('Master SHA: PASS | Course:', count_labels(rows))
    per_dataset = {}
    print('\n=== P0: groups by dataset and known source+speaker ===')
    for ds in COURSE:
        subset = [r for r in rows if r['dataset'] == ds]
        groups = components(subset)
        per_dataset[ds] = groups
        pure_real = [g for g in groups if {r['label_binary'] for r in g} == {'0'}]
        pure_fake = [g for g in groups if {r['label_binary'] for r in g} == {'1'}]
        mixed = [g for g in groups if len({r['label_binary'] for r in g}) == 2]
        print(f'\n{ds}: {len(subset)} samples; {len(groups)} components; {count_labels(subset)}')
        print(f'  Pure-real={len(pure_real)} (sizes {dict(sorted(Counter(map(len,pure_real)).items()))})')
        print(f'  Pure-fake={len(pure_fake)} (sizes {dict(sorted(Counter(map(len,pure_fake)).items()))})')
        print(f'  Mixed={len(mixed)} (sizes {dict(sorted(Counter(map(len,mixed)).items()))})')
        # For a 3-way stratified grouped split, each split needs at least one group containing each class.
        max_real = len(pure_real) + len(mixed)
        max_fake = len(pure_fake) + len(mixed)
        possible = max_real >= 3 and max_fake >= 3
        print(f'  3-way both-class necessary condition: {"PASS" if possible else "BLOCKED"} '
              f'(real-bearing groups={max_real}, fake-bearing groups={max_fake})')
        print('  Warning: PASS is necessary, not proof of ratio-feasible 3-way splitting')
    print('\n=== P0: all course groups pooled without splitting components ===')
    total_groups = [g for ds in COURSE for g in per_dataset[ds]]
    bearing = {lab: sum(any(r['label_binary']==str(lab) for r in g) for g in total_groups) for lab in (0,1)}
    print('Components:',len(total_groups),'| real-bearing:',bearing[0],'| fake-bearing:',bearing[1])
    print('Note: pooling across datasets does not establish cross-dataset identity or ancestry independence.')
    print('\n=== P1: CodecFake target system, and purged non-target holdout ===')
    code_groups = per_dataset['CodecFake']
    generators = sorted({r['generator_or_attack'] for g in code_groups for r in g if r['label_binary']=='1'})
    for generator in generators:
        held = [g for g in code_groups if any(r['label_binary']=='1' and r['generator_or_attack']==generator for r in g)]
        left = [g for g in code_groups if g not in held]
        train = [r for g in left for r in g]
        fake_target = [r for g in held for r in g if r['label_binary']=='1' and r['generator_or_attack']==generator]
        real_held = [r for g in held for r in g if r['label_binary']=='0']
        other_fake = [r for g in held for r in g if r['label_binary']=='1' and r['generator_or_attack']!=generator]
        train_gen = sorted({r['generator_or_attack'] for r in train if r['label_binary']=='1'})
        print(f'{generator}: train={count_labels(train)}; target test={len(real_held)}R/{len(fake_target)}F; '
              f'purged non-target fake={len(other_fake)}; train generators={train_gen}')
        print('  This is a candidate design only: no dev split, no fairness/provenance clearance.')
    print('\n=== P2: cross-dataset known evidence ===')
    print('ASVspoof5 <-> CodecFake: labels balanced in each dataset; cross-dataset speaker and ancestry overlap UNKNOWN.')
    print('\nStatus: PASS_GROUP_LABEL_FEASIBILITY_DIAGNOSTIC')
    print('NO PROTOCOL LOCK; NO SPLITS; NO TRAINING.')

if __name__ == '__main__':
    main()
