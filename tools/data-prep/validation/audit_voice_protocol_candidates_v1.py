#!/usr/bin/env python3
"""Read-only Document B protocol-feasibility diagnostic. Creates no split or files."""
import argparse
import os
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_SHA = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
COURSE = ('ASVspoof5', 'CodecFake', 'M-AILABS')

class DSU:
    def __init__(self, size):
        self.parent = list(range(size))
        self.rank = [0] * size
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, x, y):
        x, y = self.find(x), self.find(y)
        if x == y:
            return
        if self.rank[x] < self.rank[y]:
            x, y = y, x
        self.parent[y] = x
        if self.rank[x] == self.rank[y]:
            self.rank[x] += 1

def label_counts(rows):
    counts = Counter(r['label_binary'] for r in rows)
    return f"{counts[0]}R/{counts[1]}F"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default=os.environ.get('DATA_DIR') or '.')
    args = p.parse_args()
    path = Path(args.root).resolve() / '_integration/manifests/master_manifest_v1.csv'
    blob = path.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    print('=== DOCUMENT B — PROTOCOL CANDIDATE DIAGNOSTIC v1 ===')
    print('Mode: READ-ONLY; no splits or contract written')
    print('Master SHA-256:', sha)
    if sha != EXPECTED_SHA:
        raise SystemExit('STOP: unexpected master hash; no diagnostic performed')
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        required = {'uid','dataset','label_binary','source_group_id','speaker_id','generator_or_attack'}
        if not required <= set(reader.fieldnames or []):
            raise SystemExit('STOP: required master columns missing')
        all_rows = list(reader)
    rows = [r for r in all_rows if r['dataset'] in COURSE]
    if len(rows) != 1520 or len({r['uid'] for r in rows}) != 1520:
        raise SystemExit('STOP: expected 1520 unique course examples')
    if any(r['label_binary'] not in ('0','1') for r in rows):
        raise SystemExit('STOP: invalid labels')
    for r in rows:
        r['label_binary'] = int(r['label_binary'])
    print('Course rows:', len(rows), '| Labels:', label_counts(rows))
    print('\n=== P0: source+known-speaker components (per dataset) ===')
    components_by_ds = {}
    for ds in COURSE:
        subset = [r for r in rows if r['dataset'] == ds]
        dsu = DSU(len(subset))
        first_source, first_speaker = {}, {}
        missing_speaker = 0
        for i,r in enumerate(subset):
            source = r['source_group_id']
            if not source:
                raise SystemExit(f'STOP: missing source_group_id at {r["uid"]}')
            if source in first_source:
                dsu.union(i, first_source[source])
            else:
                first_source[source] = i
            speaker = r['speaker_id'].strip()
            if speaker:
                if speaker in first_speaker:
                    dsu.union(i, first_speaker[speaker])
                else:
                    first_speaker[speaker] = i
            else:
                missing_speaker += 1
        components = defaultdict(list)
        for i,r in enumerate(subset):
            components[dsu.find(i)].append(r)
        components_by_ds[ds] = list(components.values())
        both = sum({r['label_binary'] for r in c} == {0,1} for c in components.values())
        print(f'{ds}: {len(subset)} clips, {len(components)} components; largest={max(map(len, components.values()))}; components_both_classes={both}; missing_speaker_rows={missing_speaker}')
    print('\n=== P1: source+speaker strict candidate (CodecFake) ===')
    comps = components_by_ds['CodecFake']
    generators = sorted({r['generator_or_attack'] for c in comps for r in c if r['label_binary'] == 1})
    for gen in generators:
        test_comps = [c for c in comps if any(r['label_binary']==1 and r['generator_or_attack']==gen for r in c)]
        train_comps = [c for c in comps if c not in test_comps]
        train = [r for c in train_comps for r in c]
        test = [r for c in test_comps for r in c]
        n_test_gen = sum(r['label_binary']==1 and r['generator_or_attack']==gen for r in test)
        other_fake_test = sum(r['label_binary']==1 and r['generator_or_attack']!=gen for r in test)
        status = 'COUNT_FEASIBLE' if all(any(r['label_binary']==lab for r in part) for part in (train,test) for lab in (0,1)) and not other_fake_test else 'LIMITED_OR_BLOCKED'
        print(f'{gen}: train={label_counts(train)}, test={label_counts(test)}, heldout_fake={n_test_gen}, other_fake_in_test={other_fake_test}, test_components={len(test_comps)}, status={status}')
    print('\n=== P2: directional course-only counts; NOT provenance clearance ===')
    for src,tgt in (('ASVspoof5','CodecFake'),('CodecFake','ASVspoof5')):
        sr = [r for r in rows if r['dataset']==src]
        tr = [r for r in rows if r['dataset']==tgt]
        print(f'{src} -> {tgt}: train_pool={label_counts(sr)}, target_pool={label_counts(tr)}; speaker_identity=UNKNOWN; ancestry=UNKNOWN')
    print('\nStatus: PASS_PROTOCOL_CANDIDATE_DIAGNOSTIC')
    print('NO PROTOCOL LOCK. No sampling or Test evaluation occurred.')

if __name__ == '__main__':
    main()
