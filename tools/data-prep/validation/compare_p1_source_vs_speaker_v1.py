#!/usr/bin/env python3
"""Read-only comparison: CodecFake P1 source-only vs source+speaker grouping.

Run from Recordings:
  python3 _integration/scripts/validation/compare_p1_source_vs_speaker_v1.py --root .

Does not create splits, train models, inspect model scores, or alter files.
"""
import argparse
import os
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

PINNED_SHA = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'

class DSU:
    def __init__(self, n):
        self.p = list(range(n))
    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i
    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[b] = a

def components(rows, with_speaker):
    dsu = DSU(len(rows))
    seen_source, seen_speaker = {}, {}
    for i, r in enumerate(rows):
        source = r['source_group_id'].strip()
        if not source:
            raise ValueError(f"Missing source_group_id: {r['uid']}")
        if source in seen_source:
            dsu.join(i, seen_source[source])
        else:
            seen_source[source] = i
        if with_speaker:
            sp = r['speaker_id'].strip()
            if sp:
                if sp in seen_speaker:
                    dsu.join(i, seen_speaker[sp])
                else:
                    seen_speaker[sp] = i
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[dsu.find(i)].append(r)
    return list(groups.values())

def fmt_counts(rs):
    c = Counter(r['label_binary'] for r in rs)
    return f"{len(rs)} ({c['0']}R/{c['1']}F)"

def audit(rows, gs, generator):
    target = [g for g in gs if any(r['label_binary']=='1' and r['generator_or_attack']==generator for r in g)]
    remaining = [r for g in gs if g not in target for r in g]
    held = [r for g in target for r in g]
    tested = [r for r in held if r['label_binary']=='0' or (r['label_binary']=='1' and r['generator_or_attack']==generator)]
    excluded = [r for r in held if r['label_binary']=='1' and r['generator_or_attack']!=generator]
    held_fake = [r for r in tested if r['label_binary']=='1']
    remaining_generators = Counter(r['generator_or_attack'] for r in remaining if r['label_binary']=='1')
    test_groups = {r['source_group_id'] for r in tested}
    train_groups = {r['source_group_id'] for r in remaining}
    overlap = len(test_groups & train_groups)
    used = {r['uid'] for r in remaining+tested+excluded}
    if len(used)!=len(rows) or len(remaining)+len(tested)+len(excluded)!=len(rows) or overlap:
        raise ValueError('Partition integrity failed for '+generator)
    if len(held_fake)!=100 or any(r['generator_or_attack']==generator for r in remaining if r['label_binary']=='1'):
        raise ValueError('Unexpected target-generator distribution for '+generator)
    return remaining, tested, excluded, remaining_generators, len(target)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default=os.environ.get('DATA_DIR') or '.')
    opts=ap.parse_args()
    root=Path(opts.root).expanduser().resolve()
    manifest=root/'_integration/manifests/master_manifest_v1.csv'
    if not manifest.is_file() or manifest.is_symlink():
        raise SystemExit('BLOCKED: master manifest not found or symlink')
    h=hashlib.sha256(manifest.read_bytes()).hexdigest()
    if h != PINNED_SHA:
        raise SystemExit('BLOCKED: master manifest SHA mismatch: '+h)
    with manifest.open(encoding='utf-8-sig', newline='') as fh:
        reader=csv.DictReader(fh)
        needed={'uid','dataset','label_binary','source_group_id','speaker_id','generator_or_attack'}
        if not needed.issubset(reader.fieldnames or []):
            raise SystemExit('BLOCKED: required columns missing')
        full=list(reader)
    if len(full)!=3310 or len({r['uid'] for r in full})!=3310:
        raise SystemExit('BLOCKED: unexpected master size or duplicate IDs')
    rows=sorted((r for r in full if r['dataset']=='CodecFake'),key=lambda r:r['uid'])
    if len(rows)!=600 or Counter(r['label_binary'] for r in rows)!={'0':300,'1':300}:
        raise SystemExit('BLOCKED: unexpected CodecFake counts')
    gs_source=components(rows, False)
    gs_speaker=components(rows, True)
    generator_counts=Counter(r['generator_or_attack'] for r in rows if r['label_binary']=='1')
    print('\n=== P1 — DID WE OVER-RESTRICT THE SPLIT? ===')
    print('READ ONLY. Does not produce a train/validation split. No test scores accessed.')
    print('Master SHA: PASS | CodecFake: 300R/300F')
    print('Fake generators:', dict(sorted(generator_counts.items())))
    print('Source-only components:',len(gs_source),'| source+speaker components:',len(gs_speaker))
    print('Source-only component sizes:',dict(sorted(Counter(len(g) for g in gs_source).items())))
    print('Source+speaker component sizes:',dict(sorted(Counter(len(g) for g in gs_speaker).items())))
    sources_per_speaker=defaultdict(set)
    for r in rows:
        if r['speaker_id'].strip():
            sources_per_speaker[r['speaker_id'].strip()].add(r['source_group_id'].strip())
    repeats=sorted((len(s),sp) for sp,s in sources_per_speaker.items() if len(s)>1)
    print('Known speakers with >1 source group:',len(repeats),'of',len(sources_per_speaker))
    if repeats:
        print('Largest source-group count for a speaker:',repeats[-1][0])
    print('\nFor each generator: AVAILABLE = Train + Validation pool, NOT an actual split')
    for gen in sorted(generator_counts):
        a= audit(rows,gs_source,gen)
        b= audit(rows,gs_speaker,gen)
        print('\nHELD OUT:',gen)
        print(' SOURCE ONLY:       available',fmt_counts(a[0]),'| test',fmt_counts(a[1]),'| excluded',fmt_counts(a[2]),'| target components',a[4])
        print(' SOURCE + SPEAKER:  available',fmt_counts(b[0]),'| test',fmt_counts(b[1]),'| excluded',fmt_counts(b[2]),'| target components',b[4])
        print(' Available gained with source-only:',len(a[0])-len(b[0]),'samples')
        print(' Remaining training generator mix (source-only):',dict(sorted(a[3].items())))
    print('\nINTERPRETATION: Source-only keeps different recordings of the same speaker eligible across roles.')
    print('This is NOT proof of independence: source_group_id must really identify the original recording/ancestry.')
    print('NEXT: audit source IDs against original CodecFake metadata before choosing the split.')
    print('\nStatus: PASS_P1_GROUPING_COMPARISON_NOT_LOCKED')

if __name__=='__main__':
    main()
