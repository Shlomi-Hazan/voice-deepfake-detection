#!/usr/bin/env python3
"""Deterministic PRE-LOCK protocol split proposals (Document B §§5.4,6.2-6.7).

Run from Recordings:
    python3 _integration/scripts/validation/plan_voice_protocol_splits_v1.py --root .

Writes ONLY a new report folder under _integration/reports/protocol_planning/.
Does NOT lock evaluation_contract.yaml, train models, or inspect model scores.
"""
import argparse
import os
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_SHA = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
COURSE = ('ASVspoof5', 'CodecFake', 'M-AILABS')
SEED = 'voice-document-b-protocol-plan-v1-20261116'


class DSU:
    def __init__(self, n):
        self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, x, y):
        x, y = self.find(x), self.find(y)
        if x != y:
            self.p[y] = x


def build_components(rows):
    """Connectivity by source + known speaker within ONE dataset only."""
    dsu = DSU(len(rows))
    source, speaker = {}, {}
    for i, r in enumerate(rows):
        s = r['source_group_id'].strip()
        if not s:
            raise ValueError('Missing source_group_id: ' + r['uid'])
        if s in source:
            dsu.union(i, source[s])
        else:
            source[s] = i
        sp = r['speaker_id'].strip()
        if sp:
            if sp in speaker:
                dsu.union(i, speaker[sp])
            else:
                speaker[sp] = i
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[dsu.find(i)].append(row)
    return sorted((sorted(g, key=lambda r:r['uid']) for g in groups.values()), key=lambda g:g[0]['uid'])


def count(rows):
    c = Counter(r['label_binary'] for r in rows)
    return {'real':c['0'], 'fake':c['1'], 'total':len(rows)}


def ranked_key(group, salt):
    blob = salt + ':' + '|'.join(r['uid'] for r in group)
    return hashlib.sha256(blob.encode()).hexdigest()


def assign_grouped(groups, fractions=(.70,.15,.15), salt=SEED):
    """Deterministic greedy group allocation, jointly minimizing per-label target errors.
    Guarantees component integrity; feasibility is validated separately.
    """
    labels = ('0','1')
    total = Counter(r['label_binary'] for g in groups for r in g)
    targets = [{lab:total[lab]*f for lab in labels} for f in fractions]
    allocated = [Counter() for _ in fractions]
    bins = [[] for _ in fractions]
    ordered = sorted(groups, key=lambda g:(-len(g), ranked_key(g,salt)))
    for group in ordered:
        gc = Counter(r['label_binary'] for r in group)
        scores = []
        for k in range(len(fractions)):
            after = [allocated[j] + (gc if j==k else Counter()) for j in range(len(fractions))]
            error = sum(((after[j][lab]-targets[j][lab])/max(1,total[lab]))**2 for j in range(len(fractions)) for lab in labels)
            scores.append((error, k))
        k = min(scores)[1]
        bins[k].extend(group)
        allocated[k].update(gc)
    return bins


def validate_partition(groups, roles, expected_rows, *, require_two_classes=True):
    expected = {r['uid'] for r in expected_rows}
    uid_role = {}
    for role, rows in roles.items():
        for row in rows:
            uid = row['uid']
            if uid in uid_role:
                raise ValueError('UID in more than one role: '+uid)
            uid_role[uid] = role
    if set(uid_role) != expected:
        raise ValueError('Unexpected omissions or additions: missing='+str(len(expected-set(uid_role))))
    for group in groups:
        nonexcluded = {uid_role[r['uid']] for r in group if uid_role[r['uid']] != 'excluded'}
        if len(nonexcluded) > 1:
            raise ValueError('Component crossing roles: '+group[0]['uid'])
    if require_two_classes:
        for role in ('train','validation','test'):
            if role in roles and {r['label_binary'] for r in roles[role]} != {'0','1'}:
                raise ValueError(f'{role} does not contain both classes')
    return True


def p0_plan(by_ds):
    group_roles = {'train':[], 'validation':[], 'test':[]}
    groups_by_ds = {}
    for ds in COURSE:
        groups = build_components(by_ds[ds]); groups_by_ds[ds] = groups
        if ds == 'M-AILABS':
            if len(groups) != 4 or any(len(g)!=80 for g in groups):
                raise ValueError('Unexpected M-AILABS component shape')
            # With only 4 real-only groups, 2/1/1 is the sole sensible 3-way allocation shape.
            ordered = sorted(groups,key=lambda g:ranked_key(g,SEED+ds))
            chunks = [ordered[:2],ordered[2:3],ordered[3:]]
            partitions = [[r for g in part for r in g] for part in chunks]
        else:
            partitions = assign_grouped(groups, salt=SEED+ds)
        for role, part in zip(group_roles, partitions):
            group_roles[role].extend(part)
    pooled = [g for ds in COURSE for g in groups_by_ds[ds]]
    validate_partition(pooled, group_roles, [r for ds in COURSE for r in by_ds[ds]])
    return group_roles, groups_by_ds


def p1_plan(by_ds, groups, generator):
    target_groups = [g for g in groups if any(r['label_binary']=='1' and r['generator_or_attack']==generator for r in g)]
    available = [g for g in groups if g not in target_groups]
    if not target_groups or not available:
        raise ValueError('Missing held-out or available groups')
    available_train, available_val = assign_grouped(available, fractions=(.8,.2), salt=SEED+'p1'+generator)
    target = [r for g in target_groups for r in g]
    test = [r for r in target if r['label_binary']=='0' or r['generator_or_attack']==generator]
    excluded = [r for r in target if r['label_binary']=='1' and r['generator_or_attack']!=generator]
    roles={'train':available_train,'validation':available_val,'test':test,'excluded':excluded}
    validate_partition(groups, roles, by_ds['CodecFake'])
    if any(r['generator_or_attack']==generator and r['label_binary']=='1' for r in available_train+available_val):
        raise ValueError('Held-out generator leaked into train/validation')
    return roles


def p2_plan(source, target, by_ds):
    groups=build_components(by_ds[source])
    train, val=assign_grouped(groups, fractions=(.8,.2), salt=SEED+'p2'+source)
    roles={'train':train,'validation':val,'test':by_ds[target]}
    validate_partition(groups, {'train':train,'validation':val}, by_ds[source])
    if {r['dataset'] for r in roles['train']+roles['validation']} != {source}:
        raise ValueError('P2 source only invariant violated')
    if {r['dataset'] for r in roles['test']} != {target}:
        raise ValueError('P2 target only invariant violated')
    return roles


def summarize(roles):
    out={}
    for k,rs in roles.items():
        out[k] = count(rs)
        out[k]['datasets'] = dict(sorted(Counter(r['dataset'] for r in rs).items()))
        out[k]['generators_fake'] = dict(sorted(Counter(r['generator_or_attack'] for r in rs if r['label_binary']=='1').items()))
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default=os.environ.get('DATA_DIR') or '.')
    args=ap.parse_args()
    root=Path(args.root).expanduser().resolve()
    master=root/'_integration/manifests/master_manifest_v1.csv'
    if not master.is_file() or master.is_symlink():
        raise SystemExit('BLOCK: master manifest missing/unsafe')
    actual=hashlib.sha256(master.read_bytes()).hexdigest()
    if actual!=EXPECTED_SHA:
        raise SystemExit('BLOCK: master SHA mismatch: '+actual)
    with master.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        required={'uid','dataset','label_binary','source_group_id','speaker_id','generator_or_attack'}
        if not required.issubset(reader.fieldnames or []):
            raise SystemExit('BLOCK: required columns missing')
        allrows=list(reader)
    if len(allrows)!=3310 or len({r['uid'] for r in allrows})!=3310:
        raise SystemExit('BLOCK: unexpected master rows or duplicate uid')
    course=[r for r in allrows if r['dataset'] in COURSE]
    if len(course)!=1520 or count(course)!={'real':920,'fake':600,'total':1520}:
        raise SystemExit('BLOCK: unexpected course pool')
    if any(r['label_binary'] not in ('0','1') for r in course):
        raise SystemExit('BLOCK: invalid labels')
    by_ds={ds:sorted((r for r in course if r['dataset']==ds),key=lambda r:r['uid']) for ds in COURSE}
    plans={}
    p0,components=p0_plan(by_ds)
    plans['P0_grouped_course']={'roles':p0,'notes':['Cross-dataset identity/ancestry not verified.', 'M-AILABS has 4 real-only components of 80; 2/1/1 allocation.']}
    code_groups=components['CodecFake']
    generators=sorted({r['generator_or_attack'] for r in by_ds['CodecFake'] if r['label_binary']=='1'})
    if len(generators)!=3:
        raise SystemExit('BLOCK: expected 3 CodecFake generators, found '+repr(generators))
    for g in generators:
        plans['P1_LOSO_'+g]={'roles':p1_plan(by_ds,code_groups,g), 'notes':['Purged nontarget fake samples excluded from evaluation.', 'Strict within-CodecFake source/speaker grouping by recorded IDs; cross-dataset provenance not asserted.','No test model scores evaluated.']}
    for src,tgt in (('ASVspoof5','CodecFake'),('CodecFake','ASVspoof5')):
        plans['P2_'+src+'_to_'+tgt]={'roles':p2_plan(src,tgt,by_ds), 'notes':['Target dataset is NEVER used for fitting/selection.','Cross-dataset speaker and recording ancestry overlap UNKNOWN.']}
    report_dir=root/'_integration/reports/protocol_planning'
    report_dir.mkdir(parents=True,exist_ok=True)
    output=report_dir/'protocol_split_candidates_v1.json'
    if output.exists() or output.is_symlink():
        raise SystemExit('BLOCK: output already exists; not overwriting: '+str(output))
    payload={
        'status':'CANDIDATES_ONLY_NOT_LOCKED',
        'master_sha256':actual,
        'seed':SEED,
        'generator':'plan_voice_protocol_splits_v1.py',
        'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'warnings':['No proven speaker/source ancestry independence across datasets.', 'Greedy grouping is deterministic, not optimal or a statistical significance guarantee.', 'Test labels used ONLY for structural candidate feasibility. No test model scores were accessed.', 'Do not train, tune or evaluate on these candidates until protocol and governance are locked.'],
        'candidates':{}
    }
    print('=== DOCUMENT B — DETERMINISTIC SPLIT CANDIDATES v1 ===')
    print('Mode: STRUCTURAL PLANNING ONLY; NO MODEL, NO PROTOCOL LOCK')
    print('Master SHA verified; 1520 course rows, 3310 master rows')
    for name,p in plans.items():
        roles=p['roles']
        payload['candidates'][name]={
            'roles':{role:sorted(r['uid'] for r in rs) for role,rs in roles.items()},
            'counts':summarize(roles),
            'notes':p['notes'],
        }
        print('\n'+name)
        for role,rs in roles.items():
            c=count(rs)
            print(f"  {role}: {c['total']} = {c['real']}R/{c['fake']}F")
    # Write only report; no existing research data touched.
    output.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    check=json.loads(output.read_text(encoding='utf-8'))
    if check['status']!='CANDIDATES_ONLY_NOT_LOCKED' or len(check['candidates'])!=6:
        raise SystemExit('BLOCK: candidate report verification failed')
    print('\nReport:',output.relative_to(root))
    print('Status: PASS_SPLIT_CANDIDATES_NOT_LOCKED')
    print('NEXT: inspect sample counts and provenance limitations; THEN lock evaluation_contract.yaml before training.')

if __name__=='__main__':
    main()
