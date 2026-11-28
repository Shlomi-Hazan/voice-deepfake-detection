#!/usr/bin/env python3
"""Document B, Stage-1 / Step 0: split feasibility AUDIT ONLY.

Uses the immutable master_manifest_v1.csv; no train/validation/test split is
created, no model is trained and no Test outcome is inspected. Outputs are
exploratory metadata diagnostics, NOT admission/licensing/overlap clearance.

Run: python3 _integration/scripts/validation/audit_voice_split_feasibility_v1.py --root .
     python3 _integration/scripts/validation/audit_voice_split_feasibility_v1.py --root . --write

stdlib only. By default read-only; --write uses exclusive-create and never
modifies/overwrites existing artifacts.
"""

import argparse
import os
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_SHA = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
COURSE = ('ASVspoof5', 'CodecFake', 'M-AILABS')
EXTERNAL = ('MLAAD-tiny', 'PhonemeDF')
DATASETS = COURSE + EXTERNAL
REQ = ('uid','dataset','label','source_group_id','speaker_id','generator_or_attack','audio_sha256')


def sha256(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))
        self.size = [1]*n
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self,a,b):
        a,b = self.find(a),self.find(b)
        if a != b:
            if self.size[a] < self.size[b]: a,b=b,a
            self.p[b]=a
            self.size[a]+=self.size[b]


def counts(rows):
    c=Counter(x['label'] for x in rows)
    return {'real':c['bonafide'],'fake':c['spoof'],'total':len(rows)}


def source_components(rows, include_speaker):
    """Construct *candidate* within-dataset connected components.
    For include_speaker, only verified, nonempty speaker_id edges are added.
    No evidence for cross-dataset identities or long-recording membership.
    """
    uf=UnionFind(len(rows))
    src_seen={}
    speaker_seen={}
    for i,r in enumerate(rows):
        src=r['source_group_id']
        if src in src_seen: uf.union(i,src_seen[src])
        else: src_seen[src]=i
        sp=r['speaker_id'].strip()
        if include_speaker and sp:
            if sp in speaker_seen: uf.union(i,speaker_seen[sp])
            else: speaker_seen[sp]=i
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[uf.find(i)].append(r)
    summaries=[counts(g) for g in groups.values()]
    return {
        'components':len(groups),
        'max_component_files':max((len(g) for g in groups.values()),default=0),
        'largest_component':max(summaries,key=lambda c:c['total'],default={'real':0,'fake':0,'total':0}),
        'real_only_components':sum(c['real']>0 and not c['fake'] for c in summaries),
        'fake_only_components':sum(c['fake']>0 and not c['real'] for c in summaries),
        'mixed_components':sum(c['real']>0 and c['fake']>0 for c in summaries),
        'max_component_fraction':round(max((len(g) for g in groups.values()),default=0)/len(rows),4) if rows else 0,
    }


def generator_diagnostic(rows, dataset):
    """A strict source-disjoint holdout removes *all* files of held source groups.
    If a system occurs for every source, train Fake from other systems may be zero.
    This is a necessary count check, not sufficient for strict LOSO.
    """
    systems=sorted({r['generator_or_attack'].strip() for r in rows if r['label']=='spoof'})
    out=[]
    for sys in systems:
        fake_g=[r for r in rows if r['label']=='spoof' and r['generator_or_attack'].strip()==sys]
        sources={r['source_group_id'] for r in fake_g}
        held=[r for r in rows if r['source_group_id'] in sources]
        remaining=[r for r in rows if r['source_group_id'] not in sources]
        held_counts=counts(held)
        left_counts=counts(remaining)
        real_from_held=sum(r['label']=='bonafide' for r in held)
        out.append({
            'dataset':dataset,'generator':sys,'fake_system_n':len(fake_g),
            'source_groups_touched':len(sources),
            'held_out_all_derivatives_real':real_from_held,
            'held_out_all_derivatives_fake':held_counts['fake'],
            'remaining_real':left_counts['real'],
            'remaining_fake':left_counts['fake'],
            'necessary_both_classes_in_remaining':left_counts['real']>0 and left_counts['fake']>0,
            'source_matched_real_for_system':real_from_held,
            'strict_LOSO_status':'COUNT_ONLY_POSSIBLE' if left_counts['real']>0 and left_counts['fake']>0 and real_from_held>0 else 'BLOCKED_OR_LIMITED',
            'limitation':'Counts only; speaker separation, source ancestry, minimum sample size and leakage unresolved',
        })
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(os.environ.get('DATA_DIR') or '.'))
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    root=args.root.expanduser().resolve()
    path=root/'_integration/manifests/master_manifest_v1.csv'
    outdir=root/'_integration/eda'
    outputs=[outdir/'provenance/split_feasibility_by_dataset_v1.csv',
             outdir/'provenance/split_feasibility_by_generator_v1.csv',
             outdir/'provenance/split_feasibility_summary_v1.json']
    print('=== DOCUMENT B — SPLIT FEASIBILITY AUDIT v1 ===')
    print('Root:',root)
    print('Mode:', 'WRITE' if args.write else 'READ-ONLY DRY RUN')
    actual=sha256(path)
    print('Master SHA-256:', actual)
    if actual != EXPECTED_SHA:
        raise ValueError('Master manifest hash differs from the approved v1 manifest; no further audit allowed')
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        missing=set(REQ)-set(reader.fieldnames or ())
        if missing: raise ValueError(f'Missing required columns: {sorted(missing)}')
        rows=list(reader)
    if len(rows)!=3310: raise ValueError(f'Expected 3310 rows, got {len(rows)}')
    ids=[r['uid'] for r in rows]
    if len(set(ids))!=len(ids): raise ValueError('Duplicate UID')
    if set(r['dataset'] for r in rows)!=set(DATASETS): raise ValueError('Unexpected dataset names')
    if set(r['label'] for r in rows)!={'bonafide','spoof'}: raise ValueError('Unexpected label convention')
    if any(not r['source_group_id'].strip() for r in rows): raise ValueError('Blank source_group_id')
    if len(set(r['audio_sha256'] for r in rows))!=len(rows): raise ValueError('Duplicate cropped SHA')
    per_dataset=defaultdict(list)
    for r in rows: per_dataset[r['dataset']].append(r)

    ds_out=[]
    gen_out=[]
    for ds in DATASETS:
        subset=per_dataset[ds]
        c=counts(subset)
        speakers={r['speaker_id'].strip() for r in subset if r['speaker_id'].strip()}
        unknown=sum(not r['speaker_id'].strip() for r in subset)
        src=source_components(subset,include_speaker=False)
        # speaker union is a *candidate* restricted to provided IDs in same dataset.
        sp=source_components(subset,include_speaker=True)
        systems=sorted({r['generator_or_attack'].strip() for r in subset if r['label']=='spoof'})
        has_valid_sp=(unknown==0)
        status='NOT_VERIFIED' if unknown or sp['max_component_fraction']>=.5 or len(speakers)<2 else 'STRUCTURAL_COUNTS_ONLY'
        report={
            'dataset':ds,'role':'course' if ds in COURSE else 'external_conditional',
            'real':c['real'],'fake':c['fake'],'total':c['total'],
            'source_groups':len(set(r['source_group_id'] for r in subset)),
            'known_speaker_ids':len(speakers),'missing_speaker_rows':unknown,
            'all_speaker_ids_present':has_valid_sp,
            'generator_count_spoof':len(systems),
            'source_only_components':src['components'],
            'source_only_max_files':src['max_component_files'],
            'source_only_mixed_components':src['mixed_components'],
            'source_plus_speaker_components_candidate':sp['components'],
            'source_plus_speaker_max_files_candidate':sp['max_component_files'],
            'source_plus_speaker_max_fraction_candidate':sp['max_component_fraction'],
            'source_plus_speaker_real_only_components_candidate':sp['real_only_components'],
            'source_plus_speaker_fake_only_components_candidate':sp['fake_only_components'],
            'source_plus_speaker_mixed_components_candidate':sp['mixed_components'],
            'speaker_disjoint_claim':'UNVERIFIED' if status=='NOT_VERIFIED' else 'POTENTIALLY_FEASIBLE_NEEDS_PROVENANCE',
        }
        ds_out.append(report)
        gen_out.extend(generator_diagnostic(subset,ds))
        print(f'\n{ds} ({report["role"]}): Real={c["real"]} Fake={c["fake"]} groups={report["source_groups"]} generators={len(systems)}')
        print(f'  Known speaker IDs={len(speakers)} | missing speaker rows={unknown}')
        print(f'  Source-only components={src["components"]}, max files/component={src["max_component_files"]}')
        print(f'  Source+speaker candidate components={sp["components"]}, max={sp["max_component_files"]} files ({100*sp["max_component_fraction"]:.1f}%)')
        print(f'  Speaker-disjoint: {report["speaker_disjoint_claim"]}; speaker namespaces/cross-dataset identity NOT verified')
        if not c['fake']:
            print('  Single class: no standalone EER or within-dataset Real/Fake model evaluation')
        g=[z for z in gen_out if z['dataset']==ds]
        if g:
            ok=sum(z['strict_LOSO_status']=='COUNT_ONLY_POSSIBLE' for z in g)
            print(f'  System holdout: {ok}/{len(g)} count-only candidates retaining both classes and matched Real after source exclusion')
            for z in g:
                print('   ',z['generator'],f'fake_system={z["fake_system_n"]}, matched_real={z["source_matched_real_for_system"]}, train_left={z["remaining_real"]}R/{z["remaining_fake"]}F',z['strict_LOSO_status'])

    a=counts(per_dataset['ASVspoof5'])
    b=counts(per_dataset['CodecFake'])
    p2=[
        {'source_train':'ASVspoof5','target_held_out':'CodecFake',
         'source_real':a['real'],'source_fake':a['fake'],'target_real':b['real'],'target_fake':b['fake'],
         'status':'COUNTS_PASS_PROVENANCE_UNKNOWN'},
        {'source_train':'CodecFake','target_held_out':'ASVspoof5',
         'source_real':b['real'],'source_fake':b['fake'],'target_real':a['real'],'target_fake':a['fake'],
         'status':'COUNTS_PASS_PROVENANCE_UNKNOWN'},
    ]
    print('\nP2 Cross-Dataset (Course-Only) counts:')
    for item in p2:
        print(f'  {item["source_train"]} -> {item["target_held_out"]}: train {item["source_real"]}R/{item["source_fake"]}F, target {item["target_real"]}R/{item["target_fake"]}F; PROVENANCE UNKNOWN')
    print('\nDECISION: NO PROTOCOL LOCK. This audit provides necessary counts, not sufficient independence evidence.')
    print('Known limitations: nonidentical audio hashes do not rule out shared speaker, long-recording ancestry, near duplicates or SSL pretraining overlap.')
    print('MLAAD-tiny / PhonemeDF remain conditional external candidates: G1-G7 are NOT cleared by this audit.')
    output={
        'schema_version':'split_feasibility_v1', 'master_manifest_sha256':actual,
        'status':'DESCRIPTIVE_AUDIT_ONLY_NO_SPLIT',
        'scope':{'course':list(COURSE),'external_conditional':list(EXTERNAL)},
        'course_total':counts([r for r in rows if r['dataset'] in COURSE]),
        'all_data_total':counts(rows),
        'by_dataset':ds_out,'by_generator':gen_out,'P2_course_only_directions':p2,
        'protocol_lock':'NOT_DONE',
        'open_gates':[
            'Validate true source ancestry and long-recording segment associations',
            'Validate speaker-id semantics and potential cross-dataset speaker matches',
            'Assess P0 group feasibility across the course datasets using verified relations',
            'Assess P1 strict LOSO under source AND speaker conditions, real controls and size',
            'Confirm P2 source-speaker and near-duplicate independence beyond exact hash',
            'Specify EER unit tests and lock evaluation contract before any model scores',
            'External datasets remain subject to G1-G7 license/access/provenance gates'
        ],
    }
    if args.write:
        for p in outputs:
            if p.exists(): raise FileExistsError(f'Existing file (never overwrite): {p}')
        if not outdir.is_dir(): raise FileNotFoundError(f'Expected EDA dir missing: {outdir}')
        for path_out,table in [(outputs[0],ds_out),(outputs[1],gen_out)]:
            if not table: raise ValueError(f'No data for {path_out}')
            with path_out.open('x',newline='',encoding='utf-8') as f:
                wr=csv.DictWriter(f,fieldnames=list(table[0]));wr.writeheader();wr.writerows(table)
            print('Saved:',path_out,'sha256=',sha256(path_out))
        with outputs[2].open('x',encoding='utf-8') as f:
            json.dump(output,f,ensure_ascii=False,indent=2)
            f.write('\n')
        print('Saved:',outputs[2],'sha256=',sha256(outputs[2]))
    else:
        print('DRY RUN PASS: no files written. Use --write after reviewing outputs.')
    print('Status: PASS_SPLIT_FEASIBILITY_DESCRIPTIVE')


if __name__=='__main__':
    main()
