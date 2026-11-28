#!/usr/bin/env python3
"""Verify and freeze a Stage-1 M0 baseline split (NOT the whole research primary protocol).

From Recordings/:
  python3 _integration/scripts/validation/prepare_stage1_m0_split_v1.py --root .
  python3 _integration/scripts/validation/prepare_stage1_m0_split_v1.py --root . --write

Dry-run by default. --write creates only new files, never replaces existing ones.
No model training or Test-score access. Standard library only.
"""
import argparse
import os
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

MASTER_SHA = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
DATASETS = ('ASVspoof5', 'CodecFake', 'M-AILABS')
EXPECTED = {
    'train': (1000,580,420,{'ASVspoof5':420,'CodecFake':420,'M-AILABS':160}),
    'validation': (260,170,90,{'ASVspoof5':90,'CodecFake':90,'M-AILABS':80}),
    'test': (260,170,90,{'ASVspoof5':90,'CodecFake':90,'M-AILABS':80}),
}
COLUMNS = ('uid','dataset','label_binary','audio_path','audio_sha256','speaker_id',
           'source_group_id','generator_or_attack')

def sha(data): return hashlib.sha256(data).hexdigest()

def csv_blob(rows):
    fp=io.StringIO(newline='')
    w=csv.DictWriter(fp,fieldnames=COLUMNS,lineterminator='\n')
    w.writeheader()
    for r in rows:
        w.writerow({k:r.get(k,'') for k in COLUMNS})
    return fp.getvalue().encode('utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default=os.environ.get('DATA_DIR') or '.')
    p.add_argument('--write',action='store_true',help='Create baseline split files (never overwrite)')
    args=p.parse_args()
    root=Path(args.root).expanduser().resolve()
    master=root/'_integration/manifests/master_manifest_v1.csv'
    proposal=root/'_integration/reports/protocol_planning/protocol_split_candidates_v1.json'
    target=root/'_integration/experiments/stage1_m0/splits'
    print('\n=== STAGE 1 / M0 — BASELINE SPLIT FREEZE ===')
    print('Mode:', 'WRITE NEW FILES' if args.write else 'READ-ONLY PREVIEW')
    if not master.is_file() or not proposal.is_file():
        raise SystemExit('BLOCKED: master manifest or protocol candidate JSON is missing')
    master_bytes=master.read_bytes()
    if sha(master_bytes)!=MASTER_SHA:
        raise SystemExit('BLOCKED: master hash differs from known approved snapshot')
    rows=list(csv.DictReader(io.StringIO(master_bytes.decode('utf-8-sig'))))
    if len(rows)!=3310 or not set(COLUMNS).issubset(rows[0]):
        raise SystemExit('BLOCKED: master schema/count mismatch')
    by_id={r['uid']:r for r in rows}
    if len(by_id)!=3310:
        raise SystemExit('BLOCKED: duplicate UIDs in master')
    course={uid:r for uid,r in by_id.items() if r['dataset'] in DATASETS}
    if len(course)!=1520:
        raise SystemExit('BLOCKED: 1,520 course clips not found')
    prop=json.loads(proposal.read_text(encoding='utf-8'))
    if prop.get('master_sha256')!=MASTER_SHA or prop.get('status')!='CANDIDATES_ONLY_NOT_LOCKED':
        raise SystemExit('BLOCKED: candidate metadata does not match approved origin')
    roles=prop['candidates']['P0_grouped_course']['roles']
    if set(roles)!=set(EXPECTED):
        raise SystemExit('BLOCKED: unexpected roles')
    seen={}; written={}
    src=defaultdict(set); speakers=defaultdict(set)
    for role,(nt,nr,nf,ds_expect) in EXPECTED.items():
        ids=roles[role]
        if len(ids)!=len(set(ids)):
            raise SystemExit(f'BLOCKED: duplicates within {role}')
        for uid in ids:
            if uid not in course or uid in seen:
                raise SystemExit(f'BLOCKED: unknown or duplicate cross-role UID {uid}')
            seen[uid]=role
        records=[course[uid] for uid in ids]
        cc=Counter(r['label_binary'] for r in records)
        ds=Counter(r['dataset'] for r in records)
        if (len(records),cc['0'],cc['1'])!=(nt,nr,nf) or dict(ds)!=ds_expect:
            raise SystemExit(f'BLOCKED: {role} expected counts differ')
        for row in records:
            dataset=row['dataset']
            group=row['source_group_id'].strip()
            if not group:
                raise SystemExit(f'BLOCKED: missing source_group_id: {row["uid"]}')
            src[(dataset,group)].add(role)
            sid=row['speaker_id'].strip()
            if sid: speakers[(dataset,sid)].add(role)
        written[f'{role}.csv']=csv_blob(records)
        print(f' {role:10} {nt:4} clips | Real {nr:3} | Fake {nf:3} | datasets {dict(ds)}')
    if set(seen)!=set(course):
        raise SystemExit('BLOCKED: course clip omitted from split')
    if any(len(v)>1 for v in src.values()):
        raise SystemExit('BLOCKED: recorded source group crosses split roles')
    if any(len(v)>1 for v in speakers.values()):
        raise SystemExit('BLOCKED: known speaker crosses split roles within dataset')
    contract={
      'schema':'stage1_m0_baseline_split_contract_v1',
      'status':'STAGE1_BASELINE_SPLIT_FROZEN_NOT_FULL_RESEARCH_PROTOCOL',
      'research_protocol':'P0_grouped_course',
      'purpose':'Stage 1 MFCC + Logistic Regression baseline only; not an unseen-generator claim',
      'master_sha256':MASTER_SHA,
      'candidate_json_sha256':sha(proposal.read_bytes()),
      'split_seed':prop['seed'],
      'counts':{role:{'total':n,'real':r,'fake':f,'datasets':ds} for role,(n,r,f,ds) in EXPECTED.items()},
      'split_files_sha256':{filename:sha(blob) for filename,blob in written.items()},
      'fit_policy':'Fit preprocessing and Logistic Regression on train only.',
      'selection_policy':'Choose model hyperparameters and a fixed decision threshold using validation only.',
      'test_policy':'Do not inspect test scores or labels for model selection; one final sealed M0 test evaluation.',
      'metrics':{'primary':'EER (continuous fake-high scores)','secondary':['Real recall','Fake recall','Macro-F1 at validation-chosen threshold']},
      'known_limitations':[
        'ASVspoof5 dev protocol did not establish individual original-recording ancestry; source_group_id is per selected audio_id.',
        'Cross-dataset speaker/source overlap and acoustic near-duplicates remain unverified.',
        'M-AILABS supplies only bonafide samples, introducing dataset-label confounding.',
        'Only one 80-clip M-AILABS speaker-connected group occurs in each validation and test role.',
        'No claim of source-independent, unseen-generator or cross-dataset generalization follows from this P0 baseline.'
      ],
      'note':'The overall research primary endpoint and other experiment protocols remain separately governed by Document B.'
    }
    written['stage1_m0_split_contract_v1.json']=(json.dumps(contract,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    print('Documented within-dataset source overlaps: 0; speaker overlaps: 0')
    print('Known provenance unknowns and M-AILABS confounding preserved in contract.')
    print('Output directory:',target)
    if args.write:
        target.mkdir(parents=True,exist_ok=True)
        for filename,blob in written.items():
            path=target/filename
            if path.exists():
                if path.read_bytes()!=blob:
                    raise SystemExit(f'BLOCKED: existing file differs, refusing overwrite: {path}')
                print('VERIFIED EXISTING:',filename)
            else:
                with path.open('xb') as f: f.write(blob)
                print('CREATED:',filename)
        print('Status: PASS_STAGE1_M0_SPLIT_FILES_FROZEN')
    else:
        print('Status: PASS_STAGE1_M0_SPLIT_PREVIEW_NOT_WRITTEN')
    print('NO TRAINING. NO TEST SCORES.')

if __name__=='__main__':
    main()
