#!/usr/bin/env python3
"""Document B Stage 1: evidence-limited course provenance diagnostic.

Read-only by default; --write saves an auditable JSON and CSV under _integration/eda.
No split, model, or protocol-lock is created. Stdlib only.
"""

import argparse, csv, hashlib, json, os, re
from pathlib import Path
from collections import defaultdict, Counter

EXPECTED='314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
COURSE=('ASVspoof5','CodecFake','M-AILABS')
EXTERNAL=('MLAAD-tiny','PhonemeDF')

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def nonempty(x):
    x=(x or '').strip()
    return x if x.upper() not in ('','UNKNOWN','NULL','NONE','N/A','NA') else ''

def basename(x):
    x=nonempty(x)
    return Path(x).name.lower() if x else ''

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(os.environ.get('DATA_DIR') or '.'));p.add_argument('--write',action='store_true')
    a=p.parse_args();root=a.root.expanduser().resolve()
    src=root/'_integration/manifests/master_manifest_v1.csv'
    print('=== DOCUMENT B — COURSE PROVENANCE DIAGNOSTIC v1 ===')
    print('Mode:', 'WRITE' if a.write else 'READ-ONLY DRY RUN')
    sh=digest(src);print('Master SHA-256:',sh)
    if sh!=EXPECTED:raise ValueError('Master manifest hash mismatch; abort')
    with src.open(newline='',encoding='utf-8-sig') as f:
        rdr=csv.DictReader(f);cols=set(rdr.fieldnames or []);required={'uid','dataset','label','source_group_id','speaker_id','audio_sha256','source_sha256','source_id','audio_path','generator_or_attack'}
        if required-cols:raise ValueError(f'Missing columns: {sorted(required-cols)}')
        rows=list(rdr)
    if len(rows)!=3310 or len({r['uid'] for r in rows})!=3310:raise ValueError('Unexpected row count or duplicated UID')
    course=[r for r in rows if r['dataset'] in COURSE]
    if len(course)!=1520:raise ValueError('Expected course total 1520')
    samples=[]
    for ds in COURSE:
        subset=[r for r in course if r['dataset']==ds]
        sp=defaultdict(list);sources=defaultdict(list)
        for r in subset:
            if nonempty(r['speaker_id']):sp[nonempty(r['speaker_id'])].append(r)
            sources[r['source_group_id']].append(r)
        cross_label_speakers=sum(len({z['label'] for z in v})>1 for v in sp.values())
        cross_label_sources=sum(len({z['label'] for z in v})>1 for v in sources.values())
        print(f'{ds}: {len(subset)} clips, {len(sources)} source groups, {len(sp)} speaker IDs, {cross_label_speakers} mixed-label speaker IDs, {cross_label_sources} mixed-label source groups')
        samples.append({'dataset':ds,'clips':len(subset),'source_groups':len(sources),'speaker_ids':len(sp),'missing_speaker_rows':sum(not nonempty(r['speaker_id']) for r in subset),'mixed_label_source_groups':cross_label_sources,'mixed_label_speaker_ids':cross_label_speakers,'largest_source_group':max(map(len,sources.values())),'largest_speaker_group':max(map(len,sp.values()),default=0)})
    # Exact source SHA is high-precision but has limited recall for transcoding/re-synthesis.
    hashes=defaultdict(list)
    for r in rows:
        val=nonempty(r['source_sha256']).lower()
        if re.fullmatch('[a-f0-9]{64}',val):hashes[val].append(r)
    cross_hash=[]
    for h,group in hashes.items():
        ds={r['dataset'] for r in group}
        if len(ds)>1:
            cross_hash.append({'sha256':h,'datasets':';'.join(sorted(ds)),'rows':len(group)})
    # Equal speaker strings across different datasets are hints only, never identity proof.
    speaker_names=defaultdict(set)
    for r in rows:
        x=nonempty(r['speaker_id'])
        if x:speaker_names[x].add(r['dataset'])
    same_speaker_strings=[{'speaker_id':x,'datasets':';'.join(sorted(ds))} for x,ds in speaker_names.items() if len(ds)>1]
    # File basenames can be useful for M-AILABS/MLAAD ancestry; names can collide accidentally.
    names=defaultdict(set)
    for r in rows:
        candidates=[basename(r.get('source_id')),basename(r.get('audio_path')),basename(r.get('source_group_id'))]
        for n in set(candidates):
            if n.endswith(('.wav','.flac','.mp3')):names[n].add(r['dataset'])
    same_basenames=[{'basename':n,'datasets':';'.join(sorted(ds))} for n,ds in names.items() if len(ds)>1]
    print('\nCross-dataset candidate signals (not a verdict):')
    print('  Exact source SHA shared across datasets:',len(cross_hash))
    print('  Identical speaker-ID strings across datasets:',len(same_speaker_strings))
    print('  Shared audio/source WAV basenames:',len(same_basenames))
    print('  Source ancestry from long recordings: UNKNOWN')
    print('  Cross-dataset speaker identity: UNKNOWN')
    print('  Acoustic near duplicates: NOT TESTED HERE')
    print('  External rights/admission gates: NOT TESTED HERE')
    print('\nP0: grouped splits require connected source+speaker units, plus unresolved ancestry review.')
    print('P1: ASVspoof5 lacks verified matched Real by source; CodecFake candidates need speaker/ancestry review.')
    print('P2: sufficient class counts from previous audit; true provenance remains UNKNOWN.')
    data={'schema_version':'course_provenance_diagnostic_v1','master_sha256':sh,'course_total':len(course),'scope':'course-first; external candidate signals inspected only','course_dataset_summaries':samples,'cross_dataset_shared_exact_source_sha':cross_hash,'cross_dataset_same_speaker_strings':same_speaker_strings,'cross_dataset_same_audio_basenames':same_basenames,'limitations':['Speaker strings are namespaced/opaque and equality does not prove identity','Different SHA or basename does not prove independence','Long-recording ancestry, acoustic near-duplicates, true cross-dataset identities require separate evidence','No source-disjoint or speaker-disjoint split approved','No experiment protocol locked','External G1-G7 gates unverified']}
    if a.write:
        folder=root/'_integration/eda';folder.mkdir(exist_ok=True)
        path=folder/'provenance/course_provenance_diagnostic_v1.json'
        if path.exists():raise FileExistsError(path)
        with path.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,ensure_ascii=False);f.write('\n')
        print('Saved:',path,'sha256=',digest(path))
    else:print('DRY RUN PASS: no files written. Use --write only after reviewing findings.')
    print('Status: PASS_PROVENANCE_DIAGNOSTIC_DESCRIPTIVE')
if __name__=='__main__':main()
