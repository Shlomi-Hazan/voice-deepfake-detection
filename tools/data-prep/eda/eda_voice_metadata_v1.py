#!/usr/bin/env python3
"""Unified metadata EDA for the verified five-dataset voice manifest.

Read-only default; --write saves tables and a JSON report, never overwriting
existing files. Standard-library only; no audio files are opened or changed.
This is metadata EDA, NOT acoustic EDA or proof of no data leakage.
"""

import argparse
import os
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_SHA = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
EXPECTED = {'ASVspoof5': (300, 300), 'CodecFake': (300, 300),
            'M-AILABS': (320, 0), 'MLAAD-tiny': (395, 395),
            'PhonemeDF': (200, 800)}

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def percentage(n, d):
    return round(100*n/d, 2) if d else None

def table(rows, keys, value='count'):
    counts=Counter(tuple(r.get(k, '') for k in keys) for r in rows)
    return [dict(zip(keys, group), **{value: n}) for group, n in sorted(counts.items())]

def emit_table(title, records, limit=20):
    print(f'\n=== {title} ===')
    for r in records[:limit]:
        print(' | '.join(f'{k}={v}' for k,v in r.items()))
    if len(records)>limit:
        print(f'... {len(records)-limit} additional rows in full report')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(os.environ.get('DATA_DIR') or '.'))
    p.add_argument('--write', action='store_true')
    args=p.parse_args()
    root=args.root.expanduser().resolve()
    manifest=root/'_integration/manifests/master_manifest_v1.csv'
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    sha=digest(manifest)
    if sha!=EXPECTED_SHA:
        raise ValueError(f'Unexpected manifest SHA-256: {sha}; expected {EXPECTED_SHA}')
    with manifest.open(newline='', encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=3310 or len({r['uid'] for r in rows})!=3310:
        raise ValueError('Unexpected row count or duplicate UID')
    if {r['dataset'] for r in rows}!=set(EXPECTED):
        raise ValueError('Unexpected dataset list')
    if any(r['label'] not in ('bonafide','spoof') for r in rows):
        raise ValueError('Unexpected class label')
    for ds,(real,fake) in EXPECTED.items():
        sub=[r for r in rows if r['dataset']==ds]
        c=Counter(r['label'] for r in sub)
        if (c['bonafide'],c['spoof'])!=(real,fake):
            raise ValueError(f'{ds} unexpected label counts: {dict(c)}')

    labels=Counter(r['label'] for r in rows)
    datasets=[]
    for ds in EXPECTED:
        sub=[r for r in rows if r['dataset']==ds]
        c=Counter(r['label'] for r in sub)
        speaker_ids={r['speaker_group_id'] for r in sub if r['speaker_group_id']}
        groups=Counter(r['source_group_id'] for r in sub)
        datasets.append(dict(dataset=ds, n=len(sub), bonafide=c['bonafide'], spoof=c['spoof'],
          spoof_pct=percentage(c['spoof'],len(sub)), unique_source_groups=len(groups),
          group_size_distribution=dict(sorted(Counter(groups.values()).items())),
          known_speaker_ids=len(speaker_ids), missing_speaker_rows=sum(not r['speaker_group_id'] for r in sub),
          qa_flagged_rows=sum(bool(r['qa_flags'].strip()) for r in sub),
          qa_flagged_pct=percentage(sum(bool(r['qa_flags'].strip()) for r in sub),len(sub)),
          manual_excess_silence_rows=sum(r['manual_excess_silence'].strip().lower() in ('1','true','yes') for r in sub)))
    generators=table(rows, ['dataset','label','generator_or_attack'])
    languages=table(rows, ['dataset','label','language'])
    flags=[]
    for ds in EXPECTED:
        for label in ('bonafide','spoof'):
            sub=[r for r in rows if r['dataset']==ds and r['label']==label]
            if not sub: continue
            flagged=sum(bool(r['qa_flags'].strip()) for r in sub)
            flags.append(dict(dataset=ds,label=label,n=len(sub),flagged=flagged,
                              flagged_pct=percentage(flagged,len(sub))))
    flag_tokens=Counter()
    for r in rows:
        if r['qa_flags'].strip():
            for token in r['qa_flags'].replace('|',';').split(';'):
                token=token.strip()
                if token: flag_tokens[(r['dataset'],r['label'],token)]+=1
    flag_codes=[dict(dataset=ds,label=label,flag=token,count=n)
                for (ds,label,token),n in sorted(flag_tokens.items())]
    policies=table(rows, ['dataset','crop_policy'])
    speaker_top=[]
    for ds in EXPECTED:
        members=[r for r in rows if r['dataset']==ds and r['speaker_group_id']]
        for speaker,n in Counter(r['speaker_group_id'] for r in members).most_common(10):
            speaker_top.append(dict(dataset=ds,speaker_group_id=speaker,n=n))
    report=dict(status='PASS_METADATA_EDA',scope='metadata_only', master_manifest_sha256=sha,
       total=len(rows), labels=dict(labels), dataset_summary=datasets,
       generator_distribution=generators, language_distribution=languages,
       qa_flags_by_dataset_label=flags, qa_flag_codes=flag_codes,
       crop_policies=policies, top_10_speakers_per_dataset=speaker_top,
       warnings=[
         'This report does not inspect waveforms or establish acoustic independence.',
         'M-AILABS is entirely bonafide; pooled classification has dataset-origin confounding.',
         'MLAAD-tiny speaker IDs are unavailable in this manifest; no speaker-disjoint guarantee.',
         'QA flag definitions differ between datasets and cannot be directly compared as equivalent phenomena.',
         'Source-group IDs must remain unsplit; speaker-disjoint evaluation needs additional provenance checks.',
         'Missing language/generator values are unknown, not inferred.',
         'PhonemeDF uses independent center cuts and retains three manually reported excessive-silence excerpts.'
       ])
    print('=== UNIFIED VOICE METADATA EDA v1 ===')
    print('Root:',root)
    print('Master SHA-256:',sha)
    print('Mode:', 'WRITE REPORT' if args.write else 'READ-ONLY DRY RUN')
    print(f'Total={len(rows)} bonafide={labels["bonafide"]} spoof={labels["spoof"]}')
    emit_table('DATASET SUMMARY',datasets)
    emit_table('QA FLAGS BY DATASET AND CLASS',flags)
    emit_table('GENERATOR / ATTACK COUNTS (FIRST 20)',generators)
    emit_table('LANGUAGE COUNTS',languages)
    emit_table('CROP POLICIES',policies)
    print('\nWARNING: Flags use different dataset-specific definitions; no direct equivalence implied.')
    print('WARNING: No acoustic/perceptual near-duplicate check has been performed.')
    if not args.write:
        print('\nDRY RUN PASS: no files written. Use --write to save metadata EDA reports.')
        return
    output=root/'_integration/eda'
    files={
      output/'metadata/metadata_eda_v1.json':('json',report),
      output/'metadata/dataset_summary_v1.csv':('csv',datasets),
      output/'metadata/generator_distribution_v1.csv':('csv',generators),
      output/'metadata/language_distribution_v1.csv':('csv',languages),
      output/'metadata/qa_flags_by_class_v1.csv':('csv',flags),
      output/'metadata/qa_flag_codes_v1.csv':('csv',flag_codes),
      output/'acoustic/crop_policies_v1.csv':('csv',policies),
      output/'metadata/speaker_top10_v1.csv':('csv',speaker_top),
    }
    present=[str(path) for path in files if path.exists()]
    if present: raise FileExistsError('Refusing to overwrite existing files: '+', '.join(present))
    output.mkdir(parents=True,exist_ok=True)
    for path,(kind,content) in files.items():
        with path.open('x',newline='',encoding='utf-8') as f:
            if kind=='json':
                json.dump(content,f,ensure_ascii=False,indent=2)
                f.write('\n')
            else:
                fields=list(content[0]) if content else []
                w=csv.DictWriter(f,fieldnames=fields)
                w.writeheader()
                w.writerows(content)
        print('Saved:',path.relative_to(root),'sha256='+digest(path))
    print('Status: PASS_METADATA_EDA')

if __name__=='__main__':
    try: main()
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}')
        raise SystemExit(1)
