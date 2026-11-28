#!/usr/bin/env python3
"""Replace four short ASVspoof5 Development samples while preserving provenance.

Run from the ASVspoof5 directory containing the three flac_D_*.tar files,
ASVspoof5_protocols.tar.gz, and asvspoof5_sample/. Requires soundfile.

This script NEVER rewrites selection_manifest.csv or changes source TAR files.
It stages and verifies all four replacements before touching the active FLACs.
"""
import collections
import csv
import hashlib
import io
import json
import math
import os
import random
import shutil
import tarfile
import tempfile
from pathlib import Path

import soundfile as sf

SEED = 20261113
MIN_SEC = 4.0
# PUBLIC-COPY CHANGE: the four rejected (too short) clip IDs are not published. The original script
# hard-coded them here. Provide them in a private JSON file (a list of four ASVspoof 5 `audio_id`
# strings) and point the environment variable ASVSPOOF5_BAD_IDS_FILE at it. Everything else is unchanged.
_BAD_IDS_FILE = os.environ.get('ASVSPOOF5_BAD_IDS_FILE')
if not _BAD_IDS_FILE:
    raise SystemExit('Set ASVSPOOF5_BAD_IDS_FILE to a private JSON file listing the four rejected audio_ids '
                     '(see tools/data-prep/dataset-prep/README.md). Historical reference script.')
BAD_IDS = tuple(json.loads(Path(_BAD_IDS_FILE).read_text(encoding='utf-8')))
ARCHIVES = ('flac_D_aa.tar','flac_D_ab.tar','flac_D_ac.tar')
PROTO_FIELDS = ['speaker_id','audio_id','gender','field_4','field_5','field_6',
                'codec_condition','attack_id','label','field_10']


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def main():
    base=Path.cwd()
    root=base/'asvspoof5_sample'
    source=root/'selection_manifest.csv'
    flacs=root/'flac'
    final_manifest=root/'selection_manifest_final.csv'
    final_summary=root/'selection_summary_final.json'
    changes=root/'replacement_log.csv'
    for path in [source,base/'ASVspoof5_protocols.tar.gz',*(base/a for a in ARCHIVES)]:
        if not path.is_file(): raise SystemExit(f'Missing required input: {path}')
    if final_manifest.exists() or final_summary.exists() or changes.exists():
        raise SystemExit('Final output already exists. Refusing to run again or overwrite audit records.')
    with source.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; selected=list(reader)
    selected_by_id={r['audio_id']:r for r in selected}
    if len(selected)!=600 or len(selected_by_id)!=600:
        raise SystemExit('Original manifest does not contain 600 unique IDs.')
    for bid in BAD_IDS:
        if bid not in selected_by_id:raise SystemExit(f'Bad ID absent from selected manifest: {bid}')
        if not (flacs/(bid+'.flac')).is_file():raise SystemExit(f'Extracted FLAC missing: {bid}')
        dur=sf.info(flacs/(bid+'.flac')).duration
        if dur>=MIN_SEC:raise SystemExit(f'{bid} duration now {dur:.3f}s (not short). No changes.')
    # Parse protocol directly, rather than relying on a secondary CSV.
    with tarfile.open(base/'ASVspoof5_protocols.tar.gz','r:gz') as tf:
        src=tf.extractfile('ASVspoof5.dev.track_1.tsv')
        if src is None:raise SystemExit('Missing development TSV')
        rows=[]
        for line in io.TextIOWrapper(src,encoding='utf-8'):
            vals=line.split()
            if len(vals)!=len(PROTO_FIELDS):raise SystemExit('Unexpected protocol schema')
            rows.append(dict(zip(PROTO_FIELDS,vals)))
    selected_ids=set(selected_by_id)
    retained=[r for r in selected if r['audio_id'] not in BAD_IDS]
    used_speakers={r['speaker_id'] for r in retained}
    rng=random.Random(SEED+202)
    candidates={}
    for bid in BAD_IDS:
        old=selected_by_id[bid]
        pool=[r for r in rows if r['audio_id'] not in selected_ids
              and r['label']==old['label']
              and r['attack_id']==old['attack_id']
              and r['codec_condition']==old['codec_condition']
              and r['gender']==old['gender']]
        # For diversity, prefer previously unseen speakers. Randomized tie-breaking.
        rng.shuffle(pool)
        pool.sort(key=lambda r:r['speaker_id'] in used_speakers)
        if not pool:raise SystemExit(f'No eligible replacement for {bid}')
        candidates[bid]=pool[:50]
    id_to_slot={}
    for bid,pp in candidates.items():
        for r in pp:id_to_slot.setdefault(r['audio_id'],[]).append(bid)
    chosen={}
    staged={}
    with tempfile.TemporaryDirectory(prefix='asv_replacement_',dir=root) as tmp:
        tmp=Path(tmp)
        # One streaming pass through the TAR archives, no bulk extraction.
        for aname in ARCHIVES:
            if len(chosen)==len(BAD_IDS): break
            print(f'Scanning {aname} for replacement candidates...',flush=True)
            with tarfile.open(base/aname,'r|') as tar:
                for mem in tar:
                    if len(chosen)==len(BAD_IDS):break
                    if not mem.isfile():continue
                    ident=Path(mem.name).stem
                    if ident not in id_to_slot:continue
                    target_slot=next((b for b in id_to_slot[ident] if b not in chosen),None)
                    if target_slot is None:continue
                    row=next(r for r in candidates[target_slot] if r['audio_id']==ident)
                    if any(v['speaker_id']==row['speaker_id'] for v in chosen.values()):continue
                    inp=tar.extractfile(mem)
                    if inp is None:continue
                    trial=tmp/(ident+'.flac')
                    with trial.open('wb') as out:shutil.copyfileobj(inp,out)
                    try:
                        info=sf.info(trial)
                        if info.duration<MIN_SEC or info.samplerate!=16000 or info.channels!=1:
                            trial.unlink();continue
                        # Decoding check for the candidate itself.
                        with sf.SoundFile(trial) as f:
                            while True:
                                audio=f.read(32768, dtype='float32',always_2d=False)
                                if len(audio)==0:break
                                if not all(math.isfinite(float(x)) for x in audio):
                                    raise ValueError('Nonfinite audio samples')
                    except Exception as e:
                        print(f'  Skip {ident}: {e}')
                        trial.unlink(missing_ok=True);continue
                    chosen[target_slot]=row
                    staged[target_slot]=trial
                    print(f'  {target_slot} -> {ident}, {info.duration:.3f}s, {info.samplerate}Hz, speaker {row["speaker_id"]}',flush=True)
        if len(chosen)!=len(BAD_IDS):
            raise SystemExit(f'Only found {len(chosen)}/4 valid replacements. ORIGINAL 600 FILES UNCHANGED.')
        # Plan is fully validated. Write a replacement manifest and audit record.
        new_rows=[]
        for old_row in selected:
            oid=old_row['audio_id']
            if oid in chosen:
                new={**old_row}
                row=chosen[oid]
                for fld in PROTO_FIELDS: new[fld]=row[fld]
                new['source_archive_member']='flac_D/'+row['audio_id']+'.flac'
                new_rows.append(new)
            else:new_rows.append(old_row)
        if len(new_rows)!=600 or len(set(r['audio_id'] for r in new_rows))!=600:
            raise SystemExit('Internal selection integrity failed')
        orig=collections.Counter(r['label'] for r in selected)
        updated=collections.Counter(r['label'] for r in new_rows)
        orig_att=collections.Counter(r['attack_id'] for r in selected)
        updated_att=collections.Counter(r['attack_id'] for r in new_rows)
        orig_codec=collections.Counter(r['codec_condition'] for r in selected)
        updated_codec=collections.Counter(r['codec_condition'] for r in new_rows)
        if (orig!=updated or orig_att!=updated_att or orig_codec!=updated_codec):
            raise SystemExit('Balance check failed: label, attack or codec counts changed')
        rejected=root/'rejected_short_flac'
        rejected.mkdir(exist_ok=False)
        # Preserve old samples in a dedicated quarantine directory.
        for bid in BAD_IDS:
            shutil.move(str(flacs/(bid+'.flac')),str(rejected/(bid+'.flac')))
        for bid in BAD_IDS:
            new_id=chosen[bid]['audio_id']
            shutil.move(str(staged[bid]),str(flacs/(new_id+'.flac')))
        with final_manifest.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            w.writerows(sorted(new_rows,key=lambda r:r['audio_id']))
        with changes.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['old_id','new_id','label','attack_id','codec_condition','old_speaker','new_speaker','old_duration_sec','new_duration_sec'])
            for bid in BAD_IDS:
                old=selected_by_id[bid];new=chosen[bid]
                w.writerow([bid,new['audio_id'],old['label'],old['attack_id'],old['codec_condition'],old['speaker_id'],new['speaker_id'],round(sf.info(rejected/(bid+'.flac')).duration,5),round(sf.info(flacs/(new['audio_id']+'.flac')).duration,5)])
        final_files=list(flacs.glob('*.flac'))
        if len(final_files)!=600:raise SystemExit(f'Unexpected final file count {len(final_files)}')
        summary={'original_manifest_sha256':sha(source),'final_manifest_sha256':sha(final_manifest),
                 'seed_for_replacements':SEED+202,'files_count':len(final_files),
                 'labels':dict(updated),'attack_counts':dict(sorted((k,v) for k,v in updated_att.items() if k.startswith('A'))),
                 'codec_conditions':dict(orig_codec),
                 'unique_speakers':len({r['speaker_id'] for r in new_rows}),
                 'replacements':{bid:chosen[bid]['audio_id'] for bid in BAD_IDS},
                 'note':'Provenance retained. Speaker-disjoint train/test partition NOT yet established.'}
        final_summary.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('\nPASS: 600 valid extracted FLAC files, including four replacements.')
    print('Original manifest preserved:',source)
    print('Final manifest:',final_manifest)
    print('Replacement log:',changes)
    print('Summary:',final_summary)
    print('Original short files quarantined in:',rejected)
    print('IMPORTANT: Do NOT rerun prepare_asvspoof5_sample.py --extract on this folder.')

if __name__=='__main__':main()
