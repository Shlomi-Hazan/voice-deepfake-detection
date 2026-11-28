#!/usr/bin/env python3
"""Read-only audit: CodecFake original pair selection -> crop manifest -> pinned master.

Run from Recordings:
  python3 _integration/scripts/validation/audit_codecfake_source_ancestry_v1.py --root .

No audio/manifest writes, no split lock, no model scores.
"""
import argparse
import os
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

PINNED = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
GENERATORS = {'dac','funcodec','speech_tokenizer'}
PREFIXES = {
    'dac':'descript-audio-codec-16khz+',
    'funcodec':'funcodec-funcodec_en_libritts-16k-gr1nq32ds320+',
    'speech_tokenizer':'SpeechTokenizer+',
}

def load(path, fields, expected):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f'Missing/nonregular manifest: {path}')
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        missing=set(fields)-set(reader.fieldnames or ())
        if missing: raise ValueError(f'{path}: missing columns {sorted(missing)}')
        data=list(reader)
    if len(data)!=expected: raise ValueError(f'{path}: expected {expected}, found {len(data)}')
    return data

def ensure(condition, message, problems):
    if not condition: problems.append(message)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',default=os.environ.get('DATA_DIR') or '.')
    args=ap.parse_args()
    root=Path(args.root).expanduser().resolve()
    masterpath=root/'_integration/manifests/master_manifest_v1.csv'
    pairpath=root/'CodecFake/codecfake_sample/pair_manifest.csv'
    croppath=root/'CodecFake/codecfake_sample/crop_manifest_4s_paired_center_v1.csv'
    print('\n=== CODECFAKE SOURCE ANCESTRY AUDIT v1 ===')
    print('READ ONLY | pair selection -> crop metadata -> immutable master')
    if not masterpath.is_file() or masterpath.is_symlink(): raise SystemExit('BLOCKED: master missing')
    sha=hashlib.sha256(masterpath.read_bytes()).hexdigest()
    if sha!=PINNED: raise SystemExit(f'BLOCKED: master SHA mismatch: {sha}')
    print('Master SHA: PASS')
    try:
        pairs=load(pairpath,('pair_id','source_id','speaker_id','codec','real_zip_member','fake_zip_member','real_output','fake_output'),300)
        crops=load(croppath,('pair_id','source_id','speaker_id','codec','label','input_filename','output_filename','crop_start_sample','crop_end_sample'),600)
        masters=[r for r in load(masterpath,('uid','dataset','pair_id','source_id','source_group_id','speaker_id','label_binary','generator_or_attack','audio_path','source_manifest_path','source_manifest_row'),3310) if r['dataset']=='CodecFake']
    except ValueError as e:
        raise SystemExit('BLOCKED: '+str(e))
    problems=[]
    ensure(len(masters)==600,f'Expected 600 CodecFake master rows, got {len(masters)}',problems)
    pids=[x['pair_id'] for x in pairs]
    sids=[x['source_id'] for x in pairs]
    ensure(len(set(pids))==300,'Pair IDs are not unique',problems)
    ensure(len(set(sids))==300,'Original source IDs are not unique among selected pairs',problems)
    ensure(Counter(x['codec'] for x in pairs)=={g:100 for g in GENERATORS},'Expected 100 pairs per generator',problems)
    originals={}
    bad_origin=[]
    source_speaker=defaultdict(set)
    for p in pairs:
        pid,src,sp,gen=p['pair_id'].strip(),p['source_id'].strip(),p['speaker_id'].strip(),p['codec'].strip()
        if pid in originals: continue
        originals[pid]=p
        source_speaker[src].add(sp)
        expected_speaker=re.match(r'^(p\d+)_\d+\.wav$',src)
        if not expected_speaker or expected_speaker.group(1)!=sp:
            bad_origin.append(f'{pid}: source_id/speaker mismatch: {src!r} / {sp!r}')
        if gen not in GENERATORS: bad_origin.append(f'{pid}: unknown generator {gen!r}')
        expected_real='genuine+'+src
        expected_fake=PREFIXES.get(gen,'')+src
        if Path(p['real_zip_member']).name!=expected_real: bad_origin.append(f'{pid}: real archive member does not match original source ID')
        if Path(p['fake_zip_member']).name!=expected_fake: bad_origin.append(f'{pid}: fake archive member does not match original source ID')
        if p['real_output']!=f'pair_{int(pid[-3:]):03d}_real.wav': bad_origin.append(f'{pid}: real output filename mismatch')
        if p['fake_output']!=f'pair_{int(pid[-3:]):03d}_{gen}_fake.wav': bad_origin.append(f'{pid}: fake output filename mismatch')
    ensure(not bad_origin,'Pair-selection origin conflicts: '+repr(bad_origin[:5]),problems)
    ensure(all(len(s)==1 for s in source_speaker.values()),'One source assigned multiple speakers',problems)

    cropmap=defaultdict(dict)
    for c in crops:
        pid,label=c['pair_id'].strip(),c['label'].strip().lower()
        if label in cropmap[pid]: problems.append(f'{pid}: duplicate crop label {label}')
        cropmap[pid][label]=c
        p=originals.get(pid)
        if p is None:
            problems.append(f'{pid}: crop pair is absent from selection manifest')
            continue
        for k in ('source_id','speaker_id','codec'):
            if c[k].strip()!=p[k].strip(): problems.append(f'{pid}/{label}: crop {k} differs from original selection')
        key='real_output' if label=='bonafide' else 'fake_output'
        if c['input_filename']!=p[key] or Path(c['output_filename']).name!=p[key]:
            problems.append(f'{pid}/{label}: crop filename mismatch')
    ensure(set(cropmap)==set(originals),'Crop manifest pair-set differs from pair manifest',problems)
    bad_windows=[]
    for pid,p in originals.items():
        item=cropmap.get(pid,{})
        if set(item)!={'bonafide','spoof'}:
            problems.append(f'{pid}: crop labels not one real + one fake');continue
        a,b=item['bonafide'],item['spoof']
        for key in ('crop_start_sample','crop_end_sample'):
            if a[key]!=b[key]:bad_windows.append(f'{pid}: mismatched {key}')
        try:
            if int(a['crop_end_sample'])-int(a['crop_start_sample'])!=64000:bad_windows.append(f'{pid}: not 64000-sample window')
        except ValueError:bad_windows.append(f'{pid}: invalid crop sample integer')
    ensure(not bad_windows,'Crop alignment issues: '+repr(bad_windows[:5]),problems)
    mmap=defaultdict(dict)
    for r in masters:
        pid=r['pair_id'].strip(); label=r['label_binary'].strip()
        if label in mmap[pid]:problems.append(f'{pid}: duplicate master label {label}')
        mmap[pid][label]=r
    ensure(set(mmap)==set(originals),'Master manifest pair-set differs from original selection',problems)
    source_groups=defaultdict(set)
    linked=0
    for pid,p in originals.items():
        group=mmap.get(pid,{})
        if set(group)!={'0','1'}:
            problems.append(f'{pid}: master labels not one 0 + one 1');continue
        for binary,label in (('0','bonafide'),('1','spoof')):
            r=group[binary];c=cropmap.get(pid,{}).get(label)
            if not c:continue
            for key in ('pair_id','source_id','speaker_id'):
                if r[key].strip()!=p[key].strip(): problems.append(f'{pid}/{binary}: master {key} differs from original')
            if r['source_group_id'].strip()!='CodecFake:'+p['source_id'].strip(): problems.append(f'{pid}/{binary}: master source_group_id mismatch')
            if r['generator_or_attack'].strip()!=(p['codec'] if binary=='1' else 'bonafide'):
                problems.append(f'{pid}/{binary}: master generator mismatch')
            if Path(r['audio_path']).name!=c['output_filename']:
                problems.append(f'{pid}/{binary}: master audio filename differs from crop')
            if r['source_manifest_path'].strip()!='CodecFake/codecfake_sample/crop_manifest_4s_paired_center_v1.csv':
                problems.append(f'{pid}/{binary}: unexpected master source manifest path')
            source_groups[r['source_group_id']].add(pid)
            linked+=1
    ensure(all(len(x)==1 for x in source_groups.values()),'A source group merges different original pair IDs',problems)
    print(f'Original pair manifest: {len(pairs)} pairs, {len(set(sids))} distinct original source IDs')
    print('Original source-to-speaker naming:', 'PASS' if not bad_origin else 'REVIEW')
    print('Original archive-member naming:', 'PASS' if not bad_origin else 'REVIEW')
    print('Crop manifest:',len(crops),'rows; aligned real/fake crop windows:', 'PASS' if not bad_windows else 'REVIEW')
    print('Master CodecFake rows:',len(masters),'| cross-manifest rows checked:',linked)
    print('Generator counts:',dict(sorted(Counter(p['codec'] for p in pairs).items())))
    print('Original distinct source IDs:',len(set(sids)))
    print('Distinct source groups in master:',len(source_groups))
    print('Errors:',len(problems))
    if problems:
        for p in problems[:15]:print('  ISSUE:',p)
        print('Status: REVIEW_REQUIRED_SOURCE_ANCESTRY')
        raise SystemExit(1)
    print('Status: PASS_CODEFAKE_MANIFEST_ANCESTRY')
    print('LIMITATION: Original CodecFake ZIPs were removed. This validates the surviving')
    print('selection metadata, archive-member names, crop lineage, and pinned master consistency;')
    print('it does NOT cryptographically verify deleted upstream ZIP contents or prove no')
    print('undocumented duplicate ancestry across different source IDs.')
    print('NO SPLIT LOCK. NO TRAINING.')

if __name__=='__main__': main()
