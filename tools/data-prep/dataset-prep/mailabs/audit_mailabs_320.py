#!/usr/bin/env python3
"""Read-only full decode and 4s center-window QA for selected M-AILABS WAVs.

Run in M-AILABS root after prepare_mailabs_320.py --extract.
Requires numpy and soundfile. Writes ONLY QA CSV/JSON under mailabs_sample/qa/.
Never overwrites existing QA outputs. Does not crop or alter source audio.
"""
from __future__ import annotations
import csv, hashlib, json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT=Path('mailabs_sample')
MANIFEST=ROOT/'selection_manifest.csv'
SOURCE=ROOT/'wav_original'
QA=ROOT/'qa'
OUT=QA/'audio_qa.csv'
REPORT=QA/'audio_qa_summary.json'
SR=16000
N=4*SR
FIELDS=['sample_id','speaker','book','locale','source_duration_s','center_start_s','center_end_s','rms_full','rms_center','peak_full','peak_center','center_near_full_pct','center_energy_active_pct','center_low_energy_pct','center_longest_low_energy_s','source_sha256','issue']

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def rms(a):
    b=a.astype(np.float64)
    return float(np.sqrt(np.mean(b*b)))

def metrics(r):
    path=SOURCE/f"{r['sample_id']}.wav"
    if not path.is_file():
        raise ValueError(f'Missing WAV: {path}')
    x,sr=sf.read(path,dtype='float32',always_2d=False)
    if x.ndim != 1 or sr != SR:raise ValueError(f'Invalid format: {path} {sr}Hz shape={x.shape}')
    if not np.all(np.isfinite(x)):raise ValueError(f'Nonfinite samples: {path}')
    if len(x)<N:raise ValueError(f'Audio shorter than 4s: {path}')
    expected=int(r['source_frames'])
    if expected!=len(x):raise ValueError(f'Frame count changed: {path}: {len(x)} != {expected}')
    start=(len(x)-N)//2
    y=x[start:start+N]
    if len(y)!=N:raise ValueError('Bad crop size')
    # Heuristic ONLY: 20ms frame RMS relative to the clip's peak frame RMS;
    # NOT VAD, does not prove speech/silence.
    frames=y.reshape(200,320)
    energies=np.sqrt(np.mean(frames.astype(np.float64)**2,axis=1))
    top=float(np.max(energies))
    active=energies>max(0.003,top*0.12)
    low=~active
    longest=0;run=0
    for flag in low:
        run=run+1 if flag else 0
        longest=max(longest,run)
    results={
        'sample_id':r['sample_id'],'speaker':r['speaker'],'book':r['book'],'locale':r['locale'],
        'source_duration_s':round(len(x)/sr,6),'center_start_s':round(start/sr,6),
        'center_end_s':round((start+N)/sr,6),'rms_full':round(rms(x),8),
        'rms_center':round(rms(y),8),'peak_full':round(float(np.max(np.abs(x))),7),
        'peak_center':round(float(np.max(np.abs(y))),7),
        'center_near_full_pct':round(float(np.mean(np.abs(y)>=0.999))*100,6),
        'center_energy_active_pct':round(float(np.mean(active))*100,3),
        'center_low_energy_pct':round(float(np.mean(low))*100,3),
        'center_longest_low_energy_s':round(longest*0.02,3),
        'source_sha256':sha(path),
        'issue':''
    }
    # flags for review, not grounds for automatic deletion.
    flags=[]
    if results['rms_center']<0.005:flags.append('very_low_center_rms')
    if results['center_energy_active_pct']<40:flags.append('low_energy_activity')
    if results['center_longest_low_energy_s']>=1.5:flags.append('long_low_energy_run')
    if results['center_near_full_pct']>0.1:flags.append('near_full_samples')
    results['issue']=';'.join(flags)
    return results

def main():
    if not MANIFEST.exists():sys.exit(f'Missing manifest: {MANIFEST}')
    if OUT.exists() or REPORT.exists():sys.exit('QA output already exists. Refusing overwrite.')
    with MANIFEST.open(encoding='utf-8',newline='') as f: records=list(csv.DictReader(f))
    if len(records)!=320 or len({r['sample_id'] for r in records})!=320:sys.exit('Expected 320 unique manifest entries')
    existing={p.name for p in SOURCE.glob('*.wav')}
    expected={r['sample_id']+'.wav' for r in records}
    if existing!=expected:
        sys.exit(f'Missing {len(expected-existing)}; unexpected {len(existing-expected)} WAVs; examples: {list(expected-existing)[:3]}, {list(existing-expected)[:3]}')
    results=[];errors=[]
    for i,r in enumerate(records,1):
        try:results.append(metrics(r))
        except Exception as e:errors.append({'sample_id':r['sample_id'],'error':str(e)})
        if i%40==0:print(f'{i}/320 fully decoded',flush=True)
    if errors:
        print(json.dumps({'status':'FAIL','errors':errors[:20],'error_count':len(errors)},indent=2))
        sys.exit('QA failed: no report files written.')
    QA.mkdir(parents=True,exist_ok=True)
    with OUT.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(results)
    counts=Counter(r['speaker'] for r in results)
    flagged=[r['sample_id'] for r in results if r['issue']]
    summary={
        'status':'PASS_FULL_DECODE',
        'files':len(results),'speakers':dict(counts),'books':len({(r['speaker'],r['book']) for r in results}),
        'sample_rate':SR,'channels':1,'target_samples_per_file':N,
        'source_manifest_sha256':sha(MANIFEST),
        'source_duration_s':{'min':round(min(r['source_duration_s'] for r in results),3),'median':round(float(np.median([r['source_duration_s'] for r in results])),3),'max':round(max(r['source_duration_s'] for r in results),3)},
        'center_rms':{'min':round(min(r['rms_center'] for r in results),6),'median':round(float(np.median([r['rms_center'] for r in results])),6),'max':round(max(r['rms_center'] for r in results),6)},
        'center_energy_active_pct':{'min':min(r['center_energy_active_pct'] for r in results),'median':round(float(np.median([r['center_energy_active_pct'] for r in results])),2),'max':max(r['center_energy_active_pct'] for r in results)},
        'longest_low_energy_s_max':max(r['center_longest_low_energy_s'] for r in results),
        'max_center_near_full_pct':max(r['center_near_full_pct'] for r in results),
        'flagged_for_review_count':len(flagged),'flagged_example_ids':flagged[:25],
        'note':'Energy activity uses a relative frame RMS heuristic, NOT voice activity detection. No files cropped, normalized, or modified. Review is not automatic rejection.'
    }
    REPORT.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('\n=== M-AILABS FULL AUDIO QA ===')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print(f'Per-file CSV: {OUT}\nSummary: {REPORT}')
if __name__=='__main__':main()
