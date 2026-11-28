#!/usr/bin/env python3
"""Crop 300 CodecFake original real/fake pairs to shared four-second windows.

Run from CodecFake directory:
  python3 convert_codecfake_pairs_4s.py --dry-run
  python3 convert_codecfake_pairs_4s.py

Uses a shared 4s center window anchored to the shorter waveform. Preserves
source audio, source manifest, pair IDs and provenance. Never overwrites WAVs.
Requires numpy and soundfile.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 16000
N = 4 * RATE
BASE = Path('codecfake_sample')
SOURCE = BASE / 'wav_original_pairs'
MANIFEST = BASE / 'pair_manifest.csv'
DEST = BASE / 'wav_4s_paired_center_v1'
OUTMANIFEST = BASE / 'crop_manifest_4s_paired_center_v1.csv'
SUMMARY = BASE / 'crop_summary_4s_paired_center_v1.json'
FIELDS = ['pair_id','source_id','speaker_id','codec','label','input_filename','output_filename',
          'source_frames','crop_start_sample','crop_end_sample','crop_start_s','crop_end_s','sample_rate',
          'crop_rms','crop_near_full_fraction','other_member_duration_diff_ms']

def load_audio(path):
    audio, sr = sf.read(str(path), dtype='float32', always_2d=True)
    if sr != RATE or audio.shape[1] != 1 or len(audio) < N or not np.isfinite(audio).all():
        raise ValueError(f'Invalid 16kHz mono >=4s audio: {path} sr={sr} channels={audio.shape[1]} frames={len(audio)}')
    return audio[:,0]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if not MANIFEST.is_file() or not SOURCE.is_dir():
        raise SystemExit('Missing pair_manifest.csv or wav_original_pairs/; run from CodecFake directory')
    with MANIFEST.open(newline='', encoding='utf-8-sig') as f:
        pairs = list(csv.DictReader(f))
    if len(pairs) != 300 or len({r['pair_id'] for r in pairs}) != 300 or len({r['source_id'] for r in pairs}) != 300:
        raise SystemExit('Manifest requires 300 distinct pair IDs and source IDs')
    expected = {r[k] for r in pairs for k in ('real_output','fake_output')}
    actual = {p.name for p in SOURCE.glob('*.wav')}
    if len(expected) != 600 or expected != actual:
        raise SystemExit(f'Unexpected files: missing={len(expected-actual)}, extra={len(actual-expected)}')
    if not a.dry_run and (DEST.exists() or OUTMANIFEST.exists() or SUMMARY.exists()):
        raise SystemExit('Output files already exist; refusing to overwrite. Review existing output first.')
    if not a.dry_run:
        DEST.mkdir(parents=True)
    result = []
    codec_counts = Counter()
    max_duration_diff_ms = 0.0
    min_activity_pct = 100.0
    try:
        for i,r in enumerate(pairs,1):
            real = load_audio(SOURCE / r['real_output'])
            fake = load_audio(SOURCE / r['fake_output'])
            shared_start = (min(len(real),len(fake))-N)//2
            diff_ms = 1000.0*abs(len(real)-len(fake))/RATE
            max_duration_diff_ms = max(max_duration_diff_ms,diff_ms)
            if diff_ms > 100:
                raise ValueError(f'Unexpected duration difference {diff_ms}ms in {r["pair_id"]}')
            codec_counts[r['codec']] += 1
            for label, source_name, arr in [('bonafide',r['real_output'],real),('spoof',r['fake_output'],fake)]:
                crop = arr[shared_start:shared_start+N]
                if len(crop) != N:
                    raise ValueError('Unexpected crop length')
                outname = Path(source_name).name
                if not a.dry_run:
                    sf.write(str(DEST/outname),crop,RATE,subtype='PCM_16',format='WAV')
                    info=sf.info(str(DEST/outname))
                    if info.frames!=N or info.samplerate!=RATE or info.channels!=1 or info.subtype!='PCM_16':
                        raise ValueError(f'Invalid written WAV: {outname}')
                rms = float(np.sqrt(np.mean(crop.astype(np.float64)**2)))
                result.append(dict(pair_id=r['pair_id'],source_id=r['source_id'],speaker_id=r['speaker_id'],
                                   codec=r['codec'],label=label,input_filename=source_name,output_filename=outname,
                                   source_frames=len(arr),crop_start_sample=shared_start,
                                   crop_end_sample=shared_start+N,crop_start_s=round(shared_start/RATE,6),
                                   crop_end_s=round((shared_start+N)/RATE,6),sample_rate=RATE,
                                   crop_rms=round(rms,8),
                                   crop_near_full_fraction=round(float(np.mean(np.abs(crop)>=.999)),9),
                                   other_member_duration_diff_ms=round(diff_ms,3)))
            if i%50==0: print(f'{i}/300 pairs '+('validated' if a.dry_run else 'written'),flush=True)
        if len(result)!=600 or codec_counts != {'speech_tokenizer':100,'dac':100,'funcodec':100}:
            raise ValueError(f'Wrong quotas: {codec_counts}')
        if not a.dry_run:
            with OUTMANIFEST.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(result)
        info=dict(status='dry_run' if a.dry_run else 'complete',source_manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                  crop_policy='paired_center_of_shorter_4s_v1',pairs=len(pairs),wav_files=len(result),
                  sample_rate=RATE,samples_per_file=N,codec_counts=dict(codec_counts),
                  max_original_pair_duration_difference_ms=round(max_duration_diff_ms,3),
                  min_crop_rms=round(min(x['crop_rms'] for x in result),8),
                  max_crop_near_full_fraction=max(x['crop_near_full_fraction'] for x in result),
                  note='Energy activity is not proof of speech content; 17 previously flagged pairs remain for manual review. No amplitude normalization or denoising.')
        if not a.dry_run: SUMMARY.write_text(json.dumps(info,indent=2),encoding='utf-8')
        print('\n=== PAIRED 4-SECOND CROP ===\n'+json.dumps(info,indent=2))
        if a.dry_run: print('DRY RUN: no files written.')
        else: print(f'WAV directory: {DEST}\nCrop manifest: {OUTMANIFEST}\nSummary: {SUMMARY}')
    except Exception:
        if not a.dry_run:
            print('ERROR: Partial output may exist. Do not use until reviewed.')
        raise

if __name__=='__main__':main()
