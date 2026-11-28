#!/usr/bin/env python3
"""Reproducible first-pass listening and spectrogram comparisons (5 datasets).

Default: read-only selection preview, standard library only.
--write: creates selection CSV, WAV comparison figures (needs numpy/matplotlib),
         and a markdown listening worksheet. Never modifies audio.
--play: play selected clips sequentially on macOS (no prompts on stdin).

Selection is descriptive, not random population sampling or evidence of
model generalization. Within-group comparisons are NOT time-aligned.
"""

import argparse
import os
import csv
import hashlib
import math
import statistics
import subprocess
import sys
import wave
from collections import defaultdict
from pathlib import Path

EXPECTED_MASTER_SHA = '314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb'
EXPECTED_ACOUSTIC_SHA = '4f49f5e2345328c2c807c1152f54ba8806ca47183da9c5ee50c10e98f294647e'
DATASETS = ['ASVspoof5', 'CodecFake', 'M-AILABS', 'MLAAD-tiny', 'PhonemeDF']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def validate_audio_path(root, relative):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError(f'Unsafe relative path: {relative}')
    target = (root / p).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f'Unsafe/missing WAV: {relative}')
    return target


def choose(rows, acoustic):
    by_dataset = defaultdict(list)
    for r in rows:
        by_dataset[r['dataset']].append(r)
    decisions = []
    for ds in DATASETS:
        subset = by_dataset[ds]
        real = [r for r in subset if r['label'] == 'bonafide']
        if not real:
            raise ValueError(f'{ds}: no real samples')
        # Median of real RMS, robust to extreme loudness; reproducible tie-break by uid.
        median = statistics.median(float(acoustic[r['uid']]['rms']) for r in real)
        def score(r):
            flag = bool(r['qa_flags'].strip()) or bool(r['manual_excess_silence'].strip())
            return (flag, abs(float(acoustic[r['uid']]['rms'])-median), r['uid'])
        selected_real = min(real, key=score)
        # For paired datasets select one unflagged group, representative by real RMS.
        if ds in ('CodecFake', 'MLAAD-tiny', 'PhonemeDF'):
            groups = defaultdict(list)
            for r in subset:
                groups[r['source_group_id']].append(r)
            candidates = []
            for group_id, group in groups.items():
                r = next((x for x in group if x['label'] == 'bonafide'), None)
                if r is None: continue
                flags = sum(bool(x['qa_flags'].strip()) or bool(x['manual_excess_silence'].strip()) for x in group)
                candidates.append((flags, abs(float(acoustic[r['uid']]['rms'])-median), group_id, group))
            _, _, _, group = min(candidates)
            selected_real = next(r for r in group if r['label'] == 'bonafide')
            if ds == 'PhonemeDF':
                # Show all four generators: a shared source, NOT guaranteed aligned.
                selected = [selected_real] + sorted((r for r in group if r['label']=='spoof'), key=lambda r:r['generator_or_attack'])
            else:
                selected = [selected_real] + sorted((r for r in group if r['label']=='spoof'), key=lambda r:r['generator_or_attack'])[:1]
        elif ds == 'ASVspoof5':
            # No verified matched real/fake group in the cropped sample.
            fake = [r for r in subset if r['label']=='spoof']
            fake_median = statistics.median(float(acoustic[r['uid']]['rms']) for r in fake)
            selected_fake = min(fake, key=lambda r:(bool(r['qa_flags'].strip()), abs(float(acoustic[r['uid']]['rms'])-fake_median), r['uid']))
            selected = [selected_real, selected_fake]
        else:
            selected = [selected_real]  # M-AILABS is real-only.
        decisions.append((ds, selected))
    return decisions


def select_title(r):
    typ = 'Real' if r['label'] == 'bonafide' else 'Fake'
    gen = r['generator_or_attack'] if r['label']=='spoof' else ''
    return f'{typ} ({gen})' if gen else typ


def plot_one(root, ds, members, directory):
    try:
        import numpy as np
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise SystemExit('Plotting requires numpy and matplotlib. Install in your chosen environment (e.g. python3 -m pip install numpy matplotlib).') from e

    nfft, hop, sr = 512, 128, 16000
    window = np.hanning(nfft).astype(np.float64)
    n = len(members)
    fig, axes = plt.subplots(n, 1, figsize=(10.5, max(3.1*n, 4)), squeeze=False, sharex=True, sharey=True)
    img = None
    for i, r in enumerate(members):
        wav = validate_audio_path(root, r['audio_path'])
        with wave.open(str(wav), 'rb') as f:
            if (f.getframerate(),f.getnchannels(),f.getsampwidth(),f.getnframes(),f.getcomptype()) != (16000,1,2,64000,'NONE'):
                raise ValueError(f'Unexpected WAV format: {wav}')
            samples = np.frombuffer(f.readframes(64000), dtype='<i2').astype(np.float64) / 32768
        starts = np.arange(0, len(samples)-nfft+1, hop)
        blocks = np.lib.stride_tricks.sliding_window_view(samples,nfft)[starts]
        stft = np.fft.rfft(blocks * window, axis=1).T
        # Amplitude relative to full-scale sine: 2*|FFT|/sum(Hann).
        amplitude = np.maximum(2*np.abs(stft)/window.sum(), 1e-6)
        db = 20*np.log10(amplitude)
        t = (starts + nfft/2)/sr
        f = np.fft.rfftfreq(nfft, 1/sr)
        ax = axes[i,0]
        img=ax.pcolormesh(t,f/1000,db,shading='auto',cmap='magma',vmin=-100,vmax=0,rasterized=True)
        ax.set_ylabel('Frequency (kHz)')
        ax.set_title(f'{select_title(r)} | {r["uid"]}', loc='left',fontsize=10)
        ax.set_ylim(0,8)
        ax.set_xlim(0,4)
    axes[-1,0].set_xlabel('Time (s)')
    note = ('Paired source group; clips may NOT be time-aligned' if ds in ('CodecFake','MLAAD-tiny','PhonemeDF') else
            'Unpaired examples; no source-level matching' if ds=='ASVspoof5' else
            'Real-only dataset; no within-dataset Fake comparison')
    fig.suptitle(f'{ds} | 4s WAV spectrograms | FFT={nfft}, hop={hop}\n{note}',fontsize=12)
    fig.subplots_adjust(top=0.90 if n<3 else 0.94, bottom=0.09 if n<3 else 0.06, right=0.87, hspace=0.48)
    cax=fig.add_axes([0.89,0.1,0.018,0.78])
    cb=fig.colorbar(img,cax=cax)
    cb.set_label('Amplitude (dBFS, common absolute scale)')
    output = directory / f'{ds.lower().replace("-","_")}_spectrogram_v1.png'
    fig.savefig(output,dpi=160)
    plt.close(fig)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(os.environ.get('DATA_DIR') or '.'))
    p.add_argument('--write',action='store_true',help='Save selection, figures and listening notes (requires numpy/matplotlib)')
    p.add_argument('--play',action='store_true',help='Play selected WAVs using afplay on macOS')
    args = p.parse_args()
    if args.write and args.play:
        p.error('Use --write or --play separately')
    root = args.root.expanduser().resolve()
    master = root/'_integration/manifests/master_manifest_v1.csv'
    acoustic = root/'_integration/eda/acoustic/acoustic_per_file_v1.csv'
    if sha(master) != EXPECTED_MASTER_SHA: raise ValueError('Master SHA-256 mismatch')
    if sha(acoustic) != EXPECTED_ACOUSTIC_SHA: raise ValueError('Acoustic per-file SHA-256 mismatch')
    rows = load(master)
    am = {r['uid']:r for r in load(acoustic)}
    if len(rows)!=3310 or len(am)!=3310 or set(am)!={r['uid'] for r in rows}:
        raise ValueError('Unexpected master/acoustic membership')
    choices = choose(rows,am)
    print('=== FIRST-PASS LISTENING & SPECTROGRAM SELECTION ===')
    print('Root:',root,'| Mode:', 'WRITE' if args.write else 'PLAY' if args.play else 'READ-ONLY')
    n=0
    for ds,members in choices:
        print(f'\n{ds}:')
        for r in members:
            n+=1
            print(f'  {select_title(r):24} uid={r["uid"]} | source_group={r["source_group_id"]} | rms={float(am[r["uid"]]["rms"]):.4f} | flags={r["qa_flags"] or "none"}')
            validate_audio_path(root,r['audio_path'])
    print(f'\nSelected {n} excerpts from {len(choices)} datasets.')
    print('WARNING: examples are selected by a documented heuristic; not a representative statistical sample.')
    print('WARNING: paired source does not imply temporal/phoneme alignment; ASVspoof5 unpaired, M-AILABS Real-only.')
    if args.play:
        if sys.platform != 'darwin':raise SystemExit('--play requires macOS afplay')
        for ds,members in choices:
            for r in members:
                print(f'Playing: {ds} | {select_title(r)} | {r["uid"]}',flush=True)
                subprocess.run(['afplay',str(validate_audio_path(root,r['audio_path']))],check=True)
        print('PLAY COMPLETE. No files written.')
    elif args.write:
        directory=root/'_integration/eda/listening_spectrograms_v1'
        if directory.exists():raise FileExistsError(f'Output already exists; refusing overwrite: {directory}')
        directory.mkdir(parents=True)
        out=directory/'selection_v1.csv'
        fields=['dataset','uid','label','generator_or_attack','source_group_id','audio_path','rms','qa_flags','manual_excess_silence']
        with out.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
            for ds,members in choices:
                for r in members:
                    w.writerow({key:(am[r['uid']]['rms'] if key=='rms' else r.get(key,'')) for key in fields})
        worksheet=directory/'listening_notes_v1.md'
        with worksheet.open('w',encoding='utf-8') as f:
            f.write('# Qualitative Listening Review v1\n\n')
            f.write('Selected via nearest-to-median real RMS, preferring groups without QA flags. Selection is not random.\n\n')
            f.write('Listen for: intelligibility, pauses/silence, pitch/prosody, vocoder/codec artifacts, background noise, clipping.\n\n')
            f.write('Caution: source groups are not guaranteed time-aligned; ASVspoof5 examples are unpaired; M-AILABS has only Real.\n\n')
            f.write('| Dataset | UID | Perceptual observations | Uncertainty |\n|---|---|---|---|\n')
            for ds,members in choices:
                for r in members:f.write(f'| {ds} | `{r["uid"]}` | | |\n')
        print('\nSaved:',out,'sha256=',sha(out))
        print('Saved:',worksheet)
        for ds,members in choices:
            img=plot_one(root,ds,members,directory)
            print('Saved figure:',img)
        print('Status: PASS_LISTENING_SPECTROGRAM_EXPORT')
    else:
        print('DRY RUN PASS: no files written. Use --write for PNG figures and selection log; --play for sequential listening.')

if __name__=='__main__':
    main()
