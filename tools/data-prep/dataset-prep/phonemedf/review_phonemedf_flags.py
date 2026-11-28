#!/usr/bin/env python3
"""Select and optionally play a small, reproducible PhonemeDF QA review set.

Run from PhonemeDF root:
    python3 review_phonemedf_flags.py             # list only
    python3 review_phonemedf_flags.py --play      # listen to 4s center crops

No persistent files are written; original WAVs are never modified.
"""
import argparse
import csv
import hashlib
import subprocess
import sys
import tempfile
import wave
from collections import Counter
from pathlib import Path

QA = Path('phonemedf_sample/qa/audio_qa_v1.csv')
AUDIO = Path('phonemedf_sample/raw')
EXPECTED_QA_SHA = '4fde0a9d89137d63d57b543ef108ff47dc2eb6614dc552402c4a81f7a05a3765'
TARGET = 64000


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def num(row, key):
    return float(row[key])


def choose(rows):
    """Select 15 distinct sources emphasizing three different failure signatures."""
    choices = []
    used_sources = set()
    categories = [
        ('ChatterboxVC near-full-scale', 'ChatterboxVC', 'near_full_scale',
         lambda r: (-num(r, 'center_near_full_pct'), -num(r, 'center_peak')) , 5),
        ('ChatterboxVC low-energy run', 'ChatterboxVC', 'long_low_energy_run',
         lambda r: (-num(r, 'center_longest_low_energy_s'), num(r, 'center_energy_active_pct')), 3),
        ('StarGANVC low-energy run', 'StarGANVC', 'long_low_energy_run',
         lambda r: (-num(r, 'center_longest_low_energy_s'), num(r, 'center_energy_active_pct')), 3),
        ('Real low-energy run', 'real', 'long_low_energy_run',
         lambda r: (-num(r, 'center_longest_low_energy_s'), num(r, 'center_energy_active_pct')), 3),
        ('Real near-full-scale', 'real', 'near_full_scale',
         lambda r: (-num(r, 'center_near_full_pct'), -num(r, 'center_peak')), 1),
    ]
    for label, system, issue, keyfn, take in categories:
        found = [r for r in rows if r['system'] == system and issue in r['review_issues'].split(';')]
        found.sort(key=lambda r: (keyfn(r), r['sample_id']))
        n = 0
        for r in found:
            if r['source_id'] in used_sources:
                continue
            used_sources.add(r['source_id'])
            choices.append((label, r))
            n += 1
            if n == take:
                break
    return choices


def play_center(row):
    relative = Path(row['audio_path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe audio path')
    source = AUDIO / relative
    with wave.open(str(source), 'rb') as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype()) != (16000, 1, 2, 'NONE'):
            raise ValueError(f'Unexpected format: {source}')
        start = int(row['crop_start_sample'])
        if start < 0 or start + TARGET > w.getnframes():
            raise ValueError(f'Invalid crop interval: {source}')
        w.setpos(start)
        data = w.readframes(TARGET)
        if len(data) != TARGET * 2:
            raise ValueError(f'Incomplete crop: {source}')
    with tempfile.TemporaryDirectory() as folder:
        preview = Path(folder) / 'preview.wav'
        with wave.open(str(preview), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(data)
        subprocess.run(['afplay', str(preview)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--play', action='store_true', help='Play selected center excerpts using macOS afplay')
    args = p.parse_args()
    if not QA.is_file():
        p.error(f'Missing QA CSV: {QA}')
    actual = sha256(QA)
    if actual != EXPECTED_QA_SHA:
        p.error(f'QA SHA-256 mismatch: {actual}')
    with QA.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1000:
        p.error(f'Expected 1000 QA rows, found {len(rows)}')
    chosen = choose(rows)
    print('=== PHONEMEDF PRIORITY LISTENING REVIEW ===')
    print('QA SHA-256:', actual)
    print('Source files reviewed:', len(chosen), '(one 4-second excerpt from each)')
    print('Categories:', dict(Counter(k for k, _ in chosen)))
    print('\n# | Sample | System | Issue | Active% | Low-run(s) | Peak | Near-full%')
    for i, (category, r) in enumerate(chosen, 1):
        print(f"{i:2} | {r['sample_id']} | {r['system']} | {category} | "
              f"{r['center_energy_active_pct']} | {r['center_longest_low_energy_s']} | "
              f"{r['center_peak']} | {r['center_near_full_pct']}")
    if not args.play:
        print('\nLIST ONLY: no playback. Run with --play to listen.')
        return
    if sys.platform != 'darwin':
        p.error('--play needs macOS afplay')
    print('\nListen for intelligible speech, prolonged silence, audible distortion/clipping.')
    print('Use Ctrl+C at any time to stop. Enter plays the next excerpt.')
    for i, (category, r) in enumerate(chosen, 1):
        print(f"\n[{i}/{len(chosen)}] {r['sample_id']} | {r['system']} | {category}", flush=True)
        play_center(r)
        if i != len(chosen):
            input('Enter = next excerpt; Ctrl+C = stop: ')
    print('\nListening review complete. Record any suspicious sample IDs.')


if __name__ == '__main__':
    main()
