#!/usr/bin/env python3
"""Reproducible 300 matched pairs from CodecFake ZIPs, with pre-extraction QA.

Usage (from CodecFake directory):
  python3 prepare_codecfake_pairs.py           # plan only; no extracted audio
  python3 prepare_codecfake_pairs.py --extract # write matched selected WAVs

Requirements: pip install soundfile
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import io
import json
import random
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

try:
    import soundfile as sf
except ImportError:
    sys.exit('Missing soundfile. Run: python3 -m pip install soundfile')

SEED = 20261113
ARCHIVES = {
    'real': 'genuine.zip',
    'speech_tokenizer': 'SpeechTokenizer.zip',
    'dac': 'descript-audio-codec-16khz.zip',
    'funcodec': 'funcodec-funcodec_en_libritts-16k-gr1nq32ds320.zip',
}
PREFIX = {
    'real': 'genuine+',
    'speech_tokenizer': 'SpeechTokenizer+',
    'dac': 'descript-audio-codec-16khz+',
    'funcodec': 'funcodec-funcodec_en_libritts-16k-gr1nq32ds320+',
}
QUOTA = {x: 100 for x in ('speech_tokenizer','dac','funcodec')}
FIELDS = ['pair_id','source_id','speaker_id','codec','real_zip_member','fake_zip_member',
          'real_samplerate','fake_samplerate','real_channels','fake_channels',
          'real_duration_s','fake_duration_s','duration_diff_s',
          'real_output','fake_output']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', default='voice-deepfake-data/raw/codecfake/archives')
    parser.add_argument('--output', default='codecfake_sample')
    parser.add_argument('--extract', action='store_true')
    parser.add_argument('--max-duration-diff', type=float, default=0.10,
                        help='maximum allowed difference in durations, seconds')
    args = parser.parse_args()
    archives_dir = Path(args.archives)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'pair_manifest.csv'
    summary_path = out / 'pair_summary.json'
    rng = random.Random(SEED)
    with ExitStack() as stack:
        zips = {}
        maps = {}
        for role, filename in ARCHIVES.items():
            p = archives_dir / filename
            if not p.is_file():
                sys.exit(f'Missing archive: {p}')
            z = stack.enter_context(ZipFile(p))
            zips[role] = z
            names = {}
            for inf in z.infolist():
                if inf.is_dir() or not inf.filename.lower().endswith('.wav'):
                    continue
                basename = Path(inf.filename).name
                if not basename.startswith(PREFIX[role]):
                    sys.exit(f'Unexpected member name in {filename}: {inf.filename}')
                key = basename[len(PREFIX[role]):]
                if key in names:
                    sys.exit(f'Duplicate key {key} in {filename}')
                names[key] = inf.filename
            maps[role] = names
            print(f'{role}: {len(names):,} distinct sources', flush=True)
        common = set.intersection(*(set(m) for m in maps.values()))
        print(f'Common keys: {len(common):,}', flush=True)
        if len(common) != 44242 or any(set(m) != common for m in maps.values()):
            sys.exit('Source alignment unexpectedly changed. Review archives before proceeding.')
        groups = collections.defaultdict(list)
        for key in sorted(common):
            m = re.fullmatch(r'(p\d+)_\d+\.wav', key)
            if not m:
                sys.exit(f'Unrecognized source key: {key}')
            groups[m.group(1)].append(key)
        speakers = sorted(groups)
        rng.shuffle(speakers)
        for g in groups.values():
            rng.shuffle(g)
        remaining = dict(QUOTA)
        codec_order = list(QUOTA)
        rows = []
        rejected = collections.Counter()
        speaker_used = collections.Counter()
        # Avoid decoding the same real multiple times.
        def inspect(role, key):
            raw = zips[role].read(maps[role][key])
            info = sf.info(io.BytesIO(raw))
            return info
        print('Selecting eligible source pairs (reading ZIP members, no extraction)...', flush=True)
        while sum(remaining.values()):
            progress = False
            for speaker in speakers:
                if sum(remaining.values()) == 0:
                    break
                if not groups[speaker]:
                    continue
                key = groups[speaker].pop()
                roles = [c for c in codec_order if remaining[c] > 0]
                if not roles:
                    break
                # Rotate codecs, using currently least-represented codec first.
                roles.sort(key=lambda c: (QUOTA[c] - remaining[c], (codec_order.index(c) + len(rows)) % 3))
                try:
                    real = inspect('real', key)
                except Exception:
                    rejected['real_read_error'] += 1
                    continue
                if real.frames / real.samplerate < 4.0:
                    rejected['real_short'] += 1
                    continue
                if real.channels != 1 or real.samplerate != 16000:
                    rejected['real_non_16k_mono'] += 1
                    continue
                chosen = None
                fake = None
                for role in roles:
                    try:
                        candidate = inspect(role, key)
                    except Exception:
                        rejected[f'{role}_read_error'] += 1
                        continue
                    if candidate.frames / candidate.samplerate < 4.0:
                        rejected[f'{role}_short'] += 1
                        continue
                    if candidate.channels != 1 or candidate.samplerate != 16000:
                        rejected[f'{role}_non_16k_mono'] += 1
                        continue
                    diff = abs(real.frames / real.samplerate - candidate.frames / candidate.samplerate)
                    if diff > args.max_duration_diff:
                        rejected[f'{role}_duration_mismatch'] += 1
                        continue
                    chosen, fake = role, candidate
                    break
                if chosen is None:
                    rejected['no_eligible_fake'] += 1
                    continue
                pair_no = len(rows) + 1
                real_out = f'pair_{pair_no:03d}_real.wav'
                fake_out = f'pair_{pair_no:03d}_{chosen}_fake.wav'
                rows.append({
                    'pair_id': f'CF_{pair_no:03d}',
                    'source_id': key, 'speaker_id': speaker, 'codec': chosen,
                    'real_zip_member': maps['real'][key],
                    'fake_zip_member': maps[chosen][key],
                    'real_samplerate': real.samplerate,
                    'fake_samplerate': fake.samplerate,
                    'real_channels': real.channels,
                    'fake_channels': fake.channels,
                    'real_duration_s': round(real.frames / real.samplerate, 6),
                    'fake_duration_s': round(fake.frames / fake.samplerate, 6),
                    'duration_diff_s': round(abs(real.frames / real.samplerate - fake.frames / fake.samplerate), 6),
                    'real_output': real_out, 'fake_output': fake_out,
                })
                remaining[chosen] -= 1
                speaker_used[speaker] += 1
                progress = True
                if len(rows) % 50 == 0:
                    print(f'{len(rows)}/300 pairs chosen', flush=True)
            if not progress:
                sys.exit(f'No more eligible pairs; remaining quotas: {remaining}')
        assert len(rows) == 300 and all(v == 0 for v in remaining.values())
        source_ids = [r['source_id'] for r in rows]
        assert len(source_ids) == len(set(source_ids))
        with manifest.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        summary = {
            'seed': SEED, 'num_pairs': len(rows), 'num_wav_if_extracted': len(rows)*2,
            'real_count': len(rows), 'fake_count': len(rows),
            'codec_counts': dict(collections.Counter(r['codec'] for r in rows)),
            'unique_speakers': len(speaker_used),
            'speaker_min_pairs': min(speaker_used.values()),
            'speaker_max_pairs': max(speaker_used.values()),
            'rejected_candidate_reasons': dict(rejected),
            'maximum_duration_difference_allowed_s': args.max_duration_diff,
            'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
            'note': 'Paired recordings are grouped by source ID; keep all pair members in same train/val/test group. Speaker-disjoint split is a separate task. Header checks, not full waveform QA.',
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print('\n=== CODECFAKE PAIR PLAN ===')
        print(json.dumps(summary, indent=2))
        print(f'Manifest: {manifest}')
        if not args.extract:
            print('DRY RUN: no WAV files extracted. Use --extract after reviewing results.')
            return
        target = out / 'wav_original_pairs'
        target.mkdir(parents=True, exist_ok=True)
        for i, row in enumerate(rows, 1):
            for role, member_col, name_col in [
                ('real', 'real_zip_member', 'real_output'),
                (row['codec'], 'fake_zip_member', 'fake_output'),
            ]:
                destination = target / row[name_col]
                if destination.exists():
                    raise FileExistsError(f'Refusing to overwrite {destination}')
                raw = zips[role].read(row[member_col])
                # Full decode check before writing, without modifying the content.
                with sf.SoundFile(io.BytesIO(raw)) as f:
                    data = f.read(dtype='float32', always_2d=True)
                    if len(data) / f.samplerate < 4 or data.shape[1] != 1:
                        raise ValueError(f'Invalid decoded audio: {row[member_col]}')
                destination.write_bytes(raw)
            if i % 50 == 0:
                print(f'{i}/300 pairs extracted', flush=True)
        print(f'PASS: 600 selected original WAV files in {target}')
        print('Next: evaluate matching speech alignment and use identical center crop logic only after pair QA.')

if __name__ == '__main__':
    main()
