#!/usr/bin/env python3
"""Read-only discovery of manifests and prepared WAV folders for five voice datasets."""
import argparse
import csv
import json
import os
from pathlib import Path

KEYWORDS = ('manifest', 'summary', 'qa', 'metadata', 'selection', 'crop', 'sample')
AUDIO_DIR_WORDS = ('audio', 'wav', 'wave', 'flac', 'mp3', 'raw', 'train', 'dev', 'eval', 'test', 'archive', 'archives', 'original')
MAX_DEPTH = 7
MAX_CANDIDATES = 180


def show_csv(path):
    try:
        with path.open('r', newline='', encoding='utf-8-sig') as f:
            reader = csv.reader(f)
            header = next(reader, [])
            first = next(reader, [])
        print('    header:', json.dumps(header[:45], ensure_ascii=False))
        if first:
            show = dict(zip(header, first))
            keep = [k for k in header if any(s in k.lower() for s in ('sample', 'source', 'path', 'label', 'system', 'speaker', 'dataset', 'file'))]
            example = {k: str(show.get(k, ''))[:160] for k in keep[:10]}
            print('    first_row_key_fields:', json.dumps(example, ensure_ascii=False))
    except Exception as e:
        print('    CSV READ ERROR:', type(e).__name__, str(e)[:200])


def show_json(path):
    try:
        with path.open('r', encoding='utf-8') as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            print('    json_keys:', json.dumps(list(obj)[:40], ensure_ascii=False))
            for k in ('status', 'sources', 'audio_files', 'real', 'fake', 'crop_manifest_sha256', 'selection_manifest_sha256'):
                if k in obj:
                    print('    ', k + ':', repr(obj[k]))
        else:
            print('    json_type:', type(obj).__name__)
    except Exception as e:
        print('    JSON READ ERROR:', type(e).__name__, str(e)[:200])


def discover(base):
    base = base.expanduser().resolve()
    print('=== VOICE DATASET INTEGRATION DISCOVERY (READ-ONLY) ===')
    print('root:', base)
    if not base.is_dir():
        raise SystemExit('ERROR: root directory does not exist')
    print('\n=== TOP LEVEL ===')
    try:
        children = sorted(base.iterdir(), key=lambda p: p.name.lower())
        for p in children[:100]:
            print(('DIR ' if p.is_dir() else 'FILE'), p.name)
        if len(children) > 100:
            print('... plus', len(children) - 100, 'more entries')
    except OSError as e:
        print('ERROR:', e)

    print('\n=== CANDIDATE MANIFESTS / REPORTS ===')
    candidates = []
    folder_hints = []
    for current, dirs, files in os.walk(base, topdown=True, followlinks=False):
        here = Path(current)
        depth = len(here.relative_to(base).parts)
        if depth > MAX_DEPTH:
            dirs[:] = []
            continue
        for name in list(dirs):
            low = name.lower()
            if low.startswith('.') or low in ('__pycache__', '.git', 'node_modules', 'venv', '.venv'):
                dirs.remove(name)
            elif '4s' in low or 'center' in low or low.startswith('wav'):
                folder_hints.append(here / name)
                dirs.remove(name)
            elif low in AUDIO_DIR_WORDS and depth >= 2:
                dirs.remove(name)
        for name in sorted(files):
            low = name.lower()
            if low.endswith(('.csv', '.json', '.jsonl', '.parquet')) and any(term in low for term in KEYWORDS):
                p = here / name
                candidates.append(p)
                if len(candidates) >= MAX_CANDIDATES:
                    break
        if len(candidates) >= MAX_CANDIDATES:
            print('Candidate limit reached; showing first', MAX_CANDIDATES)
            break

    for p in candidates:
        try:
            size = p.stat().st_size
        except OSError:
            size = -1
        print('\nFILE:', p, '| bytes:', size)
        if p.suffix.lower() == '.csv':
            show_csv(p)
        elif p.suffix.lower() == '.json' and 0 <= size < 5_000_000:
            show_json(p)

    print('\n=== PREPARED WAV FOLDER HINTS ===')
    for p in sorted(set(folder_hints), key=str)[:100]:
        print('DIR:', p)
    print('\n=== DISCOVERY COMPLETE ===')
    print('candidate_files:', len(candidates))
    print('wav_folder_hints:', len(folder_hints))
    print('No files were changed or written.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd().parent,
                        help='Dataset parent directory; default: parent of current working directory')
    args = parser.parse_args()
    discover(args.root)
