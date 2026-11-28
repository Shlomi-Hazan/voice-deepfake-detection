#!/usr/bin/env python3
"""Read-only integrity check for ASVspoof5 Development TAR archives.
Run in directory holding ASVspoof5_protocols.tar.gz and flac_D_*.tar.
This program NEVER extracts audio files.
"""
import argparse
import csv
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

ARCHIVES = ('flac_D_aa.tar', 'flac_D_ab.tar', 'flac_D_ac.tar')
PROTOCOL = 'ASVspoof5.dev.track_1.tsv'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--directory', type=Path, default=Path.cwd(), help='ASVspoof5 folder')
    args = ap.parse_args()
    root = args.directory.expanduser().resolve()
    required = [root/'ASVspoof5_protocols.tar.gz'] + [root/f for f in ARCHIVES]
    missing = [str(x) for x in required if not x.is_file()]
    if missing:
        raise SystemExit('Missing files:\n' + '\n'.join(missing))

    metadata = {}
    duplicate_protocol = []
    with tarfile.open(required[0], mode='r:gz') as t:
        stream = t.extractfile(PROTOCOL)
        if stream is None:
            raise SystemExit('Protocol file not found in tar.gz')
        for number, line in enumerate(io.TextIOWrapper(stream, encoding='utf-8'), 1):
            columns = line.split()
            if len(columns) < 9:
                raise SystemExit(f'Invalid protocol row {number}: {line[:100]}')
            uid = columns[1]
            if uid in metadata:
                duplicate_protocol.append(uid)
            metadata[uid] = (columns[7], columns[8])

    member_paths = {}
    duplicate_audio = []
    ignored = Counter()
    for archive in ARCHIVES:
        n = 0
        with tarfile.open(root/archive, mode='r:') as t:
            for member in t:
                if not member.isfile():
                    ignored['directory_or_nonregular'] += 1
                    continue
                if not member.name.endswith('.flac'):
                    ignored['non_flac'] += 1
                    continue
                n += 1
                uid = Path(member.name).stem
                if uid in member_paths:
                    duplicate_audio.append((uid, member_paths[uid], archive))
                else:
                    member_paths[uid] = archive
        print(f'{archive}: {n:,} FLAC files')

    protocol_ids = set(metadata)
    archived_ids = set(member_paths)
    missing_ids = sorted(protocol_ids-archived_ids)
    extra_ids = sorted(archived_ids-protocol_ids)
    summary = {
        'protocol_rows_unique': len(protocol_ids),
        'audio_files_unique': len(archived_ids),
        'missing_from_archives_count': len(missing_ids),
        'not_in_protocol_count': len(extra_ids),
        'duplicated_protocol_ids_count': len(duplicate_protocol),
        'duplicated_archive_ids_count': len(duplicate_audio),
        'ignored_members': dict(ignored),
        'protocol_class_counts': dict(Counter(label for _attack, label in metadata.values())),
        'protocol_spoof_by_attack': dict(sorted(Counter(attack for attack, label in metadata.values() if label == 'spoof').items())),
        'missing_examples': missing_ids[:15],
        'extra_examples': extra_ids[:15],
        'duplicate_audio_examples': duplicate_audio[:15],
    }
    print('\n=== AUDIT RESULTS ===')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    with (root/'asvspoof5_archive_audit.json').open('w', encoding='utf-8') as out:
        json.dump(summary, out, indent=2, ensure_ascii=False)
    print('\nSaved:', root/'asvspoof5_archive_audit.json')
    if missing_ids or duplicate_audio or duplicate_protocol:
        print('WARNING: Do not sample or extract yet. Inspect issues above.')
    else:
        print('PASS: Every protocol ID has an audio file and no duplicate IDs were found.')

if __name__ == '__main__':
    main()
