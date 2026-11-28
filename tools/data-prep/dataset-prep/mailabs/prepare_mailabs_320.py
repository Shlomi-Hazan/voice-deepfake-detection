#!/usr/bin/env python3
"""Prepare a reproducible 320-real-utterance M-AILABS sample from en_UK/en_US TGZ.

Default: metadata-only selection, reading audio headers for ranked candidates, no WAVs written.
--extract: extract ONLY the 320 preselected original WAVs; preserves selection manifest.

Requires: pip install soundfile
Run from the M-AILABS directory containing en_UK.tgz and en_US.tgz.
"""
from __future__ import annotations

# Compatibility: retain original __file__ path semantics after workspace migration.
from pathlib import Path as _recordings_migration_Path
__file__ = str(_recordings_migration_Path(__file__).resolve().parents[3] / 'M-AILABS/prepare_mailabs_320.py')
import argparse
import csv
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
import soundfile as sf

SEED = 20261113
TARGET_PER_SPEAKER = 80
MIN_DURATION_SECONDS = 4.0
FACTOR = 4
ARCHIVES = ("en_UK.tgz", "en_US.tgz")
SAMPLE = Path("mailabs_sample")
MANIFEST = SAMPLE / "selection_manifest.csv"
SUMMARY = SAMPLE / "selection_summary.json"
FIELDS = ["sample_id", "archive", "original_member", "locale", "gender", "speaker", "book", "source_file", "source_sr", "source_channels", "source_frames", "source_duration_s", "label", "selection_seed"]


def wav_member(name):
    parts = name.split("/")
    if len(parts) != 7 or parts[0] not in {"en_UK", "en_US"} or parts[1] != "by_book" or parts[2] not in {"female", "male"} or parts[5] != "wavs" or not parts[6].lower().endswith(".wav"):
        return None
    return {"locale": parts[0], "gender": parts[2], "speaker": parts[3], "book": parts[4], "source_file": parts[6]}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quota_by_book(books):
    # Equal representation across books of each speaker; deterministic tie-breaking.
    n = len(books)
    return {book: TARGET_PER_SPEAKER // n + (j < TARGET_PER_SPEAKER % n) for j, book in enumerate(sorted(books))}


def rank(entry):
    return hashlib.sha256(f"{SEED}|{entry['archive']}|{entry['original_member']}".encode()).hexdigest()


def create_selection():
    discovered = defaultdict(list)
    archive_totals = {}
    for archive in ARCHIVES:
        p = Path(archive)
        if not p.is_file():
            raise SystemExit(f"Missing {archive} in {Path.cwd()}")
        print(f"Indexing {archive} (no audio extraction)...", flush=True)
        count = 0
        with tarfile.open(p, "r:gz") as tar:
            for info in tar:
                if not info.isfile():
                    continue
                meta = wav_member(info.name)
                if not meta:
                    continue
                if not info.name.startswith(archive.removesuffix(".tgz") + "/"):
                    continue
                e = {**meta, "archive": archive, "original_member": info.name}
                discovered[(meta["speaker"], meta["book"])].append(e)
                count += 1
        archive_totals[archive] = count
        print(f"  found {count:,} WAV entries", flush=True)
    speakers = defaultdict(set)
    for speaker, book in discovered:
        speakers[speaker].add(book)
    if len(speakers) != 4:
        raise SystemExit(f"Expected exactly 4 speakers from the audited archives, found {sorted(speakers)}. Recheck source files.")
    quotas = {}
    for speaker, books in sorted(speakers.items()):
        for book, n in quota_by_book(books).items():
            quotas[(speaker, book)] = n
    candidates = {}
    candidate_paths = set()
    for group, entries in discovered.items():
        q = quotas[group]
        ranked = sorted(entries, key=rank)
        if len(ranked) < q:
            raise SystemExit(f"Insufficient files in {group}")
        chosen = ranked[:min(len(ranked), FACTOR * q)]
        candidates[group] = chosen
        candidate_paths.update(e["original_member"] for e in chosen)
    valid = defaultdict(list)
    rejected = Counter()
    # Sequential streaming avoids extracting entire corpora; at most ~1,280 candidates are inspected.
    for archive in ARCHIVES:
        print(f"Checking audio headers in {archive} (candidate WAVs only)...", flush=True)
        with tarfile.open(archive, "r|gz") as tar:
            for info in tar:
                if not info.isfile() or info.name not in candidate_paths:
                    continue
                meta = wav_member(info.name)
                if meta is None:
                    continue
                f = tar.extractfile(info)
                if f is None:
                    rejected["unreadable_member"] += 1
                    continue
                try:
                    content = f.read()
                    audio = sf.info(io.BytesIO(content))
                except Exception:
                    rejected["bad_header"] += 1
                    continue
                if audio.duration < MIN_DURATION_SECONDS:
                    rejected["short"] += 1
                    continue
                if audio.samplerate != 16000:
                    rejected[f"sample_rate_{audio.samplerate}"] += 1
                    continue
                if audio.channels != 1:
                    rejected[f"channels_{audio.channels}"] += 1
                    continue
                valid[(meta["speaker"], meta["book"])].append({**meta, "archive": archive, "original_member": info.name, "source_sr": audio.samplerate, "source_channels": audio.channels, "source_frames": audio.frames, "source_duration_s": f"{audio.duration:.6f}"})
    records = []
    for group in sorted(quotas):
        needed = quotas[group]
        good = sorted(valid[group], key=rank)
        print(f"  {group[0]} / {group[1]}: need {needed}, valid {len(good)}", flush=True)
        if len(good) < needed:
            raise SystemExit(f"Insufficient eligible candidates for {group}. No manifest written. Increase FACTOR in script and rerun.")
        records.extend(good[:needed])
    records.sort(key=lambda e: (e["speaker"], e["book"], rank(e)))
    if len(records) != 320 or len({e['original_member'] for e in records}) != 320:
        raise SystemExit("Selection integrity failure")
    SAMPLE.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists():
        raise SystemExit(f"Manifest already exists: {MANIFEST}. Refusing to overwrite. Use --extract or manually archive the old manifest first.")
    with MANIFEST.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for idx, record in enumerate(records, 1):
            writer.writerow({**record, "sample_id": f"MA_{idx:04d}", "label": "bonafide", "selection_seed": SEED})
    counts = Counter(r["speaker"] for r in records)
    book_counts = {f"{s}/{b}": sum(r['speaker'] == s and r['book'] == b for r in records) for s,b in sorted(quotas)}
    summary = {"status": "selection_complete_no_audio_extracted", "seed": SEED, "num_files": 320, "labels": {"bonafide": 320}, "source_archives": list(ARCHIVES), "archive_wav_counts": archive_totals, "speakers": dict(counts), "books": book_counts, "rejected_candidates": dict(rejected), "manifest_sha256": digest(MANIFEST), "note": "Header check only; full decoding and crop QA are required next. M-AILABS is bonafide-only in course sample."}
    SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== M-AILABS SAMPLE PLAN ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nManifest: {MANIFEST}\nDRY RUN: no WAV extracted. Next: python3 {Path(__file__).name} --extract")


def extract_selection():
    if not MANIFEST.is_file() or not SUMMARY.is_file():
        raise SystemExit("Selection manifest/summary missing. Run without --extract first.")
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if digest(MANIFEST) != summary.get("manifest_sha256"):
        raise SystemExit("Manifest SHA mismatch: refusing extraction")
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    if len(records) != 320 or len({r['original_member'] for r in records}) != 320:
        raise SystemExit("Unexpected manifest selection size or duplicates")
    target_dir = SAMPLE / "wav_original"
    target_dir.mkdir(exist_ok=True)
    targets = {}
    for r in records:
        p = target_dir / f"{r['sample_id']}.wav"
        if p.exists():
            raise SystemExit(f"Will not overwrite existing WAV: {p}")
        targets[r["original_member"]] = (r, p)
    done = set()
    for archive in ARCHIVES:
        print(f"Extracting selected WAVs from {archive}...", flush=True)
        with tarfile.open(archive, "r|gz") as tar:
            for info in tar:
                if not info.isfile() or info.name not in targets:
                    continue
                r, destination = targets[info.name]
                if archive != r["archive"]:
                    raise SystemExit(f"Archive mismatch for {info.name}")
                source = tar.extractfile(info)
                if source is None:
                    raise SystemExit(f"Unable to read {info.name}")
                content = source.read()
                a = sf.info(io.BytesIO(content))
                if a.samplerate != 16000 or a.channels != 1 or a.duration < 4:
                    raise SystemExit(f"Source format changed for {info.name}")
                with destination.open("xb") as f:
                    f.write(content)
                done.add(info.name)
        print(f"  extracted so far: {len(done)}/320", flush=True)
    if done != set(targets):
        raise SystemExit(f"Missing selected sources: {sorted(set(targets) - done)[:5]}")
    print(f"PASS: extracted 320 original WAVs into {target_dir}")
    print("NEXT: full decode and speech-content QA, then 4-second crop. Do not modify the original manifest.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="Extract 320 already-selected WAVs; never rewrites the manifest")
    args = parser.parse_args()
    if args.extract:
        extract_selection()
    else:
        create_selection()
