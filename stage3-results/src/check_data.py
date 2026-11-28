"""Data-integrity check for a local copy of the research data (read-only).

Usage (from the repository root):
    export DATA_DIR=/path/to/Recordings
    python stage3-results/src/check_data.py

Checks:
  1. master manifest SHA-256 equals the value pinned in the split contract;
  2. train.csv / validation.csv SHA-256 equal the contract values;
  3. every Train/Validation audio file exists and matches its audio_sha256.

The Internal Test split file is deliberately NOT opened or hashed here.
Exit code 0 = all checks pass, 1 = at least one failure.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import REPO_ROOT, get_data_dir, get_splits_dir  # noqa: E402

CONTRACT = REPO_ROOT / "stage1-review" / "split-protocol" / "stage1_m0_split_contract_v1.json"
MASTER_MANIFEST = Path("_integration/manifests/master_manifest_v1.csv")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    data_dir, splits_dir = get_data_dir(), get_splits_dir()
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    failures = 0

    def report(ok: bool, message: str) -> None:
        nonlocal failures
        failures += 0 if ok else 1
        print(("PASS  " if ok else "FAIL  ") + message)

    manifest = data_dir / MASTER_MANIFEST
    report(manifest.is_file() and sha256_file(manifest) == contract["master_sha256"],
           f"master manifest SHA-256 == contract ({MASTER_MANIFEST})")

    for role in ("train", "validation"):
        csv_path = splits_dir / f"{role}.csv"
        expected = contract["split_files_sha256"][f"{role}.csv"]
        report(csv_path.is_file() and sha256_file(csv_path) == expected, f"{role}.csv SHA-256 == contract")
        if not csv_path.is_file():
            continue
        missing = mismatched = total = 0
        with open(csv_path, newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                total += 1
                audio = data_dir / row["audio_path"]
                if not audio.is_file():
                    missing += 1
                elif sha256_file(audio) != row["audio_sha256"]:
                    mismatched += 1
        report(missing == 0 and mismatched == 0,
               f"{role}: {total} audio files, missing={missing}, hash mismatches={mismatched}")

    print("RESULT:", "ALL CHECKS PASSED" if failures == 0 else f"{failures} CHECK(S) FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
