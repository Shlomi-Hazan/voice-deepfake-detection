#!/usr/bin/env python3
"""Stage 1 read-only audit of the existing 1,520-clip P0 candidate.

Run from Recordings:
 python3 _integration/scripts/validation/audit_stage1_baseline_split_v1.py --root .

No split generation, no writes, no audio processing and no model evaluation.
"""
import argparse
import os
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

PINNED_SHA = "314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb"
DATASETS = ("ASVspoof5", "CodecFake", "M-AILABS")
ROLES = ("train", "validation", "test")
EXPECTED = {
    "train": (1000, 580, 420),
    "validation": (260, 170, 90),
    "test": (260, 170, 90),
}
EXPECTED_DATASETS = {
    "train": {"ASVspoof5": 420, "CodecFake": 420, "M-AILABS": 160},
    "validation": {"ASVspoof5": 90, "CodecFake": 90, "M-AILABS": 80},
    "test": {"ASVspoof5": 90, "CodecFake": 90, "M-AILABS": 80},
}

def require(condition, message, errors):
    if not condition:
        errors.append(message)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.environ.get("DATA_DIR") or ".")
    options = parser.parse_args()
    root = Path(options.root).expanduser().resolve()
    master = root / "_integration/manifests/master_manifest_v1.csv"
    proposal = root / "_integration/reports/protocol_planning/protocol_split_candidates_v1.json"
    print("\n=== STAGE 1 / M0: 1,520-CLIP SPLIT AUDIT ===")
    print("READ ONLY | no changes | no training | no Test model scores\n")

    if not master.is_file() or master.is_symlink():
        raise SystemExit("BLOCKED: master manifest missing or symlink")
    if not proposal.is_file() or proposal.is_symlink():
        raise SystemExit("BLOCKED: split candidate JSON missing or symlink")
    digest = hashlib.sha256(master.read_bytes()).hexdigest()
    if digest != PINNED_SHA:
        raise SystemExit("BLOCKED: master SHA differs from pinned research manifest: " + digest)
    print("Master SHA: PASS")
    try:
        with master.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            columns = {"uid", "dataset", "label_binary", "source_group_id", "speaker_id"}
            if not columns.issubset(set(reader.fieldnames or ())):
                raise ValueError("missing master columns: " + str(columns - set(reader.fieldnames or ())))
            allrows = list(reader)
        plan = json.loads(proposal.read_text(encoding="utf-8"))
        candidate = plan["candidates"]["P0_grouped_course"]
        roles = candidate["roles"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit("BLOCKED: cannot read expected input schema: " + str(exc))

    errors = []
    warnings = []
    require(len(allrows) == 3310, "Master must contain 3,310 rows", errors)
    by_uid = {r["uid"]: r for r in allrows}
    require(len(by_uid) == len(allrows), "Duplicate UID in master", errors)
    course = {uid:r for uid,r in by_uid.items() if r["dataset"] in DATASETS}
    require(len(course) == 1520, "Course must contain 1,520 unique clips", errors)
    require(Counter(r["label_binary"] for r in course.values()) == {"0":920, "1":600},
            "Course label totals differ from 920R/600F", errors)
    require(plan.get("master_sha256") == digest, "Split JSON points at a different master SHA", errors)
    require(plan.get("status") == "CANDIDATES_ONLY_NOT_LOCKED",
            "Unexpected candidate status / possible prior lock", errors)
    require(set(roles) == set(ROLES), "P0 must contain exactly Train/Validation/Test", errors)

    uid_to_role = {}
    for role in ROLES:
        ids = roles.get(role, [])
        require(isinstance(ids,list), f"{role}: identifiers are not a list", errors)
        if not isinstance(ids,list):
            continue
        require(len(ids) == len(set(ids)), f"{role}: duplicate identifiers", errors)
        for uid in ids:
            require(uid in course, f"{role}: UID not in course pool: {uid}", errors)
            require(uid not in uid_to_role, f"UID appears in more than one role: {uid}", errors)
            uid_to_role[uid] = role
        samples = [course[uid] for uid in ids if uid in course]
        counts = Counter(r["label_binary"] for r in samples)
        ds = Counter(r["dataset"] for r in samples)
        print(f"{role.upper():10} {len(samples):4} | Real {counts['0']:3} | Fake {counts['1']:3}"
              f" | ASV {ds['ASVspoof5']:3} | CF {ds['CodecFake']:3} | M-AILABS {ds['M-AILABS']:3}")
        require((len(samples),counts["0"],counts["1"])==EXPECTED[role],
                f"{role}: totals do not match the proposed baseline split", errors)
        require(dict(ds)==EXPECTED_DATASETS[role],
                f"{role}: dataset totals do not match the proposed split", errors)
        require(counts["0"]>0 and counts["1"]>0,
                f"{role}: both labels must be present", errors)
    require(set(uid_to_role) == set(course), "Some course UIDs are omitted or extra", errors)

    # Identity checks are intentionally scoped per dataset; speaker IDs in separate
    # datasets are NOT proof of shared or distinct real-world identities.
    source_roles = defaultdict(set)
    speaker_roles = defaultdict(set)
    group_count = defaultdict(lambda: defaultdict(set))
    for uid, role in uid_to_role.items():
        if uid not in course: continue
        row = course[uid]
        ds = row["dataset"]
        source = (row.get("source_group_id") or "").strip()
        speaker = (row.get("speaker_id") or "").strip()
        require(bool(source), f"{uid}: missing source_group_id", errors)
        if source:
            source_roles[(ds,source)].add(role)
            group_count[ds][role].add(source)
        if speaker:
            speaker_roles[(ds,speaker)].add(role)
    source_crossings = [(k,v) for k,v in source_roles.items() if len(v)>1]
    speaker_crossings = [(k,v) for k,v in speaker_roles.items() if len(v)>1]
    require(not source_crossings,
            f"Source-group leakage WITHIN a dataset: {source_crossings[:5]}", errors)
    require(not speaker_crossings,
            f"Known-speaker leakage WITHIN a dataset: {speaker_crossings[:5]}", errors)

    print("\nWithin-dataset recorded IDs:")
    print(" Source-group overlaps between roles:",len(source_crossings))
    print(" Known-speaker overlaps between roles:",len(speaker_crossings))
    for ds in DATASETS:
        print(" ", ds, "| distinct source groups by role:",
              ", ".join(f"{role}={len(group_count[ds][role])}" for role in ROLES))

    # Per-dataset label composition and *source units*, not only clip counts.
    print("\nLabel distribution by dataset and role (Real/Fake):")
    for ds in DATASETS:
        values=[]
        for role in ROLES:
            c = Counter(course[u]["label_binary"] for u,r in uid_to_role.items()
                        if r==role and u in course and course[u]["dataset"]==ds)
            values.append(f"{role}={c['0']}/{c['1']}")
        print(" ",ds, " | ".join(values))

    # Important known study limitations, not auto-failing because they are not
    # resolvable by this JSON+manifest-only check.
    warnings.append("M-AILABS contains Real only: dataset identity is label-correlated; pooled EER may exploit dataset cues.")
    warnings.append("M-AILABS validation and test each include only one source/speaker-connected component of 80 clips.")
    warnings.append("ASVspoof5 source_group_id may encode per-clip IDs rather than original-recording ancestry; manifest-only checks cannot prove parent/derivative independence.")
    warnings.append("Across ASVspoof5, CodecFake and M-AILABS, same-person/source ancestry and near-duplicates remain UNVERIFIED.")
    warnings.append("This script validates recorded IDs, not actual acoustic similarity or speaker identity.")
    print("\nOPEN ISSUES (must be documented or resolved before making strong claims):")
    for i,w in enumerate(warnings,1):
        print(f" {i}. {w}")

    print("\nErrors:",len(errors))
    for e in errors[:15]:
        print(" ERROR:",e)
    if errors:
        print("Status: BLOCKED_STAGE1_STRUCTURAL_AUDIT")
        raise SystemExit(1)
    print("Status: PASS_STAGE1_STRUCTURAL_AUDIT_WITH_PROVENANCE_LIMITATIONS")
    print("NEXT: decide and document treatment of provenance unknowns; lock Stage 1 evaluation before M0.")
    print("NO SPLIT LOCK. NO TRAINING.")

if __name__ == "__main__":
    main()
