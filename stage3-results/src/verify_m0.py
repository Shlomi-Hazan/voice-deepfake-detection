"""Compare a locally reproduced M0 metrics file with the committed reference.

Usage:
    python stage3-results/src/verify_m0.py [path/to/validation_metrics.json]

Default candidate: <OUTPUT_DIR>/m0_validation_repro/validation_metrics.json
Reference:         stage1-review/results/m0/validation_metrics.json
Tolerance: 1e-6 absolute (larger differences suggest a different library
version or different data, not rounding).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import REPO_ROOT, get_output_dir  # noqa: E402

REFERENCE = REPO_ROOT / "stage1-review" / "results" / "m0" / "validation_metrics.json"
TOLERANCE = 1e-6


def flatten(prefix, node, out):
    if isinstance(node, dict):
        for key, value in node.items():
            flatten(f"{prefix}.{key}" if prefix else key, value, out)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        out[prefix] = float(node)


def main() -> int:
    if len(sys.argv) > 1:
        candidate_path = Path(sys.argv[1])
    else:
        candidate_path = get_output_dir() / "m0_validation_repro" / "validation_metrics.json"
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    ref_metrics, cand_metrics = {}, {}
    flatten("", reference["metrics"], ref_metrics)
    flatten("", candidate["metrics"], cand_metrics)
    failures = 0
    for name in sorted(ref_metrics):
        got = cand_metrics.get(name)
        ok = got is not None and abs(got - ref_metrics[name]) <= TOLERANCE
        failures += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'}  {name}: reference={ref_metrics[name]:.6f} candidate={got}")
    config_ok = reference["configuration"] == candidate["configuration"]
    failures += 0 if config_ok else 1
    print(f"{'PASS' if config_ok else 'FAIL'}  model/feature configuration identical")
    skip = {"eer_script"}  # the EER file moved from test_voice_eer_v1.py to src/eer.py
    ref_in = {k: v for k, v in reference["inputs_sha256"].items() if k not in skip}
    cand_in = {k: v for k, v in candidate["inputs_sha256"].items() if k not in skip}
    failures += 0 if ref_in == cand_in else 1
    print(f"{'PASS' if ref_in == cand_in else 'FAIL'}  train/validation CSV hashes identical")
    print("RESULT:", "M0 REPRODUCED" if failures == 0 else f"{failures} DIFFERENCE(S)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
