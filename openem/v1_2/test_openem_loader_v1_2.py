#!/usr/bin/env python3
import copy, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
V12 = Path(__file__).resolve().parent
sys.path.insert(0, str(V12))
from openem_loader_v1_2 import OpenEMDatasetV1_2, REQUIRED_CHECKSUM_KEYS

results = []

# Test 1: Clean on-disk pass
ldr = OpenEMDatasetV1_2(V12)
ok, rep = ldr.verify_integrity()
assert ok, f"Clean pass failed: {rep}"
results.append({"test": "clean_on_disk_pass", "passed": True, "ok": ok})

# Test 2: Empty checksum map -> MUST FAIL
ldr_e = OpenEMDatasetV1_2(V12)
ldr_e.manifest = copy.deepcopy(ldr.manifest)
ldr_e.manifest["artifact_checksums_sha256"] = {}
ok_e, rep_e = ldr_e.verify_integrity()
assert not ok_e and rep_e.get("__checksum_map_gate__", {}).get("error") == "EMPTY_OR_MISSING_CHECKSUM_MAP"
results.append({"test": "neg_empty_checksum_map", "passed": True, "rejected_as_expected": not ok_e})

# Test 3: Missing required key -> MUST FAIL
ldr_m = OpenEMDatasetV1_2(V12)
ldr_m.manifest = copy.deepcopy(ldr.manifest)
del ldr_m.manifest["artifact_checksums_sha256"]["OPENEM_LEAKAGE_FIREWALL_V1_2.json"]
ok_m, rep_m = ldr_m.verify_integrity()
assert not ok_m and "MISSING_REQUIRED_CHECKSUM_KEYS" in rep_m.get("__required_keys_gate__", {}).get("error", "")
results.append({"test": "neg_missing_required_key", "passed": True, "rejected_as_expected": not ok_m})

# Test 4 (NEW Astra case A): Extra valid eighth checksum (README digest) -> MUST FAIL
ldr_x = OpenEMDatasetV1_2(V12)
ldr_x.manifest = copy.deepcopy(ldr.manifest)
readme_sha = hashlib.sha256((V12 / "README_OPENEM_V1_2.md").read_bytes()).hexdigest()
ldr_x.manifest["artifact_checksums_sha256"]["README_OPENEM_V1_2.md"] = readme_sha
ok_x, rep_x = ldr_x.verify_integrity()
assert not ok_x and "EXTRA_UNEXPECTED_CHECKSUM_KEYS" in rep_x.get("__required_keys_gate__", {}).get("error", "")
results.append({"test": "neg_extra_valid_eighth_checksum_key", "passed": True, "rejected_as_expected": not ok_x, "gate_error": rep_x["__required_keys_gate__"]["error"]})

# Test 5: Mutated Track I row in memory -> MUST FAIL
ldr_t1 = OpenEMDatasetV1_2(V12)
ldr_t1.manifest = copy.deepcopy(ldr.manifest)
ldr_t1.manifest["track1_supervised_100bm"][0]["primary_metric_summary"] = "TAMPERED"
ok_t1, rep_t1 = ldr_t1.verify_integrity()
assert not ok_t1 and rep_t1["__embedded_csv_reconciliation__"]["mismatch_count"] >= 1
results.append({"test": "neg_mutated_track1_row", "passed": True, "rejected_as_expected": not ok_t1})

# Test 6: Mutated Track II row in memory -> MUST FAIL
ldr_t2 = OpenEMDatasetV1_2(V12)
ldr_t2.manifest = copy.deepcopy(ldr.manifest)
ldr_t2.manifest["track2_physical_atomic_atlas"][0]["primary_metric_summary"] = "TAMPERED"
ok_t2, rep_t2 = ldr_t2.verify_integrity()
assert not ok_t2 and rep_t2["__embedded_csv_reconciliation__"]["mismatch_count"] >= 1
results.append({"test": "neg_mutated_track2_row", "passed": True, "rejected_as_expected": not ok_t2})

# Test 7 (NEW Astra case B): Cross-track move T3-01 from Track II start to Track I end (101/28 split) -> MUST FAIL
ldr_sw = OpenEMDatasetV1_2(V12)
ldr_sw.manifest = copy.deepcopy(ldr.manifest)
moved_row = ldr_sw.manifest["track2_physical_atomic_atlas"].pop(0)
ldr_sw.manifest["track1_supervised_100bm"].append(moved_row)
ok_sw, rep_sw = ldr_sw.verify_integrity()
assert not ok_sw and rep_sw["__embedded_csv_reconciliation__"]["error"] == "PER_TRACK_ROW_COUNT_MISMATCH"
results.append({"test": "neg_cross_track_move_101_28_split", "passed": True, "rejected_as_expected": not ok_sw, "gate_error": rep_sw["__embedded_csv_reconciliation__"]["error"]})

# Test 8: README manifest + loader SHA-256 sync & Track II experimental_only filter
readme_txt = (V12 / "README_OPENEM_V1_2.md").read_text(encoding="utf-8")
assert hashlib.sha256((V12 / "OPENEM_MANIFEST_V1_2.json").read_bytes()).hexdigest() in readme_txt
assert hashlib.sha256((V12 / "openem_loader_v1_2.py").read_bytes()).hexdigest() in readme_txt
exp_rows = ldr.load_track2_atlas(experimental_only=True)
assert len(exp_rows) == 26 and all(r["record_id"] not in ("T3-19", "T3-20", "T3-21") for r in exp_rows)
results.append({"test": "readme_pins_and_experimental_filter", "passed": True, "exp_rows": len(exp_rows)})

receipt = {
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "total_tests": len(results),
    "all_passed": all(r["passed"] for r in results),
    "manifest_sha256": hashlib.sha256((V12 / "OPENEM_MANIFEST_V1_2.json").read_bytes()).hexdigest(),
    "loader_sha256": hashlib.sha256((V12 / "openem_loader_v1_2.py").read_bytes()).hexdigest(),
    "tests": results,
}
try:
    (V12 / "05_loader_negative_tests_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
except OSError:
    pass
print(f"ALL {len(results)}/{len(results)} POSITIVE + NEGATIVE LOADER TESTS PASSED!")
