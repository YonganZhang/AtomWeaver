#!/usr/bin/env python3
"""
AtomWeaver-OpenEM v1.2 Hardened Read-Only Python SDK (`openem_loader_v1_2.py`).

Hardened integrity & reconciliation guarantees (resolving Astra Blocker 1 & Blocker 2):
1. Enforces explicit `REQUIRED_CHECKSUM_KEYS` (exact 7 child artifacts): FAILS immediately if
   `artifact_checksums_sha256` is empty, missing ANY required key, or has ANY SHA-256 mismatch.
2. Reconciles embedded `track1_supervised_100bm` + `track2_physical_atomic_atlas` rows 1:1
   against `OPENEM_BENCHMARK_TABLE_V1_2.csv`: FAILS immediately if ANY embedded row diverges
   in memory from the CSV (row count, key set, order, or any field value).
3. Supports strict `evidence_role` filtering (`experimental_only=True` NEVER returns
   `T3-19` `SYNTHETIC_BENCHMARK`, `T3-20` `COMPUTED_SIMULATED`, or `T3-21` `NEGATIVE_METHOD_BOUNDARY`).
"""
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REQUIRED_CHECKSUM_KEYS: Tuple[str, ...] = (
    "OPENEM_BENCHMARK_TABLE_V1_2.csv",
    "OPENEM_LICENSE_AND_RIGHTS_LEDGER_V1_2.csv",
    "OPENEM_LEAKAGE_FIREWALL_V1_2.json",
    "phase3b_01_MACRO_KNOWLEDGE_ATLAS.json",
    "phase3b_02_MACRO_DYNAMIC_LAWS_AND_META_PROTOCOL.json",
    "phase3b_02b_PROSPECTIVE_DYNAMIC_PROTOCOL_V1.json",
    "phase2_03b_wave2a_timing_and_lineage_correction.json",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_sha256_hex(val: Any) -> bool:
    if not isinstance(val, str) or len(val) != 64:
        return False
    try:
        int(val, 16)
        return True
    except ValueError:
        return False


class OpenEMDatasetV1_2:
    """Hardened read-only loader and cryptographic validator for AtomWeaver-OpenEM v1.2."""

    REQUIRED_CHECKSUM_KEYS: Tuple[str, ...] = REQUIRED_CHECKSUM_KEYS

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root is not None else Path(__file__).resolve().parent
        self.manifest_path = self.root / "OPENEM_MANIFEST_V1_2.json"
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Missing OpenEM v1.2 manifest: {self.manifest_path}")
        self.manifest: Dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._firewall_cache: Optional[Dict[str, Any]] = None
        self._bm100_sha_set: Optional[Set[str]] = None
        self._bm100_doi_set: Optional[Set[str]] = None

    def _artifact_path_lookup(self) -> Dict[str, Path]:
        p3b_dir = self.root.parent / "phase3b_verified"
        p2_dir = self.root.parent / "phase2_wave2a"
        return {
            "OPENEM_BENCHMARK_TABLE_V1_2.csv": self.root / "OPENEM_BENCHMARK_TABLE_V1_2.csv",
            "OPENEM_LICENSE_AND_RIGHTS_LEDGER_V1_2.csv": self.root / "OPENEM_LICENSE_AND_RIGHTS_LEDGER_V1_2.csv",
            "OPENEM_LEAKAGE_FIREWALL_V1_2.json": self.root / "OPENEM_LEAKAGE_FIREWALL_V1_2.json",
            "phase3b_01_MACRO_KNOWLEDGE_ATLAS.json": p3b_dir / "01_MACRO_KNOWLEDGE_ATLAS.json",
            "phase3b_02_MACRO_DYNAMIC_LAWS_AND_META_PROTOCOL.json": p3b_dir / "02_MACRO_DYNAMIC_LAWS_AND_META_PROTOCOL.json",
            "phase3b_02b_PROSPECTIVE_DYNAMIC_PROTOCOL_V1.json": p3b_dir / "02b_PROSPECTIVE_DYNAMIC_PROTOCOL_V1.json",
            "phase2_03b_wave2a_timing_and_lineage_correction.json": p2_dir / "03b_wave2a_timing_and_lineage_correction.json",
        }

    def reconcile_embedded_rows_with_csv(self) -> Tuple[bool, Dict[str, Any]]:
        """Reconcile embedded Track I + Track II manifest rows 1:1 against OPENEM_BENCHMARK_TABLE_V1_2.csv."""
        csv_path = self.root / "OPENEM_BENCHMARK_TABLE_V1_2.csv"
        if not csv_path.exists():
            return False, {"match": False, "error": f"MISSING_CSV:{csv_path}"}

        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            csv_fieldnames = list(reader.fieldnames or [])
            csv_rows = list(reader)

        t1_rows = self.manifest.get("track1_supervised_100bm")
        t2_rows = self.manifest.get("track2_physical_atomic_atlas")
        if not isinstance(t1_rows, list) or not isinstance(t2_rows, list):
            return False, {
                "match": False,
                "error": "INVALID_EMBEDDED_TRACK_CONTAINERS",
            }

        t1_expected_label = 'TRACK_I_SUPERVISED_100BM'
        t2_expected_label = 'TRACK_II_PHYSICAL_ATLAS'
        csv_t1 = [r for r in csv_rows if r.get("track") == t1_expected_label]
        csv_t2 = [r for r in csv_rows if r.get("track") == t2_expected_label]
        csv_unknown = [r for r in csv_rows if r.get("track") not in (t1_expected_label, t2_expected_label)]
        if csv_unknown:
            return False, {
                "match": False,
                "error": "UNKNOWN_CSV_TRACK_LABEL",
                "unknown_count": len(csv_unknown),
            }

        if len(t1_rows) != len(csv_t1) or len(t2_rows) != len(csv_t2):
            return False, {
                "match": False,
                "error": "PER_TRACK_ROW_COUNT_MISMATCH",
                "embedded_track1_count": len(t1_rows),
                "csv_track1_count": len(csv_t1),
                "embedded_track2_count": len(t2_rows),
                "csv_track2_count": len(csv_t2),
            }

        mismatches: List[Dict[str, Any]] = []
        csv_key_set = set(csv_fieldnames)
        for track_name, expected_lbl, emb_list, csv_list in [
            ("track1_supervised_100bm", t1_expected_label, t1_rows, csv_t1),
            ("track2_physical_atomic_atlas", t2_expected_label, t2_rows, csv_t2),
        ]:
            for idx, (emb_row, csv_row) in enumerate(zip(emb_list, csv_list)):
                if not isinstance(emb_row, dict):
                    mismatches.append({"track": track_name, "row_index": idx, "error": "NON_DICT_EMBEDDED_ROW"})
                    continue
                if str(emb_row.get("track", "")) != expected_lbl:
                    mismatches.append({
                        "track": track_name,
                        "row_index": idx,
                        "record_id": csv_row.get("record_id"),
                        "error": "EMBEDDED_TRACK_LABEL_MISMATCH",
                        "expected_track": expected_lbl,
                        "actual_track": str(emb_row.get("track", "")),
                    })
                    continue
                emb_keys = set(emb_row.keys())
                if emb_keys != csv_key_set:
                    mismatches.append(
                        {
                            "track": track_name,
                            "row_index": idx,
                            "record_id": csv_row.get("record_id"),
                            "error": "KEY_SET_MISMATCH",
                            "missing_in_embedded": sorted(csv_key_set - emb_keys),
                            "extra_in_embedded": sorted(emb_keys - csv_key_set),
                        }
                    )
                    continue
                for col in csv_fieldnames:
                    emb_val = "" if emb_row.get(col) is None else str(emb_row.get(col))
                    csv_val = "" if csv_row.get(col) is None else str(csv_row.get(col))
                    if emb_val != csv_val:
                        mismatches.append(
                            {
                                "track": track_name,
                                "row_index": idx,
                                "record_id": csv_row.get("record_id"),
                                "field": col,
                                "embedded_value": emb_val[:200],
                                "csv_value": csv_val[:200],
                            }
                        )

        ok = len(mismatches) == 0
        return ok, {
            "match": ok,
            "rows_checked": len(csv_t1) + len(csv_t2),
            "track1_rows_checked": len(csv_t1),
            "track2_rows_checked": len(csv_t2),
            "mismatch_count": len(mismatches),
            "mismatches": mismatches[:20],
        }

    def verify_integrity(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Strict integrity verification:
        1. Requires non-empty `artifact_checksums_sha256` containing ALL 7 `REQUIRED_CHECKSUM_KEYS`.
        2. Verifies exact SHA-256 of every listed and required artifact on disk.
        3. Reconciles embedded Track I + Track II rows 1:1 against `OPENEM_BENCHMARK_TABLE_V1_2.csv`.
        """
        report: Dict[str, Any] = {}
        all_ok = True

        expected_map = self.manifest.get("artifact_checksums_sha256")
        if not isinstance(expected_map, dict) or len(expected_map) == 0:
            report["__checksum_map_gate__"] = {
                "match": False,
                "error": "EMPTY_OR_MISSING_CHECKSUM_MAP",
                "required_keys": list(REQUIRED_CHECKSUM_KEYS),
            }
            return False, report

        missing_required = [k for k in REQUIRED_CHECKSUM_KEYS if k not in expected_map]
        extra_unexpected = [k for k in expected_map if k not in REQUIRED_CHECKSUM_KEYS]
        if missing_required or extra_unexpected:
            all_ok = False
            err_parts = []
            if missing_required:
                err_parts.append("MISSING_REQUIRED_CHECKSUM_KEYS")
            if extra_unexpected:
                err_parts.append("EXTRA_UNEXPECTED_CHECKSUM_KEYS")
            report["__required_keys_gate__"] = {
                "match": False,
                "error": "+".join(err_parts),
                "missing_keys": missing_required,
                "extra_keys": extra_unexpected,
            }
        else:
            report["__required_keys_gate__"] = {
                "match": True,
                "checked_required_keys": len(REQUIRED_CHECKSUM_KEYS),
                "exact_key_set_match": True,
            }

        path_lookup = self._artifact_path_lookup()
        keys_to_check = list(dict.fromkeys(list(REQUIRED_CHECKSUM_KEYS) + list(expected_map.keys())))

        for key in keys_to_check:
            if key not in expected_map:
                report[key] = {
                    "exists": path_lookup.get(key, self.root / key).exists(),
                    "match": False,
                    "error": "MISSING_REQUIRED_KEY",
                    "expected": None,
                    "actual": None,
                }
                all_ok = False
                continue

            exp_sha = expected_map[key]
            target = path_lookup.get(key, self.root / key)
            if not _is_valid_sha256_hex(exp_sha):
                report[key] = {
                    "exists": target.exists(),
                    "match": False,
                    "error": "MALFORMED_EXPECTED_SHA256",
                    "expected": exp_sha,
                    "actual": None,
                }
                all_ok = False
                continue

            if not target.exists():
                report[key] = {
                    "exists": False,
                    "match": False,
                    "error": "MISSING_TARGET_FILE",
                    "expected": exp_sha,
                    "actual": None,
                }
                all_ok = False
                continue

            actual = _sha256_file(target)
            ok = actual == exp_sha
            if not ok:
                all_ok = False
            report[key] = {"exists": True, "match": ok, "expected": exp_sha, "actual": actual}

        reconcile_ok, reconcile_info = self.reconcile_embedded_rows_with_csv()
        report["__embedded_csv_reconciliation__"] = reconcile_info
        if not reconcile_ok:
            all_ok = False

        return all_ok, report

    def load_track1_benchmarks(self, cohort: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return Track I (100-BM supervised suite) records, optionally filtered by cohort."""
        rows = list(self.manifest.get("track1_supervised_100bm", []))
        if cohort is not None:
            rows = [r for r in rows if r.get("cohort_or_tier") == cohort]
        return rows

    def load_track2_atlas(
        self,
        tier: Optional[str] = None,
        evidence_role: Optional[str] = None,
        experimental_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Return Track II (audited native-header physical atomic atlas) records.
        Set `experimental_only=True` to strictly exclude SYNTHETIC_BENCHMARK (T3-19),
        COMPUTED_SIMULATED (T3-20), and NEGATIVE_METHOD_BOUNDARY (T3-21).
        """
        rows = list(self.manifest.get("track2_physical_atomic_atlas", []))
        if tier is not None:
            rows = [r for r in rows if r.get("cohort_or_tier") == tier]
        if evidence_role is not None:
            rows = [r for r in rows if r.get("evidence_role") == evidence_role]
        if experimental_only:
            rows = [r for r in rows if r.get("evidence_role") == "EXPERIMENTAL"]
        return rows

    def load_shared_source_links(self) -> Dict[str, Any]:
        """Return explicit cross-track and within-track shared-source links for split control."""
        return dict(self.manifest.get("shared_source_cross_track_links", {}))

    def load_benchmark_table_csv(self) -> List[Dict[str, str]]:
        """Load the unified Track I + Track II CSV table."""
        with (self.root / "OPENEM_BENCHMARK_TABLE_V1_2.csv").open("r", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def load_rights_ledger(self, rights_tier: Optional[str] = None) -> List[Dict[str, str]]:
        """Load per-object/family license & redistribution ledger."""
        with (self.root / "OPENEM_LICENSE_AND_RIGHTS_LEDGER_V1_2.csv").open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rights_tier is not None:
            rows = [r for r in rows if r.get("rights_tier") == rights_tier]
        return rows

    def load_firewall(self) -> Dict[str, Any]:
        """Load the cryptographic anti-leakage firewall JSON."""
        if self._firewall_cache is None:
            self._firewall_cache = json.loads(
                (self.root / "OPENEM_LEAKAGE_FIREWALL_V1_2.json").read_text(encoding="utf-8")
            )
            self._bm100_sha_set = set(self._firewall_cache.get("bm100_unique_sha256s_sorted", []))
            self._bm100_doi_set = set(self._firewall_cache.get("bm100_unique_dois_55", []))
        return self._firewall_cache

    def check_against_firewall(self, sha256_hex: Optional[str] = None, doi: Optional[str] = None) -> Dict[str, bool]:
        """Check whether a candidate file SHA-256 or DOI collides with BM100 denylist."""
        self.load_firewall()
        assert self._bm100_sha_set is not None and self._bm100_doi_set is not None
        return {
            "bm100_sha256_hit": bool(sha256_hex and sha256_hex.lower().strip() in self._bm100_sha_set),
            "bm100_doi_hit": bool(doi and doi.lower().strip() in self._bm100_doi_set),
        }


# Backwards-compatible alias
OpenEMDataset = OpenEMDatasetV1_2


def main() -> None:
    ds = OpenEMDatasetV1_2()
    ok, report = ds.verify_integrity()
    t1 = ds.load_track1_benchmarks()
    t2 = ds.load_track2_atlas()
    t2_exp = ds.load_track2_atlas(experimental_only=True)
    csv_rows = ds.load_benchmark_table_csv()
    ccby4 = ds.load_rights_ledger("TIER_REDISTRIBUTION_ELIGIBLE_CCBY4")
    ref_only = ds.load_rights_ledger("TIER_DOI_REFERENCE_ONLY")
    fw = ds.load_firewall()

    print(f"AtomWeaver-OpenEM {ds.manifest['version']} ({ds.manifest['release_status']})")
    n_art = sum(1 for k in REQUIRED_CHECKSUM_KEYS if k in report and report[k].get("match"))
    rec_ok = report.get("__embedded_csv_reconciliation__", {}).get("match", False)
    print(f"Integrity verification: {'PASS' if ok else 'FAIL'} ({n_art}/{len(REQUIRED_CHECKSUM_KEYS)} required child artifacts, embedded-vs-CSV reconciliation={'OK' if rec_ok else 'FAIL'})")
    for k in REQUIRED_CHECKSUM_KEYS:
        v = report.get(k, {})
        act = v.get("actual") or "NONE"
        print(f"  [{'OK' if v.get('match') else 'FAIL'}] {k}: {act[:16]}...")
    print(f"Track I Supervised BMs: {len(t1)} | Track II Physical Atlas: {len(t2)} ({len(t2_exp)} EXPERIMENTAL) | CSV rows: {len(csv_rows)}")
    print(f"Rights Ledger: {len(ccby4)} CC-BY-4.0 eligible | {len(ref_only)} DOI/ref-only (D52 non-redistributable)")
    print(
        f"Firewall: {len(fw['bm100_unique_sha256s_sorted'])} BM100 SHA-256s, "
        f"{len(fw['bm100_unique_dois_55'])} BM DOIs, {len(fw['ssl_source_identifiers_25'])} SSL DOIs"
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
