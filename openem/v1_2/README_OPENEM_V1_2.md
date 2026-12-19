# AtomWeaver-OpenEM v1.2 (`1.2.0-internal-prerelease`)

> **INTERNAL VERSIONED PRE-RELEASE ONLY — NOT PUBLICLY UPLOADED TO ZENODO OR HUGGING FACE.**
> Built strictly in dependency order under Phase 3B Final 4-Point Polish (`0` GPU, `0` model weights loaded, `0` network downloads, `0` reserve downloads, `0` S2 full clearances claimed; all prior frozen directories untouched).

## 1. Benchmark Architecture & Split-Control Links

- **Track I — 100-BM Supervised Benchmark Suite (`100` benchmarks)**:
  - `93` equal-budget AtomWeaver-V5-Ultra benchmarks (`SECTION_A_93_EQUAL_BUDGET`),
  - `7` Stage-1 original-protocol benchmarks (`BM001, BM002, BM004, BM010, BM011, BM019, BM027`).
- **Track II — Audited Native-Header Physical Atomic Atlas (`29` rows across `26` distinct source identifiers)**:
  - All `25` Cleanroom Table 3 V4 rows (`T3-01`–`T3-25`, **100% untruncated verbatim metrics/CIs** — all `8` previously truncated rows `T3-06, T3-10, T3-14, T3-16, T3-17, T3-19, T3-20, T3-21` restored in full),
  - `3` net-new Wave-2A CC-BY-4.0 families (`NEM-0019` NiI₂ [`pinned_files_count = 4`: `1` admitted EMD `1144 STEM HAADF-BF 4.00 Mx.emd` containing `2` admitted channels HAADF+BF, `2` held `FeI2 STACK(30)` DM3s, `1` sidecar `Content.txt.txt`], `NEM-0025` LSMO–PbTiO₃ [`pinned = 5`: `2` admitted, `0` held, `3` sidecars], `NEM-0016` III–V nanowires [`pinned = 22`: `6` admitted, `15` held, `1` sidecar]),
  - `1` deduplicated prior-local control family (`NEM-0001 / D103`, `pinned = 13`: `8` admitted PASS_STATIC DM4s, `5` held, `0` sidecars; tagged `PRIOR_LOCAL_MATCH_NO_DOUBLE_COUNT`).
- **Explicit Evidence-Role Separation (`evidence_role`)**:
  - `EXPERIMENTAL`: `26` Track II rows (`T3-01`–`T3-18`, `T3-22`–`T3-25`, `NEM-0019`, `NEM-0025`, `NEM-0016`, `NEM-0001`),
  - `SYNTHETIC_BENCHMARK`: `1` row (`T3-19` TEMImageNet — NEVER returned by `load_track2_atlas(experimental_only=True)`),
  - `COMPUTED_SIMULATED`: `1` row (`T3-20` AutoMat/STEM2Mat),
  - `NEGATIVE_METHOD_BOUNDARY`: `1` row (`T3-21` MXenes).
- **Explicit Shared-Source Cross-Track & Within-Track Links (Split Control)**:
  - `BM007 <-> T3-19` (`10.1038/s41598-021-84499-w`, TEMImageNet 2021),
  - `BM120 <-> T3-18` (`10.1038/s41524-021-00613-6`, Sm-BFO 2021),
  - `T3-11..T3-14` (`10.1002/adma.202307991`, Rossi et al. 2024 — `4` rows sharing `1` DOI, yielding `26` distinct Track II source identifiers).

## 2. Package Contents & Exact Live Integrity Checksums

| File | Role | Exact Live SHA-256 |
|---|---|---|
| `OPENEM_MANIFEST_V1_2.json` | Master versioned manifest binding Track I, Track II, shared-source links, holds, and 7 child SHA-256s | `49775d4c5798023ab244d10cd84cc503bd64025c2483124b68390b11690ef14f` |
| `openem_loader_v1_2.py` | Hardened read-only Python SDK (`REQUIRED_CHECKSUM_KEYS` + embedded-vs-CSV 1:1 reconciliation) | `89dc183c29898ddd810fcc46489ab870474a15d09266b1d33631cddbcae30a6c` |
| `OPENEM_BENCHMARK_TABLE_V1_2.csv` | Unified 129-row untruncated table (`100` Track I + `29` Track II) | `d1c4c9db19a616739a951937b66e0a532b6f87c4bf83dd00a5fdf4ff4f48711f` |
| `OPENEM_LICENSE_AND_RIGHTS_LEDGER_V1_2.csv` | Per-object/family rights ledger (`54` CC-BY-4.0 vs `126` DOI/ref-only incl. `D52`) | `2b187c993c080f0790ac732909457ceeeb90a76a9c9c55cc24391a091a0305f4` |
| `OPENEM_LEAKAGE_FIREWALL_V1_2.json` | Cryptographic firewall (`7,027` BM100 SHA-256s, `55` BM DOIs, `25` SSL IDs, `834` decoded planes) + shared-source links | `2cd2e53304185cb9ce46d11dac5bba52696a16a879adf8978c1712155be85a6c` |
| `../phase3b_verified/01_MACRO_KNOWLEDGE_ATLAS.json` | Phase 3B verified macro knowledge atlas (Blocker 3 resolved) | `9522b12b997e7069e172afd0383d531b757b82e9d00bfbcc7665ee6a62b03848` |
| `../phase3b_verified/02_MACRO_DYNAMIC_LAWS_AND_META_PROTOCOL.json` | Phase 3B verified dynamic law synthesis & DL meta-analysis (Blocker 4 resolved) | `165573d3d9efd132d7fbaa63783e1fe3ee2d78c80f0cb7f841c879618b79fe40` |
| `../phase3b_verified/02b_PROSPECTIVE_DYNAMIC_PROTOCOL_V1.json` | Exact byte-identical frozen Prospective Dynamic Protocol V1 | `fd9a1df7f25b16a39536e837cef7d4a25fc1bf08f614388f8d19f97675cf95c2` |
| `../phase2_wave2a/03b_wave2a_timing_and_lineage_correction.json` | Frozen Phase 2 timing & lineage correction receipt | `898b20d8a40b49f6ad7aab9aad8a89d65ccc6f81751e1a5998c6482d1e9f6c42` |

## 3. Independent Checksum Verification & Automated Self-Tests

```bash
sha256sum -c MANIFEST_AND_LOADER.sha256
python3 -B openem_loader_v1_2.py
python3 -B test_openem_loader_v1_2.py
```

## 4. Rights & Pre-Release Boundaries

- **`TIER_REDISTRIBUTION_ELIGIBLE_CCBY4` (`54` Wave-2A objects)**: Repository-level CC BY 4.0 captured; creator attribution and per-file clearance remain pending.
- **`TIER_DOI_REFERENCE_ONLY` (`126` records)**: Reference pointers only — raw files NOT bundled. Includes **`D52 / NEM-0002`** (`LOCAL_ONLY_NON_REDISTRIBUTABLE`).
- Keep package strictly internal and reserve downloads (`0046–0048`) closed until full perceptual near-duplicate audit, per-file rights clearance, independent physical annotations, and `selection-hygiene.md` recovery/ratification are completed.
