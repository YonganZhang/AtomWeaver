---
license: cc-by-4.0
task_categories:
  - image-to-image
  - image-segmentation
  - object-detection
  - image-classification
pretty_name: AtomWeaver-OpenEM v1.2
tags:
  - electron-microscopy
  - materials-science
  - foundation-model
  - stem
  - hrtem
  - 4d-stem
  - eels
  - atomic-localization
  - open-science
---

# Dataset Card for AtomWeaver-OpenEM (v1.2)

## Summary

**AtomWeaver-OpenEM** is a provenance-isolated, calibration-audited open benchmark and physical knowledge atlas for materials electron microscopy, accompanying the manuscript *"A Physics-Guided Foundation Model Paradigm for Data, Knowledge, and Law Recovery in Materials Electron Microscopy"* (Wenbo Zhou, Yongan Zhang et al., submitted to *Nature Machine Intelligence*).

Across six electron-scattering imaging modalities (**HAADF-STEM, HRTEM, 4D-STEM, EELS, SEM/FIB-SEM, Cryo-EM**) and six quantitative task paradigms (**restoration, semantic segmentation, atomic localization, structure classification, physical regression, operando dynamics**), AtomWeaver-OpenEM provides:

1. **Manifest-governed benchmark registry (`OPENEM_MANIFEST_V1_2.json`, `OPENEM_BENCHMARK_TABLE_V1_2.csv`)**: 93 equal-budget cross-instrument evaluation tasks plus 255 curated literature repository entries across 273 publisher-verified studies.
2. **Cryptographic cross-source provenance firewall (`OPENEM_LEAKAGE_FIREWALL_V1_2.json`)**: SHA-256 and DOI deduplication blocking 100% of evaluation overlap from self-supervised pretraining (`0` overlapping hashes across 14,506 pretraining patches).
3. **Rights & licensing ledger (`OPENEM_LICENSE_AND_RIGHTS_LEDGER_V1_2.csv`)**: Explicit attribution and upstream license tracking (CC-BY-4.0 / CC0 / MIT / BSD / Apache-2.0) without redistributing restricted publisher binaries.
4. **0D-to-3D Quantitative Physical Knowledge Atlas (`01_MACRO_KNOWLEDGE_ATLAS.csv`, `01b_NATIVE_24_CHANNELS_METRICS.csv`)**: Standardized physical metrology across 24 native-header detector channels (23 atomic-resolution channels with full lattice/Voronoi metrics + 1 EELS spectroscopic channel), tracking local lattice distortion convergence from **14.8%** (0D dopants) to **1.1%** (3D nanocrystals) and **63.7%** ferroelectric MPB polarization drop.
5. **Publisher-Verified Literature Ledger (`Supplementary_Data_1_273_Verified_Literature.csv`)**: 273/273 (100%) publisher-verified microscopy studies via Crossref/DataCite/doi.org.
6. **Real 4-Paradigm Inference Test Micrographs (`demo/sample_4paradigms_real.npz`)**: Ready-to-run held-out micrographs for HRTEM denoising (`BM180`), 4D-STEM PACBED restoration (`BM070`), 3-class catalyst segmentation (`BM204`), and multi-crystal HAADF-STEM atomic localization (`BM007`).

## Quick Usage

```python
from huggingface_hub import hf_hub_download
import pandas as pd

table_path = hf_hub_download(
    repo_id="ZhangYA9989/AtomWeaver-OpenEM",
    repo_type="dataset",
    filename="v1_2/OPENEM_BENCHMARK_TABLE_V1_2.csv",
)
df = pd.read_csv(table_path)
print(df.shape, df.columns.tolist()[:8])
```

## Links

- **Code & One-Click Colab**: [https://github.com/YonganZhang/AtomWeaver](https://github.com/YonganZhang/AtomWeaver)
- **Frozen Model Weights**: [https://huggingface.co/ZhangYA9989/AtomWeaver-V5-Ultra](https://huggingface.co/ZhangYA9989/AtomWeaver-V5-Ultra)
- **Interactive Project Portal**: [https://yonganzhang.github.io/AtomWeaver/](https://yonganzhang.github.io/AtomWeaver/)
