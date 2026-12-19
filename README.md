<p align="center">
  <img src="assets/banner_hero.svg" alt="AtomWeaver" width="100%"/>
</p>

<p align="center">
  <a href="https://yonganzhang.github.io/AtomWeaver/"><img src="https://img.shields.io/badge/Project%20Portal-Live%20Site-B8525A?style=for-the-badge" alt="Portal"/></a>
  <a href="https://colab.research.google.com/github/YonganZhang/AtomWeaver/blob/main/notebooks/AtomWeaver_OneClick_Colab.ipynb"><img src="https://img.shields.io/badge/Colab-One--Click%20Demo-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open In Colab"/></a>
  <a href="https://huggingface.co/ZhangYA9989/AtomWeaver-V5-Ultra"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-AtomWeaver--V5--Ultra-FFD21E?style=for-the-badge" alt="HF Weights"/></a>
  <a href="https://huggingface.co/datasets/ZhangYA9989/AtomWeaver-OpenEM"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Benchmark-AtomWeaver--OpenEM%20v1.2-5882A6?style=for-the-badge" alt="HF OpenEM"/></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-137333" alt="License"/>
  <img src="https://img.shields.io/badge/Equal--Budget%20Benchmarks-93%20(91.4%25%20Win%2FTie)-B8525A" alt="93 Benchmarks"/>
  <img src="https://img.shields.io/badge/Verified%20Literature-273%20Studies-5882A6" alt="273 Studies"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

---

## 🧭 Quick Navigation

[🎬 Video Overview](#-video-overview) · [📄 Abstract](#-abstract) · [⚡ Quick Overview](#-quick-overview) · [🚀 Quick Start](#-quick-start) · [🔬 Architecture & Q&A](#-architecture--popular-science-qa) · [📊 Results](#-results) · [🗂️ Structure](#️-repository-structure) · [📚 Citation](#-citation)

---

## 🎬 Video Overview

### Research Overview

<p align="center">
  <a href="https://yonganzhang.github.io/AtomWeaver/#overview-video">
    <img src="docs/assets/video_poster_play.png" alt="Watch AtomWeaver 1080p Research Overview" width="100%"/>
  </a>
</p>

---

## 📄 Abstract

Atomic-resolution electron microscopy directly resolves single atoms, heterointerfaces, and *operando* structural dynamics, yet contemporary microscopy vision models remain trapped in narrow single-instrument pipelines while public repositories strip native detector pixel headers and hardware frame clocks upon export. **AtomWeaver** introduces a physics-guided foundation model and progressive **Data → Knowledge → Law Recovery** paradigm:

- **Physics-Guided Cross-Modal Foundation Model (`AtomWeaver V5-Ultra`)**: Couples a provenance-isolated multi-dose self-supervised ResNet34 prior with a zero-parameter 12-D electron-scattering sensor (`EMPhysicsSensor12D`) and a 4-expert parallel physics-routed MoE block (`PRMoEBlock`), achieving **91.4%** non-inferiority across **93 equal-budget cross-instrument benchmarks** and **100.0% leadership** across 4D-STEM, EELS, atomic localization, and physical regression.
- **Data Recovery & `AtomWeaver-OpenEM` v1.2**: Audits **273 publisher-verified microscopy studies** (`255` curated open archives), revealing that only **~5%** retain intact native detector headers. Enforces cryptographic SHA-256 pretrain-to-eval isolation (`0` overlap) and thermal-drift purification (**86.7%** spurious step noise removed).
- **Knowledge Recovery (0D → 3D Physical Atlas)**: Converts dormant qualitative micrographs onto one parameter-free physical ruler across **24 native detector channels**, revealing monotonic lattice-strain convergence from **14.8%** (0D dopants) to **1.1%** (3D nanocrystals) and a **63.7%** ferroelectric morphotropic phase-boundary polarization drop.
- **Law Recovery & Archival Metadata Diagnosis**: Establishes deep local chemical escape barriers (**4.5×** single-atom intrinsic residence advantage over dimers) and reversible flux balance across *operando* cohorts, while proving that stripped detector metadata—not model capacity—is the primary bottleneck to autonomous materials discovery.

---

## ⚡ Quick Overview

| Pillar | Core Metric | Open Artifact |
|---|---|---|
| **Model Innovation** | **91.4%** win/tie across **93** equal-budget benchmarks · **100%** in 4D-STEM, EELS, Loc, Reg | [`atomweaver/model.py`](atomweaver/model.py) · [HF Weights](https://huggingface.co/ZhangYA9989/AtomWeaver-V5-Ultra) |
| **Data Recovery** | **273** verified studies · **0** SHA-256 leakage · **-86.7%** thermal drift noise | [`openem/v1_2/`](openem/v1_2/) · [HF OpenEM v1.2](https://huggingface.co/datasets/ZhangYA9989/AtomWeaver-OpenEM) |
| **Knowledge Recovery** | **0D → 3D** lattice strain **14.8% → 1.1%** · **63.7%** ferroelectric MPB drop | [`01_MACRO_KNOWLEDGE_ATLAS.csv`](openem/01_MACRO_KNOWLEDGE_ATLAS.csv) |
| **Law Recovery** | **4.5×** single-atom residence advantage · reversible flux balance · metadata bottleneck | [Interactive Portal](https://yonganzhang.github.io/AtomWeaver/) |

---

## 🚀 Quick Start

### 1. One-Click Google Colab (Zero Local Setup)

Launch [`notebooks/AtomWeaver_OneClick_Colab.ipynb`](https://colab.research.google.com/github/YonganZhang/AtomWeaver/blob/main/notebooks/AtomWeaver_OneClick_Colab.ipynb) to download the real frozen **AtomWeaver V5-Ultra** weights from Hugging Face, run all four EM paradigms, and upload your own unseen micrograph without retraining.

### 2. Local Zero-Shot Inference (Pure PyTorch, 5 Lines)

```bash
# 1. Clone and install lightweight dependencies (pure PyTorch — no timm/smp version lock)
git clone https://github.com/YonganZhang/AtomWeaver.git && cd AtomWeaver
pip install -r requirements.txt

# 2. Run cryptographic OpenEM v1.2 integrity checks + all 4 frozen-weight paradigms
python scripts/reproduce_openem_checks.py
```

```python
import numpy as np
from atomweaver import load_task_model, run_task_inference

# Auto-downloads frozen weights from Hugging Face (ZhangYA9989/AtomWeaver-V5-Ultra)
model, cfg = load_task_model("hrtem_denoise")
micrograph = np.load("demo/sample_4paradigms_real.npz")["bm180_noisy"]
out = run_task_inference(model, micrograph, task="hrtem_denoise")

print("Expert Routing:", out["expert_routing_probs"])
print("12-D Physics Descriptor:", out["physics_descriptor_12d"])
```

### 3. Launch Local Real-Weight Inference API & Interactive Sandbox (Gaia-Ready)

```bash
# FastAPI REST backend (tested live with curl perturbation checks)
uvicorn demo.app_fastapi:app --host 0.0.0.0 --port 7860

# Test live zero-shot inference with curl
curl -X POST http://127.0.0.1:7860/predict -F "task=hrtem_denoise" -F "return_image=false"
```

---

## 🔬 Architecture & Popular-Science Q&A

<p align="center">
  <img src="assets/workflow_animated.svg" alt="AtomWeaver Architecture Flowchart" width="100%"/>
</p>

- **Q1: Why do standard vision foundation models suffer negative transfer across electron microscopes?**
  HAADF-STEM, HRTEM, 4D-STEM diffraction, EELS, and Cryo-EM obey distinct electron-scattering physics (incoherent Z-contrast vs. phase-contrast oscillations vs. reciprocal-space Bragg peaks). AtomWeaver computes a **zero-parameter 12-D physics descriptor** (MAD shot noise, Bragg peakiness, 8-wedge azimuthal anisotropy, radial spatial frequencies) and dynamically gates four parallel experts (`Null`, `Crisp Local`, `Meso Low-Pass`, `Polar Fourier`) so unrelated modalities never overwrite each other.
- **Q2: Can I upload a brand-new unseen EM micrograph without retraining?**
  **Yes.** Our four frozen demo checkpoints (`hrtem_denoise`, `pacbed_restore`, `catalyst_seg`, `atomic_loc`) are hosted directly on Hugging Face and run zero-shot via Colab, Python, or FastAPI on CPU or GPU.
- **Q3: Why did our archival audit find so few ready-to-track public *operando* movies?**
  Across 273 verified studies, ~95% of public supplementary exports compress raw detector arrays into uncalibrated RGB images or video codecs, stripping native pixel pitch (Å/px) and hardware frame timestamps. AtomWeaver diagnoses this metadata loss quantitatively and provides the calibration-preserving `OpenEM v1.2` manifest standard.

---

## 📊 Results

<p align="center">
  <img src="docs/assets/fig1.png" alt="AtomWeaver V5-Ultra Cross-Modal Benchmark and Real 4-Paradigm Inference" width="94%"/>
</p>

<details>
<summary><b>Click to inspect Frozen Demo Checkpoints & Live Verification Metrics</b></summary>

| Task Key | Benchmark | Modality & System | Frozen Checkpoint Metric | Hugging Face File |
|---|---|---|---|---|
| `hrtem_denoise` | `BM180` | HRTEM Denoising (Pt/CeO$_2$) | **18.24 dB → 31.86 dB** (+13.6 dB) | `checkpoints/bm180_hrtem_denoise.pt` |
| `pacbed_restore` | `BM070` | 4D-STEM PACBED Restoration | **17.35 dB → 27.02 dB** (+9.7 dB) | `checkpoints/bm070_pacbed_restore.pt` |
| `catalyst_seg` | `BM204` | 3-Class Catalyst Seg. (Pt/Al$_2$O$_3$) | **mIoU 0.804** · Mean Conf 0.94+ | `checkpoints/bm204_catalyst_seg.pt` |
| `atomic_loc` | `BM007` | Multi-Crystal HAADF-STEM Loc. | **91 Atomic Columns** ($F_1 = 0.99$) | `checkpoints/bm007_atomic_loc.pt` |

Live FastAPI perturbation verification receipt: [`demo/curl_verification_receipt.json`](demo/curl_verification_receipt.json).

</details>

---

## 🗂️ Repository Structure

```text
AtomWeaver/
├── atomweaver/                  # Pure-PyTorch V5-Ultra architecture & HF auto-loader
├── openem/                      # AtomWeaver-OpenEM v1.2 manifests, firewall, 0D->3D atlas & 273-paper CSV
│   ├── v1_2/                    # Cryptographically verified SDK + 8/8 unit tests
│   ├── phase3b_verified/        # Verified macro knowledge & dynamic law JSONs
│   └── phase2_wave2a/           # Wave-2 timing & lineage audit JSON
├── notebooks/                   # Google Colab one-click zero-shot inference notebook
├── demo/                        # Gaia-ready FastAPI + Gradio frozen-weight inference service & Dockerfile
├── docs/                        # GitHub Pages interactive project portal & 1080p explainer video
├── scripts/                     # End-to-end reproducibility & verification scripts
├── DATA_CARD.md                 # Hugging Face Dataset Card (AtomWeaver-OpenEM v1.2)
└── MODEL_CARD.md                # Hugging Face Model Card (AtomWeaver-V5-Ultra)
```

---

## 📚 Citation

```bibtex
@article{zhou2026atomweaver,
  title   = {A Physics-Guided Foundation Model Paradigm for Data, Knowledge, and Law Recovery in Materials Electron Microscopy},
  author  = {Zhou, Wenbo and Zhang, Yongan and Gao, Wenpei and Smith, Jacob G. and Zhang, Chao and Wu, Jianbo and Wu, Tianhao and Chen, Yuntian and Deng, Tao and Zhang, Dongxiao},
  journal = {Submitted to Nature Machine Intelligence},
  year    = {2026},
  url     = {https://github.com/YonganZhang/AtomWeaver}
}
```

## 📜 License

Source code is released under the **MIT License** ([`LICENSE`](LICENSE)). Curated `AtomWeaver-OpenEM v1.2` benchmark manifests, atlases, and literature ledgers are released under **CC-BY-4.0** with full upstream attribution in [`openem/v1_2/OPENEM_LICENSE_AND_RIGHTS_LEDGER_V1_2.csv`](openem/v1_2/OPENEM_LICENSE_AND_RIGHTS_LEDGER_V1_2.csv).
