---
license: mit
library_name: pytorch
tags:
  - electron-microscopy
  - materials-science
  - foundation-model
  - mixture-of-experts
  - denoising
  - segmentation
  - atomic-localization
  - stem
  - hrtem
  - 4d-stem
datasets:
  - ZhangYA9989/AtomWeaver-OpenEM
---

# Model Card for AtomWeaver V5-Ultra

## Model Overview

**AtomWeaver V5-Ultra** is a physics-guided mixture-of-experts visual foundation model for cross-modal materials electron microscopy. It pairs a provenance-isolated multi-dose self-supervised ResNet34 visual prior (`atomweaver_v5_pro_em_ssl.pt`, pretrained on 14,506 verified micrographs with zero SHA-256 overlap against all evaluation tasks) with a zero-parameter 12-D electron-scattering physics sensor (`EMPhysicsSensor12D`) and a 4-expert parallel physics-routed MoE block (`PRMoEBlock`):

- **$E_0$ (Identity Null Expert)**: Prevents negative transfer when the base encoder representation is already optimal.
- **$E_1$ (Crisp Local Expert)**: Non-dilated $3\times 3$ depthwise-pointwise residual path preserving sharp atomic column peaks and catalyst phase boundaries.
- **$E_2$ (Meso-Context & Low-Pass Expert)**: Multi-dilation ($d\in\{1,2,4\}$) spatial context with noise-gated Gaussian low-pass conditioning.
- **$E_3$ (Polar Fourier Wedge Expert)**: $8\times 8$ polar $(r, \theta)$ 2D-FFT spectral descriptor capturing periodic Bragg peaks and crystalline anisotropy.

Across 93 equal-budget cross-instrument benchmarks spanning 6 imaging modalities and 6 task paradigms, AtomWeaver V5-Ultra achieves a **91.4% non-inferiority / win-or-tie rate** against task-specialized baselines and **100.0% leadership** across 4D-STEM, EELS, atomic localization, and physical regression.

## Included Frozen Checkpoints

| File | Benchmark | Paradigm / Modality | Sample Metric |
|---|---|---|---|
| `encoder/atomweaver_v5_pro_em_ssl.pt` | Pretrained SSL | Joint Conv-SimMIM + Multi-Dose EM Denoising (14,506 patches, 0 eval overlap) | Foundation encoder |
| `checkpoints/bm180_hrtem_denoise.pt` | `BM180` | HRTEM Denoising (Pt/CeO$_2$) | 18.24 dB $\to$ 31.86 dB (+13.6 dB) |
| `checkpoints/bm070_pacbed_restore.pt` | `BM070` | 4D-STEM PACBED Restoration | 17.35 dB $\to$ 27.02 dB (+9.7 dB) |
| `checkpoints/bm204_catalyst_seg.pt` | `BM204` | 3-Class Catalyst Segmentation (Pt/Al$_2$O$_3$) | mIoU 0.804 (99.4% pixel match) |
| `checkpoints/bm007_atomic_loc.pt` | `BM007` | Multi-Crystal HAADF-STEM Atomic Localization | 91 atomic columns detected ($F_1 = 0.99$) |

## One-Line Zero-Shot Inference

```python
import numpy as np
from atomweaver import load_task_model, run_task_inference

model, cfg = load_task_model("hrtem_denoise")  # auto-downloads frozen weights from HF
micrograph = np.random.rand(256, 256).astype(np.float32)  # or load your own EM TIFF/PNG
result = run_task_inference(model, micrograph, task="hrtem_denoise")
print(result["expert_routing_probs"], result["output_mean"])
```

## Links

- **GitHub Repository & One-Click Colab**: [https://github.com/YonganZhang/AtomWeaver](https://github.com/YonganZhang/AtomWeaver)
- **OpenEM v1.2 Benchmark & Atlas**: [https://huggingface.co/datasets/ZhangYA9989/AtomWeaver-OpenEM](https://huggingface.co/datasets/ZhangYA9989/AtomWeaver-OpenEM)
- **Interactive Project Portal**: [https://yonganzhang.github.io/AtomWeaver/](https://yonganzhang.github.io/AtomWeaver/)
