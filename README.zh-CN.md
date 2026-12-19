<p align="center">
  <img src="assets/banner_hero.svg" alt="AtomWeaver" width="100%"/>
</p>

<p align="center">
  <a href="https://yonganzhang.github.io/AtomWeaver/"><img src="https://img.shields.io/badge/项目交互门户-在线访问-B8525A?style=for-the-badge" alt="Portal"/></a>
  <a href="https://colab.research.google.com/github/YonganZhang/AtomWeaver/blob/main/notebooks/AtomWeaver_OneClick_Colab.ipynb"><img src="https://img.shields.io/badge/Colab-一键零样本推理-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open In Colab"/></a>
  <a href="https://huggingface.co/ZhangYA9989/AtomWeaver-V5-Ultra"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20冻结权重-AtomWeaver--V5--Ultra-FFD21E?style=for-the-badge" alt="HF Weights"/></a>
  <a href="https://huggingface.co/datasets/ZhangYA9989/AtomWeaver-OpenEM"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20开源基准-AtomWeaver--OpenEM%20v1.2-5882A6?style=for-the-badge" alt="HF OpenEM"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

---

## 🎬 视频概览

### 研究总览

<p align="center">
  <a href="https://yonganzhang.github.io/AtomWeaver/#overview-video">
    <img src="docs/assets/video_poster_play.png" alt="观看 AtomWeaver 1080p 研究解说视频" width="100%"/>
  </a>
</p>

---

## 📄 研究摘要

原子分辨电子显微学能够直接观测单原子、异质界面与原位结构演化，但现有电镜视觉模型长期困于单一仪器与单一任务，同时公开文献归档在导出时普遍剥离原生探测器像素标尺与硬件帧时钟。**AtomWeaver** 提出一套物理引导的跨模态视觉基础模型与“**数据回收 → 知识回收 → 规律回收**”三级协同范式：

- **物理引导跨模态基础模型（`AtomWeaver V5-Ultra`）**：耦合防泄漏多剂量自监督视觉先验、零参数 12 维电子散射物理传感器（`EMPhysicsSensor12D`）与并行四专家物理路由混合专家模块（`PRMoEBlock`），在 **93 项跨仪器等预算基准** 上实现 **91.4%** 不败率，并在 4D-STEM、EELS、原子定位与物理回归四大核心任务族达成 **100.0%** 领先。
- **数据回收与 `AtomWeaver-OpenEM v1.2` 基准**：系统审计 **273 篇出版商实证核验文献**（`255` 份公开档案），揭示仅约 **5%** 保留完整原生探测器标头；通过 SHA-256 跨源防泄漏防火墙（`0` 重叠）与热漂移提纯（清除 **86.7%** 伪步长噪声），发布标准化开源基准。
- **知识回收（0D → 3D 定量物理图谱）**：在统一无参物理标尺下将跨维度沉睡静态电镜图转化为定量结构图谱，覆盖 **24 条原生标头探测通道**，揭示无约束局部晶格应变离散度由 0D 单原子掺杂的 **14.8%** 单调收敛至 3D 纳米晶的 **1.1%**，并定量刻画铁电准同型相界 **63.7%** 极化降幅。
- **规律回收与归档元数据瓶颈诊断**：拓展至标定原位视频队列，确立局域化学逃逸势垒主导单原子稳定性（单原子较二聚体具备 **4.5 倍** 本征驻留优势并满足可逆通量平衡），同时证实“导出时剥离原生探测器标头与硬件帧时钟”而非视觉模型能力，才是当前自主材料发现的首要瓶颈。

---

## 🚀 快速上手

1. **Google Colab 一键运行（免本地配环境）**：直接打开 [`notebooks/AtomWeaver_OneClick_Colab.ipynb`](https://colab.research.google.com/github/YonganZhang/AtomWeaver/blob/main/notebooks/AtomWeaver_OneClick_Colab.ipynb)，自动从 Hugging Face 拉取冻结权重，运行四大电镜任务并支持上传任意新电镜图零样本推理。
2. **本地 5 行复现验证**：
   ```bash
   git clone https://github.com/YonganZhang/AtomWeaver.git && cd AtomWeaver
   pip install -r requirements.txt
   python scripts/reproduce_openem_checks.py
   ```
3. **启动真实权重推理 API（可直接接入盖亚平台）**：
   ```bash
   uvicorn demo.app_fastapi:app --host 0.0.0.0 --port 7860
   ```

---

## 🔬 架构流程

<p align="center">
  <img src="assets/workflow_animated.svg" alt="AtomWeaver 物理路由混合专家与三级回收流程" width="100%"/>
</p>

## 📚 引用与许可

代码采用 **MIT** 开源协议，**AtomWeaver-OpenEM v1.2** 基准与图谱采用 **CC-BY-4.0** 协议并完整保留上游出处台账。完整交互门户与全部结果图表请访问：[https://yonganzhang.github.io/AtomWeaver/](https://yonganzhang.github.io/AtomWeaver/)。
