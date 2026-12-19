"""
AtomWeaver V5-Ultra Interactive Gradio Demo (Ready for Local & Gaia Platform Deployment).

Launch locally:
    python demo/app_gradio.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atomweaver import TASK_REGISTRY, load_task_model, run_task_inference

_CACHE: dict[str, tuple] = {}
_NPZ = ROOT / "demo" / "sample_4paradigms_real.npz"


def _predict_gradio(task: str, image: np.ndarray | None, threshold: float = 0.40):
    if task not in _CACHE:
        _CACHE[task] = load_task_model(task, device="cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = _CACHE[task]

    if image is None:
        npz = np.load(_NPZ, allow_pickle=True)
        arr = npz[cfg["sample_key"]].astype(np.float32)
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1)
        if arr.max() > 1.001:
            arr = arr / 255.0

    res = run_task_inference(model, arr, task=task, threshold=float(threshold))
    pred = res["prediction"]
    if res["mode"] == "restore":
        out_img = np.clip(pred * 255.0, 0, 255).astype(np.uint8)
    elif res["mode"] == "seg":
        rgb = np.stack([arr] * 3, axis=-1)
        rgb[pred == 1] = 0.55 * rgb[pred == 1] + 0.45 * np.array([0.345, 0.510, 0.651])
        rgb[pred == 2] = 0.45 * rgb[pred == 2] + 0.55 * np.array([0.722, 0.322, 0.353])
        out_img = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    else:
        rgb = np.stack([arr] * 3, axis=-1)
        h, w = arr.shape
        for xf, yf in res["peaks_xy"]:
            cx, cy = int(round(xf)), int(round(yf))
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    if 4 <= dx * dx + dy * dy <= 9:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w:
                            rgb[ny, nx] = np.array([0.88, 0.35, 0.39])
        out_img = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

    meta = {k: v for k, v in res.items() if k not in ("prediction", "class_probs", "peaks_xy")}
    return Image.fromarray(out_img), json.dumps(meta, indent=2)


def build_interface():
    import gradio as gr

    with gr.Blocks(title="AtomWeaver V5-Ultra — Zero-Shot EM Inference") as demo:
        gr.Markdown(
            "# AtomWeaver V5-Ultra — Zero-Shot Electron Microscopy Sandbox\n"
            "Upload any grayscale electron micrograph (or leave blank to test built-in held-out frames) "
            "and run real frozen **AtomWeaver V5-Ultra** weights without retraining."
        )
        with gr.Row():
            with gr.Column():
                task_dd = gr.Dropdown(
                    choices=list(TASK_REGISTRY.keys()),
                    value="hrtem_denoise",
                    label="Task Paradigm",
                )
                img_in = gr.Image(type="numpy", label="Input Micrograph (optional — leave blank for built-in test sample)")
                thr = gr.Slider(0.15, 0.85, value=0.40, step=0.05, label="Atomic Localization Peak Threshold (BM007)")
                btn = gr.Button("Run Frozen AtomWeaver Inference", variant="primary")
            with gr.Column():
                img_out = gr.Image(type="pil", label="AtomWeaver V5-Ultra Output")
                meta_out = gr.Code(language="json", label="12-D Physics Descriptor & MoE Expert Routing")
        btn.click(_predict_gradio, inputs=[task_dd, img_in, thr], outputs=[img_out, meta_out])
    return demo


if __name__ == "__main__":
    demo = build_interface()
    demo.launch(server_name="0.0.0.0", server_port=7861)
