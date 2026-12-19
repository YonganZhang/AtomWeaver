"""
AtomWeaver V5-Ultra Live Frozen-Weight Inference Service (FastAPI).

Designed for local execution, Docker deployment, and plug-and-play Gaia platform integration.
Loads genuine frozen PyTorch checkpoints (auto-downloading from Hugging Face if not present locally)
and executes deterministic zero-shot inference on uploaded micrographs or built-in sample frames.
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atomweaver import TASK_REGISTRY, load_task_model, run_task_inference

app = FastAPI(
    title="AtomWeaver V5-Ultra Real-Weight Inference API",
    description="Zero-shot frozen-weight electron microscopy restoration, segmentation, and atomic localization.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_MODEL_CACHE: dict[str, tuple[Any, dict[str, Any]]] = {}
_SAMPLE_NPZ_PATH = ROOT / "demo" / "sample_4paradigms_real.npz"


def _get_model(task: str):
    if task not in TASK_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown task '{task}'. Valid: {list(TASK_REGISTRY.keys())}")
    if task not in _MODEL_CACHE:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _MODEL_CACHE[task] = load_task_model(task, device=device)
    return _MODEL_CACHE[task]


def _encode_png_b64(img: np.ndarray, mode: str, raw_in: np.ndarray | None = None, peaks_xy: np.ndarray | None = None) -> str:
    if mode == "restore":
        u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        pil = Image.fromarray(u8, mode="L")
    elif mode == "seg":
        base = raw_in if raw_in is not None else np.zeros_like(img, dtype=np.float32)
        rgb = np.stack([base] * 3, axis=-1)
        rgb[img == 1] = 0.55 * rgb[img == 1] + 0.45 * np.array([0.345, 0.510, 0.651])
        rgb[img == 2] = 0.45 * rgb[img == 2] + 0.55 * np.array([0.722, 0.322, 0.353])
        pil = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    else:
        base = raw_in if raw_in is not None else img
        rgb = np.stack([base] * 3, axis=-1)
        if peaks_xy is not None and len(peaks_xy) > 0:
            h, w = base.shape
            for x_f, y_f in peaks_xy:
                cx, cy = int(round(x_f)), int(round(y_f))
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        r2 = dx * dx + dy * dy
                        if 4 <= r2 <= 9:
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < h and 0 <= nx < w:
                                rgb[ny, nx] = np.array([0.88, 0.35, 0.39])
        pil = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "tasks": list(TASK_REGISTRY.keys()),
        "loaded_models": list(_MODEL_CACHE.keys()),
    }


@app.get("/tasks")
def list_tasks() -> dict[str, Any]:
    return {"tasks": TASK_REGISTRY}


@app.post("/predict")
async def predict(
    task: str = Form("hrtem_denoise"),
    threshold: float = Form(0.40),
    noise_sigma: float = Form(0.0),
    return_image: bool = Form(True),
    file: UploadFile | None = File(None),
) -> dict[str, Any]:
    """
    Run frozen-weight AtomWeaver inference.
    - Supply `file` (PNG/JPG/TIF micrograph) for custom zero-shot inference, OR
    - Omit `file` to run on the built-in real held-out micrograph (optionally perturbed by `noise_sigma`).
    """
    model, cfg = _get_model(task)

    if file is not None:
        raw_bytes = await file.read()
        try:
            pil = Image.open(io.BytesIO(raw_bytes)).convert("L")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        source = f"upload:{file.filename}"
    else:
        if not _SAMPLE_NPZ_PATH.is_file():
            raise HTTPException(status_code=404, detail="Built-in sample NPZ not found.")
        npz = np.load(_SAMPLE_NPZ_PATH, allow_pickle=True)
        arr = npz[cfg["sample_key"]].astype(np.float32)
        source = f"sample:{cfg['sample_key']}"

    if noise_sigma > 0.0:
        rng = np.random.default_rng(20261219)
        arr = np.clip(arr + rng.normal(0.0, float(noise_sigma), arr.shape).astype(np.float32), 0.0, 1.0)

    res = run_task_inference(model, arr, task=task, threshold=float(threshold))
    payload: dict[str, Any] = {
        "status": "ok",
        "task": task,
        "benchmark_id": cfg["benchmark_id"],
        "title": cfg["title"],
        "source": source,
        "noise_sigma_applied": float(noise_sigma),
        "mode": res["mode"],
        "input_shape": res["input_shape"],
        "input_mean": res["input_mean"],
        "input_std": res["input_std"],
        "expert_routing_probs": res["expert_routing_probs"],
        "physics_descriptor_12d": res["physics_descriptor_12d"],
    }
    for k in ("output_mean", "output_std", "l1_delta_vs_input", "class_fractions", "mean_confidence", "n_detected_atoms", "prob_max", "prob_mean"):
        if k in res:
            payload[k] = res[k]
    if return_image:
        payload["prediction_png_base64"] = _encode_png_b64(
            res["prediction"],
            mode=res["mode"],
            raw_in=arr,
            peaks_xy=res.get("peaks_xy"),
        )
    return payload


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=7860)
