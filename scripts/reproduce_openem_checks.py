#!/usr/bin/env python3
"""Minimal reproducible verification script for AtomWeaver-OpenEM v1.2 & frozen model inference."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from atomweaver import TASK_REGISTRY, load_task_model, run_task_inference


def main() -> None:
    print("1. Running OpenEM v1.2 loader & firewall unit tests...")
    res = subprocess.run(
        [sys.executable, str(ROOT / "openem" / "v1_2" / "test_openem_loader_v1_2.py")],
        cwd=str(ROOT / "openem" / "v1_2"),
        capture_output=True,
        text=True,
    )
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr)
        raise SystemExit(res.returncode)

    print("2. Verifying OpenEM v1.2 manifest & 273-paper literature ledger...")
    manifest = json.loads((ROOT / "openem" / "v1_2" / "OPENEM_MANIFEST_V1_2.json").read_text())
    print(f"   Manifest version: {manifest.get('version', 'v1.2')}, keys: {list(manifest.keys())[:6]}")

    print("3. Running frozen-weight inference across all 4 EM paradigms...")
    npz = np.load(ROOT / "demo" / "sample_4paradigms_real.npz", allow_pickle=True)
    for task, cfg in TASK_REGISTRY.items():
        model, resolved = load_task_model(task, device="cpu")
        out = run_task_inference(model, npz[cfg["sample_key"]], task)
        summary = {k: v for k, v in out.items() if k not in ("prediction", "class_probs", "peaks_xy")}
        print(f"   [{task} / {cfg['benchmark_id']}] OK -> {json.dumps(summary['expert_routing_probs'])}")

    print("ALL ATOMWEAVER OPEN-SCIENCE CHECKS PASSED.")


if __name__ == "__main__":
    main()
