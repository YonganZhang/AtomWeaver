"""AtomWeaver: Physics-Guided Foundation Model for Electron Microscopy."""

from .model import (
    AtomWeaverV5Cls,
    AtomWeaverV5Dense,
    AtomWeaverV5Tabular,
    EMPhysicsSensor12D,
    LayerNorm2d,
    PRMoEBlock,
    TASK_REGISTRY,
    build_v5_param_groups,
    detect_atomic_peaks,
    load_task_model,
    run_task_inference,
    select_val_gamma,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "LayerNorm2d",
    "EMPhysicsSensor12D",
    "PRMoEBlock",
    "AtomWeaverV5Dense",
    "AtomWeaverV5Cls",
    "AtomWeaverV5Tabular",
    "TASK_REGISTRY",
    "build_v5_param_groups",
    "select_val_gamma",
    "load_task_model",
    "detect_atomic_peaks",
    "run_task_inference",
]
