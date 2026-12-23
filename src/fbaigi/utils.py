"""Small helpers: seeding, atomic saves, logging, environment report."""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import random
import shutil
import socket
import sys
import time
import uuid

import numpy as np

SESSION_ID = os.environ.get("FBAIGI_SESSION_ID") or (
    _dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])   # workers inherit it
_LOG_FILE = None


def set_log_file(path: str | None) -> None:
    """None: print only (worker processes, whose stdout the parent keeps)."""
    global _LOG_FILE
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    _LOG_FILE = path


def log(*msg) -> None:
    line = f"[{_dt.datetime.now():%H:%M:%S}] " + " ".join(str(m) for m in msg)
    print(line, flush=True)
    if _LOG_FILE:
        with open(_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{SESSION_ID} {line}\n")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def atomic_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{uuid.uuid4().hex[:6]}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)
    os.replace(tmp, path)


def atomic_torch_save(obj, path: str) -> None:
    """Write to a temporary file and rename, so a Colab disconnect in the middle
    of a save never leaves a corrupt checkpoint behind."""
    import torch
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{uuid.uuid4().hex[:6]}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _ram_gb() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024 ** 2, 2)
    except OSError:
        return None
    return None


def env_info(paths=()) -> dict:
    """Everything the paper's 'experimental environment' table needs."""
    info = {
        "session_id": SESSION_ID,
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "colab": "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ,
        "colab_release": os.environ.get("COLAB_RELEASE_TAG"),
    }
    try:
        import PIL
        import sklearn
        import torch
        import torchvision
        info.update({
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "pillow": PIL.__version__, "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        })
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update({"gpu": p.name, "gpu_mem_gb": round(p.total_memory / 1024 ** 3, 2)})
    except ImportError:
        pass
    for p in paths:
        try:
            du = shutil.disk_usage(p)
            info[f"disk_free_gb:{p}"] = round(du.free / 1024 ** 3, 1)
            info[f"disk_total_gb:{p}"] = round(du.total / 1024 ** 3, 1)
        except OSError:
            pass
    return info


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self) -> float:
        return time.time() - self.t0
