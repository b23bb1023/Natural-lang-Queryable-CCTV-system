"""Where models, data, memories and outputs live.

Everything defaults to folders next to the package in the repository root (models/, data/, outputs/, memory/,
benchmark/). Each can be moved with an environment variable, e.g. to keep the large models on another disk:

    CCTV_MEMORY_ROOT      repository root (default: the folder that contains cctv_memory/)
    CCTV_MEMORY_MODELS    model weights            (default: <root>/models)
    CCTV_MEMORY_DATA      datasets and caches      (default: <root>/data)
    CCTV_MEMORY_OUTPUTS   evaluation outputs       (default: <root>/outputs)
    CCTV_MEMORY_DIR       default memory folder    (default: <root>/memory)
"""
import os

_PKG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("CCTV_MEMORY_ROOT") or os.path.join(_PKG, ".."))
MODELS = os.environ.get("CCTV_MEMORY_MODELS") or os.path.join(ROOT, "models")
DATA = os.environ.get("CCTV_MEMORY_DATA") or os.path.join(ROOT, "data")
EXTERNAL = os.path.join(DATA, "external")
OUTPUTS = os.environ.get("CCTV_MEMORY_OUTPUTS") or os.path.join(ROOT, "outputs")
MEMORY = os.environ.get("CCTV_MEMORY_DIR") or os.path.join(ROOT, "memory")
BENCH = os.path.join(ROOT, "benchmark")


def model(name: str) -> str:
    """A weights file: absolute paths and paths that exist are kept, bare names resolve inside MODELS."""
    if os.path.isabs(name) or os.path.exists(name):
        return name
    return os.path.join(MODELS, name)
