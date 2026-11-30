"""CCTV Memory: turning surveillance video into a searchable visual memory.

Pipeline:  frames -> detector -> multi-object tracker -> scene memory (entities, object
permanence, static-change channel, events) -> SQLite memory store -> natural-language
query engine (temporal reasoning + CLIP open-vocabulary search) -> evidence clips.
"""

__version__ = "1.0.0"

import os

# never let Ultralytics pip-install packages into the environment on its own (it did once, mid-run)
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
