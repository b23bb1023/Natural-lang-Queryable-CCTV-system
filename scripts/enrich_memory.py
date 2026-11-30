"""Add derived events (posture changes, falls, vehicle stops / starts, where people entered / left) to existing
memories, without processing the videos again. See cctv_memory/enrich.py.

    python scripts/enrich_memory.py --bench [--only gmdcsa24] [--split dev]   # the benchmark memories (memory_bench/)
    python scripts/enrich_memory.py --memory ../memory                        # every video of one memory folder
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from cctv_memory.enrich import enrich_store  # noqa: E402
from cctv_memory.memory_store import MemoryStore  # noqa: E402

MODELS = os.path.normpath(os.path.join(HERE, "..", "models"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--memory", default=None)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--split", default="all", choices=("all", "dev", "test"))
    args = ap.parse_args()
    if args.bench:
        from run_benchmark import BENCH, make_source, store_dir
        videos = [json.loads(l) for l in open(os.path.join(BENCH, "data", "videos.jsonl"))]
        videos = [v for v in videos if (not args.only or any(v["video_id"].startswith(o) for o in args.only))
                  and (args.split == "all" or v["split"] == args.split)]
        for v in videos:
            store = MemoryStore(store_dir(v))
            _, src, _ = make_source(v)
            print(v["video_id"], enrich_store(store, 1, src, MODELS), flush=True)
            store.con.close()
    elif args.memory:
        from cctv_memory.video_io import FrameSource
        store = MemoryStore(args.memory)
        for vid, source, fps in store.con.execute("SELECT id, source, fps FROM videos").fetchall():
            src = FrameSource(source if not source.startswith("frames:") else json.loads(source[7:]), fps=fps)
            print(vid, enrich_store(store, vid, src, MODELS), flush=True)


if __name__ == "__main__":
    main()
