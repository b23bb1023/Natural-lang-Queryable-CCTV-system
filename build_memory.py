"""Build the visual memory of a video (or an image-sequence folder).

Examples
  python build_memory.py --source ../data/own_videos/room.mp4 --start "2026-11-05 16:55:00"
  python build_memory.py --source caviar:LeftBag_PickedUp --person-weights ../models/caviar_person.pt
"""
import argparse
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cctv_memory.config import Config  # noqa: E402
from cctv_memory.datasets import load_caviar  # noqa: E402
from cctv_memory.memory_store import MemoryStore  # noqa: E402
from cctv_memory.pipeline import MemoryBuilder  # noqa: E402
from cctv_memory.video_io import FrameSource  # noqa: E402
from cctv_memory import paths as _paths  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def open_source(spec: str, fps=None):
    if spec.startswith("caviar:"):
        seq = spec.split(":", 1)[1]
        gt = load_caviar(os.path.join(_paths.DATA, "caviar"), seq)
        return FrameSource(gt.frame_paths, fps=gt.fps), seq
    name = os.path.splitext(os.path.basename(os.path.normpath(spec)))[0]
    return FrameSource(spec, fps=fps), name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file, image folder, or caviar:<sequence>")
    ap.add_argument("--name", default=None)
    ap.add_argument("--memory", default=_paths.MEMORY)
    ap.add_argument("--start", default=None, help='wall-clock time of the first frame, e.g. "2026-11-05 17:00:00"')
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--person-weights", default=_paths.model("yolo26m.pt"),
                    help="COCO model (downloaded to ../models on first use) or a fine-tuned person model")
    ap.add_argument("--object-weights", default=None,
                    help="separate COCO model for objects when --person-weights is a fine-tuned person model")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--no-change", action="store_true", help="disable the class-agnostic change channel")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--nuisance", default=None, help="nuisance prior .npy for this camera (learned from earlier footage)")
    ap.add_argument("--tuned", default=None, help="key in outputs/tuned.json with validated tracker thresholds")
    ap.add_argument("--memory-params", default=None,
                    help="outputs/tuned_memory.json (re-linking / consolidation selected on train+val)")
    args = ap.parse_args()

    src, name = open_source(args.source, args.fps)
    name = args.name or name
    start = datetime.fromisoformat(args.start) if args.start else datetime.combine(datetime.today(), datetime.min.time()).replace(hour=17)
    cfg = Config()
    cfg.detector.imgsz = args.imgsz
    cfg.change.enabled = not args.no_change
    cfg.use_clip = not args.no_clip
    cfg.change.nuisance_prior = args.nuisance
    if args.tuned:
        import json
        for k, v in json.load(open(os.path.join(_paths.OUTPUTS, "tuned.json")))[args.tuned].items():
            setattr(cfg.tracker, k, v)
    if args.memory_params:
        import json
        tm = json.load(open(args.memory_params))
        st, co = tm["stitching"], tm["consolidation"]
        cfg.use_stitching = st["stitching"]
        cfg.entity.reacquire_s = st.get("reacquire_s", 0.0)
        # the stitching windows / appearance threshold selected together with the on/off switch
        cfg.entity.stitch_mid_s = st.get("mid", cfg.entity.stitch_mid_s)
        cfg.entity.stitch_border_s = st.get("border", cfg.entity.stitch_border_s)
        cfg.entity.stitch_min_app_sim = st.get("app", cfg.entity.stitch_min_app_sim)
        cfg.entity.consolidate_min_s, cfg.entity.consolidate_still = co["min_s"], co["still"]
    builder = MemoryBuilder(cfg, person_weights=args.person_weights, object_weights=args.object_weights)
    t0 = time.time()

    def progress(i, n, stage):
        print(f"\r{stage}: {i}/{n} frames ({i / max(time.time() - t0, 1e-6):.1f} fps)", end="", flush=True)

    mem = builder.run(src, progress=progress)
    print()
    store = MemoryStore(args.memory)
    vid = builder.save(mem, store, src, name, start)
    print(f"video '{name}' -> memory id {vid}: {len(mem['entities'])} entities, {len(mem['events'])} events, "
          f"{mem['n_frames']} frames in {mem['seconds']:.1f}s ({mem['n_frames'] / mem['seconds']:.1f} fps)")
    for e in mem["events"]:
        t = e.frame / mem["fps"]
        print(f"  {e.type:9s} {e.label:10s} #{e.entity_id:<4d} t={t:7.2f}s  actor={e.actor_id}")


if __name__ == "__main__":
    main()
