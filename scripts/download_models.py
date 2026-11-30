"""Download the model weights the system uses into models/ (or $CCTV_MEMORY_MODELS).

    python scripts/download_models.py            # detection, pose, re-ID, open-vocabulary, SigLIP 2
    python scripts/download_models.py --check    # only report what is present

* YOLO26m / YOLO26m-pose / YOLOE-26m-seg (+ its MobileCLIP2 text encoder) / YOLO26m re-ID: Ultralytics release assets.
* SigLIP 2 ViT-B/16 (256 px): from the Hugging Face hub through open_clip, cached in ~/.cache/huggingface.
* Query translator (optional; without it the rule-based parser answers): LFM2.5-350M + the fine-tuned LoRA adapter
  (models/slm/LFM2.5-350M, models/slm/ft/lfm25_v6) or its MLX export (models/slm/mlx/lfm25_v6_q8). These are not
  downloaded by this script: see docs/QUERY_LAYER_DESIGN.md to train them, or place released files there.
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cctv_memory import paths  # noqa: E402

ULTRALYTICS = ["yolo26m.pt", "yolo26m-pose.pt", "yoloe-26m-seg.pt", "mobileclip2_b.ts", "yolo26m-reid.onnx"]
SLM = ["slm/mlx/lfm25_v6_q8/config.json", "slm/LFM2.5-350M/config.json", "slm/ft/lfm25_v6/adapter_config.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    os.makedirs(paths.MODELS, exist_ok=True)
    missing = [w for w in ULTRALYTICS if not os.path.exists(os.path.join(paths.MODELS, w))]
    for w in ULTRALYTICS:
        print(("present  " if w not in missing else "missing  ") + w)
    for f in SLM:
        print(("present  " if os.path.exists(os.path.join(paths.MODELS, f)) else "absent   ") + f + "  (optional)")
    if args.check:
        return
    if missing:
        from ultralytics.utils.downloads import attempt_download_asset
        cwd = os.getcwd()
        os.chdir(paths.MODELS)
        try:
            for w in missing:
                try:
                    got = attempt_download_asset(w)
                    if got and os.path.abspath(got) != os.path.join(paths.MODELS, w) and os.path.exists(got):
                        shutil.move(got, os.path.join(paths.MODELS, w))
                    print("downloaded", w)
                except Exception as e:   # the re-ID model is optional: tracking falls back to colour histograms
                    print(f"could not download {w}: {e}")
        finally:
            os.chdir(cwd)
    try:
        from cctv_memory.appearance import ClipEmbedder
        ClipEmbedder()      # fetches SigLIP 2 into the Hugging Face cache on first use
        print("SigLIP 2 ready")
    except Exception as e:
        print("SigLIP 2 not available:", e)


if __name__ == "__main__":
    main()
