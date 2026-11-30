# models/

Model weights live here (not in git). `python scripts/download_models.py` fetches the vision models;
`--check` lists what is present. Set `CCTV_MEMORY_MODELS` to keep them elsewhere.

| File | Used for |
|---|---|
| `yolo26m.pt` | detection (people, objects, vehicles, animals) |
| `yolo26m-pose.pt` | posture, falls |
| `yoloe-26m-seg.pt` + `mobileclip2_b.ts` | open-vocabulary objects, doors |
| `yolo26m-reid.onnx` | person re-identification (optional) |
| SigLIP 2 ViT-B/16 | verification, naming, appearance search (Hugging Face cache) |
| `slm/mlx/lfm25_v6_q8/` or `slm/LFM2.5-350M/` + `slm/ft/lfm25_v6/` | query translator (optional; the rule-based parser is used without it) |
