# Usage

## Install

Python 3.10 or newer. On Linux with an NVIDIA GPU, install the CUDA build of PyTorch first
(https://pytorch.org). The CPU and Apple-silicon (MPS) wheels from PyPI work as they are.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt               # memory building, querying, web app
pip install -r requirements-slm.txt           # the LFM2.5 query translator (MLX on Apple silicon, transformers elsewhere)
python scripts/download_models.py             # YOLO26 / YOLO26-pose / YOLOE-26 / re-ID into models/, SigLIP 2 into the HF cache
```

`python scripts/download_models.py --check` lists what is present. The query translator weights go in
`models/slm/` (see [QUERY_LAYER.md](QUERY_LAYER.md)). Without them, a rule-based parser answers.

## Build a memory from a video

```bash
python build_memory.py --source path/to/video.mp4 --start "2026-11-05 16:55:00"
```

- `--source` takes a video file or a folder of frames.
- `--start` is the wall-clock time of the first frame, so questions like "after 5 pm" work.
- The memory is written to `memory/` (or `--memory DIR`), and several videos can share one memory.

The camera should be fixed (wall, shelf, pole, tripod).

## Ask questions

```bash
python ask.py "did anyone leave a bag behind?"
python ask.py "how many cars drove through after 16:52?" --clip     # also cut the evidence clip
python ask.py                                                        # interactive prompt
python -m cctv_memory.qlang --slm-model default --clip-model "did the person fall?"   # through the LFM2.5 translator
python app.py                                                        # web UI on http://127.0.0.1:7860
```

## Run the benchmark

```bash
python benchmark/tools/fetch_videos.py --root data/external            # openly licensed videos; others: benchmark/SOURCES.md
python scripts/run_benchmark.py --build --jobs 3                         # one memory per benchmark video
python scripts/run_benchmark.py --answer --tag mine                      # main set, all splits
python scripts/run_benchmark.py --answer --timing --tag mine_timing      # timing set
python benchmark/tools/evaluate.py --predictions benchmark/baselines/mine/predictions.jsonl --split test
```

Other options:
- `--variant natural` or `--variant vague` answers the reworded questions.
- `--translator rules` uses the rule-based parser.
- `--slm-hf models/slm/LFM2.5-350M --no-fallback --zero-shot-prompt` runs the base model.

## Other tools

| Command | What it does |
|---|---|
| `python scripts/eval_external.py --suite --jobs 4` | memory-level metrics (event precision / recall, tracking, counts) on the labelled external clips |
| `python scripts/enrich_memory.py --memory memory` | recompute derived events (falls, vehicle stops / starts / turns, getting in and out, pauses) on an existing memory |
| `python scripts/merge_memories.py --out memory_all memory_a/ memory_b/` | merge memories built in parallel |
| `python scripts/make_examples.py` | figures of correctly answered questions: original frame and the memory's boxes |
| `pytest -q` | unit tests (no weights or datasets needed) |

## Where files go

| Variable | Default | Holds |
|---|---|---|
| `CCTV_MEMORY_MODELS` | `models/` | model weights |
| `CCTV_MEMORY_DATA` | `data/` | datasets, caches, translator training data |
| `CCTV_MEMORY_OUTPUTS` | `outputs/` | evaluation outputs |
| `CCTV_MEMORY_DIR` | `memory/` | the default memory |
