# Evaluation

The end-to-end evaluation of the system on **CCTV-MemQA** v1.0.0 (`benchmark/`). Every question is answered from
a memory built from the video, and the answer is scored against human annotations.

## Setup

- **Memory:** YOLO26m detection with high-resolution tiles and YOLOE-26 open-vocabulary objects; tracking with re-ID;
  YOLO26-pose; SigLIP 2 verification and naming; the physical layer and derived events (see
  [HOW_IT_WORKS.md](HOW_IT_WORKS.md)).
- **Translators compared:**
  - **LFM2.5-350M v6:** the fine-tuned model, MLX 8-bit;
  - **LFM2.5-350M base:** the same model without fine-tuning, zero-shot. It gets the full instructions and JSON
    schema in the prompt, schema-constrained decoding, and no fallback;
  - **the rule-based parser.**
- **Benchmark:** 182 main questions (146 test / 36 dev) in four categories, plus a separate timing set of 16
  questions, on 90 videos from 7 public sources. Every answer comes from human labels.
- **Scoring** (`benchmark/tools/evaluate.py`):
  - yes/no: exact;
  - counts: within a small tolerance (0 up to 2, 1 up to 10, 10 % above);
  - labels: any accepted name;
  - timing: inside the labelled window ±2 s.
- **Development:** every rule in the memory and translator was developed on the dev split. Test numbers are
  reported.

## Main results (test split, 146 questions)

| Category | Questions | **LFM2.5 v6** | LFM2.5 base | Rules |
|---|---|---|---|---|
| **Objects:** detection; put down, picked up, left behind | 22 | **0.86** | 0.00 | 0.77 |
| **Animals:** detection and recognition | 14 | **0.86** | 0.00 | 0.64 |
| **Vehicles:** motion (start, stop, turn, U-turn, reverse) and counts | 39 | **0.64** | 0.00 | 0.67 |
| **People:** detection, counts, falls | 71 | **0.70** | 0.04 | 0.58 |
| **Accuracy** | 146 | **0.726** | 0.021 | 0.637 |
| Category average | | **0.766** | 0.011 | 0.665 |

Dev split (36 questions): v6 0.806.

### Within each category (v6)

| Category | Question form | Right |
|---|---|---|
| Objects | was an object put down / picked up / left (optionally after a clock time) | 19 / 22 |
| Animals | did an animal appear | 6 / 7 |
| Animals | what kind of animal | 6 / 7 |
| Vehicles | did a vehicle start, stop, turn, U-turn, reverse; did anyone ride a bicycle | 15 / 19 |
| Vehicles | which vehicle types drove through | 10 / 14 |
| Vehicles | how many vehicles | 0 / 6 |
| People | did anyone appear, stand still | 7 / 10 |
| People | how many people (total, most at once, at a clock time) | 10 / 16 |
| People | did the person fall | 33 / 45 |

## Base LFM2.5 against fine-tuned v6

| | LFM2.5-350M base (zero-shot) | **LFM2.5-350M v6** |
|---|---|---|
| End-to-end accuracy, test | 0.021 | **0.726** |
| Timing questions | 0.00 (0 / 16) | **0.44** |
| Translation accuracy, held-out generated questions (525) | n/a | 0.94 |
| Translation accuracy, hand-written questions (30 / 30 / 40) | n/a | 0.80 / 0.87 / 0.90 |
| Median latency | 4.9 s (transformers, MPS) | 130 ms (MLX 8-bit) |

Without fine-tuning, 87 % of the base model's outputs are not valid query programs: most have no subject at all. The valid ones are mostly wrong, with word fragments as entities (an entity named "stop", a person called "turn_LEFT"). With the short prompt that v6 is trained on, the base model gets 0 of 182.

v6 is a LoRA fine-tune (r = 32) on 19,296 generated question → program pairs with checked natural rewrites. The
benchmark's questions were never in its training data. Details: [QUERY_LAYER.md](QUERY_LAYER.md).

## Wording robustness (test, v6)

| Wording | Questions | Accuracy | Category average |
|---|---|---|---|
| Reference | 146 | 0.726 | 0.766 |
| Natural rewrites | 144 | 0.729 | 0.763 |
| Vague rewrites | 51 | 0.706 | 0.719 |

## Timing questions (16, scored separately)

| | LFM2.5 v6 | LFM2.5 base | Rules |
|---|---|---|---|
| Accuracy | **0.44** (7 / 16) | 0.00 (0 / 16) | 0.25 (4 / 16) |
| Objects / vehicles / people | 0.25 / 0.50 / 0.50 | | 0.25 / 0.17 / 0.33 |

## By recording condition (test, v6)

| Condition | Accuracy (questions) |
|---|---|
| Indoor / outdoor | 0.77 (97) / 0.63 (49) |
| Camera trap (ground level) | 0.86 (14) |
| High view / elevated / eye-level home camera | 0.71 (17) / 0.69 (64) / 0.73 (45) |
| Overhead fisheye | 0.75 (4) |
| Home clips by day / at night | 0.80 (30) / 0.67 (12) |
| By source: CAVIAR / MEVA / Commons / PIROPO / GMDCSA-24 / UrbanTracker / Mall | 0.88 / 0.81 / 0.86 / 0.75 / 0.73 / 0.61 / 0.00 |

## Error analysis (test, v6: 40 of 146 wrong)

| Category | Wrong | What happened |
|---|---|---|
| People | 21 | 12 falls missed (fast falls where the pose is lost for a moment, very short clips); 6 counts off (4 too low, mostly the dense mall crowd; 2 too high from split tracks); 3 presence or standing-still answers |
| Vehicles | 14 | 6 counts off (4 too high from parked cars and split tracks, 2 too low); 4 manoeuvres missed or reported wrongly on short or partly visible paths; 4 vehicle-type answers wrong (bicycles are rarely detected as their own class) |
| Objects | 3 | 2 false put-downs, 1 missed pick-up |
| Animals | 2 | 1 small animal not detected, 1 named as a related species |

## Memory-level metrics (external suite of 19 labelled clips)

| | Score |
|---|---|
| People entering / leaving the view: precision / recall | 0.77 / 0.85 |
| Vehicles entering / leaving the view: precision / recall | 0.73 / 0.74 |
| Animals named correctly | 22 / 22 |
| Overhead people count, mean absolute error (PIROPO) | 0.88 |

From `python scripts/eval_external.py --suite`.

## Speed

| | |
|---|---|
| Building a memory, live detection, 1080p | 17 fps |
| Building a memory, live detection, 1024×576 | 19 fps |
| Building a memory with cached detections | 63 fps (median per clip, 4 workers) |
| Answering a question (LFM2.5 v6, MLX 8-bit, Apple silicon) | 130 ms median, 181 ms 95th percentile |

## Reproducing

```bash
python scripts/run_benchmark.py --build --jobs 3
python scripts/run_benchmark.py --answer --tag v6                                   # main set
python scripts/run_benchmark.py --answer --timing --tag v6_timing                   # timing set
python scripts/run_benchmark.py --answer --slm-hf models/slm/LFM2.5-350M --no-fallback --zero-shot-prompt --tag base
python scripts/run_benchmark.py --answer --translator rules --tag rules
python benchmark/tools/evaluate.py --predictions benchmark/baselines/v6/predictions.jsonl --split test
```
