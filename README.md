# Natural-language Queryable CCTV System

Point it at fixed-camera footage, let it watch **once**, then **ask questions in plain English**. It answers from
a structured memory of what happened, with the time and the evidence:

```
> did anyone put an object down?           Yes. the bottle was placed at 14:55:04; placed by person #2
> what was the most people visible at once? At most 5 people at the same time: 08:10:00
> did any vehicle start moving?            Yes. the SUV started moving at 15:15:03
> did the person fall?                     Yes. person #1 fell at 19:30:04
> what kind of animal appears?             lynx
```

A detection and tracking pipeline (YOLO26, YOLOE-26, SigLIP 2, YOLO26-pose) writes the memory. A fine-tuned
**350M-parameter language model (LFM2.5-350M, translator v6)** turns each question into a query program. Execution
is deterministic, so every answer points back to stored detections.

![A vehicle starting to move](docs/images/example_vehicles.jpg)

## Results

Measured on **CCTV-MemQA** ([benchmark/](benchmark/)), 182 questions on 90 public surveillance-style videos
(street intersections, campus, bus station, shopping centre, homes, camera traps). Every answer is checked against
human annotations. Scores are for the 146-question **test split**.

| Category | Questions | **LFM2.5 v6 (fine-tuned)** | LFM2.5-350M base | Rule-based parser |
|---|---|---|---|---|
| Objects: detection, put down / picked up / left | 22 | **0.86** | 0.00 | 0.77 |
| Animals: detection and recognition | 14 | **0.86** | 0.00 | 0.64 |
| Vehicles: motion (start / stop / turn) and counts | 39 | **0.64** | 0.00 | 0.67 |
| People: detection, counts, falls | 71 | **0.70** | 0.04 | 0.58 |
| **All (accuracy)** | **146** | **0.726** | 0.021 | 0.637 |
| Category average | | **0.766** | 0.011 | 0.665 |

### Base LFM2.5 against the fine-tuned v6

Both models get the same question and run on the same memory, and both use JSON-schema-constrained decoding. The
base model also receives the full instructions and schema.
- **Base LFM2.5-350M:** 87 % of its outputs are not valid query programs, and it answers 0.021 end-to-end.
- **v6 (LoRA fine-tune):** **0.726** end-to-end. On held-out translation tests, its programs are right 94 % of the
  time, and 80–90 % on hand-written questions.

Fine-tuning a 350M model on generated question → program pairs is what makes the system work. It also runs in
about 130 ms per question on a laptop (MLX, 8-bit).

| Translator | End-to-end accuracy (test) | Translation accuracy (held-out) | Size | Latency |
|---|---|---|---|---|
| LFM2.5-350M base, zero-shot | 0.021 | n/a | 0.7 GB | 4.9 s (transformers, long zero-shot prompt) |
| **LFM2.5-350M v6** | **0.726** | 0.94 | 364 MB (8-bit) | 130 ms |

### Timing questions (reported separately)

"When did … first happen?" is right if the answer falls inside the labelled moment (±2 s). There are 16 questions.

| | LFM2.5 v6 | LFM2.5 base | Rule-based parser |
|---|---|---|---|
| Timing accuracy | **0.44** (7 / 16) | 0.00 (0 / 16) | 0.25 (4 / 16) |

### Other measurements

| | |
|---|---|
| Natural rewording of the questions / vague wording | 0.729 / 0.706 (the reference wording scores 0.726) |
| "Yes" answers that also point at the right moment | 0.45 |
| Indoor / outdoor | 0.77 / 0.63 |
| Camera traps / overhead fisheye / eye-level home cameras | 0.86 / 0.75 / 0.73 |
| Answer time (Apple-silicon laptop) | 130 ms median |
| Memory building, 1080p, live detection | 17 fps (63 fps with cached detections) |

Questions about doors are not yet covered by the translator's training.

Full results and error analysis: [docs/EVALUATION.md](docs/EVALUATION.md).

## Examples

Each figure shows the original frame and the same frame with the memory's detections and tracks. Under it are the
question, the system's answer and the ground truth. All are test questions the system answered correctly.

| | |
|---|---|
| ![Object put down](docs/images/example_objects.jpg) | ![Animal recognised](docs/images/example_animals.jpg) |
| ![Most people at once](docs/images/example_people_count.jpg) | ![A fall](docs/images/example_people_fall.jpg) |
| ![Vehicle starts moving](docs/images/example_vehicles.jpg) | ![When the person fell](docs/images/example_timing.jpg) |

## How it works

1. **Detection:** YOLO26m for people, objects, vehicles and animals, with high-resolution tiles for small objects
   in HD video. YOLOE-26 adds open-vocabulary objects such as boxes, parcels, shopping bags and trolleys.
2. **Tracking:** ByteTrack-style multi-object tracking. Tracks are stitched into persistent identities with re-ID
   embeddings and speed-bounded re-linking.
3. **Verification:** SigLIP 2 checks every non-person track, rejects shadows, reflections and foliage, and names
   what it sees (fox, lynx, SUV, cardboard box).
4. **Physical layer:**
   - camera calibration learned from the people in view, giving ground positions, speeds and headings;
   - object permanence: put down, taken, moved, left, each with the person responsible;
   - derived events: falls, vehicle start / stop / turn / reverse, getting in and out of vehicles, people pausing.
5. **Memory:** SQLite with entities, events, per-frame trajectories and image embeddings.
6. **Questions:** LFM2.5-350M v6 turns the question into a query program (what, when, how many, time filters,
   relations). The executor runs it on the memory and returns the answer, the moment and an evidence clip.

Details: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) · [docs/QUERY_LAYER.md](docs/QUERY_LAYER.md) ·
[docs/MEMORY_SCHEMA.md](docs/MEMORY_SCHEMA.md)

## Quick start

```bash
pip install -r requirements.txt -r requirements-slm.txt
python scripts/download_models.py                  # vision models into models/
python build_memory.py --source my_video.mp4 --start "2026-11-05 16:55:00"
python ask.py "did anyone leave a bag behind?"
python app.py                                       # web UI
```

The query translator weights go in `models/slm/` (see [docs/QUERY_LAYER.md](docs/QUERY_LAYER.md)); without them
a rule-based parser answers. More in [docs/USAGE.md](docs/USAGE.md).

## Repository layout

| Path | Contents |
|---|---|
| `cctv_memory/` | the package: detection, tracking, verification, physical layer, derived events, memory, query layer (`qlang/`) |
| `build_memory.py`, `ask.py`, `app.py` | command line and web app |
| `scripts/` | benchmark runner, memory-level evaluation, translator training and export, examples, tools |
| `benchmark/` | CCTV-MemQA: questions, scorer, tools, dataset card, reference results |
| `docs/` | evaluation, how it works, query layer, memory schema, usage, figures |
| `tests/` | unit tests (no weights or datasets needed) |
| `models/`, `data/` | weights and datasets (not in git; see their READMEs) |

## Author

**Raghava Karthikeya** ([@b23bb1023](https://github.com/b23bb1023)).

## Licence

Code: Apache-2.0 ([LICENSE](LICENSE)). The benchmark's questions carry their own terms
([benchmark/LICENSE](benchmark/LICENSE)); videos stay under their sources' licences
([benchmark/SOURCES.md](benchmark/SOURCES.md)).
