# Natural-language Queryable CCTV System

Ask your CCTV footage questions in plain English. The system watches the video once and writes what happened into
a small database. Each later question is answered from that database in about 130 ms, with the clock time and
a clip as evidence.

<table>
<tr>
<td><img src="docs/images/demo_fall.gif" alt="Has anyone fallen down? Yes, person #1 fell at 19:30:04" width="100%"></td>
<td><img src="docs/images/demo_pickup.gif" alt="Did anyone pick up a bag? Yes, the bag disappeared at 16:50:24, taken by person #7" width="100%"></td>
</tr>
</table>

## Why build this

Security cameras record all day and almost nobody watches. When something does happen, the question is usually
simple. Did anyone take that bag? When did the van leave? Did someone fall during the night? Answering it still
means scrubbing through hours of video.

Handing the footage to a vision-language model looks like the shortcut. On CCTV it breaks in several places.

- **The video is too long for the model.** One camera at 25 fps records more than two million frames a day. A
  vision-language model reads a limited sample of frames per prompt, so a one-second event between two samples is
  never seen at all.
- **Every question pays for the whole video again.** The model keeps nothing between questions, so ten questions
  about one night mean ten passes over that night.
- **Reliable answers need a very large model.** Counting, ordering events and following "after 5 pm" work well in
  frontier models with hundreds of billions of parameters. Those run on GPU clusters, cost money per question and
  take seconds to minutes per answer. The small models that fit on a local machine lose exactly that reasoning and
  start guessing counts and times.
- **The answer cannot be checked.** A generated sentence has no link back to the pixels, so a hallucinated "yes"
  reads the same as a real one. Ask twice and you can get two different answers.
- **The footage has to leave the building.** A cloud model means sending private camera feeds to a third party.

This project inverts the order. Computer vision goes first and language comes last.

1. A vision pipeline watches every frame once and records what happened. That covers who and what appeared,
   where they went, what was put down or taken, which vehicle stopped or drove off, and who fell.
2. A 350-million-parameter language model, fine-tuned for one narrow job, turns a question into a query over that
   record.
3. The query runs on the stored detections. The answer comes from data, not from text generation, so it carries
   a timestamp, the people or objects involved and an evidence clip.

| | Vision-language model on the video | This system |
|---|---|---|
| Looks at the video | again for every question, on sampled frames | once, every frame |
| Keeps between questions | nothing | a memory: 14 MB for a 5-minute 1080p clip of 111 MB, 3 MB of it the database |
| Time per question | seconds to minutes | about 130 ms |
| Models needed | a frontier model, remote, for reliable counts and times | detection models plus a 350M translator, on a laptop |
| Same question twice | may give two answers | the same answer |
| Evidence | a sentence | the clock time, the entities, a clip |
| Footage | sent to a model provider | stays on your machine |

## What you can ask

Each example is a real question with the system's real answer. The footage is public test video the system was
never tuned on, and every answer was checked against the dataset's human labels.

<table>
<tr>
<td width="50%"><img src="docs/images/demo_drive_off.gif" alt="Did a car drive off?" width="100%"><br>
<b>"Did a car drive off?"</b><br>Yes. The SUV started moving at 16:50:08.<br>
<sub>Car park outside a bus station, 1080p</sub></td>
<td width="50%"><img src="docs/images/demo_stop.gif" alt="Did a car stop after 4:53 pm?" width="100%"><br>
<b>"Did a car stop after 4:53 pm?"</b><br>Yes. The SUV stopped at 16:54:11.<br>
<sub>Same camera, four minutes later</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/images/demo_animal.gif" alt="Was any animal spotted?" width="100%"><br>
<b>"Was any animal spotted?"</b><br>Yes. A lynx, from 06:12:00 to 06:12:05.<br>
<sub>Trail camera, 1080p</sub></td>
<td width="50%"><img src="docs/images/demo_count.jpg" alt="How many people were in the room at 9:15:06 am?" width="100%"><br>
<b>"How many people were in the room at 9:15:06 am?"</b><br>2 people.<br>
<sub>Ceiling fisheye camera, indoors</sub></td>
</tr>
</table>

More questions, typed in for this page rather than taken from the benchmark, with the answers checked against the
labels:

| Question | Answer | Camera |
|---|---|---|
| Did anyone put a bag down? | Yes. The bag was placed at 16:50:19, by person #7. | bus-station waiting room |
| Did anyone take anything after 4:52 pm? | Yes. The briefcase disappeared at 16:53:32, near person #34. | bus-station waiting room |
| Did any car drive off after 4:51 pm? | Yes. A car started moving at 16:53:34. | bus-station car park |
| Did a bus go by? | No. | street corner, Rouen |
| Did someone take a tumble? | Yes. Person #1 fell at 19:30:10. | home camera |
| Any animals on camera? | Yes. A fox. | wildlife camera |
| Did any animal come by? | Yes. A bear, last seen at 06:12:51. | trail camera |

## How it works

![Architecture](docs/images/architecture.png)

The left half runs once per video. Every frame goes through it a single time, in order.

- **Detection.** YOLO26 finds people, portable objects, vehicles and animals. It runs on high-resolution tiles as
  well, so small objects in HD video are not lost. YOLOE-26 adds open-vocabulary objects that COCO has no class
  for, such as boxes, parcels, shopping bags and trolleys.
- **Tracking.** A Kalman and BYTE tracker follows everything. When a track breaks, re-ID embeddings and a limit on
  how far a person can physically move in the gap stitch it back into one identity.
- **Verification.** SigLIP 2 checks every non-person track, throws out shadows, reflections and foliage, and names
  what is left: fox, lynx, SUV, cardboard box. It also stores an appearance embedding per entity, which is how a
  question like "the man in the red jacket" finds its person.
- **Object permanence.** Every static object goes into an inventory and is re-checked frame by frame, with
  occlusion handled. Put down, picked up, moved and abandoned become events tied to the person responsible. A
  class-agnostic change detector catches objects that no detector knows.
- **Physical layer.** The camera's geometry is learned from the people walking through. A person's height against
  their position in the image gives the camera height and horizon, with no calibration step. Boxes become
  positions in metres, so the memory knows speeds, running and direction. The same geometry rejects physically
  impossible detections, and an object that changes with nobody nearby is flagged instead of reported as taken.
- **Derived events.** YOLO26-pose detects falls. Vehicle paths give starts, stops, left and right turns, U-turns and
  reversing. People who stop walking get a pause.

All of it lands in one SQLite memory: entities, events with time intervals, per-frame trajectories and
embeddings.

The right half runs per question.

- **Query translator.** The fine-tuned LFM2.5-350M turns the question into a typed query program. The program says
  what to look for, in which time window, whether to count, and how events are ordered or related.
- **Executor.** The program runs on the memory deterministically. The answer names the moment, the entities
  involved and an evidence clip with them boxed.

More detail: [how it works](docs/HOW_IT_WORKS.md), [query layer](docs/QUERY_LAYER.md),
[memory schema](docs/MEMORY_SCHEMA.md).

## How well it works

No public benchmark asked natural-language questions about CCTV footage and checked the answers against human
labels, so I built one. **CCTV-MemQA** ([benchmark/](benchmark/)) has 182 questions on 90 public videos from 7
datasets. The cameras cover street intersections, school and hospital campuses, a bus station, a shopping centre,
homes by day and at night, and wildlife trails. Every answer comes from the datasets' own human annotations. The
numbers below are on the 146-question test split, which was never used during development.

| What is asked | Questions | Accuracy |
|---|---|---|
| Objects: was something put down, picked up or left behind, and when | 22 | **86 %** |
| Animals: was an animal spotted, and which one | 14 | **86 %** |
| People: who appeared, how many, did anyone fall | 71 | **70 %** |
| Vehicles: which vehicles came through, how many, did one start, stop or turn | 39 | **64 %** |
| **Overall** | **146** | **72.6 %** |

The wording of a question barely changes the result. The same questions rephrased naturally score 72.9 %, and
deliberately vague versions score 70.6 %.

Questions that ask *when* are scored on their own and more strictly, since the answer has to land within 2 seconds
of the labelled moment. 7 of 16 do.

Questions about doors are not yet covered by the translator's training.

### The translator

The language model never sees the video. Its only job is turning a question into a query, which is a narrow task
and the reason a small model is enough, once it is trained for it. The table compares three ways of doing that
translation, on the same memory and the same test questions.

| Question → query translation | Overall accuracy | Model size | Time per question |
|---|---|---|---|
| **LFM2.5-350M, fine-tuned for this task** | **72.6 %** | 364 MB (8-bit) | **130 ms** |
| Hand-written rule-based parser | 63.7 % | none | < 1 ms |
| LFM2.5-350M as released, with the full instructions and schema in the prompt | 2.1 % | 0.7 GB | 4.9 s |

Out of the box, the 350M model writes a valid query for only 13 % of the questions. A LoRA fine-tune on 19,296
generated question and query pairs takes it to 72.6 %, nine points above a carefully written rule parser, and it
handles phrasings no rule anticipated. On held-out translation tests, its queries match the reference exactly 94 %
of the time.

Per-category breakdowns, the timing results and the error analysis are in [docs/EVALUATION.md](docs/EVALUATION.md).

### Speed and size

| Measurement | Result |
|---|---|
| Building the memory from 1080p video, laptop GPU (Apple silicon) | 17 frames per second |
| Building the memory from cached detections | 63 frames per second |
| Answering a question | about 130 ms |
| Memory for a 5-minute 1080p clip (111 MB of video) | 14 MB, of which the database is 3 MB |

## Quick start

```bash
pip install -r requirements.txt -r requirements-slm.txt
python scripts/download_models.py                       # vision models into models/
python build_memory.py --source my_camera.mp4 --start "2026-11-05 16:55:00"
python ask.py "did anyone leave a bag behind after 5 pm?"
python app.py                                           # web interface
```

The translator weights go in `models/slm/` ([docs/QUERY_LAYER.md](docs/QUERY_LAYER.md)). Without them the rule
parser answers. [docs/USAGE.md](docs/USAGE.md) covers memories with several cameras, evidence clips and running
the benchmark.

## Repository

| Path | Contents |
|---|---|
| `cctv_memory/` | the system: detection, tracking, verification, object permanence, physical layer, derived events, memory, query layer (`qlang/`) |
| `build_memory.py`, `ask.py`, `app.py` | build a memory from video, ask from the command line, web interface |
| `benchmark/` | CCTV-MemQA: questions, scorer, tools, dataset card, reference results |
| `scripts/` | benchmark runner, evaluation, translator training and export, demo media |
| `docs/` | evaluation, how it works, query layer, memory schema, usage |
| `tests/` | unit tests (no model weights or datasets needed) |

## Author

Built by **Raghava Karthikeya** ([@b23bb1023](https://github.com/b23bb1023)).

## Licence

The code is released under Apache-2.0 ([LICENSE](LICENSE)). The benchmark's questions carry their own terms
([benchmark/LICENSE](benchmark/LICENSE)), and the videos stay under their original datasets' licences
([benchmark/SOURCES.md](benchmark/SOURCES.md)).
