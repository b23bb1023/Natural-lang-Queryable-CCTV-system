# CCTV-MemQA: questions about what fixed cameras saw

*Version 1.0.0. Working title; set `NAME` in `tools/build_benchmark.py` to rename.*

CCTV-MemQA tests whether a system can answer everyday questions about footage from fixed cameras: "did anyone
pick up an object after 16:52?", "how many people were visible at once?", "did a vehicle stop?", "what kind of
animal appears?".

Every answer comes from the source datasets' **human annotations**, never from a model. Answers are typed (yes/no,
count, label) and carry the **time spans** of the labelled events, so scoring needs no judge model. A system can
also be scored on whether it points to the right moment.

| | |
|---|---|
| Main set | **182 questions**: 146 test, 36 dev (split by video), in four categories |
| Timing set | 16 "when did ... first happen" questions, scored separately |
| Videos | **90**, 1.6 hours, from 7 public sources, 384×288 to 1920×1080 |
| Answer types | yes/no 146 (79 yes / 67 no), count 28, label 8 |
| Wordings | the reference question, plus 262 checked rewrites: 194 natural, 68 deliberately vague |
| Conditions | indoor 115 / outdoor 67 questions; street intersections, campus, bus station, shopping centre, homes by day and at night, camera traps; elevated, high, eye-level, overhead fisheye and trail-camera views |

## Categories

| Category | Questions | What is asked |
|---|---|---|
| **Objects** | 26 | was an object put down, picked up or left behind, and after a given time |
| **Animals** | 17 | did an animal appear, what kind |
| **Vehicles** | 48 | which vehicles drove through and how many; did a vehicle start, stop, turn, U-turn or reverse; did anyone ride a bicycle |
| **People** | 91 | presence; counts (in total, most at once, at a clock time); standing still; falls |

## Composition

| Source | Videos | Duration | Main questions | Timing questions | Answers come from |
|---|---|---|---|---|---|
| MEVA (KF1) | 11 | 55.0 min | 47 | 8 | human-annotated activities with frame spans and actor boxes (school, bus station, hospital campus) |
| GMDCSA-24 | 60 | 8.2 min | 60 | 5 | fall / no-fall labels; OmniFall's timed segments for fall times |
| UrbanTracker | 4 | 11.6 min | 39 | 2 | complete tracks of every road user (pedestrians, cars, bicycles, ...) |
| CAVIAR | 4 | 2.5 min | 10 | 1 | per-person tracks and behaviour labels |
| Wikimedia Commons | 9 | 4.2 min | 17 | 0 | species in the clip title (camera traps, one infrared night clip) |
| Mall | 1 | 16.7 min | 5 | 0 | per-frame head annotations in a crowded mall |
| PIROPO | 1 | 0.2 min | 4 | 0 | per-frame people positions under a ceiling fisheye |

## Files

```
data/questions.jsonl          main set, one question per line (schema: schema/question.schema.json)
data/questions_timing.jsonl   timing set
data/paraphrases.jsonl        checked natural / vague rewrites (qid, style, paraphrase, check)
data/videos.jsonl             video registry: source, file, URL, licence, fps, frames, segment, start time, sha256, conditions
data/stats.json               counts by split / category / task / source / tier
data/QUESTIONS.md             every question with its answer, readable
tools/evaluate.py             scorer (standard library only)
tools/validate.py             release checks
tools/fetch_videos.py         downloads the openly licensed videos from their original hosts and checks sha256
tools/build_benchmark.py      regenerates every question from the source annotations (deterministic, seed 20261130)
baselines/                    reference predictions and results
```

A question:

```json
{"qid": "meva-2018-03-07.16-50-00.16-55-00.bus.G331-014", "video_id": "meva/2018-03-07.16-50-00.16-55-00.bus.G331",
 "split": "test", "question": "Did anyone pick up an object after 16:52?", "category": "objects",
 "task": "event_occurrence", "answer_type": "yesno", "answer": true, "evidence": [[137.13, 137.7], [140.37, 141.43]],
 "time_filter": {"after_s": 120.0, "clock": "16:52"}, "tier": "open",
 "provenance": {"source": "MEVA", "label": "person_picks_up_object", "label_quality": "audited"}}
```

**Time.** Times are in seconds from the first frame of the video, or of its labelled `segment` when the video entry
has one (the system processes only those frames). Clock times in questions use the video's `start_time`. MEVA
start times are real; the others are fixed synthetic times (`start_time_synthetic: true`).

## Evaluating a system

1. Get the videos: `python tools/fetch_videos.py --root VIDEOS` fetches MEVA and GMDCSA-24. Get the others from the
   pages in SOURCES.md.
2. For every question, give the system the video (or segment) and the question text. Systems are told the
   `answer_type`.
3. Write one prediction per line: `{"qid": ..., "answer": true | 3 | "lynx", "time": 137.4}`. `time` is the moment
   the answer refers to.
4. Score:
   - main set: `python tools/evaluate.py --predictions preds.jsonl --split test`;
   - rewrites: add `--variant natural` or `--variant vague`;
   - timing set: `--questions data/questions_timing.jsonl --split all`.

**Scoring rules:**
- yes/no: exact.
- count: correct within the question's `tolerance`, which is 0 up to 2, 1 up to 10, and 10 % above that. Exact
  accuracy is reported too.
- label: any accepted name.
- timing: the time must fall inside a labelled window, widened by ±2 s.
- **Grounded "yes"**: for yes questions, the answer must also point inside an evidence span.

The headline numbers are **accuracy** and the **category macro average** (each category weighs the same), with
results per category and per recording condition.

## How the questions were made

`tools/build_benchmark.py` turns annotations into questions with fixed templates: several wordings per question
type, picked with a fixed seed.
- **Every "no" answer comes from labels that cover everything.** MEVA annotates every instance of its activity types
  in a clip. UrbanTracker labels every road user in its labelled range. Each "no" records why it is safe
  (`provenance.negative`).
- **Questions match what was labelled.** UrbanTracker labels moving road users, so vehicle questions ask about
  vehicles that drove through.
- **Activities are clearly visible.** MEVA questions use static cameras at 720p or more. Actors are at least
  110 px tall for people, 32 px for objects and 80 px wide for vehicles.
- **Time filters avoid edge cases.** Their cut time is at least 10 s from any labelled event. "How many at 13:47:30"
  is asked only when the count is steady for ±1 s.
- **Rewrites keep the meaning.** A small model wrote them while seeing the question but never the answer. They were
  kept only when an automatic check confirmed that the answer type, clock times, subject, action and object were
  unchanged.
- **The splits are by video.** Use dev for development and report test.

## Licences and release tiers

The benchmark ships questions and tools, not videos. Each question has a `tier`:
- **open** (124 questions): MEVA, GMDCSA-24, Commons clips. CC BY 4.0.
- **research** (58 questions): UrbanTracker, CAVIAR, PIROPO, Mall, and OmniFall-based fall times. Research /
  non-commercial use, following the sources.

See SOURCES.md and LICENSE.

## Results

See [baselines/README.md](baselines/README.md) and the project's [docs/EVALUATION.md](../docs/EVALUATION.md).
