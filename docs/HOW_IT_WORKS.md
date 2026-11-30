# How it works

The system watches a video once and writes down what happened in a database: who and what appeared, where they
went, what changed. Questions are answered from that database, not by re-watching the footage.

```
video ──► detection ──► tracking ──► verification ──► physical layer ──► memory (SQLite)  ◄── query program ◄── LFM2.5 v6 ◄── question
           YOLO26        ByteTrack +    SigLIP 2         calibration,        entities, events,        executor                          "did a car
           tiles,        re-ID          naming,          motion, object      trajectories,               │                              stop after 5?"
           YOLOE         stitching      rejection        permanence,         embeddings                  ▼
                                                         derived events                           answer + time + evidence clip
```

## 1. Detection (`cctv_memory/detector.py`)

- **YOLO26m** detects people, 25 kinds of portable objects, 5 vehicle types and 10 animal types in every frame.
- **Small objects in HD:** frames of 1280 px and wider are also searched on ~960 px tiles once a second, so bags and
  phones at the back of a 1080p scene are found.
- **YOLOE-26** (open vocabulary, text prompts) finds things COCO has no class for: cardboard boxes, parcels,
  shopping and plastic bags, trolleys, prams, crates, buckets, traffic cones.
- Runs on CUDA, Apple silicon (MPS) or CPU.

## 2. Tracking (`cctv_memory/tracker.py`, `scene_memory.py`)

- A ByteTrack-style tracker: Kalman filter and two-stage association of high and low confidence boxes. People,
  vehicles and animals each get their own tracker.
- **Persistent identities:** broken track pieces are stitched into one person when the gap is physically possible
  (speed-bounded reach) and appearance agrees. YOLO26 re-ID embeddings veto bad joins and link the same person
  across the video.
- Events: ENTER and EXIT for people, vehicles and animals; LOITER for people.

## 3. Verification and naming (`cctv_memory/verify.py`, `appearance.py`)

**SigLIP 2** looks at the best crops of every non-person track:
- it rejects things that are not objects (foliage, shadows, reflections, text overlays);
- it names what it sees: fox, lynx, goose, van, SUV, cardboard box, backpack;
- it stores several image embeddings per entity, so appearance questions ("the man in the red jacket") can be
  matched later.

## 4. Physical layer (`scene_geometry.py`, `motion.py`, `scene_memory.py`)

- **Camera calibration from the people in view:** person height against image position gives the camera height and
  horizon, or a local scale for steep views. The lens angle self-calibrates from walking speed.
- **Size checks:** detections whose real-world size is impossible for their position are dropped.
- **Motion:** ground positions in metres, speeds, running, heading (toward or away from the camera, left or right).
- **Relations** between pairs: met, walked together, approached, separated.
- **Object permanence:** each static object is checked every frame by the detector, template matching and occlusion
  reasoning. APPEAR (put down), DISAPPEAR (taken), MOVE and ABANDON events carry an uncertainty interval and the
  person responsible. An object change with nobody near it is flagged as unexplained, not reported.
- **Change channel:** a class-agnostic background model catches static changes the detector has no class for.

## 5. Derived events (`cctv_memory/enrich.py`)

After the video is processed, events are derived from what the memory already holds:

| Event | Rule |
|---|---|
| FALL | YOLO26-pose: upright, then lying on the ground within 3.5 s (lying on a bed or couch is not a fall) |
| STOP / START (vehicles) | moved for ≥ 1.5 s across at least one car length, then still for ≥ 2 s, and the reverse |
| TURN_LEFT / TURN_RIGHT / U_TURN / REVERSE | heading change of the vehicle's ground path, from the driver's point of view; a U-turn sweeps sideways, reversing stays on one line |
| GET_IN / GET_OUT | a person's track ends or starts next to a vehicle that then drives off, or had just arrived |
| person STOP / START | someone stands still for ≥ 2 s after walking |

Every rule was developed on the benchmark's dev split only.

## 6. Memory (`cctv_memory/memory_store.py`)

One SQLite file per memory:
- entities, with kind, label, verified name, colours, motion and attributes;
- events, with time, uncertainty interval, subject and actor;
- per-frame trajectories (boxes and ground positions);
- image embeddings and keyframes;
- scene calibration;
- relations.

Thumbnails and snapshots sit next to it. Field by field: [MEMORY_SCHEMA.md](MEMORY_SCHEMA.md).

## 7. Questions (`cctv_memory/qlang/`)

LFM2.5-350M v6 turns the question into a query program. The executor resolves time windows, finds candidate
entities (kind, label, name, colours; appearance through SigLIP 2), matches events, relations and counts, and
returns:
- the answer;
- the moments it refers to;
- the entities involved.

`evidence.py` then cuts the clip with their boxes drawn. Details: [QUERY_LAYER.md](QUERY_LAYER.md).
