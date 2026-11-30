# What the memory knows: SQLite schema for the query layer

`memory/memory.db` (or any `--memory` folder). One row per video, entity, event, observation, relation. All times are
seconds from the start of the video (`t`, `t_lo`, `t_hi`); add `videos.start_time` for wall-clock time.
Distances are metres and speeds m/s **when the camera is calibrated** (`scene.calibrated`), otherwise NULL.

The split this enables: anything that is a *fact about time, place, motion, count, order or relation* is
answered by filters on these tables; only *appearance* ("yellow jacket", "a red suitcase", "someone carrying a box")
needs the embedding search (`entities.emb`, `entity_embs`, `keyframes.emb`).

**Embedding model.** Image embeddings are SigLIP 2 ViT-B/16 (open_clip `ViT-B-16-SigLIP2-256`, `webli`, 768-d) by
default; the model used is in `videos.config -> memory.clip_model / clip_pretrained`. Text queries must be
embedded with the *same* model: `cctv_memory.appearance.embedder_for(store)` returns it. SigLIP image-text cosines
are small and close together (a few hundredths apart), so do not threshold raw cosines: rank them, or use
`sigmoid(logit_scale * cos + logit_bias)` (scale 112.9, bias -16.8) as a match probability.

## videos
| column | meaning |
|---|---|
| `id`, `name` | video / camera recording |
| `source` | video path, frame folder (`frames:<folder>`), or legacy `frames` (CAVIAR) |
| `fps`, `n_frames`, `width`, `height` | geometry |
| `start_time` | ISO wall-clock time of frame 0 |
| `config` | JSON of the processing configuration |

## scene (one row per video)
`data` JSON:
| key | meaning |
|---|---|
| `calibrated` | scale was learned from the people in view (needs ~60 good person boxes from >= 4 people at different distances) |
| `mode` | `perspective` (ordinary CCTV angle: camera height, horizon) or `scale` (steep / overhead / far view: local scale only) |
| `camera_height_m` | estimated camera height (perspective mode) |
| `v0` | horizon image row (perspective mode) |
| `a`, `b` | person height in px at foot row v: `a*v + b`; pixels per metre at row v = `(a*v + b) / 1.7` |
| `hfov_deg`, `hfov_self_calibrated` | lens angle used for depth; self-calibrated from walking speed when enough people walk in depth |
| `size_check_dropped` | detections rejected as physically impossible for their position |

## entities
| column | meaning |
|---|---|
| `id`, `kind` | `person`, `vehicle`, `animal`, `object` |
| `label` | `person`; COCO class for vehicles / animals (`car`, `truck`, `bus`, `motorcycle`, `bicycle`, `dog`, `cat`, `bird`, `horse`, `sheep`, `cow`, `bear`, ...; majority vote over the track); object class or CLIP name for objects (`backpack`, `suitcase`, `laptop`, ... or `object` when too small to name) |
| `first_frame`, `last_frame`, `t_first`, `t_last` | time in view |
| `present_at_start`, `present_at_end` | already there at the start / still there at the end |
| `colors` | JSON list of colour names of the best crop (`black white gray red orange yellow green cyan blue purple pink brown`) |
| `emb` | image embedding (float16 blob): mean of up to 3 crops from different times (see `entity_embs` for each) |
| `thumb` | thumbnail path (relative to the memory folder) |
| `first_box`, `last_box` | image boxes |
| `attrs` | JSON, see below |

`attrs` keys:
| key | meaning |
|---|---|
| `motion` | movers in a calibrated scene: `speed_median_mps`, `speed_max_mps` (95th percentile), `running_s` (seconds above 2.5 m/s for people, 3 for animals, 8 for vehicles), `moving_s`, `ran` (bool: at least 1 s of uninterrupted running), `path_m`, `net_m`, `heading` (`toward the camera` / `away from the camera` / `to the left` / `to the right` / `stayed in place`) |
| `same_as`, `same_as_sim` | id of an earlier person this one is (YOLO26 re-ID embeddings, cosine >= 0.70; about 3 % of different people pass) |
| `name` | verified fine-grained name from the image-text model: animals (`fox`, `wolf`, `lynx`, `deer`, `goose`, ...), vehicles (`van`, `suv`, `pickup truck`, ...), objects (`cardboard box`, `shopping bag`, ...). `label` stays in the COCO family (fox -> `dog`, lynx -> `cat`). A name always belongs to its label's family (animals / vehicles: the COCO family; objects: the label group, e.g. a `handbag` may be named `backpack` but not `bucket`): weak evidence (< 0.5) for another family keeps the label and gives the best name inside it, clear evidence moves the label (and sets `detector_label`). An unnamed `object` gets a name only at >= 0.5. Questions keep animal labels apart (`cat` never matches a `dog`); objects still match by group (`backpack` ~ `suitcase` ~ `bag`) |
| `detector_label` | the detector's class when the verifier moved the entity to another family (a "bear" that is a lynx) |
| `rejected_as` | the verifier says this is not a thing: `foliage`, `a shadow`, `a reflection on a shiny floor`, `a text overlay`, `a bare wall`, ... Its events carry `meta.rejected`. Animals are also rejected when a negative is the top answer and their own family gets < 0.1 |
| `verified_p` | probability of the verifier's top label (may be a negative such as `a person` that was not strong enough to reject) |
| `name_p` | probability of the stored `name` |
| `fell_at_s` | times of falls: the person was upright and is lying on the ground within 3.5 s, for at least 0.6 s (YOLO26-pose keypoints and the person's box, ~3 samples/s). The fall time is between the last upright moment and the start of lying. Lying on a bed or couch is not a fall. |
| `stationary` | vehicle / animal that never moved (a parked car detected late): no ENTER / EXIT |
| `returned` | object: [[left, back], ...] frame pairs: taken away and put back |
| `temporarily_absent` | object: short absences treated as detection dropouts |
| `reclassified` | a "person" that never moved and was born mid-scene, turned into an object |
| `loiter` | person stayed longer than 30 s |
| `cls_votes` | vehicle / animal class evidence |

## events
| column | meaning |
|---|---|
| `type` | `ENTER`, `EXIT` (people, vehicles, animals), `LOITER` (people), `APPEAR` (object placed / put back), `DISAPPEAR` (object taken), `MOVE` (object moved elsewhere; `meta.from_box`, `meta.to_box`), `ABANDON` (owner went away for 10 s). Derived after the build (`enrich.py`, `meta.derived = 1`): `STOP`, `START` (vehicles: moved >= 1.5 s, travelling at least one box width, then still >= 2 s, and the reverse; label `person` with `meta.pause`: someone still >= 2 s after walking), `GET_IN`, `GET_OUT` (label person, `meta.vehicle_id`), `TURN_LEFT`, `TURN_RIGHT`, `U_TURN`, `REVERSE` (vehicles: heading change of the ground path, driver's left / right) |
| `t`, `t_lo`, `t_hi` | representative time and uncertainty interval (for DISAPPEAR: last verified presence .. first visible absence) |
| `entity_id` | the thing the event is about |
| `actor_id` | object events: the person who placed / took / owns it (nearest person at the time), may be NULL |
| `label`, `box` | label and image box |
| `confidence` | detector confidence (x0.3 when unexplained) |
| `meta` | JSON: `source` (`detector` / `change` / `consolidation`), `owner`, `returned`, `unattended_s`, **`unexplained: true`** when no person, vehicle or animal was near (lighting, reflections, foliage, detector flicker), **`rejected: true`** when the verifier says the entity is not a thing (see `entities.attrs.rejected_as`). Both are kept for analysis but should normally be ignored (`QueryEngine(include_unexplained=False)` does). Object events are attributed to the person who **bent down** near the object (pose) when there is one, else the nearest person. |
| `snapshot` | before / after image path |

## observations (trajectories)
One row every 5th tracked frame for people, vehicles and animals.
| column | meaning |
|---|---|
| `entity_id`, `frame` | |
| `x1, y1, x2, y2` | image box |
| `gx`, `gz` | ground position in metres: `gx` to the right of the image centre line, `gz` away from the camera (perspective) or along the image rows from the bottom (scale mode) |
| `speed` | m/s around this point (about a 1 s window), NULL across tracking gaps |

## relations (pairs of movers, calibrated scenes)
| column | meaning |
|---|---|
| `a`, `b` | entity ids (`meta.kinds` gives their kinds) |
| `type` | `met` (within 2 m for two people, 4 m when a vehicle or animal is involved, >= 1 s), `walked together` (near each other for >= 4 s while both moving), `approached` (distance fell by >= 2 m in the 4 s before), `separated` (distance grew by >= 2 m in the 4 s after) |
| `t_lo`, `t_hi`, `frame_lo`, `frame_hi` | when |
| `d_min_m` | closest distance; `meta.d_from_m` / `meta.d_to_m`: distance before approaching / after separating |
Pairs where neither moves are skipped (two parked cars are not an interaction).

## entity_embs (several views per entity)
`video_id, entity_id, k, emb`: up to 3 image embeddings per entity from crops at different times (front / back /
side of a person), same model as `entities.emb`. Searching "a man in a yellow jacket" should take the max over an
entity's views.

## keyframes
Every 1 s: `frame`, `t`, `emb` (image embedding of the whole frame, same model) for scene-level search.

## Examples of question -> filters
| question | filters (no image model needed) | embedding search |
|---|---|---|
| "anyone in the last 5 minutes?" | `entities.kind='person' AND t_last >= duration-300` | - |
| "the guy who ran away from me" (camera) | `kind='person' AND attrs.motion.ran AND attrs.motion.heading='away from the camera'` | - |
| "two people running away from each other" | `relations.type='separated'` with both entities `ran` (or `observations.speed > 2.5` in that interval) | - |
| "a man in a yellow jacket who entered after 5 pm" | `events.type='ENTER' AND wall_time > 17:00` | rank those entities' `emb` against "a person in a yellow jacket"; `colors` contains `yellow` |
| "did a white van park here?" | `kind='vehicle' AND label IN (car, truck, bus)` with `present_at_end` or a long `moving_s`-free stretch | `colors` / `emb` for "white van" |
| "who took the bag?" | `events.type='DISAPPEAR' AND label matches bag AND NOT meta.unexplained AND NOT meta.rejected` -> `actor_id` | - |
| "did anyone fall?" | `entities.attrs.fell_at_s` not empty | - |
| "when did the van stop?" | event `STOP`, label car / truck / bus | - |
| "was a fox here at night?" | `kind='animal' AND attrs.name='fox'` (or `label='dog'` for the family) + time filter | - |
