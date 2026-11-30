# Query layer

A question in plain English becomes a typed **query program**, and the program runs on the memory. A small
language model, **LFM2.5-350M**, fine-tuned for this task (translator **v6**), does the translation. Execution
is deterministic code: the model never sees the video or the memory, so it cannot invent an event.

```
"did anyone put a bag down after 16:52?"
        │  LFM2.5-350M v6 (MLX 8-bit, ~130 ms)
        ▼
{"answer": "yesno",
 "entities": [{"var": "A", "kind": "object", "label": "bag"}],
 "events":   [{"var": "e1", "type": "APPEAR", "subject": "A"}],
 "time":     {"kind": "clock", "start": "16:52"}}
        │  executor (cctv_memory/qlang/executor.py) on the SQLite memory
        ▼
"Yes. the backpack was placed at 16:53:41 [...]; placed by person #4"  + time, entities, evidence clip
```

## The program

The program is defined in `cctv_memory/qlang/schema.py`. `python -m cctv_memory.qlang --schema` prints it as a JSON
schema or tool definition.

| Field | Meaning |
|---|---|
| `answer` | `yesno`, `count`, `when`, `who`, `where`, `show`, `list`, `duration` |
| `entities` | variables over people / vehicles / animals / objects: label, verified name, colours, free-text appearance (matched by SigLIP 2), motion (`ran`, heading, stationary), `fell` |
| `events` | ENTER, EXIT, APPEAR (put down), DISAPPEAR (taken), MOVE, ABANDON, LOITER, FALL, STOP, START, GET_IN, GET_OUT, TURN_LEFT, TURN_RIGHT, U_TURN, REVERSE, with subject and actor |
| `relations` | met, walked together, approached, separated |
| `time` | clock windows ("after 16:52", "between 5 and 6 pm"), an instant ("at 13:47:30"), relative ("last 5 minutes"), and order between events ("after the car left") |
| `count_mode` | total, distinct, or most at once |
| `unsupported` | parts of the question the memory cannot check (speech, emotions, names); they are reported, not guessed |

The executor checks each program against what the memory holds. When the main action is not recorded, the
answer is "cannot tell" rather than a guess.

## The translator

| | |
|---|---|
| Base model | LFM2.5-350M (Liquid AI) |
| Fine-tuning | LoRA r = 32, α = 64, on all attention and MLP projections (`scripts/slm_finetune.py`) |
| Training data | 19,296 question → program pairs (+1,642 validation, 1,809 test). Programs are generated first, then questions are written for them: templated phrasings plus natural rewrites, each checked against its program (`cctv_memory/qlang/datagen.py`, `scripts/qlang_build_v4.py`); 1,250 steps, batch 16 |
| Deployment | MLX 8-bit (364 MB, ~130 ms per question on Apple silicon) or 4-bit (195 MB); transformers + LoRA adapter with JSON-schema-constrained decoding on other platforms |
| Fallback | a rule-based parser when the model output does not parse |

**Translation accuracy.** A program counts as correct when it gives the same answer as the reference program on a
memory:

| Test set | v6 | Rule-based parser |
|---|---|---|
| held-out generated questions (525) | 0.94 | |
| hand-written questions, set 1 (30) | 0.80 | |
| hand-written questions, set 2 (30) | 0.87 | 0.43 |
| hand-written questions, set 3 (40) | 0.90 | 0.28 |

**Base LFM2.5 against v6 on the end-to-end benchmark:** see [EVALUATION.md](EVALUATION.md). Without fine-tuning,
the base model does not produce usable programs, even with the full instructions and JSON schema in the prompt and
schema-constrained decoding.

## Reproduce v6

```bash
python -m cctv_memory.qlang.datagen --n 18500 --seed 6 --out data/qlang_v6/base           # programs first, then questions
python scripts/qlang_build_v4.py --base data/qlang_v6/base --out data/qlang_v6          # check pairs, add natural rewrites
python scripts/slm_finetune.py --model models/slm/LFM2.5-350M --out models/slm/ft/lfm25_v6 \
       --data-dir data/qlang_v6 --max-steps 1250 --bs 8 --accum 2
python scripts/slm_export_mlx.py --base models/slm/LFM2.5-350M --adapter models/slm/ft/lfm25_v6 --name lfm25_v6 --bits 8 4
python scripts/slm_run_mlx.py --mlx models/slm/mlx/lfm25_v6_q8 --tag v6_hand3 --data data/qlang/handwritten3.jsonl --per-family 0
python scripts/eval_query.py --data data/qlang/handwritten3.jsonl --predictions outputs/eval_query/pred_v6_hand3.jsonl
```

The benchmark's questions and rewrites are never used for training: the data builders drop any question that
appears in `benchmark/data/`.
