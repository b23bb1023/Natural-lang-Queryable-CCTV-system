# Reference results (CCTV-MemQA 1.0.0)

The system is **CCTV Memory**:
- memory: YOLO26 detection, tracking and pose, YOLOE-26 and SigLIP 2, with the physical layer and derived events;
- three query translators, compared below.

**Main set, test split (146 questions):**

| Translator | Objects | Animals | Vehicles | People | **Accuracy** | Category average |
|---|---|---|---|---|---|---|
| **LFM2.5-350M v6 (fine-tuned)** | **0.86** | **0.86** | 0.64 | **0.70** | **0.726** | **0.766** |
| LFM2.5-350M base (zero-shot, full instructions and schema) | 0.00 | 0.00 | 0.00 | 0.04 | 0.021 | 0.011 |
| Rule-based parser | 0.77 | 0.64 | 0.67 | 0.58 | 0.637 | 0.665 |

**Wording (v6):** reference 0.726, natural rewrites 0.729 (144 q.), vague rewrites 0.706 (51 q.).

**Timing set (16 questions):** v6 0.44, base 0.00 (0 / 16), rules 0.25.

| Folder | Contents |
|---|---|
| `cctv_memory_original/` | v6, reference wording (main and timing questions) |
| `cctv_memory_natural/`, `cctv_memory_vague/` | v6 on the rewrites |
| `base_lfm25_zeroshot_original/`, `base_lfm25_zeroshot_timing/` | base LFM2.5-350M |
| `rules_parser_original/` | rule-based parser |

Each folder holds `predictions.jsonl` (for every question: the program, translator, latency and the system's text
answer) and the scores (`results*.json`, `results*.md`).

Re-score any folder: `python benchmark/tools/evaluate.py --predictions <folder>/predictions.jsonl --split test`, or
for the timing set `--questions benchmark/data/questions_timing.jsonl --split all`.
