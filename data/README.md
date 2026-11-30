# data/

Datasets, caches and generated training data live here (not in git).

- `external/`: the public test footage and its annotations. `docs/DATA.md` lists every source, licence, URL and
  checksum. The benchmark videos can be fetched with `python benchmark/tools/fetch_videos.py --root data/external`.
- `dets_external/`: cached detections (`scripts/eval_external.py` writes them).
- `qlang*/`: query-translator training data, generated with `python -m cctv_memory.qlang.datagen`.
- `caviar/`: CAVIAR sequences (optional, for the demo memory).
