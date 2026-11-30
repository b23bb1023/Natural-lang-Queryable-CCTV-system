"""Merge memory folders (e.g. built in parallel, one per camera / clip) into one memory.

  python scripts/merge_memories.py --out ../memory_all ../memory_external_new/*/

Videos get new ids in the target; their entities, events, observations, keyframes, scene and relations rows
and their thumbnails / snapshots / background images are copied (file names are re-prefixed with the new id).
A video whose name already exists in the target is replaced.
"""
import argparse
import os
import shutil
import sqlite3
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cctv_memory.memory_store import MemoryStore  # noqa: E402

TABLES = ("entities", "events", "observations", "keyframes", "scene", "relations", "entity_embs")
PATH_COLS = {"entities": ("thumb",), "events": ("snapshot",)}


def merge(src_root: str, dst: MemoryStore):
    MemoryStore(src_root).con.close()   # bring the source to the current schema (migrations) first
    src = sqlite3.connect(f"file:{os.path.join(src_root, 'memory.db')}?mode=ro", uri=True)
    vcols = [r[1] for r in src.execute("PRAGMA table_info(videos)")]
    for row in src.execute("SELECT * FROM videos").fetchall():
        v = dict(zip(vcols, row))
        old = v.pop("id")
        dst.delete_video(v["name"])
        cur = dst.con.execute(f"INSERT INTO videos({','.join(v)}) VALUES({','.join('?' * len(v))})", list(v.values()))
        new = cur.lastrowid
        for t in TABLES:
            cols = [r[1] for r in src.execute(f"PRAGMA table_info({t})")]
            dcols = {r[1] for r in dst.con.execute(f"PRAGMA table_info({t})")}
            cols = [c for c in cols if c in dcols]
            rows = src.execute(f"SELECT {','.join(cols)} FROM {t} WHERE video_id=?", (old,)).fetchall()
            out = []
            for r in rows:
                d = dict(zip(cols, r))
                d["video_id"] = new
                for pc in PATH_COLS.get(t, ()):
                    if d.get(pc):
                        sub, fname = os.path.split(d[pc])
                        nf = f"v{new}_" + fname.split("_", 1)[1] if fname.startswith(f"v{old}_") else fname
                        sp, dp = os.path.join(src_root, sub, fname), os.path.join(dst.root, sub, nf)
                        if os.path.exists(sp):
                            os.makedirs(os.path.dirname(dp), exist_ok=True)
                            shutil.copyfile(sp, dp)
                        d[pc] = os.path.join(sub, nf)
                out.append([d[c] for c in cols])
            if out:
                dst.con.executemany(f"INSERT INTO {t}({','.join(cols)}) VALUES({','.join('?' * len(cols))})", out)
        bg = os.path.join(src_root, "thumbs", f"v{old}_background.jpg")
        if os.path.exists(bg):
            shutil.copyfile(bg, os.path.join(dst.root, "thumbs", f"v{new}_background.jpg"))
        dst.con.commit()
        print(f"{v['name']}: video {old} -> {new}")
    src.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="memory folders (each with a memory.db)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dst = MemoryStore(args.out)
    for s in args.sources:
        if os.path.exists(os.path.join(s, "memory.db")) and os.path.abspath(s) != os.path.abspath(args.out):
            merge(s, dst)


if __name__ == "__main__":
    main()
