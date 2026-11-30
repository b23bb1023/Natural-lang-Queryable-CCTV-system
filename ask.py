"""Ask questions to the visual memory from the command line.

  python ask.py "When did the bag disappear?"
  python ask.py --video LeftBag_PickedUp "Who took the bag?" --clip
  python ask.py            (interactive)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cctv_memory.memory_store import MemoryStore  # noqa: E402
from cctv_memory.query_engine import QueryEngine  # noqa: E402
from cctv_memory import paths as _paths  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--memory", default=_paths.MEMORY)
    ap.add_argument("--video", default=None)
    ap.add_argument("--clip", action="store_true", help="export an evidence clip for the top answer")
    ap.add_argument("--no-clip-model", action="store_true", help="do not load CLIP (no appearance search)")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    store = MemoryStore(args.memory)
    clip = None
    if not args.no_clip_model:
        from cctv_memory.appearance import embedder_for
        clip = embedder_for(store)
    qe = QueryEngine(store, clip)

    def answer(q):
        a = qe.ask(q, video=args.video)
        if args.debug:
            print("parsed:", a.parsed.describe())
        print(a.text)
        if args.clip and a.hits:
            from cctv_memory.evidence import export_evidence
            try:
                print("evidence clip:", export_evidence(store, a.hits[0]))
            except (OSError, ValueError) as e:   # footage moved / not downloaded, no codec, empty range
                print("no evidence clip:", e)

    if args.question:
        answer(" ".join(args.question))
    else:
        while True:
            try:
                q = input("\nask> ").strip()
            except EOFError:
                break
            if q in ("", "quit", "exit"):
                break
            answer(q)


if __name__ == "__main__":
    main()
