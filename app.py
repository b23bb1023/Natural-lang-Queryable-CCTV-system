"""CCTV Memory - web interface (Gradio).

  python app.py [--memory ../memory]       then open http://127.0.0.1:7860
"""
import argparse
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cctv_memory.appearance import embedder_for  # noqa: E402
from cctv_memory.evidence import export_evidence  # noqa: E402
from cctv_memory.memory_store import MemoryStore  # noqa: E402
from cctv_memory.query_engine import QueryEngine  # noqa: E402
from cctv_memory import paths as _paths  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = [
    "When did the bag disappear?",
    "Who took the bag?",
    "Who entered after the bag was left?",
    "How many people entered after 17:00:30?",
    "Who was in the scene when the bag was picked up?",
    "When did the last person leave?",
    "Where is the bag?",
    "What happened between 17:00:20 and 17:00:50?",
    "Show me a person in a white shirt",
    "When did the car leave?",
    "How many dogs were seen?",
]
EV_COLORS = {"ENTER": "#2a9d8f", "EXIT": "#e76f51", "APPEAR": "#457b9d", "DISAPPEAR": "#d62828",
             "MOVE": "#f4a261", "ABANDON": "#9d4edd", "LOITER": "#8d99ae"}


def build_app(memory_dir: str):
    store = MemoryStore(memory_dir)
    clip = embedder_for(store)
    qe = QueryEngine(store, clip)
    builder_holder = {}

    def video_names():
        qe.reload()
        return ["(all videos)"] + [v.name for v in qe.videos.values()]

    def ask(question, video):
        if not question.strip():
            return "Please type a question.", [], None, ""
        a = qe.ask(question, video=None if video in (None, "(all videos)") else video)
        gallery = []
        for h in a.hits[:12]:
            if h.image:
                gallery.append((os.path.join(store.root, h.image), h.text[:90]))
        clip_path = None
        if a.hits:
            try:
                clip_path = export_evidence(store, a.hits[0])
            except Exception as e:  # the source video may have been moved
                print("clip export failed:", e)
        head = f"**{a.count}**" if a.parsed.qtype == "count" else ("**Yes.**" if a.yes else "**No.**" if
                                                                   a.parsed.qtype == "yesno" else "")
        body = a.text.replace("\n", "  \n")
        return (head + "  \n" + body).strip(), gallery, clip_path, a.parsed.describe()

    def timeline(video):
        qe.reload()
        vids = [v for v in qe.videos.values() if video in (None, "(all videos)") or v.name == video]
        rows, fig = [], plt.figure(figsize=(9, 2.8))
        ax = fig.add_subplot(111)
        types = list(EV_COLORS)
        for v in vids:
            for e in qe.events:
                if e["video_id"] != v.id:
                    continue
                rows.append([v.name, v.wall(e["t"]).strftime("%H:%M:%S"), e["type"], e["label"], e["entity_id"],
                             e["actor_id"] if e["actor_id"] is not None else ""])
                y = types.index(e["type"]) if e["type"] in types else len(types)
                ax.plot([e["t_lo"], e["t_hi"]], [y, y], color=EV_COLORS.get(e["type"], "k"), lw=6, alpha=0.35)
                ax.scatter([e["t"]], [y], color=EV_COLORS.get(e["type"], "k"), s=30, zorder=3)
        ax.set_yticks(range(len(types)), types, fontsize=8)
        ax.set_xlabel("seconds from start of video")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        ents = [(os.path.join(store.root, e["thumb"]), f"{e['kind']} #{e['id']} {e['label']}")
                for (vid, _), e in qe.entities.items() if e.get("thumb") and any(v.id == vid for v in vids)]
        return rows, fig, ents[:60]

    def add_video(file, start, person_weights, progress=gr.Progress()):
        if file is None:
            return "Upload a video first.", gr.update(), gr.update()
        from cctv_memory.config import Config
        from cctv_memory.pipeline import MemoryBuilder
        from cctv_memory.video_io import FrameSource
        key = person_weights
        if key not in builder_holder:
            builder_holder[key] = MemoryBuilder(Config(), clip=clip, person_weights=person_weights)
        b = builder_holder[key]
        src = FrameSource(file)
        name = os.path.splitext(os.path.basename(file))[0]
        st = datetime.fromisoformat(start) if start else datetime.now().replace(microsecond=0)
        mem = b.run(src, progress=lambda i, n, s: progress(i / max(n, 1), desc=s))
        b.save(mem, store, src, name, st)
        qe.reload()
        names = video_names()
        return (f"Processed **{name}**: {mem['n_frames']} frames, {len(mem['entities'])} entities, "
                f"{len(mem['events'])} events ({mem['n_frames'] / mem['seconds']:.1f} fps)."), \
            gr.update(choices=names), gr.update(choices=names)

    with gr.Blocks(title="CCTV Memory") as demo:
        gr.Markdown("# CCTV Memory\nAsk questions about what the camera has seen. Answers come from the "
                    "structured visual memory (entities, objects and events), not from re-watching the footage.")
        with gr.Tab("Ask"):
            with gr.Row():
                video = gr.Dropdown(video_names(), value="(all videos)", label="Video / camera", scale=1)
                q = gr.Textbox(label="Question", placeholder="When did the laptop disappear?", scale=4)
            btn = gr.Button("Ask", variant="primary")
            gr.Examples(EXAMPLES, inputs=q)
            ans = gr.Markdown()
            with gr.Row():
                gal = gr.Gallery(label="Evidence", columns=3, height=360)
                vid_out = gr.Video(label="Evidence clip", height=360)
            parsed = gr.Textbox(label="Parsed query (for debugging)", interactive=False)
            btn.click(ask, [q, video], [ans, gal, vid_out, parsed])
            q.submit(ask, [q, video], [ans, gal, vid_out, parsed])
        with gr.Tab("Timeline"):
            video2 = gr.Dropdown(video_names(), value="(all videos)", label="Video / camera")
            show = gr.Button("Show memory")
            plot = gr.Plot()
            table = gr.Dataframe(headers=["video", "time", "event", "label", "entity", "actor"], wrap=True)
            ents = gr.Gallery(label="Remembered entities", columns=8, height=300)
            show.click(timeline, [video2], [table, plot, ents])
        with gr.Tab("Add video"):
            f = gr.Video(label="Video file", sources=["upload"])
            start = gr.Textbox(label="Wall-clock time of the first frame (YYYY-MM-DD HH:MM:SS)",
                               value=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            mdir = _paths.MODELS
            dets = sorted(os.path.join(mdir, f) for f in os.listdir(mdir) if f.endswith(".pt") and
                          not any(k in f for k in ("-pose", "-seg", "yoloe"))) if os.path.isdir(mdir) else []
            default = os.path.join(mdir, "yolo26m.pt")
            pw = gr.Dropdown(sorted(set(dets) | {default}), value=default, label="Detector")
            go = gr.Button("Build memory", variant="primary")
            status = gr.Markdown()
            go.click(add_video, [f, start, pw], [status, video, video2])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", default=_paths.MEMORY)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    build_app(args.memory).launch(server_port=args.port, share=args.share, show_error=True,
                                  allowed_paths=[os.path.abspath(args.memory)])
