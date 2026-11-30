"""Persistent visual memory (SQLite + thumbnails).

Tables
  videos        one row per processed video / camera recording (fps, wall-clock start time)
  entities      persons and objects with lifetime, colours, CLIP embedding, thumbnail
  events        ENTER/EXIT/APPEAR/DISAPPEAR/MOVE/ABANDON/LOITER with time interval, actor, location
  observations  sub-sampled trajectories (where was entity X at time t?)
  keyframes     dense CLIP index of sampled frames (scene-level search and the retrieval baseline)
"""
import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos(
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, source TEXT, fps REAL, n_frames INT, width INT, height INT,
  start_time TEXT, processed_at TEXT, proc_seconds REAL, config TEXT);
CREATE TABLE IF NOT EXISTS entities(
  video_id INT, id INT, kind TEXT, label TEXT, first_frame INT, last_frame INT, t_first REAL, t_last REAL,
  present_at_start INT, present_at_end INT, colors TEXT, thumb TEXT, emb BLOB, attrs TEXT,
  first_box TEXT, last_box TEXT, PRIMARY KEY(video_id, id));
CREATE TABLE IF NOT EXISTS events(
  video_id INT, id INT, type TEXT, frame INT, frame_lo INT, frame_hi INT, t REAL, t_lo REAL, t_hi REAL,
  entity_id INT, actor_id INT, label TEXT, box TEXT, confidence REAL, meta TEXT, snapshot TEXT,
  PRIMARY KEY(video_id, id));
CREATE TABLE IF NOT EXISTS observations(video_id INT, entity_id INT, frame INT, x1 REAL, y1 REAL, x2 REAL, y2 REAL);
CREATE TABLE IF NOT EXISTS keyframes(video_id INT, frame INT, t REAL, emb BLOB);
CREATE TABLE IF NOT EXISTS scene(video_id INT PRIMARY KEY, data TEXT);
CREATE TABLE IF NOT EXISTS entity_embs(video_id INT, entity_id INT, k INT, emb BLOB);
CREATE TABLE IF NOT EXISTS relations(
  video_id INT, a INT, b INT, type TEXT, frame_lo INT, frame_hi INT, t_lo REAL, t_hi REAL, d_min_m REAL, meta TEXT);
CREATE INDEX IF NOT EXISTS rel_idx ON relations(video_id, type, t_lo);
CREATE INDEX IF NOT EXISTS ev_idx ON events(video_id, type, t);
CREATE INDEX IF NOT EXISTS obs_idx ON observations(video_id, entity_id, frame);
"""


def _emb_to_blob(e: Optional[np.ndarray]):
    return None if e is None else np.asarray(e, np.float16).tobytes()


def _blob_to_emb(b) -> Optional[np.ndarray]:
    return None if b is None else np.frombuffer(b, np.float16).astype(np.float32)


@dataclass
class VideoInfo:
    id: int
    name: str
    source: str
    fps: float
    n_frames: int
    width: int
    height: int
    start_time: datetime

    def wall(self, t: float) -> datetime:
        return self.start_time + timedelta(seconds=float(t))


class MemoryStore:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(os.path.join(root, "thumbs"), exist_ok=True)
        os.makedirs(os.path.join(root, "events"), exist_ok=True)
        os.makedirs(os.path.join(root, "clips"), exist_ok=True)
        self.db_path = os.path.join(root, "memory.db")
        self.con = sqlite3.connect(self.db_path, check_same_thread=False)
        self.con.executescript(SCHEMA)
        # older memories: observations gained ground position (metres) and speed (m/s)
        cols = {r[1] for r in self.con.execute("PRAGMA table_info(observations)")}
        for c in ("gx", "gz", "speed"):
            if c not in cols:
                self.con.execute(f"ALTER TABLE observations ADD COLUMN {c} REAL")
        self.con.commit()

    # ----------------------------------------------------------------------------- write
    def add_video(self, name, source, fps, n_frames, width, height, start_time: datetime, proc_seconds=0.0,
                  config=None) -> int:
        cur = self.con.execute(
            "INSERT INTO videos(name,source,fps,n_frames,width,height,start_time,processed_at,proc_seconds,config)"
            " VALUES(?,?,?,?,?,?,?,?,?,?)",
            (name, str(source), fps, n_frames, width, height, start_time.isoformat(), datetime.now().isoformat(),
             proc_seconds, json.dumps(config or {})))
        self.con.commit()
        return cur.lastrowid

    def delete_video(self, name: str):
        """Remove a video's rows and its thumbnails, event snapshots, background image and cached clips."""
        for (vid,) in self.con.execute("SELECT id FROM videos WHERE name=?", (name,)).fetchall():
            for t in ("entities", "events", "observations", "keyframes", "scene", "relations", "entity_embs"):
                self.con.execute(f"DELETE FROM {t} WHERE video_id=?", (vid,))
            self.con.execute("DELETE FROM videos WHERE id=?", (vid,))
            prefix = f"v{vid}_"
            for sub in ("thumbs", "events", "clips"):
                d = os.path.join(self.root, sub)
                for f in os.listdir(d) if os.path.isdir(d) else []:
                    if f.startswith(prefix):
                        os.remove(os.path.join(d, f))
        self.con.commit()

    def add_entities(self, vid, fps, entities, thumbs: Dict[int, str]):
        rows = []
        for e in entities:
            rows.append((vid, e.id, e.kind, e.label, e.first_frame, e.last_frame, e.first_frame / fps,
                         e.last_frame / fps, int(e.present_at_start), int(e.present_at_end), json.dumps(e.colors),
                         thumbs.get(e.id), _emb_to_blob(e.emb), json.dumps(e.attrs, default=float),
                         json.dumps([float(v) for v in e.first_box]), json.dumps([float(v) for v in e.last_box])))
        self.con.executemany("INSERT OR REPLACE INTO entities VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        self.con.executemany("INSERT INTO entity_embs VALUES(?,?,?,?)",
                             [(vid, e.id, k, _emb_to_blob(v)) for e in entities
                              for k, v in enumerate(getattr(e, "embs", None) or [])])
        obs = []
        for e in entities:
            mo = getattr(e, "obs_motion", None) or {}
            for f, b in e.obs:
                gx, gz, sp = mo.get(f, (None, None, None))
                obs.append((vid, e.id, f, *[float(v) for v in b], gx, gz, sp))
        self.con.executemany("INSERT INTO observations(video_id, entity_id, frame, x1, y1, x2, y2, gx, gz, speed) "
                             "VALUES(?,?,?,?,?,?,?,?,?,?)", obs)
        self.con.commit()

    def add_events(self, vid, fps, events, snapshots: Dict[int, str]):
        rows = [(vid, e.id, e.type, e.frame, e.frame_lo, e.frame_hi, e.frame / fps, e.frame_lo / fps, e.frame_hi / fps,
                 e.entity_id, e.actor_id, e.label, json.dumps([float(v) for v in e.box]), e.confidence,
                 json.dumps(e.meta, default=float), snapshots.get(e.id)) for e in events]
        self.con.executemany("INSERT OR REPLACE INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        self.con.commit()

    def add_scene(self, vid, scene: dict):
        self.con.execute("INSERT OR REPLACE INTO scene VALUES(?,?)", (vid, json.dumps(scene, default=float)))
        self.con.commit()

    def add_relations(self, vid, fps, rels: List[dict]):
        rows = [(vid, r["a"], r["b"], r["type"], int(round(r["t_lo"] * fps)), int(round(r["t_hi"] * fps)), r["t_lo"],
                 r["t_hi"], r.get("d_min_m"), json.dumps({k: v for k, v in r.items()
                                                          if k not in ("a", "b", "type", "t_lo", "t_hi", "d_min_m")},
                                                         default=float)) for r in rels]
        self.con.executemany("INSERT INTO relations VALUES(?,?,?,?,?,?,?,?,?,?)", rows)
        self.con.commit()

    def add_keyframes(self, vid, fps, frames: List[int], embs: np.ndarray):
        self.con.executemany("INSERT INTO keyframes VALUES(?,?,?,?)",
                             [(vid, int(f), f / fps, _emb_to_blob(e)) for f, e in zip(frames, embs)])
        self.con.commit()

    # ----------------------------------------------------------------------------- read
    def videos(self) -> List[VideoInfo]:
        rows = self.con.execute("SELECT id,name,source,fps,n_frames,width,height,start_time FROM videos").fetchall()
        return [VideoInfo(r[0], r[1], r[2], r[3], r[4], r[5], r[6], datetime.fromisoformat(r[7])) for r in rows]

    def video(self, vid: int) -> VideoInfo:
        return next(v for v in self.videos() if v.id == vid)

    def events(self, vid: Optional[int] = None) -> List[dict]:
        q = "SELECT * FROM events" + (" WHERE video_id=?" if vid is not None else "") + " ORDER BY video_id, t"
        cur = self.con.execute(q, (vid,) if vid is not None else ())
        cols = [d[0] for d in cur.description]
        out = []
        for r in cur.fetchall():
            d = dict(zip(cols, r))
            d["box"] = json.loads(d["box"])
            d["meta"] = json.loads(d["meta"]) if d["meta"] else {}
            out.append(d)
        return out

    def entities(self, vid: Optional[int] = None, with_emb=True) -> List[dict]:
        q = "SELECT * FROM entities" + (" WHERE video_id=?" if vid is not None else "") + " ORDER BY video_id, t_first"
        cur = self.con.execute(q, (vid,) if vid is not None else ())
        cols = [d[0] for d in cur.description]
        out = []
        for r in cur.fetchall():
            d = dict(zip(cols, r))
            d["emb"] = _blob_to_emb(d["emb"]) if with_emb else None
            d["colors"] = json.loads(d["colors"]) if d["colors"] else []
            d["attrs"] = json.loads(d["attrs"]) if d["attrs"] else {}
            d["first_box"] = json.loads(d["first_box"])
            d["last_box"] = json.loads(d["last_box"])
            out.append(d)
        return out

    def observations(self, vid: int, entity_id: int) -> List[tuple]:
        return self.con.execute("SELECT frame,x1,y1,x2,y2 FROM observations WHERE video_id=? AND entity_id=? "
                                "ORDER BY frame", (vid, entity_id)).fetchall()

    def trajectory(self, vid: int, entity_id: int) -> List[tuple]:
        """[(frame, x1, y1, x2, y2, X m, Z m, speed m/s)] (metres / speed are None when uncalibrated)."""
        return self.con.execute("SELECT frame,x1,y1,x2,y2,gx,gz,speed FROM observations WHERE video_id=? AND "
                                "entity_id=? ORDER BY frame", (vid, entity_id)).fetchall()

    def entity_embeddings(self, vid: Optional[int] = None) -> List[tuple]:
        """[(video_id, entity_id, k, embedding)]: several views per entity (front / back / side)."""
        q = "SELECT video_id, entity_id, k, emb FROM entity_embs" + (" WHERE video_id=?" if vid is not None else "")
        return [(r[0], r[1], r[2], _blob_to_emb(r[3])) for r in self.con.execute(q, (vid,) if vid is not None else ())]

    def scene(self, vid: int) -> dict:
        r = self.con.execute("SELECT data FROM scene WHERE video_id=?", (vid,)).fetchone()
        return json.loads(r[0]) if r else {}

    def relations(self, vid: Optional[int] = None) -> List[dict]:
        q = "SELECT * FROM relations" + (" WHERE video_id=?" if vid is not None else "") + " ORDER BY video_id, t_lo"
        cur = self.con.execute(q, (vid,) if vid is not None else ())
        cols = [d[0] for d in cur.description]
        out = []
        for r in cur.fetchall():
            d = dict(zip(cols, r))
            d["meta"] = json.loads(d["meta"]) if d["meta"] else {}
            out.append(d)
        return out

    def keyframes(self, vid: Optional[int] = None):
        q = "SELECT video_id, frame, t, emb FROM keyframes" + (" WHERE video_id=?" if vid is not None else "")
        rows = self.con.execute(q, (vid,) if vid is not None else ()).fetchall()
        if not rows:
            return [], np.zeros((0, 512), np.float32)
        return [(r[0], r[1], r[2]) for r in rows], np.stack([_blob_to_emb(r[3]) for r in rows])

    def size_bytes(self) -> int:
        total = 0
        for dp, _, fs in os.walk(self.root):
            for f in fs:
                if not dp.endswith("clips"):
                    total += os.path.getsize(os.path.join(dp, f))
        return total
