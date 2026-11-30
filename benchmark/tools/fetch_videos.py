"""Download the benchmark videos that can be fetched directly from their original hosts, and check them.

    python benchmark/tools/fetch_videos.py --root /path/to/videos [--sources MEVA "Wikimedia Commons"]

Each file lands at <root>/<file> (the path in videos.jsonl) and is checked against the sha256 in videos.jsonl.
GMDCSA-24 is one Zenodo archive (1.1 GB): it is downloaded and unpacked once. Sources whose terms ask users to get the
data from the authors (UrbanTracker, CAVIAR, PIROPO, Mall) are listed with their pages instead of being downloaded.
"""
import argparse
import hashlib
import json
import os
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DIRECT = {"MEVA"}                                   # one URL per video in videos.jsonl
GMDCSA_ZIP = ("https://zenodo.org/api/records/12921216/files/"
              "ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-v2.0.zip/content")
MANUAL = {"UrbanTracker": "https://www.jpjodoin.com/urbantracker/dataset.html",
          "CAVIAR": "https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA2/",
          "PIROPO": "https://sites.google.com/site/piropodatabase/",
          "Mall": "https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html",
          "Wikimedia Commons": "https://commons.wikimedia.org/ (file names in videos.jsonl)"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def get(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "benchmark-fetch/1.0"}), timeout=120) as r, \
            open(path + ".part", "wb") as f:
        for b in iter(lambda: r.read(1 << 20), b""):
            f.write(b)
    os.replace(path + ".part", path)


def safe_extract(zf: zipfile.ZipFile, dest: str):
    for m in zf.infolist():
        target = os.path.realpath(os.path.join(dest, m.filename))
        if not target.startswith(os.path.realpath(dest) + os.sep):
            raise ValueError(f"unsafe path in archive: {m.filename}")
    zf.extractall(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--videos", default=os.path.join(HERE, "..", "data", "videos.jsonl"))
    ap.add_argument("--sources", nargs="*", default=None)
    args = ap.parse_args()
    videos = [json.loads(l) for l in open(args.videos)]
    want = lambda s: args.sources is None or s in args.sources  # noqa: E731
    bad = 0
    for v in videos:
        if not want(v["source"]) or v["source"] not in DIRECT:
            continue
        path = os.path.join(args.root, v["file"])
        if not os.path.exists(path):
            print("downloading", v["video_id"])
            get(v["url"], path)
        ok = v.get("sha256") in (None, sha256(path))
        bad += not ok
        print("ok " if ok else "SHA256 MISMATCH", path)
    if want("GMDCSA-24") and any(v["source"] == "GMDCSA-24" for v in videos):
        dest = os.path.join(args.root, "gmdcsa24")
        if not os.path.isdir(dest):
            z = os.path.join(args.root, "gmdcsa24.zip")
            print("downloading GMDCSA-24 (1.1 GB)")
            get(GMDCSA_ZIP, z)
            with zipfile.ZipFile(z) as zf:
                safe_extract(zf, dest)
    for src, page in MANUAL.items():
        if want(src) and any(v["source"] == src for v in videos):
            print(f"{src}: get the files from {page} and place them at the 'file' paths in videos.jsonl")
    if bad:
        raise SystemExit(f"{bad} file(s) failed the checksum")


if __name__ == "__main__":
    main()
