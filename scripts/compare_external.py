"""Side-by-side comparison of eval_external runs.

  python scripts/compare_external.py baseline step1          (tags under outputs/eval_external/)

Prints, per clip: tracking (MOTA / IDF1 for people and vehicles), event F1 (people / vehicles ENTER+EXIT;
object APPEAR+DISAPPEAR, recall for MEVA), object-event counts on clips without ground truth, and a summary.
"""
import glob
import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "outputs", "eval_external")


def load(tag):
    out = {}
    for f in glob.glob(os.path.join(OUT, tag, "*.json")):
        if os.path.basename(f).startswith("_"):
            continue
        d = json.load(open(f))
        out[os.path.basename(f)[:-5]] = d
    return out


def ev_f1(d, prefix, types):
    sc = d.get("scores", {})
    tp = sum(sc.get(f"{prefix}_{t}", {}).get("tp", 0) for t in types)
    fp = sum(sc.get(f"{prefix}_{t}", {}).get("fp", 0) for t in types)
    fn = sum(sc.get(f"{prefix}_{t}", {}).get("fn", 0) for t in types)
    if tp + fp + fn == 0:
        return None
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def cell(d):
    parts = []
    tr = d.get("tracking", {})
    for k in ("person", "vehicle"):
        if k in tr:
            parts.append(f"{k[0].upper()} MOTA {tr[k]['MOTA']:.2f} IDF1 {tr[k]['IDF1']:.2f}")
    meva = d.get("spec", "").startswith("meva")
    for prefix, label in (("person", "P-ev"), ("vehicle", "V-ev"), ("object", "O-ev")):
        types = ("APPEAR", "DISAPPEAR") if prefix == "object" else ("ENTER", "EXIT")
        e = ev_f1(d, prefix, types)
        if e is not None:
            parts.append(f"{label} " + (f"R {e['R']:.2f} ({e['tp']}/{e['tp'] + e['fn']}) fp {e['fp']}" if meva
                                         else f"F1 {e['F1']:.2f} ({e['tp']}/{e['tp'] + e['fn']}, fp {e['fp']})"))
    if "counts" in d:
        parts.append(f"count MAE {d['counts']['count_MAE']}")
    if "animal_naming" in d:
        a = d["animal_naming"]
        parts.append(f"animals named right {a['named_right']}/{a['animals']} {a['names']}")
    if not d.get("scores") and not d.get("tracking") and "counts" not in d:
        n = sum(d["events"].get(t, 0) for t in ("APPEAR", "DISAPPEAR", "MOVE", "ABANDON"))
        parts.append(f"obj events {n}, movers E/X {d['events']['ENTER']}/{d['events']['EXIT']}")
    sc = d.get("scene") or {}
    if sc.get("calibrated"):
        parts.append(f"cam {sc['camera_height_m']:.1f} m" if sc.get("camera_height_m") else f"{sc.get('mode')} mode")
    return "; ".join(parts)


def main():
    tags = sys.argv[1:] or ["latest"]
    runs = [load(t) for t in tags]
    clips = sorted(set().union(*[r.keys() for r in runs]))
    for c in clips:
        print(f"== {c}")
        for t, r in zip(tags, runs):
            if c in r:
                print(f"   {t:>12s}: {cell(r[c])}")
    print("\n== summary (sums over clips)")
    for t, r in zip(tags, runs):
        line = []
        for prefix, types in (("person", ("ENTER", "EXIT")), ("vehicle", ("ENTER", "EXIT")),
                              ("object", ("APPEAR", "DISAPPEAR"))):
            tp = fp = fn = 0
            for d in r.values():
                if d.get("spec", "").startswith("meva") and prefix != "object":
                    continue
                e = ev_f1(d, prefix, types)
                if e:
                    tp, fp, fn = tp + e["tp"], fp + e["fp"], fn + e["fn"]
            p = tp / (tp + fp) if tp + fp else 0
            rc = tp / (tp + fn) if tp + fn else 0
            line.append(f"{prefix} P {p:.2f} R {rc:.2f}")
        mota = [d["tracking"][k]["MOTA"] for d in r.values() for k in d.get("tracking", {})]
        noise = sum(sum(d["events"].get(x, 0) for x in ("APPEAR", "DISAPPEAR", "MOVE", "ABANDON"))
                    for d in r.values() if not d.get("scores") and "counts" not in d)
        an = [d["animal_naming"] for d in r.values() if "animal_naming" in d]
        line.append(f"animals named right {sum(a['named_right'] for a in an)}/{sum(a['animals'] for a in an)}")
        print(f"   {t:>12s}: " + " | ".join(line) + f" | mean MOTA {sum(mota) / max(len(mota), 1):.3f}"
              f" | object events on unlabelled clips {noise}")


if __name__ == "__main__":
    main()
