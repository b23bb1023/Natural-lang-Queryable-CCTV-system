"""Second opinion on every track from an image-text model (SigLIP 2 by default).

The detector proposes ("a laptop", "a bear"); the verifier looks at the track's best crops once and either
* confirms and refines the name (a COCO "cat" that is a lynx -> name 'lynx', label stays in the COCO family),
* renames across the family when the evidence is clear (a "bear" that is a lynx -> label 'cat', name 'lynx'),
* or rejects it when the crops look like something that is not a thing at all (foliage, a text overlay, a
  reflection, a shadow, a poster): the entity is kept for analysis with attrs['rejected_as'] and its events are
  flagged meta['rejected'] (left out of answers, like unexplained events).
It also stores several embeddings per entity (crops from different times: front and back of a person).
"""
from typing import Dict, List

import numpy as np

from .config import class_group

# fine names the verifier may give, per kind; the COCO family they belong to (engine / tracker labels)
ANIMAL_FAMILY: Dict[str, str] = {
    "dog": "dog", "fox": "dog", "wolf": "dog", "coyote": "dog",
    "cat": "cat", "lynx": "cat", "bobcat": "cat", "cougar": "cat", "jaguarundi": "cat",
    "bird": "bird", "goose": "bird", "duck": "bird", "pigeon": "bird", "crow": "bird", "gull": "bird",
    "chicken": "bird", "heron": "bird",
    "horse": "horse", "cow": "cow", "sheep": "sheep", "goat": "sheep", "bear": "bear",
    "deer": "deer", "raccoon": "raccoon", "squirrel": "squirrel", "rabbit": "rabbit", "weasel": "weasel",
    "badger": "badger", "otter": "otter", "anteater": "anteater", "tapir": "tapir", "pig": "pig",
    "monkey": "monkey", "rat": "rat", "hedgehog": "hedgehog",
}
VEHICLE_FAMILY: Dict[str, str] = {
    "car": "car", "van": "car", "suv": "car", "taxi": "car", "pickup truck": "truck", "truck": "truck",
    "bus": "bus", "motorcycle": "motorcycle", "scooter": "motorcycle", "bicycle": "bicycle", "golf cart": "car",
    "tractor": "truck", "forklift": "truck",
}
OBJECT_NAMES = ["backpack", "handbag", "suitcase", "shopping bag", "plastic bag", "duffel bag", "briefcase",
                "cardboard box", "parcel", "umbrella", "bottle", "cup", "laptop", "phone", "book", "jacket", "coat",
                "hat", "helmet", "shoe", "chair", "stroller", "shopping trolley", "wheelchair", "skateboard",
                "sports ball", "tennis racket", "keyboard", "mouse", "remote", "clock", "vase", "teddy bear",
                "tv", "microwave", "traffic cone", "bucket", "crate", "toolbox", "basket", "bin", "bag"]
NEGATIVES = {
    "object": ["foliage", "leaves and branches", "grass", "a text overlay", "a timestamp", "a reflection on a shiny "
               "floor", "a shadow", "a bare wall", "an empty floor", "a window", "a sign", "a poster", "a lamp",
               "a person", "a person's legs", "a car", "a door"],
    "animal": ["foliage", "leaves and branches", "a rock", "a tree trunk", "a shadow", "a person", "a car",
               "an empty forest", "grass", "a text overlay", "snow", "a log"],
    "vehicle": ["a building", "a road", "a person", "foliage", "a shadow", "a sign", "a wall"],
}
POSITIVES = {"object": OBJECT_NAMES, "animal": list(ANIMAL_FAMILY), "vehicle": list(VEHICLE_FAMILY)}
REJECT_P = {"object": 0.6, "animal": 0.7, "vehicle": 0.9}   # a negative must win this clearly to reject
                      # (vehicles: the detector is reliable and a dark car in shade can look like "a shadow")
RENAME_P = 0.5        # a different family needs this much probability to override the detector
WEAK_FAMILY_P = 0.1   # an animal whose own family gets less than this while a negative wins is rejected


def _crops(ent, k):
    """Up to k crops, best quality first, spread in time (different views)."""
    cs = sorted(ent.crops, key=lambda c: -c[0])
    out, frames = [], []
    for q, f, p in cs:
        if p is None or p.size == 0 or min(p.shape[:2]) < 8:
            continue
        if all(abs(f - g) > 10 for g in frames):
            out.append(p)
            frames.append(f)
        if len(out) >= k:
            break
    return out


def verify_and_embed(entities: List, events, clip, k: int = 3, verify: bool = True) -> dict:
    """Embed every entity (mean of up to k crops, also kept as ent.embs) and verify / name non-person tracks.
    Returns counts of what was confirmed, renamed and rejected."""
    stats = {"rejected": 0, "renamed": 0, "named": 0}
    batch, owner = [], []
    for i, e in enumerate(entities):
        cs = _crops(e, k)
        batch += cs
        owner += [i] * len(cs)
    if not batch:
        return stats
    embs = clip.images(batch)
    by = {}
    for i, v in zip(owner, embs):
        by.setdefault(i, []).append(v)
    texts = {kind: clip.texts([f"a photo of {'' if n.startswith(('a ', 'an ', 'the ')) else 'a '}{n}"
                               for n in POSITIVES[kind] + NEGATIVES[kind]]) for kind in POSITIVES}
    ev_by_ent = {}
    for ev in events:
        ev_by_ent.setdefault(ev.entity_id, []).append(ev)
    for i, vs in by.items():
        e = entities[i]
        m = np.mean(vs, axis=0)
        e.emb = m / (np.linalg.norm(m) + 1e-9)
        e.embs = [v for v in vs]
        if not verify or e.kind not in POSITIVES:
            continue
        pos, neg = POSITIVES[e.kind], NEGATIVES[e.kind]
        logits = clip.logit_scale * (np.stack(vs) @ texts[e.kind].T)       # (n_crops, n_labels)
        p = np.exp(logits - logits.max(1, keepdims=True))
        p = (p / p.sum(1, keepdims=True)).mean(0)                          # average over the crops
        top = int(p.argmax())
        p_neg = float(p[len(pos):].sum())
        e.attrs["verified_p"] = round(float(p[top]), 3)

        def reject(as_what):
            e.attrs["rejected_as"] = as_what
            for ev in ev_by_ent.get(e.id, []):
                ev.meta["rejected"] = True
            stats["rejected"] += 1

        if top >= len(pos) and p_neg >= REJECT_P[e.kind]:
            reject(neg[top - len(pos)])
            continue
        # the family a name belongs to: COCO family for animals / vehicles, the label group for objects; an unnamed
        # change-channel 'object' has no family, so any name for it needs RENAME_P
        fam_of = (ANIMAL_FAMILY.get if e.kind == "animal" else VEHICLE_FAMILY.get if e.kind == "vehicle"
                  else class_group)
        own = None if e.label == "object" else e.label if e.kind != "object" else class_group(e.label)
        best = int(p[:len(pos)].argmax())
        if fam_of(pos[best]) != own and float(p[best]) < RENAME_P:
            # weak evidence for another family: keep the detector's family and name the best match inside it, so a
            # name always agrees with its label (a 'dog' is never named 'rabbit' at 24 %)
            inside = [j for j, n in enumerate(pos) if fam_of(n) == own]
            best = max(inside, key=lambda j: p[j]) if inside else None
        if best is None:
            continue
        name, p_name = pos[best], float(p[best])
        if e.kind == "animal" and top >= len(pos) and p_name < WEAK_FAMILY_P:
            # the model's top answer is "not an animal" and the detector's family gets almost no support either
            reject(neg[top - len(pos)])
            continue
        e.attrs["name"] = name
        e.attrs["name_p"] = round(p_name, 3)
        stats["named"] += 1
        if fam_of(name) != own:          # only reached with p_name >= RENAME_P: move the entity to that family
            new = name if e.kind == "object" else fam_of(name)
            if e.label != "object":
                e.attrs.setdefault("detector_label", e.label)
            e.label = new
            for ev in ev_by_ent.get(e.id, []):
                ev.label = new
            stats["renamed"] += 1
    return stats
