"""Verifier naming rules and query-time label groups (no model needed: a fake image-text model)."""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from cctv_memory.config import class_group, nms_group  # noqa: E402
from cctv_memory.verify import NEGATIVES, POSITIVES, verify_and_embed  # noqa: E402

D = max(len(POSITIVES[k]) + len(NEGATIVES[k]) for k in POSITIVES)


class FakeClip:
    """texts() returns one-hot rows in prompt order; images() returns a vector whose softmax against those rows is
    the wanted probability table, after normalising (so test cases are written as probabilities summing to 1)."""
    logit_scale = 100.0

    def __init__(self, probs, kind="animal"):
        self.probs, self.kind = probs, kind

    def texts(self, prompts):
        return np.eye(len(prompts), D, dtype=np.float32)

    def images(self, patches):
        labels = POSITIVES[self.kind] + NEGATIVES[self.kind]
        p = np.full(D, 1e-6)
        for name, v in self.probs.items():
            p[labels.index(name)] = v
        p[len(labels):] = 1e-12
        return np.stack([np.log(p / p.sum()) / self.logit_scale for _ in patches]).astype(np.float32)


def _entity(label, kind="animal"):
    patch = np.zeros((32, 32, 3), np.uint8)
    return SimpleNamespace(id=1, kind=kind, label=label, attrs={}, emb=None, embs=[],
                           crops=[(1.0, 0, patch), (0.9, 20, patch)])


_animal = _entity


def test_weak_cross_family_name_stays_in_the_label_family():
    e = _animal("dog")
    ev = SimpleNamespace(entity_id=1, label="dog", meta={})
    verify_and_embed([e], [ev], FakeClip({"rabbit": 0.30, "fox": 0.25, "dog": 0.10, "grass": 0.05}))
    assert e.label == "dog" and e.attrs["name"] == "fox"
    assert ev.label == "dog"


def test_clear_cross_family_evidence_renames():
    e = _animal("dog")
    ev = SimpleNamespace(entity_id=1, label="dog", meta={})
    verify_and_embed([e], [ev], FakeClip({"lynx": 0.8, "fox": 0.05}))
    assert e.label == "cat" and e.attrs["name"] == "lynx" and e.attrs["detector_label"] == "dog"
    assert ev.label == "cat"


def test_negative_top_with_no_support_for_the_family_rejects_an_animal():
    e = _animal("dog")
    ev = SimpleNamespace(entity_id=1, label="dog", meta={})
    verify_and_embed([e], [ev], FakeClip({"a person": 0.6, "bear": 0.3, "dog": 0.02}))
    assert e.attrs["rejected_as"] == "a person" and ev.meta.get("rejected")
    real = _animal("dog")
    verify_and_embed([real], [], FakeClip({"a person": 0.5, "fox": 0.4}))
    assert "rejected_as" not in real.attrs and real.attrs["name"] == "fox"


def test_object_names_stay_in_the_label_group():
    e = _entity("bottle", "object")
    verify_and_embed([e], [], FakeClip({"bucket": 0.3, "bottle": 0.2, "a shadow": 0.25, "a bare wall": 0.25}, "object"))
    assert e.label == "bottle" and e.attrs["name"] == "bottle"
    bag = _entity("handbag", "object")
    verify_and_embed([bag], [], FakeClip({"backpack": 0.4, "laptop": 0.3, "a shadow": 0.3}, "object"))
    assert bag.label == "handbag" and bag.attrs["name"] == "backpack"
    sure = _entity("bottle", "object")
    verify_and_embed([sure], [], FakeClip({"plastic bag": 0.8}, "object"))
    assert sure.label == "plastic bag" and sure.attrs["detector_label"] == "bottle"
    unnamed = _entity("object", "object")
    verify_and_embed([unnamed], [], FakeClip({"crate": 0.2, "bin": 0.1, "bucket": 0.15, "basket": 0.15,
                                             "cardboard box": 0.15, "parcel": 0.1, "a shadow": 0.15}, "object"))
    assert unnamed.label == "object" and "name" not in unnamed.attrs


def test_query_groups_keep_animals_apart_but_nms_merges_them():
    assert class_group("cat") != class_group("dog")
    assert class_group("horse") != class_group("cow")
    assert class_group("backpack") == class_group("suitcase")      # objects still group for questions
    assert nms_group("cat") == nms_group("dog")                      # one box per animal in detection
    assert nms_group("car") == nms_group("truck")
    assert class_group("car") != class_group("truck") and class_group("bicycle") != class_group("motorcycle")
