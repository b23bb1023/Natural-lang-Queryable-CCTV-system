"""Appearance models: CLIP embeddings (open-vocabulary search, zero-shot naming of unknown
objects, long-term re-identification) and cheap colour descriptors (tracklet stitching,
colour attributes for answers)."""
from typing import List, Optional, Sequence

import cv2
import numpy as np

# ------------------------------------------------------------------------------------------
# colour descriptors
# ------------------------------------------------------------------------------------------
COLOR_NAMES = ["black", "white", "gray", "red", "orange", "yellow", "green", "cyan", "blue",
               "purple", "pink", "brown"]


def crop(frame: np.ndarray, box, pad: float = 0.0) -> Optional[np.ndarray]:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * bh))
    x2, y2 = int(min(w, x2 + pad * bw)), int(min(h, y2 + pad * bh))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2]


def hsv_hist(patch: np.ndarray) -> np.ndarray:
    """Normalised 2-D hue/saturation histogram + value histogram (robust-ish to lighting)."""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
    hist = np.concatenate([hs, 0.5 * v]).astype(np.float32)
    return hist / (hist.sum() + 1e-9)


def hist_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Bhattacharyya coefficient between normalised histograms (1 = identical, 0 = disjoint)."""
    bc = float(np.sum(np.sqrt(a * b)))
    return float(np.clip(bc, 0.0, 1.0))


def dominant_colors(patch: np.ndarray, k: int = 2) -> List[str]:
    """Name the dominant colours of a patch (centre-weighted, ignoring the box border)."""
    if patch is None or patch.size == 0:
        return []
    h, w = patch.shape[:2]
    p = patch[int(0.15 * h):int(0.9 * h), int(0.2 * w):int(0.8 * w)]
    if p.size == 0:
        p = patch
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    H, S, V = hsv[:, 0] * 2, hsv[:, 1] / 255, hsv[:, 2] / 255
    names = np.empty(len(H), dtype=object)
    names[:] = "gray"
    chroma = S > 0.28
    names[(V < 0.22)] = "black"
    names[(V > 0.78) & (S < 0.18)] = "white"
    c = chroma & (V >= 0.22)
    hue_bins = [(0, 12, "red"), (12, 38, "orange"), (38, 70, "yellow"), (70, 165, "green"),
                (165, 195, "cyan"), (195, 255, "blue"), (255, 290, "purple"), (290, 340, "pink"),
                (340, 361, "red")]
    for lo, hi, n in hue_bins:
        names[c & (H >= lo) & (H < hi)] = n
    brown = c & (H < 38) & (V < 0.55)
    names[brown] = "brown"
    vals, counts = np.unique(names, return_counts=True)
    order = np.argsort(-counts)
    out = [str(vals[i]) for i in order[:k] if counts[i] > 0.15 * len(names)]
    return out or [str(vals[order[0]])]


# ------------------------------------------------------------------------------------------
# CLIP
# ------------------------------------------------------------------------------------------
DEFAULT_MODEL, DEFAULT_PRETRAINED = "ViT-B-16-SigLIP2-256", "webli"


class ClipEmbedder:
    """Thin wrapper around an OpenCLIP image-text model (SigLIP 2 ViT-B/16 by default; CLIP models work too).
    The same model must embed the memory and the queries: use `embedder_for(store)` on the query side."""

    def __init__(self, model: str = DEFAULT_MODEL, pretrained: str = DEFAULT_PRETRAINED, device=None):
        import open_clip
        import torch

        self.torch = torch
        mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if mps else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained,
                                                                               device=self.device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model)
        self.name, self.pretrained = model, pretrained
        with torch.no_grad():
            self.dim = int(self.model.encode_text(self.tokenizer(["x"]).to(self.device)).shape[-1])
        ls = getattr(self.model, "logit_scale", None)
        self.logit_scale = float(ls.detach().exp()) if ls is not None else 100.0
        self._text_cache = {}

    def images(self, patches: Sequence[np.ndarray], batch: int = 64) -> np.ndarray:
        from PIL import Image

        if len(patches) == 0:
            return np.zeros((0, self.dim), np.float32)
        out = []
        with self.torch.no_grad():
            for i in range(0, len(patches), batch):
                ims = [self.preprocess(Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB))) for p in patches[i:i + batch]]
                x = self.torch.stack(ims).to(self.device)
                with self.torch.autocast(device_type="cuda", enabled=self.device == "cuda"):
                    f = self.model.encode_image(x)
                f = f.float()
                f = f / f.norm(dim=-1, keepdim=True)
                out.append(f.cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def texts(self, texts: Sequence[str]) -> np.ndarray:
        missing = [t for t in texts if t not in self._text_cache]
        if missing:
            with self.torch.no_grad():
                tok = self.tokenizer(list(missing)).to(self.device)
                f = self.model.encode_text(tok).float()
                f = f / f.norm(dim=-1, keepdim=True)
            for t, v in zip(missing, f.cpu().numpy()):
                self._text_cache[t] = v.astype(np.float32)
        return np.stack([self._text_cache[t] for t in texts])

    def zero_shot(self, patches: Sequence[np.ndarray], labels: Sequence[str], template: str = "a photo of {}"):
        """Return (best label, probability) for each patch."""
        if len(patches) == 0:
            return []
        img = self.images(patches)
        txt = self.texts([template.format(l) for l in labels])
        logits = self.logit_scale * img @ txt.T
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        return [(labels[int(i)], float(p[k, i])) for k, i in enumerate(p.argmax(1))]


def embedder_for(store, device=None) -> "ClipEmbedder":
    """The image-text model a memory was built with (stored in each video's config), for the query side."""
    import json

    model, pre = DEFAULT_MODEL, DEFAULT_PRETRAINED
    rows = store.con.execute("SELECT config FROM videos ORDER BY id DESC LIMIT 1").fetchall()
    if rows:
        mem = (json.loads(rows[0][0] or "{}").get("memory") or {})
        model, pre = mem.get("clip_model", model), mem.get("clip_pretrained", pre)
    return ClipEmbedder(model, pre, device=device)


# open vocabulary used to name class-agnostic change regions
OBJECT_VOCAB = ["bag", "backpack", "handbag", "suitcase", "box", "laptop", "bottle", "jacket", "umbrella",
                "phone", "book", "cup", "chair"]
NON_OBJECT_VOCAB = ["empty floor", "person", "shadow", "wall"]
