"""Central configuration. All temporal thresholds are in seconds and converted to frames
with the video frame rate, so the same config works for 25 fps CCTV and 30 fps phones."""
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

# COCO class ids used by the system --------------------------------------------------------
PERSON = 0
# portable objects whose presence/absence we remember (static inventory, APPEAR/DISAPPEAR/MOVE/ABANDON)
PORTABLE_OBJECTS: Dict[int, str] = {
    24: "backpack", 25: "umbrella", 26: "handbag", 28: "suitcase", 39: "bottle",
    41: "cup", 63: "laptop", 64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone",
    73: "book", 74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear", 32: "sports ball",
    30: "skis", 31: "snowboard", 37: "surfboard", 38: "tennis racket", 34: "baseball bat",
    40: "wine glass", 62: "tv", 68: "microwave",
}
# things that move by themselves: tracked as entities with ENTER / EXIT, like people
VEHICLES: Dict[int, str] = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
ANIMALS: Dict[int, str] = {14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
                           20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe"}
MOVER_KIND: Dict[int, str] = {**{c: "vehicle" for c in VEHICLES}, **{c: "animal" for c in ANIMALS}}
# portable things COCO does not know, found by the open-vocabulary detector (YOLOE); ids from 1000 up
OPEN_OBJECTS: Dict[int, str] = {1000 + k: n for k, n in enumerate([
    "cardboard box", "parcel", "shopping bag", "plastic bag", "duffel bag", "briefcase",
    "shopping trolley", "stroller", "wheelchair", "crate", "toolbox", "bucket", "basket",
    "traffic cone", "guitar case", "trash bag", "water bottle"])}
# (no clothing: worn jackets and coats were detected on people standing still and became "abandoned" objects)
COCO_NAMES: Dict[int, str] = {PERSON: "person", **PORTABLE_OBJECTS, **VEHICLES, **ANIMALS, **OPEN_OBJECTS}

# classes that are often confused with each other share a group (used for association)
CLASS_GROUP: Dict[str, str] = {
    "backpack": "bag", "handbag": "bag", "suitcase": "bag",
    "cup": "cup", "wine glass": "cup", "bottle": "bottle",
    "laptop": "laptop", "tv": "laptop", "keyboard": "keyboard",
    "cell phone": "phone", "remote": "phone", "mouse": "mouse",
    "shopping bag": "bag", "plastic bag": "bag", "duffel bag": "bag", "briefcase": "bag", "trash bag": "bag",
    "cardboard box": "box", "parcel": "box", "crate": "box", "toolbox": "box",
    "jacket": "clothing", "coat": "clothing", "water bottle": "bottle",
    "shopping trolley": "trolley", "stroller": "trolley", "wheelchair": "trolley",
}
# detection only: the detector flickers between these on one animal / vehicle, so they share a box / track;
# questions keep them apart because the verifier settles the family per track (a "cat" question must not
# return foxes, a "truck" question must not return cars)
NMS_ONLY_GROUP: Dict[str, str] = {
    "car": "car", "truck": "car", "bus": "car",            # a van flickers between car / truck / bus
    "bicycle": "bike", "motorcycle": "bike",
    "cat": "pet", "dog": "pet",
    "horse": "livestock", "sheep": "livestock", "cow": "livestock",
}


def class_group(name: str) -> str:
    """Group used when matching a question's label against stored labels."""
    return CLASS_GROUP.get(name, name)


def nms_group(name: str) -> str:
    """Group used for detection NMS and track association (class_group plus look-alike animals)."""
    return NMS_ONLY_GROUP.get(name) or CLASS_GROUP.get(name, name)


def kind_of_label(label: str) -> str:
    """'person' | 'vehicle' | 'animal' | 'object' for a COCO class name (or a free-form CLIP label)."""
    if label == "person":
        return "person"
    if label in VEHICLES.values() or label == "vehicle":
        return "vehicle"
    if label in ANIMALS.values() or label == "animal":
        return "animal"
    return "object"


@dataclass
class DetectorConfig:
    weights: str = "yolo26m.pt"
    imgsz: int = 640
    conf: float = 0.08           # low threshold: the tracker uses low-score boxes (ByteTrack)
    iou: float = 0.6
    half: bool = True
    batch: int = 16
    device: Optional[str] = None
    # small static objects in HD video: once per `tile_every_s`, also detect portable objects on overlapping
    # tiles (about 960 px each, i.e. ~2x the pixels per object), and hold those detections until the next pass
    tile: bool = True
    tile_every_s: float = 1.0
    tile_min_width: int = 1280
    tile_size: int = 960
    # open vocabulary (YOLOE-26, text prompts = config.OPEN_OBJECTS): portable things COCO does not know
    open_vocab: bool = True
    open_vocab_weights: str = "yoloe-26m-seg.pt"
    open_vocab_every_s: float = 2.0
    open_vocab_conf: float = 0.25


@dataclass
class TrackerConfig:
    high_thresh: float = 0.45    # first association stage
    low_thresh: float = 0.10     # second association stage (recover occluded boxes)
    new_track_thresh: float = 0.5
    match_thresh: float = 0.8    # max (1 - IoU*score) cost for first stage
    second_match_thresh: float = 0.5
    unconfirmed_match_thresh: float = 0.7
    track_buffer_s: float = 1.2  # how long a lost track can be re-associated by the tracker
    min_hits: int = 3            # consecutive hits needed to confirm a track
    object_track_buffer_s: float = 3.0
    object_high_thresh: float = 0.30
    object_new_track_thresh: float = 0.30
    # vehicles and animals (movers): COCO scores for these are well calibrated, people-like thresholds
    mover_high_thresh: float = 0.40
    mover_new_track_thresh: float = 0.45
    mover_track_buffer_s: float = 1.5
    mover_nms_iou: float = 0.7       # same-group duplicate boxes (car + truck on one van) are merged first


@dataclass
class EntityConfig:
    # memory-level tracklet stitching (re-links fragments the tracker could not)
    stitch_border_s: float = 1.0     # lost near the image border -> probably really left
    stitch_mid_s: float = 6.0        # lost in the middle of the scene -> probably occluded / missed
    stitch_dist_factor: float = 1.2  # max jump distance in units of the person's box height
    stitch_speed_px_s: float = 60.0  # extra radius allowed per second of gap
    stitch_min_app_sim: float = 0.45 # min color-histogram similarity (Bhattacharyya-based)
    border_margin: float = 0.06      # fraction of image size counted as border
    start_grace_s: float = 0.6       # tracks born before this are "present at start", not ENTER
    end_grace_s: float = 0.6         # tracks alive at the end produce no EXIT
    min_track_s: float = 0.6         # ignore person tracks shorter than this (spurious)
    obs_every: int = 5               # store every k-th observation in the memory
    loiter_s: float = 30.0           # emit LOITER if a person stays longer than this
    reacquire_s: float = 5.0         # stationary re-acquisition window (same box, IoU >= reacquire_iou)
    reacquire_iou: float = 0.5
    consolidate_min_s: float = 4.0   # a static mid-scene 'person' must live this long to become an object
    consolidate_still: float = 0.2   # ...and never move more than this fraction of its box diagonal
    learn_doorways: bool = True      # places where tracks keep starting / ending are treated like the image border
    static_person_min_m: float = 1.0 # calibrated scenes: a static 'person' this tall stays a person (not an object)
    # person appearance for re-linking and "seen again": YOLO26 re-ID embeddings (same clip: AUC 0.81 vs 0.67 for
    # the colour histogram on CAVIAR2 / UrbanTracker / MEVA ground-truth people)
    use_reid: bool = True
    reid_weights: str = "yolo26m-reid.onnx"
    reid_min_sim: float = 0.25       # re-linking veto (rejects ~half of the wrong candidates, keeps ~3/4 of the right)
    reid_same_as: float = 0.70       # long-term "the same person as #N" (about 3 % of different people pass)


@dataclass
class ObjectMemoryConfig:
    stable_s: float = 1.2            # an object must stay still this long to be registered
    stable_cov: float = 0.5          # ...and be detected in >= this fraction of frames
    still_frac: float = 0.25         # allowed centre drift relative to box diagonal
    absent_s: float = 2.0            # visible-but-absent time before a DISAPPEAR is confirmed
    occl_frac: float = 0.25          # slot counted as occluded if person box covers this much
    match_iou: float = 0.3           # detection <-> slot association
    verify_ncc: float = 0.55         # appearance verification threshold (template NCC)
    use_verification: bool = True
    use_occlusion: bool = True
    init_s: float = 2.0              # objects registered before this are initial inventory
    move_window_s: float = 20.0      # a disappearance followed by a re-appearance elsewhere = MOVE
    move_sim: float = 0.75           # colour-histogram similarity needed to call it the same object
    abandon_s: float = 10.0          # owner absent / far for this long -> ABANDON
    abandon_radius: float = 5.0      # owner farther than this many object diagonals = unattended
    owner_window_s: float = 3.0      # look-back window to find who placed / took the object
    # class-agnostic change regions (objects the detector does not know) only count when a person was near:
    # objects do not appear or vanish by themselves, lighting changes and reflections do. Off in the CAVIAR
    # evaluation (the CAVIAR setting, where a learned nuisance prior plays this role).
    change_needs_actor: bool = True
    # an object that comes back to the same spot after a short absence was never gone (a detection dropout):
    # the DISAPPEAR is retracted. After a longer absence somebody took it and put it back: both are kept.
    retract_max_s: float = 5.0
    # objects do not appear, vanish or move without someone (person, vehicle, animal) near them. Events without
    # any such agent are 'flag'ged (kept, marked unexplained, low confidence, ignored by default in answers and
    # used to learn this camera's nuisance places), 'drop'ped, or 'keep'-t as before.
    unexplained: str = "flag"


@dataclass
class ChangeConfig:
    enabled: bool = True
    work_width: int = 320            # the background model runs at this width (min_area is in these pixels)
    alpha_long: float = 0.0015       # long-term background learning rate (per frame @25fps)
    alpha_short: float = 0.04        # short-term background learning rate
    diff_thresh: float = 22.0        # grey-level difference threshold
    static_s: float = 2.0            # how long a change must persist to be "static"
    min_area: int = 60               # min area (pixels at working scale)
    max_area_frac: float = 0.05      # ignore huge regions (lighting changes)
    person_pad: float = 0.15         # dilation of person boxes in the mask
    edge_ratio: float = 1.2          # edge-energy ratio deciding added vs removed (else ambiguous)
    nuisance_prior: Optional[str] = None  # .npy map of places that change by themselves (learned unsupervised)


@dataclass
class PoseConfig:
    enabled: bool = True             # posture (standing / sitting / lying / bending) of people, falls
    weights: str = "yolo26m-pose.pt"
    every_s: float = 0.33            # sampling period
    min_box_px: int = 48             # people smaller than this are not read


@dataclass
class SceneConfig:
    enabled: bool = True             # calibrate scale from people -> metres, speeds, relations
    size_check: bool = True          # drop detections whose size is impossible for their position
    hfov_deg: float = 75.0           # assumed lens angle before self-calibration from walking speed


@dataclass
class MemoryConfig:
    keyframe_every_s: float = 1.0    # dense keyframe index (scene search + baseline)
    thumb_size: int = 160
    clip_model: str = "ViT-B-16-SigLIP2-256"   # image-text embedding model (SigLIP 2); was CLIP ViT-B/32
    clip_pretrained: str = "webli"
    verify_tracks: bool = True       # check / name every non-person track with the image-text model
    track_embeddings: int = 3        # embeddings kept per entity (best crops at different times)


@dataclass
class Config:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    entity: EntityConfig = field(default_factory=EntityConfig)
    objects: ObjectMemoryConfig = field(default_factory=ObjectMemoryConfig)
    change: ChangeConfig = field(default_factory=ChangeConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    ignore_zones: List[Tuple[float, float, float, float]] = field(default_factory=list)  # normalised xyxy
    # re-link track fragments (motion + colour, reach bounded by physical speed in calibrated scenes, learned
    # doorways). On the external test suite: person-event precision 0.68 -> 0.75 at recall 0.88 -> 0.81, half the
    # false arrivals / departures on MEVA. (Off in the CAVIAR setting, where it hurt event F1.)
    use_stitching: bool = True
    enrich: bool = True              # derived events after saving (cctv_memory/enrich.py)
    use_consolidation: bool = True   # static entities born mid-scene are objects, not people
    use_clip: bool = True
    track_movers: bool = True        # vehicles and animals become entities with ENTER / EXIT events

    def to_dict(self):
        return asdict(self)
