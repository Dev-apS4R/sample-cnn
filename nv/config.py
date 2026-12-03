"""
config - every tunable number in one place.

The audit counted sixteen parameters on analyse() alone, plus thresholds
as module constants in at least five more files: CONF_MIN, SIGNNESS_MIN,
MIN_HITS, MAX_GAP, MIN_TRACK_SCORE in analyze.py; HOUSING_MIN, MAX_HEADS
in lights.py; TURN_RATE_MIN, STOP_REL in egomotion.py. Reproducing a run
meant reading five files and hoping.

A Config is a plain dataclass, so it serialises into a result file and a
run can be repeated exactly. Nothing here changes behaviour by itself -
modules still hold their own defaults - but a Config passed in overrides
them, and `Config.describe()` prints what a run will actually use.

    python -m nv.config              show the defaults
    python -m nv.config gta          a preset
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields


@dataclass
class Input:
    stride: int = 2                  # analyse every Nth frame
    scale: float = 1.0               # resize before analysis
    max_seconds: float | None = None
    fov: float | None = None         # horizontal, degrees; None = guess
    source: str | None = None        # gta | beamng | assetto | dashcam ...
    drive_side: str = "left"         # left | right
    force_view: str | None = None    # override the view classifier


@dataclass
class Signs:
    enabled: bool = True
    conf_min: float = 0.62
    signness_min: float = 0.55
    novelty_cut: float | None = None   # None = whatever the bank says
    use_spotter: bool = True
    spot_thr: float = 0.30
    spot_scales: tuple = (1.0, 1.5, 2.0)
    # Native-resolution tiling. A 1080p frame squashed to the detector's
    # 640x360 turns a 21 px sign into 7 px, which nothing can read.
    # Measured on 118 real held-out signs: recall 0.237 -> 0.407, and the
    # under-12-pixel bucket 0.043 -> 0.348. Costs 5.6x the detector time,
    # so it is off by default and on in the quality profile.
    roi_tiles: bool = False
    roi_band: tuple = (0.0, 0.80)
    roi_overlap: float = 0.25
    roi_max_tiles: int = 12


@dataclass
class Lights:
    enabled: bool = True
    max_heads: int = 3
    housing_min: float = 0.26


@dataclass
class Objects:
    """General detection. Off by default because the weights are not in
    the repository - see nv/detect.py for how to fetch them."""
    enabled: bool = False
    weights: str = "weights/yolo11n.onnx"
    arch: str = "yolo"               # yolo | rtdetr
    conf: float = 0.25
    road_only: bool = True


@dataclass
class Tracking:
    enabled: bool = True
    high_thr: float = 0.55
    low_thr: float = 0.15
    iou_thr: float = 0.30
    max_misses: int = 18
    min_hits: int = 3


@dataclass
class Semantic:
    """SegFormer B0 (ADE20K).

    SegNet and SegFormer are TIERS, not companions. Running both on every
    frame segments the same pixels twice for one extra opinion, which is
    not worth 3.75 M parameters of CPU time. So enabling SegFormer turns
    SegNet off unless `compare_with_segnet` is set, which exists because
    the disagreement between them is genuinely informative when you are
    deciding which to trust - just not on every frame of a long clip."""
    enabled: bool = False
    weights: str = "weights/segformer_b0_ade.onnx"
    size: int = 512
    compare_with_segnet: bool = False


@dataclass
class Depth:
    """MiDaS small for relative structure, ground-plane geometry for
    metric range. The two are separate on purpose: only the second one
    produces metres."""
    enabled: bool = False
    weights: str = "weights/midas_small.onnx"
    ground_plane: bool = True       # pure geometry, no weights needed
    cam_height_m: float = 1.25
    pitch_deg: float | None = None  # None = measure from the flow's focus
    calibrate_to_ground: bool = True


@dataclass
class Lane:
    enabled: bool = True             # DriveNet geometry
    seg_enabled: bool = True         # SegNet drivable area
    smooth: float = 0.72


@dataclass
class Ego:
    enabled: bool = True
    turn_rate_min: float = 7.0
    turn_exit_rate: float = 1.6
    stop_rel: float = 0.085


@dataclass
class Config:
    input: Input = field(default_factory=Input)
    signs: Signs = field(default_factory=Signs)
    lights: Lights = field(default_factory=Lights)
    objects: Objects = field(default_factory=Objects)
    tracking: Tracking = field(default_factory=Tracking)
    lane: Lane = field(default_factory=Lane)
    semantic: Semantic = field(default_factory=Semantic)
    depth: Depth = field(default_factory=Depth)
    ego: Ego = field(default_factory=Ego)
    weights_dir: str = "weights"
    threads: int = 0                 # 0 = all cores

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @staticmethod
    def load(path):
        with open(path) as fh:
            return Config.from_dict(json.load(fh))

    @staticmethod
    def from_dict(d):
        c = Config()
        for f in fields(Config):
            if f.name not in d:
                continue
            v = d[f.name]
            cur = getattr(c, f.name)
            if hasattr(cur, "__dataclass_fields__") and isinstance(v, dict):
                for k, val in v.items():
                    if hasattr(cur, k):
                        setattr(cur, k, val)
            else:
                setattr(c, f.name, v)
        return c

    def describe(self):
        out = []
        for f in fields(self):
            v = getattr(self, f.name)
            if hasattr(v, "__dataclass_fields__"):
                on = getattr(v, "enabled", None)
                head = f"{f.name}" + ("" if on is None
                                      else f"  [{'on' if on else 'off'}]")
                out.append(head)
                for g in fields(v):
                    if g.name == "enabled":
                        continue
                    out.append(f"    {g.name:16s} {getattr(v, g.name)}")
            else:
                out.append(f"{f.name:20s} {v}")
        return "\n".join(out)


# Presets. These encode what is actually known about each source - chiefly
# field of view, which the audit flagged as a fixed assumption that scales
# every turn angle the system reports.
PRESETS = {
    "gta": Config(input=Input(source="gta", fov=50.0, drive_side="right")),
    "beamng": Config(input=Input(source="beamng", fov=75.0,
                                 drive_side="right")),
    "assetto": Config(input=Input(source="assetto", fov=56.0,
                                  drive_side="right")),
    "india": Config(input=Input(source="dashcam", fov=110.0,
                                drive_side="left")),
    "dashcam": Config(input=Input(source="dashcam", fov=110.0,
                                  drive_side="right")),
    "fast": Config(input=Input(stride=4, scale=0.75),
                   signs=Signs(spot_scales=(1.0,))),
}

# Performance profiles for the target machine (i5-6200U, 8 GB, no CUDA).
# These trade frames for accuracy explicitly rather than by accident.
PROFILES = {
    # LOW: lightweight SegNet, YOLO on conservative settings, tracking on,
    # every expensive optional model off.
    "low": Config(
        input=Input(stride=4, scale=0.6),
        signs=Signs(spot_scales=(1.0,), roi_tiles=False),
        lane=Lane(enabled=True, seg_enabled=True),
        objects=Objects(enabled=True, conf=0.35),
        semantic=Semantic(enabled=False),
        depth=Depth(enabled=False, ground_plane=True),
        ego=Ego(enabled=False)),
    # BALANCED: YOLO, plus SegFormer and MiDaS when their weights are
    # present. Both degrade to a stated reason when they are not.
    "balanced": Config(
        input=Input(stride=2),
        signs=Signs(spot_scales=(1.0, 1.5), roi_tiles=False),
        objects=Objects(enabled=True),
        semantic=Semantic(enabled=True),
        depth=Depth(enabled=True, ground_plane=True)),
    # QUALITY: everything compatible, tiled sign detection, every frame.
    "quality": Config(
        input=Input(stride=1),
        signs=Signs(spot_scales=(1.0, 1.5, 2.0), roi_tiles=True),
        lane=Lane(enabled=True, seg_enabled=True),
        objects=Objects(enabled=True),
        semantic=Semantic(enabled=True, compare_with_segnet=True),
        depth=Depth(enabled=True, ground_plane=True)),
}


def profile(name) -> Config:
    """Always returns a COPY - see get() for why that matters."""
    import copy
    if name not in PROFILES:
        raise KeyError(f"no profile '{name}'; have {sorted(PROFILES)}")
    return copy.deepcopy(PROFILES[name])


def get(name=None) -> Config:
    """Always returns a COPY.

    PRESETS and PROFILES hold Config instances, and returning one directly
    handed the caller the shared object. A caller that then switched a
    module off mutated the preset for the rest of the process - the
    adversarial audit caught this as a 'low' profile that reported 203 fps
    with no models running, because an earlier test had disabled
    everything on what it believed was its own copy."""
    import copy
    if not name:
        return Config()
    if name not in PRESETS:
        raise KeyError(f"no preset '{name}'; have {sorted(PRESETS)}")
    return copy.deepcopy(PRESETS[name])


if __name__ == "__main__":
    import sys
    name = sys.argv[1] if len(sys.argv) > 1 else None
    c = get(name)
    print(f"--- config{f' (preset {name})' if name else ' (defaults)'} ---")
    print(c.describe())
    assert Config.from_dict(c.to_dict()).to_dict() == c.to_dict()
    print("\nround-trips through json unchanged")
