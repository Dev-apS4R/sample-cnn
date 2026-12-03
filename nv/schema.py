"""
schema - the one record type every perception model returns.

The audit found four model facades with four different signatures:
SignModel.predict(crops) hands back a dict of arrays, Spotter.__call__
hands back boxes, LightReader has its own protocol, Driver.__call__ hands
back floats. Nothing could be swapped without editing its call sites, and
every consumer re-invented its own notion of what a detection is.

So there is one record here, and every model is wrapped to produce it.
Boxes are NORMALISED to the original frame (0..1), which the existing
analyze.py already does for a good reason: the overlay then lines up
whatever resolution the clip is and whatever scale the analysis ran at.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

# What kind of thing a Detection is about. Deliberately a flat vocabulary
# rather than per-model enums, so a tracker can follow a car and a sign
# through the same code path.
KIND_VEHICLE = "vehicle"
KIND_PERSON = "person"
KIND_SIGN = "sign"
KIND_LIGHT = "light"
KIND_OBSTACLE = "obstacle"
KIND_ANIMAL = "animal"
KIND_LANE = "lane"
KIND_AREA = "area"
KIND_SCALAR = "scalar"        # a measured number, not an object

ALL_KINDS = (KIND_VEHICLE, KIND_PERSON, KIND_SIGN, KIND_LIGHT,
             KIND_OBSTACLE, KIND_ANIMAL, KIND_LANE, KIND_AREA, KIND_SCALAR)


@dataclass
class Box:
    """Normalised to the ORIGINAL frame: x, y, w, h in 0..1."""
    x: float
    y: float
    w: float
    h: float

    def xyxy(self, W=1.0, H=1.0):
        return (self.x * W, self.y * H, (self.x + self.w) * W,
                (self.y + self.h) * H)

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2

    @property
    def area(self):
        return max(0.0, self.w) * max(0.0, self.h)

    def iou(self, o: "Box") -> float:
        ax2, ay2 = self.x + self.w, self.y + self.h
        bx2, by2 = o.x + o.w, o.y + o.h
        ix = max(0.0, min(ax2, bx2) - max(self.x, o.x))
        iy = max(0.0, min(ay2, by2) - max(self.y, o.y))
        inter = ix * iy
        u = self.area + o.area - inter
        return inter / u if u > 1e-12 else 0.0

    def scaled(self, W, H) -> tuple[int, int, int, int]:
        return (int(round(self.x * W)), int(round(self.y * H)),
                int(round(self.w * W)), int(round(self.h * H)))

    @staticmethod
    def from_pixels(x, y, w, h, W, H) -> "Box":
        return Box(x / W, y / H, w / W, h / H)


@dataclass
class Detection:
    """One observation, from one model, in one frame."""
    kind: str                    # one of ALL_KINDS
    label: str                   # model's own class name
    conf: float
    frame: int
    t: float                     # seconds, from real timestamps not n/fps
    model: str                   # which model said so
    box: Box | None = None
    track_id: int | None = None
    novel: bool = False          # open-set: looks like nothing known
    value: float | None = None   # for KIND_SCALAR
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        if self.box is None:
            d.pop("box")
        else:
            d["box"] = [round(v, 5) for v in
                        (self.box.x, self.box.y, self.box.w, self.box.h)]
        d["conf"] = round(self.conf, 4)
        d["t"] = round(self.t, 3)
        if self.value is None:
            d.pop("value")
        if not self.extra:
            d.pop("extra")
        if self.track_id is None:
            d.pop("track_id")
        if not self.novel:
            d.pop("novel")
        return d

    @staticmethod
    def from_dict(d):
        b = d.get("box")
        return Detection(
            kind=d["kind"], label=d["label"], conf=d["conf"],
            frame=d["frame"], t=d["t"], model=d["model"],
            box=Box(*b) if b else None, track_id=d.get("track_id"),
            novel=d.get("novel", False), value=d.get("value"),
            extra=d.get("extra", {}))


@dataclass
class Track:
    """A Detection followed across frames, with a motion model."""
    track_id: int
    kind: str
    label: str
    first_frame: int
    last_frame: int
    first_t: float
    last_t: float
    n_obs: int
    score: float                  # mean confidence over the track
    boxes: list = field(default_factory=list)   # (frame, Box)
    labels: dict = field(default_factory=dict)  # label -> count, for voting

    @property
    def duration(self):
        return self.last_t - self.first_t

    def majority_label(self):
        return (max(self.labels.items(), key=lambda kv: kv[1])[0]
                if self.labels else self.label)

    def to_dict(self):
        return {"track_id": self.track_id, "kind": self.kind,
                "label": self.majority_label(), "n_obs": self.n_obs,
                "score": round(self.score, 4),
                "first_t": round(self.first_t, 3),
                "last_t": round(self.last_t, 3),
                "boxes": [[f, round(b.x, 5), round(b.y, 5), round(b.w, 5),
                           round(b.h, 5)] for f, b in self.boxes]}


class Model:
    """The interface every perception model is wrapped to.

    Three rules, and they are what let models be swapped:

      name     identifies the model in every Detection it emits
      kinds    what it can produce, so a pipeline can skip it
      __call__ takes a BGR frame plus frame index and timestamp, and
               returns a list of Detection

    Loading is deferred to `load()` so a pipeline can construct the whole
    model list cheaply and only pay for the ones it uses. The audit found
    analyse() building three models before the first frame regardless of
    need, which on 8 GB is not free."""

    name = "unnamed"
    kinds: tuple = ()

    def load(self):
        """Bring weights into memory. Called once, lazily, by the pipeline."""
        return self

    @property
    def loaded(self) -> bool:
        return True

    def __call__(self, frame, idx: int, t: float) -> list[Detection]:
        raise NotImplementedError

    def close(self):
        """Release weights. A pipeline may call this under memory pressure."""


def write_jsonl(path, dets):
    with open(path, "w") as fh:
        for d in dets:
            fh.write(json.dumps(d.to_dict()) + "\n")


def read_jsonl(path):
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(Detection.from_dict(json.loads(line)))
    return out


def selftest():
    ok = []
    a = Box(0.1, 0.1, 0.2, 0.2)
    b = Box(0.2, 0.1, 0.2, 0.2)
    ok.append(("iou of identical boxes is 1", abs(a.iou(a) - 1.0) < 1e-9))
    ok.append(("iou of half-overlapping boxes is 1/3",
               abs(a.iou(b) - 1.0 / 3.0) < 1e-9))
    ok.append(("iou of disjoint boxes is 0",
               a.iou(Box(0.8, 0.8, 0.1, 0.1)) == 0.0))
    ok.append(("pixel round trip",
               Box.from_pixels(64, 36, 128, 72, 640, 360).scaled(640, 360)
               == (64, 36, 128, 72)))
    d = Detection(kind=KIND_SIGN, label="stop", conf=0.91, frame=7,
                  t=0.2333, model="signnet", box=a, extra={"novel_d": 0.1})
    r = Detection.from_dict(json.loads(json.dumps(d.to_dict())))
    ok.append(("detection survives a json round trip",
               r.label == "stop" and r.frame == 7
               and abs(r.box.w - 0.2) < 1e-9))
    ok.append(("absent fields are omitted, not null",
               "value" not in d.to_dict() and "track_id" not in d.to_dict()))
    t = Track(1, KIND_SIGN, "stop", 0, 9, 0.0, 0.3, 3, 0.8,
              labels={"stop": 2, "yield": 1})
    ok.append(("track label is the majority vote",
               t.majority_label() == "stop"))
    for msg, good in ok:
        print(f"   [{'ok' if good else 'FAIL'}] {msg}")
    n = sum(1 for _, g in ok if g)
    print(f"{n}/{len(ok)} schema checks passed")
    return n == len(ok)


if __name__ == "__main__":
    raise SystemExit(0 if selftest() else 1)
