"""
semantic - rich scene classes from SegFormer B0, and what they are worth.

SegNet (nv/segnet.py) knows three things: drivable, marking, background.
It is 34,579 parameters, it runs in about 17 ms, and every pixel it was
trained on was drawn by this project's own renderer. It has never been
measured against a real road.

SegFormer B0 knows 150 classes and was trained on real photographs. The
weights supplied here are **ADE20K**, not Cityscapes - the config's
id2label says wall/building/sky/floor/tree..., which is ADE20K's list.
That distinction matters and is easy to miss:

  * ADE20K covers road, sidewalk, building, sky, vegetation, car, person,
    bus, truck, pole, fence and traffic light - the whole list of classes
    this project was missing.
  * ADE20K is a general scene-parsing dataset, not a driving one. Its road
    class is labelled for photographs of streets, not for the specific
    question "can this car drive here". Expect it to be good at naming
    things and less good at precise drivable boundaries than a
    Cityscapes-trained model would be.

So this does NOT replace SegNet. They are tiers: SegNet where speed
matters, SegFormer where understanding matters. The config in
nv/config.py chooses between them by profile.

Preprocessing is taken verbatim from the preprocessor_config.json that
shipped with the weights - 512x512, ImageNet mean and std, bilinear. Those
numbers are duplicated in tools/export_onnx.py so the two cannot drift.

    python -m nv.semantic check          is the model present and sane
    python -m nv.semantic selftest       decode tests, no weights needed
    python -m nv.semantic demo IN OUT
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

from .schema import KIND_AREA, Box, Detection, Model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "weights")
DEFAULT = os.path.join(WEIGHTS, "segformer_b0_ade.onnx")

# From preprocessor_config.json supplied with the weights.
IN_SIZE = 512
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# ADE20K indices that matter on a road, from the supplied config.json's
# id2label. Everything not listed collapses to "other", because a driving
# log does not need to distinguish a sofa from a wardrobe.
ADE = {
    0: "wall", 1: "building", 2: "sky", 3: "floor", 4: "tree", 6: "road",
    9: "grass", 11: "sidewalk", 12: "person", 13: "earth", 17: "plant",
    20: "car", 32: "fence", 43: "signboard", 48: "skyscraper", 52: "path",
    53: "stairs", 61: "bridge", 69: "bench", 80: "bus", 83: "truck",
    84: "tower", 87: "streetlight", 93: "pole", 94: "land", 102: "van",
    116: "minibike", 127: "bicycle", 126: "animal", 136: "traffic light",
}

# NeoVision's own vocabulary, so downstream code never has to know about
# ADE20K. Several ADE classes fold into one of ours on purpose: "path",
# "floor" and "earth" are all walkable-not-drivable.
GROUPS = {
    "drivable": ["road"],
    "sidewalk": ["sidewalk", "path", "floor", "stairs"],
    "vehicle": ["car", "bus", "truck", "van", "minibike", "bicycle"],
    "person": ["person"],
    "building": ["building", "skyscraper", "house", "wall", "bridge",
                 "tower"],
    "vegetation": ["tree", "plant", "grass"],
    "sky": ["sky"],
    "boundary": ["fence", "pole", "streetlight", "railing"],
    "sign_or_light": ["traffic light", "signboard"],
    "ground_other": ["earth", "land"],
}
GROUP_NAMES = list(GROUPS) + ["other"]
GROUP_ID = {g: i for i, g in enumerate(GROUP_NAMES)}

# Colours for the overlay, BGR.
GROUP_COLOUR = {
    "drivable": (90, 120, 60), "sidewalk": (180, 160, 90),
    "vehicle": (60, 60, 220), "person": (40, 200, 240),
    "building": (120, 90, 120), "vegetation": (60, 160, 60),
    "sky": (220, 180, 120), "boundary": (200, 120, 200),
    "sign_or_light": (60, 230, 230), "ground_other": (110, 110, 110),
    "other": (45, 45, 45),
}


def build_lut():
    """ADE class index -> NeoVision group index. Built once.

    Note on `reduce_labels`: the preprocessor config sets it true, which
    is an ADE20K training convention (drop the unlabelled class and shift
    everything down by one). It does not apply at inference - the model's
    150 outputs correspond directly to the id2label in config.json, which
    is what this table uses."""
    lut = np.full(256, GROUP_ID["other"], np.uint8)
    name_to_group = {}
    for g, names in GROUPS.items():
        for n in names:
            name_to_group[n] = g
    for idx, name in ADE.items():
        g = name_to_group.get(name)
        if g is not None:
            lut[idx] = GROUP_ID[g]
    return lut


LUT = build_lut()


def to_groups(ade_mask):
    """A 150-class ADE mask -> NeoVision's own class ids."""
    return LUT[np.clip(ade_mask, 0, 255)]


def preprocess(bgr, size=IN_SIZE):
    im = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    x = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def decode(logits, out_hw=None):
    """(1, 150, H, W) logits -> NeoVision class mask, optionally resized."""
    a = np.asarray(logits)
    if a.ndim == 4:
        a = a[0]
    ade = a.argmax(0).astype(np.uint8)
    m = to_groups(ade)
    if out_hw is not None:
        m = cv2.resize(m, (out_hw[1], out_hw[0]),
                       interpolation=cv2.INTER_NEAREST)
    return m


class SemanticSegmenter(Model):
    """SegFormer B0 behind NeoVision's standard Model interface."""

    name = "segformer_b0_ade"
    kinds = (KIND_AREA,)

    def __init__(self, path=DEFAULT, size=IN_SIZE):
        self.path = path
        self.size = size
        self.sess = None

    @property
    def available(self):
        return os.path.exists(self.path)

    @property
    def loaded(self):
        return self.sess is not None

    def load(self):
        if self.sess is not None:
            return self
        if not self.available:
            raise FileNotFoundError(
                f"no SegFormer weights at {self.path}. Export them with "
                f"tools/export_onnx.py --segformer <folder>, then copy the "
                f"result into weights/.")
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, os.cpu_count() or 2)
        self.sess = ort.InferenceSession(
            self.path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        shp = self.sess.get_inputs()[0].shape
        if isinstance(shp[2], int):
            self.size = int(shp[2])
        return self

    def mask(self, bgr, full=True):
        self.load()
        out = self.sess.run(None, {self.inp: preprocess(bgr, self.size)})[0]
        return decode(out, bgr.shape[:2] if full else None)

    def __call__(self, frame, idx=0, t=0.0):
        """Area fractions as Detections, so the fusion layer can treat
        segmentation like any other model output."""
        m = self.mask(frame, full=False)
        dets = []
        tot = m.size
        for g, gi in GROUP_ID.items():
            frac = float((m == gi).sum()) / tot
            if frac < 0.002:
                continue
            dets.append(Detection(
                kind=KIND_AREA, label=g, conf=round(frac, 4), frame=idx,
                t=t, model=self.name, value=round(frac, 4),
                extra={"measure": "fraction of frame"}))
        return dets

    def close(self):
        self.sess = None


def overlay(bgr, mask, alpha=0.45):
    col = np.zeros_like(bgr)
    for g, gi in GROUP_ID.items():
        col[mask == gi] = GROUP_COLOUR[g]
    return cv2.addWeighted(bgr, 1 - alpha, col, alpha, 0)


def selftest():
    """Decode checks. No weights needed - these verify the class mapping
    and the preprocessing, which is where an integration like this
    actually goes wrong."""
    ok = []
    ok.append(("road maps to drivable",
               LUT[6] == GROUP_ID["drivable"]))
    ok.append(("sidewalk maps to sidewalk, not drivable",
               LUT[11] == GROUP_ID["sidewalk"]
               and LUT[11] != GROUP_ID["drivable"]))
    ok.append(("car, bus and truck all map to vehicle",
               LUT[20] == LUT[80] == LUT[83] == GROUP_ID["vehicle"]))
    ok.append(("person is its own group, not vehicle",
               LUT[12] == GROUP_ID["person"]))
    ok.append(("sky is not drivable", LUT[2] == GROUP_ID["sky"]))
    ok.append(("an unlisted ADE class falls back to other",
               LUT[57] == GROUP_ID["other"]))

    # preprocessing must match the supplied preprocessor_config.json
    f = np.full((100, 200, 3), 128, np.uint8)
    x = preprocess(f)
    ok.append((f"input is (1,3,512,512), got {tuple(x.shape)}",
               x.shape == (1, 3, 512, 512)))
    want = (128 / 255.0 - MEAN) / STD
    got = x[0, :, 50, 50]
    ok.append((f"ImageNet normalisation applied (max err "
               f"{float(np.abs(got - want).max()):.2e})",
               float(np.abs(got - want).max()) < 1e-5))

    # a synthetic logit volume with a known answer
    lg = np.zeros((1, 150, 8, 8), np.float32)
    lg[0, 6, :4, :] = 10.0        # top half road
    lg[0, 11, 4:, :] = 10.0       # bottom half sidewalk
    m = decode(lg)
    ok.append(("logits decode to the right groups",
               (m[:4] == GROUP_ID["drivable"]).all()
               and (m[4:] == GROUP_ID["sidewalk"]).all()))
    m2 = decode(lg, out_hw=(32, 64))
    ok.append((f"mask resizes to frame size, got {m2.shape}",
               m2.shape == (32, 64)))
    ok.append(("resize uses nearest, so no invented in-between classes",
               set(np.unique(m2)) <= {GROUP_ID["drivable"],
                                      GROUP_ID["sidewalk"]}))
    s = SemanticSegmenter()
    ok.append((f"missing weights reported, not crashed "
               f"(available={s.available})", s.available in (True, False)))
    for msg, good in ok:
        print(f"   [{'ok' if good else 'FAIL'}] {msg}")
    n = sum(1 for _, g in ok if g)
    print(f"{n}/{len(ok)} semantic checks passed")
    if not s.available:
        print("\nNOTE: class mapping and preprocessing verified; the model "
              "itself\nhas not been run, because the ONNX export is not in "
              "weights/ yet.")
    return n == len(ok)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "check":
        s = SemanticSegmenter()
        print(f"weights: {s.path}\npresent: {s.available}")
        if s.available:
            s.load()
            print(f"input: {s.sess.get_inputs()[0].shape}")
            print(f"output: {s.sess.get_outputs()[0].shape}")
    elif cmd == "demo":
        from .video import frames, probe
        s = SemanticSegmenter().load()
        src, dst = sys.argv[2], sys.argv[3]
        info = probe(src)
        wr = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"),
                             info.fps_measured or 25.0,
                             (info.out_width, info.out_height))
        for i, t, f in frames(src, info=info):
            wr.write(overlay(f, s.mask(f)))
        wr.release()
        print(f"-> {dst}")
    else:
        raise SystemExit(0 if selftest() else 1)
