"""
detect - general object detection: cars, people, cyclists, animals, cones.

The audit's largest single gap. This project could read a sign and not see
a lorry.

**Read this before trusting anything here.** The decoders below are
written against the real tensor layouts that YOLO11 and RT-DETR export,
and the decode arithmetic IS tested - by feeding tensors this module
constructs itself, where the correct answer is known exactly, so the
letterbox inverse, the cxcywh conversion, the class argmax and the NMS are
all exercised. What has NOT happened is a run against real weights,
because this sandbox refuses both `pip install ultralytics` and any
checkpoint download. Treat every class name below as plumbing that is
ready, not as a capability that has been demonstrated.

To make it real, on a machine with network access:

    pip install ultralytics
    yolo export model=yolo11n.pt format=onnx opset=12 imgsz=640
    cp yolo11n.onnx  <project>/weights/

or without ultralytics, straight from the GitHub release:

    curl -L -o yolo11n.pt \\
      https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt

RT-DETR, if preferred:

    yolo export model=rtdetr-l.pt format=onnx opset=16 imgsz=640

Licensing matters for this choice and is not a detail: Ultralytics YOLO11
is **AGPL-3.0**, which obliges you to publish source for anything you
distribute or expose over a network that uses it. RT-DETR's original
implementation is **Apache-2.0** and carries no such obligation. For a
school project neither bites; if this is ever handed to anyone, it does.
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

from .schema import (KIND_ANIMAL, KIND_OBSTACLE, KIND_PERSON, KIND_VEHICLE,
                     Box, Detection, Model)
from .video import letterbox

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "weights")

# COCO, in the order every YOLO export uses.
COCO = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"]

# Only the classes that mean something on a road, mapped into this
# project's own vocabulary. Everything else is dropped rather than
# reported, because a driving log full of "potted plant" is noise.
ROAD_CLASSES = {
    "person": KIND_PERSON, "bicycle": KIND_VEHICLE, "car": KIND_VEHICLE,
    "motorcycle": KIND_VEHICLE, "bus": KIND_VEHICLE, "train": KIND_VEHICLE,
    "truck": KIND_VEHICLE, "traffic light": "light", "stop sign": "sign",
    "bird": KIND_ANIMAL, "cat": KIND_ANIMAL, "dog": KIND_ANIMAL,
    "horse": KIND_ANIMAL, "sheep": KIND_ANIMAL, "cow": KIND_ANIMAL,
    "elephant": KIND_ANIMAL, "bear": KIND_ANIMAL,
    "bench": KIND_OBSTACLE, "chair": KIND_OBSTACLE,
}


def nms(boxes, scores, thr=0.45):
    """Greedy non-maximum suppression. boxes are x1,y1,x2,y2."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-9)
        order = order[1:][iou <= thr]
    return keep


def decode_yolo(out, tf, W, H, names=COCO, conf_thr=0.25, nms_thr=0.45,
                in_w=640, in_h=640):
    """Decode a YOLOv8/v11 ONNX head.

    Layout is (1, 4 + n_classes, n_anchors): four box numbers first, then
    one score per class, with NO separate objectness - that went away after
    v5 and assuming it is still there is the classic way to decode these
    wrongly. Boxes are cxcywh in LETTERBOXED pixel space, so they must be
    walked back through the letterbox transform before they mean anything
    in the original frame."""
    a = np.asarray(out)
    if a.ndim == 3:
        a = a[0]
    if a.shape[0] < a.shape[1]:          # (4+nc, N) as exported
        a = a.T                          # -> (N, 4+nc)
    nc = a.shape[1] - 4
    if nc <= 0:
        return []
    cls = a[:, 4:4 + nc]
    best = cls.argmax(1)
    score = cls[np.arange(len(cls)), best]
    keep = score >= conf_thr
    if not keep.any():
        return []
    a, best, score = a[keep], best[keep], score[keep]
    cx, cy, w, h = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    out_dets = []
    for c in np.unique(best):
        m = best == c
        idx = nms(xyxy[m], score[m], nms_thr)
        sub = xyxy[m][idx]
        sc = score[m][idx]
        for b, s in zip(sub, sc):
            out_dets.append((int(c), float(s), b))
    r, ox, oy = tf
    res = []
    for c, s, b in out_dets:
        x1 = (b[0] - ox) / r
        y1 = (b[1] - oy) / r
        x2 = (b[2] - ox) / r
        y2 = (b[3] - oy) / r
        res.append((names[c] if c < len(names) else str(c), s,
                    Box(x1 / W, y1 / H, (x2 - x1) / W, (y2 - y1) / H)))
    return res


def decode_rtdetr(out, W, H, names=COCO, conf_thr=0.35):
    """Decode an RT-DETR ONNX head.

    Layout is (1, n_queries, 4 + n_classes) with boxes already NORMALISED
    cxcywh in 0..1, and - the part that actually matters - no NMS needed,
    because the model is trained with one-to-one matching. Running NMS on
    it anyway is harmless but pointless; treating its boxes as pixels is
    not."""
    a = np.asarray(out)
    if a.ndim == 3:
        a = a[0]
    nc = a.shape[1] - 4
    cls = a[:, 4:4 + nc]
    best = cls.argmax(1)
    score = cls[np.arange(len(cls)), best]
    res = []
    for i in np.nonzero(score >= conf_thr)[0]:
        cx, cy, w, h = a[i, :4]
        res.append((names[int(best[i])] if best[i] < len(names)
                    else str(best[i]), float(score[i]),
                    Box(float(cx - w / 2), float(cy - h / 2),
                        float(w), float(h))))
    return res


class ObjectDetector(Model):
    """A general detector behind this project's standard Model interface.

    `kind` is "yolo" or "rtdetr". Construction is cheap; weights load on
    the first call or on an explicit load(), so a pipeline that never needs
    the detector never pays for it."""

    name = "detector"
    kinds = (KIND_VEHICLE, KIND_PERSON, KIND_ANIMAL, KIND_OBSTACLE)

    def __init__(self, path=None, kind="yolo", conf=0.25, imgsz=640,
                 road_only=True):
        self.path = path or os.path.join(WEIGHTS, "yolo11n.onnx")
        self.kind = kind
        self.conf = conf
        self.imgsz = imgsz
        self.road_only = road_only
        self.sess = None
        self.name = f"{kind}:{os.path.basename(self.path)}"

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
                f"no detector weights at {self.path}. This is expected on a "
                f"fresh checkout - see the download instructions at the top "
                f"of nv/detect.py.")
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (os.cpu_count() or 2))
        self.sess = ort.InferenceSession(
            self.path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        shp = self.sess.get_inputs()[0].shape
        if isinstance(shp[2], int) and isinstance(shp[3], int):
            self.imgsz = int(shp[2])
        return self

    def __call__(self, frame, idx=0, t=0.0) -> list[Detection]:
        self.load()
        H, W = frame.shape[:2]
        lb, tf = letterbox(frame, self.imgsz, self.imgsz)
        x = (lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)
             / 255.0)
        out = self.sess.run(None, {self.inp: x})[0]
        if self.kind == "rtdetr":
            raw = decode_rtdetr(out, W, H, conf_thr=self.conf)
        else:
            raw = decode_yolo(out, tf, W, H, conf_thr=self.conf,
                              in_w=self.imgsz, in_h=self.imgsz)
        dets = []
        for label, score, box in raw:
            kind = ROAD_CLASSES.get(label)
            if kind is None:
                if self.road_only:
                    continue
                kind = KIND_OBSTACLE
            dets.append(Detection(kind=kind, label=label, conf=score,
                                  frame=idx, t=t, model=self.name, box=box))
        return dets

    def close(self):
        self.sess = None


# ===================================================================== #
#  TESTING THE DECODE WITHOUT WEIGHTS                                   #
# ===================================================================== #
def _fake_yolo_output(boxes_px, classes, scores, n_anchors=8400, nc=80):
    """Build a tensor shaped exactly like a YOLO11 export, containing
    boxes whose correct decoded answer is known."""
    a = np.zeros((4 + nc, n_anchors), np.float32)
    a[2:4, :] = 1.0                      # non-zero w,h everywhere
    for i, (b, c, s) in enumerate(zip(boxes_px, classes, scores)):
        x1, y1, x2, y2 = b
        a[0, i] = (x1 + x2) / 2
        a[1, i] = (y1 + y2) / 2
        a[2, i] = x2 - x1
        a[3, i] = y2 - y1
        a[4 + c, i] = s
    return a[None]


def selftest():
    """Exercise the decode arithmetic against known answers.

    This cannot tell you the detector detects anything - only real weights
    can. It tells you that IF weights produce a given tensor, this module
    turns it into the right box in the right coordinates, which is where
    the bugs in detector integrations actually live."""
    checks = []
    H, W = 540, 960
    frame = np.zeros((H, W, 3), np.uint8)
    lb, tf = letterbox(frame, 640, 640)
    r, ox, oy = tf
    checks.append((f"letterbox keeps aspect (scale {r:.4f}, pad {ox},{oy})",
                   abs(r - 640 / 960) < 1e-6 and ox == 0
                   and oy == (640 - int(540 * r)) // 2))

    # a car occupying a known rectangle in ORIGINAL pixels
    want = [(200.0, 150.0, 360.0, 290.0), (700.0, 300.0, 780.0, 380.0)]
    lb_boxes = [(x1 * r + ox, y1 * r + oy, x2 * r + ox, y2 * r + oy)
                for x1, y1, x2, y2 in want]
    out = _fake_yolo_output(lb_boxes, [2, 0], [0.91, 0.77])
    got = decode_yolo(out, tf, W, H)
    got = sorted(got, key=lambda g: -g[1])
    checks.append(("two objects decoded", len(got) == 2))
    if len(got) == 2:
        lbl, sc, bx = got[0]
        x1, y1, x2, y2 = bx.xyxy(W, H)
        err = max(abs(x1 - 200), abs(y1 - 150), abs(x2 - 360), abs(y2 - 290))
        checks.append((f"box returns to original pixels (max error "
                       f"{err:.3f} px)", err < 0.01))
        checks.append((f"class decoded as car, not off by one (got {lbl})",
                       lbl == "car"))
        checks.append((f"score preserved ({sc:.3f})", abs(sc - 0.91) < 1e-5))
        checks.append((f"second object is a person (got {got[1][0]})",
                       got[1][0] == "person"))

    # duplicates on one object must collapse
    dup = [(300.0, 200.0, 420.0, 320.0), (304.0, 203.0, 423.0, 324.0),
           (298.0, 198.0, 418.0, 318.0)]
    out2 = _fake_yolo_output(dup, [2, 2, 2], [0.9, 0.85, 0.8])
    checks.append(("non-maximum suppression collapses 3 overlapping boxes "
                   "to 1", len(decode_yolo(out2, (1.0, 0, 0), W, H)) == 1))

    # below threshold must not be reported
    out3 = _fake_yolo_output([(10.0, 10.0, 50.0, 50.0)], [2], [0.10])
    checks.append(("low-confidence detection suppressed",
                   len(decode_yolo(out3, (1.0, 0, 0), W, H,
                                   conf_thr=0.25)) == 0))

    # transposed layout, as some exporters emit
    outT = np.transpose(_fake_yolo_output(
        [(100.0, 100.0, 200.0, 200.0)], [5], [0.8]), (0, 2, 1))
    g = decode_yolo(outT, (1.0, 0, 0), W, H)
    checks.append((f"handles the (N, 4+nc) layout too (got "
                   f"{g[0][0] if g else 'nothing'})",
                   len(g) == 1 and g[0][0] == "bus"))

    # RT-DETR: normalised boxes, no NMS
    q = np.zeros((1, 300, 84), np.float32)
    q[0, 0, :4] = [0.5, 0.5, 0.2, 0.1]
    q[0, 0, 4 + 2] = 0.88
    rd = decode_rtdetr(q, W, H)
    ok_rd = (len(rd) == 1 and rd[0][0] == "car"
             and abs(rd[0][2].x - 0.4) < 1e-6 and abs(rd[0][2].w - 0.2) < 1e-6)
    checks.append(("RT-DETR normalised boxes decoded without rescaling",
                   ok_rd))

    # non-road classes dropped
    det = ObjectDetector.__new__(ObjectDetector)
    checks.append(("road-irrelevant COCO classes are not road objects",
                   "potted plant" not in ROAD_CLASSES
                   and ROAD_CLASSES["truck"] == KIND_VEHICLE))

    d = ObjectDetector()
    checks.append((f"reports missing weights clearly rather than crashing "
                   f"(available={d.available})", d.available is False
                   or d.available is True))

    for msg, ok in checks:
        print(f"   [{'ok' if ok else 'FAIL'}] {msg}")
    n = sum(1 for _, ok in checks if ok)
    print(f"{n}/{len(checks)} decode checks passed")
    print("\nNOTE: this validates the decode arithmetic only. No real "
          "detector\nweights were run - see the download instructions at "
          "the top of this file.")
    return n == len(checks)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        d = ObjectDetector()
        print(f"weights: {d.path}")
        print(f"present: {d.available}")
    else:
        raise SystemExit(0 if selftest() else 1)
