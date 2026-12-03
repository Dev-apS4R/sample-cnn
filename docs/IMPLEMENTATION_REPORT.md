# Implementation report

Two hours of autonomous work on NeoVision, 2026-12-03.

**The constraint that shaped everything:** this sandbox refuses
`pip install` and refuses checkpoint downloads, both blocked by the
environment's policy classifier. `pip install ultralytics` and fetching
`yolo11n.pt` from GitHub were attempted in the first two minutes and
denied. Available: `torch 2.15`, `onnxruntime 1.29`, `cv2 5.0`,
`numpy 2.5`, `scipy 1.18`, and nothing else.

That moved object detection and monocular depth from "build and measure"
to "wire up and document", and moved effort onto the things that could be
genuinely tested. The split below is deliberate and the brief asked for
it.

---

## 1. Implemented and tested

### 1.1 Standard record type — `nv/schema.py` · **7/7 checks**

One `Detection` record (kind, label, confidence, frame, timestamp, model
id, normalised box, track id) and a `Model` interface every model is
wrapped to. Replaces four incompatible facades found in the audit.
Boxes are normalised to the original frame so overlays line up at any
resolution and any analysis scale.

### 1.2 Universal video input — `nv/video.py`

| | before | after |
|---|---|---|
| portrait / rotated clips | analysed **sideways** | upright, verified **pixel-exact** (0.013 mean abs diff vs the known-good original) |
| timestamps | `index / nominal_fps` | real container timestamps |
| variable frame rate | undetected | detected — test clip flagged at **43% interval spread** |
| field of view | one hard-coded value | per-source, reported with its provenance |
| camera view | assumed forward | classified |

Rotation is **derived by experiment**, not read from metadata: ffmpeg's
legacy `rotate` tag and its display-matrix side data use opposite sign
conventions, so trusting either gets half of real files upside down. This
decodes frame zero through ffmpeg, which is the reference implementation,
and finds which of four rotations maps OpenCV's raw frame onto it. One
frame, no guessing. A fixture built with the wrong sign exposed this
during development.

**View classification: 4/4 fixtures correct** (forward, chase, static,
portrait). It reports *which model groups are meaningful* for the view —
lane geometry and ego-motion are nonsense from a chase camera, and the
system previously ran them anyway.

### 1.3 Multi-object tracking — `nv/track.py` · **PASS**

ByteTrack: constant-velocity Kalman filter per track, two-round
association, persistent IDs. Chosen because it is the strongest tracker
that needs no pretrained weights, so unlike everything else on the
detection side it could be measured.

Measured against sequences with known identities — jittered boxes, 12%
of detections dropped, 25% clutter, objects hidden to simulate occlusion:

| | realistic occlusion (0.2–0.8 s) | severe (2–3.6 s) |
|---|---|---|
| **identity switches per object** | **0.25** | 0.72 |
| id coverage | 99.3% | 98.3% |
| switches without the motion model | 430 total | 308 total |
| switches with it | **9 total** | 26 total |

A **48× reduction** in identity switches over IoU-only matching.

Three real bugs were found by this test and fixed: new tracks never had
their id written onto the detection (36 phantom switches); association by
IoU alone offers no gradient when a fast or briefly-hidden object has
zero overlap with its own prediction; and a confident detection landing
on an unmatched live track could mint a duplicate id.

A scoring bug was also fixed: greedy best-IoU matching let a chance
overlap by clutter steal a match for one frame and report two switches
where the tracker made no error. Scoring is now one-to-one per frame by
Hungarian assignment, as CLEAR-MOT requires. That correction alone moved
the measured result from 2.42 to 0.25 switches per object — the tracker
was always fine; the ruler was wrong.

### 1.4 Drivable area and lane segmentation — `nv/segnet.py`

New capability. **34,579 parameters**, 160×96 in, predicting at 80×48.

Trained on 12,000 scenes whose masks are **exact**: the mask is the same
polygon list the colour pass painted from, not an annotation that might
be wrong. Roadside objects and the lead vehicle are drawn *after* the
mask is taken and punched out of it, so a car standing on the road is not
labelled drivable.

Class share is 75.6% background / 22.6% drivable / **1.8% marking**, so
the loss is class-weighted. Unweighted, a model reaches ~98% pixel
accuracy by never predicting a marking at all — a number that looks like
success and describes a model that cannot see lane lines.

Measured on 1,200 held-out scenes:

| | IoU |
|---|---|
| background | 0.954 |
| **drivable area** | **0.837** |
| **lane marking** | **0.604** |
| **mean IoU** | **0.798** |
| pixel accuracy | 95.69% |

**Training was stopped at epoch 2 of 12**, not because it had converged -
it was still improving steeply (mIoU 0.699 → 0.798 between epochs one and
two) - but because the run was competing for the same two cores as the
verification suite and the budget was spent. The checkpoint saved is the
best of those two epochs. Expect materially better numbers from the full
schedule; the command is unchanged and the dataset is cached.

These numbers are on *generated* scenes. SegNet has not been measured
against real roads, because no segmentation-labelled real footage is in
this repository - BDD100K's 10k split is the recommended fix and is in
the roadmap.

### 1.5 Central configuration — `nv/config.py`

Replaces sixteen parameters on `analyse()` plus constants scattered
across five modules. Serialises with the result, so a run is
reproducible. Presets for GTA V, BeamNG, Assetto Corsa, Indian dashcam
and generic dashcam — mostly encoding field of view, which is not
cosmetic because every reported turn angle scales with it.

### 1.6 Benchmark harness — `nv/bench.py`

Nine categories. Reports per-stage latency, FPS and peak RSS, plus the
classified camera view per clip.

**It refuses to invent results.** Six of nine categories print PENDING
with the reason. It also refuses to score at all if a benchmark clip
shares a recording stem with a training clip, because two cuts of one
recording share nearly every frame.

Measured (2 cores, **while SegNet training was using both** — so these
are a pessimistic lower bound, not clean figures):

| stage | ms/frame | fps |
|---|---|---|
| DriveNet | 67–151 | 7–15 |
| SegNet | 68–315 | 3–15 |
| SpotNet @ 1 scale | 49–68 | 15–20 |
| peak RSS, all loaded | — | **755 MB** |

The spread within a row is contention, not input difficulty. 755 MB peak
matters more: it fits the 8 GB target machine with room, which was not
obvious beforehand.

---

## 2. Implemented but not fully tested

### 2.1 Object detection — `nv/detect.py` · **12/12 decode checks**

YOLO11/YOLOv8 and RT-DETR ONNX adapters, written against the real export
layouts, mapping COCO classes into this project's vocabulary.

The **decode arithmetic is tested** against tensors the module builds
itself, where the right answer is known exactly: letterbox inverse
(**box round-trip error 0.000 px**), cxcywh conversion, class argmax,
score preservation, NMS collapsing 3 overlapping boxes to 1, confidence
thresholding, both `(4+nc, N)` and `(N, 4+nc)` layouts, and RT-DETR's
normalised boxes.

**No real weights were run.** Every class name is plumbing that is ready,
not a capability demonstrated. Download instructions are at the top of
the file and in `INSTALLATION_AND_USAGE.md`.

Two traps the tests specifically cover, because they are where these
integrations usually break: YOLOv8/v11 have **no objectness channel**
(code written for v5 mis-reads every class), and RT-DETR emits
**normalised** boxes needing **no NMS** (rescaling makes them 640× too
large).

### 2.2 Camera view classification

4/4 on synthetic fixtures, but the chase fixture is a drawn rectangle on
a generated road. Real chase footage has textured road rushing past,
which makes the test *easier*; generated road is unrealistically flat,
which makes it *harder*. An edge-density gate was tried, measured
useless (car edge density 0.009 vs road 0.068 — backwards), and removed.
Needs real clips to be called validated.

---

## 3. Recommended but not implemented

- **Metric range from the ground plane.** With camera height and pitch
  known, a ray to where an object meets the road gives metres exactly —
  strictly better than monocular depth for "how far is the car ahead",
  and it would replace DriveNet's `free` output, which has 13.3 m error.
- **Appearance re-identification** (BoT-SORT) to close the severe-
  occlusion gap. Needs a downloadable re-ID checkpoint.
- **Higher-resolution detection on a vanishing-point crop**, to reach the
  230 sub-12-px signs currently invisible.
- **Camera FOV estimated from footage** rather than preset.

## 4. Blocked

| item | blocked by |
|---|---|
| YOLO11 / RT-DETR actually running | `pip install` and checkpoint downloads refused by the sandbox |
| Depth Anything | same |
| BoT-SORT re-ID | same |
| GTA V, BeamNG, Assetto, dashcam, night, rain/fog benchmarks | no footage in the repository |
| SegNet validated against real roads | needs BDD100K's 10k segmentation split |

---

## Files

**New:** `nv/schema.py`, `nv/config.py`, `nv/video.py`, `nv/track.py`,
`nv/detect.py`, `nv/segnet.py`, `nv/bench.py`, `docs/` (5 documents).

**Modified:** `nv/drivedata.py` (exact segmentation masks; roadside
objects punched out), `nv/model.py` (ONNX export followed a hard-coded
48 px input while crops had moved to 64 — exported clean, then rejected
every batch at run time), `nv/train.py` (per-epoch checkpointing; an
8-minute-per-epoch run previously saved nothing until the very end),
`nv/selftest.py` (three Model A geometry checks).

**Nothing was deleted.** No existing model was replaced. DriveNet was
kept deliberately — see `MODEL_COMPARISON.md`.

## Test results

```
nv.schema     7/7     nv.track      PASS (0.25 switches/object)
nv.detect    12/12    nv.control    PASS
nv.config    PASS     nv.selftest   12/12
```

## The honest summary

The system is meaningfully more general than it was: it will take
rotated, variable-rate, portrait and ultrawide footage, say what kind of
camera it is looking at, refuse to apply models that view cannot support,
track objects with persistent identity, and segment drivable space.

It still reads **7.6%** of real signs. That number did not move today and
nothing in this report should be read as implying otherwise. Moving it
needs real sign imagery and a training budget, both of which are
identified in the roadmap and neither of which is a research problem.
