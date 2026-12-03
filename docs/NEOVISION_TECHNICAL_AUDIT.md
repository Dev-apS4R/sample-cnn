# NeoVision — technical audit

Read from the code, not the README, on 2026-12-03. Line references are to
the tree as audited. ~11,000 lines across 31 modules.

---

## 1. What is actually there

### Model inventory

| model | file | what it does | input | params | where the weights are |
|---|---|---|---|---|---|
| **SpotNet** | `nv/spotnet.py` | anchor-free centre-heatmap sign detector | 640x360 | 81k | `weights/spotnet.{pt,onnx}` |
| **SignNet** | `nv/model.py`, trained in `nv/train.py` | 88-label sign classifier + signness + embedding | 48px crop | 164k | `weights/signnet.{npz,onnx,pt}` |
| **LightNet** | `nv/lights.py` | traffic-light state | 48px crop | ~40k | `weights/lightnet.*` |
| **DigitNet** | `nv/train.py` | speed-limit digits | 48px crop | ~30k | `weights/digitnet.*` |
| **DriveNet** | `nv/drivenet.py` | lane geometry + parking bay pose | 160x80 | 134k | `weights/drivenet.pt` |

Plus a non-learned colour proposal stage (`nv/propose.py`) and an
optical-flow ego-motion estimator (`nv/egomotion.py`).

### Measured performance, as recorded in the repo

| | value | source |
|---|---|---|
| SignNet top-1 (synthetic val) | 0.7153 | `weights/signnet_metrics.json` |
| signness accuracy | 0.9948 | same |
| **signs found on real frames** (colour ∪ detector) | **0.4783** | `weights/real_benchmark.json`, 250 frames / 437 signs |
| **signs read end-to-end on real frames** | **0.0755** | same |
| DriveNet cross-track error | 0.157 m | `MODEL_A.md` |
| DriveNet closed-loop | 6/6 laps | `MODEL_A.md` |
| parking | 1.35 m median | `MODEL_A.md` |

**The honest headline: the sign pipeline reads 7.6% of real signs.** Every
other number in this project is subordinate to that one. A synthetic
top-1 of 0.72 is not a capability; it is a statement about the synthetic
validation set.

---

## 2. Major bugs found

### B1 — Rotated and portrait video is analysed sideways *(FIXED in 2.0)*

`cv2.CAP_PROP_ORIENTATION_META` is never read. Grep for
`ORIENTATION|rotate|ROTAT` across `nv/` returns nothing relevant. Phone
footage carries a rotation flag in container metadata and OpenCV does not
apply it by default, so a portrait clip is fed to every model on its side.
Signs become horizontal, the horizon becomes vertical, and `egomotion`
reads yaw along the wrong axis.

### B2 — Timestamps assume constant frame rate *(FIXED in 2.0)*

`nv/analyze.py:221` computes `t = n / fps` from the nominal
`CAP_PROP_FPS`. Screen-recorded gameplay — OBS, ShadowPlay, the exact
sources this project targets — is routinely variable frame rate. Every
reported violation time drifts, and `nv/rules.py` correlates events in
*seconds*, so drift corrupts the judgements themselves, not just the
display.

### B3 — Fixed camera geometry *(PARTLY FIXED in 2.0: per-source presets; still not estimated from footage)*

`analyse(hfov=EM.DEFAULT_HFOV, ...)`. One horizontal field of view for
all input. GTA V's default is ~50°, a GoPro is ~120°, BeamNG is
configurable. `egomotion` converts pixel displacement to yaw using this
number, so turn angles are wrong by the ratio of the true to assumed FOV.

### B4 — `drive_side="left"` as a default *(FIXED in 2.0: per-preset)*

India-specific, applied silently to footage from anywhere.

---

## 3. Architectural limitations

### L1 — No general object detection at all *(STILL OPEN: adapter written and decode-tested, weights unobtainable in this sandbox)*

The system detects **signs and traffic lights only**. There is no
detection of cars, trucks, buses, motorcycles, bicycles, pedestrians,
animals, cones or barriers. For a "driving perception system" this is the
largest single gap. `nv/drivenet.py` has a `free` output (distance to the
nearest obstacle), measured at **13.3 m mean absolute error** — which is
not usable, and is the only obstacle awareness present.

### L2 — Four model facades, four different interfaces *(FIXED in 2.0: nv/schema.py; fused in 2.1 by nv/scene.py)*

```
SignModel.predict(crops)          -> dict of arrays
Spotter.__call__(bgr, thr, scales) -> boxes
LightReader  (own protocol)
Driver.__call__(bgr)              -> dict of floats
```

Nothing can be swapped without editing call sites. There is no record
type carrying class / confidence / box / frame / timestamp / model id, so
every consumer re-invents one.

### L3 — Preprocessing duplicated across 11 modules

`MEAN`/`STD` or `/255` normalisation appears in `drivegen`, `finetune`,
`drivenet`, `infer`, `glyphs`, `lightgen`, `scenegen`, `signgen`,
`teacher`, `spotnet`, `train`. Each resizes independently. A change to
colour handling has eleven edit sites and no single test.

### L4 — No central configuration *(FIXED in 2.0: nv/config.py; profiles added in 2.1)*

`analyse()` takes 16 parameters. Thresholds are module-level constants in
at least five files (`CONF_MIN`, `SIGNNESS_MIN`, `MIN_HITS`, `MAX_GAP`,
`MIN_TRACK_SCORE` in `analyze.py` alone, plus `HOUSING_MIN`, `MAX_HEADS`
in `lights.py`, `TURN_RATE_MIN` in `egomotion.py`). Reproducing a run
means reading five files.

### L5 — Tracking is sign-specific and has no motion model *(FIXED in 2.0: nv/track.py)*

`SignTracker` in `analyze.py` is IoU-plus-counter. No Kalman filter, no
velocity, no occlusion handling, no re-identification, and it only
understands signs. A vehicle crossing behind another vehicle gets a new
identity.

### L6 — Models load eagerly *(FIXED in 2.1: nv/scene.py loads lazily and skips what the camera view forbids)*

`analyse()` constructs `SignModel`, `LightReader` and `Spotter` before the
first frame regardless of what the run needs. On 8 GB that matters.

### L7 — Everything learned is trained on generated imagery

`scenegen` + `signgen` produce all sign training data. `drivedata`
produces all driving data. The one place real imagery enters is as
*backgrounds* (`REAL_BG_PROB = 0.70`). This is the direct cause of the
7.6% real-footage figure: the classifier has never seen a real sign's
texture, only a real sky behind a drawn sign.

---

## 4. Technical debt

- `nv/teacher.py` (189 lines) is a dead end — the GTSRB teacher it wraps
  is direction-blind (same answer for a sign and its mirror in 93% of
  cases) and its pseudo-labels agreed with this project's model on 1.2% of
  crops. Kept for the record, but it is not part of any path.
- `weights/signnet_ckpt.pt` and `weights_5ep/` are artefacts of an
  abandoned retrain. Documented in `MODEL_CARD.md`, harmless, but they are
  clutter in the weights directory.
- `export_onnx` had a hard-coded 48 px input while crops moved to 64 px —
  fixed during the last session, but the class of bug (a default that was
  right once) is likely elsewhere: `lightgen.CROP = 48` and
  `dataset.CROP = 64` disagree and nothing asserts they shouldn't.
- No test for the numpy/ONNX agreement beyond a one-off check; `nv/selftest.py`
  is end-to-end only.

---

## 5. Hardcoded assumptions that restrict input

| assumption | where | effect |
|---|---|---|
| no container rotation | everywhere | portrait footage sideways |
| constant frame rate | `analyze.py:221` | event times drift on VFR |
| one horizontal FOV | `analyze.py:157` | turn angles scale wrongly |
| forward-facing camera | implicit in `drivenet`, `egomotion` | chase-cam footage silently meaningless |
| left-hand traffic | `analyze.py:157` | wrong-side judgements abroad |
| detector runs at 640x360 | `spotnet` | **FIXED in 2.1** by native-resolution tiling (`nv/roi.py`): sub-12-px recall 0.043 -> 0.348 |

The last one is worth stating plainly: the by-size table in
`real_benchmark.json` shows **230 of 437 real signs are under 12 px** and
**none of them are detected**. Over half the ground truth is below the
system's resolution floor.

---

## 6. Most important improvements, ranked

1. **Real sign imagery in training.** The 7.6% figure will not move
   without it. Every other change is cosmetic by comparison.
2. **General object detection.** A pretrained YOLO11n or RT-DETR would
   add vehicles, pedestrians and cyclists in one step. Blocked here only
   by the sandbox's inability to download weights.
3. **Multi-scale or higher-resolution detection**, to reach the 230
   sub-12-px signs currently invisible.
4. **A real tracker with a motion model**, so detections become objects
   with persistence.
5. **Input normalisation** — rotation, VFR, FOV, view type — so arbitrary
   footage is handled rather than assumed.
6. **Standard interfaces and central config**, so 2–5 can be worked on
   without touching every call site.
7. Drivable-area segmentation, which the renderer can label exactly and
   for free.

## 6a. Status as of 2.1 (2026-12-03)

This audit was written against 2.0 and the markers above have been
updated against the current code. The headline number is unchanged:
**7.6% of real signs are read end to end**. Detection recall on the
held-out real split improved from 0.237 to 0.407 with native-resolution
tiling; the classifier stage has not improved, and is now clearly the
dominant bottleneck.

## 7. What this audit does not claim

Nothing here has been tested on Assetto Corsa, night, rain or fog
footage, because none is present in the repository. Claims about those
conditions would be fabrication. The generalisation evidence that does
exist is: the sign pipeline's 7.6% on real Indian frames, and DriveNet's
3/3 closed-loop laps under game-style rendering.
