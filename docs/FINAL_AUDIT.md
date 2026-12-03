# NeoVision — final integration audit

2026-12-03. Every number below was produced by a command in this
repository, on this machine, during this session.

---

## The headline: four real integration faults, found and fixed

The previous reports said these modules existed. They did. They were
importable, individually tested, and **three of them were never called by
the fused pipeline.** Every unit test passed the entire time.

### Fault 1 — LightNet was disconnected, and an event was therefore dead

`nv/scene.py` declared `self._light` and never loaded it. Traffic lights
got a bounding box from SpotNet and **no state**. The
`traffic_light_changed` event read `sf.traffic_lights[0].label`, which was
SpotNet's constant class name — so that event **could never fire, for any
footage.**

Fixed. LightNet now runs at ~25 ms/frame and produces real states; a
6-second clip yields `green`, `red` and `red_arrow`, and lights are
tracked as `red#13`.

### Fault 2 — ego-motion was disconnected

`analyze.py` used it; `scene.py` did not. So "is the vehicle turning or
stopping" was unavailable in the fused output. Now connected at ~13 ms,
with yaw measured in **74 of 76 frames**.

### Fault 3 — DigitNet was disconnected

A speed-limit sign's *number* was never read in the fused pipeline. Now
connected; signs become `speed_limit_40` with a confidence, or carry
`"a speed-limit sign whose number could not be read"`.

### Fault 4 — ego-motion produced a fabricated event

`EgoMotion.step()` returns a **dict**, and the new code unpacked it as a
pair — which silently iterated its *keys*. Every yaw was garbage, and the
series produced a confident `ego_stopped, degrees=0.0` over the whole
clip, from no data at all. Exactly the class of output this audit exists
to catch.

Fixed, and guarded: if fewer than half the frames give a measurable yaw,
no ego event is emitted and the reason is recorded in `event_notes`.

### Two more found while testing

**The segmentation tier had no fallback.** Enabling SegFormer suppressed
SegNet by checking only the *enabled flag*. With SegFormer's weights
absent — which is the current state — the pipeline ran **no segmentation
at all**, silently. The check now tests availability, so SegNet remains
the active tier until SegFormer can actually run.

**YOLO would have double-counted lights and stop signs.** COCO contains
`traffic light` and `stop sign`, and this project has specialised
detectors for both. The fused output now suppresses the YOLO version
where the specialised model is running — it produces a state or a sign
class, which a box alone does not — and records how many were suppressed.

---

## Test results — Part 13, honestly

**Module tests** (all run, all pass):

| module | result |
|---|---|
| `nv.schema` | 7/7 |
| `nv.taxonomy` | **23/23** |
| `nv.semantic` | 12/12 |
| `nv.depth` | 13/13 |
| `nv.detect` | 12/12 (decode only — no weights) |
| `nv.track` | PASS — 0.25 ID switches/object |
| `nv.control` | PASS |
| `nv.rules` | PASS |
| `nv.roi` | **9/9 (new)** |
| `nv.video` | **15/15 (new)** |

**Pipeline and regression:**

| test | result |
|---|---|
| `nv.scene selftest` (integration) | **17/17, 1 NOT TESTED** |
| `nv.selftest` (end-to-end regression) | 12/12 |
| broken imports across all 39 modules | **0** |
| `tools/validate_onnx.py weights/` | 4 models loaded, timed |

The one **NOT TESTED**: event-basis labelling, because the `low` profile
at stride 4 does not gather the 6 observations an event requires in a
short clip. It is not marked passed.

`nv/roi.py` and `nv/video.py` had **no self-test at all** before this
session — their behaviour could not be verified by anyone but the author.
They do now, and writing them exposed a module-ordering bug in `roi.py`
where the `__main__` block preceded the function it called.

**Profiles, measured:**

| profile | fps | frames from 2 s | note |
|---|---|---|---|
| low | 5.36 | 13 (stride 4) | SegNet, 1 scale, no ego |
| balanced | 4.91 | 26 (stride 2) | + SegFormer/MiDaS when present |
| quality | 1.17 | 51 (stride 1) | + tiled sign detection |

---

## Part 5 integration audit — verified by test, not by inspection

`nv.scene selftest` asserts each of these and fails if any regresses:

| requirement | status |
|---|---|
| SpotNet, SignNet, LightNet, DriveNet, SegNet, ego-motion connected | **verified — all six report a timing** |
| YOLO feeds detection and fusion | wired; **weights absent**, reported with a reason |
| SegFormer feeds the semantic representation | wired; **weights absent** |
| MiDaS feeds depth and fusion | wired; **weights absent** |
| SegNet remains available | **verified** — still segments when SegFormer is absent |
| tracking continues working | **verified** — 45 normalised boxes tracked |
| consistent coordinates and timestamps | **verified** — monotonic, all boxes in 0..1 |
| missing files give understandable errors | **verified** — names the path and the fix |
| models independently switchable | **verified** — per-model flags, console checkboxes |
| no fabricated detections or distances | **verified** — and Fault 4 above was exactly this |
| no duplicated computation | **fixed** — segmentation tiers, YOLO de-duplication |

---

## Part 7 — camera uncertainty is now exposed

The classifier returns a confidence. Below 0.6 the pipeline still runs
ego geometry, because it remains the best available answer, but every
result it produces is marked `"lane_geometry_status": "provisional"` and
the frame carries:

> `view classified as 'forward' at only 0.45 confidence (…); ego-vehicle
> geometry below is PROVISIONAL`

The summary carries `camera_view_confidence`, `camera_view_reason` and
`camera_view_certain`. A chase camera is verified to lose lane geometry
and keep signs, lights and segmentation.

**Camera pitch is measured, not preset** — from the focus of expansion
the view classifier already computes. Measured benefit: the ground-plane
range band at 10 m narrows from **73% to 38%**.

---

## Part 9 — one vocabulary, source labels kept

`nv/taxonomy.py`, 23/23. Unifies **COCO** (YOLO), **ADE20K group names**
(SegFormer), **GTSRB** (43/43 German classes) and this project's **72**
classes into one object vocabulary and one sign-meaning vocabulary.

Every mapping returns `source`, `source_label` and `confidence`
unchanged, so a bad mapping can be diagnosed rather than silently
absorbed. `unknown` is a real answer: an off-domain COCO class, an unseen
foreign sign and an unmapped GTSRB index all return `is_known: false`
with a note.

---

## What you must still do locally

Three ONNX exports. Nothing else blocks.

```cmd
pip install ultralytics transformers onnx timm
python tools\export_onnx.py --all
python tools\validate_onnx.py onnx_out
copy onnx_out\*.onnx weights\
```

The exporter now **verifies each file rather than trusting that the
function returned**: it checks the file exists, is a plausible size for
that model, and actually loads and runs in onnxruntime. Tested against
real models and against 5 MB of junk renamed `yolo11n.onnx` — which it
rejects, because it loads the graph rather than looking at the filename.
A failed export exits non-zero and writes no placeholder.

---

## A. Implemented and tested
LightNet/DigitNet/ego-motion connection · false-event guard · segmentation
tier fallback · YOLO de-duplication · export verification · unified object
vocabulary · camera-uncertainty exposure · `roi` and `video` self-tests ·
`scene` integration test · observed-vs-inferred event basis.

## B. Implemented, not validated against real weights
YOLO11n, SegFormer B0 and MiDaS adapters. Decode, preprocessing and class
mapping are tested; **the three networks have never been executed.**
Nothing here is evidence that any of them performs well.

## C. Not implemented
FOV estimated from footage (pitch is; FOV is still a preset) · adaptive
tiling · INT8 quantisation · detector frame-skipping · congestion and
merging events · lane counting.

## D. Blocked
| item | blocker |
|---|---|
| Running the three pretrained models | ONNX export needs your machine |
| Sign classification accuracy, confusion matrix, calibration | **no fine-grained sign labels exist** — IDD has one sign class |
| GTA V, BeamNG, Assetto, night, rain benchmarks | **NOT TESTED** — no footage |
| SegNet validated on real roads | needs BDD100K's 10k split |

## E. Next, in order
1. Export the three ONNX files and re-run `nv.scene selftest` — the
   connectivity assertions will then cover all nine models.
2. Hand-label ~300 detected sign crops. Classification accuracy cannot be
   measured at all without them, and the classifier is the dominant loss.
3. Twenty clips per benchmark domain.
4. Adaptive tiling, then INT8 — both attack the 811 ms that dominates the
   quality profile.

## Files changed this session
`nv/scene.py` (three models connected, de-duplication, tier fallback,
camera uncertainty, unified vocabulary, integration selftest),
`nv/config.py` (tier flag, profiles rewritten to the LOW/BALANCED/QUALITY
spec), `nv/taxonomy.py` (object vocabulary across four sources),
`nv/roi.py` (selftest, ordering fix), `nv/video.py` (selftest),
`tools/export_onnx.py` (per-file verification, non-zero exit),
`docs/FINAL_AUDIT.md` (new).

Nothing was deleted. No model was replaced. `nv.selftest` 12/12.
