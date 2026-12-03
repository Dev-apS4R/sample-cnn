# NeoVision 2.2 — report

2026-12-03. Written against the code, with every number measured here.

## Verified project state first

All 2.1 claims check out against the working tree: `nv/roi.py`,
`nv/scene.py`, `nv/track.py`, `nv/video.py`, `nv/schema.py`,
`nv/segnet.py`, `nv/config.py` all present and passing their own tests.
`nv.selftest` is **12/12**. Nothing was overwritten with older code.

## What you uploaded, and what to do with it

| upload | verdict | why |
|---|---|---|
| `ByteTrack-main.zip` | **do not integrate** | `nv/track.py` is already ByteTrack, measured at 0.25 ID switches/object. A second tracker is pure duplication. |
| `yolo11n-seg.pt` | **drop** | Instance masks duplicate SegFormer's pixel classes at ~30–40% more compute. |
| `yolo11n.pt` | **integrate** — needs ONNX export | fills the object-detection gap |
| `model.safetensors` (SegFormer B0) | **integrate** — needs ONNX export | fills the semantic gap |
| `midas_v21_small_256.pt` | **integrate** — needs ONNX export | fills the depth gap |

Verified by reading the files: SegFormer B0 is **3.75 M parameters, 208
tensors, 150-class ADE20K head** (not Cityscapes — the config's id2label
is ADE20K's). MiDaS small is **21.4 M parameters, 482 tensors** —
counterintuitively almost 6× the larger of the two.

### What loads in this sandbox

| file | result |
|---|---|
| `midas_v21_small_256.pt` | **loads** — plain tensor dict, `weights_only=True`, no code execution |
| `model.safetensors` | **readable** — parsed with a direct reader; safetensors is a data format, not code |
| `yolo11n.pt`, `yolo11n-seg.pt` | **blocked** — pickled model objects requiring ultralytics |

The sandbox permits downloading data and forbids installing or executing
third-party code. That boundary was respected, not worked around.

---

## A. Implemented and tested

### A1 — ONNX export and validation tooling
`tools/export_onnx.py` exports all three models on your Windows machine.
`tools/validate_onnx.py` checks input/output shapes against what each
adapter expects, flags dynamic axes, detects NaN, and **measures latency
with warm-up**. Tested here against the four real ONNX models in
`weights/` — it correctly flagged all four as having a dynamic batch axis
and timed them (spotnet 11.7 ms, signnet 0.3 ms at 48²).

### A2 — SegFormer adapter — `nv/semantic.py`, **12/12**
ADE20K's 150 classes folded into NeoVision's own 11-group vocabulary
(drivable, sidewalk, vehicle, person, building, vegetation, sky,
boundary, sign_or_light, ground_other, other). Preprocessing taken
verbatim from the `preprocessor_config.json` you supplied — 512², ImageNet
mean/std — and verified to 0.00e+00 error. Decode verified against
synthetic logits with known answers.

**It does not replace SegNet.** SegNet is 34k parameters and 16 ms;
SegFormer is 3.75 M. They are tiers selected by profile.

### A3 — Depth and ground-plane geometry — `nv/depth.py`, **13/13**
The distinction the brief insists on is enforced in code:

- **MiDaS → relative inverse depth**, flagged `metric = False`, with
  *"not metres; scale and shift are unknown"* travelling with the value.
- **Ground plane → real metres**, from camera height, pitch and FOV.
  Verified to invert its own projection to 2.7e-15 relative error.

Two results worth reporting:

**Far range is reported as unbounded, not falsely precise.** The first
implementation discarded perturbations that put a point beyond the
horizon, which made distant estimates look *more* certain than near ones
— 10% band at 100 m against 73% at 10 m, exactly backwards. The upper
bound is now infinity where that is the truth.

**Pitch is measured, not assumed.** The focus of expansion that the view
classifier already computes sits on the horizon for a forward camera, so
`GroundPlane.from_foe()` reads pitch from the footage. Measured effect:
the 10 m uncertainty band narrows from **73% to 38%**, and one more
per-game preset disappears.

`calibrate_to_ground()` fits relative depth to metric range along the
road and **reports its r²**, so a bad fit is visible rather than silently
used — verified by feeding it noise, which it correctly marks unusable.

### A4 — International sign taxonomy — `nv/taxonomy.py`, **14/14**
All 72 project classes and all 43 GTSRB classes map into one 17-value
meaning vocabulary, keeping regional variants. **UNKNOWN is a real
answer**: unseen foreign signs, open-set rejections and unmapped GTSRB
indices all return `unknown` with `is_known: false` and a reason, instead
of the nearest Indian class.

### A5 — Fusion extended, measured on real video
Semantic classes, depth, ground-plane range and sign taxonomy are live in
`nv/scene.py`. Observed in the output: `"pitch_source": "pitch measured
from the flow focus"`, and every sign carrying a `taxonomy` block. Where
SegNet and SegFormer disagree about drivable area by more than 15 points,
both numbers are recorded with `"resolution": "none - both reported"`.

### A6 — Profiles, measured
| profile | fps | peak RSS | 60 s clip |
|---|---|---|---|
| low | 7.08 | 702 MB | ~53 s |
| balanced | 6.70 | 787 MB | ~1 min 52 s |
| quality | 1.19 | 890 MB | ~21 min |

### A7 — Console
Scene tab gains toggles for semantic, depth and ground-plane range, and
the live readout now shows each sign's taxonomy meaning, its metric range
where the ground plane applies, the top semantic classes, and an explicit
amber warning when depth is relative-only — including the calibration r²
and whether it is usable.

## B. Implemented but not fully tested

- **SegFormer and MiDaS adapters.** Class mapping, preprocessing and
  decode verified; **the networks have not been run**, because the ONNX
  exports do not exist yet. Nothing here should be read as evidence that
  either model performs well.
- **YOLO adapter** — 12/12 decode checks, still no weights executed.
- **ROI tiling beyond IDD.** The +16.9 points is measured on real Indian
  frames only.

## C. Not implemented

- FOV estimated from footage (pitch now is; FOV still a preset).
- Adaptive tiling, detector frame-skipping, INT8 quantisation.
- Sidewalk/boundary classes in SegNet itself — they arrive via SegFormer.
- Congestion, merging and junction-approach events.

## D. Blocked

| item | blocker |
|---|---|
| Running YOLO11, SegFormer, MiDaS | ONNX export needs your machine |
| Classification accuracy, confusion matrix, calibration | **no fine-grained sign labels exist** — IDD has one sign class |
| Six of nine benchmark domains | no footage |
| SegNet validated on real roads | needs BDD100K's 10k split |

## E. Recommended next, in order

1. **Export the three ONNX files** with `tools/export_onnx.py --all`,
   validate with `tools/validate_onnx.py onnx_out`, copy into `weights/`.
   Three capabilities light up with no code change.
2. **Hand-label ~300 detected sign crops.** This is the single highest-
   value thing available and it needs a person, not a GPU. Without it,
   classification accuracy cannot be measured at all, and the classifier
   is now the dominant loss.
3. **Twenty clips per benchmark domain.**
4. Adaptive tiling, then INT8 quantisation — both attack the 811 ms that
   dominates the quality profile.

## Files

**New:** `nv/semantic.py`, `nv/depth.py`, `nv/taxonomy.py`,
`tools/export_onnx.py`, `tools/validate_onnx.py`, plus
`docs/NEOVISION_22_REPORT.md`, `docs/CROSS_DOMAIN_BENCHMARK.md`,
`docs/SIGN_RECOGNITION_REPORT.md`, `docs/PERFORMANCE_REPORT.md`.

**Modified:** `nv/config.py` (Semantic and Depth sections, profiles),
`nv/scene.py` (new models, ground-plane range, taxonomy, FOE pitch),
`app/server.py` and `app/index.html` (toggles and readout).

**Preserved:** every model, checkpoint and entry point. `nv.selftest`
12/12.
