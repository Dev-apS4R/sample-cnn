# NeoVision 2.0 — roadmap

Ordered by how much each item moves the system's weakest number, not by
how interesting it is to build.

---

## The number everything else is measured against

**7.6% of real signs are read end to end.** Detection finds 47.8%, and
the classifier then declines to commit on most of what it finds. Until
this moves, extra capabilities broaden the system without deepening it.

A second number matters almost as much: **230 of 437 real signs in the
benchmark set are under 12 pixels, and the detector finds none of them.**
Over half the ground truth is below the system's resolution floor.

---

## Tier 1 — the things that actually matter

### 1.1 Real sign imagery in training *(largest single win)*

Every sign the classifier has seen was drawn by `signgen`. Real
backgrounds were added behind them and it was not enough: a five-epoch
retrain scored **0.0275** against the shipped **0.0755** and was rolled
back. The dataset was not wrong; the budget was — top-1 was still
climbing steeply when the schedule ended.

- Resume the cached 128,700-crop dataset with **15 epochs, not 5**
  (~2 hours on two cores, overnight on the target laptop).
- Crop real signs from IDD/Mapillary bounding boxes and train on the
  actual textures, not drawings on real skies.
- Target: 7.6% → 25%+.

### 1.2 Reach the sub-12-pixel signs

- Run the detector at 1280×720 rather than 640×360 on a region of
  interest around the vanishing point, instead of the whole frame.
- Tile the upper-centre third at native resolution.
- Target: recall in the `<12 px` bucket from 0.0 to anything above zero.

### 1.3 General object detection with real weights

`nv/detect.py` is written and its decode arithmetic tested; it needs
`yolo11n.onnx` dropped into `weights/`. One command on a networked
machine. This is the largest capability gain per unit of effort in the
whole document — and the only reason it is Tier 1 rather than done is the
sandbox.

---

## Tier 2 — making the system trustworthy

### 2.1 Calibrate the camera instead of assuming it

FOV is currently a preset guess. Every reported turn angle scales with
it. Estimating it from the footage — vanishing-point geometry over a
straight stretch, or lane-width convergence — removes a whole class of
silent error.

### 2.2 Metric range from the ground plane

With camera height and pitch known, a ray to where an object meets the
road gives **metres**, exactly, for anything standing on the surface. No
learning, no scale ambiguity. This is strictly better than monocular
depth for the specific question "how far is the car ahead", and it would
replace DriveNet's `free` output, which has 13.3 m mean error and should
not be relied on.

Monocular depth (Depth Anything) remains the right tool for *relative*
structure — but its output is defined up to unknown scale and shift, and
calling it a distance without calibration is wrong.

### 2.3 Appearance re-identification in the tracker

ByteTrack holds identity at **0.25 switches per object** through
occlusions up to 0.8 s and degrades to **0.72** at 2–3.6 s. Motion alone
cannot bridge that. A small re-ID embedding — BoT-SORT's approach — is
the fix, and needs a downloadable checkpoint.

### 2.4 Real footage in the benchmark

Six of nine categories are **PENDING** for lack of clips: GTA V, BeamNG,
Assetto Corsa, Indian dashcam, international dashcam, night, rain/fog.
The harness is built and refuses to invent numbers. Twenty clips per
category would convert the entire generalisation claim from argument to
evidence.

---

## Tier 3 — breadth

- **Junction and roundabout understanding.** SegNet knows drivable from
  not-drivable; it has no concept of a junction. Needs topology, not more
  pixels.
- **Multi-lane awareness.** Currently one lane, the ego lane.
- **Night and rain.** The augmentation exists in `scenegen`; what is
  missing is evidence it transfers, which is a benchmark problem (2.4).
- **Temporal scene summary.** Tracks exist; a timeline of "overtaken by a
  lorry at 0:42" does not.

---

## Datasets worth the disk, and what each is for

| dataset | size | licence | use here |
|---|---|---|---|
| **IDD** (subset) | ~20 GB full, **~2 GB** for a usable slice | research-use, IIIT-H agreement | already used for backgrounds; the right source for real **Indian sign crops** (1.1) |
| **Mapillary Traffic Sign** | ~10 GB | research-use, registration | the best sign-specific source; 300+ classes, worldwide — directly targets the weakest number |
| **BDD100K** | 1.8 TB full, **~5 GB** for the 10k-image segmentation split | BSD-3 | drivable area and lane labels for validating SegNet against reality |
| **Cityscapes** | ~11 GB | research-use, registration | high-quality segmentation; European only, so a generalisation test rather than training data |
| **KITTI** | ~12 GB | CC BY-NC-SA | calibrated stereo — the honest way to validate metric range (2.2) |
| **nuScenes** | ~300 GB | CC BY-NC-SA | too large for this machine; mini split (~4 GB) is enough for interface testing |
| **Waymo Open** | ~1 TB | Waymo licence, registration | not practical here |
| **CARLA** (this project's) | small | MIT | already integrated |

**Recommended, in order:** Mapillary sign crops (fixes 1.1), the BDD100K
10k segmentation split (validates SegNet), then the KITTI subset
(validates range). That is roughly 17 GB and addresses the three biggest
unknowns. Everything else can wait.

---

## What would make this a serious platform

Three things, in order:

1. **Real training imagery for signs.** Everything else is secondary to
   7.6%.
2. **Benchmark footage in all nine categories.** Generalisation is
   currently an argument, not a measurement — and the brief is right that
   arbitrary footage must not be claimed until tested.
3. **Pretrained detector weights.** One download converts a tested
   adapter into a capability.

None of the three is a research problem. All three are blocked on access,
not on ideas.
