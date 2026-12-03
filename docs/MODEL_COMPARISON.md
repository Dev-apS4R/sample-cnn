# Model comparison

Written for a laptop with an **i5-6200U, 8 GB RAM, integrated graphics,
no CUDA**. That constraint removes most of the field before accuracy is
even discussed.

## What could not be measured here, and why

This sandbox refuses `pip install` and refuses checkpoint downloads. So
every row below marked *not run* is taken from the published literature
or from the model's own export shape, **not** from a measurement on this
machine. They are labelled so you can tell the difference at a glance.
Rows marked *measured* were timed here.

---

## General object detection

| model | params | licence | CPU speed | notes |
|---|---|---|---|---|
| **YOLO11n** | 2.6 M | **AGPL-3.0** | ~60–110 ms/frame at 640² on a 2-core CPU *(not run)* | best accuracy per parameter in this class; the licence is the catch |
| **YOLOv8n** | 3.2 M | AGPL-3.0 | similar *(not run)* | more exported examples in the wild |
| **RT-DETR-l** | 32 M | **Apache-2.0** | far too slow on this CPU *(not run)* | no NMS needed; permissive licence; wrong size for the target machine |
| **RT-DETR-r18** | 20 M | Apache-2.0 | still slow *(not run)* | |
| **MobileNet-SSD** | 3.5 M | Apache-2.0 | fast *(not run)* | noticeably weaker on small and distant objects |

**Recommendation: YOLO11n in ONNX, with the licence understood.**
AGPL-3.0 obliges you to publish source for anything you distribute *or
expose over a network* that uses it. For a school project that is fine.
If NeoVision is ever handed to someone else or put behind a web endpoint,
RT-DETR's Apache-2.0 licence matters more than its accuracy, and
MobileNet-SSD becomes the practical fallback.

Both decoders are implemented in `nv/detect.py` and their **arithmetic is
tested** (12/12 checks, box round-trip error 0.000 px) against tensors
built to the real export layouts. Only the weights are missing.

Two decode traps the tests cover, because they are where these
integrations usually break:
- YOLOv8/v11 have **no separate objectness channel** — the layout is
  `(1, 4 + n_classes, 8400)`. Code written for YOLOv5 expects an extra
  column and silently mis-reads every class.
- RT-DETR emits **normalised** cxcywh in 0..1 and needs **no NMS**.
  Rescaling its boxes by the input size produces boxes 640× too large.

---

## Road and lane understanding

| model | params | licence | verdict |
|---|---|---|---|
| **SegFormer-B0** | 3.7 M | NVIDIA source-available, non-commercial | strong, but heavy for this CPU and the licence is restrictive *(not run)* |
| **CLRNet** | ~20 M | Apache-2.0 | lane-line specialist; needs lane-labelled data to fine-tune *(not run)* |
| **YOLOP / YOLOPv2** | 7.9 M | MIT | detection + drivable area + lanes in one pass; the best fit if weights were reachable *(not run)* |
| **SegNet (this project)** | **34,579** | own work | **measured** — see `IMPLEMENTATION_REPORT.md` |

**DriveNet should be kept, not replaced.** It answers a different
question from a segmenter: a segmenter says *which pixels are road*, and
DriveNet says *how far the car is from the lane centre in metres* — which
is what a controller consumes. It closes the loop for 6/6 laps at
0.157 m cross-track error. Replacing it with a segmenter would mean
re-deriving geometry from a mask, which is strictly worse.

The two are complementary and both now run: DriveNet for geometry,
SegNet for free space.

---

## Depth

| model | licence | verdict |
|---|---|---|
| **Depth Anything V2 (small)** | Apache-2.0 | 24.8 M params; the obvious choice if downloadable *(not run)* |
| **MiDaS small** | MIT | lighter, older, weaker *(not run)* |
| **geometric ground-plane range** | own work | exact where its assumption holds |

The important distinction, which the brief rightly insists on: **Depth
Anything returns relative inverse depth, not metres.** Its output is
defined up to an unknown scale and shift, so turning it into a distance
requires calibration against something of known size. Advertising it as
"distance to the car ahead" without that step is wrong.

Where a camera's height and pitch are known, projecting a ground-plane
ray gives a **metric** range directly, with no learning and no scale
ambiguity — valid only for objects actually standing on the road
surface. For a driving log that covers most of what matters.

---

## Tracking

| method | needs weights | verdict |
|---|---|---|
| **SORT** | no | Kalman + IoU; loses identity through occlusion |
| **ByteTrack** | no | adds the low-confidence second round; **implemented and measured here** |
| **BoT-SORT** | yes (re-ID net) | adds appearance re-ID and camera-motion compensation; better through long occlusion |
| **DeepSORT** | yes (re-ID net) | older appearance model |

**ByteTrack was chosen because it is the strongest method that needs no
pretrained weights**, so unlike everything else on this page it could be
built and measured rather than described. Numbers in the implementation
report.

Its limit is honest and visible in those numbers: without an appearance
model, an object hidden for 2–3 seconds cannot be re-identified, and
identity switches rise from 0.25 to 0.72 per object. Closing that gap
means BoT-SORT, which means a downloadable re-ID checkpoint.
