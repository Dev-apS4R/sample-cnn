# Sign recognition report

## Where the loss actually is

End-to-end real-footage performance is a product of two stages, and
confusing them wastes effort:

```
detection recall  0.407   x   classifier commits  ~0.19   =   ~0.076 end to end
```

In 2.1, native-resolution tiling moved detection from 0.237 to 0.407.
**The classifier is now unambiguously the dominant loss.** It finds signs
and will not say what they are.

| sign size | before tiling | after tiling |
|---|---:|---:|
| under 12 px | 0.043 | **0.348** |
| 12–20 px | 0.167 | 0.458 |
| 20–32 px | 0.286 | 0.429 |
| 32–56 px | 0.300 | 0.400 |
| 56 px and over | 0.391 | 0.391 |
| **overall** | **0.237** | **0.407** |

Measured on 118 real held-out ground-truth signs, same split and scoring
as `nv.benchreal`. Cost: 5.6× detector time, measured with warm-up.

## The measurement problem, stated plainly

**IDD annotates traffic signs as a single class.** There is no
fine-grained ground truth, so:

- `recall_*` numbers are real: a box either overlaps a labelled sign or
  it does not.
- `end_to_end_reported` counts signs that were **found and committed
  to** — *not* signs read correctly.

It follows that lowering the confidence threshold raises
`end_to_end_reported` while reporting more wrong answers. **That metric
must not be optimised against.** No classification accuracy, per-class
precision/recall, confusion matrix or calibration curve is reported here,
because computing one without labels would be fabrication.

### What would fix it

A manually verified evaluation subset. Concretely: run the detector over
~300 real frames, crop every detection, and hand-label the crops against
the 72-class list plus UNKNOWN. A few hundred labelled crops is an
evening's work and would unlock, for the first time in this project,
classification accuracy, a confusion matrix, per-class precision and
recall, unknown-rejection rate, and a calibration curve. The harness
exists; the labels do not. This is the single highest-value thing
available and it needs a human, not a GPU.

## What is known about the classifier without labels

From 2.0 measurements on real crops: signness median **0.885** (58.4%
clear the 0.55 gate) against class confidence median **0.358** (only
17.6% clear 0.62). The model knows a sign is present and will not commit
to which. That is the signature of a classifier trained on drawn signs
meeting photographed ones — not of a detector problem, and not of a
threshold that is merely set too high.

## International signs — implemented

`nv/taxonomy.py`, **14/14 checks passing**.

Two layers, because collapsing them loses information:

- **meaning** — what a driver must do. Shared worldwide.
- **variant** — the regional design that carried it.

Coverage: **all 72** project classes and **all 43** GTSRB classes map
into one 17-value meaning vocabulary. An Indian `stop` and GTSRB class 14
both resolve to `stop`; `give_way` and GTSRB 13 both to `give_way`.

The part that matters most: **UNKNOWN is a first-class answer.** A
Chinese height-restriction sign the model has never seen returns
`unknown` with `is_known: false` and the note *"not forced into a known
class"* — rather than the nearest Indian class at 0.3 confidence. Signs
rejected by the open-set gate, negative classes (`nx_*`) and unmapped
GTSRB indices all land there too.

This is live in the pipeline: every sign in the scene output carries a
`taxonomy` block.

## Approaches considered for the next gain

Ranked by expected value, not novelty:

1. **Real sign crops in training** (Mapillary Traffic Sign, ~10 GB,
   research licence; or crops from IDD boxes). Attacks the dominant loss
   directly.
2. **Adaptive tiling.** Fixed 12-tile grid is wasteful; previous-frame
   detections plus the vanishing point would concentrate tiles where
   signs appear. Most of the recall for a fraction of the 5.6×.
3. **Confidence calibration** — temperature scaling on a held-out set.
   Blocked on the labelled subset above; without labels you cannot tell
   under-confidence from being wrong.
4. **Super-resolution before classification.** Plausible for the 12–20 px
   band, but it cannot add information that is not in the pixels, and it
   adds a model. Lower priority than 1–3.
5. **Duplicate suppression across tiles** — already implemented (NMS in
   `nv/roi.py:merge`), and the unchanged 56+ row shows it is not
   discarding large detections.
