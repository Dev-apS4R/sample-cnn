# Cross-domain benchmark

## What this is

`nv/bench.py` evaluates the same models across nine domains and
**reports PENDING rather than a number for any domain without footage**.
Adding a domain needs no code change: drop clips into `bench/<category>/`.

```
python -m nv.bench layout     what exists, what is missing
python -m nv.bench run        measure every category that has clips
```

## Current state — mostly untested, and that is the honest answer

| domain | clips | status |
|---|---|---|
| GTA V | 0 | **PENDING** |
| BeamNG | 0 | **PENDING** |
| Assetto Corsa | 0 | **PENDING** |
| Indian roads (IDD) | — | **measured via `nv.benchreal` / `nv.roi`** — 118 held-out signs |
| European roads | 0 | **PENDING** |
| International (BDD100K) | 0 | **PENDING** |
| Night | 0 | **PENDING** |
| Rain / fog | 0 | **PENDING** |
| Unusual camera angles | 2 | measured (chase, portrait) |
| Synthetic (own renderer) | 1 | measured |

**Six of nine domains have never been tested.** The generalisation claim
in this project is currently an argument, not a measurement. Twenty clips
per domain would change that, and nothing else will.

## What the measured domains show

### Real Indian roads
Detection recall **0.407** after tiling (0.237 before). End-to-end
~0.076, limited by the classifier, not the detector. See
`SIGN_RECOGNITION_REPORT.md`.

### Camera angles — the one generalisation result that is real
The view classifier was tested on four fixtures and got all four right:
forward, chase, static, and a rotated portrait clip. More importantly the
pipeline *acts* on the answer:

```
forward.mp4 -> models_run: drivenet, segnet, signnet, spotnet
chase.mp4   -> models_run: segnet, signnet, spotnet
               road: "not computed: ego-lane geometry is undefined
                      from a 'chase' camera"
```

That is the camera-independence requirement working: a chase camera keeps
object, sign and road-scene analysis and loses only the ego-vehicle
geometry that would have been meaningless.

### Synthetic
SegNet reaches 0.798 mIoU on generated scenes. **This number says nothing
about real roads** and is not evidence of generalisation; it is reported
separately from every real-footage number for that reason.

## Degradation between domains

Not measurable yet. Measuring it needs at least two domains with the same
kind of ground truth, and only one domain currently has any. Stating a
degradation figure now would be inventing it.

## Removing the per-game preset

The brief is right that per-game presets do not scale. Two changes reduce
the dependence:

1. **Field of view** is still a preset (`gta` 50°, `beamng` 75°,
   `dashcam` 110°), and still matters because every reported turn angle
   scales with it. Estimating it from footage — vanishing-point geometry
   over a straight stretch — is designed but not built.
2. **Camera pitch is now measured, not configured.** The focus of
   expansion computed by the view classifier sits on the horizon for a
   forward camera, which gives pitch directly. Measured benefit: the
   ground-plane range uncertainty at 10 m narrows from **73% to 38%**.
   The scene output records which was used (`"pitch measured from the
   flow focus"` vs `"pitch assumed level"`), so a reader can tell.

## What to upload to make this real

Per domain, roughly 20 clips of 30–60 s, from recordings not used
anywhere in training. The harness refuses to score if a benchmark clip
shares a recording stem with a training clip, because two cuts of one
recording share nearly every frame and scoring across them measures
memorisation.

Priority order: Indian dashcam (extends the one domain with labels), then
GTA V and BeamNG (your actual use case), then night and rain (the
conditions most likely to break things quietly).
