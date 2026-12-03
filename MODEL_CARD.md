# NeoVision — model card

Generated 2026-12-02 11:29 UTC from the metrics the training run wrote. Every number below is measured on held-out **synthetic** data.

## The one thing to read first

These networks have never seen a real photograph. No annotated traffic-sign corpus was reachable from the machine that built them, so the training set was drawn from the IRC/MoRTH, Vienna and MUTCD standards in code and then degraded to imitate a dash cam.

That approach transfers better than it sounds — the objects are flat, rigid, high-contrast and from a closed vocabulary, which is the case synthetic training handles best — but **the figures below are not a prediction of accuracy on an Indian road.** They measure whether the network learned the thing it was shown. The real number is unknown until someone harvests a clip and counts the mistakes.

`python -m nv.finetune harvest drive.mp4` is the way to find out, and `python -m nv.finetune train realdata` is the way to fix it.

## Measured on real photographs

This section is the only one not measured on data the project generated itself. The frames are held-out images from the India Driving Dataset with human-drawn sign boxes, plus CARLA frames with traffic-light boxes for the game-engine case. The split is the one the detector trained against, by the same seed, so nothing scored here was trained on.

**Finding real Indian signs** (134 signs across 70 held-out frames, IoU 0.3):

| stage | recall | proposals per frame |
|---|---|---|
| colour segmentation alone | 0.410 | 63.3 |
| learned detector alone | 0.418 | 3.1 |
| **both, which is what runs** | **0.590** | 66.4 |
| ...and reported as a sign by the classifier | **0.082** | |

By how large the sign is in the frame:

| size | n | colour only | both |
|---|---|---|---|
| 12-20 px | 25 | 0.400 | **0.720** |
| 20-32 px | 34 | 0.588 | **0.676** |
| 32-56 px | 24 | 0.542 | **0.750** |
| 56+ px | 26 | 0.423 | **0.577** |
| <12 px | 25 | 0.040 | **0.200** |

**Finding traffic lights in game-engine frames** (200 lights):

- colour-and-housing search alone: 0.025
- learned detector alone: 0.790
- both: **0.790**

The detector on its own validation split: recall 0.3282, precision 0.2934 at threshold 0.3.

### Why there are two proposal stages

Colour segmentation was measured at 0.39 recall on real signs, with a hard ceiling of 0.70-0.75 for every blob it can produce at any threshold - a quarter of real Indian signs are simply not reachable by thresholding colour, because the red has faded to pink, or the plate is backlit, or a blue disc sits against a blue sky. That is a property of the method, not of its parameters.

It is kept anyway, because on game-engine footage - clean, saturated, high contrast, no sensor noise - it is excellent and costs almost nothing. The learned detector covers what it cannot. Running both is never worse than either.

## Sign network

- 72 reportable sign classes, 15 explicit negative classes, 88 labels in total
- 48×48 BGR input, ~164k parameters, depthwise-separable
- four heads: class, is-this-a-sign, which standard, and a 96-d embedding used for open-set rejection

| measure | value | what it means |
|---|---|---|
| top-1 on signs | **0.715** | right class, over every sign in the held-out set including ones only 15 px across |
| sign / not-sign | 0.995 | the binary head, at 0.5 |
| negatives kept quiet | 0.996 | junk NOT given a road-sign label |
| standard identified | 0.714 | India vs Europe vs US |
| open-set gate | keeps 0.95 of true signs | cosine-to-reference cut at 0.1213; it is a second opinion on crops the softmax already called a sign, so it is not a junk filter on its own |

**False alarms against recall.** The left column is the operating threshold; `fp` is the fraction of non-sign crops reported as a real sign. On real footage this column, not top-1, is what decides whether the output is usable.

| conf | recall | false alarms |
|---|---|---|
| 0.5 | 0.604 | 0.0006 |
| 0.6 | 0.557 | 0.0005 |
| 0.7 | 0.498 | 0.0002 |
| 0.8 | 0.427 | 0.0000 |
| 0.9 | 0.315 | 0.0000 |

**By apparent size.** A sign 20 px across and one 100 px across are different problems, and one average over both hides where the limit is.

| size in frame | n | top-1 |
|---|---|---|
| 0-24px | 2640 | 0.599 |
| 24-36px | 2238 | 0.716 |
| 36-56px | 2512 | 0.738 |
| 56-90px | 2630 | 0.760 |
| 90-999px | 2292 | 0.773 |

**Weakest classes**, with what each is usually mistaken for. These are where to spend real labelled data first.

| class | top-1 | usually read as | n |
|---|---|---|---|
| `two_way_traffic` | 0.37 | `school_ahead` | 171 |
| `rough_road` | 0.45 | `dangerous_dip` | 171 |
| `pedestrian_crossing` | 0.50 | `double_bend` | 171 |
| `slippery_road` | 0.50 | `pedestrian_subway` | 171 |
| `speed_breaker` | 0.50 | `rough_road` | 171 |
| `cross_road` | 0.54 | `t_junction` | 171 |
| `double_bend` | 0.54 | `hairpin_right` | 171 |
| `gap_in_median` | 0.54 | `narrow_road` | 171 |
| `side_road_right` | 0.54 | `merge_ahead` | 171 |
| `roundabout_ahead` | 0.55 | `priority_road` | 171 |
| `school_ahead` | 0.55 | `two_way_traffic` | 171 |
| `side_road_left` | 0.56 | `hairpin_left` | 171 |

### What it reports, versus what it could guess

The detector never reports a crop it is unsure of: a detection has to clear a confidence floor, the open-set novelty gate, and then persist across several frames. So top-1 over every crop and the accuracy of what is actually REPORTED are different numbers, and the second one is what a user experiences.

| | top-1 over all crops | accuracy of what it reports | share it reports |
|---|---|---|---|
| all sign classes | 0.721 | **0.945** | 0.568 |
| the classes the rules act on | 0.795 | **0.958** | 0.666 |

Per class, for the ones a judgement depends on. `reports` is the fraction of crops that clear the gate at all - a low number there means the sign has to be closer before it is called, not that it is called wrongly.

| class | n | top-1 | when reported | reports | usually confused with |
|---|---|---|---|---|---|
| `give_way` | 109 | 0.927 | **1.000** | 0.844 | `crossbuck` |
| `traffic_signal_ahead` | 115 | 0.687 | **1.000** | 0.496 | `hairpin_left` |
| `wrong_way` | 115 | 0.948 | **1.000** | 0.922 | `no_entry` |
| `end_speed_limit` | 114 | 0.851 | **0.987** | 0.658 | `crossbuck` |
| `railway_gated` | 121 | 0.694 | **0.984** | 0.521 | `barrier_ahead` |
| `keep_left` | 121 | 0.901 | **0.979** | 0.793 | `turn_left_ahead` |
| `one_way` | 105 | 0.905 | **0.977** | 0.829 | `nx_number_plate` |
| `stop` | 110 | 0.909 | **0.977** | 0.800 | `no_entry` |
| `no_right_turn` | 114 | 0.798 | **0.973** | 0.640 | `no_horn` |
| `school_ahead` | 108 | 0.602 | **0.971** | 0.324 | `gap_in_median` |
| `keep_right` | 106 | 0.896 | **0.966** | 0.840 | `cycle_track` |
| `turn_left_ahead` | 112 | 0.866 | **0.966** | 0.786 | `ahead_only` |
| `turn_right_ahead` | 108 | 0.880 | **0.964** | 0.778 | `ahead_or_right` |
| `ahead_or_left` | 111 | 0.856 | **0.963** | 0.739 | `turn_left_ahead` |
| `railway_ungated` | 103 | 0.748 | **0.951** | 0.592 | `cattle` |
| `ahead_or_right` | 101 | 0.832 | **0.949** | 0.782 | `cycle_track` |
| `pedestrian_crossing` | 111 | 0.532 | **0.949** | 0.351 | `double_bend` |
| `no_entry` | 112 | 0.812 | **0.941** | 0.759 | `stop` |
| `ahead_only` | 113 | 0.832 | **0.936** | 0.690 | `pedestrian_only` |
| `no_u_turn` | 117 | 0.821 | **0.933** | 0.769 | `no_right_turn` |
| `no_overtaking` | 96 | 0.750 | **0.926** | 0.562 | `width_limit` |
| `no_stopping` | 112 | 0.723 | **0.926** | 0.607 | `no_parking` |
| `speed_limit` | 102 | 0.667 | **0.907** | 0.422 | `weight_limit` |
| `no_left_turn` | 111 | 0.694 | **0.891** | 0.414 | `no_horn` |
| `no_parking` | 101 | 0.743 | **0.861** | 0.713 | `no_stopping` |

The weakest classes overall are advisory warning triangles, which differ only by the symbol inside an identical red triangle. At dash-cam distances that symbol is a few pixels across, and this is where real labelled footage would buy the most.

| class | n | top-1 | when reported | usually confused with |
|---|---|---|---|---|
| `rough_road` | 105 | 0.457 | 0.647 | `dangerous_dip` |
| `speed_breaker` | 114 | 0.544 | 0.763 | `rough_road` |
| `side_road_right` | 117 | 0.573 | 0.837 | `merge_ahead` |
| `weight_limit` | 107 | 0.654 | 0.837 | `speed_limit` |
| `double_bend` | 117 | 0.496 | 0.857 | `hairpin_right` |
| `gap_in_median` | 111 | 0.568 | 0.861 | `narrow_road` |
| `no_cycles` | 119 | 0.597 | 0.863 | `no_horn` |
| `dangerous_dip` | 106 | 0.632 | 0.872 | `rough_road` |
| `t_junction` | 110 | 0.518 | 0.872 | `cattle` |
| `side_road_left` | 112 | 0.518 | 0.878 | `cross_road` |

## Speed-number reader

Three independent digit slots (0–9 and blank) rather than a classifier over known speed values, so it can return a limit it was never trained on.

- exact value correct: **0.945**
- per-digit correct: 0.979
- at confidence ≥0.5: reads 95% of crops, 0.973 of those exactly right
- at confidence ≥0.7: reads 89% of crops, 0.993 of those exactly right
- at confidence ≥0.85: reads 83% of crops, 0.999 of those exactly right

## Traffic-light reader

11 states: `not_light`, `red`, `amber`, `green`, `red_amber`, `off`, `green_arrow_left`, `green_arrow_right`, `green_arrow_ahead`, `red_arrow`, `amber_flash`.

Candidates come from a lit-lamp search followed by a **housing test** — a signal lamp sits in a dark, desaturated box with unlit lenses above or below it, and a brake light does not. Brake lights, indicators, street lamps, round shop signs and wet-road reflections are all in the training set as explicit negatives.

- state correct: **0.893**
- colour family correct (what the rules act on): 0.987
- things that are not lights called lights: 0.0031
- **red read as green, or green as red: 0.00050** — the one error that would matter most, so it is measured on its own

## Known failure modes

- **Speed in km/h is not measured.** One camera, no scale. Posted limits are reported and compliance is marked *not judged* unless a calibration point is supplied.
- **Turn angles assume a field of view**, unless the clip has enough junction turns for the self-calibration to fire; it assumes junctions are square and says so in the output when it is used.
- **Amber is reported, not scored.** Whether crossing was correct depends on stopping distance, which is not measurable here.
- **Signs below roughly 20 px** are at the edge of what the proposal stage finds at all; see the by-size table.
- **Night footage** is covered in training, including the fact that a retroreflective sign gets brighter rather than darker, but it has not been validated on real night footage.
- **Only three standards.** A sign from outside India, Europe or the US will be forced onto the nearest class it knows, or rejected by the open-set gate.
- **Signs under about 12 px** in the frame are below what the detector resolves at 640x360 - see the by-size table. On 1080p footage that is a sign more than roughly 80 m away.
- **The real-world class accuracy is still unknown.** The India Driving Dataset labels *where* signs are, not *which* sign each one is, so it measures finding them and cannot measure naming them. Naming is still only measured on synthetic data.

## Reproducing

```
python -m nv.dataset all 1200
python -m nv.train signs 14
python -m nv.train digits 10
python -m nv.train lights 10
python -m nv.spotnet cache && python -m nv.spotnet train 14
python -m nv.evalclasses
python -m nv.benchreal
python -m nv.card
```
Seeds are fixed, so the same commands rebuild the same set and the same numbers.

## Retraining attempt, December 2026

A 128,700-crop dataset with real imagery behind 70% of generated signs was
built and the classifier retrained on it for five epochs. Measured on the
same 250 real frames and 437 labelled signs:

| | shipped weights | 5-epoch retrain |
|---|---|---|
| detector + colour recall | 0.4783 | 0.4783 |
| end-to-end reported | **0.0755** | 0.0275 |

The retrain is worse and was **not** promoted. Top-1 was still climbing
steeply when the one-cycle schedule ended (0.654 after five epochs against
0.715 for the shipped weights, on a harder validation set), so the budget
rather than the data is the likely cause. The shipped weights are
unchanged. The retrained model is kept in `weights_5ep/` and the dataset is
cached, so the experiment can be resumed with a longer schedule without
rebuilding anything.

Also fixed in this round: `export_onnx` defaulted to a hard-coded 48 px
input while crops had moved to 64 px. The export succeeded and the graph
then rejected every batch at run time. It now follows the dataset's crop
size.
