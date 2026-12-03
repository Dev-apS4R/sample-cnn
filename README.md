# NeoVision — dash-cam sign, signal and manoeuvre reader

Part of **Neo DriveSim**. Feed it a video from a car's dash cam and it
reads the road signs, reads the traffic lights, works out when the car
turned, braked and stopped, and then judges whether the driver obeyed
what it saw — with the evidence attached to every judgement.

It runs offline, on a CPU, with numpy and OpenCV. Nothing is downloaded at
run time.

```
Launch NeoVision Console.bat      the app: drop a video in, press Analyse
python -m nv.analyze drive.mp4    the same thing from a command line
```

## Two models

| | what it does | where it is documented |
|---|---|---|
| **A — driving** | lane keeping and parking from a forward camera | [`MODEL_A.md`](MODEL_A.md) |
| **B — identifier** | reads signs, traffic lights and manoeuvres from any footage | [`MODEL_CARD.md`](MODEL_CARD.md) |

Model A does **not** predict steering from pixels. It reads road geometry —
how far the car is from the lane centre, how far its nose is off, how
sharply the road bends ahead — and a Stanley controller turns that into
steering. Closed-loop, steering itself on a generated track, it completes
**6/6 laps of about a kilometre** with a mean offset of 0.09–0.15 m.
Parking is honest-but-not-good-enough at 1.35 m median error; the reasons
are measured and written down.

```
python -m nv.autodrive loop       watch it drive, pass or fail
python -m nv.autodrive park       watch it park
python -m nv.control              controller self-test, geometry only
```

---

## The one thing still to do

Finding real signs works now. **Naming** them on real footage does not yet,
and the reason is measured rather than guessed.

Put 900 crops of real Indian signs through the classifier and it half
recognises them: the is-this-a-sign head says yes on 58% of them (median
0.885 — it mostly knows something is there), but the class confidence has a
median of **0.358** against an operating threshold of 0.62. It knows a sign
is present and will not commit to which one. That is the exact signature of
a classifier trained on procedurally generated backgrounds meeting real
ones, and only 9% of real signs survive all the gates.

### What was tried, and what it cost

The obvious fix is to put real backgrounds behind the generated signs. A
128,700-crop set was rebuilt with real imagery behind 70% of the signs and
7,920 real unlabelled sign crops mixed in, and the classifier retrained on
it. **It came out worse**, measured on identical real frames:

| | old (13 epochs) | retrained (5 epochs) |
|---|---|---|
| signs found (detector + colour) | 0.4783 | 0.4783 |
| **signs read end to end** | **0.0755** | 0.0275 |

The retrain was given five epochs because an epoch is eight minutes on two
cores. Five was not enough — top-1 was still climbing steeply when the
schedule ended (0.127 → 0.342 → 0.561 → 0.638 → 0.654). The old weights
are the ones shipped; the 5-epoch model is kept in `weights_5ep/` so the
comparison can be repeated. The dataset is the right idea and is built and
cached; it needs roughly three times the training budget, not a different
design.

Two other things were tried and did not work, recorded so they are not
tried again:

- **GTSRB teacher for pseudo-labels.** A pretrained German-sign classifier
  was used to label real Indian crops. It agreed with this project's model
  on 61 of 5,013 crops (1.2%), and it is direction-blind — it gives the
  same answer for a sign and its mirror image in 93% of cases, because the
  notebook it came from trained with random horizontal flips. Dropped.
- **Ego-motion debiasing of parking range** (Model A). See `MODEL_A.md`.

The fix is built and the data is cached — it just needs the compute:

```
python -m nv.realdata prep        once, if data/real.npz is missing (~5 min)
python -m nv.dataset signs 1100   rebuild with real backgrounds  (~20 min)
python -m nv.train signs 13       retrain the classifier        (~100 min)
python -m nv.evalclasses && python -m nv.benchreal
```

`nv/scenegen.py` already composites the synthetic sign faces onto real
Indian road backgrounds (70% of samples), draws 55% of its negatives from
what the proposal stage actually returns on real roads, renders 28% of
samples in a game-engine style, and uses the Seawoods textures directly.
None of that is in the shipped weights yet, because the run was stopped
before it.

Until then: the detector localises real signs well, so the sensible
interim reading of a real-footage result is the **sign and light tracks**,
treating the class label as a suggestion. On game footage — GTA V, BeamNG,
racing games — the classifier was always on firmer ground, because game
renders are clean and saturated and much closer to what it trained on.

---

## Measured

On held-out **synthetic** data (see `MODEL_CARD.md` for the full tables and
for why these are not a prediction of real-road accuracy).

| | |
|---|---|
| accuracy of what it **reports** | **0.945** — and **0.958** on the classes a judgement depends on |
| share of crops it reports at all | 0.568 — it stays silent on the rest rather than guessing |
| top-1 if forced to answer every crop | 0.715 |
| junk reported as a road sign | 0.00015 at confidence 0.7 |
| speed-limit value read exactly | 0.945, rising to 0.993 on the 89% it is confident about |
| traffic-light colour | 0.987; red read as green or green as red: 0.00050 |
| things that are not lights called lights | 0.0031 |

The two columns that matter are the first two together. The detector refuses
about a third of candidate crops — the small, blurred, half-occluded ones —
and on what is left it is right 95 times in 100. Raising coverage by lowering
the threshold costs precision, and on a system that accuses people of running
red lights, precision is the one to keep.

End to end, on a scripted drive with a known answer sheet
(`python -m nv.selftest`): all 10 planted sign classes read, all 3 turns found
with the right direction, the stop and the red-to-green change detected, and
exactly one violation reported — the one that was planted — with no false
accusations.

---

## How a sign gets found

Two proposal stages run together, and the reason is measured rather than
architectural taste.

**Colour segmentation** (`nv/propose.py`) finds plates by opponent-colour
ratios. On game-engine footage — clean, saturated, high contrast, no sensor
noise — it is excellent and costs almost nothing. On real photographs of
Indian roads it finds **39%** of labelled signs, and its *ceiling* — every
blob it can produce at any threshold, before any filter — is **0.70 to
0.75**. A quarter of real signs are unreachable by colour thresholding:
faded red gone pink, backlit plates darker than the sky, blue discs against
a blue sky. That is a property of the method.

**A learned detector** (`nv/spotnet.py`) covers what colour cannot. It is a
centre-heatmap detector in the CenterNet style — 81k parameters, 640×360
input, stride 4, two channels (sign, light) — trained on 7,937 real Indian
road frames with human-drawn sign boxes, plus 1,028 CARLA game-engine
frames for the traffic-light channel.

The union of the two is what runs. Each candidate crop then goes to the
classifier for its 72-way label. See `MODEL_CARD.md` for the measured
contribution of each stage and `DATA_SOURCES.md` for where the training
imagery came from and what it obliges.

A detail that cost a third of a training run: the detector is the **only**
place in this project where horizontal flip is allowed as augmentation. It
answers "is there a sign here", so a mirrored sign is still a sign. For the
classifier a mirrored "turn left" is a picture of "turn right" with the
wrong label — which is a label error, not an augmentation, and the quietest
way there is to poison a traffic-sign model.

## What it reads

**72 sign classes**, each one a *meaning* rather than a national design, so
the same class covers all three standards it knows:

| | India (IRC / MoRTH) | Europe (Vienna) | USA (MUTCD) |
|---|---|---|---|
| `stop` | red octagon | red octagon | red octagon |
| `give_way` | inverted triangle | inverted triangle | YIELD |
| `speed_limit` | number in a red ring | number in a red ring | SPEED LIMIT + number |
| `school_ahead` | red-bordered triangle | red-bordered triangle | yellow-green pentagon |

Which standard a sign *looks* like is reported separately, as its own
output. That is useful on its own, and a sign that reads as American on an
Indian road is a hint that the reading is wrong.

Speed limits are one class, not one class per value. The **number** is read
by a separate three-digit reader, so it can return a limit it was never
trained on — which matters, because India posts 15, 25 and 65, Europe posts
130, and no fixed list covers them all.

**Traffic lights** — red, amber, green, red+amber, flashing amber, green
filter arrows, red arrows, and dark heads. Countdown timers and yellow
backing boards are handled because Indian junctions are full of them.

**Manoeuvres** — left and right turns with an angle, U-turns, roundabouts,
and every stop.

## What it judges

Each finding names the rule, the second it happened, the severity, the
evidence it rests on, and what should have been done instead.

- went through a red light
- did not stop at a STOP sign
- did not slow for a GIVE WAY
- made a turn a sign prohibited
- ignored a compulsory direction sign
- drove at a NO ENTRY
- crossed on amber *(flagged for review, not scored)*
- exceeded a posted limit *(only when speed is calibrated — see below)*
- wrong side, lane departure, lane change *(from the existing lane checker)*

It scores the same eight RTO practical elements the licence module already
uses and writes the same `practical_result.csv`, so a judged drive still
imports into `drivesim_rto.py` (option 14) exactly as before.

---

## Honest limits

**Speed is relative, not km/h.** One camera cannot recover metric speed
without a scale reference. So posted limits are read and reported, and
compliance is marked **not judged** rather than guessed. Give it one known
speed at one known moment — in the console's Settings, or
`--speed-kmh 40 --speed-at 12.5` — and every other speed scales from that.
A number invented here would turn every overspeed line into a fabrication.

**Turn angles rest on an assumed field of view**, unless the drive contains
enough ordinary junction turns for the self-calibration to work (it assumes
junctions are built square, and says so in the output when it fires). Set
`--hfov` if you know your camera.

**The model was trained on synthetic data.** No real annotated sign corpus
was reachable from the machine that built it, so every training image was
drawn from the standards and then degraded. The measured numbers in
`MODEL_CARD.md` are on held-out *synthetic* data and are **not** a
prediction of real-world accuracy. The way to find the real number is to
harvest a clip and count the mistakes by hand — and the way to fix it is
below.

**Amber judgement is deliberately not scored.** Whether crossing on amber
was right depends on how far away you were when it changed, which this
cannot measure.

---

## Making it better on real roads

This is the part worth doing, and it takes about twenty minutes of your
time per clip.

```
python -m nv.finetune harvest drive.mp4 --out realdata
```

Runs over a real video and files every candidate crop into a folder named
after what the model currently thinks it is — *unfiltered*, because the
ones it got wrong are the whole point.

Then open `realdata/`, drag any misfiled picture into the right class
folder, and put anything that is not a sign in `background/`. Delete
anything too blurred for you to judge.

```
python -m nv.finetune train realdata
```

Continues training from the current weights on the synthetic set plus your
corrections, oversampled, and writes new weights. The old ones are kept as
`signnet.prev.npz`.

Your corrections are worth far more than their count suggests: they are
precisely the cases the model gets wrong, so each one carries more signal
than a random sample.

---

## Layout

```
nv/palette.py     sign colours to standard, with the jitter ranges
nv/glyphs.py      the symbols, as vectors
nv/signgen.py     72 classes x 3 standards -> a sign face
nv/scenegen.py    face -> what a dash cam would actually record
nv/lightgen.py    synthetic traffic signal heads, and their negatives
nv/dataset.py     builds and caches the training sets
nv/model.py       the three networks (PyTorch, training only)
nv/train.py       fits them, measures them, exports numpy weights
nv/infer.py       runs them with numpy alone (ONNX if available)
nv/propose.py     colour-ratio sign candidates, and the union point
nv/spotnet.py     the learned sign/light detector (train, eval, run)
nv/realdata.py    the real and game-engine imagery, indexed and cached
nv/benchreal.py   the benchmark on real photographs
nv/lights.py      finds and tracks signal heads
nv/egomotion.py   yaw, speed and stops from optical flow
nv/rules.py       the judgements, with evidence
nv/analyze.py     video in, one JSON out
nv/finetune.py    harvest real crops, correct them, retrain
nv/drivegen.py    a synthetic drive with known answers, for testing
app/server.py     the local app (standard library only)
app/index.html    the console
weights/          trained weights (.npz for numpy, .onnx if present)
videos/           where the console looks for clips
```

## Training from scratch

Needs PyTorch; running does not.

```
python -m nv.dataset all 1200     build the training sets  (~20 min)
python -m nv.train signs 14       the sign network         (~80 min, 2 cores)
python -m nv.train digits 10      the speed-number reader
python -m nv.train lights 10      the signal-state reader
```

## Testing without footage

```
python -m nv.drivegen out/test_drive.mp4   a drive with a known answer sheet
python -m nv.drivegen out/game_drive.mp4 --game   the same drive, rendered
                                                  as a game, with a HUD
python -m nv.selftest                      run the whole pipeline against it
python -m nv.benchreal                     score it on real photographs
python -m nv.rules --selftest              the judgements, no video needed
```
