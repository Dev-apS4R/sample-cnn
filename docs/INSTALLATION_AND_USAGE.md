# Installation and usage

## Requirements

Python 3.11+, and four packages:

```
pip install numpy opencv-python torch onnxruntime
pip install scipy          # optional: Hungarian matching in the tracker
```

`ffmpeg` and `ffprobe` on PATH are strongly recommended. Without them the
rotation of a phone-recorded clip is read from container metadata, whose
sign convention differs between writers; with them it is derived by
experiment and is always right.

No CUDA. Everything here runs on CPU by design — the target machine is an
i5-6200U with integrated graphics.

## Quick start

```
python -m nv.video probe  myclip.mp4      what the file actually is
python -m nv.video view   myclip.mp4      which way the camera points
python -m nv.analyze      myclip.mp4      signs, lights, manoeuvres -> JSON
"Launch NeoVision Console.bat"            the app: drop a clip in, press Analyse
```

## Windows, step by step

Open Command Prompt (press Start, type `cmd`, Enter). Then, one line at a
time:

```cmd
cd  C:\path\to\NeoVision

python -m pip install numpy opencv-python torch onnxruntime scipy

python -m nv.scene selftest
```

That last command checks the whole pipeline and prints a pass/fail list.
If it says `17/17 pipeline checks passed`, the project works.

To analyse a video:

```cmd
python -m nv.scene  C:\videos\myclip.mp4  --profile balanced --seconds 30
```

Or use the console:

```cmd
"Launch NeoVision Console.bat"
```

Then open `http://localhost:8731` in your browser, drag a clip in, and
press **Analyse**. The **Scene** tab has checkboxes for each model.

### Adding the three pretrained models (one time)

```cmd
python -m pip install ultralytics transformers onnx timm

python tools\export_onnx.py --all
python tools\validate_onnx.py onnx_out
copy onnx_out\*.onnx weights\
```

`export_onnx.py` checks each file actually loads and runs, and exits with
an error if one did not. **Do not copy a failed export into `weights\`.**

`validate_onnx.py` prints the latency of each model **on your laptop**.
That number, not the one in any report here, decides which profile you
should use.

### Which profile

| profile | use it when |
|---|---|
| `low` | you want it to finish quickly — ~53 s per minute of video |
| `balanced` | normal use — ~1 min 52 s per minute of video |
| `quality` | you want the small signs found — ~21 min per minute of video |

```cmd
python -m nv.scene myclip.mp4 --profile low
```

## Self-tests — run these first

Each prints pass or fail with the numbers behind it. None needs footage
or a download.

```
python -m nv.scene selftest     INTEGRATION: are the models connected?
python -m nv.selftest           end-to-end regression
python -m nv.video selftest     probe, rotation, VFR, camera view
python -m nv.roi selftest       tiling geometry and duplicate removal
python -m nv.taxonomy           the shared class vocabulary
python -m nv.semantic           SegFormer class mapping
python -m nv.depth              ground-plane geometry and depth honesty
python -m nv.track              tracker, against known identities
python -m nv.detect             detector decode arithmetic
python -m nv.schema             the shared record type
python -m nv.control            driving controller geometry
python -m nv.config             configuration round-trip
```

`nv.scene selftest` is the important one. It asserts that each model is
actually *called* by the pipeline — the audit that produced it found three
models that were importable, individually tested, and never run.

## Configuration

Everything tunable is in one place, with presets that mostly encode field
of view — which is not cosmetic, because every turn angle the system
reports scales with it.

```
python -m nv.config            defaults
python -m nv.config gta        GTA V: 50 deg FOV, right-hand traffic
python -m nv.config india      dashcam: 110 deg, left-hand traffic
```

Presets: `gta`, `beamng`, `assetto`, `india`, `dashcam`, `fast`.

In code:

```python
from nv.config import get
cfg = get("gta")
cfg.objects.enabled = True
cfg.save("myrun.json")
```

Saving the config with the result is what makes a run reproducible.

## Adding the three pretrained models (one step, on your machine)

The sandbox that built this can download files but cannot install
packages or execute pickled checkpoints, so the ONNX export happens on
your Windows laptop. Both scripts are in `tools/`.

```
pip install ultralytics transformers onnx timm

python tools/export_onnx.py --all
python tools/validate_onnx.py onnx_out
copy onnx_out\*.onnx  <project>\weights\
```

That produces, and the adapters look for exactly these names:

| file | adapter | gives you |
|---|---|---|
| `yolo11n.onnx` | `nv/detect.py` | cars, trucks, buses, bikes, people, animals |
| `segformer_b0_ade.onnx` | `nv/semantic.py` | road, sidewalk, building, sky, vegetation |
| `midas_small.onnx` | `nv/depth.py` | relative depth (**not metres**) |

`validate_onnx.py` measures real latency on your CPU — run it there, not
here; that number decides which profile is usable.

Then switch them on:

```
python -m nv.scene myclip.mp4 --profile quality
```

**Licences.** YOLO11 is **AGPL-3.0** (publish source if you distribute or
expose it over a network). SegFormer B0 is NVIDIA **source-available,
non-commercial**. MiDaS is **MIT**. For permissive replacements through
the same adapters: RT-DETR (Apache-2.0) for detection, DeepLabV3-MobileNet
(Apache-2.0) for segmentation.

**Do not add** `yolo11n-seg.pt` — its instance masks duplicate SegFormer
at higher cost — or `ByteTrack-main.zip`, because `nv/track.py` already
is ByteTrack.

## Adding a general object detector

Not included — the weights are not in this repository and this sandbox
could not fetch them. On a machine with network access:

```
pip install ultralytics
yolo export model=yolo11n.pt format=onnx opset=12 imgsz=640
cp yolo11n.onnx  <project>/weights/
```

Or without ultralytics:

```
curl -L -o yolo11n.pt \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
```

Then:

```
python -m nv.detect check      confirms the file is seen
```

and set `cfg.objects.enabled = True`.

**Licence warning.** Ultralytics YOLO11 is AGPL-3.0: distributing this
project, or exposing it over a network, with those weights obliges you to
publish your source. For a permissive alternative use RT-DETR
(Apache-2.0) and set `cfg.objects.arch = "rtdetr"`.

## Models and how to retrain them

```
python -m nv.drivedata build 26000     driving + parking scenes
python -m nv.drivenet  train 11        lane geometry        -> weights/drivenet.pt
python -m nv.segnet    build 12000     segmentation scenes
python -m nv.segnet    train 12        drivable area        -> weights/segnet.pt
python -m nv.dataset   signs 1100      sign crops
python -m nv.train     signs 10        sign classifier      -> weights/signnet.*
```

Training writes into `weights/`, which is also where the live model is
read from. **Back it up before retraining.** A five-epoch sign retrain
during this project came out worse than the model it replaced and had to
be rolled back from a copy.

## Benchmarking

```
python -m nv.bench layout       what footage exists, what is missing
python -m nv.bench run          measure every category that has clips
```

Drop clips into `bench/<category>/`. Categories: `gta`, `beamng`,
`assetto`, `india_dashcam`, `intl_dashcam`, `night`, `rain_fog`,
`angles`, `synthetic`.

A category with no clips reports **PENDING**, never a number. The harness
also refuses to score if a benchmark clip shares a recording stem with a
training clip, because two cuts of one recording share nearly every frame
and scoring across them measures memorisation.

## Driving model

```
python -m nv.autodrive loop            closed-loop laps, pass or fail
python -m nv.autodrive park            closed-loop parking
python -m nv.autodrive video IN OUT    annotate real footage
python -m nv.segnet demo IN OUT        drivable area overlay
```

## Layout

```
nv/schema.py     one record type for every model
nv/config.py     every tunable number
nv/video.py      probe, rotation, VFR timing, view classification
nv/track.py      ByteTrack multi-object tracker
nv/detect.py     YOLO11 / RT-DETR adapters (needs weights)
nv/segnet.py     drivable area and lane markings
nv/drivenet.py   lane geometry and parking bay pose
nv/control.py    Stanley steering, speed law, parking planner
nv/autodrive.py  closed-loop driving
nv/analyze.py    the sign/light/manoeuvre pipeline
nv/bench.py      categorised benchmark harness
app/             the console
docs/            audit, roadmap, implementation report, comparisons
```

## Known problems

- Sign reading on real footage is **7.6%** end to end. This is the
  project's real limitation; see `MODEL_CARD.md`.
- **230 of 437** real signs in the benchmark set are under 12 px and none
  are detected at all.
- Parking lands **1.35 m** from the bay on average — not accurate enough
  to use.
- `free` space from DriveNet has **13.3 m** mean error. Do not rely on it
  for braking.
- Object detection, depth, and six of nine benchmark categories are
  untested here for lack of weights and footage.
