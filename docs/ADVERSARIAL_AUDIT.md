# Adversarial audit

2026-12-03. The brief was: do not trust the previous report, verify the
code, then try to make the pipeline lie. Every result below came from a
command run in this session.

---

## 1. Verification of the reported fixes — all six confirmed in code

Read from the source, not from the previous report:

| claimed fix | verified at | status |
|---|---|---|
| LightNet connected | `scene.py:134` loader, `:357` call to `LT.detect` | **confirmed** |
| EgoMotion connected | `scene.py:142` loader, `:447` call to `step()` | **confirmed** |
| `step()` dict handling | `scene.py:448` `r.get("yaw")`, `:449` `r.get("flow")` | **confirmed** |
| DigitNet connected | `scene.py:419` `sm.read_speed(...)` | **confirmed** |
| SegNet fallback | `scene.py:255–271` tests *availability*, not the flag | **confirmed** |
| YOLO de-duplication | `scene.py:537–547` drops COCO light/sign when specialised models run | **confirmed** |

Reading the code also found a fault the previous report missed.

---

## 2. Four new faults, found by attacking the system

### N1 — the per-model switches were not independent *(coupling bug)*

The traffic-light block sat **inside** `if signs.enabled`. Measured: a
clip where lights are found 7 times with sign detection on produced
**zero** lights with it off, while the brief required independent
controls for traffic-light detection.

Fixed: lights now run at their own level. LightNet finds its own
candidates and treats SpotNet's boxes as hints.

**And an honest limit that emerged from fixing it:** standalone, LightNet
found **0 lights** where it found 7 with SpotNet's hints. Its lamp-and-
housing search is weak on real footage. The switch is now independent;
the *capability* is not, and the pipeline says so rather than returning
nothing silently.

### N2 — presets were shared objects, so one test corrupted the rest

`profile("low")` returned the **shared** `Config` instance. The
"everything disabled" failure test switched every module off on what it
believed was its own copy, and permanently broke the preset for the rest
of the process — visible as a `low` profile reporting **203 fps with zero
models running**. Any caller tweaking a profile hit this.

Fixed: `get()` and `profile()` deep-copy. Verified: mutating one copy
leaves a fresh profile untouched.

### N3 — the speed-limit reader invented a number from noise

Fed three crops of **pure random noise**, DigitNet returned **80, 80, 80**
at 0.345 confidence, and `scene.py` stored any value above zero with no
confidence gate. The pipeline would have published `speed_limit_80` for
static.

Fixed: a 0.60 confidence gate. Below it the number is **not reported** and
the sign carries *"digits read as 80 but only at 0.35 confidence; the
number is NOT reported"*.

### N4 — a latent crash in the JSON output path

Adding live `Track` objects to the summary broke `--out` with
`TypeError: Object of type Track is not JSON serializable`. It did **not**
crash on a short clip, because an empty list serialises fine — which is
how this kind of bug survives a quick test. Caught by running a clip long
enough to produce tracks.

Fixed: live objects are returned to callers, excluded from what is written
to disk; `track_summary` carries the serialisable form.

---

## 3. A test that was wrong twice — and nearly broke a working tracker

Worth recording in full, because the failure mode is instructive.

The first version asserted *"29 light detections should carry few ids"*.
It failed at 18 ids, and the obvious reading was a broken tracker. I
changed the tracker. The regression numbers did not move.

Inspecting the actual frames showed the tracker was right: **most light
detections are isolated single frames at scattered positions across the
image** — different objects, or false positives — and nothing can track a
one-frame detection. Where detections were consecutive, one id was held
across five frames running.

The second version asserted *"one dominant id per run of consecutive
frames"*. Also wrong: a junction shows **several lights at once**, so
several ids in one run is correct.

The third version asks the tracker for its own reported tracks: **2 light
tracks, 6 observations each, spans consistent with their counts.** Passes.

The tracker change was **reverted** — it fixed nothing and the brief asked
not to modify working components. The measured side-finding is kept:
**5 of 9 light detection runs are a single frame**, a high false-positive
rate in the lamp search and a real limitation.

---

## 4. False-positive tests — results

| attack | result |
|---|---|
| tripod-static camera → "vehicle stopped"? | **no ego event**; classified `static` at 0.90 |
| panning camera (static scene, moving camera) → "vehicle turning"? | **no turn event**; view classified `chase`, so ego geometry never ran |
| 60 frames of steady red → state change? | **0 events** |
| one misread frame inside a red run → two changes? | **0 events** |
| a genuine sustained red→green | **1 event, correctly reported** |
| random noise → a speed limit? | returns `-1` / gated; **number withheld** |
| object hidden 8 frames → "left the scene"? | **one identity retained** |

## 5. Failure handling — results

| simulated failure | behaviour |
|---|---|
| missing ONNX | `FileNotFoundError` naming the path and the fix |
| 4 MB of junk named `yolo11n.onnx` | passes a path check, **fails at load** with `InvalidProtobuf` — which is why `available` is not trusted alone |
| wrong input shape into a real ONNX graph | rejected with a clear runtime error |
| all-black / all-white / 1×1 frames | finite numbers, no signs or lights, view not called `forward` |
| camera pitched 30° up | **no ground range** returned |
| row just below the horizon | **unbounded**, not a large precise number |
| three-frame clip | **0 temporal events** |
| every module disabled | pipeline completes, `models_run=[]`, 0 events |

## 6. Temporal consistency — results

Timestamps non-decreasing across 76 frames (0.000–6.000 s). **0 mismatches**
between a detection's frame index/timestamp and its frame's. Light tracks
contiguous. Every event declares `observed` or `inferred`, and every
inferred event carries the caveat that intent is not observable.

## 7. Benchmark — measured on this machine (2 cores, CPU, warm)

| profile | fps | peak RSS | dominant cost |
|---|---|---|---|
| low | 6.46 | 797 MB | segnet 21.7 ms, spotnet 19.9 ms |
| balanced | 6.93 | 797 MB | **spotnet 84.0 ms** |
| quality | 1.17 | 893 MB | **spotnet 790.2 ms** (tiled) |

Per-model, balanced: spotnet 84.0 · lightnet 21.7 · segnet 12.6 ·
drivenet 9.7 · egomotion 7.7 · signnet 2.9 ms. DigitNet 5.8 ms when a
speed sign is present.

Cold model load: signnet 24.8 · drivenet 8.8 · spotnet 7.2 · segnet 6.0 ms.

**These are measured. They are not your laptop.** This container has 2
cores like an i5-6200U but different silicon; run
`python tools\validate_onnx.py weights\` on the machine you will use.
CPU-percentage sampling was **not** measured — nothing here reads
per-process CPU share, so no figure is given.

---

## Test results

**PASSED**

| suite | result |
|---|---|
| `nv.audit` (adversarial) | **27/27** |
| `nv.scene selftest` (integration) | 17/17 |
| `nv.selftest` (end-to-end regression) | 12/12 |
| `nv.taxonomy` | 23/23 |
| `nv.video` · `nv.depth` · `nv.semantic` · `nv.detect` | 15/15 · 13/13 · 12/12 · 12/12 |
| `nv.roi` · `nv.schema` | 9/9 · 7/7 |
| `nv.track` · `nv.control` · `nv.rules` | PASS · PASS · PASS |
| broken imports, 40 modules | 0 |

**FAILED:** none.

**NOT TESTED** — stated, not counted as passed:

- Event-basis labelling in `nv.scene selftest`: the `low` profile at
  stride 4 does not gather the 6 observations an event needs in a short
  clip. Covered instead by `nv.audit` on a longer run.
- **The three pretrained models have never been executed.** YOLO11n,
  SegFormer B0 and MiDaS adapters are decode-tested only.
- CPU-percentage usage — not instrumented.
- GTA V, BeamNG, Assetto Corsa, night, rain/fog — no footage.
- Sign classification accuracy — **impossible** without fine-grained
  labels; IDD has one sign class.

---

## Remaining blockers

1. **Three ONNX exports** — needs your machine.
2. **~300 hand-labelled sign crops** — the only way to measure
   classification accuracy, and the classifier is the dominant loss now
   that detection is at 0.407.
3. **Benchmark footage** for six of nine domains.
4. **No real-road segmentation ground truth** — SegNet's 0.798 mIoU is
   synthetic and says nothing about real roads.

## Windows CMD — ONNX export

```cmd
cd C:\path\to\NeoVision

python -m pip install ultralytics transformers onnx timm

python tools\export_onnx.py --all
python tools\validate_onnx.py onnx_out
copy onnx_out\*.onnx weights\

python -m nv.scene selftest
python -m nv.audit
```

`export_onnx.py` verifies each file exists, is a plausible size, and
**actually loads and runs** — tested against 5 MB of junk renamed
`yolo11n.onnx`, which it rejects. It exits non-zero on failure and writes
no placeholder. Do not copy a failed export into `weights\`.

## Files changed

`nv/scene.py` (lights decoupled from signs, digit confidence gate, JSON
serialisation fix, track objects exposed to callers), `nv/config.py`
(deep-copy presets), `nv/audit.py` (**new** — adversarial suite),
`nv/track.py` (reverted to its proven form), `docs/ADVERSARIAL_AUDIT.md`
(new). Fixtures in `out/adv/`.

Nothing was deleted. No working component was modified except where a test
proved it wrong.
