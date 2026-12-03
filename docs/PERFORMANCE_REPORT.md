# Performance report

All numbers measured, not estimated. Measured **on this container: 2
cores, CPU only** — deliberately close to an i5-6200U in core count, but
not the same silicon. Run `python tools/validate_onnx.py weights/` on
your own laptop before trusting any of it there; that is what the script
is for.

## The three profiles, measured

960×540 clip, four models, warm caches:

| profile | analysis fps | peak RSS | per-model cost |
|---|---|---|---|
| **low** | 7.08 | 702 MB | spotnet 27.5 ms · drivenet 31.6 ms · signnet 2.6 ms |
| **balanced** | 6.70 | 787 MB | spotnet 117.4 ms · segnet 15.9 ms · drivenet 7.1 ms · signnet 2.9 ms |
| **quality** | 1.19 | 890 MB | spotnet **811.1 ms** · segnet 16.9 ms · drivenet 6.6 ms · signnet 4.2 ms |

Caveat on the `low` row: `drivenet` at 31.6 ms there is first-call
warm-up landing in the first profile run; it is 7 ms once warm, as the
other two rows show. Profiles were not re-ordered to hide this.

### What that means for a one-minute clip

The fps figure counts *analysed* frames, which is misleading on its own
because the profiles analyse different numbers of frames. This is the
number that should decide your choice:

| profile | frames analysed from 60 s at 25 fps | wall time |
|---|---|---|
| low (stride 4) | 375 | **~53 s** |
| balanced (stride 2) | 750 | **~1 min 52 s** |
| quality (stride 1 + tiling) | 1500 | **~21 min** |

Quality is an offline mode. It is not slow by accident — 811 ms of its
budget is the native-resolution tiling that lifts small-sign recall from
0.237 to 0.407, and that trade is the whole point of having the profile.

## Where the time goes

Sign detection dominates every profile. Everything else together is
under 30 ms. Three things drive it:

1. **Multi-scale.** `low` runs one scale, `balanced` two, `quality`
   three. Each scale is roughly a full detector pass.
2. **Tiling.** 12 native-resolution tiles on a 1080p frame, measured at
   **5.6×** the single-pass cost in a controlled run with warm-up.
3. **Input size.** `low` also scales the frame to 0.6, which is why its
   spotnet cost is 27 ms against balanced's 117 ms.

## Memory

Peak RSS 702–890 MB with every currently available model loaded. That
fits 8 GB with a lot of room, which was not obvious before measuring.

Adding the two models awaiting export will change this, and the sizes are
known: SegFormer B0 is **3.75 M** parameters, MiDaS small is **21.4 M** —
MiDaS being nearly six times the larger is counterintuitive and worth
planning around. Neither has been run here, so their latency is unknown
and is deliberately not guessed at.

## Lazy loading, measured

`nv/scene.py` constructs no model until a frame needs it, and skips
models the camera view cannot support. On the chase clip DriveNet is
never loaded at all — visible in the output, where `models_run` lists
`segnet, signnet, spotnet` and the road block carries the reason rather
than a number.

## Things that would help, in order

1. **Run sign detection on fewer frames than everything else.** Signs do
   not appear and vanish between consecutive frames; tracking already
   bridges gaps. Detecting at stride 4 while tracking at stride 1 would
   cut the dominant cost roughly fourfold with little loss. Not
   implemented.
2. **INT8 quantisation** of the ONNX models. Typically 2–3× on CPU for a
   small accuracy cost; `onnxruntime.quantization` does it in a few
   lines, and should be measured, not assumed.
3. **Fix the dynamic batch axis.** `validate_onnx.py` flags all four
   existing exports as having a dynamic first axis. Fixed shapes let the
   runtime pre-plan allocation. Re-export with `dynamic=False`.
4. **Adaptive tiling.** Tiles are currently a fixed grid over a fixed
   band. Using the previous frame's detections and the vanishing point to
   choose where to spend tiles would get most of the recall for a
   fraction of the 5.6×. Not implemented.
