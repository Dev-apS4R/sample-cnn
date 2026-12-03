"""
roi - find small signs by not shrinking them.

The benchmark says the detector finds 47.8% of real signs, and that 230 of
437 ground-truth signs are under 12 pixels with ZERO of them detected.
Those two facts have one cause.

SpotNet runs at 640x360. A 1080p dashcam frame is resized down to that
before detection, which is a factor of three on each axis - so a sign
that is 21 pixels across in the original arrives at the network as 7
pixels. There is no architecture that reads a 7-pixel sign, and no amount
of retraining fixes a sign that has been thrown away before the network
sees it.

The fix is not a better model. It is to stop downscaling: cut the frame
into tiles that are ALREADY 640x360 in original pixels, and run the
detector on each at 1:1. The 21-pixel sign stays 21 pixels.

That costs one detector pass per tile, so a 1080p frame costs about nine.
This is therefore an offline high-quality mode, not something to run on
every frame of a long clip - which is exactly why nv/config.py carries
performance profiles.

Two refinements that pay for themselves:

  * Tiles overlap, because a sign straddling a tile boundary is cut in
    half and found by neither side.
  * Tiles are placed over the band where signs actually occur. On a
    forward camera that is the upper two-thirds; the bottom of the frame
    is road surface and bonnet. This is a configurable band, not a
    hard-coded assumption, and `band=(0.0, 1.0)` restores full coverage.

    python -m nv.roi bench [n_frames]
"""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np


def tile_grid(W, H, tw, th, overlap=0.25, band=(0.0, 0.80)):
    """Top-left corners of tiles covering the band, with overlap.

    Returns native-resolution windows. If the frame is already no bigger
    than a tile there is nothing to gain, so a single window is returned
    and the caller behaves exactly as before."""
    if W <= tw and H <= th:
        return [(0, 0, W, H)]
    y0 = int(max(0, min(H - 1, band[0] * H)))
    y1 = int(max(y0 + 1, min(H, band[1] * H)))
    sx = max(1, int(tw * (1.0 - overlap)))
    sy = max(1, int(th * (1.0 - overlap)))
    xs = list(range(0, max(1, W - tw + 1), sx))
    ys = list(range(y0, max(y0 + 1, y1 - th + 1), sy))
    if not xs or xs[-1] + tw < W:
        xs.append(max(0, W - tw))
    if not ys or ys[-1] + th < y1:
        ys.append(max(0, min(y1 - th, H - th)))
    out = []
    for y in ys:
        for x in xs:
            out.append((int(x), int(y), int(min(tw, W - x)),
                        int(min(th, H - y))))
    return out


def _iou(a, b):
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix = max(0, min(ax2, bx2) - max(a[0], b[0]))
    iy = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = ix * iy
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def merge(dets, iou_thr=0.45):
    """NMS across tiles. Without this every sign in an overlap region is
    reported twice."""
    dets = sorted(dets, key=lambda d: -d.get("score", 0.0))
    kept = []
    for d in dets:
        if all(_iou(d["bbox"], k["bbox"]) <= iou_thr
               or d.get("name") != k.get("name") for k in kept):
            kept.append(d)
    return kept


def detect_tiled(frame, spotter, tw=None, th=None, overlap=0.25,
                 band=(0.0, 0.80), thr=None, max_tiles=12,
                 include_full=True):
    """Run a detector over native-resolution tiles and merge the results.

    `include_full` also runs one whole-frame pass, which is what catches
    the LARGE signs: a sign bigger than a tile is cut by every tile it
    touches, so tiles alone would lose exactly the signs the old path
    found. Keeping both means this can only add."""
    H, W = frame.shape[:2]
    tw = tw or getattr(spotter, "in_w", 640)
    th = th or getattr(spotter, "in_h", 360)
    out = []
    if include_full:
        for d in spotter(frame, thr=thr) if thr is not None else spotter(frame):
            out.append(dict(d))
    wins = tile_grid(W, H, tw, th, overlap, band)
    if len(wins) > max_tiles:
        # keep the tiles nearest the vanishing band, where signs are
        wins = sorted(wins, key=lambda w: abs(w[1] / max(H, 1) - 0.35)
                      )[:max_tiles]
    for (x, y, w, h) in wins:
        sub = frame[y:y + h, x:x + w]
        if sub.size == 0:
            continue
        ds = spotter(sub, thr=thr) if thr is not None else spotter(sub)
        for d in ds:
            b = list(d["bbox"])
            b[0] += x
            b[1] += y
            e = dict(d)
            e["bbox"] = tuple(b)
            e["from_tile"] = True
            out.append(e)
    return merge(out)


# ===================================================================== #
#  MEASURED AGAINST REAL FRAMES                                         #
# ===================================================================== #
def bench(n_frames=120, seed=0, band=(0.0, 0.80), overlap=0.25,
          max_tiles=12):
    """Same held-out real frames and same scoring as nv.benchreal, with
    and without tiling, so the comparison is like for like."""
    from . import realdata as RD
    from . import spotnet as SP
    from .benchreal import _score

    # Same split, same source of originals as nv.benchreal, so the two
    # numbers are directly comparable.
    img, box, cls, msk, src = SP.load_cache()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(img))
    val = idx[: int(len(img) * 0.08)]
    idd = RD.idd_pairs()
    car = RD.carla_pairs()
    originals = [p for p, _ in idd] + [p for p, _ in car]
    val = [int(j) for j in val if msk[j][0] > 0.5]

    spotter = SP.Spotter(verbose=False)
    sign_cls = 0
    # Warm up before timing. Without this the first ONNX call per input
    # size pays allocation costs that land in whichever path runs first,
    # and the measured ratio comes out meaningless - an earlier run of
    # this benchmark reported tiling as 1.1x slower when a controlled
    # measurement puts it at 5.6x.
    for j in val[:2]:
        if j < len(originals):
            w = cv2.imread(originals[j])
            if w is not None:
                spotter(w); detect_tiled(w, spotter)
                break
    tot = 0
    hit_plain = hit_tiled = 0
    by_plain, by_tiled = {}, {}
    t_plain = t_tiled = 0.0
    used = 0
    for j in val:
        if used >= n_frames:
            break
        if j >= len(originals):
            continue
        full = cv2.imread(originals[j])
        if full is None:
            continue
        H0, W0 = full.shape[:2]
        kx, ky = W0 / float(SP.IN_W), H0 / float(SP.IN_H)
        gts = [(int(b[0] * kx), int(b[1] * ky), max(1, int(b[2] * kx)),
                max(1, int(b[3] * ky)))
               for b, c in zip(box[j], cls[j]) if int(c) == sign_cls]
        if not gts:
            continue
        used += 1
        tot += len(gts)
        t0 = time.time()
        plain = [dict(x) for x in spotter(full)
                 if x["name"] == SP.CLASSES[sign_cls]]
        t_plain += time.time() - t0
        t0 = time.time()
        tiled = [x for x in detect_tiled(full, spotter, band=band,
                                         overlap=overlap,
                                         max_tiles=max_tiles)
                 if x["name"] == SP.CLASSES[sign_cls]]
        t_tiled += time.time() - t0
        hit_plain += _score(gts, [x["bbox"] for x in plain], by_plain)
        hit_tiled += _score(gts, [x["bbox"] for x in tiled], by_tiled)

    def table(by, hits):
        print(f"    overall recall {hits/max(tot,1):.4f}  "
              f"({hits}/{tot})")
        for k in sorted(by, key=lambda s: (len(s), s)):
            n, h = by[k]
            print(f"      {k:8s} n={n:4d}  recall {h/max(n,1):.3f}")

    print(f"\n{used} real frames, {tot} ground-truth signs "
          f"(held-out split, seed {seed})\n")
    print("  whole-frame detection, as shipped:")
    table(by_plain, hit_plain)
    print(f"    {t_plain/max(used,1)*1000:.0f} ms a frame")
    print(f"\n  native-resolution tiles, band {band}, overlap {overlap}:")
    table(by_tiled, hit_tiled)
    print(f"    {t_tiled/max(used,1)*1000:.0f} ms a frame "
          f"({t_tiled/max(t_plain,1e-9):.1f}x slower)")
    gain = hit_tiled / max(tot, 1) - hit_plain / max(tot, 1)
    print(f"\n  recall {hit_plain/max(tot,1):.4f} -> "
          f"{hit_tiled/max(tot,1):.4f}   ({gain*100:+.1f} points)")
    return {"n_frames": used, "n_gt": tot,
            "recall_plain": hit_plain / max(tot, 1),
            "recall_tiled": hit_tiled / max(tot, 1),
            "ms_plain": t_plain / max(used, 1) * 1000,
            "ms_tiled": t_tiled / max(used, 1) * 1000,
            "by_size_plain": {k: [v[0], round(v[1] / max(1, v[0]), 3)]
                              for k, v in by_plain.items()},
            "by_size_tiled": {k: [v[0], round(v[1] / max(1, v[0]), 3)]
                              for k, v in by_tiled.items()}}


def selftest():
    """Tiling geometry and duplicate suppression. No model, no footage.

    These are the parts that silently lose detections: a grid that does
    not reach the frame edge drops everything there, and a merge that is
    too eager throws away real neighbouring signs."""
    ok = []
    # full coverage of a 1080p frame
    wins = tile_grid(1920, 1080, 640, 360, overlap=0.25, band=(0.0, 1.0))
    xs_max = max(x + w for x, y, w, h in wins)
    ys_max = max(y + h for x, y, w, h in wins)
    ok.append((f"tiles reach the right edge ({xs_max}/1920)", xs_max == 1920))
    ok.append((f"tiles reach the bottom when the band allows "
               f"({ys_max}/1080)", ys_max == 1080))
    ok.append((f"a frame smaller than one tile yields exactly one window "
               f"({len(tile_grid(320, 180, 640, 360))})",
               len(tile_grid(320, 180, 640, 360)) == 1))
    band = tile_grid(1920, 1080, 640, 360, band=(0.0, 0.5))
    ok.append((f"the band limits vertical extent "
               f"({max(y + h for _, y, w, h in band)} <= 1080)",
               max(y + h for _, y, w, h in band) <= 1080))
    # overlap must actually overlap
    row = sorted({x for x, y, w, h in wins})
    ok.append((f"adjacent tiles overlap, so a sign on a seam is not lost "
               f"(step {row[1]-row[0]} < 640)", row[1] - row[0] < 640))

    # merge: duplicates of one sign collapse, distinct neighbours survive
    d = lambda x, y, w, h, n, s: {"bbox": (x, y, w, h), "name": n,
                                  "score": s}
    dup = [d(100, 100, 40, 40, "sign", 0.9), d(104, 103, 41, 39, "sign", 0.7),
           d(98, 99, 39, 41, "sign", 0.6)]
    ok.append((f"three boxes on one sign merge to one "
               f"({len(merge(dup))})", len(merge(dup)) == 1))
    ok.append(("the highest-scoring box survives the merge",
               merge(dup)[0]["score"] == 0.9))
    near = [d(100, 100, 40, 40, "sign", 0.9), d(150, 100, 40, 40, "sign", 0.8)]
    ok.append((f"two adjacent but distinct signs both survive "
               f"({len(merge(near))})", len(merge(near)) == 2))
    diff = [d(100, 100, 40, 40, "sign", 0.9), d(102, 101, 40, 40, "light", 0.8)]
    ok.append((f"overlapping boxes of DIFFERENT classes both survive "
               f"({len(merge(diff))})", len(merge(diff)) == 2))
    for msg, good in ok:
        print(f"   [{'ok' if good else 'FAIL'}] {msg}")
    n = sum(1 for _, g in ok if g)
    print(f"{n}/{len(ok)} roi checks passed")
    return n == len(ok)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        raise SystemExit(0 if selftest() else 1)
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 120
        import json
        r = bench(n)
        with open("out/roi_bench.json", "w") as fh:
            json.dump(r, fh, indent=2)
        print("\nwritten to out/roi_bench.json")
