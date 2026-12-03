"""
benchreal - the only measurement that answers "does it work on a real road".

Everything else in this project is measured on data it generated itself.
This is measured on photographs: held-out frames of the India Driving
Dataset with human-drawn sign boxes, and CARLA frames with traffic-light
boxes for the game-engine case. The split is the same one SpotNet trained
against, by the same seed, so nothing scored here was trained on.

Four things are compared, because the interesting question is not "is the
detector good" but "what does each stage contribute":

    colour      the hand-written colour-segmentation proposals
    detector    SpotNet alone
    union       both, which is what the pipeline actually runs
    end-to-end  of the real signs that were proposed, how many does the
                classifier agree are signs at the operating threshold

Recall is at IoU 0.3. That is a loose bar, deliberately: the classifier is
fed a padded crop around the proposal, so a box that overlaps the sign by a
third still delivers the sign to the network. Precision is reported beside
it, because a stage can reach any recall by proposing everything.

    python -m nv.benchreal [n_frames]
"""
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEIGHTS = os.path.join(ROOT, "weights")


def _iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    i = (x2 - x1) * (y2 - y1)
    return i / float(aw * ah + bw * bh - i)


def _score(gts, boxes, bysize=None):
    hit = 0
    for g in gts:
        best = max([_iou(g, b) for b in boxes], default=0.0)
        ok = best >= 0.3
        hit += ok
        if bysize is not None:
            s = min(g[2], g[3])
            k = ("<12" if s < 12 else "12-20" if s < 20 else
                 "20-32" if s < 32 else "32-56" if s < 56 else "56+")
            bysize.setdefault(k, [0, 0])
            bysize[k][0] += 1
            bysize[k][1] += ok
    return hit


def run(n_frames=250, seed=0, spot_thr=0.30, conf=0.62, verbose=True,
        scales=None):
    from . import propose as PR
    from . import realdata as RD
    from . import spotnet as SP

    # The SAME held-out split the detector trained against, by the same
    # seed - but scored on the ORIGINAL full-resolution frames, not the
    # 640x360 copies the training cache holds. That matters: on a 1080p
    # frame the median real sign is 27 px, and in the cache it is 9 px. The
    # pipeline sees the original, so the benchmark must too.
    img, box, cls, msk, src = SP.load_cache()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(img))
    nv = int(len(img) * 0.08)
    val = idx[:nv]
    idd = RD.idd_pairs()
    car = RD.carla_pairs()
    originals = [p for p, _ in idd] + [p for p, _ in car]
    sign_val = [j for j in val if msk[j][0] > 0.5][:n_frames]
    light_val = [j for j in val if msk[j][1] > 0.5][:n_frames]

    spotter = None
    try:
        spotter = SP.Spotter(thr=spot_thr, verbose=verbose,
                             scales=scales or [1.0])
    except Exception as e:
        if verbose:
            print(f"detector unavailable: {e}")

    model = None
    try:
        from .infer import SignModel
        model = SignModel(verbose=verbose)
    except Exception:
        pass

    res = {"n_sign_frames": len(sign_val), "n_light_frames": len(light_val)}
    for tag, frames, want_cls in (("sign", sign_val, 0),
                                  ("light", light_val, 1)):
        if not frames:
            continue
        tot = 0
        hit_c = hit_s = hit_u = 0
        np_c = np_s = 0
        by_c, by_s, by_u = {}, {}, {}
        agreed = 0
        t0 = time.time()
        for j in frames:
            full = None
            if j < len(originals):
                full = cv2.imread(originals[j])
            if full is None:
                continue
            H0, W0 = full.shape[:2]
            im = full
            # the cached boxes are in 640x360 space; put them back
            kx, ky = W0 / float(SP.IN_W), H0 / float(SP.IN_H)
            gts = [(int(b[0] * kx), int(b[1] * ky),
                    max(1, int(b[2] * kx)), max(1, int(b[3] * ky)))
                   for b, c in zip(box[j], cls[j]) if int(c) == want_cls]
            if not gts:
                continue
            tot += len(gts)
            cb = [c["bbox"] for c in PR.candidates(im)]
            np_c += len(cb)
            sb = []
            if spotter is not None:
                sb = [d["bbox"] for d in spotter(im)
                      if d["name"] == SP.CLASSES[want_cls]]
            np_s += len(sb)
            hit_c += _score(gts, cb, by_c)
            hit_s += _score(gts, sb, by_s)
            hit_u += _score(gts, cb + sb, by_u)

            if model is not None and want_cls == 0 and sb + cb:
                crops, keep = [], []
                for b in (sb + cb):
                    x, y, w, h = b
                    p = int(0.12 * max(w, h))
                    cr = im[max(0, y - p):y + h + p, max(0, x - p):x + w + p]
                    if cr.size:
                        crops.append(cr); keep.append(b)
                if crops:
                    r = model.predict(crops)
                    fired = [keep[i] for i in range(len(keep))
                             if r["signness"][i] >= 0.55
                             and r["conf"][i] >= conf
                             and str(r["name"][i]) in model.reportable]
                    agreed += _score(gts, fired)
        dt = time.time() - t0
        res[tag] = {
            "n_gt": tot,
            "recall_colour": round(hit_c / max(tot, 1), 4),
            "recall_detector": round(hit_s / max(tot, 1), 4),
            "recall_union": round(hit_u / max(tot, 1), 4),
            "props_colour": round(np_c / max(len(frames), 1), 1),
            "props_detector": round(np_s / max(len(frames), 1), 1),
            "ms_per_frame": round(dt / max(len(frames), 1) * 1000, 1),
            "detector_scales": list(scales or [1.0]),
            "by_size_union": {k: [v[0], round(v[1] / max(1, v[0]), 3)]
                              for k, v in sorted(by_u.items())},
            "by_size_colour": {k: [v[0], round(v[1] / max(1, v[0]), 3)]
                               for k, v in sorted(by_c.items())},
        }
        if want_cls == 0 and model is not None:
            res[tag]["end_to_end_reported"] = round(agreed / max(tot, 1), 4)
    if verbose:
        print(json.dumps(res, indent=2))
    os.makedirs(WEIGHTS, exist_ok=True)
    json.dump(res, open(os.path.join(WEIGHTS, "real_benchmark.json"), "w"),
              indent=2)
    return res


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    sc = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 \
        else None
    run(n, scales=sc)
