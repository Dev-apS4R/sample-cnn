"""
spotnet - a learned detector that finds signs and signal heads in a frame.

Why this exists. The colour-segmentation proposal stage was measured
against 7,937 real Indian road photographs with labelled sign boxes, and
it found 39% of them. Its CEILING - every blob it can produce, before any
filter or cap - is 0.70 to 0.75. So roughly a quarter of real signs cannot
be reached by colour thresholding at all: faded red that has gone pink,
backlit plates that are darker than the sky behind them, blue mandatory
discs against a blue sky. No amount of classifier training recovers a sign
that was never proposed, and no threshold tuning moves a ceiling.

This is a centre-heatmap detector in the CenterNet style: predict, at
stride 4, the probability that an object's CENTRE is at each cell, plus
that object's width and height and a sub-cell offset. No anchors, no
region proposals, one forward pass. At 81k parameters and 640x360 input it
costs about 45 ms a frame on two CPU cores, which for offline analysis of
a clip is nothing next to being able to see the sign at all.

Two output channels, trained from different sources:

    sign   from the India Driving Dataset - real photographs, real Indian
           signs, every sign in the frame labelled
    light  from the CARLA dataset - 2,643 traffic-light boxes rendered by
           a game engine, which is the closest available match to GTA V
           and BeamNG footage

A detail that matters more than it looks: the two sources label different
things. IDD marks signs and ignores traffic lights; CARLA marks lights and
only sparsely marks signs. Training both channels on both sets would teach
the model that an unlabelled traffic light in an Indian photograph is
background. So each sample carries a per-channel loss MASK, and a channel
is only supervised where its source actually annotated it.

    python -m nv.spotnet cache         resize the images once (~4 min)
    python -m nv.spotnet train [ep]
    python -m nv.spotnet eval
"""
import glob
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(ROOT, "data")
WEIGHTS = os.path.join(ROOT, "weights")

IN_W, IN_H = 640, 360
STRIDE = 4
OUT_W, OUT_H = IN_W // STRIDE, IN_H // STRIDE
CLASSES = ["sign", "light"]


# ===================================================================== #
#  MODEL                                                                #
# ===================================================================== #
def build_net():
    import torch.nn as nn
    import torch.nn.functional as F
    from .model import DWSep

    class SpotNet(nn.Module):
        """Five downsampling stages, then every stage fused back up to
        stride 4. The fusion is what lets a 9-pixel sign survive: by stride
        32 it occupies a third of a cell, so the deep layers supply context
        and the shallow ones supply position."""

        def __init__(self, w=(16, 32, 64, 96, 128), nc=len(CLASSES), head=48):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, w[0], 3, 2, 1, bias=False),
                nn.BatchNorm2d(w[0]), nn.ReLU6(True))
            self.s1 = nn.Sequential(DWSep(w[0], w[1], 2), DWSep(w[1], w[1]))
            self.s2 = nn.Sequential(DWSep(w[1], w[2], 2), DWSep(w[2], w[2]))
            self.s3 = nn.Sequential(DWSep(w[2], w[3], 2), DWSep(w[3], w[3]))
            self.s4 = nn.Sequential(DWSep(w[3], w[4], 2), DWSep(w[4], w[4]))
            self.p1 = nn.Conv2d(w[1], head, 1)
            self.p2 = nn.Conv2d(w[2], head, 1)
            self.p3 = nn.Conv2d(w[3], head, 1)
            self.p4 = nn.Conv2d(w[4], head, 1)
            self.fuse = nn.Sequential(DWSep(head, head), DWSep(head, head))
            self.hm = nn.Conv2d(head, nc, 1)
            self.wh = nn.Conv2d(head, 2, 1)
            self.off = nn.Conv2d(head, 2, 1)
            # start with a low objectness prior: at stride 4 almost every
            # cell is background, and without this the focal loss spends
            # its first epochs just learning to say "no"
            nn.init.constant_(self.hm.bias, -2.5)

        def forward(self, x):
            x = self.stem(x)
            c1 = self.s1(x); c2 = self.s2(c1); c3 = self.s3(c2); c4 = self.s4(c3)
            s = c1.shape[-2:]
            p = (self.p1(c1)
                 + F.interpolate(self.p2(c2), size=s, mode="nearest")
                 + F.interpolate(self.p3(c3), size=s, mode="nearest")
                 + F.interpolate(self.p4(c4), size=s, mode="nearest"))
            p = self.fuse(p)
            return self.hm(p), self.wh(p), self.off(p)

    return SpotNet()


# ===================================================================== #
#  TARGETS                                                              #
# ===================================================================== #
def gaussian_radius(h, w, min_overlap=0.5):
    a1 = 1; b1 = h + w; c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    sq1 = math.sqrt(max(0.0, b1 ** 2 - 4 * a1 * c1)); r1 = (b1 - sq1) / 2
    a2 = 4; b2 = 2 * (h + w); c2 = (1 - min_overlap) * w * h
    sq2 = math.sqrt(max(0.0, b2 ** 2 - 4 * a2 * c2)); r2 = (b2 - sq2) / 2
    a3 = 4 * min_overlap; b3 = -2 * min_overlap * (h + w)
    c3 = (min_overlap - 1) * w * h
    sq3 = math.sqrt(max(0.0, b3 ** 2 - 4 * a3 * c3)); r3 = (b3 + sq3) / 2
    return max(0.0, min(r1, r2, r3))


def draw_gaussian(hm, cx, cy, radius):
    d = 2 * int(radius) + 1
    sigma = d / 6.0
    x = np.arange(-int(radius), int(radius) + 1, dtype=np.float32)
    g = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (2 * sigma * sigma + 1e-6))
    H, W = hm.shape
    l, r = min(cx, int(radius)), min(W - cx, int(radius) + 1)
    t, b = min(cy, int(radius)), min(H - cy, int(radius) + 1)
    if r <= -l or b <= -t:
        return
    mh = hm[cy - t:cy + b, cx - l:cx + r]
    mg = g[int(radius) - t:int(radius) + b, int(radius) - l:int(radius) + r]
    np.maximum(mh, mg, out=mh)


def make_targets(boxes, cls_ids):
    hm = np.zeros((len(CLASSES), OUT_H, OUT_W), np.float32)
    wh = np.zeros((2, OUT_H, OUT_W), np.float32)
    off = np.zeros((2, OUT_H, OUT_W), np.float32)
    mask = np.zeros((OUT_H, OUT_W), np.float32)
    for (x, y, w, h), ci in zip(boxes, cls_ids):
        if w < 2 or h < 2:
            continue
        fx = (x + w / 2) / STRIDE
        fy = (y + h / 2) / STRIDE
        cx, cy = int(fx), int(fy)
        if not (0 <= cx < OUT_W and 0 <= cy < OUT_H):
            continue
        r = max(1, int(gaussian_radius(h / STRIDE, w / STRIDE)))
        draw_gaussian(hm[ci], cx, cy, r)
        wh[0, cy, cx] = w / STRIDE
        wh[1, cy, cx] = h / STRIDE
        off[0, cy, cx] = fx - cx
        off[1, cy, cx] = fy - cy
        mask[cy, cx] = 1.0
    return hm, wh, off, mask


# ===================================================================== #
#  DATA                                                                 #
# ===================================================================== #
def build_cache(verbose=True):
    """Resize every source frame to the network's input size, once.

    Decoding a 1920x1080 JPEG costs about as much as a whole training step
    at this model size, so doing it every epoch would double the run for
    nothing."""
    from . import realdata as RD
    items = []
    for ip, lp in RD.idd_pairs():
        items.append((ip, lp, "idd"))
    for ip, objs in RD.carla_pairs():
        items.append((ip, objs, "carla"))
    out_img, out_box, out_cls, out_mask, out_src = [], [], [], [], []
    for n, (ip, ann, kind) in enumerate(items):
        im = cv2.imread(ip)
        if im is None:
            continue
        H, W = im.shape[:2]
        sx, sy = IN_W / W, IN_H / H
        small = cv2.resize(im, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        boxes, clss = [], []
        if kind == "idd":
            for (x, y, w, h) in RD.read_yolo(ann, W, H):
                boxes.append([x * sx, y * sy, w * sx, h * sy]); clss.append(0)
            m = [1.0, 0.0]      # IDD labels signs only
        else:
            for nm, (x, y, w, h) in ann:
                if nm == "traffic_light":
                    boxes.append([x * sx, y * sy, w * sx, h * sy]); clss.append(1)
                elif nm == "traffic_sign":
                    boxes.append([x * sx, y * sy, w * sx, h * sy]); clss.append(0)
            m = [0.0, 1.0]      # CARLA labels lights densely, signs sparsely
        ok, buf = cv2.imencode(".jpg", small,
                               [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            continue
        out_img.append(buf.tobytes())
        out_box.append(np.array(boxes, np.float32).reshape(-1, 4))
        out_cls.append(np.array(clss, np.int16))
        out_mask.append(np.array(m, np.float32))
        out_src.append(kind)
        if verbose and (n + 1) % 1000 == 0:
            print(f"  {n+1}/{len(items)}", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, "spot.npz"),
             img=np.array(out_img, dtype=object),
             box=np.array(out_box, dtype=object),
             cls=np.array(out_cls, dtype=object),
             mask=np.stack(out_mask), src=np.array(out_src),
             allow_pickle=True)
    if verbose:
        mb = sum(len(b) for b in out_img) / 1e6
        print(f"cached {len(out_img)} frames ({mb:.0f} MB) -> data/spot.npz")


def load_cache():
    z = np.load(os.path.join(CACHE, "spot.npz"), allow_pickle=True)
    return (list(z["img"]), list(z["box"]), list(z["cls"]),
            z["mask"], list(z["src"]))


def augment_frame(im, boxes, rng):
    """Scale/translate, flip, and photometric jitter.

    Horizontal flip is allowed HERE and nowhere else in this project. The
    detector is class-agnostic - it answers 'is there a sign here' - and a
    mirrored sign is still a sign. The classifier must never be flipped,
    because a mirrored 'turn left' is a picture of 'turn right' with the
    wrong label."""
    H, W = im.shape[:2]
    boxes = boxes.copy()
    # One flip, and the boxes ALWAYS follow it. The first version had a
    # second `elif` branch that flipped the image without touching the
    # boxes whenever the first branch's coin came up tails - which, with
    # boxes present, corrupted 31.6% of training samples: a mirrored frame
    # with un-mirrored labels. Two epochs produced zero detections and the
    # loss curve looked merely slow rather than broken, which is how a
    # label bug hides.
    if rng.random() < 0.5:
        im = im[:, ::-1].copy()
        if len(boxes):
            boxes[:, 0] = W - boxes[:, 0] - boxes[:, 2]
    # random zoom-in, which is what makes distant signs trainable: a sign
    # 9 px across becomes 14 px when the crop is 0.65 of the frame
    if rng.random() < 0.75:
        k = float(rng.uniform(0.55, 1.0))
        cw, ch = int(W * k), int(H * k)
        x0 = int(rng.integers(0, max(1, W - cw)))
        y0 = int(rng.integers(0, max(1, int(H * 0.9) - ch))) if H > ch else 0
        im = im[y0:y0 + ch, x0:x0 + cw]
        if len(boxes):
            boxes[:, 0] -= x0; boxes[:, 1] -= y0
        s = W / float(cw)
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR)
        if len(boxes):
            boxes *= s
    if len(boxes):
        keep = ((boxes[:, 0] + boxes[:, 2] > 2) & (boxes[:, 1] + boxes[:, 3] > 2)
                & (boxes[:, 0] < W - 2) & (boxes[:, 1] < H - 2)
                & (boxes[:, 2] > 2) & (boxes[:, 3] > 2))
    else:
        keep = np.zeros(0, bool)
    f = im.astype(np.float32)
    if rng.random() < 0.8:
        f = f * float(rng.uniform(0.55, 1.5)) + float(rng.uniform(-28, 28))
    if rng.random() < 0.35:
        f = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8),
                         cv2.COLOR_BGR2HSV).astype(np.float32)
        f[:, :, 0] = (f[:, :, 0] + rng.uniform(-7, 7)) % 180
        f[:, :, 1] *= float(rng.uniform(0.5, 1.4))
        f = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8),
                         cv2.COLOR_HSV2BGR).astype(np.float32)
    if rng.random() < 0.3:
        f = cv2.GaussianBlur(f, (0, 0), float(rng.uniform(0.4, 1.6)))
    if rng.random() < 0.5:
        f = f + rng.normal(0, float(rng.uniform(1, 7)), f.shape)
    im = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        q = int(rng.integers(30, 92))
        ok, b = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            im = cv2.imdecode(b, cv2.IMREAD_COLOR)
    return im, (boxes[keep] if len(boxes) else boxes), keep


MEAN = np.array([0.46, 0.46, 0.46], np.float32)
STD = np.array([0.26, 0.26, 0.26], np.float32)


def to_tensor(imgs):
    import torch
    a = np.asarray(imgs, np.float32) / 255.0
    a = (a - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(a.transpose(0, 3, 1, 2)))


# ===================================================================== #
#  TRAIN                                                                #
# ===================================================================== #
def focal_loss(pred, gt):
    """CornerNet's penalty-reduced focal loss: cells NEAR a true centre are
    penalised less for firing, because a one-cell error is not a real
    mistake at stride 4."""
    import torch
    p = torch.clamp(torch.sigmoid(pred), 1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    neg_w = torch.pow(1 - gt, 4)
    pos_loss = torch.log(p) * torch.pow(1 - p, 2) * pos
    neg_loss = torch.log(1 - p) * torch.pow(p, 2) * neg_w * neg
    n = pos.sum()
    if n == 0:
        return -neg_loss.sum()
    return -(pos_loss.sum() + neg_loss.sum()) / n


def train(epochs=18, bs=8, lr=2.5e-3, seed=0, val_frac=0.08):
    import torch
    import torch.nn as nn
    torch.set_num_threads(max(1, os.cpu_count() or 2))
    img, box, cls, msk, src = load_cache()
    n = len(img)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    nv = int(n * val_frac)
    val_idx, tr_idx = idx[:nv], idx[nv:]
    print(f"SpotNet: {len(tr_idx)} train / {len(val_idx)} val frames "
          f"({sum(1 for s in src if s=='idd')} IDD, "
          f"{sum(1 for s in src if s=='carla')} CARLA)")
    net = build_net()
    print(f"{sum(p.numel() for p in net.parameters())/1000:.0f}k params, "
          f"{IN_W}x{IN_H} in, {OUT_W}x{OUT_H} heatmap, "
          f"{torch.get_num_threads()} threads")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, (len(tr_idx) // bs) * epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                                total_steps=steps,
                                                pct_start=0.15)
    l1 = nn.L1Loss(reduction="sum")
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        order = rng.permutation(len(tr_idx))
        tot = cnt = 0.0
        te = time.time()
        for bi in range(0, len(order) - bs + 1, bs):
            sel = [tr_idx[j] for j in order[bi:bi + bs]]
            ims, HM, WH, OFF, MK, CM = [], [], [], [], [], []
            for j in sel:
                im = cv2.imdecode(np.frombuffer(img[j], np.uint8),
                                  cv2.IMREAD_COLOR)
                if im is None:
                    continue
                b = box[j].copy()
                c = cls[j].copy()
                im2, b2, keep = augment_frame(im, b, rng)
                c2 = c[keep] if len(c) and len(keep) == len(c) else np.zeros(0, np.int16)
                hm, wh, off, mk = make_targets(b2, c2)
                ims.append(im2); HM.append(hm); WH.append(wh)
                OFF.append(off); MK.append(mk); CM.append(msk[j])
            if not ims:
                continue
            x = to_tensor(ims)
            hm_t = torch.from_numpy(np.stack(HM))
            wh_t = torch.from_numpy(np.stack(WH))
            off_t = torch.from_numpy(np.stack(OFF))
            mk_t = torch.from_numpy(np.stack(MK))[:, None]
            cm_t = torch.from_numpy(np.stack(CM))[:, :, None, None]
            ph, pw, po = net(x)
            # A channel is only supervised on samples whose SOURCE
            # annotated that channel. IDD marks signs and ignores traffic
            # lights, so training the light channel on an IDD frame would
            # teach the model that a real unlabelled traffic light is
            # background.
            parts = []
            for c in range(len(CLASSES)):
                sel = cm_t[:, c, 0, 0] > 0.5
                if bool(sel.any()):
                    parts.append(focal_loss(ph[sel, c:c + 1],
                                            hm_t[sel, c:c + 1]))
            lh = sum(parts) if parts else ph.sum() * 0.0
            nk = mk_t.sum().clamp(min=1.0)
            lw = l1(pw * mk_t, wh_t * mk_t) / nk
            lo = l1(po * mk_t, off_t * mk_t) / nk
            loss = lh + 0.1 * lw + 1.0 * lo
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step(); sched.step()
            tot += float(loss.detach()); cnt += 1
        # a low threshold for the per-epoch read-out, so progress is
        # visible before the peaks are confident
        m = evaluate(net, img, box, cls, msk, val_idx, quick=True, thr=0.15)
        print(f"  ep{ep+1:>2}/{epochs} loss {tot/max(cnt,1):.3f}  "
              f"recall@.15 {m['recall']:.3f}  prec {m['precision']:.3f}  "
              f"peak {m.get('max_score', 0):.2f}  "
              f"{time.time()-te:.0f}s", flush=True)
    print(f"trained in {(time.time()-t0)/60:.1f} min")
    m = evaluate(net, img, box, cls, msk, val_idx, quick=False)
    os.makedirs(WEIGHTS, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(WEIGHTS, "spotnet.pt"))
    meta = {"classes": CLASSES, "in_w": IN_W, "in_h": IN_H, "stride": STRIDE,
            "mean": MEAN.tolist(), "std": STD.tolist(), "metrics": m}
    _export_onnx(net, os.path.join(WEIGHTS, "spotnet.onnx"))
    json.dump(meta, open(os.path.join(WEIGHTS, "spotnet_meta.json"), "w"),
              indent=2)
    print(json.dumps(m, indent=2))
    return m


def _export_onnx(net, path):
    import torch
    try:
        net.eval()
        d = torch.zeros(1, 3, IN_H, IN_W)
        torch.onnx.export(net, d, path, input_names=["x"],
                          output_names=["hm", "wh", "off"],
                          dynamic_axes={"x": {0: "n"}}, opset_version=17,
                          dynamo=False)
        print(f"wrote {path}")
    except Exception as e:
        print(f"onnx export skipped: {type(e).__name__}: {e}")


# ===================================================================== #
#  DECODE AND EVAL                                                      #
# ===================================================================== #
def decode(hm, wh, off, thr=0.30, topk=60):
    """Peaks in the heatmap become boxes. The 3x3 max-pool is the whole of
    the non-maximum suppression - at stride 4 two separate signs are rarely
    within one cell of each other, and it costs one pooling op instead of
    a sort and an IoU matrix."""
    import torch
    import torch.nn.functional as F
    p = torch.sigmoid(hm)
    keep = (F.max_pool2d(p, 3, 1, 1) == p).float()
    p = p * keep
    out = []
    for b in range(p.shape[0]):
        dets = []
        for c in range(p.shape[1]):
            sc = p[b, c]
            flat = sc.reshape(-1)
            k = min(topk, flat.numel())
            vals, inds = torch.topk(flat, k)
            for v, i in zip(vals.tolist(), inds.tolist()):
                if v < thr:
                    break
                cy, cx = divmod(i, sc.shape[1])
                ox = float(off[b, 0, cy, cx]); oy = float(off[b, 1, cy, cx])
                w = float(wh[b, 0, cy, cx]) * STRIDE
                h = float(wh[b, 1, cy, cx]) * STRIDE
                X = (cx + ox) * STRIDE - w / 2
                Y = (cy + oy) * STRIDE - h / 2
                if w < 3 or h < 3:
                    continue
                dets.append({"cls": c, "name": CLASSES[c], "score": v,
                             "bbox": (int(X), int(Y), int(w), int(h))})
        out.append(dets)
    return out


def _merge(dets, thr=0.5):
    """Non-maximum suppression across scales: the same sign found at two
    input sizes is one sign."""
    out = []
    for d in sorted(dets, key=lambda x: -x["score"]):
        if all(not (d["cls"] == k["cls"] and _iou(d["bbox"], k["bbox"]) > thr)
               for k in out):
            out.append(d)
    return out


def _iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    i = (x2 - x1) * (y2 - y1)
    return i / float(aw * ah + bw * bh - i)


def evaluate(net, img, box, cls, msk, idxs, thr=0.30, quick=False, bs=8):
    import torch
    net.eval()
    use = idxs[:120] if quick else idxs
    tp = fp = fn = 0
    bysize = {}
    peak = 0.0
    with torch.no_grad():
        for i in range(0, len(use), bs):
            sel = use[i:i + bs]
            ims, gts = [], []
            for j in sel:
                im = cv2.imdecode(np.frombuffer(img[j], np.uint8),
                                  cv2.IMREAD_COLOR)
                if im is None:
                    continue
                ims.append(im)
                gts.append([(tuple(b), int(c)) for b, c in
                            zip(box[j], cls[j]) if msk[j][int(c)] > 0.5])
            if not ims:
                continue
            ph, pw, po = net(to_tensor(ims))
            peak = max(peak, float(torch.sigmoid(ph).max()))
            dets = decode(ph, pw, po, thr=thr)
            for d, gt in zip(dets, gts):
                used = set()
                for g, gc in gt:
                    best, bi = 0.0, None
                    for k, dd in enumerate(d):
                        if k in used or dd["cls"] != gc:
                            continue
                        v = _iou(g, dd["bbox"])
                        if v > best:
                            best, bi = v, k
                    s = min(g[2], g[3])
                    kb = ("<10" if s < 10 else "10-18" if s < 18 else
                          "18-30" if s < 30 else "30+")
                    bysize.setdefault(kb, [0, 0])
                    bysize[kb][0] += 1
                    if best >= 0.3:
                        tp += 1; used.add(bi); bysize[kb][1] += 1
                    else:
                        fn += 1
                fp += len(d) - len(used)
    rec = tp / max(1, tp + fn)
    pre = tp / max(1, tp + fp)
    return {"recall": round(rec, 4), "precision": round(pre, 4),
            "tp": tp, "fp": fp, "fn": fn, "thr": thr,
            "max_score": round(peak, 3),
            "by_size": {k: [v[0], round(v[1] / max(1, v[0]), 3)]
                        for k, v in sorted(bysize.items())}}


# ===================================================================== #
#  RUNTIME                                                              #
# ===================================================================== #
class Spotter:
    """Inference facade. ONNX if present, PyTorch otherwise; there is no
    numpy fallback for this one because a detector over a whole frame is
    far too slow written by hand."""

    def __init__(self, dirpath=None, thr=0.30, verbose=True, scales=None):
        d = dirpath or WEIGHTS
        self.thr = thr
        # The network is fully convolutional, so it can be RUN at a higher
        # resolution than it was trained at. That matters here: a sign 27 px
        # across in a 1080p frame is 9 px at the 640x360 training size, and
        # 9 px is near the floor of what a stride-4 centre heatmap resolves.
        # Feeding the same frame at 960x540 as well makes that sign 13 px.
        # Scale augmentation during training (random 0.55-1.0 zoom) is what
        # makes this legitimate rather than a trick.
        self.scales = scales or [1.0]
        self.meta = {}
        mp = os.path.join(d, "spotnet_meta.json")
        if os.path.exists(mp):
            self.meta = json.load(open(mp, encoding="utf-8"))
        self.backend = None
        onx = os.path.join(d, "spotnet.onnx")
        self.sess = None
        if os.path.exists(onx):
            try:
                import onnxruntime as ort
                so = ort.SessionOptions()
                so.intra_op_num_threads = max(1, os.cpu_count() or 2)
                self.sess = ort.InferenceSession(
                    onx, so, providers=["CPUExecutionProvider"])
                self.backend = "onnx"
            except Exception:
                self.sess = None
        self.net = None
        if self.sess is None or len(self.scales) > 1:
            pt = os.path.join(d, "spotnet.pt")
            if not os.path.exists(pt):
                if self.sess is None:
                    raise RuntimeError("no spotnet weights - run: "
                                       "python -m nv.spotnet train")
            else:
                import torch
                torch.set_num_threads(max(1, os.cpu_count() or 2))
                self.net = build_net()
                self.net.load_state_dict(torch.load(pt, map_location="cpu"))
                self.net.eval()
                if self.sess is None:
                    self.backend = "torch"
        if verbose:
            print(f"spotter: {self.backend} backend, {IN_W}x{IN_H}"
                  + (f" x{self.scales}" if len(self.scales) > 1 else "")
                  + f", threshold {thr}")

    def _one_scale(self, bgr, k, thr):
        import torch
        H, W = bgr.shape[:2]
        # multiples of 8, not 32: the network downsamples by 32 but fuses
        # back to stride 4 with explicit interpolation to the shallow
        # layer's size, so a non-multiple of 32 is fine - whereas rounding
        # 360 to 352 silently broke the fixed-size ONNX graph.
        if abs(k - 1.0) < 1e-6:
            iw, ih = IN_W, IN_H
        else:
            iw = int(round(IN_W * k / 8) * 8)
            ih = int(round(IN_H * k / 8) * 8)
        small = cv2.resize(bgr, (iw, ih), interpolation=cv2.INTER_AREA)
        x = to_tensor([small])
        if self.backend == "onnx" and abs(k - 1.0) < 1e-6:
            hm, wh, off = self.sess.run(None, {"x": x.numpy()})
            hm = torch.from_numpy(hm); wh = torch.from_numpy(wh)
            off = torch.from_numpy(off)
        elif self.backend == "onnx":
            # the exported graph has a fixed spatial size, so other scales
            # go through torch if it is available and are skipped if not
            if getattr(self, "net", None) is None:
                return []
            with torch.no_grad():
                hm, wh, off = self.net(x)
        else:
            with torch.no_grad():
                hm, wh, off = self.net(x)
        dets = decode(hm, wh, off, thr=thr)[0]
        sx, sy = W / iw, H / ih
        for d in dets:
            x0, y0, w, h = d["bbox"]
            d["bbox"] = (int(x0 * sx), int(y0 * sy), int(w * sx), int(h * sy))
        return dets

    def __call__(self, bgr, thr=None, scales=None):
        """-> list of dicts in ORIGINAL frame coordinates."""
        thr = self.thr if thr is None else thr
        ks = scales or self.scales
        out = []
        for k in ks:
            out += self._one_scale(bgr, k, thr)
        if len(ks) > 1:
            out = _merge(out)
        return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "cache":
        build_cache()
    elif cmd == "train":
        train(epochs=int(sys.argv[2]) if len(sys.argv) > 2 else 18)
    elif cmd == "eval":
        import torch
        img, box, cls, msk, src = load_cache()
        net = build_net()
        net.load_state_dict(torch.load(os.path.join(WEIGHTS, "spotnet.pt"),
                                       map_location="cpu"))
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(img))[:int(len(img) * 0.08)]
        for t in (0.2, 0.3, 0.4, 0.5):
            print(t, evaluate(net, img, box, cls, msk, idx, thr=t))
