"""
segnet - drivable area and lane markings.

The audit's biggest finding was that this project understands signs and
lights and nothing else about the road surface. DriveNet reduces the whole
road to four numbers, which is right for steering and useless for the
question "where can this car actually go".

The reason to build this rather than fetch SegFormer is not that a small
model is better - it is not - but that the renderer here produces the
label for free and EXACTLY. The mask is not an annotation that might be
wrong; it is the same polygon list the colour pass painted from. Roadside
objects and the lead vehicle are drawn after the mask is taken and punched
out of it, so a car standing on the road is not labelled drivable.

Architecture is an encoder-decoder with one skip connection, predicting at
quarter resolution and upsampling. Markings are 1.8% of pixels against
22% drivable, so the loss is class-weighted - without that the model
scores well by never predicting a marking at all.

    python -m nv.segnet build [n]
    python -m nv.segnet train [epochs]
    python -m nv.segnet eval
    python -m nv.segnet demo IN.mp4 OUT.mp4
"""
from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .drivedata import SEG_H, SEG_NAMES, SEG_W, make_seg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data")
CKPT = os.path.join(ROOT, "weights", "segnet.pt")
NCLS = 3
OUT_W, OUT_H = SEG_W // 2, SEG_H // 2          # predict at half, upsample

torch.manual_seed(0)


def dws(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
        nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SegNet(nn.Module):
    def __init__(self, w=(16, 32, 64, 96)):
        super().__init__()
        a, b, c, d = w
        self.s1 = nn.Sequential(nn.Conv2d(3, a, 3, 2, 1, bias=False),
                                nn.BatchNorm2d(a), nn.ReLU(inplace=True))
        self.s2 = dws(a, b, 2)
        self.s3 = dws(b, c, 2)
        self.s4 = dws(c, d)
        self.s5 = dws(d, d)
        # The skips come from s2 (b channels) and s1 (a channels), not
        # from s3 and s2. Sizing these against the wrong stages is a
        # mistake the shapes catch immediately, which is the good case.
        self.up1 = dws(d + b, c)
        self.up2 = dws(c + a, b)
        self.head = nn.Conv2d(b, NCLS, 1)

    def forward(self, x):
        x1 = self.s1(x)                    # 80x48
        x2 = self.s2(x1)                   # 40x24
        x3 = self.s3(x2)                   # 20x12
        y = self.s5(self.s4(x3))
        y = F.interpolate(y, size=x2.shape[-2:], mode="nearest")
        y = self.up1(torch.cat([y, x2], 1))
        y = F.interpolate(y, size=x1.shape[-2:], mode="nearest")
        y = self.up2(torch.cat([y, x1], 1))
        return self.head(y)                # NCLS x 48 x 80


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def _one(seed):
    img, m = make_seg(np.random.default_rng(seed))
    return img, cv2.resize(m, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST)


def build(n=12000, seed0=7_000_000, tag="seg"):
    from multiprocessing import Pool
    X = np.zeros((n, SEG_H, SEG_W, 3), np.uint8)
    Y = np.zeros((n, OUT_H, OUT_W), np.uint8)
    with Pool(max(1, os.cpu_count() or 2)) as pool:
        for i, (im, m) in enumerate(pool.imap(_one,
                                              range(seed0, seed0 + n),
                                              chunksize=64)):
            X[i], Y[i] = im, m
            if (i + 1) % 4000 == 0:
                print(f"  {tag}: {i+1}/{n}", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, f"{tag}.npz"), X=X, Y=Y)
    share = [float((Y == c).mean()) for c in range(NCLS)]
    print(f"{tag}: {n} scenes -> data/{tag}.npz  class share "
          + ", ".join(f"{SEG_NAMES[c]} {share[c]*100:.1f}%"
                      for c in range(NCLS)))


def load(tag):
    z = np.load(os.path.join(CACHE, f"{tag}.npz"))
    return z["X"], z["Y"]


def batches(X, Y, bs, train, rng=None):
    idx = np.arange(len(X))
    if train:
        rng.shuffle(idx)
    for i in range(0, len(idx) - (bs - 1 if train else 0), bs):
        j = idx[i:i + bs]
        xb = X[j].astype(np.float32)
        yb = Y[j].astype(np.int64)
        if train:
            f = rng.random(len(j)) < 0.5
            xb[f] = xb[f, :, ::-1]
            yb[f] = yb[f, :, ::-1]
            g = rng.uniform(0.75, 1.3, (len(j), 1, 1, 1)).astype(np.float32)
            o = rng.uniform(-25, 25, (len(j), 1, 1, 1)).astype(np.float32)
            xb = np.clip(xb * g + o, 0, 255)
        yield (torch.from_numpy(np.ascontiguousarray(
                   xb.transpose(0, 3, 1, 2)) / 255.0),
               torch.from_numpy(np.ascontiguousarray(yb)))


@torch.no_grad()
def evaluate(net=None, X=None, Y=None, quiet=False):
    if net is None:
        net = SegNet()
        net.load_state_dict(torch.load(CKPT, map_location="cpu")["state"])
    if X is None:
        X, Y = load("segval")
    net.eval()
    inter = np.zeros(NCLS); union = np.zeros(NCLS); corr = 0; tot = 0
    for xb, yb in batches(X, Y, 128, False):
        p = net(xb).argmax(1).numpy()
        t = yb.numpy()
        corr += int((p == t).sum()); tot += t.size
        for c in range(NCLS):
            pc, tc = (p == c), (t == c)
            inter[c] += float((pc & tc).sum())
            union[c] += float((pc | tc).sum())
    iou = inter / np.maximum(union, 1)
    r = {"pixel_acc": corr / max(tot, 1),
         "iou": {SEG_NAMES[c]: float(iou[c]) for c in range(NCLS)},
         "miou": float(iou.mean())}
    if not quiet:
        print(f"SegNet on {len(X):,} held-out scenes")
        print(f"  pixel accuracy {r['pixel_acc']*100:.2f}%")
        for c in range(NCLS):
            print(f"  IoU {SEG_NAMES[c]:11s} {iou[c]:.4f}")
        print(f"  mean IoU       {r['miou']:.4f}")
    return r


def train(epochs=10, bs=64, lr=3e-3):
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    X, Y = load("seg")
    Xv, Yv = load("segval")
    torch.set_num_threads(max(1, os.cpu_count() or 2))
    net = SegNet()
    print(f"SegNet: {n_params(net):,} parameters, {SEG_W}x{SEG_H} in, "
          f"{OUT_W}x{OUT_H} out, {len(X):,} train / {len(Xv):,} val")
    # Markings are under 2% of pixels. Unweighted, the model reaches 98%
    # pixel accuracy by never predicting one - a number that looks like
    # success and describes a model that cannot see lane lines.
    share = np.array([max((Y == c).mean(), 1e-6) for c in range(NCLS)])
    wts = torch.tensor((1.0 / share) ** 0.5, dtype=torch.float32)
    wts = wts / wts.mean()
    print("  class weights " + ", ".join(
        f"{SEG_NAMES[c]} {wts[c]:.2f}" for c in range(NCLS)))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(X) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                              total_steps=steps,
                                              pct_start=0.25)
    rng = np.random.default_rng(0)
    best = -1.0
    seen = 0
    for ep in range(epochs):
        net.train(); t0 = time.time(); run = 0.0; nb = 0
        for xb, yb in batches(X, Y, bs, True, rng):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(xb), yb, weight=wts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            opt.step()
            if seen < steps - 1:
                sch.step(); seen += 1
            run += loss.item(); nb += 1
        r = evaluate(net, Xv, Yv, quiet=True)
        print(f"  epoch {ep+1}/{epochs}  loss {run/max(nb,1):.4f}  "
              f"mIoU {r['miou']:.4f}  drivable "
              f"{r['iou']['drivable']:.4f}  marking "
              f"{r['iou']['marking']:.4f}  {time.time()-t0:.0f}s", flush=True)
        if r["miou"] > best:
            best = r["miou"]
            torch.save({"state": net.state_dict(),
                        "in_wh": [SEG_W, SEG_H]}, CKPT)
    print(f"done, best mIoU {best:.4f}")


class Segmenter:
    """Runtime facade: a BGR frame in, a class mask at frame resolution."""

    def __init__(self, ckpt=CKPT):
        self.net = SegNet()
        self.net.load_state_dict(torch.load(ckpt, map_location="cpu")["state"])
        self.net.eval()
        torch.set_num_threads(2)

    @torch.no_grad()
    def __call__(self, bgr, full=True):
        im = cv2.resize(bgr, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(
            im.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        logit = self.net(x)[0]
        m = logit.argmax(0).numpy().astype(np.uint8)
        if full:
            m = cv2.resize(m, (bgr.shape[1], bgr.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
        return m

    def drivable_fraction(self, mask):
        return float((mask == 1).mean())


def demo(src, dst, max_frames=None):
    from .video import frames, probe
    seg = Segmenter()
    info = probe(src)
    wr = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"),
                         info.fps_measured or info.fps_nominal or 25.0,
                         (info.out_width, info.out_height))
    n = 0
    for i, t, f in frames(src, info=info):
        m = seg(f)
        ov = f.copy()
        ov[m == 1] = (0.45 * ov[m == 1] + 0.55 * np.array([70, 180, 90])
                      ).astype(np.uint8)
        ov[m == 2] = (0.25 * ov[m == 2] + 0.75 * np.array([40, 220, 250])
                      ).astype(np.uint8)
        f = cv2.addWeighted(f, 0.45, ov, 0.55, 0)
        cv2.putText(f, f"drivable {seg.drivable_fraction(m)*100:.0f}%",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (240, 240, 240), 2, cv2.LINE_AA)
        wr.write(f)
        n += 1
        if max_frames and n >= max_frames:
            break
    wr.release()
    print(f"{n} frames -> {dst}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if cmd == "build":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
        build(n, tag="seg")
        build(max(1200, n // 10), seed0=8_500_000, tag="segval")
    elif cmd == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif cmd == "demo":
        demo(sys.argv[2], sys.argv[3])
    elif cmd == "params":
        print(f"{n_params(SegNet()):,} parameters")
    else:
        evaluate()
