"""
drivenet - the perception half of the driving model.

It answers four questions about the road ahead and one about a parking
bay, and it answers nothing about steering. Steering is control.py's job,
because a feedback law recovers from error and a learned mapping does not.

    e      where the car is across the lane      metres
    psi    how far its nose is off the lane      radians
    kappa  how sharply the road bends ahead      1/m
    free   clear distance in front               metres
    slot   a parking bay, and where it is        metres, radians

The architecture is small on purpose. This runs on an i5-6200U with
integrated graphics while GTA V is also running, so the budget is a few
milliseconds a frame, not a few hundred. 160x80 input, depthwise-separable
blocks, and - importantly - NO global average pooling. Where the lane sits
in the frame IS the answer here; pooling it away would throw out the only
thing the network is being asked about. The feature map is squeezed to 16
channels and flattened instead, which keeps the geometry and still fits in
a small head.

Two output groups share one trunk because the two tasks share everything
that matters low down: tarmac, paint, edges, vanishing geometry. A parking
bay's painted line and a lane's painted line are the same feature until
the last layer.

    python -m nv.drivenet train [epochs]
    python -m nv.drivenet eval
    python -m nv.drivenet export
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .drivedata import IN_W, IN_H, KEYS, MAX_E, MAX_PSI, dec_y, enc_y

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "out")
WEIGHTS = os.path.join(ROOT, "weights")
CKPT = os.path.join(WEIGHTS, "drivenet.pt")

torch.manual_seed(0)


def dws(cin, cout, stride=1):
    """Depthwise separable block: one 3x3 per channel, then a 1x1 mix.
    About a ninth of the multiplies of a dense 3x3 for the same field."""
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
        nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, 1, 0, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DriveNet(nn.Module):
    def __init__(self, w=(20, 36, 64, 96, 128)):
        super().__init__()
        a, b, c, d, e = w
        self.stem = nn.Sequential(
            nn.Conv2d(3, a, 3, 2, 1, bias=False),
            nn.BatchNorm2d(a), nn.ReLU(inplace=True))        # 80x40
        self.b1 = dws(a, b, 2)                                # 40x20
        self.b2 = dws(b, b)
        self.b3 = dws(b, c, 2)                                # 20x10
        self.b4 = dws(c, c)
        self.b5 = dws(c, d, 2)                                # 10x5
        self.b6 = dws(d, d)
        self.squeeze = nn.Sequential(
            nn.Conv2d(d, 16, 1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True))
        n = 16 * (IN_H // 16) * (IN_W // 16)                  # 16*5*10 = 800
        self.neck = nn.Sequential(nn.Linear(n, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(0.10))
        # lane geometry: e, psi, kappa, free   (+ a validity logit)
        self.lane = nn.Linear(128, 4)
        self.valid = nn.Linear(128, 1)
        # parking: present logit + x, y, angle
        self.slot = nn.Linear(128, 1)
        self.slotxy = nn.Linear(128, 3)

    def forward(self, x):
        x = self.stem(x)
        x = self.b2(self.b1(x))
        x = self.b4(self.b3(x))
        x = self.b6(self.b5(x))
        x = self.squeeze(x).flatten(1)
        h = self.neck(x)
        lane = torch.tanh(self.lane(h))          # all four are in [-1, 1]
        return {"lane": lane,
                "valid": self.valid(h).squeeze(1),
                "slot": self.slot(h).squeeze(1),
                "slotxy": torch.tanh(self.slotxy(h))}


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------ data
def load(tag):
    """The cached scenes store slot_y as the old linear y/30 encoding.
    Re-encoding the column is exact and costs nothing, so the 26,000
    scenes do not have to be rendered again to change the parameterisation.
    """
    f = os.path.join(CACHE, f"{tag}.npz")
    z = np.load(f)
    X, Y = z["X"], z["Y"].copy()
    m = Y[:, 5] > 0.5
    Y[m, 7] = enc_y(Y[m, 7].astype(np.float64) * 30.0).astype(np.float32)
    return X, Y


def batches(X, Y, bs, train=True, rng=None):
    idx = np.arange(len(X))
    if train:
        rng.shuffle(idx)
    for i in range(0, len(idx) - (bs - 1 if train else 0), bs):
        j = idx[i:i + bs]
        xb = X[j].astype(np.float32)
        yb = Y[j].copy()
        if train:
            # Horizontal flip. Every signed quantity must flip with it -
            # offset, heading, curvature, the bay's x and its angle. The
            # sign detector in this project had exactly this bug: it
            # flipped images without flipping boxes and mislabelled 31% of
            # its training set while the loss looked merely slow.
            f = rng.random(len(j)) < 0.5
            xb[f] = xb[f, :, ::-1]
            for col in (0, 1, 2, 6, 8):        # e, psi, kappa, slot_x, slot_a
                yb[f, col] *= -1.0
            # brightness and contrast, cheap and on the batch
            g = rng.uniform(0.78, 1.26, (len(j), 1, 1, 1)).astype(np.float32)
            o = rng.uniform(-22, 22, (len(j), 1, 1, 1)).astype(np.float32)
            xb = np.clip(xb * g + o, 0, 255)
        xb = torch.from_numpy(
            np.ascontiguousarray(xb.transpose(0, 3, 1, 2)) / 255.0)
        yield xb, torch.from_numpy(yb)


def loss_fn(out, y):
    """Masked, because the two scene types label different things.

    A road scene has no parking bay, so its slot coordinates are
    meaningless and must not be regressed; a parking scene has no lane to
    be offset from. Supervising both on both would teach the network that
    a bay is at the origin whenever it sees a road."""
    lane_t = y[:, 0:4]
    valid_t = y[:, 4]
    slot_t = y[:, 5]
    slotxy_t = y[:, 6:9]
    # lane terms only where a lane was drawn
    m = valid_t.unsqueeze(1)
    lane_l = (F.smooth_l1_loss(out["lane"], lane_t, reduction="none",
                               beta=0.1) * m).sum() / m.sum().clamp(min=1) / 4
    # "is there a lane / is there a bay" are always supervised
    valid_l = F.binary_cross_entropy_with_logits(out["valid"], valid_t)
    slot_l = F.binary_cross_entropy_with_logits(out["slot"], slot_t)
    ms = slot_t.unsqueeze(1)
    xy_l = (F.smooth_l1_loss(out["slotxy"], slotxy_t, reduction="none",
                             beta=0.1) * ms).sum() / ms.sum().clamp(min=1) / 3
    return (2.5 * lane_l + 0.4 * valid_l + 0.4 * slot_l + 2.0 * xy_l,
            {"lane": lane_l.item(), "slot_xy": xy_l.item(),
             "valid": valid_l.item(), "present": slot_l.item()})


# ----------------------------------------------------------------- train
def train(epochs=8, bs=128, lr=3e-3):
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    Xtr, Ytr = load("drive")
    Xva, Yva = load("driveval")
    torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    net = DriveNet()
    print(f"DriveNet: {n_params(net):,} parameters, "
          f"{IN_W}x{IN_H} input, {len(Xtr):,} train / {len(Xva):,} val")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(Xtr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                                total_steps=steps,
                                                pct_start=0.25)
    rng = np.random.default_rng(1)
    best = 1e9
    seen = 0
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        run = 0.0
        nb = 0
        for xb, yb in batches(Xtr, Ytr, bs, True, rng):
            opt.zero_grad(set_to_none=True)
            loss, _ = loss_fn(net(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            opt.step()
            if seen < steps - 1:
                sched.step(); seen += 1
            run += loss.item(); nb += 1
            if nb % 100 == 0:
                print(f"    ep{ep+1} {nb}/{len(Xtr)//bs} "
                      f"loss {run/nb:.4f}", flush=True)
        va = evaluate(net, Xva, Yva, quiet=True)
        print(f"  epoch {ep+1}/{epochs}  train {run/max(nb,1):.4f}  "
              f"val {va['loss']:.4f}  |e| {va['e_m']:.3f} m  "
              f"|psi| {va['psi_deg']:.2f} deg  "
              f"slot {va['slot_acc']*100:.1f}%  "
              f"{time.time()-t0:.0f}s", flush=True)
        if va["loss"] < best:
            best = va["loss"]
            torch.save({"state": net.state_dict(), "keys": KEYS,
                        "in_wh": [IN_W, IN_H]}, CKPT)
            print(f"    saved -> {os.path.relpath(CKPT, ROOT)}")
    print("done")


@torch.no_grad()
def evaluate(net=None, X=None, Y=None, quiet=False):
    if net is None:
        net = DriveNet()
        net.load_state_dict(torch.load(CKPT, map_location="cpu")["state"])
    if X is None:
        X, Y = load("driveval")
    net.eval()
    tot = 0.0; nb = 0
    ae = []; ap = []; ak = []; af = []
    sx = []; sy = []; sa = []
    sc = 0; sn = 0
    for xb, yb in batches(X, Y, 256, False):
        out = net(xb)
        l, _ = loss_fn(out, yb)
        tot += l.item(); nb += 1
        lane = out["lane"].numpy(); t = yb.numpy()
        m = t[:, 4] > 0.5
        if m.any():
            ae.append(np.abs(lane[m, 0] - t[m, 0]) * MAX_E)
            ap.append(np.abs(lane[m, 1] - t[m, 1]) * MAX_PSI)
            ak.append(np.abs(lane[m, 2] - t[m, 2]) * 0.12)
            af.append(np.abs(lane[m, 3] - t[m, 3]) * 60.0)
        p = (torch.sigmoid(out["slot"]).numpy() > 0.5)
        sc += int((p == (t[:, 5] > 0.5)).sum()); sn += len(p)
        ms = t[:, 5] > 0.5
        if ms.any():
            g = out["slotxy"].numpy()
            sx.append(np.abs(g[ms, 0] - t[ms, 0 + 6]) * 8.0)
            sy.append(np.abs(dec_y(g[ms, 1]) - dec_y(t[ms, 1 + 6])))
            sa.append(np.abs(g[ms, 2] - t[ms, 2 + 6]) * 90.0)
    cat = lambda v: float(np.concatenate(v).mean()) if v else float("nan")
    r = {"loss": tot / max(nb, 1), "e_m": cat(ae),
         "psi_deg": np.rad2deg(cat(ap)), "kappa": cat(ak), "free_m": cat(af),
         "slot_acc": sc / max(sn, 1), "slot_x_m": cat(sx),
         "slot_y_m": cat(sy), "slot_a_deg": cat(sa)}
    if not quiet:
        print(f"DriveNet on {len(X):,} held-out scenes\n")
        print(f"  cross-track error   {r['e_m']:.3f} m mean absolute")
        print(f"  heading error       {r['psi_deg']:.2f} deg")
        print(f"  curvature           {r['kappa']:.4f} 1/m  "
              f"(= {1/max(r['kappa'],1e-6):.0f} m radius at the error)")
        print(f"  free space ahead    {r['free_m']:.2f} m")
        print(f"  bay present/absent  {r['slot_acc']*100:.1f}% correct")
        print(f"  bay position        {r['slot_x_m']:.2f} m across, "
              f"{r['slot_y_m']:.2f} m along")
        print(f"  bay angle           {r['slot_a_deg']:.1f} deg")
    return r


class Driver:
    """Runtime facade: a frame in, physical quantities out."""

    def __init__(self, ckpt=CKPT):
        self.net = DriveNet()
        self.net.load_state_dict(torch.load(ckpt, map_location="cpu")["state"])
        self.net.eval()
        torch.set_num_threads(2)

    @torch.no_grad()
    def __call__(self, bgr):
        import cv2
        im = cv2.resize(bgr, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(
            im.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        o = self.net(x)
        lane = o["lane"][0].numpy()
        xy = o["slotxy"][0].numpy()
        return {
            "e": float(lane[0] * MAX_E),
            "psi": float(lane[1] * MAX_PSI),
            "kappa": float(lane[2] * 0.12),
            "free": float(lane[3] * 60.0),
            "lane_conf": float(torch.sigmoid(o["valid"])[0]),
            "slot_conf": float(torch.sigmoid(o["slot"])[0]),
            "slot_x": float(xy[0] * 8.0),
            "slot_y": float(dec_y(xy[1])),
            "slot_a": float(np.deg2rad(xy[2] * 90.0)),
        }


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if cmd == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif cmd == "params":
        n = DriveNet()
        print(f"{n_params(n):,} parameters")
        x = torch.zeros(1, 3, IN_H, IN_W)
        t0 = time.time()
        with torch.no_grad():
            for _ in range(20):
                n(x)
        print(f"{(time.time()-t0)/20*1000:.1f} ms a frame (1 thread-set)")
    else:
        evaluate()
