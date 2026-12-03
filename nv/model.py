"""
model - the networks, in PyTorch, for training only.

Deployment does not use PyTorch. Training folds every BatchNorm into the
convolution before it and writes plain weight arrays, so the detector runs
on numpy alone - which is the constraint the whole project has had from the
start: an offline, CPU-only Windows laptop with no SDK and no downloads.
An ONNX copy is written as well, because onnxruntime is a 15 MB wheel that
makes it roughly five times faster, and taking it when it is there is free.

SignNet is deliberately small - about a quarter of a million parameters,
depthwise-separable throughout, 48x48 input. That is not a compromise
forced by the hardware so much as the right size for the problem: the
object is a flat, high-contrast, geometrically rigid plate from a closed
vocabulary. The difficulty is in degradation, not in semantic richness, and
degradation is answered by the training distribution, not by depth.

Four heads, because each one earns its keep:
    cls    what sign it is  (plus the negative classes, plus background)
    sign   is this a road sign at all - a binary head trained on the same
           crops. A softmax over classes is closed-set and cannot say "none
           of these"; this can, and it is what the open-set gate uses.
    reg    which standard it looks like (India / Europe / US). Auxiliary
           supervision that costs 600 parameters and sharpens the features,
           and at run time it is a genuine consistency check.
    emb    a 96-d L2-normalised embedding, for nearest-reference novelty
           rejection - the same idea as the previous build's signbank, but
           over learned features instead of HOG.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DWSep(nn.Module):
    """Depthwise 3x3 then pointwise 1x1. Roughly a ninth of the cost of a
    dense 3x3 at the same width, which is what buys the depth here."""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, 1, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.res = (stride == 1 and cin == cout)

    def forward(self, x):
        y = F.relu6(self.bn1(self.dw(x)), inplace=True)
        y = self.bn2(self.pw(y))
        y = y + x if self.res else y
        return F.relu6(y, inplace=True)


class SignNet(nn.Module):
    WIDTHS = (24, 48, 96, 144, 192)

    def __init__(self, n_cls, n_reg=3, emb=96, drop=0.12):
        super().__init__()
        w = self.WIDTHS
        self.stem = nn.Sequential(
            nn.Conv2d(3, w[0], 3, 1, 1, bias=False), nn.BatchNorm2d(w[0]),
            nn.ReLU6(inplace=True))
        blocks = []
        for i in range(4):
            blocks += [DWSep(w[i], w[i + 1], stride=2),
                       DWSep(w[i + 1], w[i + 1], stride=1)]
        self.blocks = nn.Sequential(*blocks)
        self.drop = nn.Dropout(drop)
        f = w[-1]
        self.fc_cls = nn.Linear(f, n_cls)
        self.fc_sign = nn.Linear(f, 1)
        self.fc_reg = nn.Linear(f, n_reg)
        self.fc_emb = nn.Linear(f, emb)

    def features(self, x):
        x = self.blocks(self.stem(x))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)

    def forward(self, x):
        f = self.features(x)
        fd = self.drop(f)
        e = F.normalize(self.fc_emb(f), dim=1)
        return self.fc_cls(fd), self.fc_sign(fd).squeeze(1), self.fc_reg(fd), e


class DigitNet(nn.Module):
    """Reads up to three digits from the interior of a speed sign.

    Three independent 11-way heads (0-9 and blank) rather than one classifier
    over a list of speed values. A value-classifier can only return a number
    it was trained on; this returns 115 if the sign says 115, and India,
    Europe and the US between them post values no single list covers."""

    WIDTHS = (20, 40, 72, 112)

    def __init__(self, slots=3, drop=0.10):
        super().__init__()
        w = self.WIDTHS
        self.stem = nn.Sequential(
            nn.Conv2d(3, w[0], 3, 1, 1, bias=False), nn.BatchNorm2d(w[0]),
            nn.ReLU6(inplace=True))
        blocks = []
        for i in range(3):
            blocks += [DWSep(w[i], w[i + 1], stride=2),
                       DWSep(w[i + 1], w[i + 1], stride=1)]
        self.blocks = nn.Sequential(*blocks)
        self.drop = nn.Dropout(drop)
        self.slots = slots
        self.fc = nn.Linear(w[-1], slots * 11)
        self.fc_ok = nn.Linear(w[-1], 1)

    def forward(self, x):
        f = F.adaptive_avg_pool2d(self.blocks(self.stem(x)), 1).flatten(1)
        fd = self.drop(f)
        return (self.fc(fd).view(-1, self.slots, 11),
                self.fc_ok(fd).squeeze(1))


class LightNet(nn.Module):
    """Reads the state of a traffic signal head.

    Same shape as DigitNet and for the same reason: the input is a small,
    low-entropy crop whose answer depends on where a bright blob sits
    inside a dark box. That is a spatial question at low resolution, so
    depth beyond this buys nothing and costs frames."""

    WIDTHS = (20, 40, 72, 112)

    def __init__(self, n_cls, drop=0.10):
        super().__init__()
        w = self.WIDTHS
        self.stem = nn.Sequential(
            nn.Conv2d(3, w[0], 3, 1, 1, bias=False), nn.BatchNorm2d(w[0]),
            nn.ReLU6(inplace=True))
        blocks = []
        for i in range(3):
            blocks += [DWSep(w[i], w[i + 1], stride=2),
                       DWSep(w[i + 1], w[i + 1], stride=1)]
        self.blocks = nn.Sequential(*blocks)
        self.drop = nn.Dropout(drop)
        self.fc_cls = nn.Linear(w[-1], n_cls)

    def forward(self, x):
        f = F.adaptive_avg_pool2d(self.blocks(self.stem(x)), 1).flatten(1)
        return self.fc_cls(self.drop(f))


# ===================================================================== #
#  BN FOLDING AND EXPORT                                                #
# ===================================================================== #
def fold_conv_bn(conv, bn):
    """y = BN(conv(x)) is itself a convolution. Folding it makes inference
    one matrix multiply per layer instead of two passes plus a normalise,
    and removes any chance of the numpy path and the torch path disagreeing
    about epsilon."""
    W = conv.weight.detach().clone()
    g = bn.weight.detach()
    b = bn.bias.detach()
    m = bn.running_mean.detach()
    v = bn.running_var.detach()
    s = g / torch.sqrt(v + bn.eps)
    Wf = W * s.reshape(-1, 1, 1, 1)
    bf = b - m * s
    if conv.bias is not None:
        bf = bf + conv.bias.detach() * s
    return Wf.numpy().astype(np.float32), bf.numpy().astype(np.float32)


def export_npz(net, path, meta):
    """Flatten the model into a dict of arrays plus a tiny op list, so the
    numpy runtime does not need to know the class definition."""
    net = net.eval()
    arrs, ops = {}, []

    def put(tag, W, b, kind, stride=1, groups=1, act="relu6"):
        arrs[f"{tag}_W"] = W
        arrs[f"{tag}_b"] = b
        ops.append({"tag": tag, "kind": kind, "stride": stride,
                    "groups": groups, "act": act})

    W, b = fold_conv_bn(net.stem[0], net.stem[1])
    put("stem", W, b, "conv", 1, 1, "relu6")

    for i, blk in enumerate(net.blocks):
        W, b = fold_conv_bn(blk.dw, blk.bn1)
        put(f"b{i}_dw", W, b, "conv", blk.dw.stride[0], W.shape[0], "relu6")
        W, b = fold_conv_bn(blk.pw, blk.bn2)
        put(f"b{i}_pw", W, b, "conv", 1, 1, "none")
        ops.append({"tag": f"b{i}", "kind": "res" if blk.res else "act",
                    "stride": 1, "groups": 1, "act": "relu6"})

    ops.append({"tag": "gap", "kind": "gap", "stride": 1, "groups": 1,
                "act": "none"})
    for name, lin in [("cls", getattr(net, "fc_cls", None)),
                      ("sign", getattr(net, "fc_sign", None)),
                      ("reg", getattr(net, "fc_reg", None)),
                      ("emb", getattr(net, "fc_emb", None)),
                      ("dig", getattr(net, "fc", None)),
                      ("ok", getattr(net, "fc_ok", None))]:
        if lin is None:
            continue
        arrs[f"fc_{name}_W"] = lin.weight.detach().numpy().astype(np.float32)
        arrs[f"fc_{name}_b"] = lin.bias.detach().numpy().astype(np.float32)

    import json
    # Heads that forward() normalises after the linear layer. The embedding
    # is L2-normalised inside the model, ONNX traces that, and the numpy
    # runtime rebuilds only the op list - so without recording it here the
    # two backends return different vectors and the cosine-based novelty
    # gate silently measures nothing. Caught by comparing the two.
    meta = dict(meta)
    meta["l2_heads"] = ["emb"] if hasattr(net, "fc_emb") else []
    arrs["_ops"] = np.frombuffer(json.dumps(ops).encode("utf-8"), np.uint8)
    arrs["_meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), np.uint8)
    np.savez_compressed(path, **arrs)
    return path


def export_onnx(net, path, size=None):
    """Optional fast path. ONNX is never required - the numpy runtime is
    the reference and has been checked against PyTorch to 1e-8 - so every
    failure here is reported and swallowed.

    The legacy exporter is tried first because the newer one writes the
    weights to a SEPARATE .onnx.data file, and a model that silently stops
    working when one of two files is copied is worse than no model.

    `size` follows the dataset's current crop size. It used to default to
    a hard-coded 48, which was right when written and silently wrong once
    crops went to 64: the export succeeded and the graph then rejected
    every batch at run time with a shape error."""
    import glob

    if size is None:
        from .dataset import CROP
        size = CROP
    names = (["cls", "sign", "reg", "emb"] if hasattr(net, "fc_emb")
             else (["cls"] if hasattr(net, "fc_cls") else ["dig", "ok"]))
    net = net.eval()
    d = torch.zeros(1, 3, size, size)
    errs = []
    for kw in ({"dynamo": False}, {}):
        for f in glob.glob(path + "*"):
            try:
                os.remove(f)
            except OSError:
                pass
        try:
            torch.onnx.export(net, d, path, input_names=["x"],
                              output_names=names,
                              dynamic_axes={"x": {0: "n"}},
                              opset_version=17, **kw)
            extra = [f for f in glob.glob(path + ".*")
                     if f.endswith(".data")]
            if extra and kw:
                errs.append("wrote external weights")
                continue
            return path
        except Exception as e:
            errs.append(f"{type(e).__name__}: {e}")
    return f"skipped ({'; '.join(errs[-2:])})"


def count_params(net):
    return sum(p.numel() for p in net.parameters())


if __name__ == "__main__":
    from . import signgen as SG
    n = SignNet(len(SG.ALL_LABELS))
    d = DigitNet()
    x = torch.zeros(2, 3, 48, 48)
    c, s, r, e = n(x)
    print(f"SignNet  {count_params(n)/1000:.0f}k params  "
          f"cls{tuple(c.shape)} sign{tuple(s.shape)} reg{tuple(r.shape)} "
          f"emb{tuple(e.shape)}")
    dd, ok = d(x)
    print(f"DigitNet {count_params(d)/1000:.0f}k params  "
          f"dig{tuple(dd.shape)} ok{tuple(ok.shape)}")
