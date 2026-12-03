"""
infer - runs the trained networks with numpy alone.

The deployment constraint has not changed: an offline Windows laptop, CPU
only, no SDK, no downloads, numpy and OpenCV and nothing else. So the
exported .npz is read here and the forward pass is written out by hand.
If onnxruntime happens to be installed it is used instead, because it is
several times faster and bit-comparable; if it is not, nothing breaks.

The three convolution shapes the network uses each get the implementation
that suits them in numpy, which is not the same one:
    1x1 pointwise   a plain matrix multiply over (C, H*W) - by far the
                    cheapest, and it is most of the network's cost
    3x3 depthwise   nine shifted multiply-accumulates, no im2col; building
                    a (9C, HW) matrix for a depthwise layer costs more than
                    the arithmetic it saves
    3x3 dense       im2col once, at the stem only, where C = 3
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(os.path.dirname(HERE), "weights")


# ------------------------------------------------------------- numpy ops
def _pad(x, p=1):
    if p == 0:
        return x
    return np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))


def conv1x1(x, W, b):
    """A 1x1 convolution is a matrix multiply across channels.

    The weight arrives with Conv2d's shape (out, in, 1, 1) and has to be
    flattened to (out, in) first - multiplying the 4-D array directly fails
    on the trailing singleton axes, which is what it did until a comparison
    against PyTorch caught it."""
    Wm = W.reshape(W.shape[0], W.shape[1])
    y = np.einsum("oc,nchw->nohw", Wm, x, optimize=True)
    return y + b[None, :, None, None]


def conv3x3_dw(x, W, b, stride=1):
    xp = _pad(x, 1)
    n, c, H, W_ = xp.shape
    oh = (H - 3) // stride + 1
    ow = (W_ - 3) // stride + 1
    out = np.zeros((n, c, oh, ow), np.float32)
    for ky in range(3):
        for kx in range(3):
            k = W[:, 0, ky, kx]
            if not np.any(k):
                continue
            sl = xp[:, :, ky:ky + stride * oh:stride,
                    kx:kx + stride * ow:stride]
            out += sl * k[None, :, None, None]
    return out + b[None, :, None, None]


def conv3x3_dense(x, W, b, stride=1):
    xp = _pad(x, 1)
    n, c, H, W_ = xp.shape
    oh = (H - 3) // stride + 1
    ow = (W_ - 3) // stride + 1
    cols = np.empty((n, c * 9, oh * ow), np.float32)
    i = 0
    for ky in range(3):
        for kx in range(3):
            sl = xp[:, :, ky:ky + stride * oh:stride,
                    kx:kx + stride * ow:stride]
            cols[:, i * c:(i + 1) * c, :] = sl.reshape(n, c, -1)
            i += 1
    # W is (out, in, 3, 3); cols is laid out (k, c) with k = ky*3+kx, so the
    # weight has to be reordered the same way before the multiply.
    Wm = W.reshape(W.shape[0], c, 9).transpose(0, 2, 1).reshape(W.shape[0], -1)
    y = np.einsum("oj,njp->nop", Wm, cols, optimize=True)
    return y.reshape(n, W.shape[0], oh, ow) + b[None, :, None, None]


def relu6(x):
    return np.clip(x, 0.0, 6.0, out=x)


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


# ----------------------------------------------------------------- net
class NumpyNet:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.A = {k: z[k] for k in z.files if not k.startswith("_")}
        self.ops = json.loads(bytes(z["_ops"]).decode("utf-8"))
        self.meta = json.loads(bytes(z["_meta"]).decode("utf-8"))
        self.mean = np.array(self.meta["mean"], np.float32)
        self.std = np.array(self.meta["std"], np.float32)
        self.size = int(self.meta["size"])

    def prep(self, crops):
        """uint8 BGR HWC (already resized) -> normalised NCHW float32."""
        a = np.asarray(crops, np.float32) / 255.0
        if a.ndim == 3:
            a = a[None]
        a = (a - self.mean) / self.std
        return np.ascontiguousarray(a.transpose(0, 3, 1, 2))

    def trunk(self, x):
        res = None
        for op in self.ops:
            t, k = op["tag"], op["kind"]
            if k == "conv":
                W, b = self.A[f"{t}_W"], self.A[f"{t}_b"]
                if t == "stem":
                    x = relu6(conv3x3_dense(x, W, b, op["stride"]))
                elif t.endswith("_dw"):
                    res = x
                    x = relu6(conv3x3_dw(x, W, b, op["stride"]))
                else:
                    x = conv1x1(x, W, b)
            elif k == "res":
                x = relu6(x + res)
            elif k == "act":
                x = relu6(x)
            elif k == "gap":
                x = x.mean(axis=(2, 3))
        return x

    def _fc(self, f, name):
        return f @ self.A[f"fc_{name}_W"].T + self.A[f"fc_{name}_b"]

    def __call__(self, crops):
        f = self.trunk(self.prep(crops))
        out = {"feat": f}
        l2 = set(self.meta.get("l2_heads", []))
        for n in ("cls", "sign", "reg", "emb", "dig", "ok"):
            if f"fc_{n}_W" in self.A:
                v = self._fc(f, n)
                if n in l2:
                    nrm = np.linalg.norm(v, axis=-1, keepdims=True)
                    v = v / np.maximum(nrm, 1e-12)
                out[n] = v
        if "dig" in out:
            out["dig"] = out["dig"].reshape(len(f), -1, 11)
        return out


class OnnxNet:
    def __init__(self, path, meta):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (os.cpu_count() or 2))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s = ort.InferenceSession(path, so,
                                      providers=["CPUExecutionProvider"])
        self.names = [o.name for o in self.s.get_outputs()]
        self.meta = meta
        self.mean = np.array(meta["mean"], np.float32)
        self.std = np.array(meta["std"], np.float32)
        self.size = int(meta["size"])

    def prep(self, crops):
        a = np.asarray(crops, np.float32) / 255.0
        if a.ndim == 3:
            a = a[None]
        a = (a - self.mean) / self.std
        return np.ascontiguousarray(a.transpose(0, 3, 1, 2))

    def __call__(self, crops):
        r = self.s.run(None, {"x": self.prep(crops)})
        return dict(zip(self.names, r))


# --------------------------------------------------------------- facade
class SignModel:
    """What the rest of the system talks to."""

    def __init__(self, dirpath=None, prefer_onnx=True, verbose=True):
        d = dirpath or WEIGHTS
        npz = os.path.join(d, "signnet.npz")
        if not os.path.exists(npz):
            raise RuntimeError(f"no model at {npz} - run: python -m nv.train signs")
        self.np_net = NumpyNet(npz)
        self.meta = self.np_net.meta
        self.labels = self.meta["labels"]
        self.reportable = set(self.meta["reportable"])
        self.regions = self.meta["regions"]
        self.size = self.np_net.size
        self.backend = "numpy"
        onx = os.path.join(d, "signnet.onnx")
        if prefer_onnx and os.path.exists(onx):
            try:
                self.net = OnnxNet(onx, self.meta)
                self.backend = "onnx"
            except Exception:
                self.net = self.np_net
        else:
            self.net = self.np_net

        b = os.path.join(d, "signbank.npz")
        self.bank, self.bank_names, self.bank_off, self.nov_thr = \
            None, [], None, None
        if os.path.exists(b):
            z = np.load(b, allow_pickle=False)
            self.bank = z["vecs"].astype(np.float32)
            self.bank_names = [str(c) for c in z["classes"]]
            self.bank_off = z["offsets"]
            self.nov_thr = float(z["thr"])
        self.digits = None
        dn = os.path.join(d, "digitnet.npz")
        if os.path.exists(dn):
            dnx = os.path.join(d, "digitnet.onnx")
            dm = NumpyNet(dn)
            if prefer_onnx and os.path.exists(dnx):
                try:
                    self.digits = OnnxNet(dnx, dm.meta)
                except Exception:
                    self.digits = dm
            else:
                self.digits = dm
        if verbose:
            print(f"model: {len(self.labels)} labels "
                  f"({len(self.reportable)} reportable), {self.backend} backend"
                  + (f", novelty cut {self.nov_thr:.3f}" if self.nov_thr else "")
                  + (", digit reader on" if self.digits is not None else ""))

    # ---------------------------------------------------------- predict
    def predict(self, crops):
        """crops: list of HxWx3 BGR (any size). -> dict of arrays."""
        if len(crops) == 0:
            return {"name": np.array([]), "conf": np.array([]),
                    "signness": np.array([]), "novelty": np.array([]),
                    "region": np.array([])}
        import cv2
        s = self.size
        batch = np.stack([cv2.resize(c, (s, s), interpolation=cv2.INTER_AREA)
                          for c in crops])
        o = self.net(batch)
        P = softmax(np.asarray(o["cls"], np.float32), 1)
        idx = P.argmax(1)
        conf = P.max(1)
        sg = sigmoid(np.asarray(o["sign"], np.float32)).ravel()
        reg = np.asarray(o["reg"], np.float32).argmax(1)
        emb = np.asarray(o["emb"], np.float32)
        names = np.array([self.labels[i] for i in idx])
        nov = self.novelty(emb, names)
        return {"name": names, "conf": conf, "signness": sg, "novelty": nov,
                "region": np.array([self.regions[i] for i in reg]),
                "probs": P, "emb": emb}

    def novelty(self, emb, names):
        out = np.zeros(len(emb), np.float32)
        if self.bank is None:
            return out
        for i, nm in enumerate(self.bank_names):
            sel = np.where(names == nm)[0]
            if sel.size == 0:
                continue
            Mb = self.bank[self.bank_off[i]:self.bank_off[i + 1]]
            out[sel] = 1.0 - (emb[sel] @ Mb.T).max(axis=1)
        return out

    def read_speed(self, interior_crops):
        """-> (values, confidences). value -1 means 'could not read'."""
        if self.digits is None or len(interior_crops) == 0:
            return np.full(len(interior_crops), -1), np.zeros(len(interior_crops))
        import cv2
        s = self.digits.size
        batch = np.stack([cv2.resize(c, (s, s), interpolation=cv2.INTER_AREA)
                          for c in interior_crops])
        o = self.digits(batch)
        P = softmax(np.asarray(o["dig"], np.float32).reshape(len(batch), 3, 11), 2)
        d = P.argmax(2)
        c = P.max(2).min(1)
        vals = []
        for row in d:
            t = "".join("" if v == 10 else str(v) for v in row)
            vals.append(int(t) if t.isdigit() and t != "" else -1)
        return np.array(vals), c


if __name__ == "__main__":
    import sys, time, cv2
    m = SignModel()
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
             for _ in range(64)]
    t = time.time(); r = m.predict(crops); dt = time.time() - t
    print(f"{m.backend}: 64 crops in {dt*1000:.0f} ms "
          f"({dt/64*1000:.2f} ms/crop)")
    if m.backend == "onnx":
        m2 = SignModel(prefer_onnx=False, verbose=False)
        t = time.time(); m2.predict(crops); dt2 = time.time() - t
        print(f"numpy: 64 crops in {dt2*1000:.0f} ms "
              f"({dt2/64*1000:.2f} ms/crop)")
