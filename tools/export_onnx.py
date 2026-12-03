"""
export_onnx.py - turn the downloaded checkpoints into ONNX, on YOUR machine.

Run this on Windows (or anywhere with normal network and install rights).
The NeoVision sandbox can download a file but cannot install packages or
execute a pickled checkpoint, so this step has to happen where you are.

    python export_onnx.py --all
    python export_onnx.py --yolo yolo11n.pt
    python export_onnx.py --segformer ./segformer_b0  --midas midas_v21_small_256.pt

Everything lands in ./onnx_out, and the files go into NeoVision's weights/
folder under the names the adapters look for:

    yolo11n.onnx             nv/detect.py
    segformer_b0_ade.onnx    nv/semantic.py
    midas_small.onnx         nv/depth.py

Install only what you need:

    pip install ultralytics                 # YOLO export
    pip install transformers onnx           # SegFormer export
    pip install timm                        # MiDaS export (torch already needed)

Opset 12 is used for YOLO because onnxruntime on older CPUs handles it
best; SegFormer needs 13+ for its layer norms, and MiDaS 12 is fine.
"""
import argparse
import os
import sys

OUT = "onnx_out"


def _say(msg):
    print(f"[export] {msg}", flush=True)


MIN_BYTES = {"yolo11n.onnx": 4_000_000,
             "segformer_b0_ade.onnx": 10_000_000,
             "midas_small.onnx": 50_000_000}


def _verify(dst, kind):
    """An export is not successful because the function returned.

    Three things are checked, and each has gone wrong in practice: the
    file must exist, it must be a plausible size for that model (a
    truncated or weights-stripped export is small and silent), and it
    must actually load and run in onnxruntime. Without the third check an
    export with a bad opset passes every file test and fails at the first
    frame."""
    if dst is None:
        return False, "export function returned nothing"
    if not os.path.exists(dst):
        return False, f"no file at {dst}"
    n = os.path.getsize(dst)
    if n == 0:
        return False, "file is empty"
    # The size floor applies ONLY to the three models whose sizes are
    # known. A generic floor is wrong: it rejected this project's own
    # legitimate 0.3 MB spotnet.onnx when tried.
    want = MIN_BYTES.get(os.path.basename(dst), 0)
    if want and n < want:
        return False, (f"only {n/1e6:.1f} MB, expected at least "
                       f"{want/1e6:.0f} MB - the weights may not have been "
                       f"written into the graph")
    try:
        import numpy as np
        import onnxruntime as ort
        sess = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
        i = sess.get_inputs()[0]
        shape = [d if isinstance(d, int) else 1 for d in i.shape]
        out = sess.run(None, {i.name: np.zeros(shape, np.float32)})
        o = np.asarray(out[0])
        if not np.isfinite(o).all():
            return False, "runs but produces NaN or Inf"
        return True, (f"{n/1e6:.1f} MB, loads and runs, input "
                      f"{list(i.shape)} -> output {list(o.shape)}")
    except ImportError:
        return True, (f"{n/1e6:.1f} MB written; onnxruntime not installed "
                      f"here so the graph was NOT executed - run "
                      f"validate_onnx.py before trusting it")
    except Exception as e:
        return False, f"will not run: {type(e).__name__}: {e}"


def export_yolo(pt, imgsz=640, opset=12):
    """Ultralytics does the work; we just pin the options that matter.

    dynamic=False keeps a fixed 640x640 graph, which is both faster on CPU
    and what nv/detect.py's letterbox assumes. simplify=True folds the
    constant branches that otherwise cost real time on a 2-core CPU."""
    try:
        from ultralytics import YOLO
    except ImportError:
        _say("ultralytics not installed:  pip install ultralytics")
        return None
    _say(f"exporting {pt} at {imgsz}x{imgsz}, opset {opset}")
    m = YOLO(pt)
    path = m.export(format="onnx", opset=opset, imgsz=imgsz,
                    dynamic=False, simplify=True)
    dst = os.path.join(OUT, "yolo11n.onnx")
    os.replace(path, dst)
    _say(f"wrote {dst}")
    return dst


def export_segformer(src, size=512, opset=13):
    """src is the folder holding config.json + model.safetensors.

    The preprocessor_config.json that came with these weights says
    size 512, ImageNet mean/std, and reduce_labels true. The adapter
    hard-codes the same numbers so the two cannot drift apart."""
    try:
        import torch
        from transformers import SegformerForSemanticSegmentation
    except ImportError:
        _say("transformers not installed:  pip install transformers onnx")
        return None
    _say(f"loading SegFormer from {src}")
    m = SegformerForSemanticSegmentation.from_pretrained(src).eval()

    class Wrap(torch.nn.Module):
        """HuggingFace returns an object with .logits; ONNX wants a tensor.
        Also upsamples here so the graph emits a full-resolution mask and
        the runtime does not have to know the stride."""

        def __init__(self, m, size):
            super().__init__()
            self.m = m
            self.size = size

        def forward(self, x):
            lo = self.m(pixel_values=x).logits          # N,150,H/4,W/4
            return torch.nn.functional.interpolate(
                lo, size=(self.size, self.size), mode="bilinear",
                align_corners=False)

    d = torch.zeros(1, 3, size, size)
    dst = os.path.join(OUT, "segformer_b0_ade.onnx")
    torch.onnx.export(Wrap(m, size), d, dst, opset_version=opset,
                      input_names=["x"], output_names=["logits"],
                      do_constant_folding=True)
    _say(f"wrote {dst}")
    return dst


def export_midas(pt, size=256, opset=12):
    """MiDaS v2.1 small. The checkpoint is a plain state_dict, so the
    architecture has to come from the midas package or timm."""
    try:
        import torch
    except ImportError:
        _say("torch missing")
        return None
    net = None
    try:
        net = torch.hub.load("intel-isl/MiDaS", "MiDaS_small",
                             trust_repo=True)
        _say("architecture from torch.hub (intel-isl/MiDaS)")
    except Exception as e:
        _say(f"torch.hub failed ({str(e)[:70]}); trying the midas package")
        try:
            from midas.midas_net_custom import MidasNet_small
            net = MidasNet_small(None, features=64, backbone="efficientnet_lite3",
                                 exportable=True,
                                 non_negative=True,
                                 blocks={"expand": True})
        except Exception as e2:
            _say(f"could not build MiDaS: {str(e2)[:90]}")
            _say("install with:  pip install timm  "
                 "(and clone https://github.com/isl-org/MiDaS for midas/)")
            return None
    sd = torch.load(pt, map_location="cpu", weights_only=True)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing:
        _say(f"WARNING {len(missing)} missing keys, e.g. {list(missing)[:3]}")
    if unexpected:
        _say(f"WARNING {len(unexpected)} unexpected keys, "
             f"e.g. {list(unexpected)[:3]}")
    net.eval()
    d = torch.zeros(1, 3, size, size)
    dst = os.path.join(OUT, "midas_small.onnx")
    torch.onnx.export(net, d, dst, opset_version=opset,
                      input_names=["x"], output_names=["depth"],
                      do_constant_folding=True)
    _say(f"wrote {dst}")
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", nargs="?", const="yolo11n.pt")
    ap.add_argument("--segformer", nargs="?", const="./segformer_b0")
    ap.add_argument("--midas", nargs="?", const="midas_v21_small_256.pt")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    done = []
    if a.all or a.yolo:
        p = export_yolo(a.yolo or "yolo11n.pt", a.imgsz)
        done.append(("yolo11n.onnx", p))
    if a.all or a.segformer:
        p = export_segformer(a.segformer or "./segformer_b0")
        done.append(("segformer_b0_ade.onnx", p))
    if a.all or a.midas:
        p = export_midas(a.midas or "midas_v21_small_256.pt")
        done.append(("midas_small.onnx", p))
    if not done:
        ap.print_help()
        return 2
    print("\nsummary")
    failed = []
    for name, p in done:
        kind = name.split("_")[0].replace(".onnx", "")
        good, why = _verify(p, kind)
        if good:
            print(f"  OK    {name:26s} {why}")
        else:
            print(f"  FAIL  {name:26s} {why}")
            failed.append(name)
    if failed:
        print(f"\n{len(failed)} export(s) FAILED: {', '.join(failed)}")
        print("Nothing was faked and no placeholder was written. Fix the "
              "cause above and\nre-run; do not copy a failed export into "
              "weights/.")
        return 1
    print(f"\nAll exports verified. Now run:")
    print(f"  python tools\\validate_onnx.py {OUT}")
    print(f"Then copy the .onnx files into NeoVision's weights\\ folder.")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
