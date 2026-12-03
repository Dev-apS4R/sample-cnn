"""
validate_onnx.py - check an exported model before trusting it.

An export that "succeeded" can still be wrong: the wrong input size, a
dynamic axis the runtime will not fold, an output laid out the opposite
way round from what the adapter expects. Each of those fails silently
and looks like a bad model rather than a bad export.

This checks what can be checked without labels, and measures latency on
the machine it runs on - which is the only honest way to know whether a
model is usable on your laptop. Estimating that from parameter counts is
how people end up with a 3-second-per-frame pipeline.

    python validate_onnx.py onnx_out
    python validate_onnx.py weights/yolo11n.onnx --expect yolo

Exit status is non-zero if any model fails a hard check, so this can sit
in a build step.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

# What each adapter in NeoVision expects to receive. Keeping it here means
# a mismatch is caught at export time rather than at 2am in the pipeline.
EXPECT = {
    "yolo": {
        "input": (1, 3, 640, 640),
        "out_rank": 3,
        "note": "(1, 4+nc, anchors) or (1, anchors, 4+nc); no objectness "
                "channel on v8/v11",
        "adapter": "nv/detect.py"},
    "segformer": {
        "input": (1, 3, 512, 512),
        "out_rank": 4,
        "note": "(1, 150, 512, 512) logits over ADE20K classes",
        "adapter": "nv/semantic.py"},
    "midas": {
        "input": (1, 3, 256, 256),
        "out_rank": 3,
        "note": "(1, H, W) RELATIVE inverse depth - not metres",
        "adapter": "nv/depth.py"},
}


def guess_kind(path):
    b = os.path.basename(path).lower()
    for k in EXPECT:
        if k in b or (k == "yolo" and "yolo" in b):
            return k
    return None


def check(path, kind=None, runs=8, warmup=3, threads=0):
    import onnxruntime as ort
    r = {"file": os.path.basename(path),
         "size_mb": round(os.path.getsize(path) / 1e6, 1),
         "kind": kind or guess_kind(path), "ok": True, "problems": []}
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    t0 = time.perf_counter()
    try:
        s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    except Exception as e:
        r["ok"] = False
        r["problems"].append(f"will not load: {type(e).__name__}: {e}")
        return r
    r["load_seconds"] = round(time.perf_counter() - t0, 2)

    inp = s.get_inputs()[0]
    r["input_name"] = inp.name
    r["input_shape"] = list(inp.shape)
    dyn = [i for i, d in enumerate(inp.shape) if not isinstance(d, int)]
    if dyn:
        r["problems"].append(
            f"dynamic input axes {dyn} - works, but fixed shapes are "
            f"faster on CPU; re-export with dynamic=False")

    shape = [d if isinstance(d, int) else
             (EXPECT.get(r["kind"], {}).get("input", (1, 3, 640, 640))[i]
              if r["kind"] in EXPECT else 1)
             for i, d in enumerate(inp.shape)]
    exp = EXPECT.get(r["kind"])
    if exp and tuple(shape) != tuple(exp["input"]):
        r["problems"].append(
            f"input {tuple(shape)} but {exp['adapter']} expects "
            f"{exp['input']}")

    x = np.random.rand(*shape).astype(np.float32)
    try:
        out = s.run(None, {inp.name: x})
    except Exception as e:
        r["ok"] = False
        r["problems"].append(f"inference failed: {type(e).__name__}: {e}")
        return r
    r["outputs"] = [list(np.asarray(o).shape) for o in out]
    o0 = np.asarray(out[0])
    if exp and o0.ndim != exp["out_rank"]:
        r["problems"].append(
            f"output rank {o0.ndim}, expected {exp['out_rank']} "
            f"- {exp['note']}")
    if not np.isfinite(o0).all():
        r["ok"] = False
        r["problems"].append("output contains NaN or Inf")

    # sanity on value ranges, which catches a normalisation mismatch
    r["output_range"] = [round(float(o0.min()), 3), round(float(o0.max()), 3)]
    if r["kind"] == "midas" and float(o0.min()) < -1e3:
        r["problems"].append("depth output has large negatives - check the "
                             "export wrapper")

    # latency, measured, with warm-up. The first calls pay allocation.
    for _ in range(warmup):
        s.run(None, {inp.name: x})
    t0 = time.perf_counter()
    for _ in range(runs):
        s.run(None, {inp.name: x})
    ms = (time.perf_counter() - t0) / runs * 1000
    r["ms_per_frame"] = round(ms, 1)
    r["fps"] = round(1000.0 / max(ms, 1e-9), 2)
    r["threads"] = threads or "default"
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="an .onnx file or a folder of them")
    ap.add_argument("--expect", default=None,
                    help="yolo | segformer | midas")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    files = ([a.path] if a.path.endswith(".onnx")
             else sorted(glob.glob(os.path.join(a.path, "*.onnx"))))
    if not files:
        print(f"no .onnx files at {a.path}")
        return 2
    print(f"{'file':30s} {'in':>20s} {'ms':>8s} {'fps':>7s}  status")
    print("-" * 82)
    rows = []
    bad = 0
    for f in files:
        r = check(f, a.expect, threads=a.threads)
        rows.append(r)
        st = "OK" if r["ok"] and not r["problems"] else (
            "FAIL" if not r["ok"] else "WARN")
        if not r["ok"]:
            bad += 1
        print(f"{r['file'][:30]:30s} {str(r.get('input_shape','?')):>20s} "
              f"{r.get('ms_per_frame','-'):>8} {r.get('fps','-'):>7}  {st}")
        for p in r["problems"]:
            print(f"    - {p}")
        if r.get("outputs"):
            print(f"    output {r['outputs']}  range {r['output_range']}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=2)
        print(f"\nwritten to {a.json}")
    print("\nLatency above is measured on THIS machine with warm-up. "
          "Run it on the\nlaptop you will actually use - that number is the "
          "one that decides the\nprofile, and it cannot be estimated from "
          "parameter counts.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
