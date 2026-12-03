"""
package - assemble the deliverable.

Ships the runtime, the weights and the console; leaves out the 1 GB of
cached training crops, which are reproducible from a seed in twenty
minutes and are not worth carrying. The PyTorch checkpoints DO go in,
because fine-tuning resumes from them and that is the whole upgrade path.
"""
import os
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))


def stage(dest):
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    for d in ("nv", "app"):
        shutil.copytree(os.path.join(ROOT, d), os.path.join(dest, d),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    os.makedirs(os.path.join(dest, "weights"), exist_ok=True)
    wsrc = os.path.join(ROOT, "weights")
    n_w = 0
    if os.path.isdir(wsrc):
        for f in sorted(os.listdir(wsrc)):
            if f.endswith((".npz", ".onnx", ".json", ".pt")):
                if f == "real.npz":
                    continue        # cached source imagery, not a weight
                shutil.copy(os.path.join(wsrc, f),
                            os.path.join(dest, "weights", f))
                n_w += 1
    os.makedirs(os.path.join(dest, "videos"), exist_ok=True)
    for name in ("test_drive.mp4", "game_drive.mp4"):
        demo = os.path.join(ROOT, "videos", name)
        if os.path.exists(demo):
            shutil.copy(demo, os.path.join(dest, "videos", name))
    tr = os.path.join(ROOT, "out", "test_drive_truth.json")
    if os.path.exists(tr):
        shutil.copy(tr, os.path.join(dest, "videos", "test_drive_truth.json"))
    # ship the demo clip's result too, so the console opens with something
    # on screen instead of an empty panel on first launch
    rj = os.path.join(ROOT, "videos", "test_drive.nv.json")
    if os.path.exists(rj):
        shutil.copy(rj, os.path.join(dest, "videos", "test_drive.nv.json"))

    os.makedirs(os.path.join(dest, "docs"), exist_ok=True)
    for f, newname in (("signs_sheet.png", "every_sign_class.png"),
                       ("light_sheet.png", "traffic_light_training.png"),
                       ("aug_sheet.png", "training_crops.png"),
                       ("beamng_signs.png", "seawoods_map_signs.png"),
                       ("detector_examples.png", "detector_on_real_roads.png"),
                       ("ui_main.png", "console.png")):
        p = os.path.join(ROOT, "out", f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(dest, "docs", newname))

    for f in ("README.md", "MODEL_CARD.md", "MODEL_A.md",
              "DATA_SOURCES.md",
              "requirements.txt",
              "reexport.py", "package.py", "run_console.sh",
              "Launch NeoVision Console.bat", "setup.bat",
              "Analyse a video.bat"):
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(dest, f))
    open(os.path.join(dest, "videos", "PUT VIDEOS HERE.txt"), "w").write(
        "Drop dash-cam clips in this folder, or drag them onto the console "
        "window.\nResults are written alongside each clip as <name>.nv.json.\n")
    return n_w


def zip_dir(src, out_zip):
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=6) as z:
        for root, dirs, files in os.walk(src):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.join(
                    os.path.basename(src), os.path.relpath(p, src)))
    return os.path.getsize(out_zip)


if __name__ == "__main__":
    dest = sys.argv[1] if len(sys.argv) > 1 else "/tmp/NeoVision"
    n_w = stage(dest)
    size = zip_dir(dest, dest + ".zip")
    total = sum(os.path.getsize(os.path.join(r, f))
                for r, _, fs in os.walk(dest) for f in fs)
    print(f"staged {dest}  ({total/1e6:.1f} MB, {n_w} weight files)")
    print(f"zipped {dest}.zip  ({size/1e6:.1f} MB)")
