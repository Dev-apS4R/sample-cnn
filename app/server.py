"""
NeoVision console - the local app.

Standard library only. No Flask, no node, no CDN, nothing to install and
nothing fetched at run time, because the machine this is for is offline and
has fought with dependencies before. Start it and it opens a browser at a
local page; the page talks to this process over plain HTTP on localhost.

    python app/server.py               start, open the browser
    python app/server.py --port 8777 --dir /path/to/videos

Three things here are less obvious than they look:

  Range requests.  HTML5 video cannot seek unless the server honours
  Range, and the whole console is built on seeking to the moment of a
  fault. SimpleHTTPRequestHandler does not do it, so it is implemented.

  Analysis runs in a worker thread and reports progress through a shared
  dict. A 10-minute clip takes minutes; a request that blocks that long is
  a dead browser tab.

  Nothing is recomputed for the UI. The analysis writes one JSON and the
  page renders it, so reopening a finished clip is instant and the result
  can be moved to another machine with the video.
"""
import json
import os
import posixpath
import re
import socketserver
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

VIDEO_DIR = os.path.join(ROOT, "videos")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm")
MIME = {".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm",
        ".mov": "video/quicktime", ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska", ".html": "text/html; charset=utf-8",
        ".js": "text/javascript", ".css": "text/css",
        ".json": "application/json", ".svg": "image/svg+xml",
        ".png": "image/png"}

JOBS = {}
JOBS_LOCK = threading.Lock()


def result_path(video_path):
    return os.path.splitext(video_path)[0] + ".nv.json"


# Browsers decode a narrow set of codecs. OpenCV writes MPEG-4 Part 2 by
# default and Chrome will not play it, and plenty of cameras and converters
# produce something equally unplayable - so the console would show a black
# box and no obvious reason. The analysis itself does not care (it decodes
# through OpenCV), so this only affects the preview: if ffmpeg is on the
# machine, a browser-friendly copy is made once and cached beside the
# original; if it is not, the page is told why and the analysis still runs.
PLAYABLE = {"h264", "avc1", "vp8", "vp9", "av1", "theora"}
_PROBE_CACHE = {}


def _ffmpeg(name="ffmpeg"):
    from shutil import which
    return which(name)


def video_codec(path):
    if path in _PROBE_CACHE:
        return _PROBE_CACHE[path]
    codec = None
    if _ffmpeg("ffprobe"):
        import subprocess
        try:
            out = subprocess.run(
                [_ffmpeg("ffprobe"), "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=codec_name", "-of",
                 "default=nw=1:nk=1", path],
                capture_output=True, text=True, timeout=25)
            codec = (out.stdout or "").strip().split("\n")[0] or None
        except Exception:
            codec = None
    _PROBE_CACHE[path] = codec
    return codec


def preview_path(video_path):
    base, _ = os.path.splitext(video_path)
    return base + ".preview.mp4"


def playable_path(video_path):
    """The file the browser should be given. Transcodes once if needed."""
    codec = video_codec(video_path)
    if codec is None or codec.lower() in PLAYABLE:
        return video_path, codec, None
    pv = preview_path(video_path)
    if os.path.exists(pv) and os.path.getsize(pv) > 1024:
        return pv, codec, None
    ff = _ffmpeg()
    if not ff:
        return video_path, codec, (
            f"This clip is {codec}, which browsers cannot play, and ffmpeg "
            f"was not found to convert a preview copy. Analysis still works "
            f"- only the picture here is affected.")
    import subprocess
    try:
        subprocess.run([ff, "-y", "-v", "error", "-i", video_path,
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        "-an", pv], check=True, timeout=1800)
        return pv, codec, None
    except Exception as e:
        return video_path, codec, f"could not convert a preview copy: {e}"


def safe_in_dir(name):
    """Keep requests inside the video directory. A console that serves any
    path on the machine because a filename contained .. is a different kind
    of program."""
    name = urllib.parse.unquote(name or "")
    name = posixpath.normpath("/" + name.replace("\\", "/")).lstrip("/")
    p = os.path.abspath(os.path.join(VIDEO_DIR, name))
    if not p.startswith(os.path.abspath(VIDEO_DIR) + os.sep) and \
            p != os.path.abspath(VIDEO_DIR):
        return None
    return p


def list_videos():
    os.makedirs(VIDEO_DIR, exist_ok=True)
    out = []
    for n in sorted(os.listdir(VIDEO_DIR)):
        p = os.path.join(VIDEO_DIR, n)
        if not os.path.isfile(p) or not n.lower().endswith(VIDEO_EXT):
            continue
        if n.lower().endswith(".preview.mp4"):
            continue                      # a generated preview, not a clip
        r = result_path(p)
        item = {"name": n, "size": os.path.getsize(p),
                "analysed": os.path.exists(r)}
        if item["analysed"]:
            try:
                d = json.load(open(r, encoding="utf-8"))
                item["score"] = d["report"]["percent"]
                item["passed"] = d["report"]["passed"]
                item["faults"] = sum(d["report"]["counts"].values())
                item["duration"] = d["video"].get("duration")
            except Exception:
                item["analysed"] = False
        out.append(item)
    return out


def scene_path(video):
    return os.path.splitext(result_path(video))[0] + ".scene.json"


def run_scene(job_id, video, opts):
    """The fused pipeline, from the console.

    Which models run is chosen here rather than always-on: the audit found
    analyse() building every model before the first frame regardless of
    need, which on an 8 GB laptop is not free."""
    try:
        from nv.config import Config, profile
        from nv.scene import analyse

        with JOBS_LOCK:
            JOBS[job_id].update(frac=0.02, msg="probing", done=False,
                                error=None)
        cfg = profile(opts.get("profile", "balanced"))
        cfg.signs.enabled = bool(opts.get("signs", True))
        cfg.lane.enabled = bool(opts.get("lane", True))
        cfg.lane.seg_enabled = bool(opts.get("seg", True))
        cfg.objects.enabled = bool(opts.get("objects", False))
        cfg.semantic.enabled = bool(opts.get("semantic", False))
        cfg.depth.enabled = bool(opts.get("depth", False))
        cfg.depth.ground_plane = bool(opts.get("ground", True))
        cfg.tracking.enabled = bool(opts.get("tracking", True))
        if opts.get("stride"):
            cfg.input.stride = int(opts["stride"])

        def prog(frac, msg):
            with JOBS_LOCK:
                JOBS[job_id].update(frac=frac, msg=msg)

        with JOBS_LOCK:
            JOBS[job_id].update(frac=0.1, msg="running models")
        summary, _ = analyse(video, cfg,
                             seconds=opts.get("seconds"),
                             out=scene_path(video), verbose=False)
        with JOBS_LOCK:
            JOBS[job_id].update(frac=1.0, done=True,
                                msg=f"{summary['frames_analysed']} frames, "
                                    f"{len(summary['scene_events'])} events")
    except Exception as e:
        import traceback
        traceback.print_exc()
        with JOBS_LOCK:
            JOBS[job_id].update(done=True, error=f"{type(e).__name__}: {e}")


def drive_path(video):
    return os.path.splitext(result_path(video))[0] + ".drive.json"


def run_drive(job_id, video, opts):
    """Model A over a recording.

    It cannot steer a video that has already been filmed, so what this
    records is the lane estimate and the steering the controller WOULD
    command at each frame. That is the honest thing to show for footage;
    the closed-loop proof is a separate run where the model does steer."""
    import math

    import cv2

    from nv.control import Vehicle, stanley, target_speed
    from nv.drivenet import Driver

    try:
        with JOBS_LOCK:
            JOBS[job_id].update(frac=0.0, msg="loading drive model",
                                done=False, error=None)
        drv = Driver()
        veh = Vehicle()
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            raise RuntimeError("cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, int(opts.get("stride", 2)))
        limit = opts.get("seconds")
        rows = []
        sm_e = sm_p = 0.0
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if limit and i / fps > float(limit):
                break
            if i % stride == 0:
                r = drv(frame)
                sm_e = 0.72 * sm_e + 0.28 * r["e"]
                sm_p = 0.72 * sm_p + 0.28 * r["psi"]
                steer = stanley(sm_e, sm_p, 10.0, max_steer=veh.max_steer)
                vt = target_speed(r["kappa"], r["free"], v_max=14.0)
                rows.append({
                    "t": round(i / fps, 3),
                    "e": round(sm_e, 3), "psi": round(sm_p, 4),
                    "kappa": round(r["kappa"], 5),
                    "free": round(r["free"], 1),
                    "steer": round(math.degrees(steer), 2),
                    "v": round(vt * 3.6, 1),
                    "lane": round(r["lane_conf"], 3),
                    "slot": round(r["slot_conf"], 3),
                    "sx": round(r["slot_x"], 2),
                    "sy": round(r["slot_y"], 2)})
                if total and i % (stride * 20) == 0:
                    with JOBS_LOCK:
                        JOBS[job_id].update(
                            frac=min(0.99, i / max(total, 1)),
                            msg=f"frame {i}/{total}")
            i += 1
        cap.release()
        with open(drive_path(video), "w") as fh:
            json.dump({"fps": fps, "stride": stride, "rows": rows}, fh)
        with JOBS_LOCK:
            JOBS[job_id].update(frac=1.0, msg=f"{len(rows)} frames",
                                done=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        with JOBS_LOCK:
            JOBS[job_id].update(done=True, error=f"{type(e).__name__}: {e}")


def run_job(job_id, video, opts):
    from nv import analyze as AZ

    def prog(frac, msg):
        with JOBS_LOCK:
            JOBS[job_id].update(frac=float(frac), msg=str(msg))
    try:
        with JOBS_LOCK:
            JOBS[job_id].update(frac=0.0, msg="starting", done=False,
                                error=None)
        ref = None
        if opts.get("speed_kmh") and opts.get("speed_at") is not None:
            ref = {"kmh": float(opts["speed_kmh"]),
                   "t": float(opts["speed_at"])}
        AZ.analyse(video, result_path(video),
                   stride=int(opts.get("stride", 2)),
                   conf=float(opts.get("conf", AZ.CONF_MIN)),
                   hfov=float(opts.get("hfov", 95.0)),
                   drive_side=opts.get("side", "left"),
                   speed_ref=ref,
                   use_spotter=bool(opts.get("detector", True)),
                   spot_thr=float(opts.get("spot_thr", 0.30)),
                   spot_scales=tuple(opts.get("spot_scales",
                                              (1.0, 1.5, 2.0))),
                   max_seconds=(float(opts["seconds"])
                                if opts.get("seconds") else None),
                   progress=prog, verbose=False)
        with JOBS_LOCK:
            JOBS[job_id].update(frac=1.0, msg="done", done=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        with JOBS_LOCK:
            JOBS[job_id].update(done=True, error=f"{type(e).__name__}: {e}")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "NeoVision"

    def log_message(self, fmt, *a):
        if os.environ.get("NV_VERBOSE"):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % a))

    # ------------------------------------------------------------ helpers
    def _send(self, code, body=b"", ctype="application/json", extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj), "application/json")

    def _file(self, path, ctype=None):
        if not os.path.exists(path):
            return self._send(404, b"not found", "text/plain")
        ctype = ctype or MIME.get(os.path.splitext(path)[1].lower(),
                                  "application/octet-stream")
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng.strip())
            if m:
                a, b = m.group(1), m.group(2)
                start = int(a) if a else 0
                end = int(b) if b else size - 1
                end = min(end, size - 1)
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                n = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(n))
                self.end_headers()
                with open(path, "rb") as fh:
                    fh.seek(start)
                    left = n
                    while left > 0:
                        chunk = fh.read(min(262144, left))
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError):
                            return
                        left -= len(chunk)
                return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(262144)
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return

    # ----------------------------------------------------------------- GET
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        p = u.path

        if p in ("/", "/index.html"):
            return self._file(os.path.join(HERE, "index.html"),
                              "text/html; charset=utf-8")
        if p == "/api/files":
            return self._json({"dir": VIDEO_DIR, "files": list_videos()})
        if p == "/api/result":
            v = safe_in_dir(q.get("file", [""])[0])
            if not v:
                return self._json({"error": "bad path"}, 400)
            r = result_path(v)
            if not os.path.exists(r):
                return self._json({"error": "not analysed"}, 404)
            return self._file(r, "application/json")
        if p == "/api/progress":
            jid = q.get("id", [""])[0]
            with JOBS_LOCK:
                j = dict(JOBS.get(jid, {"error": "no such job", "done": True}))
            return self._json(j)
        if p == "/media":
            v = safe_in_dir(q.get("file", [""])[0])
            if not v or not os.path.exists(v):
                return self._send(404, b"no video", "text/plain")
            served, codec, note = playable_path(v)
            return self._file(served, "video/mp4")
        if p == "/api/playable":
            v = safe_in_dir(q.get("file", [""])[0])
            if not v or not os.path.exists(v):
                return self._json({"error": "not found"}, 404)
            served, codec, note = playable_path(v)
            return self._json({"codec": codec, "converted": served != v,
                               "note": note})
        if p == "/api/scene":
            v = safe_in_dir(q.get("file", [""])[0])
            if not v:
                return self._json({"error": "bad path"}, 400)
            d = scene_path(v)
            if not os.path.exists(d):
                return self._json({"error": "not analysed"}, 404)
            return self._file(d, "application/json")
        if p == "/api/drive":
            v = safe_in_dir(q.get("file", [""])[0])
            if not v:
                return self._json({"error": "bad path"}, 400)
            d = drive_path(v)
            if not os.path.exists(d):
                return self._json({"error": "not driven"}, 404)
            return self._file(d, "application/json")
        if p == "/api/status":
            try:
                from nv.infer import WEIGHTS
                have = {n: os.path.exists(os.path.join(WEIGHTS, n))
                        for n in ("signnet.npz", "digitnet.npz",
                                  "lightnet.npz", "spotnet.onnx",
                                  "spotnet.pt")}
                meta = {}
                mp = os.path.join(WEIGHTS, "signnet_metrics.json")
                if os.path.exists(mp):
                    meta = json.load(open(mp))
                rb = os.path.join(WEIGHTS, "real_benchmark.json")
                if os.path.exists(rb):
                    meta["real"] = json.load(open(rb))
            except Exception as e:
                have, meta = {}, {"error": str(e)}
            return self._json({"weights": have, "metrics": meta})
        return self._send(404, b"not found", "text/plain")

    # ---------------------------------------------------------------- POST
    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""

        if u.path == "/api/upload":
            name = os.path.basename(q.get("name", ["upload.mp4"])[0])
            if not name.lower().endswith(VIDEO_EXT):
                return self._json({"error": "unsupported file type"}, 400)
            dest = safe_in_dir(name)
            if not dest:
                return self._json({"error": "bad name"}, 400)
            os.makedirs(VIDEO_DIR, exist_ok=True)
            with open(dest, "wb") as fh:
                fh.write(body)
            return self._json({"ok": True, "name": name, "size": len(body)})

        if u.path == "/api/analyse":
            try:
                opts = json.loads(body or b"{}")
            except Exception:
                opts = {}
            v = safe_in_dir(opts.get("file", ""))
            if not v or not os.path.exists(v):
                return self._json({"error": "video not found"}, 404)
            jid = f"j{int(time.time()*1000)}"
            with JOBS_LOCK:
                JOBS[jid] = {"frac": 0.0, "msg": "queued", "done": False,
                             "error": None, "file": os.path.basename(v)}
            threading.Thread(target=run_job, args=(jid, v, opts),
                             daemon=True).start()
            return self._json({"id": jid})

        if u.path == "/api/scene":
            try:
                opts = json.loads(body or b"{}")
            except Exception:
                opts = {}
            v = safe_in_dir(opts.get("file", ""))
            if not v or not os.path.exists(v):
                return self._json({"error": "video not found"}, 404)
            jid = f"s{int(time.time()*1000)}"
            with JOBS_LOCK:
                JOBS[jid] = {"frac": 0.0, "msg": "queued", "done": False,
                             "error": None, "file": os.path.basename(v)}
            threading.Thread(target=run_scene, args=(jid, v, opts),
                             daemon=True).start()
            return self._json({"id": jid})

        if u.path == "/api/drive":
            try:
                opts = json.loads(body or b"{}")
            except Exception:
                opts = {}
            v = safe_in_dir(opts.get("file", ""))
            if not v or not os.path.exists(v):
                return self._json({"error": "video not found"}, 404)
            from nv.infer import WEIGHTS
            if not os.path.exists(os.path.join(
                    os.path.dirname(WEIGHTS), "models", "drivenet.pt")) \
               and not os.path.exists(os.path.join(WEIGHTS, "drivenet.pt")):
                pass
            jid = f"d{int(time.time()*1000)}"
            with JOBS_LOCK:
                JOBS[jid] = {"frac": 0.0, "msg": "queued", "done": False,
                             "error": None, "file": os.path.basename(v)}
            threading.Thread(target=run_drive, args=(jid, v, opts),
                             daemon=True).start()
            return self._json({"id": jid})

        if u.path == "/api/delete":
            try:
                opts = json.loads(body or b"{}")
            except Exception:
                opts = {}
            v = safe_in_dir(opts.get("file", ""))
            if not v or not os.path.exists(v):
                return self._json({"error": "not found"}, 404)
            r = result_path(v)
            if os.path.exists(r):
                os.remove(r)
            return self._json({"ok": True})
        return self._json({"error": "unknown endpoint"}, 404)


def main():
    global VIDEO_DIR
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8731)
    ap.add_argument("--dir", default=VIDEO_DIR)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    VIDEO_DIR = os.path.abspath(a.dir)
    os.makedirs(VIDEO_DIR, exist_ok=True)
    url = f"http://127.0.0.1:{a.port}/"
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    print(f"NeoVision console  ->  {url}")
    print(f"videos: {VIDEO_DIR}")
    print("ctrl-c to stop")
    if not a.no_browser:
        try:
            import webbrowser
            threading.Timer(0.8, lambda: webbrowser.open(url)).start()
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
