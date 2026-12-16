"""Sortis Edge in a Box: vision app.

Reads a camera (or a video file or RTSP stream), runs an object-detection
model on the CPU, and raises an event when a watched object enters the zone.
Everything happens on the edge site: only events and metrics leave it.

Settings (environment variables):
  APP_VERSION   label shown on screen and in metrics, e.g. "v1"
  MODEL         model file name in MODEL_DIR without .onnx, e.g. "yolox_nano"
  CLASSES       comma-separated objects to watch, e.g. "person" or "person,cell phone"
  VIDEO_SOURCE  "/dev/video0", a file path, or an rtsp:// URL
  ZONE          watched zone as x1,y1,x2,y2 fractions of the frame
  SCORE_MIN     minimum confidence, default 0.45
  PORT          web port, default 8080
"""
import json
import os
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import onnxruntime as ort
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
        "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
        "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
        "teddy bear", "hair drier", "toothbrush"]

VERSION = os.getenv("APP_VERSION", "v1")
MODEL = os.getenv("MODEL", "yolox_nano")
MODEL_DIR = os.getenv("MODEL_DIR", "/models")
CLASSES = [c.strip() for c in os.getenv("CLASSES", "person").split(",") if c.strip()]
SOURCE = os.getenv("VIDEO_SOURCE", "/dev/video0")
ZONE = [float(v) for v in os.getenv("ZONE", "0.5,0.15,0.95,0.95").split(",")]
SCORE_MIN = float(os.getenv("SCORE_MIN", "0.45"))
PORT = int(os.getenv("PORT", "8080"))
EVENT_COOLDOWN_S = float(os.getenv("EVENT_COOLDOWN_S", "5"))

unknown = [c for c in CLASSES if c not in COCO]
if unknown:
    raise SystemExit(f"unknown classes in CLASSES: {unknown}")
WATCH_IDS = {COCO.index(c) for c in CLASSES}

# ---- metrics -----------------------------------------------------------------
M_INFO = Gauge("edge_vision_info", "Running version of the vision app", ["version", "model", "classes"])
M_FRAMES = Counter("edge_vision_frames_total", "Frames analysed")
M_INFER = Histogram("edge_vision_inference_seconds", "Model inference time",
                    buckets=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2))
M_DETECT = Gauge("edge_vision_objects", "Watched objects in the current frame", ["object"])
M_ZONE = Gauge("edge_vision_zone_occupied", "1 while a watched object is in the zone")
M_EVENTS = Counter("edge_vision_zone_events_total", "Times a watched object entered the zone", ["object"])
M_FPS = Gauge("edge_vision_fps", "Frames analysed per second")
M_INFO.labels(VERSION, MODEL, ",".join(CLASSES)).set(1)


# ---- model ---------------------------------------------------------------------
class Detector:
    """YOLOX ONNX model (Apache-2.0, Megvii) with its standard pre- and post-processing."""

    def __init__(self, path):
        if not os.path.isfile(path):
            raise SystemExit(f"model file not found: {path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("CPU_THREADS", "2"))
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        _, _, self.h, self.w = self.input.shape
        self.grids, self.strides = self._grids()

    def _grids(self):
        grids, strides = [], []
        for s in (8, 16, 32):
            hs, ws = self.h // s, self.w // s
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            g = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(g)
            strides.append(np.full((*g.shape[:2], 1), s))
        return np.concatenate(grids, 1), np.concatenate(strides, 1)

    def __call__(self, frame):
        ih, iw = frame.shape[:2]
        r = min(self.h / ih, self.w / iw)
        resized = cv2.resize(frame, (int(iw * r), int(ih * r)), interpolation=cv2.INTER_LINEAR)
        padded = np.full((self.h, self.w, 3), 114, dtype=np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)

        out = self.session.run(None, {self.input.name: blob})[0][0]
        out[:, :2] = (out[:, :2] + self.grids[0]) * self.strides[0]
        out[:, 2:4] = np.exp(out[:, 2:4]) * self.strides[0]

        cls = out[:, 5:].argmax(1)
        score = out[:, 4] * out[np.arange(len(out)), 5 + cls]
        keep = score >= SCORE_MIN
        out, cls, score = out[keep], cls[keep], score[keep]
        if not len(out):
            return []
        boxes = np.stack([out[:, 0] - out[:, 2] / 2, out[:, 1] - out[:, 3] / 2, out[:, 2], out[:, 3]], 1) / r
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), SCORE_MIN, 0.45)
        result = []
        for i in np.array(idx).flatten():
            x, y, w, h = boxes[i]
            result.append({"cls": int(cls[i]), "name": COCO[int(cls[i])], "score": float(score[i]),
                           "box": [float(x), float(y), float(x + w), float(y + h)]})
        return result


# ---- shared state --------------------------------------------------------------
state = {"jpeg": None, "fps": 0.0, "last_frame_at": 0.0, "objects": {}, "in_zone": False,
         "events": deque(maxlen=20), "error": None}
lock = threading.Lock()


def camera_loop(latest):
    """Keep only the newest frame, so analysis never falls behind the camera."""
    src = int(SOURCE.replace("/dev/video", "")) if SOURCE.startswith("/dev/video") else SOURCE
    while True:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            state["error"] = f"cannot open video source {SOURCE}"
            time.sleep(2)
            continue
        state["error"] = None
        while True:
            ok, frame = cap.read()
            if not ok:
                if isinstance(src, str) and not src.startswith("rtsp"):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop a video file
                    continue
                break
            latest[0] = frame
        cap.release()
        time.sleep(1)


def in_zone(box, fw, fh):
    x1, y1, x2, y2 = ZONE[0] * fw, ZONE[1] * fh, ZONE[2] * fw, ZONE[3] * fh
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return x1 <= cx <= x2 and y1 <= cy <= y2


def analysis_loop(detector, latest):
    last_event_at, was_in_zone, times = 0.0, False, deque(maxlen=20)
    while True:
        frame = latest[0]
        if frame is None:
            time.sleep(0.05)
            continue
        latest[0] = None
        t0 = time.time()
        with M_INFER.time():
            dets = detector(frame)
        fh, fw = frame.shape[:2]
        watched = [d for d in dets if d["cls"] in WATCH_IDS]
        hits = [d for d in watched if in_zone(d["box"], fw, fh)]

        zx1, zy1, zx2, zy2 = int(ZONE[0] * fw), int(ZONE[1] * fh), int(ZONE[2] * fw), int(ZONE[3] * fh)
        zone_colour = (60, 60, 230) if hits else (80, 200, 240)
        cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), zone_colour, 2)
        cv2.putText(frame, "ZONE", (zx1 + 6, zy1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, zone_colour, 2)
        for d in watched:
            x1, y1, x2, y2 = map(int, d["box"])
            colour = (60, 60, 230) if d in hits else (195, 214, 61)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(frame, f'{d["name"]} {d["score"]:.2f}', (x1, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)

        now = time.time()
        if hits and not was_in_zone and now - last_event_at >= EVENT_COOLDOWN_S:
            last_event_at = now
            names = sorted({d["name"] for d in hits})
            for n in names:
                M_EVENTS.labels(n).inc()
            event = {"time": time.strftime("%H:%M:%S"), "objects": names, "version": VERSION}
            # One JSON line per event: the collector ships it to Grafana Cloud as a log.
            print(json.dumps({"event": "zone_entered", **event}), flush=True)
            with lock:
                state["events"].appendleft(event)
        was_in_zone = bool(hits)

        counts = {c: 0 for c in CLASSES}
        for d in watched:
            counts[d["name"]] += 1
        for c, n in counts.items():
            M_DETECT.labels(c).set(n)
        M_ZONE.set(1 if hits else 0)
        M_FRAMES.inc()
        times.append(time.time() - t0)
        fps = len(times) / sum(times) if times else 0.0
        M_FPS.set(fps)

        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with lock:
            state.update(jpeg=jpg.tobytes() if ok else state["jpeg"], fps=fps, last_frame_at=now,
                         objects=counts, in_zone=bool(hits))


# ---- web -----------------------------------------------------------------------
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Sortis edge vision</title>
<style>
body{margin:0;background:#0C1A24;color:#E9EFEC;font-family:system-ui,sans-serif}
header{display:flex;gap:24px;align-items:baseline;padding:16px 24px;border-bottom:1px solid #27475A}
h1{font-size:22px;margin:0}.v{color:#3DD6C3;font-weight:600}.muted{color:#9FB3BC}
main{display:grid;grid-template-columns:1fr 320px;gap:24px;padding:24px}
img{width:100%;border-radius:12px;background:#132633}
.card{background:#132633;border:1px solid #27475A;border-radius:12px;padding:16px;margin-bottom:16px}
#zoneAlert{display:none;background:#E5484D;color:#fff;font-weight:600;padding:12px 16px;border-radius:12px;margin-bottom:16px}
li{margin:4px 0}
</style></head><body>
<header><h1>Sortis edge site: vision</h1><span>Version <span class="v" id="ver"></span></span>
<span class="muted" id="model"></span><span class="muted" id="fps"></span></header>
<main><div><img src="/stream" alt="Live camera with detections"></div>
<div><div id="zoneAlert">Object in the zone</div>
<div class="card"><b>Watching</b><ul id="objs"></ul></div>
<div class="card"><b>Recent events</b><ul id="events"></ul></div>
<div class="card muted" id="note"></div></div></main>
<script>
async function tick(){try{const s=await (await fetch('/status')).json();
const $=id=>document.getElementById(id);
$('ver').textContent=s.version;$('model').textContent='Model '+s.model;$('fps').textContent=s.fps.toFixed(1)+' fps on CPU';
$('zoneAlert').style.display=s.in_zone?'block':'none';
$('objs').innerHTML=Object.entries(s.objects).map(([k,v])=>'<li>'+k+': '+v+'</li>').join('');
$('events').innerHTML=s.events.map(e=>'<li>'+e.time+' '+e.objects.join(', ')+'</li>').join('')||'<li class="muted">None yet</li>';
$('note').textContent=s.error||'Video stays on this site. Only events and metrics are sent.';}catch(e){console.error(e)}}
setInterval(tick,1000);tick();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/status":
            with lock:
                s = {"version": VERSION, "model": MODEL, "fps": state["fps"], "objects": state["objects"],
                     "in_zone": state["in_zone"], "events": list(state["events"]), "error": state["error"]}
            self._send(200, json.dumps(s).encode(), "application/json")
        elif self.path == "/metrics":
            self._send(200, generate_latest(), CONTENT_TYPE_LATEST)
        elif self.path == "/healthz":
            fresh = time.time() - state["last_frame_at"] < 15
            self._send(200 if fresh else 503, b"ok" if fresh else b"no recent frames", "text/plain")
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with lock:
                        jpg = state["jpeg"]
                    if jpg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self._send(404, b"not found", "text/plain")


def main():
    detector = Detector(os.path.join(MODEL_DIR, MODEL + ".onnx"))
    print(json.dumps({"event": "started", "version": VERSION, "model": MODEL, "classes": CLASSES,
                      "source": SOURCE}), flush=True)
    latest = [None]
    threading.Thread(target=camera_loop, args=(latest,), daemon=True).start()
    threading.Thread(target=analysis_loop, args=(detector, latest), daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
