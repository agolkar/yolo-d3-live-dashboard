#!/usr/bin/env python3
"""Jetson webcam -> YOLO (TensorRT, GPU) or D3 decisions -> D3.js dashboard in the browser.

Runs on the system Python with only what JetPack already ships:
TensorRT, OpenCV, numpy, and the standard library web server.
D3 decisions (vLLM Semantic Router, Decision 3.0) come from a separate worker
process, d3_server.py, that ./demo.sh starts on 127.0.0.1:8899.

    python3 app.py            # then open http://<jetson-ip>:8080

Settings (environment variables): CAM, CAM_W, CAM_H, CAM_FPS, HOST, PORT, ENGINE,
CONF, IOU, STREAM_W, JPEG_Q, D3_URL, D3_IMG_W.
"""
import base64
import ctypes
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import tensorrt as trt

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
CAM = os.environ.get("CAM", "/dev/video0")
CAM_W = int(os.environ.get("CAM_W", 1280))
CAM_H = int(os.environ.get("CAM_H", 720))
CAM_FPS = int(os.environ.get("CAM_FPS", 30))
HOST = os.environ.get("HOST", "0.0.0.0")   # 127.0.0.1: reachable only from the Jetson itself (e.g. via an SSH tunnel)
PORT = int(os.environ.get("PORT", 8080))
ENGINE = os.environ.get("ENGINE", os.path.join(HERE, "models", "yolo26n_fp32.engine"))
CONF = float(os.environ.get("CONF", 0.35))
IOU = float(os.environ.get("IOU", 0.45))
STREAM_W = int(os.environ.get("STREAM_W", 960))
JPEG_Q = int(os.environ.get("JPEG_Q", 70))
MODEL_NAME = os.environ.get("MODEL_NAME", "YOLO26n")
D3_URL = os.environ.get("D3_URL", "http://127.0.0.1:8899")
D3_IMG_W = int(os.environ.get("D3_IMG_W", 640))
D3_QUESTIONS = os.path.join(HERE, "d3_questions.json")
STATE = {"mode": "yolo"}   # "yolo" (detection) or "d3" (decisions), switched from the dashboard

COCO = [c.replace("_", " ") for c in (
    "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant "
    "stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe "
    "backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat "
    "baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl "
    "banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant "
    "bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink "
    "refrigerator book clock vase scissors teddy_bear hair_drier toothbrush").split()]
assert len(COCO) == 80


# --------------------------------------------------------------------------- GPU detector
class TrtYolo:
    """YOLO detector running a serialized TensorRT engine; CUDA memory via ctypes."""

    H2D, D2H = 1, 2

    def __init__(self, engine_path):
        cr = self.cr = ctypes.CDLL("libcudart.so")
        cr.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        cr.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        cr.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                       ctypes.c_int, ctypes.c_void_p]
        cr.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        cr.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]

        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"could not load TensorRT engine {engine_path}")
        self.ctx = self.engine.create_execution_context()
        self.stream = ctypes.c_void_p()
        self._ck(cr.cudaStreamCreate(ctypes.byref(self.stream)))

        # Pinned (page-locked) host buffers make the CPU<->GPU copies fast.
        self.host, self.dev = {}, {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            nbytes = int(np.prod(shape)) * dtype.itemsize
            hptr, dptr = ctypes.c_void_p(), ctypes.c_void_p()
            self._ck(cr.cudaHostAlloc(ctypes.byref(hptr), nbytes, 0))
            self._ck(cr.cudaMalloc(ctypes.byref(dptr), nbytes))
            buf = (ctypes.c_byte * nbytes).from_address(hptr.value)
            self.host[name] = np.frombuffer(buf, dtype=dtype).reshape(shape)
            self.dev[name] = dptr
            self.ctx.set_tensor_address(name, dptr.value)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inp = name
            else:
                self.out = name
        self.in_h, self.in_w = self.host[self.inp].shape[2:]
        self.host[self.inp][:] = 114 / 255.0   # letterbox padding gray; only the image area is rewritten
        self._geom = None

    @staticmethod
    def _ck(err):
        if err != 0:
            raise RuntimeError(f"CUDA error {err}")

    def infer(self):
        """Run the engine on what is in the pinned input buffer; returns the pinned output buffer."""
        cr, i, o = self.cr, self.inp, self.out
        self._ck(cr.cudaMemcpyAsync(self.dev[i], self.host[i].ctypes.data,
                                    self.host[i].nbytes, self.H2D, self.stream))
        if not self.ctx.execute_async_v3(self.stream.value):
            raise RuntimeError("TensorRT inference failed")
        self._ck(cr.cudaMemcpyAsync(self.host[o].ctypes.data, self.dev[o],
                                    self.host[o].nbytes, self.D2H, self.stream))
        self._ck(cr.cudaStreamSynchronize(self.stream))
        return self.host[o]

    def detect(self, frame):
        """Return [(label, conf, x1, y1, x2, y2)] with coordinates normalized to 0..1."""
        h, w = frame.shape[:2]
        if self._geom is None or self._geom[0] != (w, h):
            r = min(self.in_w / w, self.in_h / h)
            nw, nh = round(w * r), round(h * r)
            px, py = (self.in_w - nw) // 2, (self.in_h - nh) // 2
            self.host[self.inp][:] = 114 / 255.0
            self._geom = ((w, h), r, nw, nh, px, py)
        _, r, nw, nh, px, py = self._geom

        # Letterbox + BGR->RGB + HWC->CHW + /255, written straight into the pinned input buffer.
        small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        roi = self.host[self.inp][0, :, py:py + nh, px:px + nw]
        for c, ch in enumerate(reversed(cv2.split(small))):
            np.multiply(ch, np.float32(1 / 255.0), out=roi[c], dtype=np.float32)

        out = self.infer()[0]                       # (4 box + 80 class scores, anchors)
        scores = out[4:]
        conf = scores.max(0)
        keep = np.flatnonzero(conf > CONF)
        if keep.size == 0:
            return []
        cls = scores[:, keep].argmax(0)
        conf = conf[keep]
        b = out[:4, keep]
        bw, bh = b[2] / r, b[3] / r
        x = (b[0] - px) / r - bw / 2
        y = (b[1] - py) / r - bh / 2
        boxes = np.stack([x, y, bw, bh], 1)
        idx = cv2.dnn.NMSBoxesBatched(boxes.tolist(), conf.tolist(), cls.tolist(), CONF, IOU)
        dets = []
        for k in np.asarray(idx).reshape(-1):
            x1, y1 = max(0.0, boxes[k, 0]), max(0.0, boxes[k, 1])
            x2, y2 = min(w, boxes[k, 0] + boxes[k, 2]), min(h, boxes[k, 1] + boxes[k, 3])
            dets.append((COCO[cls[k]], round(float(conf[k]), 3),
                         round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)))
        dets.sort(key=lambda d: -d[1])
        return dets


# --------------------------------------------------------------------------- camera
class Camera(threading.Thread):
    """Reads the webcam continuously and keeps only the newest frame (no lag build-up)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.cond = threading.Condition()
        self.frame, self.seq = None, 0
        self.info = {"device": CAM, "status": "opening"}

    def _open(self):
        cap = cv2.VideoCapture(CAM, cv2.CAP_V4L2)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
        try:
            with open(f"/sys/class/video4linux/{os.path.basename(CAM)}/name") as f:
                name = f.read().strip()
        except OSError:
            name = CAM
        self.info = {"device": CAM, "name": name, "status": "ok", "fourcc": fourcc,
                     "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     "fps": cap.get(cv2.CAP_PROP_FPS)}
        print("camera:", self.info, flush=True)
        return cap

    def run(self):
        while True:
            cap = self._open()
            if cap is None:
                self.info = {"device": CAM, "status": "not found"}
                time.sleep(2)
                continue
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                with self.cond:
                    self.frame, self.seq = frame, self.seq + 1
                    self.cond.notify_all()
            print("camera: read failed, reopening", flush=True)
            self.info = {"device": CAM, "status": "reconnecting"}
            cap.release()
            time.sleep(1)

    def wait(self, last_seq):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq)
            return self.frame, self.seq


# --------------------------------------------------------------------------- fan-out to browsers
class Hub:
    """Holds the newest message; each browser connection sends the newest one it hasn't seen."""

    def __init__(self):
        self.cond = threading.Condition()
        self.msg, self.seq, self.clients = None, 0, 0

    def publish(self, msg):
        with self.cond:
            self.msg, self.seq = msg, self.seq + 1
            self.cond.notify_all()

    def wait(self, last_seq, timeout):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq, timeout)
            return self.msg, self.seq


# --------------------------------------------------------------------------- D3 decisions
class D3Client(threading.Thread):
    """In D3 mode, sends the newest frame plus the question set to the D3 worker, one request at a time."""

    MAX_CUSTOM = 160

    def __init__(self, cam, hub):
        super().__init__(daemon=True)
        self.cam, self.hub = cam, hub
        with open(D3_QUESTIONS) as f:
            self.base = json.load(f)["questions"]
        self.custom = None
        self.status = "starting"    # starting | ready | unreachable | error
        self.detail = ""
        self.model = None
        self.latest = None          # newest answer set, as sent to the browsers
        self.count = 0

    def questions(self):
        return self.base + ([self.custom] if self.custom else [])

    def set_custom(self, text):
        text = " ".join(str(text or "").split())[: self.MAX_CUSTOM]
        if text and not text.endswith("?"):
            text += "?"
        self.custom = {"id": "custom", "label": text, "type": "noul", "instructions": text} if text else None

    def _health(self):
        try:
            with urllib.request.urlopen(D3_URL + "/health", timeout=2) as r:
                h = json.load(r)
            self.model = h.get("model")
            self.status, self.detail = ("ready", "") if h.get("status") == "ready" else ("starting", "")
        except (urllib.error.URLError, OSError, ValueError):
            self.status = "unreachable"

    def _ask(self, frame):
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (D3_IMG_W, round(h * D3_IMG_W / w)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
        qs = self.questions()
        body = {
            "state": "A frame from a live webcam.",
            "images": ["data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode("ascii")],
            "questions": {q["id"]: {k: q[k] for k in ("type", "instructions", "criteria") if k in q} for q in qs},
        }
        req = urllib.request.Request(D3_URL + "/v1/systemone", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as r:
            reply = json.load(r)
        ms = (time.perf_counter() - t0) * 1000
        self.count += 1
        self.latest = {"id": self.count, "ms": round(ms), "model": reply.get("model", self.model),
                       "tokens": (reply.get("usage") or {}).get("input_tokens"),
                       "image": [small.shape[1], small.shape[0]],
                       "questions": qs, "answers": reply.get("answers", {})}

    def run(self):
        seq, next_health = 0, 0.0
        while True:
            if self.status != "ready" and time.time() >= next_health:
                self._health()
                next_health = time.time() + 3
            if STATE["mode"] != "d3" or self.hub.clients == 0 or self.status != "ready":
                time.sleep(0.2)
                continue
            frame, seq = self.cam.wait(seq)
            try:
                self._ask(frame)
                self.detail = ""
            except urllib.error.HTTPError as e:
                self.detail = f"D3 worker answered {e.code}: {e.read()[:300].decode(errors='replace')}"
                time.sleep(2)
            except (urllib.error.URLError, OSError, ValueError) as e:
                self.status, self.detail = "unreachable", str(e)

    def public(self):
        return {"status": self.status, "detail": self.detail, "model": self.model,
                "questions": self.questions()}


def pipeline(cam, det, hub, d3c):
    seq, fps, t_prev = 0, 0.0, time.perf_counter()
    while True:
        frame, seq = cam.wait(seq)
        if hub.clients == 0:
            fps, t_prev = 0.0, time.perf_counter()  # nobody watching: leave the GPU idle
            continue
        mode = STATE["mode"]
        t0 = time.perf_counter()
        dets = det.detect(frame) if mode == "yolo" else []   # YOLO pauses while D3 has the GPU
        infer_ms = (time.perf_counter() - t0) * 1000 if mode == "yolo" else None
        now = time.perf_counter()
        fps = 1 / max(now - t_prev, 1e-6) if fps == 0 else 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        h, w = frame.shape[:2]
        sw, sh = STREAM_W, round(h * STREAM_W / w)
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR) if sw != w else frame
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        if not ok:
            continue
        msg = {
            "t": time.time() * 1000, "w": sw, "h": sh, "mode": mode,
            "fps": round(fps, 1), "infer_ms": None if infer_ms is None else round(infer_ms, 1),
            "dets": dets, "img": base64.b64encode(jpg.tobytes()).decode("ascii"),
        }
        if mode == "d3":
            msg["d3"] = {"status": d3c.status, "detail": d3c.detail, "latest": d3c.latest}
        hub.publish(json.dumps(msg, separators=(",", ":")).encode())


# --------------------------------------------------------------------------- web server
def make_handler(hub, info, d3c):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=STATIC, **kw)

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/events":
                return self._events()
            if path == "/api/info":
                return self._json(info())
            if path == "/":
                self.path = "/index.html"
            return super().do_GET()

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 4096:
                    return self._json({"error": "request too large"}, 413)
                data = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, OSError):
                return self._json({"error": "send a JSON object"}, 400)
            if path == "/api/mode":
                if data.get("mode") not in ("yolo", "d3"):
                    return self._json({"error": "mode must be yolo or d3"}, 400)
                STATE["mode"] = data["mode"]
                return self._json({"mode": STATE["mode"]})
            if path == "/api/d3/custom":
                d3c.set_custom(data.get("text", ""))
                return self._json(d3c.public())
            return self._json({"error": "not found"}, 404)

        def _events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            with hub.cond:
                hub.clients += 1
            seq = hub.seq
            try:
                while True:
                    msg, new_seq = hub.wait(seq, timeout=5)
                    if new_seq == seq:
                        self.wfile.write(b": keep-alive\n\n")
                        continue
                    seq = new_seq
                    self.wfile.write(b"data: " + msg + b"\n\n")
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                pass
            finally:
                with hub.cond:
                    hub.clients -= 1

    return Handler


def main():
    det = TrtYolo(ENGINE)
    print(f"engine: {ENGINE} (input {det.in_w}x{det.in_h}, TensorRT {trt.__version__})", flush=True)
    cam = Camera()
    cam.start()
    hub = Hub()
    d3c = D3Client(cam, hub)
    d3c.start()
    threading.Thread(target=pipeline, args=(cam, det, hub, d3c), daemon=True).start()

    def info():
        return {"model": MODEL_NAME, "engine": os.path.basename(ENGINE),
                "tensorrt": trt.__version__, "input": [det.in_w, det.in_h],
                "conf": CONF, "camera": cam.info, "stream_width": STREAM_W,
                "mode": STATE["mode"], "d3": d3c.public()}

    server = ThreadingHTTPServer((HOST, PORT), make_handler(hub, info, d3c))
    server.daemon_threads = True
    print(f"dashboard: http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    os._exit(0)  # skip interpreter teardown while the camera thread is inside OpenCV


if __name__ == "__main__":
    main()
