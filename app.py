#!/usr/bin/env python3
"""Jetson webcam -> YOLO (TensorRT, GPU) or a decision model (D3 or D1) -> D3.js dashboard in the browser.

Runs on the system Python with only what JetPack already ships:
TensorRT, OpenCV, numpy, and the standard library web server.
The decision models run in worker processes of their own, which this app starts and stops:
  d3: d3-lite (vLLM Semantic Router, Decision 3.0), its package's d3_server.py on 127.0.0.1:8899
  d1: d1-2B (Liquid AI), d1_server.py on 127.0.0.1:8897
Only one of them is loaded at a time: the board's shared memory does not hold both.

    python3 app.py            # then open http://<jetson-ip>:8080 (./demo.sh start runs it in the background)

Settings (environment variables): CAM, CAM_W, CAM_H, CAM_FPS, HOST, PORT, ENGINE, CONF, IOU, STREAM_W,
JPEG_Q, DECIDER, D3_PORT, D1_PORT, D3_IMG_W, D1_BOXES, D1_COMPILE.
"""
import base64
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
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
DECIDER = os.environ.get("DECIDER", "d3").strip().lower()   # decision model loaded at start: d3, d1 or none
D3_PORT = int(os.environ.get("D3_PORT", 8899))
D1_PORT = int(os.environ.get("D1_PORT", 8897))
D3_IMG_W = int(os.environ.get("D3_IMG_W", 640))   # width of the frame copy a decision model reads (D3 and D1)
D1_BOXES = os.environ.get("D1_BOXES", "Every person.").strip()   # D1's boxes question; empty: none
D1_BOXES_MAX = 8
D1_COMPILE = os.environ.get("D1_COMPILE", "0") == "1"
QUESTIONS = os.path.join(HERE, "d3_questions.json")   # the questions both decision models answer
STATE = {"mode": "yolo"}   # "yolo" (detection), "d3" or "d1" (decisions), switched from the dashboard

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


# --------------------------------------------------------------------------- decision workers
class Worker:
    """A decision model's server process. This app starts and stops it; it runs in a session of its own
    (so stopping it also stops what it spawned) and leaves its pid in .<name>.pid for ./demo.sh."""

    def __init__(self, name, label, python, script, model_dir, port, extra_args=(), env=None, needs=()):
        self.name, self.label, self.port = name, label, port
        self.python, self.script, self.model_dir = python, script, model_dir
        self.extra_args, self.env, self.needs = list(extra_args), dict(env or {}), list(needs)
        self.url = f"http://127.0.0.1:{port}"
        self.log = os.path.join(HERE, f"{name}.log")
        self.pidfile = os.path.join(HERE, f".{name}.pid")
        self.proc, self.pid, self.generation = None, None, 0
        self.stopping = False   # a stop asked for by this app is not a crash
        self._adopt()

    def installed(self):
        return all(os.path.exists(os.path.join(HERE, p)) for p in (self.python, self.script, *self.needs))

    def _alive(self, pid):
        """Whether pid is still this worker (a pid from an old pidfile may belong to another process by now)."""
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return False
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                return os.path.basename(self.script).encode() in f.read()
        except OSError:
            return False

    def _adopt(self):
        """A worker left running by an earlier app.py (e.g. after a crash) is reused rather than loaded twice."""
        try:
            with open(self.pidfile) as f:
                pid = int(f.read().strip())
        except (OSError, ValueError):
            return
        if self._alive(pid):
            self.pid, self.generation = pid, 1
            print(f"{self.name}: worker already running (pid {pid}), reusing it", flush=True)
        else:
            self._forget()

    def _forget(self):
        self.proc = self.pid = None
        try:
            os.remove(self.pidfile)
        except OSError:
            pass

    def running(self):
        if self.proc is not None:
            return self.proc.poll() is None
        return self.pid is not None and self._alive(self.pid)

    def exit_code(self):
        """The exit code of a worker this app started that has stopped by itself, else None."""
        return self.proc.poll() if self.proc is not None and not self.stopping else None

    def start(self):
        if self.running() or not self.installed():
            return
        cmd = [self.python, self.script, "--model", self.model_dir, "--device", "cuda:0",
               "--host", "127.0.0.1", "--port", str(self.port), *self.extra_args]
        with open(self.log, "wb") as log:
            self.proc = subprocess.Popen(cmd, cwd=HERE, stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, env={**os.environ, **self.env},
                                         start_new_session=True)
        self.pid, self.stopping = self.proc.pid, False
        self.generation += 1
        with open(self.pidfile, "w") as f:
            f.write(str(self.pid))
        print(f"{self.name}: worker started (pid {self.pid})", flush=True)

    def stop(self, timeout=15):
        """TERM to the worker's process group, KILL after `timeout` s; frees its share of the GPU memory."""
        if self.pid is None:
            return
        self.stopping = True
        if self.running():
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self.pid, sig)
                except (ProcessLookupError, PermissionError):
                    pass
                deadline = time.time() + timeout
                while self.running() and time.time() < deadline:
                    time.sleep(0.2)
                if not self.running():
                    break
            print(f"{self.name}: worker stopped", flush=True)
        self._forget()


class Deciders:
    """Keeps at most one decision worker loaded: selecting one stops the other first, then starts it.
    Selecting a worker whose model failed to load (failed(name)) restarts it."""

    def __init__(self, workers):
        self.workers = workers
        self.failed = lambda name: False
        self.target, self.kick = None, 0
        self.cond = threading.Condition()
        self.lock = threading.Lock()   # around every start/stop
        threading.Thread(target=self._run, daemon=True).start()

    def select(self, name):
        with self.cond:
            self.target, self.kick = name, self.kick + 1
            self.cond.notify_all()

    def _run(self):
        done = (None, 0)
        while True:
            with self.cond:
                self.cond.wait_for(lambda: (self.target, self.kick) != done)
                done = (self.target, self.kick)
            with self.lock:
                for name, w in self.workers.items():
                    if name != done[0] and w.running():
                        w.stop()
                w = self.workers.get(done[0])
                if w is not None and w.running() and self.failed(done[0]):
                    w.stop()
                if w is not None and not w.running():
                    w.start()

    def stop_all(self):
        with self.lock:
            for w in self.workers.values():
                w.stop()


class Questions:
    """The questions both decision models answer (d3_questions.json), the user's own yes/no question,
    and for D1 its boxes question."""

    MAX_CUSTOM = 160

    def __init__(self):
        with open(QUESTIONS) as f:
            self.base = json.load(f)["questions"]
        self.custom = None
        label = re.sub(r"^(every|all)\s+", "", D1_BOXES, flags=re.I).rstrip(" .?!") or "object"
        self.boxes = ({"id": "d1_boxes", "label": label, "type": "boxes", "instructions": D1_BOXES,
                       "max": D1_BOXES_MAX} if D1_BOXES else None)

    def set_custom(self, text):
        text = " ".join(str(text or "").split())[: self.MAX_CUSTOM]
        if text and not text.endswith("?"):
            text += "?"
        self.custom = {"id": "custom", "label": text, "type": "noul", "instructions": text} if text else None

    def for_model(self, name):
        qs = self.base + ([self.custom] if self.custom else [])
        if name == "d1" and self.boxes:
            qs = qs + [self.boxes]
        return qs


def request_body(questions, jpg):
    """A /v1/systemone request: the frame as a data URL and the questions by id, in the schema both servers read."""
    keys = ("type", "instructions", "criteria", "multiple", "max", "range", "step")
    return {
        "state": "A frame from a live webcam.",
        "images": ["data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")],
        "questions": {q["id"]: {k: q[k] for k in keys if k in q} for q in questions},
    }


class DecisionClient(threading.Thread):
    """While its model's mode is on and a browser watches, sends the newest frame and the questions to the
    model's worker, one request at a time. Its status: not installed | stopped | loading | ready | unreachable
    | error."""

    def __init__(self, worker, cam, hub, questions):
        super().__init__(daemon=True)
        self.worker, self.cam, self.hub, self.qs = worker, cam, hub, questions
        self.status, self.detail = "stopped", ""
        self.model = None
        self.latest = None          # newest answer set, as sent to the browsers
        self.count = 0
        self.gen = None             # the worker start this status is about

    def questions(self):
        return self.qs.for_model(self.worker.name)

    def _sync(self):
        """Status from the worker process: whether it is installed, running, newly started or gone."""
        w = self.worker
        if not w.installed():
            self.status, self.detail = "not installed", ""
            return False
        if not w.running():
            code = w.exit_code()
            if code is not None:
                self.status, self.detail = "error", f"the {w.label} worker stopped (exit code {code}); see {w.name}.log"
            else:
                self.status, self.detail = "stopped", ""
            self.gen = None
            return False
        if w.generation != self.gen:
            self.gen, self.latest, self.status, self.detail = w.generation, None, "loading", ""
        return True

    def _health(self):
        try:
            with urllib.request.urlopen(self.worker.url + "/health", timeout=2) as r:
                h = json.load(r)
            self.model = h.get("model") or self.model
            st = h.get("status")
            if st == "ready":
                self.status, self.detail = "ready", ""
            elif st == "error":
                self.status, self.detail = "error", str(h.get("detail") or "the model failed to load")
            else:
                self.status = "loading"
        except (urllib.error.URLError, OSError, ValueError):
            self.status = "loading"   # not listening yet: still starting

    def _ask(self, frame):
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (D3_IMG_W, round(h * D3_IMG_W / w)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
        qs = self.questions()
        req = urllib.request.Request(self.worker.url + "/v1/systemone", data=json.dumps(request_body(qs, jpg.tobytes())).encode(),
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
            if not self._sync():
                time.sleep(0.5)
                continue
            if self.status != "ready" and time.time() >= next_health:
                self._health()
                next_health = time.time() + 2
            if STATE["mode"] != self.worker.name or self.hub.clients == 0 or self.status != "ready":
                time.sleep(0.2)
                continue
            frame, seq = self.cam.wait(seq)
            try:
                self._ask(frame)
                self.detail = ""
            except urllib.error.HTTPError as e:
                self.detail = f"the {self.worker.label} worker answered {e.code}: {e.read()[:300].decode(errors='replace')}"
                time.sleep(2)
            except (urllib.error.URLError, OSError, ValueError) as e:
                self.status, self.detail = "unreachable", str(e)

    def public(self):
        return {"name": self.worker.name, "label": self.worker.label, "status": self.status, "detail": self.detail,
                "model": self.model, "installed": self.worker.installed(), "questions": self.questions()}

    def stream(self):
        return {"name": self.worker.name, "label": self.worker.label, "status": self.status, "detail": self.detail,
                "model": self.model, "latest": self.latest}


def make_workers():
    d1_args = ["--compile"] if D1_COMPILE else []
    return {
        "d3": Worker("d3", "d3-lite", ".d3-venv/bin/python", "models/d3-lite/d3_server.py", "models/d3-lite", D3_PORT,
                     # the fused kernels are AMD-only; TRITON_CACHE_AUTOTUNING keeps kernel tuning across restarts
                     env={"D3_FUSED": "0", "TRITON_CACHE_AUTOTUNING": "1"}),
        "d1": Worker("d1", "d1-2B", ".d1-venv/bin/python", "d1_server.py", "models/d1-2B", D1_PORT, d1_args,
                     env={"TRITON_CACHE_AUTOTUNING": "1", "HF_HUB_OFFLINE": "1"},
                     needs=["models/d1-2B/config.json", "models/d1-2B/model.safetensors"]),
    }


def pipeline(cam, det, hub, clients):
    seq, fps, t_prev = 0, 0.0, time.perf_counter()
    while True:
        frame, seq = cam.wait(seq)
        if hub.clients == 0:
            fps, t_prev = 0.0, time.perf_counter()  # nobody watching: leave the GPU idle
            continue
        mode = STATE["mode"]
        t0 = time.perf_counter()
        dets = det.detect(frame) if mode == "yolo" else []   # YOLO pauses while a decision model has the GPU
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
            "workers": {name: c.status for name, c in clients.items()},
        }
        if mode in clients:
            msg["decision"] = clients[mode].stream()
        hub.publish(json.dumps(msg, separators=(",", ":")).encode())


# --------------------------------------------------------------------------- web server
def make_handler(hub, info, clients, deciders, questions):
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
            if not isinstance(data, dict):
                return self._json({"error": "send a JSON object"}, 400)
            if path == "/api/mode":
                mode = data.get("mode")
                if mode != "yolo" and mode not in clients:
                    return self._json({"error": f"mode must be one of yolo, {', '.join(clients)}"}, 400)
                if mode in clients:
                    if not clients[mode].worker.installed():
                        return self._json({"error": f"{clients[mode].worker.label} is not installed: run ./setup.sh"}, 409)
                    deciders.select(mode)   # loads it, unloading the other decision model first
                STATE["mode"] = mode
                return self._json({"mode": STATE["mode"]})
            if path in ("/api/custom", "/api/d3/custom"):
                questions.set_custom(data.get("text", ""))
                return self._json({"custom": questions.custom})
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
    workers = make_workers()
    deciders = Deciders(workers)

    def shutdown(*_):
        print("stopping the decision workers", flush=True)
        deciders.stop_all()
        os._exit(0)  # skip interpreter teardown while the camera thread is inside OpenCV

    signal.signal(signal.SIGTERM, shutdown)
    det = TrtYolo(ENGINE)   # first: if the engine is missing, no worker has been started
    print(f"engine: {ENGINE} (input {det.in_w}x{det.in_h}, TensorRT {trt.__version__})", flush=True)
    if DECIDER in workers and workers[DECIDER].installed():
        deciders.select(DECIDER)   # loads in the background
    elif DECIDER not in ("none", ""):
        print(f"decision model {DECIDER!r}: not available (installed: "
              f"{', '.join(n for n, w in workers.items() if w.installed()) or 'none'})", flush=True)
    cam = Camera()
    cam.start()
    hub = Hub()
    questions = Questions()
    clients = {name: DecisionClient(w, cam, hub, questions) for name, w in workers.items()}
    deciders.failed = lambda name: clients[name].status == "error"
    for c in clients.values():
        c.start()
    threading.Thread(target=pipeline, args=(cam, det, hub, clients), daemon=True).start()

    def info():
        return {"model": MODEL_NAME, "engine": os.path.basename(ENGINE),
                "tensorrt": trt.__version__, "input": [det.in_w, det.in_h],
                "conf": CONF, "camera": cam.info, "stream_width": STREAM_W,
                "mode": STATE["mode"], "decision": {name: c.public() for name, c in clients.items()}}

    server = ThreadingHTTPServer((HOST, PORT), make_handler(hub, info, clients, deciders, questions))
    server.daemon_threads = True
    print(f"dashboard: http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    shutdown()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Startup failed after a worker was started: don't leave it loading in the background.
        import traceback
        traceback.print_exc()
        for w in make_workers().values():   # each finds its running worker through its pidfile
            w.stop()
        sys.exit(1)
