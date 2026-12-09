#!/usr/bin/env python3
"""HTTP worker for Liquid AI's d1-2B decision model, with the API of d3-lite's own d3_server.py:

    GET  /health          {"status": "loading" | "ready" | "error", "model": "d1-2B", "detail": "..."}
    POST /v1/systemone    {"state": ..., "images": ["data:image/jpeg;base64,..."], "questions": {id: question}}
                          -> {"model": "d1-2B", "answers": {id: answer}, "usage": {...}, "ms": 123.4}

Questions follow the System One schema: noul (yes/no), choice and score, as for D3, and the types only d1 has,
such as boxes ({"type": "boxes", "instructions": "Every person.", "max": 8}). The model loads in the background
while /health answers; requests are then served one at a time. It runs in .d1-venv (transformers 5.19), and
app.py starts and stops it:

    .d1-venv/bin/python d1_server.py --model models/d1-2B --port 8897 [--compile]
"""
import argparse
import base64
import binascii
import io
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 32 << 20    # bytes of one request
MAX_IMAGES = 8
STATE = "A frame from a live webcam."


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def decode_image(url):
    """A data URL (data:image/jpeg;base64,...) as an RGB PIL image; ValueError says what is wrong with it."""
    from PIL import Image

    if not isinstance(url, str):
        raise ValueError("each image is a data URL string")
    head, sep, data = url.partition(",")
    if not sep or not head.startswith("data:image/") or not head.endswith(";base64"):
        raise ValueError("images are data URLs: data:image/jpeg;base64,...")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("an image's base64 data does not decode") from None
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as e:  # PIL raises several kinds for a broken file
        raise ValueError(f"an image does not open: {e}") from None
    return img.convert("RGB")


def plain(o):
    """json.dumps default for numpy and torch scalars or arrays in an answer."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"{type(o).__name__} is not JSON serialisable")


class Service:
    """The model behind the HTTP API. `load` returns run(state, questions, media) -> {"answers", "usage"}:
    injectable, so the API works without torch in tests."""

    def __init__(self, name, load, warmup=True):
        self.name, self._load, self._warmup = name, load, warmup
        self.run = None
        self.status, self.detail = "loading", ""
        self.lock = threading.Lock()

    def load(self):
        t0 = time.time()
        try:
            self.run = self._load()
            log(f"{self.name}: loaded in {time.time() - t0:.0f} s")
            if self._warmup:
                self.warm()
            self.status = "ready"
            log(f"{self.name}: ready after {time.time() - t0:.0f} s")
        except Exception as e:
            traceback.print_exc()
            self.status, self.detail = "error", f"{type(e).__name__}: {e}"[:500]

    def warm(self):
        """One request like the dashboard's, so the first real one does not pay for kernel set-up."""
        from PIL import Image

        t0 = time.perf_counter()
        self.run(STATE, {"person": {"type": "noul", "instructions": "Is there a person in the image?"},
                         "people": {"type": "boxes", "instructions": "Every person.", "max": 2}},
                 [Image.new("RGB", (640, 360), (114, 114, 114))])
        log(f"{self.name}: warm-up request took {(time.perf_counter() - t0) * 1000:.0f} ms")

    def health(self):
        h = {"status": self.status, "model": self.name}
        if self.detail:
            h["detail"] = self.detail
        return h

    def answer(self, body):
        """(HTTP status, reply) for a /v1/systemone request body."""
        if self.status != "ready":
            return 503, {"error": f"{self.name} is {self.status}", **({"detail": self.detail} if self.detail else {})}
        if not isinstance(body, dict):
            return 400, {"error": "send a JSON object"}
        questions = body.get("questions")
        if not isinstance(questions, dict) or not questions:
            return 400, {"error": "questions: a non-empty object of name -> question"}
        images = body.get("images") or []
        if not isinstance(images, list) or len(images) > MAX_IMAGES:
            return 400, {"error": f"images: a list of at most {MAX_IMAGES} data URLs"}
        try:
            media = [decode_image(u) for u in images]
        except ValueError as e:
            return 400, {"error": str(e)}
        state = body.get("state")
        with self.lock:
            t0 = time.perf_counter()
            try:
                out = self.run(state, questions, media or None)
            except ValueError as e:      # the model's own check of a question
                return 400, {"error": str(e)}
            except Exception as e:
                traceback.print_exc()
                return 500, {"error": f"{type(e).__name__}: {e}"[:500]}
            ms = (time.perf_counter() - t0) * 1000
        return 200, {"model": self.name, "answers": out.get("answers", {}), "usage": out.get("usage", {}),
                     "ms": round(ms, 1)}


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            body = json.dumps(obj, default=plain).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass   # the client gave up (app.py's health check waits 2 s, and loading can make a reply slower)

        def do_GET(self):
            if self.path.split("?", 1)[0] == "/health":
                return self._json(200, service.health())
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/v1/systemone":
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_BODY:
                    return self._json(413, {"error": "request too large"})
                body = json.loads(self.rfile.read(n) or b"null")
            except (ValueError, OSError):
                return self._json(400, {"error": "send a JSON object"})
            code, reply = service.answer(body)
            if code == 500:
                log(f"request failed: {reply.get('error')}")
            return self._json(code, reply)

    return Handler


def load_model(path, device, compile_):
    """d1-2B in bfloat16, loaded straight onto the GPU (device_map), so the weights are not held twice in the
    board's shared memory on the way; its own code (trust_remote_code) gives system_one."""
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16, device_map={"": device})
    model.eval()
    if compile_:
        model.compile()

    def run(state, questions, media):
        with torch.no_grad():
            return model.system_one(state, questions, media=media)

    return run


def main(argv=None):
    ap = argparse.ArgumentParser(description="Serve d1-2B's System One decisions over HTTP.")
    ap.add_argument("--model", required=True, help="the model folder, e.g. models/d1-2B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8897)
    ap.add_argument("--name", help="model name in replies (default: the folder's name)")
    ap.add_argument("--compile", action="store_true", default=os.environ.get("D1_COMPILE") == "1",
                    help="torch.compile the model (D1_COMPILE=1): faster calls after slow first ones")
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args(argv)
    name = args.name or os.path.basename(os.path.normpath(args.model))
    service = Service(name, lambda: load_model(args.model, args.device, args.compile), warmup=not args.no_warmup)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    server.daemon_threads = True
    log(f"{name}: listening on http://{args.host}:{args.port}, loading on {args.device}"
        f"{' (compiled)' if args.compile else ''}")
    threading.Thread(target=service.load, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
