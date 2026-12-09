# YOLO vs D3 and D1, live on a Jetson

A live webcam dashboard served from a Jetson Orin Nano, in which you can switch between two kinds of vision model and
compare them on what the camera sees right now:

- **YOLO26n (object detection):** boxes and confidences for the 80 COCO classes on every frame. It runs as a
  TensorRT engine on the GPU and keeps up with the camera.
- **D3 (decisions):** [d3-lite](https://huggingface.co/vllm-sr/d3-lite), from the Decision 3.0 models of vLLM Semantic
  Router. It answers questions written in plain language about the newest frame, about once a second. Each question can
  be yes/no, multiple choice or a score, and every possible answer gets a probability. You can type your own yes/no
  question in the dashboard and watch its probability change live.
- **D1 (decisions and boxes):** [d1-2B](https://huggingface.co/LiquidAI/d1-2B), Liquid AI's decision model. It answers
  the same questions as D3, your own included, and also finds boxes around what you describe in words: by default
  every person.

The page draws everything with D3.js: the video with YOLO's or D1's boxes, counts per class, a 60-second timeline, the
decision models' answers as bars, and the probability of each yes/no answer over time.

Only one decision model is loaded at a time: see [One decision model at a time](#one-decision-model-at-a-time).

A measured comparison of the two models (speed, energy, memory, accuracy on COCO, Open Images and webcam frames) is in
the companion repository [jetson-yolo-vs-d3](https://github.com/agolkar/jetson-yolo-vs-d3).

## Requirements

- An NVIDIA Jetson Orin with JetPack 7. It was tested on an Orin Nano Super developer kit with JetPack 7.2.2
  (L4T R39.2.2), Python 3.12 and TensorRT 11.4.
- A USB webcam (UVC, MJPG). It was tested with 1280×720 at 30 fps.
- About 9 GB of disk space without D1 and 18 GB with it (D1's PyTorch environment takes 5.5 GB and d1-2B 3.6 GB), and
  an internet connection for the setup.
- `pip` for the system Python: `sudo apt install python3-pip`.

## Start

    git clone https://github.com/agolkar/yolo-d3-live-dashboard.git
    cd yolo-d3-live-dashboard
    ./setup.sh            # once: Python environments, models, TensorRT engine (SKIP_D1=1 ./setup.sh: without D1)
    ./demo.sh start       # then open http://<jetson-ip>:8080
    ./demo.sh stop | restart | status | log | d3log | d1log

`setup.sh` puts everything in this folder:

- `.d3-venv/`: PyTorch 2.14.1 for CUDA 13, transformers 5.17.0 and flash-linear-attention 0.5.2, for the D3 worker.
- `models/d3-lite/`: the D3 model, downloaded from Hugging Face at a pinned revision.
- `.d1-venv/`: PyTorch 2.14.1 for CUDA 13 and transformers 5.19.0, for the D1 worker. It is separate from `.d3-venv`
  because d1-2B needs a newer transformers than D3's runtime is pinned to.
- `models/d1-2B/`: the D1 model (3.8 GB in bfloat16), downloaded from Hugging Face at a pinned revision.
- `.export-venv/`: Ultralytics, used only to export YOLO26n to ONNX.
- `models/yolo26n_fp32.engine`: the TensorRT engine, built with `trtexec`.

Run `setup.sh` again to finish an interrupted setup; it skips the steps already done. `SKIP_D1=1 ./setup.sh` leaves D1
out; its button in the dashboard then says "not installed". To remove everything:
`./demo.sh stop; rm -rf .d3-venv .d1-venv .export-venv models`.

The first start of the D3 worker compiles GPU kernels for about 2 minutes. Later starts took from 20 seconds to
1.5 minutes in tests, depending on whether its files were still in memory: switching from D1 to D3 took about 1.5 minutes.
The D1 worker is ready 30 to 45 seconds after it starts; with `D1_COMPILE=1` it compiles for about 4 minutes, at every start.
Until then the dashboard says that the model is loading, and YOLO works in the meantime.

## One decision model at a time

The Orin Nano's CPU and GPU share its 8 GB of memory. The D3 worker takes about 4.4 GB of it and d1-2B's weights alone
are 3.8 GB, so the two cannot be loaded together. `app.py` therefore keeps one decision worker loaded: the one named by
`DECIDER` (D3 by default) when it starts, then the last one you picked.

- Switching between YOLO and the loaded decision model is instant.
- Switching between D3 and D1 stops one worker and loads the other: it takes as long as that model's start (see above),
  and the dashboard says it is loading meanwhile.

## Before you put it on a network

The dashboard has **no login**. Anyone who can reach its port sees the live camera, can switch the model and can ask
questions. By default it listens on all of the Jetson's network addresses. On a network you don't fully trust, keep it to
the Jetson itself and reach it through an SSH tunnel:

    HOST=127.0.0.1 ./demo.sh restart
    ssh -L 8080:127.0.0.1:8080 <user>@<jetson>     # on your computer, then open http://localhost:8080

The decision workers always listen on 127.0.0.1 only.

## How it works

- **`app.py`** runs on the system Python with only what JetPack ships: TensorRT, OpenCV, numpy and the standard
  library's web server. It reads the camera and keeps only the newest frame. In YOLO mode it runs the engine on every
  frame, then applies the boxes' NMS (non-maximum suppression) itself. It streams each frame and its results to the
  browser over Server-Sent Events (`/events`).
  - Nothing is computed while no browser is watching.
  - Only one model has the GPU at a time: YOLO pauses in D3 and D1 mode.
  - It starts and stops the decision workers itself, each in a process of its own, and keeps their pids in `.d3.pid`
    and `.d1.pid` and their output in `d3.log` and `d1.log`.
- **The D3 worker** is `models/d3-lite/d3_server.py`, the model's own server, running in `.d3-venv` on
  127.0.0.1:8899. In D3 mode `app.py` sends it a 640×360 JPEG of the newest frame together with the questions, one
  request at a time.
- **The D1 worker** is [`d1_server.py`](d1_server.py), from this repository, running in `.d1-venv` on 127.0.0.1:8897.
  It has the same API as D3's server (`GET /health`, `POST /v1/systemone`) and calls d1-2B's own `system_one`. In D1
  mode `app.py` sends it the same frame and questions, plus a boxes question (`D1_BOXES`, at most 8 boxes). The boxes
  are drawn over the live video, so they lag the picture by one answer.
- **`static/index.html`** with `static/d3.min.js` (D3.js v7.9.2) is the dashboard.

On an Orin Nano Super in 25 W mode, YOLO26n with this engine keeps the camera's 30 frames/s, at about 16 ms per frame.
d3-lite answers the six questions in about 1.1 s, or about 1.35 s with your own question added. d1-2B answers the six
questions and the boxes question in about 0.57 s, and in about 0.51 s with `D1_COMPILE=1`. In dim light the C922 lowers
its own frame rate to 15 frames/s to expose for longer, and YOLO follows it.

## Questions

The questions are in [`d3_questions.json`](d3_questions.json); D3 and D1 answer the same ones. There are three kinds:

- `noul`: yes/no.
- `choice`: `criteria` maps each option's key to its description.
- `score`: `criteria` lists ordered levels.

After editing the file, run `./demo.sh restart`. Keep at most 3 yes/no questions there, because the dashboard adds a
4th, your own.

D1 also answers a boxes question, set with `D1_BOXES`: a description in plain language of what to box, such as
`"Every person."` or `"Every cup."`. Its boxes and their count appear in D1 mode.

## Settings

Set these as environment variables, for example `CONF=0.5 ./demo.sh restart`:

| Variable | Default | |
|---|---|---|
| `HOST`, `PORT` | `0.0.0.0`, `8080` | where the dashboard listens |
| `CAM`, `CAM_W`, `CAM_H`, `CAM_FPS` | `/dev/video0`, 1280, 720, 30 | camera |
| `CONF`, `IOU` | 0.35, 0.45 | YOLO confidence threshold and NMS overlap |
| `STREAM_W`, `JPEG_Q` | 960, 70 | width and JPEG quality of the video sent to the browser |
| `ENGINE` | `models/yolo26n_fp32.engine` | TensorRT engine |
| `DECIDER` | `d3` | decision model loaded at start: `d3`, `d1` or `none` |
| `D3_PORT`, `D1_PORT` | 8899, 8897 | ports of the D3 and D1 workers (127.0.0.1 only) |
| `D3_IMG_W` | 640 | width of the frame copy sent to D3 and D1 |
| `D1_BOXES` | `Every person.` | D1's boxes question, at most 8 boxes; empty: no boxes |
| `D1_COMPILE` | `0` | `1`: `torch.compile` d1-2B, for faster answers after a slower start |

## Notes

- The TensorRT engine is tied to the GPU and the TensorRT version. After a JetPack upgrade, delete
  `models/yolo26n_fp32.engine` and run `./setup.sh` again.
- PyTorch 2.14.1 warns that the Orin GPU (compute capability 8.7) is not in its official list. Its sm_80 kernels run
  fine.
- The D3 worker starts with `D3_FUSED=0`, because d3-lite's fused kernels are for AMD GPUs only. The Gated DeltaNet
  layers use flash-linear-attention's Triton kernels instead.
- d1-2B runs its own code from the downloaded model folder (`trust_remote_code`), offline: the worker starts with
  `HF_HUB_OFFLINE=1`.
- `./demo.sh stop` also stops a decision worker that `app.py` could not stop, using its pidfile. A worker left running
  by a crashed `app.py` is reused at the next start instead of being loaded twice.

## Licences

The code in this repository is under the MIT licence: see [`LICENSE`](LICENSE). The third-party parts keep their own
licences:

- **D3.js** (`static/d3.min.js`): ISC licence, see `static/d3.LICENSE.txt`.
- **d3-lite**: Apache-2.0. `setup.sh` downloads it; it is not part of this repository.
- **d1-2B**: LFM Open License v1.0 (Liquid AI). `setup.sh` downloads it; it is not part of this repository. The licence
  limits commercial use to organisations with less than USD 10 million in annual revenue: read it before any
  commercial use.
- **YOLO26n and the `ultralytics` package**: AGPL-3.0. `setup.sh` downloads them, and they are used only to export the
  ONNX file; they are not part of this repository.
