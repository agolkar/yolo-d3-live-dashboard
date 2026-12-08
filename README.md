# YOLO vs D3, live on a Jetson

A live webcam dashboard served from a Jetson Orin Nano, in which you can switch between two kinds of vision model and
compare them on what the camera sees right now:

- **YOLO26n (object detection):** boxes and confidences for the 80 COCO classes on every frame. It runs as a
  TensorRT engine on the GPU and keeps up with the camera.
- **D3 (decisions):** [d3-lite](https://huggingface.co/vllm-sr/d3-lite), from the Decision 3.0 models of vLLM Semantic
  Router. It answers questions written in plain language about the newest frame, about once a second. Each question can
  be yes/no, multiple choice or a score, and every possible answer gets a probability. You can type your own yes/no
  question in the dashboard and watch its probability change live.

The page draws everything with D3.js: the video with YOLO's boxes, counts per class, a 60-second timeline, D3's answers
as bars, and the probability of each yes/no answer over time.

A measured comparison of the two models (speed, energy, memory, accuracy on COCO, Open Images and webcam frames) is in
the companion repository [jetson-yolo-vs-d3](https://github.com/agolkar/jetson-yolo-vs-d3).

## Requirements

- An NVIDIA Jetson Orin with JetPack 7. It was tested on an Orin Nano Super developer kit with JetPack 7.2.2
  (L4T R39.2.2), Python 3.12 and TensorRT 11.4.
- A USB webcam (UVC, MJPG). It was tested with 1280×720 at 30 fps.
- About 9 GB of disk space and an internet connection for the setup.
- `pip` for the system Python: `sudo apt install python3-pip`.

## Start

    git clone https://github.com/agolkar/yolo-d3-live-dashboard.git
    cd yolo-d3-live-dashboard
    ./setup.sh            # once: Python environments, models, TensorRT engine
    ./demo.sh start       # then open http://<jetson-ip>:8080
    ./demo.sh stop | restart | status | log | d3log

`setup.sh` puts everything in this folder:

- `.d3-venv/`: PyTorch 2.14.1 for CUDA 13, transformers 5.17.0 and flash-linear-attention 0.5.2, for the D3 worker.
- `models/d3-lite/`: the D3 model, downloaded from Hugging Face at a pinned revision.
- `.export-venv/`: Ultralytics, used only to export YOLO26n to ONNX.
- `models/yolo26n_fp32.engine`: the TensorRT engine, built with `trtexec`.

Run `setup.sh` again to finish an interrupted setup; it skips the steps already done. To remove everything:
`./demo.sh stop; rm -rf .d3-venv .export-venv models`.

The first start of the D3 worker compiles GPU kernels for about 2 minutes; later starts take about 20 seconds.
Until then the dashboard says that D3 is loading, and YOLO works in the meantime.

## Before you put it on a network

The dashboard has **no login**. Anyone who can reach its port sees the live camera, can switch the model and can ask
questions. By default it listens on all of the Jetson's network addresses. On a network you don't fully trust, keep it to
the Jetson itself and reach it through an SSH tunnel:

    HOST=127.0.0.1 ./demo.sh restart
    ssh -L 8080:127.0.0.1:8080 <user>@<jetson>     # on your computer, then open http://localhost:8080

The D3 worker always listens on 127.0.0.1 only.

## How it works

- **`app.py`** runs on the system Python with only what JetPack ships: TensorRT, OpenCV, numpy and the standard
  library's web server. It reads the camera and keeps only the newest frame. In YOLO mode it runs the engine on every
  frame, then applies the boxes' NMS (non-maximum suppression) itself. It streams each frame and its results to the
  browser over Server-Sent Events (`/events`).
  - Nothing is computed while no browser is watching.
  - Only one model has the GPU at a time: YOLO pauses in D3 mode.
- **The D3 worker** is `models/d3-lite/d3_server.py`, the model's own server, running in `.d3-venv` on
  127.0.0.1:8899. In D3 mode `app.py` sends it a 640×360 JPEG of the newest frame together with the questions, one
  request at a time.
- **`static/index.html`** with `static/d3.min.js` (D3.js v7.9.2) is the dashboard.

On an Orin Nano Super in 25 W mode, YOLO26n with this engine keeps the camera's 30 frames/s, at about 16 ms per frame.
d3-lite answers the six questions in about 1.1 s, or about 1.35 s with your own question added.

## Questions

D3's questions are in [`d3_questions.json`](d3_questions.json). There are three kinds:

- `noul`: yes/no.
- `choice`: `criteria` maps each option's key to its description.
- `score`: `criteria` lists ordered levels.

After editing the file, run `./demo.sh restart`. Keep at most 3 yes/no questions there, because the dashboard adds a
4th, your own.

## Settings

Set these as environment variables, for example `CONF=0.5 ./demo.sh restart`:

| Variable | Default | |
|---|---|---|
| `HOST`, `PORT` | `0.0.0.0`, `8080` | where the dashboard listens |
| `CAM`, `CAM_W`, `CAM_H`, `CAM_FPS` | `/dev/video0`, 1280, 720, 30 | camera |
| `CONF`, `IOU` | 0.35, 0.45 | YOLO confidence threshold and NMS overlap |
| `STREAM_W`, `JPEG_Q` | 960, 70 | width and JPEG quality of the video sent to the browser |
| `ENGINE` | `models/yolo26n_fp32.engine` | TensorRT engine |
| `D3_PORT`, `D3_IMG_W` | 8899, 640 | D3 worker port, and the frame width sent to D3 |

## Notes

- The TensorRT engine is tied to the GPU and the TensorRT version. After a JetPack upgrade, delete
  `models/yolo26n_fp32.engine` and run `./setup.sh` again.
- PyTorch 2.14.1 warns that the Orin GPU (compute capability 8.7) is not in its official list. Its sm_80 kernels run
  fine.
- The worker starts with `D3_FUSED=0`, because d3-lite's fused kernels are for AMD GPUs only. The Gated DeltaNet layers
  use flash-linear-attention's Triton kernels instead.

## Licences

The code in this repository is under the MIT licence: see [`LICENSE`](LICENSE). The third-party parts keep their own
licences:

- **D3.js** (`static/d3.min.js`): ISC licence, see `static/d3.LICENSE.txt`.
- **d3-lite**: Apache-2.0. `setup.sh` downloads it; it is not part of this repository.
- **YOLO26n and the `ultralytics` package**: AGPL-3.0. `setup.sh` downloads them, and they are used only to export the
  ONNX file; they are not part of this repository.
