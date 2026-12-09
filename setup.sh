#!/usr/bin/env bash
# One-time setup of the demo on a Jetson with JetPack 7 (Python 3.12, TensorRT and OpenCV from JetPack).
# Everything lands in this folder: .d3-venv/ (D3 worker), .d1-venv/ (D1 worker), .export-venv/ (YOLO export only)
# and models/. Run it again to finish an interrupted setup: finished steps are skipped. SKIP_D1=1 leaves D1 out.
# Undo: ./demo.sh stop; rm -rf .d3-venv .d1-venv .export-venv models
set -euo pipefail
cd "$(dirname "$0")"
D3_REPO=${D3_REPO:-vllm-sr/d3-lite}
D3_REV=${D3_REV:-6c01fba14e74f63b70e1ef442b0b6d1b934339d5}   # the d3-lite revision this demo was tested with
D1_REPO=${D1_REPO:-LiquidAI/d1-2B}
D1_REV=${D1_REV:-8d1a2371d74692795ed438fef5c425f2978c80f0}   # the d1-2B revision this demo was written for
log() { echo "[setup] $*"; }
pipv() { local venv=$1; shift; python3 -m pip --python "$venv/bin/python" install --disable-pip-version-check -q "$@"; }

# 0. What the dashboard itself needs: JetPack's TensorRT and OpenCV in the system Python, and trtexec.
python3 -c "import tensorrt, cv2, numpy" || { echo "system Python needs JetPack's tensorrt and cv2 (python3-libnvinfer, python3-opencv)"; exit 1; }
command -v trtexec > /dev/null || { echo "trtexec not found (JetPack's TensorRT tools)"; exit 1; }
python3 -m pip --version > /dev/null || { echo "pip for the system Python is needed: sudo apt install python3-pip"; exit 1; }
mkdir -p models

# 1. D3 worker environment: PyTorch for CUDA 13, transformers, and the Gated DeltaNet kernels (flash-linear-attention).
if [ ! -f .d3-venv/.complete ]; then
  log "D3 environment (.d3-venv): PyTorch 2.14.1+cu130, transformers 5.17.0, flash-linear-attention 0.5.2"
  python3 -m venv --without-pip .d3-venv
  pipv .d3-venv --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 torchvision==0.29.1
  pipv .d3-venv transformers==5.17.0 accelerate==1.16.0 safetensors==0.8.0 huggingface_hub==1.33.0 \
    tokenizers==0.23.3 einops==0.8.2 pillow==13.0.0 numpy==2.5.4 opencv-python-headless==5.1.0.95
  pipv .d3-venv --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2
  touch .d3-venv/.complete
fi

# 2. d3-lite from Hugging Face (Apache-2.0, 1.8 GB), at a pinned revision.
if [ ! -f models/d3-lite/d3_server.py ]; then
  log "downloading $D3_REPO @ ${D3_REV:0:10} to models/d3-lite"
  .d3-venv/bin/hf download "$D3_REPO" --revision "$D3_REV" --local-dir models/d3-lite --exclude "assets/*" > /dev/null
fi

# 3. D1 worker environment and d1-2B (Liquid AI, LFM Open License v1.0, 3.8 GB): its own environment, because
#    d1-2B needs transformers 5.19 and D3's runtime is pinned to 5.17. The worker itself is d1_server.py.
if [ "${SKIP_D1:-0}" != 1 ]; then
  if [ ! -f .d1-venv/.complete ]; then
    log "D1 environment (.d1-venv): PyTorch 2.14.1+cu130, transformers 5.19.0"
    python3 -m venv --without-pip .d1-venv
    pipv .d1-venv --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 torchvision==0.29.1
    pipv .d1-venv transformers==5.19.0 accelerate==1.16.0 safetensors==0.8.0 huggingface_hub==1.33.0 tokenizers==0.23.3 einops==0.8.2 pillow==13.0.0 numpy==2.5.4
    touch .d1-venv/.complete
  fi
  if [ ! -f models/d1-2B/.complete ]; then
    log "downloading $D1_REPO @ ${D1_REV:0:10} to models/d1-2B (3.8 GB)"
    .d1-venv/bin/hf download "$D1_REPO" --revision "$D1_REV" --local-dir models/d1-2B --exclude "assets/*" --exclude ".eval_results/*" --exclude "*.png" --exclude "*.webp" --exclude "*.mp4" > /dev/null   # one flag per pattern
    touch models/d1-2B/.complete
  fi
fi

# 4. YOLO26n: weights from Ultralytics, exported to ONNX (boxes + 80 class scores, NMS done in app.py).
if [ ! -f models/yolo26n.onnx ]; then
  if [ ! -f .export-venv/.complete ]; then
    log "export environment (.export-venv): Ultralytics 8.4.230 on CPU PyTorch"
    python3 -m venv --without-pip .export-venv
    pipv .export-venv --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
    pipv .export-venv ultralytics==8.4.230 onnx==1.23.2 onnxslim==0.1.99 onnxruntime==1.32.0
    touch .export-venv/.complete
  fi
  log "exporting yolo26n to ONNX"
  (cd models && YOLO_CONFIG_DIR="$PWD/../.export-venv/ultralytics" ../.export-venv/bin/python -c '
from ultralytics import YOLO
YOLO("yolo26n.pt").export(format="onnx", imgsz=640, simplify=True, dynamic=False)
import onnx
out = [d.dim_value for d in onnx.load("yolo26n.onnx").graph.output[0].type.tensor_type.shape.dim]
assert out == [1, 84, 8400], f"unexpected ONNX output {out}: app.py expects boxes + 80 class scores per anchor"
' > /dev/null)
fi

# 5. TensorRT engine for this GPU and TensorRT version (rebuild after a JetPack upgrade: delete it and run setup again).
if [ ! -f models/yolo26n_fp32.engine ]; then
  log "building the TensorRT engine (a few minutes)"
  trtexec --onnx=models/yolo26n.onnx --saveEngine=models/yolo26n_fp32.engine > models/trtexec.log 2>&1 \
    || { tail -20 models/trtexec.log; exit 1; }
fi

log "done. Start the demo with ./demo.sh start"
