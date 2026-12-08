#!/usr/bin/env bash
# Start/stop the Jetson Vision dashboard (app.py) and the D3 decision worker (d3_server.py).
# Usage: ./demo.sh start | stop | restart | status | log | d3log
cd "$(dirname "$0")" || exit 1
PORT=${PORT:-8080}
D3_PORT=${D3_PORT:-8899}
D3_DIR=models/d3-lite

running() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

start_d3() {
  if [ ! -x .d3-venv/bin/python ] || [ ! -f "$D3_DIR/d3_server.py" ]; then
    echo "D3 worker: not installed (YOLO only)"; return
  fi
  if running .d3.pid; then echo "D3 worker: already running (pid $(cat .d3.pid))"; return; fi
  # D3_FUSED=0: the fused kernels are AMD-only; TRITON_CACHE_AUTOTUNING=1 keeps kernel tuning across restarts.
  D3_FUSED=0 TRITON_CACHE_AUTOTUNING=1 setsid nohup .d3-venv/bin/python "$D3_DIR/d3_server.py" \
    --model "$D3_DIR" --device cuda:0 --host 127.0.0.1 --port "$D3_PORT" > d3.log 2>&1 < /dev/null &
  echo $! > .d3.pid
  echo "D3 worker: starting (pid $!), loads in ~20 s; the very first start compiles GPU kernels for ~2 min"
}

start_app() {
  if running .demo.pid; then echo "dashboard: already running (pid $(cat .demo.pid))"; return; fi
  PORT=$PORT D3_URL="http://127.0.0.1:$D3_PORT" setsid nohup python3 app.py > demo.log 2>&1 < /dev/null &
  echo $! > .demo.pid
  sleep 4
  if running .demo.pid; then
    echo "dashboard: started (pid $(cat .demo.pid))"
    if [ -n "${HOST:-}" ] && [ "$HOST" != 0.0.0.0 ]; then echo "  open http://$HOST:$PORT"; else
      for ip in $(hostname -I); do
        case "$ip" in 192.168.*|10.*|100.*) echo "  open http://$ip:$PORT" ;; esac
      done
    fi
  else
    echo "dashboard: failed to start:"; tail -20 demo.log; rm -f .demo.pid; return 1
  fi
}

stop_one() {  # pidfile name
  if running "$1"; then kill "$(cat "$1")"; echo "$2: stopped"; else echo "$2: not running"; fi
  rm -f "$1"
}

case "${1:-start}" in
  start) start_d3; start_app ;;
  stop) stop_one .demo.pid dashboard; stop_one .d3.pid "D3 worker" ;;
  restart) "$0" stop; sleep 2; "$0" start ;;
  status)
    if running .demo.pid; then echo "dashboard: running (pid $(cat .demo.pid))"; else echo "dashboard: not running"; fi
    if running .d3.pid; then
      echo "D3 worker: running (pid $(cat .d3.pid)), health: $(curl -s -m 2 "http://127.0.0.1:$D3_PORT/health" || echo 'not answering yet (loading)')"
    else echo "D3 worker: not running"; fi
    ;;
  log) tail -f demo.log ;;
  d3log) tail -f d3.log ;;
  *) echo "usage: $0 start|stop|restart|status|log|d3log"; exit 1 ;;
esac
