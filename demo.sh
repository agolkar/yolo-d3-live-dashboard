#!/usr/bin/env bash
# Start/stop the Jetson Vision dashboard (app.py). app.py itself starts and stops the decision workers,
# one loaded at a time: D3 (d3-lite, models/d3-lite/d3_server.py) and D1 (d1-2B, d1_server.py).
# Usage: ./demo.sh start | stop | restart | status | log | d3log | d1log
cd "$(dirname "$0")" || exit 1
PORT=${PORT:-8080}
export D3_PORT=${D3_PORT:-8899} D1_PORT=${D1_PORT:-8897}

running() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

start_app() {
  if running .demo.pid; then echo "dashboard: already running (pid $(cat .demo.pid))"; return; fi
  PORT=$PORT setsid nohup python3 app.py > demo.log 2>&1 < /dev/null &
  echo $! > .demo.pid
  sleep 4
  if running .demo.pid; then
    echo "dashboard: started (pid $(cat .demo.pid)); decision model ${DECIDER:-d3} loading in the background"
    if [ -n "${HOST:-}" ] && [ "$HOST" != 0.0.0.0 ]; then echo "  open http://$HOST:$PORT"; else
      for ip in $(hostname -I); do
        case "$ip" in 192.168.*|10.*|100.*) echo "  open http://$ip:$PORT" ;; esac
      done
    fi
  else
    echo "dashboard: failed to start:"; tail -20 demo.log; rm -f .demo.pid; return 1
  fi
}

stop_one() {  # pidfile name: TERM to the process group, KILL after 30 s
  if running "$1"; then
    local pid; pid=$(cat "$1")
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
    for _ in $(seq 1 150); do kill -0 "$pid" 2>/dev/null || break; sleep 0.2; done
    kill -0 "$pid" 2>/dev/null && { kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid"; }
    echo "$2: stopped"
  else echo "$2: not running"; fi
  rm -f "$1"
}

worker_status() {  # pidfile name port
  if running "$1"; then
    echo "$2: loaded (pid $(cat "$1")), health: $(curl -s -m 2 "http://127.0.0.1:$3/health" || echo 'not answering yet (loading)')"
  else echo "$2: not loaded"; fi
}

case "${1:-start}" in
  start) start_app ;;
  stop)
    stop_one .demo.pid dashboard          # app.py stops the worker it loaded
    stop_one .d3.pid "D3 worker"          # in case app.py could not
    stop_one .d1.pid "D1 worker" ;;
  restart) "$0" stop; sleep 2; "$0" start ;;
  status)
    if running .demo.pid; then echo "dashboard: running (pid $(cat .demo.pid))"; else echo "dashboard: not running"; fi
    worker_status .d3.pid "D3 worker (d3-lite)" "$D3_PORT"
    worker_status .d1.pid "D1 worker (d1-2B)" "$D1_PORT" ;;
  log) tail -f demo.log ;;
  d3log) tail -f d3.log ;;
  d1log) tail -f d1.log ;;
  *) echo "usage: $0 start|stop|restart|status|log|d3log|d1log"; exit 1 ;;
esac
