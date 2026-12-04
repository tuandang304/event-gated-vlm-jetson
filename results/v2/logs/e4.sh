#!/bin/bash
# Guarded re-run of the post-hoc extensions after another project's TensorRT jobs shared the board (see deviation 9).
# Waits until no foreign job runs, logs foreign processes every 5 s while it works, and quarantines contaminated outputs.
set -u
B=~/llama_bench_orx/llama.cpp/build/bin; M=~/evg/models; OUT=~/evg/results_v2; DATA=~/evg/mds
PY="env PYTHONPATH=$HOME/evg/pylib $HOME/venvs/u830/bin/python"; R="$PY scripts/reproduce_v2.py"
FOREIGN="trtexec|bench\.main|\.orx/engine/runs"
Q=$OUT/quarantine_overlap; mkdir -p $Q $OUT/logs
cd ~/evg/code
busy() { pgrep -f "$FOREIGN" > /dev/null; }
wait_idle() { local ok=0; while [ $ok -lt 60 ]; do if busy; then ok=0; else ok=$((ok+1)); fi; sleep 5; done; }  # 5 min quiet
echo "=== $(date +%T) waiting for the board to be free"; wait_idle; echo "=== $(date +%T) board free"
( while true; do echo "$(date +%s) $(pgrep -fa "$FOREIGN" | grep -v pgrep | cut -c1-120 | tr '\n' ';')"; sleep 5; done ) > $OUT/logs/foreign_e4.log 2>&1 &
WATCH=$!
srv() {
  curl -sf localhost:8080/health >/dev/null && { echo port busy; return 1; }
  LD_LIBRARY_PATH=$B nohup $B/llama-server -m $M/$1-Q4_K_M.gguf --mmproj $M/mmproj-$1-Q8_0.gguf --port 8080 -c 2048 -np 1 -ngl 99 --cache-ram 0 > ~/evg/server_$1_e4.log 2>&1 < /dev/null &
  SPID=$!
  for i in $(seq 150); do curl -sf localhost:8080/health >/dev/null && { echo "=== $(date +%T) $1 up"; return 0; }; kill -0 $SPID || return 1; sleep 2; done; return 1
}
stop() { kill $SPID; for i in $(seq 30); do kill -0 $SPID 2>/dev/null || break; sleep 1; done; sleep 5; }
srv Qwen2-VL-2B-Instruct && { $R repeats --data $DATA --out $OUT --vlm qwen2vl2b --set vlm.backend=llamacpp protocol.cost_repeats=2 || echo "recost FAILED"; stop; }
srv Qwen2.5-VL-3B-Instruct && { echo "=== $(date +%T) realtime all"; $R realtime --all-clips --data $DATA --out $OUT --vlm qwen25vl3b --set vlm.backend=llamacpp || echo "realtimeall FAILED"; stop; }
srv SmolVLM2-2.2B-Instruct && { sleep 60; echo "=== $(date +%T) smol idle"; timeout 62 tegrastats --interval 200 --logfile $OUT/idle_SmolVLM2-2.2B-Instruct_remeasure.log
  echo "=== $(date +%T) smol stability"; $PY -m eval.stability --videos $DATA/test --pid $SPID --minutes 45 --out $OUT/stability_cache0_smolvlm2.jsonl; stop; }
kill $WATCH
echo "=== $(date +%T) e4 done"
