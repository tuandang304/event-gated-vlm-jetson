#!/bin/bash
# Post-hoc extensions (reviewer E6, E4): Qwen2-VL-2B cost re-run (repeat1_qwen2vl2b: gate, periodic 5 s, matched),
# then real-time runs of gate and periodic 5 s on all 12 test clips with the primary VLM (realtimeall_qwen25vl3b).
set -u
B=~/llama_bench_orx/llama.cpp/build/bin; M=~/evg/models; OUT=~/evg/results_v2; DATA=~/evg/mds
R="env PYTHONPATH=$HOME/evg/pylib $HOME/venvs/u830/bin/python scripts/reproduce_v2.py"
cd ~/evg/code
srv() {  # $1 model basename
  curl -sf localhost:8080/health >/dev/null && { echo port busy; return 1; }
  LD_LIBRARY_PATH=$B nohup $B/llama-server -m $M/$1-Q4_K_M.gguf --mmproj $M/mmproj-$1-Q8_0.gguf --port 8080 -c 2048 -np 1 -ngl 99 --cache-ram 0 > ~/evg/server_$1_e3.log 2>&1 < /dev/null &
  SPID=$!
  for i in $(seq 150); do curl -sf localhost:8080/health >/dev/null && { echo "=== $(date +%T) $1 up"; return 0; }; kill -0 $SPID || return 1; sleep 2; done; return 1
}
stop() { kill $SPID; for i in $(seq 30); do kill -0 $SPID 2>/dev/null || break; sleep 1; done; sleep 5; }
srv Qwen2-VL-2B-Instruct && { $R repeats --data $DATA --out $OUT --vlm qwen2vl2b --set vlm.backend=llamacpp protocol.cost_repeats=2 || echo "recost FAILED"; stop; }
srv Qwen2.5-VL-3B-Instruct && { echo "=== $(date +%T) realtime all"; $R realtime --all-clips --data $DATA --out $OUT --vlm qwen25vl3b --set vlm.backend=llamacpp || echo "realtimeall FAILED"; stop; }
echo "=== $(date +%T) e3 done"
