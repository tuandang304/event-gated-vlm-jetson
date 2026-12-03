#!/bin/bash
# Full PROTOCOL_v2 run on the Jetson (see PROTOCOL_v2.md). Each phase resumes from existing outputs.
# The script starts one llama-server per VLM and stops that same process (its own child) before the next.
set -u
B=~/llama_bench_orx/llama.cpp/build/bin; M=~/evg/models; DATA=~/evg/mds; OUT=~/evg/results_v2
PY="env PYTHONPATH=$HOME/evg/pylib $HOME/venvs/u830/bin/python"
R="$PY scripts/reproduce_v2.py"
SPID=""
cd ~/evg/code
stop() { [ -n "$SPID" ] && kill -0 $SPID 2> /dev/null && { kill $SPID; for i in $(seq 30); do kill -0 $SPID 2> /dev/null || break; sleep 1; done; }; SPID=""; sleep 3; }
trap stop EXIT
start() {  # $1 model basename, $2 --cache-ram MiB
  if curl -sf localhost:8080/health > /dev/null; then echo "port 8080 already serving: refusing to start $1"; return 1; fi
  LD_LIBRARY_PATH=$B nohup $B/llama-server -m $M/$1-Q4_K_M.gguf --mmproj $M/mmproj-$1-Q8_0.gguf --port 8080 \
    -c 2048 -np 1 -ngl 99 --cache-ram $2 > ~/evg/server_$1_$2.log 2>&1 < /dev/null &
  SPID=$!
  for i in $(seq 150); do
    kill -0 $SPID 2> /dev/null || { echo "server $1 exited"; SPID=""; return 1; }
    if curl -sf localhost:8080/health > /dev/null; then
      echo "server $1 up pid $SPID"
      [ -f $OUT/idle_$1.log ] || { mkdir -p $OUT; sleep 10; timeout 62 tegrastats --interval 200 --logfile $OUT/idle_$1.log; }
      return 0
    fi
    sleep 2
  done
  echo "server $1 failed"; return 1
}
phase() { echo "=== $(date +%T) $*"; }
phase features; $R features --data $DATA --out $OUT || exit 1
start Qwen2.5-VL-3B-Instruct 0 || exit 1
phase dev;      $R dev --data $DATA --out $OUT --set vlm.backend=llamacpp || exit 1
stop
[ "${UNTIL:-}" = dev ] && { phase "stopping after dev (UNTIL=dev)"; exit 0; }
phase novlm;    $R novlm --data $DATA --out $OUT
start Qwen2.5-VL-3B-Instruct 0 || exit 1
phase test3b;   $R test --ablate --data $DATA --out $OUT --vlm qwen25vl3b --set vlm.backend=llamacpp || echo "test3b FAILED"
phase repeats;  $R repeats --data $DATA --out $OUT --vlm qwen25vl3b --set vlm.backend=llamacpp || echo "repeats FAILED"
phase realtime; $R realtime --data $DATA --out $OUT --vlm qwen25vl3b --set vlm.backend=llamacpp || echo "realtime FAILED"
stop
start Qwen2-VL-2B-Instruct 0 && { phase test2b; $R test --data $DATA --out $OUT --vlm qwen2vl2b --set vlm.backend=llamacpp || echo "test2b FAILED"; stop; }
start SmolVLM2-2.2B-Instruct 0 && { phase testsmol; $R test --data $DATA --out $OUT --vlm smolvlm2 --set vlm.backend=llamacpp || echo "testsmol FAILED"; stop; }
for CR in 8192 0; do
  start Qwen2.5-VL-3B-Instruct $CR && { phase stability $CR; $PY -m eval.stability --videos $DATA/test --pid $SPID --minutes 45 --out $OUT/stability_cache$CR.jsonl; stop; }
done
phase report; $R report --data $DATA --out $OUT
phase done
