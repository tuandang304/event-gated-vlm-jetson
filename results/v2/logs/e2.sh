#!/bin/bash
# Post-hoc measurement corrections (reviewer E2): re-measure SmolVLM2 idle power; cache-disabled 45-min stability for the other two VLMs.
set -u
B=~/llama_bench_orx/llama.cpp/build/bin; M=~/evg/models; OUT=~/evg/results_v2; DATA=~/evg/mds
PY="env PYTHONPATH=$HOME/evg/pylib $HOME/venvs/u830/bin/python"
cd ~/evg/code
one() {  # $1 model basename, $2 tag
  curl -sf localhost:8080/health >/dev/null && { echo port busy; return 1; }
  LD_LIBRARY_PATH=$B nohup $B/llama-server -m $M/$1-Q4_K_M.gguf --mmproj $M/mmproj-$1-Q8_0.gguf --port 8080 -c 2048 -np 1 -ngl 99 --cache-ram 0 > ~/evg/server_$1_e2.log 2>&1 < /dev/null &
  SPID=$!
  for i in $(seq 150); do curl -sf localhost:8080/health >/dev/null && break; sleep 2; done
  sleep 60
  echo "=== $(date +%T) $1 idle"; top -bn1 | head -12 | tail -6
  timeout 62 tegrastats --interval 200 --logfile $OUT/idle_$1_remeasure.log
  echo "=== $(date +%T) $1 stability"
  $PY -m eval.stability --videos $DATA/test --pid $SPID --minutes 45 --out $OUT/stability_cache0_$2.jsonl
  kill $SPID; sleep 10
}
one SmolVLM2-2.2B-Instruct smolvlm2
one Qwen2-VL-2B-Instruct qwen2vl2b
echo "=== $(date +%T) e2 done"
