#!/bin/bash
# Re-run of Qwen2-VL-2B test only (server was SIGKILLed in the first pass). Frozen protocol; resume=True keeps finished clips.
set -u
B=~/llama_bench_orx/llama.cpp/build/bin; M=~/evg/models; OUT=~/evg/results_v2; DATA=~/evg/mds
PY="env PYTHONPATH=$HOME/evg/pylib $HOME/venvs/u830/bin/python"
cd ~/evg/code
LD_LIBRARY_PATH=$B nohup $B/llama-server -m $M/Qwen2-VL-2B-Instruct-Q4_K_M.gguf --mmproj $M/mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf --port 8080 -c 2048 -np 1 -ngl 99 --cache-ram 0 > ~/evg/server_Qwen2-VL-2B_rerun.log 2>&1 < /dev/null &
SPID=$!
for i in $(seq 150); do curl -sf localhost:8080/health >/dev/null && break; kill -0 $SPID 2>/dev/null || { echo server exited; exit 1; }; sleep 2; done
echo "=== $(date +%T) rerun test2b"
$PY scripts/reproduce_v2.py test --data $DATA --out $OUT --vlm qwen2vl2b --set vlm.backend=llamacpp || echo "test2b FAILED"
kill $SPID; sleep 5
echo "=== $(date +%T) report"; $PY scripts/reproduce_v2.py report --data $DATA --out $OUT
echo "=== $(date +%T) done"
