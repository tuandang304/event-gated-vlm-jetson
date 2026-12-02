# Periodic vs. event-gated VLM inference (Jetson Orin Nano 8GB, JetPack 6, offline)

```
gate/   stages.py (diff, SSIM, YOLO-nano+ByteTrack)  cascade.py  events.py (scoring, key-frame selection)
vlm/    backends.py  llama.cpp | ollama | mock (all localhost), JSON record parsing, optional cache
eval/   runner.py (one method over videos)  evaluate.py (metrics)  sweep.py  power.py (tegrastats)  config.py
configs/default.yaml   every threshold          scripts/reproduce.py   everything
```

## Setup (on the Jetson, no internet needed at run time)
Copy to the device beforehand: Python >= 3.10 with `numpy opencv-python-headless pyyaml matplotlib ultralytics`
(ByteTrack needs `lap`/`lapx`; install the wheel offline), `models/yolov8n.pt`, a llama.cpp `llama-server` built with
CUDA, and a VLM GGUF + mmproj. Start the server with the **prompt cache disabled** (the default 8 GiB cache grows
until the 8 GB board OOM-kills the server):
```bash
llama-server -m Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf \
  --port 8080 -c 2048 -np 1 -ngl 99 --cache-ram 0
```
(or Ollama: `vlm.backend: ollama`, `vlm.model: <tag>`).

## Run
```bash
pip install -e .[yolo]
python -m pytest tests                                    # self-checks
python scripts/reproduce.py --smoke --out results_smoke   # synthetic video, mock VLM, proxy detector: pipeline test only
# real run (protocol in PROTOCOL.md): DEV/TEST dirs hold <name>.mp4 + <name>.json (GT)
python scripts/reproduce.py --dev DEV --test TEST --out results --set vlm.backend=llamacpp
python scripts/reproduce.py --dev DEV --test TEST --out results --resume --set vlm.backend=llamacpp eval.power=false  # rescore saved outputs only
python scripts/make_paper.py --results results --test results/gt_test --videos TEST   # TEST holds the test .mp4 files (durations)   # tables/figures/numbers for paper.tex
pdflatex paper.tex && pdflatex paper.tex
```
Single pieces:
```bash
python -m eval.runner --videos DATA --method gate --tag gate --set gate.ssim.threshold=0.92
python -m eval.runner --videos DATA --method periodic:2 --tag periodic_2s
python -m eval.evaluate --runs runs/gate --gt DATA --ref runs/periodic_1s
```
`reproduce.py` runs: dev (periodic 1/2/5 s, gate sweep, diff-only sweep -> operating points by the written rule),
test (3 repeats of periodic 1/2/5, periodic-matched, diff-only, gate, three ablations), then writes
`table_main`, `table_ablation`, `table_dev`, `pass_rules.md`, `selected.json`, `pareto.png` and raw outputs.

## Data used in the paper
Clips from https://github.com/intel-iot-devkit/sample-videos (dev: `people-detection`, `face-demographics-walking`;
test: `one-by-one-person-detection`, `worker-zone-detection`). GT = "a person is present" intervals proposed by
`data/make_gt.py` (YOLOv8m, not the gate's detector) and checked by eye. `data/compose_real.py` and `data/synth.py`
are debugging aids only.

## GT format
`<video-stem>.json` next to each video: `{"events": [{"t_start": 8.0, "t_end": 12.0, "action": "...", "objects": [...]}]}`

## Definitions (same for every method)
- **Predicted event**: VLM records with confidence >= `min_confidence` and action not in `no_event_actions`,
  merged when < `merge_gap_s` apart. Matched one-to-one (greedy) to a GT event if it overlaps
  `[t_start - tol, t_end + tol]`. Matching is time-only; labels are not compared.
- **Call reduction** = 1 - calls / calls of the `reference_period_s` periodic run, pooled over videos.
- **Latency**: per VLM call (P50/P95 pooled). Gate cost is in `runs/*/*.json` (`gate.stage_s`).
- **Peak RAM / energy**: from `tegrastats` run during each method/video (system-wide `RAM used` max;
  `VDD_IN` summed x sampling interval, divided by predicted events). Energy covers the whole processing
  loop, not idle-subtracted. Without tegrastats these are NaN, never estimated.
- **Gate semantics**: a stage runs only if all earlier enabled stages fired; ablations delete a stage from
  the chain (so `no_diff` runs SSIM on every sampled frame). An event closes `event_gap_s` after the last
  fired frame, so the VLM call is made after the event, not at onset.
- **SSIM** is pooled on an 8x8 grid and the worst cell is used; global mean SSIM misses small objects.
- Sweeps use the on-disk VLM cache (original latency replayed, power off), so only F1 / call counts are meaningful there.

## Caveats
- `motion_proxy` detector and `mock` VLM exist only to exercise the pipeline; smoke numbers say nothing
  about real performance and must not be reported.
- Periodic baselines are decoded/handled in the same process; ByteTrack state spans gate gaps (frames it
  never saw), a consequence of cascading.
- Single run, no seeds: pipeline is deterministic given the VLM (temperature 0); report variance if the VLM is sampled.
- Post-hoc secondary metric (`f1_dup`) and energy per ground-truth event are documented in the deviation log of PROTOCOL.md.
