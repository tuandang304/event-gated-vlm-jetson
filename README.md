# Periodic vs. event-gated VLM inference (Jetson Orin Nano 8GB, JetPack 6, offline)

```
gate/   stages.py (diff, SSIM, YOLO-nano+ByteTrack)  cascade.py  events.py (scoring, key-frame selection)
vlm/    backends.py  llama.cpp | ollama | mock (all localhost), JSON record parsing, optional cache
eval/   runner.py (one method over videos)  evaluate.py (metrics)  sweep.py  power.py (tegrastats)  config.py
configs/default.yaml   every threshold          scripts/reproduce.py   everything
```

## Setup (on the Jetson, no internet needed at run time)
Copy to the device beforehand: a wheel set for `numpy opencv-python-headless pyyaml matplotlib` (JetPack's
system OpenCV also works), `ultralytics` + `models/yolov8n.pt` (the weights path is in the config), and a
VLM served locally, e.g.
`llama-server -m qwen2-vl-2b-q4.gguf --mmproj mmproj.gguf --port 8080` (set `vlm.backend: llamacpp`)
or Ollama (`vlm.backend: ollama`, `vlm.model: <tag>`). Python >= 3.10.

## Run
```bash
pip install -e .[yolo]
python -m pytest tests                                   # self-checks (SSIM, matching, tegrastats parser, JSON parse)
python scripts/reproduce.py --smoke --out results_smoke  # synthetic video, mock VLM, proxy detector: pipeline test only
sudo -v   # tegrastats needs root on some images
python scripts/reproduce.py --videos DATA --out results  # real: DATA/<name>.mp4 + DATA/<name>.json (GT)
```
Single pieces:
```bash
python -m eval.runner --videos DATA --method gate --tag gate --set gate.ssim.threshold=0.92
python -m eval.runner --videos DATA --method periodic:2 --tag periodic_2s
python -m eval.evaluate --runs runs/gate --gt DATA --ref runs/periodic_1s
```
`reproduce.py` writes `table_main.{csv,md}` (periodic 1/2/5 s + gate), `table_ablation.{csv,md}`
(full, no_diff, no_ssim, no_detect), `sweep.csv`, `pareto.png`, and raw per-video outputs in `runs/`.

## GT format
`DATA/<video-stem>.json`: `{"events": [{"t_start": 8.0, "t_end": 12.0, "action": "...", "objects": [...]}]}`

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
