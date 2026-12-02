# Locked protocol (written before any held-out run)

**Claim (decided early):** equal event F1 at far lower cost. Not "better F1".

**Data.** Real static-camera clips (Intel IoT sample-videos; sources in README). Event = "a person is
present" (contiguous presence, gaps <= 1 s merged). GT proposed by yolov8m (not the gate's yolov8n), boundaries
checked by eye on 1 fps sheets. *Dev* (all tuning/selection): people-detection, face-demographics-walking
(8 events, 111 s). *Test* (opened once, frozen config): one-by-one-person-detection, worker-zone-detection
(11 events, 215 s). Limits: 4 clips, 2 indoor/industrial scenes, 11 test events; events are long relative to the
tolerance; GT is time-only. Earlier smoke runs (synthetic, vtest composite) were used only to debug code and
to pick the VLM/prompt/schema; nothing was tuned on dev or test beforehand.

**Fixed for every method:** VLM (Qwen2.5-VL-3B Q4_K_M, llama-server -c 2048 -np 1, T=0, JSON-schema decoding),
prompt, image width, evaluation rules (`eval:` in configs/default.yaml), tegrastats procedure, Jetson Orin Nano
MAXN_SUPER, same server for all rows. All numbers come from `scripts/reproduce.py`.

**Methods.** Published baselines requested: periodic 1/2/5 s. Custom baselines (built from the gate parts):
(a) `diff_only` = stage 1 alone, threshold selected on dev by the same rule; (b) `periodic_matched` = periodic
with period = test duration / gate calls (same VLM budget as the gate; uses only the gate's call count).
Ablations: gate minus each stage, same thresholds.

**Selection (dev only).** Grid in `sweep:` (gate) and `sweep_diff_only:`. Pick the point with maximal dev call
reduction among those with dev F1 >= `protocol.min_dev_f1` (0.85); ties -> higher F1, then grid order.

**Pass rules (test).** P1: call reduction vs periodic 1 s >= 80%. P2: lower 95% bound of
F1(gate) - F1(periodic 1 s) >= -0.15 (non-inferiority). P3 (only for the word "beats"): lower bound of
F1(gate) - F1(periodic_matched) > 0. P4: energy per event below periodic 1 s. Not loosened afterwards; if a rule
fails or is inside noise, that is reported.

**Repeats.** The full test pipeline is run 3 times (R=3) on the same hardware. VLM decoding is deterministic, so
F1 and call counts are expected to coincide across repeats; latency, RAM, energy vary. We report mean +/- SD
over repeats and check that F1 is identical. This is *not* a seed analysis of data; there is a single data split.

**Intervals.** F1 difference CI: bootstrap (2000) resampling GT events (shared by both methods, paired recall)
and predicted events (independent per method, conservative), computed from repeat 1.

**Not run:** other VLMs/scales, other scenes, moving cameras, energy idle-subtraction, multi-stream load.
