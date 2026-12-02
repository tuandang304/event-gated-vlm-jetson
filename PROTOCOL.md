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

## Deviation log (written after the held-out run; the locked rules above are unchanged)
1. **Locked metric kept as primary and reported as locked.** Selection on dev, pass rules P1-P4 and the CI procedure are
   unchanged and are evaluated on it. All locked numbers were reproduced bit-for-bit by rescoring the raw run outputs.
2. **Defect found in the locked evaluation (after seeing test results).** The merge rule (records at most 2 s apart form one
   predicted event) fails for the 2 s periodic schedule on the 59.94 fps clip: 120 frames are 2.002 s apart, just above the
   2.0 s gap (found by the independent reviewer); it is also shorter than the 5 s period. Repeated correct calls inside one long
   event were then counted as separate predicted events and the one-to-one matcher scored the extras as false positives
   (periodic 2 s locked precision 0.32 although every record was a correct "person present"). The gate's own calls are split
   the same way. This penalises call spacing, not errors.
3. **Secondary metric added post-hoc:** a predicted event that overlaps an already-matched ground-truth event is a
   *duplicate* (neither TP nor FP) (`f1_dup`). Pass rules are reported under both metrics; neither is used for selection.
   It was designed after seeing which events were affected, so it is exploratory, not a pre-registered result.
4. **Energy per event:** the locked denominator (predicted events) inherits the same artefact; *energy per ground-truth
   event* (`energy_j_per_gt_event`, fixed denominator) and total energy were added post-hoc and are the quantities
   compared in the paper; the locked quantity stays in the CSVs.
5. **Serving bug:** two earlier runs lost the VLM server to out-of-memory kills (llama.cpp prompt cache, default 8 GiB);
   the reported runs use `--cache-ram 0` and were run from scratch. Earlier runs are not used.
7. **Energy estimator changed after review:** the run-time estimate `samples x 0.2 s x mean power` undercounts by about 3%
   (tegrastats start/stop). The reported energy is mean VDD_IN power x loop wall time (`eval/evaluate.py`), recomputed from
   the stored raw outputs; all energy numbers in the tables use it. A fixed-window energy (loop energy + measured idle power
   4.57 W for the time a loop finishes before the video ends; idle measured over 60 s with the server resident,
   `idle_tegrastats.log`) and the real-time factor (loop wall time / video duration) were added; periodic 1 s and 2 s run
   slower than real time on this board.
8. **Known asymmetries kept as run (not rerun):** (a) periodic baselines decode every frame, the gate skips ~11/12 (about 3 s
   per video of extra non-VLM work, ~2-3% of loop energy for periodic-matched); (b) the diff-only grid extends to 0.05/0.1
   while the gate grid stops at 0.02 (the gate's selected value is on its grid edge); (c) GT boundaries are quantised to 1 s;
   (d) the test videos are 76% occupied and 9/11 events last >= 11 s (dev: 42% occupied), so a blind timer at the gate's budget
   is unlikely to miss events; (e) the VLM answered "active" on all 21 gate calls, so the metric scores call timing only;
   (f) the bootstrap gives zero recall variance when 11/11 events are found (exact 95% lower bound 0.72), so the intervals are
   anti-conservative; (g) `--resume` reuses outputs by file name only.
9. **Rescoring of the Jetson outputs** was done on a different (x86) machine with `scripts/reproduce.py --resume`; no model was
   run there.
