# PROTOCOL v2 (frozen before any test clip is processed; freeze commit recorded in git history)

Status: approved by the user (MEVA; three VLMs; full run; rubric-only semantic scoring, no human audit). Frozen at the
commit that adds this sentence; deviations are logged at the end. v1 results stay as they are.

## 1. Data
**Source:** MEVA (Multiview Extended Video with Activities), CC BY 4.0. Videos: public S3 bucket
`mevadata-public-01/drops-123-r13/` (5-min clips, static cameras, 4 sites: school, bus, hospital, admin; indoor and
outdoor). Annotations: `meva-data-repo` (Kitware), 769 annotated clips, frame-level activity spans
(`*.activities.yml`, 37 activity types such as `person_enters_through_structure`, `person_opens_facility_door`,
`vehicle_turns_left`, `person_talks_to_person`) and per-frame actor boxes with object types (`*.geom.yml`, `*.types.yml`).
Why: real surveillance, many scenes, sub-second boundaries, semantic labels, outdoor distractors, no hand labels by us.

**Split (disjoint cameras; dev and test share sites):** `data/meva.py select` shuffles the 29 annotated cameras with
seed 2026, gives the first 6 to dev and the rest to test, then draws clips (≥ 290 s) per regime in shuffled order, every
clip of a part from a different camera: up to 2 per regime for dev, 4 per regime for test. Result (`data/meva_split.json`):

| part | regime | clip | camera | int/ext | instances | occupancy |
|---|---|---|---|---|---|---|
| dev | A | `2018-03-11.16-25-01.16-30-01.school.G336` | G336 | ext | 8 | 0.11 |
| dev | A | `2018-03-07.17-05-00.17-10-00.admin.G329` | G329 | int | 5 | 0.02 |
| dev | B | `2018-03-11.16-10-08.16-15-08.hospital.G301` | G301 | ext | 8 | 0.28 |
| dev | C | `2018-03-07.17-05-00.17-10-00.bus.G508` | G508 | int | 27 | 1.00 |
| dev | C | `2018-03-11.16-40-00.16-45-00.school.G330` | G330 | int | 142 | 0.93 |
| test | A | `2018-03-07.16-55-01.17-00-01.admin.G326` | G326 | int | 25 | 0.15 |
| test | A | `2018-03-09.10-20-00.10-25-00.bus.G506` | G506 | ext | 4 | 0.02 |
| test | A | `2018-03-11.16-25-01.16-30-01.school.G339` | G339 | ext | 14 | 0.06 |
| test | A | `2018-03-11.11-35-04.11-40-04.school.G300` | G300 | ext | 13 | 0.11 |
| test | B | `2018-03-11.16-40-01.16-45-00.school.G328` | G328 | ext | 11 | 0.45 |
| test | B | `2018-03-11.11-20-08.11-25-08.hospital.G436` | G436 | ext | 21 | 0.46 |
| test | B | `2018-03-07.17-00-01.17-05-01.bus.G505` | G505 | ext | 73 | 0.49 |
| test | B | `2018-03-07.17-30-00.17-35-00.school.G639` | G639 | ext | 11 | 0.34 |
| test | C | `2018-03-11.16-30-00.16-35-00.school.G299` | G299 | int | 88 | 1.00 |
| test | C | `2018-03-15.15-10-00.15-15-00.school.G424` | G424 | ext | 98 | 0.77 |
| test | C | `2018-03-09.10-10-01.10-15-01.bus.G340` | G340 | ext | 34 | 0.61 |
| test | C | `2018-03-09.10-15-00.10-20-00.school.G421` | G421 | int | 48 | 1.00 |

Test: 12 clips, 60 min, 12 distinct cameras, 440 activity instances. Dev: 5 clips (only one dev camera
qualifies for regime B), 190 instances. All clips are 30.0 fps (checked); no activity has more than one span.

**Regimes (assigned from annotations and camera metadata only, before any run):**
- A sparse: occupancy (fraction of the clip covered by the union of annotated activity spans; actor boxes are not
  used) ≤ 20%, and ≥ 3 instances.
- C dense: occupancy ≥ 60% and ≥ 5 instances (a 1-instance clip would be trivially solved).
- B distractor: outdoor camera (site metadata) with 20–60% occupancy; scenes with foliage/vehicles/lighting change.
Test target: 4 clips per regime, ≥ 50 activity instances in total (checked from annotations before freezing).

**Known GT limitation:** MEVA boxes cover actors of annotated activities; people not taking part in an annotated
activity may be unboxed. Occupancy is therefore a lower bound and is reported as such.

## 2. Events and metrics (spacing-invariant, decided a priori; `eval/metrics2.py`)
An **alert** is a positive VLM record (confidence ≥ 0.3, action not empty and not in {none, nothing, idle, no action,
parked, stationary, static, still}, trailing punctuation ignored); its time is the key-frame time. Each GT instance
has a window [t0 − 1 s, t1 + 1 s].
- **Detection:** an instance is detected if an alert lies in its window. Alerts inside no window are **false alarms (FA)**.
  Primary timing metric **onset-F1 = 2D / (2D + (N − D) + FA)** (D detected of N instances): instance-level, so repeated
  alerts inside an occupied window earn nothing and alert spacing cannot create false positives. Also reported: recall,
  **timely recall** (an alert in [t0 − 1, t0 + 5 s]), FA per hour, alert precision, and per-clip (macro) onset-F1.
- **Coverage** (state persistence): GT-occupied seconds [k, k+1) with an alert in (k + 1 − 5 s, k + 1].
- **Event-to-alert latency:** per detected instance, completion time of the first alert in its window minus t0.
  Completion times use a FIFO queue over the measured per-call latencies, a_i = max(t_issue_i, a_{i−1}) + latency_i, with
  t_issue the video time at which the call was issued (after event grouping, i.e. up to 1.5 s after activity stops or
  10 s into continuous activity). For methods slower than real time this queue grows without bound — a live system
  would drop frames instead — so their latency is reported but flagged. Validated by real-time paced runs (`realtime`
  phase, gate and periodic 5 s, primary VLM, first clip of each regime), where frames that arrive while busy are dropped
  and completion times are measured.
- **Semantic quality** (rubric, positive alerts inside windows): object F1 of the record's `objects` list (not the
  description) mapped by a fixed synonym table to {person, vehicle, bicycle, object} against the actor types of the
  overlapping instances (MEVA types person/vehicle/bicycle; bag/other/receptacle → object); action accuracy: the record's
  action + description matched by fixed regex tables to activity groups {vehicle interaction, vehicle motion,
  enter/exit, door, carry/object, communicate, device, posture, bicycle} against the overlapping instances' groups
  (instances in group "other" are not scorable and are excluded); **correctly described instance**: an instance in at
  least one in-window alert whose group the record names; unsupported-object rate: in-window alerts naming a mapped
  object type absent from the overlapping instances (upper bound on hallucination); JSON validity over all records.
  No human audit (user decision): the rubric is reported as rubric-based with unmeasured reliability.
- **Cost:** VLM calls, per-call latency, peak RAM, loop energy (mean VDD_IN × wall), fixed-window energy (loop + idle
  power of the board with that VLM's server resident, measured 60 s after server start, × max(0, clip − wall)), real-time
  factor, window energy per detected instance (rubric-free) and per correctly described instance.

## 3. Methods (configs/v2.yaml)
Periodic 1/2/5 s; periodic-matched (per-clip period = clip length / full-gate calls on that clip); diff-only; hist-only
(HSV 16x8 histogram Bhattacharyya distance between sampled frames, a classic shot/keyframe trigger); detector-only
(YOLO + ByteTrack, fires on new/moved tracks, alert = track classes, no VLM; run once); full gate v2:
1. adaptive stage-1 threshold: pixel changed if |Δ| > max(25, median|Δ| + 3·1.4826·MAD|Δ|) (k = 3 fixed a priori;
   the diff-only baseline uses the same adaptive stage 1, the −adaptive ablation uses k = 0);
2. stage 3: 2-D centre displacement / frame diagonal > 0.02 or |log area ratio| > log 1.5, measured from the track's
   box at its last trigger (slow motion accumulates); classes {person, bicycle, car, motorcycle, bus, truck};
3. lifecycle: one call per grouped event (as v1) plus an optional heartbeat: when no event is open, at most once
   per H s, check for confirmed tracks (≥ 2 sightings; reusing this frame's detection if stage 3 ran) and, if any,
   call the VLM on that frame (needs stage 3);
4. gate-ROI variant: the key-frame is cropped to the union of the boxes of the tracks that triggered it (all tracks if
   none), enlarged by 20% of the union size + 16 px on each side, before the 448 px resize.
   No exit call (not implemented). Ablations (primary VLM only, all regimes, reported per regime): −adaptive (k = 0),
   −SSIM, −detect, −heartbeat (if H > 0 selected); ROI is a variant, not an ablation.

## 4. Selection (dev only, primary VLM Qwen2.5-VL-3B; the same operating points are used for every VLM)
Same stage-1 values for gate and diff-only {0.002, 0.005, 0.01, 0.02, 0.05, 0.1}; gate adds SSIM {0.8, 0.9} and
heartbeat H ∈ {0, 10, 30} s (the heartbeat needs the detector, so diff-only has none); hist-only threshold
{0.05, 0.1, 0.2, 0.3, 0.4, 0.5}. Rule: maximise dev call reduction (vs. the ⌈duration⌉ calls of periodic 1 s, computed,
not run) subject to pooled dev onset-F1 ≥ 0.8; ties → higher F1, then grid order. Fallback if no point reaches 0.8:
highest dev onset-F1, ties → fewer calls (logged). Sweeps replay a per-frame feature
cache (`eval/features.py`; exact for diff/SSIM/hist, verified by `tests/test_replay.py`; the tracker in the cache sees
every sampled frame, unlike the live cascade). The selected points are then run live on dev and their live onset-F1 is
reported with their call counts (`dev_live.json`) to show how far replay and live differ. Selection never uses test data.

## 5. VLMs
Qwen2.5-VL-3B-Instruct (primary), Qwen2-VL-2B-Instruct and SmolVLM2-2.2B-Instruct, all Q4_K_M with Q8_0 projector, the
same llama-server build (`-c 2048 -np 1 -ngl 99 --cache-ram 0`), prompt and JSON schema. Operating points are selected
with the primary VLM only.

## 6. Pass rules (test, per VLM; full gate v2 at the selected point)
- P1 call reduction ≥ 80% vs periodic 1 s (pooled).
- P2 non-inferiority of onset-F1 vs periodic 2 s, margin 0.10: lower bound of the 95% clip-level paired bootstrap CI
  (resampling within regimes) ≥ −0.10 and Holm-adjusted one-sided bootstrap p (share of draws ≤ −0.10) < 0.05.
- P3 onset-F1 above periodic-matched on the 8 regime A+B clips (where gating is designed to help): exact one-sided paired
  permutation test (2^8 swaps), Holm-adjusted p < 0.05.
- P4 window energy per detected instance below periodic-matched (pooled; primary VLM: also mean over 3 repeats).
- P5 false alarms per hour below diff-only on the 8 regime A+B clips: exact one-sided paired permutation test, Holm-adjusted
  p < 0.05, and gate recall on those clips ≥ diff-only recall − 0.10 (a gate that never fires cannot pass).
Holm correction over {P2, P3, P5} per VLM. Regime-level comparisons with 4 clips are reported as exploratory.

## 7. Statistics
Clip-level paired bootstrap (10 000, resampling within regimes) and exact paired permutation tests (`eval/metrics2.py`);
pooled (micro) and per-clip (macro) metrics are both reported because one dense clip can dominate pooled counts;
Clopper–Pearson intervals for every reported proportion (recall, alert precision, action accuracy). One full run per
VLM (decoding is deterministic, T = 0); cost metrics repeated 3× for gate, matched and periodic 5 s with the primary VLM.

## 8. Systems test
45-min continuous stream of requests (a new frame each request, stepping 2 s through all test clips without repeats)
to the primary-VLM server with `--cache-ram 8192` (default) and `--cache-ram 0`; log server RSS (ps) and system memory in
use (/proc/meminfo) after every request (`eval/stability.py`); report memory vs. requests and whether the server survives.

## 9. Budget (estimate, Jetson time)
Features ≈ 0.5 h; dev ≈ 1–2 h; primary-VLM test with ablations, repeats and real-time runs ≈ 12 h; each further VLM ≈ 7 h;
stability 1.5 h → ≈ 30 h. Downloads ≈ 3 GB (17 clips).

## 10. Execution
`scripts/jetson_v2.sh` runs every phase on the Jetson (features → dev → detector-only with no VLM server resident →
test/ablations/repeats/realtime for the primary VLM → test for Qwen2-VL-2B and SmolVLM2-2.2B → stability → report).
Changes made after the independent pre-freeze review (all before any test clip was processed): occupancy/regime
definitions, distinct cameras per part, regime-C instance floor, instance-level onset-F1, coverage boundary, rubric
fixes, heartbeat/decoding/timing bugs, P2/P3/P5 statistics and recall guard, dev fallback, robustness of the run. Tables and figures are generated from the raw outputs.

## Deviation log
All entries below were made after the freeze commit (0d12ff8). None changes a metric, a method, a split, a grid or a pass rule.
1. (before any clip was processed) Python environment on the Jetson: the venv named at freeze (`~/venvs/bench`) was no longer
   on the board, so every phase runs in `~/venvs/u830` (Python 3.12.3, ultralytics 8.3.0) with lapx and
   matplotlib wheels in `~/evg/pylib` (commit a816809). The llama.cpp build, models, config and code are unchanged.
2. (before any clip was processed) Data download: some MEVA clips sit in the next hour's folder on the public bucket;
   `data/meva.py fetch` now tries hour and hour+1 (commit a816809). The clip list (`data/meva_split.json`) is unchanged.
3. (dev phase, recorded as it happened) The pre-registered selection fallback (§4) was taken for all three swept methods:
   no grid point reached pooled dev onset-F1 ≥ 0.8 (best: gate 0.781, diff-only 0.636, hist-only 0.067). This is the
   written rule, not a deviation; it is listed here so the paper reports it.
4. (operational) The full run was started by an on-board script after the dev-only run exited; it re-entered the dev
   phase, which resumed from the saved outputs and selected the same points (`selected.json` unchanged).
5. (operational, Qwen2-VL-2B test phase) The first pass of the Qwen2-VL-2B test phase wrote periodic 1 s, 2 s and 5 s and was
   then killed: the kernel out-of-memory handler terminated the llama-server process (pid 87444; `dmesg`: anon-rss 2.7 GB,
   file-rss 0.2 GB, so the pressure came from the rest of the unified-memory system, not from the server heap; the prompt cache was
   already disabled). The kill was triggered by an allocation in the evaluator process (`python`, about 1.1 GB resident); a second,
   unidentified `python3` process of about 0.7 GB was also resident, which the run script does not start (kernel log archived in
   `results/v2/logs/oom_qwen2vl2b_pass1.txt`; all kills on the board in `oom_all_kills.txt`, the two on board-day 1 predate the v2 runs). The phase was re-run with the identical command after SmolVLM2 and the two stability tests had finished
   (`rerun_2b.sh`; resume is per clip and atomic). Pass 1 wrote no gate-family clip; pass 2 wrote gate, gate_roi, diff_only,
   hist_only and periodic_matched. No result directory mixes the two passes. The Qwen2-VL-2B periodic cost rows come from pass 1,
   a degraded state (median call latency 2.70 s for 5 s against 2.42 s for 1 s/2 s; system RAM rising to 6.5 GB), and are flagged in the paper.
6. (post-hoc, after the test) An independent cross-review (`results/review_v2.md`) found claims in the first manuscript draft that
   the numbers do not support; they were corrected in the paper. All funnel, per-regime, ablation-interval and action-accuracy
   counts in Section 5 marked "post-hoc" were computed after the test and are exploratory.
7. (post-hoc measurement corrections) The SmolVLM2-2.2B idle-power log was taken while the board was still busy after the Qwen2 crash
   (CPU 55-100 %, 6.26 W against 4.6 W for the other two). It is re-measured (`idle_SmolVLM2-2.2B-Instruct_remeasure.log`: 4.62 W, CPU idle); Qwen2-VL-2B was re-measured in the same session (4.69 -> 4.63 W) and
   the report uses the re-measurement wherever one exists (`reproduce_v2.idle_w`). Cache-disabled
   45-minute stability tests are added for Qwen2-VL-2B and SmolVLM2-2.2B. These are measurement corrections; no method, metric, split or rule changes.
8. (post-hoc extensions, reviewer E6 and E4; completed by `e4.sh`, see entry 9) Qwen2-VL-2B was re-run once for cost only (`repeats` phase with
   `protocol.cost_repeats=2`, output `repeat1_qwen2vl2b`: gate, periodic 5 s, periodic-matched), because its periodic cost rows
   came from the degraded first pass (entry 5). The detection numbers stay those of the test run. The pre-registered real-time
   phase (three clips) was extended to all twelve test clips for the gate and periodic 5 s (`realtime --all-clips`, output
   `realtimeall_qwen25vl3b`); the three-clip result is kept and reported as pre-registered, the twelve-clip result as exploratory.
   Method code on the board was byte-identical to the test run (only `scripts/` differed).
9. (operational, found after the cross-review) The board was shared with another project's TensorRT jobs (OpenResearch runs that
   build engines with `trtexec` and run `python3 -m bench.main`), on board-day 3 at 07:13-07:34, 07:40-08:25 and from 09:56. Their
   process list and start/exit times are on the board under `~/.orx/engine/runs/`. Effects: (a) the SmolVLM2 idle re-measurement
   (about 07:41) and its 45-minute stability test (07:43-08:28) overlapped the second job; both were moved to
   `quarantine_overlap/` and re-measured (idle 4.61 W against 4.62 W; system memory flat at 3.8-4.0 GB instead of 3.9-6.4 GB); (b) the first E3 attempt (entry 8) lost its server to two out-of-memory kills
   triggered while the third job was running (10:03 and 10:13); three Qwen2-VL-2B periodic 5 s cost clips finished after
   09:56:15 and were quarantined; the 12-clip real-time run produced no clip. All of these were redone by `e4.sh` (board-day 3, 10:30-13:35), which waits until no
   foreign job has run for 5 minutes and logs foreign processes every 5 s (`results_v2/logs/foreign_e4.log`: 2206 checks, none found a foreign process; no out-of-memory kill). The main test
   (board-days 2-3, before 07:13) has no recorded foreign job, and its per-clip mean power is tight for every periodic schedule
   (spread at most about 1.2 W over 12 clips), which a concurrent engine build would not leave; the unidentified 0.7 GB `python3` at the
   first Qwen2-VL-2B kill (entry 5) remains unexplained.
