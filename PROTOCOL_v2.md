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

**Split (by camera, so no scene appears in both):** `data/meva.py select` shuffles the 29 annotated cameras with seed
2026, gives the first 6 to dev and the rest to test, then draws clips (≥ 290 s) per regime in shuffled order, distinct
cameras within a regime: 2 per regime for dev, 4 per regime for test. Result (`data/meva_split.json`):

| part | regime | clip | camera | int/ext | instances | occupancy |
|---|---|---|---|---|---|---|
| dev | A | `2018-03-11.11-35-00.11-40-00.school.G336` | G336 | ext | 5 | 0.05 |
| dev | A | `2018-03-07.17-25-00.17-30-00.admin.G329` | G329 | int | 9 | 0.07 |
| dev | B | `2018-03-12.11-10-02.11-15-02.school.G336` | G336 | ext | 31 | 0.26 |
| dev | B | `2018-03-11.16-10-08.16-15-08.hospital.G301` | G301 | ext | 8 | 0.28 |
| dev | C | `2018-03-11.16-45-00.16-50-00.school.G330` | G330 | int | 44 | 1.00 |
| dev | C | `2018-03-15.15-05-00.15-10-00.school.G336` | G336 | ext | 50 | 0.99 |
| test | A | `2018-03-13.17-05-00.17-10-00.school.G423` | G423 | int | 11 | 0.07 |
| test | A | `2018-03-05.13-20-00.13-25-00.bus.G340` | G340 | ext | 9 | 0.10 |
| test | A | `2018-03-11.13-55-01.14-00-01.school.G639` | G639 | ext | 23 | 0.09 |
| test | A | `2018-03-05.13-15-00.13-20-00.hospital.G341` | G341 | ext | 14 | 0.18 |
| test | B | `2018-03-15.15-50-00.15-55-00.school.G339` | G339 | ext | 49 | 0.50 |
| test | B | `2018-03-09.10-40-00.10-45-00.bus.G506` | G506 | ext | 16 | 0.25 |
| test | B | `2018-03-11.17-25-00.17-30-00.school.G328` | G328 | ext | 31 | 0.34 |
| test | B | `2018-03-12.10-05-00.10-09-59.bus.G340` | G340 | ext | 11 | 0.26 |
| test | C | `2018-03-07.11-10-00.11-15-00.school.G299` | G299 | int | 4 | 0.83 |
| test | C | `2018-03-11.11-20-00.11-25-00.school.G421` | G421 | int | 1 | 1.00 |
| test | C | `2018-03-12.10-25-01.10-30-01.school.G328` | G328 | ext | 53 | 1.00 |
| test | C | `2018-03-07.17-25-01.17-30-01.hospital.G436` | G436 | ext | 142 | 1.00 |

Test: 12 clips, 60 min, 9 distinct cameras, 364 activity instances of 30 types. Dev: 6 clips, 147 instances.

**Regimes (assigned from annotations and camera metadata only, before any run):**
- A sparse: GT occupancy (fraction of frames with ≥1 annotated actor box) ≤ 20%.
- C dense: occupancy ≥ 60%.
- B distractor: outdoor camera (site metadata) with 20–60% occupancy; scenes with foliage/vehicles/lighting change.
Test target: 4 clips per regime, ≥ 50 activity instances in total (checked from annotations before freezing).

Regime A also requires ≥ 3 instances per clip. **Known GT limitation:** MEVA boxes cover actors of annotated activities; people not taking part in an annotated
activity may be unboxed. Occupancy is therefore a lower bound and is reported as such.

## 2. Events and metrics (spacing-invariant, decided a priori)
- **Onset detection** (primary timing metric): each GT activity instance has an onset t0. A method "alerts" at the
  completion time of each VLM call whose record is positive. An instance is detected if an alert's key-frame lies in
  [t0 − 1 s, t_end + 1 s]; each alert can detect several overlapping instances; alerts inside no instance window are false
  alarms. Report instance recall, false alarms per hour, and F1 over (instances, alerts) — no merge gap, so call spacing
  cannot create false positives.
- **Coverage** (state persistence): fraction of GT-occupied seconds within 5 s after some positive call.
- **Event-to-alert latency:** for each detected instance, (completion time of the first positive alert in its window)
  − t0. Completion times are queued from the measured per-call latency: a_i = max(t_issue_i, a_{i-1}) + latency_i,
  where t_issue is the video time at which the call was issued (after event grouping). This is exact for a live system
  whose non-VLM work keeps up with real time; it is validated by real-time paced runs (`realtime` phase: gate and
  periodic 5 s on the first regime-A and first regime-B test clip, primary VLM), where frames arriving while busy are
  dropped and completion times are measured directly.
- **Semantic quality** of every VLM record that falls in a GT instance window: JSON validity rate; object F1 of
  `objects` vs GT actor types in the key-frame (person/vehicle/bicycle/bag via a fixed synonym table); action accuracy:
  record `action`/`description` mapped by a fixed keyword table to MEVA activity groups (enter/exit, door, vehicle
  motion, carry/pick/put, interact/talk, sit/stand, other); hallucination rate = records naming an object type absent
  from the GT boxes of that frame. No human audit (user decision): the rubric (fixed regex tables in `eval/metrics2.py`) is reported as rubric-based,
with unmeasured reliability; objects the rubric cannot map (e.g. "table") are ignored; "unsupported object" is an
upper bound on hallucination because MEVA boxes only actors of annotated activities.
- **Cost:** VLM calls, per-call latency, peak RAM, loop energy (mean VDD_IN × wall), fixed-window energy (loop +
  measured idle × remaining time), real-time factor, energy per correctly described instance.

## 3. Methods (configs/v2.yaml)
Periodic 1/2/5 s; periodic-matched (per-clip period = clip length / full-gate calls on that clip); diff-only; hist-only
(HSV 16x8 histogram Bhattacharyya distance between sampled frames, a classic shot/keyframe trigger); detector-only
(YOLO + ByteTrack, fires on new/moved tracks, alert = track classes, no VLM; run once); full gate v2:
1. adaptive stage-1 threshold: pixel changed if |Δ| > max(25, median|Δ| + 3·1.4826·MAD|Δ|) (k = 3 fixed a priori);
2. stage 3: 2-D centre displacement / frame diagonal > 0.02 or |log area ratio| > log 1.5; classes {person, bicycle,
   car, motorcycle, bus, truck};
3. lifecycle: onset call per event (as v1) plus an optional heartbeat: when no event is open and ≥ H s passed since the
   last call, run the detector; if any track is present, call the VLM on that frame (needs stage 3);
4. gate-ROI variant: the key-frame is cropped to the union of its track boxes (+20% + 16 px) before the 448 px resize.
   No exit call (not implemented). Ablations (primary VLM only, all regimes, reported per regime): −adaptive (k = 0),
   −SSIM, −detect, −heartbeat (if H > 0 selected); ROI is a variant, not an ablation.

## 4. Selection (dev only, primary VLM Qwen2.5-VL-3B; the same operating points are used for every VLM)
Same stage-1 values for gate and diff-only {0.002, 0.005, 0.01, 0.02, 0.05, 0.1}; gate adds SSIM {0.8, 0.9} and
heartbeat H ∈ {0, 10, 30} s (the heartbeat needs the detector, so diff-only has none); hist-only threshold
{0.05, 0.1, 0.2, 0.3, 0.4, 0.5}. Rule: maximise dev call reduction (vs. the ⌊duration⌋+1 calls of periodic 1 s, computed,
not run) subject to pooled dev onset-F1 ≥ 0.8; ties → higher F1, then grid order. Sweeps replay a per-frame feature
cache (`eval/features.py`; exact for diff/SSIM/hist, verified by `tests/test_replay.py`; the tracker in the cache sees
every sampled frame, unlike the live cascade). The selected points are then run live on dev and their live onset-F1 is
reported (`dev_live.json`) to show how far replay and live differ. Selection never uses test data.

## 5. VLMs
Qwen2.5-VL-3B-Instruct Q4_K_M (v1 model) and one smaller model (SmolVLM2-2.2B-Instruct or Qwen2-VL-2B-Instruct, GGUF via
the same llama-server, `--cache-ram 0`). Same prompt and JSON schema.

## 6. Pass rules (test, per VLM; full gate v2 at the selected point)
P1 call reduction ≥ 80% vs periodic 1 s (pooled). P2 non-inferiority of onset-F1 vs periodic 2 s: lower bound of the
95% clip-level paired bootstrap CI of the difference ≥ −0.10. P3 regime A: onset-F1 better than periodic-matched
(one-sided paired permutation test over the 4 regime-A clips, Holm-adjusted p < 0.05; with 4 clips the smallest
attainable p is 1/16, so P3 cannot pass on its own — reported as underpowered, decided before running).
P4 window energy per correctly described instance below periodic-matched (pooled, point estimate, measured once per
VLM). P5 regime B: false alarms per hour below diff-only (one-sided paired permutation test over the 4 regime-B clips,
Holm; same power caveat as P3). Holm correction over the tested rules P2, P3, P5 per VLM.

## 7. Statistics
Clip-level paired bootstrap (10 000) and paired permutation tests over test clips (`eval/metrics2.py`);
Clopper–Pearson intervals for every reported proportion (recall, alert precision, action accuracy). One full run per
VLM (decoding is deterministic, T = 0); cost metrics repeated 3× for gate, matched and periodic 5 s with the primary VLM.

## 8. Systems test
45-min continuous stream of requests (a new frame each request) to the primary-VLM server with `--cache-ram 8192`
(default) and `--cache-ram 0`; log server RSS and tegrastats RAM after every request (`eval/stability.py`); report
RAM vs. requests and whether the server survives.

## 9. Budget (estimate, Jetson time)
Per VLM: dev (6 clips) ≈ 3 h; test baselines ≈ 5 h (periodic 1 s alone ≈ 2.7 h); gated variants + ablations ≈ 2 h;
cost repeats ≈ 1.5 h → ≈ 11 h. Two VLMs ≈ 22 h, plus stability test 1.5 h. Downloads ≈ 4 GB (18 clips).

## 10. Execution
`scripts/jetson_v2.sh` runs every phase on the Jetson (features → dev → test/ablations/repeats/realtime for the primary
VLM → test for Qwen2-VL-2B and SmolVLM2-2.2B → stability → report). Tables and figures are generated from the raw outputs.

## Deviation log
(empty at freeze)
