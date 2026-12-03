# PROTOCOL v2 — DRAFT (not frozen; nothing has been run under it)

Status: proposal for review. It is frozen (commit hash recorded here) only after the dataset split, regime rule,
grids, metrics and pass rules below are approved and BEFORE any test clip is processed. v1 results stay as they are.

## 1. Data
**Source:** MEVA (Multiview Extended Video with Activities), CC BY 4.0. Videos: public S3 bucket
`mevadata-public-01/drops-123-r13/` (5-min clips, static cameras, 4 sites: school, bus, hospital, admin; indoor and
outdoor). Annotations: `meva-data-repo` (Kitware), 769 annotated clips, frame-level activity spans
(`*.activities.yml`, 37 activity types such as `person_enters_through_structure`, `person_opens_facility_door`,
`vehicle_turns_left`, `person_talks_to_person`) and per-frame actor boxes with object types (`*.geom.yml`, `*.types.yml`).
Why: real surveillance, many scenes, sub-second boundaries, semantic labels, outdoor distractors, no hand labels by us.

**Split (by camera, so no scene appears in both):** dev = 6 clips from cameras D; test = 12 clips (60 min) from
cameras T, D ∩ T = ∅. Clip choice is made by a seeded random draw (seed 2026) inside each regime cell from the
annotated list, before any method is run.

**Regimes (assigned from annotations and camera metadata only, before any run):**
- A sparse: GT occupancy (fraction of frames with ≥1 annotated actor box) ≤ 20%.
- C dense: occupancy ≥ 60%.
- B distractor: outdoor camera (site metadata) with 20–60% occupancy; scenes with foliage/vehicles/lighting change.
Test target: 4 clips per regime, ≥ 50 activity instances in total (checked from annotations before freezing).

**Known GT limitation:** MEVA boxes cover actors of annotated activities; people not taking part in an annotated
activity may be unboxed. Occupancy is therefore a lower bound and is reported as such.

## 2. Events and metrics (spacing-invariant, decided a priori)
- **Onset detection** (primary timing metric): each GT activity instance has an onset t0. A method "alerts" at the
  completion time of each VLM call whose record is positive. An instance is detected if an alert's key-frame lies in
  [t0 − 1 s, t_end + 1 s]; each alert can detect several overlapping instances; alerts inside no instance window are false
  alarms. Report instance recall, false alarms per hour, and F1 over (instances, alerts) — no merge gap, so call spacing
  cannot create false positives.
- **Coverage** (state persistence): fraction of GT-occupied seconds within 5 s after some positive call.
- **Event-to-alert latency:** for detected instances, (alert completion wall time on device, mapped to video time)
  − t0, including grouping delay and VLM latency; P50/P95. The loop is paced to real time for this measurement only
  (`--realtime`), frames that arrive while the VLM is busy are dropped and counted.
- **Semantic quality** of every VLM record that falls in a GT instance window: JSON validity rate; object F1 of
  `objects` vs GT actor types in the key-frame (person/vehicle/bicycle/bag via a fixed synonym table); action accuracy:
  record `action`/`description` mapped by a fixed keyword table to MEVA activity groups (enter/exit, door, vehicle
  motion, carry/pick/put, interact/talk, sit/stand, other); hallucination rate = records naming an object type absent
  from the GT boxes of that frame. A 100-record random sample is audited by a human to report the rubric's agreement.
- **Cost:** VLM calls, per-call latency, peak RAM, loop energy (mean VDD_IN × wall), fixed-window energy (loop +
  measured idle × remaining time), real-time factor, energy per correctly described instance.

## 3. Methods
Periodic 1/2/5 s; periodic-matched (per-clip period = clip length / gate calls on that clip); diff-only; detector-only
(YOLO + ByteTrack onsets as alerts, no VLM: shows what a VLM adds semantically); histogram-change gate (HSV histogram
Bhattacharyya distance, a classic keyframe trigger); full gate v2 with:
1. adaptive background (EMA background, threshold = median + k·MAD of the residual) for stage 1/2;
2. 2-D track displacement + IoU/area change, class filter {person, car, truck, bicycle, motorcycle, bus};
3. event lifecycle: onset call, optional heartbeat every H s while a track persists, optional exit call;
4. ROI prompting: crop the union of active track boxes (+20% margin) at 448 px vs full frame.
Ablations (per regime): −adaptive, −SSIM, −detect, −heartbeat, −ROI.

## 4. Selection (dev only)
Symmetric grid for every gated method over the same stage-1 values {0.002, 0.005, 0.01, 0.02, 0.05, 0.1}; gate adds
SSIM {0.8, 0.9, 0.95} and motion {0.02, 0.05}; heartbeat H ∈ {off, 10, 30} s. Rule: maximise dev calls reduction subject to
dev onset-F1 ≥ 0.8 (pooled); ties → higher F1, then fewer stages. Selection never uses test data.

## 5. VLMs
Qwen2.5-VL-3B-Instruct Q4_K_M (v1 model) and one smaller model (SmolVLM2-2.2B-Instruct or Qwen2-VL-2B-Instruct, GGUF via
the same llama-server, `--cache-ram 0`). Same prompt and JSON schema.

## 6. Pass rules (test, per VLM)
P1 calls reduction ≥ 80% vs periodic 1 s. P2 non-inferiority of onset-F1 vs periodic 2 s, margin 0.10 (lower bound of the
clip-level paired bootstrap CI over the 12 test clips). P3 "beats": onset-F1 lower bound vs periodic-matched > 0 in
regime A. P4 window energy per correctly described instance below periodic-matched. P5 in regime B, false alarms per hour
of gate v2 below diff-only (paired permutation test over clips, one-sided α = 0.05).

## 7. Statistics
Clip-level paired bootstrap (10 000) and paired permutation tests over test clips; Clopper–Pearson intervals for every
proportion; Holm correction over P2–P5 per VLM. One full repeat per VLM; cost metrics repeated 3× for gate, matched and
periodic 5 s only.

## 8. Systems test
45-min continuous run of the gate pipeline with the server prompt cache ON vs OFF; log server RSS and tegrastats RAM
every 5 s; report RAM-vs-requests.

## 9. Budget (estimate, Jetson time)
Per VLM: dev (6 clips) ≈ 3 h; test baselines ≈ 5 h (periodic 1 s alone ≈ 2.7 h); gated variants + ablations ≈ 2 h;
cost repeats ≈ 1.5 h → ≈ 11 h. Two VLMs ≈ 22 h, plus stability test 1.5 h. Downloads ≈ 4 GB (18 clips).
