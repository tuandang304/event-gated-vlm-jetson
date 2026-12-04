# Independent review: v2 event-gated VLM study (PROTOCOL_v2.md, paper_v2.tex, results/v2)

Reviewer: Claude Opus 5.5 (Claude Code harness), read-only. Date: 2026-12-04.
Method: I recomputed per-clip counts for all 28 test method directories from the raw per-clip JSON in results/v2, using ground truth in ~/evg_local/mds/test and eval/metrics2.py. I recomputed P2/P3/P5 and Holm myself. I also ran a separate check of the adaptive threshold on the test videos. Scripts: scratchpad rc.py / st.py (not kept in the repo).

**Reproduction:** every headline number in tab_main / tab_rules / tab_regime / tab_cost matches my recomputation from the raw outputs. Examples: primary gate D=105/440, FA=11, F1 0.378. periodic_matched F1 0.267. diff_only F1 0.557. Holm p for P3 is 0.234 and for P5 is 0.234. J/detected is 209 vs 307. The pass/fail verdicts are correct. The issues below are about interpretation, disclosure and measurement validity, not arithmetic.

---

## BLOCKER

**B1. Discussion explains the recall loss with a cause the data contradict** (paper_v2.tex:233). The paper says the loss comes from dense regime C, where "long, overlapping activities that one record per event cannot cover". Recomputed:
- Gate recall is low in every regime: A 19/56 = 0.34, B 31/116 = 0.27, C 55/268 = 0.21. Sparse regime A is missing two thirds of its instances too.
- Gate calls are fewer than GT instances in every regime: A 29 calls for 56 instances, B 27 for 116, C 35 for 268.
- Instances are mostly short, not long: median span 3.2 s, p90 26.8 s.
- The funnel (gate JSON, primary VLM) shows that the cascade rarely fires, not that events are too long. In C, stage 3 runs on 1888 frames, 388 frames fire, and these become 35 calls. That is about 78 s of firing in 1200 s of video with occupancy at or above 0.6. If firing were continuous, `max_event_s=10` would have produced at least 120 calls in C.
- The ablation points the same way. Removing the detector raises F1 by +0.125 (paired bootstrap 95% CI [0.004, 0.258], the only ablation whose CI excludes 0). Recall rises from 105 to 157 detected.

The detector stage (YOLOv8n at 320 px firing only on new or moved tracks, with motion/area thresholds that were never swept) is the dominant bottleneck in all regimes.
Fix: rewrite the "Where the loss comes from" paragraph from the funnel and ablation numbers above. State that stage 3 cuts recall significantly, and that this is exploratory evidence (no Holm correction).

**B2. False claims about deviation logging and about the Qwen2-VL-2B re-run** (paper_v2.tex:237). The paper says the re-run was logged "in the deviation record". PROTOCOL_v2.md's deviation log has 4 entries and none covers it.

File mtimes (board clock, relative) give this timeline:
1. Qwen2 pass 1 wrote periodic_1s/2s/5s (t = 120546–135855) and then died.
2. SmolVLM2 ran next (136821–152607).
3. The two stability tests ran (153264, 155977).
4. Pass 2 then wrote all 12 clips of gate, gate_roi, diff_only, hist_only and periodic_matched (162793–165678).

So every Qwen2 result directory comes from a single pass and no directory mixes passes. Resume is per-clip and atomic (`.tmp` then rename, eval/runner.py:166-170, and no `.tmp` files remain), and no pass-1 gate clip survives. Still, periodic and gated methods for Qwen2 come from two different server processes in different board states.

More important: during pass 1, with `--cache-ram 0`, peak system RAM rose from 3.9 GB to 6.5 GB:
- periodic_1s, per clip: 3830 … 3916
- periodic_2s, last clips: 4958, 5958, 5715
- periodic_5s: up to 6514

Then the server was killed. In pass 2, the same methods sit flat at about 5.0–5.1 GB. Qwen2 periodic_5s call latency p50 is 2.70 s against 2.42 s for 1 s/2 s, with a max of 7.4 s. Its cost numbers were probably measured in a degraded state.
Fix: add a deviation entry giving the cause of the kill (if known), the pass-1 gate state (empty, or partial and deleted?), which directories come from which pass, and the run order (after SmolVLM2 and the stability tests). Either re-run Qwen2 periodic_5s for cost, or flag its cost row. Remove "unchanged with the saved partial results" unless that wording is exact.

---

## MAJOR

**M1. The "practical guidance" on the prompt cache is over-generalised** (paper_v2.tex:41, 228, 239, 242). The stability test covers only Qwen2.5-VL-3B: cache0 gave 881 requests in 45 min with RSS 4223 to 4431 MiB, and cache8192 was killed after 10.7 min. But a cache-0 server (Qwen2-VL-2B) was killed during this very study (B2). SmolVLM2 runs with cache 0 show system RAM swinging between 4.1 and 7.1 GB from clip to clip (periodic_1s: 6185 … 4138 … 7102).
Fix: say the flat-memory result holds for the primary VLM only. Disclose the Qwen2 kill under cache 0. Cheap follow-up: run 45-min cache-0 stability tests for Qwen2-VL-2B and SmolVLM2.

**M2. The SmolVLM2 idle-power measurement is invalid.** idle_SmolVLM2-2.2B-Instruct.log shows CPU cores at 55–100% load (1.65–1.73 GHz), tj 75 °C, and VDD_IN 6.2–7.2 W, giving a mean of 6.26 W. The Qwen idle logs show 0% CPU and 4.56 / 4.69 W. This measurement came right after the Qwen2 crash, so something was still running. For low-duty methods the idle term dominates SmolVLM2 window energy: gate window 25419 J against loop 6107 J. All SmolVLM2 window-energy, J/detected and J/correct values are therefore inflated by roughly 1.6 W × (3600 s − wall). P4's ordering is unchanged because both arms share the term, but cross-VLM energy comparisons and Fig. energy are biased.
Fix: re-measure SmolVLM2 idle power (2 min on the Jetson), recompute, and log the change as a measurement correction.

**M3. Energy headline framing.** The abstract and conclusions lead with loop energy of 216118 J (periodic 1 s) against 8452 J (gate), "an order of magnitude or more". Periodic 1 s and 2 s are not real-time feasible on this board: wall/video is 3.13 and 1.59 for Qwen2.5 (tab_cost), so their loop energy covers 3.1× and 1.6× the observation time. Against the only feasible periodic schedule:
- Periodic 5 s loop energy is 44971 J against 8452 J, which is 5.3×, not ≥10×.
- Window energy is 50388 J against 21926 J, which is 2.3×.
- The gate's window energy (21926 J) is higher than periodic_matched's (21478 J; repeat means 21957 vs 21503 J). P4 passes only because matched detects fewer instances (70 vs 105).

Fix: lead with window energy against periodic 5 s, and state that P4 is a ratio win, not an absolute one.

**M4. The P2 comparator is infeasible in real time, and the offline gate is not the live gate.** Periodic 2 s (P2) falls behind the stream on this board (RTF 1.59; modelled latency p50 58.9 s), and its detection was scored offline with no frame dropping, so it is an upper bound. The gate's offline runs are also not what a live system does. The VLM call is synchronous inside the loop (runner.py:105-123), and offline the gate still sees every frame. The real-time runs on 3 clips show this changes behaviour: gate measured_n = 54 detections against modelled_n = 45, measured p50 latency 8.2 s against modelled 10.9 s, and 520 frames dropped (report.json "realtime"). "Validated by real-time runs" (paper:55, 122) overstates a check that disagrees in n and by 2.6 s in median.
Fix: say both things, and report gate against periodic 5 s as the feasible comparison. The cheap fix is real-time gate runs on all 12 clips (see E4).

**M5. The action-accuracy claim is not supported as written** (abstract :41, :164, conclusions :242).
- The gate's action accuracy of 0.245 is 12/49 (CP [0.13, 0.39]). Against periodic 2 s (66/506) the paired clip bootstrap gives a difference of +0.114 with CI [−0.064, 0.302]; against matched (3/23), +0.114 [−0.052, 0.287]. Neither is significant.
- "Consistent across VLMs" is false. SmolVLM2: gate 5/25 = 0.20 against matched 1/4 = 0.25. Qwen2: 7/31 against 1/5. These are tiny denominators.
- Per-alert accuracy mixes regimes. In C, one alert overlaps many instances, and it is credited if it names any of their groups.
- Per instance, the gate correctly describes 16/440 instances, against 75/440 for periodic 2 s and 95/440 for periodic 1 s.

Fix: report action accuracy with CP intervals and the paired CI, and add the correctly-described-instance rate. Replace "does raise" / "more often correct" / "consistent" with "higher point estimate, not significant".

**M6. Further claims not supported by the recomputed numbers.**
| line | claim | recomputed |
|---|---|---|
| 162 | "The same ordering holds for Qwen2-VL-2B and SmolVLM2-2.2B" (diff-only > gate) | Qwen2: diff-only 0.319 < gate 0.331, and hist-only 0.338 > gate. The ordering holds only for SmolVLM2 (0.356 vs 0.280). |
| 141 | "the most sensitive [point] in the grid; the loss of recall … is not caused by an over-tight threshold" | H = 10 is more sensitive (dev recall 0.70 vs 0.66, 136 vs 77 calls). θ_d = 0.002 is at the grid boundary for both gate and diff-only. Stage-3 thresholds (min_motion, area_change, min_hits, conf, imgsz) were never swept, and B1 shows stage 3 is the bottleneck. Delete the second half of the sentence. |
| 233 | "Removing SSIM or the detector raises F1 but also false alarms or calls … stages trade recall for precision as designed" | Removing SSIM: F1 +0.026 [−0.002, 0.053], FA 11 → 11, calls 91 → 92, so it costs nothing and dominates. Removing the detector: F1 +0.125 [0.004, 0.258], FA 11 → 28, calls 91 → 218 (still a 94% reduction, so it passes P1). |
| 233 | "In regime A … best false-alarm rate … F1 on par with diff-only" | Correct, but it rests on 2 FAs vs 3 (ROI, −SSIM) in 20 min. It omits that in A, detector-only (no VLM) gets F1 0.65 / recall 0.64 and periodic 5 s gets 0.53, both above the gate's 0.49. |
| 233 | "The adaptive background variant made no difference" | True, but it is a no-op. The adaptive threshold never exceeded τ_p = 25 on 4 test clips (max 11.9–17.3), and abl_no_adaptive is identical to the gate in every count. The method text (:79) presents it as an active mechanism. State that it never activated. |
| 41, 235 | "ROI crop lowers energy per correct instance" | True for Qwen2.5 (613 vs 1370 J) and Qwen2 (1270 vs 1877 J). False for SmolVLM2 (3617 vs 3177 J). Qualify it. |
| 235 | "Diff-only needs fewer joules per detected instance" | Primary only. Qwen2: diff 294 vs gate 232 J, so the gate wins there. |
| 231 | "VLM calls it makes are better placed than arbitrary ones" | P3 failed for every VLM (Holm p 0.234 / 0.141 / 0.375). Only a post-hoc 12-clip comparison supports it: +0.111 [0.059, 0.157], perm p = 0.011 (primary). Label it as exploratory. |
| 120, 55 | onset-F1 is "spacing-invariant … spacing of periodic calls cannot create false positives" | False. FA is counted per out-of-window alert, so it scales with call rate: periodic 1/2/5 s give FA 417/210/89. Only in-window alerts are invariant. |
| 237 | "single annotator's activity labels" | No source given for MEVA's annotation process. Cite it or remove. |
| 237 | "one dataset and one site type" | The test set covers 4 site types (admin, bus, hospital, school). |

**M7. CP intervals required by the protocol are not reported.** PROTOCOL_v2 §7 requires Clopper–Pearson intervals "for every reported proportion (recall, alert precision, action accuracy)", and paper:132 says "Proportions carry Clopper–Pearson intervals". They are computed (numbers2.tex `*_ci`) but appear in no table or sentence. Fix: add them to tab_main, or as ± columns.

**M8. Underpowered tests should be disclosed.** In P3/P5 many A+B clip pairs are 0 vs 0, and swapping those changes nothing, so the effective number of informative pairs is small:
- SmolVLM2 P3: only 2 of 8 clips have non-zero F1 in either arm, so the attainable raw p is at least 0.25 (observed 0.125 raw; Holm 0.375).
- SmolVLM2 P5: FA 3 vs 3, so the test is untestable.
- Qwen2 P5: total FAs 2 vs 5.

Fix: say in the Results that P3/P5 could not pass for some VLMs whatever the effect size. This is a design limitation, not a protocol breach.

---

## MINOR

- m1. tab_rules prints the P2 CI lower bound (−0.451) as if it were the effect. The point estimate is −0.324 [−0.451, −0.201] (make_paper_v2.py:139). Print the point estimate and the CI.
- m2. paper:132 describes P2 by the CI criterion only. The protocol and code (reproduce_v2.py:239) also require Holm-adjusted bootstrap p < 0.05. Note too that the "share of draws ≤ −0.10" is not a calibrated p-value (it is not centred under H0). Irrelevant to the verdict, but call it a bootstrap tail share.
- m3. Peak RAM in tab_cost is system-wide and depends on run order, not method. All Qwen2.5 methods that ran after the gate (with YOLO/torch loaded in the same Python process) read about 6.5–6.6 GB, including periodic_matched at 6635. Periodic methods that ran before read about 5.2–5.4 GB. Either report the server RSS and the evaluator RSS separately, or drop the per-method column.
- m4. Detector-only window energy uses the primary VLM's idle power (server resident), although it ran with no server resident (reproduce_v2.py:219). Its J/correct of 18168 comes from dividing by max(0, 1); print n/a.
- m5. P4 for the primary VLM should also be reported as the mean over 3 repeats (protocol §6). It still passes: 21957/105 = 209 vs 21503/70 = 307 J.
- m6. A stratified bootstrap with 4 clips per stratum gives percentile CIs that are too narrow (variance factor about (n−1)/n = 0.75) and discrete. Mention it, or add a BCa or permutation CI alongside.
- m7. Onset-F1 mixes units: D counts instances and FA counts alerts. In C, one alert can detect several overlapping instances, so implied precision D/(D+FA) can exceed alert precision. State this next to Eq. (f1).
- m8. Dev vs test gap: gate dev F1 0.781 (replay) / 0.769 (live) against test 0.378. The dev set has one regime-B clip and 142 of its 190 instances on G330. Note that the dev set did not represent test, so the operating point is fragile.
- m9. Rubric regexes are generous. "door" matches car doors, enter_exit matches any "leav|arriv", communicate matches "paper|read". No "other"-group instances exist in the test set (scorable_inst = 440), so the exclusion rule never applied. Mention both.

## Checked, no issue found
- No test data is used in selection. selected.json and dev_sweep come from dev only, and the fallback rule was applied as written (gate 0.781 < 0.8).
- No GT leakage into the gate, prompt or ROI (ROI uses track boxes). The VLM cache is used only in dev (test `VLM(cfg, None)`).
- Matched budget is per clip, from the test gate calls (93 vs 91). Grids are symmetric for the gate and diff-only.
- metrics2 window/FA/latency/coverage code matches PROTOCOL §2. P3/P5 use exact 2^8 permutation, one-sided in the correct direction. Holm is correct. CP is correct.
- tegrastats parsing (RAM used, VDD_IN) is correct. Loop energy is mean power × wall, as described.

---

## Cheapest additional experiments (by value per cost)
| # | experiment | cost | allowed under frozen protocol? |
|---|---|---|---|
| E1 | Offline re-scoring with no new runs: pad ∈ {0, 1, 2, 5} s; FA counted as out-of-window seconds (a truly spacing-invariant variant); correctly-described-instance rate with CP; action accuracy stratified by regime; post-hoc 12-clip gate vs matched | 0 Jetson time | Yes, as sensitivity/exploratory. Primary rules unchanged. |
| E2 | Re-measure SmolVLM2 idle power; run 45-min cache-0 stability for Qwen2-VL-2B and SmolVLM2 | ~2 h Jetson | Yes. It is a measurement correction (deviation-log entry) plus extra systems data. |
| E3 | Human audit: 2 annotators, about 150 in-window alerts (stratified by method and VLM) plus about 100 FAs. Measure rubric-vs-human κ for action, and the share of FAs that show a real but unannotated actor | about 3 h of human time, 0 Jetson time | Yes, as exploratory. The protocol said "no human audit", so label it post-hoc. It does not change P1–P5. |
| E4 | Real-time gate (and periodic 5 s) on all 12 clips, primary VLM | about 2 h | Yes. It extends the pre-registered realtime phase. Report it as exploratory. |
| E5 | Post-hoc gate variant: stage 3 off (diff + SSIM), or a lower stage-3 motion threshold / heartbeat H = 10 and max_event_s = 5. Select on dev by the same rule, run once on test (primary VLM, about 1 h per variant), label "post-hoc, not pre-registered" | ~1–3 h | Yes, if labelled exploratory and kept out of P1–P5. gate−detect already exists as an ablation (F1 0.502). |
| E6 | Re-run Qwen2-VL-2B periodic_5s for cost only (the pass-1 degraded state) | ~0.7 h | Yes. Log it as a cost re-measurement. Detection numbers are deterministic. |
