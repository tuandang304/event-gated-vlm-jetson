<!-- Cross-vendor review, verbatim. Reviewer: gemini-4-neon-xhigh on the antigravity harness (chat_1cc5818b), reviewing commit b64ccb2. Dispositions are in the commit that adds this file. -->

# Independent Review: v2 Event-Gated VLM Study

**Reviewer:** Gemini 4 Neon (Google Antigravity harness), read-only (no files modified or committed).  
**Reviewed state:** `HEAD` commit `b64ccb2` (`paper_v2.tex` / `paper_v2.pdf`, `PROTOCOL_v2.md`, `results/v2/`, `eval/`, `gate/`, `scripts/`).

---

## 1. Independent Recomputation & Spot-Check Summary

I independently recomputed all 28 test method directories (3 VLMs + `novlm` + 3 ablations), all 48 development sweep points, all 4 live development runs, all 3 primary-VLM cost repeats, the 3-clip real-time runs, all 5 idle-power logs, all 4 stability logs, and the adaptive-threshold frame scan over all 12 test videos directly from the raw JSON/log/video files and `/home/tuan/evg_local/mds/{test,dev}/*.json` using `eval/metrics2.py` <file path="eval/metrics2.py" />.

- **Arithmetic consistency with `report.json`:** **0 discrepancies** across all 28 method directories and all 5 generated tables (`tab_main.tex`, `tab_cost.tex`, `tab_ci.tex`, `tab_regime.tex`, `tab_rules.tex`) <file path="results/v2/report.json" />.
- **Substantive issues found:** Despite clean table arithmetic, I found **2 BLOCKER**, **7 MAJOR**, and **6 MINOR** defects involving macro sign inversion printed in the PDF, a phantom completed experiment logged in `PROTOCOL_v2.md` Deviation 8, factual/range errors in prose, and statistical misuses (most notably Clopper–Pearson on clustered data and a borderline ablation significance claim that fails exact permutation testing).

### Spot-Check Table (14 Independently Recomputed Numbers vs. Paper)

| Quantity | Paper (`paper_v2.tex` / tables) | Independent recomputation | Match? |
|---|---|---|---|
| Qwen2.5 Gate v2 onset-F1 / D / FA / calls | `0.38` / `105` / `11` / `91` (`97.5%` red.) <file path="paper_v2.tex" lines="42,164,192" /> | `0.3777` / `105/440` / `11` / `91` (`97.48%` vs `3609`) | Match |
| Qwen2.5 Periodic 5 s F1 / loop E / win E | `0.66` / `44971 J` / `50388 J` (`5.3×`, `2.3×`) <file path="paper_v2.tex" lines="42,226" /> | `0.6625` / `44971.3 J` / `50388.5 J` (`5.32×`, `2.30×`) | Match |
| Qwen2.5 Periodic matched F1 / D / win E / 3-rep J/det | `0.27` / `70` / `21478 J` / `307 J` (`21503/70`) <file path="paper_v2.tex" lines="164,176" /> | `0.2667` / `70/440` / `21478.0 J` / `307.2 J` (`21502.8/70`) | Match |
| Qwen2.5 Diff-only F1 / recall / J/det | `0.56` / `0.41` / `154 J` <file path="paper_v2.tex" lines="164,249" /> | `0.5574` / `182/440 = 0.4136` / `154.3 J` | Match |
| Qwen2.5 P2 / P3 / P5 (Holm $p$) | `-0.324 [-0.451, -0.201]` ($1.000$) / `+0.159` ($0.234$) / $0.234$ <file path="paper/v2/tab_rules.tex" lines="5-5" /> | `-0.3236 [-0.4510, -0.2007]` ($1.000$) / `+0.1589` ($0.2344$) / $0.2344$ | Match |
| Qwen2.5 Gate action acc. + paired diff vs 2 s | `12/49 = 0.24` (CP `0.13--0.39`); `+0.11 [-0.07, +0.30]` <file path="paper_v2.tex" lines="166-166" /> | `12/49 = 0.2449` (CP `0.133--0.389`); `+0.1145 [-0.0654, +0.2956]` | Match |
| Qwen2.5 Periodic action acc. range | `0.12--0.13` <file path="paper_v2.tex" lines="166-166" /> | `0.10--0.13` (`1s=0.120, 2s=0.130, 5s=0.102, matched=0.130`) | **Mismatch (F-M4)** |
| Qwen2.5 Removing detector F1 change (`abl_no_detect - gate`) | *"raises onset-F1 by `-0.125 [-0.262, -0.004]`"* <file path="paper_v2.tex" lines="192-192" /> | **`+0.1247 [+0.0039, +0.2622]`** (exact $2^{12}$ perm 2-sided $p=0.113$) | **Sign inverted (F-B1)** |
| Qwen2.5 Removing SSIM F1 change (`abl_no_ssim - gate`) | *"changes onset-F1 by `-0.026 [-0.054, +0.001]`"* <file path="paper_v2.tex" lines="192-192" /> | **`+0.0258 [-0.0010, +0.0537]`** (`0.4035 - 0.3777`) | **Sign inverted (F-B1)** |
| Regime C gate funnel (`detect` / `fired` / `calls` / `sec`) | `1888` / `388` / `35` / `78 s` in `1201 s` <file path="paper_v2.tex" lines="192-192" /> | `1888` / `388` / `35` / `77.6 s` in `1200.7 s` | Match |
| Adaptive threshold across 12 test clips | `11/12` clips `5.4--20.3`; 1 clip `99` frames (max `160.1`), `3` flips <file path="paper_v2.tex" lines="81-81" /> | `11/12` clips `5.45--20.34`; `G339` `99` frames (max `160.09`), `3` flips | Match |
| SmolVLM2 re-measured idle power & Gate J/det | `4.62 W` (orig `6.26 W`); `282 J/det` <file path="paper_v2.tex" lines="128-128" /> <file path="paper/v2/tab_cost.tex" lines="28-28" /> | `4.617 W` (orig `6.265 W`); `20339.7 / 72 = 282.5 J/det` | Match |
| Qwen2-VL-2B Gate vs Diff-only vs Hist-only F1 | `0.33` / `0.32` / `0.34`; P3 raw $p=0.047$, Holm $0.141$ <file path="paper_v2.tex" lines="164-164" /> <file path="paper/v2/tab_rules.tex" lines="6-6" /> | `0.3315` / `0.3189` / `0.3376`; P3 raw $p=0.0469$, Holm $0.1406$ | Match |
| 3-clip real-time gate (meas vs mod $n$, p50, drops) | `54` vs `45`; `8.2 s` vs `10.9 s`; `520` drops <file path="paper_v2.tex" lines="226-226" /> | `54` vs `45`; `8.23 s` vs `10.88 s`; `520` drops | Match |

---

## 2. Findings Ranked by Severity

### BLOCKER

**F-B1. Double sign inversion in printed ablation effects (Results & compiled PDF).**  
- **Location:** `paper_v2.tex:192` <file path="paper_v2.tex" lines="192-192" />, `scripts/reproduce_v2.py:243` <file path="scripts/reproduce_v2.py" lines="243-244" />, `paper/v2/numbers2.tex:677-678` <file path="paper/v2/numbers2.tex" lines="677-678" />, rendered verbatim in `paper_v2.pdf`.
- **Evidence:** `reproduce_v2.py:243` defines `ci_vs[b] = paired_ci(per["gate"], per[b], "onset_f1", ...)`—i.e., **`gate − ablation`**, which is negative when an ablation outperforms the gate. `paper_v2.tex:192` embeds those macros directly after *"raises onset-F1 by"* and *"changes onset-F1 by"*, so the compiled PDF prints:
  - *"Removing the detector raises onset-F1 by `-0.125 [-0.262, -0.004]`"* (true `abl_no_detect − gate` = **`+0.125 [+0.004, +0.262]`**, `0.5024 − 0.3777`).
  - *"Removing SSIM changes onset-F1 by `-0.026 [-0.054, +0.001]`"* (true `abl_no_ssim − gate` = **`+0.026 [-0.001, +0.054]`**, `0.4035 − 0.3777`).
- **Impact:** Directly contradicts the surrounding prose and `tab_regime.tex` in the main Results section and compiled PDF.

**F-B2. Phantom post-hoc runs recorded as completed in `PROTOCOL_v2.md` Deviation 8, missing from `results/v2/`, and contradicted by `paper_v2.tex`.**  
- **Location:** `PROTOCOL_v2.md:170-175` <file path="PROTOCOL_v2.md" lines="170-175" />, `results/v2/report.json:2879` <file path="results/v2/report.json" lines="2876-2884" />, `paper_v2.tex:251` <file path="paper_v2.tex" lines="251-251" />, commit `b64ccb2`.
- **Evidence:** Deviation 8 asserts in past tense that:
  1. *"Qwen2-VL-2B was re-run once for cost only (`repeats` phase with `protocol.cost_repeats=2`, output `repeat1_qwen2vl2b`: gate, periodic 5 s, periodic-matched)"*,
  2. *"The pre-registered real-time phase (three clips) was extended to all twelve test clips for the gate and periodic 5 s (`realtime --all-clips`, output `realtimeall_qwen25vl3b`)"*, and
  3. *"Method code on the board was byte-identical to the test run (only `scripts/` differed)."*
  
  In the repository at `HEAD`, neither `results/v2/repeat1_qwen2vl2b/` nor `results/v2/realtimeall_qwen25vl3b/` exists, `results/v2/report.json` has `"recost": {}` and only 3-clip `realtime_qwen25vl3b/{gate,periodic_5s}`, `paper/v2/numbers2.tex` contains zero `recost@` or `rtall@` macros, and `paper_v2.tex:251` explicitly contradicts Deviation 8 by stating *"checked in real time only on three clips for two methods"* and reporting only the degraded pass-1 Qwen2-VL-2B `periodic_5s` cost row.
- **Impact:** A pre-registered protocol's deviation log must be an accurate audit trail of executed runs. Recording unexecuted/missing experiments in the past tense breaks provenance and reproducibility.

---

### MAJOR

**F-M1. Clopper–Pearson CIs ignore clip-level clustering (1.3×–6.1× too narrow) and assign a nonsensical `0.00 (0.00--0.05)` CI to `detector_only` action accuracy.**  
- **Location:** `paper_v2.tex:134, 220` <file path="paper_v2.tex" lines="134-134" /> <file path="paper_v2.tex" lines="220-220" />, `paper/v2/tab_ci.tex:5-13` <file path="paper/v2/tab_ci.tex" lines="5-13" />, `eval/metrics2.py:136-156` <file path="eval/metrics2.py" lines="136-156" />, `scripts/reproduce_v2.py:207-208` <file path="scripts/reproduce_v2.py" lines="207-208" />.
- **Evidence:**
  1. While `metrics2.cp(k, n)` is algebraically exact to $<10^{-8}$ against regularized incomplete beta inversion, Clopper–Pearson assumes $n$ i.i.d. Bernoulli trials. Here instances and alerts are strongly clustered within 12 cameras/clips (and for `periodic_1s`/`2s`, consecutive frames of the same activity are scored as separate alerts). Comparing reported CP 95% CIs against clip-level stratified bootstrap 95% CIs on `qwen25vl3b`:
     - `periodic_1s` alert precision (`1003/1420 = 0.706`): CP `[0.682, 0.730]` (width `0.048`) vs. clip bootstrap `[0.560, 0.854]` (width `0.294`, **6.11× wider**).
     - `periodic_2s` recall (`351/440 = 0.798`): CP `[0.757, 0.834]` (width `0.077`) vs. clip bootstrap `[0.636, 0.917]` (width `0.281`, **3.64× wider**).
     - `periodic_5s` recall (`262/440 = 0.595`): CP `[0.548, 0.642]` (width `0.094`) vs. clip bootstrap `[0.389, 0.758]` (width `0.369`, **3.94× wider**).
     - `gate` recall (`105/440 = 0.239`): CP `[0.200, 0.281]` (width `0.082`) vs. clip bootstrap `[0.117, 0.347]` (width `0.230`, **2.81× wider**).
     - `gate` action accuracy (`12/49 = 0.245`, with `6/7` in `G326`, `4/13` in `G505`, `2/3` in `G300`, and `0/26` across the other 9 clips): CP `[0.133, 0.389]` (width `0.255`) vs. clip bootstrap `[0.051, 0.436]` (width `0.385`, **1.51× wider**).
     - The paper never discloses this independence violation.
  2. `tab_ci.tex:13` reports `Detector-only` action accuracy as **`0.00 (0.00--0.05)`** (`cp(0, 67)` over placeholder `"detected"` records), contradicting its own caption (*"Detector-only has no action label"*) and implying an upper bound of 5% action accuracy for a method that emits no action labels; it should be `n/a`.

**F-M2. "Removing the detector significantly changes F1" rests on a narrow 4-clip-per-stratum percentile bootstrap CI and is not significant under exact permutation or jackknife-$t$ inference.**  
- **Location:** `paper_v2.tex:192, 247` <file path="paper_v2.tex" lines="192-192" /> <file path="paper_v2.tex" lines="247-247" />, `eval/metrics2.py:166-176` <file path="eval/metrics2.py" lines="166-176" />.
- **Evidence:** `paper_v2.tex:247` states without the exploratory caveat: *"removing the detector is the only ablation that significantly changes F1."* For `abl_no_detect − gate` (`+0.1247`, `D: 105 → 157`):
  - The 4-clip-per-stratum percentile bootstrap (`SE = 0.0732`, shrunk by the finite-stratum factor $(n_h - 1)/n_h = 0.75$) yields 95% CI `[+0.0039, +0.2622]` (exact over all $4^{12}$ draws: `[+0.0040, +0.2648]`; stratified BCa: `[+0.0124, +0.2919]`), barely clearing zero by `0.004`.
  - However, the **exact $2^{12}$ paired permutation test** (the same test family used for P3/P5 and the 12-clip post-hoc test) gives **two-sided $p = 0.1133$** and **one-sided $p = 0.0566$** (neither $< 0.05$).
  - The unbiased stratified jackknife `SE = 0.0957` (31% larger than bootstrap SE) yields a Normal 95% CI of **`[-0.063, +0.312]`** and a $t_9$ 95% CI of **`[-0.092, +0.341]`**—both straddling zero.
  - Per-clip inspection explains why: **38 of the 52 gained detections** come from a single dense clip (`C G299`: `26 → 64`, $\Delta\text{F1} = +0.386$), `C G421` goes in the opposite direction (`21 → 18`, $\Delta\text{F1} = -0.063$), and 4 clips have $\Delta\text{F1} = 0.000$. Calling this "significantly changes F1" in Discussion overstates borderline exploratory evidence.

**F-M3. Factual error claiming the real-time check tested the 1 s periodic schedule.**  
- **Location:** `paper_v2.tex:164` <file path="paper_v2.tex" lines="164-164" />.
- **Evidence:** Text states: *"With the 1 s schedule the VLM cannot keep up on this board; the real-time check shows it falls behind the stream (Section 5.5)."* In `results/v2/realtime_qwen25vl3b/`, only `gate` and `periodic_5s` were run in real time (`scripts/reproduce_v2.py:151`) <file path="scripts/reproduce_v2.py" lines="149-153" />; neither `periodic_1s` nor `periodic_2s` was ever run in the real-time phase. Infeasibility of `periodic_1s` (`RTF = 3.13`) and `periodic_2s` (`RTF = 1.59`) is shown by offline wall-time/video-time ratio and the FIFO latency model, not the real-time check.

**F-M4. Incorrect reported action-accuracy range for periodic schedules.**  
- **Location:** `paper_v2.tex:166` <file path="paper_v2.tex" lines="166-166" />, `paper/v2/tab_main.tex:5-8` <file path="paper/v2/tab_main.tex" lines="5-8" />.
- **Evidence:** Text uses `\N{qwen25vl3b@periodic_1s@action_acc}--\N{qwen25vl3b@periodic_matched@action_acc}`, printing **`0.12--0.13`** for the periodic schedules. The actual values across all four periodic schedules on `qwen25vl3b` are `periodic_1s = 0.12` (`120/1003`), `periodic_2s = 0.13` (`66/506`), **`periodic_5s = 0.10`** (`20/196 = 0.1020`), and `periodic_matched = 0.13` (`3/23`). The true range is **`0.10--0.13`**.

**F-M5. Mismatched scope and misleading "after Holm adjustment" wording for primary-VLM P3.**  
- **Location:** `paper_v2.tex:164` <file path="paper_v2.tex" lines="164-164" />, `paper/v2/tab_rules.tex:5` <file path="paper/v2/tab_rules.tex" lines="5-5" />, `paper/v2/numbers2.tex:670, 672` <file path="paper/v2/numbers2.tex" lines="670-672" />.
- **Evidence:** `paper_v2.tex:164` says: *"Against the periodic schedule matched in call count the gate is better (0.38 against 0.27), but the paired comparison does not reach significance after Holm adjustment (Table 2)."*
  1. `0.38` vs. `0.27` (`+0.111`) are the **12-clip pooled** F1 values (for which the post-hoc 12-clip permutation test gives $p = 0.011$ at `L176`), whereas Table 2 (P3) tests only the **8 regime A+B clips** (`+0.159`).
  2. Saying *"does not reach significance after Holm adjustment"* implies significance before adjustment; on the primary VLM, P3's **unadjusted** raw $p = 0.109$ was already $> 0.05$ (Holm raises it to `0.234`). Only Qwen2-VL-2B had raw $p = 0.047 < 0.05$ before Holm (`0.141` after).

**F-M6. Detector-only window energy and J/detected silently include Qwen2.5-VL-3B's server-resident idle power.**  
- **Location:** `scripts/reproduce_v2.py:197` <file path="scripts/reproduce_v2.py" lines="194-198" />, `paper/v2/tab_cost.tex:13` <file path="paper/v2/tab_cost.tex" lines="13-13" />, `paper_v2.tex:128, 137` <file path="paper_v2.tex" lines="128-128" /> <file path="paper_v2.tex" lines="137-137" />.
- **Evidence:** `paper_v2.tex:137` states *"the detector-only baseline runs with no server resident"*, and `L128` defines window energy using *"the idle power of the board with that VLM's server resident"*. Yet `reproduce_v2.py:197` falls back to `idle_w(out, VLMS[PRIMARY]) = 4.558 W` for `novlm`, adding `~3050 s × 4.558 W = 13897 J` of VLM-server idle power to `detector_only`'s loop energy (`4271 J`) to report `Window E = 18168 J` and `J/detected = 124 J` in `tab_cost.tex:13` (without disclosing this proxy or measuring server-free board idle power). Note that `numbers2.tex:35` also still defines `novlm@detector_only@j_per_correct = 18168` (`18168 / max(0, 1)`), though `tab_cost.tex:13` masks it to `n/a`.

**F-M7. Statistical defects in P2/Holm coupling, permutation test description, and zero-denominator bootstrap handling.**  
- **Location:** `PROTOCOL_v2.md:113-114` <file path="PROTOCOL_v2.md" lines="113-114" />, `scripts/reproduce_v2.py:228-237` <file path="scripts/reproduce_v2.py" lines="228-237" />, `paper_v2.tex:134` <file path="paper_v2.tex" lines="134-134" />, `eval/metrics2.py:123, 182-195` <file path="eval/metrics2.py" lines="123-123" /> <file path="eval/metrics2.py" lines="182-195" />.
- **Evidence:**
  1. **Uncalibrated bootstrap tail share in Holm:** `reproduce_v2.py:229` computes `p2 = (sum(draws <= -0.10) + 1) / (N + 1)` from the unshifted empirical bootstrap distribution (also adding `+1/(N+1)` not stated in `PROTOCOL_v2.md:114`) and passes `[p2, p3, p5]` into `holm()`. Simultaneously, P2 checks the *two-sided 95%* CI lower bound (`2.5%` quantile $\ge -0.10$) alongside Holm-adjusted *one-sided* tail share $< 0.05$. Because `p2 ≈ 1.0` for all three VLMs, Holm assigns `p2` multiplier 1 and `P3`/`P5` multipliers 3 and 2, so actual pass/fail verdicts are unaffected—but feeding an uncalibrated bootstrap tail share into Holm breaks FWER control in general.
  2. **Inaccurate permutation-test description:** `paper_v2.tex:134` describes P3 as *"over all $2^8$ sign assignments"*. For nonlinear pooled `onset-F1`, `eval/metrics2.py:189-192` performs within-clip **arm swaps** of the count tuples `(ca[i], cb[i])`, which is valid under the sharp null of within-clip exchangeability of count vectors, **not** sign assignments of clip-level F1 differences. The two differ numerically: primary P3 pooled-swap $p = 0.1094$ vs. clip-level sign-flip $p = 0.1484$; Qwen2 P3 `0.0469` vs. `0.0312`. (For P5 `fa_per_h`, clip durations are identical across arms so arm swaps reduce to sign assignments of per-clip FA differences.) Also `L134` omits *"one-sided"* for P5, and `L176` omits *"one-sided"* for the 12-clip post-hoc permutation $p = 0.011$ (two-sided is `0.0215`).
  3. **Silent `0.0` on `0/0` in bootstrap draws:** `eval/metrics2.py:123` returns `s["sem_ok"] / max(s["sem_n"], 1)` instead of `NaN` when `sem_n == 0`. For `posthoc_v2.py`'s primary-VLM `gate vs periodic_2s`, `sem_n >= 4` in every stratified resample (`0/10000` zeros), so the reported interval is unaffected; however, running the same function on `qwen2vl2b` matched (`323/10000` zero-denominator draws) or `smolvlm2` gate/matched (`15` and `62/10000` draws) silently replaces undefined ratios with `0.0`.

---

### MINOR

**F-m1. False provenance statement and hand-typed result numbers in Section 5.**  
- **Location:** `paper_v2.tex:140, 226, 242, 265` <file path="paper_v2.tex" lines="140-140" /> <file path="paper_v2.tex" lines="226-226" /> <file path="paper_v2.tex" lines="242-242" /> <file path="paper_v2.tex" lines="265-265" />.
- **Evidence:** `L140` states *"All numbers in this section are produced by `scripts/make_paper_v2.py` from the raw run outputs."* In fact, **74 of the 140** `\N{...}` macro uses in Section 5 (`L139–243`) are `\N{ph@...}` macros generated by `scripts/posthoc_v2.py` (`paper/v2/posthoc.tex`) <file path="scripts/posthoc_v2.py" />, and **2 result numbers** in Section 5 are typed by hand: `about 1~GB higher` (`L226`; actual Qwen2.5 jump is `1128–1376 MiB`) and `2.7~GB` (`L242`; transcribed from unarchived `dmesg` via Deviation 5).

**F-m2. Residual overstatements / under-qualifications across VLMs and metrics.**  
- `paper_v2.tex:57` <file path="paper_v2.tex" lines="57-57" />: Introduction contribution (ii) still calls onset-F1 *"a spacing-invariant, instance-level detection metric"*, contradicting `L122` (*"False alarms... still grow with the call rate"*).
- `paper_v2.tex:256` <file path="paper_v2.tex" lines="256-256" />: Conclusions states the gate *"does not match the detection quality of periodic or diff-only triggering"* unqualified across three VLMs; on Qwen2-VL-2B the gate (`0.33`) matches/edges out diff-only (`0.32`).
- `paper_v2.tex:42, 256` <file path="paper_v2.tex" lines="42-42" /> <file path="paper_v2.tex" lines="256-256" />: Abstract and Conclusions quote primary-VLM numbers (`5.3×`, `2.3×`, `0.38/0.66/0.27/0.56`) without explicitly saying "on the primary VLM" (Qwen2-VL-2B: `5.9×`/`2.2×`; SmolVLM2: `5.3×`/`2.0×`).
- `paper_v2.tex:249` <file path="paper_v2.tex" lines="249-249" />: Discussion states diff-only uses fewer J/detected *"on the primary VLM (154 against 209 J), though not on Qwen2-VL-2B"*, omitting that SmolVLM2 also favors diff-only (`248 vs 282 J`).
- `paper_v2.tex:226` <file path="paper_v2.tex" lines="226-226" />: Parenthetical *"methods run after the gate had the detector loaded in the same process and read about 1 GB higher"* applies only to Qwen2.5-VL-3B; on Qwen2-VL-2B and SmolVLM2 the periodic schedules (run *before* the gate) peaked *higher* (`5958–6514` and `6888–7102 MiB` vs. `~5050 MiB`).

**F-m3. Internal contradiction on MEVA annotation temporal resolution.**  
- **Location:** `paper_v2.tex:251` <file path="paper_v2.tex" lines="251-251" /> vs. `paper_v2.tex:106` <file path="paper_v2.tex" lines="106-106" /> and `PROTOCOL_v2.md:12` <file path="PROTOCOL_v2.md" lines="12-12" />.
- **Evidence:** Limitations (`L251`) describes MEVA ground truth as *"activity annotation at coarse temporal resolution"*, whereas Setup (`L106`) describes *"frame-level annotation"* and `PROTOCOL_v2.md:12` specifies *"sub-second boundaries"* (30 fps = 0.033 s).

**F-m4. Action-accuracy regime-mix confounding (Simpson's paradox) not mentioned.**  
- **Location:** `paper_v2.tex:166` <file path="paper_v2.tex" lines="166-166" />.
- **Evidence:** Recomputing `qwen25vl3b` action accuracy by regime shows:
  - `gate`: A `8/11 (0.73)`, B `4/15 (0.27)`, **C `0/23 (0.00)`** (overall `12/49 = 0.245`).
  - `periodic_2s`: A `20/40 (0.50)`, B `28/176 (0.16)`, **C `18/290 (0.06)`** (overall `66/506 = 0.130`).
  
  The gate's higher pooled point estimate is partly driven by allocating a much larger share of its scored alerts to sparse Regime A (`22%` vs. `8%` for periodic 2 s), while scoring `0%` in dense Regime C.

**F-m5. Protocol reporting omissions & minor count imprecisions.**  
- `PROTOCOL_v2.md:103-104` <file path="PROTOCOL_v2.md" lines="103-104" /> requires reporting live dev onset-F1 **with call counts** to quantify replay-vs-live divergence. `paper_v2.tex:143` <file path="paper_v2.tex" lines="143-143" /> reports live dev F1 (`0.77, 0.81, 0.64, 0.07`) but omits replay dev F1 (`0.781, 0.636, 0.067`) and live call counts for `diff_only` (`122`) and `hist_only` (`32`).
- `paper_v2.tex:242` <file path="paper_v2.tex" lines="242-242" /> says `cache8192` was killed after `221` requests (`11` minutes). Raw `results/v2/stability_cache8192.jsonl` <file path="results/v2/stability_cache8192.jsonl" /> records **`220` completed requests** up to `10.43 min` (`625.9 s`), followed by 1 failed request (`ConnectionRefusedError`) logged at `10.70 min` (`641.9 s`, including 15 s retry sleep).
- `paper_v2.tex:176` <file path="paper_v2.tex" lines="176-176" /> notes SmolVLM2 P3's minimum attainable raw $p = 0.125$ (`3/8` informative clips) and Qwen2-VL-2B P5's `2 vs 5` FAs, but omits that Qwen2-VL-2B P5 also has only `3/8` informative clips (`min raw p = 0.125`) and SmolVLM2 P5 has only `2/8` (`min raw p = 0.250`); also P4's higher absolute window energy for gate vs. matched holds for all 3 VLMs (`20461 vs 20307 J` for Qwen2; `20340 vs 20000 J` for SmolVLM2), not just the primary VLM.

**F-m6. Pass-1 / post-crash load disturbance extends beyond Qwen2-VL-2B `periodic_5s`, and operational artifacts are unarchived.**  
- **Location:** `paper_v2.tex:251` <file path="paper_v2.tex" lines="251-251" />, `PROTOCOL_v2.md:156-162` <file path="PROTOCOL_v2.md" lines="156-162" />.
- **Evidence:** Only Qwen2-VL-2B `periodic_5s` is flagged as degraded, but raw JSONs show Qwen2-VL-2B `periodic_2s` (pass 1) also climbed to `5958 MiB` RAM (`max lat 5.56 s`), and SmolVLM2 `periodic_1s/2s/5s` (started immediately after the busy `6.26 W` idle log) hit `7102 / 6888 / 6954 MiB` RAM with `max lat 6.96 s` before dropping to `~5050 MiB` (`max lat 2.74–3.05 s`) from `gate` onward (though SmolVLM2's mean power `18.35–18.68 W` appears stable). Also, the `dmesg` output and `rerun_2b.sh` cited in Deviation 5 are not committed in the repository.

---

## 3. Direct Answers to Questions 1–4

### Question 1: Claim-by-Claim Verification (Abstract, Results, Discussion, Conclusions)

- **Supported claims:** Dataset counts (`12` clips, `440` instances, `28` types; dev `5` clips, `190` instances, `142` in `G330`); `97.5%` call reduction (`91` vs `3609`); all pooled/macro onset-F1, recall, timely recall, FA/h, object F1, latency, loop/window energy, and J/detected numbers in Tables 1–4; all P1–P5 pass/fail verdicts and Holm-adjusted $p$-values; P4 as a ratio win (`21926 vs 21478 J`, 3-repeat means `209 vs 307 J`); 12-clip post-hoc gate vs. matched (`+0.11 [0.06, 0.16]`, one-sided $p = 0.011$); Regime C funnel (`1888 → 388 → 35` calls, `78 s` in `1201 s`); adaptive threshold check (`11/12` clips `5.4–20.3`, `G339` `99` frames / `3` flips / `0` call change); ROI latency shortening and Qwen-only J/correct reduction; 3-clip real-time disagreements (`54 vs 45`, `8.2 vs 10.9 s`, `520` drops); all 3 cache-disabled stability tests staying flat in server RSS (`881`, `1033`, `1139` requests; SmolVLM2 system RAM `3893–6439 MiB`); action-accuracy qualification as higher point estimate, not significant (`12/49`, `+0.11 [-0.07, +0.30]`, `16/440` vs `75/440` and `95/440`).
- **Unsupported, inverted, overstated, or mislabelled claims:**
  1. **Inverted signs** on both ablation F1 changes (`-0.125 [-0.262, -0.004]` and `-0.026 [-0.054, +0.001]` at `paper_v2.tex:192`) — **F-B1**.
  2. **Overstated / non-robust significance** for removing the detector (`paper_v2.tex:247`, *"significantly changes F1"*, dropping exploratory caveat; exact $2^{12}$ perm 2-sided $p = 0.113$, jackknife $t_9$ CI `[-0.092, +0.341]`) — **F-M2**.
  3. **Unsupported causal attribution to real-time check** for `periodic_1s` (`paper_v2.tex:164`) — **F-M3**.
  4. **Wrong periodic action-accuracy range** (`0.12--0.13` instead of `0.10--0.13`, `paper_v2.tex:166`) — **F-M4**.
  5. **Misleading P3 scope + "after Holm" phrasing** (`paper_v2.tex:164`) — **F-M5**.
  6. **Contradicted/inaccurate provenance** (`paper_v2.tex:140` attributing `posthoc_v2.py` macros and hand-typed numbers to `make_paper_v2.py`) — **F-m1**.
  7. **Minor cross-VLM / metric overstatements** (`paper_v2.tex:57, 226, 249, 251, 256`) — **F-m2, F-m3**.
  8. **Post-hoc labelling check:** Post-hoc analyses in `paper_v2.tex:42, 81, 166, 176, 182, 186, 192, 239, 242, 245, 247` are explicitly labelled post-hoc or exploratory (except `L247` drops the exploratory caveat on the detector ablation's *"significantly changes F1"*, and `L143` uses `ph@dev@*` macros from the pre-registered dev sweep without calling them post-hoc, which is benign).

---

### Question 2: Status of Earlier Review (`results/review_v2.md`) BLOCKER & MAJOR Items

| Item | Status | Verification with `file:line` |
|---|---|---|
| **B1** (Recall-loss cause contradicted by data) | **partly** | Causal rewrite using funnel (`1888/388/35`) and short spans (`3.2/25.2 s`) is fixed (`paper_v2.tex:192, 247`), **but** introduced the **double sign inversion** (`-0.125`, `-0.026` at `L192`, **F-B1**) and an overstated significance claim at `L247` (**F-M2**). |
| **B2** (Qwen2-VL-2B re-run & deviation log) | **partly** | Deviation 5 (`PROTOCOL_v2.md:156-162`) and `paper_v2.tex:242, 251` logged the OOM kill, pass split, run order, and flagged `periodic_5s`. **However**, commit `b64ccb2` added phantom Deviation 8 (`PROTOCOL_v2.md:170-175`) claiming a completed cost re-run (`repeat1_qwen2vl2b`) that does not exist (**F-B2**), and `L251` omits pass-2 run order and pass-1 `periodic_2s` RAM rise. |
| **M1** (Prompt-cache guidance over-generalised) | **resolved** | Post-hoc 45-min cache-0 stability runs for Qwen2-VL-2B and SmolVLM2 are committed and plotted (`paper_v2.tex:42, 239, 242`); Qwen2 OOM kill under cache 0 and SmolVLM2 system-RAM swings (`3893–6439 MiB`) are disclosed; guidance is qualified (`L242, 253, 256`). |
| **M2** (Invalid SmolVLM2 idle power `6.26 W`) | **resolved** | Re-measured idle logs (`4.62 W` SmolVLM2, `4.63 W` Qwen2-VL-2B, 0% CPU) are committed, folded into `report.json`/tables/figures via `reproduce_v2.py:165-171`, and disclosed in `paper_v2.tex:128` and Deviation 7 (`PROTOCOL_v2.md:166-169`). |
| **M3** (Energy headline framing vs infeasible 1 s) | **resolved** | Abstract (`L42`), Cost (`L226`), Discussion (`L249`), and Conclusions (`L256`) now benchmark against feasible `periodic_5s` (`5.3×` loop, `2.3×` window), and `L176, L245` explicitly state P4 is a ratio win (`21926 vs 21478 J`). |
| **M4** (Infeasible P2 comparator; offline vs live gate) | **partly** | Removed "validated" wording (`L57, L124`), disclosed `54 vs 45` detections, `8.2 vs 10.9 s` median, `520` drops (`L226`), and periodic 1/2 s infeasibility (`L226, L249`). **However**, `L164` still falsely cites the real-time check for `periodic_1s` (**F-M3**), P2's discussion (`L134, L176, L245`) does not note that `periodic_2s` is an infeasible offline upper bound, and Deviation 8 falsely claims the 12-clip real-time extension (`realtimeall_qwen25vl3b`) was run (**F-B2**). |
| **M5** (Action-accuracy claim unsupported) | **resolved** | Reworded to *"higher point estimate, not a demonstrated advantage"* / *"not statistically supported"* (`L42, L166, L256`), with `12/49` CP `0.13--0.39`, paired CI `+0.11 [-0.07, +0.30]`, SmolVLM2 `5/25 vs 1/4`, and `16/440` vs `75/440` & `95/440` correctly described instances. (Residual range typo `0.12--0.13` at `L166` is tracked in **F-M4**; regime confounding in **F-m4**.) |
| **M6** (11 unsupported claims) | **partly** | 9 of 11 sub-items are resolved (`L81, L122, L143, L164, L176, L192, L245, L247, L249, L251`). Two remain partly unresolved: sub-item 3 (ablation rewrite introduced **F-B1** sign inversion at `L192`), sub-item 9 (`L57` still says *"spacing-invariant"* unqualified, **F-m2**), plus Conclusions `L256` overstates vs. Qwen2-VL-2B diff-only (**F-m2**). |
| **M7** (CP intervals missing) | **partly** | `tab_ci.tex` (`L220-224`) now reports 95% CP intervals for recall, alert precision, and action accuracy. **However**, `tab_ci.tex:13` prints a nonsensical `0.00 (0.00--0.05)` for `detector_only` action accuracy, and the severe clustering violation of CP is undisclosed (**F-M1**). |
| **M8** (Underpowered P3/P5 tests undisclosed) | **resolved** | `paper_v2.tex:176, 245` disclose SmolVLM2 P3 (`3/8` non-zero clips, `min raw p = 0.125`, correcting `review_v2.md`'s own `2/8` miscount), SmolVLM2 P5 (`2 vs 2` A+B FAs), and Qwen2-VL-2B P5 (`2 vs 5`). |

*(Also checked prior minor item `m4`: `detector_only` `J/correct` was changed to `n/a` in `tab_cost.tex:13`, but `Window E` and `J/detected` remain contaminated by Qwen2.5-VL-3B idle power — **F-M6**.)*

---

### Question 3: Integrity Checks

1. **Test leakage into selection: NONE FOUND (CLEAN).**
   - `git diff 0d12ff8..HEAD -- eval/ gate/ vlm/ configs/` is **empty** (0 lines changed in gate, metric, runner, VLM backend, or config code after the freeze commit `0d12ff8`).
   - `data/meva_split.json` <file path="data/meva_split.json" /> has 6 dev cameras and 12 test cameras with **0 clip or camera overlap**.
   - `results/v2/features/`, `dev_qwen25vl3b/`, and `dev_live_qwen25vl3b/` contain strictly the 5 dev clips.
   - Recomputing all 48 rows of `dev_sweep.json` <file path="results/v2/dev_sweep.json" /> from raw dev JSONs yields 0 mismatches, and applying the frozen fallback rule (`min_dev_f1 = 0.8`) reproduces `selected.json` <file path="results/v2/selected.json" /> exactly.
   - Board file mtimes confirm strict chronological separation: dev selection (`dev_sweep.json`, `selected.json`, `dev_live.json`) finalized at board epoch `85301`, **before** the first test run (`test_novlm` `85361–85872`, `test_qwen25vl3b` `86658–111027`).
   - `vlm_cache_qwen25vl3b.jsonl` is passed only in the `dev` phase (`reproduce_v2.py:96, 119`), never in `test`/`repeats`/`realtime`.

2. **Hand-typed literal result numbers in Results/Discussion (and Abstract/Conclusions):**
   - Outside design/protocol constants (`8 GB`, `1/2/5 s`, `0.8`, `10 s`, `60%`, `95%`, `45 min`, clip/VLM counts), **two result numbers** in Section 5 are typed literally by hand rather than generated by macro:
     - `paper_v2.tex:226`: `about 1~GB higher` (peak RAM order-dependence delta).
     - `paper_v2.tex:242`: `2.7~GB` (Qwen2-VL-2B `dmesg` anon-rss).
   - Additionally, `paper_v2.tex:140` misattributes **74** `\N{ph@...}` macros in Section 5 to `scripts/make_paper_v2.py` when they actually come from `scripts/posthoc_v2.py` (**F-m1**).

3. **Deviation log (`PROTOCOL_v2.md:144-175`) vs. paper disclosure & repo evidence:**
   - **Entry 1** (`u830` venv replacing `bench`, `a816809`): happened before any clip ran; runtime versions stated at `L137`, venv change not explicitly called a deviation (negligible).
   - **Entry 2** (`data/meva.py` S3 hour+1 fallback, `a816809`): happened (`git diff` confirmed, clip list unchanged); not mentioned in `paper_v2.tex` (negligible).
   - **Entry 3** (Selection fallback for all 3 methods): happened; **disclosed** at `L143, L251`.
   - **Entry 4** (Dev re-entered on resume, `selected.json` unchanged): confirmed by mtime (`85301`); not mentioned in `paper_v2.tex` (negligible).
   - **Entry 5** (Qwen2-VL-2B pass-1 OOM kill, pass-2 re-run after SmolVLM2 & stability, degraded `periodic_5s`): confirmed by mtimes/RAM/latencies; **disclosed** at `L242, L251` (omits run order and `periodic_2s` RAM rise; `dmesg`/`rerun_2b.sh` not in repo).
   - **Entry 6** (Post-hoc review corrections & exploratory analyses in Section 5): happened; **disclosed** throughout Section 5/6 (except `L247` drops exploratory label on detector ablation).
   - **Entry 7** (Idle-power re-measurements + cache-0 stability for Qwen2-VL-2B & SmolVLM2): happened (raw logs in `results/v2/`); **disclosed** at `L42, L128, L239, L242, L251`.
   - **Entry 8** (Qwen2-VL-2B cost re-run `repeat1_qwen2vl2b` and 12-clip real-time `realtimeall_qwen25vl3b`, commit `b64ccb2`): **DID NOT HAPPEN / MISSING FROM REPO AND UNDISCLOSED IN PAPER** (**F-B2**).

---

### Question 4: Statistical Treatment Audit

1. **Paired stratified bootstrap (`eval/metrics2.py:166-176`, 4 clips/stratum, $B = 10{,}000$):**
   - Implementation correctly resamples clip indices with replacement within strata and computes pooled differences.
   - **Concrete misuses:**
     - With $n_h = 4$ clips per stratum, bootstrap variance is shrunk by $(n_h - 1)/n_h = 0.75$ (SE shrunk ~13–24% on skewed ratios). `L134` mentions *"slightly too narrow"*, yet `L247` treats the borderline `abl_no_detect` interval (`[+0.004, +0.262]`) as *"significantly changes F1"* even though exact permutation ($p_{\text{2-sided}} = 0.113$) and jackknife-$t_9$ (`[-0.092, +0.341]`) do not reject zero (**F-M2**).
     - `P2_p = (sum(draws <= -0.10) + 1) / (N + 1)` is an uncalibrated bootstrap tail share (unshifted, not centered under $H_0$, inconsistent with the two-sided 95% CI check, and uses `+1/(N+1)` not specified in `PROTOCOL_v2.md`), then mixed into Holm (**F-M7**).
     - `pooled()` maps `0/0` to `0.0` instead of `NaN` in `action_acc`, which silently corrupts sparse-VLM bootstrap draws (**F-M7**).

2. **Exact paired permutation test over $2^8$ (`eval/metrics2.py:182-195`):**
   - Mathematically valid under the sharp null of within-clip exchangeability of count vectors `(ca[i], cb[i])`, with exact enumeration over all $2^8 = 256$ (and post-hoc $2^{12} = 4096$) arm swaps and conservative `1e-12` tie tolerance.
   - **Concrete misuses/inaccuracies:**
     - `paper_v2.tex:134` misdescribes P3 as *"over all $2^8$ sign assignments"* (swapping nonlinear pooled count vectors $\ne$ sign-flipping clip-level F1 differences, yielding different $p$-values: `0.1094 vs 0.1484` on Qwen2.5, `0.0469 vs 0.0312` on Qwen2) (**F-M7**).
     - Severe discreteness/underpowering due to zero-difference pairs (SmolVLM2 P3: `3/8` informative, `min p = 0.125`; SmolVLM2 P5: `2/8`, `min p = 0.250`; Qwen2 P5: `3/8`, `min p = 0.125`) — mostly disclosed at `L176` (**F-m5**).

3. **Holm correction (`eval/metrics2.py:198-205`):**
   - Step-down Holm algorithm is implemented correctly (including tie handling).
   - **Concrete misuse:** Mixing P2's uncalibrated bootstrap tail share into the same Holm family as exact permutation $p$-values P3 and P5 (**F-M7**; harmless to verdicts here because `P2_p ≈ 1.0`). Also applied per VLM (`m = 3`) rather than across all 3 VLMs (`m = 9`), matching `PROTOCOL_v2.md:120` (no breach; all 9 fail anyway).

4. **Clopper–Pearson intervals (`eval/metrics2.py:136-156`, `paper/v2/tab_ci.tex`):**
   - Exact binomial tail inversion is implemented accurately (`< 1e-8` error vs. incomplete beta).
   - **Concrete misuses:**
     - Severe **i.i.d. / independence violation** on clip-clustered instances and pseudo-replicated periodic alerts, making intervals **1.3×–6.1× narrower** than clip-level cluster bootstrap intervals without disclosure (**F-M1**).
     - Computing `cp(0, 67) = (0.00, 0.05)` for `detector_only` action accuracy when the method emits no action labels (**F-M1**).
     - Timely recall (`tab_main.tex`) and correctly-described-instance rates (`L166`) carry no CP intervals (minor; `PROTOCOL_v2.md:125` explicitly parenthesized recall, alert precision, and action accuracy).

---

## 4. Checks Run vs. Checks Not Run

**Checks run:**
- Substituted all `870` macros from `numbers2.tex` and `posthoc.tex` into `paper_v2.tex` and cross-checked compiled `paper_v2.pdf` via `pdftotext`.
- Independently recomputed all 28 test method directories, all 5 tables, all `posthoc.tex` values, all 48 `dev_sweep.json` rows, all 4 `dev_live.json` rows, all 3 primary cost repeats, 3-clip real-time runs, 5 idle-power logs, and 4 stability logs from raw JSON/logs + `/home/tuan/evg_local/mds/{test,dev}/*.json`.
- Independently ran the adaptive-threshold scan (`adaptive()`) across all 12 test `.avi` videos.
- Verified exact Clopper–Pearson tails against independent regularized incomplete beta inversion, computed clip-clustered bootstrap CIs, exact $2^8$/$2^{12}$ permutation tests (both pooled arm-swap and clip-level sign-flip), exact $4^{12}$ stratified bootstrap, stratified BCa, and stratified jackknife SE/$t_9$ CIs.
- Audited `git diff 0d12ff8..HEAD` across `eval/`, `gate/`, `vlm/`, `configs/`, `data/`, `scripts/`, verified split camera disjointness, verified file mtime chronology, and scanned every literal digit in `paper_v2.tex`.

**Checks not run:**
- Did not re-run VLM inference, YOLO/ByteTrack, or `tegrastats` on a Jetson Orin Nano (no device access; raw run JSONs and `tegrastats` logs were taken as recorded).
- Did not visually inspect rendered vector PDFs (`paper/v2/figs/*.pdf`) beyond verifying their generating code in `scripts/make_paper_v2.py` and verifying `paper_v2.pdf` text via `pdftotext`.
- Did not verify the external `dmesg` kernel OOM log or `rerun_2b.sh` referenced in Deviation 5 (not committed in the repository) or audit MEVA ground-truth labels / rubric regex semantic validity against video frames.
- Did not verify the 42 bibliographic citations in `paper/v2/related.tex` and `paper/v2/refs.tex`.