### F1 difference, gate minus X, locked metric (duplicates count as false positives) (point, 95% bootstrap CI, repeat 1)

- vs periodic_1s: -0.312 [-0.500, -0.167]
- vs periodic_2s: +0.199 [-0.067, +0.459]
- vs periodic_matched: -0.053 [-0.322, +0.209]
- vs diff_only: -0.071 [-0.323, +0.205]

### Pass rules, locked metric (duplicates count as false positives)

- P1 call reduction >= 80%: **True** (90.3%)
- P2 non-inferior to periodic_1s (CI lower bound >= -0.15): **False**
- P3 beats periodic_matched (CI lower bound > 0): **False**
- P4 energy per predicted event below periodic_1s: **True**
- P4b energy per ground-truth event below periodic_1s (added post-hoc, see deviation log): **True**

### F1 difference, gate minus X, duplicate-tolerant metric (post-hoc, secondary; see PROTOCOL.md deviation log) (point, 95% bootstrap CI, repeat 1)

- vs periodic_1s_dup: -0.043 [-0.143, +0.000]
- vs periodic_2s_dup: -0.043 [-0.143, +0.000]
- vs periodic_matched_dup: +0.047 [-0.095, +0.222]
- vs diff_only_dup: -0.043 [-0.143, +0.000]

### Pass rules, duplicate-tolerant metric (post-hoc, secondary; see PROTOCOL.md deviation log)

- P1_dup call reduction >= 80%: **True** (90.3%)
- P2_dup non-inferior to periodic_1s (CI lower bound >= -0.15): **True**
- P3_dup beats periodic_matched (CI lower bound > 0): **False**
- P4_dup energy per predicted event below periodic_1s: **True**
- P4b_dup energy per ground-truth event below periodic_1s (added post-hoc, see deviation log): **True**

