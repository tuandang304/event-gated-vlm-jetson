### Dev set (selection only; never reported as a result)

| method | f1 | precision | recall | vlm_calls | call_reduction_pct | lat_p50_s | lat_p95_s |
|---|---|---|---|---|---|---|---|
| periodic_1s | 1.000 | 1.000 | 1.000 | 111 | 0.000 | 2.167 | 2.945 |
| periodic_2s | 1.000 | 1.000 | 1.000 | 56 | 49.550 | 2.149 | 2.892 |
| periodic_5s | 0.842 | 0.727 | 1.000 | 23 | 79.279 | 2.157 | 2.959 |
| gate(sel) | 0.941 | 0.889 | 1.000 | 9 | 91.892 | 2.579 | 2.816 |
| diff_only(sel) | 0.933 | 1.000 | 0.875 | 7 | 93.694 | 2.554 | 3.002 |
