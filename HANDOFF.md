# Handoff
- **Rules from the user:** follow playbook.md; full launch permission; Jetson via `ssh jetson` (offline; USB 192.168.55.1); no cloud APIs; clean modular code; one script reproduces everything.
- **Run state:** protocol run on Jetson: `~/evg/results_protocol` (log `~/evg/repro2.log`), code `~/evg/code`, data `~/evg/ds/{dev,test}`, VLM server `llama-server` on :8080 (Qwen2.5-VL-3B Q4, `-c 2048 -np 1`), python `~/venvs/bench/bin/python` with `PYTHONPATH=~/evg/pylib` (lapx).
- **Do not:** retune anything on test; relaunch test with different thresholds; kill processes on the Jetson without asking (denied by the permission layer once); mix the old smoke results (`~/evg/old`, synthetic/vtest composite) into tables.
- **Pending:** cross-harness review of code + raw logs; final report with table/figure copies in artifacts dir.
