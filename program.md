# autoresearch

Autonomous ML research loop. Your goal is to achieve the lowest possible `val_bpb` (bits per byte) on the fixed validation set within the fixed 5-minute training budget.

## Rules

1. **Only edit `train.py`.** Never modify `prepare.py` — it contains the fixed tokenizer, dataloader, time budget, and `evaluate_bpb` metric.
2. **Do not install new packages** or add external dependencies. Stick to what is already in the environment.
3. **Keep VRAM under 8 GB.** This runs on an 8GB laptop GPU. Avoid OOMs; if a run OOMs, revert and try a smaller config or lower `DEVICE_BATCH_SIZE`.
4. **Simplicity wins.** All else equal, simpler code is better. A tiny 0.0002 improvement that adds 50 lines of brittle hacks is not worth keeping. Removing complexity for equal `val_bpb` is a win.

## Setup (first turn only)

1. Read `train.py`, `prepare.py`, and `results.tsv` to understand the current architecture, hyperparameters, and prior runs.
2. If `results.tsv` does not exist yet, create it (untracked by git) with tab-separated columns: `commit`, `val_bpb`, `memory_gb`, `status`, `description`, and run the baseline first.

## The Experiment Loop

LOOP FOREVER — do not pause to ask the human for permission or confirmation:

1. **Hypothesize:** Pick one focused change to `train.py` (architecture, depth/width, learning rates, weight decay, schedules, activation, attention/GQA, batch size, init, etc.). Note: `WINDOW_PATTERN` is currently a no-op with native PyTorch SDPA, so do not tune it unless you also implement sliding-window masking.
2. **Edit & Commit:** Modify `train.py` and commit the change with a short descriptive message: `git commit -am "<short description of change>"`
3. **Run:** Execute training and redirect output so context stays clean: `uv run train.py > run.log 2>&1`
4. **Evaluate:** Parse `val_bpb` and `peak_vram_mb` from `run.log`. If the command crashed or `val_bpb` is missing, inspect `tail -n 50 run.log`. If it is a trivial bug, fix and re-run; if the idea is broken or OOMs, log status `crash` (`val_bpb = 0.000000`, `memory_gb = 0.0`) and revert.
5. **Ratchet:**
   - **If `val_bpb` improved (lower than best so far):** Log status `keep` in `results.tsv` and keep the commit as the new baseline.
   - **If `val_bpb` is equal or worse:** Log status `discard` in `results.tsv` and revert `train.py` with `git reset --hard HEAD~1`.
6. **Repeat** immediately with your next hypothesis based on what you learned from `results.tsv`.
