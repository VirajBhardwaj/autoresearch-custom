# Autoresearch Custom — Autonomous LLM Optimization on an 8GB Laptop GPU

An autonomous research harness adapted from Karpathy's [autoresearch](https://github.com/karpathy/autoresearch) that lets an AI coding agent iteratively hypothesize, edit `train.py`, run fixed 5-minute training experiments, and keep or revert commits via Git. Ported from H100 + FlashAttention-3 to run natively on a consumer **NVIDIA RTX 5060 Laptop GPU (8GB VRAM)** using PyTorch SDPA, `torch.compile`, and `MuonAdamW`. Across 32 autonomous iterations, the loop reduced validation bits-per-byte (`val_bpb`) by **0.1201 BPB** (`1.277844` -> `1.157746`) while staying under 3.6 GB VRAM.

## Hardware & Experimental Constraints
* **GPU:** NVIDIA GeForce RTX 5060 Laptop GPU (8 GB GDDR7)
* **Budget:** Fixed 300-second (5-minute) training wall-clock budget per experiment
* **Runtime:** Arch Linux, Python (`uv`), PyTorch SDPA (native causal attention), `torch.compile`
* **Ratchet Protocol:** Single modifiable file (`train.py`), immutable evaluation harness (`prepare.py`), automated `git commit` on improvements and `git reset --hard HEAD~1` on regressions or OOMs

![Optimization Progress](progress.png)

## Baseline vs. Winning Architecture

| Metric / Setting | Baseline (`8aa4b00`) | Final Best (`37bc3f9`) | Delta |
| :--- | :---: | :---: | :---: |
| **`val_bpb` (lower is better)** | `1.277844` | **`1.157746`** | **`-0.120098` (-9.4%)** |
| **Peak VRAM** | `1.16 GB` | **`3.52 GB`** | `+2.36 GB` (44% of 8 GB) |
| **Model Depth / Width** | `depth=6`, `d_model=384` | `depth=6`, `d_model=384` | Optimal capacity for 300s wall |
| **Device Batch Size** | `4` (4x grad accum) | **`16`** (1x grad accum) | Eliminated accumulation overhead |
| **Muon Matrix LR / Weight Decay** | `0.04` / `0.20` | **`0.03`** / **`0.05`** | Smoother convergence under 5-min cap |

## Key Experimental Findings
* **Eliminating Gradient Accumulation (`DEVICE_BATCH_SIZE=16`):** Increasing micro-batch size from `4` to `16` (`83f6164`) produced the single largest drop (`1.277844` -> `1.173442` `val_bpb`) by removing gradient-accumulation loop overhead and maximizing token throughput within the 300-second budget.
* **Capacity vs. Wall-Clock Tradeoff (`DEPTH=6` vs `DEPTH=8`):** Scaling depth to `8` (`d_model=512`, `5.87 GB` VRAM, `83db149`) fit inside 8 GB VRAM without OOMing but regressed to `1.200779` `val_bpb` because fewer optimizer steps completed inside 5 minutes.
* **Optimizer & Schedule Refinement:** Tuning Muon matrix learning rate (`0.03`) and weight decay (`0.05`), followed by second-round architectural and schedule refinements (`6e31d35` -> `37bc3f9`), pushed `val_bpb` down to **`1.157746`**.
* **Full Experiment Ledger:** All 32 kept, discarded, and crashed runs are logged in [`results.tsv`](results.tsv).

## Reproduce
    uv sync
    uv run prepare.py   # One-time tokenizer & validation shard prep
    uv run train.py     # Single 5-minute training run
