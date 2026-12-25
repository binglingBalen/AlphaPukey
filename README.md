# AlphaPukey

**Certifiable 98%+ AI & Mathematical Solver for *PUKEY GODDESS SHOT TRICK* (Ver.1.0.2 Hard 99-Round Challenge Mode)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Language](https://img.shields.io/badge/Language-English%20%7C%20%E4%B8%AD%E6%96%87-green.svg)](README_zh.md)
[![Runtime](https://img.shields.io/badge/Player%20Mod-Pure%20CPU%20(No%20GPU%20Required)-orange.svg)](#quick-start-for-players-pure-cpu)

**Authors**: 冰凌Balen, Neon Astra  
**[中文说明 (README_zh.md)](README_zh.md)** · **[11-Chapter Monograph (ZH)](paper/certifiable-decision-optimization-zh.md)** · **[Whitepaper (EN)](paper/certifiable-decision-optimization-en.md)** · **[Theorem-to-Code Map](paper/theorem-to-code-map.md)**

---

## Highlights

- **98.05% (502 / 512) Single-Model Held-Out Clear Rate & 85.74% (439 / 512) Zero-Death Rate** on Ver.1.0.2 Hard 99-Round Challenge Mode (`seed = 20000..20511`) with **100.00% (502 / 502) retention across Rounds 10–99 (90 consecutive rounds, zero deaths!)** and **zero** overkill/cool-off deaths. (Union clear with our lightweight Student K=3 ensemble reaches **511 / 512 = 99.80%**!)
- **94.90% (1,898 / 2,000) Pure-Policy Clear Rate & 80.45% (1,609 / 2,000) Zero-Death Rate** (zero search!) — **+4.95% clear & +11.85% zero-death** over upstream `v9-student` (cutting pure-policy failures nearly in half!), with up to **96.68%** on the 512-state Cliff Rescue benchmark and only 1 overkill / 0 cool-off across 2,000 games.
- **Ultra-Compact & Pure-CPU Ready**: Only **1.54M** (`STUDENT_256`, 5.89 MB) to **5.86M** (`TEACHER_512`, 22.34 MB) parameters. The in-game Fair-Play advisor runs purely on CPU with **zero GPU/Python/CUDA requirements** (works on NVIDIA, AMD, Intel, and integrated laptops).
- **Cross-Platform Training**: Training & batched evaluation auto-select **NVIDIA CUDA > Intel Arc XPU > CPU** (`--device auto`).
- **Audited Mathematical Foundation**: Includes our 11-chapter monograph *Certifiable Decision Optimization under Partial Information and Limited Computational Budgets* with a 5-column [Theorem-to-Code Audit Map](paper/theorem-to-code-map.md) and full per-seed JSON logs under `results/`.

---

## Results (Held-Out Unseen Seeds, `seed = 20000+`)

Evolution tracked cleanly from our **V3 Base** milestone (with upstream `AcrylicShrimp/pukey-ai v9-student` shown for reference):

| Version / Model | Mode (Unseen Episodes) | Clear Rate | Zero-Death | Mean Round | R15–99 Retention | 512 Cliff Rescue |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| Upstream `pukey-ai v9-student` *(ref)* | Policy (2,000) | 89.95% | 68.60% | 89.72 | — | 85.35% |
| **V3 Base** *(398-dim milestone)* | Policy (2,000) | 90.70% | 63.30% | — | — | — |
| **V4 180M Teacher** *(408-dim `PUKEYWT2`)* | Policy (2,000) | 91.75% | 75.10% | — | — | — |
| **V4 Student HiFi** *(1.54M, 5.89 MB)* | Policy (2,000) | 91.70% | 76.00% | — | — | — |
| **V4.2 Entropy-Fixed R1 (Iter 16)** | Policy (2,000) | 92.30% | 76.15% | 91.93 | 99.62% | 94.53% |
| **V4.3 Super-Teacher R2 (Iter 32)** | Policy (2,000) | 93.70% | 79.25% | 93.10 | 99.95% | 96.48% |
| **V4.3 Super-Teacher R3 Final (Iter 48)** | **Policy (2,000)** | **94.90% (1,898/2,000)** | **80.45%** | **94.19** | **99.95%** | **96.68%** |
| Upstream `pukey-ai v9-student` *(ref)* | Search (64) | 96.88% (62/64) | 79.69% | 96.00 | — | — |
| **V3 Math Solver** | Search (256) | 95.70% (245/256) | 74.61% | — | — | — |
| **V4.2 Champion Baseline** (`student_256`) | V4.2 Search (512) | 96.48% (494/512) | 80.66% | 95.71 | **100.00%** | — |
| **V4.3 Ablation A** (`T1` Deep `R1–R11` Only) | V4.3 Search (512) | 96.88% (496/512) | 82.42% | 96.13 | 99.80% | — |
| **V4.3 Ablation B** (`T2` $K=3$ Pairwise-LCB Only) | V4.3 Search (512) | 97.07% (497/512) | 78.52% | 96.42 | 99.60% | — |
| **V4.3 Full (Ablation C, Student Actor)** | V4.3 Full (512) | **98.05% (502/512)** | 79.69% | 97.15 | **100.00%** | — |
| **V4.3 Full (Ablation D, R1-Iter16 Actor)** | V4.3 Full (512) | 97.66% (500/512) | 79.69% | **97.30** | 99.40% *(98.24% to R99)* | — |
| **V4.3 R3 Final (Iter 48, Single Model!)** | **V4.3 Deep Single (512)** | **98.05% (502/512)** | **85.74% (439/512)** | 97.15 | **100.00% *(R10–99!)*** | — |

> *Highlight*: After 48 iterations of V4.3 Super-Teacher PVI, a **single 5.86M model** (`alphapukey_v43_r3_champion512.pukey`) matches our previous 3-model ensemble clear rate (**98.05%**) while crushing its zero-death rate by **+6.05%** (**85.74%**, zero deaths across Rounds 10–99, zero overkill/cool-off). Its union clear with Ablation C reaches **511 / 512 (99.80%, only 1 shared failing seed: `20080`)**. Mixing Gen-0 older critics (`student_256` + `teacher_mcrefit`) into the R3 champion diluted it (`97.66% / 80.08% ZD`), proving that the R3 champion already strictly outperforms Gen-0 ancestors!

---

## Repository Layout

```text
AlphaPukey/
├── paper/           # 11-chapter monograph (ZH & EN) + 5-column Theorem-to-Code Audit Map
├── rust/
│   ├── crates/      # pukey-blas, pukey-sim (Ver.1.0.2), pukey-engine (V4.3 solver), pukey-helper (CPU mod)
│   ├── pvi_bridge/  # High-speed Rust-Python FFI & multi-critic GPU micro-batcher
│   ├── bridge/      # Vectorized PPO rollout bridge
│   └── data/        # Abstract numeric rule tables (JSON, zero commercial game assets)
├── mods/ue4ss/      # RE-UE4SS Fair-Play Lua overlay scripts
├── python/          # Portable CUDA/XPU/CPU trainers, V4.3 evaluators, e-process & checksum tools
├── docs/            # Reproducible training & hardware recipe
├── results/         # Sanitized per-seed 512 / 2,000-ep blind JSON logs & reproduction commands
└── weights/         # SHA256SUMS.txt (download released .pukey / .pt weights from GitHub Releases)
```

---

## Quick Start for Players (Pure CPU)

1. Download `PukeyHelper-V4-windows.zip` and a `.pukey` model weight (e.g., `student_v4_180m.pukey`, 5.89 MB) from **GitHub Releases**.
2. Verify file integrity via `python python/verify_checksums.py` (optional).
3. Extract `PukeyHelper` into your game's `ue4ss/Mods/` directory and place the `.pukey` weight inside the mod folder.
4. Launch the game—the Fair-Play overlay computes recommendations purely on CPU using only publicly visible information (never reads hidden glasses or RNG memory).

## Quick Start for Researchers & Developers

```bash
pip install -r requirements.txt
cd rust && cargo test --workspace && cd ..
python python/v4_verify.py
```

See [results/seeds.md](results/seeds.md) for one-command blind benchmark reproduction and [docs/training-recipe.md](docs/training-recipe.md) for full Stage-1 PPO → Stage-2 V4.3 Super-Teacher PVI → Stage-3 Student Distillation instructions.

---

## License, Attribution & Citation

- Released under the **[MIT License](LICENSE)** by **冰凌Balen** and **Neon Astra**.
- See **[NOTICE.md](NOTICE.md)** for full third-party attribution to **[AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai)** (MIT OR Apache-2.0) and our zero-game-asset compliance statement.
- Academic citation metadata is provided in **[CITATION.cff](CITATION.cff)**.
