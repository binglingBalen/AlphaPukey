# AlphaPukey

**《酒鬼女神的酒诡》（*PUKEY GODDESS SHOT TRICK*）Steam Ver.1.0.2 困难 99 轮挑战模式 99.41% 可验证数学求解器与强化学习开源项目**  
**Certifiable 99.41% AI & Mathematical Solver for *PUKEY GODDESS SHOT TRICK* (Steam Ver.1.0.2 Hard 99-Round Challenge Mode)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Language](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E4%B8%AD%E6%96%87%20%7C%20English-green.svg)](#english-version)
[![Player Runtime](https://img.shields.io/badge/%E7%8E%A9%E5%AE%B6%E7%AB%AF-%E7%BA%AF%20CPU%20%E5%85%8D%E6%98%BE%E5%8D%A1-orange.svg)](#一玩家快速上手纯-cpu-免显卡)
[![Release v4.5.0](https://img.shields.io/badge/Release-v4.5.0-ff2a78.svg)](https://github.com/binglingBalen/AlphaPukey/releases/tag/v4.5.0)

- **作者 / Authors**：**冰凌Balen**、**Neon Astra**
- **快速跳转 / Quick Jump**：[中文主页（当前）](#核心亮点) · **[English Version](#english-version)** · [十一章中文学术专论](paper/certifiable-decision-optimization-zh.md) · [可分享 Word 专论终极版](paper/不完全信息与有限计算预算下的可验证决策优化_终极版.docx) · [English Whitepaper](paper/certifiable-decision-optimization-en.md) · [五维定理-源码溯源表](paper/theorem-to-code-map.md) · [训练配方](docs/training-recipe.md) · [更新日志](CHANGELOG.md)

---

## 核心亮点

- **单套可执行方案历史首次突破 99%——512 局盲测达成 `99.41%`（509 胜 / 仅 3 负）**：在 **Steam Ver.1.0.2 精确规则**固定未见种子（`20000–20511`）上，仅 **5.89 MB** 轻量学生行动者搭配全 Ver.1.0.2 三模型 V4.5 完整数学求解器轰出 **`99.41%`（`509 / 512`）通关率**、**`86.13%`（`441 / 512`）一命零死亡率**与 **`98.44 关` 平均进度**，**第 5–99 关连续整整 95 关实现 `509 / 509`（`100.00%`）零阵亡**，过量猝死与冷静自毁双归零（较 V4.3 基线 10 负直接将失败率狂砍 **70%**，并将基线输掉的全部 10 局 `10/10` 彻底救活！）。
- **单模型 V4.5 求解器（实机 Mod 同款内核）刷新单核纪录 `98.24%` 并无损提速 `3.05×`**：单颗冠军模型配合 V4.5 求解器在 512 局盲测取得 **`98.24%`（`503 / 512`）通关率**与 **`86.13%` 零死亡率**，**第 10–99 关连续 90 关 100.00% 零阵亡**；通过搜索树内部 DAG 无损去重 + 同型卡槽张量复用 + 稀疏零块跳过 + AVX2/FMA，搜索速度实测无损提速 **`3.05×`**。
- **纯神经网络（零搜索）2,000 局盲测狂飙至 `95.85%` / `80.60%` 零死**：不挂载任何搜索树，仅凭单次神经网络前向推理即取得 **`95.85%`（`1,917 / 2,000`）通关率**与 **`80.60%`（`1,612 / 2,000`）零死亡率**（较上游开源初版 `v9-student` 狂涨 **`+5.90%` 通关 / `+12.00%` 零死**，第 10–99 关存活率达 **`99.79%`**）。
- **百万级超轻量、纯 CPU 不挑显卡**：轻量学生模型仅 **154 万参数（`5.89 MB`）**，教师冠军模型仅 **586 万参数（`22.34 MB`）**。玩家端公平游玩悬浮窗 Mod 完全在纯 CPU 上毫秒级运行，**无需安装 Python，不依赖任何独立显卡（N 卡、A 卡、I 卡及轻薄核显本均可直接流畅运行）**。
- **全平台开源训练与评测 + 11 章学术专论**：Python 端自动选择设备（**NVIDIA CUDA > Intel Arc XPU > CPU**）；同步开源学术专论《[不完全信息与有限计算预算下的可验证决策优化](paper/certifiable-decision-optimization-zh.md)》（含精排版 [Word 终极版](paper/不完全信息与有限计算预算下的可验证决策优化_终极版.docx)、[五维溯源总表](paper/theorem-to-code-map.md) 与 16 份脱敏逐局盲测 JSON）。

---

## 盲测成绩总览（统一自 V3 基座起算，未见种子 `20000` 起）

| 演进里程碑 | 测试模式（盲测局数） | 通关率 | 一命零死亡率 | 平均推进关数 | 后期零死亡连胜区间 |
| --- | --- | :---: | :---: | :---: | :---: |
| 上游开源参考（`pukey-ai v9-student`） | 纯策略（2,000 局） | 89.95% | 68.60% | 89.72 关 | — |
| **V3 基座**（398 维起点里程碑） | 纯策略（2,000 局） | 90.70% | 63.30% | — | — |
| **V4 1.8 亿步教师底座**（408 维新架构） | 纯策略（2,000 局） | 91.75% | 75.10% | — | — |
| **V4.3 48 轮冠军纯策略（Ver.1.0.2 基线）** | 纯策略（2,000 局） | 94.95% | 79.55% | 94.32 关 | — |
| **V4.5 Ver.1.0.2 轻量学生（5.89 MB）** | 纯策略（2,000 局） | 94.30% | 77.80% | 93.74 关 | — |
| **V4.5 Ver.1.0.2 冠军纯策略** | **纯策略（2,000 局）** | **95.85%（1,917/2,000）** | **80.60%** | **95.16 关** | 第 15–55 / 98–99 关全胜 |
| 上游开源参考（`pukey-ai v9-student`） | 搜索（64 局） | 96.88%（62/64） | 79.69% | 96.00 关 | — |
| **V4.2 冠军基线**（256 宽学生） | V4.2 搜索（512 局） | 96.48%（494/512） | 80.66% | 95.71 关 | 第 15–99 关（85 关） |
| **V4.3 单核深度搜索（Ver.1.0.2 基线）** | 单核 V4.3（512 局） | 98.05%（502/512） | 86.72% | 97.15 关 | 第 10–99 关（90 关） |
| **V4.5 单模型数学求解器（实机 Mod 同款）** | **单核 V4.5（512 局）** | **98.24%（503/512）** | **86.13%** | **97.32 关** | 第 10–99 关（90 关） |
| **V4.5 三模型完整求解器（冠军行动者）** | **三核 V4.5（512 局）** | **99.02%（507/512）** | **86.13%** | **98.06 关** | 第 6–99 关（94 关） |
| **V4.5 三模型完整求解器（5.89 MB 学生行动者）** | **三核 V4.5（512 局）** | **99.41%（509/512）** | **86.13%** | **98.44 关** | **第 5–99 关（连续 95 关！）** |

> 注：以上 `98.24%`、`99.02%`、`99.41%` 均为**单套独立可执行方案在 512 局未见种子上的真实成绩**（三套 V4.5 方案的事后并集覆盖率为 `512 / 512 = 100.00%`，证实 512 局盲测中无任何物理死局）。

---

## 仓库目录结构

```text
AlphaPukey/
├── paper/           # 11 章学术专论（中/英双语 + 精排版 Word 终极版）+ 五维定理-源码溯源总表
├── rust/
│   ├── crates/      # 矩阵加速、Steam Ver.1.0.2 精确模拟器、V4.5 数学求解引擎、纯 CPU 玩家端助手
│   ├── pvi_bridge/  # 高速 Rust-Python 桥接与多估值显卡微批聚合器
│   ├── bridge/      # 并行近端策略优化采集桥接
│   └── data/        # 纯数学数值规则表（JSON，不含任何游戏商业素材）
├── mods/ue4ss/      # 公平游玩 RE-UE4SS 悬浮窗加载脚本
├── python/          # 跨显卡（CUDA/XPU/CPU）训练、V4.5 评测、序贯检验与权重校验脚本
├── docs/            # 完整可复现训练与硬件配方
├── results/         # 16 份脱敏逐局盲测 JSON 证据包与一键复现命令
└── weights/         # 权重 SHA-256 校验清单（模型二进制由 GitHub Releases 分发）
```

---

## 一、玩家快速上手（纯 CPU 免显卡）

1. 前往 **[GitHub Releases (v4.5.0)](https://github.com/binglingBalen/AlphaPukey/releases/tag/v4.5.0)** 下载纯 CPU 玩家整合包 **`AlphaPukey-Helper-V45-windows-cpu.zip`**（已内置最新 Steam Ver.1.0.2 V4.5 求解器内核 `pukey_helper.dll`、22.34 MB 冠军权重 `alphapukey_v45_r3_champion512.pukey`、5.89 MB 轻量学生权重 `alphapukey_v45_student256.pukey` 与 RE-UE4SS 脚本）。
2. （可选）运行 `python python/verify_checksums.py` 核对权重文件 SHA-256 哈希值。
3. 将 `ue4ss/PukeyHelper` 解压至游戏目录 `PUKEY_GODDESS_SHOT_TRICK/Binaries/Win64/ue4ss/Mods/`，确认 `pukey_helper.dll` 位于 `PukeyHelper/Scripts/`，把选用的 `.pukey` 权重改名为 `model.pukey` 放入 `PukeyHelper/` 根目录。
4. 启动游戏即可在悬浮窗查看实时胜率估算与最优出招建议（按 `F8` 开关悬浮窗）——全程严格恪守公平游玩边界，仅读取公开可见牌面与贝叶斯概率推演，绝不偷看暗杯或修改内存。

## 二、开发者与研究者复现

```bash
pip install -r requirements.txt
cd rust && cargo test --workspace --release && cd ..
python python/v4_verify.py
```

完整一键复现 `95.85%` / `98.24%` / `99.41%` 盲测命令见 [results/seeds.md](results/seeds.md)，训练配方见 [docs/training-recipe.md](docs/training-recipe.md)。

---

## 开源协议、致谢与引用

- 本仓库自研代码、学术专论、盲测证据与模型权重采用 **[MIT 协议](LICENSE)** 开源，作者为 **冰凌Balen、Neon Astra**。
- 详细版权边界声明（零包含游戏本体二进制/美术/音频素材）与对上游基座 **[AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai)**（MIT OR Apache-2.0）的完整致谢见 **[NOTICE.md](NOTICE.md)**。
- 学术引用格式见 **[CITATION.cff](CITATION.cff)**。

---
---

<a id="english-version"></a>

# English Version — AlphaPukey

**Certifiable 99.41% AI & Mathematical Solver for *PUKEY GODDESS SHOT TRICK* (Steam Ver.1.0.2 Hard 99-Round Challenge Mode)**

**Authors**: 冰凌Balen, Neon Astra · **License**: [MIT](LICENSE) · **[English Whitepaper](paper/certifiable-decision-optimization-en.md)** · **[Theorem-to-Code Audit Map](paper/theorem-to-code-map.md)** · **[Downloads (v4.5.0)](https://github.com/binglingBalen/AlphaPukey/releases/tag/v4.5.0)**

## Highlights (v4.5.0 — Exact Steam Ver.1.0.2 Rules)

- **99.41% (509 / 512) Single Executable Policy-Solver Clear Rate — First to Break 99%!** On exact Steam Ver.1.0.2 rules (`seed = 20000..20511`, zero hindsight), our 5.89 MB lightweight Student-256 actor paired with the all-Ver.1.0.2 3-Critic V4.5 full solver achieves **99.41% clear (509 wins / only 3 losses)**, **86.13% zero-death**, **98.44 mean round**, **100.00% (509 / 509) retention across Rounds 5–99 (95 consecutive rounds, zero deaths!)**, and **zero** overkill/cool-off deaths — cutting failure rate by **70%** vs the V4.3 baseline (and rescuing 10/10 of V4.3's losses).
- **98.24% (503 / 512) Single-Model V4.5 Solver with `3.05×` Bit-Exact Lossless Speedup**: Runs the same engine shipped inside our pure-CPU Steam Mod — **100.00% (503 / 503) retention across Rounds 10–99**, powered by exact FamRule multi-reroll Bellman DP, early BoardReroll guard, R1–R9 crisis Turn-4 intra-round settlement, tree-internal lossless DAG frontier deduplication, identical slot token reuse, sparse zero-chunk skipping, and AVX2+FMA.
- **95.85% (1,917 / 2,000) Pure-Policy Clear Rate & 80.60% Zero-Death (Zero Search!)**: **+5.90% clear & +12.00% zero-death** over upstream `v9-student`, with **99.79% survival across Rounds 10–99** and zero search overhead.
- **Ultra-Compact & Pure-CPU Ready**: Only **1.54M** (`5.89 MB`) to **5.86M** (`22.34 MB`) parameters. The in-game Fair-Play advisor runs purely on CPU with **zero GPU/Python/CUDA requirements** (works on NVIDIA, AMD, Intel, and integrated laptops).
- **Audited Mathematical Foundation**: Includes our 11-chapter monograph *Certifiable Decision Optimization under Partial Information and Limited Computational Budgets* (`paper/`), 5-column [Theorem-to-Code Audit Map](paper/theorem-to-code-map.md), and 16 sanitized per-seed blind JSON logs under `results/`.

## Held-Out Blind Benchmarks (`seed = 20000+`, tracked from V3 Base)

| Version / Model | Mode (Unseen Episodes) | Clear Rate | Zero-Death | Mean Round | Zero-Death Streak |
| --- | --- | :---: | :---: | :---: | :---: |
| Upstream `pukey-ai v9-student` *(ref)* | Policy (2,000) | 89.95% | 68.60% | 89.72 | — |
| **V3 Base** *(398-dim milestone)* | Policy (2,000) | 90.70% | 63.30% | — | — |
| **V4 180M Teacher** *(408-dim `PUKEYWT2`)* | Policy (2,000) | 91.75% | 75.10% | — | — |
| **V4.3 R3 Champion** *(Ver.1.0.2 baseline)* | Policy (2,000) | 94.95% | 79.55% | 94.32 | — |
| **V4.5 Ver.1.0.2 Student-256** *(5.89 MB)* | Policy (2,000) | 94.30% | 77.80% | 93.74 | — |
| **V4.5 Ver.1.0.2 Champion-512** | **Policy (2,000)** | **95.85% (1,917/2,000)** | **80.60%** | **95.16** | R15–55 & R98–99 (100%) |
| Upstream `pukey-ai v9-student` *(ref)* | Search (64) | 96.88% (62/64) | 79.69% | 96.00 | — |
| **V4.2 Champion Baseline** (`student_256`) | V4.2 Search (512) | 96.48% (494/512) | 80.66% | 95.71 | R15–99 (85 rounds) |
| **V4.3 Single Deep** *(Ver.1.0.2 baseline)* | V4.3 Single (512) | 98.05% (502/512) | 86.72% | 97.15 | R10–99 (90 rounds) |
| **V4.5 Single Solver** *(same as live Mod)* | **V4.5 Single (512)** | **98.24% (503/512)** | **86.13%** | **97.32** | R10–99 (90 rounds) |
| **V4.5 Full Trio (Champion Actor)** | **V4.5 Trio (512)** | **99.02% (507/512)** | **86.13%** | **98.06** | R6–99 (94 rounds) |
| **V4.5 Full Trio (5.89 MB Student Actor)** | **V4.5 Trio (512)** | **99.41% (509/512)** | **86.13%** | **98.44** | **R5–99 (95 rounds!)** |

## Quick Start for Players (Pure CPU)

1. Download **`AlphaPukey-Helper-V45-windows-cpu.zip`** from **[GitHub Releases (v4.5.0)](https://github.com/binglingBalen/AlphaPukey/releases/tag/v4.5.0)** — bundles the pure-CPU Ver.1.0.2 V4.5 `pukey_helper.dll`, the `95.85%` champion weight (`alphapukey_v45_r3_champion512.pukey`), the `5.89 MB` lightweight student weight (`alphapukey_v45_student256.pukey`), and RE-UE4SS Fair-Play scripts.
2. Copy `ue4ss/PukeyHelper` into your game's `Binaries/Win64/ue4ss/Mods/`, put `pukey_helper.dll` into `PukeyHelper/Scripts/`, and place your chosen `.pukey` file as `PukeyHelper/model.pukey`.
3. Launch the game (press `F8` to toggle the overlay). Strictly Fair-Play: reads only publicly visible state, never inspects hidden drinks or RNG memory.

## Quick Start for Researchers & Developers

```bash
pip install -r requirements.txt
cd rust && cargo test --workspace --release && cd ..
python python/v4_verify.py
```

See [results/seeds.md](results/seeds.md) for blind benchmark reproduction, [docs/training-recipe.md](docs/training-recipe.md) for full training instructions, **[NOTICE.md](NOTICE.md)** for third-party attribution to **[AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai)** (MIT OR Apache-2.0), and **[CITATION.cff](CITATION.cff)** for citation metadata.
