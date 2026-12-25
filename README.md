# AlphaPukey

**《酒鬼女神的酒诡》（*PUKEY GODDESS SHOT TRICK*）Ver.1.0.2 困难 99 轮挑战模式 98.05% 可验证数学求解器与强化学习开源项目**  
**Certifiable 98%+ AI & Mathematical Solver for *PUKEY GODDESS SHOT TRICK* (Ver.1.0.2 Hard 99-Round Challenge Mode)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Language](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E4%B8%AD%E6%96%87%20%7C%20English-green.svg)](#english-version)
[![Player Runtime](https://img.shields.io/badge/%E7%8E%A9%E5%AE%B6%E7%AB%AF-%E7%BA%AF%20CPU%20%E5%85%8D%E6%98%BE%E5%8D%A1-orange.svg)](#一玩家快速上手纯-cpu-免显卡)
[![Release v4.3.0](https://img.shields.io/badge/Release-v4.3.0-blue.svg)](https://github.com/binglingBalen/AlphaPukey/releases/tag/v4.3.0)

- **作者 / Authors**：**冰凌Balen**、**Neon Astra**
- **快速跳转 / Quick Jump**：[中文主页（当前）](#核心亮点) · **[English Version](#english-version)** · [十一章中文学术专论](paper/certifiable-decision-optimization-zh.md) · [可分享 Word 专论终极版](paper/不完全信息与有限计算预算下的可验证决策优化_终极版.docx) · [English Whitepaper](paper/certifiable-decision-optimization-en.md) · [五维定理-源码溯源表](paper/theorem-to-code-map.md) · [训练配方](docs/training-recipe.md) · [更新日志](CHANGELOG.md)

---

## 核心亮点

- **单模型 512 局严格盲测达成 `98.05%` 通关 + `85.74%` 零死率**：在 Ver.1.0.2 困难 99 轮挑战模式固定未见种子（`20000–20511`）上，经过 48 轮超级老师迭代的 **V4.3 第 48 轮单模型冠军**取得 **`98.05%`（`502 / 512`）通关率**与 **`85.74%`（`439 / 512`）零死率**，**第 10–99 轮连续整整 90 关实现 `502 / 502`（`100.00%`）零阵亡**，过量猝死与冷静自爆双归零；与轻量学生版三路集成的两路联合通关率更达 **`511 / 512`（`99.80%`，仅 1 局共同败局）**。
- **纯神经网络（零搜索）2,000 局盲测突破 `94.90%` / `80.45%` 零死**：不挂载任何搜索树，仅凭单次神经网络前向推理即取得 **`94.90%`（`1,898 / 2,000`）通关率**与 **`80.45%`（`1,609 / 2,000`）零死率**（较上游开源最强 `v9-student` 狂涨 **`+4.95%` 通关 / `+11.85%` 零死**，纯网失败率近乎腰斩，2,000 局仅 1 次过量猝死、0 次冷静自爆），512 局卡关抢救率峰值高达 **`96.68%`**。
- **百万级超轻量、纯 CPU 不挑显卡**：轻量学生模型仅 **154 万参数（`5.89 MB`）**，教师冠军模型仅 **586 万参数（`22.34 MB`）**。玩家端公平游玩悬浮窗 Mod 完全在纯 CPU 上毫秒级运行，**无需安装 Python，不依赖任何独立显卡（N 卡、A 卡、I 卡及轻薄核显本均可直接流畅运行）**。
- **全平台开源训练与评测**：Python 端自动选择设备（优先 **NVIDIA CUDA**，其次 **Intel Arc XPU**，兜底 **纯 CPU**），开箱即复现。
- **经独立审计的 11 章数学理论专论**：沉淀 5 大轮经独立审计席逐项复验的数学定理、反例与边界条件，整理为学术专论《[不完全信息与有限计算预算下的可验证决策优化](paper/certifiable-decision-optimization-zh.md)》（同时附精排版 [Word 终极版](paper/不完全信息与有限计算预算下的可验证决策优化_终极版.docx)、[五维溯源总表](paper/theorem-to-code-map.md) 与 11 份脱敏逐局盲测 JSON）。

---

## 盲测成绩总览（统一自 V3 基座起算，未见种子 `20000` 起）

| 演进里程碑 | 测试模式（盲测局数） | 通关率 | 零死率 | 平均存活轮数 | 第 15–99 轮留存率 | 512 局卡关抢救率 |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| 上游开源参考（`pukey-ai v9-student`） | 纯策略（2,000 局） | 89.95% | 68.60% | 89.72 轮 | — | 85.35% |
| **V3 基座**（398 维起点里程碑） | 纯策略（2,000 局） | 90.70% | 63.30% | — | — | — |
| **V4 1.8 亿步教师底座**（408 维新架构） | 纯策略（2,000 局） | 91.75% | 75.10% | — | — | — |
| **V4 高保真蒸馏学生**（154 万参数，5.89 MB） | 纯策略（2,000 局） | 91.70% | 76.00% | — | — | — |
| **V4.2 熵修复第 1 大轮（第 16 轮）** | 纯策略（2,000 局） | 92.30% | 76.15% | 91.93 轮 | 99.62% | 94.53% |
| **V4.3 超级老师第 2 大轮（第 32 轮）** | 纯策略（2,000 局） | 93.70% | 79.25% | 93.10 轮 | 99.95% | 96.48% |
| **V4.3 超级老师第 3 大轮终极版（第 48 轮）** | **纯策略（2,000 局）** | **94.90%（1,898/2,000）** | **80.45%** | **94.19 轮** | **99.95%** | **96.68%** |
| 上游开源参考（`pukey-ai v9-student`） | 搜索（64 局） | 96.88%（62/64） | 79.69% | 96.00 轮 | — | — |
| **V3 数学求解器** | 搜索（256 局） | 95.70%（245/256） | 74.61% | — | — | — |
| **V4.2 冠军基线**（256 宽学生） | V4.2 搜索（512 局） | 96.48%（494/512） | 80.66% | 95.71 轮 | **100.00%** | — |
| **V4.3 消融 A**（仅早期深度搜索） | V4.3 搜索（512 局） | 96.88%（496/512） | 82.42% | 96.13 轮 | 99.80% | — |
| **V4.3 消融 B**（仅三路异构保守集成） | V4.3 搜索（512 局） | 97.07%（497/512） | 78.52% | 96.42 轮 | 99.60% | — |
| **V4.3 完整版（消融 C，学生底座）** | 完整版 V4.3（512 局） | **98.05%（502/512）** | 79.69% | 97.15 轮 | **100.00%** | — |
| **V4.3 完整版（消融 D，第 16 轮底座）** | 完整版 V4.3（512 局） | 97.66%（500/512） | 79.69% | **97.30 轮** | 99.40%（98.24% 抵末关） | — |
| **V4.3 第 48 轮终极冠军（单模型！）** | **单核深度 V4.3（512 局）** | **98.05%（502/512）** | **85.74%（439/512）** | 97.15 轮 | **100.00%（第 10–99 轮全胜！）** | — |

---

## 仓库目录结构

```text
AlphaPukey/
├── paper/           # 11 章学术专论（中/英双语 + 精排版 Word 终极版）+ 五维定理-源码溯源总表
├── rust/
│   ├── crates/      # 矩阵加速、Ver.1.0.2 模拟器、V4.3 数学求解引擎、纯 CPU 玩家端助手
│   ├── pvi_bridge/  # 高速 Rust-Python 桥接与多估值显卡微批聚合器
│   ├── bridge/      # 并行近端策略优化采集桥接
│   └── data/        # 纯数学数值规则表（JSON，不含任何游戏商业素材）
├── mods/ue4ss/      # 公平游玩 RE-UE4SS 悬浮窗加载脚本
├── python/          # 跨显卡（CUDA/XPU/CPU）训练、V4.3 评测、序贯检验与权重校验脚本
├── docs/            # 完整可复现训练与硬件配方
├── results/         # 11 份脱敏逐局盲测 JSON 证据包与一键复现命令
└── weights/         # 权重 SHA-256 校验清单（模型二进制由 GitHub Releases 分发）
```

---

## 一、玩家快速上手（纯 CPU 免显卡）

1. 前往 **[GitHub Releases (v4.3.0)](https://github.com/binglingBalen/AlphaPukey/releases/tag/v4.3.0)** 下载纯 CPU 玩家整合包 **`AlphaPukey-Helper-V43-windows-cpu.zip`**（`26.9 MB`，已内置最新清爽版 `pukey_helper.dll`、第 48 轮冠军权重 `alphapukey_v43_r3_champion512.pukey`、轻量学生权重 `alphapukey_v4_student256.pukey` 与 RE-UE4SS 脚本）。
2. （可选）运行 `python python/verify_checksums.py` 核对权重文件 SHA-256 哈希值。
3. 将 `ue4ss/PukeyHelper` 解压至游戏目录 `Binaries/Win64/ue4ss/Mods/`，把 `pukey_helper.dll` 放入 `PukeyHelper/Scripts/`，把选用的 `.pukey` 权重改名为 `model.pukey` 放入 `PukeyHelper/` 根目录。
4. 启动游戏即可在悬浮窗查看实时胜率估算与最优出招建议（按 `F8` 开关悬浮窗）——全程严格恪守公平游玩边界，仅读取公开可见牌面与贝叶斯概率推演，绝不偷看暗杯或修改内存。

## 二、开发者与研究者复现

```bash
pip install -r requirements.txt
cd rust && cargo test --workspace && cd ..
python python/v4_verify.py
```

完整一键复现 512 / 2,000 局盲测命令见 [results/seeds.md](results/seeds.md)，三阶段训练配方见 [docs/training-recipe.md](docs/training-recipe.md)。

---

## 开源协议、致谢与引用

- 本仓库自研代码、学术专论、盲测证据与模型权重采用 **[MIT 协议](LICENSE)** 开源，作者为 **冰凌Balen、Neon Astra**。
- 详细版权边界声明（零包含游戏本体二进制/美术/音频素材）与对上游基座 **[AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai)**（MIT OR Apache-2.0）的完整致谢见 **[NOTICE.md](NOTICE.md)**。
- 学术引用格式见 **[CITATION.cff](CITATION.cff)**。

---
---

<a id="english-version"></a>

# English Version — AlphaPukey

**Certifiable 98%+ AI & Mathematical Solver for *PUKEY GODDESS SHOT TRICK* (Ver.1.0.2 Hard 99-Round Challenge Mode)**

**Authors**: 冰凌Balen, Neon Astra · **License**: [MIT](LICENSE) · **[English Whitepaper](paper/certifiable-decision-optimization-en.md)** · **[Theorem-to-Code Audit Map](paper/theorem-to-code-map.md)** · **[Downloads (v4.3.0)](https://github.com/binglingBalen/AlphaPukey/releases/tag/v4.3.0)**

## Highlights

- **98.05% (502 / 512) Single-Model Held-Out Clear Rate & 85.74% (439 / 512) Zero-Death Rate** on Ver.1.0.2 Hard 99-Round Challenge Mode (`seed = 20000..20511`), with **100.00% (502 / 502) retention across Rounds 10–99 (90 consecutive rounds, zero deaths!)** and **zero** overkill/cool-off deaths. (Union clear with our lightweight Student K=3 ensemble reaches **511 / 512 = 99.80%**, with only 1 shared failing seed: `20080`.)
- **94.90% (1,898 / 2,000) Pure-Policy Clear Rate & 80.45% (1,609 / 2,000) Zero-Death Rate** (zero search!) — **+4.95% clear & +11.85% zero-death** over upstream `v9-student` (cutting pure-policy failures nearly in half), up to **96.68%** on the 512-state Cliff Rescue benchmark, and only `1` overkill / `0` cool-off across 2,000 unseen episodes.
- **Ultra-Compact & Pure-CPU Ready**: Only **1.54M** (`STUDENT_256`, 5.89 MB) to **5.86M** (`TEACHER_512`, 22.34 MB) parameters. The in-game Fair-Play advisor runs purely on CPU with **zero GPU/Python/CUDA requirements** (works on NVIDIA, AMD, Intel, and integrated laptops).
- **Cross-Platform Training**: Training & batched evaluation auto-select **NVIDIA CUDA > Intel Arc XPU > CPU** (`--device auto`).
- **Audited Mathematical Foundation**: Includes our 11-chapter monograph *Certifiable Decision Optimization under Partial Information and Limited Computational Budgets* (`paper/`), 5-column [Theorem-to-Code Audit Map](paper/theorem-to-code-map.md), and 11 sanitized per-seed blind JSON logs under `results/`.

## Held-Out Blind Benchmarks (`seed = 20000+`, tracked from V3 Base)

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

## Quick Start for Players (Pure CPU)

1. Download **`AlphaPukey-Helper-V43-windows-cpu.zip`** (26.9 MB) from **[GitHub Releases (v4.3.0)](https://github.com/binglingBalen/AlphaPukey/releases/tag/v4.3.0)** — bundles the pure-CPU `pukey_helper.dll`, the 48-iter champion weight (`alphapukey_v43_r3_champion512.pukey`), the 5.89 MB lightweight student weight, and RE-UE4SS Fair-Play scripts.
2. Copy `ue4ss/PukeyHelper` into your game's `Binaries/Win64/ue4ss/Mods/`, put `pukey_helper.dll` into `PukeyHelper/Scripts/`, and place your chosen `.pukey` file as `PukeyHelper/model.pukey`.
3. Launch the game (press `F8` to toggle the overlay). Strictly Fair-Play: reads only publicly visible state, never inspects hidden drinks or RNG memory.

## Quick Start for Researchers & Developers

```bash
pip install -r requirements.txt
cd rust && cargo test --workspace && cd ..
python python/v4_verify.py
```

See [results/seeds.md](results/seeds.md) for blind benchmark reproduction, [docs/training-recipe.md](docs/training-recipe.md) for full training instructions, **[NOTICE.md](NOTICE.md)** for third-party attribution to **[AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai)** (MIT OR Apache-2.0), and **[CITATION.cff](CITATION.cff)** for citation metadata.
