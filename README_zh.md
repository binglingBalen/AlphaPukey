# AlphaPukey

**《酒鬼女神的酒诡》（*PUKEY GODDESS SHOT TRICK*）Steam Ver.1.0.2 困难 99 轮挑战模式 99.41% 可验证数学求解器与强化学习开源项目**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![English README](https://img.shields.io/badge/Docs-English%20README-blue.svg)](README.md)
[![Release v4.5.0](https://img.shields.io/badge/Release-v4.5.0-ff2a78.svg)](https://github.com/binglingBalen/AlphaPukey/releases/tag/v4.5.0)
[![Player Runtime](https://img.shields.io/badge/%E7%8E%A9%E5%AE%B6%E7%AB%AF-%E7%BA%AF%20CPU%20%E5%BC%80%E7%AE%B1%E5%8D%B3%E7%94%A8-orange.svg)](#一玩家快速上手纯-cpu-免显卡)

- **作者**：冰凌Balen、Neon Astra
- **文档导航**：[双语主页](README.md) · [十一章中文学术专论](paper/certifiable-decision-optimization-zh.md) · [英文白皮书](paper/certifiable-decision-optimization-en.md) · [五维定理-源码溯源表](paper/theorem-to-code-map.md) · [训练与复现配方](docs/training-recipe.md) · [V3 起算更新日志](CHANGELOG.md)

---

## 核心亮点（V4.5.0 · Steam Ver.1.0.2 精确规则封板）

- **单套可执行方案历史首次突破 99%——512 局独立盲测达成 `99.41%`（509 胜 / 仅 3 负）**：在 Steam Ver.1.0.2 精确规则固定未见种子（`20000–20511`）上，仅 **5.89 MB** 轻量学生行动者搭配全 Ver.1.0.2 三模型 V4.5 完整数学求解器轰出 **`99.41%`（509 / 512）通关率**、**`86.13%` 一命零死亡率**与 **`98.44 关` 平均进度**，**第 5–99 关连续整整 95 关实现 `509 / 509（100.00%）` 零阵亡**，过量猝死与冷静自毁双归零（较 V4.3 基线 10 负直接将失败率狂砍 **70%**，且将基线输掉的全部 10 局 `10/10` 彻底救活！）。
- **单模型 V4.5 求解器（实机 Mod 同款内核）刷新单核纪录 `98.24%` 并无损提速 `3.05×`**：无需集成，单颗冠军模型配合 V4.5 求解器在 512 局盲测达成 **`98.24%`（503 / 512）通关率**与 **`86.13%` 零死亡率**，**第 10–99 关连续 90 关 100.00% 零阵亡**；依托搜索树内部 DAG 无损去重 + 同型卡槽复用 + 稀疏零块跳过 + AVX2/FMA，搜索速度实测无损提速 **`3.05×`**。
- **纯直觉神经网络（零搜索）2,000 局盲测狂飙至 `95.85%` / `80.60%` 零死**：不挂载任何搜索树，仅凭单次神经网络前向推理即斩获 **`95.85%`（1,917 / 2,000）通关率**与 **`80.60%`（1,612 / 2,000）零死亡率**（较上游开源初版 `v9-student` 暴涨 **`+5.90%` 通关 / `+12.00%` 零死**，第 10–99 关存活率达 **99.79%**）。
- **百万级超轻量、纯 CPU 不挑显卡**：轻量学生模型仅 **154 万参数（`5.89 MB`）**，冠军教师模型仅 **586 万参数（`22.34 MB`）**。玩家端公平游玩悬浮窗 Mod 完全在纯 CPU 上毫秒级运行，**无需安装 Python，不依赖任何独立显卡（N 卡、A 卡、I 卡及轻薄核显本均可直接流畅运行）**。
- **经独立审计的 11 章数学理论专论**：系统沉淀多轮经独立审计席验收的数学定理、反例与边界条件，整理为学术专论《[不完全信息与有限计算预算下的可验证决策优化](paper/certifiable-decision-optimization-zh.md)》，并附逐条可验证的 [五维溯源总表](paper/theorem-to-code-map.md) 与脱敏逐局盲测 JSON。

---

## 盲测成绩总览（统一自 V3 基座起算，未见种子 `20000` 起）

| 演进里程碑 | 测试模式（盲测局数） | 通关率 | 一命零死亡率 | 平均推进关数 | 后期零死亡连胜区间 |
| --- | --- | :---: | :---: | :---: | :---: |
| 上游开源参考（`pukey-ai v9-student`） | 纯策略（2,000 局） | 89.95% | 68.60% | 89.72 关 | — |
| **V3 基座**（398 维起点里程碑） | 纯策略（2,000 局） | 90.70% | 63.30% | — | — |
| **V4 1.8 亿步教师底座**（408 维新架构） | 纯策略（2,000 局） | 91.75% | 75.10% | — | — |
| **V4.3 48 轮冠军纯策略** | 纯策略（2,000 局） | 94.95% | 79.55% | 94.32 关 | — |
| **V4.5 Ver.1.0.2 轻量学生（5.89 MB）** | 纯策略（2,000 局） | 94.30% | 77.80% | 93.74 关 | — |
| **V4.5 Ver.1.0.2 冠军纯策略** | **纯策略（2,000 局）** | **95.85%（1,917/2,000）** | **80.60%** | **95.16 关** | 第 15–55 / 98–99 关全胜 |
| 上游开源参考（`pukey-ai v9-student`） | 搜索（64 局） | 96.88%（62/64） | 79.69% | 96.00 关 | — |
| **V4.2 冠军基线**（256 宽学生） | V4.2 搜索（512 局） | 96.48%（494/512） | 80.66% | 95.71 关 | 第 15–99 关（85 关） |
| **V4.3 单核深度搜索（Ver.1.0.2 基线）** | 单核 V4.3（512 局） | 98.05%（502/512） | 86.72% | 97.15 关 | 第 10–99 关（90 关） |
| **V4.5 单模型数学求解器（实机 Mod 同款）** | **单核 V4.5（512 局）** | **98.24%（503/512）** | **86.13%** | **97.32 关** | 第 10–99 关（90 关） |
| **V4.5 三模型完整求解器（冠军行动者）** | **三核 V4.5（512 局）** | **99.02%（507/512）** | **86.13%** | **98.06 关** | 第 6–99 关（94 关） |
| **V4.5 三模型完整求解器（5.89 MB 学生行动者）** | **三核 V4.5（512 局）** | **99.41%（509/512）** | **86.13%** | **98.44 关** | **第 5–99 关（连续 95 关！）** |

> 注：严格区分实测单套方案与事后并集——以上 `98.24%`、`99.02%`、`99.41%` 均为**单套独立可执行方案在 512 局未见种子上的真实成绩**（三套 V4.5 方案在 512 局上的事后并集为 `512 / 512 = 100.00%`，证实 512 局中不存在任何物理无解死局）。

---

## 一、玩家快速上手（纯 CPU 免显卡）

1. 前往 **[GitHub Releases (v4.5.0)](https://github.com/binglingBalen/AlphaPukey/releases/tag/v4.5.0)** 下载纯 CPU 玩家整合包 **`AlphaPukey-Helper-V45-windows-cpu.zip`**（已内置最新 Ver.1.0.2 V4.5 求解器内核 `pukey_helper.dll`、22.34 MB 冠军权重 `alphapukey_v45_r3_champion512.pukey`、5.89 MB 轻量学生权重 `alphapukey_v45_student256.pukey` 与 RE-UE4SS 脚本）。
2. （可选）运行 `python python/verify_checksums.py` 核对权重文件 SHA-256 哈希值。
3. 将 `ue4ss/PukeyHelper` 解压至 Steam 游戏目录 `PUKEY_GODDESS_SHOT_TRICK/Binaries/Win64/ue4ss/Mods/`，确认 `pukey_helper.dll` 位于 `PukeyHelper/Scripts/`，所选 `.pukey` 权重改名为 `model.pukey` 放在 `PukeyHelper/` 根目录。
4. 启动游戏即可在悬浮窗查看实时胜率估算与最优出招建议（按 `F8` 开关悬浮窗）——全程严格恪守公平游玩边界（仅使用公开可见牌面与贝叶斯概率推演，绝不读取暗杯或随机数内存）。

## 二、开发者与研究者复现

```bash
pip install -r requirements.txt
cd rust && cargo test --workspace --release && cd ..
python python/v4_verify.py
```

完整一键复现 `95.85%` / `98.24%` / `99.41%` 盲测命令见 [results/seeds.md](results/seeds.md)，训练与硬件配方见 [docs/training-recipe.md](docs/training-recipe.md)。

---

## 开源协议、致谢与引用

- 本仓库自研代码、学术专论、盲测证据与模型权重采用 **[MIT 协议](LICENSE)** 开源，作者为 **冰凌Balen、Neon Astra**。
- 详细版权边界声明与对上游基座 **[AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai)**（MIT OR Apache-2.0）的完整致谢见 **[NOTICE.md](NOTICE.md)**。
- 学术引用格式见 **[CITATION.cff](CITATION.cff)**。
