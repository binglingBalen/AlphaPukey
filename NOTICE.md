# 版权声明与第三方致谢 / Notice & Third-Party Attribution

## 一、MIT 开源协议适用范围 / Scope of the MIT License

本仓库的 [MIT 协议](LICENSE) 适用于 **冰凌Balen** 与 **Neon Astra** 原创研发的全部成果，包括：
- V4 / V4.2 / V4.3 训练流水线、跨显卡（CUDA / XPU / CPU）批处理桥接与评测工具；
- V4.3 数学求解扩展（`THEORY15`–`THEORY19` 审计定理、早期三回合深度结算搜索、共享树异构多估值成对差值保守集成，以及 48 轮长程防漂移锚定）；
- 十一章学术专论（`paper/`）、技术文档（`docs/`）、脱敏盲测日志（`results/`）与公开发布的神经网络权重（`.pukey` / `.pt`）。

The [MIT License](LICENSE) covers the original work authored by **冰凌Balen** and **Neon Astra** in this repository (training pipelines, cross-device GPU batching bridges, V4.3 mathematical solver extensions, 11-chapter monograph, blind evaluation logs, and released weights). It does **not** cover the third-party materials listed below.

---

## 二、游戏版权与非官方声明 / Game IP & Non-Affiliation Disclaimer

- **《酒鬼女神的酒诡》**（*PUKEY GODDESS SHOT TRICK*）的著作权与商标归其原开发商与发行商所有。
- 本项目为**非官方、非商业性质的开源人工智能与数学优化研究项目**，与游戏开发商或发行商无任何隶属、授权或赞助关系。
- 本仓库**零包含任何游戏本体二进制文件、美术素材、音频文件、原版脚本或反编译源码**。`rust/data/` 中的 JSON 表仅为独立数学模拟器使用的抽象数值规则参数。使用可选的游戏内公平游玩悬浮窗（`mods/ue4ss`）需拥有您自行合法购买的正版游戏本体。

*PUKEY GODDESS SHOT TRICK* is the intellectual property of its respective developers and publisher. This is an **unofficial, non-commercial open-source AI research project** containing **zero game binaries, art assets, audio files, or decompiled game code**.

---

## 三、上游开源项目致谢 / Upstream Open-Source Attribution

- 纯 Rust 挑战模式模拟器（`pukey-sim`）、BLAS 封装（`pukey-blas`）、基础无 LibTorch 纯 CPU 推理引擎（`pukey-engine`）及 RE-UE4SS 公平游玩悬浮窗脚手架（`pukey-helper`、`mods/ue4ss`）衍生并对齐自 **[AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai)**（提交 `3c5293d`，Ver.1.0.2 困难词条，**MIT OR Apache-2.0** 双协议）。
- 原上游项目的全部版权声明与协议条款均完整保留并严格尊重。
- **公平游玩保证 / Fair-Play Guarantee**：游戏内悬浮窗军师严格仅追踪玩家公开可见状态并执行解析贝叶斯后验推演，绝不读取洗牌后暗杯或未来随机数内存。
