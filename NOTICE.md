# Notice & Third-Party Attribution

## 1. Scope of the MIT License

The [MIT License](LICENSE) covers the original work authored by **冰凌Balen** and **Neon Astra** in this repository, including:
- V4 / V4.2 / V4.3 training pipelines, cross-device GPU batching bridges, and evaluation tools;
- V4.3 mathematical search extensions (`THEORY15`–`THEORY19` audited theorems, deep early-round Turn-3 settlement search, shared-tree heterogeneous multi-critic pairwise-difference LCB ensemble, and 48-iteration drift-bounded PVI anchoring);
- Technical monograph (`paper/`), documentation (`docs/`), reproducible blind evaluation logs (`results/`), and released model weights (`.pukey` / `.pt`).

It does **not** cover the third-party materials listed below.

## 2. Game Intellectual Property & Non-Affiliation Disclaimer

- **PUKEY GODDESS SHOT TRICK** (*Drunken Goddess Reflux* / 《酒鬼女神的酒诡》) is the intellectual property of its respective developers and publisher.
- This project is an **unofficial, non-commercial research and open-source AI project** and is **not affiliated with, endorsed by, or sponsored by** the game's developers or publisher.
- This repository contains **zero game binaries, art assets, audio files, scripts, or decompiled game source code**. The JSON tables under `rust/data/` contain only abstract numeric rule parameters used by the standalone mathematical simulator. Using the optional in-game Fair-Play HUD overlay (`mods/ue4ss`) requires your own legally purchased copy of the game.

## 3. Upstream Open-Source Attribution

- The pure-Rust Challenge Mode simulator (`pukey-sim`), BLAS wrapper (`pukey-blas`), base LibTorch-free CPU inference/advisor engine (`pukey-engine`), and RE-UE4SS Fair-Play overlay scaffolding (`pukey-helper`, `mods/ue4ss`) are derived from and aligned with **[AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai)** (commit `3c5293d`, Ver.1.0.2 Hard Modifiers), dual-licensed under **MIT OR Apache-2.0**.
- All original upstream copyright notices and license terms remain intact and respected.
- **Fair-Play Guarantee**: The in-game advisor strictly tracks only publicly observable game state and performs analytical Bayesian belief updates over hidden drinks; it never reads hidden drink identities or future RNG state from game memory.
