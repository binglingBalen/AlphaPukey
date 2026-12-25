# 训练与复现配方 / Reproducible Training Recipe

本配方完整支持 **NVIDIA CUDA**、**Intel Arc XPU** 与 **纯 CPU**（默认 `--device auto` 自动选择最优设备）。

## 1. 环境与编译

```bash
# 1. 安装 Python 依赖（按显卡选择对应 PyTorch 源）
pip install -r requirements.txt

# 2. 编译纯 Rust 引擎、玩家端与 Python 桥接库
cd rust
cargo build --release --workspace
cargo test --workspace            # 应全部通过（103 项单测）
cd pvi_bridge && cargo build --release
cd ../bridge && cargo build --release
cd ../..

# 3. 运行全套合约与权重往返校验
python python/v4_verify.py
```

## 2. 三阶段训练流水线（V4 → V4.2 → V4.3）

### 阶段一：1.8 亿步大底座强化学习（`TEACHER_512`，586 万参数）
- 特征空间：`408` 维等变表征（7-Token Equivariant Attention + 4 专家软混合专家残差网络，`PUKEYWT2`）。
- 典型命令：
```bash
python python/v4_train_ppo.py \
  --arch teacher --device auto --bf16 --critic-mode stock --lp-cond-gamma \
  --total-steps 180000000 --out-dir runs/ppo_180m
```
- 单卡参考耗时：Intel Arc B580（12 GB）约 3.8 小时；NVIDIA RTX 4090 约 1.5–2 小时。

### 阶段二：冻结策略在策略蒙特卡洛估值重训 + 多大轮 V4.3 超级老师迭代
1. **估值校准重训**（显著提升单网搜索表现，256 局从 93.36% → 96.09%）：
```bash
python python/v4_critic_mcrefit.py \
  --ckpt runs/ppo_180m/latest.pt --out-dir runs/teacher_mcrefit --device auto
```
2. **第 1 大轮熵修复迭代（16 轮）**：关键超参 `--r-min 0.45 --b0-cal 0.45 --kl-anchor 0.15 --policy-episodes 900 --anchor-episodes 32`（每轮 900 局采集将 Windows 虚拟提交内存稳控在 ~10 GB 以内）。
3. **第 2、3 大轮 V4.3 超级老师迭代（第 17–48 轮）**：
```bash
python python/v4_train_pvi.py \
  --arch teacher --device auto --bf16 --critic-mode stock --lp-cond-gamma \
  --resume weights/teacher_v42_r1_iter16.pt \
  --search-mode v43 --gpu-search \
  --teacher-critic student:stock:weights/student_v4_180m.pt \
  --teacher-critic teacher:stock:weights/teacher_v4_180m_mcrefit.pt \
  --ens-lam-lp0 0.8 --ens-lam-lp1 0.5 --ens-lam-lp2 0.0 \
  --kl-anchor 0.12 --kl-base-anchor 0.20 --kl-base-ckpt weights/teacher_v4_180m_mcrefit.pt \
  --target-sharpen 1.10 --r-min 0.45 --b0-cal 0.20 --c-cal 1.0 \
  --policy-episodes 900 --anchor-episodes 32 --iters 16 --lr 3e-5 \
  --out-dir runs/pvi_v43_r2
```

### 阶段三：256 宽轻量学生高保真蒸馏（154 万参数，5.89 MB）
```bash
python python/v4_distill_student.py \
  --teacher-pukey weights/teacher_v4_180m_mcrefit.pukey \
  --teacher-pt weights/teacher_v4_180m_mcrefit.pt \
  --device auto --rounds 12 --out-dir runs/student_256
```

## 3. 显存与内存安全提示
- 显卡搜索与评估统一强制 **32 位浮点（FP32）**（避免 BF16 在通关概率头引起 3%–6% 漂移），仅训练期 Critic/PPO 前向使用 BF16 混合精度。
- 32 GB 物理内存 Windows 环境下，PVI 阶段推荐 `--policy-episodes 900` 与 `--critic-batch-size 8192`（CPU 流式送入显存），可稳定运行完整 48 轮无内存溢出。
