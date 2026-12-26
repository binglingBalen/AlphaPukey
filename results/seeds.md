# 盲测种子协议与一键复现指南 / Held-Out Evaluation Seeds & Reproduction

所有公开成绩均严格使用与训练完全隔离的未见测试种子（Steam Ver.1.0.2 精确规则困难 99 轮挑战模式）：

| 评测套件 | 起始种子 | 连续局数 | 种子范围 | 对应结果文件 |
| --- | :---: | :---: | :---: | --- |
| **V4.5 纯策略大样本盲测（95.85%）** | `20000` | `2,000` | `20000..21999` | `results/v45_ver102_r3_policy_2000_blind.json`、`results/v45_ver102_student256_policy_2000_blind.json` |
| **V4.5 单核与三核终极盲测（98.24% / 99.02% / 99.41%）** | `20000` | `512` | `20000..20511` | `results/v45_ver102_single_512_blind.json`、`results/v45_ver102_trio_champactor_512_blind.json`、`results/v45_ver102_trio_stuactor_512_blind.json` |
| V4.2 / V4.3 历史里程碑盲测 | `20000` | `512` / `2,000` | `20000+` | `results/v42_*.json`、`results/v43_*.json` |
| 训练内开发验证（仅训练期） | `9200000` | `512` | `9200000..9200511` | 严格与 `20000+` 盲测集隔离 |

## 一键复现命令（V4.5，Steam Ver.1.0.2 精确规则）

```bash
# 1. 校验下载的权重文件 SHA-256
python python/verify_checksums.py

# 2. 复现 2,000 局纯直觉神经网络盲测（95.85%，纯 CPU 即可运行）
python python/v4_autopsy.py --pukey weights/alphapukey_v45_r3_champion512.pukey --episodes 2000 --seed 20000

# 3. 复现 V4.5 单模型数学求解器（512 局 98.24%，自动调用 CUDA / XPU / CPU）
python python/v4_autopsy.py \
  --pukey weights/alphapukey_v45_r3_champion512.pukey --pt weights/alphapukey_v45_r3_champion512.pt \
  --arch teacher --critic-mode stock --v45 --gpu-search --lp-cond-gamma \
  --c-cal 1.0 --b0-cal 0.01 --episodes 512 --seed 20000

# 4. 复现 V4.5 三模型终极冠军（5.89 MB 轻量学生行动者 + 三核保守差分，512 局 99.41% / 509 胜仅 3 负！）
python python/v4_ensemble_search.py \
  --actor-pukey weights/alphapukey_v45_student256.pukey \
  --critic student:stock:weights/alphapukey_v45_student256.pt \
  --critic teacher:stock:weights/alphapukey_v45_r1_teacher512.pt \
  --critic teacher:stock:weights/alphapukey_v45_r3_champion512.pt \
  --deep-early --v45-full --lam-lp0 0.8 --lam-lp1 0.5 --lam-lp2 0.0 \
  --c-cal 1.0 --b0-cal 0.01 --r-min 0.05 --episodes 512 --seed 20000
```
