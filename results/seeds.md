# 盲测种子协议与一键复现指南 / Held-Out Evaluation Seeds & Reproduction

所有公开成绩均严格使用与训练完全隔离的未见测试种子（Ver.1.0.2 困难 99 轮挑战模式）：

| 评测套件 | 起始种子 | 连续局数 | 种子范围 | 对应结果文件 |
| --- | :---: | :---: | :---: | --- |
| 纯策略大样本盲测 | `20000` | `2,000` | `20000..21999` | `results/v42_pvi16_policy_2000.json` |
| V4.2 / V4.3 搜索消融盲测 | `20000` | `512` | `20000..20511` | `results/v42_champion_search_512.json`、`results/v43_ablation_{a,b,c,d}_*.json` |
| 训练内开发验证（仅训练期） | `9200000` | `512` | `9200000..9200511` | 严格与 `20000+` 盲测集隔离 |

## 一键复现命令

```bash
# 1. 校验下载的权重文件 SHA-256
python python/verify_checksums.py

# 2. 复现 2,000 局纯策略盲测（纯 CPU 即可运行）
python python/v4_autopsy.py --pukey weights/teacher_v42_r1_iter16.pukey --episodes 2000 --seed 20000

# 3. 复现消融 A（V4.3 仅早期深度搜索，512 局，自动调用 CUDA / XPU / CPU）
python python/v4_autopsy.py \
  --pukey weights/student_v4_180m.pukey --pt weights/student_v4_180m.pt \
  --arch student --critic-mode stock --v43-deep --gpu-search --lp-cond-gamma \
  --c-cal 1.0 --b0-cal 0.01 --episodes 512 --seed 20000

# 4. 复现消融 C（完整版 V4.3：早期深展 + 三路异构保守集成，512 局 98.05%）
python python/v4_ensemble_search.py \
  --actor-pukey weights/student_v4_180m.pukey \
  --critic student:stock:weights/student_v4_180m.pt \
  --critic teacher:stock:weights/teacher_v4_180m_mcrefit.pt \
  --critic teacher:stock:weights/teacher_v42_r1_iter16.pt \
  --deep-early --lam-lp0 0.8 --lam-lp1 0.5 --lam-lp2 0.0 \
  --c-cal 1.0 --b0-cal 0.01 --r-min 0.05 --episodes 512 --seed 20000
```
