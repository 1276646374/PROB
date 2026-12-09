# FDR / GO-LSD 对照结果（阶段 4）

协议：M-OWOD t1，`owod_all_task_test` 全量 **10246** 图；Hungarian 匹配后 known/unknown GT；`iou_thr=0`。  
脚本：`tools/analyze_known_unk_scores.py`（复现见 `configs/COMPARE_ABC_ANALYZE.sh`）。

## 实验矩阵

| 代号 | 含义 | 权重 | 开关 |
|------|------|------|------|
| **A** | 原 PROB t1 基线 | `exps/MOWODB/PROB/t1/checkpoint0040.pth` | 双关 |
| **B** | 仅 FDR | `t1_fdr_smoke/checkpoint0041.pth` | `--use_fdr` |
| **C** | FDR+GO-LSD | `t1_fdr_golsd_smoke/checkpoint0042.pth` | `--use_fdr --use_golsd` |

**重要限制**：B/C 仅为在 A 上 **再训 1 个 epoch** 的 smoke 权重（FDR 头从零初始化起步），**不是**完整 t1 重训。下表用于接线后行为对照与风险暴露，**不能**当作最终效果结论。

长训入口（未在本阶段跑满）：

- B：`configs/M_OWOD_PROB_FDR.sh`
- C：`configs/M_OWOD_PROB_FDR_GOLSD.sh`
- 原 A：`configs/M_OWOD_BENCHMARK.sh`（未改）

## 匹配分数 median（主表）

| 指标 | A PROB | B FDR smoke | C FDR+GO-LSD smoke |
|------|--------|-------------|---------------------|
| known **iou** | **0.769** | 0.697 | 0.664 |
| known obj | 0.786 | 0.856 | 0.817 |
| known obj_dist | 47.4 | 30.6 | 39.7 |
| known cls | 0.582 | 0.397 | 0.347 |
| known final | 0.456 | 0.343 | 0.285 |
| unknown **iou** | **0.104** | 0.041 | 0.030 |
| unknown obj | 0.111 | 0.056 | 0.108 |
| unknown obj_dist | 432.8 | 565.9 | 439.1 |
| n known / unknown | 38387 / 23320 | 同左 | 同左 |

原始 JSON：`exps/MOWODB/PROB/compare_abc/{A,B,C}_*_scores.json`（本地，不入库）。

## 读表结论（草案）

1. **1-epoch smoke 暂伤定位**：B/C 相对 A，known/unknown 的 IoU median 都下降；分类分也变差。符合「分布头刚接入、尚未充分训」的预期，**不说明 FDR 无效**。  
2. **物体性方向仍在**：known `obj_dist` ≪ unknown；B/C 未把可分性彻底打穿（C 的 unknown dist 接近 A）。  
3. **正式 eval**：本阶段未跑满 t1 COCO/OWOD eval（B/C smoke 已显示定位回退，先优先完整重训再评）。入口：`configs/EVAL_T1_ABC.sh`。  
4. **建议默认开关（现阶段）**：  
   - **日常/对外默认：双关（原 PROB）**，保证可回退与基线稳定。  
   - **后续长训实验默认尝试：C（FDR+GO-LSD）**，用 `M_OWOD_PROB_FDR_GOLSD.sh` 从零或从 ImageNet/DINO 骨干完整训 t1；并行保留 B 做消融。  
   - 在完整 B/C 未超过 A 的 IoU/AP75 前，**不要**把 `--use_fdr` 设成生产默认。

## 复现命令

```bash
# 分析（约数十分钟 / 模型，可改 max_images）
bash configs/COMPARE_ABC_ANALYZE.sh 10246

# 完整 t1 长训入口（2 卡示例）
GPUS_PER_NODE=2 ./tools/run_dist_launch.sh 2 configs/M_OWOD_PROB_FDR.sh
GPUS_PER_NODE=2 ./tools/run_dist_launch.sh 2 configs/M_OWOD_PROB_FDR_GOLSD.sh

# t1 eval（需对应 ckpt 与开关一致）
bash configs/EVAL_T1_ABC.sh
```

## 你需要拍板

是否接受：「工程默认仍为原 PROB；完整对照以长训 B/C 为准，smoke 表仅作阶段 4 收口证据」？  
或指定立刻开跑 `M_OWOD_PROB_FDR(_GOLSD).sh` 全量 t1。
