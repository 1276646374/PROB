# PROB + FDR（及 GO-LSD）实验总结

> 状态：仅 FDR（实验 B）已完成 M-OWOD **T1→T4 全流程**；GO-LSD（实验 C）仅完成 T1 探索。  
> 对照基线：原版 PROB（实验 A）。  
> 配套文档：`docs/思想大纲.md`、`docs/任务计划.md`、`docs/FDR_MIGRATION.md`；早期 smoke 表见 `docs/FDR_RESULTS.md`（已被本总结中的长训结果取代为最终结论依据）。

---

## 1. 问题与思想

### 1.1 要解决什么

PROB 在 Deformable DETR 上用 **ProbObjectness** 做开放世界物体性估计，对「像不像物体」有效；但仓库内前期分析表明：

- 已知 GT 匹配 IoU 中位约 **0.77**，未知约 **0.11** → **定位（尤其未知）是短板**；
- 推理分数为 `objectness × 分类`，框差会直接伤害开放世界可用性。

因此总目标是：

> **在保持 PROB 开放世界物体性机制的前提下，用 D-FINE 系定位增强提升框质量，从而改善开放世界检测的召回与可用性。**

### 1.2 一句话方法观

**物体性继续用 PROB；框回归升级为 FDR；GO-LSD 作为可选层间定位自蒸馏；两者解耦、默认可关、可独立消融。**

### 1.3 分层职责

| 模块 | 职责 | 设计原则 |
|------|------|----------|
| ProbObjectness | 相对「已知物体分布」的物体性 | 不改公式；与框头正交 |
| 分类头 | 已知类判别 + OWOD 类屏蔽 | 尽量不动 |
| FDR 框头 | 边距分布细化（Fine-grained Distribution Refinement） | 只改「框怎么回归/解码」 |
| GO-LSD | 浅层对齐深层定位分布（自蒸馏） | 依赖 FDR；须单独验证后再叠加 |

### 1.4 与开放世界的兼容原则

- 训练：objectness 仍主要约束匹配到 GT 的 query；
- 推理：默认仍 `exp(-T·obj) × sigmoid(cls)`；FDR 不默认改融合；
- 协议：PREV/CUR 类增量、invalid logits、exemplar replay **沿用原 PROB**；
- 归因：先 **仅 FDR（B）**，再 **FDR+GO-LSD（C）**，避免一次双开无法拆因。

### 1.5 成功标准（实验采用的评价权重）

与论文/业务对齐的主指标（本总结按此判定）：

| 任务 | 主指标 |
|------|--------|
| T1 | **U-Recall**、**Current Known** |
| T2 / T3 | **U-Recall**、**Previously Known**、**Current Known**（both） |
| T4 | **Previously Known**、**Current Known**（both） |

参考指标（尽量涨；降了不致命）：U/K AP、Precision、WI、AOSA 等。  
实务上 **Recall 权重大于 AP**。

### 1.6 预期机制（事前假设）

1. FDR 强化边距分布 → 框更贴 → **更容易命中 GT → Recall（含 U-Recall）易升**；
2. 若分类/置信度校准变差 → **AP / Precision 可能降**（召回与精度的经典 tradeoff）；
3. GO-LSD 应在 FDR 已稳的前提下小系数叠加；系数过大可能扰乱匹配与分类。

---

## 2. 方法（工程落地）

### 2.1 FDR（Fine-grained Distribution Refinement）

- 将原「直接回归 4 维框」改为 **离散分布形式的边距细化**（`reg_max`、`reg_scale`）；
- 损失侧使用 **FGL**（Fine-Grained Localization loss），本实验默认 **`fgl_loss_coef=0.15`**；
- Decoder 侧可开启 refine：FDR 框更新后续层 reference（`fdr_decoder_refine`，B 默认 ON）；
- 实现要点：解码/`distance2bbox` 时对坐标做合法 clamp，避免无效框触发 GIoU 断言。

### 2.2 GO-LSD（可选）

- 层间定位自蒸馏：浅层分布向深层更好定位对齐；
- 系数 **`ddf_loss_coef`**：默认 1.5 在 PROB 上会 **分类坍塌**；试过 **0.1** 可训但主指标不如仅 FDR；
- 结论（见结果）：**当前接法下 GO-LSD 不宜作为默认叠加。**

### 2.3 实验矩阵与配置

| 代号 | 含义 | 配置 | 权重目录 |
|------|------|------|----------|
| **A** | 原版 PROB | `configs/M_OWOD_BENCHMARK.sh` | `exps/MOWODB/PROB/` |
| **B** | 仅 FDR | `M_OWOD_PROB_FDR.sh` / `M_OWOD_PROB_FDR_T2.sh` / `M_OWOD_PROB_FDR_T2FT_TO_T4.sh` | `exps/MOWODB/PROB_FDR/` |
| **C** | FDR + GO-LSD | `M_OWOD_PROB_FDR_GOLSD.sh` | `exps/MOWODB/PROB_FDR_GOLSD/` |

**B 关键超参（全流程一致）：**

- `--use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15`
- `--use_golsd` **关闭**
- batch：`batch_size=3`，`accumulation_steps=4`（与 A 对齐）
- 2 GPU：`GPUS_PER_NODE=2 ./tools/run_dist_launch.sh 2 ...`
- T1 使用 `--lr_drop 35`；后续阶段与 benchmark 对齐（增量段 `freeze_prob_model` + `lr=2e-5`，ft 段 exemplar 集微调）

**Exemplar 目录：** `data/OWOD/ImageSets/TOWOD/PROB_FDR_V1/`（与 A 的 `PROB_V1` 隔离，避免串集）。

### 2.4 训练流程（B）

```
t1 (0–40) → t2 (41–50) → t2_ft (51–110)
        → t3 (111–120) → t3_ft (121–180)
        → t4 (181–190) → t4_ft (191–260)
```

终局权重示例：`exps/MOWODB/PROB_FDR/t4_ft/checkpoint0260.pth`。

---

## 3. 结果

### 3.1 主指标总表（A vs B，任务终局 ft / T1）

数值来自各目录 `log.txt` 的 `test_metrics`。

| 阶段 | 指标 | A (PROB) | B (FDR) | Δ |
|------|------|----------|--------|---|
| **T1** ep40 | **U_R50** | 18.73 | **21.46** | **+2.73** |
| | CK_R50 | 72.45 | 72.54 | +0.09 |
| | CK_AP50 | 59.55 | 57.16 | −2.39 |
| **T2_ft** ep110 | **U_R50** | 15.50 | **18.91** | **+3.41** |
| | PK_R50 | 68.76 | 66.56 | −2.21 |
| | CK_R50 | 48.57 | 47.47 | −1.10 |
| | PK_AP50 | 56.43 | 54.43 | −2.01 |
| | CK_AP50 | 33.03 | 31.87 | −1.16 |
| **T3_ft** ep180 | **U_R50** | 16.80 | **19.98** | **+3.18** |
| | PK_R50 | 56.28 | **56.93** | **+0.65** |
| | CK_R50 | 36.50 | 35.80 | −0.70 |
| | PK_AP50 | 43.33 | 42.85 | −0.48 |
| | CK_AP50 | 21.53 | 21.51 | −0.01 |
| **T4_ft** ep260 | PK_R50 | 47.53 | **48.17** | **+0.64** |
| | CK_R50 | 34.95 | **35.28** | **+0.33** |
| | PK_AP50 | 35.57 | 35.10 | −0.47 |
| | CK_AP50 | 19.36 | 17.80 | −1.57 |

### 3.2 参考指标（摘录）

| 阶段 | 指标 | A | B | 说明 |
|------|------|---|---|------|
| T1 | U_AP50 | 9.29 | 0.45 | 未知 AP 明显变差 |
| T1 | CK_P50 | 21.76 | 12.59 | 已知精度下降 |
| T1 | AOSA | 6968 | 11090 | 开放集误报增多 |
| 全程 | train_class_error | 系统性更低 | **系统性更高** | 分类变难/校准变差 |

增量段（t2/t3/t4 未 ft）两边 Prev Known 都会暂时崩掉，属协议常态；对比以 **\*_ft 终局** 为准。

### 3.3 实验 C（FDR + GO-LSD）T1 结论

| 设置 | 结果 |
|------|------|
| `ddf_loss_coef≈1.5` | **分类坍塌**（`class_error≈99.8`），T1 作废 |
| `ddf_loss_coef=0.1` 训满 T1 | 可训；相对 A：CK_AP≈−1.8，**U_R≈−6.4**；相对 B 的 U_R 更差 |
| 归因 | 当前收益主要来自 **FDR**；GO-LSD 现接法为负贡献或高风险 |

C 未进入 T2–T4。

### 3.4 按成功标准判定

| 维度 | 判定 |
|------|------|
| U-Recall | **成功**（T1 / T2_ft / T3_ft 均约 +2.7～+3.4） |
| Known Recall | **有条件成功**（T1 持平；T3/T4 略升；**T2_ft 略降**） |
| Known / Unknown AP | **未达「全面上涨」**（多数略降；T1 U_AP 崩） |
| 整体（按主指标权重） | **有条件成功**：主卖点成立，需承认精度代价 |

---

## 4. 分析

### 4.1 为什么主指标能涨、参考指标会降

这不是评测算错，而是优化目标不同：

1. **Recall** 问「GT 有没有被足够 IoU 的框捞到」→ FDR 提升定位，**易涨**；
2. **AP / P** 问「按置信度排序后误报是否少」→ B 的 `class_error` 更高，分数乱 → **易降**；
3. **U-Recall ↑ 但 U_AP ↓**：未知更容易被框到，但未知分数排序/误报控制变差；
4. **AOSA ↑**：更敢出框时，开放集误报增加。

一句话：**FDR 把「框质量」换成了「召回」；分类校准没有同步变好，于是 AP 买单。**

### 4.2 任务链上的不均衡

- **T2_ft** 是 Known 最弱的一环（PK/CK 的 R 与 AP 都约 −1～−2），写论文需如实报告；
- **T3_ft / T4_ft** 收尾后 Known Recall 回升甚至略超 A，说明增量遗忘可被 ft+exemplar 部分修复，FDR 未在后期「越跑越崩」；
- 中途（如 t3_ft 早期）Known 曾明显落后，**终局好于中途观感**——对比必须以 ft 结束点为准。

### 4.3 与事前思想的对照

| 事前假设 | 实证 |
|----------|------|
| FDR 提升定位 → 利好召回 | **成立**（U-Recall 最稳） |
| 可能牺牲精度 | **成立**（AP/P/AOSA） |
| GO-LSD 在 FDR 后叠加应增益 | **当前未成立**（系数敏感且拖累主指标） |
| 物体性与 FDR 正交可并存 | **工程上可并存**；分类压力仍上升，需后续校准 |

### 4.4 论文表述建议

- **可写**：在 PROB 上引入 FDR，于 M-OWOD 上稳定提升 U-Recall，Known Recall 总体可保持或略升（注明 T2_ft）。
- **须写清代价**：Known/Unknown AP、Precision、AOSA 的下降；强调与「定位换召回」机制一致。
- **消融**：B 优于 C → 贡献主要来自 FDR；GO-LSD 需重设计后再主张。
- **创新点**：不宜只写「接了 D-FINE」；应落到 **开放世界场景下定位瓶颈 → 未知召回** 的问题定义与实证。

---

## 5. 结论与后续

### 5.1 结论

1. **仅 FDR（B）在完整 T1–T4 上达到「按主指标有条件成功」**：U-Recall 明确正向；Known 以 Recall 计大体可接受；AP 类指标略负。  
2. **GO-LSD（C）当前实现不可作为默认组件**。  
3. 默认对外权重仍建议：**未验证新设置前，生产/对照默认原 PROB（A）**；FDR 作为可选增强开关保留。

### 5.2 后续进展（step6 已记录）

- 推理框质量门控：`docs/BOX_QUALITY_GATE_笔记.md`（entropy 救 U_AP，A-OSE 仍差）。  
- 冲一区思路：`docs/冲一区路线_思路.md`（优先可学习/约束的三路融合，主指标+A-OSE 验收）。  
- GO-LSD 仍不作为默认组件。

### 5.3 关键路径速查

```text
思想：     docs/思想大纲.md
本总结：   docs/PROB_FDR_实验总结.md
门控笔记： docs/BOX_QUALITY_GATE_笔记.md
一区思路： docs/冲一区路线_思路.md
里程碑：   docs/MILESTONES.md
B 日志：   exps/MOWODB/PROB_FDR/{t1,t2,t2_ft,t3,t3_ft,t4,t4_ft}/log.txt
A 日志：   exps/MOWODB/PROB/{...}/log.txt
流水线：   configs/M_OWOD_PROB_FDR_T2FT_TO_T4.sh
总日志：   exps/MOWODB/PROB_FDR/pipeline_t2ft_to_t4.log
```

---

## 6. 一句话收束

**PROB + FDR 把开放世界里的定位短板部分转化成了稳定的未知召回收益；已知召回大体守得住，精度有代价；GO-LSD 仍待重做。按既定主指标，实验 B 可以记为有条件成功的完整闭环。**
