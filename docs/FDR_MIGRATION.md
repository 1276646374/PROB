# FDR + GO-LSD 迁移进度（PROB / Deformable DETR）

> 宏观文档（详细可行，不含代码实现细节）：  
> - 思想大纲：`docs/思想大纲.md`（为何做、职责、成功标准、风险）  
> - 任务计划：`docs/任务计划.md`（分阶段交付、验收清单、拍板点）  
> 本文只记**逐步进度、改了什么、如何回退**。

目标：把 D-FINE 的 **FDR**（细粒度分布细化）和 **GO-LSD**（全局最优定位自蒸馏）接到本仓库的 `prob` 路径上，并保留 PROB 的 **ProbObjectness** 与 OWOD 逻辑。

远程仓库：`https://github.com/1276646374/PROB`  
功能分支：`feat/fdr-golsd`  
原则：能新建文件就新建；必须改的老文件用 `[FDR]` / `[GO-LSD]` 标记，旧路径可关可回读；每步打 tag，可回退。

---

## 开关（阶段 2 起才会接到 `main_open_world.py`）

| 参数 | 默认 | 含义 |
|------|------|------|
| `--use_fdr` | off | 启用 FDR 框分布头 + FGL |
| `--use_golsd` | off | 启用 GO-LSD（依赖 FDR） |

未开启时，行为应尽量与原 PROB 一致。

---

## 当前进度

**Step 4.1 — 结构补缝（待你验收）**

- Tag：`fdr-step4.1-refine`
- ① `use_fdr` 时 **每层独立** `fdr_head`（`_get_clones`）
- ② 默认 **decoder refine ON**：层间用 FDR 框更新注意力参考点；`--no_fdr_decoder_refine` 可退回仅事后解码
- 关 `--use_fdr` = 原 PROB；单步 smoke：off / refine / post-hoc 均 OK
- **注意**：旧 smoke ckpt（step2/3）与本步结构不完全同构，长训请重新开跑，勿直接当续训公平对照
- 下一目标：你验收后 → 完整 t1 长训 C（或 B+C）

---

## Step 历史

### Step 0 — baseline

| 项 | 内容 |
|----|------|
| Tag | `fdr-step0-baseline` |
| 做了什么 | 建分支；提交分析工具；写进度/思想/计划文档 |
| 新增文件 | `tools/analyze_known_unk_*.py`, `docs/FDR_MIGRATION.md` 等 |
| 修改文件 | （无模型改动） |
| 回退 | 此步为文档与分析脚本起点 |

### Step 1 — scaffold

| 项 | 内容 |
|----|------|
| Tag | `fdr-step1-scaffold` |
| 做了什么 | 新建 FDR/GO-LSD 包与 README；import 自检；训练路径零改动 |
| 新增文件 | 见下表 |
| 修改文件 | 仅文档：`docs/FDR_MIGRATION.md`、`docs/任务计划.md` |
| 验证 | `python -c "from models.fdr import FDRHead, FGLLoss, GOLSDLoss, Integral"` |
| 回退 | `git checkout fdr-step0-baseline` |

**新增文件列表**

| 文件 | 职责 |
|------|------|
| `models/fdr/__init__.py` | 导出公共接口 |
| `models/fdr/README.md` | 模块关系说明 |
| `models/fdr/fdr_ops.py` | W(n)、Integral、框↔距离 |
| `models/fdr/fdr_head.py` | 分布头 FDRHead |
| `models/fdr/fgl_loss.py` | FGL 损失（可调用，训练未接） |
| `models/fdr/golsd.py` | GO-LSD 骨架（`compute_loss` 显式未实现） |

### Step 2 — FDR

| 项 | 内容 |
|----|------|
| Tag | `fdr-step2-fdr` |
| 做了什么 | 旁路接通 FDRHead + Integral 解码；FGL 进 Criterion；CLI 开关 |
| 新增文件 | （沿用 `models/fdr/*`） |
| 修改文件 | `models/prob_deformable_detr.py`（`[FDR]` 标记）、`main_open_world.py`（参数） |
| 验证 | 开关 off/on 前向；on 时 `loss_fgl` + backward |
| 回退 | `git checkout fdr-step1-scaffold` |

**行为摘要**

- `use_fdr=0`：输出仅 `pred_logits/boxes/obj`（+aux），与原先一致。  
- `use_fdr=1`：层 0 用原 `bbox_embed` 得 `pred_boxes_init`；各层残差 `pred_corners`；解码框作 `pred_boxes`；损失增加 `loss_fgl`。  
- 新参数：`--use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15`  

### Step 3 — GO-LSD

| 项 | 内容 |
|----|------|
| Tag | `fdr-step3-golsd` |
| 做了什么 | 实现 DDF；Criterion 并集匹配；CLI `--use_golsd/--golsd_temp/--ddf_loss_coef` |
| 新增文件 | `configs/SMOKE_FDR_GOLSD_T1.sh` |
| 修改文件 | `models/fdr/golsd.py`、`models/fdr/README.md`、`models/prob_deformable_detr.py`、`main_open_world.py`、文档 |
| 验证 | 单步：`loss_ddf_*` 有限可反传；短训 smoke：`configs/SMOKE_FDR_GOLSD_T1.sh`（2 卡） |
| 回退 | `git checkout fdr-step2-fdr` |

**行为摘要**

- `use_golsd=0`：与 Step 2 相同（仅 FDR 或原 PROB）。  
- `use_golsd=1`（且 `use_fdr=1`）：浅层相对最深层 corner 分布做 KL；匹配用 IoU 权重，未匹配用教师 cls 置信度（屏蔽 invalid 类）。  
- 新参数：`--use_golsd --golsd_temp 5.0 --ddf_loss_coef 1.5`

### Step 4 — config / 对照

| 项 | 内容 |
|----|------|
| Tag | `fdr-step4-config` |
| 做了什么 | A/B/C 配置入口；全量分析脚本对照；结果写入 `docs/FDR_RESULTS.md` |
| 新增文件 | `configs/M_OWOD_PROB_FDR.sh`、`M_OWOD_PROB_FDR_GOLSD.sh`、`COMPARE_ABC_ANALYZE.sh`、`EVAL_T1_ABC.sh`、`docs/FDR_RESULTS.md` |
| 修改文件 | `tools/analyze_known_unk_{scores,distance}.py`（补 FDR/GO-LSD 开关）、文档 |
| 验证 | 全量 10246 图 A/B/C median 表（见 RESULTS）；B/C 为 1-epoch smoke，IoU 暂低于 A |
| 回退 | `git checkout fdr-step3-golsd` |

### Step 4.1 — 结构补缝

| 项 | 内容 |
|----|------|
| Tag | `fdr-step4.1-refine` |
| 做了什么 | 独立 `fdr_head`；decoder 内 FDR 参考点更新；CLI `--no_fdr_decoder_refine` |
| 修改文件 | `models/deformable_transformer.py`、`models/prob_deformable_detr.py`、`main_open_world.py`、文档 |
| 验证 | 双关 / FDR+refine / FDR+post-hoc 单步 forward+backward |
| 回退 | `git checkout fdr-step4-config` |

---

## 如何回退到某一步

```bash
git fetch origin
git tag -l 'fdr-step*'

# 只查看某步
git checkout fdr-step1-scaffold

# 让功能分支硬回到某步（会丢该步之后提交；操作前先确认）
git checkout feat/fdr-golsd
git reset --hard fdr-step1-scaffold
```

---

## 明确不纳入本分支提交的内容

- `参考论文/*.pdf`（体积大）
- `exps/` 训练与分析结果
- 权重 / 数据集 JPEG / Annotations
- 未完成的杂项本地改动（如无必要不提交 `diag_*.py` 半成品）
