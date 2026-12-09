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

## 开关（后续步骤会加到 `main_open_world.py`）

| 参数 | 默认 | 含义 |
|------|------|------|
| `--use_fdr` | off | 启用 FDR 框分布头 + FGL |
| `--use_golsd` | off | 启用 GO-LSD（依赖 FDR） |

未开启时，行为应尽量与原 PROB 一致。

---

## 当前进度

**Step 0 — baseline（已完成）**

- 分支：`feat/fdr-golsd`
- Tag：`fdr-step0-baseline`
- 已纳入：known/unknown 分析脚本（与 FDR 无关，单独 commit，便于对照实验）
- 尚未改：模型 / 损失 / decoder

下一目标：**Step 1 — scaffold**（只建 `models/fdr/` 与文档接口，不接入训练）。

---

## Step 历史

### Step 0 — baseline

| 项 | 内容 |
|----|------|
| Tag | `fdr-step0-baseline` |
| 做了什么 | 建分支；提交分析工具；写本进度文档 |
| 新增文件 | `tools/analyze_known_unk_distance.py`, `tools/analyze_known_unk_scores.py`, `docs/FDR_MIGRATION.md` |
| 修改文件 | （无模型改动） |
| 验证 | `git checkout fdr-step0-baseline` 可回到此点 |
| 回退 | 此步即为起点 |

### Step 1 — scaffold（待做）

- 新建 `models/fdr/`：`fdr_head.py`, `fdr_ops.py`, `fgl_loss.py`, `golsd.py`, `__init__.py`
- **不**接入 `prob_deformable_detr.py` 训练前向
- Tag 计划：`fdr-step1-scaffold`

### Step 2 — FDR（待做）

- 接入分布头 + FGL；旧 bbox MLP 路径注释保留并用开关切换
- Tag 计划：`fdr-step2-fdr`

### Step 3 — GO-LSD（待做）

- 接入 GO-LSD / DDF
- Tag 计划：`fdr-step3-golsd`

### Step 4 — config / 验证记录（待做）

- 新增 config 脚本；把 smoke / eval 结果记入本文
- Tag 计划：`fdr-step4-config`

---

## 如何回退到某一步

```bash
git fetch origin
git tag -l 'fdr-step*'

# 只查看某步
git checkout fdr-step0-baseline

# 让功能分支硬回到某步（会丢该步之后提交；操作前先确认）
git checkout feat/fdr-golsd
git reset --hard fdr-step0-baseline
```

---

## 明确不纳入本分支提交的内容

- `参考论文/*.pdf`（体积大）
- `exps/` 训练与分析结果
- 权重 / 数据集 JPEG / Annotations
- 未完成的杂项本地改动（如无必要不提交 `diag_*.py` 半成品）
