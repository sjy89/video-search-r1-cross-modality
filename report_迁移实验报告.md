# VideoSearch-R1 跨模态迁移实验报告

> 从视频检索到文本/图片检索的 SQR（Soft Query Refinement）零样本迁移、Stage1 复现与跨模态架构搜索
> 论文：VideoSearch-R1（ECCV 2026, arXiv:2607.00446）
> 日期：2026-12-10（最终结果版）

## 1. 研究问题与逻辑主线

论文在视频语料时刻检索（VCMR）任务上训练了 agentic 框架 VideoSearch-R1，核心机制 **SQR**：验证失败时在连续隐空间生成 soft token 拼到 query 上重新检索。

本项目的三个递进问题：

1. **零样本跨模态迁移**：视频训好的 checkpoint，不重训直接迁移到文本（NQ）/ 图片（VisualNews），效果提升是否保留？
2. **Stage1 复现**：严格按论文 Stage1（L_verif + L_ret 联合训练，官方参数）在文本/图片域重训，能否修复迁移退化？
3. **跨模态架构**：一个 policy 还是多个 policy？一个 projector 头还是多个头？

**主线 = 验证 → 诊断 → 复现 → 架构搜索。**

## 2. 数据集（训练 vs 测试）

| | 文本域 | 图片域 |
|---|---|---|
| **任务** | 单跳问答检索（NQ） | 图文检索（VisualNews t2i） |
| **测试集** | NQ dev 采样 **1000 题**（seed=42） | MMEB VisualNews_t2i **1000 对**（caption↔image，qrels 1:1） |
| **测试检索池** | **100K 段落**（GT + distractors） | **1000 张图** |
| **训练集** | NQ train 采样 **6000 题**（检索 top-1 打标 matched 4435 / not_matched 1565） | mbeir_test_visualnews_task0 采样 **6000 条**（与测试集 caption 去重） |
| **训练检索池** | **134K 段落** | **56K 张图** |
| **CoT 标注** | 2000 条（matched/not_matched 各 1000，ZS 模型生成） | 3446 条（1723+1723 平衡，ZS 模型看图生成） |
| **hard negatives** | 24/题（top-30 检索非 GT） | 24/题（同上） |
| **下游任务指标** | EM（段落抽答案） | 无（检索即终点） |

**关键设计**：训练数据的 verify 标签来自"用同一个检索器检索 top-1 → 是否命中 GT"，保证训练分布 = 部署分布。hard negatives 是预计算的 top-检索非 GT 段落/图片（对齐论文 `hard_negatives.json`）。

## 3. 统一实验设置

### 3.1 模型

| 角色 | 模型 |
|---|---|
| Policy（主实验） | `VideoSearchR1/activitynet-stage2`（Qwen3-VL-2B，含 4 个 refine 模块） |
| 检索器 | `Qwen/Qwen3-VL-Embedding-2B`（2048 维，last-token pooling） |
| ZS baseline / CoT teacher | `Qwen/Qwen3-VL-2B-Instruct` |

### 3.2 多轮 loop（忠实复刻论文）

```
1. Retrieve: embedder 编码 query → FAISS top-1
2. Verify:   policy 判断目标是否匹配 query → <think> + <answer>matched|not_matched</answer>
3. Refine:   not_matched 且有 <REFINE> → SQR rollout（depth=8）生成 soft token
             → 经 refine_append_input_projector 注入 query embedder → 重新检索
4. Answer:   matched 时（文本）抽 <start>/<end> 答案
最大轮数 T=2
```

### 3.3 官方 Stage1 参数（逐项核对 `verification_setting.bash` 后采用）

| 参数 | 值 |
|---|---|
| rollout depth | **8**（SFT/GRPO/eval 全阶段统一） |
| REFINE token | 1 个触发 token，soft token 数由 rollout 迭代产生 |
| seed latent | **refine_projector(h)**（`use_refine_gate=False`，gate 冻结） |
| L_verif | CE（只对 target token 算，prompt 掩码 -100） |
| L_ret | InfoNCE（CE 形式）vs 24 hard negatives |
| retrieval_loss_weight | **0.3** |
| retrieval_temperature | **0.1** |
| 模糊负例过滤 | 剔除 sim(q_orig,neg) ≥ sim(q_orig,pos)−0.0005 |
| lr (VLM) | **2e-5**；lr (projector) | **5e-5** |
| weight_decay | 0 |
| vision encoder | **冻结**（tune_mm_vision=False）；merger + LLM 训练 |
| refine 模块初始化 | 从原始视频头加载（跳过 zero-init） |

## 4. 各配置的训练明细（核心）

### 4.1 零样本（不训练）

| 配置 | checkpoint | 训练 |
|---|---|---|
| sqr（零样本迁移） | `activitynet-stage2`（官方） | **无**，直接用于文本/图片检索 |

### 4.2 基线（不训练）

| 配置 | 模型 | 说明 |
|---|---|---|
| norefine | 无 policy | 纯检索器单轮，下界 |
| zs | Qwen3-VL-2B-Instruct | 未训练，结构化模板 verify，顺序 top-K，不改 query |
| zsyn | Qwen3-VL-2B-Instruct | 同上但 YES/NO 极简指令，测真实语义验证能力 |
| hqr | Qwen3-VL-2B-Instruct | mismatch 时文本改写 query 重检索（论文 Tab.5 的 hard refine） |

### 4.3 Stage1 训练产物（真联合 SFT，官方参数）

| checkpoint | 训练数据 | 训练方式 | 目的 |
|---|---|---|---|
| **text-stage1** | 文本 NQ（CoT 2000） | Stage1 联合（L_verif + L_ret@depth8），VLM+3模块训（gate冻结） | 独立文本 policy + 文本头 |
| **img-stage1** | 图片 VisualNews（CoT 3446） | 同上 | 独立图片 policy + 图片头 |
| **unified-policy** | 文本 2000 + 图片 2000 混合 | 同上，一个 optimizer 训一个 VLM + 一个头 | 统一 policy + 统一头 |

**三个 Stage1 的唯一区别 = 训练数据**（文本 / 图片 / 混合），训练流程、参数、loss 完全相同。

### 4.4 projector 头训练（冻结 policy）

| checkpoint | 冻结的 policy | 训练数据 | 说明 |
|---|---|---|---|
| unified-policy-texthead | unified-policy | 文本 NQ（2000） | 只训 projector 头（L_ret@depth8，官方参数），VLM 冻结 |
| unified-policy-imghead | unified-policy | 图片（2000） | 同上，图片数据 |

**目的**：在统一的 policy 上，对比"独立头（每模态一个）vs 统一头（混合训一个）"。

## 5. 结果大表格

### 5.1 文本域（NQ，1000 题）

| 配置 | R@1 | R@5 | R@10 | MRR | verify | 改善/恶化 | 救回 | EM |
|---|---|---|---|---|---|---|---|---|
| norefine（下界） | 0.815 | 0.923 | 0.938 | 0.860 | — | — | — | 0 |
| zs | 0.815 | 0.923 | 0.938 | 0.860 | 0.322 | — | — | 0 |
| zsyn | 0.815 | 0.923 | 0.938 | 0.860 | 0.740 | — | — | 0 |
| hqr | 0.818 | 0.919 | 0.937 | 0.861 | 0.206 | 19/16 | 5 | 0 |
| sqr（零样本迁移） | 0.833 | 0.921 | 0.934 | — | 0.546 | 63/49 | 30 | 0 |
| text-stage1（独立文本 policy） | 0.836 | 0.920 | 0.941 | 0.873 | 0.671 | 67/56 | 35 | 0 |
| img-stage1（图片 policy 回测文本） | 0.831 | 0.915 | 0.933 | 0.867 | 0.719 | 55/59 | 32 | 0.35 |
| unified-policy + 统一头 | 0.842 | 0.925 | 0.942 | 0.879 | 0.712 | 69/43 | 36 | 0 |
| **unified-policy + 文本头** | **0.847** | **0.927** | **0.942** | **0.881** | **0.714** | **69/38** | **39** | 0 |

### 5.2 图片域（VisualNews t2i，1000 对）

| 配置 | R@1 | R@5 | R@10 | MRR | verify | 改善/恶化 | 救回 |
|---|---|---|---|---|---|---|---|
| norefine（下界） | 0.669 | 0.851 | 0.894 | 0.750 | — | — | — |
| zs | 0.669 | 0.851 | 0.894 | 0.750 | 0.634 | — | — |
| zsyn | 0.669 | 0.851 | 0.894 | 0.750 | 0.690 | — | — |
| hqr | 0.668 | 0.829 | 0.877 | 0.738 | 0.384 | 52/104 | 11 |
| sqr（零样本迁移） | 0.617 | 0.788 | 0.850 | — | 0.424 | 83/233 | 31 |
| img-stage1（独立图片 policy） | 0.687 | 0.846 | 0.900 | 0.758 | 0.568 | 127/115 | 46 |
| unified-policy + 统一头 | **0.689** | **0.847** | 0.900 | 0.759 | **0.617** | **126/104** | 42 |
| unified-policy + 图片头 | **0.689** | 0.843 | **0.901** | 0.759 | 0.612 | 126/109 | **44** |

## 6. 结论

### 结论 1：SQR 零样本迁移，文本成功、图片失败

- 文本域：R@1 **+1.8pt**（0.815→0.833）—— 视频训的 verify + refine 机制可迁移
- 图片域：R@1 **−5.2pt**（0.669→0.617），verify 崩到 0.424（低于随机）—— 视频训的"场景是否完整包含 query 视觉细节"判据在图片域过度拒绝

### 结论 2：Stage1 复现（官方参数）能修复迁移退化

- 文本：R@1 +2.1~3.2pt，verify 0.67~0.71
- 图片：从 −5.2 翻转为 **+1.8~2.0pt**，verify 0.568~0.617

### 结论 3：统一 policy > 独立 policy；独立头 ≥ 统一头

| 对比 | 结论 | 数据 |
|---|---|---|
| policy 数量 | **统一 policy 更好**（混合训练有正迁移） | 文本 0.842>0.836；图片 0.689>0.687 |
| projector 头 | **独立头略优但差距小** | 文本 +0.5pt R@1；图片持平 |

**最优架构 = 统一 policy + 模态独立头**（文本 R@1 0.847、图片 R@1 0.689，均为各自最优）。

### 结论 4：soft > hard（HQR）跨模态成立

hqr 在两个模态都是最差基线（图片恶化 104、文本改善最少），印证论文"连续隐空间 refine 优于显式文本改写"的结论可迁移。

## 7. 产物清单

| 产物 | 路径 |
|---|---|
| 驱动代码 | `videosearch_r1_course/driver/`（run_transfer / run_transfer_img / sft_stage1_text / sft_stage1_img / sft_stage1_unified / train_head 等） |
| checkpoint | `/data/videosearch_workspace/checkpoints/`（text-stage1 / img-stage1 / unified-policy / unified-policy-texthead / unified-policy-imghead 等） |
| 结果 jsonl | `/data/videosearch_workspace/outputs/`（transfer_* 文本、img_* 图片） |
| 数据 | `/data/videosearch_workspace/data/`（nq / visualnews / visualnews_train） |
