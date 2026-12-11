# VideoSearch-R1 跨模态迁移 · Stage2 交接包

> 交接对象：下一位做 **Stage2（GRPO）** 的同学
> 项目：VideoSearch-R1（ECCV 2026）从视频检索到文本/图片检索的迁移
> 交接日期：2026-12-11

## 从 GitHub 下载并还原模型

安装 Git LFS 后，在克隆的仓库根目录运行：

```bash
git lfs install
git lfs pull
(
  set -e
  cd 02_unified_policy
  cat model.safetensors.part-aa model.safetensors.part-ab model.safetensors.part-ac > model.safetensors.tmp
  expected=$(awk '{print $1}' model.safetensors.sha256)
  actual=$(shasum -a 256 model.safetensors.tmp | awk '{print $1}')
  test "$expected" = "$actual"
  mv model.safetensors.tmp model.safetensors
)
```

校验通过后，`02_unified_policy/model.safetensors` 即为原始权重，可按下文直接加载或合并 projector 头。

## 目录结构

```
videosearch_r1_handoff/
├── README.md                      ← 本文件
├── report_迁移实验报告.md          ← 完整实验报告（训练配置/结果/结论）
├── split_heads.py                 ← 拆分 checkpoint：把 refine 头从完整 checkpoint 抽出
├── merge_heads.py                 ← 合并：把 refine 头覆盖回 policy，生成完整 checkpoint
├── 01_NQ_测试集/                  ← NQ 测试数据 + 指标脚本
├── 02_unified_policy/             ← 统一 policy（VLM，跨文本/图片共享）
├── 03_text_head/                  ← 文本 projector 头（16 个 refine key）
└── 04_img_head/                   ← 图片 projector 头（16 个 refine key）
```

## 一、NQ 数据集

- **全名**：Natural Questions（自然问题）
- **简介**：Google 真实搜索查询构成的开域问答/检索数据集，问题来自用户真实搜索，答案是维基百科上的文本片段。是检索领域标准 benchmark。
- **我们用的版本**：`Tevatron/wikipedia-nq`（DPR 标准格式）
- **HuggingFace 网址**：
  - 数据集：https://huggingface.co/datasets/Tevatron/wikipedia-nq
  - 语料库（全量 Wikipedia 段落）：https://huggingface.co/datasets/Tevatron/wikipedia-nq-corpus

### 01_NQ_测试集 内容

| 文件 | 说明 |
|---|---|
| `queries_1000.jsonl` | **1000 条测试题**（从 NQ dev 采样，seed=42）。字段：`query_id` / `query` / `answers`（金标准答案）/ `gt_docids`（GT 段落 id） |
| `pool_100k.jsonl` | **100K 段落池**（GT 段落 + distractors）。字段：`docid` / `text` / `title` |
| `pool_embeds.npy` | 100K 段落的 embedding（819MB，Qwen3-VL-Embedding-2B 编码，2048 维，已 L2 归一化） |
| `index_100k.faiss` | FAISS 索引（IP，用于检索） |
| `id_map_100k.json` | FAISS 索引行号 → docid 的映射 |
| `metrics.py` | 指标计算脚本 |

### 指标计算（metrics.py 用法）

```bash
# 对 run_transfer.py 产出的结果 jsonl 计算指标
python metrics.py outputs/transfer_xxx_shard0.jsonl outputs/transfer_xxx_shard1.jsonl ...
# 或通配符
python metrics.py outputs/transfer_xxx_shard*.jsonl
```

输出：R@1/5/10/100（initial vs final）、MRR、verify acc、refine 改善/恶化、失败子集救回、EM。

### 重新下载 NQ（如需）

```bash
# dev 集（含 1000 题来源）
wget https://huggingface.co/datasets/Tevatron/wikipedia-nq/resolve/main/nq-dev.jsonl.gz
# train 集（Stage2 若要继续用 NQ 训练数据）
wget https://huggingface.co/datasets/Tevatron/wikipedia-nq/resolve/main/nq-train.jsonl.gz
# 全量语料库（21M 段落，~15GB，非必须——本包已含 100K 子集池）
wget https://huggingface.co/datasets/Tevatron/wikipedia-nq-corpus/resolve/main/corpus.jsonl.gz
```

## 二、policy 与 projector 头的拆分说明

三个 Stage2 起始 checkpoint 共享**同一个 VLM（policy）**，只有 **refine 头（projector）**不同：

| 文件夹 | 内容 | 用途 |
|---|---|---|
| `02_unified_policy/` | 完整 unified-policy checkpoint（VLM + 统一头） | 可直接加载的完整模型；也是 VLM 权重的唯一来源 |
| `03_text_head/` | `refine_head.safetensors`（16 个 refine key，文本头） | 文本域专用 projector |
| `04_img_head/` | `refine_head.safetensors`（16 个 refine key，图片头） | 图片域专用 projector |

**4 个 refine 模块**（每个头都含这 4 个）：
- `refine_projector`（Linear→LayerNorm→SiLU→Linear）
- `refine_gate`（Linear，官方冻结，全 0）
- `refine_latent_input_projector`（LayerNorm→Linear，rollout 迭代用）
- `refine_append_input_projector`（LayerNorm→Linear，拼到 query embedder 用）

### 如何加载不同头

**方法 A：直接用 02_unified_policy（统一头）**

```python
# 完整 checkpoint，直接加载
model = Qwen3VLForConditionalGeneration.from_pretrained("02_unified_policy/")
```

**方法 B：合并文本头 / 图片头，生成完整 checkpoint**

```bash
# 生成"policy + 文本头"的完整 checkpoint
python merge_heads.py 02_unified_policy/ 03_text_head/refine_head.safetensors ./full_texthead/

# 生成"policy + 图片头"的完整 checkpoint
python merge_heads.py 02_unified_policy/ 04_img_head/refine_head.safetensors ./full_imghead/
```

合并后 `full_texthead/` 就是一个完整可加载的 checkpoint（VLM 来自 02，refine 头来自 03）。

### Stage2 需要知道的关键点

1. **VLM 权重在三个头之间完全相同**（已用 md5 验证），所以 policy 只存一份，三个头只是覆盖 refine 部分。
2. **推理/训练 rollout depth = 8**，模型只发 1 个 `<REFINE>` 触发 token，soft token 数由 rollout 迭代产生（对齐论文）。
3. **use_refine_gate = False**：gate 冻结，seed = `refine_projector(h)`（不乘 sigmoid gate）。
4. **检索器 = Qwen3-VL-Embedding-2B**（需自行下载：https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B ），文本和图片 embedding 都在它同一个 2048 维空间。

## 三、Stage2（GRPO）参考

Stage2 是对 Stage1 产物继续 GRPO 训练。论文官方 Stage2 配置要点（详见报告 + 官方仓库 `scripts/internal/stage2/train_stage2.bash`）：

- `REFINE_ROLLOUT_DEPTH=8`
- `use_latent_improve_reward=True`（此模式下 refine 模块被**冻结**，GRPO 训练 VLM）
- `use_refine_gate=False`
- reward = format + verification + retrieval(R_ret=exp(-L_ret)) + temporal IoU

官方仓库：https://github.com/mlvlab/VideoSearch-R1
论文：https://arxiv.org/abs/2607.00446
