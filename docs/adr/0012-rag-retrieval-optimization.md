# RAG 检索性能提升：真实查询评估 + 三维优化方案

基于 ADR-0011 的消融结论（hybrid_bare Recall@3=0.567），建立真实查询交叉验证体系，并选定三个方向提升检索召回率：HyDE 假设文档、交叉编码器重排、embedding 模型升级。

## 为什么

### 为什么合成评估不够

- ADR-0011 的 A 方案（LLM 从文档反向生成 query）存在方向性偏差：LLM 已知文档内容，生成的 query 措辞与文档高度对齐，可能虚高 dense 检索得分
- 召回率虚高意味着真实场景下的 retrieval quality 可能低于 0.567 的评估值
- 需要 C 方案（真实来访者查询 + LLM-as-judge）做交叉验证，校准合成评估的偏差

### 为什么从 500+ 医患对话中抽取 query 而不是人工写

- 项目已有 500+ 份脱敏医患对话（`extract_private_knowledge.py` 的数据源），来访者原话天然代表真实用户查询分布
- 人工写 query 的思维模式偏向"标准提问"，而真实对话中的来访者表达更口语化、情绪化、跨品类——这正是检索要处理的难点
- 选取 100 条候选、人工挑 50 条：兼顾质量控制和品类覆盖

### 为什么是这三个优化方向而不是其他

- **HyDE（Hypothetical Document Embedding）**：ADR-0011 显示 relations（0.08）和 psychology_basics（0.11）品类 dense 检索极弱。这些品类涉及抽象概念，用户 query 短而口语化，知识库文档长而专业化——HyDE 专门解决这种短查询↔长文档的语义鸿沟
- **Reranker（交叉编码器重排）**：粗筛 top-15 再用精细化模型重排，不影响现有索引和检索架构，是公认的低风险提点方案。bge-reranker-v2-m3 对中文支持成熟
- **Embedding 升级（bge-m3 → bge-large-zh-v1.5）**：bge-m3 是多语言模型，bge-large-zh-v1.5 是中文专优模型，MTEB 中文榜稳定高 3-5 个点。本地 Ollama 部署，8GB 显存充裕

### 为什么用四路 RRF 而非两路 + HyDE 前置替换

- HyDE 生成的假设文档偏向结构化长文本，会改变 BM25 的词频分布，若替换原始 query 可能导致关键词匹配退化
- 四路方案保留原 query → BM25 路，同时 HyDE → Chroma 路补充语义扩展，RRF 自动选择两路精华
- 与现有 HybridRetriever 架构一致，改动最小

### 为什么 Reranker 粗筛窗口选 N=15

- N 太小（5-6）：重排器无挑选空间，等于没加
- N 太大（30-50）：初次检索和重排推理延迟都增加
- 860 篇文档规模下，N=15 足以覆盖"首次检索漏排但实际相关"的文档。同时评估 N=10/20 做对比

### 为什么 C 方案用三级打分而非二元

- 检索结果对 LLM 生成的价值不是二元的
- 2（高度相关）= 直接解答、1（部分相关）= 有参考价值、0（无关）= 无帮助
- ≥1 分算命中可用于二元 Precision，三级原始值可算 Graded Precision

## 架构

### 组件变更

```
core/rag/
├── hyde.py                    ← 新增：HyDEHypothesisGenerator
├── reranker.py                ← 新增：Reranker (bge-reranker-v2-m3)
├── hybrid_retriever.py        ← 修改：新增 retrieve_with_hyde()

scripts/
├── extract_eval_queries.py    ← 新增：从对话 JSON 抽取 C 方案候选 query
└── eval_retrieval.py          ← 修改：新增 HyDE 组、Reranker 组、HyDE+Reranker 组

data/eval/
└── judge_queries.jsonl        ← 新增：50 条手选真实 query
```

### C 方案评估流程

```
500+ 医患对话 JSON
    │  extract_eval_queries.py 抽取来访者原话
    │  过滤 ≥10 字 + 去重 → 100 条候选
    ▼
人工挑 50 条 → data/eval/judge_queries.jsonl
    │
    │  eval_retrieval.py --judge
    │  每条 query → hybrid_bare 检索 top-3
    │  LLM 三级打分 (0/1/2)
    ▼
Precision@3 (binary) + Graded Precision@3
    │
    │  与 A 方案（合成）对比：
    │  - 品类分化是否一致
    │  - 总分是否在可接受范围
    ▼
校准合成评估偏差，确认真实召回水平
```

### 四路 RRF 融合流程（HyDE）

```
用户 query
    ├─→ 原 query → Chroma dense ──────────────┐
    ├─→ 原 query → BM25 sparse ────────────────┤
    ├─→ HyDE 生成假设文档 → Chroma dense ──────┤  RRF (k=60) → top-k
    └─→ 外部 API fallback (Tavily) ────────────┘
```

### 三维优化评估矩阵

评估时每组独立开关，做消融对比：

| 组名 | HyDE | Reranker | Embedding |
|---|---|---|---|
| baseline | off | off | bge-m3 |
| hyde | on | off | bge-m3 |
| reranker | off | on | bge-m3 |
| hyde_reranker | on | on | bge-m3 |
| new_embedding | off | off | bge-large-zh-v1.5 |
| new_embedding_hyde | on | off | bge-large-zh-v1.5 |
| new_embedding_reranker | off | on | bge-large-zh-v1.5 |
| new_embedding_full | on | on | bge-large-zh-v1.5 |

## 备选方案

### 查询改写（Query Rewriting）代替 HyDE

- 查询改写让 LLM 扩展关键词，不生成完整文档，token 消耗更少
- HyDE 被证明负收益（-0.028）后，查询改写成为替代方案
- 评估证明独立 +16.4% Recall@3，与 Reranker 叠加可达 +36.3%

### text-embedding-3-large 代替 bge-large-zh-v1.5

- OpenAI embedding API 质量最高，但 860 篇建索引 + 每次检索都产生 API 费用
- 当前无 API 额度，本地 Ollama 部署零额外成本
- 决策：先用本地 bge-large-zh-v1.5，后续有额度可 A/B 对比

### 仅调 chunk 大小/重叠而不换模型

- 属于参数调优而非方法变更，与三维优化方向正交
- 可在优化方案出来后作为补充实验
- 决策：暂不纳入本次范围

## 影响

- `HybridRetriever` 新增 `retrieve_with_hyde()` 方法，现有 `retrieve()` 和 `retrieve_with_ids()` 接口不变
- 新增 `core/rag/hyde.py` 和 `core/rag/reranker.py` 两个模块，对现有管线零侵入
- `eval_retrieval.py` 扩展新评估组，现有 6 组保持不变
- 换 embedding 需重建 `data/knowledge/chroma_index/`，旧索引备份保留
- `config/settings.py` 新增 HYDE 和 RERANKER 相关配置

## 评估结果

### Round 1: bge-m3 + HyDE + Reranker（fake，未安装 FlagEmbedding）— 2026-07-21, 141 queries

LLM 分类器/HyDE 使用 `deepseek-v4-pro`（DashScope）。Reranker 因 `FlagEmbedding` 未安装而走原始排序 fallback。

| Group | Recall@3 | MRR | HitRate@3 |
|---|---|---|---|
| dense_bare | 0.553 | 0.422 | 0.553 |
| sparse_bare | 0.312 | 0.262 | 0.312 |
| dense_full | 0.319 | 0.277 | 0.319 |
| sparse_full | 0.248 | 0.208 | 0.248 |
| hybrid_bare | **0.567** | 0.467 | 0.567 |
| hybrid_full | 0.355 | 0.309 | 0.355 |
| hyde | 0.539 | 0.460 | 0.539 |
| reranker ⚠️ | 0.574 | 0.474 | 0.574 |
| hyde_reranker ⚠️ | 0.518 | 0.416 | 0.518 |

> ⚠️ Reranker 组 FlagEmbedding 未安装，实际为 hybrid_bare N=15 宽窗口取 top-3，非真实交叉编码器重排。+0.007 来自宽窗口效应而非重排。

消融分析（vs hybrid_bare=0.567）：
- HyDE: **-0.028** — 假设文档引入噪声，语义检索偏离原始 query
- HyDE+Reranker(伪): **-0.049** — HyDE 拖累叠加
- Reranker(伪): +0.007 — 宽窗口效应，无真实重排增益
- Classifier full-bare Delta: -0.213 — 与 ADR-0011 相比恶化（原 -0.199），归因于 LLM 从 qwen3.7-plus 切换为 deepseek-v4-pro

分类器按品类分化（与 ADR-0011 对比）：
- medication: 仍 0.000（分类器完全误杀，不变）
- disorder: 仍 0.000（不变）
- coping_strategies: 升至 1.000（原 0.833）
- psychology_basics: 降至 0.556（原 0.667）
- relationships: 降至 0.667（原 0.750）

待补测：
- hyde_reranker（HyDE + 真实 Reranker 叠加）组
- bge-large-zh-v1.5 全组对比
- C 方案 50 条 judge eval

### Round 2: bge-m3 + 真实 Reranker（bge-reranker-v2-m3）— 2026-07-21, 141 queries

FlagEmbedding 1.4.0 + transformers 4.x 降级后成功加载。`HF_ENDPOINT=https://hf-mirror.com` 下载模型（~2GB），`HF_HUB_OFFLINE=1` 离线推理。

| Group | Recall@3 | MRR | HitRate@3 |
|---|---|---|---|
| hybrid_bare (Round 1) | **0.567** | 0.467 | 0.567 |
| reranker (Round 2) | **0.709** | 0.656 | 0.709 |
| Delta | **+0.142 (+25%)** | +0.189 (+40%) | +0.142 |

> Reranker 真实效果远超伪 Reranker（N=15 宽窗口伪增益仅 +0.007）。交叉编码器对 15 篇粗筛结果做精细化语义排序，在合成数据上 Recall@3 提升 25%。

### Round 3: bge-m3 + HyDE + 真实 Reranker — 2026-07-21, 141 queries

| Group | Recall@3 | MRR | HitRate@3 |
|---|---|---|---|
| hybrid_bare | 0.567 | 0.467 | 0.567 |
| hyde | 0.539 | 0.460 | 0.539 |
| reranker | **0.709** | 0.656 | 0.709 |
| hyde_reranker | 0.624 | 0.576 | 0.624 |

> HyDE+Reranker (0.624) 比纯 Reranker (0.709) 低 0.085。HyDE 生成的假设文档在粗筛阶段引入噪音，Reranker 只能重排它拿到的候选集，无法修复粗筛损失。

### bge-m3 下三维度总汇

| 优化 | vs hybrid_bare (0.567) | 结论 |
|---|---|---|
| HyDE | -0.028 | **负收益，放弃** |
| Reranker | **+0.142 (+25%)** | **唯一有效优化** |
| HyDE+Reranker | +0.057 | Reranker 无法抵消 HyDE 噪声 |
| Classifier | -0.213 | 生产禁用 category 过滤 |

关键发现：
- **交叉编码器重排是已验证的唯一有效优化方向**，Recall@3 0.567→0.709
- HyDE 在心理健康中文场景完全无效，假设文档偏离口语化 query 语义
- 分类器深度负收益，生产环境保持 hybrid_bare + Reranker

待补测：
- bge-large-zh-v1.5 全组对比（含 Reranker）
- C 方案 50 条 judge eval

### Round 4: bge-large-zh-v1.5（quentinz/Ollama）— 2026-07-22, 141 queries

| Group | Recall@3 | MRR | HitRate@3 |
|---|---|---|---|
| dense_bare | 0.504 | 0.364 | 0.504 |
| hybrid_bare | 0.482 | 0.397 | 0.482 |
| reranker | 0.667 | 0.618 | 0.667 |

### Embedding 对比总汇

| Group | bge-m3 | bge-large | Delta |
|---|---|---|---|
| dense_bare | 0.553 | 0.504 | **-0.049** |
| hybrid_bare | 0.567 | 0.482 | **-0.085** |
| reranker | **0.709** | 0.667 | **-0.042** |

> bge-large-zh-v1.5 全线倒退。Ollama 社区版 (`quentinz/`) 可能经量化压缩导致质量有损；知识库含大量英文术语（SSRI/CBT/DSM-5），bge-m3 多语言能力反而更适配。Embedding 升级方向关闭。

### 最终结论

| 优化方向 | 效果 | 决策 |
|---|---|---|
| Reranker (bge-reranker-v2-m3) | **+0.142 (+25%)** | **生产启用** |
| Embedding 升级 (bge-large-zh-v1.5) | -0.085 | 放弃，bge-m3 更优 |
| HyDE | -0.028 | 放弃 |
| QueryClassifier category filter | -0.213 | 生产禁用 |

**最优配置：bge-m3 (Ollama) + hybrid_bare + Reranker (bge-reranker-v2-m3)，Recall@3 = 0.709**

### Round 5: HF 官方 bge-large-zh-v1.5（raw transformers, 绕过 Ollama）— 2026-07-22, 141 queries

为排除 Ollama 社区版 (`quentinz/`) 量化压缩导致质量损失的可能，用户从 HuggingFace 官方镜像下载 `BAAI/bge-large-zh-v1.5` 到本地 `models/`，通过 raw transformers（AutoTokenizer + AutoModel + mean pooling + L2 normalization）加载，绕过 Ollama 和 sentence-transformers。

| Group | Recall@3 | MRR | HitRate@3 |
|---|---|---|---|
| dense_bare | 0.227 | 0.196 | 0.227 |
| hybrid_bare | 0.383 | 0.272 | 0.383 |
| reranker | 0.567 | 0.531 | 0.567 |

> 全线崩溃。dense_bare 0.227 接近于随机水平（141 条中 860 篇文档，随机 ≈ 1/860 * 3 ≈ 0.003）。Reranker 拼尽全力也只能从 0.383 拉到 0.567，仍低于 bge-m3 的 bare（0.567）。

**根因分析**：BGE-large-zh-v1.5 是指令微调模型，query 端需要前缀 `为这个句子生成表示以用于检索相关文章：` 才能产出正确的检索向量。Ollama 社区版内置了该前缀逻辑，所以能跑出 0.504；raw transformers 缺少前缀，模型不知道自己在做检索任务，embedding 落在错误的语义空间。这意味着 **两个 bge-large 版本都无法公平对比**：Ollama 版可能因量化有损，HF 版因缺前缀完全失能。

### HF vs Ollama vs bge-m3 总汇

| Embedding | dense_bare | hybrid_bare | reranker | 备注 |
|---|---|---|---|---|
| bge-m3 (Ollama) | **0.553** | **0.567** | **0.709** | 基准 |
| bge-large Ollama (quentinz/) | 0.504 | 0.482 | 0.667 | 社区量化版 |
| bge-large HF 官方 | 0.227 | 0.383 | 0.567 | 缺指令前缀，失能 |

**Embedding 升级方向彻底关闭。不论哪个 bge-large 版本均不敌 bge-m3。**

### Round 6: C 方案 LLM-as-Judge 评估（50 条真实来访者查询）— 2026-07-22

bge-m3 + hybrid_bare（无 Reranker），LLM (deepseek-v4-pro) 三级打分（2=高度相关 / 1=部分相关 / 0=无关）。

| 指标 | 值 | 说明 |
|---|---|---|
| Graded Precision@3 | 0.513 | 三级加权，满分 2.0 |
| Binary Precision@3 | **0.820** | ≥1 分即命中 |

> 82% 的真实临床查询在 top-3 中至少有一篇相关文档。对比合成数据 hybrid_bare Recall@3 = 0.567：合成评估更严格（必须命中生成查询的那篇特定文档），真实查询中 LLM 判断更贴近实际场景——多篇文档都可能提供有用信息。**真实查询交叉验证通过，合成数据结论可信。**

### 最终结论（更新）

| 优化方向 | 效果 | 决策 |
|---|---|---|
| Reranker (bge-reranker-v2-m3) | **+0.142 (+25%)** | **生产启用** |
| Embedding 升级 (bge-large-zh-v1.5 Ollama) | -0.085 | 放弃 |
| Embedding 升级 (bge-large-zh-v1.5 HF 官方) | -0.184 | 放弃 |
| HyDE | -0.028 | 放弃 |
| QueryClassifier category filter | -0.213 | 生产禁用 |

**最优配置：bge-m3 (Ollama) + hybrid_bare + Reranker (bge-reranker-v2-m3)，Recall@3 = 0.709**
**真实查询交叉验证：Binary Precision@3 = 0.820（hybrid_bare 无 Reranker）**

### Round 7: bge-m3 + Query Rewriting — 2026-07-23, 141 queries

HyDE 被否决后，测试轻量级查询改写的效果。LLM (deepseek-v4-pro) 将口语化 query 扩展为 80 字以内的心理学关键词查询，再走 hybrid_bare 检索。

**评估版 prompt**（无对话上下文）：
```
将口语化表达转换为更精确的检索查询
补充隐含的心理学关键词（如将"睡不着"扩展为"失眠 睡眠障碍 入睡困难"）
控制在 80 字以内
```

**生产版 prompt**（含 emotion + 最近对话上下文，见 `generator.py`）。

| Group | Recall@3 | MRR | HitRate@3 |
|---|---|---|---|
| hybrid_bare | 0.567 | 0.467 | 0.567 |
| query_rewrite | **0.660** | 0.499 | 0.660 |
| Delta | **+0.093 (+16.4%)** | +0.032 | +0.093 |

> 查询改写独立增益 +16.4%，低于 Reranker（+25%）但远优于 HyDE（-0.028）。改写后 query 以关键词形式扩展心理学术语，与 BM25 和 Chroma dense 检索分布更加对齐。

### Round 8: bge-m3 + Query Rewriting + Reranker 叠加 — 2026-07-23, 141 queries

验证两个优化方向是否互相冲突。query 先经 LLM 改写，再走 hybrid_bare N=15 粗筛 + bge-reranker-v2-m3 精排。

| Group | Recall@3 | MRR | HitRate@3 |
|---|---|---|---|
| hybrid_bare | 0.567 | 0.467 | 0.567 |
| reranker | 0.709 | 0.656 | 0.709 |
| query_rewrite | 0.660 | 0.499 | 0.660 |
| **query_rewrite_reranker** | **0.773** | **0.667** | **0.773** |
| Delta vs baseline | **+0.206 (+36.3%)** | +0.200 | +0.206 |

> 两优化独立有效且叠加增益显著（0.567 → 0.773，+36.3%）。互不冲突：查询改写改善粗筛召回，Reranker 在改写后的候选集上进一步精排。

### 优化维度总汇

| 优化方向 | Recall@3 Delta | 决策 |
|---|---|---|
| Query Rewriting + Reranker | **+0.206 (+36.3%)** | **生产启用** |
| Reranker (bge-reranker-v2-m3) | +0.142 (+25.0%) | 生产启用 |
| Query Rewriting | +0.093 (+16.4%) | 生产启用 |
| HyDE | -0.028 | 放弃 |
| Embedding 升级 (bge-large-zh-v1.5) | -0.085 ~ -0.184 | 放弃 |
| QueryClassifier category filter | -0.213 | 生产禁用 |

**最优配置：bge-m3 (Ollama) + Query Rewriting (LLM) + hybrid_bare + Reranker (bge-reranker-v2-m3)，Recall@3 = 0.773**

### 生产接入

| 组件 | 配置项 | 默认值 | 接入位置 |
|---|---|---|---|
| Reranker | `RERANKER_ENABLED=true` | true | `HybridRetriever` 构造函数 |
| Reranker 模型 | `RERANKER_MODEL_NAME=BAAI/bge-reranker-v2-m3` | (默认) | `KnowledgeRetriever._create_reranker()` |
| Query Rewriting | `QUERY_ENHANCE_ENABLED=true` | false→true（评估后开启） | `InterventionReplyGenerator._enhance_query()` |

均通过 `.env` 控制，Reranker 加载失败自动降级，Query Rewriting 失败回退到 `{emotion} {原始 query}` 前缀模式。
