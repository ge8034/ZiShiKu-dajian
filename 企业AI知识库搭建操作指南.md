# 企业AI知识库（RAG）搭建完整指南

> **双重来源验证**：
> - 理论基础来自《企业AI知识库搭建方法分享》（2026.08.11）智能纪要
> - 工程实践来自 `rag-demo/` 项目已跑通的全流程（评测：Hit Rate 100%, MRR 0.95）
> - 本文既是概念讲解，也是可复用的操作模板

---

## 目录

- [第一部分：概念篇 —— 为什么需要 RAG](#第一部分概念篇--为什么需要-rag)
- [第二部分：架构篇 —— 四层落地架构](#第二部分架构篇--四层落地架构)
- [第三部分：实战篇 —— 跟着 rag-demo 跑一遍](#第三部分实战篇--跟着-rag-demo-跑一遍)
- [第四部分：踩坑篇 —— 实际运行中遇到的问题和解决方法](#第四部分踩坑篇--实际运行中遇到的问题和解决方法)
- [第五部分：模板篇 —— 用你自己的文档替换示例](#第五部分模板篇--用你自己的文档替换示例)
- [附录：核心要点速查表](#附录核心要点速查表)

---

# 第一部分：概念篇 —— 为什么需要 RAG

## 1.1 RAG 是什么

**RAG（Retrieval-Augmented Generation，检索增强生成）= 给大模型装一个"外挂知识库大脑"。**

流程只有两步：

```
用户提问 → 从知识库中检索相关资料 → 把资料和问题一起发给大模型 → 大模型基于资料生成答案
```

## 1.2 大模型的三个天然缺陷

| 缺陷 | 说明 | 企业场景举例 |
|------|------|-------------|
| 不懂内部资料 | 训练数据里没有你的公司文档 | 问「公司报销流程」→ 它现编一个 |
| 信息过时 | 模型知识有截止日期 | 问「最新考勤制度」→ 回答两年前的版本 |
| 编造内容 | 不知道时不会说不知道，而是编造 | 问「XX产品参数」→ 瞎编一组数据 |

RAG 就是同时解决这三个问题的最成熟方案。

## 1.3 最常见的失败模式

> **错误做法**：把公司文档往向量数据库一丢，接上大模型，就以为搞定了。

结果：上线后答不上、乱答、找错资料、引用过期文档。Demo 惊艳，生产翻车。

**根因**：RAG 的核心难点不在"接大模型接口"，而在中间的工程化打磨——资料怎么切、怎么存、怎么检索、怎么排序。

---

# 第二部分：架构篇 —— 四层落地架构

会议纪要中提出的四层架构是已验证的正确范式：

```
┌─────────────────────────────────────────┐
│              第四层：反馈层               │
│   收集点赞/点踩/追问，驱动持续迭代         │
├─────────────────────────────────────────┤
│              第三层：推理层               │
│   系统提示词约束不编造，标注来源，高风险不下结论 │
├─────────────────────────────────────────┤
│              第二层：索引层               │
│   向量索引 + 关键词索引 + 元数据索引         │
├─────────────────────────────────────────┤
│              第一层：数据层               │
│   知识准入、清洗去重、元数据提取、过期剔除    │
└─────────────────────────────────────────┘
```

## 2.1 数据层：知识准入与清洗

**核心原则**：不是所有文档都能进知识库。先过滤，再入库。

| 检查项 | 通过标准 | 不通过则 |
|--------|----------|----------|
| 是否过期？ | 内容仍然有效 | **剔除** |
| 是否为草稿？ | 正式发布版本 | **剔除** |
| 权限明确？ | 知道谁可以看 | **剔除** |
| 是否重复？ | 无另一份说同一件事 | **合并**，保留最新版 |
| 存在冲突？ | 无相反内容 | **标记**，人工裁决后入库 |

清洗时保留的关键元数据：标题、更新日期、所属部门、权限级别、文档类型、版本号。

## 2.2 索引层：三种索引缺一不可

**核心原则**：向量搜索不是万能的。它擅长语义相似，不擅长精确过滤。

| 索引类型 | 技术 | 擅长 | 不擅长 |
|----------|------|------|--------|
| 向量索引 | BGE / text2vec / embedding-2 | 「怎么处理投诉」≈「客户不满怎么办」 | 版本号、日期、部门名 |
| 关键词索引 | jieba + TF-IDF / Elasticsearch | 精确匹配版本号、部门名、产品型号 | 同义改写 |
| 元数据索引 | 结构化字段过滤 | 按部门/时间/权限/文档类型筛选 | 语义理解 |

检索流程：

```
用户提问 → 元数据过滤（缩小范围）→ 向量搜索 + 关键词搜索（并行）
→ 加权融合（默认 0.7 向量 + 0.3 关键词）→ 重排序（截断 Top-N）→ 发给大模型
```

## 2.3 推理层：约束大模型行为

三个硬约束：

1. **只基于提供的资料回答**，资料中没有的就说不知道
2. **每条回答标注来源**（文档名 + 更新日期），确保可追溯
3. **高风险领域不下结论**（法律/财务/安全），引导咨询专业部门

会议金句：
> 「企业 AI 知识库的核心指标，不是回答的多像人，而是回答的能不能被验证。」

## 2.4 反馈层：数据驱动的迭代

收集五类数据：用户点赞/点踩、追问、投诉纠错、无结果查询、原始搜索词。

每两周迭代一次：找出 Top-10 差评问题 → 归因（资料/检索/模型）→ 修复 → 评测集验证。

**评测集**是根基：50~200 条真实高频问题 + 标准答案，每次改动前后各跑一遍对比分数。

---

# 第三部分：实战篇 —— 跟着 rag-demo 跑一遍

这是本指南最核心的部分。`rag-demo/` 是一个完整的、已跑通的企业知识库参考实现，用「星辰科技」5 份模拟内部文档作为示例。

## 3.1 项目结构

```
rag-demo/
├── config.py               # 所有配置（模型/API/参数），改这里就行
├── data/                   # 5 份示例企业文档
│   ├── 员工手册.md
│   ├── 财务报销制度.md
│   ├── IT运维常见问题.md
│   ├── 入职与离职流程.md
│   └── 考勤与假期制度.md
├── step1_prepare.py        # 第1步：文档加载 + 清洗 + 元数据提取
├── step2_chunk.py          # 第2步：按标题/段落语义切块
├── step3_index.py          # 第3步：建立三种索引（向量 + 关键词 + 元数据）
├── step4_query.py          # 第4步：交互式问答（仅检索 / AI生成 双模式）
├── step5_eval.py           # 第5步：20条评测问题，量化 Hit Rate / MRR
├── questions.json          # 评测问题集
├── output/                 # 中间产物（自动生成）
└── vector_db/              # 向量库持久化（自动生成）
```

## 3.2 三步准备工作

### ① 安装 Python 依赖

```bash
cd rag-demo
pip install -r requirements.txt
# 国内镜像：pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

依赖清单：`sentence-transformers`、`chromadb`、`jieba`、`scikit-learn`、`numpy`、`openai`、`joblib`。共 7 个包。

### ②（国内用户必做）设置 HuggingFace 镜像

因为 huggingface.co 在国内被墙，下载 Embedding 模型需要镜像：

```bash
# Git Bash / Linux / Mac
export HF_ENDPOINT=https://hf-mirror.com

# Windows CMD
set HF_ENDPOINT=https://hf-mirror.com

# 永久生效
setx HF_ENDPOINT "https://hf-mirror.com"
```

### ③ 选择 Embedding 方案

| 方案 | 成本 | 适用人群 | 配置 |
|------|------|----------|------|
| **本地 BGE 模型**（推荐） | 免费 | 有网络但不想付费 API | `EMBEDDING_USE_API = False`，模型：`BAAI/bge-small-zh-v1.5` |
| **智谱 API**（已实测） | 按量付费 | 已有智谱 API Key | `EMBEDDING_USE_API = True`，模型：`embedding-2` |
| **硅基流动 API** | 新用户免费额度 | 想快速体验 | `EMBEDDING_USE_API = True`，模型：`BAAI/bge-large-zh-v1.5` |

> **警告**：DeepSeek API **不支持** Embedding，调用 `/embeddings` 端点返回 404。不要用它做向量化。

编辑 `config.py` 选择方案，如果选 API 方案记得填入 API Key。

### ④ 选择大模型方案（可选，仅 step4 需要）

| 方案 | 配置 |
|------|------|
| 智谱 GLM-4-Flash | `LLM_API_BASE = "https://open.bigmodel.cn/api/paas/v4"`，`LLM_MODEL = "glm-4-flash"` |
| DeepSeek | `LLM_API_BASE = "https://api.deepseek.com/v1"`，`LLM_MODEL = "deepseek-chat"` |
| 硅基流动 | `LLM_API_BASE = "https://api.siliconflow.cn/v1"`，`LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"` |

不配大模型也可以——step4 自动降级为「仅检索模式」（直接展示检索到的文档原文）。

## 3.3 五步跑起来

```bash
# 第1步：数据准备与清洗（~10秒）
python step1_prepare.py
# 输出：output/cleaned_docs.json
# 做了：加载5份md → 解析版本/日期/部门等元数据 → 清洗空白 → 保存结构化JSON

# 第2步：语义切块（~5秒）
python step2_chunk.py
# 输出：output/chunks.json
# 做了：按标题层级切分 → 每块≤800字符 → 相邻块150字符重叠 → 25个块

# 第3步：建立索引（首次~2分钟，后续~30秒）
python step3_index.py
# 输出：vector_db/ + output/keyword_index.pkl + output/meta_index.json
# 做了：向量化25个块 → 存ChromaDB → 建立jieba关键词索引 → 建立元数据索引
# 最后会试跑一条「加班费怎么算？」验证检索效果

# 第4步：交互式问答
python step4_query.py
# 输入问题即可查询。quit 退出。
# 模式A（无API）：仅展示检索到的文档原文和来源
# 模式B（有API）：AI 根据检索结果生成带来源标注的回答

# 第5步：评测验证（~1分钟）
python step5_eval.py
# 输出：output/eval_report.json
# 跑20条评测问题，输出 Hit Rate、Hit@1、MRR
```

## 3.4 实际运行结果（已验证）

| 指标 | 分数 | 含义 |
|------|------|------|
| **Hit Rate（Top-3命中率）** | **100%**（20/20） | 每个问题的正确答案都在前3个检索结果中 |
| **Hit@1（首位命中率）** | **90%**（18/20） | 20题中有18题第一个结果就是正确答案 |
| **MRR（平均倒数排名）** | **0.95** | 正确答案的排名非常靠前（1.0 为满分） |

评测基于 25 个文本块、20 条真实中文企业问题、5 份模拟内部文档。

---

# 第四部分：踩坑篇 —— 实际运行中遇到的问题和解决方法

以下问题在 `rag-demo` 实际运行中全部遇到并已修复。

## 4.1 Windows 终端编码乱码

**现象**：运行脚本时出现 `UnicodeEncodeError: 'gbk' codec can't encode character`

**原因**：Windows CMD/PowerShell 默认使用 GBK 编码，Python 代码中的 Unicode 字符（✓、✅、❌ 等）无法输出。

**解决**：在所有脚本顶部加入 Guard 模式的编码修复：

```python
import sys
if sys.platform == 'win32' and sys.stdout.encoding != 'utf-8':
    import io
    try: sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    except: pass
```

> **重要**：Guard 条件（`!= 'utf-8'`）必须加上，否则当多个脚本互相 import 时会重复替换 stdout，导致 `ValueError: I/O operation on closed file`。

## 4.2 HuggingFace 模型无法下载

**现象**：`[WinError 10060]` 连接超时，反复重试失败。

**原因**：huggingface.co 在国内被墙。

**解决**：
```bash
export HF_ENDPOINT=https://hf-mirror.com
```
仅此一行即可。`bge-small-zh-v1.5` 模型约 100MB，镜像下载速度正常。

## 4.3 pickle/joblib 序列化 TfidfVectorizer 失败

**现象**：`PicklingError: Can't pickle local object` 或 `Can't get attribute '_identity_tokenizer'`

**原因**：两个问题——
1. `TfidfVectorizer` 的 `tokenizer` 参数如果是 lambda 或嵌套函数，pickle 无法序列化
2. 即使用了 `joblib`，在脚本 A 中 dump 的 tokenizer 函数在脚本 B 中找不到（因为 `__main__` 不同）

**解决**：使用 Python 内置的 `str.split` 作为 tokenizer（它是 builtin，所有模块都可见）。建索引时预分好词：

```python
texts_cut = [' '.join(jieba.cut(t)) for t in texts]  # 预分词
vectorizer = TfidfVectorizer(tokenizer=str.split)     # identity tokenizer
```

然后保存用 `joblib.dump`，加载用 `joblib.load`。

## 4.4 中文引号导致 Python 语法错误

**现象**：运行时报 `SyntaxError`，错误指向包含中文引号 `「」` 或 `""` 的行。

**原因**：中文全角引号 `""`（U+201C/U+201D）会被 Python 解释为字符串结束符。

**解决**：在 Python 字符串中使用 `「」`（直角引号）代替 `""`（弯引号）。

## 4.5 Embedding 模型 vs 对话模型混淆

**现象**：把 `LLM_MODEL` 设成了 `"embedding-2"`（智谱的 embedding 模型），导致问答时 API 报错。

**原因**：Embedding 模型只能生成向量，不能对话。对话需要 Chat 模型。

**正确的对应关系**：
| 用途 | 智谱 | DeepSeek | SiliconFlow |
|------|------|----------|-------------|
| Embedding（向量） | `embedding-2` | **不支持** | `BAAI/bge-large-zh-v1.5` |
| Chat（对话） | `glm-4-flash` | `deepseek-chat` | `Qwen/Qwen2.5-7B-Instruct` |

## 4.6 API 模式下查询向量搜索被跳过

**现象**：step3 试跑时提示「使用 API 模式，仅关键词检索」，向量搜索没参与。

**原因**：建索引时用 API 存好了向量，但查询时没有用 API 生成查询向量，代码把 `model=None` 直接跳过了向量搜索。

**解决**：`hybrid_search` 函数增加 `embed_api_client` 参数，API 模式下查询也调用 Embedding API 生成向量。

---

# 第五部分：模板篇 —— 用你自己的文档替换示例

## 5.1 替换步骤

```bash
# 1. 把你的公司文档放入 data/ 目录（Markdown 格式）
cp your-docs/*.md rag-demo/data/

# 2. 确保每份文档头部有元数据注释行
#    格式：> 版本：v1.0 | 更新日期：2024-08-01 | 制定部门：XX部 | 适用范围：全体员工

# 3. 从 step1 重新跑一遍
python step1_prepare.py
python step2_chunk.py
python step3_index.py
python step4_query.py      # 试试你自己的问题
python step5_eval.py        # 替换 questions.json 中的问题为你自己的
```

## 5.2 文档格式要求

你的 Markdown 文档应该包含元数据行（放在标题下方）：

```markdown
# 文档标题

> 版本：v2.0 | 更新日期：2024-08-01 | 制定部门：人力资源部 | 适用范围：全体员工

## 第一个章节
...
```

脚本会自动提取这行的版本、日期、部门信息用于索引。

## 5.3 调参指南

以下参数在 `config.py` 中调整：

| 参数 | 默认值 | 何时调大 | 何时调小 |
|------|--------|----------|----------|
| `CHUNK_SIZE` | 800 | 文档段落较长 | 需要更精细的定位 |
| `CHUNK_OVERLAP` | 150 | 关键信息频繁被切开 | 冗余过多 |
| `RETRIEVAL_TOP_K` | 10 | 知识库很大 (>1000块) | 追求更低延迟 |
| `FINAL_TOP_K` | 5 | 模型上下文窗口大 | 减少噪声 |
| `VECTOR_WEIGHT` | 0.7 | 用户问法变化多 | 精确匹配更重要 |

## 5.4 从 Demo 到生产的改进清单

| Demo 阶段（rag-demo） | 生产阶段 |
|------------------------|----------|
| Markdown 文件 | 支持 PDF / Word / Confluence / 飞书 |
| 本地 ChromaDB | Milvus / Qdrant / pgvector |
| jieba + TF-IDF | Elasticsearch / Meilisearch |
| 单机 Python 脚本 | API 服务 + Web 界面 + 权限系统 |
| 20 条手工评测 | 50~200 条评测集 + 线上反馈自动化 |
| 手动运行 | 定时重新索引 + CI/CD 评测流水线 |

---

# 附录：核心要点速查表

## A. 会议金句（记住这三句话就够了）

> 1. 「向量搜索不是万能的，它很擅长找语义相似，但不擅长处理版本号、日期、部门、权限这些精确条件。」
>    → **所以必须：向量 + 关键词 + 元数据，三种索引同时用。**

> 2. 「企业 AI 知识库的核心指标，不是回答的多像人，而是回答的能不能被验证。」
>    → **所以必须：每条回答强制标注来源文档 + 更新日期。**

> 3. 「AI 知识库不是替代知识管理，它是在逼公司重新做知识管理。」
>    → **所以必须：先把文档治理清楚（准入/去重/过期/权限），再建知识库。**

## B. 四层架构检查清单

- [ ] **数据层**：过期/草稿已剔除，重复已合并，冲突已标记，元数据已提取
- [ ] **索引层**：向量索引 + 关键词索引 + 元数据索引均已建立
- [ ] **推理层**：系统提示词约束了不编造、标注来源、高风险不下结论
- [ ] **反馈层**：收集了点赞/点踩/追问数据，维护了评测集

## C. 场景选择检查清单

- [ ] 使用频率足够高（每天有人问）
- [ ] 风险可控（答错了不会造成重大损失）
- [ ] 文档相对稳定（不频繁变更）
- [ ] 文档质量尚可（有基本的结构和元数据）

## D. 上线前检查清单

- [ ] 评测集覆盖率 > 80%（覆盖了 80% 的高频问题类型）
- [ ] Hit Rate > 85%（Top-3 能找到正确答案）
- [ ] 系统提示词已包含「不知为不知」约束
- [ ] 每个回答都标注了来源
- [ ] 过期文档有自动/手动下线机制
- [ ] 权限过滤在检索阶段而非回答阶段执行

---

*本指南于 2026 年 8 月 11 日基于当日会议纪要及 `rag-demo` 项目完整跑通经验编写。理论框架来自会议分享，工程细节来自实际踩坑修复。可作为一个独立的企业知识库搭建模板复用。*
