# 医疗知识库问答系统

基于 RAG 的中文医疗知识问答与自动化评测系统。定位为**医学知识学习与参考工具**，不做诊断、不开处方。

![问答界面](image1.png)

![来源溯源](image2.png)

![评测界面](image3.png)

## 核心流程

用户提问后依次经过五个阶段：

1. **Query 改写**（qwen-turbo）：口语、错别字、多轮指代补全为标准医学检索式，并识别意图维度（疾病描述 / 典型症状 / 病因 / 推荐检查 / 治疗 / 就诊科室）
2. **双路召回**：原始 query 与改写 query 各走一遍「向量检索 top8 + BM25 top8」，合并去重
3. **CrossEncoder 重排**（bge-reranker-large）：重排后保留 top8 作为上下文
4. **生成**（qwen-plus）：严格基于检索到的疾病卡片作答，按需输出维度，并附来源标注
5. **来源溯源**：答案末尾列出引用疾病，点击徽章弹出原始疾病卡片全文

## 技术要点

| 模块 | 实现 |
|---|---|
| 分块 | 父子分块。父块为完整疾病卡片（全部字段），子块按 6 个高频维度拆分，长字段截断至 600 字 |
| 向量检索 | bge-small-zh-v1.5 + ChromaDB 持久化 |
| 关键词检索 | jieba 分词 + BM25Okapi |
| 重排 | bge-reranker-large，双路召回去重后重排保留 top8 |
| 维度感知 | 意图维度命中的卡片优先，但返回完整父块，不裁剪，避免跨维度事实丢失 |
| 按需输出 | 只输出用户询问的维度，不再固定输出概述/症状/检查/治疗/预防全量小节 |
| 来源溯源 | 答案中的来源标注统一抽出到末尾，渲染为可点击徽章，弹出原始卡片 |
| 评测 | RAGAS 四维指标，裁判模型 qwen-max；评测前剥离免责声明与来源标注，保证口径一致 |

## 数据

- 规模：8842 条疾病记录，去重后 8807 个唯一疾病名，含 562 条「综合征」类疾病
- 字段：每条最多 19 个字段。其中 `symptom`、`check`、`cure_department`、`cure_way`、`acompany`、`recommand_drug` 为字符串数组，等价于知识图谱中的边（疾病—症状 / —检查 / —科室 / —治疗 / —并发症 / —药物）
- 来源：公开医疗健康网站爬取后经知识图谱结构化生成，用于学习验证

## 快速开始

```bash
pip install -r requirements.txt
```

在项目根目录创建 `.env`：

```
DASHSCOPE_API_KEY=你的通义千问密钥
```

启动（首次运行会自动构建向量索引与 BM25 缓存，需要几分钟）：

```bash
streamlit run rag_system/ui/app.py
```

如需单独建索引：

```bash
python build_medical_index.py
```

模型权重首次会自动下载到 HuggingFace 缓存目录。若网络受限，可设置 `HF_ENDPOINT=https://hf-mirror.com`；已缓存时设置 `HF_HUB_OFFLINE=1` 可跳过联网检查。

## 项目结构

```
rag_system/
├── config.py                    # 模型、检索参数、界面样式
├── core/
│   ├── resources.py             # 模型与客户端加载
│   └── state.py                 # 核心数据结构
├── services/
│   ├── medical_loader.py        # 数据加载与父子分块
│   ├── indexing.py              # BM25 引擎与索引缓存
│   ├── rag_pipeline.py          # 改写、召回、重排、生成主链路
│   ├── evaluation.py            # RAGAS 评测
│   └── document_processing.py   # 文档解析
└── ui/app.py                    # Streamlit 界面（问答与评测两个 Tab）
```

## 评测指标

同一评测集上的 RAGAS 四维结果（优化后）：

| 指标 | 结果 |
|---|---|
| context_precision | 55% – 59% |
| context_recall | 76% – 86% |
| faithfulness | 89% – 96% |
| answer_relevancy | 87% – 92% |

## 说明

- 系统仅输出知识库收录内容，无法回答时明确说明「根据现有知识库未收录该信息」，不做诊断、不开处方、不可替代面诊
- 数据来源为公开医疗健康内容，用于学习与技术验证；如需对外提供服务，应替换为合规授权数据源
