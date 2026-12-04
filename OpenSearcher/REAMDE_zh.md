# Deep-KGQA: 基于知识图谱的深度搜索QA数据生成系统

[English](README.md) | 简体中文

## 📖 项目简介

Deep-KGQA 是一个用于构造 **Deep Search** 训练数据的自动化系统。它从 Wikidata 知识图谱出发，构建复杂的推理 DAG（有向无环图），并结合 Wikipedia 内容，生成需要多跳推理的高质量问答对。

### 核心目标

生成的问答数据具有以下特点：
- 🔗 **多跳推理**：问题答案需要通过多个实体关系链条推导
- 🔍 **工具使用必要性**：问题足够模糊，AI 无法仅凭内部知识回答，必须使用搜索工具
- 🎭 **实体模糊化**：中间实体被描述性语言替代，增加搜索难度
- 📊 **可追溯性**：保留完整的推理路径和知识图谱结构

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Deep-KGQA 数据生成流水线                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  输入: seed_entities.jsonl (种子实体列表)                            │
│                    ↓                                                │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ 阶段1: DAG 生成 (graph_builder.py)                          │   │
│  │   • 从种子实体出发查询 Wikidata                              │   │
│  │   • 构建识别集 (Distinguishing Set)                         │   │
│  │   • 递归扩展形成推理 DAG                                     │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                    ↓ 输出: dag/{qid}.json                          │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ 阶段2: Wikipedia 内容获取 (wikipedia_fetcher.py)            │   │
│  │   • 为 DAG 中的实体获取 Wikipedia 文本                       │   │
│  │   • 支持本地服务 / 公网 API 两种模式                         │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                    ↓ 输出: wiki_pedia/{qid}.text                   │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ 阶段3: QA 生成 (qa_generate.py)                             │   │
│  │   3.1 实体描述生成 (Item Description)                       │   │
│  │       • 按拓扑排序处理 DAG 节点                              │   │
│  │       • 结合祖先上下文生成描述                               │   │
│  │   3.2 Base Query 生成                                       │   │
│  │       • 基于图结构生成多跳问题                               │   │
│  │   3.3 Fuzzy Query 生成                                      │   │
│  │       • 对问题进行模糊化处理                                 │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                    ↓ 输出: fuzzy_query/{qid}.json                  │
│                                                                     │
│  最终输出: 包含推理路径、实体描述、模糊化问题的 JSON 文件            │
└─────────────────────────────────────────────────────────────────────┘
```

## 📁 项目结构

```
deep-kgqa/
├── config/                     # 配置文件目录
│   ├── config.example.yaml     # 配置示例
│   └── env.example             # 环境变量模板
├── src/                        # 源代码
│   ├── engine_mp.py            # 🚀 主入口 (多进程版)
│   ├── engine.py               # 单线程/线程池版引擎
│   ├── config.py               # 配置管理
│   ├── graph_builder.py        # DAG 构建器
│   ├── graph.py                # 图数据结构
│   ├── dag.py                  # DAG 数据结构
│   ├── wikipedia_fetcher.py    # Wikipedia 获取器
│   ├── qa_generate.py          # QA 生成器
│   ├── prompt.py               # LLM Prompt 模板
│   └── utils/
│       ├── wikidata_utils.py   # Wikidata SPARQL 客户端
│       └── logger.py           # 日志系统
├── scripts/                    # 运行脚本
│   └── run.sh                  # 多进程引擎启动脚本
└── requirements.txt            # Python 依赖
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 安装依赖
pip install -r requirements.txt

# 复制配置文件
cp config/config.example.yaml config.yaml
cp config/env.example .env
```

### 2. 配置文件

编辑 `config.yaml`，关键配置项：

```yaml
# 数据存储根目录
project_root: '/path/to/your/data'

# Wikidata SPARQL 端点
wikidata:
  endpoint_url: 'https://query.wikidata.org/sparql'

# 代理配置 (访问公网时可能需要)
proxy:
  enabled: false
  url: 'http://your-proxy:port'

# Gemini API (用于 LLM 生成)
gemini:
  api_key: ''  # 在 .env 中设置 GEMINI_API_KEY 和 GEMINI_ENDPOINT

# QA 生成使用的 LLM
qa_generation:
  description_use_gemini: true   # 描述生成使用 Gemini
  fuzzy_use_gemini: true         # 模糊化使用 Gemini
```

运行命令时请从仓库根目录启动。图构建依赖 `data/` 中的 `pid2label.json`、`pid2label_filtered.json`、`concept.json` 和 `prop_freq_less_than_3M.json`，需自行准备。

### 3. 准备种子实体

可以使用仓库自带的 `data/seed_test_rare.jsonl`，也可以按下面的格式创建自己的种子文件：

```jsonl
{"qid": "Q937", "label": "Albert Einstein"}
{"qid": "Q76", "label": "Barack Obama"}
{"qid": "Q60", "label": "New York City"}
```

### 4. 运行

```bash
# 完整流程: DAG → Wikipedia → QA
./scripts/run.sh --mode full --input data/seed_test_rare.jsonl --config_path config.yaml

# 仅生成 DAG
./scripts/run.sh --mode dag --input data/seed_test_rare.jsonl -c config.yaml

# 从已有 DAG 生成 QA
./scripts/run.sh --mode qa --dag-dir /path/to/dag/dir -c config.yaml
```

## ⚙️ 配置系统详解

### 配置加载优先级 (从低到高)

1. **YAML 配置文件** - 基础配置
2. **.env 文件** - 敏感信息 (API Key 等)
3. **环境变量** - 运行时覆盖

### 支持环境变量覆盖的配置

| 环境变量 | 对应配置 | 说明 |
|----------|----------|------|
| `GEMINI_ENDPOINT` | `gemini.url` | 支持 generateContent 请求和 api-key 请求头的服务地址 |
| `GEMINI_API_KEY` | `gemini.api_key` | Gemini API 密钥 |
| `PROXY_URL` | `proxy.url` | 代理地址 |
| `PROXY_ENABLED` | `proxy.enabled` | 是否启用代理 |
| `WIKIDATA_ENDPOINT` | `wikidata.endpoint_url` | SPARQL 端点 |
| `DAG_WORKERS` | `concurrency.dag_generation_workers` | DAG 并发数 |
| `WIKI_WORKERS` | `concurrency.wikipedia_workers` | Wikipedia 并发数 |
| `QA_WORKERS` | `concurrency.qa_generation_workers` | QA 并发数 |
| `LOG_LEVEL` | `logging.level` | 日志级别 |

### 使用自定义 .env 文件

在 YAML 配置中指定：

```yaml
dot_env: '/path/to/your/.env'
```

## 📊 输出数据格式

### fuzzy_query/{qid}.json (最终输出)

```json
{
  "dag_file": "dag/Q937.json",
  "reasoning_path": [
    ["Entity A", "relation", "Entity B"],
    ["Entity B", "relation", "Entity C"]
  ],
  "entity_info": {
    "Entity A": {
      "qid": "Q123",
      "is_expanded": true,
      "generated_description": "..."
    }
  },
  "expanded_nodes": ["Q123", "Q456"],
  "leaf_nodes": ["Q789"],
  "answer_entity": "Albert Einstein",
  "answer_qid": "Q937",
  "final_complex_query": "这是一个需要多跳推理的复杂问题...",
  "base_query_reference": "原始问题...",
  "dot_format": "digraph { ... }"
}
```

## 🔧 核心组件说明

### DAG 构建器 (graph_builder.py)

支持三种搜索策略：
- **DFS** (深度优先): 快速生成深层链条
- **BFS** (广度优先): 根部更丰满的图
- **Hybrid** (混合): 前几层 BFS，后续 DFS

关键参数：
```yaml
dag:
  min_chain_length: 2          # 最小链长
  default_max_chain_length: 5  # 最大链长
  search_strategy: 'hybrid'    # 搜索策略
  hybrid_bfs_limit: 2          # BFS 深度限制
  strict_mode: true            # 严格模式 (验证识别集唯一性)
```

### QA 生成器 (qa_generate.py)

三阶段生成流程：
1. **Item Description**: 为每个扩展节点生成描述，包含祖先上下文
2. **Base Query**: 基于图结构生成多跳问题
3. **Fuzzy Query**: 对问题进行模糊化 (时间范围化、关系泛化)

### Prompt 设计 (prompt.py)

- `ITEM_DESCRIPTION_PROMPT`: 实体描述生成
- `QUERY_GENERATE_PROMPT`: 基础问题生成
- `QUERY_FUZZY_PROMPT`: 问题模糊化

## 📈 并发控制

使用 Python `ProcessPoolExecutor` 实现多进程并行：

```yaml
concurrency:
  dag_generation_workers: 10   # DAG 生成并发
  wikipedia_workers: 5         # Wikipedia 获取并发
  qa_generation_workers: 10    # QA 生成并发
```

## 🐛 常见问题

### Q: 配置文件找不到？

确保：
1. 配置文件路径正确
2. 使用 `--config_path` 或 `-c` 参数指定
3. 或设置环境变量 `CONFIG_PATH`

### Q: Wikidata 查询超时？

尝试：
1. 使用本地 Wikidata 服务
2. 调低并发数 (`dag_generation_workers`)
3. 增加超时时间 (`wikidata.timeout`)

### Q: 如何跳过已完成的任务？

系统默认跳过已存在 `fuzzy_query/{qid}.json` 的实体。



