# DocLens Final

DocLens 是面向课程讲义、论文 PDF、扫描页截图和 PPT 导出材料的多模态文档理解问答系统（课程题目 3：文档理解 + 多模态检索问答系统）。系统把正文、页面截图、页面摘要、图表、表格和公式统一抽象为 evidence item，问答结果返回页码、evidence ID、引用自检和可点击证据链。在单文档问答之上支持多项目管理与 NotebookLM 式的跨文档（项目级）问答。

## 项目概况

- **版本**：v1.3.0（聚焦题目 3 核心闭环 + 扩展到 1000 样本公开评测）
- **架构**：FastAPI + SQLite + React + Vite
- **代码规模**：后端 32 个 Python 文件约 7,500 行，前端约 1,440 行 TypeScript/TSX + 约 3,700 行 CSS
- **测试覆盖**：52 个单元测试，100% 通过
- **API 路由**：26 个 route handler，覆盖项目/会话管理、文档管理、单文档/跨文档问答和评测摘要
- **正式评测**：ChartQA + DocVQA 公开样本，真实远程 API 调用；多模态 RAG 1000 样本综合得分 95.87/100

> 本版本把项目聚焦到题目 3 的核心闭环。早期版本中面向答辩的附加交付工具（课程总览、洞察、复习包、概念图、答辩简报、交付审计等）已移除，相关 API 与前端入口一并清理，使系统职责更聚焦、更易维护。

## 目录结构

```text
doclens-final/
├── backend/            FastAPI 后端、SQLite 仓储、文档处理和 RAG 服务
│   ├── app/
│   │   ├── api/            API 路由（routes.py）
│   │   ├── core/           配置管理（config.py）、崩溃安全缓存写入（jsonio.py）
│   │   ├── db/             SQLite 仓储层（repository.py + session.py，10 张表）
│   │   ├── services/       核心业务逻辑
│   │   │   ├── evaluation/     评测结果格式化（reporting.py）
│   │   │   ├── evidence/       证据构建（builder.py）
│   │   │   ├── indexing/       向量检索（单文档 + 跨文档统一检索）
│   │   │   ├── ingestion/      文档解析（PDF/图片/PPT）
│   │   │   ├── models/         模型网关（Qwen/OpenAI/Gemini）+ 提示词
│   │   │   ├── qa/             问答（answerer.py 单文档 / project_answerer.py 跨文档）
│   │   │   ├── _common.py      共享工具
│   │   │   └── schemas.py      数据结构定义
│   │   └── workers/        后台解析任务（document_worker.py）
│   ├── tests/          单元测试（test_core.py，52 个用例）
│   └── requirements.txt
├── frontend/           React + Vite 前端（NotebookLM 风格双栏布局）
│   ├── src/
│   │   ├── components/     NotebookLMLayout 主组件
│   │   ├── api.ts          API 客户端
│   │   ├── notebookConfig.ts  布局配置与小工具函数
│   │   ├── types.ts        类型定义
│   │   ├── App.tsx / main.tsx  入口
│   │   └── styles/         notebooklm.css 等样式
│   ├── dist/               构建产物（后端优先服务此目录，不提交）
│   └── package.json
├── docs/               最终报告和演示脚本
│   ├── final_report.md     最终报告正文
│   └── demo_script.md      现场演示流程
├── evaluation/         评测脚本、题集和结果
│   ├── scripts/
│   │   ├── run_evaluation.py                  自建题集回归评测
│   │   ├── download_public_vqa_samples.py     下载 ChartQA/DocVQA 公开样本
│   │   ├── prepare_public_vqa_documents.py    批量上传并 prepare 公开样本
│   │   ├── evaluate_public_vqa_real_model.py  多模态 RAG 真实远程 API 评测
│   │   ├── evaluate_public_vqa_direct_vlm.py  直连 VLM（无 RAG）基线评测
│   │   ├── backend_contract.py / check_backend_contract.py  后端契约检查
│   │   └── check_frontend.py                  前端功能检查
│   ├── datasets/
│   │   ├── sample_questions.json              自建题集（15 题）
│   │   └── public_vqa/                        ChartQA + DocVQA 公开样本（30/100/500 each）和图片
│   └── results/
│       └── public_vqa/                        真实 API 评测 CSV/Markdown/document map
├── samples/            内置样例 PDF（演示文档 + 课程作业说明）
├── storage/            运行时数据（.gitignore）
├── .env.example        环境变量样例
├── pytest.ini          测试配置
└── README.md
```

## 快速启动

### 1. 安装依赖并构建前端

```powershell
cd doclens-final\frontend
npm install
npm run build

cd ..\backend
python -m pip install -r requirements.txt
```

构建产物在 `frontend/dist/`，本仓库默认不提交该目录。

### 2. 启动后端

```powershell
cd doclens-final\backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8010
```

浏览器打开 `http://127.0.0.1:8010`。后端优先服务 `frontend/dist/index.html`；没有 `dist/` 时回退到 `frontend/index.html`，该回退仅适合配合 Vite 开发服务调试。

## 配置

可以复制 `.env.example` 为 `.env`，也可以在网页右上角 Settings 临时输入 API Key、RAG URL 和多模态 URL。API Key **不写入 SQLite**，也不会保存到任务参数。

### 主要环境变量

| 变量名 | 可选值 | 默认值 | 说明 |
|--------|--------|--------|------|
| `DOCLENS_PROVIDER` | `qwen` / `openai` / `gemini` | `qwen` | LLM 服务商 |
| `QWEN_API_KEY` | - | - | 阿里云 DashScope API Key |
| `OPENAI_API_KEY` | - | - | OpenAI API Key |
| `GEMINI_API_KEY` | - | - | Google Gemini API Key |
| `QWEN_RAG_BASE_URL` / `OPENAI_RAG_BASE_URL` / `GEMINI_RAG_BASE_URL` | URL | 同 provider 默认 Base URL | RAG 问答与 embedding 接口地址 |
| `QWEN_VISION_BASE_URL` / `OPENAI_VISION_BASE_URL` / `GEMINI_VISION_BASE_URL` | URL | 同 provider 默认 Base URL | 多模态视觉理解接口地址 |
| `QWEN_EMBEDDING_BASE_URL` / `OPENAI_EMBEDDING_BASE_URL` / `GEMINI_EMBEDDING_BASE_URL` | URL | RAG Base URL | 独立 embedding 接口地址（可选） |
| `DOCLENS_MAX_PAGES` | 1-1000 | 200 | 单次解析页数上限 |
| `DOCLENS_TOP_K` | 2-12 | 6 | 单文档问答召回证据数量（跨文档默认 8）|
| `DOCLENS_USE_VISUAL_API` | `true` / `false` | `true` | 是否调用视觉理解 API |
| `DOCLENS_USE_API_EMBEDDINGS` | `true` / `false` | `true` | 是否调用 API embedding |
| `DOCLENS_MAX_UPLOAD_MB` | 1-500 | 50 | 上传文件大小上限（MB）|
| `DOCLENS_RENDER_ZOOM` | 0.5-3.0 | 1.8 | PDF 渲染缩放倍率 |

默认模型：Provider `qwen`，问答模型 `qwen3.7-plus`，embedding 模型 `qwen3-vl-embedding`。

### 兜底模式

未配置 API Key 时仍可运行：

- ✅ PDF 解析、文本 evidence、规则 bbox
- ✅ 本地 hashing embedding 检索
- ✅ 模板回答
- ❌ 视觉理解（降级为基于文本的摘要）
- ❌ LLM 生成回答

适合现场演示兜底或离线开发。**注意：正式多模态评测结论必须使用真实远程模型**，兜底模式不能作为评测结果。

### PPT/PPTX 导入

依赖本机 LibreOffice。没有 LibreOffice 时可先手动导出 PDF 再上传。

## 核心能力

### 多项目管理

- **创建项目**：可创建多个命名项目，每个项目有独立文档库
- **项目隔离**：不同项目的文档完全隔离，提问时只在当前项目内检索
- **项目切换**：前端左侧快速切换项目
- **默认项目**：系统自动创建 `default` 项目，已有文档自动归属默认项目

### 项目会话与跨文档问答

NotebookLM 式的 notebook 级问答：以项目为资料库单位，项目会话默认覆盖当前项目内全部 `ready` 文档。同一项目内可创建多个对话，每个对话有独立历史。

- **统一检索**：查询向量只计算一次，项目内全部 ready 文档的证据统一打分排序（`POST /api/projects/{project_id}/ask`，默认 top_k=8）
- **来源覆盖保证**：对照类问题（"A 文档是否满足 B 文档的要求"）关键词常偏向一份文档，检索层保证每份有索引的文档至少贡献 2 条证据，避免另一份文档完全缺席
- **来源标注**：回答用《文件名》标注结论来源，引用格式 `[第 N 页，证据 id]`，引用自检与行内引用点击定位在跨文档场景同样生效；证据卡带来源文档前缀
- **连续上下文**：同一会话后续提问会带上最近历史问答；新建会话从空上下文开始
- **会话命名**：新会话默认名"新对话"，第一次提问后调用聊天模型自动生成标题；用户可手动重命名，后续提问不覆盖手动标题
- **会话管理**：支持新建、重命名、删除对话；删除会话同时删除该会话下的项目问答历史
- **历史持久化**：跨文档问答写入独立的 `project_qa_messages` 表，`GET /api/projects/{project_id}/messages?session_id=...` 回放当前会话

### 文档处理

- **支持格式**：PDF、PNG/JPG/WEBP 图片，PPT/PPTX（自动转 PDF）
- **页面处理**：PyMuPDF 渲染页面 PNG（缩放 1.8），抽取 PDF 原生文本，标记扫描页
- **持久化**：SQLite 保存 documents、pages、evidence、embeddings、jobs 和问答历史

### Evidence RAG

统一检索六类证据：

1. **text**：PDF 原生文本块（按段落优先、最长 720 字符分块）
2. **page_summary**：页面级视觉摘要
3. **chart / figure**：图表和图形
4. **table**：表格
5. **formula**：公式
6. **page_image**：页面截图（扫描页或无文本页）

### 三种检索模式

系统在 API 与评测层保留 text / summary / multimodal 三种检索模式，用于对比纯文本 RAG 与多模态 RAG 的效果差异：

| 模式 | 证据范围 | 适用场景 |
|------|---------|---------|
| **text** | 仅 PDF 原生文本 | 纯文本 RAG 基线 |
| **summary** | 文本 + 页面摘要 | 需要页面级概览 |
| **multimodal** | 全部六类证据 | 图表/表格/公式问答、扫描件、多模态理解 |

> 当前前端 UI 默认以 **multimodal** 模式问答（NotebookLM 体验聚焦于"看图+看文档"的资料库问答）。三模式对比通过评测脚本对 `POST /api/documents/{id}/ask` 传不同 `mode` 参数完成，见"评测"一节。

### 定位闭环

- 规则识别的图表、表格、公式使用 PDF 文本块坐标生成归一化 bbox
- 回答中的行内引用、证据卡、证据缩略图点击均可打开**页面查看器**：在页面渲染图上按 bbox 框选高亮该元素，无 bbox 的证据定位到整页
- 回答中嵌入页码、evidence ID、类型标签

### 引用自检

`citation_audit` 验证回答中的页码和 evidence ID 是否来自本次检索的 top-k evidence，返回状态 `passed / warning / missing`，降低生成式回答的幻觉风险。

### 前端界面

采用 **NotebookLM 风格双栏暗色布局**，顶栏含 DocLens 品牌、题目 3 徽标、公开测评入口和 Settings：

- **左侧边栏**：顶部项目工具栏（项目下拉选择、项目搜索、新建项目、上传文档），下方「文档」「会话」两个可切换标签页
  - **文档标签**：就绪/处理中状态徽标 + 当前项目文档列表，点击文档打开预览弹窗，可删除文档
  - **会话标签**：当前项目的对话列表，支持新建、切换、重命名、删除
- **右侧主区（Chat）**：当前会话的连续多模态问答；回答中的 `[第 N 页，证据 …]` 引用渲染为可点击徽标；附带证据图片缩略图
- **弹窗**：
  - **文档预览弹窗**：页面渲染图 + 证据列表
  - **单条证据弹窗**：点击聊天中的行内引用或证据卡，在页面渲染图上按 bbox 框选高亮该元素（无 bbox 时定位整页）
  - **公开测评弹窗**：展示最近一次 ChartQA/DocVQA 评测结果
- **项目级默认检索**：聊天默认检索当前项目内全部 ready 文档，证据卡显示来源文档名；左侧选中文档只影响预览，不限制问答范围
- **建议问题**：文档解析完成后按该文档的证据生成（带页码和图表/表格称呼）；项目有多份 ready 文档时展示跨文档对照类建议问题

## API 概览

### 基础与资料库

| Method | Path | 用途 |
| --- | --- | --- |
| GET | `/api/health` | 后端状态和默认模型配置 |
| GET | `/api/samples` | 内置样例可用性 |
| GET | `/api/projects` | 项目列表 |
| POST | `/api/projects` | 创建新项目 |
| GET | `/api/projects/{project_id}` | 项目详情和文档数量 |
| PATCH | `/api/projects/{project_id}` | 重命名项目或更新描述 |
| DELETE | `/api/projects/{project_id}` | 删除非默认项目及其文档 |
| GET | `/api/projects/{project_id}/sessions` | 当前项目的会话列表 |
| POST | `/api/projects/{project_id}/sessions` | 新建项目会话 |
| PATCH | `/api/projects/{project_id}/sessions/{session_id}` | 重命名项目会话 |
| DELETE | `/api/projects/{project_id}/sessions/{session_id}` | 删除项目会话及其消息 |
| POST | `/api/projects/{project_id}/ask` | 跨文档问答：项目内全部 ready 文档统一检索并生成带来源的回答 |
| GET | `/api/projects/{project_id}/messages` | 项目会话历史回放，可传 `session_id` |
| GET | `/api/documents` | 所有文档（带 `project_id` 参数可过滤） |
| POST | `/api/documents/sample` | 载入样例 |
| POST | `/api/documents/upload` | 上传 PDF、图片或 PPTX（指定 `project_id`）|
| DELETE | `/api/documents/{document_id}` | 删除文档及其页面、证据、索引和任务 |

### 单文档处理与问答

| Method | Path | 用途 |
| --- | --- | --- |
| GET | `/api/documents/{document_id}` | 文档详情、页面、证据、任务和历史 |
| POST | `/api/documents/{document_id}/prepare` | 启动后台解析任务 |
| GET | `/api/documents/{document_id}/status` | 文档和最新任务状态 |
| GET | `/api/documents/{document_id}/pages` | 页面列表 |
| GET | `/api/documents/{document_id}/evidence` | 证据列表，可按 page 和 mode 过滤 |
| POST | `/api/documents/{document_id}/ask` | 检索问答，返回答案、证据、检索画像和引用自检；接受 `mode=text/summary/multimodal` |
| GET | `/api/documents/{document_id}/messages` | 问答历史和 answer trace 回放 |

### 评测摘要

| Method | Path | 用途 |
| --- | --- | --- |
| GET | `/api/evaluation/latest` | 最近一次评测摘要（读取最新公开 VQA 多模态评测结果）|
| GET | `/api/evaluation/latest/markdown` | 同上，纯文本 Markdown |

## 评测

### 自建题集回归（开发自检）

```powershell
cd doclens-final
python evaluation\scripts\run_evaluation.py --base-url http://127.0.0.1:8010 --dataset evaluation\datasets\sample_questions.json
```

结果写入 `evaluation/results/`。这一路径用于自建题集回归；正式外部结论以下面的公开 VQA 评测为准。

### 公开 ChartQA / DocVQA 真实模型评测

按题目 3 要求，在公开数据集上真实调用远程 API，不使用本地 embedding 作为正式结果。题集已备好 30 / 100 / 500（each）三档。

```powershell
cd doclens-final

# 1. 下载公开样本和图片
python evaluation\scripts\download_public_vqa_samples.py --count 500

# 2. 多模态 RAG 评测（上传、prepare、远程 embedding + 视觉问答）
python evaluation\scripts\evaluate_public_vqa_real_model.py --base-url http://127.0.0.1:8010 --dataset evaluation\datasets\public_vqa\chartqa_docvqa_500_each.json --use-api-embeddings

# 3. 直连 VLM（无 RAG）基线，用于对比
python evaluation\scripts\evaluate_public_vqa_direct_vlm.py --dataset evaluation\datasets\public_vqa\chartqa_docvqa_100_each.json --limit-per-dataset 50

# 复用已上传文档与 evidence，只重跑问题（优化提示词/评分后）
python evaluation\scripts\evaluate_public_vqa_real_model.py --base-url http://127.0.0.1:8010 --dataset evaluation\datasets\public_vqa\chartqa_docvqa_500_each.json --use-api-embeddings --reuse-document-map evaluation\results\public_vqa\<document_map>.json
```

Provider `qwen`，问答模型 `qwen3.7-plus`，embedding 模型 `qwen3-vl-embedding`。

#### 结果 1：多模态 RAG（主结果，1000 样本）

`evaluation/results/public_vqa/public_vqa_real_model_500_each_multimodal_combined_20260617_044354.md`

| Dataset | 有效 N | 排除的 API 失败 | Answer | Citation | Score/100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| chartqa | 499 | 1 | 0.920 | 0.984 | 93.95 |
| docvqa | 499 | 1 | 0.971 | 0.998 | 97.79 |
| **overall** | **998** | **2** | **0.946** | — | **95.87** |

（2 条为远程连接失败的 provider/API 异常，不计入有效样本。）

#### 结果 2：纯文本 RAG vs 多模态 RAG（消融，各 30 题）

`evaluation/results/public_vqa/public_vqa_real_model_20260616_194901.md`

| Dataset | Mode | N | Answer | Citation | Vision API | Score/100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| chartqa | text | 30 | 0.000 | 0.000 | 0.000 | 0.00 |
| chartqa | multimodal | 30 | 0.833 | 1.000 | 1.000 | 88.33 |
| docvqa | text | 30 | 0.000 | 0.000 | 0.000 | 0.00 |
| docvqa | multimodal | 30 | 0.900 | 1.000 | 1.000 | 93.00 |

这轮公开样本是图片型输入，没有 PDF 原生文本 evidence，因此严格 text baseline 返回"无可用证据"得 0 分；multimodal 模式全部通过 `vision_api` 证据回答。这正面体现了题目 3 要求的"纯文本 RAG 与多模态 RAG 的效果差异"。

#### 结果 3：直连 VLM（无 RAG）基线（各 50 题）

`evaluation/results/public_vqa/public_vqa_direct_vlm_50_each_combined_20260617_020352.md`

| Dataset | N | Accuracy | Avg Latency ms |
| --- | ---: | ---: | ---: |
| chartqa | 50 | 0.940 | 21,346 |
| docvqa | 50 | 0.980 | 6,542 |
| overall | 100 | 0.960 | 13,944 |

直连 VLM 把整页图片直接交给视觉模型回答，不走检索。它与多模态 RAG 结果接近（RAG 略低），说明：单图片 VQA 场景下检索环节增益有限；多模态 RAG 的核心价值在于多页/多文档场景下的证据定位、来源标注和引用可追溯，而不是单图准确率。

### 评分方法

公开 VQA 评测使用可复现的自动评分：

- **Answer**：两层评分。规则做快速预判（ChartQA 宽松数值准确率，处理百分号/比例、Yes/No 中英文、字符串归一化；DocVQA 用 gold answer 包含关系、时间等价和 ANLS 归一化）；再由 **Qwen 多模态 vision judge 看图复核**——裁判同时读原图、问题、gold answer 和系统回答，**裁判分与规则分不一致时以裁判分为准**。多模态答案的对错最终由真正看图的多模态模型裁定，不是字符串匹配。
- **Citation**：回答引用是否通过引用自检
- **Evidence available**：是否检索到可用证据
- **Vision API**：本次回答是否实际使用 `vision_api` evidence
- **总分**：`score_100 = answer_score*70 + citation_pass*15 + evidence_available*10 + vision_api_used*5`

## 交付前自检

```powershell
cd doclens-final

# 1. 单元测试（52 个）
python -m pytest -q

# 2. 语法检查
python -m compileall backend\app evaluation\scripts

# 3. 后端契约检查
python evaluation\scripts\check_backend_contract.py --base-url http://127.0.0.1:8010
```

`check_backend_contract.py` 会检查 `/openapi.json` 是否包含前端和评测脚本所需接口。如果提示缺少路由，通常是 `8010` 端口还连着旧后端进程，请重启当前代码版本或换端口。

## 技术栈

### 后端

- **框架**：FastAPI 0.135.x
- **数据库**：SQLite（python-multipart）
- **PDF 处理**：PyMuPDF 1.26.x
- **图像处理**：Pillow 11.x
- **向量计算**：numpy 2.x
- **HTTP 客户端**：requests 2.32.x
- **测试**：pytest 8.x

### 前端

- **框架**：React 19.2.0
- **构建工具**：Vite 8.x
- **UI 图标**：lucide-react
- **开发语言**：TypeScript 5.9.x

### 部署

- **运行环境**：Python 3.11+
- **前端构建**：首次运行或前端改动后执行 `cd frontend && npm install && npm run build`
- **启动方式**：`uvicorn app.main:app --host 127.0.0.1 --port 8010`
- **前端集成**：FastAPI 直接 serve `frontend/dist/`，`dist/` 为本地生成产物，不建议提交

## 常见问题

**Q: 评测分数是不是只靠字符串归一化算的？**  
A: 不是。规则归一化只是快速预判，多模态答案的正确性最终由 Qwen 多模态 vision judge 看原图复核裁定（同时读图、问题、gold answer 和系统回答），裁判分与规则分不一致时以裁判分为准。可在结果 CSV 的 `rule_answer_score` / `judge_answer_score` / `judge_verdict` 字段逐题审计。

**Q: 上传文档后状态一直是 processing？**  
A: 检查后端日志，可能是视觉 API 调用失败。可在 Settings 填入有效 Key、RAG URL 和多模态 URL；API 失败时系统会自动降级，不会阻断基础检索演示。

**Q: 为什么 text 模式在公开 VQA 评测中是 0 分？**  
A: ChartQA/DocVQA 样本是图片型输入，没有 PDF 原生文本 evidence。text 模式被严格限制为只看文本，所以无法回答；multimodal 模式通过 `vision_api` 证据完成回答，这是预期结果，用于对比纯文本 RAG 与多模态 RAG。

**Q: 多模态 RAG 比直连 VLM 略低正常吗？**  
A: 正常。单图片 VQA 下检索增益有限。多模态 RAG 的价值在多页/多文档的证据定位、来源标注和引用自检，这是直连 VLM 不具备的。

**Q: 优化提示词或评分逻辑后需要重新上传文档吗？**  
A: 不需要。只要之前的 document map 对应文档仍在数据库中且状态为 ready，可用 `--reuse-document-map` 复用已上传文档、视觉 evidence 和远程 embedding，直接重跑问题。

**Q: PPT 导入失败？**  
A: 需要安装 LibreOffice，或手动将 PPT 导出为 PDF 再上传。

**Q: 为什么不用 PostgreSQL？**  
A: SQLite 足够本地演示和课程项目，表结构预留了迁移边界。生产环境可迁移到 PostgreSQL + pgvector。

## 许可

本项目为课程作业，仅供学习和演示使用。

---

**版本**：v1.3.0  
**最后更新**：2026-06-17
