# 中文知识库工作台

上传文档，查看解析质量和切块边界，再决定是否入库。提问时可以切换检索策略，对照候选排序、引用原文与每轮用时。界面使用 React、TypeScript 和 Vite，FastAPI 在本机同时提供接口和构建好的网页。

[九个研发节点](docs/README.md) · [工作台说明](docs/09-可观测性与界面.md) · [向量库对比图表](docs/节点9向量库复测.md) · [代码规范](docs/代码规范.md)

## 启动

在项目根目录使用 Python 3.11 和 Node.js 22.16 或更新的兼容版本。首次安装可运行以下 PowerShell 命令。已有虚拟环境时跳过创建步骤，已有 `.env` 时保留原文件。

```powershell
if (-not (Test-Path .venv)) { py -3.11 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

也可用 `uv venv --python 3.11` 和 `uv pip install -r requirements.txt` 创建新环境。将使用到的密钥填入项目根目录的 `.env`，然后运行以下命令。

```powershell
.\scripts\start_web.ps1
```

启动脚本首次安装前端依赖，构建后在 [127.0.0.1:8765](http://127.0.0.1:8765/) 提供服务。保留该终端，按 Ctrl+C 停止服务。前端未变更时可加 `-SkipBuild`。修改 `.env` 后需要重启后端。其他平台可在根目录执行 `npm --prefix frontend ci`、`npm --prefix frontend run build` 和 `python -m uvicorn api.main:app --host 127.0.0.1 --port 8765`。

## 按需配置

| 环境变量 | 何时使用 |
| --- | --- |
| `ZHIPU_API_KEY` | 默认回答模型 `glm-5.3-flash`、摘要与可选的历史消歧。GLM 使用 low 档 |
| `DASHSCOPE_API_KEY` | 正式入库、向量查询、千问重排、问题页视觉复核和可选的千问回答。默认千问回答模型为 `qwen3.8-max`，关闭思考 |
| `MINERU_API_TOKEN` | PDF、Office、HTML 和图片等的官方 API 解析。HTML 走单独模型 |
| `QDRANT_API_KEY` | 选用要求鉴权的 Qdrant 服务时填写。默认使用本地 Chroma |

密钥只留在后端。上传外部解析、提交异常页复核与向量入库分别确认。问答会把问题及召回资料交给所选回答模型。资料应有相应的使用和外发授权。仅使用关键词检索时仍需回答模型。

## 从资料到回答

1. 在「文档管理」上传 TXT 或 Markdown 可先本地验证解析。其他支持格式按提示确认发送给 MinerU。核对质量、异常位置和解析正文，必要时对指定区域发起视觉复核。
2. 进入「切块预览」，选择结构感知、固定 Token 或法律条文。核对章节、来源位置、重叠与长度。点击确认入库后使用 `text-embedding-v4` 的 2,048 维向量。未确认的预览不会写入知识库。
3. 在「知识库问答」提问。默认向量和 BM25 各取 20 块，经 RRF 融合后最多保留 10 块。可从「检索策略」切换预设或打开高级设置。百炼无法连接时，已有资料可以选择「关键词优先」并使用 GLM。
4. 点击回答中的 S 编号查看本轮证据，再定位原文。「流程查看」可对比向量、BM25、融合和重排的候选名次，查看实际查询、首段用时、总耗时与模型用量。
5. 新建会话会隔离上下文。历史预算为 32,768 估算 Token，其中摘要最多 4,096。完整历史独立存档。回收站支持恢复，不会物理清除聊天和引用资料。

## 数据与代码

| 目录 | 内容 |
| --- | --- |
| `frontend/src`、`api` | 页面、流式问答、文档管理和会话接口 |
| `ingestion`、`infra` | 解析、质量门控、切块及 Chroma / Qdrant 适配器 |
| `retrieval`、`generation`、`memory`、`prompts` | 检索、生成、会话记忆和独立 Markdown 提示词 |
| `storage/` | 原件、解析结果、附件、切块与可复用评测工件 |
| `chroma_db/`、`chat_history/` | 本地向量库与会话。数据迁移前需单独备份 |
| `data/eval/`、`scripts/`、`test/` | 公开评测题、实验脚本和回归测试 |

Git 不提供完整的运行数据库和评测缓存。全新克隆需要导入自己的文档或恢复本地备份。切换向量库或维度时须准备匹配的集合和索引。详见[存储约定](docs/00-存储目录约定.md)。

## 回归测试

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s test -p "test_*.py"
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
```

工作台面向单机单进程使用。回答可能遗漏证据或读错表格，金额、日期和关键结论请打开引用核对。评测范围和已知问题见[生成与引用评测](docs/07-生成引用与拒答评测.md)。
