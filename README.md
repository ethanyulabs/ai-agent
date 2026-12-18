# Agent Gateway

Agent Gateway 提供一套 HTTP 接口和 `agw` 命令行，供开发者通过同一个网关调用 Anthropic 和 OpenAI 模型。

## 本地运行

需要 Python 3.12、uv 和 Docker Compose。复制示例配置后，自行设置调用方 token 和要使用的上游 key。

```sh
cp .env.example .env
docker compose up -d --build
curl -fsS http://127.0.0.1:8000/openapi.json
uv sync --frozen
```

Compose 在本机回环地址提供网关和 MySQL。首次初始化数据库时，MySQL 容器会执行 `migrations/001_init.sql`。使用旧表结构的本地库需先用 `docker compose down -v` 移除数据卷，再重建服务。此操作会删除已有的模版、run 和 trace。

| 变量 | 用途 |
| --- | --- |
| `GATEWAY_TOKENS` | 用逗号分隔的调用方 token |
| `DATABASE_URL` | MySQL 连接地址。Compose 设置容器内地址，本地试用也支持 `memory://` |
| `ANTHROPIC_API_KEY` | 调用 Anthropic 模型所用的 key |
| `OPENAI_API_KEY` | 调用 OpenAI 模型所用的 key |
| `MODELS_CONFIG` | 清单路径，默认为 `config/models.toml` |
| `AGW_URL` | CLI 的网关地址，默认为 `http://127.0.0.1:8000` |
| `AGW_TOKEN` | CLI 使用的调用方 token，设为 `GATEWAY_TOKENS` 中的一项 |

## 命令行

将 `AGW_TOKEN` 配到当前 shell 后执行以下命令。

```sh
uv run agw run --model opus --stream "介绍一下 Ada Lovelace"
uv run agw template create greeting --file greeting.txt
uv run agw template list greeting
uv run agw trace TRACE_ID
uv run agw cancel RUN_ID
```

`greeting.txt` 可包含 `{{role}}` 一类变量。调用时用 `--template greeting@1 --var role=翻译` 指定版本和变量，用 `--schema person.json` 要求 JSON Schema 输出。运行成功会在标准错误打印 run 和 trace ID，可用实际的 trace ID 替换示例中的 `TRACE_ID`。

取消进行中的调用时，可以从流式 HTTP 响应的 `X-Run-Id` 头读取 run ID，再在另一个终端运行 `agw cancel RUN_ID`。命令输出 run ID 及 `cancelling` 或 `cancelled` 状态。流式客户端断开时，网关会取消该次调用。

SSE 以 `run.start` 开始，每次上游尝试发出 `model.start`、零或多个 `model.delta` 和 `model.end`，模拟工具发出 `tool.start` 和 `tool.end`。收到取消请求后发出 `run.cancelling`。最后一个事件是 `run.complete`、`run.fail` 或 `run.cancel`。

调用时用 `model` 或 `--model` 指定模型注册名，默认清单提供 `opus`、`sonnet`、`sol` 和 `luna`。在 `config/models.toml` 的模型注册中用 `fallback_model` 配置兜底。默认 `opus` 兜底到 `sonnet`，`sol` 兜底到 `luna`。每次调用都可使用全部模拟工具。

在 `config/models.toml` 中维护上游模型、token 单价和限流配额，修改后重新构建并启动网关。配额按调用方 token 和请求的主模型计数，缺省为 60 秒 60 次。模版、run 和 trace 由 MySQL 持久化。

## 测试

```sh
uv run pytest
uv run ruff check .
docker compose up -d --wait mysql
TEST_DATABASE_URL=mysql://agw:agw@127.0.0.1:3306/agent_gateway_test uv run pytest tests/store -m mysql
docker compose down
```

MySQL 测试使用独立的 `agent_gateway_test` 库，并在每个测试前重建其中的三张表。默认测试套件模拟两家上游，无需配置上游 key。
