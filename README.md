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
uv run agw run "你好"
uv run agw run --model opus --stream "介绍一下 Ada Lovelace"
uv run agw template create greeting --file greeting.txt
uv run agw template list greeting
uv run agw trace TRACE_ID
uv run agw cancel RUN_ID
```

`greeting.txt` 可包含 `{{role}}` 一类变量。调用时用 `--template greeting@1 --var role=翻译` 指定版本和变量，用 `--schema person.json` 要求 JSON Schema 输出。运行成功会在标准错误打印 run 和 trace ID，可用实际的 trace ID 替换示例中的 `TRACE_ID`。

取消进行中的调用时，可以从流式 HTTP 响应的 `X-Run-Id` 头读取 run ID，再在另一个终端运行 `agw cancel RUN_ID`。命令输出 run ID 及 `cancelling` 或 `cancelled` 状态。流式客户端断开时，网关会取消该次调用。

SSE 以 `run.start` 开始，每次上游尝试发出 `model.start`、零或多个 `model.delta` 和 `model.end`，模拟工具发出 `tool.start` 和 `tool.end`。收到取消请求后发出 `run.cancelling`。最后一个事件是 `run.complete`、`run.fail` 或 `run.cancel`。

用 `model` 或 `--model` 指定模型注册名。省略时使用 `config/models.toml` 顶层的 `default_model`（默认是 `opus`）及该模型注册的 `fallback_model`。默认清单提供 `opus`、`sonnet`、`sol` 和 `luna`，其中 `opus` 兜底到 `sonnet`，`sol` 兜底到 `luna`。每次调用都可使用全部模拟工具。

自定义清单必须填写已注册的 `default_model`，否则网关启动失败。在清单中维护上游模型、token 单价和限流配额，修改后重新构建并启动网关。配额按调用方 token 和主模型计数，缺省为 60 秒 60 次。省略 `model` 的请求计入默认模型的配额。模版、run 和 trace 由 MySQL 持久化。

## curl 示例

使用与网关 `GATEWAY_TOKENS` 一致的调用方 token。发起 run 的响应头 `X-Run-Id` 和 `X-Trace-Id` 提供两个 ID（用 `-i` 查看），用它们替换路径中的 `RUN_ID` 和 `TRACE_ID`。Trace 的 `latency_ms` 表示从收到请求到 run 结束的毫秒数。

```sh
export AGW_TOKEN=local-example-token

# 200，按 default_model 运行
curl -i http://127.0.0.1:8000/v1/runs \
  -H "Authorization: Bearer $AGW_TOKEN" -H 'Content-Type: application/json' \
  -d '{"input": "你好"}'

# 200，显式指定 sonnet
curl -i http://127.0.0.1:8000/v1/runs \
  -H "Authorization: Bearer $AGW_TOKEN" -H 'Content-Type: application/json' \
  -d '{"model": "sonnet", "input": "你好"}'

# 200，流式返回 SSE 事件
curl -N -i http://127.0.0.1:8000/v1/runs \
  -H "Authorization: Bearer $AGW_TOKEN" -H 'Content-Type: application/json' \
  -d '{"input": "你好", "stream": true}'

# 200，查看 run 记录
curl -i http://127.0.0.1:8000/v1/runs/RUN_ID -H "Authorization: Bearer $AGW_TOKEN"

# 200，查看 trace 与 latency_ms
curl -i http://127.0.0.1:8000/v1/traces/TRACE_ID -H "Authorization: Bearer $AGW_TOKEN"

# 202，取消进行中的 run。已结束时返回 409 run_not_cancellable
curl -i -X POST http://127.0.0.1:8000/v1/runs/RUN_ID/cancel -H "Authorization: Bearer $AGW_TOKEN"

# 404 model_not_found
curl -i http://127.0.0.1:8000/v1/runs \
  -H "Authorization: Bearer $AGW_TOKEN" -H 'Content-Type: application/json' \
  -d '{"model": "ghost", "input": "你好"}'
```

## 测试

```sh
uv run pytest
uv run ruff check .
docker compose up -d --wait mysql
TEST_DATABASE_URL=mysql://agw:agw@127.0.0.1:3306/agent_gateway_test uv run pytest tests/store -m mysql
docker compose down
```

MySQL 测试使用独立的 `agent_gateway_test` 库，并在每个测试前重建其中的三张表。默认测试套件模拟两家上游，无需配置上游 key。

按「本地运行」启动网关并配置上游 key 后，运行验证脚本。

```sh
AGW_TOKEN=local-example-token uv run python scripts/verify.py
```

脚本会发起真实调用，前四步包含两次模型调用。默认模型的配额是 60 次，超过默认的 5 次预算时脚本跳过限流验证。要验证限流，可用小配额的清单启动网关并通过 `--manifest` 指向同一清单，也可调高 `--max-rate-limit-calls`。建议使用尚未耗尽配额的调用方 token。每次执行会在 `logs/` 下写一个日志文件。
