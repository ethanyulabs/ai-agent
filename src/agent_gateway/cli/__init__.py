import argparse
import json
import os
import sys

import httpx


def _parser():
    parser = argparse.ArgumentParser(prog="agw")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="调用模型")
    run.add_argument("--model")
    system = run.add_mutually_exclusive_group()
    system.add_argument("--prompt")
    system.add_argument("--template")
    run.add_argument("--var", action="append", default=[])
    run.add_argument("--schema")
    run.add_argument("--stream", action="store_true")
    run.add_argument("message")
    template = commands.add_parser("template", help="管理模版版本")
    actions = template.add_subparsers(dest="action", required=True)
    create = actions.add_parser("create")
    create.add_argument("name")
    create.add_argument("--file", required=True)
    actions.add_parser("list").add_argument("name")
    commands.add_parser("cancel", help="取消调用").add_argument("run_id")
    commands.add_parser("trace", help="查看调用用量").add_argument("trace_id")
    return parser


def _read_file(path):
    with open(path, encoding="utf-8") as source:
        return source.read()


def _run_body(args):
    body = {"input": args.message, "stream": args.stream}
    if args.model is not None:
        body["model"] = args.model
    if args.prompt is not None:
        body["prompt"] = args.prompt
    if args.template is not None:
        name, separator, version = args.template.partition("@")
        if not name:
            raise ValueError("template name is required")
        variables = {}
        for pair in args.var:
            key, equals, value = pair.partition("=")
            if not equals or not key:
                raise ValueError("--var requires KEY=VALUE")
            variables[key] = value
        body["template"] = {"name": name, "variables": variables}
        if separator:
            number = int(version)
            if number < 1:
                raise ValueError("template version must be positive")
            body["template"]["version"] = number
    elif args.var:
        raise ValueError("--var requires --template")
    if args.schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": json.loads(_read_file(args.schema))}
    return body


def _show_error(code, message):
    print(f"{code}: {message}", file=sys.stderr)
    return 1


def _http_error(response):
    try:
        body = response.json()
        code, message = body["code"], body["message"]
        if isinstance(code, str) and isinstance(message, str):
            return _show_error(code, message)
    except (ValueError, KeyError, TypeError):
        pass
    return _show_error("http_error", f"HTTP {response.status_code}")


def _ids(run_id, trace_id):
    print(f"run_id={run_id} trace_id={trace_id}", file=sys.stderr)


def _stream(client, headers, body):
    with client.stream("POST", "/v1/runs", headers=headers, json=body) as response:
        if not response.is_success:
            response.read()
            return _http_error(response)
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            event = json.loads(line.removeprefix("data:"))
            data = event["data"]
            match event["event"]:
                case "model.delta":
                    print(data["text"], end="", flush=True)
                case "tool.start" | "tool.end":
                    print(f"{event['event']} {data['name']}", file=sys.stderr)
                case "run.complete":
                    print()
                    _ids(event["run_id"], data["trace_id"])
                    return 0
                case "run.cancelling":
                    print("cancelling", file=sys.stderr)
                case "run.cancel":
                    print()
                    print("run_cancelled: run was cancelled", file=sys.stderr)
                    return 1
                case "run.fail":
                    return _show_error(data["code"], data["message"])
    return _show_error("connection_error", "stream ended before completion")


def _execute(client, headers, args, body):
    if args.command == "run":
        if args.stream:
            try:
                return _stream(client, headers, body)
            except KeyboardInterrupt:
                return 130
        response = client.post("/v1/runs", headers=headers, json=body)
    elif args.command == "cancel":
        response = client.post(f"/v1/runs/{args.run_id}/cancel", headers=headers)
        if response.status_code != 202:
            return _http_error(response)
        print(f"{args.run_id} {response.json()['status']}")
        return 0
    elif args.command == "trace":
        response = client.get(f"/v1/traces/{args.trace_id}", headers=headers)
    elif args.action == "create":
        response = client.post(f"/v1/templates/{args.name}", headers=headers, json=body)
    else:
        response = client.get(f"/v1/templates/{args.name}", headers=headers)
    if not response.is_success:
        return _http_error(response)
    data = response.json()
    if args.command == "run":
        print(data["output"])
        _ids(data["run_id"], data["trace_id"])
    elif args.command == "trace":
        print(json.dumps(data, ensure_ascii=False))
    elif args.action == "create":
        print(f"{data['name']}@{data['version']}")
    else:
        for version in data:
            print(f"{version['version']}\t{version['created_at']}")
    return 0


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
        body = None
        if args.command == "run":
            body = _run_body(args)
        elif args.command == "template" and args.action == "create":
            body = {"content": _read_file(args.file)}
    except SystemExit as exit_status:
        return int(exit_status.code)
    except (ValueError, OSError, UnicodeError):
        print("参数错误，请检查模版、变量和输入文件", file=sys.stderr)
        return 2

    token = os.getenv("AGW_TOKEN")
    if not token:
        print("需要设置 AGW_TOKEN", file=sys.stderr)
        return 2
    headers = {"Authorization": f"Bearer {token}"}
    try:
        if client is not None:
            return _execute(client, headers, args, body)
        with httpx.Client(base_url=os.getenv("AGW_URL", "http://127.0.0.1:8000"), timeout=300) as owned:
            return _execute(owned, headers, args, body)
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        return _show_error("connection_error", type(error).__name__)
    except (ValueError, KeyError, TypeError):
        return _show_error("http_error", "invalid gateway response")
