"""对已启动的网关验证模型路由，并记录每个请求。"""
import argparse
import json
import os
import shlex
import sys
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

import httpx

GREETING = "用一句话打个招呼"
RUNS = "/v1/runs"


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse_args(argv):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=os.getenv("MODELS_CONFIG") or "config/models.toml")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--max-rate-limit-calls", type=int, default=5)
    args = parser.parse_args(argv)
    if args.max_rate_limit_calls < 0:
        parser.error("--max-rate-limit-calls 必须是非负整数")
    return args


def load_manifest(path):
    with path.open("rb") as source:
        manifest = tomllib.load(source)
    models = manifest["models"]
    default = manifest["default_model"]
    if not isinstance(default, str) or not default:
        raise ValueError("invalid default_model")
    registration = models[default]
    explicit = registration.get("fallback_model") or next((name for name in models if name != default), default)
    if explicit not in models:
        raise ValueError("invalid fallback_model")
    rate = registration.get("rate_limit", {})
    quota = rate.get("requests", 60)
    window = rate.get("window_seconds", 60)
    if any(type(value) is not int or value < 1 for value in (quota, window)):
        raise ValueError("invalid rate_limit")
    return default, explicit, quota, window


def create_log(directory, started):
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = started
    while True:
        path = directory / f"verify-{timestamp:%Y%m%d-%H%M%S}.log"
        try:
            return path, path.open("x", encoding="utf-8")
        except FileExistsError:
            timestamp += timedelta(seconds=1)


class CheckFailed(ValueError):
    pass


def expect_status(response, body, status):
    if response.status_code != status:
        raise CheckFailed(f"HTTP {response.status_code} {body.get('code', '')}".rstrip())


class Verifier:
    def __init__(self, client, token, log, gateway):
        self.client = client
        self.headers = {"Authorization": f"Bearer {token}"}
        self.token = token
        self.escaped_token = json.dumps(token, ensure_ascii=False)[1:-1]
        self.log = log
        self.gateway = gateway
        self.results = []
        self.trace_id = None

    def redact(self, line):
        return line.replace(self.escaped_token, "***").replace(self.token, "***")

    def write(self, line):
        print(self.redact(line), file=self.log, flush=True)

    def request(self, step, path, payload=None):
        method = "GET" if payload is None else "POST"
        curl = ["curl", "-sS", "-X", method, self.gateway.rstrip("/") + path, "-H", "Authorization: Bearer ***"]
        if payload is not None:
            curl += ["-H", "Content-Type: application/json", "-d", json.dumps(payload, ensure_ascii=False)]
        self.write(f"[{step}] {shlex.join(curl)}")
        response = self.client.request(method, path, headers=self.headers, json=payload)
        response_ids = " ".join(
            f"{name}={response.headers[name]}" for name in ("x-run-id", "x-trace-id") if name in response.headers
        )
        self.write(f"[{step}] HTTP {response.status_code} {response_ids}".rstrip())
        try:
            body = response.json()
        except ValueError:
            self.write(f"[{step}] {response.text}")
            return response, {}
        self.write(f"[{step}] {json.dumps(body, ensure_ascii=False)}")
        return response, body if isinstance(body, dict) else {}

    def model(self, step, expected, *, explicit=False):
        payload = {"input": GREETING}
        if explicit:
            payload["model"] = expected
        response, body = self.request(step, RUNS, payload)
        expect_status(response, body, 200)
        if not explicit and (body.get("status") != "succeeded" or not body.get("output")):
            raise CheckFailed("默认调用未成功或输出为空")
        run_id = response.headers.get("X-Run-Id")
        if not run_id:
            raise CheckFailed("缺少 X-Run-Id")
        result, record = self.request(step, f"{RUNS}/{run_id}")
        expect_status(result, record, 200)
        actual = record.get("model")
        if actual != expected:
            raise CheckFailed(f"run.model 为 {actual!r}，期望 {expected!r}")
        if not explicit:
            self.trace_id = response.headers.get("X-Trace-Id")

    def unknown_model(self):
        response, body = self.request(
            "unknown-model", RUNS, {"model": "verify-unregistered-model", "input": "ping"},
        )
        expect_status(response, body, 404)
        if body.get("code") != "model_not_found":
            raise CheckFailed(f"HTTP 404 code 为 {body.get('code')!r}，期望 model_not_found")

    def trace_latency(self):
        if not self.trace_id:
            raise CheckFailed("没有可查的 trace")
        response, body = self.request("trace-latency", f"/v1/traces/{self.trace_id}")
        expect_status(response, body, 200)
        latency = body.get("latency_ms")
        if type(latency) is not int or latency < 0 or body.get("status") != "succeeded":
            raise CheckFailed("trace 未成功或 latency_ms 不是非负整数")

    def rate_limit(self, default, quota, window):
        for index in range(quota):
            payload = {"input": GREETING}
            if index == 0:
                payload["model"] = default
            response, body = self.request("rate-limit", RUNS, payload)
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "")
                try:
                    seconds = int(retry_after)
                except ValueError:
                    seconds = 0
                if body.get("code") != "rate_limited" or not 1 <= seconds <= window:
                    raise CheckFailed(f"HTTP 429 需含 rate_limited 和 1 到 {window} 秒的 Retry-After")
                return
            expect_status(response, body, 200)
        raise CheckFailed(f"{quota} 次请求内未出现 HTTP 429")

    def result(self, status, step, reason=None):
        line = f"{status} {step}" if reason is None else f"{status} {step}: {reason}"
        self.results.append((status, line))
        self.write(line)

    def check(self, step, action, *args, **kwargs):
        try:
            action(*args, **kwargs)
        except CheckFailed as error:
            self.result("FAIL", step, str(error))
        except (httpx.HTTPError, UnicodeError) as error:
            # 只有第一步无法建立连接时，才用统一的 connect 结果结束。
            if not self.results and isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout)):
                raise
            self.result("FAIL", step, type(error).__name__)
        else:
            self.result("PASS", step)

    def run(self, default, explicit, quota, window, maximum):
        self.check("default-model", self.model, "default-model", default)
        self.check("explicit-model", self.model, "explicit-model", explicit, explicit=True)
        self.check("unknown-model", self.unknown_model)
        self.check("trace-latency", self.trace_latency)
        if quota > maximum:
            self.result("SKIP", "rate-limit", f"默认模型配额 {quota} 超过上限 {maximum}")
        else:
            self.check("rate-limit", self.rate_limit, default, quota, window)


def run_checks(client, token, log, gateway, args, started, config):
    verify = Verifier(client, token, log, gateway)
    verify.write(f"started: {started:%Y-%m-%d %H:%M:%S}")
    verify.write(f"gateway: {gateway}")
    verify.write(f"manifest: {args.manifest}")
    verify.write(f"default_model: {config[0]}")
    try:
        verify.run(*config, args.max_rate_limit_calls)
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.InvalidURL) as error:
        verify.result("FAIL", "connect", type(error).__name__)
    for _, line in verify.results:
        print(verify.redact(line))
    statuses = [status for status, _ in verify.results]
    passed, failed, skipped = (statuses.count(status) for status in ("PASS", "FAIL", "SKIP"))
    verify.write(f"result: {passed} passed, {failed} failed, {skipped} skipped")
    return int(bool(failed))


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    try:
        args = parse_args(argv)
    except ValueError:
        print("参数错误，请检查清单路径、日志目录和限流调用上限", file=sys.stderr)
        return 2
    except SystemExit as exit_status:
        return int(exit_status.code)
    token = os.getenv("AGW_TOKEN")
    if not token:
        print("需要设置 AGW_TOKEN", file=sys.stderr)
        return 2
    try:
        config = load_manifest(args.manifest)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        print("无法读取模型清单，请检查路径、默认模型和限流配置", file=sys.stderr)
        return 2
    started = datetime.now()
    try:
        path, log = create_log(args.log_dir, started)
    except OSError:
        print("无法创建验证日志，请检查日志目录", file=sys.stderr)
        return 2

    with log:
        gateway = os.getenv("AGW_URL") or "http://127.0.0.1:8000"
        try:
            if client is not None:
                result = run_checks(client, token, log, str(client.base_url), args, started, config)
            else:
                with httpx.Client(base_url=gateway, timeout=300) as owned:
                    result = run_checks(owned, token, log, gateway, args, started, config)
        except httpx.InvalidURL as error:
            line = f"FAIL connect: {type(error).__name__}"
            print(line, file=log)
            print("result: 0 passed, 1 failed, 0 skipped", file=log)
            print(line)
            result = 1
    print(f"log: {str(path).replace(token, '***')}")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
