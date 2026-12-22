import importlib.util
import json
from pathlib import Path

import httpx
import pytest

from agent_gateway.config.models import RateLimitConfig
from agent_gateway.providers.base import ModelResult


@pytest.fixture
def verify(monkeypatch):
    monkeypatch.setenv("AGW_TOKEN", "tok-a")

    def run(args, client):
        path = Path("scripts/verify.py")
        assert path.is_file(), "验证脚本不存在"
        spec = importlib.util.spec_from_file_location("verify", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.main(args, client)

    return run


def record_requests(client):
    del client.headers["Authorization"]
    requests = []
    client.event_hooks["request"].append(requests.append)
    return requests


@pytest.fixture
def setup_verify(tmp_path, gateway):
    def setup(default_model="m-primary", requests=None):
        quota = f"rate_limit = {{ requests = {requests}, window_seconds = 60 }}" if requests else ""
        manifest = tmp_path / "models.toml"
        manifest.write_text(f"""
default_model = "{default_model}"
[models.m-primary]
fallback_model = "m-backup"
{quota}
[models.m-backup]
""")
        g = gateway([ModelResult(text="好的")] * 4)
        if requests is not None:
            g.deps.registry.models["m-primary"].rate_limit = RateLimitConfig(requests=requests, window_seconds=60)
        return g, ["--manifest", str(manifest), "--log-dir", str(tmp_path / "out")]

    return setup


def test_all_steps_pass(verify, setup_verify, tmp_path, capsys):
    g, args = setup_verify(requests=3)
    requests = record_requests(g.client)
    assert verify(args, g.client) == 0
    log, = (tmp_path / "out").glob("verify-????????-??????.log")
    output = capsys.readouterr().out
    assert output.splitlines() == [
        "PASS default-model", "PASS explicit-model", "PASS unknown-model",
        "PASS trace-latency", "PASS rate-limit", f"log: {log}",
    ]
    assert [call.model for call in g.fake.calls] == ["primary", "backup", "primary", "primary"]
    assert all(request.headers["Authorization"] == "Bearer tok-a" for request in requests)
    greeting = {"input": "用一句话打个招呼"}
    assert [json.loads(request.content) for request in requests if request.method == "POST"] == [
        greeting, greeting | {"model": "m-backup"}, {"model": "verify-unregistered-model", "input": "ping"},
        greeting | {"model": "m-primary"}, greeting, greeting,
    ]
    assert all(request.url.path == "/v1/runs" for request in requests if request.method == "POST")
    records = list(g.deps.store.runs.values())
    assert [request.url.path for request in requests if request.method == "GET"] == [
        f"/v1/runs/{records[0].run_id}", f"/v1/runs/{records[1].run_id}", f"/v1/traces/{records[0].trace_id}",
    ]
    contents = log.read_text()
    assert '[default-model] {"run_id":' in contents and "HTTP 429" in contents
    run, = [json.loads(line.removeprefix("[default-model] ")) for line in contents.splitlines()
            if line.startswith("[default-model] {") and '"model":' in line]
    assert run["model"] == "m-primary"
    trace, = [json.loads(line.removeprefix("[trace-latency] ")) for line in contents.splitlines()
              if line.startswith("[trace-latency] {")]
    assert type(trace["latency_ms"]) is int and trace["latency_ms"] >= 0
    assert "Bearer ***" in contents and "tok-a" not in contents + output


def test_unreachable_gateway(verify, setup_verify, tmp_path, capsys):
    _, args = setup_verify()

    def unavailable(request):
        raise httpx.ConnectError("tok-a", request=request)

    with httpx.Client(transport=httpx.MockTransport(unavailable), base_url="http://test") as client:
        assert verify(args, client) == 1
    log, = (tmp_path / "out").glob("verify-*.log")
    assert capsys.readouterr().out.splitlines() == ["FAIL connect: ConnectError", f"log: {log}"]
    assert "FAIL connect: ConnectError" in log.read_text() and "tok-a" not in log.read_text()


def test_skips_rate_limit_over_budget(verify, setup_verify, capsys):
    g, args = setup_verify()
    requests = record_requests(g.client)
    assert verify(args, g.client) == 0
    output = capsys.readouterr().out.splitlines()
    assert output[:4] == ["PASS default-model", "PASS explicit-model", "PASS unknown-model", "PASS trace-latency"]
    assert output[4].startswith("SKIP rate-limit:") and "60" in output[4] and "5" in output[4]
    assert [call.model for call in g.fake.calls] == ["primary", "backup"]
    assert len(g.deps.store.runs) == 2
    assert sum(request.method == "POST" for request in requests) == 3


def test_missing_token(verify, setup_verify, monkeypatch, capsys):
    g, args = setup_verify()
    monkeypatch.delenv("AGW_TOKEN")
    assert verify(args, g.client) == 2
    assert capsys.readouterr().err == "需要设置 AGW_TOKEN\n"
    assert not g.fake.calls


def test_default_model_mismatch(verify, setup_verify, capsys):
    g, args = setup_verify(default_model="m-backup")
    assert verify(args, g.client) == 1
    output = capsys.readouterr().out.splitlines()
    assert output[0].startswith("FAIL default-model:")
    assert "m-primary" in output[0] and "m-backup" in output[0]
    assert "PASS unknown-model" in output


def test_read_timeout_keeps_other_step_results(verify, setup_verify, tmp_path, capsys):
    g, args = setup_verify()

    def time_out_explicit_request(request):
        if request.method == "POST" and json.loads(request.content).get("model") == "m-backup":
            raise httpx.ReadTimeout("private transport details", request=request)

    g.client.event_hooks["request"].append(time_out_explicit_request)
    assert verify(args, g.client) == 1
    log, = (tmp_path / "out").glob("verify-*.log")
    output = capsys.readouterr().out.splitlines()
    assert output[:4] == [
        "PASS default-model", "FAIL explicit-model: ReadTimeout", "PASS unknown-model", "PASS trace-latency",
    ]
    assert output[4].startswith("SKIP rate-limit:")
    assert log.read_text().endswith("result: 3 passed, 1 failed, 1 skipped\n")
    assert "private transport details" not in log.read_text()
