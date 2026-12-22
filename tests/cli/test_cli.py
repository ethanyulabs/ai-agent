import ast
import json
from pathlib import Path

import httpx
import pytest

from agent_gateway import cli
from agent_gateway.providers.base import ModelResult


@pytest.fixture(autouse=True)
def token(monkeypatch):
    monkeypatch.setenv("AGW_TOKEN", "tok-a")


def test_r13_s1_run(gateway, capsys):
    g = gateway([ModelResult(text="hello")])
    del g.client.headers["Authorization"]
    assert cli.main(["run", "--model", "m-primary", "hola"], g.client) == 0
    out, err = capsys.readouterr()
    assert out == "hello\n" and "run_" in err and "trace_" in err
    assert g.fake.calls[0].messages[0].text == "hola"


def stream_response(*events):
    frames = [f"data: {json.dumps({'run_id': 'run_1', 'event': name, 'data': data})}\n\n" for name, data in events]
    return httpx.Response(200, text="".join(frames), headers={"Content-Type": "text/event-stream"})


def test_r13_s2_stream(capsys):
    def respond(request):
        return stream_response(
            ("model.start", {}), ("model.delta", {"text": "你"}), ("model.delta", {"text": "好"}),
            ("model.end", {}), ("run.complete", {"trace_id": "trace_1"}),
        )

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test") as client:
        assert cli.main(["run", "--model", "m-primary", "--stream", "hello"], client) == 0
    out, err = capsys.readouterr()
    assert out == "你好\n" and err == "run_id=run_1 trace_id=trace_1\n"


def test_r11_s3_rate_limited(capsys):
    def respond(request):
        return httpx.Response(429, json={"code": "rate_limited", "message": "too many requests"})

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test") as client:
        assert cli.main(["run", "--model", "m-primary", "你好"], client) == 1
    out, err = capsys.readouterr()
    assert out == "" and err == "rate_limited: too many requests\n"


def test_run_reports_unknown_model(gateway, capsys):
    assert cli.main(["run", "--model", "ghost", "hi"], gateway().client) == 1
    assert capsys.readouterr().err == "model_not_found: model not found\n"


def test_r13_s4_template_and_schema(gateway, capsys, tmp_path):
    schema = {"type": "object"}
    file = tmp_path / "person.json"
    file.write_text(json.dumps(schema))
    g = gateway([ModelResult(text="{}")])
    g.client.post("/v1/templates/greeting", json={"content": "Hi {{name}}"})
    argv = ["run", "--model", "m-primary", "--template", "greeting@1", "--var", "name=a=b", "--schema", str(file), "hi"]
    assert cli.main(argv, g.client) == 0
    assert capsys.readouterr().out == "{}\n"
    assert g.fake.calls[0].system == "Hi a=b" and g.fake.calls[0].json_schema == schema


def test_r13_s5_stream_failure(capsys):
    def respond(request):
        return stream_response(
            ("model.delta", {"text": "partial"}),
            ("run.fail", {"code": "upstream_error", "message": "upstream request failed"}),
        )

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test") as client:
        assert cli.main(["run", "--model", "m-primary", "--stream", "hi"], client) == 1
    out, err = capsys.readouterr()
    assert out == "partial" and err == "upstream_error: upstream request failed\n"


def test_r14_s1_create_and_list(gateway, capsys, tmp_path):
    g = gateway()
    path = tmp_path / "greeting.txt"
    path.write_text("Hello {{name}}")
    assert cli.main(["template", "create", "greeting", "--file", str(path)], g.client) == 0
    assert capsys.readouterr().out == "greeting@1\n"
    assert cli.main(["template", "list", "greeting"], g.client) == 0
    assert capsys.readouterr().out.startswith("1\t2026-")


def test_r14_s2_read_trace(gateway, capsys):
    g = gateway([ModelResult(text="done")])
    trace_id = g.run().json()["trace_id"]
    assert cli.main(["trace", trace_id], g.client) == 0
    assert json.loads(capsys.readouterr().out)["trace_id"] == trace_id


def test_cli_imports_only_http_and_stdlib():
    modules = set()
    for node in ast.walk(ast.parse(Path(cli.__file__).read_text())):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module)
    assert modules <= {"argparse", "httpx", "json", "os", "sys"}


def test_cli_connection_failure(capsys):
    def fail(request):
        raise httpx.ConnectError("secret diagnostic")

    with httpx.Client(transport=httpx.MockTransport(fail), base_url="http://test") as client:
        assert cli.main(["trace", "missing"], client) == 1
    assert capsys.readouterr().err == "connection_error: ConnectError\n"


def test_r13_s6_cancelled_stream(capsys):
    def respond(request):
        return stream_response(
            ("model.delta", {"text": "你"}), ("run.cancelling", {}),
            ("run.cancel", {"status": "cancelled", "trace_id": "trace_1"}),
        )

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test") as client:
        assert cli.main(["run", "--model", "m-primary", "--stream", "hi"], client) == 1
    out, err = capsys.readouterr()
    assert out == "你\n" and err == "cancelling\nrun_cancelled: run was cancelled\n"


def test_ctrl_c_closes_stream_without_another_request():
    class Interrupted(httpx.SyncByteStream):
        closed = False

        def __iter__(self):
            raise KeyboardInterrupt
            yield b""

        def close(self):
            self.closed = True

    stream = Interrupted()
    paths = []

    def respond(request):
        paths.append(request.url.path)
        return httpx.Response(200, stream=stream)

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test") as client:
        assert cli.main(["run", "--model", "m-primary", "--stream", "hi"], client) == 130
    assert stream.closed and paths == ["/v1/runs"]


@pytest.mark.parametrize("status", ["cancelling", "cancelled"])
def test_r18_s1_cancel_active_run(capsys, status):
    def respond(request):
        assert request.method == "POST" and request.url.path == "/v1/runs/run_1/cancel"
        assert request.headers["Authorization"] == "Bearer tok-a"
        return httpx.Response(202, json={"run_id": "run_1", "status": status})

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test") as client:
        assert cli.main(["cancel", "run_1"], client) == 0
    assert capsys.readouterr() == (f"run_1 {status}\n", "")


def test_r18_s2_cancel_finished_run(capsys):
    def respond(request):
        return httpx.Response(409, json={"code": "run_not_cancellable", "message": "run already finished"})

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test") as client:
        assert cli.main(["cancel", "run_1"], client) == 1
    assert capsys.readouterr() == ("", "run_not_cancellable: run already finished\n")


@pytest.mark.parametrize(
    ("model_args", "fields"), [(["--model", "m-primary"], {"model": "m-primary"}), ([], {})],
    ids=["explicit", "omitted"],
)
def test_model_request_fields(capsys, model_args, fields):
    argv = ["run", *model_args]
    expected = {"input": "你好", "stream": False} | fields

    def respond(request):
        assert request.method == "POST" and request.url.path == "/v1/runs"
        assert request.headers["Authorization"] == "Bearer tok-a"
        assert json.loads(request.content) == expected
        return httpx.Response(200, json={"run_id": "run_1", "trace_id": "trace_1", "output": "你好"})

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test") as client:
        assert cli.main([*argv, "你好"], client) == 0
    out, err = capsys.readouterr()
    assert out == "你好\n" and err == "run_id=run_1 trace_id=trace_1\n"


def test_legacy_option_is_rejected():
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"run_id": "run_1", "trace_id": "trace_1", "output": "你好"})

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test") as client:
        assert cli.main(["run", "--agent", "assistant", "你好"], client) == 2
    assert requests == []


def test_r11_s7_fallback_option_is_rejected():
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"run_id": "run_1", "trace_id": "trace_1", "output": "你好"})

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test") as client:
        argv = ["run", "--model", "m-primary", "--fallback-model", "m-backup", "你好"]
        assert cli.main(argv, client) == 2
    assert requests == []
