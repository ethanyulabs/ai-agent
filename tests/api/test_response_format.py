import pytest

from agent_gateway.providers.base import ModelResult

SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
FORMAT = {"type": "json_schema", "json_schema": SCHEMA}


def test_r8_s1_valid_output_preserves_text(gateway):
    raw = '{ "name": "丽丽" }'
    g = gateway([ModelResult(text=raw)])
    r = g.run(response_format=FORMAT)
    assert r.status_code == 200 and r.json()["output"] == raw
    assert g.fake.calls[0].json_schema == SCHEMA


def test_r8_s2_invalid_output_fails(gateway):
    g = gateway([ModelResult(text='{"name":5}')])
    r = g.run(response_format=FORMAT)
    assert r.status_code == 502 and r.json()["code"] == "output_format_invalid"
    assert len(g.fake.calls) == 1


@pytest.mark.parametrize("raw", ["plain text", '{"name":"丽丽","value":NaN}'])
def test_r8_s3_invalid_json_fails(gateway, raw):
    r = gateway([ModelResult(text=raw)]).run(response_format=FORMAT)
    assert r.status_code == 502 and r.json()["code"] == "output_format_invalid"


@pytest.mark.parametrize("schema", [None, {"type": "array"}, {"type": "object", "required": 5}])
def test_r8_s4_bad_schema_rejected_before_run(gateway, schema):
    g = gateway([ModelResult(text="ok")])
    r = g.run(response_format={"type": "json_schema", "json_schema": schema})
    assert r.status_code == 422 and r.json()["code"] == "invalid_request"
    if schema is not None and schema["type"] != "object":
        assert "top-level type must be object" in r.json()["message"]
    assert not g.fake.calls and not g.deps.store.runs
