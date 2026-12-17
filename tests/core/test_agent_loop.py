from agent_gateway.providers.base import ModelResult, ProviderError, ToolCall, Usage


def tool_answer(name="get_weather", usage=None):
    return ModelResult(
        text="", tool_calls=[ToolCall(id="test-1", name=name, arguments={"city": "北京"})],
        usage=usage or Usage(),
    )


def test_r7_s1_tool_round_then_final_answer(gateway):
    answer = tool_answer()
    answer.tool_calls.append(ToolCall(id="test-2", name="get_weather", arguments={}))
    g = gateway([answer, ModelResult(text="晴")])
    g.deps.registry.agents["assistant"].tools = ["get_weather"]
    r = g.run()
    assert r.status_code == 200 and r.json()["output"] == "晴"
    assert [tool.name for tool in g.fake.calls[0].tools] == ["get_weather"]
    messages = g.fake.calls[1].messages
    assert [message.role for message in messages] == ["user", "assistant", "tool", "tool"]
    assert messages[2].tool_result == {"city": "北京", "condition": "晴", "temperature_c": 25}
    assert messages[3].tool_result["city"] is None
    assert g.client.get(f"/v1/traces/{r.headers['X-Trace-Id']}").json()["rounds"] == 2


def test_r7_s2_three_round_limit(gateway):
    g = gateway([tool_answer()] * 3)
    g.deps.registry.agents["assistant"].tools = ["get_weather"]
    r = g.run()
    assert r.status_code == 502 and r.json()["code"] == "loop_limit_exceeded"
    assert len(g.fake.calls) == 3
    assert g.client.get(f"/v1/runs/{r.headers['X-Run-Id']}").json()["status"] == "failed"


def test_r7_s3_disabled_tool(gateway):
    g = gateway([tool_answer("search_docs"), ModelResult(text="unavailable")])
    g.deps.registry.agents["assistant"].tools = ["get_weather"]
    assert g.run().json()["output"] == "unavailable"
    assert g.fake.calls[1].messages[-1].tool_result == {"error": "unknown_tool", "name": "search_docs"}


def test_r12_s2_sum_usage_and_stick_to_fallback(gateway):
    error = ProviderError("unavailable", retryable=True, status=503)
    first = tool_answer(usage=Usage(input_tokens=100, output_tokens=20))
    second = ModelResult(text="done", usage=Usage(input_tokens=150, output_tokens=30))
    g = gateway([error] * 3 + [first, second])
    g.deps.registry.agents["assistant"].tools = ["get_weather"]
    r = g.run()
    trace = g.client.get(f"/v1/traces/{r.headers['X-Trace-Id']}").json()
    assert (trace["input_tokens"], trace["output_tokens"], trace["rounds"]) == (250, 50, 2)
    assert trace["cost_usd"] == "0.002000"
    assert [call.model for call in g.fake.calls] == ["primary"] * 3 + ["backup"] * 2
