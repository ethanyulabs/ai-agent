from agent_gateway.providers.base import ModelResult


def create(g, content, name="greeting"):
    return g.client.post(f"/v1/templates/{name}", json={"content": content})


def versions(g):
    return g.client.get("/v1/templates/greeting")


def test_r10_s1_versions_are_immutable(gateway):
    g = gateway()
    first, second = create(g, "hello"), create(g, "hi")
    assert first.status_code == second.status_code == 201
    data = versions(g).json()
    assert [(v["version"], v["content"]) for v in data] == [(1, "hello"), (2, "hi")]
    assert all(v["name"] == "greeting" and v["created_at"] for v in data)


def test_r10_s2_missing_template(gateway):
    r = versions(gateway())
    assert r.status_code == 404 and r.json().get("code") == "template_not_found"


def test_r10_s3_invalid_template(gateway):
    g = gateway()
    for response in (create(g, ""), create(g, "hello", "Bad"), g.client.get("/v1/templates/Bad")):
        assert response.status_code == 422 and response.json()["code"] == "invalid_request"


def test_r11_s1_explicit_template_version(gateway):
    g = gateway([ModelResult(text="ok")])
    create(g, "Hello {{ name }}")
    create(g, "Hi {{name}}")
    r = g.run(template={"name": "greeting", "version": 1, "variables": {"name": "{{nested}}", "extra": "ignore"}})
    assert r.status_code == 200
    assert g.fake.calls[0].system == "Hello {{nested}}"
    record = g.client.get(f"/v1/runs/{r.headers['X-Run-Id']}").json()
    assert (record["template_name"], record["template_version"]) == ("greeting", 1)


def test_r11_s2_latest_template_version(gateway):
    g = gateway([ModelResult(text="ok")])
    create(g, "Hello")
    create(g, "Hi")
    r = g.run(template={"name": "greeting"})
    assert r.status_code == 200 and g.fake.calls[0].system == "Hi"
    assert g.client.get(f"/v1/runs/{r.headers['X-Run-Id']}").json()["template_version"] == 2


def test_r11_s3_reports_all_missing_variables(gateway):
    g = gateway([ModelResult(text="ok")])
    g.deps.registry.agents["assistant"].rate_limit.requests = 1
    create(g, "{{z}} {{a}} {{z}}")
    r = g.run(template={"name": "greeting"})
    assert r.status_code == 422 and r.json()["code"] == "template_variable_missing"
    assert r.json()["message"].endswith("a, z")
    assert not g.fake.calls and not g.deps.store.runs
    assert g.run().status_code == 200


def test_r11_s4_unknown_template_version(gateway):
    g = gateway([ModelResult(text="ok")])
    create(g, "Hello")
    r = g.run(template={"name": "greeting", "version": 99})
    assert r.status_code == 404 and r.json()["code"] == "template_not_found"
    assert not g.fake.calls and not g.deps.store.runs


def test_r11_s5_prompt_and_template_are_mutually_exclusive(gateway):
    g = gateway([ModelResult(text="ok")])
    r = g.run(prompt="Hello", template={"name": "greeting"})
    assert r.status_code == 422 and r.json()["code"] == "invalid_request"
    assert not g.fake.calls and not g.deps.store.runs
