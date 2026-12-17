def test_r1_s1_missing_token(gateway):
    g = gateway()
    client = g.client
    client.headers.clear()
    response = client.post("/v1/runs", json={"model": "m-primary", "input": "你好"})
    assert response.status_code == 401
    assert response.json()["code"] == "unauthorized"
    assert response.json()["message"]
    assert not g.fake.calls
    assert client.get("/openapi.json").status_code == 200


def test_r1_s2_unknown_token(gateway):
    client = gateway().client
    for header in ("Bearer unknown", "Basic tok-a", "Bearer tok-a "):
        response = client.get("/v1/traces/trace_abc", headers={"Authorization": header})
        assert response.status_code == 401
        assert response.json()["code"] == "unauthorized"
