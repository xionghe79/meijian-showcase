import asyncio

from httpx import ASGITransport, AsyncClient

from meijian_v2.main import app


def request(method, path, **kwargs):
    async def send():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(send())


def test_health_without_external_services():
    response = request("GET", "/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.0.1"}


def test_health_has_typed_openapi_response():
    response = app.openapi()["paths"]["/health"]["get"]["responses"]["200"]
    assert response["content"]["application/json"]["schema"]["$ref"].endswith("/HealthResponse")


def test_analysis_not_exposed_in_v2_00():
    assert request("POST", "/api/v1/analyses", json={}).status_code == 404


def test_launcher_only_binds_loopback(monkeypatch):
    from meijian_v2.__main__ import main

    calls = []
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: calls.append((args, kwargs)))
    main()
    assert calls == [(("meijian_v2.main:app",), {
        "host": "127.0.0.1", "port": 8870, "access_log": False,
    })]
