from .support import API


def test_catalog_health_models_and_static(client):
    health = client.get(API + "/health").json()
    assert health["status"] in ("ok", "degraded")
    assert client.get("/js/main.js").status_code == 200
    devices = client.get(API + "/system/info").json()["available_recordings"]
    demo = next(r for r in devices if r["file_id"] == "rec_pc2_demo_20261107")
    assert demo["rows"] == 2518 and demo["has_meta"] is False
    assert {m["id"] for m in client.get(API + "/models").json()["items"]} == {
        "knp_snn",
        "persistence",
    }
    assert (
        client.post(
            API + "/session/start-live", json={"device_id": "wrong"}
        ).status_code
        == 400
    )


def test_malformed_knp_version_degrades_both_routes(tmp_path):
    import httpx
    from fastapi.testclient import TestClient

    from backend.app.main import create_app

    def service(request):
        return httpx.Response(
            200, json={"ready": True, "status": "ok", "model_version": []}
        )

    with TestClient(
        create_app(uploads=tmp_path, transport=httpx.MockTransport(service))
    ) as client:
        assert client.get(API + "/health").json()["status"] == "degraded"
        models = client.get(API + "/models").json()
        assert models["active_model"] == "persistence"
        assert not next(m for m in models["items"] if m["id"] == "knp_snn")["available"]
