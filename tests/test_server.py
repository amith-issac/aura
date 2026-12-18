import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from aura.web import server


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app)


def png():
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (40, 40, 60)).save(buf, "PNG")
    return buf.getvalue()


def test_frontend_and_health(client):
    assert "AURA" in client.get("/").text
    for name in ("app.js", "style.css", "marked.min.js"):
        assert client.get(f"/{name}").status_code == 200
    assert client.get("/server.py").status_code == 404
    assert client.get("/api/health").json()["ok"]


def test_chat_restores_an_image(client):
    reply = client.post("/api/chat", data={"text": "brighten this"},
                        files={"image": ("a.png", png(), "image/png")}).json()
    assert reply["messages"][-1]["side"] == "aura"
    assert reply["messages"][-1]["image"].startswith("data:image/jpeg;base64,")


def test_chat_asks_for_an_image(client):
    reply = client.post("/api/chat", data={"text": "hello"}).json()
    assert "attach an image" in reply["messages"][-1]["text"]


def test_stream(client):
    body = client.post("/api/chat/stream", data={"text": "brighten"},
                       files={"image": ("a.png", png(), "image/png")}).text
    assert '"event": "done"' in body


def test_failed_model_load_is_reported(client, monkeypatch):
    monkeypatch.setattr(server.system.registry, "load_tool_model", lambda _tool: None)
    assert client.post("/api/models/Swin2SR_SR_x2/download").json()["ok"] is False
    assert client.get("/api/models/Swin2SR_SR_x2/status").json()["state"] == "error"
