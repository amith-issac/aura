"""AURA web server: FastAPI backend plus a plain JavaScript frontend.

Run ``python -m aura.web.server`` and open http://127.0.0.1:7860/.
"""
import base64
import io
import json
import os
import time
import traceback
import uuid
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from PIL import Image

from aura.config import DEVICE, TOOL_REGISTRY
from aura.pipeline import MAIRSystem

BASE_DIR = Path(__file__).parent
FRONTEND_DIR = BASE_DIR / "frontend"

print("=" * 60)
print("Project AURA - Universal Restoration Agent (custom web UI)")
print("=" * 60)

system = MAIRSystem()

app = FastAPI(title="AURA")

# ---------------- in-memory store ----------------
conversations: Dict[str, dict] = {}
model_states: Dict[str, dict] = {}  # tool_id -> {state, ...}


def pil_to_data_url(img: Image.Image, fmt: str = "JPEG", quality: int = 92) -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG" and img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGB")
    img.save(buf, format=fmt, quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode()
    mime = "image/jpeg" if fmt.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64}"


def data_url_to_pil(data_url: str) -> Image.Image:
    header, b64 = data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def get_vram():
    try:
        import torch
        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated(0) / 1e9
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            return {"used_gb": round(used, 2), "total_gb": round(total, 1),
                    "label": f"{used:.1f}/{total:.1f}GB"}
    except Exception:
        pass
    return {"used_gb": 0.0, "total_gb": 8.0, "label": "0.0/8.0GB"}


def get_or_create_conv(conv_id: Optional[str]) -> dict:
    if conv_id and conv_id in conversations:
        return conversations[conv_id]
    cid = conv_id or uuid.uuid4().hex[:12]
    conv = {"id": cid, "title": "New conversation",
            "created": time.time(), "messages": []}
    conversations[cid] = conv
    return conv


def last_image_in_conv(conv: dict) -> Optional[Image.Image]:
    for m in reversed(conv["messages"]):
        if m.get("image"):
            try:
                return data_url_to_pil(m["image"])
            except Exception:
                continue
    return None


def run_restoration(pil_img: Image.Image, text: str):
    restored, response, debug = system.process_image(
        image=pil_img, user_message=text or "Restore this image.")
    return restored, response, debug


def build_models_list():
    models = []
    for deg, tools in TOOL_REGISTRY.items():
        for t in tools:
            tid = t["name"]
            classical = t.get("model_id") is None
            st = model_states.get(tid, {})
            state = st.get("state", "ready" if classical else "not_downloaded")
            models.append({
                "tool_id": tid,
                "paper": t.get("function", deg),
                "description": t.get("description", ""),
                "hf_model_id": t.get("model_id"),
                "classical_algo": t.get("variant") if classical else None,
                "status_hint": "classical_only" if classical else "downloadable",
                "state": state,
                "progress_pct": st.get("progress_pct", 100.0 if state == "ready" else 0.0),
                "cached_size_mb": st.get("cached_size_mb", 0),
                "download_size_mb": 0 if classical else 350,
                "vram_allocation_gb": 0 if classical else 1.2,
                "parameter_count_m": None,
                "error_message": st.get("error_message"),
            })
    total_cache = sum(m["cached_size_mb"] for m in models)
    return {"models": models, "total_cache_mb": total_cache}


# ---------------- static frontend ----------------
@app.get("/", include_in_schema=False)
def index():
    idx = FRONTEND_DIR / "index.html"
    if not idx.exists():
        return JSONResponse({"error": "frontend/index.html missing"}, status_code=500)
    return FileResponse(idx, media_type="text/html")


@app.get("/{fname}", include_in_schema=False)
def static_files(fname: str):
    allowed = {"app.js", "style.css", "fonts.css", "marked.min.js",
               "purify.min.js", "hljs-core.min.js", "hljs-python.min.js",
               "hljs-bash.min.js", "hljs-json.min.js", "hljs-javascript.min.js",
               "atom-one-dark.css", "atom-one-light.css"}
    if fname in allowed:
        f = FRONTEND_DIR / fname
        if f.exists():
            mt = "text/javascript" if fname.endswith(".js") else \
                 "text/css" if fname.endswith(".css") else "text/plain"
            return FileResponse(f, media_type=mt)
    return JSONResponse({"error": "not found"}, status_code=404)


# ---------------- api ----------------
@app.get("/api/health")
def health():
    return {"ok": True, "state": "DONE", "device": DEVICE, "version": "aura-custom-1.0"}


@app.get("/api/vram")
def vram():
    v = get_vram()
    return {"used_gb": v["used_gb"], "total_gb": v["total_gb"],
            "label": v["label"], "vram": v["label"]}


@app.get("/api/conversations")
def conv_list():
    items = [{"id": c["id"], "title": c["title"], "created": c["created"],
              "message_count": len(c["messages"])}
             for c in sorted(conversations.values(), key=lambda x: x["created"], reverse=True)]
    return {"conversations": items}


@app.post("/api/conversations/new")
def conv_new():
    conv = get_or_create_conv(None)
    return {"conv_id": conv["id"], "id": conv["id"]}


@app.delete("/api/conversations/{cid}")
def conv_delete(cid: str):
    conversations.pop(cid, None)
    return {"ok": True}


@app.get("/api/conversations/{cid}/messages")
def conv_messages(cid: str):
    conv = conversations.get(cid)
    if not conv:
        raise HTTPException(404, "conversation not found")
    return {"messages": conv["messages"], "conv_id": cid}


@app.post("/api/reset")
def reset(payload: dict):
    cid = (payload or {}).get("conv_id")
    if cid and cid in conversations:
        conversations[cid]["messages"] = []
    return {"ok": True, "messages": conversations.get(cid, {}).get("messages", [])}


def _process_chat(text: str, conv: dict, upload: Optional[UploadFile]):
    """Append user msg, run pipeline, append aura msg. Returns (user_msg, aura_msg)."""
    pil_img = None
    img_label = None
    if upload is not None:
        raw = upload.file.read()
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        img_label = upload.filename or "upload.png"
        user_image_url = pil_to_data_url(pil_img)
    else:
        user_image_url = None

    user_msg = {"side": "user", "text": text or "",
                "image": user_image_url, "image_label": img_label}
    conv["messages"].append(user_msg)
    if len(conv["messages"]) <= 2 and text:
        conv["title"] = text[:60]

    # Determine restoration input
    if pil_img is None:
        pil_img = last_image_in_conv({"messages": conv["messages"][:-1]})
    if pil_img is None:
        aura_msg = {"side": "aura",
                    "text": "Please attach an image first, then tell me what to fix "
                            "(e.g. *Restore this image to high quality*).",
                    "image": None, "image_label": None, "meta": {}}
        conv["messages"].append(aura_msg)
        return user_msg, aura_msg

    try:
        restored, response, debug = run_restoration(pil_img, text)
        restored_url = pil_to_data_url(restored)
    except Exception as e:
        traceback.print_exc()
        aura_msg = {"side": "aura", "text": f"Restoration failed: {e}",
                    "image": None, "image_label": None, "meta": {}}
        conv["messages"].append(aura_msg)
        return user_msg, aura_msg

    log = (debug or {}).get("log", [])
    quality = next((e for e in log if e.get("step") == "Quality Assessment"), {})
    aura_msg = {"side": "aura", "text": response,
                "image": restored_url, "image_label": "restored.png",
                "meta": {"quality": quality.get("metrics", {}), "trace": None}}
    conv["messages"].append(aura_msg)
    return user_msg, aura_msg


@app.post("/api/chat")
async def chat(text: str = Form(""), conv_id: str = Form(None),
               image: UploadFile = File(None)):
    conv = get_or_create_conv(conv_id)
    _process_chat(text, conv, image)
    v = get_vram()
    return {"messages": conv["messages"], "conv_id": conv["id"],
            "state": "DONE", "vram": v["label"]}


@app.post("/api/chat/stream")
async def chat_stream(text: str = Form(""), conv_id: str = Form(None),
                      image: UploadFile = File(None)):
    conv = get_or_create_conv(conv_id)

    def gen():
        yield 'data: {"event": "start"}\n\n'
        yield 'data: {"event": "progress", "phase": "planning"}\n\n'
        try:
            user_msg, aura_msg = _process_chat(text, conv, image)
            if user_msg.get("image"):
                yield f'data: {json.dumps({"event": "message", "message": user_msg})}\n\n'
            yield 'data: {"event": "progress", "phase": "restoring"}\n\n'
            yield f'data: {json.dumps({"event": "message", "message": aura_msg})}\n\n'
            v = get_vram()
            payload = {"messages": conv["messages"], "conv_id": conv["id"],
                       "state": "DONE", "vram": v["label"]}
            yield f'data: {json.dumps({"event": "done", "payload": payload})}\n\n'
        except Exception as e:
            traceback.print_exc()
            yield f'data: {json.dumps({"event": "error", "message": str(e)})}\n\n'
    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/models")
def models_list():
    return build_models_list()


@app.get("/api/models/{tool_id}/status")
def model_status(tool_id: str):
    data = build_models_list()
    for m in data["models"]:
        if m["tool_id"] == tool_id:
            return m
    raise HTTPException(404, "tool not found")


@app.post("/api/models/{tool_id}/download")
def model_download(tool_id: str):
    data = build_models_list()
    target = next((m for m in data["models"] if m["tool_id"] == tool_id), None)
    if not target:
        raise HTTPException(404, "tool not found")
    if target["status_hint"] == "classical_only":
        return {"ok": True, "state": "ready"}
    # Try a real load via the registry (may download from HF); fall back gracefully
    try:
        tool = next(t for tools in TOOL_REGISTRY.values() for t in tools if t["name"] == tool_id)
        if system.registry.load_tool_model(tool) is None:
            raise RuntimeError("Model could not be loaded; see the server log.")
        model_states[tool_id] = {"state": "ready", "cached_size_mb": 350,
                                 "progress_pct": 100.0}
        return {"ok": True, "state": "ready"}
    except Exception as e:
        model_states[tool_id] = {"state": "error", "error_message": str(e)}
        return {"ok": False, "error": str(e)}


@app.delete("/api/models/{tool_id}")
def model_delete(tool_id: str):
    model_states[tool_id] = {"state": "not_downloaded", "cached_size_mb": 0,
                             "progress_pct": 0.0}
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    print("Open http://127.0.0.1:7860 in your browser")
    # Local only by default: there is no login. Set AURA_HOST to expose it.
    uvicorn.run(app, host=os.environ.get("AURA_HOST", "127.0.0.1"), port=int(os.environ.get("AURA_PORT", "7860")))
