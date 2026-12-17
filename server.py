"""FastAPI server: web UI, management API (/api/*) and OpenAI-compatible API (/v1/*)."""
import base64
import io
import os
import time
import uuid
from typing import Optional

from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import hardware
import installer
import library
from loader import manager

API_KEY = os.environ.get("LOCALIMG_API_KEY")
OPENAI_ALIASES = {"dall-e-2", "dall-e-3", "gpt-image-1", "default", "", None}


class APIError(Exception):
    def __init__(self, status, message, code="invalid_request_error"):
        self.status, self.message, self.code = status, message, code


def auth(authorization: Optional[str] = Header(None)):
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise APIError(401, "Invalid or missing API key", "invalid_api_key")


app = FastAPI(title="Local Image Generator")
app.mount("/outputs", StaticFiles(directory=str(library.OUTPUT_DIR)), name="outputs")


@app.exception_handler(APIError)
async def api_error_handler(_: Request, e: APIError):
    return JSONResponse(status_code=e.status,
                        content={"error": {"message": e.message, "type": "invalid_request_error", "code": e.code}})


@app.get("/")
def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "ui.html"))


# ---------------------------------------------------------------- management
@app.get("/api/hardware", dependencies=[Depends(auth)])
def api_hardware(refresh: bool = False):
    return hardware.detect(refresh=refresh)


@app.get("/api/library", dependencies=[Depends(auth)])
def api_library():
    return {"models": library.view(), "loaded": manager.status(), "jobs": installer.all_jobs(),
            "models_dir": str(library.MODELS_DIR)}


class CustomReq(BaseModel):
    repo: str
    id: Optional[str] = None
    name: Optional[str] = None
    max_gb: Optional[float] = None


@app.post("/api/library/custom", dependencies=[Depends(auth)])
def api_add_custom(req: CustomReq):
    try:
        return library.add_custom(req.repo, req.id, req.name, req.max_gb)
    except ValueError as e:
        raise APIError(400, str(e))


class InstallReq(BaseModel):
    force: bool = False


@app.post("/api/models/{model_id}/install", dependencies=[Depends(auth)])
def api_install(model_id: str, req: InstallReq = InstallReq()):
    entry = library.get_entry(model_id)
    if not entry:
        raise APIError(404, f"Unknown model '{model_id}'", "model_not_found")
    return {"job_id": installer.start_install(entry, req.force)}


@app.get("/api/jobs", dependencies=[Depends(auth)])
def api_jobs():
    return installer.all_jobs()


@app.get("/api/jobs/{job_id}", dependencies=[Depends(auth)])
def api_job(job_id: str):
    j = installer.get_job(job_id)
    if not j:
        raise APIError(404, "Unknown job")
    return j


@app.delete("/api/models/{model_id}", dependencies=[Depends(auth)])
def api_delete(model_id: str):
    if manager.model_id == model_id:
        manager.unload()
    try:
        library.remove(model_id)
    except KeyError:
        raise APIError(404, f"Model '{model_id}' not found", "model_not_found")
    return {"deleted": model_id}


class ImportReq(BaseModel):
    path: str
    name: Optional[str] = None


@app.post("/api/models/import", dependencies=[Depends(auth)])
def api_import(req: ImportReq):
    try:
        return {"id": library.import_single_file(req.path, req.name)}
    except ValueError as e:
        raise APIError(400, str(e))


class LoadReq(BaseModel):
    device: Optional[str] = None  # cuda | mps | cpu
    dtype: Optional[str] = None   # float16 | float32
    cpu_offload: Optional[bool] = None


@app.post("/api/models/{model_id}/load", dependencies=[Depends(auth)])
def api_load(model_id: str, req: LoadReq = LoadReq()):
    try:
        return manager.load(model_id, req.device, req.dtype, req.cpu_offload)
    except KeyError as e:
        raise APIError(404, str(e.args[0]), "model_not_found")
    except Exception as e:
        raise APIError(500, f"Failed to load model: {e}", "load_failed")


@app.post("/api/models/unload", dependencies=[Depends(auth)])
def api_unload():
    manager.unload()
    return manager.status()


# ---------------------------------------------------------------- OpenAI API
def _model_obj(mid, info):
    return {"id": mid, "object": "model", "created": info.get("installed_at", 0), "owned_by": "local"}


@app.get("/v1/models", dependencies=[Depends(auth)])
def v1_models():
    return {"object": "list", "data": [_model_obj(m, i) for m, i in library.installed().items()]}


@app.get("/v1/models/{model_id}", dependencies=[Depends(auth)])
def v1_model(model_id: str):
    inst = library.installed()
    if model_id not in inst:
        raise APIError(404, f"The model '{model_id}' does not exist", "model_not_found")
    return _model_obj(model_id, inst[model_id])


class ImageReq(BaseModel):
    model_config = {"extra": "allow"}
    model: Optional[str] = None
    prompt: str
    n: int = 1
    size: str = "512x512"
    response_format: str = "b64_json"  # or "url"
    negative_prompt: Optional[str] = None
    steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: Optional[int] = None


def _resolve_model(name):
    inst = library.installed()
    if name in inst:
        return name
    if name in OPENAI_ALIASES:
        if manager.model_id:
            return manager.model_id
        d = os.environ.get("LOCALIMG_DEFAULT_MODEL")
        if d in inst:
            return d
        for pref in ("sd15", "tiny-sd"):
            if pref in inst:
                return pref
        if inst:
            return next(iter(inst))
        raise APIError(404, "No models installed. Install one first (python run.py install tiny-sd).",
                       "model_not_found")
    raise APIError(404, f"The model '{name}' does not exist", "model_not_found")


@app.post("/v1/images/generations", dependencies=[Depends(auth)])
def v1_generate(req: ImageReq, request: Request):
    try:
        w, h = [int(x) for x in req.size.lower().split("x")]
    except ValueError:
        raise APIError(400, "size must look like '512x512'")
    if not 1 <= req.n <= 8:
        raise APIError(400, "n must be between 1 and 8")
    if req.response_format not in ("b64_json", "url"):
        raise APIError(400, "response_format must be 'b64_json' or 'url'")
    extra = req.model_extra or {}
    steps = req.steps or extra.get("num_inference_steps")
    model_id = _resolve_model(req.model)
    try:
        images, seed = manager.generate(model_id, req.prompt, req.negative_prompt, w, h, steps,
                                        req.guidance_scale or 7.5, req.n, req.seed)
    except Exception as e:
        raise APIError(500, f"Generation failed: {e}", "generation_failed")
    data = []
    for img in images:
        if req.response_format == "b64_json":
            buf = io.BytesIO()
            img.save(buf, "PNG")
            data.append({"b64_json": base64.b64encode(buf.getvalue()).decode()})
        else:
            fname = f"{int(time.time())}-{uuid.uuid4().hex[:8]}.png"
            img.save(library.OUTPUT_DIR / fname)
            data.append({"url": str(request.base_url).rstrip("/") + f"/outputs/{fname}"})
    return {"created": int(time.time()), "model": model_id, "seed": seed, "data": data}
