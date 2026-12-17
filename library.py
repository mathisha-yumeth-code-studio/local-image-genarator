"""Model library: catalog (built-in + custom) and what is installed on disk."""
import json
import os
import re
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).parent
MODELS_DIR = Path(os.environ.get("LOCALIMG_MODELS_DIR", ROOT / "models"))
OUTPUT_DIR = Path(os.environ.get("LOCALIMG_OUTPUT_DIR", ROOT / "outputs"))
MARKER = ".localimg.json"
CUSTOM_FILE = MODELS_DIR / "custom_catalog.json"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def slug(text):
    return re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-")[:60] or "model"


def _custom():
    try:
        return json.loads(CUSTOM_FILE.read_text())
    except Exception:
        return []


def catalog():
    built_in = json.loads((ROOT / "models.json").read_text())["models"]
    return built_in + _custom()


def get_entry(model_id):
    for e in catalog():
        if e["id"] == model_id:
            return e
    return None


def add_custom(repo, model_id=None, name=None, max_gb=None):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("repo must look like 'owner/name'")
    model_id = slug(model_id or repo.split("/")[1])
    if get_entry(model_id):
        raise ValueError(f"id '{model_id}' already exists")
    entry = {"id": model_id, "name": name or repo, "repo": repo, "kind": "diffusers",
             "custom": True, "description": "Custom Hugging Face repo (Stable Diffusion 1.x layout)."}
    if max_gb:
        entry["max_gb"] = float(max_gb)
    items = _custom() + [entry]
    CUSTOM_FILE.write_text(json.dumps(items, indent=2))
    return entry


def dir_size(path):
    total = 0
    for dirpath, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return total


def installed():
    """{model_id: marker dict} for every fully installed model."""
    result = {}
    for d in MODELS_DIR.iterdir():
        m = d / MARKER
        if d.is_dir() and m.exists():
            try:
                info = json.loads(m.read_text())
                info["path"] = info.get("path") or str(d)
                result[d.name] = info
            except Exception:
                pass
    return result


def write_marker(model_id, info):
    d = MODELS_DIR / model_id
    d.mkdir(parents=True, exist_ok=True)
    info = {**info, "installed_at": int(time.time())}
    (d / MARKER).write_text(json.dumps(info, indent=2))


def remove(model_id):
    d = MODELS_DIR / model_id
    if not d.exists() or d.resolve().parent != MODELS_DIR.resolve():
        raise KeyError(model_id)
    shutil.rmtree(d)


def import_single_file(path, name=None):
    """Register an existing .safetensors/.ckpt SD 1.x checkpoint (referenced in place)."""
    p = Path(path).expanduser()
    if not p.is_file() or p.suffix.lower() not in (".safetensors", ".ckpt"):
        raise ValueError("path must be an existing .safetensors or .ckpt file")
    model_id = slug(name or p.stem)
    write_marker(model_id, {"kind": "single_file", "path": str(p), "repo": None,
                            "size_bytes": p.stat().st_size, "name": name or p.stem})
    return model_id


def view():
    """Catalog entries merged with install state, plus imported files."""
    inst = installed()
    items = []
    for e in catalog():
        items.append({**e, "installed": e["id"] in inst, "info": inst.get(e["id"])})
    known = {e["id"] for e in catalog()}
    for mid, info in inst.items():
        if mid not in known:
            items.append({"id": mid, "name": info.get("name", mid), "kind": info.get("kind"),
                          "repo": info.get("repo"), "description": "Imported local checkpoint.",
                          "installed": True, "info": info, "custom": True})
    return items
