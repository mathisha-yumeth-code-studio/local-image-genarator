"""Model installer: plans a minimal download from Hugging Face, enforces size limits, runs jobs."""
import shutil
import threading
import time
import uuid

import library

COMPONENTS = {"unet": "diffusion_pytorch_model", "vae": "diffusion_pytorch_model", "text_encoder": "model"}
JOBS = {}
_lock = threading.Lock()


class InstallError(Exception):
    pass


def plan(repo, max_gb=None):
    """Pick only the files needed (safetensors, fp16 when every component has it).

    Returns {"files": [...], "size_bytes": int, "variant": "fp16"|None}.
    """
    from huggingface_hub import HfApi
    try:
        info = HfApi().model_info(repo, files_metadata=True)
    except Exception as e:
        raise InstallError(f"Could not read {repo} from Hugging Face ({e}). "
                           "Check your internet connection / HF_TOKEN.")
    sizes = {s.rfilename: (s.size or 0) for s in info.siblings}
    names = set(sizes)

    chosen = {f for f in names
              if f.endswith((".json", ".txt"))
              and not f.startswith(("safety_checker/", "feature_extractor/"))}

    fp16 = {c: f"{c}/{base}.fp16.safetensors" for c, base in COMPONENTS.items()}
    plain = {c: f"{c}/{base}.safetensors" for c, base in COMPONENTS.items()}
    if all(f in names for f in fp16.values()):
        variant, weights = "fp16", list(fp16.values())
    elif all(f in names for f in plain.values()):
        variant, weights = None, list(plain.values())
    else:
        raise InstallError(f"{repo} does not have a standard Stable Diffusion safetensors layout "
                           "(unet/, vae/, text_encoder/).")
    chosen.update(weights)
    if "model_index.json" not in chosen:
        raise InstallError(f"{repo} is not a diffusers repo (no model_index.json).")

    total = sum(sizes[f] for f in chosen)
    if max_gb and total > max_gb * 1e9:
        raise InstallError(f"{repo} needs {total / 1e9:.2f} GB, over the {max_gb} GB limit.")
    return {"files": sorted(chosen), "size_bytes": total, "variant": variant}


def _run(job, entry, force):
    from huggingface_hub import snapshot_download
    mid = entry["id"]
    target = library.MODELS_DIR / mid
    try:
        if mid in library.installed():
            job.update(status="done", message="Already installed", total=0)
            return
        max_gb = None if force else entry.get("max_gb")
        p = plan(entry["repo"], max_gb)
        job.update(total=p["size_bytes"], status="downloading",
                   message=f"Downloading {p['size_bytes'] / 1e9:.2f} GB ({p['variant'] or 'fp32'} weights)")
        free = shutil.disk_usage(library.MODELS_DIR).free
        if free < p["size_bytes"] * 1.1:
            raise InstallError(f"Not enough disk space: need ~{p['size_bytes'] / 1e9:.1f} GB, "
                               f"{free / 1e9:.1f} GB free.")
        snapshot_download(repo_id=entry["repo"], allow_patterns=p["files"], local_dir=str(target))
        library.write_marker(mid, {"kind": "diffusers", "repo": entry["repo"], "variant": p["variant"],
                                   "size_bytes": library.dir_size(target), "name": entry["name"]})
        job.update(status="done", message="Installed")
    except Exception as e:
        job.update(status="error", message=str(e))


def start_install(entry, force=False):
    with _lock:
        for j in JOBS.values():
            if j["model_id"] == entry["id"] and j["status"] in ("planning", "downloading"):
                return j["id"]
        jid = uuid.uuid4().hex[:8]
        job = {"id": jid, "model_id": entry["id"], "status": "planning", "message": "Checking repo...",
               "total": 0, "started": time.time()}
        JOBS[jid] = job
    threading.Thread(target=_run, args=(job, entry, force), daemon=True).start()
    return jid


def job_view(job):
    j = dict(job)
    done = library.dir_size(library.MODELS_DIR / j["model_id"]) if j["status"] == "downloading" else 0
    if j["status"] == "done":
        done = j["total"]
    j["done"] = min(done, j["total"]) if j["total"] else done
    j["progress"] = round(j["done"] / j["total"], 3) if j["total"] else (1.0 if j["status"] == "done" else 0.0)
    return j


def get_job(jid):
    j = JOBS.get(jid)
    return job_view(j) if j else None


def all_jobs():
    return [job_view(j) for j in JOBS.values()]
