"""Hardware detection: CPU-only vs GPU + CPU, and sensible runtime settings."""
import os
import platform
import shutil
import subprocess


def _run(cmd, timeout=8):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""


def cpu_info():
    name = platform.processor() or ""
    system = platform.system()
    if system == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        name = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
    elif system == "Darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or name
    elif system == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
        if out:
            name = out.splitlines()[0].strip()
    info = {"name": name or "unknown", "threads": os.cpu_count() or 1, "arch": platform.machine()}
    try:
        import psutil
        info["cores"] = psutil.cpu_count(logical=False) or info["threads"]
    except Exception:
        info["cores"] = info["threads"]
    return info


def ram_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024**2, 1)
    except OSError:
        pass
    return None


def nvidia_gpus():
    if not shutil.which("nvidia-smi"):
        return []
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits"])
    if not out:
        out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 3:
            continue
        try:
            vram = round(float(p[1]) / 1024, 1)
        except ValueError:
            vram = None
        gpus.append({"vendor": "nvidia", "name": p[0], "vram_gb": vram, "driver": p[2],
                     "compute_cap": p[3] if len(p) > 3 else None})
    return gpus


def other_gpus():
    """AMD / Intel / Apple adapters (names only; VRAM is not reliably available)."""
    gpus = []
    system = platform.system()
    if system == "Darwin" and platform.machine() == "arm64":
        gpus.append({"vendor": "apple", "name": "Apple Silicon (unified memory)", "vram_gb": None})
    elif system == "Linux" and shutil.which("lspci"):
        for line in _run(["lspci"]).splitlines():
            low = line.lower()
            if ("vga" in low or "3d controller" in low or "display controller" in low) and "nvidia" not in low:
                vendor = "amd" if ("amd" in low or "ati" in low) else "intel" if "intel" in low else "other"
                gpus.append({"vendor": vendor, "name": line.split(": ", 1)[-1], "vram_gb": None})
    elif system == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_VideoController).Name"])
        for name in out.splitlines():
            name = name.strip()
            if name and "nvidia" not in name.lower():
                low = name.lower()
                vendor = "amd" if ("amd" in low or "radeon" in low) else "intel" if "intel" in low else "other"
                gpus.append({"vendor": vendor, "name": name, "vram_gb": None})
    return gpus


def torch_info():
    try:
        import torch
    except Exception:
        return {"installed": False}
    info = {"installed": True, "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_build": getattr(torch.version, "cuda", None),
            "hip_build": getattr(torch.version, "hip", None),
            "mps_available": bool(getattr(torch.backends, "mps", None)
                                  and torch.backends.mps.is_available())}
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info["cuda_device"] = props.name
        info["cuda_vram_gb"] = round(props.total_memory / 1024**3, 1)
    return info


def recommend(gpus, t):
    """Pick device/dtype/memory options from what was found."""
    notes = []
    device, dtype, vram = "cpu", "float32", None
    if t.get("cuda_available"):
        device, dtype, vram = "cuda", "float16", t.get("cuda_vram_gb")
    elif t.get("mps_available"):
        device, dtype = "mps", "float16"
    else:
        nv = [g for g in gpus if g["vendor"] == "nvidia"]
        if nv and not t.get("installed"):
            notes.append("NVIDIA GPU found but PyTorch is not installed yet. "
                         "Run `python run.py setup` to install the matching CUDA build.")
        elif nv:
            notes.append("NVIDIA GPU found but this PyTorch build has no CUDA support. "
                         "Run `python run.py setup --force-torch` to reinstall the CUDA build.")
        elif any(g["vendor"] == "amd" for g in gpus):
            notes.append("AMD GPU found. ROCm PyTorch works on Linux only (`python run.py setup`); "
                         "on Windows this will run on CPU.")
        elif not t.get("installed"):
            notes.append("PyTorch is not installed yet. Run `python run.py setup`.")
    if device == "cuda" and vram is None:
        vram = next((g["vram_gb"] for g in gpus if g["vendor"] == "nvidia"), None)
    low_vram = device == "cuda" and vram is not None and vram < 4
    rec = {
        "device": device,
        "dtype": dtype,
        "mode": "GPU + CPU" if device != "cpu" else "CPU only",
        "cpu_offload": low_vram,
        "attention_slicing": (device == "cuda" and vram is not None and vram < 8) or device == "mps",
        "default_steps": 20 if device != "cpu" else 12,
        "default_size": 512,
        "notes": notes,
    }
    if device == "cpu":
        notes.append("CPU generation works but is slow (roughly minutes per 512x512 image). "
                     "The small models in the library are much faster than SD 1.5.")
    if low_vram:
        notes.append("Under 4 GB VRAM: model CPU-offload is enabled automatically.")
    return rec


_cache = {}


def detect(refresh=False, include_torch=True):
    key = "torch" if include_torch else "notorch"
    if key in _cache and not refresh:
        return _cache[key]
    gpus = nvidia_gpus() + other_gpus()
    t = torch_info() if include_torch else {"installed": False}
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": cpu_info(),
        "ram_gb": ram_gb(),
        "gpus": gpus,
        "torch": t,
        "recommended": recommend(gpus, t),
    }
    _cache[key] = info
    return info


if __name__ == "__main__":
    import json
    print(json.dumps(detect(), indent=2))
