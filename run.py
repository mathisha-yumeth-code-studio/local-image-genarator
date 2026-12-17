#!/usr/bin/env python3
"""Local image generator CLI.

  python run.py setup              detect hardware, install the right PyTorch + dependencies
  python run.py hardware           show CPU / GPU detection and recommended settings
  python run.py bootstrap          install SD 1.5 and the small (<2 GB) model
  python run.py list               model library
  python run.py install <id>       install a model (e.g. sd15, tiny-sd)
  python run.py generate "prompt"  one-off generation to outputs/
  python run.py serve              start web UI + OpenAI-compatible API (default)
"""
import argparse
import json
import platform
import subprocess
import sys
import time
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows without dev mode


def cmd_hardware(a):
    import hardware
    info = hardware.detect(refresh=True)
    print(json.dumps(info, indent=2))
    r = info["recommended"]
    print(f"\n=> Mode: {r['mode']} (device={r['device']}, dtype={r['dtype']})")
    for n in r["notes"]:
        print("   -", n)


def torch_install_cmd(a):
    import hardware
    info = hardware.detect(refresh=True, include_torch=False)
    nv = [g for g in info["gpus"] if g["vendor"] == "nvidia"]
    amd = [g for g in info["gpus"] if g["vendor"] == "amd"]
    cmd = [sys.executable, "-m", "pip", "install", "torch"]
    if nv:
        caps = []
        for g in nv:
            try:
                caps.append(float(g.get("compute_cap")))
            except (TypeError, ValueError):
                pass
        idx = a.cuda or ("cu128" if caps and max(caps) >= 12.0 else "cu126")
        cmd += ["--index-url", f"https://download.pytorch.org/whl/{idx}"]
        label = f"NVIDIA GPU ({nv[0]['name']}) -> CUDA wheels {idx}"
    elif amd and platform.system() == "Linux":
        cmd += ["--index-url", f"https://download.pytorch.org/whl/{a.rocm}"]
        label = f"AMD GPU -> ROCm wheels {a.rocm}"
    elif platform.system() == "Darwin":
        label = "macOS -> default wheels (Apple GPU via MPS on Apple Silicon)"
    else:
        cmd += ["--index-url", "https://download.pytorch.org/whl/cpu"]
        label = "no supported GPU -> CPU-only wheels"
    return label, cmd


def cmd_setup(a):
    label, cmd = torch_install_cmd(a)
    print("Detected:", label)
    req = [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"]
    try:
        import torch  # noqa: F401
        have_torch = True
    except Exception:
        have_torch = False
    steps = []
    if a.force_torch or not have_torch:
        steps.append(cmd + (["--force-reinstall"] if a.force_torch else []))
    else:
        print("PyTorch already installed (use --force-torch to reinstall for your GPU).")
    steps.append(req)
    for s in steps:
        print("$", " ".join(s))
        if not a.dry_run:
            subprocess.check_call(s)
    if not a.dry_run:
        print("\nDone. Next: python run.py bootstrap   then   python run.py serve")


def _install(model_id, force=False):
    import installer
    import library
    entry = library.get_entry(model_id)
    if not entry:
        sys.exit(f"Unknown model '{model_id}'. Run: python run.py list")
    jid = installer.start_install(entry, force)
    last = ""
    while True:
        j = installer.get_job(jid)
        line = f"[{model_id}] {j['status']} {j['progress'] * 100:5.1f}%  {j['message']}"
        if line != last:
            print(line, flush=True)
            last = line
        if j["status"] in ("done", "error"):
            return j["status"] == "done"
        time.sleep(2)


def cmd_install(a):
    sys.exit(0 if _install(a.id, a.force) else 1)


def cmd_bootstrap(a):
    ok = all([_install("sd15"), _install("tiny-sd")])
    sys.exit(0 if ok else 1)


def cmd_list(a):
    import library
    for m in library.view():
        flag = "installed" if m["installed"] else "-"
        print(f"{m['id']:<14} {flag:<10} {m.get('size_hint', ''):<38} {m['name']}")


def cmd_generate(a):
    import library
    from loader import manager
    inst = library.installed()
    mid = a.model or next(iter(inst), None)
    if mid not in inst:
        sys.exit("No such installed model. Run: python run.py list")
    imgs, seed = manager.generate(mid, a.prompt, a.negative, a.width, a.height, a.steps, a.cfg, a.n, a.seed)
    for i, img in enumerate(imgs):
        p = library.OUTPUT_DIR / f"cli-{int(time.time())}-{i}.png"
        img.save(p)
        print("saved", p, "(seed", seed + i, ")")


def cmd_serve(a):
    import uvicorn
    import hardware
    r = hardware.detect()["recommended"]
    print(f"Hardware mode: {r['mode']} (device={r['device']})")
    for n in r["notes"]:
        print(" -", n)
    print(f"UI:  http://{a.host}:{a.port}/\nAPI: http://{a.host}:{a.port}/v1  (OpenAI-compatible)")
    uvicorn.run("server:app", host=a.host, port=a.port)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("setup")
    s.add_argument("--cuda", help="force CUDA wheel tag, e.g. cu121, cu126, cu128")
    s.add_argument("--rocm", default="rocm6.4")
    s.add_argument("--force-torch", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(f=cmd_setup)
    sub.add_parser("hardware").set_defaults(f=cmd_hardware)
    sub.add_parser("bootstrap").set_defaults(f=cmd_bootstrap)
    sub.add_parser("list").set_defaults(f=cmd_list)
    s = sub.add_parser("install")
    s.add_argument("id")
    s.add_argument("--force", action="store_true", help="ignore the size limit")
    s.set_defaults(f=cmd_install)
    s = sub.add_parser("generate")
    s.add_argument("prompt")
    s.add_argument("--model")
    s.add_argument("--negative")
    s.add_argument("--width", type=int, default=512)
    s.add_argument("--height", type=int, default=512)
    s.add_argument("--steps", type=int)
    s.add_argument("--cfg", type=float, default=7.5)
    s.add_argument("--n", type=int, default=1)
    s.add_argument("--seed", type=int)
    s.set_defaults(f=cmd_generate)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(f=cmd_serve)
    a = p.parse_args()
    if not a.cmd:
        a = p.parse_args(["serve"])
    a.f(a)


if __name__ == "__main__":
    main()
