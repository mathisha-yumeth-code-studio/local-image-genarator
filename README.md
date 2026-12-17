# Local Image Generator

Runs Stable Diffusion 1.5 and small (<2 GB) models on your own machine, on **CPU only** or **GPU + CPU**,
with a model library, installer, loader and an **OpenAI-compatible API** (`/v1/images/generations`).

## Demo

Watch [docs/demo.mp4](docs/demo.mp4) (33 s).

| Install | Hardware + model library |
|---|---|
| ![install](docs/screenshots/install.jpg) | ![library](docs/screenshots/ui-hardware-and-library.jpg) |
| **Generate** | **OpenAI-compatible API** |
| ![generate](docs/screenshots/ui-generate-and-api.jpg) | ![api](docs/screenshots/openai-api.jpg) |

Screenshots use demo mode with placeholder images (`LOCALIMG_FAKE=1`); real runs produce Stable Diffusion images.

## Quick start (Windows and Linux/macOS)

**Windows:** double-click `install.bat` (needs Python 3.10+ from python.org), then `start.bat`.
**Linux/macOS:** `./install.sh`, then `./start.sh`.

Both create a `.venv`, detect your hardware, install the matching PyTorch (CUDA / ROCm on Linux / CPU),
download SD 1.5 and Tiny SD, and start the UI at http://127.0.0.1:8000/. Pass `--cuda cu121` etc. to the install script to override.
On Windows, AMD/Intel GPUs run on CPU (no ROCm for Windows PyTorch); NVIDIA uses CUDA.

Manual steps:

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
python run.py setup        # detects CPU/GPU, installs the matching PyTorch + dependencies
python run.py hardware     # shows what was detected and how it will run
python run.py bootstrap    # installs SD 1.5 (~2.1 GB) and Tiny SD (<2 GB)
python run.py serve        # UI at http://127.0.0.1:8000/  API at http://127.0.0.1:8000/v1
```

`python run.py setup --dry-run` prints the pip commands without running them.
Override the wheel with `--cuda cu121` (older drivers) or `--rocm rocm6.4` if needed.

## Hardware detection

| Found | Runs as |
|---|---|
| NVIDIA GPU + CUDA PyTorch | `cuda`, fp16. Under 4 GB VRAM: model CPU-offload is turned on automatically; under 8 GB: attention slicing |
| Apple Silicon | `mps`, fp16 |
| Anything else (incl. AMD on Windows) | `cpu`, fp32 |

If a GPU is present but PyTorch has no CUDA build, `hardware` and the UI tell you how to fix it.
You can override per model with `POST /api/models/<id>/load` (`device`, `dtype`, `cpu_offload`).

## Model library

Built in: `sd15` (Stable Diffusion 1.5), `tiny-sd`, `small-sd`, `bk-sdm-small`.
The three small ones carry a **2 GB limit**: the installer reads the real file sizes from Hugging Face
and refuses to download if the total is over (`--force` ignores the limit).
Only the needed safetensors files are fetched (fp16 when available). No safety checker is loaded.

- Add any SD 1.x diffusers repo from the UI ("Add custom model") or `POST /api/library/custom`.
- Import a local `.safetensors`/`.ckpt` checkpoint (referenced in place). Loading a single-file checkpoint
  may fetch its config from Hugging Face the first time.
- Set `HF_TOKEN` for gated repos. Models go in `./models` (`LOCALIMG_MODELS_DIR` to change).

## OpenAI-compatible API

```python
from openai import OpenAI
import base64
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
r = client.images.generate(model="tiny-sd", prompt="a red fox in the snow", size="512x512",
                           extra_body={"steps": 20, "seed": 42, "negative_prompt": "blurry"})
open("out.png", "wb").write(base64.b64decode(r.data[0].b64_json))
```

- `GET /v1/models`, `GET /v1/models/{id}`, `POST /v1/images/generations`
- Fields: `model, prompt, n (1-8), size ("512x512"), response_format ("b64_json" default, or "url")`.
  Extras: `negative_prompt, steps, guidance_scale, seed`.
- Model names `dall-e-2`, `dall-e-3`, `gpt-image-1`, `default` map to the loaded/default model,
  so existing OpenAI clients work unchanged. Default model: `LOCALIMG_DEFAULT_MODEL`.
- Errors use OpenAI's `{"error": {...}}` shape.
- Auth: set `LOCALIMG_API_KEY` and clients must send `Authorization: Bearer <key>`.
- Not implemented: `/v1/images/edits` and `/v1/images/variations`.

Management API (used by the UI): `/api/hardware`, `/api/library`, `/api/models/{id}/install|load|unload`,
`DELETE /api/models/{id}`, `/api/jobs`.

The server binds to `127.0.0.1` by default. If you use `--host 0.0.0.0`, set `LOCALIMG_API_KEY`.

## Files

`hardware.py` detection - `library.py` catalog/installed models - `installer.py` download jobs -
`loader.py` pipeline loading + generation - `server.py` API - `ui.html` web UI - `run.py` CLI - `models.json` built-in catalog.

Dev flag: `LOCALIMG_FAKE=1` serves placeholder images without PyTorch (for testing the API/UI).
