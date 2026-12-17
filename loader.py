"""Model loader: loads one pipeline at a time on the best available device and generates images."""
import os
import threading
import time

import hardware
import library

FAKE = os.environ.get("LOCALIMG_FAKE") == "1"  # dev/test flag: no torch, placeholder images


class ModelManager:
    def __init__(self):
        self.lock = threading.RLock()
        self.pipe = None
        self.model_id = None
        self.settings = {}
        self.loaded_at = None

    # ---- status -------------------------------------------------------
    def status(self):
        return {"loaded": self.model_id, "settings": self.settings, "loaded_at": self.loaded_at, "fake": FAKE}

    # ---- unload / load ------------------------------------------------
    def unload(self):
        with self.lock:
            self.pipe = None
            self.model_id = None
            self.settings = {}
            if not FAKE:
                import gc
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    def load(self, model_id, device=None, dtype=None, offload=None):
        with self.lock:
            inst = library.installed()
            if model_id not in inst:
                raise KeyError(f"Model '{model_id}' is not installed")
            rec = hardware.detect()["recommended"]
            device = device or rec["device"]
            dtype = dtype or (rec["dtype"] if device == rec["device"] else
                              ("float16" if device in ("cuda", "mps") else "float32"))
            offload = rec["cpu_offload"] if offload is None else offload
            settings = {"device": device, "dtype": dtype, "cpu_offload": bool(offload and device == "cuda")}
            if self.model_id == model_id and self.settings == settings:
                return self.status()
            self.unload()
            if FAKE:
                self.pipe = "fake"
            else:
                self.pipe = self._build(inst[model_id], settings, rec)
            self.model_id, self.settings, self.loaded_at = model_id, settings, int(time.time())
            return self.status()

    def _build(self, info, s, rec):
        import torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

        torch_dtype = getattr(torch, s["dtype"])
        common = dict(torch_dtype=torch_dtype, safety_checker=None, requires_safety_checker=False)
        if info.get("kind") == "single_file":
            pipe = StableDiffusionPipeline.from_single_file(info["path"], **common)
        else:
            kw = dict(common, use_safetensors=True)
            if info.get("variant"):
                kw["variant"] = info["variant"]
            pipe = StableDiffusionPipeline.from_pretrained(info["path"], **kw)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        dev = s["device"]
        if dev == "cuda" and s["cpu_offload"]:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(dev)
        if rec["attention_slicing"] or dev in ("cpu", "mps"):
            pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
        return pipe

    # ---- generate -----------------------------------------------------
    def generate(self, model_id, prompt, negative_prompt=None, width=512, height=512, steps=None,
                 guidance_scale=7.5, n=1, seed=None):
        with self.lock:
            if self.model_id != model_id:
                self.load(model_id)
            rec = hardware.detect()["recommended"]
            steps = steps or rec["default_steps"]
            width, height = [max(64, min(1024, int(v) // 8 * 8)) for v in (width, height)]
            base_seed = int(seed) if seed is not None else int.from_bytes(os.urandom(4), "big")
            images = []
            for i in range(n):
                if FAKE:
                    images.append(_fake_image(prompt, width, height, base_seed + i))
                    continue
                import torch
                gen = torch.Generator("cpu").manual_seed(base_seed + i)
                out = self.pipe(prompt=prompt, negative_prompt=negative_prompt, width=width, height=height,
                                num_inference_steps=steps, guidance_scale=guidance_scale, generator=gen)
                images.append(out.images[0])
            return images, base_seed


def _fake_image(prompt, w, h, seed):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = ((x * 255 // w + seed) % 256, (y * 255 // h) % 256, 160)
    ImageDraw.Draw(img).text((10, 10), f"FAKE: {prompt[:60]}", fill="white")
    return img


manager = ModelManager()
