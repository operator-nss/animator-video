"""Download official ComfyUI weights, with resume and SHA256 verification."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request
from range_download import fetch

ROOT = Path(__file__).resolve().parents[1]
REPO = "Comfy-Org/HunyuanVideo_1.5_repackaged"
FILES = {
    "diffusion_models": "hunyuanvideo1.5_480p_i2v_step_distilled_fp8_scaled.safetensors",
    "text_encoders": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
    "vae": "hunyuanvideo15_vae_fp16.safetensors",
}
WAN_REPO = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
WAN_FILES = {
    "diffusion_models": ["wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                         "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"],
    "text_encoders": ["umt5_xxl_fp8_e4m3fn_scaled.safetensors"],
    "vae": ["wan_2.1_vae.safetensors"],
}

def download(folder, name, repo=REPO, prefix="split_files/"):
    remote = f"{prefix}{folder}/{name}" if prefix else name
    parent = remote.rpartition('/')[0]
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main/{parent}") as response:
        listing = json.load(response)
    info = next(item for item in listing if item['path'] == remote)
    target = ROOT / "runtime/ComfyUI/models" / folder / name
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix('.partial')
    if not target.exists():
        print(f"Downloading {name}: {info['size']/1e9:.2f} GB", flush=True)
        fetch(f'https://huggingface.co/{repo}/resolve/main/{remote}', partial, info['size'], workers=4)
        if partial.stat().st_size != info['size']:
            raise RuntimeError(f'Wrong download size: {name}')
        check = partial
    else:
        check = target
    with check.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != info['lfs']['oid']:
        raise RuntimeError(f'SHA256 mismatch: {name}')
    if check == partial:
        partial.rename(target)
    print(f"Verified {name}", flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', choices=['hunyuan', 'wan'], default='hunyuan',
                        help="Which model set to fetch (wan = Wan 2.2 14B FLF2V, ~36 GB)")
    engine = parser.parse_args().engine
    if engine == 'wan':
        jobs = [(folder, name, WAN_REPO) for folder, names in WAN_FILES.items() for name in names]
    else:
        jobs = [(folder, name, REPO) for folder, name in FILES.items()]
        jobs.append(('text_encoders', 'byt5_small_glyphxl_fp16.safetensors', REPO))
        jobs.append(('clip_vision', 'sigclip_vision_patch14_384.safetensors', 'Comfy-Org/sigclip_vision_384', ''))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(lambda args: download(*args), jobs):
            pass
