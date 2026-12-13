"""Download official or custom Hugging Face ComfyUI weights, with resume and SHA256 verification."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import urllib.parse
import urllib.request

from range_download import fetch
from models import ROOT, get_model, get_hf_token, list_loras, model_file_path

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


def _hf_file_meta(repo, remote_path, revision='main', token=''):
    parent = remote_path.rpartition('/')[0]
    rev_q = urllib.parse.quote(revision or 'main', safe='')
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev_q}"
    if parent:
        url += '/' + urllib.parse.quote(parent, safe='/')
    req = urllib.request.Request(url, headers={'User-Agent': 'animator-video/1.0'})
    if token:
        req.add_header('Authorization', f'Bearer {token}')
    with urllib.request.urlopen(req, timeout=30) as response:
        listing = json.load(response)
    info = next((item for item in listing if item.get('path') == remote_path), None)
    if not info:
        raise RuntimeError(f'File not found on Hugging Face: {repo}/{remote_path}')
    size = int(info.get('size') or (info.get('lfs') or {}).get('size') or 0)
    oid = (info.get('lfs') or {}).get('oid') or ''
    return size, oid


def download_spec(spec, token='', root=None):
    """Download and verify a single file spec dict: {folder, name, repo?, remote_path?, revision?, url?, size?, sha256?}."""
    folder = spec['folder']
    name = spec['name']
    repo = str(spec.get('repo') or '').strip()
    remote_path = str(spec.get('remote_path') or '').strip().lstrip('/')
    revision = str(spec.get('revision') or 'main').strip() or 'main'
    url = str(spec.get('url') or '').strip()
    size = int(spec.get('size') or 0)
    expected_sha = str(spec.get('sha256') or '').strip()

    if repo and remote_path:
        if not size or not expected_sha:
            try:
                api_size, api_oid = _hf_file_meta(repo, remote_path, revision=revision, token=token)
                size = api_size or size
                expected_sha = api_oid or expected_sha
            except Exception:
                if not size and not url:
                    raise
        if not url:
            rev_q = urllib.parse.quote(revision, safe='')
            path_q = urllib.parse.quote(remote_path, safe='/')
            url = f'https://huggingface.co/{repo}/resolve/{rev_q}/{path_q}'
    elif not url:
        raise RuntimeError(f'No download source specified for {name}')

    target = model_file_path(folder, name, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.partial')

    if not target.exists():
        size_gb = size / 1e9 if size else 0.0
        print(f"Downloading {name}: {size_gb:.2f} GB", flush=True)
        fetch(url, partial, size, workers=4, token=token)
        if size and partial.stat().st_size != size:
            raise RuntimeError(f'Wrong download size: {name}')
        check = partial
    else:
        check = target

    if expected_sha:
        with check.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        if digest != expected_sha:
            raise RuntimeError(f'SHA256 mismatch: {name}')

    if check == partial:
        partial.replace(target)
    print(f"Verified {name}", flush=True)


def download(folder, name, repo=REPO, prefix="split_files/", revision='main', token=''):
    """Backward-compatible helper for downloading an official HF file."""
    remote = f"{prefix}{folder}/{name}" if prefix else name
    download_spec({
        'folder': folder, 'name': name, 'repo': repo,
        'remote_path': remote, 'revision': revision,
    }, token=token)


def _jobs_for_engine(engine):
    model = get_model(engine)
    if model:
        return model['files']
    for lr in list_loras():
        if lr.get('id') == engine or lr.get('name') == engine:
            return lr.get('files') or [{
                'folder': 'loras', 'name': lr['name'],
                'repo': lr.get('repo', ''), 'remote_path': lr.get('remote_path', ''),
                'revision': lr.get('revision', 'main'), 'url': lr.get('url', ''),
                'size': lr.get('size', 0), 'sha256': lr.get('sha256', ''),
            }]
    raise SystemExit(f'Unknown model/engine id: {engine}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', default='hunyuan',
                        help="Model ID to fetch (hunyuan, wan, wan22_5b, or custom model/lora ID)")
    parser.add_argument('--spec', type=Path, default=None,
                        help="Optional JSON file with a list of file specs to download")
    args = parser.parse_args()
    token = os.environ.get('HF_TOKEN', '').strip() or get_hf_token()
    if args.spec:
        jobs = json.loads(args.spec.read_text(encoding='utf-8'))
    else:
        jobs = _jobs_for_engine(args.engine)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda spec: download_spec(spec, token=token), jobs))
