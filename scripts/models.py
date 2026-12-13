"""Model catalog, Hugging Face URL inspector, custom model registry, and auto-binding."""
from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_CONFIG_FILE = ROOT / '.ui-models.json'

WEIGHT_EXTS = ('.safetensors', '.gguf', '.ckpt', '.pt', '.pth', '.bin', '.sft')
MODEL_FOLDERS = ('diffusion_models', 'unet', 'text_encoders', 'vae', 'clip_vision', 'loras', 'checkpoints')

HUNYUAN_REPO = 'Comfy-Org/HunyuanVideo_1.5_repackaged'
WAN_REPO = 'Comfy-Org/Wan_2.2_ComfyUI_Repackaged'
SIGCLIP_REPO = 'Comfy-Org/sigclip_vision_384'
FLUX_ENC_REPO = 'comfyanonymous/flux_text_encoders'

WAN22_LIGHTX2V_LORAS = [
    {
        'role': 'lora',
        'folder': 'loras',
        'name': 'wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors',
        'title': 'Wan 2.2 LightX2V 4-step (high-noise)',
        'repo': WAN_REPO,
        'remote_path': 'split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors',
        'revision': 'main',
        'size': 1_226_977_424,
        'target': 'high',
        'strength': 1.0,
    },
    {
        'role': 'lora',
        'folder': 'loras',
        'name': 'wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors',
        'title': 'Wan 2.2 LightX2V 4-step (low-noise)',
        'repo': WAN_REPO,
        'remote_path': 'split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors',
        'revision': 'main',
        'size': 1_226_977_424,
        'target': 'low',
        'strength': 1.0,
    },
]
WAN22_LIGHTX2V_NAMES = {x['name'] for x in WAN22_LIGHTX2V_LORAS}
WAN22_LIGHTX2V_PARAMS = {'steps': 6, 'cfg': 1.0, 'shift': 5.0, 'sampler': 'euler', 'scheduler': 'simple'}

FAMILY_INFO = {
    'hunyuan': {
        'label': 'HunyuanVideo 1.5 (I2V)',
        'short': 'Hunyuan 1.5',
        'supports_end_frame': True,
        'default_params': {'steps': 12, 'cfg': 1.0, 'shift': 7.0, 'sampler': 'euler', 'scheduler': 'simple', 'weight_dtype': 'default'},
        'required_roles': ['unet', 'text_encoder', 'text_encoder2', 'vae', 'clip_vision'],
    },
    'wan22_moe': {
        'label': 'Wan 2.2 14B MoE (high + low noise FLF2V)',
        'short': 'Wan 2.2 MoE',
        'supports_end_frame': True,
        'default_params': {'steps': 20, 'cfg': 4.0, 'shift': 8.0, 'sampler': 'euler', 'scheduler': 'simple', 'weight_dtype': 'default'},
        'required_roles': ['unet_high', 'unet_low', 'text_encoder', 'vae'],
    },
    'wan22_5b': {
        'label': 'Wan 2.2 5B TI2V (один UNet)',
        'short': 'Wan 2.2 5B',
        'supports_end_frame': False,
        'default_params': {'steps': 20, 'cfg': 5.0, 'shift': 8.0, 'sampler': 'euler', 'scheduler': 'simple', 'weight_dtype': 'default'},
        'required_roles': ['unet', 'text_encoder', 'vae'],
    },
    'wan21': {
        'label': 'Wan 2.1 / 2.2 (одиночный UNet I2V/FLF2V)',
        'short': 'Wan I2V',
        'supports_end_frame': True,
        'default_params': {'steps': 20, 'cfg': 6.0, 'shift': 8.0, 'sampler': 'euler', 'scheduler': 'simple', 'weight_dtype': 'default'},
        'required_roles': ['unet', 'text_encoder', 'vae'],
    },
    'ltxv': {
        'label': 'LTX-Video (I2V)',
        'short': 'LTX-Video',
        'supports_end_frame': False,
        'default_params': {'steps': 25, 'cfg': 3.5, 'shift': 0.0, 'sampler': 'euler', 'scheduler': 'simple', 'weight_dtype': 'default'},
        'required_roles': ['checkpoint', 'text_encoder'],
    },
    'lora': {
        'label': 'LoRA (адаптер поверх модели)',
        'short': 'LoRA',
        'supports_end_frame': False,
        'default_params': {'strength': 1.0},
        'required_roles': ['lora'],
    },
    'custom_workflow': {
        'label': 'Свой ComfyUI Workflow JSON',
        'short': 'Custom JSON',
        'supports_end_frame': True,
        'default_params': {'steps': 20, 'cfg': 4.0, 'shift': 7.0, 'sampler': 'euler', 'scheduler': 'simple', 'weight_dtype': 'default'},
        'required_roles': [],
    },
}

ROLE_LABELS = {
    'unet': 'Модель (UNet)',
    'unet_high': 'UNet high-noise',
    'unet_low': 'UNet low-noise',
    'checkpoint': 'Чекпоинт (всё-в-одном)',
    'text_encoder': 'Text Encoder',
    'text_encoder2': 'Text Encoder 2',
    'vae': 'VAE',
    'clip_vision': 'CLIP Vision',
    'lora': 'LoRA',
}

ROLE_DEFAULT_FOLDER = {
    'unet': 'diffusion_models',
    'unet_high': 'diffusion_models',
    'unet_low': 'diffusion_models',
    'checkpoint': 'checkpoints',
    'text_encoder': 'text_encoders',
    'text_encoder2': 'text_encoders',
    'vae': 'vae',
    'clip_vision': 'clip_vision',
    'lora': 'loras',
}

COMPANION_DEFAULTS = {
    'hunyuan': {
        'text_encoder': {
            'role': 'text_encoder', 'folder': 'text_encoders',
            'name': 'qwen_2.5_vl_7b_fp8_scaled.safetensors',
            'repo': HUNYUAN_REPO, 'remote_path': 'split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors',
            'revision': 'main', 'size': 9_380_000_000,
        },
        'text_encoder2': {
            'role': 'text_encoder2', 'folder': 'text_encoders',
            'name': 'byt5_small_glyphxl_fp16.safetensors',
            'repo': HUNYUAN_REPO, 'remote_path': 'split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors',
            'revision': 'main', 'size': 435_000_000,
        },
        'vae': {
            'role': 'vae', 'folder': 'vae',
            'name': 'hunyuanvideo15_vae_fp16.safetensors',
            'repo': HUNYUAN_REPO, 'remote_path': 'split_files/vae/hunyuanvideo15_vae_fp16.safetensors',
            'revision': 'main', 'size': 2_500_000_000,
        },
        'clip_vision': {
            'role': 'clip_vision', 'folder': 'clip_vision',
            'name': 'sigclip_vision_patch14_384.safetensors',
            'repo': SIGCLIP_REPO, 'remote_path': 'sigclip_vision_patch14_384.safetensors',
            'revision': 'main', 'size': 857_000_000,
        },
    },
    'wan22_moe': {
        'text_encoder': {
            'role': 'text_encoder', 'folder': 'text_encoders',
            'name': 'umt5_xxl_fp8_e4m3fn_scaled.safetensors',
            'repo': WAN_REPO, 'remote_path': 'split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors',
            'revision': 'main', 'size': 6_735_906_897,
        },
        'vae': {
            'role': 'vae', 'folder': 'vae',
            'name': 'wan_2.1_vae.safetensors',
            'repo': WAN_REPO, 'remote_path': 'split_files/vae/wan_2.1_vae.safetensors',
            'revision': 'main', 'size': 253_815_318,
        },
    },
    'wan22_5b': {
        'text_encoder': {
            'role': 'text_encoder', 'folder': 'text_encoders',
            'name': 'umt5_xxl_fp8_e4m3fn_scaled.safetensors',
            'repo': WAN_REPO, 'remote_path': 'split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors',
            'revision': 'main', 'size': 6_735_906_897,
        },
        'vae': {
            'role': 'vae', 'folder': 'vae',
            'name': 'wan2.2_vae.safetensors',
            'repo': WAN_REPO, 'remote_path': 'split_files/vae/wan2.2_vae.safetensors',
            'revision': 'main', 'size': 1_409_400_960,
        },
    },
    'wan21': {
        'text_encoder': {
            'role': 'text_encoder', 'folder': 'text_encoders',
            'name': 'umt5_xxl_fp8_e4m3fn_scaled.safetensors',
            'repo': WAN_REPO, 'remote_path': 'split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors',
            'revision': 'main', 'size': 6_735_906_897,
        },
        'vae': {
            'role': 'vae', 'folder': 'vae',
            'name': 'wan_2.1_vae.safetensors',
            'repo': WAN_REPO, 'remote_path': 'split_files/vae/wan_2.1_vae.safetensors',
            'revision': 'main', 'size': 253_815_318,
        },
    },
    'ltxv': {
        'text_encoder': {
            'role': 'text_encoder', 'folder': 'text_encoders',
            'name': 't5xxl_fp8_e4m3fn_scaled.safetensors',
            'repo': FLUX_ENC_REPO, 'remote_path': 't5xxl_fp8_e4m3fn_scaled.safetensors',
            'revision': 'main', 'size': 5_157_348_688,
        },
    },
}

BUILTIN_MODELS = [
    {
        'id': 'hunyuan',
        'name': 'Hunyuan 1.5',
        'icon': '⚡',
        'builtin': True,
        'family': 'hunyuan',
        'description': 'HunyuanVideo 1.5 480p step-distilled — быстрая генерация (~60 с на RTX 5080)',
        'source_url': f'https://huggingface.co/{HUNYUAN_REPO}',
        'params': dict(FAMILY_INFO['hunyuan']['default_params']),
        'loras': [],
        'files': [
            {
                'role': 'unet', 'folder': 'diffusion_models',
                'name': 'hunyuanvideo1.5_480p_i2v_step_distilled_fp8_scaled.safetensors',
                'repo': HUNYUAN_REPO,
                'remote_path': 'split_files/diffusion_models/hunyuanvideo1.5_480p_i2v_step_distilled_fp8_scaled.safetensors',
                'revision': 'main', 'size': 8_335_127_098,
            },
            copy.deepcopy(COMPANION_DEFAULTS['hunyuan']['text_encoder']),
            copy.deepcopy(COMPANION_DEFAULTS['hunyuan']['text_encoder2']),
            copy.deepcopy(COMPANION_DEFAULTS['hunyuan']['clip_vision']),
            copy.deepcopy(COMPANION_DEFAULTS['hunyuan']['vae']),
        ],
    },
    {
        'id': 'wan',
        'name': 'Wan 2.2 14B',
        'icon': '🎯',
        'builtin': True,
        'family': 'wan22_moe',
        'description': 'Wan 2.2 14B FLF2V — нативная связка «первый → последний кадр», точнее переходы и цикл',
        'source_url': f'https://huggingface.co/{WAN_REPO}',
        'params': dict(FAMILY_INFO['wan22_moe']['default_params']),
        'loras': [],
        'files': [
            {
                'role': 'unet_high', 'folder': 'diffusion_models',
                'name': 'wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors',
                'repo': WAN_REPO,
                'remote_path': 'split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors',
                'revision': 'main', 'size': 14_294_742_832,
            },
            {
                'role': 'unet_low', 'folder': 'diffusion_models',
                'name': 'wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors',
                'repo': WAN_REPO,
                'remote_path': 'split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors',
                'revision': 'main', 'size': 14_294_742_832,
            },
            copy.deepcopy(COMPANION_DEFAULTS['wan22_moe']['text_encoder']),
            copy.deepcopy(COMPANION_DEFAULTS['wan22_moe']['vae']),
        ],
    },
    {
        'id': 'wan22_5b',
        'name': 'Wan 2.2 5B',
        'icon': '🪶',
        'builtin': True,
        'family': 'wan22_5b',
        'description': 'Wan 2.2 5B TI2V — компактный вариант (1 файл UNet, ~18 ГБ всего, меньше VRAM)',
        'source_url': f'https://huggingface.co/{WAN_REPO}',
        'params': dict(FAMILY_INFO['wan22_5b']['default_params']),
        'loras': [],
        'files': [
            {
                'role': 'unet', 'folder': 'diffusion_models',
                'name': 'wan2.2_ti2v_5B_fp16.safetensors',
                'repo': WAN_REPO,
                'remote_path': 'split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors',
                'revision': 'main', 'size': 9_999_658_848,
            },
            copy.deepcopy(COMPANION_DEFAULTS['wan22_5b']['text_encoder']),
            copy.deepcopy(COMPANION_DEFAULTS['wan22_5b']['vae']),
        ],
    },
]


def _atomic_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def store_path(root: Path | None = None) -> Path:
    return (Path(root) / '.ui-models.json') if root is not None else MODELS_CONFIG_FILE


def load_store(root: Path | None = None) -> dict:
    path = store_path(root)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(data, dict):
            data.setdefault('hf_token', '')
            data.setdefault('custom_models', [])
            data.setdefault('builtin_overrides', {})
            data.setdefault('loras', [])
            return data
    except Exception:
        pass
    return {'hf_token': '', 'custom_models': [], 'builtin_overrides': {}, 'loras': []}


def save_store(data: dict, root: Path | None = None) -> None:
    _atomic_json(store_path(root), data)


def get_hf_token(root: Path | None = None) -> str:
    return str(load_store(root).get('hf_token') or os.environ.get('HF_TOKEN') or '').strip()


def set_hf_token(token: str, root: Path | None = None) -> None:
    store = load_store(root)
    store['hf_token'] = str(token or '').strip()
    save_store(store, root)


def safe_filename(name: str) -> str:
    clean = Path(str(name or '')).name.strip()
    if not clean or clean in ('.', '..') or any(c in clean for c in '/\\:*?"<>|'):
        raise ValueError(f'Некорректное имя файла: {name!r}')
    return clean


def safe_folder(folder: str) -> str:
    folder = str(folder or '').strip().lower()
    if folder not in MODEL_FOLDERS:
        raise ValueError(f'Недопустимая папка ComfyUI: {folder!r}')
    return folder


def model_file_path(folder: str, name: str, root: Path | None = None) -> Path:
    base = Path(root) if root is not None else ROOT
    return base / 'runtime/ComfyUI/models' / safe_folder(folder) / safe_filename(name)


def file_is_installed(folder: str, name: str, root: Path | None = None) -> bool:
    try:
        p = model_file_path(folder, name, root)
        return p.is_file() and p.stat().st_size > 0
    except ValueError:
        return False


def file_downloaded_bytes(folder: str, name: str, root: Path | None = None) -> int:
    try:
        final = model_file_path(folder, name, root)
    except ValueError:
        return 0
    if final.is_file():
        return final.stat().st_size
    # Resumable chunks from range_download.py (support both <name>.partial and legacy <stem>.partial)
    total = 0
    for partial in (final.with_name(final.name + '.partial'), final.with_suffix('.partial')):
        parts = partial.with_suffix(partial.suffix + '.parts')
        if parts.is_dir():
            for item in parts.iterdir():
                if item.is_file():
                    try:
                        total += item.stat().st_size
                    except OSError:
                        pass
        elif partial.is_file():
            try:
                total += partial.stat().st_size
            except OSError:
                pass
    return total


def _apply_builtin_override(model: dict, override: dict | None) -> dict:
    m = copy.deepcopy(model)
    if not isinstance(override, dict):
        return m
    if isinstance(override.get('params'), dict):
        m['params'] = {**m.get('params', {}), **override['params']}
    if isinstance(override.get('loras'), list):
        m['loras'] = list(override['loras'])
    return m


def estimate_vram_gb(model: dict) -> float:
    """Estimate peak VRAM in GB from primary diffusion/checkpoint weight size (for GPU fit badge)."""
    fam = model.get('family') or ''
    files = model.get('files') or []
    primary = [int(f.get('size') or 0) for f in files if f.get('role') in ('unet', 'unet_high', 'unet_low', 'checkpoint')]
    max_primary_gb = (max(primary) / 1e9) if primary else 0.0
    if max_primary_gb > 0:
        # ComfyUI streams/offloads encoders; peak VRAM tracks largest active UNet + latent/VAE overhead
        return round(max(4.0, max_primary_gb * 1.15 + 2.0), 1)
    defaults = {'hunyuan': 12.0, 'wan22_moe': 16.0, 'wan22_5b': 12.0, 'wan21': 12.0, 'ltxv': 8.0}
    return defaults.get(fam, 12.0)


def gguf_node_installed(root: Path | None = None) -> bool:
    base = Path(root) if root is not None else ROOT
    return (base / 'runtime/ComfyUI/custom_nodes/ComfyUI-GGUF').is_dir()


def search_hf_models(query: str, limit: int = 12, token: str = '', root: Path | None = None) -> list[dict]:
    """Search Hugging Face Hub for video/ComfyUI models or LoRAs."""
    q = str(query or '').strip()
    if not q:
        raise ValueError('Введите запрос для поиска (например Wan 2.2, Hunyuan, LTX-Video, LoRA)')
    limit = max(1, min(25, int(limit or 12)))
    effective_token = str(token or '').strip() or get_hf_token(root)
    url = f'https://huggingface.co/api/models?search={urllib.parse.quote(q)}&sort=downloads&direction=-1&limit={limit}'
    data = _hf_get_json(url, effective_token)
    if not isinstance(data, list):
        return []
    results = []
    for item in data:
        repo = item.get('id') or item.get('modelId') or ''
        if not repo or '/' not in repo:
            continue
        tags = item.get('tags') or []
        results.append({
            'repo': repo,
            'url': f'https://huggingface.co/{repo}',
            'downloads': int(item.get('downloads') or 0),
            'likes': int(item.get('likes') or 0),
            'gated': bool(item.get('gated')),
            'pipeline_tag': item.get('pipeline_tag') or '',
            'tags': [t for t in tags if isinstance(t, str)][:6],
        })
    return results


def list_models(root: Path | None = None) -> list[dict]:
    """Return all built-in + custom models enriched with disk installation status."""
    store = load_store(root)
    overrides = store.get('builtin_overrides') or {}
    raw = [_apply_builtin_override(m, overrides.get(m['id'])) for m in BUILTIN_MODELS]
    for cm in store.get('custom_models') or []:
        if isinstance(cm, dict) and cm.get('id'):
            entry = copy.deepcopy(cm)
            entry['builtin'] = False
            raw.append(entry)
    out = []
    for m in raw:
        files_out = []
        missing = []
        total_bytes = 0
        dl_bytes = 0
        for f in m.get('files') or []:
            ok = file_is_installed(f['folder'], f['name'], root)
            size = int(f.get('size') or 0)
            on_disk = file_downloaded_bytes(f['folder'], f['name'], root)
            if ok and not size:
                size = on_disk
            total_bytes += size
            dl_bytes += size if ok else min(on_disk, size) if size else on_disk
            if not ok:
                missing.append(f['name'])
            files_out.append({**f, 'ok': ok, 'on_disk': on_disk})
        m['files'] = files_out
        m['missing'] = missing
        m['installed'] = len(files_out) > 0 and len(missing) == 0
        m['total_bytes'] = total_bytes
        m['downloaded_bytes'] = dl_bytes
        m['family_label'] = FAMILY_INFO.get(m.get('family'), {}).get('short', m.get('family', ''))
        m['supports_end_frame'] = bool(FAMILY_INFO.get(m.get('family'), {}).get('supports_end_frame', True))
        m['vram_est_gb'] = estimate_vram_gb(m)
        m['needs_gguf'] = any(str(f.get('name', '')).lower().endswith('.gguf') for f in files_out)
        out.append(m)
    return out


def get_model(model_id: str, root: Path | None = None) -> dict | None:
    for m in list_models(root):
        if m['id'] == model_id:
            return m
    return None


def list_loras(root: Path | None = None) -> list[dict]:
    """Return registered LoRAs plus any .safetensors/.pt files found in runtime/ComfyUI/models/loras."""
    base = Path(root) if root is not None else ROOT
    store = load_store(root)
    by_name = {}
    for item in store.get('loras') or []:
        if not isinstance(item, dict) or not item.get('name'):
            continue
        name = item['name']
        ok = file_is_installed('loras', name, root)
        on_disk = file_downloaded_bytes('loras', name, root)
        size = int(item.get('size') or 0) or (on_disk if ok else 0)
        by_name[name] = {**item, 'folder': 'loras', 'ok': ok, 'installed': ok, 'size': size, 'on_disk': on_disk}
    loras_dir = base / 'runtime/ComfyUI/models/loras'
    if loras_dir.is_dir():
        for p in sorted(loras_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in WEIGHT_EXTS and p.name not in by_name:
                by_name[p.name] = {
                    'id': 'local-' + re.sub(r'[^a-zA-Z0-9_-]+', '-', p.stem)[:32],
                    'name': p.name, 'title': p.stem, 'folder': 'loras',
                    'family': 'any', 'ok': True, 'installed': True,
                    'size': p.stat().st_size, 'on_disk': p.stat().st_size, 'local': True,
                }
    return list(by_name.values())


def scan_local_model_files(root: Path | None = None) -> dict[str, list[dict]]:
    """Scan runtime/ComfyUI/models/<folder> for already installed weight files."""
    base = Path(root) if root is not None else ROOT
    found = {}
    for folder in MODEL_FOLDERS:
        d = base / 'runtime/ComfyUI/models' / folder
        items = []
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in WEIGHT_EXTS:
                    items.append({'name': p.name, 'size': p.stat().st_size})
        found[folder] = items
    return found


def parse_hf_url(raw_url: str) -> dict:
    """Parse a Hugging Face repo/file URL, owner/repo shorthand, or direct weight URL.

    Returns dict with:
      kind: 'hf_file' | 'hf_repo' | 'direct_url'
      repo: 'owner/repo' (for HF)
      revision: 'main' (or branch/tag)
      path: remote path inside repo (or '' for repo root)
      url: normalized source URL
    """
    text = str(raw_url or '').strip()
    if not text:
        raise ValueError('Вставьте ссылку на Hugging Face (репозиторий или конкретный файл)')
    # Shorthand: owner/repo or owner/repo:path/to/file.safetensors
    if not re.match(r'^https?://', text, re.I):
        if re.match(r'^(?:huggingface\.co|hf\.co)/', text, re.I):
            text = 'https://' + text
        elif re.match(r'^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?::.+)?$', text):
            repo, _, subpath = text.partition(':')
            subpath = subpath.strip().lstrip('/')
            if subpath:
                return {'kind': 'hf_file', 'repo': repo, 'revision': 'main', 'path': subpath,
                        'url': f'https://huggingface.co/{repo}/blob/main/{subpath}'}
            return {'kind': 'hf_repo', 'repo': repo, 'revision': 'main', 'path': '',
                    'url': f'https://huggingface.co/{repo}'}
        else:
            raise ValueError('Не удалось распознать ссылку. Ожидается ссылка huggingface.co/автор/репозиторий или прямая ссылка на файл.')

    parsed = urllib.parse.urlparse(text)
    host = (parsed.netloc or '').lower()
    if host.startswith('www.'):
        host = host[4:]

    if host in ('huggingface.co', 'hf.co'):
        parts = [urllib.parse.unquote(p) for p in parsed.path.split('/') if p]
        if len(parts) < 2:
            raise ValueError('Ссылка Hugging Face должна содержать автора и репозиторий (например huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged)')
        if parts[0] in ('datasets', 'spaces'):
            raise ValueError('Поддерживаются ссылки на модели Hugging Face (не datasets/spaces)')
        if parts[0] == 'models' and len(parts) >= 3:
            parts = parts[1:]
        repo = f'{parts[0]}/{parts[1]}'
        rest = parts[2:]
        if not rest:
            return {'kind': 'hf_repo', 'repo': repo, 'revision': 'main', 'path': '',
                    'url': f'https://huggingface.co/{repo}'}
        mode = rest[0]
        if mode in ('blob', 'resolve', 'raw'):
            if len(rest) < 3:
                raise ValueError('В ссылке на файл Hugging Face не указан путь к файлу')
            revision = rest[1]
            subpath = '/'.join(rest[2:])
            if '..' in subpath.split('/'):
                raise ValueError('Недопустимый путь в ссылке')
            return {'kind': 'hf_file', 'repo': repo, 'revision': revision, 'path': subpath,
                    'url': f'https://huggingface.co/{repo}/blob/{revision}/{subpath}'}
        if mode == 'tree':
            revision = rest[1] if len(rest) >= 2 else 'main'
            subpath = '/'.join(rest[2:]) if len(rest) >= 3 else ''
            if '..' in subpath.split('/'):
                raise ValueError('Недопустимый путь в ссылке')
            return {'kind': 'hf_repo', 'repo': repo, 'revision': revision, 'path': subpath,
                    'url': f'https://huggingface.co/{repo}' + (f'/tree/{revision}/{subpath}' if subpath else '')}
        # Unknown extra path segments (e.g. /discussions) — treat as repo root
        return {'kind': 'hf_repo', 'repo': repo, 'revision': 'main', 'path': '',
                'url': f'https://huggingface.co/{repo}'}

    # Allow direct HTTPS weight file URLs as fallback
    filename = Path(urllib.parse.unquote(parsed.path)).name
    if parsed.scheme in ('http', 'https') and filename.lower().endswith(WEIGHT_EXTS):
        return {'kind': 'direct_url', 'repo': '', 'revision': '', 'path': filename, 'url': text}
    raise ValueError('Поддерживаются ссылки huggingface.co (репозиторий или файл) либо прямые ссылки на .safetensors/.gguf')


def classify_file(remote_path: str, filename: str | None = None) -> tuple[str, str]:
    """Guess (folder, role) for a weight file from its repo path and filename."""
    fname = filename or Path(remote_path).name
    full = remote_path.lower().replace('\\', '/')
    low = fname.lower()
    is_gguf = low.endswith('.gguf')

    if '/loras/' in f'/{full}' or 'lora' in low or 'lightx2v' in low or 'distill_lora' in low:
        return 'loras', 'lora'
    if '/clip_vision/' in f'/{full}' or 'clip_vision' in low or 'sigclip' in low or 'clip_h' in low or 'open_clip' in low:
        return 'clip_vision', 'clip_vision'
    if '/vae/' in f'/{full}' or re.search(r'(?:^|[_\-.])vae(?:[_\-.]|$)', low):
        return 'vae', 'vae'
    if '/text_encoders/' in f'/{full}' or '/clip/' in f'/{full}' or any(
            tok in low for tok in ('umt5', 't5xxl', 't5_xxl', 'qwen', 'byt5', 'clip_l', 'clip_g', 'llava')):
        if 'byt5' in low:
            return 'text_encoders', 'text_encoder2'
        return 'text_encoders', 'text_encoder'
    if '/checkpoints/' in f'/{full}' or ('ltx-video' in low and 'vae' not in low and 'lora' not in low):
        return 'checkpoints', 'checkpoint'

    folder = 'unet' if is_gguf else 'diffusion_models'
    if 'high_noise' in low or re.search(r'(?:^|[_\-.])high(?:[_\-.]|$)', low):
        return folder, 'unet_high'
    if 'low_noise' in low or re.search(r'(?:^|[_\-.])low(?:[_\-.]|$)', low):
        return folder, 'unet_low'
    return folder, 'unet'


def detect_family(repo: str, files: list[dict]) -> tuple[str, dict]:
    """Infer model family & recommended sampler params from repo name and selected files."""
    joined = (repo + ' ' + ' '.join(f.get('remote_path', '') + ' ' + f.get('name', '') for f in files)).lower()
    roles = {f.get('role') for f in files}
    if files and roles == {'lora'}:
        return 'lora', dict(FAMILY_INFO['lora']['default_params'])
    if 'hunyuan' in joined:
        params = dict(FAMILY_INFO['hunyuan']['default_params'])
        if 'step_distilled' in joined:
            params.update({'steps': 12, 'cfg': 1.0})
        elif 'cfg_distilled' in joined:
            params.update({'steps': 20, 'cfg': 1.0})
        elif 'distilled' not in joined:
            params.update({'steps': 30, 'cfg': 6.0})
        return 'hunyuan', params
    if 'ltx' in joined and ('ltxv' in joined or 'ltx-video' in joined or 'ltx_video' in joined or 'lightricks' in joined):
        return 'ltxv', dict(FAMILY_INFO['ltxv']['default_params'])
    if 'wan2.2' in joined or 'wan_2.2' in joined or 'wan22' in joined:
        if '5b' in joined or 'ti2v' in joined:
            return 'wan22_5b', dict(FAMILY_INFO['wan22_5b']['default_params'])
        if 'high_noise' in joined or 'low_noise' in joined or 'unet_high' in roles or 'unet_low' in roles:
            return 'wan22_moe', dict(FAMILY_INFO['wan22_moe']['default_params'])
        return 'wan21', dict(FAMILY_INFO['wan21']['default_params'])
    if 'wan' in joined:
        return 'wan21', dict(FAMILY_INFO['wan21']['default_params'])
    return 'wan21', dict(FAMILY_INFO['wan21']['default_params'])


def _hf_get_json(url: str, token: str = '') -> dict | list:
    headers = {'User-Agent': 'animator-video/1.0'}
    if token:
        headers['Authorization'] = f'Bearer {token}'
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise RuntimeError('Репозиторий закрыт или требует авторизации (gated). Введите Hugging Face токен и повторите проверку.')
        if exc.code == 404:
            raise RuntimeError('Репозиторий или файл не найден на Hugging Face. Проверьте ссылку.')
        raise RuntimeError(f'Hugging Face API вернул HTTP {exc.code}: {exc.reason}')
    except urllib.error.URLError as exc:
        raise RuntimeError(f'Не удалось подключиться к Hugging Face: {exc.reason}')


def _make_file_entry(repo: str, revision: str, item: dict, root: Path | None = None) -> dict:
    rpath = item['path']
    fname = Path(rpath).name
    folder, role = classify_file(rpath, fname)
    sha256 = (item.get('lfs') or {}).get('oid') or ''
    size = int(item.get('size') or (item.get('lfs') or {}).get('size') or 0)
    return {
        'role': role,
        'folder': folder,
        'name': fname,
        'repo': repo,
        'remote_path': rpath,
        'revision': revision,
        'size': size,
        'sha256': sha256,
        'already_exists': file_is_installed(folder, fname, root),
        'is_gguf': fname.lower().endswith('.gguf'),
    }


def _find_paired_moe(entry: dict, siblings: list[dict], repo: str, revision: str, root: Path | None = None) -> dict | None:
    """If user pasted a Wan 2.2 high_noise file, try to find its matching low_noise twin in the same folder."""
    low = entry['name'].lower()
    if 'high_noise' in low:
        target = re.sub('high_noise', 'low_noise', entry['name'], flags=re.I)
    elif 'low_noise' in low:
        target = re.sub('low_noise', 'high_noise', entry['name'], flags=re.I)
    else:
        return None
    for sib in siblings:
        if sib.get('type') == 'file' and Path(sib['path']).name.lower() == target.lower():
            return _make_file_entry(repo, revision, sib, root)
    return None


def suggest_companions(family: str, selected_files: list[dict], repo_files: list[dict] | None = None,
                       root: Path | None = None) -> list[dict]:
    """Return companion files (VAE, Text Encoder, CLIP Vision) missing from selected_files for a family."""
    if family not in COMPANION_DEFAULTS:
        return []
    present_roles = {f.get('role') for f in selected_files}
    companions = []
    repo_files = repo_files or []
    for role, default_spec in COMPANION_DEFAULTS[family].items():
        if role in present_roles:
            continue
        # Prefer a compatible file from the same repo if present, else the verified official companion
        in_repo = next((rf for rf in repo_files if rf.get('role') == role and rf['name'] == default_spec['name']), None)
        if not in_repo:
            in_repo = next((rf for rf in repo_files if rf.get('role') == role), None)
        spec = copy.deepcopy(in_repo or default_spec)
        spec['already_exists'] = file_is_installed(spec['folder'], spec['name'], root)
        spec['companion'] = True
        companions.append(spec)
    return companions


def suggest_companions_all_families(selected_files: list[dict], repo_files: list[dict] | None = None,
                                    root: Path | None = None) -> dict[str, list[dict]]:
    """Precompute companion lists for every supported family so UI family switching stays accurate."""
    return {
        fam: suggest_companions(fam, selected_files, repo_files, root)
        for fam in COMPANION_DEFAULTS
    }


def _pretty_model_name(repo: str, selected_files: list[dict]) -> str:
    if len(selected_files) == 1:
        stem = Path(selected_files[0]['name']).stem
        stem = re.sub(r'[_-]+', ' ', stem).strip()
        return stem[:52]
    if repo:
        return repo.split('/')[-1].replace('_', ' ').replace('-', ' ')[:52]
    return 'Custom Model'


def inspect_hf_url(raw_url: str, token: str = '', root: Path | None = None) -> dict:
    """Inspect a Hugging Face URL (repo or direct file) and propose model binding & companions."""
    parsed = parse_hf_url(raw_url)
    effective_token = str(token or '').strip() or get_hf_token(root)

    if parsed['kind'] == 'direct_url':
        url = parsed['url']
        fname = safe_filename(parsed['path'])
        size = 0
        req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'animator-video/1.0'})
        if effective_token:
            req.add_header('Authorization', f'Bearer {effective_token}')
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                size = int(resp.headers.get('Content-Length') or 0)
        except Exception:
            pass
        folder, role = classify_file(fname, fname)
        entry = {
            'role': role, 'folder': folder, 'name': fname, 'repo': '',
            'remote_path': '', 'revision': '', 'url': url, 'size': size, 'sha256': '',
            'already_exists': file_is_installed(folder, fname, root),
            'is_gguf': fname.lower().endswith('.gguf'),
            'selected': True,
        }
        family, params = detect_family('', [entry])
        companions_by_family = suggest_companions_all_families([entry], [], root)
        return {
            'kind': 'direct_url', 'source_url': url, 'repo': '', 'revision': '',
            'suggested_name': _pretty_model_name('', [entry]),
            'suggested_family': family,
            'suggested_params': params,
            'files': [entry],
            'companions': companions_by_family.get(family, []),
            'companions_by_family': companions_by_family,
            'warnings': _build_warnings([entry], family),
        }

    repo = parsed['repo']
    revision = parsed['revision']
    rev_q = urllib.parse.quote(revision, safe='')

    if parsed['kind'] == 'hf_file':
        rpath = parsed['path']
        parent = rpath.rpartition('/')[0]
        tree_url = f'https://huggingface.co/api/models/{repo}/tree/{rev_q}' + (f'/{urllib.parse.quote(parent, safe="/")}' if parent else '')
        listing = _hf_get_json(tree_url, effective_token)
        target = next((x for x in listing if x.get('path') == rpath and x.get('type') == 'file'), None)
        if not target:
            raise RuntimeError(f'Файл «{rpath}» не найден в репозитории {repo} (ветка {revision})')
        primary = _make_file_entry(repo, revision, target, root)
        primary['selected'] = True
        files = [primary]
        # Auto-pair Wan 2.2 high/low noise sibling if present in the same directory
        twin = _find_paired_moe(primary, listing, repo, revision, root)
        if twin:
            twin['selected'] = True
            files.append(twin)
        # Also include other weight files in the same folder as unchecked options (up to 40)
        seen_paths = {f['remote_path'] for f in files}
        for item in listing:
            if item.get('type') == 'file' and item['path'] not in seen_paths and item['path'].lower().endswith(WEIGHT_EXTS):
                opt = _make_file_entry(repo, revision, item, root)
                opt['selected'] = False
                files.append(opt)
                seen_paths.add(item['path'])
                if len(files) >= 50:
                    break
        selected = [f for f in files if f['selected']]
        family, params = detect_family(repo, selected)
        companions_by_family = suggest_companions_all_families(selected, files, root)
        return {
            'kind': 'hf_file', 'source_url': parsed['url'], 'repo': repo, 'revision': revision,
            'suggested_name': _pretty_model_name(repo, selected),
            'suggested_family': family,
            'suggested_params': params,
            'files': files,
            'companions': companions_by_family.get(family, []),
            'companions_by_family': companions_by_family,
            'warnings': _build_warnings(selected, family),
        }

    # hf_repo: list files recursively
    sub = parsed['path']
    tree_url = f'https://huggingface.co/api/models/{repo}/tree/{rev_q}' + (f'/{urllib.parse.quote(sub, safe="/")}' if sub else '') + '?recursive=true'
    listing = _hf_get_json(tree_url, effective_token)
    files = []
    for item in listing:
        if item.get('type') != 'file':
            continue
        p = item.get('path') or ''
        if not p.lower().endswith(WEIGHT_EXTS):
            continue
        # Skip tiny metadata/index files
        if Path(p).name.lower().startswith(('tokenizer', 'vocab', 'merges')):
            continue
        entry = _make_file_entry(repo, revision, item, root)
        entry['selected'] = False
        files.append(entry)
    if not files:
        raise RuntimeError(f'В репозитории {repo} не найдено файлов моделей (.safetensors / .gguf / .ckpt).')

    role_order = {'unet': 0, 'unet_high': 1, 'unet_low': 2, 'checkpoint': 3, 'lora': 4, 'text_encoder': 5, 'text_encoder2': 6, 'vae': 7, 'clip_vision': 8}
    files.sort(key=lambda f: (role_order.get(f['role'], 9), 'i2v' not in f['name'].lower(), f['name'].lower()))

    # Smart auto-selection when repo has a small number of files
    if len(files) <= 4:
        for f in files:
            f['selected'] = True
    else:
        # Select first I2V diffusion model (and its twin if high/low), or first weight file
        first_primary = next((f for f in files if f['role'] in ('unet', 'unet_high', 'checkpoint', 'lora')), files[0])
        first_primary['selected'] = True
        if first_primary['role'] == 'unet_high':
            twin_name = re.sub('high_noise', 'low_noise', first_primary['name'], flags=re.I).lower()
            twin = next((f for f in files if f['name'].lower() == twin_name), None)
            if twin:
                twin['selected'] = True

    selected = [f for f in files if f['selected']]
    family, params = detect_family(repo, selected)
    companions_by_family = suggest_companions_all_families(selected, files, root)
    return {
        'kind': 'hf_repo', 'source_url': parsed['url'], 'repo': repo, 'revision': revision,
        'suggested_name': _pretty_model_name(repo, selected),
        'suggested_family': family,
        'suggested_params': params,
        'files': files[:150],
        'total_repo_files': len(files),
        'companions': companions_by_family.get(family, []),
        'companions_by_family': companions_by_family,
        'warnings': _build_warnings(selected, family),
    }


def _build_warnings(files: list[dict], family: str) -> list[str]:
    warnings = []
    if any(f.get('is_gguf') or str(f.get('name', '')).lower().endswith('.gguf') for f in files):
        warnings.append('Выбран файл .gguf — для запуска в ComfyUI требуется расширение ComfyUI-GGUF (узел UnetLoaderGGUF).')
    if family == 'wan22_5b':
        warnings.append('Wan 2.2 5B TI2V использует один UNet и поддерживает стартовый кадр (без нативного конечного кадра «от → до»).')
    if family == 'ltxv':
        warnings.append('LTX-Video лучше работает с длиной видео кратной 8+1 кадров (49, 73, 97, 121).')
    return warnings


def validate_model_payload(payload: dict, existing_id: str | None = None) -> dict:
    """Validate and normalize a custom model or LoRA definition from the API."""
    family = str(payload.get('family') or 'wan21').strip()
    if family not in FAMILY_INFO:
        raise ValueError(f'Неизвестный тип модели: {family}')
    name = str(payload.get('name') or '').strip()[:60]
    if not name:
        raise ValueError('Укажите название модели')
    raw_files = payload.get('files') or []
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError('Выберите хотя бы один файл модели')
    files = []
    seen = set()
    for f in raw_files:
        if not isinstance(f, dict):
            continue
        fname = safe_filename(f.get('name') or Path(str(f.get('remote_path') or '')).name)
        role = str(f.get('role') or 'unet').strip()
        if role not in ROLE_LABELS:
            raise ValueError(f'Неизвестная роль файла: {role}')
        folder = safe_folder(f.get('folder') or ROLE_DEFAULT_FOLDER.get(role, 'diffusion_models'))
        key = (folder, fname)
        if key in seen:
            continue
        seen.add(key)
        repo = str(f.get('repo') or '').strip()
        remote_path = str(f.get('remote_path') or '').strip().lstrip('/')
        url = str(f.get('url') or '').strip()
        if '..' in remote_path.split('/'):
            raise ValueError('Недопустимый remote_path')
        files.append({
            'role': role,
            'folder': folder,
            'name': fname,
            'repo': repo,
            'remote_path': remote_path,
            'revision': str(f.get('revision') or 'main').strip() or 'main',
            'url': url,
            'size': max(0, int(f.get('size') or 0)),
            'sha256': str(f.get('sha256') or '').strip(),
        })
    if not files:
        raise ValueError('Список файлов пуст')

    defaults = dict(FAMILY_INFO[family]['default_params'])
    user_params = payload.get('params') or {}
    params = dict(defaults)
    if family != 'lora' and isinstance(user_params, dict):
        if 'steps' in user_params and user_params['steps'] is not None:
            params['steps'] = max(1, min(100, int(user_params['steps'])))
        if 'cfg' in user_params and user_params['cfg'] is not None:
            params['cfg'] = max(0.5, min(30.0, round(float(user_params['cfg']), 2)))
        if 'shift' in user_params and user_params['shift'] is not None:
            params['shift'] = max(0.0, min(30.0, round(float(user_params['shift']), 2)))
        if user_params.get('sampler'):
            params['sampler'] = str(user_params['sampler']).strip()[:40]
        if user_params.get('scheduler'):
            params['scheduler'] = str(user_params['scheduler']).strip()[:40]
        if user_params.get('weight_dtype'):
            params['weight_dtype'] = str(user_params['weight_dtype']).strip()[:40]

    loras = []
    for lr in payload.get('loras') or []:
        if isinstance(lr, dict) and lr.get('name'):
            item = {
                'name': safe_filename(lr['name']),
                'strength': max(-2.0, min(3.0, round(float(lr.get('strength', 1.0)), 2))),
            }
            if lr.get('target') in ('high', 'low', 'both'):
                item['target'] = lr['target']
            loras.append(item)

    wf_json = payload.get('workflow_json')
    if family == 'custom_workflow':
        if isinstance(wf_json, str) and wf_json.strip():
            try:
                wf_json = json.loads(wf_json)
            except ValueError as exc:
                raise ValueError(f'Невалидный JSON воркфлоу: {exc}')
        if not isinstance(wf_json, dict) or not wf_json:
            raise ValueError('Для типа «Свой ComfyUI Workflow JSON» нужно вставить API-JSON воркфлоу')
    else:
        wf_json = None

    model_id = existing_id or ('hf-' + uuid.uuid4().hex[:8])
    return {
        'id': model_id,
        'name': name,
        'icon': str(payload.get('icon') or ('🧩' if family == 'lora' else '🤗'))[:4],
        'family': family,
        'description': str(payload.get('description') or '').strip()[:240]
            or f"{FAMILY_INFO[family]['short']} · {payload.get('source_url') or 'Hugging Face'}",
        'source_url': str(payload.get('source_url') or '').strip()[:500],
        'files': files,
        'params': params,
        'loras': loras,
        'workflow_json': wf_json,
    }


def add_model(payload: dict, root: Path | None = None) -> dict:
    """Register a custom model or LoRA in .ui-models.json."""
    spec = validate_model_payload(payload)
    store = load_store(root)
    if spec['family'] == 'lora':
        # Register each selected LoRA file in store['loras']
        added = []
        for f in spec['files']:
            entry = {
                'id': 'lora-' + uuid.uuid4().hex[:8],
                'name': f['name'],
                'title': spec['name'] if len(spec['files']) == 1 else Path(f['name']).stem,
                'folder': 'loras',
                'family': str(payload.get('target_family') or 'any'),
                'source_url': spec['source_url'],
                'repo': f.get('repo', ''),
                'remote_path': f.get('remote_path', ''),
                'revision': f.get('revision', 'main'),
                'url': f.get('url', ''),
                'size': f.get('size', 0),
                'sha256': f.get('sha256', ''),
                'files': [f],
            }
            store['loras'] = [x for x in store['loras'] if x.get('name') != f['name']]
            store['loras'].append(entry)
            added.append(entry)
        # Optionally bind immediately to an existing model
        bind_to = str(payload.get('bind_to_model') or '').strip()
        if bind_to:
            strength = max(-2.0, min(3.0, round(float((payload.get('params') or {}).get('strength', 1.0)), 2)))
            _attach_loras(store, bind_to, [{'name': e['name'], 'strength': strength} for e in added])
        save_store(store, root)
        return added[0]
    store['custom_models'].append(spec)
    save_store(store, root)
    return get_model(spec['id'], root) or spec


def _attach_loras(store: dict, model_id: str, new_loras: list[dict]) -> None:
    builtin_ids = {m['id'] for m in BUILTIN_MODELS}
    if model_id in builtin_ids:
        ov = store.setdefault('builtin_overrides', {}).setdefault(model_id, {})
        existing = [x for x in (ov.get('loras') or []) if x.get('name') not in {n['name'] for n in new_loras}]
        ov['loras'] = existing + new_loras
        return
    for cm in store.get('custom_models') or []:
        if cm.get('id') == model_id:
            existing = [x for x in (cm.get('loras') or []) if x.get('name') not in {n['name'] for n in new_loras}]
            cm['loras'] = existing + new_loras
            return


def update_model(model_id: str, patch_data: dict, root: Path | None = None) -> dict:
    store = load_store(root)
    builtin_ids = {m['id'] for m in BUILTIN_MODELS}
    if model_id in builtin_ids:
        ov = store.setdefault('builtin_overrides', {}).setdefault(model_id, {})
        if isinstance(patch_data.get('params'), dict):
            ov['params'] = {**(ov.get('params') or {}), **patch_data['params']}
        if isinstance(patch_data.get('loras'), list):
            new_loras = []
            for x in patch_data['loras']:
                if isinstance(x, dict) and x.get('name'):
                    item = {'name': safe_filename(x['name']), 'strength': max(-2.0, min(3.0, round(float(x.get('strength', 1.0)), 2)))}
                    if x.get('target') in ('high', 'low', 'both'):
                        item['target'] = x['target']
                    new_loras.append(item)
            ov['loras'] = new_loras
        save_store(store, root)
        return get_model(model_id, root)
    for idx, cm in enumerate(store.get('custom_models') or []):
        if cm.get('id') == model_id:
            merged = {**cm, **patch_data}
            store['custom_models'][idx] = validate_model_payload(merged, existing_id=model_id)
            save_store(store, root)
            return get_model(model_id, root)
    raise KeyError(f'Модель {model_id} не найдена')


def delete_model(model_id: str, delete_files: bool = False, root: Path | None = None) -> dict:
    store = load_store(root)
    builtin_ids = {m['id'] for m in BUILTIN_MODELS}
    if model_id in builtin_ids:
        raise ValueError('Встроенную модель нельзя удалить из каталога')
    # Check custom models first, then loras
    target = next((cm for cm in store['custom_models'] if cm.get('id') == model_id), None)
    removed_files = []
    if target is not None:
        store['custom_models'] = [cm for cm in store['custom_models'] if cm.get('id') != model_id]
        save_store(store, root)
        if delete_files:
            # Never delete weight files still referenced by another model
            remaining = set()
            for m in list_models(root):
                for f in m.get('files') or []:
                    remaining.add((f['folder'], f['name']))
            for f in target.get('files') or []:
                if (f['folder'], f['name']) in remaining:
                    continue
                p = model_file_path(f['folder'], f['name'], root)
                if p.is_file():
                    p.unlink(missing_ok=True)
                    removed_files.append(f['name'])
        return {'ok': True, 'deleted': model_id, 'removed_files': removed_files}

    lora = next((lr for lr in store['loras'] if lr.get('id') == model_id or lr.get('name') == model_id), None)
    if lora is not None:
        store['loras'] = [lr for lr in store['loras'] if lr is not lora]
        # Unbind from any models using it
        for ov in (store.get('builtin_overrides') or {}).values():
            if isinstance(ov.get('loras'), list):
                ov['loras'] = [x for x in ov['loras'] if x.get('name') != lora['name']]
        for cm in store.get('custom_models') or []:
            if isinstance(cm.get('loras'), list):
                cm['loras'] = [x for x in cm['loras'] if x.get('name') != lora['name']]
        save_store(store, root)
        if delete_files:
            p = model_file_path('loras', lora['name'], root)
            if p.is_file():
                p.unlink(missing_ok=True)
                removed_files.append(lora['name'])
        return {'ok': True, 'deleted': model_id, 'removed_files': removed_files}
    raise KeyError(f'Модель {model_id} не найдена')


def wan_lightx2v_status(root: Path | None = None) -> dict:
    """Return install + enabled state for Wan 2.2 14B LightX2V 4-step acceleration LoRAs."""
    wan = get_model('wan', root)
    attached = {lr.get('name') for lr in (wan.get('loras') or [])} if wan else set()
    files = []
    missing = []
    total_bytes = 0
    dl_bytes = 0
    for f in WAN22_LIGHTX2V_LORAS:
        ok = file_is_installed(f['folder'], f['name'], root)
        size = int(f.get('size') or 0)
        on_disk = file_downloaded_bytes(f['folder'], f['name'], root)
        total_bytes += size
        dl_bytes += size if ok else min(on_disk, size) if size else on_disk
        if not ok:
            missing.append(f['name'])
        files.append({**f, 'ok': ok, 'on_disk': on_disk})
    enabled = WAN22_LIGHTX2V_NAMES.issubset(attached)
    return {
        'enabled': enabled,
        'installed': len(missing) == 0,
        'missing': missing,
        'files': files,
        'total_bytes': total_bytes,
        'downloaded_bytes': dl_bytes,
    }


def toggle_wan_lightx2v(enable: bool, root: Path | None = None) -> dict:
    """Enable or disable Wan 2.2 14B LightX2V 4-step LoRA pair + fast sampler params."""
    store = load_store(root)
    ov = store.setdefault('builtin_overrides', {}).setdefault('wan', {})
    cur_loras = [x for x in (ov.get('loras') or []) if isinstance(x, dict) and x.get('name') not in WAN22_LIGHTX2V_NAMES]

    if enable:
        # Ensure both LightX2V LoRAs are registered in store['loras']
        for lf in WAN22_LIGHTX2V_LORAS:
            if not any(x.get('name') == lf['name'] for x in store.get('loras') or []):
                store['loras'].append({
                    'id': 'lora-' + ('wan-lx2v-high' if lf['target'] == 'high' else 'wan-lx2v-low'),
                    'name': lf['name'],
                    'title': lf['title'],
                    'folder': 'loras',
                    'family': 'wan22_moe',
                    'source_url': f'https://huggingface.co/{WAN_REPO}',
                    'repo': lf['repo'],
                    'remote_path': lf['remote_path'],
                    'revision': lf['revision'],
                    'url': '',
                    'size': lf['size'],
                    'sha256': '',
                    'files': [{k: lf[k] for k in ('role', 'folder', 'name', 'repo', 'remote_path', 'revision', 'size')}],
                })
        # Save previous non-accelerated params once so disabling restores cleanly
        if 'prev_params' not in ov:
            base_params = dict(FAMILY_INFO['wan22_moe']['default_params'])
            if isinstance(ov.get('params'), dict):
                base_params.update(ov['params'])
            ov['prev_params'] = base_params
        ov['params'] = {**(ov.get('params') or {}), **WAN22_LIGHTX2V_PARAMS}
        ov['loras'] = cur_loras + [
            {'name': lf['name'], 'strength': lf['strength'], 'target': lf['target']}
            for lf in WAN22_LIGHTX2V_LORAS
        ]
    else:
        ov['loras'] = cur_loras
        prev = ov.pop('prev_params', None)
        if isinstance(prev, dict) and prev:
            ov['params'] = prev
        else:
            ov['params'] = dict(FAMILY_INFO['wan22_moe']['default_params'])

    save_store(store, root)
    status = wan_lightx2v_status(root)
    files_to_download = [f for f in status['files'] if not f['ok']]
    return {
        **status,
        'files_to_download': files_to_download,
        'model': get_model('wan', root),
    }
