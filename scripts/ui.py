"""Local web UI: upload a PNG, queue animation presets, cut loops, export atlases.

Run:  .venv/Scripts/python.exe scripts/ui.py   ->  http://127.0.0.1:8788
Requires the ComfyUI server (start-comfyui.ps1) for generation; browsing runs,
loop hints and export work without it.
"""
import asyncio
import importlib.util
import json
import math
import os
import re
import shutil
import socket
import subprocess
import tempfile
import zipfile
import hashlib
import sys
import time
import uuid
import webbrowser
from pathlib import Path
from urllib.parse import unquote

import aiohttp
from aiohttp import web

sys.path.insert(0, str(Path(__file__).parent))
from export_frames import export  # noqa: E402
from find_loop import suggest as suggest_loop  # noqa: E402
from generate import (  # noqa: E402
    ROOT, workflow as build_workflow, PRESETS, CHROMA, CHROMA_TEXT, CHROMA_TAIL,
    VIEW_POSE, VIEW_CAMERA, STABILITY_TAIL, compose_prompt,
)
import models as model_mgr  # noqa: E402

COMFY_URL = 'http://127.0.0.1:8188'
PORT = 8788
CONFIG_FILE = ROOT/'.ui-config.json'

def load_config():
    try:
        return json.loads(CONFIG_FILE.read_text(encoding='utf-8'))
    except Exception:
        return {}

def server_pin():
    return str(load_config().get('pin') or '')

def ensure_pin():
    if not server_pin():
        cfg = load_config()
        import secrets as _secrets
        cfg['pin'] = str(_secrets.randbelow(9000) + 1000)
        CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False), encoding='utf-8')
    return server_pin()

def rotate_pin():
    cfg = load_config()
    import secrets as _secrets
    cfg['pin'] = str(_secrets.randbelow(9000) + 1000)
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False), encoding='utf-8')
    return cfg['pin']

def pin_token():
    pin = server_pin()
    if not pin:
        return ''
    return hashlib.sha256(('animator:' + pin).encode()).hexdigest()

@web.middleware
async def cors_middleware(request, handler):
    if request.method == 'OPTIONS':
        resp = web.Response(status=204)
    else:
        resp = await handler(request)
    resp.headers['Access-Control-Allow-Origin'] = '*'
    resp.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    resp.headers['Access-Control-Allow-Headers'] = 'Content-Type,X-Auth'
    return resp

@web.middleware
async def auth_middleware(request, handler):
    if is_local(request) or not server_pin():
        return await handler(request)
    open_paths = ('/', '/api/auth', '/api/server-info', '/api/pin/rotate', '/api/scan')
    if request.path in open_paths or request.path.startswith('/favicon'):
        return await handler(request)
    expected = pin_token()
    provided = (request.headers.get('X-Auth', ''), request.cookies.get('animator_auth', ''), request.query.get('auth', ''))
    if expected not in provided:
        return web.json_response({'error': 'unauthorized'}, status=401)
    return await handler(request)
OUTPUTS = ROOT/'outputs'
REGISTRY_FILE = ROOT/'.ui-runs.json'
ONE_SHOT = ('attack', 'hit', 'death', 'jump', 'cast', 'dash', 'spawn')  # plays once, no loop
NODE_NAMES = {
    '1': 'Загрузка модели', '2': 'Загрузка текстового энкодера', '3': 'Загрузка VAE',
    '4': 'Загрузка CLIP Vision', '5': 'Загрузка изображения', '9': 'Подготовка латента',
    '11': 'Сэмплирование (самое долгое)', '12': 'VAE-декодирование',
    '13': 'Сохранение кадров', '15': 'Кодирование mp4',
    # Wan 2.2 / 2.1: 36/37 — UNet, 40/41 — сэмплирование
    '31': 'Загрузка текстового энкодера', '34': 'Загрузка VAE', '35': 'Подготовка латента',
    '36': 'Загрузка модели', '37': 'Загрузка модели (low-noise)',
    '40': 'Сэмплирование', '41': 'Сэмплирование low-noise', '42': 'VAE-декодирование',
    '43': 'Сохранение кадров', '45': 'Кодирование mp4',
    # LTX-Video
    '51': 'Загрузка LTX-Video', '52': 'Загрузка текстового энкодера', '56': 'Подготовка латента',
    '57': 'Сэмплирование', '58': 'VAE-декодирование', '59': 'Сохранение кадров', '61': 'Кодирование mp4',
    # LoRA
    '101': 'Применение LoRA', '121': 'Применение LoRA',
}
JOBS = {}
COMFY_PROCESS = None
COMFY_STARTING = False
COMFY_RELAY = False   # задача автозапуска из readiness уже создана (защита от дублирования)
SHUTDOWN = {'armed': False, 'at': None, 'fired': False}  # «выключить ПК после очереди»
MODELS = [
    ('diffusion_models', 'hunyuanvideo1.5_480p_i2v_step_distilled_fp8_scaled.safetensors'),
    ('text_encoders', 'qwen_2.5_vl_7b_fp8_scaled.safetensors'),
    ('text_encoders', 'byt5_small_glyphxl_fp16.safetensors'),
    ('clip_vision', 'sigclip_vision_patch14_384.safetensors'),
    ('vae', 'hunyuanvideo15_vae_fp16.safetensors'),
]
WAN_MODELS = [
    ('diffusion_models', 'wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors'),
    ('diffusion_models', 'wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors'),
    ('text_encoders', 'umt5_xxl_fp8_e4m3fn_scaled.safetensors'),
    ('vae', 'wan_2.1_vae.safetensors'),
]
WAN_DL = {'process': None, 'log': None}  # legacy handle, mirrored by MODEL_DL['wan']
MODEL_DL = {}  # model_id -> {'running', 'error', 'cancelled', 'files', 'lines', 'proc', 'task'}
SAGE_INSTALL = {'running': False, 'done': False, 'error': None, 'lines': []}
SETUP = {'running': False, 'done': False, 'error': None, 'step': None,
         'model_id': None, 'steps': {}, 'downloads': {}, 'lines': []}

SIZE_UNITS = {'B': 1, 'KB': 1000, 'MB': 1000**2, 'GB': 1000**3,
              'KIB': 1024, 'MIB': 1024**2, 'GIB': 1024**3}

def pip_progress_args():
    """Use pip's machine-readable byte progress when the installed pip supports it (pip >= 25.1)."""
    try:
        import pip
        version = tuple(int(part) for part in pip.__version__.split('.')[:2])
        return ['--progress-bar=raw'] if version >= (25, 1) else []
    except Exception:
        return []

def setup_download(step_id, key, name, *, file_name='', total=0, status='queued'):
    item = SETUP['downloads'].setdefault(key, {
        'step': step_id, 'name': name, 'file': file_name,
        'current': 0, 'total': total, 'percent': 0, 'status': status,
    })
    item.update({'step': step_id, 'name': name})
    if file_name:
        item['file'] = file_name
    if total:
        item['total'] = total
    item['status'] = status
    return item

def finish_step_downloads(step_id, status='done'):
    for item in SETUP['downloads'].values():
        if item.get('step') != step_id or item.get('status') == 'done':
            continue
        item['status'] = status
        if status == 'done':
            item['percent'] = 100
            if item.get('total'):
                item['current'] = item['total']

def setup_log(line):
    line = line.strip()
    if line:
        SETUP['lines'] = (SETUP['lines'] + [line])[-60:]

def setup_parse(line, step_id, state):
    text = line.strip()

    if step_id == 'models':
        match = re.match(r'^Downloading (.+?):\s*([\d.]+)\s*([KMGT]?B)$', text, re.I)
        if match:
            name, amount, unit = match.groups()
            total = int(float(amount) * SIZE_UNITS.get(unit.upper(), 1))
            setup_download('models', 'models:' + name, name, file_name=name,
                           total=total, status='downloading')
            return
        if text.startswith('Verified '):
            name = text.split('Verified ', 1)[1].strip()
            item = setup_download('models', 'models:' + name, name, file_name=name, status='done')
            item['percent'] = 100
            if item.get('total'):
                item['current'] = item['total']
            return
        match = re.match(r'^(.+?)(?:\.partial)?:\s*(\d+)/(\d+)\s+chunks$', text)
        if match:
            name, done, count = match.groups()
            key = next((item_key for item_key, value in SETUP['downloads'].items()
                        if value.get('step') == 'models' and
                        Path(value.get('file', '')).stem == name), 'models:' + name)
            existing = SETUP['downloads'].get(key, {})
            item = setup_download('models', key, existing.get('name', name),
                                  file_name=existing.get('file', name), status='downloading')
            item['percent'] = round(int(done) / max(int(count), 1) * 100)
            if item.get('total'):
                item['current'] = round(item['total'] * item['percent'] / 100)
            if int(done) >= int(count):
                item['status'] = 'verifying'
            return

    if step_id in ('torch', 'deps') and text.startswith('Downloading ') and '.metadata' in text:
        state['active_download'] = None
        return

    match = re.match(r'^Downloading\s+(.+?)(?:\s+\(([\d.]+)\s+([KMGT]?i?B)\))?$', text, re.I)
    if match and step_id in ('torch', 'deps'):
        file_name, amount, unit = match.groups()
        file_name = unquote(file_name.rsplit('/', 1)[-1])
        previous = state.get('active_download')
        if previous and previous in SETUP['downloads']:
            old = SETUP['downloads'][previous]
            old['status'] = 'done'
            old['percent'] = 100
            if old.get('total'):
                old['current'] = old['total']
        lower = file_name.lower()
        known = next((pkg for pkg in ('torchvision', 'torchaudio', 'torch')
                      if lower.startswith(pkg + '-')), None)
        key = f'{step_id}:' + (known or file_name)
        labels = {'torch': 'PyTorch', 'torchvision': 'TorchVision', 'torchaudio': 'TorchAudio'}
        label = labels.get(known, re.split(r'-\d', file_name, maxsplit=1)[0].replace('_', ' '))
        total = int(float(amount) * SIZE_UNITS.get(unit.upper(), 1)) if amount and unit else 0
        setup_download(step_id, key, label, file_name=file_name, total=total, status='downloading')
        state['active_download'] = key
        return

    match = re.match(r'^Progress\s+(\d+)\s+of\s+(\d+)$', text)
    if match and state.get('active_download') in SETUP['downloads']:
        current, total = (int(value) for value in match.groups())
        item = SETUP['downloads'][state['active_download']]
        item['current'] = current
        if total:
            item['total'] = total
            item['percent'] = min(100, round(current / total * 100))
        if total and current >= total:
            item['status'] = 'done'
            item['percent'] = 100
        return

    # Fallback for pip < 25.1 progress lines like "----- 17.8/38.5 MB 10.8 MB/s"
    match = re.search(r'([\d.]+)\s*/\s*([\d.]+)\s*([KMGT]?i?B)\b', text, re.I)
    if match and step_id in ('torch', 'deps') and state.get('active_download') in SETUP['downloads']:
        cur_val, tot_val, unit = match.groups()
        mult = SIZE_UNITS.get(unit.upper(), 1)
        current = int(float(cur_val) * mult)
        total = int(float(tot_val) * mult)
        item = SETUP['downloads'][state['active_download']]
        item['current'] = current
        if total:
            item['total'] = total
            item['percent'] = min(100, round(current / total * 100))
        if total and current >= total:
            item['status'] = 'done'
            item['percent'] = 100

async def run_step(step_id, label, args, cwd=None, timeout=7200, env=None):
    SETUP['steps'][step_id] = 'run'
    SETUP['step'] = label
    setup_log('▶ ' + label)
    try:
        proc = await asyncio.create_subprocess_exec(
            *args, cwd=cwd, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    except FileNotFoundError:
        raise RuntimeError('Не найдена команда: ' + args[0])
    parser_state = {}
    async def reader():
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode('utf-8', errors='replace')
            setup_log(line[:300])
            setup_parse(line, step_id, parser_state)
    try:
        await asyncio.wait_for(asyncio.gather(reader(), proc.wait()), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        finish_step_downloads(step_id, 'error')
        raise RuntimeError('Шаг «' + label + '» превысил время ожидания')
    if proc.returncode != 0:
        finish_step_downloads(step_id, 'error')
        raise RuntimeError('Шаг «' + label + '» завершился с кодом ' + str(proc.returncode) + ' (см. лог)')
    finish_step_downloads(step_id)
    SETUP['steps'][step_id] = 'ok'

def have_git():
    from shutil import which
    return which('git') is not None

def models_missing():
    return [n for f, n in MODELS if not (ROOT/'runtime/ComfyUI/models'/f/n).is_file()]

def wan_missing():
    return [n for f, n in WAN_MODELS if not (ROOT/'runtime/ComfyUI/models'/f/n).is_file()]

def _find_download_target(target_id):
    """Locate a model or LoRA entry by ID for download."""
    m = model_mgr.get_model(target_id, ROOT)
    if m:
        return m['id'], m['name'], m.get('files') or []
    for lr in model_mgr.list_loras(ROOT):
        if lr.get('id') == target_id or lr.get('name') == target_id:
            files = lr.get('files') or [{
                'role': 'lora', 'folder': 'loras', 'name': lr['name'],
                'repo': lr.get('repo', ''), 'remote_path': lr.get('remote_path', ''),
                'revision': lr.get('revision', 'main'), 'url': lr.get('url', ''),
                'size': lr.get('size', 0), 'sha256': lr.get('sha256', ''),
            }]
            return lr.get('id') or lr['name'], lr.get('title') or lr['name'], files
    return None, None, None

def _parse_dl_line(state, line):
    text = line.strip()
    if not text:
        return
    state['lines'] = (state['lines'] + [text])[-40:]
    match = re.match(r'^Downloading (.+?):\s*([\d.]+)\s*([KMGT]?B)$', text, re.I)
    if match:
        name, amount, unit = match.groups()
        total = int(float(amount) * SIZE_UNITS.get(unit.upper(), 1))
        entry = state['files'].setdefault(name, {'name': name, 'percent': 0, 'total': total, 'status': 'downloading'})
        if total:
            entry['total'] = total
        entry['status'] = 'downloading'
        return
    if text.startswith('Verified '):
        name = text.split('Verified ', 1)[1].strip()
        entry = state['files'].setdefault(name, {'name': name, 'percent': 100, 'total': 0, 'status': 'done'})
        entry['percent'] = 100
        entry['status'] = 'done'
        return
    match = re.match(r'^(.+?)(?:\.partial)?:\s*(\d+)/(\d+)\s+chunks$', text)
    if match:
        stem, done, count = match.groups()
        key = next((k for k in state['files'] if Path(k).stem == stem or k == stem), stem)
        entry = state['files'].setdefault(key, {'name': key, 'percent': 0, 'total': 0, 'status': 'downloading'})
        pct = round(int(done) / max(int(count), 1) * 100)
        entry['percent'] = pct
        entry['status'] = 'verifying' if int(done) >= int(count) else 'downloading'

async def _run_model_download(model_id, files, token=''):
    state = MODEL_DL[model_id]
    spec_path = None
    try:
        (ROOT/'outputs').mkdir(parents=True, exist_ok=True)
        fd, tmp_spec = tempfile.mkstemp(dir=str(ROOT/'outputs'), prefix=f'dl-{model_id}-', suffix='.json')
        spec_path = Path(tmp_spec)
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(files, stream, ensure_ascii=False)
        env = os.environ.copy()
        effective_token = str(token or '').strip() or model_mgr.get_hf_token(ROOT)
        if effective_token:
            env['HF_TOKEN'] = effective_token
        proc = await asyncio.create_subprocess_exec(
            sys.executable, 'download_models.py', '--spec', str(spec_path),
            cwd=str(Path(__file__).parent), env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        state['proc'] = proc
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            _parse_dl_line(state, raw.decode('utf-8', errors='replace')[:300])
        await proc.wait()
        if state.get('cancelled'):
            state['error'] = 'Загрузка отменена'
        elif proc.returncode != 0:
            tail = state['lines'][-1] if state['lines'] else f'код {proc.returncode}'
            state['error'] = f'Ошибка загрузки: {tail}'
        else:
            for item in state['files'].values():
                item['status'] = 'done'
                item['percent'] = 100
    except Exception as exc:
        if not state.get('cancelled'):
            state['error'] = str(exc)
    finally:
        state['running'] = False
        state['proc'] = None
        if spec_path:
            spec_path.unlink(missing_ok=True)

def start_model_download(target_id, token=''):
    tid, title, files = _find_download_target(target_id)
    if not tid:
        raise KeyError(f'Модель «{target_id}» не найдена')
    cur = MODEL_DL.get(tid)
    if cur and cur.get('running'):
        return {'ok': True, 'already': True, 'id': tid}
    missing = [f for f in files if not model_mgr.file_is_installed(f['folder'], f['name'], ROOT)]
    if not missing:
        return {'ok': True, 'done': True, 'id': tid}
    state = {
        'id': tid, 'title': title, 'running': True, 'error': None, 'cancelled': False,
        'files': {
            f['name']: {
                'name': f['name'], 'total': int(f.get('size') or 0),
                'percent': 100 if model_mgr.file_is_installed(f['folder'], f['name'], ROOT) else 0,
                'status': 'done' if model_mgr.file_is_installed(f['folder'], f['name'], ROOT) else 'queued',
            } for f in files
        },
        'lines': [f'Старт загрузки: {title} ({len(missing)} файл.)'],
        'proc': None, 'task': None,
    }
    MODEL_DL[tid] = state
    state['task'] = asyncio.create_task(_run_model_download(tid, files, token=token))
    return {'ok': True, 'id': tid}

def cancel_model_download(target_id):
    state = MODEL_DL.get(target_id)
    if not state or not state.get('running'):
        return False
    state['cancelled'] = True
    proc = state.get('proc')
    if proc is not None and proc.returncode is None:
        try:
            proc.terminate()
        except OSError:
            pass
    return True

def model_dl_snapshot(target_id, files=None):
    state = MODEL_DL.get(target_id)
    if not state:
        return None
    total = 0
    done = 0
    for f in (files or []):
        sz = int(f.get('size') or 0)
        on_disk = model_mgr.file_downloaded_bytes(f['folder'], f['name'], ROOT)
        ok = model_mgr.file_is_installed(f['folder'], f['name'], ROOT)
        total += sz or (on_disk if ok else 0)
        done += (sz if ok and sz else on_disk)
    fvals = list(state.get('files', {}).values())
    if total > 0:
        pct = min(100, round(done / total * 100))
    elif fvals:
        pct = round(sum(x.get('percent', 0) for x in fvals) / len(fvals))
    else:
        pct = 0
    return {
        'running': bool(state.get('running')),
        'error': state.get('error'),
        'cancelled': bool(state.get('cancelled')),
        'percent': pct,
        'downloaded_bytes': done,
        'total_bytes': total,
        'files': fvals,
        'lines': state.get('lines', [])[-6:],
    }

def wan_downloader_running():
    """Видит загрузчик весов Wan, запущенный интерфейсом или вручную."""
    st = MODEL_DL.get('wan')
    if st and st.get('running'):
        return True
    if WAN_DL['process'] is not None and WAN_DL['process'].poll() is None:
        return True
    return False

async def handle_wan_models(request):
    running = wan_downloader_running()
    snap = model_dl_snapshot('wan', (model_mgr.get_model('wan', ROOT) or {}).get('files'))
    lines = (snap.get('lines') if snap else []) or []
    return web.json_response({'missing': wan_missing(), 'downloading': running, 'lines': lines})

async def handle_wan_download(request):
    return web.json_response(start_model_download('wan'))

async def handle_models_list(request):
    models_out = []
    for m in model_mgr.list_models(ROOT):
        snap = model_dl_snapshot(m['id'], m.get('files'))
        m['download'] = snap
        m['downloading'] = bool(snap and snap['running'])
        models_out.append(m)
    loras_out = []
    for lr in model_mgr.list_loras(ROOT):
        snap = model_dl_snapshot(lr.get('id') or lr['name'], lr.get('files') or [{'folder': 'loras', 'name': lr['name'], 'size': lr.get('size', 0)}])
        lr['download'] = snap
        lr['downloading'] = bool(snap and snap['running'])
        loras_out.append(lr)
    try:
        disk_free = shutil.disk_usage(ROOT).free
    except OSError:
        disk_free = 0
    wan_lx = model_mgr.wan_lightx2v_status(ROOT)
    wan_lx_snap = model_dl_snapshot('wan-lightx2v', wan_lx.get('files'))
    wan_lx['download'] = wan_lx_snap
    wan_lx['downloading'] = bool(wan_lx_snap and wan_lx_snap['running'])
    return web.json_response({
        'models': models_out,
        'loras': loras_out,
        'families': model_mgr.FAMILY_INFO,
        'roles': model_mgr.ROLE_LABELS,
        'folders': list(model_mgr.MODEL_FOLDERS),
        'has_hf_token': bool(model_mgr.get_hf_token(ROOT)),
        'disk_free_bytes': disk_free,
        'gguf_installed': model_mgr.gguf_node_installed(ROOT),
        'wan_lightx2v': wan_lx,
    })

async def handle_models_hf_search(request):
    q = str(request.query.get('q') or '').strip()
    limit = int(request.query.get('limit') or 12)
    try:
        items = await asyncio.to_thread(model_mgr.search_hf_models, q, limit, '', ROOT)
    except (ValueError, RuntimeError) as exc:
        raise web.HTTPBadRequest(text=str(exc))
    return web.json_response({'items': items})

async def handle_models_install_gguf(request):
    """Клонировать и установить ComfyUI-GGUF для запуска .gguf моделей."""
    if not comfy_installed():
        raise web.HTTPBadRequest(text='Сначала установите ComfyUI')
    if not have_git():
        raise web.HTTPBadRequest(text='Git не найден')
    dest = ROOT / 'runtime/ComfyUI/custom_nodes/ComfyUI-GGUF'
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        proc = await asyncio.create_subprocess_exec(
            'git', 'clone', '--depth', '1', 'https://github.com/city96/ComfyUI-GGUF', str(dest),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=300)
        if proc.returncode != 0:
            raise web.HTTPBadRequest(text='Не удалось клонировать ComfyUI-GGUF: ' + out.decode('utf-8', errors='replace')[-300:])
    req = dest / 'requirements.txt'
    if req.is_file():
        proc = await asyncio.create_subprocess_exec(
            sys.executable, '-m', 'pip', 'install', '-r', str(req),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=600)
        if proc.returncode != 0:
            raise web.HTTPBadRequest(text='Ошибка установки зависимостей ComfyUI-GGUF: ' + out.decode('utf-8', errors='replace')[-300:])
    return web.json_response({'ok': True, 'gguf_installed': True})

async def handle_models_inspect(request):
    body = await request.json()
    url = str(body.get('url') or '').strip()
    token = str(body.get('token') or '').strip()
    try:
        info = await asyncio.to_thread(model_mgr.inspect_hf_url, url, token, ROOT)
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc))
    except RuntimeError as exc:
        raise web.HTTPBadRequest(text=str(exc))
    return web.json_response(info)

async def handle_models_add(request):
    body = await request.json()
    try:
        created = model_mgr.add_model(body, ROOT)
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc))
    dl = None
    if body.get('start_download', True):
        token = str(body.get('token') or '').strip()
        dl = start_model_download(created['id'], token=token)
    return web.json_response({'ok': True, 'model': created, 'download': dl})

async def handle_models_download(request):
    body = await request.json()
    target_id = str(body.get('id') or '').strip()
    token = str(body.get('token') or '').strip()
    try:
        res = start_model_download(target_id, token=token)
    except KeyError as exc:
        raise web.HTTPNotFound(text=str(exc))
    return web.json_response(res)

async def handle_models_cancel(request):
    body = await request.json()
    target_id = str(body.get('id') or '').strip()
    return web.json_response({'ok': cancel_model_download(target_id)})

async def handle_models_update(request):
    body = await request.json()
    target_id = str(body.get('id') or '').strip()
    try:
        updated = model_mgr.update_model(target_id, body, ROOT)
    except KeyError as exc:
        raise web.HTTPNotFound(text=str(exc))
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc))
    return web.json_response({'ok': True, 'model': updated})

async def handle_models_delete(request):
    body = await request.json()
    target_id = str(body.get('id') or '').strip()
    delete_files = bool(body.get('delete_files'))
    cancel_model_download(target_id)
    try:
        res = model_mgr.delete_model(target_id, delete_files=delete_files, root=ROOT)
    except KeyError as exc:
        raise web.HTTPNotFound(text=str(exc))
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc))
    return web.json_response(res)

async def handle_models_hf_token(request):
    body = await request.json()
    token = str(body.get('token') or '').strip()
    model_mgr.set_hf_token(token, ROOT)
    return web.json_response({'ok': True, 'has_hf_token': bool(token)})

def _sage_installed():
    try:
        return importlib.util.find_spec('sageattention') is not None
    except Exception:
        return False

def accel_status_dict():
    cfg = load_config()
    wan_lx = model_mgr.wan_lightx2v_status(ROOT)
    wan_lx_snap = model_dl_snapshot('wan-lightx2v', wan_lx.get('files'))
    wan_lx['download'] = wan_lx_snap
    wan_lx['downloading'] = bool(wan_lx_snap and wan_lx_snap['running'])
    return {
        'fast_fp16': bool(cfg.get('accel_fast_fp16', True)),
        'cache_lru': bool(cfg.get('accel_cache_lru', True)),
        'sage_enabled': bool(cfg.get('accel_sage', True)),
        'sage_installed': _sage_installed(),
        'sage_installing': bool(SAGE_INSTALL['running']),
        'sage_done': bool(SAGE_INSTALL['done']),
        'sage_error': SAGE_INSTALL['error'],
        'sage_lines': SAGE_INSTALL['lines'][-6:],
        'wan_lightx2v': wan_lx,
    }

async def handle_accel_status(request):
    return web.json_response(accel_status_dict())

async def handle_accel_config(request):
    body = await request.json()
    updates = {}
    if 'fast_fp16' in body:
        updates['accel_fast_fp16'] = bool(body['fast_fp16'])
    if 'cache_lru' in body:
        updates['accel_cache_lru'] = bool(body['cache_lru'])
    if 'sage_enabled' in body:
        updates['accel_sage'] = bool(body['sage_enabled'])
    if updates:
        save_config(updates)
    return web.json_response({'ok': True, **accel_status_dict()})

async def _install_sage_task():
    SAGE_INSTALL.update({'running': True, 'done': False, 'error': None, 'lines': ['Установка sageattention…']})
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, '-m', 'pip', 'install', 'sageattention',
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode('utf-8', errors='replace').strip()
            if line:
                SAGE_INSTALL['lines'] = (SAGE_INSTALL['lines'] + [line[:240]])[-24:]
        await proc.wait()
        if proc.returncode != 0:
            tail = SAGE_INSTALL['lines'][-1] if SAGE_INSTALL['lines'] else f'код {proc.returncode}'
            SAGE_INSTALL['error'] = f'Не удалось установить SageAttention: {tail}'
        else:
            SAGE_INSTALL['done'] = True
            save_config({'accel_sage': True})
    except Exception as exc:
        SAGE_INSTALL['error'] = str(exc)
    finally:
        SAGE_INSTALL['running'] = False

async def handle_accel_install_sage(request):
    if _sage_installed():
        save_config({'accel_sage': True})
        return web.json_response({'ok': True, 'already': True, **accel_status_dict()})
    if SAGE_INSTALL['running']:
        return web.json_response({'ok': True, 'already_running': True, **accel_status_dict()})
    asyncio.create_task(_install_sage_task())
    return web.json_response({'ok': True, **accel_status_dict()})

def _start_raw_files_download(tid, title, files, token=''):
    cur = MODEL_DL.get(tid)
    if cur and cur.get('running'):
        return {'ok': True, 'already': True, 'id': tid}
    missing = [f for f in files if not model_mgr.file_is_installed(f['folder'], f['name'], ROOT)]
    if not missing:
        return {'ok': True, 'done': True, 'id': tid}
    state = {
        'id': tid, 'title': title, 'running': True, 'error': None, 'cancelled': False,
        'files': {
            f['name']: {
                'name': f['name'], 'total': int(f.get('size') or 0),
                'percent': 100 if model_mgr.file_is_installed(f['folder'], f['name'], ROOT) else 0,
                'status': 'done' if model_mgr.file_is_installed(f['folder'], f['name'], ROOT) else 'queued',
            } for f in files
        },
        'lines': [f'Старт загрузки: {title} ({len(missing)} файл.)'],
        'proc': None, 'task': None,
    }
    MODEL_DL[tid] = state
    state['task'] = asyncio.create_task(_run_model_download(tid, files, token=token))
    return {'ok': True, 'id': tid}

async def handle_models_accelerate_wan(request):
    body = await request.json()
    enable = bool(body.get('enable', True))
    res = model_mgr.toggle_wan_lightx2v(enable, ROOT)
    dl = None
    if enable and res.get('files_to_download') and body.get('start_download', True):
        dl = _start_raw_files_download('wan-lightx2v', 'Wan 2.2 LightX2V 4-step LoRA', res['files_to_download'])
    wan_lx = model_mgr.wan_lightx2v_status(ROOT)
    wan_lx_snap = model_dl_snapshot('wan-lightx2v', wan_lx.get('files'))
    wan_lx['download'] = wan_lx_snap
    wan_lx['downloading'] = bool(wan_lx_snap and wan_lx_snap['running'])
    return web.json_response({'ok': True, 'wan_lightx2v': wan_lx, 'model': res.get('model'), 'download': dl})

_HTTP_SESSIONS = {}  # event_loop -> aiohttp.ClientSession (reused with keep-alive, safe across test loops)

def get_http_session():
    loop = asyncio.get_running_loop()
    sess = _HTTP_SESSIONS.get(loop)
    if sess is None or sess.closed:
        # Clean up stale closed loops
        for old_loop in [k for k in _HTTP_SESSIONS if k.is_closed()]:
            _HTTP_SESSIONS.pop(old_loop, None)
        sess = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=64))
        _HTTP_SESSIONS[loop] = sess
    return sess

async def on_cleanup(app):
    for sess in list(_HTTP_SESSIONS.values()):
        if not sess.closed:
            await sess.close()
    _HTTP_SESSIONS.clear()

def comfy_log_tail():
    try:
        return '\n'.join((ROOT/'outputs/comfyui-server.err.log').read_text(encoding='utf-8', errors='replace').splitlines()[-12:])
    except Exception:
        return ''

async def comfy_is_up(timeout=1.5):
    try:
        session = get_http_session()
        async with session.get(f'{COMFY_URL}/system_stats', timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            return resp.status == 200
    except Exception:
        return False

def comfy_installed():
    return ((ROOT/'runtime/ComfyUI/main.py').is_file()
            and (ROOT/'.venv/Lib/site-packages/torch').is_dir())

async def _launch_comfy():
    global COMFY_PROCESS
    (ROOT/'outputs').mkdir(parents=True, exist_ok=True)
    with (ROOT/'outputs/comfyui-server.log').open('ab') as stdout_log, \
         (ROOT/'outputs/comfyui-server.err.log').open('ab') as stderr_log:
        COMFY_PROCESS = await asyncio.create_subprocess_exec(
            'powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
            '-File', str(ROOT/'start-comfyui.ps1'), cwd=str(ROOT),
            stdout=stdout_log, stderr=stderr_log,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)

async def ensure_comfy(wait_seconds=180):
    """ComfyUI должен работать: при необходимости запустить и дождаться готовности."""
    global COMFY_STARTING
    # занятый ComfyUI (грузит модели) может отвечать /system_stats дольше обычного —
    # прежде чем считать его упавшим и запускать второй экземпляр, пробуем несколько раз
    for _ in range(3):
        if await comfy_is_up(timeout=4):
            return True
        await asyncio.sleep(1)
    if not comfy_installed():
        return False
    if not COMFY_STARTING:
        COMFY_STARTING = True
        try:
            await _launch_comfy()
        except Exception:
            COMFY_STARTING = False
            raise
    try:
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            await asyncio.sleep(2)
            if await comfy_is_up():
                return True
        return False
    finally:
        COMFY_STARTING = False

def save_config(updates):
    cfg = load_config()
    cfg.update(updates)
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False), encoding='utf-8')
    return cfg

async def setup_all_task(model_id='hunyuan'):
    global COMFY_PROCESS
    model_id = str(model_id or 'hunyuan').strip()
    SETUP.update({'running': True, 'done': False, 'error': None, 'step': None,
                  'model_id': model_id, 'steps': {}, 'downloads': {}, 'lines': []})
    try:
        # 1. git
        if not (ROOT/'runtime/ComfyUI/main.py').is_file():
            if not have_git():
                raise RuntimeError('Git не найден. Установите Git for Windows (https://git-scm.com) и нажмите «Повторить».')
            if not (ROOT/'runtime/ComfyUI').exists():
                await run_step('clone', 'Клонирование ComfyUI',
                               ['git', 'clone', 'https://github.com/Comfy-Org/ComfyUI', str(ROOT/'runtime/ComfyUI')],
                               timeout=1800)
            await run_step('checkout', 'Фиксация проверенной версии ComfyUI',
                           ['git', '-C', str(ROOT/'runtime/ComfyUI'), 'checkout', '3c80da7f87ee359b2d06f107cb3c0797079dfbbb'],
                           timeout=120)
        else:
            SETUP['steps']['clone'] = 'ok'
        # 2. custom node
        src_node = ROOT/'scripts/comfy_custom_nodes/animator_loop.py'
        if src_node.is_file():
            (ROOT/'runtime/ComfyUI/custom_nodes').mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_node, ROOT/'runtime/ComfyUI/custom_nodes/animator_loop.py')
        SETUP['steps']['node'] = 'ok'
        setup_log('✓ Кастомный узел зацикливания установлен')
        # 3. python deps
        if not (ROOT/'.venv/Lib/site-packages/torch').is_dir():
            setup_download('torch', 'torch:torch', 'PyTorch')
            setup_download('torch', 'torch:torchvision', 'TorchVision')
            setup_download('torch', 'torch:torchaudio', 'TorchAudio')
            await run_step('torch', 'Установка PyTorch (CUDA, ~3 ГБ)',
                           [sys.executable, '-m', 'pip', 'install', *pip_progress_args(), '--no-deps',
                            'torch==2.14.0', 'torchvision==0.29.0', 'torchaudio==2.11.0',
                            '--index-url', 'https://download.pytorch.org/whl/cu130'], timeout=3600)
        else:
            SETUP['steps']['torch'] = 'ok'
        bootstrap = ROOT/'runtime/dependencies-bootstrap.txt'
        if not (ROOT/'.venv/Lib/site-packages/comfy_kitchen').is_dir():
            requirements = bootstrap if bootstrap.is_file() else ROOT/'runtime/ComfyUI/requirements.txt'
            if not requirements.is_file():
                raise RuntimeError('Не найден список зависимостей ComfyUI (requirements.txt)')
            await run_step('deps', 'Установка зависимостей ComfyUI',
                           [sys.executable, '-m', 'pip', 'install', *pip_progress_args(),
                            '-r', str(requirements)], timeout=3600)
        else:
            SETUP['steps']['deps'] = 'ok'
        # 4. models (user-selected or skipped)
        if model_id == 'skip':
            save_config({'setup_skipped_models': True})
            SETUP['steps']['models'] = 'ok'
            setup_log('⏭ Загрузка модели пропущена — выберите или добавьте модель по ссылке Hugging Face в «📦 Модели»')
        else:
            chosen = model_mgr.get_model(model_id, ROOT)
            if not chosen:
                raise RuntimeError(f'Модель «{model_id}» не найдена')
            missing_files = [f for f in chosen.get('files', []) if not f.get('ok')]
            if missing_files:
                total_gb = sum(int(f.get('size') or 0) for f in missing_files) / 1e9
                for f in missing_files:
                    setup_download('models', 'models:' + f['name'], f['name'],
                                   file_name=f['name'], total=int(f.get('size') or 0))
                env = os.environ.copy()
                tok = model_mgr.get_hf_token(ROOT)
                if tok:
                    env['HF_TOKEN'] = tok
                lbl = f"Загрузка модели «{chosen['name']}»" + (f" (~{total_gb:.1f} ГБ)" if total_gb > 0.05 else '')
                await run_step('models', lbl,
                               [sys.executable, 'download_models.py', '--engine', model_id],
                               cwd=str(Path(__file__).parent), timeout=86400, env=env)
            else:
                SETUP['steps']['models'] = 'ok'
        # 5. start ComfyUI
        if await comfy_is_up(timeout=3):
            SETUP['steps']['server'] = 'ok'
        else:
            SETUP['steps']['server'] = 'run'
            SETUP['step'] = 'Запуск ComfyUI'
            setup_log('▶ Запуск ComfyUI (до минуты)')
            if not await ensure_comfy():
                tail = comfy_log_tail()
                raise RuntimeError('ComfyUI не поднялся за 3 минуты. Хвост лога:\n' + tail)
            SETUP['steps']['server'] = 'ok'
        SETUP['done'] = True
        setup_log('✓ Настройка завершена')
    except Exception as exc:
        SETUP['error'] = str(exc)
        setup_log('✗ ' + str(exc))
    finally:
        SETUP['running'] = False
        SETUP['step'] = None

def _comfy_relay_done(_):
    global COMFY_RELAY
    COMFY_RELAY = False

async def handle_readiness(request):
    global COMFY_RELAY
    models = []
    for folder, name in MODELS:
        path = ROOT/'runtime/ComfyUI/models'/folder/name
        models.append({'folder': folder, 'name': name,
                       'ok': path.is_file() and path.stat().st_size > 0})
    catalog = [
        {
            'id': m['id'], 'name': m['name'], 'icon': m.get('icon', '🤗'),
            'family': m.get('family', ''), 'description': m.get('description', ''),
            'builtin': bool(m.get('builtin')), 'installed': bool(m.get('installed')),
            'missing_count': len(m.get('missing') or []),
            'total_files': len(m.get('files') or []),
            'total_bytes': int(m.get('total_bytes') or 0),
        } for m in model_mgr.list_models(ROOT)
    ]
    installed_models = [m['id'] for m in catalog if m['installed']]
    try:
        session = get_http_session()
        async with session.get(f'{COMFY_URL}/system_stats', timeout=aiohttp.ClientTimeout(total=3)) as resp:
            server_up = resp.status == 200
    except Exception:
        server_up = False
    # ComfyUI упал, но всё установлено — поднимаем сами, чтобы не требовать «настройку»
    if not server_up and not COMFY_STARTING and not COMFY_RELAY \
            and not SETUP['running'] and comfy_installed():
        COMFY_RELAY = True
        asyncio.create_task(ensure_comfy()).add_done_callback(_comfy_relay_done)
    return web.json_response({
        'venv': True,
        'git': have_git(),
        'comfy_dir': (ROOT/'runtime/ComfyUI/main.py').is_file(),
        'deps': (ROOT/'.venv/Lib/site-packages/torch').is_dir(),
        'kitchen': (ROOT/'.venv/Lib/site-packages/comfy_kitchen').is_dir(),
        'custom_node': (ROOT/'runtime/ComfyUI/custom_nodes/animator_loop.py').is_file(),
        'models': models, 'all_models_ok': all(m['ok'] for m in models),
        'catalog': catalog,
        'installed_models': installed_models,
        'any_model_ok': bool(installed_models),
        'setup_skipped_models': bool(load_config().get('setup_skipped_models')),
        'server_up': server_up, 'downloading': SETUP['running'], 'comfy_starting': COMFY_STARTING,
    })

async def handle_setup_run(request):
    if SETUP['running']:
        return web.json_response({'ok': False, 'reason': 'already running'})
    model_id = 'hunyuan'
    try:
        if request.can_read_body:
            raw = await request.text()
            if raw.strip():
                body = json.loads(raw)
                if isinstance(body, dict) and body.get('model_id'):
                    model_id = str(body['model_id']).strip()
    except Exception:
        pass
    if model_id != 'skip' and not model_mgr.get_model(model_id, ROOT):
        raise web.HTTPBadRequest(text=f'Неизвестная модель {model_id}')
    asyncio.create_task(setup_all_task(model_id))
    return web.json_response({'ok': True, 'model_id': model_id})

async def handle_setup_status(request):
    return web.json_response(SETUP)

CONTENT_TYPES = {'.png': 'image/png', '.mp4': 'video/mp4', '.webp': 'image/webp',
                 '.json': 'application/json', '.txt': 'text/plain; charset=utf-8'}

def safe_name(name):
    """Allow any filesystem-safe name (spaces, Cyrillic), block path tricks."""
    return bool(name) and not name.startswith('.') and not any(c in name for c in '/\\:')

PROJECTS_FILE = ROOT/'.ui-projects.json'

def load_projects():
    try:
        data = json.loads(PROJECTS_FILE.read_text(encoding='utf-8'))
        if isinstance(data, dict) and isinstance(data.get('projects'), list):
            return data
    except Exception:
        pass
    return {'projects': []}

def save_projects(data):
    PROJECTS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')

def find_chat(data, pid, cid):
    proj = next((p for p in data['projects'] if p['id'] == pid), None)
    if not proj:
        return None, None
    return proj, next((c for c in proj.get('chats', []) if c['id'] == cid), None)

def load_registry():
    try:
        return json.loads(REGISTRY_FILE.read_text(encoding='utf-8'))
    except Exception:
        return []

def save_registry(entries):
    atomic_json(REGISTRY_FILE, entries)

def atomic_json(path, value):
    """Readers see either the old or the new complete document."""
    path = Path(path)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=1)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)

def run_metadata(directory):
    try:
        value = json.loads((Path(directory)/'.ui-run.json').read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}

def save_run_metadata(directory, entry):
    # Only membership and display metadata: never trust a persisted path.
    existing = run_metadata(directory)
    payload = {key: entry.get(key) for key in ('project', 'chat', 'prompt_name', 'fav')}
    for extra_key in ('engine', 'engine_name', 'view', 'negative', 'scale',
                      'draft', 'canvas_size', 'frames', 'mp4_name', 'size_bytes',
                      'preset', 'seed', 'image', 'bg', 'fps', 'loop', 'end', 'prompt'):
        val = entry.get(extra_key) if extra_key in entry else existing.get(extra_key)
        if val not in (None, ''):
            payload[extra_key] = val
    note = entry.get('note') if 'note' in entry else existing.get('note')
    if note:
        payload['note'] = str(note)[:300]
    tags = entry.get('tags') if 'tags' in entry else existing.get('tags')
    if isinstance(tags, list) and tags:
        payload['tags'] = [str(t).strip()[:28] for t in tags if str(t).strip()][:10]
    atomic_json(Path(directory)/'.ui-run.json', payload)

def registry_add(name, directory, project=None, chat=None, **extra):
    directory = str(Path(directory).resolve())
    entries = load_registry()
    key = os.path.normcase(directory)
    matches = lambda e: os.path.normcase(os.path.abspath(e['dir'])) == key
    old = next((e for e in entries if matches(e)), run_metadata(directory))
    if project is None:
        project = old.get('project')
    if chat is None:
        chat = old.get('chat')
    entries = [e for e in entries if not matches(e)]
    # сохраняем прочие поля старой записи (избранное и т.п.), обновляя только связь с чатом
    entry = {k: v for k, v in old.items() if k not in ('name', 'dir')}
    entry.update({'name': name, 'dir': directory, 'project': project, 'chat': chat})
    if any(v for v in extra.values()):
        entry.update({k: v for k, v in extra.items() if v})
    entries.insert(0, entry)
    save_run_metadata(directory, entry)
    # Ownership is persistent data, not a bounded cache.
    save_registry(entries)

def registry_lookup(directory):
    target = Path(directory).resolve()
    return next((e for e in load_registry() if Path(e['dir']).resolve() == target), {})

def resolve_under(rel):
    """Resolve rel against ROOT (absolute allowed), confined to outputs/, inputs/ and registry run dirs."""
    target = (ROOT/Path(rel)).resolve()
    # Most requests are thumbnails under these roots. Do not resolve the entire
    # registry again for each image in a grid of hundreds of results.
    for root in (OUTPUTS.resolve(), (ROOT/'inputs').resolve()):
        if target == root or root in target.parents:
            return target
    for entry in load_registry():
        root = Path(entry['dir']).resolve()
        if target == root or root in target.parents:
            return target
    raise web.HTTPBadRequest(text='Path outside allowed roots')

def run_dir_of(name):
    """Locate a run directory by name: registry first (may live outside outputs), then outputs/."""
    if not safe_name(name):
        return None
    for e in load_registry():
        if e['name'] == name and Path(e['dir']).is_dir():
            return Path(e['dir'])
    d = OUTPUTS/name
    return d if d.is_dir() else None

def frame_files(run):
    d = run_dir_of(run)
    return sorted(d.glob('frame_*.png')) if d else []

COLOR_BY_INT = {v: k for k, v in CHROMA.items()}  # EmptyImage color int -> name

def run_info(d):
    """Static metadata of a finished run directory for the results grid."""
    name = d.name
    engine = 'wan' if name.endswith('-wan') else 'hunyuan'
    name = name[:-4] if engine == 'wan' else name
    preset, seed, image, bg, fps = None, None, None, 'green', None
    for p in PRESETS:
        if f'-{p}-' in name:
            preset = p
            tail = name.rsplit(f'-{p}-', 1)[1]
            if tail.isdigit():
                seed = int(tail)
            break
    if preset is None and '-custom-' in name:
        # «Своё описание»: файла-пресета нет, поэтому в PRESETS его тоже нет —
        # метим по имени прогона, иначе карточка без чипа, а «↻» шлёт preset=walk
        preset = 'custom'
        tail = name.rsplit('-custom-', 1)[1]
        if tail.isdigit():
            seed = int(tail)
    wf = d/'workflow-api.json'
    info = {}
    if wf.is_file():
        try:
            graph = json.loads(wf.read_text(encoding='utf-8'))
            c35 = graph.get('35', {}).get('class_type')
            if c35 == 'WanFirstLastFrameToVideo':
                engine = 'wan'
            elif c35 == 'Wan22ImageToVideoLatent':
                engine = 'wan22_5b'
            elif graph.get('56', {}).get('class_type') == 'LTXVImgToVideo':
                engine = 'ltxv'
            else:
                engine = 'hunyuan'
            image = graph.get('5', {}).get('inputs', {}).get('image')
            fps_node = '60' if engine == 'ltxv' else ('44' if engine in ('wan', 'wan22_5b') else '14')
            prompt_node = '53' if engine == 'ltxv' else ('32' if engine in ('wan', 'wan22_5b') else '7')
            fps = (graph.get(fps_node, {}).get('inputs', {}) or {}).get('fps')
            info['prompt'] = (graph.get(prompt_node, {}).get('inputs', {}).get('text', '') or '')[:4000]
            end_ref = graph.get('35' if engine == 'wan' else '9', {}).get('inputs', {}).get('end_image')
            if end_ref == ['21', 0]:
                info['loop'] = True
            elif end_ref:
                info['end'] = graph.get('23', {}).get('inputs', {}).get('image')
            for node in graph.values():
                if node.get('class_type') == 'EmptyImage':
                    bg = COLOR_BY_INT.get(node.get('inputs', {}).get('color'), 'green')
                    break
            c20 = graph.get('20', {}).get('inputs', {})
            if isinstance(c20.get('width'), int) and c20['width'] <= 360:
                info['draft'] = True
                info['canvas_size'] = c20['width']
        except Exception:
            pass
    meta = run_metadata(d)
    if meta.get('engine'):
        engine = meta['engine']
    for k in ('engine_name', 'view', 'negative', 'scale', 'canvas_size', 'size_bytes'):
        if meta.get(k) not in (None, ''):
            info[k] = meta[k]
    if 'draft' in meta:
        info['draft'] = bool(meta['draft'])
    if meta.get('note'):
        info['note'] = str(meta['note'])
    if isinstance(meta.get('tags'), list):
        info['tags'] = [str(t) for t in meta['tags'] if str(t).strip()]
    return {'preset': preset, 'seed': seed, 'image': image, 'bg': bg, 'engine': engine,
            **({'fps': int(fps)} if fps else {}), **info}

RUN_INFO_CACHE = {}  # resolved_dir -> ((dir_mtime_ns, wf_mtime_ns, meta_mtime_ns), (frame_count, mp4_name, info, mtime))
RUN_SIZE_CACHE = {}  # resolved_dir -> (dir_mtime_ns, size_bytes)

def _info_from_meta(meta):
    """Build run_info dict directly from persisted .ui-run.json fast-boot fields."""
    info = {
        'preset': meta.get('preset'),
        'seed': meta.get('seed'),
        'image': meta.get('image'),
        'bg': meta.get('bg') or 'green',
        'engine': meta.get('engine') or 'hunyuan',
    }
    if meta.get('fps'):
        info['fps'] = int(meta['fps'])
    for k in ('engine_name', 'view', 'negative', 'scale', 'prompt', 'end', 'canvas_size', 'size_bytes'):
        if meta.get(k) not in (None, ''):
            info[k] = meta[k]
    if meta.get('loop'):
        info['loop'] = True
    if 'draft' in meta:
        info['draft'] = bool(meta['draft'])
    if meta.get('note'):
        info['note'] = str(meta['note'])
    if isinstance(meta.get('tags'), list):
        info['tags'] = [str(t) for t in meta['tags'] if str(t).strip()]
    return info

def _scan_run_cached(d, key):
    try:
        d_stat = d.stat()
        d_mtime = d_stat.st_mtime_ns
    except OSError:
        return None
    wf = d/'workflow-api.json'
    meta_path = d/'.ui-run.json'
    try:
        wf_mtime = wf.stat().st_mtime_ns if wf.is_file() else 0
    except OSError:
        wf_mtime = 0
    try:
        meta_mtime = meta_path.stat().st_mtime_ns if meta_path.is_file() else 0
    except OSError:
        meta_mtime = 0
    stamp = (d_mtime, wf_mtime, meta_mtime)
    cached = RUN_INFO_CACHE.get(key)
    if cached and cached[0] == stamp:
        return cached[1]
    meta = run_metadata(d) if meta_mtime else {}
    # Fast-boot path: finalized runs persist frames + preset + mp4_name in .ui-run.json,
    # avoiding glob('frame_*.png') and workflow-api.json parsing across hundreds of runs.
    if isinstance(meta.get('frames'), int) and meta['frames'] > 0 and meta.get('preset'):
        frame_count = meta['frames']
        mp4_name = meta.get('mp4_name') or None
        info = _info_from_meta(meta)
        if isinstance(meta.get('size_bytes'), int) and meta['size_bytes'] > 0:
            RUN_SIZE_CACHE[key] = (d_mtime, meta['size_bytes'])
        value = (frame_count, mp4_name, info, d_stat.st_mtime)
    else:
        frame_count = sum(1 for _ in d.glob('frame_*.png'))
        if not frame_count:
            RUN_INFO_CACHE.pop(key, None)
            return None
        mp4 = next(d.glob('*.mp4'), None)
        value = (frame_count, mp4.name if mp4 else None, run_info(d), d_stat.st_mtime)
    RUN_INFO_CACHE[key] = (stamp, value)
    if len(RUN_INFO_CACHE) > 4000:
        RUN_INFO_CACHE.clear()
    return value

def list_runs():
    seen, runs = set(), []
    # реестр читается и резолвится ОДИН раз: поиск по словарю вместо перебора
    # всех записей на каждую папку outputs (это стоило ~40 с при 200+ прогонах)
    entries = load_registry()
    by_dir = {}
    for e in entries:
        try:
            by_dir[Path(e['dir']).resolve()] = e
        except OSError:
            continue

    def add(d, reg=None):
        d = Path(d)
        if not d.is_dir():
            return
        key = str(d.resolve())
        if key in seen:
            return
        seen.add(key)
        scanned = _scan_run_cached(d, key)
        if not scanned:
            return
        frame_count, mp4_name, info, mtime = scanned
        reg = {**run_metadata(d), **(reg or {})}
        runs.append({
            'name': d.name,
            'dir': key,
            'outdir': str(d.parent.resolve()),
            'project': reg.get('project'),
            'chat': reg.get('chat'),
            'fav': bool(reg.get('fav')),
            'prompt_name': reg.get('prompt_name') or '',
            'note': reg.get('note') or info.get('note') or '',
            'tags': reg.get('tags') if isinstance(reg.get('tags'), list) else (info.get('tags') or []),
            'frames': frame_count,
            'mp4': f'{key}\\{mp4_name}' if mp4_name else None,
            'reference': f'{key}\\reference_00001_.png',
            'modified': time.strftime('%Y-%m-%d %H:%M', time.localtime(mtime)),
            **info,
        })

    for e in entries:
        if not Path(e['dir']).name.startswith('.'):
            add(e['dir'], e)
    for d in sorted(OUTPUTS.glob('*'), key=lambda p: p.stat().st_mtime, reverse=True):
        if d.name.startswith('.'):
            continue
        add(d, by_dir.get(d.resolve()))
    runs.sort(key=lambda r: r['modified'], reverse=True)
    return runs

QUEUE_SNAPSHOT = {'expires': 0, 'pending': {}}
QUEUE_LOCK = asyncio.Lock()

async def pending_positions(session):
    """Share one queue request across all trackers, including failed requests."""
    async with QUEUE_LOCK:
        if time.monotonic() >= QUEUE_SNAPSHOT['expires']:
            try:
                async with session.get(f'{COMFY_URL}/queue', timeout=aiohttp.ClientTimeout(total=5)) as resp:
                    resp.raise_for_status()
                    queue = await resp.json()
                QUEUE_SNAPSHOT['pending'] = {
                    item[1]: i + 1 for i, item in enumerate(queue.get('queue_pending', [])) if len(item) > 1
                }
            except (aiohttp.ClientError, asyncio.TimeoutError):
                QUEUE_SNAPSHOT['pending'] = {}
            QUEUE_SNAPSHOT['expires'] = time.monotonic() + 2
        return QUEUE_SNAPSHOT['pending']

async def track_job(job_id, prompt_id, run_name, client_id):
    job = JOBS[job_id]
    if job['status'] != 'running':
        return
    session = aiohttp.ClientSession()
    ws = None
    try:
        # Let the shared snapshot expire after submission before deciding whether
        # this prompt needs a websocket/history polling (queued prompts do not).
        await asyncio.sleep(2)
        while True:
            if job['status'] == 'cancelled':
                return
            pending = await pending_positions(session)
            job['queue_pos'] = pending.get(prompt_id)
            if job['queue_pos']:
                await asyncio.sleep(2)
                continue
            if ws is None:
                try:
                    ws = await session.ws_connect(f'{COMFY_URL}/ws?clientId={client_id}')
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
            if ws is not None:
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=2.0)
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        event = json.loads(msg.data)
                        data = event.get('data') or {}
                        if data.get('prompt_id') == prompt_id:
                            if event.get('type') == 'progress':
                                job['progress'] = [data.get('value'), data.get('max')]
                            elif event.get('type') == 'executing' and data.get('node'):
                                node = str(data['node'])
                                job['node'] = NODE_NAMES.get(node, f'узел {node}')
                    elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        ws = None
                except asyncio.TimeoutError:
                    pass
            try:
                async with session.get(f'{COMFY_URL}/history/{prompt_id}', timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    hist = await resp.json()
            except Exception:
                await asyncio.sleep(2)
                continue
            if prompt_id in hist:
                entry = hist[prompt_id]
                if job['status'] == 'cancelled':
                    return
                if entry['status']['status_str'] == 'success':
                    job['node'] = 'Сохранение результата'
                    job['progress'] = None
                    final_dir = OUTPUTS/run_name
                    target_root = Path(job.get('outdir') or OUTPUTS)
                    try:
                        if target_root.resolve() != OUTPUTS.resolve():
                            target_root.mkdir(parents=True, exist_ok=True)
                            dest = target_root/run_name
                            if not dest.exists():
                                await asyncio.to_thread(shutil.move, str(final_dir), str(dest))
                                final_dir = dest
                    except Exception as exc:
                        job['error'] = f'Прогон остался в outputs: перенос в {target_root} не удался ({exc})'
                    final_dir = final_dir.resolve()
                    def _finalize_run(final_dir=final_dir, entry=entry, job=job, run_name=run_name):
                        (final_dir/'history.json').write_text(json.dumps(entry, indent=2), encoding='utf-8')
                        fcount = sum(1 for _ in final_dir.glob('frame_*.png'))
                        mp4_file = next(final_dir.glob('*.mp4'), None)
                        mp4_name = mp4_file.name if mp4_file else 'walk_00001_.mp4'
                        sz = _dir_size_bytes(final_dir)
                        registry_add(
                            run_name, final_dir, job.get('project'), job.get('chat'),
                            prompt_name=job.get('prompt_name') or '',
                            engine=job.get('engine') or '',
                            engine_name=job.get('engine_name') or '',
                            view=job.get('view') or '',
                            negative=job.get('negative') or '',
                            scale=job.get('scale'),
                            draft=bool(job.get('draft')),
                            canvas_size=int(job.get('canvas_size') or 480),
                            frames=fcount,
                            mp4_name=mp4_name,
                            size_bytes=sz,
                            preset=job.get('preset') or '',
                            seed=job.get('seed'),
                            image=job.get('image') or '',
                            bg=job.get('bg') or 'green',
                            fps=job.get('fps'),
                            loop=bool(job.get('loop')),
                            end=job.get('end') or '',
                            prompt=(job.get('raw_prompt') or '')[:4000],
                        )
                        try:
                            RUN_SIZE_CACHE[str(final_dir)] = (final_dir.stat().st_mtime_ns, sz)
                        except OSError:
                            pass
                        return mp4_name
                    mp4_name = await asyncio.to_thread(_finalize_run)
                    job['mp4'] = f'{final_dir}\\{mp4_name}'
                    # Цикл считаем лениво по запросу в окне экспорта (/api/loop) — не тратим CPU после каждой генерации
                    job['suggestion'] = None
                    if job['status'] != 'cancelled':
                        job['status'] = 'done'
                        record_job_timing(job.get('engine') or 'hunyuan', job.get('length') or 97,
                                          time.time() - float(job.get('started') or time.time()),
                                          draft=bool(job.get('draft')))
                elif job.get('cancelling'):
                    job['status'] = 'cancelled'
                else:
                    job['status'] = 'error'
                    job['error'] = f"ComfyUI: {entry['status']['status_str']} — см. history.json"
                job['finished'] = time.time()
                return
            await asyncio.sleep(1)
    except Exception as exc:
        if job['status'] != 'cancelled':
            job.update(status='error', error=f'Не удалось завершить задачу: {exc}', finished=time.time())
    finally:
        if ws is not None:
            await ws.close()
        await session.close()

async def handle_auth(request):
    body = await request.json()
    if str(body.get('pin') or '') != server_pin():
        raise web.HTTPBadRequest(text='Неверный PIN')
    resp = web.json_response({'token': pin_token()})
    resp.set_cookie('animator_auth', pin_token(), path='/', httponly=True, samesite='Lax')
    return resp

def is_local(request):
    host = request.remote or ''
    return host in ('127.0.0.1', '::1', 'localhost')

DEFAULT_SECS_97 = {'hunyuan': 75.0, 'wan': 210.0, 'wan22_5b': 95.0, 'ltxv': 55.0}

def record_job_timing(engine, length, secs, draft=False):
    if not secs or secs < 3 or secs > 7200:
        return
    norm = secs * (97.0 / max(16.0, float(length or 97)))
    key = f'{engine}:draft' if draft else engine
    cfg = load_config()
    avgs = dict(cfg.get('avg_secs_by_engine') or {})
    prev = avgs.get(key)
    avgs[key] = round(prev * 0.65 + norm * 0.35, 1) if prev else round(norm, 1)
    save_config({'avg_secs_by_engine': avgs})

def estimate_job_secs(engine, length=97, draft=False):
    cfg = load_config()
    avgs = cfg.get('avg_secs_by_engine') or {}
    if draft and avgs.get(f'{engine}:draft'):
        base = avgs[f'{engine}:draft']
        mult = 1.0
    else:
        base = avgs.get(engine) or DEFAULT_SECS_97.get(engine, 110.0)
        mult = 0.42 if draft else 1.0
    return max(6, round(float(base) * mult * (max(16.0, float(length or 97)) / 97.0)))

SERVER_STATS_CACHE = {'expires': 0.0, 'data': None}
MODELS_OK_CACHE = {'expires': 0.0, 'val': False}

async def _cached_comfy_stats():
    now = time.monotonic()
    if now < SERVER_STATS_CACHE['expires'] and SERVER_STATS_CACHE['data'] is not None:
        return SERVER_STATS_CACHE['data']
    out = {'comfy': False, 'comfy_version': None, 'gpu': None, 'vram_total_gb': None, 'vram_free_gb': None}
    try:
        session = get_http_session()
        async with session.get(f'{COMFY_URL}/system_stats', timeout=aiohttp.ClientTimeout(total=2.5)) as resp:
            data = await resp.json()
        out['comfy'] = True
        out['comfy_version'] = data.get('system', {}).get('comfyui_version')
        dev = (data.get('devices') or [{}])[0]
        out['gpu'] = dev.get('name')
        out['vram_total_gb'] = round(dev.get('vram_total', 0) / 1024**3, 1)
        out['vram_free_gb'] = round(dev.get('vram_free', 0) / 1024**3, 1)
    except Exception:
        pass
    SERVER_STATS_CACHE['data'] = out
    SERVER_STATS_CACHE['expires'] = now + 5.0
    return out

async def handle_server_info(request):
    token = request.headers.get('X-Auth', '') or request.cookies.get('animator_auth', '')
    now = time.monotonic()
    if now >= MODELS_OK_CACHE['expires']:
        MODELS_OK_CACHE['val'] = any(m['installed'] for m in model_mgr.list_models(ROOT))
        MODELS_OK_CACHE['expires'] = now + 5.0
    stats = await _cached_comfy_stats()
    info = {'name': socket.gethostname(), 'pin': bool(server_pin()),
            'pin_ok': is_local(request) or (not server_pin()) or token == pin_token(),
            'pin_value': server_pin() if is_local(request) else None,
            'remote_client': not is_local(request),
            'models_ok': MODELS_OK_CACHE['val'],
            'avg_secs_by_engine': load_config().get('avg_secs_by_engine') or {},
            'queue_running': sum(1 for j in JOBS.values() if j['status'] == 'running'),
            **stats}
    return web.json_response(info)

def _zip_tmp_path():
    fd, tmp = tempfile.mkstemp(suffix='.zip', dir=str(ROOT/'outputs'))
    os.close(fd)
    return tmp

async def _delayed_zip_cleanup(paths, delay=1800):
    """Временные ZIP удаляются через полчаса — хватит даже на медленную докачку."""
    await asyncio.sleep(delay)
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            pass

_INCOMPRESSIBLE_EXTS = {'.png', '.mp4', '.webp', '.jpg', '.jpeg', '.zip'}

def _build_zip(tmp_path, targets):
    """Build ZIP in worker thread: ZIP_STORED for already-compressed media (5-10x faster), ZIP_DEFLATED for JSON/text."""
    with zipfile.ZipFile(tmp_path, 'w') as zf:
        for target in targets:
            target = Path(target)
            for path in sorted(target.rglob('*')):
                if path.is_file():
                    comp = zipfile.ZIP_STORED if path.suffix.lower() in _INCOMPRESSIBLE_EXTS else zipfile.ZIP_DEFLATED
                    zf.write(path, path.relative_to(target.parent), compress_type=comp)

async def handle_run_zip(request):
    name = request.query.get('run', '')
    target = run_dir_of(name)
    if target is None:
        raise web.HTTPNotFound(text='Прогон не найден')
    target = Path(target)
    tmp = _zip_tmp_path()
    try:
        await asyncio.to_thread(_build_zip, tmp, [target])
        resp = web.FileResponse(tmp)
        resp.headers['Content-Disposition'] = f'attachment; filename="{target.name}.zip"'
        asyncio.create_task(_delayed_zip_cleanup([tmp]))
        return resp
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

async def handle_fav_zip(request):
    """ZIP избранных (♥) прогонов; ?project= и ?chat= сужают до проекта/чата."""
    project = request.query.get('project') or ''
    chat = request.query.get('chat') or ''
    dirs = []
    for e in load_registry():
        d = Path(e['dir'])
        if not e.get('fav') or not d.is_dir() or d in dirs:
            continue
        if project and e.get('project') != project:
            continue
        if chat and e.get('chat') != chat:
            continue
        dirs.append(d)
    if not dirs:
        raise web.HTTPBadRequest(text='Нет избранных прогонов — отметьте их ♥ на карточке')
    dirs.sort(key=lambda d: d.stat().st_mtime)
    tmp = _zip_tmp_path()
    try:
        await asyncio.to_thread(_build_zip, tmp, dirs)
        resp = web.FileResponse(tmp)
        resp.headers['Content-Disposition'] = f'attachment; filename="favorites-{len(dirs)}.zip"'
        asyncio.create_task(_delayed_zip_cleanup([tmp]))
        return resp
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

async def handle_pin_rotate(request):
    if not is_local(request):
        raise web.HTTPBadRequest(text='PIN можно обновить только с этого компьютера')
    return web.json_response({'pin': rotate_pin()})

def local_subnets():
    """Private /24 subnets of this machine (skip loopback, link-local, VPN 198.18/15)."""
    nets = []
    seen = set()
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
        ips = sorted({i[4][0] for i in infos})
    except Exception:
        ips = []
    for ip in ips:
        if ip == '127.0.0.1' or ip.startswith(('198.18.', '198.19.', '169.254.')):
            continue
        first = int(ip.split('.')[0])
        if first == 10 or (first == 192 and ip.startswith('192.168.')) or \
           (first == 172 and 16 <= int(ip.split('.')[1]) <= 31):
            net = ip.rsplit('.', 1)[0]
            if net not in seen:
                seen.add(net)
                nets.append(net)
    # Prioritize 192.168.* (typical home/office LAN) ahead of virtual 172.*/10.* adapters
    nets.sort(key=lambda n: (0 if n.startswith('192.168.') else (1 if n.startswith('10.') else 2), n))
    return nets

async def handle_scan(request):
    own = set()
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
        own = {i[4][0] for i in infos} | {'127.0.0.1'}
    except Exception:
        own = {'127.0.0.1'}
    found = []
    found_ips = set()

    session = get_http_session()

    async def probe(ip):
        try:
            async with session.get(f'http://{ip}:8788/api/server-info',
                                   timeout=aiohttp.ClientTimeout(total=0.85)) as resp:
                if resp.status != 200:
                    return
                data = await resp.json()
            if data.get('name') and ip not in found_ips:
                found_ips.add(ip)
                found.append({'ip': ip, 'name': data.get('name'), 'gpu': data.get('gpu'),
                              'vram_gb': data.get('vram_total_gb'), 'pin': data.get('pin'),
                              'self': ip in own})
        except Exception:
            pass

    hosts = []
    seen_hosts = set()
    # Probe own LAN IPs first so this machine appears immediately
    for ip in sorted(own):
        if ip != '127.0.0.1' and not ip.startswith(('198.18.', '198.19.', '169.254.')) and ip not in seen_hosts:
            seen_hosts.add(ip)
            hosts.append(ip)
    for net in local_subnets()[:4]:
        for n in range(1, 255):
            ip = f'{net}.{n}'
            if ip not in seen_hosts:
                seen_hosts.add(ip)
                hosts.append(ip)
    sem = asyncio.Semaphore(96)

    async def guarded(ip):
        async with sem:
            await probe(ip)

    try:
        await asyncio.wait_for(asyncio.gather(*(guarded(h) for h in hosts)), timeout=10)
    except asyncio.TimeoutError:
        pass
    found.sort(key=lambda x: (not x['self'], x['ip']))
    return web.json_response({'servers': found})

async def handle_index(request):
    return web.Response(text=PAGE, content_type='text/html', charset='utf-8',
                         headers={'Cache-Control': 'no-store, max-age=0'})

async def handle_tree(request):
    data = load_projects()
    if not data['projects']:
        proj = {'id': uuid.uuid4().hex[:8], 'name': 'Проект 1', 'chats': [{'id': uuid.uuid4().hex[:8], 'name': 'Чат 1'}]}
        data['projects'].append(proj)
        save_projects(data)
    return web.json_response(data)

def _clean_name(body):
    name = str(body.get('name') or '').strip()[:60]
    if not name:
        raise web.HTTPBadRequest(text='Пустое имя')
    return name

async def handle_project_create(request):
    body = await request.json()
    data = load_projects()
    proj = {'id': uuid.uuid4().hex[:8], 'name': _clean_name(body), 'chats': []}
    data['projects'].append(proj)
    save_projects(data)
    return web.json_response(proj)

async def handle_project_delete(request):
    body = await request.json()
    data = load_projects()
    before = len(data['projects'])
    data['projects'] = [p for p in data['projects'] if p['id'] != body.get('project')]
    if len(data['projects']) == before:
        raise web.HTTPNotFound(text='Проект не найден')
    save_projects(data)
    return web.json_response({'ok': True})

async def handle_project_archive(request):
    body = await request.json()
    data = load_projects()
    proj = next((p for p in data['projects'] if p['id'] == body.get('project')), None)
    if not proj:
        raise web.HTTPNotFound(text='Проект не найден')
    proj['archived'] = bool(body.get('archived', True))
    save_projects(data)
    return web.json_response({'ok': True, 'archived': proj['archived']})

async def handle_chat_create(request):
    body = await request.json()
    data = load_projects()
    proj = next((p for p in data['projects'] if p['id'] == body.get('project')), None)
    if not proj:
        raise web.HTTPNotFound(text='Проект не найден')
    chat = {'id': uuid.uuid4().hex[:8], 'name': _clean_name(body)}
    proj.setdefault('chats', []).append(chat)
    save_projects(data)
    return web.json_response(chat)

async def handle_rename(request):
    body = await request.json()
    data = load_projects()
    proj, chat = find_chat(data, body.get('project'), body.get('chat'))
    if body.get('kind') == 'project':
        if not proj:
            raise web.HTTPNotFound(text='Проект не найден')
        proj['name'] = _clean_name(body)
    else:
        if not chat:
            raise web.HTTPNotFound(text='Чат не найден')
        chat['name'] = _clean_name(body)
    save_projects(data)
    return web.json_response({'ok': True})

async def handle_chat_delete(request):
    body = await request.json()
    data = load_projects()
    proj, chat = find_chat(data, body.get('project'), body.get('chat'))
    if not chat:
        raise web.HTTPNotFound(text='Чат не найден')
    proj['chats'] = [c for c in proj.get('chats', []) if c['id'] != chat['id']]
    save_projects(data)
    return web.json_response({'ok': True})

async def handle_inputs(request):
    exts = ('.png', '.jpg', '.jpeg', '.webp')
    files = sorted(f for f in (ROOT/'inputs').iterdir() if f.suffix.lower() in exts)
    return web.json_response([f.name for f in files])

PROMPTS_STORE_NAME = '.ui-prompts.json'

def load_prompts_store():
    path = ROOT / PROMPTS_STORE_NAME
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(data, dict):
            data.setdefault('chats', {})
            data.setdefault('library', [])
            data.setdefault('custom_presets', {})
            return data
    except Exception:
        pass
    return {'chats': {}, 'library': [], 'custom_presets': {}}

def save_prompts_store(data):
    atomic_json(ROOT / PROMPTS_STORE_NAME, data)

def list_all_presets():
    store = load_prompts_store()
    meta_map = store.get('custom_presets') or {}
    builtin_set = set(PRESETS)
    prompts_dir = ROOT / 'workflows/prompts'
    files = sorted(prompts_dir.glob('*.txt')) if prompts_dir.is_dir() else []
    out = []
    for p in files:
        pid = p.stem
        meta = meta_map.get(pid) if isinstance(meta_map.get(pid), dict) else {}
        try:
            text = p.read_text(encoding='utf-8').strip()
        except OSError:
            text = ''
        oneshot = bool(meta.get('oneshot')) if 'oneshot' in meta else (pid in ONE_SHOT)
        out.append({
            'id': pid,
            'oneshot': oneshot,
            'builtin': pid in builtin_set,
            'name': str(meta.get('name') or ''),
            'desc': str(meta.get('desc') or ''),
            'text': text,
        })
    return out

async def handle_presets(request):
    return web.json_response(list_all_presets())

async def handle_presets_save(request):
    body = await request.json()
    raw_id = str(body.get('id') or '').strip().lower()
    raw_id = re.sub(r'[^a-z0-9_-]+', '-', raw_id).strip('-_')[:32]
    if not raw_id or raw_id == 'custom':
        raise web.HTTPBadRequest(text='ID пресета: латиница, цифры, - или _ (кроме custom)')
    text = str(body.get('text') or '').strip()
    if not 10 <= len(text) <= 4000:
        raise web.HTTPBadRequest(text='Текст пресета: от 10 до 4000 символов')
    name = str(body.get('name') or '').strip()[:40]
    desc = str(body.get('desc') or '').strip()[:80]
    oneshot = bool(body.get('oneshot', False))
    prompts_dir = ROOT / 'workflows/prompts'
    prompts_dir.mkdir(parents=True, exist_ok=True)
    (prompts_dir / f'{raw_id}.txt').write_text(text + '\n', encoding='utf-8')
    store = load_prompts_store()
    store.setdefault('custom_presets', {})[raw_id] = {'name': name, 'desc': desc, 'oneshot': oneshot}
    save_prompts_store(store)
    return web.json_response({'ok': True, 'id': raw_id})

async def handle_presets_delete(request):
    body = await request.json()
    pid = str(body.get('id') or '').strip()
    if not pid or pid in PRESETS:
        raise web.HTTPBadRequest(text='Встроенный пресет удалить нельзя (можно отредактировать)')
    if not re.match(r'^[a-z0-9_-]{1,32}$', pid):
        raise web.HTTPBadRequest(text='Некорректный ID пресета')
    target = ROOT / 'workflows/prompts' / f'{pid}.txt'
    if target.is_file():
        target.unlink()
    store = load_prompts_store()
    (store.get('custom_presets') or {}).pop(pid, None)
    save_prompts_store(store)
    return web.json_response({'ok': True})

async def handle_prompts_get(request):
    project = str(request.query.get('project') or '').strip()
    chat = str(request.query.get('chat') or '').strip()
    store = load_prompts_store()
    key = f'{project}:{chat}' if (project and chat) else ''
    chat_state = (store.get('chats') or {}).get(key) if key else None
    return web.json_response({
        'chat_state': chat_state or {'prompts': [], 'view': 'auto', 'stabilize': True, 'negative': ''},
        'library': store.get('library') or [],
        'views': {'pose': VIEW_POSE, 'camera': VIEW_CAMERA, 'stability_tail': STABILITY_TAIL, 'chroma_tail': CHROMA_TAIL},
    })

async def handle_prompts_chat_save(request):
    body = await request.json()
    project = str(body.get('project') or '').strip()
    chat = str(body.get('chat') or '').strip()
    if not project or not chat:
        raise web.HTTPBadRequest(text='Нужны project и chat')
    raw_prompts = body.get('prompts')
    clean = []
    if isinstance(raw_prompts, list):
        for item in raw_prompts[:100]:
            if isinstance(item, dict):
                clean.append({
                    'name': str(item.get('name') or '').strip()[:60],
                    'text': str(item.get('text') or '')[:4000],
                    'on': item.get('on', True) is not False,
                })
    view = str(body.get('view') or 'auto')
    if view not in VIEW_POSE:
        view = 'auto'
    store = load_prompts_store()
    store.setdefault('chats', {})[f'{project}:{chat}'] = {
        'prompts': clean,
        'view': view,
        'stabilize': bool(body.get('stabilize', True)),
        'negative': str(body.get('negative') or '')[:2000],
    }
    save_prompts_store(store)
    return web.json_response({'ok': True})

async def handle_prompts_library(request):
    body = await request.json()
    action = str(body.get('action') or 'add').strip()
    store = load_prompts_store()
    lib = store.setdefault('library', [])
    if action == 'delete':
        tid = str(body.get('id') or '').strip()
        store['library'] = [x for x in lib if x.get('id') != tid]
        save_prompts_store(store)
        return web.json_response({'ok': True, 'library': store['library']})
    name = str(body.get('name') or '').strip()[:60]
    text = str(body.get('text') or '').strip()[:4000]
    if len(text) < 5:
        raise web.HTTPBadRequest(text='Текст шаблона слишком короткий')
    view = str(body.get('view') or 'auto')
    if view not in VIEW_POSE:
        view = 'auto'
    entry = {'id': 'tpl-' + uuid.uuid4().hex[:8], 'name': name or text[:32], 'text': text, 'view': view}
    lib.insert(0, entry)
    store['library'] = lib[:100]
    save_prompts_store(store)
    return web.json_response({'ok': True, 'item': entry, 'library': store['library']})

async def handle_upload(request):
    reader = await request.multipart()
    part = await reader.next()
    if part is None or not part.name == 'file':
        raise web.HTTPBadRequest(text='Expected multipart field "file"')
    name = Path(part.filename or '').name
    if not name.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
        raise web.HTTPBadRequest(text='Только PNG, JPG, JPEG, WEBP')
    data = bytearray()
    while True:
        chunk = await part.read_chunk(1 << 16)
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > 64 << 20:
            raise web.HTTPRequestEntityTooLarge(64 << 20, len(data))
    (ROOT/'inputs').mkdir(parents=True, exist_ok=True)
    dest = ROOT/'inputs'/name
    # Names are shared across chats and queued jobs. Never replace an input.
    while True:
        try:
            with dest.open('xb') as stream:
                stream.write(data)
            break
        except FileExistsError:
            dest = ROOT/'inputs'/f'{Path(name).stem}-{uuid.uuid4().hex[:12]}{Path(name).suffix}'
    name = dest.name
    from PIL import Image
    try:
        with Image.open(dest) as img:
            width, height = img.size
    except Exception:
        dest.unlink(missing_ok=True)
        raise web.HTTPBadRequest(text='Файл не распознан как изображение (повреждён или переименован из другого формата)')
    return web.json_response({'name': name, 'width': width, 'height': height})

def _center_crop_image_file(src_path, dst_path):
    """Trim empty margins (transparent or uniform corner color) and center onto a clean square RGBA PNG."""
    import numpy as np
    from PIL import Image
    with Image.open(src_path) as raw:
        rgba = raw.convert('RGBA')
        arr = np.asarray(rgba)
    alpha = arr[..., 3]
    if int(alpha.min()) < 245:
        mask = alpha > 16
    else:
        # Opaque image: estimate uniform background from corners
        corners = np.array([arr[0, 0, :3], arr[0, -1, :3], arr[-1, 0, :3], arr[-1, -1, :3]], dtype=np.float32)
        bg = np.median(corners, axis=0)
        dist = np.abs(arr[..., :3].astype(np.float32) - bg).max(axis=2)
        mask = dist > 18
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        rgba.save(dst_path)
        return rgba.size
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cropped = rgba.crop((x0, y0, x1, y1))
    cw, ch = cropped.size
    side = max(cw, ch)
    pad = max(8, round(side * 0.06))
    canvas_side = side + pad * 2
    canvas = Image.new('RGBA', (canvas_side, canvas_side), (0, 0, 0, 0))
    canvas.paste(cropped, ((canvas_side - cw) // 2, (canvas_side - ch) // 2), cropped)
    canvas.save(dst_path)
    return canvas.size

async def handle_input_center(request):
    body = await request.json()
    raw_name = Path(str(body.get('image') or '')).name
    if not raw_name:
        raise web.HTTPBadRequest(text='Укажите файл изображения')
    src = ROOT / 'inputs' / raw_name
    if not src.is_file():
        raise web.HTTPNotFound(text='Файл не найден в inputs')
    stem = src.stem
    if stem.endswith('-centered'):
        stem = stem[:-9]
    dest = ROOT / 'inputs' / f'{stem}-centered.png'
    idx = 2
    while dest.exists():
        dest = ROOT / 'inputs' / f'{stem}-centered-{idx}.png'
        idx += 1
    try:
        w, h = await asyncio.to_thread(_center_crop_image_file, src, dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise web.HTTPBadRequest(text=f'Не удалось выровнять изображение: {exc}')
    return web.json_response({'name': dest.name, 'width': w, 'height': h})

async def submit_jobs_task(specs, end_source, params):
    """Фоновая постановка задач в ComfyUI: подготовка файлов и POST /prompt по одной.
    Очередь в UI видна мгновенно; отмена задачи, ещё не ушедшей в ComfyUI, просто пропускает её."""
    def fail_rest(first_i, message):
        for i in range(first_i, len(specs)):
            j = JOBS.get(specs[i]['job_id'])
            if j and j['status'] == 'running':
                j.update({'status': 'error', 'error': message, 'finished': time.time()})

    if not await ensure_comfy():
        fail_rest(0, 'ComfyUI не запускается — подробности в outputs/comfyui-server.err.log')
        return
    end_input_name = None
    if end_source is not None:
        end_input_name = end_source.name
        try:
            await asyncio.to_thread(shutil.copy2, end_source, ROOT/'runtime/ComfyUI/input'/end_input_name)
        except OSError as exc:
            fail_rest(0, f'Не удалось подготовить последний кадр: {exc}')
            return
    session = aiohttp.ClientSession()
    copied_sources = set()
    try:
        for i, spec in enumerate(specs):
            job = JOBS.get(spec['job_id'])
            if job is None:
                continue
            if job['status'] != 'running' or job.get('cancelling'):
                continue   # отменена, пока не ушла в ComfyUI
            try:
                source = Path(spec['source'])
                comfy_input = ROOT/'runtime/ComfyUI/input'/source.name
                if source not in copied_sources:
                    await asyncio.to_thread(shutil.copy2, source, comfy_input)
                    copied_sources.add(source)
                wf_args = [source.name, spec['prompt'], spec['seed'], spec['run_base'],
                           params['bg'], params['length'], params['fps'], params['loop'],
                           end_input_name, params['scale'], params['engine']]
                if params.get('model_spec') is not None or params.get('loras') or params.get('negative') or params.get('draft'):
                    wf_args.extend([params.get('model_spec'), params.get('loras'), params.get('negative')])
                    if params.get('draft'):
                        wf_args.append(True)
                graph = await asyncio.to_thread(build_workflow, *wf_args)
                run_dir = ROOT/'outputs'/spec['run_name']
                def _write(run_dir=run_dir, graph=graph, job=job):
                    run_dir.mkdir(parents=True, exist_ok=True)
                    save_run_metadata(run_dir, job)
                    (run_dir/'workflow-api.json').write_text(json.dumps(graph, indent=2), encoding='utf-8')
                await asyncio.to_thread(_write)
                client_id = uuid.uuid4().hex
                async with session.post(f'{COMFY_URL}/prompt', json={'prompt': graph, 'client_id': client_id}) as resp:
                    submitted = await resp.json()
                if submitted.get('node_errors'):
                    raise RuntimeError('Валидация не прошла: ' + json.dumps(submitted['node_errors'])[:500])
                job['prompt_id'] = submitted['prompt_id']
                if job['status'] != 'running' or job.get('cancelling'):
                    async with session.post(f'{COMFY_URL}/queue', json={'delete': [job['prompt_id']]}):
                        pass
                    continue
                asyncio.create_task(track_job(spec['job_id'], submitted['prompt_id'], spec['run_name'], client_id))
            except aiohttp.ClientConnectorError:
                fail_rest(i, 'ComfyUI не запущен — выполните .\\start-comfyui.ps1')
                return
            except Exception as exc:
                job.update({'status': 'error', 'error': str(exc), 'finished': time.time()})
    finally:
        await session.close()

async def handle_generate(request):
    body = await request.json()
    presets_raw = body.get('presets')
    if presets_raw is not None:
        # мультивыбор из UI: список анимаций, видео делаются по каждой выбранной
        if not isinstance(presets_raw, list) or not 1 <= len(presets_raw) <= 16:
            raise web.HTTPBadRequest(text='Анимации: список из 1–16 штук')
        presets = []
        for p in presets_raw:
            p = str(p or '').strip()
            if p and p not in presets:
                presets.append(p)
        if not presets:
            raise web.HTTPBadRequest(text='Анимации: пустой список')
    else:
        presets = [str(body.get('preset', 'walk') or 'walk')]   # одиночный выбор (кнопка ↻ на карточке)
    seed = int(body.get('seed', 19092026))
    bg = body.get('bg', 'green')
    custom_prompt = str(body.get('prompt') or '').strip()
    if custom_prompt and not 10 <= len(custom_prompt) <= 4000:
        raise web.HTTPBadRequest(text='Промпт: от 10 до 4000 символов')
    prompts_raw = body.get('prompts')
    if prompts_raw is not None:
        # число промптов не ограничено — реальный предел задаёт общий лимит задач (500)
        if not isinstance(prompts_raw, list) or not len(prompts_raw) >= 1:
            raise web.HTTPBadRequest(text='Промпты: непустой список')
        prompts = []       # тексты
        prompt_names = []  # названия для себя ('' если не задано)
        for p in prompts_raw:
            if isinstance(p, dict):
                name = str(p.get('name') or '').strip()[:60]
                t = str(p.get('text') or '').strip()
            else:
                name, t = '', str(p or '').strip()
            if not 10 <= len(t) <= 4000:
                raise web.HTTPBadRequest(text='Каждый промпт: от 10 до 4000 символов')
            prompt_names.append(name)
            prompts.append(t)
    else:
        prompts = [custom_prompt] if custom_prompt else []
        prompt_names = [''] * len(prompts)
    try:
        repeats = int(body.get('repeats', 1))
    except (TypeError, ValueError):
        raise web.HTTPBadRequest(text='Число генераций должно быть целым')
    if not 1 <= repeats <= 50:
        raise web.HTTPBadRequest(text='Число генераций: от 1 до 50')
    length = int(body.get('length', 97))
    fps = round(float(body.get('fps', 24)), 3)
    loop = bool(body.get('loop', False))
    try:
        scale = round(float(body.get('scale', 1)), 3)
    except (TypeError, ValueError):
        raise web.HTTPBadRequest(text='Масштаб должен быть числом')
    if not 0.2 <= scale <= 1.25:
        raise web.HTTPBadRequest(text='Масштаб от 20% до 125%')
    if (length - 1) % 4 or not 9 <= length <= 16384:
        raise web.HTTPBadRequest(text='Число кадров должно быть 4k+1 (49, 73, 97, 121)')
    if not 1 <= fps <= 120:
        raise web.HTTPBadRequest(text='fps от 1 до 60')
    project = body.get('project')
    chat = body.get('chat')
    if project or chat:
        if not find_chat(load_projects(), project, chat)[1]:
            raise web.HTTPBadRequest(text='Исходный чат не найден. Выберите существующий чат перед генерацией.')
    outdir = Path(body.get('outdir') or OUTPUTS)
    if not outdir.is_absolute():
        outdir = ROOT/outdir
    try:
        outdir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise web.HTTPBadRequest(text=f'Папка вывода недоступна: {exc}')
    if prompts and 'custom' not in presets:
        presets = ['custom']   # старый одиночный API: промпты перекрывали пресет
    for p in presets:
        if p == 'custom' and not prompts:
            raise web.HTTPBadRequest(text='Для «Своего описания» нужен хотя бы один промпт')
        if p != 'custom':
            if not re.match(r'^[a-zA-Z0-9_-]{1,40}$', p) or not (ROOT/'workflows/prompts'/f'{p}.txt').is_file():
                raise web.HTTPBadRequest(text=f'Неизвестный пресет {p}')
    if bg not in CHROMA:
        raise web.HTTPBadRequest(text=f'Неизвестный цвет фона {bg}')
    view = str(body.get('view') or 'auto').strip()
    if view not in VIEW_POSE:
        view = 'auto'
    stabilize = bool(body.get('stabilize', True))
    negative = str(body.get('negative') or '').strip()[:2000]
    draft = bool(body.get('draft', False))
    canvas_size = 320 if draft else 480
    # Пакет: images = список файлов из inputs (все изображения × все промпты × повторы),
    # одиночная генерация по-прежнему шлёт image
    images_raw = body.get('images')
    if images_raw is not None:
        if not isinstance(images_raw, list) or not 1 <= len(images_raw) <= 100:
            raise web.HTTPBadRequest(text='Изображения: список из 1–100 штук')
        names = []
        for n in images_raw:
            n = Path(str(n or '')).name
            if n and n not in names:
                names.append(n)
        if not names:
            raise web.HTTPBadRequest(text='Изображения: пустой список')
    else:
        names = [Path(body.get('image', '') or '').name]
    sources = []
    for n in names:
        source = ROOT/'inputs'/n
        if not source.is_file():
            raise web.HTTPBadRequest(text=f'inputs/{n} не найден')
        sources.append(source)
    units = sum(len(prompts) if p == 'custom' else 1 for p in presets)
    total_tasks = len(sources) * units * repeats
    if total_tasks > 500:
        raise web.HTTPBadRequest(text=f'Слишком много задач за один раз: {total_tasks} (максимум 500 — '
                                     f'{len(sources)} изобр. × {units} анимаций/промптов × {repeats})')
    end_name = Path(body.get('end_image') or '').name
    end_source = ROOT/'inputs'/end_name if end_name else None
    if end_source and not end_source.is_file():
        raise web.HTTPBadRequest(text=f'inputs/{end_name} не найден')
    engine = str(body.get('engine') or 'hunyuan').strip()
    model_spec = model_mgr.get_model(engine, ROOT)
    if not model_spec:
        raise web.HTTPBadRequest(text=f'Неизвестная модель {engine}')
    # Для встроенной hunyuan проверяем веса, если ComfyUI установлен (сохраняет совместимость изолированных тестов);
    # для всех остальных и пользовательских моделей проверяем всегда.
    need_weight_check = (engine != 'hunyuan') or (ROOT/'runtime/ComfyUI').is_dir()
    if need_weight_check and model_spec.get('missing'):
        missing = ', '.join(model_spec['missing'])
        raise web.HTTPBadRequest(text=f"Веса модели «{model_spec['name']}» не скачаны ({missing}). "
                                     'Нажмите «⬇ Скачать» рядом с выбором модели или откройте «📦 Модели».')
    req_loras = []
    for lr in (body.get('loras') or []):
        if isinstance(lr, dict) and lr.get('name'):
            try:
                lname = model_mgr.safe_filename(lr['name'])
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc))
            if not model_mgr.file_is_installed('loras', lname, ROOT):
                raise web.HTTPBadRequest(text=f'LoRA «{lname}» не скачана')
            req_loras.append({'name': lname, 'strength': float(lr.get('strength', 1.0))})
    engine_name = model_spec['name']
    # ComfyUI пишет файлы в outputs/{имя}-{seed} — run_name обязан совпадать с этим путём,
    # поэтому никаких суффиксов движка: engine виден в workflow-api.json и в карточке задачи.
    # Задачи = все анимации × все изображения × промпты («Своё описание») × повторы; seed каждой —
    # base+k (сквозной счётчик), чтобы run_name не пересекались; итог = len(sources) * units * repeats видео.
    # Задачи создаём сразу — очередь в UI видна мгновенно, а в ComfyUI их отправляет
    # фоновая submit_jobs_task: запрос не висит, кнопки и прелоадер свободны.
    preset_prompts = {}
    for p in presets:
        if p == 'custom':
            continue
        try:
            raw_pt = (ROOT/'workflows/prompts'/f'{p}.txt').read_text(encoding='utf-8')
        except OSError:
            raise web.HTTPBadRequest(text=f'Пресет {p} не найден')
        preset_prompts[p] = compose_prompt(raw_pt, bg=bg, view=view, stabilize=False, append_chroma=True)
    specs, job_ids = [], []
    now = time.time()
    k = 0
    batch_id = uuid.uuid4().hex[:12]
    for pr_idx, pr in enumerate(presets):
        pr_prompts = prompts if pr == 'custom' else []
        for img_idx, source in enumerate(sources):
            # Same image/preset/seed in two chats must never share output files.
            run_base = f'{source.stem}-{batch_id}-{pr}'
            for p_idx, text in enumerate(pr_prompts or [None]):
                p_name = prompt_names[p_idx] if text else ''
                # короткая метка для очереди: название промпта, а если не задано —
                # первые 2 слова текста (как на карточках результатов); полные промпты
                # в /api/jobs не отдаём — опрос идёт каждые 1,5 с
                p_label = ''
                if text:
                    lead = p_name.strip()
                    if not lead:
                        lead = ' '.join(re.sub(r'^[^0-9A-Za-zА-Яа-яЁё]+', '', text.strip()).split()[:2])
                        if lead:
                            lead = lead[0].upper() + lead[1:]
                    if len(lead) > 26:
                        lead = lead[:25].rstrip() + '…'
                    p_label = lead
                for r in range(repeats):
                    seed_i = seed + k
                    k += 1
                    run_name = f'{run_base}-{seed_i}'
                    job_id = uuid.uuid4().hex[:12]
                    specs.append({'job_id': job_id, 'source': str(source), 'run_base': run_base,
                                  'run_name': run_name, 'seed': seed_i,
                                  'prompt': compose_prompt(text, bg=bg, view=view, stabilize=stabilize, append_chroma=True) if text else preset_prompts[pr]})
                    JOBS[job_id] = {'id': job_id, 'status': 'running', 'node': None, 'error': None, 'progress': None,
                                    'run': run_name, 'mp4': None, 'suggestion': None, 'queue_pos': None,
                                    'image': source.name, 'seed': seed_i, 'preset': pr, 'outdir': str(outdir),
                                    'length': length, 'fps': fps, 'loop': loop, 'end': end_source.name if end_source else None,
                                    'scale': scale, 'engine': engine, 'engine_name': engine_name,
                                    'draft': draft, 'canvas_size': canvas_size,
                                    'bg': bg, 'view': view, 'stabilize': stabilize, 'negative': negative,
                                    'raw_prompt': text or '', 'project': project, 'chat': chat,
                                    'thumb': f'inputs/{source.name}', 'prompt_id': None,
                                    'image_i': img_idx + 1, 'image_n': len(sources),
                                    'preset_i': pr_idx + 1, 'preset_n': len(presets),
                                    'prompt_i': p_idx + 1 if text else 0, 'prompt_n': len(pr_prompts),
                                    'prompt_name': p_name, 'prompt_label': p_label,
                                    'repeat_i': r + 1, 'repeat_n': repeats,
                                    'started': now, 'finished': None, 'cancelling': False}
                    job_ids.append(job_id)
    asyncio.create_task(submit_jobs_task(
        specs, end_source,
        {'bg': bg, 'length': length, 'fps': fps, 'loop': loop, 'scale': scale, 'draft': draft,
         'engine': engine, 'model_spec': model_spec, 'loras': req_loras or None, 'negative': negative or None}))
    return web.json_response({'jobs': job_ids, 'count': len(job_ids)})

async def handle_jobs(request):
    jobs = sorted(JOBS.values(), key=lambda j: j['started'], reverse=True)
    out = []
    for j in jobs:
        if j.get('status') == 'running':
            item = dict(j)
            item['est_secs'] = estimate_job_secs(j.get('engine') or 'hunyuan', j.get('length') or 97, bool(j.get('draft')))
            out.append(item)
        else:
            out.append(j)
    return web.json_response(out)

async def handle_cancel(request):
    body = await request.json()
    if body.get('all'):
        running = [j for j in JOBS.values() if j['status'] == 'running']
        if not running:
            return web.json_response({'ok': False, 'reason': 'очередь пуста'})
        now = time.time()
        for job in running:
            job['cancelling'] = True
            job['status'] = 'cancelled'
            job['finished'] = now
        try:
            session = get_http_session()
            # прервать текущую и очистить очередь ComfyUI целиком:
            # все задачи этой сессии отменяются, других клиентов у сервера нет
            async with session.post(f'{COMFY_URL}/interrupt'):
                pass
            async with session.post(f'{COMFY_URL}/queue', json={'clear': True}):
                pass
        except aiohttp.ClientError:
            pass
        return web.json_response({'ok': True, 'count': len(running)})
    job = JOBS.get(body.get('job', ''))
    if not job:
        raise web.HTTPNotFound(text='Нет такой задачи')
    if job['status'] != 'running':
        return web.json_response({'ok': False, 'reason': 'уже завершена'})
    job['cancelling'] = True
    job['status'] = 'cancelled'
    job['finished'] = time.time()
    if not job.get('prompt_id'):
        return web.json_response({'ok': True})   # ещё не ушла в ComfyUI — фоновая отправка просто пропустит её
    try:
        session = get_http_session()
        if job.get('queue_pos'):
            async with session.post(f'{COMFY_URL}/queue', json={'delete': [job['prompt_id']]}):
                pass
        else:
            async with session.post(f'{COMFY_URL}/interrupt'):
                pass
    except aiohttp.ClientError:
        pass
    return web.json_response({'ok': True})

async def handle_clear(request):
    for key in [k for k, v in JOBS.items() if v['status'] in ('done', 'error', 'cancelled')]:
        del JOBS[key]
    return web.json_response({'ok': True})

def shutdown_grace():
    """Пауза после опустения очереди до выключения (сек); ANIMATOR_SHUTDOWN_GRACE — для тестов."""
    try:
        return max(1, int(os.environ.get('ANIMATOR_SHUTDOWN_GRACE') or 60))
    except ValueError:
        return 60

async def power_off():
    """Выключить ПК. ANIMATOR_SHUTDOWN_DRY=1 — только отметка в outputs/shutdown.log, без выключения (тесты)."""
    dry = bool(os.environ.get('ANIMATOR_SHUTDOWN_DRY'))
    try:
        with (ROOT/'outputs/shutdown.log').open('a', encoding='utf-8') as log:
            log.write(time.strftime('%Y-%m-%d %H:%M:%S') + (' [DRY, тест — выключения не было]' if dry else '') + ' очередь генераций завершена\n')
    except OSError:
        pass
    if dry:
        return
    args = (['shutdown', '/s', '/t', '30', '/c', 'Animator: очередь генераций завершена'] if os.name == 'nt'
            else ['shutdown', '-h', 'now'])
    try:
        await asyncio.create_subprocess_exec(*args,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    except Exception as exc:
        print('Выключение не удалось:', exc, flush=True)

async def shutdown_watcher():
    """Взведён флаг → ждать опустения очереди → отсчёт (сбрасывается новой задачей) → выключить ПК."""
    while True:
        await asyncio.sleep(1)
        if not SHUTDOWN['armed'] or SHUTDOWN['fired']:
            SHUTDOWN['at'] = None
            continue
        if any(j['status'] == 'running' for j in JOBS.values()):
            SHUTDOWN['at'] = None
            continue
        if SHUTDOWN['at'] is None:
            SHUTDOWN['at'] = time.time() + shutdown_grace()
        elif time.time() >= SHUTDOWN['at']:
            SHUTDOWN['fired'] = True
            await power_off()

def shutdown_state():
    return {'armed': SHUTDOWN['armed'], 'at': SHUTDOWN['at'], 'fired': SHUTDOWN['fired'],
            'grace': shutdown_grace(), 'dry': bool(os.environ.get('ANIMATOR_SHUTDOWN_DRY')),
            'running': sum(1 for j in JOBS.values() if j['status'] == 'running')}

async def handle_shutdown(request):
    if request.method == 'POST':
        body = await request.json()
        SHUTDOWN.update({'armed': bool(body.get('enabled')), 'at': None, 'fired': False})
    return web.json_response(shutdown_state())

TRASH_RETENTION_DAYS = 7

def _dir_size_bytes(path):
    total = 0
    try:
        for root_dir, _, files in os.walk(path):
            for fname in files:
                try:
                    total += (Path(root_dir) / fname).stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total

def _dir_size_cached(path, known_size=None):
    if isinstance(known_size, int) and known_size > 0:
        return known_size
    p = Path(path)
    try:
        key = str(p.resolve())
        mtime = p.stat().st_mtime_ns
    except OSError:
        return 0
    cached = RUN_SIZE_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    sz = _dir_size_bytes(p)
    RUN_SIZE_CACHE[key] = (mtime, sz)
    if len(RUN_SIZE_CACHE) > 4000:
        RUN_SIZE_CACHE.clear()
    return sz

def trash_root():
    return OUTPUTS / '.trash'

def purge_expired_trash():
    tr = trash_root()
    if not tr.is_dir():
        return 0
    cutoff = time.time() - TRASH_RETENTION_DAYS * 86400
    removed = 0
    for item in list(tr.iterdir()):
        if not item.is_dir():
            continue
        meta_path = item / '.trash-meta.json'
        deleted_at = 0
        try:
            if meta_path.is_file():
                deleted_at = float(json.loads(meta_path.read_text(encoding='utf-8')).get('deleted_at') or 0)
            else:
                deleted_at = item.stat().st_mtime
        except Exception:
            deleted_at = 0
        if deleted_at and deleted_at < cutoff:
            try:
                shutil.rmtree(item)
                removed += 1
            except OSError:
                pass
    return removed

def delete_runs(names, permanent=False):
    """Move run directories to .trash (or delete permanently), updating registry/jobs; busy runs are skipped."""
    deleted, skipped, trash_ids = [], [], []
    busy = {j['run'] for j in JOBS.values() if j['status'] == 'running'}
    entries = load_registry()
    entries_by_name = {e['name']: e for e in entries}
    tr = trash_root()
    for name in dict.fromkeys(names):
        target = run_dir_of(name) if safe_name(name) else None
        if name in busy or target is None:
            skipped.append(name)
            continue
        target_path = Path(target).resolve()
        if permanent:
            try:
                shutil.rmtree(target_path)
            except OSError:
                skipped.append(name)
                continue
        else:
            try:
                tr.mkdir(parents=True, exist_ok=True)
                tid = f'{int(time.time())}-{uuid.uuid4().hex[:6]}-{name}'
                dest = tr / tid
                entry_meta = entries_by_name.get(name) or run_metadata(target_path)
                size_bytes = _dir_size_cached(target_path, entry_meta.get('size_bytes'))
                shutil.move(str(target_path), str(dest))
                atomic_json(dest / '.trash-meta.json', {
                    'id': tid,
                    'name': name,
                    'original_dir': str(target_path),
                    'deleted_at': time.time(),
                    'size_bytes': size_bytes,
                    'project': entry_meta.get('project'),
                    'chat': entry_meta.get('chat'),
                    'fav': bool(entry_meta.get('fav')),
                    'prompt_name': entry_meta.get('prompt_name') or '',
                    'note': entry_meta.get('note') or '',
                    'tags': entry_meta.get('tags') or [],
                })
                trash_ids.append(tid)
            except OSError:
                skipped.append(name)
                continue
        deleted.append(name)
        RUN_INFO_CACHE.pop(str(target_path), None)
        RUN_SIZE_CACHE.pop(str(target_path), None)
        entries = [e for e in entries if e['name'] != name]
        for key in [k for k, v in JOBS.items() if v.get('run') == name and v['status'] != 'running']:
            del JOBS[key]
    save_registry(entries)
    return deleted, skipped, trash_ids

async def handle_run_delete(request):
    body = await request.json()
    name = str(body.get('run') or '')
    permanent = bool(body.get('permanent'))
    busy = {j['run'] for j in JOBS.values() if j['status'] == 'running'}
    if name in busy:
        raise web.HTTPBadRequest(text='Прогон сейчас генерируется — отмените его или дождитесь окончания')
    deleted, _, trash_ids = await asyncio.to_thread(delete_runs, [name], permanent)
    if not deleted:
        raise web.HTTPNotFound(text='Прогон не найден')
    return web.json_response({'ok': True, 'deleted': [name], 'trash_id': trash_ids[0] if trash_ids else None})

async def handle_chat_clear(request):
    body = await request.json()
    keep_fav = bool(body.get('keep_fav'))
    permanent = bool(body.get('permanent'))
    if body.get('unassigned'):
        # прогоны вне любых проектов/чатов — их проект или чат удалён (или создан до проектов);
        # идём по list_runs(), а не по одному реестру: старые прогоны находятся сканом outputs
        data = load_projects()
        known = {(p['id'], c['id']) for p in data['projects'] for c in p.get('chats', [])}
        unassigned = await asyncio.to_thread(
            lambda: [r for r in list_runs()
                     if (r.get('project'), r.get('chat')) not in known
                     and not (keep_fav and r.get('fav'))])
        names = [r['name'] for r in unassigned]
    else:
        project, chat = body.get('project'), body.get('chat')
        if not project or not chat:
            raise web.HTTPBadRequest(text='Нужны project и chat')
        names = [e['name'] for e in load_registry()
                 if e.get('project') == project and e.get('chat') == chat
                 and not (keep_fav and e.get('fav'))]
    deleted, skipped, trash_ids = await asyncio.to_thread(delete_runs, names, permanent)
    return web.json_response({'ok': True, 'deleted': deleted, 'skipped': skipped, 'trash_ids': trash_ids})

def _list_trash_sync():
    purge_expired_trash()
    tr = trash_root()
    if not tr.is_dir():
        return []
    items = []
    now = time.time()
    for d in tr.iterdir():
        if not d.is_dir():
            continue
        meta = {}
        mp = d / '.trash-meta.json'
        try:
            if mp.is_file():
                meta = json.loads(mp.read_text(encoding='utf-8'))
        except Exception:
            meta = {}
        deleted_at = float(meta.get('deleted_at') or d.stat().st_mtime)
        rem_days = max(0, math.ceil((deleted_at + TRASH_RETENTION_DAYS * 86400 - now) / 86400))
        size_b = int(meta.get('size_bytes') or 0)
        if not size_b:
            size_b = _dir_size_bytes(d)
        ref = d / 'reference_00001_.png'
        items.append({
            'id': d.name,
            'name': meta.get('name') or d.name,
            'deleted_at': time.strftime('%Y-%m-%d %H:%M', time.localtime(deleted_at)),
            'deleted_ts': deleted_at,
            'expires_in_days': rem_days,
            'size_bytes': size_b,
            'project': meta.get('project'),
            'chat': meta.get('chat'),
            'thumb': str(ref.resolve()) if ref.is_file() else '',
        })
    items.sort(key=lambda x: x['deleted_ts'], reverse=True)
    return items

async def handle_trash_list(request):
    items = await asyncio.to_thread(_list_trash_sync)
    total = sum(i['size_bytes'] for i in items)
    return web.json_response({'items': items, 'count': len(items), 'total_bytes': total, 'retention_days': TRASH_RETENTION_DAYS})

def _restore_trash_sync(tid):
    if not safe_name(tid):
        return None, 'Плохой ID корзины'
    src = trash_root() / tid
    if not src.is_dir():
        return None, 'Запись в корзине не найдена'
    mp = src / '.trash-meta.json'
    meta = {}
    try:
        if mp.is_file():
            meta = json.loads(mp.read_text(encoding='utf-8'))
    except Exception:
        pass
    name = meta.get('name') or tid
    orig = Path(meta['original_dir']) if meta.get('original_dir') else (OUTPUTS / name)
    orig.parent.mkdir(parents=True, exist_ok=True)
    dest = orig
    if dest.exists():
        dest = orig.parent / f'{orig.name}-restored-{uuid.uuid4().hex[:4]}'
        name = dest.name
    if mp.is_file():
        mp.unlink(missing_ok=True)
    shutil.move(str(src), str(dest))
    registry_add(name, dest, meta.get('project'), meta.get('chat'),
                 prompt_name=meta.get('prompt_name') or '',
                 fav=bool(meta.get('fav')),
                 note=meta.get('note') or '',
                 tags=meta.get('tags') or [])
    RUN_INFO_CACHE.pop(str(dest.resolve()), None)
    return name, None

async def handle_trash_restore(request):
    body = await request.json()
    tid = str(body.get('id') or '').strip()
    name, err = await asyncio.to_thread(_restore_trash_sync, tid)
    if err:
        raise web.HTTPBadRequest(text=err)
    return web.json_response({'ok': True, 'name': name})

def _empty_trash_sync(tid=None):
    tr = trash_root()
    if not tr.is_dir():
        return 0, 0
    freed, cnt = 0, 0
    targets = [tr / tid] if (tid and safe_name(tid)) else [d for d in tr.iterdir() if d.is_dir()]
    for d in targets:
        if not d.is_dir():
            continue
        freed += _dir_size_bytes(d)
        try:
            shutil.rmtree(d)
            cnt += 1
        except OSError:
            pass
    return cnt, freed

async def handle_trash_empty(request):
    body = await request.json()
    tid = str(body.get('id') or '').strip() or None
    cnt, freed = await asyncio.to_thread(_empty_trash_sync, tid)
    return web.json_response({'ok': True, 'deleted': cnt, 'freed_bytes': freed})

def _storage_stats_sync(project=None):
    runs = list_runs()
    if project:
        runs = [r for r in runs if r.get('project') == project]
    total_b, drafts_b, fav_b = 0, 0, 0
    drafts_cnt, fav_cnt = 0, 0
    for r in runs:
        sz = _dir_size_cached(r['dir'], r.get('size_bytes'))
        total_b += sz
        if r.get('fav'):
            fav_b += sz
            fav_cnt += 1
        else:
            drafts_b += sz
            drafts_cnt += 1
    trash_items = _list_trash_sync()
    trash_b = sum(i['size_bytes'] for i in trash_items)
    disk_free = 0
    try:
        disk_free = shutil.disk_usage(OUTPUTS if OUTPUTS.exists() else ROOT).free
    except OSError:
        pass
    return {
        'total_bytes': total_b, 'total_count': len(runs),
        'drafts_bytes': drafts_b, 'drafts_count': drafts_cnt,
        'fav_bytes': fav_b, 'fav_count': fav_cnt,
        'trash_bytes': trash_b, 'trash_count': len(trash_items),
        'disk_free_bytes': disk_free,
    }

async def handle_storage_stats(request):
    project = (request.query.get('project') or '').strip() or None
    stats = await asyncio.to_thread(_storage_stats_sync, project)
    return web.json_response(stats)

async def handle_cleanup_drafts(request):
    body = await request.json()
    project = (body.get('project') or '').strip() or None
    permanent = bool(body.get('permanent'))
    def _collect_and_delete():
        runs = list_runs()
        targets = [r for r in runs if not r.get('fav') and (not project or r.get('project') == project)]
        freed = sum(_dir_size_cached(r['dir'], r.get('size_bytes')) for r in targets)
        deleted, skipped, trash_ids = delete_runs([r['name'] for r in targets], permanent=permanent)
        return deleted, skipped, freed, trash_ids
    deleted, skipped, freed, trash_ids = await asyncio.to_thread(_collect_and_delete)
    return web.json_response({'ok': True, 'deleted_count': len(deleted), 'skipped_count': len(skipped),
                              'freed_bytes': freed, 'trash_ids': trash_ids})

async def handle_run_meta(request):
    """Сохранить заметку и теги к прогону (в .ui-run.json и реестр)."""
    body = await request.json()
    name = str(body.get('run') or '').strip()
    if not safe_name(name):
        raise web.HTTPBadRequest(text='Плохое имя прогона')
    target = run_dir_of(name)
    if target is None:
        raise web.HTTPNotFound(text='Прогон не найден')
    note = str(body.get('note') or '').strip()[:300]
    raw_tags = body.get('tags')
    tags = []
    if isinstance(raw_tags, list):
        for t in raw_tags:
            s = str(t or '').strip()[:28]
            if s and s not in tags:
                tags.append(s)
        tags = tags[:10]
    entries = load_registry()
    resolved = Path(target).resolve()
    entry = next((e for e in entries if e['name'] == name and Path(e['dir']).resolve() == resolved), None)
    if entry is None:
        entry = {'name': name, 'dir': str(resolved), 'project': None, 'chat': None}
        entries.insert(0, entry)
    entry['note'] = note
    entry['tags'] = tags
    save_run_metadata(target, entry)
    save_registry(entries)
    RUN_INFO_CACHE.pop(str(resolved), None)
    return web.json_response({'ok': True, 'note': note, 'tags': tags})

async def handle_run_move(request):
    """⋯ → «Переместить в чат»: смена принадлежности прогона (файлы остаются на месте)."""
    body = await request.json()
    name = str(body.get('run') or '')
    project, chat = body.get('project'), body.get('chat')
    if not safe_name(name):
        raise web.HTTPBadRequest(text='Плохое имя прогона')
    data = load_projects()
    if not any(p['id'] == project and any(c['id'] == chat for c in p.get('chats', []))
               for p in data['projects']):
        raise web.HTTPBadRequest(text='Проект или чат не найден')
    entries = load_registry()
    entry = next((e for e in entries if e['name'] == name), None)
    if entry is None:
        target = run_dir_of(name)   # прогон нашли сканом — создаём запись, как это делает ♥
        if target is None:
            raise web.HTTPNotFound(text='Прогон не найден')
        entry = {'name': name, 'dir': str(Path(target).resolve())}
        entries.insert(0, entry)
    entry['project'] = project
    entry['chat'] = chat
    save_run_metadata(entry['dir'], entry)
    save_registry(entries)
    for job in JOBS.values():
        if job.get('run') == name:
            job.update(project=project, chat=chat)
    return web.json_response({'ok': True})

async def handle_fav(request):
    """♥ на карточке: отметить/снять избранное прогона (живёт в записи реестра)."""
    body = await request.json()
    name = str(body.get('run') or '')
    if not safe_name(name):
        raise web.HTTPBadRequest(text='Плохое имя прогона')
    target = run_dir_of(name)
    if target is None:
        raise web.HTTPNotFound(text='Прогон не найден')
    fav = bool(body.get('fav'))
    entries = load_registry()
    resolved = Path(target).resolve()
    entry = next((e for e in entries if e['name'] == name and Path(e['dir']).resolve() == resolved), None)
    if entry is None:  # прогон нашли сканом outputs — создаём запись, чтобы избранное пережило рестарт
        entry = {'name': name, 'dir': str(resolved), 'project': None, 'chat': None}
        entries.insert(0, entry)
    entry['fav'] = fav
    save_run_metadata(target, entry)
    save_registry(entries)
    return web.json_response({'ok': True, 'fav': fav})

async def _stop_comfy_process():
    global COMFY_PROCESS
    if COMFY_PROCESS is not None and COMFY_PROCESS.returncode is None:
        try:
            COMFY_PROCESS.terminate()
        except OSError:
            pass
        COMFY_PROCESS = None
    if os.name == 'nt':
        try:
            proc = await asyncio.create_subprocess_exec(
                'powershell.exe', '-NoProfile', '-Command',
                "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
                "Where-Object {$_.CommandLine -like '*runtime*ComfyUI*main.py*'} | "
                "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }",
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW)
            await asyncio.wait_for(proc.wait(), timeout=10)
        except Exception:
            pass
    SERVER_STATS_CACHE['expires'] = 0.0

async def handle_comfy_status(request):
    inst = comfy_installed()
    try:
        session = get_http_session()
        async with session.get(f'{COMFY_URL}/system_stats', timeout=aiohttp.ClientTimeout(total=3)) as resp:
            data = await resp.json()
        return web.json_response({'ok': True, 'installed': True, 'starting': False,
                                  'version': data.get('system', {}).get('comfyui_version')})
    except Exception:
        return web.json_response({'ok': False, 'installed': inst, 'starting': bool(COMFY_STARTING)})

async def handle_comfy_start(request):
    """Запустить ComfyUI прямо из веб-интерфейса."""
    if not comfy_installed():
        raise web.HTTPBadRequest(text='ComfyUI ещё не установлен — нажмите «Установить ComfyUI»')
    ok = await ensure_comfy(wait_seconds=120)
    SERVER_STATS_CACHE['expires'] = 0.0
    if not ok:
        tail = comfy_log_tail()
        raise web.HTTPBadRequest(text='ComfyUI не поднялся — см. outputs/comfyui-server.err.log' + (f'\n{tail}' if tail else ''))
    return web.json_response({'ok': True})

async def handle_comfy_stop(request):
    """Остановить ComfyUI из веб-интерфейса."""
    await _stop_comfy_process()
    return web.json_response({'ok': True})

async def handle_comfy_restart(request):
    """Перезапустить ComfyUI (например после установки нового custom node или моделей)."""
    if not comfy_installed():
        raise web.HTTPBadRequest(text='ComfyUI ещё не установлен')
    await _stop_comfy_process()
    await asyncio.sleep(1)
    ok = await ensure_comfy(wait_seconds=120)
    SERVER_STATS_CACHE['expires'] = 0.0
    if not ok:
        raise web.HTTPBadRequest(text='ComfyUI не поднялся после перезапуска — см. outputs/comfyui-server.err.log')
    return web.json_response({'ok': True})

async def handle_runs(request):
    # скан папок — тяжёлый синхронный IO: в потоке, чтобы не морозить event loop
    # (иначе встают все запросы, включая постановку задач в очередь)
    return web.json_response(await asyncio.to_thread(list_runs))

async def handle_loop(request):
    run = request.query.get('run', '')
    files = frame_files(run)
    if not files:
        raise web.HTTPNotFound(text='Прогон не найден')
    result = await asyncio.to_thread(suggest_loop, files)
    if result is None:
        raise web.HTTPBadRequest(text='Цикл не найден: клип слишком короткий для полного периода')
    start, period = result['start'], result['period']
    d = files[0].parent
    return web.json_response({**result,
        'run': run, 'frames': len(files),
        'seam_a': f'{d}\\{files[start].name}',
        'seam_b': f'{d}\\{files[start+period].name}'})

async def handle_export(request):
    body = await request.json()
    run = body.get('run', '')
    name = body.get('name', '')
    if not safe_name(name) or '..' in name:
        raise web.HTTPBadRequest(text='Имя экспорта без / \\ : и ведущей точки')
    files = frame_files(run)
    if not files:
        raise web.HTTPNotFound(text='Прогон не найден')
    out = ROOT/'outputs'/name
    if out.exists():
        raise web.HTTPBadRequest(text=f'outputs/{name} уже существует — выберите другое имя')
    chroma_tol = float(body.get('chroma_tol', 0.08))
    trim = bool(body.get('trim', False))
    cell_size = int(body.get('cell_size') or 0)
    atlas_format = str(body.get('atlas_format') or 'standard')
    if atlas_format not in ('standard', 'phaser', 'unity'):
        atlas_format = 'standard'
    try:
        meta = await asyncio.to_thread(
            export, files, int(body['start']), int(body['end']),
            int(body.get('stride', 2)), 24.0, out, body.get('bg', 'green'),
            chroma_tol, trim, cell_size, atlas_format,
        )
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc))
    return web.json_response({**meta, 'run': run, 'dir': f'outputs/{name}',
                              'preview': f'outputs/{name}/walk-preview.webp',
                              'atlas': f'outputs/{name}/walk-atlas.png',
                              'atlas_json': f'outputs/{name}/walk-atlas.json' if atlas_format != 'standard' else None,
                              'loopmp4': f'outputs/{name}/walk-loop.mp4'})

async def _raise_dialog():
    """Activate the folder dialog window(s) by title, retrying briefly."""
    ps = ("$w = New-Object -ComObject WScript.Shell; " +
          "foreach ($t in @('Обзор папок','Browse For Folder','Папка для генераций анимаций')) { " +
          "for ($i = 0; $i -lt 12; $i++) { if ($w.AppActivate($t)) { exit }; Start-Sleep -Milliseconds 250 } }")
    try:
        proc = await asyncio.create_subprocess_exec(
            'powershell', '-NoProfile', '-Command', ps,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        await asyncio.wait_for(proc.communicate(), timeout=8)
    except Exception:
        pass

async def handle_pick_folder(request):
    """Native Windows folder picker via a short-lived PowerShell dialog process."""
    ps = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
          "Add-Type -AssemblyName System.Windows.Forms;"
          "$owner = New-Object System.Windows.Forms.Form; $owner.TopMost = $true;"
          "$f = New-Object System.Windows.Forms.FolderBrowserDialog;"
          "$f.Description = 'Папка для генераций анимаций';"
          "if ($f.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $f.SelectedPath }")
    try:
        proc = await asyncio.create_subprocess_exec(
            'powershell', '-NoProfile', '-STA', '-Command', ps,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        # Bring the dialog window to the foreground shortly after it appears.
        asyncio.create_task(_raise_dialog())
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=180)
    except Exception as exc:
        raise web.HTTPBadRequest(text=f'Диалог не удалось открыть: {exc}')
    path = out.decode('utf-8', errors='replace').strip()
    return web.json_response({'path': path or None})

async def handle_open(request):
    body = await request.json()
    target = resolve_under(body.get('path', ''))
    if not target.exists():
        raise web.HTTPNotFound(text='Путь не найден')
    folder = target if target.is_dir() else target.parent
    try:
        os.startfile(str(folder))  # ShellExecute: opens Explorer on the user's desktop
    except OSError as exc:
        raise web.HTTPBadRequest(text=f'Не удалось открыть папку: {exc}')
    return web.json_response({'opened': str(folder)})

async def handle_file(request):
    target = resolve_under(request.query.get('p', ''))
    if not target.is_file():
        raise web.HTTPNotFound(text='Файл не найден')
    ext = target.suffix.lower()
    headers = {'Content-Type': CONTENT_TYPES.get(ext, 'application/octet-stream')}
    if ext in ('.png', '.jpg', '.jpeg', '.webp', '.mp4'):
        headers['Cache-Control'] = 'private, max-age=3600'
    if request.query.get('dl'):
        headers['Content-Disposition'] = f'attachment; filename="{target.name}"'
    return web.FileResponse(target, headers=headers)

async def on_startup(app):
    (ROOT/'inputs').mkdir(parents=True, exist_ok=True)
    asyncio.create_task(asyncio.to_thread(purge_expired_trash))
    asyncio.create_task(shutdown_watcher())
    asyncio.create_task(ensure_comfy())
    await asyncio.sleep(0.5)
    webbrowser.open(f'http://127.0.0.1:{PORT}')

PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Animator Studio · PNG → Игровые анимации</title>
<style>
:root { color-scheme: dark;
  --bg:#0d1117; --panel:#131a26; --panel2:#182131; --border:#232d3f; --input:#1a2230;
  --accent:#3b82f6; --accent2:#2f6fe0; --danger:#e5484d; --ok:#2f9e6e; --warn:#f59e0b;
  --text:#f0f4f8; --muted:#8b95a5; --shadow:0 8px 24px rgba(0,0,0,.35); }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text);
  font-family: Inter, 'SF Pro Display', 'SF Pro Text', 'Segoe UI', system-ui, sans-serif; font-size:14px; }
.wrap { flex:1; min-width:0; }
.shell { display:flex; gap:18px; width:100%; padding:16px 20px 48px; align-items:flex-start; }
.ic-svg { display:inline-block; vertical-align:-0.18em; flex:none; stroke:currentColor; fill:none;
  stroke-width:1.95; stroke-linecap:round; stroke-linejoin:round; }
.ic-svg.fill { fill:currentColor; }
.cdot { display:inline-block; width:10px; height:10px; border-radius:50%; flex:none; vertical-align:-1px; }
.cdot.green { background:#22c55e; box-shadow:0 0 0 2px rgba(34,197,94,.25); }
.cdot.blue { background:#3b82f6; box-shadow:0 0 0 2px rgba(59,130,246,.25); }
.cdot.magenta { background:#d946ef; box-shadow:0 0 0 2px rgba(217,70,239,.25); }
.btn-ic { display:inline-flex; align-items:center; justify-content:center; gap:6px; }
.side { width:292px; flex:none; display:flex; flex-direction:column; overflow:hidden;
  height:calc(100vh - 32px); position:sticky; top:16px;
  border-radius:16px; border:1px solid #223047; padding:0 14px;
  background:linear-gradient(180deg, #121B29 0%, #0F1622 35%, #0D141F 100%);
  box-shadow:0 12px 36px rgba(0,0,0,.22), inset 0 1px 0 rgba(255,255,255,.03); }
.side-collapse { width:34px; height:34px; border-radius:10px; border:1px solid #32405A; cursor:pointer;
  display:flex; align-items:center; justify-content:center; color:#F3F6FC;
  background:linear-gradient(180deg, #26344C 0%, #182338 100%); transition:filter 140ms ease, transform 100ms ease; }
.side-collapse:hover { filter:brightness(1.15); }
.side-collapse:active { transform:scale(.97); }
.side-collapse svg { transition:transform 160ms ease; }
.side-tools { display:flex; gap:6px; align-items:center; flex:none; }
.side.collapsed { width:60px; padding:12px 10px; }
.side.collapsed .side-head { justify-content:center; min-height:0; }
.side.collapsed .side-title, .side.collapsed .side-tools .addbtn,
.side.collapsed .side-tools .projsec-toggle,
.side.collapsed .psearch, .side.collapsed .plist, .side.collapsed .archrow,
.side.collapsed .sdiv, .side.collapsed .side-head2, .side.collapsed .clist,
.side.collapsed .side-foot { display:none; }
.side.collapsed .side-collapse { width:100%; }
.side.collapsed .side-collapse svg { transform:rotate(180deg); }
.side.projs-off .psearch, .side.projs-off .plist, .side.projs-off .archrow { display:none; }
.side .projsec-toggle svg { transition:transform 160ms ease; }
.side.projs-off .projsec-toggle svg { transform:rotate(-90deg); }
@media (max-width: 1280px) { .side { width:256px; } }
@media (max-width: 1180px) { .top { flex-direction:column; } .preview { width:100% !important; } }
.side-head { display:flex; align-items:center; justify-content:space-between; min-height:50px; flex:none; padding-top:4px; }
.side-title { font-size:17px; font-weight:700; color:#F3F6FC; letter-spacing:-.01em; }
.addbtn { width:34px; height:34px; border-radius:10px; border:none; cursor:pointer;
  display:flex; align-items:center; justify-content:center; color:#fff;
  background:linear-gradient(180deg, #4B91FF 0%, #1767ED 100%); transition:transform 100ms ease, filter 140ms ease; }
.addbtn:hover { filter:brightness(1.08); }
.addbtn:active { transform:scale(.97); }
.addbtn:focus-visible, .addbtn2:focus-visible { outline:2px solid #4A91FF; outline-offset:2px; }
.psearch { display:flex; align-items:center; gap:8px; height:36px; border-radius:10px;
  background:#182131; border:1px solid #2b3850; margin:6px 0 10px; padding:0 10px; flex:none;
  transition:border-color 140ms ease, box-shadow 140ms ease; }
.psearch:focus-within { border-color:#397FEA; box-shadow:0 0 0 3px rgba(47,128,255,.12); }
.psearch svg { flex:none; color:#8192B4; }
.psearch input { flex:1; background:none; border:none; outline:none; color:#F3F6FC;
  font:inherit; font-size:13.5px; padding:0; }
.psearch input::placeholder { color:#8192B4; font-size:13.5px; }
.plist { overflow-y:auto; max-height:42%; flex:none; padding:2px 0 4px; }
.pitem2 { display:flex; align-items:center; gap:10px; padding:8px 10px; border-radius:11px; cursor:pointer;
  min-height:52px; border:1px solid transparent; transition:background-color 140ms ease, border-color 140ms ease; }
.pitem2:hover { background:rgba(255,255,255,.03); }
.pitem2.sel { background:linear-gradient(90deg, #142747 0%, #1B3764 100%);
  border-color:#2F80FF; box-shadow:inset 0 0 18px rgba(47,128,255,.08); }
.pico { width:36px; height:36px; border-radius:10px; flex:none; display:flex; align-items:center;
  justify-content:center; color:#dbeafe; }
.pmid { flex:1; min-width:0; }
.pname { display:block; font-size:14px; font-weight:600; color:#F3F6FC; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.pcount { display:block; font-size:12px; font-weight:400; color:#91A1C1; margin-top:2px; }
.pdots { width:28px; height:28px; flex:none; border:none; background:none; color:#91A1C1; cursor:pointer;
  display:flex; align-items:center; justify-content:center; border-radius:8px; position:relative; }
.pdots:hover { background:rgba(255,255,255,.06); color:#F3F6FC; }
.archrow { display:flex; align-items:center; gap:10px; min-height:40px; padding:6px 10px;
  border-radius:10px; cursor:pointer; color:#91A1C1; border:1px solid transparent; transition:background-color 140ms ease, border-color 140ms ease; }
.archrow:hover { background:rgba(255,255,255,.03); }
.archrow.active { background:#16233c; border-color:#2F80FF; color:#F3F6FC; }
.archico { width:30px; height:30px; border-radius:8px; flex:none; background:rgba(255,255,255,.04);
  display:flex; align-items:center; justify-content:center; color:#8192B4; }
.archrow .atext { flex:1; font-size:13.5px; color:inherit; }
.archcnt { font-size:11.5px; padding:1px 7px; border-radius:999px; background:rgba(255,255,255,.07); color:#91A1C1; }
.sdiv { height:1px; background:#253147; margin:8px 0 10px; flex:none; }
.side-head2 { display:flex; align-items:center; justify-content:space-between; min-height:38px; flex:none; margin-bottom:6px; }
.side-title2 { font-size:15px; font-weight:700; color:#F3F6FC; letter-spacing:-.01em; }
.addbtn2 { width:32px; height:32px; border-radius:9px; border:1px solid #32405A; cursor:pointer;
  display:flex; align-items:center; justify-content:center; color:#F3F6FC;
  background:linear-gradient(180deg, #26344C 0%, #182338 100%); transition:filter 140ms ease, transform 100ms ease; }
.addbtn2:hover:not(:disabled) { filter:brightness(1.15); }
.addbtn2:active:not(:disabled) { transform:scale(.97); }
.addbtn2:disabled { opacity:.4; cursor:default; }
.clist { flex:1; min-height:0; overflow-y:auto; padding:2px 0 6px; }
.citem2 { display:flex; align-items:center; gap:10px; padding:8px 10px; border-radius:10px; cursor:pointer;
  min-height:50px; border:1px solid transparent; border-bottom:1px solid rgba(120,145,185,.07);
  transition:background-color 140ms ease, border-color 140ms ease; }
.citem2:hover { background:rgba(255,255,255,.03); }
.citem2.sel { background:linear-gradient(90deg, #142747 0%, #1B3764 100%);
  border-color:#2F80FF; border-bottom-color:#2F80FF; box-shadow:inset 0 0 18px rgba(47,128,255,.08); }
.cico { width:32px; height:32px; border-radius:9px; flex:none; display:flex; align-items:center;
  justify-content:center; color:#91A1C1; background:rgba(255,255,255,.03); }
.citem2.sel .cico { background:#0E1E38; color:#CFE0FF; }
.cmid { flex:1; min-width:0; }
.cname2 { display:block; font-size:13.5px; font-weight:600; color:#F3F6FC; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.cprev { display:block; font-size:12px; color:#91A1C1; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ctime { font-size:11.5px; color:#91A1C1; flex:none; font-variant-numeric:tabular-nums; align-self:flex-start; margin-top:3px; }
.side-foot { flex:none; border-top:1px solid #253147; padding:8px 0 10px; }
.allbtn { width:100%; background:none; border:1px solid transparent; color:#91A1C1; font-size:13px;
  padding:8px 10px; border-radius:9px; cursor:pointer; transition:background-color 140ms ease, color 140ms ease; }
.allbtn:hover { background:rgba(255,255,255,.04); color:#F3F6FC; }
.allbtn.active { background:#16233c; border-color:#2F80FF; color:#F3F6FC; }
.empty2 { padding:12px 10px; color:#91A1C1; font-size:13px; }
.empty2 b { display:block; color:#F3F6FC; font-size:14px; margin-bottom:4px; }
.emptybtn { margin-top:8px; background:linear-gradient(180deg, #26344C, #182338); border:1px solid #32405A;
  color:#F3F6FC; border-radius:8px; padding:7px 12px; cursor:pointer; font-size:13px; }
.plist::-webkit-scrollbar, .clist::-webkit-scrollbar { width:8px; }
.plist::-webkit-scrollbar-thumb, .clist::-webkit-scrollbar-thumb { background:#223047; border-radius:4px; }
.plist::-webkit-scrollbar-track, .clist::-webkit-scrollbar-track { background:transparent; }
.pmenu { position:fixed; background:#182131; border:1px solid #32405A; border-radius:10px;
  min-width:170px; z-index:1000; box-shadow:0 12px 32px rgba(0,0,0,.45); display:block; text-align:left; }
.pmenu.open { display:block; }
.pmenu button { display:block; width:100%; background:none; border:none; color:#F3F6FC; font-size:14px;
  padding:10px 14px; cursor:pointer; }
.pmenu button:hover { background:#223047; }
.proj-head { display:flex; align-items:center; gap:12px; margin-bottom:14px; flex-wrap:wrap; }
.proj-head h2 { margin:0; font-size:17px; }
.chatsec { margin-bottom:20px; }
.chathead { display:flex; align-items:center; gap:8px; margin-bottom:8px; cursor:pointer; }
.chathead h3 { margin:0; font-size:14px; font-weight:600; min-width:0;
  overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.chathead .cnt2 { color:var(--muted); font-size:12.5px; }
.chathead .dot { width:9px; height:9px; border-radius:50%; background:var(--ok); }
.chathead .hbtn { background:none; border:none; font-size:12px; cursor:pointer; opacity:.75; padding:2px 4px; }
.chathead .hbtn:hover { opacity:1; }
.chathead .chdel { background:none; border:none; color:var(--muted); font-size:13px;
  padding:3px 7px; border-radius:6px; cursor:pointer; flex:none; }
.chathead .chdel:first-of-type { margin-left:auto; }
.chathead .chdel:hover { color:#ff8b8f; background:rgba(229,72,77,.14); }
.chatrow { display:flex; gap:12px; flex-wrap:wrap; padding-bottom:8px; }
.chatrow .rcard { width:225px; flex:none; }
.chatempty { color:var(--muted); font-size:13px; padding:14px; border:1px dashed var(--border); border-radius:10px; }
.projlabel { color:var(--muted); font-size:12.5px; text-transform:uppercase; letter-spacing:.5px;
  margin:4px 0 8px; }
.chatbar-row { display:flex; align-items:center; gap:10px; margin-bottom:14px; flex-wrap:wrap; }
.chatbar { display:flex; gap:6px; flex-wrap:wrap; flex:1; }
.chip2 { background:var(--panel2); border:1px solid var(--border); color:var(--text); border-radius:10px;
  padding:6px 12px; font-size:13px; display:inline-flex; gap:6px; align-items:center; }
.chip2:hover { border-color:#34507c; }
.chip2.active { background:#16233c; border-color:var(--accent); }
.chip2 .cedit { visibility:hidden; font-size:11px; }
.chip2:hover .cedit, .chip2.active .cedit { visibility:visible; }
.chip2.addch { color:var(--muted); }
button { font:inherit; cursor:pointer; border:none; border-radius:8px; box-sizing:border-box; }
input, select { font:inherit; background:var(--input); color:var(--text); box-sizing:border-box;
  border:1px solid var(--border); border-radius:8px; padding:0 10px; height:36px; outline:none; }
input[type="checkbox"], input[type="radio"] { height:auto; padding:0; }
input:focus, select:focus { border-color:var(--accent); }
.hidden { display:none !important; }

header { display:flex; align-items:center; justify-content:space-between; gap:14px; margin-bottom:18px; }
.brand { display:flex; align-items:center; gap:12px; min-width:0; flex:1; }
.brand > div { min-width:0; }
.logo { width:40px; height:40px; flex:none; border-radius:11px; display:flex; align-items:center; justify-content:center;
  background:linear-gradient(135deg,#3b82f6,#8b5cf6); color:#fff; font-weight:800; font-size:20px;
  box-shadow:var(--shadow); }
h1 { font-size:19px; margin:0; line-height:1.2; }
.sub { color:var(--muted); font-size:12.5px; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.hdr-actions { display:flex; gap:6px; align-items:center; flex-wrap:nowrap; flex:none; }
.hdr-actions button { white-space:nowrap; height:34px; padding:0 11px; font-size:13px; }
@media (max-width: 1080px) { header { flex-wrap:wrap; } .hdr-actions { flex-wrap:wrap; } }
.srvbadge { display:inline-flex; align-items:center; gap:7px; background:var(--panel2); height:34px; box-sizing:border-box;
  border:1px solid var(--border); border-radius:8px; padding:0 10px; font-size:12.5px;
  color:var(--text); max-width:210px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.srvbadge .dot2 { width:8px; height:8px; border-radius:50%; background:var(--ok); flex:none; }
.srvbadge .dot2.off { background:var(--danger); }
.btn-ghost { background:transparent; border:1px solid var(--border); color:var(--text); height:36px; padding:0 12px;
  display:inline-flex; align-items:center; justify-content:center; gap:6px; }
.btn-ghost:hover { background:var(--panel2); }
.btn-round { width:34px !important; height:34px !important; padding:0 !important; border-radius:50%; background:transparent;
  border:1px solid var(--border); color:var(--text); font-size:15px; flex:none;
  display:inline-flex; align-items:center; justify-content:center; }
.btn-round:hover { background:var(--panel2); }

.top { display:flex; gap:18px; margin-bottom:18px; align-items:flex-start; }
.panel { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; }
.preview { width:332px; flex:none; display:flex; flex-direction:column; gap:10px; }
.checker { position:relative; border-radius:10px; border:1px dashed var(--border);
  background:repeating-conic-gradient(#1c2536 0 25%, #141b28 0 50%) 0 0/22px 22px;
  min-height:280px; display:flex; align-items:center; justify-content:center; cursor:pointer;
  transition:border-color .15s; overflow:hidden; }
.checker.hover { border-color:var(--accent); }
.checker.end { min-height:110px; }
.checker.end img { max-height:96px; }
.checker.end .hint { padding:10px; font-size:12px; }
.endtitle { font-size:13px; color:var(--text); }
.endtitle .note { color:var(--muted); font-weight:400; }
.checker img { max-width:100%; max-height:320px; object-fit:contain; }
.checker canvas { max-width:100%; max-height:320px; border-radius:6px; }
.bgrid-preview { display:grid; gap:6px; width:100%; max-width:320px; margin:0 auto; }
.bgrid-preview canvas { width:100%; height:auto; border-radius:6px; display:block; }
.bgrid-cell { position:relative; }
.bgrid-del { position:absolute; top:4px; right:4px; width:24px; height:24px; border-radius:7px;
  background:rgba(13,17,23,.85); border:none; color:var(--text); font-size:15px; line-height:1;
  cursor:pointer; display:flex; align-items:center; justify-content:center; }
.bgrid-del:hover { color:#ff8b8f; background:rgba(40,15,18,.92); }
.checker .hint { color:var(--muted); text-align:center; padding:20px; line-height:1.5; }
.checker .close { position:absolute; top:8px; right:8px; width:28px; height:28px; border-radius:8px;
  background:rgba(13,17,23,.85); border:none; color:var(--text); font-size:16px; line-height:1;
  cursor:pointer; display:flex; align-items:center; justify-content:center; }
.checker .close:hover { color:#ff8b8f; background:rgba(40,15,18,.92); }
.btn-outlined { background:var(--panel2); border:1px solid var(--border); color:var(--text);
  height:36px; padding:0 12px; width:100%; display:inline-flex; align-items:center; justify-content:center; gap:6px; }
.btn-outlined:hover { border-color:var(--accent); }
.preview select { width:100%; }

.settings { flex:1; min-width:0; }
.settings h2 { font-size:15px; margin:0 0 12px; }
.presets { display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:7px; margin-bottom:12px; }
@media (max-width: 1020px) { .presets { grid-template-columns:repeat(3, minmax(0, 1fr)); } }
@media (max-width: 720px) { .presets { grid-template-columns:repeat(2, minmax(0, 1fr)); } }
.preset { background:var(--panel2); border:1.5px solid var(--border); border-radius:10px;
  padding:8px 10px; min-height:60px; text-align:left; color:var(--text); display:flex; flex-direction:column;
  justify-content:flex-start; gap:3px; position:relative; transition:border-color 120ms ease, background 120ms ease; }
.preset .p-head { display:flex; align-items:center; gap:6px; width:100%; min-width:0; }
.preset .ic { display:inline-flex; align-items:center; color:#93c5fd; flex:none; }
.preset .p-title { font-size:13px; font-weight:600; line-height:1.2; flex:1; min-width:0;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.preset small { color:var(--muted); font-size:11px; line-height:1.28; display:-webkit-box;
  -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }
.preset:hover { border-color:#34507c; }
.preset.active { border-color:var(--accent); background:#16233c; }
.preset.active::after { content:'✓'; position:absolute; top:-7px; right:-7px; z-index:2;
  width:18px; height:18px; border-radius:50%; background:var(--accent); color:#fff;
  font-size:11px; font-weight:700; line-height:18px; text-align:center; }
.preset .pedit { position:absolute; right:5px; bottom:5px; width:22px; height:22px; border-radius:6px;
  background:rgba(13,17,23,.72); color:var(--muted); display:flex; align-items:center; justify-content:center;
  opacity:0; transition:opacity 120ms ease, color 120ms ease; border:1px solid transparent; padding:0; }
.preset:hover .pedit, .preset:focus-within .pedit { opacity:1; }
.preset .pedit:hover { color:#fff; border-color:var(--accent); background:#16233c; }
.selcnt { margin-left:8px; font-size:12px; font-weight:400; color:var(--muted); }
.totvids { font-size:12.5px; color:var(--muted); height:36px; display:inline-flex; align-items:center; white-space:nowrap; }
.form-row { display:flex; gap:12px; flex-wrap:wrap; align-items:flex-end; margin-bottom:12px; }
.form-row:last-child { margin-bottom:0; }
.field { display:flex; flex-direction:column; gap:5px; font-size:12.5px; color:var(--muted); }
.field select, .field input { min-width:0; }
.seedrow { display:flex; gap:6px; align-items:center; }
.dice { width:36px; height:36px; flex:none; background:var(--input); border:1px solid var(--border); border-radius:8px;
  font-size:16px; display:inline-flex; align-items:center; justify-content:center; padding:0; color:var(--text); }
.dice:hover { border-color:var(--accent); }
input[type="range"] { -webkit-appearance:none; appearance:none; width:100%; height:36px; background:transparent;
  border:none; padding:0; cursor:pointer; }
input[type="range"]::-webkit-slider-runnable-track { height:6px; border-radius:4px;
  background:linear-gradient(90deg, var(--accent) var(--fill, 50%), #232d3f var(--fill, 50%)); }
input[type="range"]::-webkit-slider-thumb { -webkit-appearance:none; width:16px; height:16px; margin-top:-5px;
  border-radius:50%; background:#fff; border:3px solid var(--accent); box-shadow:0 1px 4px rgba(0,0,0,.5); }
.slider { display:flex; flex-direction:column; gap:5px; min-width:150px; }
.slider .srow { display:flex; justify-content:space-between; align-items:center; gap:8px; min-height:18px; }
.slider .sval { font-size:12px; color:var(--text); background:var(--panel2); border:1px solid var(--border);
  border-radius:6px; padding:1px 7px; font-weight:600; white-space:nowrap; }
.slider .sname { font-size:12.5px; color:var(--muted); }
.chkrow { display:inline-flex; align-items:center; gap:6px; color:var(--text); font-size:13px; height:36px;
  background:var(--input); border:1px solid var(--border); border-radius:8px; padding:0 11px; white-space:nowrap;
  box-sizing:border-box; cursor:pointer; }
.chkrow input { min-width:auto; margin:0; accent-color:var(--accent); }
.seg { display:flex; align-items:center; background:var(--input); border:1px solid var(--border); border-radius:8px;
  padding:3px; gap:3px; min-height:36px; box-sizing:border-box; }
.seg button { flex:1; background:transparent; color:var(--muted); height:28px; padding:0 10px; border-radius:6px;
  font-size:12.5px; display:inline-flex; align-items:center; justify-content:center; gap:5px; white-space:nowrap; }
.seg button.active { background:var(--accent); color:#fff; }
select option { background-color:#1a2230; color:#f0f4f8; }
.btn-primary { background:var(--accent); color:#fff; height:36px; padding:0 18px; font-weight:600;
  display:inline-flex; align-items:center; justify-content:center; gap:6px;
  box-shadow:0 4px 14px rgba(59,130,246,.3); }
.btn-primary:hover { background:var(--accent2); }
.btn-primary:disabled { background:#2a3a51; box-shadow:none; cursor:default; }
.caption { color:var(--muted); font-size:12.5px; }

.sdbanner { position:fixed; left:50%; transform:translateX(-50%); bottom:18px; z-index:400;
  display:flex; align-items:center; gap:14px; background:#1f1a0e; border:1px solid #a16207;
  color:var(--text); border-radius:12px; padding:10px 16px; font-size:13.5px;
  box-shadow:var(--shadow); max-width:min(92vw, 680px); white-space:nowrap; }

.qtabs { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:12px; }
.qtabs > button, .qtabs .fchip { height:34px; padding:0 12px; font-size:13px; border-radius:8px; }
.qtab { background:transparent; color:var(--muted); border:1px solid transparent; }
.qtab.active { background:var(--panel2); color:var(--text); border-color:var(--border); }
.qtab .cnt { background:var(--accent); color:#fff; border-radius:10px; font-size:11px;
  padding:1px 7px; margin-left:4px; }
.qtab .cnt.zero { background:var(--panel2); color:var(--muted); }
.spacer { flex:1; }
.qrow { display:flex; gap:12px; align-items:center; padding:10px 12px; border:1px solid var(--border);
  background:var(--panel2); border-radius:10px; margin-bottom:8px; }
.qrow img { width:52px; height:52px; border-radius:8px; object-fit:cover;
  background:repeating-conic-gradient(#232d3f 0 25%, #182131 0 50%) 0 0/12px 12px; }
.qmain { flex:1; min-width:0; }
.qname { font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; display:flex; align-items:center; gap:8px; }
.chip { display:inline-flex; align-items:center; gap:4px; background:rgba(59,130,246,.18); color:#9ec1f8;
  border:1px solid rgba(59,130,246,.45); border-radius:7px; font-size:11.5px; font-weight:600;
  padding:2px 8px; white-space:nowrap; }
.chip.one { background:rgba(245,158,11,.14); color:#f0b45c; border-color:rgba(245,158,11,.45); }
.chip.onthumb { position:absolute; left:8px; top:8px; z-index:2; }
.chip.intitle { font-size:12.5px; vertical-align:2px; margin-left:8px; }
.preset .once { font-size:10.5px; color:#f0b45c; font-weight:700; flex:none; margin-left:auto; }
.ellip { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; min-width:0; flex:1; }
.qmeta { color:var(--muted); font-size:12.5px; margin:2px 0 6px; }
.prog { height:6px; background:#0d1117; border-radius:4px; overflow:hidden; }
.prog .bar { height:100%; background:var(--accent); border-radius:4px; transition:width .5s; }
.setup-progress { margin-top:14px; padding:14px; background:#0d1420; border:1px solid #26364d;
  border-radius:12px; box-shadow:inset 0 1px 0 rgba(255,255,255,.025); }
.setup-progress-head { display:flex; align-items:baseline; justify-content:space-between; gap:12px;
  margin-bottom:9px; }
.setup-progress-title { font-size:13px; font-weight:700; color:#e8eef8; }
.setup-progress-summary { color:#8fa6c5; font-size:12px; white-space:nowrap; }
.setup-overall { height:10px; background:#080c13; border-radius:999px; overflow:hidden;
  border:1px solid rgba(82,112,151,.28); }
.setup-overall > span, .setup-item-fill { display:block; height:100%; border-radius:inherit;
  background:linear-gradient(90deg,#3182f6,#4eb4ff); transition:width .45s ease; position:relative; }
.setup-overall.indeterminate > span { width:38% !important; animation:setupSlide 1.35s ease-in-out infinite; }
.setup-overall > span::after, .setup-item.active .setup-item-fill::after { content:""; position:absolute;
  inset:0; background:linear-gradient(100deg,transparent 15%,rgba(255,255,255,.35) 50%,transparent 85%);
  transform:translateX(-120%); animation:setupShine 1.5s ease-in-out infinite; }
.setup-items { display:flex; flex-direction:column; gap:8px; margin-top:12px; max-height:238px;
  overflow:auto; padding-right:3px; }
.setup-item { padding:10px 11px; background:#121b29; border:1px solid #26364d; border-radius:9px; }
.setup-item.active { border-color:rgba(78,180,255,.52); background:#122033; }
.setup-item.error { border-color:rgba(239,68,68,.52); }
.setup-item-top { display:flex; align-items:center; gap:9px; min-width:0; }
.setup-item-icon { width:20px; height:20px; border-radius:50%; display:grid; place-items:center;
  flex:0 0 auto; font-size:11px; color:#9db0c9; background:#202d40; }
.setup-item.active .setup-item-icon { color:#cce8ff; background:#1d5d9c; }
.setup-item.done .setup-item-icon { color:#b8f4d1; background:#1f6042; }
.setup-item.error .setup-item-icon { color:#ffd0d0; background:#7d2929; }
.setup-item-name { font-size:12.5px; font-weight:650; overflow:hidden; text-overflow:ellipsis;
  white-space:nowrap; flex:1; }
.setup-item-state { color:#8fa6c5; font-size:11.5px; white-space:nowrap; }
.setup-item-track { height:6px; background:#080c13; border-radius:999px; overflow:hidden; margin-top:8px; }
.setup-item-fill { min-width:0; }
.setup-item.indeterminate .setup-item-fill { width:38% !important; animation:setupSlide 1.35s ease-in-out infinite; }
.setup-item-file { margin-top:6px; color:#6f829d; font:11px/1.25 Consolas,monospace;
  overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.setup-log { margin-top:10px; color:#8799b2; font-size:12px; }
.setup-log summary { cursor:pointer; user-select:none; }
.setup-log pre { max-height:140px; overflow:auto; background:#090e16; border:1px solid var(--border);
  border-radius:8px; padding:10px; font-size:11.5px; white-space:pre-wrap; color:#b8c6da; }
@keyframes setupShine { to { transform:translateX(120%); } }
@keyframes setupSlide { 0% { transform:translateX(-105%); } 50% { transform:translateX(82%); }
  100% { transform:translateX(245%); } }
.qstat { color:var(--muted); font-size:12.5px; margin-top:5px; }
.qstat .err { color:var(--danger); }
.btn-cancel { background:var(--panel); border:1px solid var(--border); color:var(--danger); height:36px; padding:0 12px;
  display:inline-flex; align-items:center; justify-content:center; gap:6px; }
.btn-cancel:hover { border-color:var(--danger); }
.btn-play-sm { background:var(--panel); border:1px solid var(--border); color:var(--text); height:34px; width:34px; padding:0;
  display:inline-flex; align-items:center; justify-content:center; }
.btn-play-sm:hover { border-color:var(--accent); }
.empty { color:var(--muted); text-align:center; padding:22px; }

.res-head { display:flex; justify-content:space-between; align-items:center; margin:26px 0 12px; }
.res-head h2 { font-size:16px; margin:0; }
.linkish { background:none; color:var(--accent); padding:4px 8px; }
.linkish:hover { text-decoration:underline; }
.grid { display:block; }
.rcard { background:var(--panel); border:1px solid var(--border); border-radius:12px; overflow:hidden; }
.rthumb { position:relative; aspect-ratio:1; background:repeating-conic-gradient(#1c2536 0 25%, #141b28 0 50%) 0 0/20px 20px; }
.rthumb img { width:100%; height:100%; object-fit:contain; }
.badge { position:absolute; right:8px; bottom:8px; z-index:2; background:rgba(13,17,23,.85); color:var(--text);
  font-size:11.5px; padding:2px 7px; border-radius:6px; }
.favbtn { position:absolute; top:8px; right:8px; z-index:3; width:30px; height:30px; border-radius:50%;
  background:rgba(13,17,23,.78); border:1px solid rgba(148,163,184,.25); color:#94a3b8;
  display:flex; align-items:center; justify-content:center;
  transition:color .12s ease, border-color .12s ease, transform .1s ease; }
.favbtn:hover { color:#ff5c7a; border-color:rgba(255,92,122,.45); transform:scale(1.1); }
.favbtn.on { color:#ff4d6d; border-color:rgba(255,77,109,.5); }
.favbtn svg { width:16px; height:16px; fill:none; stroke:currentColor; stroke-width:2; }
.favbtn.on svg { fill:currentColor; }
.rcard[data-play] { cursor:pointer; }
.rcard[data-play]:hover { border-color:#34507c; }
.rthumb .rvid { position:absolute; inset:0; width:100%; height:100%; object-fit:contain;
  background:#000; z-index:1; pointer-events:none; }
.rbody { padding:12px; }
.rtitle-row { display:flex; justify-content:space-between; align-items:center; gap:8px; }
.rtitle { font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.rmenu { position:relative; }
.rmenu > button { background:none; color:var(--muted); font-size:16px; padding:2px 6px; }
.rmenu-items { position:absolute; right:0; top:26px; background:var(--panel2); border:1px solid var(--border);
  border-radius:8px; min-width:180px; z-index:30; box-shadow:var(--shadow); display:none; }
.rmenu.open .rmenu-items { display:block; }
.rmenu-items button { display:block; width:100%; text-align:left; background:none; color:var(--text);
  padding:8px 12px; }
.rmenu-items button:hover { background:var(--panel); }
.rmenu-items button.delitem { color:var(--danger); }
.citem2.drop { border-color:#2F80FF; background:linear-gradient(90deg, #142747 0%, #1B3764 100%); }
.chathead.drop h3 { color:#4A91FF; }
.chathead.drop { outline:2px dashed #2F80FF; outline-offset:3px; border-radius:8px; }
.rmeta { color:var(--muted); font-size:12.5px; margin:6px 0 10px; line-height:1.45; }
.rbtns { display:flex; gap:8px; }
.rbtns .btn-primary { flex:1; padding:8px; font-size:13px; box-shadow:none; }
.btn-re { background:var(--panel2); border:1px solid var(--border); color:var(--text); padding:8px 10px; }
.btn-re:hover { border-color:var(--accent); }

#loopPanel { margin-top:26px; }
.loopgrid { display:flex; gap:12px; flex-wrap:wrap; align-items:flex-end; }
.seam { display:flex; gap:10px; margin:12px 0; }
.seam img { width:210px; border-radius:6px;
  background:repeating-conic-gradient(#232d3f 0 25%, #182131 0 50%) 0 0/16px 16px; }
img.wide { width:420px; border-radius:6px;
  background:repeating-conic-gradient(#232d3f 0 25%, #182131 0 50%) 0 0/16px 16px; }
.path { font-family:Consolas,monospace; font-size:12.5px; color:#8fd0a8; word-break:break-all; }
.note { color:var(--muted); font-size:13px; }

.modal { position:fixed; inset:0; background:rgba(5,8,14,.72); display:flex;
  align-items:center; justify-content:center; z-index:50; }
.mbox { background:var(--panel); border:1px solid var(--border); border-radius:14px;
  padding:18px; max-width:560px; width:min(92vw,560px); box-shadow:var(--shadow); }
.mbox h3 { margin:0 0 10px; font-size:16px; }
.modegrid { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
@media (max-width:560px) { .modegrid { grid-template-columns:1fr; } }
.modecard { display:flex; flex-direction:column; gap:10px; text-align:left; padding:24px 22px;
  background:var(--panel2); border:2px solid var(--border); border-radius:14px; cursor:pointer;
  color:var(--text); font:inherit; }
.modecard:hover { border-color:var(--accent); }
.modecard.remote { cursor:default; }
.mc-ic { font-size:36px; }
.mc-t { font-size:19px; font-weight:650; }
.mc-d { font-size:14px; color:var(--muted); }
.moderow { display:flex; gap:8px; margin-top:8px; }
.moderow input { font-size:15px; padding:10px 12px; }
.moderow .btn-primary { padding:10px 18px; }
.scanrow { display:flex; align-items:center; gap:10px; width:100%; text-align:left; padding:9px 10px;
  background:var(--panel); border:1px solid var(--border); border-radius:10px; margin-top:6px;
  color:var(--text); font:inherit; cursor:pointer; }
.scanrow:hover { border-color:var(--accent); }
.scanrow .sn { font-weight:600; font-size:14px; }
.scanrow .si { color:var(--muted); font-size:12.5px; }
.mbox table { table-layout:fixed; }
.mbox td { overflow-wrap:anywhere; }
.mbox video { width:100%; border-radius:10px; background:#000; }
.mrow { display:flex; gap:10px; justify-content:space-between; align-items:center; margin-top:12px; }
.mclose { position:sticky; float:right; background:none; color:var(--muted); font-size:18px; }
.mbox ul { margin:8px 0; padding-left:20px; line-height:1.6; color:var(--text); }
.mbox .kv { color:var(--muted); line-height:1.7; }
.spin { display:inline-block; width:13px; height:13px; border:2px solid var(--accent);
  border-top-color:transparent; border-radius:50%; animation:r .9s linear infinite;
  vertical-align:-2px; margin-right:6px; }
@keyframes r { to { transform:rotate(360deg); } }

/* — глобальный прелоадер: блокирует экран, пока сервер выполняет запрос — */
.busy-wrap { position:fixed; inset:0; z-index:500; background:rgba(5,8,14,.55);
  display:flex; align-items:center; justify-content:center;
  opacity:0; pointer-events:none; transition:opacity .15s; }
.busy-wrap.on { opacity:1; pointer-events:all; }
.busy-box { display:flex; flex-direction:column; align-items:center; gap:14px;
  background:var(--panel); border:1px solid var(--border); border-radius:14px;
  padding:28px 40px; box-shadow:var(--shadow); }
.busy-spin { width:38px; height:38px; border:4px solid var(--accent);
  border-top-color:transparent; border-radius:50%; animation:r .9s linear infinite; }
.busy-text { font-size:15px; }

/* — боковые панели и полноэкранная студия промптов — */
.spanel-wrap { position:fixed; inset:0; background:rgba(5,8,14,.68); backdrop-filter:blur(3px); z-index:220; }
.spanel { position:absolute; top:16px; bottom:16px; right:16px; width:min(440px,calc(100vw - 32px));
  background:#0c121e; border:1px solid var(--border); border-radius:14px; box-shadow:var(--shadow);
  display:flex; flex-direction:column; overflow:hidden; animation:spanel-in .18s ease-out; }
.spanel.prompt-studio { top:0; bottom:0; right:0; width:min(1080px, 96vw); height:100vh;
  border-radius:16px 0 0 16px; border-right:none; border-top:none; border-bottom:none; }
@media (max-width: 720px) { .spanel.prompt-studio { width:100vw; border-radius:0; border-left:none; } }
.ps-head { display:flex; align-items:center; gap:10px; padding:14px 20px; border-bottom:1px solid var(--border);
  background:var(--panel); flex:none; }
.ps-head h3 { margin:0; font-size:16px; font-weight:700; display:inline-flex; align-items:center; gap:8px; }
.ps-chat-badge { font-size:12px; color:#93c5fd; background:rgba(59,130,246,.14); border:1px solid rgba(59,130,246,.32);
  padding:2px 9px; border-radius:99px; white-space:nowrap; max-width:260px; overflow:hidden; text-overflow:ellipsis; }
.ps-body { flex:1; min-height:0; display:grid; grid-template-columns:minmax(0, 1.35fr) minmax(300px, 380px); overflow:hidden; }
@media (max-width: 860px) { .ps-body { grid-template-columns:1fr; overflow-y:auto; } }
.ps-main { padding:16px 20px; overflow-y:auto; display:flex; flex-direction:column; gap:12px; min-height:0; }
.ps-side { padding:16px 18px; overflow-y:auto; border-left:1px solid var(--border); background:#0a101b;
  display:flex; flex-direction:column; gap:14px; min-height:0; }
@media (max-width: 860px) { .ps-side { border-left:none; border-top:1px solid var(--border); overflow-y:visible; } }
.ps-sec { display:flex; flex-direction:column; gap:7px; }
.ps-sec-title { font-size:12px; font-weight:650; text-transform:uppercase; letter-spacing:.4px; color:var(--muted);
  display:flex; align-items:center; justify-content:space-between; gap:8px; }
.ps-side textarea { width:100%; min-height:64px; resize:vertical; background:var(--input); box-sizing:border-box;
  border:1px solid var(--border); border-radius:8px; color:var(--text); font:inherit; font-size:12.5px;
  line-height:1.45; padding:8px 10px; outline:none; }
.ps-side textarea:focus { border-color:var(--accent); }
.ps-foot { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:12px 20px;
  border-top:1px solid var(--border); background:var(--panel); flex:none; }
.ps-item-meta { display:flex; align-items:center; justify-content:space-between; margin-top:4px; font-size:11px; color:var(--muted); }
.ip-item.editing { border-color:var(--accent); box-shadow:0 0 0 1px rgba(59,130,246,.25); }
.prompt-summary-bar { display:flex; align-items:center; gap:12px; padding:10px 12px; margin-bottom:12px;
  background:#0f1623; border:1px solid #26354d; border-radius:10px; flex-wrap:wrap; }
.prompt-summary-bar .psb-info { flex:1; min-width:180px; display:flex; flex-direction:column; gap:2px; }
.prompt-summary-bar .psb-top { font-size:13px; font-weight:600; color:var(--text); display:flex; align-items:center; gap:7px; flex-wrap:wrap; }
.prompt-summary-bar .psb-prev { font-size:12px; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.prompt-summary-bar button { height:34px; padding:0 13px; font-size:12.5px; flex:none; }
@keyframes spanel-in { from { transform:translateX(28px); opacity:0; } }
.spanel-scroll { flex:1; overflow-y:auto; padding:16px 18px 10px; }
.psec { margin-bottom:14px; }
.psec-head { display:flex; align-items:center; gap:8px; margin-bottom:6px; }
.pnum { display:inline-flex; align-items:center; justify-content:center; min-width:22px; height:22px;
  padding:0 6px; background:#16233c; border:1px solid var(--border); border-radius:7px;
  color:#0EA5E9; font-size:12px; font-weight:650; }
.psec.off { opacity:.5; }
.psec.off textarea, .psec.off .pnamein { filter:grayscale(.6); }
.pon { width:16px; height:16px; margin:0; accent-color:#0EA5E9; cursor:pointer; flex:none; }
.pnamein { flex:1; min-width:0; background:transparent; border:1px solid transparent; border-radius:7px;
  color:var(--text); font:inherit; font-size:13.5px; font-weight:600; padding:4px 8px; }
.pnamein::placeholder { color:var(--muted); font-weight:400; }
.pnamein:hover { border-color:var(--border); }
.pnamein:focus { border-color:#0EA5E9; outline:none; background:var(--input); }
.pdel { margin-left:auto; background:none; border:none; color:var(--muted); font-size:18px; line-height:1;
  padding:0 2px; cursor:pointer; }
.pdel:hover { color:var(--danger); }
.psec textarea { width:100%; min-height:96px; resize:vertical; background:var(--input);
  border:1px solid var(--border); border-radius:10px; color:var(--text); font:inherit;
  font-size:13.5px; line-height:1.45; padding:10px 12px; }
.psec textarea:focus { border-color:#0EA5E9; outline:none; }
.padd { display:block; width:100%; background:var(--panel2); border:1px solid var(--border); border-radius:10px;
  color:var(--text); font:inherit; padding:9px 12px; cursor:pointer; margin-bottom:4px; }
.padd:hover { border-color:#0EA5E9; }
.spanel-actions { display:flex; gap:10px; padding:14px 18px 16px; border-top:1px solid var(--border); }
.spanel-actions button { flex:1 1 50%; width:50%; padding:10px 12px; font:inherit; font-size:14px;
  border-radius:10px; cursor:pointer; }
.sp-cancel { background:var(--panel2); border:1px solid var(--border); color:var(--text); }
.sp-cancel:hover { border-color:var(--accent); }
.sp-save { background:#0EA5E9; border:1px solid #0EA5E9; color:#fff; font-weight:600; }
.sp-save:hover { background:#0284c7; }
.spanel-title { display:flex; align-items:center; gap:8px; padding:16px 18px 12px; font-size:16px; font-weight:650; }
.spanel-title .icount { margin-left:auto; font-size:12.5px; font-weight:500; color:#0EA5E9; }
.bdrop { border:2px dashed var(--border); border-radius:12px; padding:26px 16px; text-align:center;
  cursor:pointer; margin-bottom:14px; }
.bdrop.hover { border-color:#0EA5E9; }
.bdrop .hint { color:var(--muted); font-size:13.5px; line-height:1.5; }
.bdrop .note { margin-top:6px; }
.bgrid { display:grid; grid-template-columns:repeat(auto-fill,minmax(110px,1fr)); gap:10px; margin-bottom:14px; }
.bitem { position:relative; background:var(--panel2); border:1px solid var(--border); border-radius:10px; overflow:hidden; }
.bthumb { display:block; width:100%; aspect-ratio:1; object-fit:contain;
  background:repeating-conic-gradient(#232d3f 0 25%, #182131 0 50%) 0 0/12px 12px; }
.bname { font-size:11.5px; color:var(--muted); padding:4px 6px 6px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.bdel { position:absolute; top:4px; right:4px; width:20px; height:20px; background:rgba(13,17,23,.85);
  border:none; border-radius:6px; color:var(--text); font-size:14px; line-height:1; cursor:pointer; }
.bdel:hover { color:var(--danger); }
.batchrow { display:flex; gap:8px; margin-top:10px; }
.batchrow .btn-ghost { padding:7px 11px; align-self:stretch; }

/* — менеджер моделей и Hugging Face — */
.engine-wrap { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
.engine-wrap > .seg { flex:1 1 auto; }
.engine-wrap > button { height:36px; padding:0 12px; font-size:12.5px; white-space:nowrap; flex:none; }
.seg.wrap { flex-wrap:wrap; }
.seg.wrap button { flex:0 1 auto; white-space:nowrap; }
.m-badge { display:inline-flex; align-items:center; justify-content:center; font-size:10.5px; height:17px; padding:0 5px;
  border-radius:5px; margin-left:3px; background:rgba(255,255,255,.12); }
.m-badge.ok { background:rgba(47,158,110,.25); color:#86efac; }
.m-badge.dl { background:rgba(59,130,246,.25); color:#93c5fd; }
.m-badge.no { background:rgba(245,158,11,.2); color:#fcd34d; }
.mbox.wide { max-width:860px; width:min(95vw,860px); max-height:90vh; display:flex; flex-direction:column; }
.mbody-scroll { overflow-y:auto; flex:1; min-height:0; padding-right:4px; }
.mtabs { display:flex; gap:6px; margin-bottom:14px; border-bottom:1px solid var(--border); padding-bottom:10px; }
.mtab { background:transparent; color:var(--muted); height:34px; padding:0 14px; border-radius:8px;
  border:1px solid transparent; font-weight:600; display:inline-flex; align-items:center; gap:6px; }
.mtab.active { background:#16233c; color:var(--text); border-color:var(--accent); }
.mcard { background:var(--panel2); border:1px solid var(--border); border-radius:12px; padding:12px 14px; margin-bottom:10px; }
.mcard.sel { border-color:var(--accent); background:#142138; }
.mcard-head { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
.mcard-title { font-weight:650; font-size:14.5px; display:flex; align-items:center; gap:6px; }
.mcard-meta { font-size:12px; color:var(--muted); margin-top:4px; line-height:1.45; }
.mcard-actions { display:flex; gap:6px; margin-left:auto; flex-wrap:wrap; align-items:center; }
.mcard-actions button { height:30px; padding:0 11px; font-size:12.5px; box-shadow:none; }
.mcard-actions button[data-medit], .mcard-actions button[data-mdel] { width:30px; padding:0; }
.mcard-actions .chip { height:30px; padding:0 10px; font-size:12px; }
.mcard-files { margin-top:8px; display:flex; flex-wrap:wrap; gap:5px; }
.mfile-chip { font-size:11px; padding:2px 7px; border-radius:6px; background:#0d1420;
  border:1px solid var(--border); color:var(--muted); font-family:Consolas,monospace; }
.mfile-chip.ok { border-color:rgba(47,158,110,.45); color:#86efac; }
.hf-row { display:flex; gap:8px; margin-bottom:10px; align-items:center; }
.hf-row input { flex:1; }
.hf-box { background:#0d1420; border:1px solid #26364d; border-radius:10px; padding:12px; margin-top:10px; }
.hf-grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:10px; }
@media (max-width:640px) { .hf-grid { grid-template-columns:1fr; } }
.hf-files { max-height:240px; overflow-y:auto; border:1px solid var(--border); border-radius:8px; background:var(--panel); }
.hf-frow { display:flex; align-items:center; gap:8px; padding:7px 10px; border-bottom:1px solid rgba(35,45,63,.6); font-size:12.5px; }
.hf-frow:last-child { border-bottom:none; }
.hf-fname { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-family:Consolas,monospace; font-size:12px; }
.hf-fsize { color:var(--muted); font-size:11.5px; white-space:nowrap; }
.hf-frow select { height:26px; padding:0 6px; font-size:11.5px; }
.hf-warn { background:rgba(245,158,11,.12); border:1px solid rgba(245,158,11,.35); color:#fcd34d;
  border-radius:8px; padding:8px 10px; font-size:12px; margin-top:8px; }
.hf-params { display:grid; grid-template-columns:repeat(auto-fill,minmax(110px,1fr)); gap:8px; margin-top:8px; }
.hf-params label { display:flex; flex-direction:column; gap:3px; font-size:11.5px; color:var(--muted); }
.hf-params input, .hf-params select { height:32px; padding:0 8px; font-size:12.5px; }
.setup-models { display:flex; flex-direction:column; gap:6px; margin:10px 0 4px; }
.setup-mopt { display:flex; align-items:center; gap:10px; padding:8px 10px; border-radius:9px;
  background:#121b29; border:1px solid var(--border); cursor:pointer; font-size:13px; }
.setup-mopt.sel { border-color:var(--accent); background:#14243d; }
.setup-mopt input { margin:0; accent-color:var(--accent); }
.setup-mopt .sm-info { flex:1; min-width:0; }
.setup-mopt .sm-desc { font-size:11.5px; color:var(--muted); margin-top:2px; }
.lora-bar { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin-top:6px; }
.lora-pill { display:inline-flex; align-items:center; gap:5px; font-size:12px; padding:3px 8px;
  border-radius:7px; background:#16233c; border:1px solid rgba(59,130,246,.45); color:#c7dcff; }

/* — пресеты-бар, встроенный редактор промптов, фильтры, плеер, сравнение, тосты — */
.pset-bar { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-bottom:8px; }
.pset-bar h2 { margin:0; font-size:15px; }
.fchip { background:var(--panel2); border:1px solid var(--border); color:var(--muted); height:28px;
  padding:0 9px; border-radius:8px; font-size:12px; display:inline-flex; align-items:center; justify-content:center; gap:5px; white-space:nowrap; }
.fchip:hover { color:var(--text); border-color:#34507c; }
.fchip.active { background:#16233c; color:#fff; border-color:var(--accent); }
.prompt-card { background:#0f1623; border:1px solid #26354d; border-radius:11px; padding:12px; margin-bottom:12px; }
.prompt-card-head { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-bottom:8px; }
.prompt-card-head .pt { font-size:13px; font-weight:650; color:var(--text); display:inline-flex; align-items:center; gap:6px; }
.modchips { display:flex; flex-wrap:wrap; gap:5px; margin-bottom:8px; }
.modchip { background:var(--panel2); border:1px solid var(--border); color:#b8c7dc; height:24px;
  padding:0 9px; border-radius:999px; font-size:11.5px; cursor:pointer; display:inline-flex; align-items:center; }
.modchip:hover { border-color:var(--accent); color:#fff; background:#16233c; }
.ip-item { background:var(--panel); border:1px solid var(--border); border-radius:9px; padding:8px; margin-bottom:7px; }
.ip-item.off { opacity:.5; }
.ip-head { display:flex; align-items:center; gap:6px; margin-bottom:6px; }
.ip-head input[type="text"] { flex:1; height:30px; padding:0 9px; font-size:12.5px; background:var(--input); }
.ip-head .fchip { height:30px; width:30px; padding:0; flex:none; }
.ip-item textarea { width:100%; min-height:66px; resize:vertical; background:var(--input); box-sizing:border-box;
  border:1px solid var(--border); border-radius:7px; color:var(--text); font:inherit; font-size:13px;
  line-height:1.45; padding:7px 9px; outline:none; }
.ip-item textarea:focus { border-color:var(--accent); }
.ip-actions { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-top:6px; }
.ip-actions .chkrow, .ip-actions .fchip { height:30px; font-size:12px; padding:0 10px; }
.prompt-preview { margin-top:8px; background:#090e16; border:1px solid var(--border); border-radius:8px;
  padding:8px 10px; font-size:12px; color:#9db0c9; line-height:1.45; white-space:pre-wrap; max-height:130px; overflow:auto; }
.lib-list { max-height:180px; overflow:auto; margin-top:8px; border:1px solid var(--border); border-radius:8px; background:var(--panel); }
.lib-row { display:flex; align-items:center; gap:8px; padding:7px 10px; border-bottom:1px solid rgba(35,45,63,.6); font-size:12.5px; }
.lib-row:last-child { border-bottom:none; }
.lib-row .lt { flex:1; min-width:0; }
.lib-row .ln { font-weight:600; display:block; }
.lib-row .lx { color:var(--muted); font-size:11.5px; display:block; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.res-toolbar { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin:0 0 14px;
  padding:8px 10px; background:var(--panel); border:1px solid var(--border); border-radius:10px; }
.res-toolbar input, .res-toolbar select, .res-toolbar .fchip { height:32px; padding:0 10px; font-size:12.5px; box-sizing:border-box; }
.res-toolbar .rsearch { flex:1; min-width:160px; }
.rcard.cmp-pick { outline:2px solid var(--accent); outline-offset:2px; }
.cmp-badge { position:absolute; left:8px; bottom:8px; z-index:3; background:var(--accent); color:#fff;
  font-size:11px; font-weight:700; padding:2px 7px; border-radius:6px; }
.pbar { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-top:10px; }
.pbar .btn-ghost { height:30px; padding:0 9px; font-size:12.5px; }
.pbar .spd.active { background:#16233c; border-color:var(--accent); color:#fff; }
.pnav { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px; }
.cmp-grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
@media (max-width:720px) { .cmp-grid { grid-template-columns:1fr; } }
.cmp-col video { width:100%; border-radius:9px; background:#000; }
.cmp-meta { font-size:12px; color:var(--muted); margin-top:6px; line-height:1.4; }
.vram-ok { background:rgba(47,158,110,.2); color:#86efac; border:1px solid rgba(47,158,110,.4);
  font-size:11px; padding:2px 7px; border-radius:6px; display:inline-flex; align-items:center; gap:4px; }
.vram-warn { background:rgba(245,158,11,.16); color:#fcd34d; border:1px solid rgba(245,158,11,.4);
  font-size:11px; padding:2px 7px; border-radius:6px; display:inline-flex; align-items:center; gap:4px; }
.hf-sres { max-height:220px; overflow:auto; border:1px solid var(--border); border-radius:9px; background:var(--panel); margin-bottom:10px; }
.hf-srow { display:flex; align-items:center; gap:10px; width:100%; text-align:left; padding:8px 10px;
  background:none; color:var(--text); border-bottom:1px solid rgba(35,45,63,.55); border-radius:0; }
.hf-srow:last-child { border-bottom:none; }
.hf-srow:hover { background:rgba(59,130,246,.1); }
.hf-srow .sr-repo { font-family:Consolas,monospace; font-size:12.5px; font-weight:600; flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.hf-srow .sr-stat { font-size:11.5px; color:var(--muted); white-space:nowrap; }
.seam-live { display:flex; flex-direction:column; align-items:center; gap:6px; }
.seam-live canvas { width:210px; height:210px; border-radius:6px; }
.bg-check { background:repeating-conic-gradient(#232d3f 0 25%, #182131 0 50%) 0 0/16px 16px !important; }
.bg-dark { background:#0b0e14 !important; }
.bg-light { background:#f3f4f6 !important; }
.bg-game { background:linear-gradient(180deg, #355070 0%, #6d597a 55%, #3d5a45 55%, #2a3d31 100%) !important; }
.bd-bar { display:flex; align-items:center; gap:5px; flex-wrap:wrap; }
.packbar { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-bottom:10px; font-size:12px; color:var(--muted); }
.packbtn { background:rgba(59,130,246,.08); color:#bfdbfe; border:1px solid rgba(59,130,246,.28); border-radius:99px;
  height:25px; padding:0 10px; font-size:11.5px; display:inline-flex; align-items:center; gap:5px; }
.packbtn:hover { background:rgba(59,130,246,.2); color:#fff; border-color:var(--accent); }
.model-note-row { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-top:7px; font-size:12px; color:var(--muted); line-height:1.4; }
.model-note-row .btn-outlined, .model-note-row .btn-cancel { height:28px; padding:0 10px; font-size:12px; width:auto; }
.adv-box { margin-top:7px; padding:7px 11px; border-radius:9px; font-size:12px; line-height:1.4;
  display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }
.adv-box.ok { background:rgba(47,158,110,.1); border:1px solid rgba(47,158,110,.3); color:#bbf7d0; }
.adv-box.warn { background:rgba(245,158,11,.11); border:1px solid rgba(245,158,11,.35); color:#fde68a; }
.qeta { font-size:12px; color:#93c5fd; background:rgba(59,130,246,.12); border:1px solid rgba(59,130,246,.28);
  height:34px; padding:0 11px; border-radius:8px; display:inline-flex; align-items:center; gap:5px; }
.rtags { display:flex; flex-wrap:wrap; gap:4px; margin-top:5px; }
.rtag { font-size:10.5px; padding:1px 6px; border-radius:99px; background:rgba(139,92,246,.18);
  color:#ddd6fe; border:1px solid rgba(139,92,246,.35); }
.rnote { font-size:11.5px; color:#cbd5e1; margin-top:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; opacity:.88; }
.pmeta-box { margin-top:10px; padding:10px 12px; background:var(--panel2); border:1px solid var(--border);
  border-radius:10px; display:flex; flex-direction:column; gap:7px; }
.pmeta-tags { display:flex; flex-wrap:wrap; gap:5px; align-items:center; }
.pmeta-row { display:flex; gap:6px; align-items:center; }
.pmeta-row input { flex:1; height:32px; padding:0 9px; font-size:12.5px; }
.pmeta-row button { height:32px; padding:0 11px; font-size:12px; }
.load-more-row { display:flex; justify-content:center; align-items:center; gap:10px; margin-top:12px; padding:6px 0; }
.stor-grid { display:grid; grid-template-columns:repeat(5, minmax(0, 1fr)); gap:8px; margin:10px 0 12px; }
@media (max-width:680px) { .stor-grid { grid-template-columns:repeat(2, minmax(0, 1fr)); } }
.stor-card { background:var(--panel2); border:1px solid var(--border); border-radius:10px; padding:10px 11px;
  display:flex; flex-direction:column; justify-content:space-between; }
.stor-card .sl { font-size:11.5px; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.stor-card .sv { font-size:16px; font-weight:700; margin-top:4px; white-space:nowrap; }
.stor-card .sd { font-size:11px; color:var(--muted); margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.trash-row { display:flex; align-items:center; gap:10px; padding:8px 10px; background:var(--panel2);
  border:1px solid var(--border); border-radius:10px; margin-bottom:7px; }
.trash-row img { width:44px; height:44px; object-fit:cover; border-radius:6px; background:#0d1117; flex-shrink:0; }
.trash-row .tm { flex:1; min-width:0; }
.trash-row .tn { font-size:13px; font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.trash-row .ts { font-size:11.5px; color:var(--muted); margin-top:2px; }
.toast-wrap { position:fixed; right:18px; bottom:18px; z-index:600; display:flex; flex-direction:column; gap:8px; max-width:min(92vw, 390px); pointer-events:none; }
.toast { pointer-events:auto; display:flex; align-items:center; gap:9px; padding:10px 13px; border-radius:11px;
  background:#152033; border:1px solid #2e4163; color:var(--text); font-size:13px; line-height:1.4;
  box-shadow:0 10px 28px rgba(0,0,0,.45); animation:toastIn .18s ease-out; cursor:pointer; }
.toast.ok { border-color:rgba(47,158,110,.6); background:#11241d; }
.toast.err { border-color:rgba(229,72,77,.65); background:#281418; }
.toast-undo { margin-left:auto; padding:3px 9px; font-size:12px; border-radius:7px; background:rgba(59,130,246,.22);
  border:1px solid rgba(59,130,246,.5); color:#fff; flex-shrink:0; }
.toast-undo:hover { background:var(--accent); }
.trash-cnt { background:rgba(245,158,11,.2); color:#fcd34d; border-radius:99px; font-size:11px; padding:0 6px; font-weight:700; }
.draft-badge { display:inline-flex; align-items:center; gap:3px; font-size:10.5px; font-weight:600; padding:1px 6px;
  border-radius:99px; background:rgba(245,158,11,.2); color:#fcd34d; border:1px solid rgba(245,158,11,.4); }
.btn-upscale { background:linear-gradient(180deg, rgba(59,130,246,.22), rgba(37,99,235,.16)); color:#dbeafe;
  border:1px solid rgba(59,130,246,.5); height:32px; padding:0 9px; font-size:12px; font-weight:600; border-radius:8px; white-space:nowrap; }
.btn-upscale:hover { background:var(--accent); color:#fff; border-color:var(--accent); }
.accel-panel { margin-top:14px; padding:12px 14px; background:var(--panel2); border:1px solid var(--border); border-radius:11px; }
.accel-panel h4 { margin:0 0 8px; font-size:13.5px; display:flex; align-items:center; gap:6px; color:var(--text); }
.accel-row { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:7px 0; border-bottom:1px solid rgba(35,45,63,.55); }
.accel-row:last-of-type { border-bottom:none; }
.accel-row label { display:flex; align-items:center; gap:8px; cursor:pointer; font-size:13px; color:var(--text); }
.accel-row .accel-sub { font-size:11.5px; color:var(--muted); margin-top:2px; padding-left:24px; }
.wan-fast-btn { height:28px; padding:0 10px; font-size:12px; border-radius:99px; font-weight:600;
  background:rgba(245,158,11,.14); color:#fde68a; border:1px solid rgba(245,158,11,.42); }
.wan-fast-btn:hover { background:rgba(245,158,11,.26); color:#fff; }
.wan-fast-btn.on { background:rgba(47,158,110,.18); color:#86efac; border-color:rgba(47,158,110,.5); }
@keyframes toastIn { from { transform:translateY(10px); opacity:0; } }
</style></head><body>
<div class="shell">
<aside class="side" id="sidePanel">
  <div class="side-head">
    <div class="side-title">Проекты</div>
    <div class="side-tools">
      <button class="side-collapse projsec-toggle" id="projSecToggle" aria-label="Свернуть список проектов" title="Свернуть список проектов (поиск, проекты и «Архив»)">
        <span data-ico="chevron-down" data-sz="17"></span>
      </button>
      <button class="side-collapse" id="sideToggle" aria-label="Свернуть панель" title="Свернуть панель">
        <span data-ico="chevron-left" data-sz="17"></span>
      </button>
      <button class="addbtn" id="projAdd" aria-label="Создать проект" title="Создать проект">
        <span data-ico="plus" data-sz="18"></span>
      </button>
    </div>
  </div>
  <div class="psearch">
    <span data-ico="search" data-sz="15"></span>
    <input id="projSearch" placeholder="Поиск проектов…" aria-label="Поиск проектов">
  </div>
  <div class="plist" id="projList"></div>
  <div class="archrow" id="archRow" title="Архивные проекты">
    <span class="archico"><span data-ico="archive" data-sz="16"></span></span>
    <span class="atext">Архив</span>
    <span class="archcnt hidden" id="archCnt">0</span>
    <span data-ico="chevron-right" data-sz="15"></span>
  </div>
  <div class="sdiv"></div>
  <div class="side-head2">
    <div class="side-title2">Чаты</div>
    <button class="addbtn2" id="chatAdd3" aria-label="Новый чат" title="Новый чат">
      <span data-ico="plus" data-sz="17"></span>
    </button>
  </div>
  <div class="clist" id="chatList"></div>
  <div class="side-foot">
    <button class="allbtn btn-ic" id="allProjects" style="width:100%"><span data-ico="layout-grid" data-sz="15"></span> Показать все проекты</button>
  </div>
</aside>
<main class="wrap">

<header>
  <div class="brand">
    <div class="logo"><span data-ico="film" data-sz="22"></span></div>
    <div>
      <h1>Animator Studio</h1>
      <div class="sub">Hunyuan 1.5 · 480×480 · игровые анимации с прозрачным фоном</div>
    </div>
  </div>
  <div class="hdr-actions">
    <span class="srvbadge hidden" id="srvBadge" title="Сервер генерации"></span>
    <button class="btn-ghost btn-ic" id="btnStorage" title="Освободить место и корзина удалённых видео"><span data-ico="hard-drive" data-sz="15"></span> Место и корзина <span class="trash-cnt hidden" id="trashBadge">0</span></button>
    <button class="btn-ghost btn-ic" id="btnModels" title="Управление моделями и загрузка с Hugging Face"><span data-ico="box" data-sz="15"></span> Модели</button>
    <button class="btn-ghost btn-ic" id="btnSettings"><span data-ico="settings" data-sz="15"></span> Настройки</button>
    <button class="btn-round btn-ic" id="btnHelp" title="Справка"><span data-ico="help-circle" data-sz="16"></span></button>
  </div>
</header>

<section class="proj-head">
  <h2 id="projTitle"></h2>
  <span class="note" id="genTarget"></span>
  <span style="flex:1"></span>
</section>

<section class="top">
  <div class="panel preview">
    <div class="checker" id="drop">
      <div class="hint" id="dropHint">Перетащите PNG персонажа<br>с прозрачным фоном<br>или кликните для выбора</div>
      <canvas id="charCanvas" width="480" height="480" class="hidden" title="Так картинку увидит модель"></canvas>
      <div class="bgrid-preview hidden" id="batchPreview"></div>
      <button class="close hidden" id="charClear" title="Убрать"><span data-ico="x" data-sz="15"></span></button>
    </div>
    <input type="file" id="file" accept="image/png" class="hidden">
    <div class="batchrow">
      <button type="button" class="btn-outlined btn-ic" id="btnBatch" style="flex:1"><span data-ico="images" data-sz="15"></span> Несколько фото</button>
      <button type="button" class="btn-ghost btn-ic hidden" id="btnCenterImg" title="Автоматически обрезать пустые поля и выровнять персонажа по центру"><span data-ico="crop" data-sz="14"></span> Выровнять</button>
      <button type="button" class="btn-ghost hidden btn-ic" id="batchClear" title="Выйти из пакетного режима"><span data-ico="x" data-sz="15"></span></button>
    </div>
    <div class="slider">
      <div class="srow"><span class="sname">масштаб персонажа</span><span class="sval" id="scaleVal">100%</span></div>
      <input type="range" id="scaleSel" min="40" max="110" step="1" value="100">
    </div>
    <div class="note" style="font-size:12px;line-height:1.4;margin-top:-4px">уменьшите, если анимация не помещается в кадр — по краям появится запас фона; перетащите другой PNG на превью, чтобы заменить</div>
    <select id="existing"><option value="">…или выбрать из готовых в inputs</option></select>
    <div class="endtitle">последний кадр <span class="note">(опционально — переход «от → до»: шипы, двери, сундуки)</span></div>
    <div class="checker end" id="endDrop">
      <div class="hint" id="endHint">Перетащите PNG конечного состояния<br>или кликните для выбора</div>
      <img id="endImg" class="hidden" alt="последний кадр">
      <button class="close hidden" id="endClear" title="Убрать"><span data-ico="x" data-sz="14"></span></button>
    </div>
    <input type="file" id="endFile" accept="image/png" class="hidden">
  </div>

  <div class="panel settings">
    <div class="pset-bar">
      <h2>Анимации<span class="selcnt" id="presetCnt"></span></h2>
      <span class="spacer"></span>
      <button type="button" class="fchip active" data-pfilter="all">Все</button>
      <button type="button" class="fchip" data-pfilter="loop">Циклы</button>
      <button type="button" class="fchip" data-pfilter="oneshot">1×</button>
      <button type="button" class="fchip" data-pfilter="mine">Мои</button>
      <button type="button" class="fchip" id="btnNewPreset" title="Создать свой постоянный пресет"><span data-ico="plus" data-sz="13"></span> Пресет</button>
      <button type="button" class="fchip hidden" id="btnResetPresets" title="Оставить только одну анимацию"><span data-ico="x" data-sz="13"></span> Сбросить</button>
    </div>
    <div class="packbar" id="packBar">
      <span><span data-ico="package" data-sz="13"></span> Готовые наборы:</span>
      <button type="button" class="packbtn" data-pack="basic" title="Стояние, ходьба, бег, атака, смерть">Базовый (5)</button>
      <button type="button" class="packbtn" data-pack="combat" title="Стояние, атака, урон, блок, рывок, смерть">Боевой (6)</button>
      <button type="button" class="packbtn" data-pack="platformer" title="Стояние, ходьба, бег, прыжок, падение, присед">Платформер (6)</button>
    </div>
    <div class="presets" id="presets" title="Клик включает/выключает анимацию — можно выбрать несколько; карандаш открывает текст пресета"></div>

    <div class="prompt-summary-bar hidden" id="customRow">
      <div class="psb-info">
        <div class="psb-top"><span data-ico="pen-tool" data-sz="14"></span> <span>Свои промпты чата</span> <span class="chip" id="psBarCount">0</span></div>
        <div class="psb-prev" id="psBarPreview">Нажмите «Редактор промптов», чтобы добавить описания анимаций</div>
      </div>
      <button type="button" class="btn-primary btn-ic" id="btnPrompts"><span data-ico="maximize-2" data-sz="14"></span> Редактор промптов</button>
    </div>

    <div class="form-row">
      <div class="slider" style="min-width:190px;flex:1 1 320px">
        <div class="srow"><span class="sname">ракурс камеры</span></div>
        <div class="seg wrap" id="viewSeg">
          <button type="button" data-view="auto" class="active btn-ic" title="Сохранить исходный ракурс персонажа как на референсе"><span data-ico="scan" data-sz="13"></span> Авто</button>
          <button type="button" data-view="front" class="btn-ic" title="Анфас, лицом к камере"><span data-ico="user" data-sz="13"></span> Анфас</button>
          <button type="button" data-view="side" class="btn-ic" title="Строгий вид сбоку (2D-платформер)"><span data-ico="move-horizontal" data-sz="13"></span> Профиль</button>
          <button type="button" data-view="iso" class="btn-ic" title="Изометрия / 3/4"><span data-ico="box" data-sz="13"></span> 3/4 Изо</button>
          <button type="button" data-view="top" class="btn-ic" title="Вид сверху (top-down)"><span data-ico="compass" data-sz="13"></span> Сверху</button>
        </div>
      </div>
      <div class="slider" style="min-width:0;flex:0 0 auto">
        <div class="srow"><span class="sname">качество / скорость</span></div>
        <div class="seg" id="qualitySeg">
          <button type="button" data-quality="draft" class="btn-ic" title="Быстрый черновик 320×320 и меньше шагов (~2.5× быстрее) — удобно проверять идею, потом в 1 клик дорендерить в 480px"><span data-ico="zap" data-sz="13"></span> Черновик 320px</button>
          <button type="button" data-quality="final" class="active btn-ic" title="Полное финальное качество 480×480 и все шаги"><span data-ico="sparkles" data-sz="13"></span> Финал 480px</button>
        </div>
      </div>
    </div>
    <div class="form-row">
      <div class="slider" style="flex:1 1 170px">
        <div class="srow"><span class="sname">длительность</span><span class="sval" id="lengthVal">4 с</span></div>
        <input type="range" id="lengthSel" min="0.5" max="5" step="0.5" value="4">
      </div>
      <div class="slider" style="min-width:0;flex:0 0 auto">
        <div class="srow"><span class="sname">цвет фона</span></div>
        <div class="seg" id="bgSeg">
          <button type="button" data-bg="green" class="active btn-ic"><span class="cdot green"></span> Зелёный</button>
          <button type="button" data-bg="blue" class="btn-ic"><span class="cdot blue"></span> Синий</button>
          <button type="button" data-bg="magenta" class="btn-ic"><span class="cdot magenta"></span> Пурпур</button>
        </div>
      </div>
      <label class="chkrow" title="Привязать последний кадр к первому для бесшовного цикла">
        <input type="checkbox" id="loopChk"> <span data-ico="repeat" data-sz="14"></span> зациклить
      </label>
    </div>
    <div class="form-row">
      <div class="slider" style="min-width:150px;flex:1">
        <div class="srow"><span class="sname">модель / движок видео</span></div>
        <div class="engine-wrap">
          <div class="seg wrap" id="engineSeg"></div>
          <button type="button" class="btn-ghost btn-ic" id="btnAddHfQuick" title="Скачать и привязать любую модель или LoRA по ссылке Hugging Face"><span data-ico="plus" data-sz="14"></span> С Hugging Face</button>
        </div>
        <div class="model-note-row hidden" id="wanNote"></div>
        <div class="adv-box hidden" id="gpuAdvisor"></div>
      </div>
    </div>
    <div class="form-row">
      <label class="field">Seed
        <span class="seedrow">
          <input id="seed" type="number" value="19092026" style="width:118px">
          <button class="dice btn-ic" id="dice" title="Случайное значение в поле"><span data-ico="dices" data-sz="16"></span></button>
          <label class="chkrow"><input type="checkbox" id="seedRnd" checked> случайный</label>
        </span></label>
      <label class="field" title="Столько видео сделать на каждую выбранную анимацию и промпт">генераций
        <input id="repeatCnt" type="number" min="1" max="50" step="1" value="1" style="width:68px"></label>
      <button class="btn-primary btn-ic" id="go" disabled><span data-ico="play" data-sz="15"></span> Добавить в очередь</button>
      <span class="totvids" id="totalVideos"></span>
    </div>
    <div class="form-row">
      <label class="field" style="flex:1;min-width:260px">папка вывода
        <span class="seedrow" style="flex:1">
          <input id="outDir" style="flex:1;min-width:200px" title="Куда переносить готовые прогоны">
          <button class="dice btn-ic" id="pickDir" title="Выбрать папку"><span data-ico="folder-open" data-sz="16"></span></button>
        </span></label>
      <label class="chkrow" id="sdRow" title="ПК выключится, когда все задачи очереди завершатся">
        <input type="checkbox" id="sdChk"> <span data-ico="power" data-sz="14"></span> выключить ПК после очереди</label>
    </div>
  </div>
</section>

<section class="panel">
  <div class="qtabs">
    <button class="qtab active btn-ic" id="tabQueue"><span data-ico="clock" data-sz="14"></span> Очередь <span class="cnt zero" id="cntQueue">0</span></button>
    <button class="qtab btn-ic" id="tabDone"><span data-ico="check" data-sz="14"></span> Готово <span class="cnt zero" id="cntDone">0</span></button>
    <span class="qeta hidden" id="queueEta"></span>
    <span class="spacer"></span>
    <button class="fchip" id="btnNotifyToggle" title="Звук и уведомление браузера при завершении очереди"><span data-ico="bell" data-sz="13"></span> Оповещать</button>
    <button class="btn-ghost btn-ic hidden" id="btnRetryFailed" title="Повторно запустить все задачи с ошибкой"><span data-ico="rotate-ccw" data-sz="14"></span> Повторить ошибки</button>
    <button class="btn-cancel btn-ic hidden" id="btnCancelAll" title="Прервать текущую и убрать все задачи из очереди"><span data-ico="square" data-sz="13"></span> Отменить все</button>
    <button class="btn-ghost btn-ic" id="btnClear"><span data-ico="trash" data-sz="14"></span> Очистить завершённые</button>
  </div>
  <div id="queueList"></div>
</section>

<div class="res-head">
  <h2 id="resTitle">Последние результаты</h2>
  <button class="linkish hidden" id="chatBack">← все чаты проекта</button>
  <button class="linkish hidden btn-ic" id="favZip" title="Скачать одним архивом все прогоны, помеченные избранным"><span data-ico="download" data-sz="14"></span> Избранное · ZIP</button>
  <button class="linkish" id="showAll">Показать все →</button>
</div>
<div class="res-toolbar" id="resToolbar">
  <button type="button" class="fchip" id="fFavOnly"><span data-ico="heart" data-sz="13"></span> Только избранное</button>
  <select id="fPreset" title="Фильтр по анимации"><option value="">Все анимации</option></select>
  <select id="fModel" title="Фильтр по модели"><option value="">Все модели</option></select>
  <select id="fTag" title="Фильтр по тегу"><option value="">Все теги</option></select>
  <input id="fSearch" class="rsearch" placeholder="Поиск по имени, промпту, заметке…">
  <button type="button" class="fchip" id="btnCompareMode" title="Выберите 2 видео для синхронного сравнения бок о бок"><span data-ico="columns" data-sz="13"></span> Сравнить 2</button>
</div>
<div class="grid" id="resGrid"></div>

<section class="panel hidden" id="loopPanel">
  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;gap:8px;flex-wrap:wrap">
    <h2 style="margin:0;font-size:15px" class="btn-ic"><span data-ico="scissors" data-sz="16"></span> Игровой цикл и экспорт · <span id="loopRunName" style="color:var(--muted);font-weight:400"></span></h2>
    <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
      <div class="bd-bar" id="loopBackdropBar" title="Фон проверки краёв при удалении хромакея">
        <span class="note" style="font-size:11.5px">Фон проверки:</span>
        <button type="button" class="fchip active" data-bd="bg-check">Шахматка</button>
        <button type="button" class="fchip" data-bd="bg-dark">Чёрный</button>
        <button type="button" class="fchip" data-bd="bg-light">Белый</button>
        <button type="button" class="fchip" data-bd="bg-game">Игровой</button>
      </div>
      <button type="button" class="btn-ghost btn-ic" id="loopPreviewBtn" style="padding:5px 10px;font-size:12.5px"><span data-ico="play" data-sz="14"></span> Предпросмотр цикла</button>
      <button type="button" class="btn-ghost btn-ic" id="loopCloseBtn" style="padding:5px 8px" title="Закрыть панель цикла" aria-label="Закрыть панель цикла"><span data-ico="x" data-sz="15"></span></button>
    </div>
  </div>
  <div id="loopSuggest" class="qstat"></div>
  <div class="seam" style="flex-wrap:wrap;align-items:flex-start">
    <div><div class="note" id="seamALabel">первый кадр цикла</div><img id="seamA"></div>
    <div><div class="note" id="seamBLabel">кадр сразу после цикла (должен совпадать)</div><img id="seamB"></div>
    <div class="seam-live hidden" id="seamLiveWrap">
      <div style="display:flex;align-items:center;gap:8px">
        <span class="note" id="seamLiveLabel">живой цикл</span>
        <label class="chkrow" style="padding:2px 7px;font-size:11.5px" title="Показать удаление фона прямо в превью (сравнение до/после)"><input type="checkbox" id="seamKeyChk" checked> убрать фон</label>
      </div>
      <canvas id="seamLiveCanvas" class="bg-check" width="210" height="210"></canvas>
    </div>
  </div>
  <div class="loopgrid">
    <div class="slider" style="min-width:190px">
      <div class="srow"><span class="sname">начало цикла</span><span class="sval" id="expStartVal">от 0</span></div>
      <input type="range" id="expStart" min="0" max="96" step="1" value="0">
    </div>
    <div class="slider" style="min-width:190px">
      <div class="srow"><span class="sname">конец цикла</span><span class="sval" id="expEndVal">до 97</span></div>
      <input type="range" id="expEnd" min="1" max="97" step="1" value="97">
    </div>
    <div class="slider" style="min-width:170px">
      <div class="srow"><span class="sname">шаг кадров</span><span class="sval" id="expStrideVal">шаг 2 · 12 fps</span></div>
      <input type="range" id="expStride" min="1" max="6" step="1" value="2">
    </div>
    <div class="slider" style="min-width:160px">
      <div class="srow"><span class="sname">порог хромакея</span><span class="sval" id="expTolVal">0.08</span></div>
      <input type="range" id="expTol" min="0.02" max="0.25" step="0.01" value="0.08">
    </div>
    <label class="field">размер клетки
      <select id="expCellSize">
        <option value="0">Оригинал (480px)</option>
        <option value="256">256×256</option>
        <option value="128">128×128</option>
        <option value="64">64×64</option>
      </select>
    </label>
    <label class="field">формат атласа
      <select id="expFormat">
        <option value="standard">Standard JSON</option>
        <option value="phaser">Godot / Phaser JSON</option>
        <option value="unity">Unity Sprite JSON</option>
      </select>
    </label>
    <label class="chkrow" style="height:36px" title="Обрезать лишние прозрачные поля по общему контуру всех кадров (без дрожания)">
      <input type="checkbox" id="expTrim"> авто-тримминг
    </label>
    <label class="field">имя экспорта <input id="expName" style="width:200px"></label>
    <button class="btn-primary btn-ic" id="expGo"><span data-ico="download" data-sz="15"></span> Экспортировать цикл</button>
  </div>
  <div class="qstat" id="expStatus"></div>
  <div id="expResult" class="hidden" style="margin-top:12px">
    <video id="expLoopVideo" controls loop muted style="width:420px;border-radius:6px;background:#000"></video><br>
    <img class="wide bg-check" id="expPreview" style="border-radius:8px;padding:6px"><br>
    <img class="wide bg-check" id="expAtlas" style="margin-top:10px;border-radius:8px;padding:6px">
    <div style="margin-top:8px">
      <button class="btn-ghost btn-ic" id="expOpen"><span data-ico="folder-open" data-sz="14"></span> Открыть папку</button>
      <span class="path" id="expPath" style="margin-left:10px"></span></div>
  </div>
</section>

</main>
</div>

<div class="sdbanner hidden" id="sdBanner">
  <span id="sdText"></span>
  <button class="btn-ghost" id="sdCancel">Отменить</button>
</div>

<div class="toast-wrap" id="toastWrap"></div>

<div class="modal hidden" id="playerModal">
  <div class="mbox" style="max-width:680px;width:min(94vw,680px)">
    <div class="pnav">
      <h3 id="playerTitle" style="margin:0;flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></h3>
      <div style="display:flex;gap:5px;align-items:center">
        <button class="btn-ghost btn-ic" id="playerPrev" style="padding:4px 8px" title="Предыдущее видео ([)"><span data-ico="chevron-left" data-sz="15"></span></button>
        <button class="btn-ghost btn-ic" id="playerNext" style="padding:4px 8px" title="Следующее видео (])"><span data-ico="chevron-right" data-sz="15"></span></button>
        <button class="mclose" data-close style="position:static;margin-left:4px"><span data-ico="x" data-sz="18"></span></button>
      </div>
    </div>
    <video id="playerVideo" controls loop autoplay muted playsinline></video>
    <div class="pbar">
      <button class="btn-ghost btn-ic" id="pStepBack" title="Кадр назад (←)"><span data-ico="step-back" data-sz="14"></span></button>
      <button class="btn-ghost btn-ic" id="pPlayPause" title="Пауза / Воспроизведение (Space)"><span data-ico="pause" data-sz="14"></span></button>
      <button class="btn-ghost btn-ic" id="pStepFwd" title="Кадр вперёд (→)"><span data-ico="step-forward" data-sz="14"></span></button>
      <span style="width:1px;height:18px;background:var(--border);margin:0 2px"></span>
      <button class="btn-ghost spd" data-spd="0.25">0.25×</button>
      <button class="btn-ghost spd" data-spd="0.5">0.5×</button>
      <button class="btn-ghost spd active" data-spd="1">1×</button>
      <button class="btn-ghost spd" data-spd="1.5">1.5×</button>
      <span class="spacer"></span>
      <button class="btn-ghost btn-ic" id="pFavBtn" title="В избранное"><span data-ico="heart" data-sz="14"></span></button>
      <button class="btn-primary btn-ic hidden" id="pUpscaleBtn" title="Дорендерить этот же прогон в полном качестве 480×480 с тем же seed"><span data-ico="sparkles" data-sz="14"></span> В 480px</button>
      <button class="btn-ghost btn-ic" id="pUseFormBtn" title="Подставить промпт и параметры в форму"><span data-ico="clipboard" data-sz="14"></span> В форму</button>
      <button class="btn-ghost btn-ic" id="pLoopBtn" title="Открыть редактор цикла"><span data-ico="scissors" data-sz="14"></span> Цикл</button>
      <button class="btn-ghost btn-ic" id="pRerunBtn" title="Запустить снова"><span data-ico="rotate-ccw" data-sz="14"></span></button>
      <button class="btn-ghost btn-ic" id="pZipBtn" title="Скачать ZIP"><span data-ico="download" data-sz="14"></span></button>
    </div>
    <div class="pmeta-box" id="pMetaBox">
      <div class="pmeta-tags" id="pQuickTags">
        <span class="note" style="font-size:11.5px;display:inline-flex;align-items:center;gap:4px"><span data-ico="tag" data-sz="12"></span> Теги:</span>
        <button type="button" class="fchip" data-qtag="в игру">в игру</button>
        <button type="button" class="fchip" data-qtag="финал">финал</button>
        <button type="button" class="fchip" data-qtag="переделать">переделать</button>
        <button type="button" class="fchip" data-qtag="тест">тест</button>
        <input id="pCustomTag" placeholder="+ свой тег (Enter)" style="width:130px;padding:3px 8px;font-size:11.5px">
      </div>
      <div class="pmeta-row">
        <input id="pNoteIn" maxlength="300" placeholder="Заметка к варианту (например: «хорошая походка, чуть поправить руки»)…">
        <button type="button" class="btn-ghost btn-ic" id="pMetaSave" style="padding:5px 10px;font-size:12px"><span data-ico="save" data-sz="13"></span> Сохранить</button>
      </div>
    </div>
    <div class="mrow">
      <span class="path" id="playerPath"></span>
      <button class="btn-ghost btn-ic" id="playerOpen"><span data-ico="folder-open" data-sz="14"></span> Открыть папку</button>
    </div>
  </div>
</div>

<div class="modal hidden" id="storageModal" style="z-index:248">
  <div class="mbox wide" style="max-width:740px">
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px">
      <h3 style="margin:0" class="btn-ic"><span data-ico="hard-drive" data-sz="17"></span> Место на диске и корзина</h3>
      <button class="mclose" data-close style="position:static"><span data-ico="x" data-sz="18"></span></button>
    </div>
    <div class="mtabs">
      <button type="button" class="mtab active btn-ic" id="sTabClean"><span data-ico="hard-drive" data-sz="14"></span> Освободить место</button>
      <button type="button" class="mtab btn-ic" id="sTabTrash"><span data-ico="trash" data-sz="14"></span> Корзина <span id="sTrashTabCnt"></span></button>
    </div>
    <div class="mbody-scroll">
      <div id="sPaneClean"></div>
      <div id="sPaneTrash" class="hidden"></div>
    </div>
  </div>
</div>

<div class="modal hidden" id="compareModal" style="z-index:245">
  <div class="mbox wide">
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px">
      <h3 style="margin:0" class="btn-ic"><span data-ico="columns" data-sz="17"></span> Сравнение анимаций</h3>
      <button class="mclose" data-close style="position:static"><span data-ico="x" data-sz="18"></span></button>
    </div>
    <div class="cmp-grid" id="cmpGrid"></div>
    <div class="pbar" style="margin-top:12px">
      <button class="btn-primary btn-ic" id="cmpPlayToggle" style="padding:6px 14px"><span data-ico="pause" data-sz="14"></span> Пауза</button>
      <button class="btn-ghost btn-ic" id="cmpRestart"><span data-ico="rotate-ccw" data-sz="14"></span> Сначала</button>
      <button class="btn-ghost cspd" data-cspd="0.25">0.25×</button>
      <button class="btn-ghost cspd" data-cspd="0.5">0.5×</button>
      <button class="btn-ghost cspd active" data-cspd="1">1×</button>
    </div>
  </div>
</div>

<div class="modal hidden" id="presetEditModal" style="z-index:255">
  <div class="mbox" style="max-width:600px;width:94vw">
    <button class="mclose" data-close><span data-ico="x" data-sz="18"></span></button>
    <h3 id="peModalTitle">Пресет анимации</h3>
    <div class="hf-grid" style="margin-bottom:8px">
      <label class="field">ID (латиница)<input id="peId" placeholder="например sword_combo"></label>
      <label class="field">Название<input id="peName" placeholder="например Комбо мечом"></label>
    </div>
    <div class="hf-grid" style="margin-bottom:8px">
      <label class="field">Короткое описание<input id="peDesc" placeholder="например серия из двух ударов"></label>
      <label class="field" style="justify-content:flex-end">
        <span style="display:flex;align-items:center;gap:6px;padding-bottom:6px"><input type="checkbox" id="peOneshot" style="min-width:auto"> Одноразовая анимация (1×)</span>
      </label>
    </div>
    <label class="field" style="width:100%">Текст промпта (поддерживаются плейсхолдеры <code>{view_pose}</code>, <code>{view_camera}</code>, <code>{chroma}</code>)
      <textarea id="peText" rows="6" style="width:100%;background:var(--input);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:inherit;font-size:13px"></textarea>
    </label>
    <div class="mrow">
      <div style="display:flex;gap:6px">
        <button type="button" class="btn-ghost btn-ic" id="peCopyToPrompt"><span data-ico="pen-tool" data-sz="14"></span> Взять в свой промпт</button>
        <button type="button" class="btn-cancel btn-ic hidden" id="peDelete"><span data-ico="trash" data-sz="14"></span> Удалить</button>
      </div>
      <button type="button" class="btn-primary btn-ic" id="peSave"><span data-ico="save" data-sz="14"></span> Сохранить пресет</button>
    </div>
  </div>
</div>

<div class="modal hidden" id="modeModal" style="z-index:250">
  <div class="mbox" style="max-width:800px;width:94vw">
    <h3 style="font-size:19px;margin-bottom:14px">Где генерировать анимации?</h3>
    <div class="modegrid">
      <button class="modecard" id="modeLocal">
        <span class="mc-ic"><span data-ico="server" data-sz="32"></span></span>
        <span class="mc-t">Этот компьютер</span>
        <span class="mc-d">Генерация на этом ПК — нужна видеокарта NVIDIA</span>
      </button>
      <div class="modecard remote">
        <span class="mc-ic"><span data-ico="link" data-sz="32"></span></span>
        <span class="mc-t">Другой компьютер</span>
        <span class="mc-d">Подключиться к ПК с видеокартой</span>
        <div class="moderow">
          <input id="modeHost" placeholder="192.168.1.122" style="flex:1">
          <button class="btn-primary" id="modeConnect">Подключить</button>
        </div>
        <button class="btn-ghost btn-ic" id="modeScan" style="margin-top:8px"><span data-ico="search" data-sz="14"></span> Найти компьютеры в сети</button>
        <div id="scanResults" style="margin-top:8px"></div>
        <div class="qstat"><span class="err" id="modeErr"></span></div>
      </div>
    </div>
  </div>
</div>

<div class="modal hidden" id="pinModal" style="z-index:300">
  <div class="mbox" style="max-width:340px;width:90vw">
    <h3>Подключение к серверу</h3>
    <div class="note" style="margin-bottom:8px">Введите PIN-код сервера</div>
    <div class="note" id="pinHint" style="margin-bottom:8px;color:var(--muted)"></div>
    <input id="pinInput" type="password" style="width:100%" autocomplete="off">
    <div class="qstat"><span class="err" id="pinErr"></span></div>
    <div class="mrow"><span></span><button class="btn-primary" id="pinOk">Войти</button></div>
  </div>
</div>

<div class="modal hidden" id="setupModal" style="z-index:200">
  <div class="mbox" style="max-width:620px;width:92vw">
    <button class="mclose" data-close title="Закрыть и вернуться позже"><span data-ico="x" data-sz="18"></span></button>
    <h3 id="setupTitle">Первоначальная настройка</h3>
    <div id="setupBody"></div>
  </div>
</div>

<div class="modal hidden" id="nameModal">
  <div class="mbox" style="max-width:380px;width:90vw">
    <button class="mclose" data-close><span data-ico="x" data-sz="18"></span></button>
    <h3 id="nameModalTitle"></h3>
    <input id="nameModalInput" style="width:100%" maxlength="60">
    <div class="mrow"><span></span><button class="btn-primary" id="nameModalOk">Сохранить</button></div>
  </div>
</div>

<div class="modal hidden" id="helpModal">
  <div class="mbox" style="max-width:640px;width:94vw">
    <button class="mclose" data-close><span data-ico="x" data-sz="18"></span></button>
    <h3>Как пользоваться</h3>
    <ul>
      <li>Перетащите PNG персонажа с прозрачным фоном (или выберите из inputs). Можно добавить пакет из нескольких картинок.</li>
      <li>Выберите одну или несколько анимаций. Наведите на карточку пресета и нажмите карандаш, чтобы посмотреть/изменить текст пресета или взять его в свой промпт; кнопка «+ Пресет» создаёт новый постоянный пресет.</li>
      <li>В «Своём описании» редактор открыт прямо в панели настроек: используйте чипы-модификаторы, переключатель ракурса (Авто / Анфас / Профиль / 3/4 / Сверху), авто-стабилизацию и библиотеку шаблонов. Промпты сохраняются на сервере за каждым чатом.</li>
      <li>Модели можно выбирать и скачивать через «Модели» — в том числе искать на Hugging Face или вставлять прямые ссылки на репозитории/файлы и LoRA.</li>
      <li>В результатах работают фильтры (избранное, модель, пресет, поиск) и сравнение 2 видео бок о бок. В плеере доступны замедление (0.25×–1.5×), покадровая перемотка (←/→), перелистывание ([ / ]) и кнопка «В форму».</li>
      <li>В «Игровом цикле» ползунки обновляют кадры шва в реальном времени, есть живой предпросмотр цикла, порог хромакея, авто-тримминг, выбор размера клетки и экспорт JSON под Godot/Phaser/Unity.</li>
    </ul>
  </div>
</div>

<div class="modal hidden" id="settingsModal">
  <div class="mbox">
    <button class="mclose" data-close><span data-ico="x" data-sz="18"></span></button>
    <h3>Настройки</h3>
    <div class="kv" id="settingsBody"></div>
  </div>
</div>

<div class="modal hidden" id="modelsModal" style="z-index:240">
  <div class="mbox wide">
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px">
      <h3 style="margin:0" class="btn-ic"><span data-ico="box" data-sz="17"></span> Модели и Hugging Face</h3>
      <button class="mclose" data-close style="position:static"><span data-ico="x" data-sz="18"></span></button>
    </div>
    <div class="mtabs">
      <button type="button" class="mtab active btn-ic" id="mTabList"><span data-ico="layers" data-sz="14"></span> Модели и каталог</button>
      <button type="button" class="mtab btn-ic" id="mTabHf"><span data-ico="globe" data-sz="14"></span> Поиск и ссылка Hugging Face</button>
    </div>
    <div class="mbody-scroll">
      <div id="mPaneList">
        <div id="modelsListBody"></div>
        <div id="lorasListBody" style="margin-top:14px"></div>
      </div>
      <div id="mPaneHf" class="hidden">
        <div class="note" style="margin-bottom:6px">Найдите модель на Hugging Face или вставьте готовую ссылку на репозиторий / файл <code style="color:#9ec1f8">.safetensors</code> / <code style="color:#9ec1f8">.gguf</code>:</div>
        <div class="hf-row" style="margin-bottom:6px">
          <input id="hfSearchInput" placeholder="Поиск по Hugging Face (например Wan 2.2, HunyuanVideo, LTX-Video, Wan LoRA)…">
          <button type="button" class="btn-ghost btn-ic" id="hfSearchBtn" style="padding:7px 14px"><span data-ico="search" data-sz="14"></span> Найти</button>
        </div>
        <div class="modchips" id="hfQuickQueries" style="margin-bottom:8px">
          <button type="button" class="modchip" data-hfq="Comfy-Org Wan_2.2">Comfy-Org Wan 2.2</button>
          <button type="button" class="modchip" data-hfq="Comfy-Org HunyuanVideo">HunyuanVideo</button>
          <button type="button" class="modchip" data-hfq="Wan2.2 lightx2v lora">Wan 2.2 LoRA (ускорение)</button>
          <button type="button" class="modchip" data-hfq="LTX-Video">LTX-Video</button>
          <button type="button" class="modchip" data-hfq="Wan 2.2 gguf">Wan 2.2 GGUF</button>
        </div>
        <div id="hfSearchResults" class="hf-sres hidden"></div>
        <div class="hf-row">
          <input id="hfUrl" placeholder="https://huggingface.co/owner/repo или прямая ссылка на .safetensors / .gguf">
          <button type="button" class="btn-primary btn-ic" id="hfInspectBtn" style="padding:8px 16px"><span data-ico="search" data-sz="14"></span> Проверить</button>
        </div>
        <details style="margin-bottom:8px">
          <summary class="note" style="cursor:pointer;user-select:none">Hugging Face токен (для закрытых / gated моделей) <span id="hfTokStatus"></span></summary>
          <div class="hf-row" style="margin-top:6px;margin-bottom:0">
            <input id="hfToken" type="password" placeholder="hf_xxxxxxxxxxxxxxxxxxxxxxxx" autocomplete="off">
            <button type="button" class="btn-ghost" id="hfTokenSave">Сохранить токен</button>
          </div>
        </details>
        <div class="qstat"><span class="err" id="hfErr"></span></div>
        <div id="hfResult" class="hidden"></div>
      </div>
    </div>
  </div>
</div>

<div class="modal hidden" id="modelEditModal" style="z-index:260">
  <div class="mbox" style="max-width:540px;width:92vw">
    <button class="mclose" data-close><span data-ico="x" data-sz="18"></span></button>
    <h3 id="modelEditTitle">Настройка модели</h3>
    <div id="modelEditBody"></div>
  </div>
</div>

<div class="busy-wrap" id="busyWrap" aria-hidden="true">
  <div class="busy-box">
    <div class="busy-spin"></div>
    <div class="busy-text" id="busyText">Обработка…</div>
  </div>
</div>

<div class="spanel-wrap hidden" id="promptWrap">
  <aside class="spanel prompt-studio" role="dialog" aria-label="Редактор промптов">
    <div class="ps-head">
      <h3><span data-ico="pen-tool" data-sz="17"></span> Редактор промптов</h3>
      <span class="ps-chat-badge" id="psChatBadge">Текущий чат</span>
      <span class="note" id="promptSyncNote" style="font-size:12px"></span>
      <span class="spacer"></span>
      <button type="button" class="mclose" id="promptCloseX" style="position:static" title="Закрыть (Esc)"><span data-ico="x" data-sz="18"></span></button>
    </div>
    <div class="ps-body">
      <div class="ps-main">
        <div class="ps-sec">
          <div class="ps-sec-title">
            <span>Быстрые модификаторы (добавляются в активный промпт)</span>
          </div>
          <div class="modchips" id="modChips" style="margin-bottom:0"></div>
        </div>
        <div class="ps-sec" style="flex:1">
          <div class="ps-sec-title">
            <span>Варианты промптов этого чата</span>
            <span class="note" style="text-transform:none;letter-spacing:0;font-weight:400;font-size:11.5px">каждый включённый вариант сгенерирует отдельное видео</span>
          </div>
          <div id="inlinePromptList"></div>
          <button type="button" class="padd btn-ic" id="btnInlineAddPrompt" style="justify-content:center;gap:6px"><span data-ico="plus" data-sz="14"></span> Добавить вариант промпта</button>
        </div>
      </div>
      <div class="ps-side">
        <div class="ps-sec">
          <div class="ps-sec-title"><span>Ракурс камеры</span></div>
          <div class="seg wrap" id="psViewSeg">
            <button type="button" data-view="auto" class="active btn-ic"><span data-ico="scan" data-sz="13"></span> Авто</button>
            <button type="button" data-view="front" class="btn-ic"><span data-ico="user" data-sz="13"></span> Анфас</button>
            <button type="button" data-view="side" class="btn-ic"><span data-ico="move-horizontal" data-sz="13"></span> Профиль</button>
            <button type="button" data-view="iso" class="btn-ic"><span data-ico="box" data-sz="13"></span> 3/4 Изо</button>
            <button type="button" data-view="top" class="btn-ic"><span data-ico="compass" data-sz="13"></span> Сверху</button>
          </div>
        </div>
        <div class="ps-sec">
          <div class="ps-sec-title"><span>Стабилизация и защита фона</span></div>
          <label class="chkrow" style="width:100%;justify-content:flex-start" title="Автоматически добавляет защиту внешности персонажа, статичной камеры, постоянного масштаба и хромакей-фона">
            <input type="checkbox" id="stabilizeChk" checked> <span data-ico="lock" data-sz="13"></span> Стабилизировать персонажа и камеру
          </label>
        </div>
        <div class="ps-sec">
          <div class="ps-sec-title"><span>Негативный промпт (чего избегать)</span></div>
          <textarea id="negPromptIn" rows="2" placeholder="например: camera movement, zoom, extra limbs, blur, shadows"></textarea>
          <div class="note hidden" id="negCfgHint" style="font-size:11.5px;line-height:1.4"></div>
        </div>
        <div class="ps-sec">
          <div class="ps-sec-title">
            <span><span data-ico="eye" data-sz="12"></span> Итоговый запрос к модели</span>
          </div>
          <div class="prompt-preview" id="finalPromptPreview" style="margin-top:0;max-height:150px"></div>
        </div>
        <div class="ps-sec" style="flex:1;min-height:160px">
          <div class="ps-sec-title">
            <span><span data-ico="book" data-sz="12"></span> Общая библиотека шаблонов <span id="libCnt"></span></span>
          </div>
          <input id="libSearchIn" placeholder="Поиск по библиотеке…" style="height:30px;font-size:12px">
          <div class="lib-list" id="promptLibList" style="max-height:none;flex:1;min-height:110px;margin-top:2px"></div>
        </div>
      </div>
    </div>
    <div class="ps-foot">
      <span class="note" id="psSummary" style="font-size:12.5px"></span>
      <div style="display:flex;gap:8px">
        <button type="button" class="btn-ghost" id="promptCancel">Закрыть</button>
        <button type="button" class="btn-primary btn-ic" id="promptSave"><span data-ico="check" data-sz="14"></span> Сохранить и закрыть</button>
      </div>
    </div>
  </aside>
</div>

<div class="spanel-wrap hidden" id="imgWrap">
  <aside class="spanel" role="dialog" aria-label="Изображения">
    <div class="spanel-title">Изображения <span class="icount" id="imgCount"></span></div>
    <div class="spanel-scroll">
      <div class="bdrop" id="batchDrop" role="button" tabindex="0">
        <div class="hint" id="bdropHint">Перетащите изображения сюда<br>или кликните для выбора</div>
        <div class="note">PNG, JPG, JPEG, WEBP · можно выбрать сразу много</div>
      </div>
      <input type="file" id="batchFile" multiple accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp" class="hidden">
      <div class="bgrid" id="batchGrid"></div>
      <button type="button" class="padd" id="imgAddMore">Добавить ещё изображений</button>
    </div>
    <div class="spanel-actions">
      <button type="button" class="sp-cancel" id="imgCancel">Отмена</button>
      <button type="button" class="sp-save" id="imgSave">Сохранить</button>
    </div>
  </aside>
</div>

<script>
const $ = id => document.getElementById(id);

// — Lucide SVG icon pack (vector, 100% offline) —
const ICONS = {
  'plus': '<path d="M12 5v14M5 12h14"/>',
  'x': '<path d="M18 6 6 18M6 6l12 12"/>',
  'check': '<path d="M20 6 9 17l-5-5"/>',
  'search': '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
  'settings': '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"/>',
  'help-circle': '<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><path d="M12 17h.01"/>',
  'chevron-left': '<path d="m15 18-6-6 6-6"/>',
  'chevron-right': '<path d="m9 18 6-6-6-6"/>',
  'chevron-down': '<path d="m6 9 6 6 6-6"/>',
  'more-vertical': '<circle cx="12" cy="5" r="1.5" fill="currentColor" stroke="none"/><circle cx="12" cy="12" r="1.5" fill="currentColor" stroke="none"/><circle cx="12" cy="19" r="1.5" fill="currentColor" stroke="none"/>',
  'more-horizontal': '<circle cx="5" cy="12" r="1.5" fill="currentColor" stroke="none"/><circle cx="12" cy="12" r="1.5" fill="currentColor" stroke="none"/><circle cx="19" cy="12" r="1.5" fill="currentColor" stroke="none"/>',
  'archive': '<rect x="2" y="4" width="20" height="5" rx="1"/><path d="M4 9v9a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9M10 13h4"/>',
  'archive-restore': '<rect x="2" y="4" width="20" height="5" rx="1"/><path d="M4 9v9a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9"/><path d="m9 14 3-3 3 3M12 11v6"/>',
  'message-square': '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
  'layout-grid': '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  'film': '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="M7 4v16M17 4v16M2 9h5M2 15h5M17 9h5M17 15h5"/>',
  'box': '<path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5M12 22V12"/>',
  'layers': '<path d="m12 2 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5"/><path d="m3 17 9 5 9-5"/>',
  'globe': '<circle cx="12" cy="12" r="10"/><path d="M2 12h20"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>',
  'play': '<polygon points="6 4 20 12 6 20 6 4"/>',
  'pause': '<rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/>',
  'square': '<rect x="5" y="5" width="14" height="14" rx="2"/>',
  'step-back': '<line x1="6" y1="5" x2="6" y2="19"/><polygon points="18 5 8 12 18 19 18 5"/>',
  'step-forward': '<line x1="18" y1="5" x2="18" y2="19"/><polygon points="6 5 16 12 6 19 6 5"/>',
  'rotate-ccw': '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
  'refresh-cw': '<path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16"/><path d="M16 16h5v5"/>',
  'download': '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/><path d="M12 15V3"/>',
  'trash': '<path d="M3 6h18"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>',
  'heart': '<path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"/>',
  'edit': '<path d="M17 3a2.85 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/>',
  'pen-tool': '<path d="m12 19 7-7 3 3-7 7-3-3z"/><path d="m18 13-1.5-7.5L2 2l3.5 14.5L13 18l5-5z"/><path d="m2 2 7.586 7.586"/>',
  'clipboard': '<rect x="8" y="2" width="8" height="4" rx="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/>',
  'save': '<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/><polyline points="17 21 17 13 7 13 7 21"/><polyline points="7 3 7 8 15 8"/>',
  'eye': '<path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/>',
  'book': '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
  'scissors': '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><line x1="20" y1="4" x2="8.12" y2="15.88"/><line x1="14.47" y1="14.48" x2="20" y2="20"/><line x1="8.12" y1="8.12" x2="12" y2="12"/>',
  'columns': '<rect x="3" y="4" width="7" height="16" rx="1"/><rect x="14" y="4" width="7" height="16" rx="1"/>',
  'images': '<rect x="6" y="4" width="14" height="14" rx="2"/><circle cx="10.5" cy="8.5" r="1.2"/><path d="m20 14-4-4-6 6"/><path d="M4 8v10a2 2 0 0 0 2 2h10"/>',
  'folder': '<path d="M4 20h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.93a2 2 0 0 1-1.66-.9l-.82-1.2A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13c0 1.1.9 2 2 2Z"/>',
  'folder-open': '<path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6a2 2 0 0 1-1.95 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/>',
  'dices': '<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1" fill="currentColor"/><circle cx="15.5" cy="8.5" r="1" fill="currentColor"/><circle cx="12" cy="12" r="1" fill="currentColor"/><circle cx="8.5" cy="15.5" r="1" fill="currentColor"/><circle cx="15.5" cy="15.5" r="1" fill="currentColor"/>',
  'repeat': '<path d="m17 2 4 4-4 4"/><path d="M3 11v-1a4 4 0 0 1 4-4h14"/><path d="m7 22-4-4 4-4"/><path d="M21 13v1a4 4 0 0 1-4 4H3"/>',
  'power': '<path d="M12 2v10"/><path d="M18.4 6.6a9 9 0 1 1-12.77.04"/>',
  'clock': '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
  'bell': '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>',
  'bell-off': '<path d="M8.7 3A6 6 0 0 1 18 8a21.3 21.3 0 0 0 .6 5"/><path d="M17 17H3s3-2 3-9a4.67 4.67 0 0 1 .3-1.7"/><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/><line x1="2" y1="2" x2="22" y2="22"/>',
  'lock': '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
  'server': '<rect x="2" y="3" width="20" height="7" rx="2"/><rect x="2" y="14" width="20" height="7" rx="2"/><line x1="6" y1="6.5" x2="6.01" y2="6.5"/><line x1="6" y1="17.5" x2="6.01" y2="17.5"/>',
  'link': '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>',
  'hard-drive': '<line x1="22" y1="12" x2="2" y2="12"/><path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/>',
  'alert-triangle': '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
  'info': '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
  'zap': '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
  'target': '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
  'feather': '<path d="M20.24 12.24a6 6 0 0 0-8.49-8.49L5 10.5V19h8.5z"/><line x1="16" y1="8" x2="2" y2="22"/><line x1="17.5" y1="15" x2="9" y2="15"/>',
  'puzzle': '<path d="M19.439 7.85c-.049.322.059.648.289.878l1.568 1.568c.47.47.706 1.087.706 1.704s-.235 1.233-.706 1.704l-1.611 1.611a.98.98 0 0 1-.837.276c-.47-.07-.802-.48-.968-.925a2.501 2.501 0 1 0-3.214 3.214c.446.166.855.497.925.968a.979.979 0 0 1-.276.837l-1.61 1.61a2.404 2.404 0 0 1-1.705.707 2.402 2.402 0 0 1-1.704-.706l-1.568-1.568a1.026 1.026 0 0 0-.877-.29c-.493.074-.84.504-1.02.968a2.5 2.5 0 1 1-3.237-3.237c.464-.18.894-.527.967-1.02a1.026 1.026 0 0 0-.289-.877l-1.568-1.568A2.402 2.402 0 0 1 1.998 12c0-.617.236-1.234.706-1.704L4.315 8.685a.98.98 0 0 1 .837-.276c.47.07.802.48.968.925a2.501 2.501 0 1 0 3.214-3.214c-.446-.166-.855-.497-.925-.968a.979.979 0 0 1 .276-.837l1.61-1.61a2.404 2.404 0 0 1 1.705-.707c.618 0 1.234.236 1.704.706l1.568 1.568c.23.23.556.338.877.29.493-.074.84-.504 1.02-.968a2.5 2.5 0 1 1 3.237 3.237c-.464.18-.894.527-.967 1.02Z"/>',
  'cpu': '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
  'user': '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
  'footprints': '<path d="M4 16v-2.38C4 11.5 2.97 10.5 3 8c.03-2.72 1.49-6 4.5-6C9.37 2 10 3.8 10 5.5c0 3.11-2 5.66-2 8.68V16a2 2 0 1 1-4 0Z"/><path d="M20 20v-2.38c0-2.12 1.03-3.12 1-5.62-.03-2.72-1.49-6-4.5-6C14.63 6 14 7.8 14 9.5c0 3.11 2 5.66 2 8.68V20a2 2 0 1 0 4 0Z"/>',
  'wind': '<path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/><path d="M12.6 19.4A2 2 0 1 0 14 16H2"/>',
  'swords': '<polyline points="14.5 17.5 3 6 3 3 6 3 17.5 14.5"/><line x1="13" y1="19" x2="19" y2="13"/><line x1="16" y1="16" x2="20" y2="20"/><line x1="19" y1="21" x2="21" y2="19"/><polyline points="14.5 6.5 18 3 21 3 21 6 17.5 9.5"/><line x1="5" y1="14" x2="9" y2="18"/><line x1="7" y1="17" x2="4" y2="20"/><line x1="3" y1="19" x2="5" y2="21"/>',
  'skull': '<circle cx="9" cy="12" r="1"/><circle cx="15" cy="12" r="1"/><path d="M8 20v2h8v-2"/><path d="m12.5 17-.5-1-.5 1h1z"/><path d="M16 20a2 2 0 0 0 1.56-3.25 8 8 0 1 0-11.12 0A2 2 0 0 0 8 20"/>',
  'arrow-up-circle': '<circle cx="12" cy="12" r="10"/><path d="m16 12-4-4-4 4"/><path d="M12 16V8"/>',
  'arrow-down-circle': '<circle cx="12" cy="12" r="10"/><path d="m8 12 4 4 4-4"/><path d="M12 8v8"/>',
  'shield': '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
  'sparkles': '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>',
  'fast-forward': '<polygon points="13 19 22 12 13 5 13 19"/><polygon points="2 19 11 12 2 5 2 19"/>',
  'minimize-2': '<polyline points="4 14 10 14 10 20"/><polyline points="20 10 14 10 14 4"/><line x1="14" y1="10" x2="21" y2="3"/><line x1="3" y1="21" x2="10" y2="14"/>',
  'maximize-2': '<polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/>',
  'orbit': '<circle cx="12" cy="12" r="3"/><circle cx="19" cy="5" r="2"/><circle cx="5" cy="19" r="2"/><path d="M10.4 21.9a10 10 0 0 0 9.941-15.416"/><path d="M13.5 2.1a10 10 0 0 0-9.841 15.416"/>',
  'trophy': '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/><path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/>',
  'waves': '<path d="M2 6c.6.5 1.2 1 2.5 1C7 7 7 5 9.5 5c2.6 0 2.4 2 5 2 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1"/><path d="M2 12c.6.5 1.2 1 2.5 1 2.5 0 2.5-2 5-2 2.6 0 2.4 2 5 2 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1"/><path d="M2 18c.6.5 1.2 1 2.5 1 2.5 0 2.5-2 5-2 2.6 0 2.4 2 5 2 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1"/>',
  'scan': '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>',
  'move-horizontal': '<polyline points="18 8 22 12 18 16"/><polyline points="6 8 2 12 6 16"/><line x1="2" y1="12" x2="22" y2="12"/>',
  'compass': '<circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/>',
  'gamepad': '<line x1="6" y1="12" x2="10" y2="12"/><line x1="8" y1="10" x2="8" y2="14"/><line x1="15" y1="13" x2="15.01" y2="13"/><line x1="18" y1="11" x2="18.01" y2="11"/><rect x="2" y="6" width="20" height="12" rx="2"/>',
  'rocket': '<path d="M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91a2.18 2.18 0 0 0-2.91-.09z"/><path d="m12 15-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2c0 2.72-.78 7.5-6 11a22.35 22.35 0 0 1-4 2z"/>',
  'palette': '<circle cx="13.5" cy="6.5" r=".5" fill="currentColor"/><circle cx="17.5" cy="10.5" r=".5" fill="currentColor"/><circle cx="8.5" cy="7.5" r=".5" fill="currentColor"/><circle cx="6.5" cy="12.5" r=".5" fill="currentColor"/><path d="M12 2C6.5 2 2 6.5 2 12s4.5 10 10 10c.926 0 1.648-.746 1.648-1.688 0-.437-.18-.835-.437-1.125-.29-.289-.438-.652-.438-1.125a1.64 1.64 0 0 1 1.668-1.668h1.996c3.051 0 5.555-2.503 5.555-5.554C21.965 6.012 17.461 2 12 2z"/>',
  'tag': '<path d="M12 2H2v10l9.29 9.29c.94.94 2.48.94 3.42 0l6.58-6.58c.94-.94.94-2.48 0-3.42L12 2Z"/><path d="M7 7h.01"/>',
  'crop': '<path d="M6 2v14a2 2 0 0 0 2 2h14"/><path d="M18 22V8a2 2 0 0 0-2-2H2"/>',
  'undo': '<path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 5.5 5.5a5.5 5.5 0 0 1-5.5 5.5H11"/>',
  'package': '<path d="M16.5 9.4 7.55 4.24"/><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.29 7 12 12 20.71 7"/><line x1="12" y1="22" x2="12" y2="12"/>',
  'copy': '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
};
function ico(name, size = 15, cls = '') {
  const path = ICONS[name] || ICONS['box'];
  return `<svg class="ic-svg${cls ? ' ' + cls : ''}" width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true">${path}</svg>`;
}
function modelIco(m, size = 14) {
  if (!m) return ico('box', size);
  if (m.id === 'hunyuan' || m.family === 'hunyuan') return ico('zap', size);
  if (m.id === 'wan' || m.family === 'wan22_moe') return ico('target', size);
  if (m.id === 'wan22_5b' || m.family === 'wan22_5b') return ico('feather', size);
  if (m.family === 'lora') return ico('puzzle', size);
  if (m.family === 'ltxv') return ico('film', size);
  return ico('cpu', size);
}
function hydrateIcons(root = document) {
  root.querySelectorAll('[data-ico]').forEach(el => {
    el.innerHTML = ico(el.dataset.ico, +(el.dataset.sz || 15));
  });
}
hydrateIcons();

function toast(msg, kind = 'info', ms = 3800, action = null) {
  const wrap = $('toastWrap');
  if (!wrap) { console.log(msg); return; }
  const el = document.createElement('div');
  el.className = 'toast ' + kind;
  const icon = kind === 'ok' ? 'check' : kind === 'err' ? 'alert-triangle' : 'info';
  el.innerHTML = `<span style="margin-top:1px;color:${kind === 'ok' ? '#86efac' : kind === 'err' ? '#ff8b8f' : '#93c5fd'}">${ico(icon, 16)}</span><span style="flex:1">${esc(msg)}</span>`;
  if (action && action.label && action.onClick) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'toast-undo';
    btn.textContent = action.label;
    btn.onclick = e => { e.stopPropagation(); el.remove(); action.onClick(); };
    el.appendChild(btn);
  }
  el.onclick = () => el.remove();
  wrap.appendChild(el);
  setTimeout(() => { if (el.parentNode) el.remove(); }, ms);
}

const PRESET_RU = {custom:'Своё', idle:'Стояние', walk:'Ходьба', run:'Бег', attack:'Атака', hit:'Урон', death:'Смерть',
                   jump:'Прыжок', fall:'Падение', block:'Блок', cast:'Каст', dash:'Рывок', crouch:'Присед', spawn:'Появление',
                   victory:'Победа', swim:'Плавание'};
const PRESET_ICON_NAME = {custom:'pen-tool', idle:'user', walk:'footprints', run:'wind', attack:'swords', hit:'zap', death:'skull',
                          jump:'arrow-up-circle', fall:'arrow-down-circle', block:'shield', cast:'sparkles', dash:'fast-forward',
                          crouch:'minimize-2', spawn:'orbit', victory:'trophy', swim:'waves'};
const PRESET_DESC = {idle:'дыхание, лёгкое покачивание', walk:'шаги на месте, цикл', run:'быстрый бег, цикл',
                     attack:'один удар, без повтора', hit:'реакция на урон, без повтора', death:'падение, лежит в конце',
                     jump:'один прыжок вверх', fall:'падение с машущими руками, цикл', block:'защитная стойка, цикл',
                     cast:'произнесение заклинания', dash:'быстрый выпад вперёд', crouch:'сесть и сидеть, цикл',
                     spawn:'выход снизу в кадр, однократно', victory:'победный танец, цикл', swim:'гребки на месте, цикл'};
const ANIM_PACKS = {
  basic: {label: 'Базовый набор', ids: ['idle', 'walk', 'run', 'attack', 'death']},
  combat: {label: 'Боевой набор', ids: ['idle', 'attack', 'hit', 'block', 'dash', 'death']},
  platformer: {label: 'Платформер', ids: ['idle', 'walk', 'run', 'jump', 'fall', 'crouch']},
};
let presetCatalog = [];
let presetFilter = 'all';
let oneshotIds = new Set();
let serverInfo = null;
try { serverInfo = JSON.parse(sessionStorage.getItem('cacheServerInfo') || 'null'); } catch (e) {}
let currentImage = null, endImage = null, tab = 'queue', selected = null, selectedBg = 'green', showAll = false;
let viewVal = localStorage.getItem('viewVal') || 'auto';
let stabilizePrompts = localStorage.getItem('stabilizePrompts') !== '0';
let negativePrompt = '';
let promptLibrary = [];
let viewMeta = {pose:{}, camera:{}, stability_tail:'', chroma_tail:{}};
let showArchived = false;
let resFilterFav = false, resFilterPreset = '', resFilterModel = '', resFilterTag = '', resFilterQuery = '';
let runsVisibleLimit = 24;
let loopBackdrop = 'bg-check';
let compareMode = false, comparePicks = [];
let queueNotify = localStorage.getItem('queueNotify') === '1';
// мультивыбор анимаций: клик по карточке вкл/выкл; последнюю включённую выключить нельзя
let presetSel = new Set(['walk']);
// объявлен здесь, а не в блоке пакета: renderPromptBtn() → syncTotal() читает его ещё до того блока
let batchImages = [];
try { batchImages = JSON.parse(localStorage.getItem('batchImages') || '[]'); } catch (e) {}
if (!Array.isArray(batchImages)) batchImages = [];
let tree = {projects: []}, curProject = null, curChat = null, viewAllChats = false, chatFocus = false;
let engine = localStorage.getItem('engine') || 'hunyuan';
let bgVal = 'green';
let qualityVal = localStorage.getItem('qualityVal') === 'draft' ? 'draft' : 'final';
let modelsData = {models: [], loras: [], families: {}, roles: {}, folders: [], has_hf_token: false, wan_lightx2v: null};

let authToken = localStorage.getItem('authToken') || '';
let BASE = localStorage.getItem('srvBase') || '';

// Глобальный прелоадер: счётчик активных запросов, экран блокируется,
// если запрос длится дольше 300 мс (быстрые ответы не мигают плашкой).
let busyN = 0, busyTimer = null, busyShownAt = 0;
const BUSY_DEFAULT = 'Обработка…';
function busyShow(label) {
  busyN++;
  if (label) $('busyText').textContent = label;
  if (busyTimer || $('busyWrap').classList.contains('on')) return;
  busyTimer = setTimeout(() => {
    busyTimer = null;
    if (busyN > 0) { $('busyWrap').classList.add('on'); busyShownAt = Date.now(); }
  }, 300);
}
function busyHide() {
  busyN = Math.max(0, busyN - 1);
  if (busyN) return;
  if (busyTimer) { clearTimeout(busyTimer); busyTimer = null; }
  const wrap = $('busyWrap');
  if (!wrap.classList.contains('on')) return;
  const hide = () => { if (!busyN) { wrap.classList.remove('on'); $('busyText').textContent = BUSY_DEFAULT; } };
  const left = 400 - (Date.now() - busyShownAt);   // не мигать: плашка висит минимум 400 мс
  if (left > 0) setTimeout(hide, left); else hide();
}
async function api(path, opts) {
  await waitBoot();
  opts = opts || {};
  const quiet = opts.quiet;   // фоновый опрос (поллинг) — без прелоадера
  if (!quiet) busyShow(opts.busyLabel);
  try {
    opts.headers = Object.assign({}, opts.headers, authToken ? {'X-Auth': authToken} : {});
    const r = await fetch(BASE + path, opts);
    if (r.status === 401) { authToken = ''; localStorage.removeItem('authToken'); await askPin(); throw new Error('Нужен PIN'); }
    if (!r.ok) throw new Error((await r.text()) || r.statusText);
    return await r.json();
  } finally {
    if (!quiet) busyHide();
  }
}
function askPin() {
  return new Promise(resolve => {
    if (!$('pinModal').classList.contains('hidden')) return resolve();
    $('pinInput').value = '';
    $('pinErr').textContent = '';
    $('pinModal').classList.remove('hidden');
    setTimeout(() => $('pinInput').focus(), 50);
    fetch(BASE + '/api/server-info').then(r => r.ok ? r.json() : null).then(si => {
      if (si && si.pin_value)
        $('pinHint').innerHTML = 'Вы за серверной машиной — текущий PIN: <b style="font-size:19px;letter-spacing:2px">' + esc(si.pin_value) + '</b>';
      else if (si)
        $('pinHint').textContent = 'PIN показан на компьютере-сервере: Настройки';
    }).catch(() => {});
    $('pinOk').onclick = async () => {
      const pin = $('pinInput').value.trim();
      if (!pin) return;
      try {
        const r = await fetch(BASE + '/api/auth', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({pin})});
        if (!r.ok) { $('pinErr').textContent = 'Неверный PIN'; return; }
        authToken = (await r.json()).token;
        localStorage.setItem('authToken', authToken);
        $('pinModal').classList.add('hidden');
        location.reload();
      } catch (e) { $('pinErr').textContent = e.message; }
    };
    $('pinInput').onkeydown = e => { if (e.key === 'Enter') $('pinOk').click(); };
    resolve();
  });
}
function esc(s) { const d = document.createElement('div'); d.textContent = s ?? ''; return d.innerHTML; }
function fileUrl(rel) { return BASE + '/files?p=' + encodeURIComponent(rel) + (authToken ? '&auth=' + authToken : ''); }
let REMOTE = false;
function runNameOf(path) {
  const BS = String.fromCharCode(92);
  const parts = String(path).split('/').join(BS).split(BS).filter(Boolean);
  let run = parts.pop();
  if (run && run.includes('.')) run = parts.pop();
  return run;
}
function downloadZip(run) {
  busyShow('Готовим архив…');
  fetch(BASE + '/api/run-zip?run=' + encodeURIComponent(run), {headers: authToken ? {'X-Auth': authToken} : {}})
    .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.blob(); })
    .then(b => { const a = document.createElement('a'); a.href = URL.createObjectURL(b);
      a.download = run + '.zip'; document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 8000); })
    .catch(e => toast('Не удалось скачать ZIP: ' + e.message, 'err'))
    .finally(() => busyHide());
}
let favZipScope = {};   // текущий охват архива избранного: {} | {project} | {project, chat}
$('favZip').onclick = () => {
  const q = new URLSearchParams(favZipScope).toString();
  busyShow('Собираем архив избранного…');
  fetch(BASE + '/api/fav-zip' + (q ? '?' + q : ''), {headers: authToken ? {'X-Auth': authToken} : {}})
    .then(r => { if (!r.ok) return r.text().then(t => { throw new Error(t || ('HTTP ' + r.status)); });
      const cd = r.headers.get('Content-Disposition') || '';
      const m = cd.match(/filename="?([^";]+)"?/);
      return Promise.all([r.blob(), m ? m[1] : 'favorites.zip']); })
    .then(([b, name]) => { const a = document.createElement('a'); a.href = URL.createObjectURL(b);
      a.download = name; document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 8000); })
    .catch(e => toast('Не удалось собрать архив: ' + e.message, 'err'))
    .finally(() => busyHide());
};
function openFolder(path) {
  if (REMOTE) { downloadZip(runNameOf(path)); return; }
  api('/api/open', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ path }) })
    .catch(e => toast('Не удалось открыть папку: ' + e.message, 'err'));
}
function fmtDate(iso) {
  const [d, t] = iso.split(' ');
  const [y, m, day] = d.split('-');
  const months = ['янв.','февр.','мар.','апр.','мая','июн.','июля','авг.','сент.','окт.','нояб.','дек.'];
  return `${+day} ${months[+m - 1]} ${y}, ${t}`;
}
function fmtEta(secs) {
  if (secs < 90) return `~${Math.max(5, Math.round(secs / 5) * 5)} сек`;
  return `~${Math.ceil(secs / 60)} мин`;
}

function askName(title, initial) {
  return new Promise(resolve => {
    $('nameModalTitle').textContent = title;
    $('nameModalInput').value = initial || '';
    $('nameModal').classList.remove('hidden');
    setTimeout(() => { $('nameModalInput').focus(); $('nameModalInput').select(); }, 50);
    const done = val => { $('nameModal').classList.add('hidden'); $('nameModalOk').onclick = null;
      $('nameModalInput').onkeydown = null; resolve(val); };
    $('nameModalOk').onclick = () => done($('nameModalInput').value.trim());
    $('nameModalInput').onkeydown = e => { if (e.key === 'Enter') done($('nameModalInput').value.trim());
      if (e.key === 'Escape') done(null); };
  });
}

async function loadTree(keepSelection = true) {
  tree = await api('/api/tree');
  const savedP = keepSelection ? (curProject || localStorage.getItem('proj')) : null;
  const savedC = keepSelection ? (curChat || localStorage.getItem('chat')) : null;
  const proj = tree.projects.find(p => p.id === savedP) || tree.projects[0];
  curProject = proj ? proj.id : null;
  const chats = proj ? proj.chats : [];
  const chat = chats.find(c => c.id === savedC) || chats[0];
  curChat = chat ? chat.id : null;
  renderNav();
  localStorage.setItem('proj', curProject || '');
  localStorage.setItem('chat', curChat || '');
}

const PROJ_COLORS = ['#2F80FF', '#8B5CF6', '#C2410C', '#047857', '#BE185D', '#0E7490'];
const PROJ_ICONS = ['gamepad', 'rocket', 'box', 'folder', 'target', 'sparkles', 'layers', 'palette'];
function projColor(id) { let h = 0; for (const ch of id) h = (h * 31 + ch.charCodeAt(0)) >>> 0; return h; }
function chatWord(n) {
  if (n % 100 >= 11 && n % 100 <= 14) return 'чатов';
  if (n % 10 === 1) return 'чат';
  if (n % 10 >= 2 && n % 10 <= 4) return 'чата';
  return 'чатов';
}
function fmtWhen(iso) {
  const [d, t] = iso.split(' ');
  const dt = new Date(d + 'T' + t);
  const now = new Date();
  const mid = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  if (dt.getTime() >= mid) return t;
  if (dt.getTime() >= mid - 86400000) return 'Вчера';
  const months = ['янв.', 'февр.', 'мар.', 'апр.', 'мая', 'июн.', 'июл.', 'авг.', 'сент.', 'окт.', 'нояб.', 'дек.'];
  const s = dt.getDate() + ' ' + months[dt.getMonth()];
  return dt.getFullYear() === now.getFullYear() ? s : s + ' ' + dt.getFullYear();
}
const SVG_DOTS = ico('more-vertical', 16);
const SVG_MSG = ico('message-square', 17);
let projFilter = '';

function renderProjects() {
  document.querySelectorAll('.pmenu.open').forEach(m => m.remove());
  const q = projFilter.trim().toLowerCase();
  const archCount = tree.projects.filter(p => p.archived).length;
  const archCntEl = $('archCnt');
  if (archCntEl) {
    archCntEl.textContent = archCount;
    archCntEl.classList.toggle('hidden', !archCount);
  }
  $('archRow').classList.toggle('active', showArchived);
  const visible = tree.projects.filter(p => showArchived ? !!p.archived : !p.archived);
  const list = q ? visible.filter(p => p.name.toLowerCase().includes(q)) : visible;
  let html = list.map(p => {
    const h = projColor(p.id);
    const sel = !viewAllChats && p.id === curProject;
    return `
    <div class="pitem2${sel ? ' sel' : ''}" data-p="${esc(p.id)}" role="button" tabindex="0"
         aria-label="Выбрать проект ${esc(p.name)}" ${sel ? 'aria-current="true"' : ''}>
      <span class="pico" style="background:${PROJ_COLORS[h % PROJ_COLORS.length]}22;border:1px solid ${PROJ_COLORS[h % PROJ_COLORS.length]}55;color:${PROJ_COLORS[h % PROJ_COLORS.length]}">${ico(PROJ_ICONS[h % PROJ_ICONS.length], 18)}</span>
      <span class="pmid">
        <span class="pname">${esc(p.name)}</span>
        <span class="pcount">${p.chats.length} ${chatWord(p.chats.length)}</span>
      </span>
      <button class="pdots" data-menu="${esc(p.id)}" aria-label="Меню проекта ${esc(p.name)}" title="Действия">${SVG_DOTS}</button>
    </div>`;
  }).join('');
  if (!html) {
    html = showArchived
      ? '<div class="empty2"><b>Архив пуст</b>Сюда попадают проекты, убранные через меню ⋮</div>'
      : `<div class="empty2">${q ? 'Ничего не найдено' : '<b>Проектов пока нет</b>Создайте первый проект<button class="emptybtn" data-act="newproj">Создать проект</button>'}</div>`;
  }
  $('projList').innerHTML = html;
  $('projList').querySelectorAll('.pdots[data-menu]').forEach(b => b.onclick = e => {
    e.stopPropagation();
    document.querySelectorAll('.pmenu.open').forEach(m => m.remove());
    const proj = tree.projects.find(x => x.id === b.dataset.menu);
    if (!proj) return;
    const menu = document.createElement('div');
    menu.className = 'pmenu open';
    menu.innerHTML = `<button data-a="rename" class="btn-ic">${ico('edit', 14)} Переименовать</button>` +
      `<button data-a="arch" class="btn-ic">${ico(proj.archived ? 'archive-restore' : 'archive', 14)} ${proj.archived ? 'Вернуть из архива' : 'В архив'}</button>` +
      `<button data-a="delete" class="btn-ic" style="color:var(--danger)">${ico('trash', 14)} Удалить</button>`;
    document.body.appendChild(menu);
    const r = b.getBoundingClientRect();
    const mw = 190, mh = menu.offsetHeight || 126;
    let left = Math.max(8, r.right - mw), top = r.bottom + 6;
    if (top + mh > window.innerHeight - 8) top = Math.max(8, r.top - mh - 6);
    menu.style.left = left + 'px'; menu.style.top = top + 'px';
    menu.querySelector('[data-a="rename"]').onclick = async ev => {
      ev.stopPropagation();
      menu.remove();
      const name = await askName('Переименовать проект', proj.name);
      if (name && name !== proj.name) {
        await api('/api/rename', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({kind: 'project', project: proj.id, name})});
        toast('Проект переименован', 'ok');
      }
      await loadTree(); loadRuns();
    };
    menu.querySelector('[data-a="arch"]').onclick = async ev => {
      ev.stopPropagation();
      menu.remove();
      const next = !proj.archived;
      await api('/api/project-archive', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({project: proj.id, archived: next})});
      toast(next ? 'Проект перемещён в архив' : 'Проект возвращён из архива', 'ok');
      await loadTree(); loadRuns();
    };
    menu.querySelector('[data-a="delete"]').onclick = async ev => {
      ev.stopPropagation();
      menu.remove();
      if (!confirm('Удалить проект «' + proj.name + '»? Файлы генераций останутся — прогоны будут видны в «Без проекта».')) return;
      await api('/api/project-delete', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({project: proj.id})});
      if (curProject === proj.id) {
        curProject = null; curChat = null;
        localStorage.removeItem('proj'); localStorage.removeItem('chat');
      }
      toast('Проект удалён', 'info');
      await loadTree(); loadRuns();
    };
  });
  $('projList').querySelectorAll('[data-act="newproj"]').forEach(b => b.onclick = () => $('projAdd').click());
}

function renderChats() {
  syncChatImages();   // смена чата → подставить его референсы
  if (typeof syncChatPrompts === 'function') syncChatPrompts();
  document.querySelectorAll('.pmenu.open').forEach(m => m.remove());
  const proj = tree.projects.find(p => p.id === curProject);
  const btn = $('chatAdd3');
  btn.disabled = !proj;
  btn.title = proj ? 'Новый чат' : 'Сначала выберите проект';
  if (!proj) { $('chatList').innerHTML = '<div class="empty2"><b>Проект не выбран</b>Выберите проект выше, чтобы увидеть его чаты</div>'; return; }
  let html = proj.chats.map(c => {
    const runs = lastRuns.filter(r => r.project === proj.id && r.chat === c.id);
    const latest = runs[0];
    const sel = !viewAllChats && c.id === curChat;
    const prev = latest ? ((presetLabel(latest.preset) || 'анимация') + ' · всего ' + runs.length) : 'нет генераций';
    return `
    <div class="citem2${sel ? ' sel' : ''}" data-c="${esc(c.id)}" data-p="${esc(proj.id)}" role="button" tabindex="0"
         aria-label="Открыть чат ${esc(c.name)}" ${sel ? 'aria-current="true"' : ''}>
      <span class="cico">${SVG_MSG}</span>
      <span class="cmid">
        <span class="cname2">${esc(c.name)}</span>
        <span class="cprev">${esc(prev)}</span>
      </span>
      <span class="ctime">${latest ? esc(fmtWhen(latest.modified)) : ''}</span>
      <button class="pdots" data-cmenu="${esc(c.id)}" aria-label="Меню чата ${esc(c.name)}" title="Действия">${SVG_DOTS}</button>
    </div>`;
  }).join('');
  if (!html) html = `<div class="empty2"><b>В этом проекте пока нет чатов</b></div>`;
  $('chatList').innerHTML = html;
  $('chatList').querySelectorAll('[data-act="newchat"]').forEach(b => b.onclick = () => $('chatAdd3').click());
  $('chatList').querySelectorAll('.pdots[data-cmenu]').forEach(b => b.onclick = e => {
    e.stopPropagation();
    document.querySelectorAll('.pmenu.open').forEach(m => m.remove());
    const cid = b.dataset.cmenu;
    const proj = tree.projects.find(x => x.id === curProject);
    const chat = proj && proj.chats.find(c => c.id === cid);
    if (!chat) return;
    const menu = document.createElement('div');
    menu.className = 'pmenu open';
    menu.innerHTML = `<button data-a="rename" class="btn-ic">${ico('edit', 14)} Переименовать</button><button data-a="del" class="btn-ic" style="color:var(--danger)">${ico('trash', 14)} Удалить</button>`;
    document.body.appendChild(menu);
    const r = b.getBoundingClientRect();
    const mw = 180, mh = menu.offsetHeight || 92;
    let left = Math.max(8, r.right - mw), top = r.bottom + 6;
    if (top + mh > window.innerHeight - 8) top = Math.max(8, r.top - mh - 6);
    menu.style.left = left + 'px'; menu.style.top = top + 'px';
    menu.querySelector('[data-a="rename"]').onclick = async ev => {
      ev.stopPropagation(); menu.remove();
      const name = await askName('Переименовать чат', chat.name);
      if (name && name !== chat.name) {
        await api('/api/rename', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({kind: 'chat', project: proj.id, chat: cid, name})});
        toast('Чат переименован', 'ok');
      }
      await loadTree(); loadRuns();
    };
    menu.querySelector('[data-a="del"]').onclick = async ev => {
      ev.stopPropagation(); menu.remove();
      if (!confirm('Удалить чат «' + chat.name + '»? Файлы генераций останутся — прогоны будут видны в «Без проекта».')) return;
      await api('/api/chat-delete', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({project: proj.id, chat: cid})});
      if (curChat === cid) curChat = proj.chats.length ? proj.chats[0].id : null;
      localStorage.setItem('chat', curChat || '');
      toast('Чат удалён', 'info');
      await loadTree(); loadRuns();
    };
  });
}

function renderNav() {
  renderProjects();
  renderChats();
  const proj = tree.projects.find(p => p.id === curProject);
  const chat = proj && proj.chats.find(c => c.id === curChat);
  $('allProjects').classList.toggle('active', viewAllChats);
  $('projTitle').textContent = viewAllChats ? 'Все проекты' : (proj ? proj.name : '');
  $('genTarget').innerHTML = (!viewAllChats && chat) ? 'генерация → <b>' + esc(chat.name) + '</b>' : '';
}

$('projAdd').onclick = async () => {
  const name = await askName('Новый проект', '');
  if (!name) return;
  const proj = await api('/api/projects', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({name})});
  curProject = proj.id; curChat = null; await loadTree(); loadRuns();
};
$('projSearch').addEventListener('input', () => { projFilter = $('projSearch').value; renderProjects(); });
function rowActivate(e) {
  if (e.key !== 'Enter' && e.key !== ' ') return;
  e.preventDefault(); e.currentTarget.click();
}
$('projList').addEventListener('click', async e => {
  const row = e.target.closest('.pitem2');
  if (!row || e.target.closest('.pdots')) return;
  const proj = tree.projects.find(x => x.id === row.dataset.p);
  curProject = row.dataset.p; viewAllChats = false; chatFocus = false;
  const chats = proj ? proj.chats : [];
  if (!chats.some(c => c.id === curChat)) curChat = chats.length ? chats[0].id : null;
  localStorage.setItem('proj', curProject);
  localStorage.setItem('chat', curChat || '');
  await loadTree(); renderRuns(); loadRuns();
});
$('projList').addEventListener('keydown', e => rowActivate(e));
$('chatList').addEventListener('click', e => {
  const row = e.target.closest('.citem2');
  if (!row || e.target.closest('.pdots')) return;
  curProject = row.dataset.p; curChat = row.dataset.c; viewAllChats = false; chatFocus = true;
  localStorage.setItem('proj', curProject); localStorage.setItem('chat', curChat);
  renderNav(); renderRuns(); loadRuns();
  const sec = document.querySelector('.chatsec[data-chat="' + curChat + '"]');
  if (sec) sec.scrollIntoView({ behavior: 'smooth', block: 'start' });
});
$('chatList').addEventListener('keydown', e => rowActivate(e));
$('archRow').onclick = () => {
  showArchived = !showArchived;
  renderProjects();
};
$('allProjects').onclick = () => { viewAllChats = !viewAllChats; chatFocus = false; renderNav(); renderRuns(); loadRuns(); };
const sidePanel = $('sidePanel');
function syncSide() {
  const collapsed = localStorage.getItem('sideCollapsed') === '1';
  sidePanel.classList.toggle('collapsed', collapsed);
  const label = collapsed ? 'Развернуть панель' : 'Свернуть панель';
  $('sideToggle').title = label;
  $('sideToggle').setAttribute('aria-label', label);
}
$('sideToggle').onclick = () => {
  const collapsed = !sidePanel.classList.contains('collapsed');
  localStorage.setItem('sideCollapsed', collapsed ? '1' : '0');
  syncSide();
};
syncSide();
// секция «Проекты» (поиск + список + «Архив») сворачивается своей кнопкой — место уходит чатам
function syncProjSec() {
  const off = localStorage.getItem('projsCollapsed') === '1';
  sidePanel.classList.toggle('projs-off', off);
  const label = off ? 'Развернуть список проектов' : 'Свернуть список проектов (поиск, проекты и «Архив»)';
  $('projSecToggle').title = label;
  $('projSecToggle').setAttribute('aria-label', label);
}
$('projSecToggle').onclick = () => {
  const off = !sidePanel.classList.contains('projs-off');
  localStorage.setItem('projsCollapsed', off ? '1' : '0');
  syncProjSec();
};
syncProjSec();
$('projAdd').onclick = async () => {
  const name = await askName('Новый проект', '');
  if (!name) return;
  const proj = await api('/api/projects', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({name})});
  curProject = proj.id; curChat = null; viewAllChats = false; chatFocus = false;
  await loadTree(); loadRuns();
};
$('chatAdd3').onclick = async () => {
  const proj = tree.projects.find(p => p.id === curProject);
  if (!proj) return;
  const name = await askName('Новый чат в «' + proj.name + '»', '');
  if (!name) return;
  const chat = await api('/api/chats', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({project: curProject, name})});
  curChat = chat.id; chatFocus = true;
  await loadTree(); loadRuns();
};
document.addEventListener('click', e => {
  if (!e.target.closest('.pdots')) document.querySelectorAll('.pmenu.open').forEach(m => m.remove());
});

let lastRuns = [];
let draggedRun = null;   // имя прогона, чью карточку тащат мышью
async function moveRunTo(project, chat) {
  if (!draggedRun) return;
  const name = draggedRun;
  const r = lastRuns.find(x => x.name === name);
  if (r && r.project === project && r.chat === chat) return;   // уже там
  try {
    await api('/api/run-move', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({run: name, project, chat})});
    loadRuns();
  } catch (e) { toast('Не удалось переместить: ' + e.message, 'err'); }
}
const dropMark = el => {
  document.querySelectorAll('.drop').forEach(x => { if (x !== el) x.classList.remove('drop'); });
  if (el) el.classList.add('drop');
};
// приёмники: чаты слева и заголовки чатов в результатах
$('chatList').addEventListener('dragover', e => {
  const row = e.target.closest('.citem2');
  if (!row || !draggedRun) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = 'move';
  dropMark(row);
});
$('chatList').addEventListener('drop', e => {
  const row = e.target.closest('.citem2');
  if (!row || !draggedRun) return;
  e.preventDefault();
  dropMark(null);
  moveRunTo(row.dataset.p, row.dataset.c);
});
$('resGrid').addEventListener('dragover', e => {
  const sec = e.target.closest('.chatsec');
  const head = e.target.closest('.chathead');
  if (!head || !sec || sec.dataset.unassigned || !draggedRun) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = 'move';
  dropMark(head);
});
$('resGrid').addEventListener('drop', e => {
  const sec = e.target.closest('.chatsec');
  const head = e.target.closest('.chathead');
  if (!head || !sec || sec.dataset.unassigned || !draggedRun) return;
  e.preventDefault();
  dropMark(null);
  moveRunTo(sec.dataset.proj, sec.dataset.chat);
});
// сброс карточки внутри окна мимо чатов — ничего не делать (наружу работает DownloadURL)
document.addEventListener('dragover', e => { if (draggedRun) e.preventDefault(); });
document.addEventListener('drop', e => { if (draggedRun) e.preventDefault(); });
document.addEventListener('dragend', () => dropMark(null));

// — референсы у каждого чата свои: localStorage «chatImg:проект:чат» —
let appliedChatKey = null;
function chatImgKey() { return curProject && curChat ? 'chatImg:' + curProject + ':' + curChat : null; }
function saveChatImages() {
  const k = chatImgKey();
  if (!k) return;
  localStorage.setItem(k, JSON.stringify({ image: currentImage, images: batchImages.filter(Boolean), endImage }));
}
function updateChatImages(key, changes) {
  if (!key) return;
  let state = {};
  try { state = JSON.parse(localStorage.getItem(key) || '{}') || {}; } catch (e) {}
  localStorage.setItem(key, JSON.stringify({...state, ...changes}));
  if (key === chatImgKey()) applyChatImages();
}
function applyChatImages() {
  const k = chatImgKey();
  if (!k) return;
  // миграция: раньше пакет был один на всех — первый открывшийся чат подхватывает его
  let seeded = false;
  for (let i = 0; i < localStorage.length; i++)
    if ((localStorage.key(i) || '').startsWith('chatImg:')) { seeded = true; break; }
  if (!seeded) { saveChatImages(); return; }
  let st = null;
  try { st = JSON.parse(localStorage.getItem(k) || 'null'); } catch (e) {}
  batchImages = Array.isArray(st && st.images) ? st.images.filter(Boolean) : [];
  if (batchImages.length) localStorage.setItem('batchImages', JSON.stringify(batchImages));
  else localStorage.removeItem('batchImages');
  endImage = st && st.endImage ? st.endImage : null;
  setImage(st && st.image ? st.image : null);
  setEndImage(endImage);
  renderBatchRow();
}
function syncChatImages() {   // вызывается из renderChats: применить при смене чата
  const k = chatImgKey();
  if (k === appliedChatKey) return;
  appliedChatKey = k;
  if (k) applyChatImages();
}
let runsLoading = null, runsReload = false;
function loadRuns(quiet = true) {
  if (runsLoading) { runsReload = true; return runsLoading; }
  runsLoading = (async () => {
    try {
      do {
        runsReload = false;
        lastRuns = await api('/api/runs', {quiet}); renderRuns(); renderChats();
      } while (runsReload);
    } catch (e) {} finally { runsLoading = null; }
  })();
  return runsLoading;
}
$('showAll').onclick = () => { showAll = !showAll; renderRuns();
  $('showAll').textContent = showAll ? 'Показать последние ↓' : 'Показать все →'; };
$('chatBack').onclick = () => { chatFocus = false; renderRuns(); };

function fmtDur(frames, fps) {
  const s = frames / (fps || 24);
  return `0:${String(Math.max(1, Math.round(s))).padStart(2, '0')}`;
}
const SVG_HEART = '<svg viewBox="0 0 24 24" stroke-linecap="round" stroke-linejoin="round"><path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"/></svg>';
// верхний чип карточки: пресеты — как обычно («🏃 Бег», «💀 Смерть»…),
// «Своё описание» — название промпта («шаман смерть»), а если не задано — первые 2 слова текста
function presetLabel(id) {
  const found = (typeof presetCatalog !== 'undefined' ? presetCatalog : []).find(p => p.id === id);
  return (found && found.name) || PRESET_RU[id] || id;
}
function presetIconHtml(id, size = 14) {
  return ico(PRESET_ICON_NAME[id] || 'film', size);
}
function thumbChip(r) {
  if (r.preset === 'custom') {
    let lead = (r.prompt_name || '').trim();
    if (!lead && r.prompt) {
      lead = r.prompt.trim().replace(/^[^A-Za-zА-Яа-яЁё0-9]+/, '').split(/\\s+/).filter(Boolean).slice(0, 2).join(' ');
      if (lead) lead = lead.charAt(0).toUpperCase() + lead.slice(1);
    }
    if (lead) {
      if (lead.length > 26) lead = lead.slice(0, 25).trimEnd() + '…';
      return `<span class="chip onthumb" title="${r.prompt ? esc(r.prompt) : esc(lead)}">${ico('pen-tool', 12)} ${esc(lead)}</span>`;
    }
  }
  return r.preset ? presetChip(r.preset, 'onthumb') : '';
}
function runCard(r) {
  const cmpIdx = comparePicks.indexOf(r.name);
  const cmpCls = cmpIdx >= 0 ? ' cmp-pick' : '';
  const engName = r.engine_name || (r.engine === 'wan' ? 'Wan 2.2 14B' : r.engine === 'wan22_5b' ? 'Wan 2.2 5B' : r.engine === 'hunyuan' ? 'Hunyuan 1.5' : (r.engine || ''));
  const tagsHtml = (r.tags && r.tags.length)
    ? `<div class="rtags">${r.tags.map(t => `<span class="rtag">${esc(t)}</span>`).join('')}</div>` : '';
  const noteHtml = r.note ? `<div class="rnote" title="${esc(r.note)}">${esc(r.note)}</div>` : '';
  return `
    <div class="rcard${cmpCls}" data-run="${esc(r.name)}"${r.mp4 ? ` data-play="${esc(r.mp4)}|${esc(r.name)}|${esc(r.preset || '')}"` : ''}>
      <div class="rthumb">${thumbChip(r)}${(r.loop || r.end) ? `<span class="chip onthumb" style="left:auto;right:46px" title="${r.loop ? 'Зациклено' : 'От → До'}">${ico(r.loop ? 'repeat' : 'target', 12)}</span>` : ''}${cmpIdx >= 0 ? `<span class="cmp-badge">#${cmpIdx + 1}</span>` : ''}<img src="${fileUrl(r.reference)}" loading="lazy" alt=""><span class="badge">${fmtDur(r.frames, r.fps)}</span><button class="favbtn${r.fav ? ' on' : ''}" data-fav="${esc(r.name)}" title="${r.fav ? 'Убрать из избранного' : 'Добавить в избранное'}" aria-label="${r.fav ? 'Убрать из избранного' : 'Добавить в избранное'}" aria-pressed="${r.fav ? 'true' : 'false'}">${SVG_HEART}</button></div>
      <div class="rbody">
        <div class="rtitle-row">
          <div class="rtitle" title="${esc(r.name)}">${esc(r.name)}</div>
          <div class="rmenu">
            <button title="меню" class="btn-ic">${ico('more-horizontal', 16)}</button>
            <div class="rmenu-items">
              <button data-useform="${esc(r.name)}" class="btn-ic">${ico('clipboard', 14)} Взять настройки в форму</button>
              <button data-loop="${esc(r.name)}|${esc(r.preset || '')}" class="btn-ic">${ico('scissors', 14)} Игровой цикл…</button>
              <button data-folder="${esc(r.mp4 || '')}" class="btn-ic">${ico('folder-open', 14)} Открыть папку</button>
              <button data-del="${esc(r.name)}" class="delitem btn-ic">${ico('trash', 14)} В корзину</button>
            </div>
          </div>
        </div>
        <div class="rmeta">${r.prompt_name ? '<b style="font-weight:600">' + esc(r.prompt_name) + '</b><br>' : ''}${fmtDate(r.modified)}${engName ? ' · ' + esc(engName) : ''}${r.draft ? ' <span class="draft-badge">черновик</span>' : ''}<br>${r.canvas_size || (r.draft ? 320 : 480)}×${r.canvas_size || (r.draft ? 320 : 480)} · ${r.frames} кадров · ${+((r.fps ?? 24)).toFixed(2)} fps${r.loop ? ' · цикл' : ''}${r.end ? ' · от→до' : ''}</div>
        ${tagsHtml}${noteHtml}
        <div class="rbtns">
          ${r.mp4 ? `<button class="btn-primary btn-ic" data-play="${esc(r.mp4)}|${esc(r.name)}|${esc(r.preset || '')}">${ico('play', 13)} Смотреть</button>` : ''}
          ${(r.draft && r.image) ? `<button class="btn-upscale btn-ic" data-upscale="${esc(r.name)}" title="Дорендерить в полном качестве 480×480 с тем же seed">${ico('sparkles', 13)} В 480px</button>` : ''}
          <button class="btn-re btn-ic" data-useform="${esc(r.name)}" title="Подставить промпт и параметры этого видео в форму">${ico('clipboard', 14)}</button>
          <button class="btn-re btn-ic" data-zip="${esc(r.name)}" title="Скачать ZIP прогона">${ico('download', 14)}</button>
          <button class="btn-re btn-ic" data-rerun="${esc(r.name)}" ${r.image ? 'title="Запустить точную копию"' : 'disabled title="исходный PNG не найден"'}>${ico('rotate-ccw', 14)}</button>
        </div>
      </div>
    </div>`;
}

function renderRuns() {
  const _ico = typeof ico === 'function' ? ico : () => '';
  const fFav = typeof resFilterFav !== 'undefined' && resFilterFav;
  const fPreset = typeof resFilterPreset !== 'undefined' ? resFilterPreset : '';
  const fModel = typeof resFilterModel !== 'undefined' ? resFilterModel : '';
  const fTag = typeof resFilterTag !== 'undefined' ? resFilterTag : '';
  const fQ = typeof resFilterQuery !== 'undefined' ? resFilterQuery.trim().toLowerCase() : '';
  const visLim = (typeof showAll !== 'undefined' && showAll) ? 999999 : (typeof runsVisibleLimit !== 'undefined' ? runsVisibleLimit : 999999);
  const tagEl = typeof $ === 'function' ? $('fTag') : null;
  if (tagEl && typeof lastRuns !== 'undefined') {
    const allTags = new Set(['в игру', 'финал', 'переделать', 'тест']);
    lastRuns.forEach(r => (r.tags || []).forEach(t => allTags.add(t)));
    const curT = tagEl.value;
    tagEl.innerHTML = '<option value="">Все теги</option>' + [...allTags].map(t => `<option value="${esc(t)}">${esc(t)}</option>`).join('');
    tagEl.value = curT;
  }
  const matchFilter = r => {
    if (fFav && !r.fav) return false;
    if (fPreset && r.preset !== fPreset) return false;
    if (fModel && (r.engine || 'hunyuan') !== fModel) return false;
    if (fTag && !(r.tags || []).includes(fTag)) return false;
    if (fQ) {
      const hay = ((r.name || '') + ' ' + (r.prompt_name || '') + ' ' + (r.prompt || '') + ' ' + (r.note || '') + ' ' + (r.tags || []).join(' ')).toLowerCase();
      if (!hay.includes(fQ)) return false;
    }
    return true;
  };
  const projs = viewAllChats ? tree.projects : tree.projects.filter(p => p.id === curProject);
  const curProj = tree.projects.find(p => p.id === curProject);
  const focusChat = !viewAllChats && chatFocus && curProj && curProj.chats.find(c => c.id === curChat);
  $('resTitle').textContent = viewAllChats ? 'Последние результаты · все проекты'
    : focusChat ? 'Последние результаты · ' + focusChat.name : 'Последние результаты';
  $('chatBack').classList.toggle('hidden', !focusChat);
  // архив избранного соответствует тому, что на экране: чат → чат, проект → проект, «все» → всё
  favZipScope = viewAllChats ? {} : (focusChat ? {project: curProject, chat: curChat} : {project: curProject});
  const scopeRuns = viewAllChats ? lastRuns
    : focusChat ? lastRuns.filter(r => r.project === curProject && r.chat === curChat)
    : lastRuns.filter(r => r.project === curProject);
  const favAll = scopeRuns.filter(r => r.fav).length;
  const scopeLbl = viewAllChats ? '' : focusChat ? ' чата' : ' проекта';
  $('favZip').classList.toggle('hidden', !favAll);
  $('favZip').innerHTML = _ico('download', 14) + (favAll ? ' Избранное' + scopeLbl + ' (' + favAll + ') · ZIP' : ' Избранное · ZIP');
  $('favZip').title = 'Скачать одним архивом избранное (' + (viewAllChats ? 'всех проектов' : focusChat ? 'этого чата' : 'этого проекта') + ') — каждый прогон своей папкой с mp4, кадрами и JSON';
  let html = '';
  let hiddenMoreTotal = 0;
  for (const proj of projs) {
    if (viewAllChats) html += `<div class="projlabel">${esc(proj.name)}</div>`;
    const chats = focusChat ? proj.chats.filter(c => c.id === focusChat.id) : proj.chats;
    for (const c of chats) {
      const allChatRuns = lastRuns.filter(r => r.project === proj.id && r.chat === c.id);
      const runs = allChatRuns.filter(matchFilter);
      const shown = runs.slice(0, visLim);
      hiddenMoreTotal += Math.max(0, runs.length - shown.length);
      const favCnt = allChatRuns.filter(r => r.fav).length;
      html += `<div class="chatsec" data-chat="${esc(c.id)}" data-proj="${esc(proj.id)}">
        <div class="chathead" title="Открыть чат: генерация и результаты — только он">
          ${(!viewAllChats && c.id === curChat) ? '<span class="dot" title="Активный чат — генерация идёт сюда"></span>' : ''}
          <h3>${esc(c.name)}</h3><span class="cnt2">${runs.length || ''}</span>
          ${allChatRuns.length > favCnt ? `<button class="chdel keepfav" data-clearchat="${esc(proj.id)}|${esc(c.id)}" data-keepfav="1" data-cnt="${allChatRuns.length - favCnt}" title="Переместить в корзину все прогоны этого чата, кроме избранного (останется ${favCnt})"><span style="color:#ff4d6d">${_ico('heart', 13, 'fill')}</span>${_ico('trash', 13)}</button>` : ''}
          ${allChatRuns.length ? `<button class="chdel" data-clearchat="${esc(proj.id)}|${esc(c.id)}" data-cnt="${allChatRuns.length}" title="Переместить в корзину все прогоны этого чата">${_ico('trash', 13)}</button>` : ''}
        </div>
        <div class="chatrow">${shown.map(runCard).join('') ||
          (allChatRuns.length ? '<div class="chatempty">ничего не найдено по фильтру</div>' : '<div class="chatempty">пусто — сгенерируйте анимацию выше, она попадёт в этот чат</div>')}</div>
      </div>`;
    }
  }
  if (viewAllChats) {
    const allUn = lastRuns.filter(r => !r.project || !r.chat ||
      !tree.projects.some(p => p.id === r.project && p.chats.some(c => c.id === r.chat)));
    const un = allUn.filter(matchFilter);
    const unShown = un.slice(0, visLim);
    hiddenMoreTotal += Math.max(0, un.length - unShown.length);
    if (allUn.length) {
      const favUn = allUn.filter(r => r.fav).length;
      html += `<div class="projlabel">Без проекта</div><div class="chatsec" data-unassigned="1">
        <div class="chathead" title="Прогоны, чей проект или чат удалён (или созданные до проектов)">
          <span class="cnt2">${un.length}</span>
          ${allUn.length > favUn ? `<button class="chdel keepfav" data-clearun="1" data-keepfav="1" data-cnt="${allUn.length - favUn}" title="Переместить в корзину все прогоны без проекта, кроме избранного (останется ${favUn})"><span style="color:#ff4d6d">${_ico('heart', 13, 'fill')}</span>${_ico('trash', 13)}</button>` : ''}
          ${allUn.length ? `<button class="chdel" data-clearun="1" data-cnt="${allUn.length}" title="Переместить в корзину все прогоны без проекта">${_ico('trash', 13)}</button>` : ''}
        </div>
        <div class="chatrow">${unShown.map(runCard).join('')}</div></div>`;
    }
  }
  if (hiddenMoreTotal > 0) {
    html += `<div class="load-more-row" id="loadMoreRow"><button type="button" class="btn-ghost" data-loadmore="1">Показать ещё (осталось ${hiddenMoreTotal}) →</button></div>`;
  }
  $('resGrid').innerHTML = html || '<div class="empty">Создайте проект и чат, затем сгенерируйте первую анимацию</div>';
  bindRunCards();
}

let loadMoreObs = null;
function bindRunCards() {
  if (loadMoreObs) { loadMoreObs.disconnect(); loadMoreObs = null; }
  const lmBtn = $('resGrid').querySelector('[data-loadmore]');
  if (lmBtn) {
    const loadNext = () => { runsVisibleLimit += 24; renderRuns(); };
    lmBtn.onclick = loadNext;
    if (typeof IntersectionObserver !== 'undefined') {
      loadMoreObs = new IntersectionObserver(entries => {
        if (entries.some(e => e.isIntersecting)) loadNext();
      }, {rootMargin: '260px'});
      loadMoreObs.observe(lmBtn);
    }
  }
  $('resGrid').querySelectorAll('.chathead').forEach(h => h.onclick = async e => {
    if (e.target.closest('.chdel')) return;
    const sec = h.closest('.chatsec');
    if (sec.dataset.unassigned) return;   // «Без проекта» — не чат, открывать нечего
    curProject = sec.dataset.proj; curChat = sec.dataset.chat; viewAllChats = false; chatFocus = true;
    runsVisibleLimit = 24;
    localStorage.setItem('proj', curProject); localStorage.setItem('chat', curChat);
    renderNav(); renderRuns(); loadRuns();
  });
  const bind = (sel, fn) => $('resGrid').querySelectorAll(sel).forEach(b => b.onclick = e => { e.stopPropagation(); fn(b); });
  bind('[data-play]', b => {
    const [mp4, name, p] = b.dataset.play.split('|');
    if (compareMode) { toggleComparePick(name); return; }
    playVideo(name, mp4, p);
  });
  bind('[data-useform]', b => useRunInForm(b.dataset.useform));
  bind('[data-fav]', async b => {
    const run = b.dataset.fav;
    const on = !b.classList.contains('on');
    const label = on ? 'Убрать из избранного' : 'Добавить в избранное';
    b.classList.toggle('on', on); b.title = label; b.setAttribute('aria-label', label);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
    try {
      await api('/api/fav', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({run, fav: on})});
      const rr = lastRuns.find(x => x.name === run);
      if (rr) rr.fav = on;
      renderRuns();
    } catch (e) {
      b.classList.toggle('on', !on); b.title = 'Добавить в избранное';
      toast('Не удалось изменить избранное: ' + e.message, 'err');
    }
  });
  bind('[data-rerun]', b => rerun(b.dataset.rerun));
  bind('[data-upscale]', b => rerun(b.dataset.upscale, {forceFinal: true}));
  bind('[data-folder]', b => b.dataset.folder && openFolder(b.dataset.folder));
  bind('[data-loop]', b => { const [run, p] = b.dataset.loop.split('|'); selectRun(run, p); });
  // наведение мыши: видео играет прямо в превью карточки, уход мыши — стоп
  $('resGrid').querySelectorAll('.rcard[data-play]').forEach(c => {
    let vid = null, timer = null;
    const stop = () => {
      clearTimeout(timer);
      if (vid) { vid.pause(); vid.removeAttribute('src'); vid.load(); vid.remove(); vid = null; }
    };
    c.addEventListener('mouseenter', () => {
      timer = setTimeout(() => {
        const mp4 = c.dataset.play.split('|')[0];
        const thumb = c.querySelector('.rthumb');
        if (!mp4 || !thumb) return;
        vid = document.createElement('video');
        vid.className = 'rvid';
        vid.muted = true; vid.loop = true; vid.playsInline = true;
        vid.src = fileUrl(mp4);
        vid.addEventListener('canplay', () => { if (!vid.paused) return; vid.play().catch(() => {}); });
        thumb.appendChild(vid);
        vid.play().catch(() => {});
      }, 200);
    });
    c.addEventListener('mouseleave', stop);
  });
  bind('[data-del]', b => {
    const run = b.dataset.del;
    api('/api/run-delete', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({run})})
      .then(res => {
        loadRuns(); refreshTrashBadge();
        toast('Прогон перемещён в корзину', 'info', 7000, res && res.trash_id ? {
          label: 'Отменить',
          onClick: () => api('/api/trash/restore', {method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({id: res.trash_id})}).then(() => { loadRuns(); refreshTrashBadge(); toast('Прогон восстановлен', 'ok'); })
            .catch(e => toast(e.message, 'err'))
        } : null);
      })
      .catch(e => toast('Не удалось удалить: ' + e.message, 'err'));
  });
  bind('[data-zip]', b => {
    const run = b.dataset.zip;
    const a = document.createElement('a');
    a.href = BASE + '/api/run-zip?run=' + encodeURIComponent(run) + (authToken ? '&auth=' + authToken : '');
    a.download = run + '.zip';
    document.body.appendChild(a); a.click(); a.remove();
  });
  // перетаскивание карточки: в чат — перемещение, наружу (папка/Telegram) — ZIP через DownloadURL
  $('resGrid').querySelectorAll('.rcard').forEach(c => {
    c.setAttribute('draggable', 'true');
    c.addEventListener('dragstart', e => {
      draggedRun = c.dataset.run;
      e.dataTransfer.effectAllowed = 'copyMove';
      e.dataTransfer.setData('text/plain', draggedRun);
      e.dataTransfer.setData('DownloadURL', 'application/zip:' + draggedRun + '.zip:' +
        location.origin + BASE + '/api/run-zip?run=' + encodeURIComponent(draggedRun) +
        (authToken ? '&auth=' + authToken : ''));
    });
    c.addEventListener('dragend', () => {
      draggedRun = null;
      document.querySelectorAll('.drop').forEach(el => el.classList.remove('drop'));
    });
  });
  bind('[data-clearchat]', b => {
    const [project, chat] = b.dataset.clearchat.split('|');
    const keepFav = b.hasAttribute('data-keepfav');
    const what = keepFav ? 'все прогоны этого чата, кроме избранного' : 'все прогоны в этом чате';
    if (!confirm('Переместить в корзину ' + what + ' (' + b.dataset.cnt + ' шт.)? Их можно восстановить в течение 7 дней.')) return;
    api('/api/chat-clear', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({project, chat, keep_fav: keepFav})})
      .then(() => { loadRuns(); pollJobs(); refreshTrashBadge(); toast('Перемещено в корзину', 'info'); })
      .catch(e => toast('Не удалось удалить: ' + e.message, 'err'));
  });
  bind('[data-clearun]', b => {
    const keepFav = b.hasAttribute('data-keepfav');
    const what = keepFav ? 'все прогоны без проекта, кроме избранного' : 'все прогоны без проекта';
    if (!confirm('Переместить в корзину ' + what + ' (' + b.dataset.cnt + ' шт.)? Их можно восстановить в течение 7 дней.')) return;
    api('/api/chat-clear', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({unassigned: true, keep_fav: keepFav})})
      .then(() => { loadRuns(); pollJobs(); refreshTrashBadge(); toast('Перемещено в корзину', 'info'); })
      .catch(e => toast('Не удалось удалить: ' + e.message, 'err'));
  });
  $('resGrid').querySelectorAll('.rmenu > button').forEach(b =>
    b.onclick = e => { e.stopPropagation(); b.parentElement.classList.toggle('open'); });
}
document.addEventListener('click', e => {
  if (!e.target.closest('.rmenu')) document.querySelectorAll('.rmenu.open').forEach(m => m.classList.remove('open'));
});

async function loadInputs() {
  const names = await api('/api/inputs');
  $('existing').innerHTML = '<option value="">…или выбрать из готовых в inputs</option>' +
    names.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join('');
}
function renderPresets() {
  const list = presetCatalog.filter(p => {
    if (presetFilter === 'loop') return !p.oneshot;
    if (presetFilter === 'oneshot') return !!p.oneshot;
    if (presetFilter === 'mine') return !p.builtin;
    return true;
  });
  $('presets').innerHTML = list.map(p => `
    <button type="button" class="preset${presetSel.has(p.id) ? ' active' : ''}" data-preset="${esc(p.id)}">
      <span class="p-head"><span class="ic">${presetIconHtml(p.id, 15)}</span><span class="p-title">${esc(presetLabel(p.id))}</span>${p.oneshot ? '<span class="once">1×</span>' : ''}</span>
      <small>${esc(p.desc || PRESET_DESC[p.id] || '')}</small>
      <span class="pedit" data-pedit="${esc(p.id)}" role="button" title="Посмотреть / изменить текст пресета">${ico('edit', 12)}</span>
    </button>`).join('') +
    `<button type="button" class="preset${presetSel.has('custom') ? ' active' : ''}" data-preset="custom">
      <span class="p-head"><span class="ic">${ico('pen-tool', 15)}</span><span class="p-title">Своё описание</span></span>
      <small>свободный промпт</small>
      <span class="pedit" data-pedit-custom="1" role="button" title="Открыть редактор промптов">${ico('edit', 12)}</span>
    </button>`;
  $('customRow').classList.toggle('hidden', !presetSel.has('custom'));
  $('btnResetPresets').classList.toggle('hidden', presetSel.size <= 1);
  $('presets').querySelectorAll('.preset').forEach(b => b.onclick = e => {
    const edC = e.target.closest('[data-pedit-custom]');
    if (edC) { e.stopPropagation(); presetSel.add('custom'); renderPresets(); openPromptPanel(); return; }
    const ed = e.target.closest('[data-pedit]');
    if (ed) { e.stopPropagation(); openPresetEditor(ed.dataset.pedit); return; }
    const id = b.dataset.preset, on = presetSel.has(id);
    if (on && presetSel.size === 1) return;   // хотя бы одна анимация должна остаться выбранной
    presetSel[on ? 'delete' : 'add'](id);
    b.classList.toggle('active', !on);
    $('customRow').classList.toggle('hidden', !presetSel.has('custom'));
    $('btnResetPresets').classList.toggle('hidden', presetSel.size <= 1);
    if (id === 'custom' && !on) {
      if (!prompts.length) { prompts = [{name: '', text: '', on: true}]; renderInlinePrompts(); }
      updateFinalPromptPreview();
      if (!prompts.some(p => (p.text || '').trim())) openPromptPanel();
    }
    syncTotal();
  });
  syncTotal();
}
async function loadPresets() {
  presetCatalog = await api('/api/presets');
  oneshotIds = new Set(presetCatalog.filter(p => p.oneshot).map(p => p.id));
  renderPresets();
  // Populate preset filter in results toolbar
  const fp = $('fPreset');
  if (fp) {
    const cur = fp.value;
    fp.innerHTML = '<option value="">Все анимации</option>' +
      presetCatalog.map(p => `<option value="${esc(p.id)}">${esc(presetLabel(p.id))}</option>`).join('') +
      '<option value="custom">Своё описание</option>';
    fp.value = cur;
  }
}
document.querySelectorAll('[data-pfilter]').forEach(b => b.onclick = () => {
  presetFilter = b.dataset.pfilter;
  document.querySelectorAll('[data-pfilter]').forEach(x => x.classList.toggle('active', x === b));
  renderPresets();
});
$('btnResetPresets').onclick = () => {
  const first = [...presetSel][0] || 'walk';
  presetSel = new Set([first]);
  renderPresets();
};

// — редактор пресетов (создание и правка workflows/prompts/*.txt прямо из UI) —
let editingPresetBuiltin = false;
function openPresetEditor(pid) {
  const p = pid ? presetCatalog.find(x => x.id === pid) : null;
  editingPresetBuiltin = !!(p && p.builtin);
  $('peModalTitle').textContent = p ? ('Пресет: ' + presetLabel(p.id)) : 'Новый пресет анимации';
  $('peId').value = p ? p.id : '';
  $('peId').disabled = !!p;
  $('peName').value = p ? presetLabel(p.id) : '';
  $('peDesc').value = p ? (p.desc || PRESET_DESC[p.id] || '') : '';
  $('peOneshot').checked = p ? !!p.oneshot : false;
  $('peText').value = p ? (p.text || '') : 'The single character from the reference image performs ... {view_pose}. Preserve the exact character identity, silhouette, face, details, proportions, colors and textures. {view_camera}, stationary camera, no zoom or rotation.\\nThe background remains perfectly uniform solid chroma-key {chroma}.';
  $('peDelete').classList.toggle('hidden', !p || p.builtin);
  $('presetEditModal').classList.remove('hidden');
}
$('btnNewPreset').onclick = () => openPresetEditor(null);
$('peCopyToPrompt').onclick = () => {
  const txt = $('peText').value.trim();
  const title = $('peName').value.trim();
  if (!txt) return;
  presetSel = new Set(['custom']);
  prompts = [{name: title, text: txt, on: true}];
  activePromptIdx = 0;
  renderPresets();
  renderInlinePrompts();
  saveChatPromptsDebounced();
  $('presetEditModal').classList.add('hidden');
  openPromptPanel();
  toast('Текст пресета перенесён в редактор промптов', 'ok');
};
$('peSave').onclick = async () => {
  const id = $('peId').value.trim();
  const name = $('peName').value.trim();
  const desc = $('peDesc').value.trim();
  const oneshot = $('peOneshot').checked;
  const text = $('peText').value.trim();
  if (!id) { toast('Укажите ID пресета латиницей', 'err'); return; }
  if (text.length < 10) { toast('Текст пресета — минимум 10 символов', 'err'); return; }
  try {
    const r = await api('/api/presets/save', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({id, name, desc, oneshot, text})});
    $('presetEditModal').classList.add('hidden');
    await loadPresets();
    toast('Пресет «' + (name || r.id) + '» сохранён', 'ok');
  } catch (e) { toast(e.message, 'err'); }
};
$('peDelete').onclick = async () => {
  const id = $('peId').value.trim();
  if (!id || !confirm('Удалить пользовательский пресет «' + id + '»?')) return;
  try {
    await api('/api/presets/delete', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({id})});
    presetSel.delete(id);
    if (!presetSel.size) presetSel.add('walk');
    $('presetEditModal').classList.add('hidden');
    await loadPresets();
    toast('Пресет удалён', 'info');
  } catch (e) { toast(e.message, 'err'); }
};

// чип задачи в очереди: у «Своего описания» — заголовок промпта (или первые 2 слова)
function jobChip(j) {
  if (j.preset === 'custom' && j.prompt_label)
    return `<span class="chip" title="Своё описание: ${esc(j.prompt_label)}">${ico('pen-tool', 12)} ${esc(j.prompt_label)}</span>`;
  return presetChip(j.preset);
}
function presetChip(p, cls) {
  const one = oneshotIds.has(p);
  return `<span class="chip${one ? ' one' : ''}${cls ? ' ' + cls : ''}">${presetIconHtml(p, 12)} ${esc(presetLabel(p))}</span>`;
}

// мультивыбор: «единицы генерации» = выбранные анимации (стандартные по одной,
// «Своё описание» — по включённому промпту); итоговые видео = единицы × генерации × изображения
function selUnits() {
  const std = [...presetSel].filter(p => p !== 'custom').length;
  const onPrompts = prompts.filter(p => p.on !== false && (p.text || '').trim()).length;
  return std + (presetSel.has('custom') ? onPrompts : 0);
}
function plural(n, one, few, many) {
  const m10 = n % 10, m100 = n % 100;
  return n + ' ' + (m10 === 1 && m100 !== 11 ? one : (m10 >= 2 && m10 <= 4 && (m100 < 12 || m100 > 14)) ? few : many);
}
function syncTotal() {
  const repeats = Math.min(50, Math.max(1, Math.round(+$('repeatCnt').value || 1)));
  const imgs = Math.max(1, batchImages.filter(Boolean).length || (currentImage ? 1 : 0));
  const units = Math.max(1, selUnits());
  const names = [...presetSel].map(p => presetLabel(p));
  const cnt = $('presetCnt');
  if (cnt) cnt.textContent = names.length > 1 ? 'выбрано: ' + names.join(', ') : '';
  const t = $('totalVideos');
  if (t) {
    t.textContent = '→ ' + units * repeats * imgs + ' видео';
    t.title = plural(units, 'анимация', 'анимации', 'анимаций') + ' × ' +
              plural(repeats, 'генерация', 'генерации', 'генераций') + ' × ' +
              plural(imgs, 'изображение', 'изображения', 'изображений');
  }
  if (typeof updateGpuAdvisor === 'function') updateGpuAdvisor();
}

// — полноэкранная боковая студия промптов + серверное хранение по чатам + библиотека шаблонов —
let prompts = [];
try { prompts = JSON.parse(localStorage.getItem('prompts') || '[]'); } catch (e) {}
if (!Array.isArray(prompts)) prompts = [];
prompts = prompts.map(p => typeof p === 'string'
  ? { name: '', text: p, on: true }
  : { name: String((p && p.name) || '').slice(0, 60), text: String((p && p.text) || ''), on: !p || p.on !== false });
const PROMPT_PH = 'Опишите действие (можно коротко — стабилизацию и фон добавим сами), например: swings a sword twice and returns to ready stance';
const PROMPT_NAME_PH = 'Название (опционально) — например, «удар мечом»';
const PROMPT_MODIFIERS = [
  ['На месте', 'performing the motion strictly in place with no horizontal displacement'],
  ['Плавный цикл', 'smooth seamless repeating loop cycle'],
  ['Одиночное 1×', 'single clean one-shot action, no repetition'],
  ['Плавно', 'calm smooth gentle tempo'],
  ['Энергично', 'fast energetic snappy motion with clear anticipation'],
  ['Плащ / волосы', 'secondary motion on clothes, hair and cape flowing naturally'],
  ['Эффект свечения', 'subtle magical glow effect around the hands or weapon'],
];

let syncedPromptChatKey = null;
let promptSaveTimer = null;
let activePromptIdx = 0;

function renderModChips() {
  const box = $('modChips');
  if (!box) return;
  box.innerHTML = PROMPT_MODIFIERS.map(([lbl, sn], i) =>
    `<button type="button" class="modchip" data-mod="${i}" title="${esc(sn)}">+ ${esc(lbl)}</button>`
  ).join('');
  box.querySelectorAll('[data-mod]').forEach(b => b.onclick = () => {
    const [, snippet] = PROMPT_MODIFIERS[+b.dataset.mod];
    if (!prompts.length) prompts.push({name: '', text: '', on: true});
    const idx = (activePromptIdx >= 0 && activePromptIdx < prompts.length) ? activePromptIdx : 0;
    const active = prompts[idx] || prompts[0];
    if (!active.text.toLowerCase().includes(snippet.toLowerCase().slice(0, 18))) {
      active.text = (active.text.trim() ? active.text.trim().replace(/[.!?]?$/, ', ') : 'The character ') + snippet + '.';
    }
    renderInlinePrompts();
    saveChatPromptsDebounced();
  });
}
renderModChips();

function composePreviewText(rawText) {
  let out = String(rawText || '').trim();
  const bgTxt = {green:'green RGB(0,255,0)', blue:'blue RGB(0,0,255)', magenta:'magenta RGB(255,0,255)'}[bgVal] || 'green RGB(0,255,0)';
  const vp = (viewMeta.pose && viewMeta.pose[viewVal]) || '';
  const vc = (viewMeta.camera && viewMeta.camera[viewVal]) || '';
  out = out.replace(/\\{chroma\\}/g, bgTxt).replace(/\\{view_pose\\}/g, vp).replace(/\\{view_camera\\}/g, vc);
  if (stabilizePrompts && viewMeta.stability_tail && !out.toLowerCase().includes('preserve the exact character identity')) {
    out = (out + ' ' + viewMeta.stability_tail.replace(/\\{view_camera\\}/g, vc)).trim();
  }
  const ctail = (viewMeta.chroma_tail && viewMeta.chroma_tail[bgVal]) || '';
  if (ctail && !out.toLowerCase().includes('chroma-key')) out = (out + ' ' + ctail).trim();
  return out;
}
function updateFinalPromptPreview() {
  const el = $('finalPromptPreview');
  if (!el) return;
  const focused = prompts[activePromptIdx];
  const target = (focused && (focused.text || '').trim())
    ? focused
    : prompts.find(p => p.on !== false && (p.text || '').trim());
  el.textContent = target ? composePreviewText(target.text) : 'Введите текст промпта слева, чтобы увидеть итоговый запрос к модели…';
}

function renderInlinePrompts() {
  const box = $('inlinePromptList');
  if (!box) return;
  if (!prompts.length) prompts = [{name: '', text: '', on: true}];
  if (activePromptIdx >= prompts.length) activePromptIdx = Math.max(0, prompts.length - 1);
  box.innerHTML = prompts.map((p, i) => `
    <div class="ip-item${p.on === false ? ' off' : ''}${i === activePromptIdx ? ' editing' : ''}" data-ip="${i}">
      <div class="ip-head">
        <input type="checkbox" class="ip-on" data-i="${i}" ${p.on !== false ? 'checked' : ''} title="Включить вариант в генерацию" style="min-width:auto">
        <span class="pnum">${i + 1}</span>
        <input type="text" class="ip-name" data-i="${i}" maxlength="60" placeholder="${PROMPT_NAME_PH}" value="${esc(p.name || '')}">
        <button type="button" class="fchip ip-save-lib" data-i="${i}" title="Сохранить в общую библиотеку шаблонов">${ico('save', 13)}</button>
        <button type="button" class="fchip ip-dup" data-i="${i}" title="Дублировать вариант">${ico('copy', 13)}</button>
        ${prompts.length > 1 ? `<button type="button" class="fchip ip-del" data-i="${i}" title="Удалить вариант">${ico('x', 13)}</button>` : ''}
      </div>
      <textarea class="ip-text" data-i="${i}" rows="3" style="min-height:86px" placeholder="${PROMPT_PH}">${esc(p.text || '')}</textarea>
    </div>`).join('');
  const setEditing = idx => {
    activePromptIdx = idx;
    box.querySelectorAll('.ip-item').forEach(el => el.classList.toggle('editing', +el.dataset.ip === idx));
    updateFinalPromptPreview();
  };
  box.querySelectorAll('.ip-on').forEach(el => el.onchange = () => {
    const i = +el.dataset.i;
    prompts[i].on = el.checked;
    el.closest('.ip-item').classList.toggle('off', !el.checked);
    renderPromptBtn(); updateFinalPromptPreview(); saveChatPromptsDebounced();
  });
  box.querySelectorAll('.ip-name').forEach(el => {
    el.onfocus = () => setEditing(+el.dataset.i);
    el.oninput = () => {
      prompts[+el.dataset.i].name = el.value.slice(0, 60);
      renderPromptBtn(); saveChatPromptsDebounced();
    };
  });
  box.querySelectorAll('.ip-text').forEach(el => {
    el.onfocus = () => setEditing(+el.dataset.i);
    el.oninput = () => {
      prompts[+el.dataset.i].text = el.value;
      renderPromptBtn(); updateFinalPromptPreview(); saveChatPromptsDebounced();
    };
  });
  box.querySelectorAll('.ip-dup').forEach(el => el.onclick = () => {
    const i = +el.dataset.i;
    const src = prompts[i];
    if (!src) return;
    prompts.splice(i + 1, 0, {name: src.name ? (src.name + ' (копия)').slice(0, 60) : '', text: src.text, on: true});
    activePromptIdx = i + 1;
    renderInlinePrompts(); saveChatPromptsDebounced();
  });
  box.querySelectorAll('.ip-del').forEach(el => el.onclick = () => {
    prompts.splice(+el.dataset.i, 1);
    if (!prompts.length) prompts.push({name: '', text: '', on: true});
    activePromptIdx = Math.min(activePromptIdx, prompts.length - 1);
    renderInlinePrompts(); renderPromptBtn(); saveChatPromptsDebounced();
  });
  box.querySelectorAll('.ip-save-lib').forEach(el => el.onclick = async () => {
    const item = prompts[+el.dataset.i];
    if (!item || (item.text || '').trim().length < 5) { toast('Сначала введите текст промпта', 'err'); return; }
    try {
      const r = await api('/api/prompts/library', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({action: 'add', name: item.name, text: item.text, view: viewVal})});
      promptLibrary = r.library || [];
      renderPromptLibrary();
      toast('Промпт сохранён в общую библиотеку', 'ok');
    } catch (e) { toast(e.message, 'err'); }
  });
  updateFinalPromptPreview();
  renderPromptBtn();
}

function renderPromptLibrary() {
  const cnt = $('libCnt');
  if (cnt) cnt.textContent = promptLibrary.length ? ('(' + promptLibrary.length + ')') : '';
  const box = $('promptLibList');
  if (!box) return;
  const q = ($('libSearchIn') ? $('libSearchIn').value : '').trim().toLowerCase();
  const filtered = q ? promptLibrary.filter(it => ((it.name || '') + ' ' + (it.text || '')).toLowerCase().includes(q)) : promptLibrary;
  box.innerHTML = filtered.length ? filtered.map(it => `
    <div class="lib-row">
      <div class="lt"><span class="ln">${esc(it.name)}</span><span class="lx" title="${esc(it.text)}">${esc(it.text)}</span></div>
      <button type="button" class="fchip" data-libuse="${esc(it.id)}">Вставить</button>
      <button type="button" class="fchip" data-libdel="${esc(it.id)}" title="Удалить">${ico('trash', 12)}</button>
    </div>`).join('') : `<div class="note" style="padding:10px;font-size:12px">${promptLibrary.length ? 'Ничего не найдено' : 'Библиотека пуста — нажмите дискету у любого промпта, чтобы сохранить шаблон для всех проектов.'}</div>`;
  box.querySelectorAll('[data-libuse]').forEach(b => b.onclick = () => {
    const it = promptLibrary.find(x => x.id === b.dataset.libuse);
    if (!it) return;
    if (prompts.length === 1 && !(prompts[0].text || '').trim()) {
      prompts[0] = {name: it.name, text: it.text, on: true};
      activePromptIdx = 0;
    } else {
      prompts.push({name: it.name, text: it.text, on: true});
      activePromptIdx = prompts.length - 1;
    }
    if (it.view) setViewVal(it.view);
    renderInlinePrompts();
    saveChatPromptsDebounced();
    toast('Шаблон вставлен в чат', 'ok');
  });
  box.querySelectorAll('[data-libdel]').forEach(b => b.onclick = async () => {
    try {
      const r = await api('/api/prompts/library', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({action: 'delete', id: b.dataset.libdel})});
      promptLibrary = r.library || [];
      renderPromptLibrary();
    } catch (e) { toast(e.message, 'err'); }
  });
}
if ($('libSearchIn')) $('libSearchIn').oninput = renderPromptLibrary;

function setViewVal(v) {
  viewVal = v || 'auto';
  localStorage.setItem('viewVal', viewVal);
  ['viewSeg', 'psViewSeg'].forEach(id => {
    const seg = $(id);
    if (seg) seg.querySelectorAll('button').forEach(b => b.classList.toggle('active', b.dataset.view === viewVal));
  });
  updateFinalPromptPreview();
  renderPromptBtn();
}
['viewSeg', 'psViewSeg'].forEach(id => {
  const seg = $(id);
  if (seg) seg.querySelectorAll('button').forEach(b => b.onclick = () => {
    setViewVal(b.dataset.view);
    saveChatPromptsDebounced();
  });
});
setViewVal(viewVal);

$('stabilizeChk').checked = stabilizePrompts;
$('stabilizeChk').onchange = () => {
  stabilizePrompts = $('stabilizeChk').checked;
  localStorage.setItem('stabilizePrompts', stabilizePrompts ? '1' : '0');
  updateFinalPromptPreview();
  renderPromptBtn();
  saveChatPromptsDebounced();
};
$('negPromptIn').oninput = () => { negativePrompt = $('negPromptIn').value; saveChatPromptsDebounced(); };
$('btnInlineAddPrompt').onclick = () => {
  prompts.push({name: '', text: '', on: true});
  activePromptIdx = prompts.length - 1;
  renderInlinePrompts();
  const tas = $('inlinePromptList').querySelectorAll('textarea');
  if (tas.length) {
    const last = tas[tas.length - 1];
    last.focus();
    last.scrollIntoView({block: 'nearest', behavior: 'smooth'});
  }
};

async function flushSaveChatPrompts() {
  localStorage.setItem('prompts', JSON.stringify(prompts));
  if (!curProject || !curChat) return;
  try {
    await api('/api/prompts/chat', {
      method: 'POST', quiet: true,
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({project: curProject, chat: curChat, prompts, view: viewVal, stabilize: stabilizePrompts, negative: negativePrompt}),
    });
    if ($('promptSyncNote')) $('promptSyncNote').textContent = '· сохранено';
  } catch (e) {}
}
function saveChatPromptsDebounced() {
  localStorage.setItem('prompts', JSON.stringify(prompts));
  if (!curProject || !curChat) return;
  clearTimeout(promptSaveTimer);
  promptSaveTimer = setTimeout(flushSaveChatPrompts, 450);
}
async function syncChatPrompts() {
  const key = (curProject && curChat) ? (curProject + ':' + curChat) : '';
  if (!key || key === syncedPromptChatKey) return;
  syncedPromptChatKey = key;
  try {
    const data = await api('/api/prompts?project=' + encodeURIComponent(curProject) + '&chat=' + encodeURIComponent(curChat), {quiet: true});
    if (data.views) viewMeta = data.views;
    promptLibrary = data.library || [];
    renderPromptLibrary();
    const cs = data.chat_state || {};
    if (Array.isArray(cs.prompts) && cs.prompts.length) {
      prompts = cs.prompts.map(p => ({name: p.name || '', text: p.text || '', on: p.on !== false}));
    } else {
      prompts = [{name: '', text: '', on: true}];
    }
    activePromptIdx = 0;
    if (cs.view) setViewVal(cs.view);
    stabilizePrompts = cs.stabilize !== false;
    $('stabilizeChk').checked = stabilizePrompts;
    negativePrompt = cs.negative || '';
    $('negPromptIn').value = negativePrompt;
    renderInlinePrompts();
    if ($('promptSyncNote')) $('promptSyncNote').textContent = '';
  } catch (e) {}
}

function renderPromptBtn() {
  const withText = prompts.filter(p => (p.text || '').trim());
  const activeList = withText.filter(p => p.on !== false);
  const on = activeList.length;
  const viewNames = {auto:'Авто', front:'Анфас', side:'Профиль', iso:'3/4 Изо', top:'Сверху'};
  const cnt = $('psBarCount');
  if (cnt) cnt.textContent = on ? (on + ' активн.') : 'не заполнено';
  const prev = $('psBarPreview');
  if (prev) {
    if (on) {
      const first = activeList[0];
      const title = (first.name || first.text.trim()).slice(0, 70);
      prev.textContent = (on > 1 ? `${title} (+ ещё ${on - 1})` : title) +
        ` · ${viewNames[viewVal] || 'Авто'}${stabilizePrompts ? ' · стабилизация' : ''}${negativePrompt.trim() ? ' · негатив' : ''}`;
    } else {
      prev.textContent = 'Нажмите «Редактор промптов», чтобы написать описания или выбрать из библиотеки';
    }
  }
  const sum = $('psSummary');
  if (sum) {
    sum.textContent = `Активно: ${on} из ${prompts.length} · сохраняется отдельно для текущего чата`;
  }
  syncTotal();
}
function updateNegHint() {
  const el = $('negCfgHint');
  if (!el) return;
  const m = typeof curModel === 'function' ? curModel() : null;
  if (!m) { el.classList.add('hidden'); return; }
  const cfg = Number(m.params && m.params.cfg !== undefined ? m.params.cfg : 1);
  el.classList.remove('hidden');
  if (cfg <= 1) {
    el.style.color = '#fcd34d';
    el.innerHTML = `${ico('alert-triangle', 12)} Для <b>${esc(m.name)}</b> (ускоренная, CFG ${cfg}) негативный промпт не учитывается — ограничения пишите в основном тексте или выберите модель с CFG &gt; 1 (например Wan 2.2).`;
  } else {
    el.style.color = '#86efac';
    el.innerHTML = `${ico('check', 12)} Работает для <b>${esc(m.name)}</b> (CFG ${cfg}).`;
  }
}
function openPromptPanel() {
  const proj = tree.projects.find(p => p.id === curProject);
  const chat = proj && proj.chats.find(c => c.id === curChat);
  if ($('psChatBadge')) $('psChatBadge').textContent = proj && chat ? `${proj.name} · ${chat.name}` : 'Текущий чат';
  renderInlinePrompts();
  renderPromptLibrary();
  updateNegHint();
  $('promptWrap').classList.remove('hidden');
  const firstTa = $('inlinePromptList').querySelector('textarea');
  if (firstTa) setTimeout(() => firstTa.focus(), 60);
}
function closePromptPanel() { $('promptWrap').classList.add('hidden'); }
$('btnPrompts').onclick = openPromptPanel;
if ($('promptCloseX')) $('promptCloseX').onclick = closePromptPanel;
$('promptCancel').onclick = closePromptPanel;
$('promptWrap').onclick = e => { if (e.target === e.currentTarget) closePromptPanel(); };
$('promptSave').onclick = async () => {
  const active = prompts.filter(p => p.on !== false && (p.text || '').trim());
  if (active.some(p => p.text.trim().length < 10)) {
    toast('Каждый активный промпт должен быть не короче 10 символов', 'err');
    return;
  }
  clearTimeout(promptSaveTimer);
  await flushSaveChatPrompts();
  renderPromptBtn();
  closePromptPanel();
  toast('Промпты чата сохранены', 'ok');
};
renderInlinePrompts();

// — готовые наборы анимаций для персонажа —
document.querySelectorAll('#packBar [data-pack]').forEach(btn => btn.onclick = () => {
  const pack = ANIM_PACKS[btn.dataset.pack];
  if (!pack) return;
  const avail = new Set(presetCatalog.map(p => p.id));
  const picked = pack.ids.filter(id => !avail.size || avail.has(id));
  if (!picked.length) return;
  presetFilter = 'all';
  document.querySelectorAll('[data-pfilter]').forEach(x => x.classList.toggle('active', x.dataset.pfilter === 'all'));
  presetSel = new Set(picked);
  renderPresets();
  toast(`${pack.label}: выбрано ${picked.length} анимаций`, 'ok');
});

// — фильтры результатов, сравнение 2 видео и «Взять настройки в форму» —
$('fFavOnly').onclick = () => {
  resFilterFav = !resFilterFav;
  runsVisibleLimit = 24;
  $('fFavOnly').classList.toggle('active', resFilterFav);
  renderRuns();
};
$('fPreset').onchange = () => { resFilterPreset = $('fPreset').value; runsVisibleLimit = 24; renderRuns(); };
$('fModel').onchange = () => { resFilterModel = $('fModel').value; runsVisibleLimit = 24; renderRuns(); };
$('fTag').onchange = () => { resFilterTag = $('fTag').value; runsVisibleLimit = 24; renderRuns(); };
$('fSearch').oninput = () => { resFilterQuery = $('fSearch').value; runsVisibleLimit = 24; renderRuns(); };

function updateCompareBtn() {
  const btn = $('btnCompareMode');
  if (!btn) return;
  btn.classList.toggle('active', compareMode);
  btn.innerHTML = ico('columns', 13) + (compareMode ? ` Выбор (${comparePicks.length}/2)` : ' Сравнить 2');
}
$('btnCompareMode').onclick = () => {
  compareMode = !compareMode;
  comparePicks = [];
  updateCompareBtn();
  renderRuns();
  if (compareMode) toast('Кликните по 2 карточкам видео для синхронного сравнения', 'info');
};
function toggleComparePick(runName) {
  const idx = comparePicks.indexOf(runName);
  if (idx >= 0) comparePicks.splice(idx, 1);
  else if (comparePicks.length < 2) comparePicks.push(runName);
  updateCompareBtn();
  renderRuns();
  if (comparePicks.length === 2) {
    openCompareModal(comparePicks[0], comparePicks[1]);
    compareMode = false;
    comparePicks = [];
    updateCompareBtn();
    renderRuns();
  }
}
function openCompareModal(nameA, nameB) {
  const a = lastRuns.find(r => r.name === nameA);
  const b = lastRuns.find(r => r.name === nameB);
  if (!a || !b || !a.mp4 || !b.mp4) { toast('Оба прогона должны содержать mp4', 'err'); return; }
  const col = r => {
    const eng = r.engine_name || r.engine || 'hunyuan';
    return `<div class="cmp-col">
      <div style="font-weight:600;margin-bottom:6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${esc(r.name)}">${esc(r.name)}</div>
      <video class="cmp-vid" src="${fileUrl(r.mp4)}" loop autoplay muted playsinline></video>
      <div class="cmp-meta">${presetChip(r.preset || 'walk')} · <b>${esc(eng)}</b> · seed: ${r.seed ?? '—'} · ${r.frames} к. (${+((r.fps ?? 24)).toFixed(1)} fps)${r.prompt_name ? '<br>' + esc(r.prompt_name) : ''}</div>
    </div>`;
  };
  $('cmpGrid').innerHTML = col(a) + col(b);
  $('compareModal').classList.remove('hidden');
  const vids = () => [...$('cmpGrid').querySelectorAll('video')];
  let playing = true;
  $('cmpPlayToggle').innerHTML = ico('pause', 14) + ' Пауза';
  $('cmpPlayToggle').onclick = () => {
    playing = !playing;
    vids().forEach(v => playing ? v.play().catch(() => {}) : v.pause());
    $('cmpPlayToggle').innerHTML = playing ? (ico('pause', 14) + ' Пауза') : (ico('play', 14) + ' Играть');
  };
  $('cmpRestart').onclick = () => vids().forEach(v => { v.currentTime = 0; v.play().catch(() => {}); });
  $('compareModal').querySelectorAll('.cspd').forEach(btn => btn.onclick = () => {
    const sp = +btn.dataset.cspd;
    vids().forEach(v => { v.playbackRate = sp; });
    $('compareModal').querySelectorAll('.cspd').forEach(x => x.classList.toggle('active', x === btn));
  });
}

function useRunInForm(runName) {
  const r = lastRuns.find(x => x.name === runName);
  if (!r) return;
  if (r.image) {
    batchImages = [];
    localStorage.removeItem('batchImages');
    setImage(r.image);
    renderBatchRow();
  }
  if (r.end) setEndImage(r.end); else setEndImage(null);
  if (r.bg) {
    bgVal = r.bg;
    $('bgSeg').querySelectorAll('button').forEach(x => x.classList.toggle('active', x.dataset.bg === bgVal));
    drawChar();
  }
  if (r.engine && (modelsData.models || []).some(m => m.id === r.engine)) {
    engine = r.engine; localStorage.setItem('engine', engine);
    syncEngine(); renderModelNote();
  }
  if (r.view) setViewVal(r.view);
  if (r.scale && r.scale >= 0.4 && r.scale <= 1.1) setRange('scaleSel', Math.round(r.scale * 100));
  if (r.frames) {
    const sec = Math.max(0.5, Math.min(5, Math.round((r.frames - 1) / 24 * 2) / 2));
    setRange('lengthSel', sec); updLen();
  }
  $('loopChk').checked = !!r.loop;
  if (r.seed !== null && r.seed !== undefined) {
    $('seed').value = r.seed;
    $('seedRnd').checked = false;
    syncSeed();
  }
  if (r.negative) { negativePrompt = r.negative; $('negPromptIn').value = negativePrompt; }
  qualityVal = r.draft ? 'draft' : 'final';
  localStorage.setItem('qualityVal', qualityVal);
  syncQualityUi();
  if (r.preset === 'custom' && r.prompt) {
    presetSel = new Set(['custom']);
    prompts = [{name: r.prompt_name || '', text: r.prompt, on: true}];
    renderInlinePrompts();
    saveChatPromptsDebounced();
  } else if (r.preset) {
    presetSel = new Set([r.preset]);
  }
  renderPresets();
  window.scrollTo({top: 0, behavior: 'smooth'});
  toast('Параметры прогона подставлены в форму', 'ok');
}

// — пакет изображений: кнопка + боковая панель, генерация «все изображения × все промпты» —
// (batchImages объявлен вместе с остальным состоянием страницы, выше)
let batchDraft = [];
let batchChatKey = null;
let batchBusy = 0;

function updateGoEnabled() { $('go').disabled = !chatImgKey() || !(currentImage || batchImages.filter(Boolean).length); syncTotal(); }
function renderBatchRow() {
  const n = batchImages.filter(Boolean).length;
  $('btnBatch').innerHTML = n
    ? (ico('images', 15) + ' Фото: ' + n + ' — изменить')
    : (ico('images', 15) + ' Несколько фото');
  $('btnBatch').title = n ? 'Пакетный режим: по одному видео на каждое изображение × каждый промпт' : '';
  $('batchClear').classList.toggle('hidden', !n);
  drawChar();   // превью: сетка из N картинок или возврат к одиночному
  if (typeof syncCenterBtn === 'function') syncCenterBtn();
  saveChatImages();   // пакет — в память текущего чата
  updateGoEnabled();
}
function renderBatchGrid() {
  const grid = $('batchGrid');
  grid.innerHTML = '';
  batchDraft.forEach((name, idx) => {
    const it = document.createElement('div');
    it.className = 'bitem';
    const img = document.createElement('img');
    img.className = 'bthumb';
    img.src = fileUrl('inputs/' + name);
    img.alt = name;
    img.loading = 'lazy';
    const nm = document.createElement('div');
    nm.className = 'bname';
    nm.textContent = name;
    nm.title = name;
    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'bdel';
    del.title = 'Убрать ' + name;
    del.textContent = '×';
    del.onclick = () => { batchDraft.splice(idx, 1); renderBatchGrid(); };
    it.append(img, nm, del);
    grid.appendChild(it);
  });
  $('imgCount').textContent = batchDraft.length ? batchDraft.length + ' шт.' : '';
  $('imgSave').disabled = batchBusy > 0;
  $('bdropHint').innerHTML = batchBusy > 0
    ? 'Загрузка файлов… (осталось ' + batchBusy + ')'
    : 'Перетащите изображения сюда<br>или кликните для выбора';
}
function openImgPanel() {
  if (batchBusy) return;
  batchChatKey = chatImgKey();
  const batch = batchImages.filter(Boolean);
  // пустой пакет, но одиночная картинка уже загружена — начать панель с неё
  batchDraft = (batch.length ? batch : (currentImage ? [currentImage] : [])).slice();
  renderBatchGrid();
  $('imgWrap').classList.remove('hidden');
}
function closeImgPanel() { $('imgWrap').classList.add('hidden'); }
async function uploadBatchFiles(files) {
  const okExt = /\\.(png|jpe?g|webp)$/i;
  const list = [...files].filter(f => okExt.test(f.name));
  const skipped = files.length - list.length;
  if (skipped) toast('Пропущено файлов не в формате PNG/JPG/JPEG/WEBP: ' + skipped, 'info');
  if (!list.length) return;
  const known = new Set(batchDraft);
  try { (await api('/api/inputs')).forEach(n => known.add(n)); } catch (e) {}
  for (const f of list) {
    let name = f.name;
    if (known.has(name)) {
      const dot = name.lastIndexOf('.');
      const base = dot > 0 ? name.slice(0, dot) : name;
      const ext = dot > 0 ? name.slice(dot) : '';
      let i = 2;
      while (known.has(base + '-' + i + ext)) i++;
      name = base + '-' + i + ext;
    }
    known.add(name);
    batchBusy++; renderBatchGrid();
    try {
      const fd = new FormData();
      fd.append('file', f, name);
      const r = await api('/api/upload', { method: 'POST', body: fd, busyLabel:'Загружаем файл…' });
      batchDraft.push(r.name);
    } catch (e) {
      toast('Не удалось загрузить ' + f.name + ': ' + e.message, 'err');
    } finally {
      batchBusy--; renderBatchGrid();
    }
  }
}
$('btnBatch').onclick = openImgPanel;
$('batchClear').onclick = () => { batchImages = []; localStorage.removeItem('batchImages'); renderBatchRow(); };
$('imgCancel').onclick = closeImgPanel;
$('imgWrap').onclick = e => { if (e.target === e.currentTarget) closeImgPanel(); };
$('imgSave').onclick = () => {
  if (batchBusy) return;
  updateChatImages(batchChatKey, {images: batchDraft.filter(Boolean).slice()});
  closeImgPanel();
  loadInputs();
};
$('imgAddMore').onclick = () => $('batchFile').click();
$('batchDrop').onclick = () => $('batchFile').click();
$('batchFile').onchange = e => { uploadBatchFiles(e.target.files); e.target.value = ''; };
$('batchDrop').ondragover = e => { e.preventDefault(); $('batchDrop').classList.add('hover'); };
$('batchDrop').ondragleave = () => $('batchDrop').classList.remove('hover');
$('batchDrop').ondrop = e => { e.preventDefault(); $('batchDrop').classList.remove('hover'); uploadBatchFiles(e.dataTransfer.files); };

const CHROMA_HEX = { green:'#00ff00', blue:'#0000ff', magenta:'#ff00ff' };
const charSrc = new Image();
charSrc.onload = drawChar;
// Mirrors generate.py: fit into 448, apply the zoom slider, center on the 480 canvas
function drawCharToCanvas(cv, img) {
  const ctx = cv.getContext('2d');
  ctx.fillStyle = CHROMA_HEX[bgVal];
  ctx.fillRect(0, 0, cv.width, cv.height);
  if (!img || !img.naturalWidth) return;
  const k = Math.min(448 / img.naturalWidth, 448 / img.naturalHeight) * (+$('scaleSel').value / 100);
  const w = Math.min(cv.width, Math.max(1, Math.round(img.naturalWidth * k)));
  const h = Math.min(cv.height, Math.max(1, Math.round(img.naturalHeight * k)));
  ctx.drawImage(img, Math.round((cv.width - w) / 2), Math.round((cv.height - h) / 2), w, h);
}
const batchImgs = {};   // кэш картинок для сетки превью: имя → Image
function drawBatchPreview() {
  const names = batchImages.filter(Boolean);
  const grid = $('batchPreview');
  grid.classList.toggle('hidden', !names.length);
  if (!names.length) return;
  $('charCanvas').classList.add('hidden');
  $('charClear').classList.add('hidden');
  $('dropHint').classList.add('hidden');
  const cols = names.length === 1 ? 1 : names.length <= 4 ? 2 : names.length <= 9 ? 3 : 4;
  grid.style.gridTemplateColumns = 'repeat(' + cols + ',1fr)';
  grid.innerHTML = '';
  names.forEach(name => {
    const cell = document.createElement('div');
    cell.className = 'bgrid-cell';
    const cv = document.createElement('canvas');
    cv.width = 480; cv.height = 480;
    cv.title = name + ' — так картинку увидит модель';
    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'bgrid-del';
    del.title = 'Убрать ' + name;
    del.setAttribute('aria-label', 'Убрать ' + name);
    del.textContent = '×';
    del.onclick = e => {
      e.stopPropagation();   // не открывать выбор файла из клика по превью-зоне
      batchImages = batchImages.filter(x => x !== name);
      if (batchImages.filter(Boolean).length) localStorage.setItem('batchImages', JSON.stringify(batchImages));
      else localStorage.removeItem('batchImages');
      renderBatchRow();
    };
    cell.append(cv, del);
    grid.appendChild(cell);
    let img = batchImgs[name];
    if (img && img.complete && img.naturalWidth) drawCharToCanvas(cv, img);
    else {
      drawCharToCanvas(cv, null);   // сразу залить хромакей-фон
      if (!img) {
        img = new Image();
        batchImgs[name] = img;
        img.onload = drawBatchPreview;   // по загрузке перерисовать всю сетку из кэша
        img.src = fileUrl('inputs/' + name);
      }
    }
  });
}
function drawChar() {
  if (batchImages.filter(Boolean).length) { drawBatchPreview(); return; }
  $('batchPreview').classList.add('hidden');
  const cv = $('charCanvas');
  if (!currentImage || !charSrc.naturalWidth) {
    cv.classList.add('hidden');
    if (!currentImage) $('dropHint').classList.remove('hidden');
    return;
  }
  cv.classList.remove('hidden');
  drawCharToCanvas(cv, charSrc);
}

function syncCenterBtn() {
  const b = $('btnCenterImg');
  if (b) b.classList.toggle('hidden', !currentImage || batchImages.filter(Boolean).length > 0);
}
function setImage(name) {
  currentImage = name;
  if (name) {
    const url = fileUrl('inputs/' + name);
    if (charSrc.src === url) drawChar(); else charSrc.src = url;
    $('charClear').classList.remove('hidden');
    $('dropHint').classList.add('hidden');
  } else {
    $('charCanvas').classList.add('hidden');
    $('charClear').classList.add('hidden');
    $('dropHint').classList.remove('hidden');
    $('existing').value = '';
  }
  drawChar();   // в пакетном режиме превью остаётся сеткой
  syncCenterBtn();
  saveChatImages();   // референсы — в память текущего чата
  updateGoEnabled();
}
if ($('btnCenterImg')) $('btnCenterImg').onclick = async () => {
  if (!currentImage) return;
  const btn = $('btnCenterImg');
  const origin = chatImgKey();
  btn.disabled = true;
  try {
    const res = await api('/api/inputs/center', {
      method: 'POST', busyLabel: 'Выравниваем персонажа…',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image: currentImage}),
    });
    updateChatImages(origin, {image: res.name});
    loadInputs().then(() => { if (origin === chatImgKey()) $('existing').value = res.name; });
    toast('Персонаж выровнен по центру (' + res.width + '×' + res.height + ')', 'ok');
  } catch (e) { toast(e.message, 'err'); }
  btn.disabled = false;
};
$('drop').onclick = e => { if (e.target.id !== 'charClear') $('file').click(); };
$('charClear').onclick = e => { e.stopPropagation(); setImage(null); };
$('file').onchange = e => e.target.files[0] && upload(e.target.files[0]);
$('drop').ondragover = e => { e.preventDefault(); $('drop').classList.add('hover'); };
$('drop').ondragleave = () => $('drop').classList.remove('hover');
// перетаскивание на превью: одиночный режим — замена, пакетный — добавить в пакет
async function dropOnPreview(file) {
  if (!file) return;
  if (!batchImages.filter(Boolean).length) { upload(file); return; }
  if (!/\\.(png|jpe?g|webp)$/i.test(file.name)) { toast('Нужен PNG/JPG/JPEG/WEBP', 'err'); return; }
  const fd = new FormData(); fd.append('file', file);
  const origin = chatImgKey();
  const images = batchImages.slice();
  try {
    const info = await api('/api/upload', { method: 'POST', body: fd, busyLabel: 'Загружаем файл…' });
    updateChatImages(origin, {images: [...images, info.name]});
  } catch (e) { toast('Ошибка загрузки: ' + e.message, 'err'); }
}
$('drop').ondrop = e => { e.preventDefault(); $('drop').classList.remove('hover'); dropOnPreview(e.dataTransfer.files[0]); };
$('existing').onchange = () => setImage($('existing').value || null);

function setEndImage(name) {
  endImage = name;
  if (name) {
    $('endImg').src = fileUrl('inputs/' + name);
    $('endImg').classList.remove('hidden');
    $('endClear').classList.remove('hidden');
    $('endHint').classList.add('hidden');
  } else {
    $('endImg').classList.add('hidden');
    $('endClear').classList.add('hidden');
    $('endHint').classList.remove('hidden');
  }
  $('loopChk').disabled = !!endImage;
  if (endImage) $('loopChk').checked = false;
  saveChatImages();
}
$('endDrop').onclick = e => { if (e.target.id !== 'endClear') $('endFile').click(); };
$('endClear').onclick = e => { e.stopPropagation(); setEndImage(null); };
$('endFile').onchange = e => e.target.files[0] && uploadEnd(e.target.files[0]);
$('endDrop').ondragover = e => { e.preventDefault(); $('endDrop').classList.add('hover'); };
$('endDrop').ondragleave = () => $('endDrop').classList.remove('hover');
$('endDrop').ondrop = e => { e.preventDefault(); $('endDrop').classList.remove('hover'); uploadEnd(e.dataTransfer.files[0]); };

async function uploadEnd(file) {
  if (!file.name.toLowerCase().endsWith('.png')) { toast('Нужен PNG', 'err'); return; }
  const fd = new FormData(); fd.append('file', file);
  const origin = chatImgKey();
  try {
    const info = await api('/api/upload', { method: 'POST', body: fd, busyLabel:'Загружаем файл…' });
    updateChatImages(origin, {endImage: info.name});
  } catch (e) { toast('Ошибка загрузки: ' + e.message, 'err'); }
}

async function upload(file) {
  if (!file.name.toLowerCase().endsWith('.png')) { toast('Нужен PNG', 'err'); return; }
  const fd = new FormData(); fd.append('file', file);
  const origin = chatImgKey();
  try {
    const info = await api('/api/upload', { method: 'POST', body: fd, busyLabel:'Загружаем файл…' });
    updateChatImages(origin, {image: info.name});
    loadInputs().then(() => { if (origin === chatImgKey()) $('existing').value = info.name; });
  } catch (e) { toast('Ошибка загрузки: ' + e.message, 'err'); }
}

$('dice').onclick = () => { $('seed').value = Math.floor(Math.random() * 1e8); };
function syncSeed() {
  const rnd = $('seedRnd').checked;
  $('seed').disabled = rnd;
  $('dice').disabled = rnd;
}
$('seedRnd').onchange = syncSeed;
syncSeed();
$('bgSeg').querySelectorAll('button').forEach(b => b.onclick = () => {
  bgVal = b.dataset.bg;
  $('bgSeg').querySelectorAll('button').forEach(x => x.classList.toggle('active', x === b));
  drawChar();
  updateFinalPromptPreview();
});
function syncQualityUi() {
  const seg = $('qualitySeg');
  if (!seg) return;
  seg.querySelectorAll('button').forEach(x => x.classList.toggle('active', x.dataset.quality === qualityVal));
  if (typeof renderModelNote === 'function') renderModelNote();
  else if (typeof updateGpuAdvisor === 'function') updateGpuAdvisor();
}
if ($('qualitySeg')) {
  $('qualitySeg').querySelectorAll('button').forEach(b => b.onclick = () => {
    qualityVal = b.dataset.quality === 'draft' ? 'draft' : 'final';
    localStorage.setItem('qualityVal', qualityVal);
    syncQualityUi();
  });
  syncQualityUi();
}
renderBatchRow();   // здесь bgVal уже объявлен: превью сразу строится по localStorage
function bindRange(el, badge, fmt) {
  const upd = () => {
    const pct = (el.value - el.min) / Math.max(el.max - el.min, 1) * 100;
    el.style.setProperty('--fill', pct + '%');
    if (badge) badge.textContent = fmt(+el.value);
  };
  el.addEventListener('input', upd);
  upd();
}
function setRange(id, v) { const el = $(id); el.value = v; el.dispatchEvent(new Event('input')); }
bindRange($('lengthSel'), null, null);
bindRange($('scaleSel'), $('scaleVal'), v => v + '%');
$('scaleSel').addEventListener('input', () => { localStorage.setItem('charScale', $('scaleSel').value); drawChar(); });
const savedScale = +localStorage.getItem('charScale');
if (savedScale >= 40 && savedScale <= 110) setRange('scaleSel', savedScale);
function durFrames() { return +$('lengthSel').value * 24 + 1; }
function updLen() {
  const d = +$('lengthSel').value, frames = durFrames();
  $('lengthVal').textContent = d + ' с · ' + frames + ' кадров · ' + (frames / d).toFixed(2) + ' fps';
  if (typeof updateGpuAdvisor === 'function') updateGpuAdvisor();
}
$('lengthSel').addEventListener('input', updLen);
updLen();
let hfInspectData = null;
let hfSelectedFiles = [];
let hfSelectedCompanions = [];
let modelsPollTimer = null;

function fmtGb(bytes) {
  const n = Number(bytes || 0);
  if (!n) return '';
  if (n >= 1e9) return (n / 1e9).toFixed(1) + ' ГБ';
  if (n >= 1e6) return Math.round(n / 1e6) + ' МБ';
  return Math.round(n / 1e3) + ' КБ';
}
function curModel() {
  return (modelsData.models || []).find(m => m.id === engine) || (modelsData.models || [])[0] || null;
}
function syncEngine() {
  const seg = $('engineSeg');
  const list = modelsData.models || [];
  if (list.length) {
    if (!list.some(m => m.id === engine)) {
      const ready = list.find(m => m.installed) || list[0];
      engine = ready ? ready.id : 'hunyuan';
      localStorage.setItem('engine', engine);
    }
    seg.innerHTML = list.map(m => {
      const badge = m.downloading
        ? '<span class="m-badge dl">' + (m.download ? m.download.percent + '%' : '↓') + '</span>'
        : m.installed ? '<span class="m-badge ok">' + ico('check', 11) + '</span>'
        : '<span class="m-badge no">' + ico('download', 11) + '</span>';
      return `<button type="button" data-engine="${esc(m.id)}" class="btn-ic${m.id === engine ? ' active' : ''}" title="${esc(m.description || m.name)}">${modelIco(m, 14)} ${esc(m.name)}${badge}</button>`;
    }).join('');
    // Populate model filter dropdown in results toolbar
    const fm = $('fModel');
    if (fm) {
      const cur = fm.value;
      fm.innerHTML = '<option value="">Все модели</option>' +
        list.map(m => `<option value="${esc(m.id)}">${esc(m.name)}</option>`).join('');
      fm.value = cur;
    }
  }
  seg.querySelectorAll('button').forEach(b => {
    b.classList.toggle('active', b.dataset.engine === engine);
    b.onclick = () => {
      engine = b.dataset.engine;
      localStorage.setItem('engine', engine);
      syncEngine();
      renderModelNote();
    };
  });
}
function vramBadgeHtml(m) {
  const need = Number(m && m.vram_est_gb || 0);
  if (!need) return '';
  const have = Number(serverInfo && serverInfo.vram_total_gb || 0);
  if (!have) return `<span class="mfile-chip">~${need} ГБ VRAM</span>`;
  const fits = have >= need;
  return `<span class="${fits ? 'vram-ok' : 'vram-warn'}" title="Ваша GPU: ${have} ГБ VRAM">${fits ? ico('check', 11) : ico('alert-triangle', 11)} ~${need} ГБ VRAM${fits ? '' : ' (выгрузка в RAM)'}</span>`;
}
function updateGpuAdvisor() {
  const box = $('gpuAdvisor');
  if (!box) return;
  const m = curModel();
  if (!m) { box.classList.add('hidden'); return; }
  const durSec = +($('lengthSel') ? $('lengthSel').value : 4) || 4;
  const isDraft = qualityVal === 'draft';
  const avgs = (serverInfo && serverInfo.avg_secs_by_engine) || {};
  const defaults = {hunyuan: 75, wan: 210, wan22_5b: 95, ltxv: 55};
  const wanFastOn = m.id === 'wan' && modelsData.wan_lightx2v && modelsData.wan_lightx2v.enabled;
  let estPerVid;
  if (isDraft && avgs[m.id + ':draft']) {
    estPerVid = avgs[m.id + ':draft'];
  } else {
    estPerVid = avgs[m.id] || (wanFastOn ? 58 : (defaults[m.id] || defaults[m.family] || 110));
    if (isDraft) estPerVid = estPerVid * 0.42;
  }
  estPerVid = Math.max(6, Math.round(estPerVid * (durSec / 4)));
  const have = Number(serverInfo && serverInfo.vram_total_gb || 0);
  const need = Number(m.vram_est_gb || 0);
  const tight = have > 0 && need > have;
  if (tight && !avgs[m.id]) estPerVid = Math.round(estPerVid * 2.4);
  const units = Math.max(1, typeof selUnits === 'function' ? selUnits() : 1);
  const reps = Math.max(1, +($('repeatCnt') ? $('repeatCnt').value : 1) || 1);
  const imgs = Math.max(1, batchImages.filter(Boolean).length || 1);
  const totalVids = units * reps * imgs;
  const totalEst = estPerVid * totalVids;
  const fmtT = s => s < 90 ? `~${Math.max(8, Math.round(s / 5) * 5)} сек` : `~${Math.round(s / 60)} мин`;
  const modeTag = isDraft ? ' · <b>черновик 320px (~2.5× быстрее)</b>' : (wanFastOn ? ' · <b>LightX2V 4×</b>' : '');

  if (tight) {
    const faster = (modelsData.models || []).find(x => x.id !== m.id && (x.vram_est_gb || 99) <= have && (x.installed || x.id === 'hunyuan' || x.id === 'wan22_5b'));
    box.className = 'adv-box warn';
    box.innerHTML = `<span>${ico('alert-triangle', 13)} На вашей видеокарте (${have} ГБ) <b>${esc(m.name)}</b> будет работать медленнее (${fmtT(estPerVid)} / видео${totalVids > 1 ? `, всего ${fmtT(totalEst)}` : ''})${modeTag}.${faster ? ` Для скорости лучше подойдёт <b>${esc(faster.name)}</b>.` : ''}</span>` +
      (faster ? `<button type="button" class="btn-ghost" id="advSwitchFast" style="padding:3px 9px;font-size:11.5px;white-space:nowrap">Выбрать ${esc(faster.name)}</button>` : '');
    const sw = $('advSwitchFast');
    if (sw) sw.onclick = () => {
      engine = faster.id;
      localStorage.setItem('engine', engine);
      syncEngine(); renderModelNote();
      toast('Выбрана быстрая модель: ' + faster.name, 'ok');
    };
  } else {
    box.className = 'adv-box ok';
    box.innerHTML = `<span>${ico('zap', 13)} Прогноз скорости: <b>${fmtT(estPerVid)}</b> на видео${totalVids > 1 ? ` · вся серия (${totalVids} видео): <b>${fmtT(totalEst)}</b>` : ''}${modeTag}${have ? ` · отлично подходит под вашу видеокарту (${have} ГБ)` : ''}</span>`;
  }
}

async function toggleWanFast(enable) {
  try {
    const res = await api('/api/models/accelerate-wan', {
      method: 'POST', busyLabel: enable ? 'Включаем ускорение Wan 2.2 (LightX2V)…' : 'Выключаем ускорение Wan 2.2…',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({enable, start_download: true}),
    });
    if (res && res.wan_lightx2v) modelsData.wan_lightx2v = res.wan_lightx2v;
    toast(enable
      ? (res.wan_lightx2v && res.wan_lightx2v.installed ? 'Ускорение Wan 2.2 (4×) включено: 6 шагов, CFG 1.0' : 'Ускорение Wan 2.2 включено — скачиваю 2 LoRA (~2.4 ГБ)')
      : 'Wan 2.2 возвращён в обычный режим (20 шагов)', 'ok', 5000);
    loadModels(true);
  } catch (e) { toast(e.message, 'err'); }
}

function wanFastBtnHtml(idAttr = 'wanFastBtn') {
  const lx = modelsData.wan_lightx2v;
  if (!lx) return '';
  if (lx.downloading && lx.download) {
    const pct = lx.download.percent || 0;
    return `<span class="chip"><span class="spin"></span>LightX2V ${pct}%</span>`;
  }
  if (lx.enabled) {
    return `<button type="button" class="wan-fast-btn on btn-ic" ${idAttr} data-wanfast="0" title="Ускорение Wan 2.2 активно (LightX2V 4-step LoRA: 6 шагов вместо 20). Клик — вернуть обычный режим.">${ico('zap', 12)} Ускорение 4× вкл${lx.installed ? '' : ' (не докачано)'}</button>`;
  }
  return `<button type="button" class="wan-fast-btn btn-ic" ${idAttr} data-wanfast="1" title="Подключить официальные LightX2V 4-step LoRA (~2.4 ГБ) и снизить шаги Wan 2.2 с 20 до 6 (генерация в 3–4× быстрее)">${ico('zap', 12)} Ускорить Wan 4×</button>`;
}

function renderModelNote() {
  const note = $('wanNote');
  const m = curModel();
  if (typeof updateNegHint === 'function') updateNegHint();
  if (!m) { note.classList.add('hidden'); updateGpuAdvisor(); return; }
  note.classList.remove('hidden');
  const sub = document.querySelector('header .sub');
  const resTxt = qualityVal === 'draft' ? '320×320 · черновик' : '480×480';
  if (sub) sub.textContent = `${m.name} · ${resTxt} · игровые анимации с прозрачным фоном`;
  const lorasTxt = (m.loras && m.loras.length)
    ? ' · LoRA: ' + m.loras.map(l => esc(l.name.replace(/\\.safetensors$/i, '')) + ' (' + l.strength + ')').join(', ')
    : '';
  const wanFastHtml = m.id === 'wan' ? ' ' + wanFastBtnHtml('id="wanFastBtn"') : '';
  if (m.downloading && m.download) {
    const dl = m.download;
    const pct = dl.percent || 0;
    const bytesTxt = dl.total_bytes ? `${fmtGb(dl.downloaded_bytes)} из ${fmtGb(dl.total_bytes)}` : (pct + '%');
    const last = dl.lines && dl.lines.length ? esc(dl.lines[dl.lines.length - 1]) : 'загрузка…';
    note.innerHTML = `<span class="spin"></span>Качаю <b>${esc(m.name)}</b> (${pct}% · ${bytesTxt}): ${last} ` +
      `<button type="button" class="btn-cancel btn-ic" id="curModelCancel" style="padding:2px 8px;font-size:11.5px;margin-left:6px">${ico('square', 11)} Отменить</button>`;
    const cb = $('curModelCancel');
    if (cb) cb.onclick = async () => {
      await api('/api/models/cancel', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({id: m.id})});
      loadModels(true);
    };
    updateGpuAdvisor();
    return;
  }
  if (m.installed) {
    const endHint = m.supports_end_frame === false ? ' · только стартовый кадр' : '';
    const errTxt = (m.download && m.download.error && !m.download.cancelled) ? ` <span style="color:var(--danger)">(${esc(m.download.error)})</span>` : '';
    note.innerHTML = `${ico('check', 13)} <b>${esc(m.name)}</b> готова (${esc(m.family_label || m.family)}) ${vramBadgeHtml(m)}${endHint}${lorasTxt}${errTxt}${wanFastHtml} ` +
      `<button type="button" class="linkish btn-ic" id="curModelCfg" style="font-size:12px;padding:0 4px">${ico('settings', 12)} параметры / LoRA</button>`;
    const cfg = $('curModelCfg');
    if (cfg) cfg.onclick = () => openModelEdit(m.id);
    const wfb = $('wanFastBtn');
    if (wfb) wfb.onclick = () => toggleWanFast(wfb.dataset.wanfast === '1');
    updateGpuAdvisor();
    return;
  }
  const sz = m.total_bytes ? ', ~' + fmtGb(m.total_bytes) : '';
  const errTxt = (m.download && m.download.error) ? `<br><span style="color:var(--danger)">${esc(m.download.error)}</span>` : '';
  note.innerHTML = `<span>Веса <b>${esc(m.name)}</b> не скачаны (${m.missing.length} из ${m.files.length} файл.${sz})</span> ${vramBadgeHtml(m)} ` +
    `<button type="button" class="btn-outlined btn-ic" id="curModelDl">${ico('download', 13)} Скачать</button>${wanFastHtml}` + errTxt;
  const dlBtn = $('curModelDl');
  if (dlBtn) dlBtn.onclick = async () => {
    dlBtn.disabled = true;
    try { await api('/api/models/download', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({id: m.id})}); toast('Загрузка «' + m.name + '» запущена', 'ok'); }
    catch (e) { toast(e.message, 'err'); }
    loadModels(true);
  };
  const wfb = $('wanFastBtn');
  if (wfb) wfb.onclick = () => toggleWanFast(wfb.dataset.wanfast === '1');
  updateGpuAdvisor();
}
try {
  const cachedModels = JSON.parse(sessionStorage.getItem('cacheModelsData') || 'null');
  if (cachedModels && Array.isArray(cachedModels.models) && cachedModels.models.length) {
    modelsData = cachedModels;
    syncEngine();
    renderModelNote();
  }
} catch (e) {}
async function loadModels(quiet = true) {
  try {
    const data = bootDone ? await api('/api/models', {quiet}) : await fetchJsonQuick('/api/models', 8000);
    if (!data || !Array.isArray(data.models)) throw new Error('Не удалось получить список моделей от сервера');
    modelsData = data;
    try { sessionStorage.setItem('cacheModelsData', JSON.stringify(modelsData)); } catch (e) {}
  } catch (e) {
    if (!$('modelsModal').classList.contains('hidden') && !(modelsData.models || []).length) {
      $('modelsListBody').innerHTML = `<div class="note" style="padding:12px;color:#ff8b8f">${ico('alert-triangle', 14)} ${esc(e.message || 'Ошибка загрузки моделей')} <button type="button" class="btn-ghost" id="retryModelsLoad" style="margin-left:8px;padding:3px 10px;font-size:12px">Повторить</button></div>`;
      const rb = $('retryModelsLoad');
      if (rb) rb.onclick = () => loadModels(false);
    }
    return;
  }
  syncEngine();
  renderModelNote();
  if (!$('modelsModal').classList.contains('hidden')) renderModelsModal();
  const anyDl = (modelsData.models || []).some(m => m.downloading) || (modelsData.loras || []).some(l => l.downloading) || !!(modelsData.wan_lightx2v && modelsData.wan_lightx2v.downloading);
  if (anyDl && !modelsPollTimer) {
    modelsPollTimer = setInterval(() => loadModels(true), 2500);
  } else if (!anyDl && modelsPollTimer) {
    clearInterval(modelsPollTimer);
    modelsPollTimer = null;
  }
}

function openModelsModal(tabName = 'list') {
  $('modelsModal').classList.remove('hidden');
  switchModelsTab(tabName);
  if ((modelsData.models || []).length) {
    renderModelsModal();
  } else {
    $('modelsListBody').innerHTML = '<div class="note" style="padding:14px"><span class="spin"></span>Загружаю список моделей…</div>';
  }
  loadModels(true);
}
function switchModelsTab(tabName) {
  const isHf = tabName === 'hf';
  $('mTabList').classList.toggle('active', !isHf);
  $('mTabHf').classList.toggle('active', isHf);
  $('mPaneList').classList.toggle('hidden', isHf);
  $('mPaneHf').classList.toggle('hidden', !isHf);
  $('hfTokStatus').textContent = modelsData.has_hf_token ? '· токен сохранён' : '';
  if (isHf) setTimeout(() => $('hfUrl').focus(), 40);
}
$('btnModels').onclick = () => openModelsModal('list');
$('btnAddHfQuick').onclick = () => openModelsModal('hf');
$('mTabList').onclick = () => switchModelsTab('list');
$('mTabHf').onclick = () => switchModelsTab('hf');

function renderModelsModal() {
  const list = modelsData.models || [];
  const loras = modelsData.loras || [];
  $('hfTokStatus').textContent = modelsData.has_hf_token ? '· токен сохранён' : '';
  const diskBanner = modelsData.disk_free_bytes
    ? `<div class="note btn-ic" style="margin-bottom:10px;font-size:12px">${ico('hard-drive', 14)} Свободно на диске: <b>${fmtGb(modelsData.disk_free_bytes)}</b>${serverInfo && serverInfo.vram_total_gb ? ' · GPU VRAM: <b>' + serverInfo.vram_total_gb + ' ГБ</b>' : ''}</div>` : '';
  $('modelsListBody').innerHTML = diskBanner + (list.map(m => {
    const isSel = m.id === engine;
    const dl = m.download;
    const totalSz = fmtGb(m.total_bytes);
    const statusChip = m.downloading
      ? `<span class="chip"><span class="spin"></span>${dl ? dl.percent + '%' : 'Загрузка…'}</span>`
      : m.installed
        ? `<span class="chip" style="background:rgba(47,158,110,.2);color:#86efac;border-color:rgba(47,158,110,.45)">${ico('check', 12)} Установлена</span>`
        : `<span class="chip one">Не скачана (${m.missing.length}/${m.files.length})</span>`;
    let progHtml = '';
    if (m.downloading && dl) {
      const last = dl.lines && dl.lines.length ? esc(dl.lines[dl.lines.length - 1]) : '';
      progHtml = `<div style="margin-top:8px"><div class="prog"><div class="bar" style="width:${dl.percent || 4}%"></div></div>` +
        `<div class="qstat">${dl.percent || 0}% · ${fmtGb(dl.downloaded_bytes)} из ${fmtGb(dl.total_bytes || m.total_bytes)} · ${last}</div></div>`;
    } else if (dl && dl.error) {
      progHtml = `<div class="qstat"><span class="err">${esc(dl.error)}</span></div>`;
    }
    const filesHtml = (m.files || []).map(f =>
      `<span class="mfile-chip${f.ok ? ' ok' : ''}" title="${esc(f.folder + '/' + f.name)}">${f.ok ? ico('check', 10) + ' ' : ''}${esc(f.name)}${f.size ? ' · ' + fmtGb(f.size) : ''}</span>`
    ).join('');
    const loraHtml = (m.loras && m.loras.length)
      ? '<div class="lora-bar"><span class="note" style="font-size:11.5px">Привязанные LoRA:</span>' +
        m.loras.map(l => `<span class="lora-pill">${ico('puzzle', 12)} ${esc(l.name)} (${l.strength})</span>`).join('') + '</div>'
      : '';
    const ggufWarn = (m.needs_gguf && !modelsData.gguf_installed)
      ? `<div class="hf-warn btn-ic" style="justify-content:space-between"><span>${ico('alert-triangle', 14)} Для .gguf нужен узел ComfyUI-GGUF</span><button type="button" class="btn-primary btn-ic" data-install-gguf="1" style="padding:4px 10px;font-size:12px">${ico('download', 13)} Установить ComfyUI-GGUF</button></div>` : '';
    return `<div class="mcard${isSel ? ' sel' : ''}">
      <div class="mcard-head">
        <div class="mcard-title">${modelIco(m, 16)} ${esc(m.name)} ${statusChip} ${vramBadgeHtml(m)}</div>
        <div class="mcard-actions">
          ${m.id === 'wan' ? wanFastBtnHtml('') : ''}
          ${!isSel ? `<button type="button" class="btn-ghost" data-msel="${esc(m.id)}">Выбрать</button>` : '<span class="note" style="font-size:12px;align-self:center;color:#93c5fd">Активна</span>'}
          ${m.downloading
            ? `<button type="button" class="btn-cancel btn-ic" data-mcancel="${esc(m.id)}">${ico('square', 12)} Отменить</button>`
            : (!m.installed ? `<button type="button" class="btn-primary btn-ic" data-mdl="${esc(m.id)}">${ico('download', 13)} Скачать${totalSz ? ' (' + totalSz + ')' : ''}</button>` : '')}
          <button type="button" class="btn-ghost btn-ic" data-medit="${esc(m.id)}" title="Параметры генерации и LoRA">${ico('settings', 13)}</button>
          ${!m.builtin ? `<button type="button" class="btn-cancel btn-ic" data-mdel="${esc(m.id)}" title="Удалить модель">${ico('trash', 13)}</button>` : ''}
        </div>
      </div>
      <div class="mcard-meta">${esc(m.description || '')} · <b>${esc(m.family_label || m.family)}</b> · шаги: ${m.params?.steps ?? '—'}, cfg: ${m.params?.cfg ?? '—'}${totalSz ? ' · ' + totalSz : ''}</div>
      ${progHtml}
      ${ggufWarn}
      <div class="mcard-files">${filesHtml}</div>
      ${loraHtml}
    </div>`;
  }).join('') || '<div class="empty">Нет настроенных моделей</div>');

  $('lorasListBody').innerHTML = loras.length ? (
    `<h4 style="margin:0 0 8px;font-size:13.5px;color:var(--muted)" class="btn-ic">${ico('puzzle', 14)} LoRA адаптеры (подключаются к любой модели через настройки)</h4>` +
    loras.map(l => {
      const dl = l.download;
      const st = l.downloading ? `<span class="chip"><span class="spin"></span>${dl ? dl.percent + '%' : '…'}</span>`
        : l.installed ? `<span class="chip" style="background:rgba(47,158,110,.2);color:#86efac;border-color:rgba(47,158,110,.45)">${ico('check', 11)} На диске</span>`
        : '<span class="chip one">Не скачана</span>';
      return `<div class="mcard" style="padding:9px 12px"><div class="mcard-head">
        <div class="mcard-title" style="font-size:13px">${ico('puzzle', 14)} ${esc(l.title || l.name)} ${st}</div>
        <div class="mcard-actions">
          ${l.downloading ? `<button type="button" class="btn-cancel btn-ic" data-mcancel="${esc(l.id)}">${ico('square', 12)}</button>`
            : (!l.installed ? `<button type="button" class="btn-primary btn-ic" data-mdl="${esc(l.id)}">${ico('download', 12)} Скачать</button>` : '')}
          ${!l.local ? `<button type="button" class="btn-cancel btn-ic" data-mdel="${esc(l.id)}">${ico('trash', 12)}</button>` : ''}
        </div>
      </div><div class="mcard-meta">${esc(l.name)}${l.size ? ' · ' + fmtGb(l.size) : ''}</div></div>`;
    }).join('')
  ) : '';

  const root = $('modelsModal');
  root.querySelectorAll('[data-msel]').forEach(b => b.onclick = () => {
    engine = b.dataset.msel; localStorage.setItem('engine', engine);
    syncEngine(); renderModelNote(); renderModelsModal();
  });
  root.querySelectorAll('[data-mdl]').forEach(b => b.onclick = async () => {
    b.disabled = true;
    try { await api('/api/models/download', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({id: b.dataset.mdl})}); toast('Загрузка запущена', 'ok'); }
    catch (e) { toast(e.message, 'err'); }
    loadModels(true);
  });
  root.querySelectorAll('[data-mcancel]').forEach(b => b.onclick = async () => {
    await api('/api/models/cancel', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({id: b.dataset.mcancel})});
    loadModels(true);
  });
  root.querySelectorAll('[data-medit]').forEach(b => b.onclick = () => openModelEdit(b.dataset.medit));
  root.querySelectorAll('[data-wanfast]').forEach(b => b.onclick = () => toggleWanFast(b.dataset.wanfast === '1'));
  root.querySelectorAll('[data-install-gguf]').forEach(b => b.onclick = () => installGgufNode(b));
  root.querySelectorAll('[data-mdel]').forEach(b => b.onclick = async () => {
    const id = b.dataset.mdel;
    const item = list.find(x => x.id === id) || loras.find(x => x.id === id);
    if (!item) return;
    if (!confirm('Удалить «' + (item.name || item.title) + '» из списка моделей?')) return;
    const delFiles = confirm('Удалить с диска скачанные файлы этой модели (общие файлы других моделей не трогаем)?');
    try {
      await api('/api/models/delete', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({id, delete_files: delFiles})});
      toast('Модель удалена', 'info');
      loadModels(true);
    } catch (e) { toast(e.message, 'err'); }
  });
}

async function installGgufNode(btn) {
  if (btn) btn.disabled = true;
  try {
    await api('/api/models/install-gguf', {method:'POST', busyLabel:'Устанавливаем ComfyUI-GGUF…'});
    modelsData.gguf_installed = true;
    toast('ComfyUI-GGUF установлен — перезапустите ComfyUI в «Настройках»', 'ok', 6000);
    loadModels(true);
  } catch (e) {
    toast(e.message, 'err');
    if (btn) btn.disabled = false;
  }
}

async function runHfSearch(query) {
  const q = (query || $('hfSearchInput').value || '').trim();
  if (!q) { toast('Введите запрос для поиска по Hugging Face', 'info'); return; }
  $('hfSearchInput').value = q;
  $('hfSearchBtn').disabled = true;
  try {
    const res = await api('/api/models/hf-search?q=' + encodeURIComponent(q), {busyLabel:'Ищем модели на Hugging Face…'});
    const items = res.items || [];
    const box = $('hfSearchResults');
    box.classList.remove('hidden');
    box.innerHTML = items.length ? items.map(it => `
      <button type="button" class="hf-srow" data-hfpick="${esc(it.url)}">
        <span style="color:#93c5fd">${ico(it.gated ? 'lock' : 'box', 14)}</span>
        <span class="sr-repo" title="${esc(it.repo)}">${esc(it.repo)}</span>
        ${it.pipeline_tag ? `<span class="mfile-chip">${esc(it.pipeline_tag)}</span>` : ''}
        <span class="sr-stat">${ico('download', 11)} ${it.downloads > 1000 ? (it.downloads / 1000).toFixed(1) + 'k' : it.downloads}</span>
      </button>`).join('') : '<div class="note" style="padding:10px">Ничего не найдено</div>';
    box.querySelectorAll('[data-hfpick]').forEach(b => b.onclick = () => {
      $('hfUrl').value = b.dataset.hfpick;
      $('hfInspectBtn').click();
    });
  } catch (e) { toast(e.message, 'err'); }
  $('hfSearchBtn').disabled = false;
}
$('hfSearchBtn').onclick = () => runHfSearch();
$('hfSearchInput').onkeydown = e => { if (e.key === 'Enter') runHfSearch(); };
$('hfQuickQueries').querySelectorAll('[data-hfq]').forEach(b => b.onclick = () => runHfSearch(b.dataset.hfq));

function openModelEdit(modelId) {
  const m = (modelsData.models || []).find(x => x.id === modelId);
  if (!m) return;
  const loras = (modelsData.loras || []).filter(l => l.installed);
  const attached = new Map((m.loras || []).map(l => [l.name, l.strength]));
  $('modelEditTitle').innerHTML = `${ico('settings', 16)} ${esc(m.name)}`;
  const loraRows = loras.length ? loras.map((l, idx) => {
    const on = attached.has(l.name);
    const val = on ? attached.get(l.name) : 1.0;
    return `<div class="hf-frow">
      <input type="checkbox" class="me-lora-chk" data-idx="${idx}" data-lname="${esc(l.name)}" ${on ? 'checked' : ''} style="min-width:auto">
      <span class="hf-fname" title="${esc(l.name)}">${esc(l.title || l.name)}</span>
      <label style="font-size:11.5px;color:var(--muted)">сила <input type="number" class="me-lora-str" data-idx="${idx}" value="${val}" step="0.1" min="-2" max="3" style="width:62px;padding:3px 6px"></label>
    </div>`;
  }).join('') : '<div class="note" style="padding:8px">Нет установленных LoRA. Добавьте LoRA по ссылке во вкладке «Hugging Face».</div>';

  $('modelEditBody').innerHTML = `
    ${!m.builtin ? `<label class="field" style="margin-bottom:8px">Название<input id="meName" value="${esc(m.name)}" style="width:100%"></label>` : ''}
    <div class="hf-params">
      <label>Шаги (steps)<input id="meSteps" type="number" min="1" max="100" value="${m.params?.steps ?? 20}"></label>
      <label>CFG<input id="meCfg" type="number" step="0.5" min="0.5" max="30" value="${m.params?.cfg ?? 4}"></label>
      <label>Shift<input id="meShift" type="number" step="0.5" min="0" max="30" value="${m.params?.shift ?? 8}"></label>
      <label>Sampler<input id="meSampler" value="${esc(m.params?.sampler || 'euler')}"></label>
      <label>Scheduler<input id="meScheduler" value="${esc(m.params?.scheduler || 'simple')}"></label>
    </div>
    <div style="margin-top:12px;font-size:12.5px;color:var(--muted);margin-bottom:4px">Привязанные LoRA</div>
    <div class="hf-files">${loraRows}</div>
    <div class="mrow">
      <span></span>
      <button type="button" class="btn-primary btn-ic" id="meSave">${ico('save', 14)} Сохранить</button>
    </div>`;
  $('modelEditModal').classList.remove('hidden');
  $('meSave').onclick = async () => {
    const chosenLoras = [];
    $('modelEditBody').querySelectorAll('.me-lora-chk').forEach(chk => {
      if (!chk.checked) return;
      const strEl = $('modelEditBody').querySelector(`.me-lora-str[data-idx="${chk.dataset.idx}"]`);
      chosenLoras.push({name: chk.dataset.lname, strength: +(strEl ? strEl.value : 1) || 1});
    });
    const payload = {
      id: m.id,
      params: {
        steps: +$('meSteps').value || 20,
        cfg: +$('meCfg').value || 4,
        shift: +$('meShift').value || 0,
        sampler: $('meSampler').value.trim() || 'euler',
        scheduler: $('meScheduler').value.trim() || 'simple',
      },
      loras: chosenLoras,
    };
    if (!m.builtin && $('meName')) payload.name = $('meName').value.trim() || m.name;
    try {
      await api('/api/models/update', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
      $('modelEditModal').classList.add('hidden');
      loadModels(true);
      toast('Настройки модели сохранены', 'ok');
    } catch (e) { toast(e.message, 'err'); }
  };
}

$('hfTokenSave').onclick = async () => {
  const token = $('hfToken').value.trim();
  try {
    const r = await api('/api/models/hf-token', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({token})});
    modelsData.has_hf_token = r.has_hf_token;
    $('hfTokStatus').textContent = r.has_hf_token ? '· токен сохранён' : '· токен очищен';
    $('hfToken').value = '';
    toast(r.has_hf_token ? 'HF токен сохранён' : 'HF токен очищен', 'ok');
  } catch (e) { toast(e.message, 'err'); }
};

$('hfUrl').onkeydown = e => { if (e.key === 'Enter') $('hfInspectBtn').click(); };
$('hfInspectBtn').onclick = async () => {
  const url = $('hfUrl').value.trim();
  if (!url) { $('hfErr').textContent = 'Вставьте ссылку на Hugging Face'; return; }
  $('hfErr').textContent = '';
  $('hfInspectBtn').disabled = true;
  try {
    hfInspectData = await api('/api/models/inspect', {
      method: 'POST', busyLabel: 'Проверяем ссылку на Hugging Face…',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({url, token: $('hfToken').value.trim() || undefined}),
    });
    hfSelectedFiles = (hfInspectData.files || []).map(f => ({...f, selected: !!f.selected}));
    hfSelectedCompanions = (hfInspectData.companions || []).map(c => ({...c, selected: true}));
    renderHfResult();
  } catch (e) {
    $('hfErr').textContent = e.message;
    $('hfResult').classList.add('hidden');
  }
  $('hfInspectBtn').disabled = false;
};

function renderHfResult() {
  const box = $('hfResult');
  if (!hfInspectData) { box.classList.add('hidden'); return; }
  box.classList.remove('hidden');
  const famOpts = Object.entries(modelsData.families || {}).map(([k, v]) =>
    `<option value="${esc(k)}"${k === hfInspectData.suggested_family ? ' selected' : ''}>${esc(v.label)}</option>`
  ).join('');
  const roleOpts = cur => Object.entries(modelsData.roles || {}).map(([k, v]) =>
    `<option value="${esc(k)}"${k === cur ? ' selected' : ''}>${esc(v)}</option>`
  ).join('');
  const isLora = hfInspectData.suggested_family === 'lora';
  const isCustomWf = hfInspectData.suggested_family === 'custom_workflow';
  const p = hfInspectData.suggested_params || {};

  const filesHtml = hfSelectedFiles.map((f, i) => `
    <div class="hf-frow" data-hf-row="${i}">
      <input type="checkbox" class="hf-fchk" data-idx="${i}" ${f.selected ? 'checked' : ''} style="min-width:auto">
      <span class="hf-fname" title="${esc(f.remote_path || f.name)}">${esc(f.name)}</span>
      <span class="hf-fsize">${f.already_exists ? ico('check', 11) + ' на диске · ' : ''}${fmtGb(f.size)}</span>
      <select class="hf-frole" data-idx="${i}">${roleOpts(f.role)}</select>
    </div>`).join('');

  const compHtml = (!isLora && !isCustomWf && hfSelectedCompanions.length) ? `
    <div style="margin-top:10px">
      <div class="note" style="font-size:12px;margin-bottom:4px">Сопутствующие файлы для запуска (VAE / Text Encoder — общие, качаются один раз):</div>
      <div class="hf-files">${hfSelectedCompanions.map((c, i) => `
        <div class="hf-frow">
          <input type="checkbox" class="hf-cchk" data-cidx="${i}" ${c.selected ? 'checked' : ''} style="min-width:auto">
          <span class="hf-fname" title="${esc(c.repo + '/' + c.remote_path)}">${esc(c.name)}</span>
          <span class="hf-fsize">${c.already_exists ? `<span style="color:#86efac">${ico('check', 11)} уже на диске (0 Б)</span>` : fmtGb(c.size)}</span>
          <span class="chip" style="font-size:10.5px">${esc((modelsData.roles || {})[c.role] || c.role)}</span>
        </div>`).join('')}
      </div>
    </div>` : '';

  const bindModelSelect = isLora ? `
    <label class="field" style="margin-top:8px">Сразу привязать LoRA к модели (опционально)
      <select id="hfBindModel" style="width:100%">
        <option value="">— только скачать в библиотеку LoRA —</option>
        ${(modelsData.models || []).map(m => `<option value="${esc(m.id)}"${m.id === engine ? ' selected' : ''}>${esc(m.name)}</option>`).join('')}
      </select>
    </label>` : '';

  const wfArea = isCustomWf ? `
    <label class="field" style="margin-top:8px">ComfyUI API Workflow JSON (плейсхолдеры: {{IMAGE}}, {{END_IMAGE}}, {{PROMPT}}, {{SEED}}, {{LENGTH}}, {{FPS}}, {{PREFIX}}, {{UNET}}, {{VAE}}, {{CLIP}})
      <textarea id="hfWfJson" rows="6" style="width:100%;background:var(--input);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:8px;font-family:Consolas,monospace;font-size:11.5px" placeholder="{ ... }"></textarea>
    </label>` : '';

  const hasGgufSelected = hfSelectedFiles.some(f => f.is_gguf);
  const ggufInstallHtml = (hasGgufSelected && !modelsData.gguf_installed)
    ? `<div class="hf-warn" style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
         <span>${ico('alert-triangle', 13)} Для .gguf нужен плагин ComfyUI-GGUF (не установлен).</span>
         <button type="button" class="btn-ghost btn-ic" id="hfInstallGguf" style="padding:4px 10px;font-size:12px">${ico('download', 12)} Установить ComfyUI-GGUF</button>
       </div>` : '';
  const warns = (hfInspectData.warnings || []).map(w => `<div class="hf-warn">${ico('alert-triangle', 13)} ${esc(w)}</div>`).join('') + ggufInstallHtml;

  box.innerHTML = `<div class="hf-box">
    <div class="hf-grid">
      <label class="field">Название модели<input id="hfName" value="${esc(hfInspectData.suggested_name || '')}"></label>
      <label class="field">Архитектура / привязка ComfyUI<select id="hfFamily">${famOpts}</select></label>
    </div>
    ${hfSelectedFiles.length > 8 ? '<input id="hfFilter" placeholder="Фильтр файлов по имени (например i2v, fp8, 5B)…" style="width:100%;margin-bottom:6px;padding:6px 10px;font-size:12.5px">' : ''}
    <div class="note" style="font-size:12px;margin-bottom:4px">Файлы из Hugging Face (отметьте нужные):</div>
    <div class="hf-files" id="hfFilesBox">${filesHtml}</div>
    ${compHtml}
    ${bindModelSelect}
    ${wfArea}
    ${!isLora ? `<details style="margin-top:8px"><summary class="note" style="cursor:pointer;font-size:12px">${ico('settings', 12)} Параметры сэмплинга (подобраны автоматически)</summary>
      <div class="hf-params">
        <label>Шаги<input id="hfSteps" type="number" min="1" max="100" value="${p.steps ?? 20}"></label>
        <label>CFG<input id="hfCfg" type="number" step="0.5" min="0.5" max="30" value="${p.cfg ?? 4}"></label>
        <label>Shift<input id="hfShift" type="number" step="0.5" min="0" max="30" value="${p.shift ?? 8}"></label>
        <label>Sampler<input id="hfSampler" value="${esc(p.sampler || 'euler')}"></label>
        <label>Scheduler<input id="hfScheduler" value="${esc(p.scheduler || 'simple')}"></label>
      </div></details>` : `<div class="hf-params"><label>Сила LoRA<input id="hfStrength" type="number" step="0.1" min="-2" max="3" value="1.0"></label></div>`}
    ${warns}
    <div class="mrow">
      <span class="note" id="hfSummary"></span>
      <div style="display:flex;gap:8px">
        <button type="button" class="btn-ghost" id="hfAddOnly">Только привязать</button>
        <button type="button" class="btn-primary btn-ic" id="hfAddDl">${ico('download', 14)} Скачать и привязать</button>
      </div>
    </div>
  </div>`;

  const ggufBtn = $('hfInstallGguf');
  if (ggufBtn) ggufBtn.onclick = () => installGgufNode(ggufBtn);

  const updateSummary = () => {
    const selF = hfSelectedFiles.filter(f => f.selected);
    const selC = (!isLora && !isCustomWf) ? hfSelectedCompanions.filter(c => c.selected) : [];
    const needBytes = [...selF, ...selC].filter(x => !x.already_exists).reduce((s, x) => s + Number(x.size || 0), 0);
    const totalFiles = selF.length + selC.length;
    const free = Number(modelsData.disk_free_bytes || 0);
    const lowSpace = free > 0 && needBytes > free * 0.95;
    const spaceHint = free > 0 ? ` · свободно ${fmtGb(free)}` : '';
    $('hfSummary').innerHTML = `Выбрано файлов: ${totalFiles}` +
      (needBytes ? ` · к загрузке ~${fmtGb(needBytes)}` : ' · всё уже на диске') +
      (lowSpace ? `<span style="color:var(--danger)"> (${ico('alert-triangle', 12)} мало места на диске${spaceHint})</span>` : spaceHint);
  };
  updateSummary();

  box.querySelectorAll('.hf-fchk').forEach(chk => chk.onchange = () => {
    hfSelectedFiles[+chk.dataset.idx].selected = chk.checked;
    updateSummary();
  });
  box.querySelectorAll('.hf-frole').forEach(sel => sel.onchange = () => {
    const f = hfSelectedFiles[+sel.dataset.idx];
    f.role = sel.value;
    const roleFolder = {unet:'diffusion_models', unet_high:'diffusion_models', unet_low:'diffusion_models',
      checkpoint:'checkpoints', text_encoder:'text_encoders', text_encoder2:'text_encoders',
      vae:'vae', clip_vision:'clip_vision', lora:'loras'};
    f.folder = (f.is_gguf && f.role.startsWith('unet')) ? 'unet' : (roleFolder[f.role] || 'diffusion_models');
  });
  box.querySelectorAll('.hf-cchk').forEach(chk => chk.onchange = () => {
    hfSelectedCompanions[+chk.dataset.cidx].selected = chk.checked;
    updateSummary();
  });
  const flt = $('hfFilter');
  if (flt) flt.oninput = () => {
    const q = flt.value.trim().toLowerCase();
    box.querySelectorAll('[data-hf-row]').forEach(row => {
      const f = hfSelectedFiles[+row.dataset.hfRow];
      const match = !q || (f.name + ' ' + (f.remote_path || '')).toLowerCase().includes(q);
      row.classList.toggle('hidden', !match);
    });
  };
  $('hfFamily').onchange = () => {
    const fam = $('hfFamily').value;
    hfInspectData.suggested_family = fam;
    const def = (modelsData.families || {})[fam]?.default_params;
    if (def) hfInspectData.suggested_params = {...def};
    const byFam = hfInspectData.companions_by_family || {};
    const selRoles = new Set(hfSelectedFiles.filter(f => f.selected).map(f => f.role));
    hfSelectedCompanions = (byFam[fam] || []).filter(c => !selRoles.has(c.role)).map(c => ({...c, selected: true}));
    renderHfResult();
  };

  const submitHf = async startDownload => {
    const fam = $('hfFamily').value;
    const chosen = [
      ...hfSelectedFiles.filter(f => f.selected),
      ...((fam !== 'lora' && fam !== 'custom_workflow') ? hfSelectedCompanions.filter(c => c.selected) : []),
    ];
    if (!chosen.length) { toast('Отметьте хотя бы один файл модели', 'err'); return; }
    const payload = {
      name: ($('hfName').value || '').trim() || hfInspectData.suggested_name || 'Custom Model',
      family: fam,
      source_url: hfInspectData.source_url,
      files: chosen,
      start_download: startDownload,
      token: $('hfToken').value.trim() || undefined,
    };
    if (fam === 'lora') {
      payload.params = {strength: +($('hfStrength')?.value || 1)};
      payload.bind_to_model = $('hfBindModel')?.value || '';
    } else {
      payload.params = {
        steps: +($('hfSteps')?.value || 20),
        cfg: +($('hfCfg')?.value || 4),
        shift: +($('hfShift')?.value || 8),
        sampler: $('hfSampler')?.value || 'euler',
        scheduler: $('hfScheduler')?.value || 'simple',
      };
      if (fam === 'custom_workflow') payload.workflow_json = $('hfWfJson')?.value || '';
    }
    try {
      const res = await api('/api/models/add', {
        method: 'POST', busyLabel: startDownload ? 'Привязываем и запускаем загрузку…' : 'Привязываем модель…',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
      });
      if (fam !== 'lora' && res.model && res.model.id) {
        engine = res.model.id;
        setupSelectedModel = res.model.id;
        localStorage.setItem('engine', engine);
      }
      hfInspectData = null;
      $('hfUrl').value = '';
      $('hfResult').classList.add('hidden');
      switchModelsTab('list');
      await loadModels(true);
      toast(startDownload ? 'Модель привязана, загрузка запущена' : 'Модель привязана', 'ok');
    } catch (e) { toast(e.message, 'err'); }
  };
  $('hfAddDl').onclick = () => submitHf(true);
  $('hfAddOnly').onclick = () => submitHf(false);
}
bindRange($('expStart'), $('expStartVal'), v => 'от ' + v);
bindRange($('expEnd'), $('expEndVal'), v => 'до ' + v);
bindRange($('expStride'), $('expStrideVal'), v => 'шаг ' + v + ' · ' + (24 / v).toFixed(0) + ' fps');
bindRange($('expTol'), $('expTolVal'), v => Number(v).toFixed(2));
$('outDir').value = localStorage.getItem('outDir') || 'outputs';
$('repeatCnt').value = localStorage.getItem('repeatCnt') || '1';
$('repeatCnt').oninput = syncTotal;
$('pickDir').onclick = async () => {
  $('pickDir').disabled = true;
  $('pickDir').innerHTML = '<span class="spin" style="margin:0"></span>';
  try {
    const r = await api('/api/pick-folder', { method: 'POST' });
    if (r.path) { $('outDir').value = r.path; localStorage.setItem('outDir', r.path); }
    else { $('outDir').focus(); $('outDir').title = 'Можно ввести путь вручную, например D:\\\\MyGame\\\\anims'; }
  } catch (e) { toast('Не удалось открыть диалог: ' + e.message, 'err'); }
  $('pickDir').disabled = false;
  $('pickDir').innerHTML = ico('folder-open', 16);
};
$('go').onclick = async () => {
  const batchOn = batchImages.filter(Boolean).length > 0;
  const srcImages = batchOn ? batchImages.filter(Boolean) : (currentImage ? [currentImage] : []);
  if (!srcImages.length || !chatImgKey()) return;
  $('go').disabled = true;
  const outdir = $('outDir').value.trim() || 'outputs';
  localStorage.setItem('outDir', outdir);
  const customOn = presetSel.has('custom');
  const customPrompts = customOn ? prompts.filter(p => p.on !== false && (p.text || '').trim()) : [];
  if (customOn && !customPrompts.length) {
    toast(prompts.length ? 'Все промпты отключены — включите хотя бы один чекбоксом' : 'Введите текст в поле «Своё описание»', 'err');
    $('go').disabled = false; return;
  }
  const repeats = Math.min(50, Math.max(1, Math.round(+$('repeatCnt').value || 1)));
  $('repeatCnt').value = repeats;
  localStorage.setItem('repeatCnt', repeats);
  // порядок выбранных анимаций — как на экране (стандартные, «Своё описание» последним)
  const selPresets = [...$('presets').querySelectorAll('.preset')].map(b => b.dataset.preset).filter(id => presetSel.has(id));
  try {
    const res = await api('/api/generate', { method:'POST', busyLabel:'Добавляем в очередь…', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ image: batchOn ? undefined : currentImage, images: batchOn ? srcImages : undefined,
                             project: curProject, chat: curChat,
                             seed: $('seedRnd').checked ? Math.floor(Math.random() * 1e8) : (+$('seed').value || 0),
                             prompts: customPrompts.length ? customPrompts : undefined,
                             repeats,
                             presets: selPresets, bg: bgVal, engine,
                             draft: qualityVal === 'draft',
                             view: viewVal, stabilize: stabilizePrompts,
                             negative: (negativePrompt || '').trim() || undefined,
                             scale: +$('scaleSel').value / 100,
                             length: durFrames(), fps: durFrames() / +$('lengthSel').value,
                             loop: $('loopChk').checked, end_image: endImage || undefined, outdir }) });
    tab = 'queue'; syncTabs(); pollJobs();
    toast('Добавлено в очередь: ' + (res.count || 1) + (qualityVal === 'draft' ? ' (черновик 320px)' : ''), 'ok');
  } catch (e) { toast(e.message, 'err'); }
  updateGoEnabled();
};

function syncTabs() {
  $('tabQueue').classList.toggle('active', tab === 'queue');
  $('tabDone').classList.toggle('active', tab === 'done');
}
$('tabQueue').onclick = () => { tab = 'queue'; syncTabs(); renderJobs(); };
$('tabDone').onclick = () => { tab = 'done'; syncTabs(); renderJobs(); };
$('btnClear').onclick = async () => { await api('/api/clear', {method:'POST'}); pollJobs(); };
$('btnCancelAll').onclick = async () => {
  const n = lastJobs.filter(j => j.status === 'running').length;
  if (!n) return;
  if (!confirm('Отменить все задачи в очереди (' + n + ')? Текущая будет прервана, остальные убраны из очереди.')) return;
  try { await api('/api/cancel', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({all: true})}); }
  catch (e) { toast(e.message, 'err'); }
  pollJobs();
};

function syncNotifyBtn() {
  const btn = $('btnNotifyToggle');
  if (!btn) return;
  btn.classList.toggle('active', queueNotify);
  btn.innerHTML = `${ico(queueNotify ? 'bell' : 'bell-off', 13)} ${queueNotify ? 'Оповещать' : 'Без звука'}`;
}
syncNotifyBtn();
if ($('btnNotifyToggle')) $('btnNotifyToggle').onclick = () => {
  queueNotify = !queueNotify;
  localStorage.setItem('queueNotify', queueNotify ? '1' : '0');
  syncNotifyBtn();
  if (queueNotify && 'Notification' in window && Notification.permission === 'default') {
    Notification.requestPermission().catch(() => {});
  }
  toast(queueNotify ? 'Оповещение по завершении очереди включено' : 'Оповещения отключены', 'info');
};
function playDoneChime() {
  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    const ctx = new AC();
    const t0 = ctx.currentTime;
    [[587.33, 0, 0.14], [880, 0.14, 0.28]].forEach(([freq, start, dur]) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine'; osc.frequency.setValueAtTime(freq, t0 + start);
      gain.gain.setValueAtTime(0.001, t0 + start);
      gain.gain.exponentialRampToValueAtTime(0.09, t0 + start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + start + dur);
      osc.connect(gain); gain.connect(ctx.destination);
      osc.start(t0 + start); osc.stop(t0 + start + dur + 0.02);
    });
    setTimeout(() => ctx.close().catch(() => {}), 800);
  } catch (e) {}
}

if ($('btnRetryFailed')) $('btnRetryFailed').onclick = async () => {
  const failed = lastJobs.filter(j => j.status === 'error' && j.image);
  if (!failed.length) return;
  let ok = 0;
  for (const j of failed) {
    try {
      await api('/api/generate', {
        method: 'POST', quiet: true,
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          image: j.image, seed: j.seed ?? 0, preset: j.preset || 'walk',
          bg: j.bg || 'green', engine: j.engine || 'hunyuan',
          draft: !!j.draft,
          view: j.view || 'auto', stabilize: j.stabilize !== false,
          negative: j.negative || undefined,
          prompt: j.preset === 'custom' ? (j.raw_prompt || '') : undefined,
          prompt_name: j.prompt_name || '',
          length: j.length || 97, fps: j.fps ?? 24, loop: !!j.loop,
          end_image: j.end || undefined, scale: j.scale || 1,
          outdir: j.outdir || 'outputs', project: j.project || curProject, chat: j.chat || curChat,
        }),
      });
      ok++;
    } catch (e) {}
  }
  if (ok) {
    toast('Повторно запущено задач: ' + ok, 'ok');
    tab = 'queue'; syncTabs(); pollJobs();
  }
};

let lastJobs = [];
let lastDoneCount = -1;
let prevActiveJobs = 0;
let jobsPolling = false;
let jobPollTimer = null;
function scheduleJobPoll(delayMs) {
  if (jobPollTimer) { clearTimeout(jobPollTimer); jobPollTimer = null; }
  if (document.hidden) return;
  const activeCnt = lastJobs.filter(j => j.status === 'running').length;
  const ms = typeof delayMs === 'number' ? delayMs : (activeCnt > 0 ? 1500 : 10000);
  jobPollTimer = setTimeout(() => { pollJobs(); }, ms);
}
async function pollJobs() {
  if (jobsPolling) return;
  jobsPolling = true;
  try {
    lastJobs = await api('/api/jobs', {quiet:true}); renderJobs();
    const activeCnt = lastJobs.filter(j => j.status === 'running').length;
    const done = lastJobs.filter(j => j.status !== 'running').length;
    if (prevActiveJobs > 0 && activeCnt === 0) {
      if (queueNotify) {
        playDoneChime();
        if ('Notification' in window && Notification.permission === 'granted' && document.hidden) {
          try { new Notification('Animator Studio', {body: 'Очередь генераций завершена!'}); } catch (e) {}
        }
      }
      toast('Очередь генераций завершена', 'ok', 5000);
    }
    prevActiveJobs = activeCnt;
    if (lastDoneCount >= 0 && done !== lastDoneCount) loadRuns(true);
    lastDoneCount = done;
  } catch (e) {} finally { jobsPolling = false; scheduleJobPoll(); }
}

let sdState = null;
let sdPollTimer = null;
function scheduleSdPoll() {
  if (sdPollTimer) { clearTimeout(sdPollTimer); sdPollTimer = null; }
  if (document.hidden) return;
  const armed = !!(sdState && (sdState.armed || sdState.fired));
  sdPollTimer = setTimeout(() => { pollShutdown(); }, armed ? 1500 : 15000);
}
async function pollShutdown() {
  try { sdState = await api('/api/shutdown', {quiet:true}); renderSd(); } catch (e) {}
  scheduleSdPoll();
}
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && bootDone) {
    pollJobs();
    pollShutdown();
    initServerBadge();
  } else if (document.hidden) {
    if (jobPollTimer) { clearTimeout(jobPollTimer); jobPollTimer = null; }
    if (sdPollTimer) { clearTimeout(sdPollTimer); sdPollTimer = null; }
  }
});
function renderSd() {
  if (!sdState) return;
  $('sdChk').checked = !!sdState.armed && !sdState.fired;
  if (!sdState.armed && !sdState.fired) { $('sdBanner').classList.add('hidden'); return; }
  let text;
  if (sdState.fired) text = 'Выключение ПК…';
  else if (sdState.at) text = 'Очередь пуста — выключение ПК через ' + Math.max(0, Math.ceil(sdState.at - Date.now() / 1000)) + ' с';
  else text = sdState.running ? 'ПК выключится, когда закончатся задачи очереди (в работе: ' + sdState.running + ')'
                              : 'ПК выключится после завершения очереди';
  if (sdState.dry) text += ' · тест-режим: выключение отключено';
  $('sdText').innerHTML = `${ico('power', 14)} ${esc(text)}`;
  $('sdBanner').classList.remove('hidden');
}
$('sdChk').onchange = async () => {
  const want = $('sdChk').checked;
  if (want && !confirm('Выключить ПК после завершения всей очереди?\\nПока идут задачи — ПК работает; отключить можно в любой момент до выключения.')) {
    $('sdChk').checked = false; return;
  }
  try {
    sdState = await api('/api/shutdown', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ enabled: want })});
  } catch (e) { toast('Не удалось применить: ' + e.message, 'err'); $('sdChk').checked = !want; return; }
  renderSd();
};
$('sdCancel').onclick = async () => {
  try {
    sdState = await api('/api/shutdown', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ enabled: false })});
    renderSd();
  } catch (e) {}
};
let bootDone = false;
let bootWaiters = [];
function markBooted() { bootDone = true; bootWaiters.forEach(f => f()); bootWaiters = []; }
function waitBoot() { return bootDone ? Promise.resolve() : new Promise(r => bootWaiters.push(r)); }

let jobsMarkup = '';
function renderJobs() {
  const active = lastJobs.filter(j => j.status === 'running');
  const finished = lastJobs.filter(j => j.status !== 'running');
  const failed = lastJobs.filter(j => j.status === 'error');
  $('cntQueue').textContent = active.length;
  $('cntQueue').classList.toggle('zero', !active.length);
  $('btnCancelAll').classList.toggle('hidden', !active.length);
  if ($('btnRetryFailed')) $('btnRetryFailed').classList.toggle('hidden', !failed.length);
  $('cntDone').textContent = finished.length;
  $('cntDone').classList.toggle('zero', !finished.length);
  // Общая оценка времени всей очереди
  const etaEl = $('queueEta');
  if (etaEl) {
    if (!active.length) {
      etaEl.classList.add('hidden');
    } else {
      let totalRem = 0;
      const nowSec = Date.now() / 1000;
      for (const j of active) {
        const est = Number(j.est_secs || 90);
        const pct = j.progress && j.progress[1] ? (j.progress[0] / j.progress[1]) : null;
        if (pct !== null && pct > 0.03) {
          const el = Math.max(1, nowSec - j.started);
          totalRem += el * (1 - pct) / pct;
        } else if (!j.queue_pos) {
          totalRem += Math.max(10, est - Math.min(est * 0.7, Math.max(0, nowSec - j.started)));
        } else {
          totalRem += est;
        }
      }
      etaEl.classList.remove('hidden');
      etaEl.innerHTML = `${ico('clock', 12)} Вся очередь (${active.length}): <b>${fmtEta(totalRem)}</b>`;
    }
  }
  const list = tab === 'queue' ? active : finished;
  if (!list.length) {
    jobsMarkup = '';
    $('queueList').innerHTML = `<div class="empty">${tab === 'queue' ? 'Очередь пуста' : 'Пока ничего не завершено в этой сессии — результаты всех прогонов ниже'}</div>`;
    return;
  }
  const markup = list.map(j => {
    let pLbl = '';
    if (j.prompt_n > 1) pLbl = ' · промпт ' + j.prompt_i + '/' + j.prompt_n;
    if (j.prompt_name) pLbl += (pLbl ? ' — ' : ' · ') + esc(j.prompt_name);
    const engLbl = j.engine_name ? (j.engine !== 'hunyuan' ? ' · ' + esc(j.engine_name) : '') : (j.engine === 'wan' ? ' · Wan 2.2' : '');
    const draftLbl = j.draft ? ' · <span class="draft-badge">черновик 320px</span>' : '';
    const meta = `${j.length ?? 97} кадров · ${+((j.fps ?? 24)).toFixed(2)} fps${engLbl}${draftLbl}${j.loop ? ' · ' + ico('repeat', 11) : ''}${j.end ? ' · от→до' : ''}${j.scale && j.scale !== 1 ? ' · масштаб ' + Math.round(j.scale * 100) + '%' : ''}${j.image_n > 1 ? ' · ' + ico('images', 11) + ' ' + j.image_i + '/' + j.image_n : ''}${j.preset_n > 1 ? ' · анимация ' + j.preset_i + '/' + j.preset_n : ''}${pLbl}${j.repeat_n > 1 ? ' · повтор ' + j.repeat_i + '/' + j.repeat_n : ''} · seed: ${j.seed}`;
    const pct = j.progress && j.progress[1] ? Math.round(j.progress[0] / j.progress[1] * 100) : null;
    const elapsed = (Date.now() / 1000 - j.started);
    let stat, bar = '';
    if (j.status === 'running') {
      if (pct !== null) {
        bar = `<div class="prog"><div class="bar" style="width:${pct}%"></div></div>`;
        stat = `Генерация... ${pct}% · ${fmtEta(elapsed * (100 - pct) / Math.max(pct, 1))}`;
      } else if (j.queue_pos) {
        stat = `${ico('clock', 12)} В очереди (позиция ${j.queue_pos})`;
      } else {
        bar = `<div class="prog"><div class="bar" style="width:8%"></div></div>`;
        stat = `<span class="spin"></span>${esc(j.node || 'Подготовка...')}`;
      }
    } else if (j.status === 'done') { stat = `<span style="color:#86efac">${ico('check', 12)} Готово</span>`; }
    else if (j.status === 'cancelled') { stat = 'Отменено'; }
    else { stat = `<span class="err">${esc(j.error || 'Ошибка')}</span>`; }
    const actions = j.status === 'running'
      ? `<button class="btn-cancel btn-ic" data-cancel="${j.id}">${ico('square', 12)} Отменить</button>`
      : (j.mp4 ? `<button class="btn-play-sm" data-play="${esc(j.mp4)}|${esc(j.run)}|${esc(j.preset)}" title="Воспроизвести">${ico('play', 14)}</button>
                 <button class="btn-play-sm" data-loop="${esc(j.run)}|${esc(j.preset)}" title="Редактор цикла">${ico('scissors', 14)}</button>` : '');
    return `<div class="qrow">
      <img src="${fileUrl(j.thumb)}" loading="lazy" decoding="async" alt="">
      <div class="qmain">
        <div class="qname">${jobChip(j)}<span class="ellip" title="${esc(j.run)}">${esc(j.run)}</span></div>
        <div class="qmeta">${meta}</div>
        ${bar}
        <div class="qstat">${stat}</div>
      </div>
      <div style="display:flex;gap:6px">${actions}</div>
    </div>`;
  }).join('');
  if (markup === jobsMarkup) return;
  jobsMarkup = markup;
  $('queueList').innerHTML = markup;
  $('queueList').querySelectorAll('[data-cancel]').forEach(b =>
    b.onclick = () => api('/api/cancel', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ job: b.dataset.cancel })}).then(pollJobs));
  $('queueList').querySelectorAll('[data-play]').forEach(b =>
    b.onclick = () => { const [mp4, name, p] = b.dataset.play.split('|'); playVideo(name, mp4, p); });
  $('queueList').querySelectorAll('[data-loop]').forEach(b =>
    b.onclick = () => { const [run, p] = b.dataset.loop.split('|'); selectRun(run, p); });
}

async function rerun(runName, opts = {}) {
  const r = lastRuns.find(x => x.name === runName);
  if (!r || !r.image) return;
  const isDraft = opts.forceFinal ? false : !!r.draft;
  try {
    await api('/api/generate', { method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ image: r.image, seed: r.seed ?? 0, preset: r.preset || 'walk',
                             bg: r.bg || 'green', outdir: r.outdir || 'outputs', engine: r.engine || 'hunyuan',
                             draft: isDraft,
                             view: r.view || 'auto', negative: r.negative || undefined, scale: r.scale || 1,
                             project: r.project || curProject, chat: r.chat || curChat,
                             prompt: r.preset === 'custom' ? r.prompt : undefined,
                             length: r.frames || 97, fps: r.fps ?? 24, loop: !!r.loop, end_image: r.end || undefined }) });
    tab = 'queue'; syncTabs(); pollJobs();
    toast(opts.forceFinal ? 'Дорендер в 480×480 добавлен в очередь' : 'Прогон добавлен в очередь', 'ok');
  } catch (e) { toast(e.message, 'err'); }
}

let playerRunName = null;
function playerNavList() {
  return (lastRuns || []).filter(r => r.mp4 && (viewAllChats || (r.project === curProject && (!chatFocus || r.chat === curChat))));
}
function updatePlayerFavBtn() {
  const r = lastRuns.find(x => x.name === playerRunName);
  const btn = $('pFavBtn');
  if (!btn) return;
  const on = !!(r && r.fav);
  btn.classList.toggle('active', on);
  btn.innerHTML = `<span style="color:${on ? '#ff4d6d' : 'inherit'}">${ico('heart', 14, on ? 'fill' : '')}</span>`;
}
let playerDraftTags = [];
function renderPlayerTags() {
  const box = $('pQuickTags');
  if (!box) return;
  const presets = ['в игру', 'финал', 'переделать', 'тест'];
  const all = [...new Set([...presets, ...playerDraftTags])];
  const inpVal = $('pCustomTag') ? $('pCustomTag').value : '';
  box.innerHTML = `<span class="note" style="font-size:11.5px;display:inline-flex;align-items:center;gap:4px">${ico('tag', 12)} Теги:</span>` +
    all.map(t => `<button type="button" class="fchip${playerDraftTags.includes(t) ? ' active' : ''}" data-qtag="${esc(t)}">${esc(t)}</button>`).join('') +
    `<input id="pCustomTag" placeholder="+ свой тег (Enter)" value="${esc(inpVal)}" style="width:130px;padding:3px 8px;font-size:11.5px">`;
  box.querySelectorAll('[data-qtag]').forEach(b => b.onclick = () => {
    const t = b.dataset.qtag;
    const i = playerDraftTags.indexOf(t);
    if (i >= 0) playerDraftTags.splice(i, 1); else if (playerDraftTags.length < 10) playerDraftTags.push(t);
    renderPlayerTags();
    savePlayerMeta(true);
  });
  const inp = $('pCustomTag');
  if (inp) inp.onkeydown = e => {
    if (e.key === 'Enter') {
      e.preventDefault();
      const val = inp.value.trim().slice(0, 28);
      if (val && !playerDraftTags.includes(val) && playerDraftTags.length < 10) {
        playerDraftTags.push(val);
        inp.value = '';
        renderPlayerTags();
        savePlayerMeta(true);
      }
    }
  };
}
async function savePlayerMeta(quiet = false) {
  const r = lastRuns.find(x => x.name === playerRunName);
  if (!r) return;
  const note = ($('pNoteIn') ? $('pNoteIn').value : '').trim().slice(0, 300);
  try {
    const res = await api('/api/run-meta', {
      method: 'POST', quiet: true,
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({run: r.name, note, tags: playerDraftTags}),
    });
    r.note = res.note;
    r.tags = res.tags;
    renderRuns();
    if (!quiet) toast('Заметка и теги сохранены', 'ok');
  } catch (e) { toast(e.message, 'err'); }
}
if ($('pMetaSave')) $('pMetaSave').onclick = () => savePlayerMeta(false);
if ($('pNoteIn')) $('pNoteIn').onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); savePlayerMeta(false); } };

function playVideo(name, mp4, presetId) {
  playerRunName = name;
  const r = lastRuns.find(x => x.name === name);
  $('playerTitle').innerHTML = esc(name) + (presetId ? presetChip(presetId, 'intitle') : '');
  const v = $('playerVideo');
  v.src = fileUrl(mp4);
  v.poster = fileUrl(mp4.replace(/[^\\/]*\\.mp4$/, 'reference_00001_.png'));
  v.playbackRate = 1;
  document.querySelectorAll('#playerModal .spd').forEach(b => b.classList.toggle('active', b.dataset.spd === '1'));
  $('playerPath').textContent = mp4;
  $('playerOpen').onclick = () => openFolder(mp4);
  updatePlayerFavBtn();
  playerDraftTags = r && Array.isArray(r.tags) ? r.tags.slice() : [];
  if ($('pNoteIn')) $('pNoteIn').value = (r && r.note) || '';
  if ($('pMetaBox')) $('pMetaBox').classList.toggle('hidden', !r);
  renderPlayerTags();
  const list = playerNavList();
  const idx = list.findIndex(x => x.name === name);
  $('playerPrev').disabled = idx <= 0;
  $('playerNext').disabled = idx < 0 || idx >= list.length - 1;
  $('pUseFormBtn').disabled = !r;
  $('pRerunBtn').disabled = !(r && r.image);
  if ($('pUpscaleBtn')) $('pUpscaleBtn').classList.toggle('hidden', !(r && r.draft && r.image));
  $('playerModal').classList.remove('hidden');
  v.play().catch(() => {});
  $('pPlayPause').innerHTML = ico('pause', 14);
}
function stepPlayerNav(delta) {
  const list = playerNavList();
  const idx = list.findIndex(x => x.name === playerRunName);
  const next = list[idx + delta];
  if (next) playVideo(next.name, next.mp4, next.preset);
}
function closeModalEl(m) {
  if (!m) return;
  m.classList.add('hidden');
  if (m.id === 'playerModal') { $('playerVideo').pause(); }
  if (m.id === 'compareModal') { $('cmpGrid').querySelectorAll('video').forEach(v => v.pause()); }
}
$('playerPrev').onclick = () => stepPlayerNav(-1);
$('playerNext').onclick = () => stepPlayerNav(1);
$('pStepBack').onclick = () => { const v = $('playerVideo'); v.pause(); v.currentTime = Math.max(0, v.currentTime - 1 / 24); $('pPlayPause').innerHTML = ico('play', 14); };
$('pStepFwd').onclick = () => { const v = $('playerVideo'); v.pause(); v.currentTime = Math.min(v.duration || 999, v.currentTime + 1 / 24); $('pPlayPause').innerHTML = ico('play', 14); };
$('pPlayPause').onclick = () => {
  const v = $('playerVideo');
  if (v.paused) { v.play().catch(() => {}); $('pPlayPause').innerHTML = ico('pause', 14); }
  else { v.pause(); $('pPlayPause').innerHTML = ico('play', 14); }
};
$('playerVideo').addEventListener('play', () => { $('pPlayPause').innerHTML = ico('pause', 14); });
$('playerVideo').addEventListener('pause', () => { $('pPlayPause').innerHTML = ico('play', 14); });
document.querySelectorAll('#playerModal .spd').forEach(b => b.onclick = () => {
  const spd = +b.dataset.spd || 1;
  $('playerVideo').playbackRate = spd;
  document.querySelectorAll('#playerModal .spd').forEach(x => x.classList.toggle('active', x === b));
});
$('pFavBtn').onclick = async () => {
  const r = lastRuns.find(x => x.name === playerRunName);
  if (!r) return;
  const on = !r.fav;
  try {
    await api('/api/fav', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({run: r.name, fav: on})});
    r.fav = on;
    updatePlayerFavBtn();
    renderRuns();
  } catch (e) { toast(e.message, 'err'); }
};
$('pUseFormBtn').onclick = () => {
  if (!playerRunName) return;
  closeModalEl($('playerModal'));
  useRunInForm(playerRunName);
};
$('pLoopBtn').onclick = () => {
  const r = lastRuns.find(x => x.name === playerRunName);
  if (!playerRunName) return;
  closeModalEl($('playerModal'));
  selectRun(playerRunName, r ? r.preset : '');
};
$('pRerunBtn').onclick = () => { if (playerRunName) rerun(playerRunName); };
if ($('pUpscaleBtn')) $('pUpscaleBtn').onclick = () => {
  if (!playerRunName) return;
  closeModalEl($('playerModal'));
  rerun(playerRunName, {forceFinal: true});
};
$('pZipBtn').onclick = () => {
  if (!playerRunName) return;
  const a = document.createElement('a');
  a.href = BASE + '/api/run-zip?run=' + encodeURIComponent(playerRunName) + (authToken ? '&auth=' + authToken : '');
  a.download = playerRunName + '.zip';
  document.body.appendChild(a); a.click(); a.remove();
};

document.querySelectorAll('[data-close]').forEach(b =>
  b.onclick = () => closeModalEl(b.closest('.modal')));
document.querySelectorAll('.modal').forEach(m =>
  m.addEventListener('click', e => { if (e.target === m && m.id !== 'pinModal') closeModalEl(m); }));

// Единый обработчик клавиатуры: Escape закрывает верхнее окно, стрелки/Space/[ ] управляют плеером
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    const order = ['modelEditModal', 'presetEditModal', 'storageModal', 'compareModal', 'modelsModal', 'playerModal', 'settingsModal', 'helpModal', 'nameModal', 'setupModal'];
    for (const id of order) {
      const el = $(id);
      if (el && !el.classList.contains('hidden')) { closeModalEl(el); e.preventDefault(); return; }
    }
    if (!$('promptWrap').classList.contains('hidden')) { closePromptPanel(); e.preventDefault(); return; }
    if (!$('imgWrap').classList.contains('hidden')) { closeImgPanel(); e.preventDefault(); return; }
    return;
  }
  const tag = (document.activeElement && document.activeElement.tagName) || '';
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(tag)) return;
  if (!$('playerModal').classList.contains('hidden')) {
    if (e.key === ' ') { e.preventDefault(); $('pPlayPause').click(); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); $('pStepBack').click(); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); $('pStepFwd').click(); }
    else if (e.key === '[') { e.preventDefault(); stepPlayerNav(-1); }
    else if (e.key === ']') { e.preventDefault(); stepPlayerNav(1); }
  }
});

$('btnHelp').onclick = () => $('helpModal').classList.remove('hidden');
let sagePollTimer = null;
async function fetchJsonQuick(path, timeoutMs = 4500) {
  const ctrl = new AbortController();
  const tid = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(BASE + path, {
      headers: authToken ? {'X-Auth': authToken} : {},
      signal: ctrl.signal,
    });
    if (!r.ok) return null;
    return await r.json();
  } catch (e) {
    return null;
  } finally {
    clearTimeout(tid);
  }
}
async function renderSettingsModal() {
  const [siRaw, stRaw, accRaw] = await Promise.all([
    fetchJsonQuick('/api/server-info'),
    fetchJsonQuick('/api/comfy-status'),
    fetchJsonQuick('/api/accel-status'),
  ]);
  const si = siRaw || {};
  const st = stRaw || { ok: false, installed: false, starting: false };
  const acc = accRaw || { fast_fp16: true, cache_lru: true, sage_enabled: true, sage_installed: false };
  let comfyRowHtml;
  if (st.ok) {
    comfyRowHtml = `<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;padding:9px 12px;margin-bottom:10px;background:var(--panel2);border:1px solid rgba(47,158,110,.35);border-radius:10px">` +
      `<span class="btn-ic" style="color:#86efac;font-weight:600">${ico('check', 14)} ComfyUI запущен (v${esc(st.version || '')})</span>` +
      `<div style="display:flex;gap:6px">` +
        `<button class="btn-ghost btn-ic" id="restartComfy" style="height:30px;padding:0 10px;font-size:12px" title="Перезапустить ComfyUI (применяет флаги ускорения и новые узлы)">${ico('rotate-ccw', 13)} Перезапустить</button>` +
        `<button class="btn-cancel btn-ic" id="stopComfy" style="height:30px;padding:0 10px;font-size:12px" title="Остановить сервер ComfyUI">${ico('square', 12)} Остановить</button>` +
      `</div></div>`;
  } else if (st.starting) {
    comfyRowHtml = `<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding:9px 12px;margin-bottom:10px;background:var(--panel2);border:1px solid var(--border);border-radius:10px">` +
      `<span class="btn-ic" style="color:#93c5fd"><span class="spin"></span> ComfyUI запускается…</span>` +
      `</div>`;
  } else if (st.installed) {
    comfyRowHtml = `<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;padding:9px 12px;margin-bottom:10px;background:var(--panel2);border:1px solid rgba(245,158,11,.4);border-radius:10px">` +
      `<span class="btn-ic" style="color:#fde68a">${ico('alert-triangle', 14)} ComfyUI остановлен</span>` +
      `<button class="btn-primary btn-ic" id="startComfy" style="height:30px;padding:0 12px;font-size:12.5px">${ico('play', 13)} Запустить ComfyUI</button>` +
      `</div>`;
  } else {
    comfyRowHtml = `<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;padding:9px 12px;margin-bottom:10px;background:var(--panel2);border:1px solid rgba(229,72,77,.4);border-radius:10px">` +
      `<span class="btn-ic" style="color:#ff8b8f">${ico('x', 14)} ComfyUI ещё не установлен</span>` +
      `<button class="btn-primary btn-ic" id="installComfyQuick" style="height:30px;padding:0 12px;font-size:12.5px">${ico('download', 13)} Установить ComfyUI</button>` +
      `</div>`;
  }
  const sageBadge = acc.sage_installed
    ? `<span class="chip" style="background:rgba(47,158,110,.2);color:#86efac;border-color:rgba(47,158,110,.45)">${ico('check', 11)} установлен</span>`
    : acc.sage_installing
      ? `<span class="chip"><span class="spin"></span>устанавливается…</span>`
      : `<button type="button" class="btn-outlined btn-ic" id="installSageBtn" style="height:28px;padding:0 10px;font-size:12px">${ico('download', 12)} Установить</button>`;
  const sageErr = acc.sage_error ? `<div class="note" style="color:var(--danger);margin-top:4px">${esc(acc.sage_error)}</div>` : '';
  const accelHtml = `
    <div class="accel-panel">
      <h4>${ico('zap', 15)} Ускорение генерации (ComfyUI)</h4>
      <div class="accel-row">
        <div>
          <label><input type="checkbox" id="accFastFp16" ${acc.fast_fp16 ? 'checked' : ''}> <b>FP16 Fast Accumulation</b></label>
          <div class="accel-sub">Ускоряет матричные операции на RTX 30/40/50 на +15–25% без заметной потери качества</div>
        </div>
      </div>
      <div class="accel-row">
        <div>
          <label><input type="checkbox" id="accCacheLru" ${acc.cache_lru ? 'checked' : ''}> <b>LRU-кэш моделей в памяти</b></label>
          <div class="accel-sub">Не перезагружает веса при повторных запусках — экономит 5–15 с на каждом видео</div>
        </div>
      </div>
      <div class="accel-row">
        <div>
          <label><input type="checkbox" id="accSage" ${acc.sage_enabled ? 'checked' : ''}> <b>SageAttention (+30–60%)</b></label>
          <div class="accel-sub">Ускоряет внимание видео-моделей (Hunyuan / Wan) на NVIDIA RTX</div>
          ${sageErr}
        </div>
        <div style="flex:none">${sageBadge}</div>
      </div>
      <div class="note" style="margin-top:8px;font-size:11.5px">Изменения флагов применяются после запуска или перезапуска ComfyUI.</div>
    </div>`;
  $('settingsBody').innerHTML =
    comfyRowHtml +
    'UI: http://127.0.0.1:8788 · Персонажи: inputs/ · Результаты: outputs/<br>' +
    'Пресеты: workflows/prompts/*.txt (можно редактировать прямо из интерфейса)' +
    accelHtml +
    `<div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px">` +
    `<button class="btn-ghost btn-ic" id="openSetupBtn" style="padding:5px 10px">${ico('download', 13)} Мастер установки</button>` +
    `<button class="btn-ghost btn-ic" id="switchSrv" style="padding:5px 10px">${ico('refresh-cw', 13)} Сменить компьютер генерации</button>` +
    `</div>` +
    (si.pin_value ? '<br>PIN для подключения с других устройств: <b style="font-size:20px;letter-spacing:3px">' + esc(si.pin_value) + '</b> ' +
      `<button class="btn-ghost btn-ic" id="pinRotate" style="padding:5px 10px">${ico('refresh-cw', 13)} Обновить</button>` +
      '<div class="note" style="margin-top:6px">PIN виден только с этого компьютера. После обновления подключённые устройства спросят новый PIN.</div>' : '');

  const saveAccel = async () => {
    try {
      await api('/api/accel/config', {
        method: 'POST', quiet: true, headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          fast_fp16: !!$('accFastFp16').checked,
          cache_lru: !!$('accCacheLru').checked,
          sage_enabled: !!$('accSage').checked,
        }),
      });
      toast('Настройки ускорения сохранены (перезапустите ComfyUI для применения)', 'ok', 4200);
    } catch (e) { toast(e.message, 'err'); }
  };
  ['accFastFp16', 'accCacheLru', 'accSage'].forEach(id => {
    const el = $(id);
    if (el) el.onchange = saveAccel;
  });
  const isb = $('installSageBtn');
  if (isb) isb.onclick = async () => {
    isb.disabled = true;
    try {
      await api('/api/accel/install-sage', {method: 'POST', busyLabel: 'Запускаем установку SageAttention…'});
      toast('Установка SageAttention запущена — это займёт 1–2 минуты', 'info', 5000);
      renderSettingsModal();
    } catch (e) { toast(e.message, 'err'); isb.disabled = false; }
  };
  if ((acc.sage_installing || st.starting) && !$('settingsModal').classList.contains('hidden')) {
    if (!sagePollTimer) sagePollTimer = setInterval(() => {
      if ($('settingsModal').classList.contains('hidden')) { clearInterval(sagePollTimer); sagePollTimer = null; return; }
      renderSettingsModal();
    }, 2500);
  } else if (sagePollTimer) {
    clearInterval(sagePollTimer); sagePollTimer = null;
  }
  const openSetup = () => {
    closeModalEl($('settingsModal'));
    api('/api/readiness', {quiet:true}).then(r => {
      $('setupModal').classList.remove('hidden');
      renderSetup(r, null);
      if (!setupTimer) setupTimer = setInterval(setupTick, 1000);
    }).catch(() => {});
  };
  const osb = document.getElementById('openSetupBtn');
  if (osb) osb.onclick = openSetup;
  const icq = document.getElementById('installComfyQuick');
  if (icq) icq.onclick = openSetup;
  const sc = document.getElementById('startComfy');
  if (sc) sc.onclick = async () => {
    sc.disabled = true;
    try {
      await api('/api/comfy/start', {method:'POST', busyLabel:'Запускаем ComfyUI (до минуты)…'});
      toast('ComfyUI запущен', 'ok');
      initServerBadge();
      renderSettingsModal();
    } catch (e) { toast(e.message, 'err'); sc.disabled = false; }
  };
  const stp = document.getElementById('stopComfy');
  if (stp) stp.onclick = async () => {
    if (!confirm('Остановить сервер ComfyUI?')) return;
    stp.disabled = true;
    try {
      await api('/api/comfy/stop', {method:'POST', busyLabel:'Останавливаем ComfyUI…'});
      toast('ComfyUI остановлен', 'info');
      initServerBadge();
      renderSettingsModal();
    } catch (e) { toast(e.message, 'err'); stp.disabled = false; }
  };
  const sw = document.getElementById('switchSrv');
  if (sw) sw.onclick = () => { localStorage.removeItem('srvBase'); localStorage.setItem('srvChoose', '1'); location.reload(); };
  const rc = document.getElementById('restartComfy');
  if (rc) rc.onclick = async () => {
    if (!confirm('Перезапустить сервер ComfyUI? Текущая генерация (если идёт) прервётся.')) return;
    rc.disabled = true;
    try {
      await api('/api/comfy/restart', {method:'POST', busyLabel:'Перезапускаем ComfyUI…'});
      toast('ComfyUI перезапущен', 'ok');
      initServerBadge();
      renderSettingsModal();
    } catch (e) { toast(e.message, 'err'); rc.disabled = false; }
  };
  const rot = document.getElementById('pinRotate');
  if (rot) rot.onclick = async () => {
    try { await api('/api/pin/rotate', {method:'POST'}); toast('PIN обновлён', 'ok'); renderSettingsModal(); }
    catch (e) { toast(e.message, 'err'); }
  };
}
$('btnSettings').onclick = async () => {
  $('settingsModal').classList.remove('hidden');
  $('settingsBody').textContent = 'Проверяю ComfyUI…';
  await renderSettingsModal();
};

let selectedRunDir = null;
let selectedRunFrames = 97;
let loopPreviewTimer = null;
let loopPreviewActive = false;

function stopLoopPreview() {
  loopPreviewActive = false;
  if (loopPreviewTimer) { clearInterval(loopPreviewTimer); loopPreviewTimer = null; }
  const wrap = $('seamLiveWrap');
  if (wrap) wrap.classList.add('hidden');
  const btn = $('loopPreviewBtn');
  if (btn) btn.innerHTML = `${ico('play', 14)} Предпросмотр цикла`;
}
if ($('loopCloseBtn')) $('loopCloseBtn').onclick = () => {
  stopLoopPreview();
  $('loopPanel').classList.add('hidden');
  selected = null;
};
function frameFileUrl(dir, idx1Based) {
  const f = Math.max(1, Math.min(selectedRunFrames, Math.round(idx1Based)));
  return fileUrl(dir + '/frame_' + String(f).padStart(5, '0') + '_.png');
}
function updateSeamLiveImages() {
  if (!selectedRunDir) return;
  const s = Math.max(0, Math.min(selectedRunFrames - 1, +$('expStart').value || 0));
  const e = Math.max(s + 1, Math.min(selectedRunFrames, +$('expEnd').value || selectedRunFrames));
  $('seamA').src = frameFileUrl(selectedRunDir, s + 1);
  $('seamB').src = frameFileUrl(selectedRunDir, Math.min(selectedRunFrames, e + 1 > selectedRunFrames ? e : e + 1));
}
$('expStart').addEventListener('input', updateSeamLiveImages);
$('expEnd').addEventListener('input', updateSeamLiveImages);

function applyLoopBackdrop(cls) {
  loopBackdrop = cls || 'bg-check';
  const all = ['bg-check', 'bg-dark', 'bg-light', 'bg-game'];
  ['seamLiveCanvas', 'expPreview', 'expAtlas'].forEach(id => {
    const el = $(id);
    if (!el) return;
    all.forEach(c => el.classList.remove(c));
    el.classList.add(loopBackdrop);
  });
  document.querySelectorAll('#loopBackdropBar [data-bd]').forEach(b =>
    b.classList.toggle('active', b.dataset.bd === loopBackdrop));
}
document.querySelectorAll('#loopBackdropBar [data-bd]').forEach(b => b.onclick = () => applyLoopBackdrop(b.dataset.bd));

function chromaKeyImageData(imgData, bg, tol) {
  const d = imgData.data;
  const hi = Math.max(tol + 0.01, tol * 3.125);
  const inv = 1 / (hi - tol);
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i] / 255, g = d[i + 1] / 255, b = d[i + 2] / 255;
    let exc;
    if (bg === 'blue') exc = b - Math.max(r, g);
    else if (bg === 'magenta') exc = Math.min(r, b) - g;
    else exc = g - Math.max(r, b);
    if (exc <= tol) continue;
    const matte = exc >= hi ? 1 : (exc - tol) * inv;
    const alpha = Math.max(0, Math.min(1, 1 - matte));
    d[i + 3] = Math.round(alpha * 255);
    if (alpha > 0 && matte > 0.05) {
      // легкое гашение цветного ореола (despill)
      if (bg === 'blue') d[i + 2] = Math.min(d[i + 2], Math.max(d[i], d[i + 1]));
      else if (bg === 'magenta') { const m = Math.max(d[i + 1], Math.min(d[i], d[i + 2]) * 0.5); d[i] = Math.min(d[i], m); d[i + 2] = Math.min(d[i + 2], m); }
      else d[i + 1] = Math.min(d[i + 1], Math.max(d[i], d[i + 2]));
    }
  }
  return imgData;
}

$('loopPreviewBtn').onclick = () => {
  if (loopPreviewActive) { stopLoopPreview(); return; }
  if (!selectedRunDir) return;
  const s = Math.max(0, +$('expStart').value || 0);
  const e = Math.max(s + 1, Math.min(selectedRunFrames, +$('expEnd').value || selectedRunFrames));
  const stride = Math.max(1, +$('expStride').value || 2);
  const urls = [];
  for (let i = s; i < e; i += stride) urls.push(frameFileUrl(selectedRunDir, i + 1));
  if (!urls.length) return;
  loopPreviewActive = true;
  $('seamLiveWrap').classList.remove('hidden');
  applyLoopBackdrop(loopBackdrop);
  $('loopPreviewBtn').innerHTML = `${ico('square', 14)} Стоп превью`;
  const canvas = $('seamLiveCanvas');
  const ctx = canvas.getContext('2d', {willReadFrequently: true});
  const imgs = urls.map(u => { const im = new Image(); im.crossOrigin = 'anonymous'; im.src = u; return im; });
  let cur = 0;
  const fps = Math.max(2, 24 / stride);
  $('seamLiveLabel').textContent = `живой цикл (${urls.length} кадр. · ${fps.toFixed(0)} fps)`;
  const draw = () => {
    const im = imgs[cur % imgs.length];
    if (im && im.complete && im.naturalWidth) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const scale = Math.min(canvas.width / im.naturalWidth, canvas.height / im.naturalHeight);
      const w = im.naturalWidth * scale, h = im.naturalHeight * scale;
      const ox = (canvas.width - w) / 2, oy = (canvas.height - h) / 2;
      ctx.drawImage(im, ox, oy, w, h);
      if ($('seamKeyChk') && $('seamKeyChk').checked) {
        try {
          const tol = +$('expTol').value || 0.08;
          const id = ctx.getImageData(0, 0, canvas.width, canvas.height);
          ctx.putImageData(chromaKeyImageData(id, selectedBg || 'green', tol), 0, 0);
        } catch (err) {}
      }
    }
    cur++;
  };
  draw();
  loopPreviewTimer = setInterval(draw, Math.round(1000 / fps));
};

async function selectRun(run, presetHint) {
  stopLoopPreview();
  selected = run;
  selectedBg = lastRuns.find(r => r.name === run)?.bg || 'green';
  $('loopPanel').classList.remove('hidden');
  $('loopRunName').textContent = run;
  $('expResult').classList.add('hidden');
  $('expStatus').textContent = '';
  $('loopPanel').scrollIntoView({ behavior: 'smooth', block: 'start' });
  const frames = lastRuns.find(r => r.name === run)?.frames ?? 97;
  const runDir = lastRuns.find(r => r.name === run)?.dir || ('outputs/' + run);
  selectedRunDir = runDir;
  selectedRunFrames = frames;
  $('expStart').max = String(Math.max(frames - 1, 0));
  $('expEnd').max = String(frames);
  const isLooped = lastRuns.find(r => r.name === run)?.loop;
  const oneShot = presetHint ? oneshotIds.has(presetHint)
    : new RegExp('-(' + [...oneshotIds].join('|') + ')-').test(run);
  if (isLooped && !oneShot) {
    $('seamALabel').textContent = 'первый кадр';
    $('seamBLabel').textContent = 'последний кадр (должен совпадать)';
    $('seamA').src = fileUrl(runDir + '/frame_00001_.png');
    $('seamB').src = fileUrl(runDir + '/frame_' + String(frames).padStart(5, '0') + '_.png');
    setRange('expStart', 0); setRange('expEnd', frames);
    $('expName').value = run.replace(/-\\d+$/, '') + '-loop';
    $('loopSuggest').innerHTML = `${ico('repeat', 13)} Видео сгенерировано с привязкой последнего кадра к первому. ` +
      'Сравните пару: если позы совпадают достаточно — экспортируйте весь диапазон. ' +
      '<span class="spin"></span>Ищу и внутренний цикл…';
    try {
      const s = await api('/api/loop?run=' + encodeURIComponent(run), {busyLabel:'Ищем цикл…'});
      $('loopSuggest').innerHTML = `${ico('repeat', 13)} Видео сгенерировано с привязкой последнего кадра к первому. ` +
        `Сравните пару: если позы совпадают достаточно — весь диапазон (поля уже заполнены). ` +
        `Если шов заметен — точнее внутренний цикл: период ${s.period}, с кадра ${s.start + 1} (шов ${s.seam.toFixed(1)}).`;
    } catch (e) { /* suggestion optional here */ }
    return;
  }
  if (oneShot) {
    $('loopSuggest').innerHTML = 'Одноразовая анимация (без цикла): обычно экспортируют весь диапазон, лишние кадры в конце обрезайте по факту. Показаны первый и последний кадры — для контроля.';
    $('seamALabel').textContent = 'первый кадр';
    $('seamBLabel').textContent = 'последний кадр';
    $('seamA').src = fileUrl(runDir + '/frame_00001_.png');
    $('seamB').src = fileUrl(runDir + '/frame_' + String(frames).padStart(5, '0') + '_.png');
    setRange('expStart', 0); setRange('expEnd', frames);
    $('expName').value = run.replace(/-\\d+$/, '') + '-loop';
    return;
  }
  $('loopSuggest').innerHTML = '<span class="spin"></span>Ищу период цикла…';
  try {
    const s = await api('/api/loop?run=' + encodeURIComponent(run), {busyLabel:'Ищем цикл…'});
    $('loopSuggest').innerHTML =
      `Предложение: период <b>${s.period}</b> кадров (${(s.period / 24).toFixed(2)} с), ` +
      `шов ${s.seam.toFixed(1)} — кадры ${s.start + 1} и ${s.start + s.period + 1}. ` +
      `Сравните картинки: позы должны совпадать. Альтернативы: ` +
      s.runners.map(r => `период ${r.period} с кадра ${r.start + 1} (${r.seam})`).join(', ');
    $('seamALabel').textContent = 'первый кадр цикла';
    $('seamBLabel').textContent = 'кадр сразу после цикла (должен совпадать)';
    $('seamA').src = fileUrl(s.seam_a);
    $('seamB').src = fileUrl(s.seam_b);
    setRange('expStart', s.start); setRange('expEnd', s.start + s.period);
    $('expName').value = run.replace(/-\\d+$/, '') + '-loop';
  } catch (e) {
    $('loopSuggest').innerHTML = `<span class="err">${esc(e.message)}</span>`;
  }
}

$('expGo').onclick = async () => {
  if (!selected) return;
  $('expGo').disabled = true;
  $('expStatus').innerHTML = '<span class="spin"></span>Экспорт…';
  try {
    const res = await api('/api/export', { method:'POST', busyLabel:'Экспортируем кадры…', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ run: selected, start: +$('expStart').value, end: +$('expEnd').value,
                             stride: +$('expStride').value, name: $('expName').value,
                             chroma_tol: +$('expTol').value || 0.08,
                             trim: $('expTrim').checked,
                             cell_size: +$('expCellSize').value || 0,
                             atlas_format: $('expFormat').value || 'standard',
                             bg: selectedBg || 'green' }) });
    $('expStatus').innerHTML = `<span style="color:#86efac">${ico('check', 13)} Готово: ${res.frames} кадров, ${res.fps} fps</span>`;
    $('expLoopVideo').src = fileUrl(res.loopmp4);
    $('expPreview').src = fileUrl(res.preview);
    $('expAtlas').src = fileUrl(res.atlas);
    $('expPath').textContent = res.dir;
    $('expOpen').onclick = () => openFolder(res.dir);
    $('expResult').classList.remove('hidden');
    toast('Спрайт-лист экспортирован (' + res.frames + ' кадров)', 'ok');
  } catch (e) {
    $('expStatus').innerHTML = `<span class="err">${esc(e.message)}</span>`;
    toast(e.message, 'err');
  }
  $('expGo').disabled = false;
};

let setupTimer = null;
let setupSelectedModel = 'hunyuan';
function setupModelsReady(r) {
  return !!(r && (r.any_model_ok || r.all_models_ok || r.setup_skipped_models));
}
async function checkSetup() {
  let r;
  try { r = await api('/api/readiness', {quiet:true}); } catch (e) { return; }
  if (r.comfy_starting) return;  // ComfyUI поднимается автоматически — окно настройки не нужно
  const allOk = setupModelsReady(r) && r.comfy_dir && r.server_up && r.deps && r.kitchen && r.custom_node;
  if (!allOk) {
    $('setupModal').classList.remove('hidden');
    if (!setupTimer) { renderSetup(r, null); setupTimer = setInterval(setupTick, 1000); }
  }
}
async function setupTick() {
  if ($('setupModal').classList.contains('hidden')) { clearInterval(setupTimer); setupTimer = null; return; }
  const st = await api('/api/setup/status', {quiet:true}).catch(() => null);
  const r = await api('/api/readiness', {quiet:true}).catch(() => null);
  if (r && st) renderSetup(r, st);
  const allOk = r && setupModelsReady(r) && r.comfy_dir && r.server_up && r.deps && r.kitchen && r.custom_node;
  if (allOk && st && !st.running && !st.error) {
    $('setupModal').classList.add('hidden');
    clearInterval(setupTimer); setupTimer = null;
    loadModels(true);
    loadRuns(true);
  }
}
function fmtSetupBytes(value) {
  if (!value) return '';
  const units = ['Б', 'КБ', 'МБ', 'ГБ'];
  let n = Number(value), unit = 0;
  while (n >= 1000 && unit < units.length - 1) { n /= 1000; unit++; }
  return `${n >= 100 || unit === 0 ? Math.round(n) : n.toFixed(1)} ${units[unit]}`;
}
function setupFriendlyName(item) {
  const models = {
    'hunyuanvideo1.5_480p_i2v_step_distilled_fp8_scaled.safetensors': 'Модель движения HunyuanVideo 1.5',
    'qwen_2.5_vl_7b_fp8_scaled.safetensors': 'Текстовый энкодер Qwen 2.5 VL',
    'byt5_small_glyphxl_fp16.safetensors': 'Текстовый энкодер ByT5',
    'sigclip_vision_patch14_384.safetensors': 'CLIP Vision',
    'hunyuanvideo15_vae_fp16.safetensors': 'VAE HunyuanVideo 1.5',
  };
  return models[item.file] || item.name || item.file || 'Компонент';
}
function renderSetupDownloads(st) {
  const downloads = Object.values((st && st.downloads) || {});
  if (!downloads.length && !(st && st.running)) return '';
  const rank = {downloading:0, verifying:1, queued:2, error:3, done:4};
  downloads.sort((a, b) => (rank[a.status] ?? 2) - (rank[b.status] ?? 2));
  const unfinished = downloads.filter(item => item.status !== 'done');
  const completed = downloads.filter(item => item.status === 'done');
  const visible = unfinished.concat(completed.slice(-3).reverse());
  const known = downloads.filter(item => Number(item.total) > 0);
  const total = known.reduce((sum, item) => sum + Number(item.total || 0), 0);
  const current = known.reduce((sum, item) => sum + Math.min(Number(item.current || 0), Number(item.total || 0)), 0);
  const overall = total ? Math.max(0, Math.min(100, Math.round(current / total * 100))) : null;
  const summary = overall === null
    ? `${completed.length} готово · ${unfinished.length} в работе`
    : (current > 0 ? `${overall}% · ${fmtSetupBytes(current)} из ${fmtSetupBytes(total)}` : `Загрузка… · ${fmtSetupBytes(total)}`);
  const items = visible.map(item => {
    const hasTotal = Number(item.total) > 0;
    const pct = hasTotal ? Math.max(0, Math.min(100, Number(item.percent || 0))) : null;
    const active = item.status === 'downloading' || item.status === 'verifying';
    const isIndet = active && (pct === null || (item.status === 'downloading' && Number(item.current || 0) === 0));
    const labels = {queued:'В очереди', downloading:isIndet ? (hasTotal ? `Загрузка… · ${fmtSetupBytes(item.total)}` : 'Загрузка…') : `${Math.round(pct)}%`,
      verifying:'Проверка SHA-256', done:'Готово', error:'Ошибка'};
    const icon = item.status === 'done' ? ico('check', 12) : item.status === 'error' ? ico('alert-triangle', 12) : active ? ico('download', 12) : '·';
    const amount = item.status === 'downloading' && !isIndet && pct !== null
      ? `${fmtSetupBytes(item.current)} из ${fmtSetupBytes(item.total)}` : labels[item.status] || '';
    const fillW = item.status === 'queued' ? 0 : (isIndet ? 38 : (pct === null ? 0 : pct));
    return `<div class="setup-item ${active ? 'active' : ''} ${item.status || 'queued'} ${isIndet ? 'indeterminate' : ''}">
      <div class="setup-item-top"><span class="setup-item-icon">${icon}</span>
        <span class="setup-item-name">${esc(setupFriendlyName(item))}</span>
        <span class="setup-item-state">${esc(amount)}</span></div>
      <div class="setup-item-track"><span class="setup-item-fill" style="width:${fillW}%"></span></div>
      ${item.file && item.file !== item.name ? `<div class="setup-item-file">${esc(item.file)}</div>` : ''}
    </div>`;
  }).join('');
  const hidden = Math.max(0, completed.length - Math.min(completed.length, 3));
  const overallIndet = (overall === null || (overall === 0 && current === 0)) && st && st.running;
  return `<div class="setup-progress">
    <div class="setup-progress-head"><span class="setup-progress-title">Загрузка компонентов</span>
      <span class="setup-progress-summary">${summary}</span></div>
    <div class="setup-overall ${overallIndet ? 'indeterminate' : ''}"><span style="width:${overallIndet ? 38 : (overall || 0)}%"></span></div>
    <div class="setup-items">${items}${hidden ? `<div class="note">Ещё ${hidden} уже загружено</div>` : ''}</div>
  </div>`;
}
function renderSetup(r, st) {
  const chipOk = `<span class="chip">${ico('check', 12)}</span>`;
  const chipNo = `<span class="chip one">${ico('x', 12)}</span>`;
  const chipRun = '<span class="chip one"><span class="spin"></span></span>';
  const stStep = id => st && st.steps[id];
  const rowState = (id, ok) => stStep(id) === 'run' ? chipRun : (stStep(id) === 'ok' || ok) ? chipOk : chipNo;
  const catalog = r.catalog || [];
  const installedCount = (r.installed_models || []).length;
  const modelsOk = setupModelsReady(r);
  const modelsCell = installedCount ? `<span class="chip">${ico('check', 12)} установлено: ${installedCount}</span>`
    : (st && st.steps.models === 'run') ? chipRun
    : r.setup_skipped_models ? '<span class="chip">выбрано «позже»</span>'
    : '<span class="chip one">выберите модель ниже</span>';
  const depsRunning = stStep('torch') === 'run' || stStep('deps') === 'run';
  const depsState = depsRunning ? chipRun : ((r.deps && r.kitchen) ? chipOk : chipNo);
  const comfyStarting = r.comfy_starting && !r.server_up;
  const rows = [
    ['Python-окружение (.venv)', chipOk],
    ['Git', r.git ? chipOk : '<span class="chip one">не найден — установите с git-scm.com</span>'],
    ['ComfyUI (runtime/)', rowState('clone', r.comfy_dir)],
    ['Зависимости Python (PyTorch и др.)', depsState],
    ['Узел зацикливания', r.custom_node ? chipOk : chipNo],
    ['Модель генерации', modelsCell],
    ['Сервер ComfyUI', comfyStarting ? chipRun + ' запускаем…' : rowState('server', r.server_up)],
  ].map(x => `<tr><td style="padding:5px 0">${x[0]}</td><td style="text-align:right">${x[1]}</td></tr>`).join('');
  let body = `<table style="width:100%;border-collapse:collapse;font-size:13.5px">${rows}</table>`;

  if (!modelsOk && !(st && st.running)) {
    const opts = catalog.map(m => {
      const sz = m.total_bytes ? ' · ~' + fmtGb(m.total_bytes) : '';
      const sel = setupSelectedModel === m.id;
      return `<label class="setup-mopt${sel ? ' sel' : ''}">
        <input type="radio" name="setupModel" value="${esc(m.id)}" ${sel ? 'checked' : ''}>
        <div class="sm-info">
          <div><b>${modelIco(m, 14)} ${esc(m.name)}</b>${sz}</div>
          <div class="sm-desc">${esc(m.description || '')}</div>
        </div>
      </label>`;
    }).join('');
    const skipSel = setupSelectedModel === 'skip';
    body += `<div style="margin-top:10px;font-size:12.5px;color:var(--muted)">Выберите модель для установки (потом можно скачать любую другую или добавить по ссылке Hugging Face):</div>
      <div class="setup-models">
        ${opts}
        <label class="setup-mopt${skipSel ? ' sel' : ''}">
          <input type="radio" name="setupModel" value="skip" ${skipSel ? 'checked' : ''}>
          <div class="sm-info">
            <div><b>${ico('fast-forward', 14)} Выбрать модель позже (или вставить ссылку Hugging Face)</b></div>
            <div class="sm-desc">Установит только ComfyUI и зависимости, затем вы сможете добавить любую модель в «Модели»</div>
          </div>
        </label>
      </div>`;
  }

  body += renderSetupDownloads(st);
  const allOk = modelsOk && r.comfy_dir && r.server_up && r.deps && r.kitchen && r.custom_node;
  if (!allOk && comfyStarting) {
    body += `<div class="mrow"><span class="note">Запускаем ComfyUI (до минуты) — окно закроется само, ничего доустанавливать не нужно.</span></div>`;
  } else if (!allOk) {
    body += `<div class="mrow"><span class="note">${st && st.step ? esc(st.step) : 'Недостающее установится автоматически; можно закрыть и настроить позже в «Настройках».'}</span>
      <div style="display:flex;gap:8px;align-items:center;flex-shrink:0">
        ${!(st && st.running) ? '<button type="button" class="btn-ghost" id="setupLater" style="padding:8px 12px;white-space:nowrap">Позже</button>' : ''}
        ${!(st && st.running) ? `<button type="button" class="btn-ghost btn-ic" id="setupOpenHf" style="padding:8px 12px;white-space:nowrap">${ico('globe', 14)} Ссылка HF…</button>` : ''}
        <button class="btn-primary" id="setupRun" style="white-space:nowrap" ${st && st.running ? 'disabled' : ''}>${st && st.running ? 'Установка…' : (st && st.error ? 'Повторить' : 'Установить')}</button>
      </div></div>`;
  }
  if (st && st.running) body += `<details class="setup-log"><summary>Технический журнал</summary><pre>${esc((st.lines || []).slice(-14).join('\\n'))}</pre></details>`;
  if (st && st.error) body += `<div class="qstat"><span class="err" style="white-space:pre-wrap">${esc(st.error)}</span></div>`;
  $('setupBody').innerHTML = body;
  $('setupBody').querySelectorAll('input[name="setupModel"]').forEach(inp => inp.onchange = () => {
    setupSelectedModel = inp.value;
    $('setupBody').querySelectorAll('.setup-mopt').forEach(el =>
      el.classList.toggle('sel', el.querySelector('input').value === setupSelectedModel));
  });
  const laterBtn = document.getElementById('setupLater');
  if (laterBtn) laterBtn.onclick = () => closeModalEl($('setupModal'));
  const hfBtn = document.getElementById('setupOpenHf');
  if (hfBtn) hfBtn.onclick = () => openModelsModal('hf');
  const btn = document.getElementById('setupRun');
  if (btn) btn.onclick = async () => {
    btn.disabled = true; btn.textContent = 'Установка…';
    if (setupSelectedModel && setupSelectedModel !== 'skip') {
      engine = setupSelectedModel;
      localStorage.setItem('engine', engine);
    }
    try {
      await api('/api/setup/run', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({model_id: setupSelectedModel})});
    } catch (e) { toast(e.message, 'err'); btn.disabled = false; }
  };
}
// — Очистка места и Корзина (7 дней с восстановлением) —
let storageTab = 'clean';
async function refreshTrashBadge() {
  try {
    const r = await api('/api/trash', {quiet: true});
    const badge = $('trashBadge');
    if (badge) {
      badge.textContent = r.count || 0;
      badge.classList.toggle('hidden', !r.count);
    }
    const tabCnt = $('sTrashTabCnt');
    if (tabCnt) tabCnt.textContent = r.count ? `(${r.count})` : '';
    return r;
  } catch (e) { return null; }
}
function switchStorageTab(tabName) {
  storageTab = tabName;
  const isTrash = tabName === 'trash';
  $('sTabClean').classList.toggle('active', !isTrash);
  $('sTabTrash').classList.toggle('active', isTrash);
  $('sPaneClean').classList.toggle('hidden', isTrash);
  $('sPaneTrash').classList.toggle('hidden', !isTrash);
  if (isTrash) loadTrashTab(); else loadStorageTab();
}
async function loadStorageTab() {
  const pane = $('sPaneClean');
  pane.innerHTML = '<div class="note"><span class="spin"></span>Подсчитываем размер файлов…</div>';
  try {
    const scopeProj = viewAllChats ? '' : (curProject || '');
    const st = await api('/api/storage-stats', {quiet: true});
    const stProj = scopeProj ? await api('/api/storage-stats?project=' + encodeURIComponent(scopeProj), {quiet: true}) : null;
    const fmtSize = b => b ? fmtGb(b) : '0 МБ';
    pane.innerHTML = `
      <div class="stor-grid">
        <div class="stor-card"><div class="sl">Все видео</div><div class="sv">${fmtSize(st.total_bytes)}</div><div class="sd">${st.total_count} шт.</div></div>
        <div class="stor-card"><div class="sl">Черновики</div><div class="sv" style="color:#fcd34d">${fmtSize(st.drafts_bytes)}</div><div class="sd">${st.drafts_count} шт.</div></div>
        <div class="stor-card"><div class="sl">Избранное</div><div class="sv" style="color:#86efac">${fmtSize(st.fav_bytes)}</div><div class="sd">${st.fav_count} шт.</div></div>
        <div class="stor-card"><div class="sl">В корзине</div><div class="sv">${fmtSize(st.trash_bytes)}</div><div class="sd">${st.trash_count} шт.</div></div>
        <div class="stor-card"><div class="sl">Свободно</div><div class="sv">${fmtSize(st.disk_free_bytes)}</div><div class="sd">на диске</div></div>
      </div>
      <div class="note" style="margin-bottom:10px">Черновики — это видео, которые вы не отметили сердечком. При очистке они переместятся в Корзину (хранятся 7 дней, можно вернуть).</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        ${stProj && stProj.drafts_count ? `<button type="button" class="btn-ghost btn-ic" id="btnCleanProjDrafts">${ico('trash', 14)} Черновики этого проекта (${stProj.drafts_count} · ${fmtSize(stProj.drafts_bytes)})</button>` : ''}
        <button type="button" class="btn-primary btn-ic" id="btnCleanAllDrafts" ${st.drafts_count ? '' : 'disabled'}>${ico('trash', 14)} Убрать все черновики в корзину (${st.drafts_count} · ${fmtSize(st.drafts_bytes)})</button>
        ${st.trash_count ? `<button type="button" class="btn-cancel btn-ic" id="btnCleanEmptyTrash">${ico('x', 14)} Очистить корзину (${fmtSize(st.trash_bytes)})</button>` : ''}
      </div>`;
    const runClean = async projId => {
      const label = projId ? 'черновики этого проекта' : 'все черновики';
      if (!confirm('Переместить ' + label + ' в корзину? Избранные видео останутся нетронутыми.')) return;
      try {
        const res = await api('/api/cleanup-drafts', {
          method: 'POST', busyLabel: 'Перемещаем черновики в корзину…',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({project: projId || ''}),
        });
        toast(`В корзину отправлено: ${res.deleted_count} шт. (освободится ~${fmtSize(res.freed_bytes)})`, 'ok');
        loadRuns(); refreshTrashBadge(); loadStorageTab();
      } catch (e) { toast(e.message, 'err'); }
    };
    const bProj = $('btnCleanProjDrafts');
    if (bProj) bProj.onclick = () => runClean(scopeProj);
    const bAll = $('btnCleanAllDrafts');
    if (bAll) bAll.onclick = () => runClean('');
    const bEmp = $('btnCleanEmptyTrash');
    if (bEmp) bEmp.onclick = async () => {
      if (!confirm('Очистить всю корзину безвозвратно? Место на диске освободится сразу.')) return;
      try {
        const res = await api('/api/trash/empty', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({all: true})});
        toast(`Корзина очищена: освобождено ${fmtSize(res.freed_bytes)}`, 'ok');
        refreshTrashBadge(); loadStorageTab();
      } catch (e) { toast(e.message, 'err'); }
    };
  } catch (e) { pane.innerHTML = `<div class="err">${esc(e.message)}</div>`; }
}
async function loadTrashTab() {
  const pane = $('sPaneTrash');
  pane.innerHTML = '<div class="note"><span class="spin"></span>Загружаем корзину…</div>';
  const r = await refreshTrashBadge();
  if (!r) { pane.innerHTML = '<div class="err">Не удалось загрузить корзину</div>'; return; }
  const items = r.items || [];
  if (!items.length) {
    pane.innerHTML = '<div class="empty">Корзина пуста. Удалённые видео хранятся здесь 7 дней, чтобы ничего не пропало случайно.</div>';
    return;
  }
  pane.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:8px;flex-wrap:wrap">
      <span class="note">Удалённые видео автоматически очищаются через ${r.retention_days || 7} дн. Всего в корзине: <b>${fmtGb(r.total_bytes)}</b></span>
      <button type="button" class="btn-cancel btn-ic" id="btnTrashEmptyAll" style="padding:5px 10px;font-size:12px">${ico('trash', 13)} Очистить всё навсегда</button>
    </div>
    ${items.map(it => `
      <div class="trash-row">
        ${it.thumb ? `<img src="${fileUrl(it.thumb)}" loading="lazy" alt="">` : '<div style="width:44px;height:44px;border-radius:6px;background:var(--panel)"></div>'}
        <div class="tm">
          <div class="tn" title="${esc(it.name)}">${esc(it.name)}</div>
          <div class="ts">Удалено ${esc(it.deleted_at)} · ${fmtGb(it.size_bytes)} · осталось ${it.expires_in_days} дн.</div>
        </div>
        <button type="button" class="btn-ghost btn-ic" data-trestore="${esc(it.id)}" style="padding:5px 9px;font-size:12px">${ico('undo', 13)} Вернуть</button>
        <button type="button" class="btn-cancel btn-ic" data-tdel="${esc(it.id)}" style="padding:5px 8px;font-size:12px" title="Удалить навсегда">${ico('x', 13)}</button>
      </div>`).join('')}`;
  const emp = $('btnTrashEmptyAll');
  if (emp) emp.onclick = async () => {
    if (!confirm('Удалить все файлы в корзине безвозвратно?')) return;
    try {
      const res = await api('/api/trash/empty', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({all: true})});
      toast(`Корзина очищена (освобождено ${fmtGb(res.freed_bytes)})`, 'ok');
      loadTrashTab();
    } catch (e) { toast(e.message, 'err'); }
  };
  pane.querySelectorAll('[data-trestore]').forEach(b => b.onclick = async () => {
    b.disabled = true;
    try {
      await api('/api/trash/restore', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({id: b.dataset.trestore})});
      toast('Видео восстановлено', 'ok');
      loadRuns(); loadTrashTab();
    } catch (e) { toast(e.message, 'err'); b.disabled = false; }
  });
  pane.querySelectorAll('[data-tdel]').forEach(b => b.onclick = async () => {
    if (!confirm('Удалить это видео навсегда?')) return;
    try {
      await api('/api/trash/empty', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({id: b.dataset.tdel})});
      toast('Удалено навсегда', 'info');
      loadTrashTab();
    } catch (e) { toast(e.message, 'err'); }
  });
}
if ($('btnStorage')) $('btnStorage').onclick = () => { $('storageModal').classList.remove('hidden'); switchStorageTab('clean'); };
if ($('sTabClean')) $('sTabClean').onclick = () => switchStorageTab('clean');
if ($('sTabTrash')) $('sTabTrash').onclick = () => switchStorageTab('trash');

async function initServerBadge() {
  const renderBadge = r => {
    if (!r) return;
    REMOTE = r.remote_client;
    const b = $('srvBadge');
    b.classList.remove('hidden');
    const gpu = r.gpu ? String(r.gpu).replace(/^cuda:\\d+ /, '').replace('NVIDIA GeForce ', '').split(' : ')[0] : '';
    b.innerHTML = `<span class="dot2${r.comfy ? '' : ' off'}"></span>` +
      `${esc(r.name)}${gpu ? ' · ' + esc(gpu) + ' · ' + r.vram_total_gb + ' GB' : ''}`;
    b.style.cursor = 'pointer';
    b.title = (r.comfy ? 'ComfyUI готов' : 'ComfyUI не запущен — нажмите, чтобы запустить или установить') + (r.models_ok ? ' · модели на месте' : ' · модели не найдены');
    b.onclick = () => $('btnSettings').click();
    renderModelNote();
  };
  if (serverInfo) renderBadge(serverInfo);
  try {
    let r = await fetchJsonQuick('/api/server-info', 3500);
    if (!r && BASE && (location.hostname === '127.0.0.1' || location.hostname === 'localhost')) {
      BASE = '';
      localStorage.setItem('srvBase', '');
      r = await fetchJsonQuick('/api/server-info', 3500);
    }
    if (!r) return;
    serverInfo = r;
    try { sessionStorage.setItem('cacheServerInfo', JSON.stringify(r)); } catch (e) {}
    renderBadge(r);
  } catch (e) {}
}
function initModeChooser() {
  const forceChoose = localStorage.getItem('srvChoose') === '1';
  if (forceChoose) localStorage.removeItem('srvChoose');
  const isLocalHost = location.hostname === '127.0.0.1' || location.hostname === 'localhost';
  if (!forceChoose && localStorage.getItem('srvBase') === null && isLocalHost) {
    localStorage.setItem('srvBase', '');
    return Promise.resolve();
  }
  if (!forceChoose && localStorage.getItem('srvBase') !== null) return Promise.resolve();
  $('modeModal').classList.remove('hidden');
  $('modeHost').value = isLocalHost ? '' : location.hostname;
  return new Promise(resolve => {
    $('modeLocal').onclick = async () => {
      const si = await fetch('/api/server-info').then(r => r.ok ? r.json() : null).catch(() => null);
      const go = () => {
        localStorage.setItem('srvBase', '');
        $('modeModal').classList.add('hidden');
        location.reload();
      };
      if (!(si && si.pin && si.pin_value)) { go(); return; }
      let box = document.getElementById('modeLocalPin');
      if (!box) {
        box = document.createElement('div');
        box.id = 'modeLocalPin';
        box.style.cssText = 'margin-top:10px;padding:12px;border:1px solid var(--border);border-radius:12px;background:var(--panel)';
        box.innerHTML = '<div class="note" style="margin-bottom:4px">PIN для подключения с других устройств (например, с мака):</div>' +
          '<div style="font-size:26px;font-weight:700;letter-spacing:4px">' + esc(si.pin_value) + '</div>' +
          `<div class="note" style="margin:6px 0 10px">Запишите его — потом он в ${ico('settings', 12)} Настройках и обновляется кнопкой ${ico('refresh-cw', 12)}.</div>` +
          '<button class="btn-primary" id="modeLocalGo">Понятно, продолжить</button>';
        document.getElementById('modeLocal').appendChild(box);
        document.getElementById('modeLocalGo').onclick = go;
        box.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    };
    $('modeScan').onclick = async () => {
      $('modeScan').disabled = true;
      $('modeScan').innerHTML = '<span class="spin" style="margin:0"></span> Ищем…';
      $('scanResults').innerHTML = '';
      busyShow('Ищем компьютеры в сети…');
      try {
        const r = await fetch(BASE + '/api/scan', {method:'POST'}).then(x => x.ok ? x.json() : null);
        if (!r) throw new Error('HTTP ошибка');
        $('scanResults').innerHTML = (r.servers || []).map(sv =>
          `<button class="scanrow" data-svip="${esc(sv.ip)}">
            <span class="sn">${sv.self ? 'Этот сервер · ' : ''}${esc(sv.name)}</span>
            <span class="si">${esc(sv.ip)}${sv.gpu ? ' · ' + esc(String(sv.gpu).split(' : ')[0].replace('NVIDIA GeForce ', '')) : ''}${sv.pin ? ' · ' + ico('lock', 12) : ''}</span>
          </button>`).join('') ||
          '<div class="note" style="margin-top:6px">Ничего не найдено. Проверьте, что на ПК запущен сервер и открыт порт (open-lan.ps1), или введите IP вручную.</div>';
        $('scanResults').querySelectorAll('[data-svip]').forEach(b => b.onclick = () => {
          $('modeHost').value = b.dataset.svip;
          $('modeConnect').click();
        });
      } catch (e) { $('modeErr').textContent = 'Сканирование не удалось: ' + e.message; }
      busyHide();
      $('modeScan').disabled = false;
      $('modeScan').innerHTML = `${ico('search', 14)} Найти компьютеры в сети`;
    };
    $('modeConnect').onclick = async () => {
      const host = $('modeHost').value.trim().replace(/^https?:\\/\\//, '').replace(/:\\d+$/, '');
      if (!host) { $('modeErr').textContent = 'Введите адрес'; return; }
      $('modeErr').textContent = '';
      const base = 'http://' + host + ':8788';
      try {
        const ctrl = new AbortController();
        setTimeout(() => ctrl.abort(), 4000);
        const resp = await fetch(base + '/api/server-info', {signal: ctrl.signal});
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        localStorage.setItem('srvBase', base);
        localStorage.removeItem('authToken');
        $('modeModal').classList.add('hidden');
        location.reload();
      } catch (e) { $('modeErr').textContent = 'Не удалось подключиться: ' + e.message; }
    };
  });
}
initModeChooser()
  .then(() => initServerBadge())
  .then(async () => {
    const si = serverInfo || await fetchJsonQuick('/api/server-info', 3500);
    if (si && si.pin && !si.pin_ok) {
      await new Promise(res => {
        askPin();
        const t = setInterval(() => {
          if ($('pinModal').classList.contains('hidden')) { clearInterval(t); res(); }
        }, 300);
      });
    }
  })
  .catch(() => {})
  .then(() => { markBooted(); checkSetup(); loadModels(true); loadPresets(); loadInputs(); refreshTrashBadge(); pollJobs(); pollShutdown(); setInterval(() => { if (!document.hidden) renderSd(); }, 1000); setInterval(() => { if (!document.hidden) initServerBadge(); }, 15000); loadTree().then(() => loadRuns()); });
</script>
</body></html>"""

def main():
    app = web.Application()
    app.router.add_get('/', handle_index)
    app.router.add_post('/api/auth', handle_auth)
    app.router.add_get('/api/server-info', handle_server_info)
    app.router.add_post('/api/pin/rotate', handle_pin_rotate)
    app.router.add_post('/api/scan', handle_scan)
    app.router.add_get('/api/run-zip', handle_run_zip)
    app.router.add_get('/api/fav-zip', handle_fav_zip)
    app.router.add_get('/api/readiness', handle_readiness)
    app.router.add_post('/api/setup/run', handle_setup_run)
    app.router.add_get('/api/setup/status', handle_setup_status)
    app.router.add_get('/api/tree', handle_tree)
    app.router.add_post('/api/projects', handle_project_create)
    app.router.add_post('/api/project-delete', handle_project_delete)
    app.router.add_post('/api/project-archive', handle_project_archive)
    app.router.add_post('/api/chat-delete', handle_chat_delete)
    app.router.add_post('/api/chats', handle_chat_create)
    app.router.add_post('/api/rename', handle_rename)
    app.router.add_get('/api/inputs', handle_inputs)
    app.router.add_post('/api/inputs/center', handle_input_center)
    app.router.add_get('/api/presets', handle_presets)
    app.router.add_post('/api/presets/save', handle_presets_save)
    app.router.add_post('/api/presets/delete', handle_presets_delete)
    app.router.add_get('/api/prompts', handle_prompts_get)
    app.router.add_post('/api/prompts/chat', handle_prompts_chat_save)
    app.router.add_post('/api/prompts/library', handle_prompts_library)
    app.router.add_post('/api/upload', handle_upload)
    app.router.add_post('/api/generate', handle_generate)
    app.router.add_get('/api/wan-models', handle_wan_models)
    app.router.add_post('/api/wan-download', handle_wan_download)
    app.router.add_get('/api/models', handle_models_list)
    app.router.add_get('/api/models/hf-search', handle_models_hf_search)
    app.router.add_post('/api/models/install-gguf', handle_models_install_gguf)
    app.router.add_post('/api/models/inspect', handle_models_inspect)
    app.router.add_post('/api/models/add', handle_models_add)
    app.router.add_post('/api/models/download', handle_models_download)
    app.router.add_post('/api/models/cancel', handle_models_cancel)
    app.router.add_post('/api/models/update', handle_models_update)
    app.router.add_post('/api/models/delete', handle_models_delete)
    app.router.add_post('/api/models/hf-token', handle_models_hf_token)
    app.router.add_post('/api/models/accelerate-wan', handle_models_accelerate_wan)
    app.router.add_get('/api/accel-status', handle_accel_status)
    app.router.add_post('/api/accel/config', handle_accel_config)
    app.router.add_post('/api/accel/install-sage', handle_accel_install_sage)
    app.router.add_get('/api/jobs', handle_jobs)
    app.router.add_post('/api/cancel', handle_cancel)
    app.router.add_post('/api/clear', handle_clear)
    app.router.add_get('/api/shutdown', handle_shutdown)
    app.router.add_post('/api/shutdown', handle_shutdown)
    app.router.add_post('/api/run-delete', handle_run_delete)
    app.router.add_post('/api/chat-clear', handle_chat_clear)
    app.router.add_post('/api/run-move', handle_run_move)
    app.router.add_post('/api/run-meta', handle_run_meta)
    app.router.add_post('/api/fav', handle_fav)
    app.router.add_get('/api/trash', handle_trash_list)
    app.router.add_post('/api/trash/restore', handle_trash_restore)
    app.router.add_post('/api/trash/empty', handle_trash_empty)
    app.router.add_get('/api/storage-stats', handle_storage_stats)
    app.router.add_post('/api/cleanup-drafts', handle_cleanup_drafts)
    app.router.add_post('/api/pick-folder', handle_pick_folder)
    app.router.add_get('/api/comfy-status', handle_comfy_status)
    app.router.add_post('/api/comfy/start', handle_comfy_start)
    app.router.add_post('/api/comfy/stop', handle_comfy_stop)
    app.router.add_post('/api/comfy/restart', handle_comfy_restart)
    app.router.add_get('/api/runs', handle_runs)
    app.router.add_get('/api/loop', handle_loop)
    app.router.add_post('/api/export', handle_export)
    app.router.add_post('/api/open', handle_open)
    app.router.add_get('/files', handle_file)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.middlewares.append(cors_middleware)
    app.middlewares.append(auth_middleware)
    print(f'UI: http://127.0.0.1:{PORT}', flush=True)
    print(f'UI: http://127.0.0.1:{PORT} (LAN: http://{socket.gethostbyname(socket.gethostname())}:{PORT})', flush=True)
    print(f'PIN для подключения из сети: {ensure_pin()}', flush=True)
    web.run_app(app, host='0.0.0.0', port=PORT, print=None)

if __name__ == '__main__':
    main()
