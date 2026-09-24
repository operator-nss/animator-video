"""Local web UI: upload a PNG, queue animation presets, cut loops, export atlases.

Run:  .venv/Scripts/python.exe scripts/ui.py   ->  http://127.0.0.1:8788
Requires the ComfyUI server (start-comfyui.ps1) for generation; browsing runs,
loop hints and export work without it.
"""
import asyncio
import json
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
from generate import ROOT, workflow as build_workflow, PRESETS, CHROMA, CHROMA_TEXT, CHROMA_TAIL  # noqa: E402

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
    if not server_pin():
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
    # Wan 2.2: 36/37 — два эксперта UNet, 40/41 — их половины шагов сэмплирования
    '31': 'Загрузка текстового энкодера', '34': 'Загрузка VAE', '35': 'Подготовка латента',
    '40': 'Сэмплирование high-noise', '41': 'Сэмплирование low-noise', '42': 'VAE-декодирование',
    '43': 'Сохранение кадров', '45': 'Кодирование mp4',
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
WAN_DL = {'process': None, 'log': None}  # скачивание Wan-весов по кнопке из интерфейса
SETUP = {'running': False, 'done': False, 'error': None, 'step': None,
         'steps': {}, 'downloads': {}, 'lines': []}

SIZE_UNITS = {'B': 1, 'KB': 1000, 'MB': 1000**2, 'GB': 1000**3,
              'KIB': 1024, 'MIB': 1024**2, 'GIB': 1024**3}

def pip_progress_args():
    """Use pip's machine-readable byte progress when the installed pip supports it."""
    try:
        import pip
        version = tuple(int(part) for part in pip.__version__.split('.')[:2])
        return ['--progress-bar=raw'] if version >= (26, 0) else []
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
            if old.get('total') and old.get('current', 0) >= old['total']:
                old['status'] = 'done'
                old['percent'] = 100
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

async def run_step(step_id, label, args, cwd=None, timeout=7200):
    SETUP['steps'][step_id] = 'run'
    SETUP['step'] = label
    setup_log('▶ ' + label)
    try:
        proc = await asyncio.create_subprocess_exec(
            *args, cwd=cwd,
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

def wan_downloader_running():
    """Видит загрузчик весов, запущенный и интерфейсом, и из терминала (защита от двух параллельных загрузок)."""
    if WAN_DL['process'] is not None and WAN_DL['process'].poll() is None:
        return True
    try:
        out = subprocess.run(
            ['powershell.exe', '-NoProfile', '-Command',
             "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
             "Where-Object {$_.CommandLine -like '*download_models.py*'} | "
             "Select-Object -ExpandProperty ProcessId"],
            capture_output=True, text=True, timeout=15)
        return bool(out.stdout.strip())
    except Exception:
        return False

def wan_dl_tail():
    try:
        return (ROOT/'outputs/wan-download.log').read_text(encoding='utf-8', errors='replace').splitlines()[-3:]
    except Exception:
        return []

def wan_dl_bytes():
    """Сколько байт весов Wan уже на диске: готовые файлы + дочитанные чанки докачки."""
    total = 0
    for folder, name in WAN_MODELS:
        final = ROOT/'runtime/ComfyUI/models'/folder/name
        if final.is_file():
            total += final.stat().st_size
            continue
        parts = ROOT/'runtime/ComfyUI/models'/folder/(name.replace('.safetensors', '.partial.parts'))
        if parts.is_dir():
            total += sum(p.stat().st_size for p in parts.iterdir() if p.is_file())
    return total

WAN_TOTAL_BYTES = 35_600_000_000  # high+low 14B fp8 + umt5 fp8 + vae, приблизительно

async def handle_wan_models(request):
    running = wan_downloader_running()
    lines = wan_dl_tail() if running or wan_missing() else []
    if running and not lines:
        lines = [f'на диске {wan_dl_bytes()/1e9:.1f} из ~35.6 ГБ']
    return web.json_response({'missing': wan_missing(), 'downloading': running, 'lines': lines})

async def handle_wan_download(request):
    if wan_downloader_running():
        return web.json_response({'ok': True, 'already': True})
    if not wan_missing():
        return web.json_response({'ok': True, 'done': True})
    (ROOT/'outputs').mkdir(parents=True, exist_ok=True)
    log = (ROOT/'outputs/wan-download.log').open('wb')
    WAN_DL['log'] = log
    WAN_DL['process'] = subprocess.Popen(
        [sys.executable, 'download_models.py', '--engine', 'wan'],
        cwd=str(Path(__file__).parent), stdout=log, stderr=subprocess.STDOUT)
    asyncio.get_running_loop().call_later(1, _reap_wan_dl)
    return web.json_response({'ok': True})

def _reap_wan_dl():
    if WAN_DL['process'] is not None and WAN_DL['process'].poll() is None:
        asyncio.get_running_loop().call_later(5, _reap_wan_dl)
    elif WAN_DL['log'] is not None:
        WAN_DL['log'].close()
        WAN_DL['log'] = None

def comfy_log_tail():
    try:
        return '\n'.join((ROOT/'outputs/comfyui-server.err.log').read_text(encoding='utf-8', errors='replace').splitlines()[-12:])
    except Exception:
        return ''

async def comfy_is_up(timeout=1.5):
    try:
        async with aiohttp.ClientSession() as session:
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

async def setup_all_task():
    global COMFY_PROCESS
    SETUP.update({'running': True, 'done': False, 'error': None, 'step': None,
                  'steps': {}, 'downloads': {}, 'lines': []})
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
        # 4. models
        missing_models = models_missing()
        if missing_models:
            for name in missing_models:
                setup_download('models', 'models:' + name, name, file_name=name)
            await run_step('models', 'Загрузка моделей (21,5 ГБ)',
                           [sys.executable, 'download_models.py'], cwd=str(Path(__file__).parent), timeout=86400)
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
    try:
        async with aiohttp.ClientSession() as session:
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
        'server_up': server_up, 'downloading': SETUP['running'], 'comfy_starting': COMFY_STARTING,
    })

async def handle_setup_run(request):
    if SETUP['running']:
        return web.json_response({'ok': False, 'reason': 'already running'})
    asyncio.create_task(setup_all_task())
    return web.json_response({'ok': True})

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
    atomic_json(Path(directory)/'.ui-run.json', {
        key: entry.get(key) for key in ('project', 'chat', 'prompt_name', 'fav')
    })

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
            engine = 'wan' if graph.get('35', {}).get('class_type') == 'WanFirstLastFrameToVideo' else 'hunyuan'
            image = graph.get('5', {}).get('inputs', {}).get('image')
            fps = (graph.get('44' if engine == 'wan' else '14', {}).get('inputs', {}) or {}).get('fps')
            info['prompt'] = (graph.get('32' if engine == 'wan' else '7', {}).get('inputs', {}).get('text', '') or '')[:4000]
            end_ref = graph.get('35' if engine == 'wan' else '9', {}).get('inputs', {}).get('end_image')
            if end_ref == ['21', 0]:
                info['loop'] = True
            elif end_ref:
                info['end'] = graph.get('23', {}).get('inputs', {}).get('image')
            for node in graph.values():
                if node.get('class_type') == 'EmptyImage':
                    bg = COLOR_BY_INT.get(node.get('inputs', {}).get('color'), 'green')
                    break
        except Exception:
            pass
    return {'preset': preset, 'seed': seed, 'image': image, 'bg': bg, 'engine': engine,
            **({'fps': int(fps)} if fps else {}), **info}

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
        frame_count = sum(1 for _ in d.glob('frame_*.png'))
        if not frame_count:
            return
        reg = {**run_metadata(d), **(reg or {})}
        mp4 = next(d.glob('*.mp4'), None)
        runs.append({
            'name': d.name,
            'dir': key,
            'outdir': str(d.parent.resolve()),
            'project': reg.get('project'),
            'chat': reg.get('chat'),
            'fav': bool(reg.get('fav')),
            'prompt_name': reg.get('prompt_name') or '',
            'frames': frame_count,
            'mp4': f'{key}\\{mp4.name}' if mp4 else None,
            'reference': f'{key}\\reference_00001_.png',
            'modified': time.strftime('%Y-%m-%d %H:%M', time.localtime(d.stat().st_mtime)),
            **run_info(d),
        })

    for e in entries:
        add(e['dir'], e)
    for d in sorted(OUTPUTS.glob('*'), key=lambda p: p.stat().st_mtime, reverse=True):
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
                    (final_dir/'history.json').write_text(json.dumps(entry, indent=2), encoding='utf-8')
                    registry_add(run_name, final_dir, job.get('project'), job.get('chat'),
                                 prompt_name=job.get('prompt_name') or '')
                    job['mp4'] = f'{final_dir}\\walk_00001_.mp4'
                    # Анализ цикла не должен ронять завершение задачи: у коротких
                    # и одноразовых клипов кандидатов может не быть вовсе
                    try:
                        job['suggestion'] = await asyncio.to_thread(suggest_loop, frame_files(run_name))
                    except Exception:
                        job['suggestion'] = None
                    if job['status'] != 'cancelled':
                        job['status'] = 'done'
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

async def handle_server_info(request):
    token = request.headers.get('X-Auth', '') or request.cookies.get('animator_auth', '')
    info = {'name': socket.gethostname(), 'pin': bool(server_pin()),
            'pin_ok': (not server_pin()) or token == pin_token(),
            'pin_value': server_pin() if is_local(request) else None,
            'remote_client': not is_local(request),
            'comfy': False, 'gpu': None, 'vram_total_gb': None, 'vram_free_gb': None,
            'models_ok': all((ROOT/'runtime/ComfyUI/models'/f/n).is_file() for f, n in MODELS),
            'queue_running': sum(1 for j in JOBS.values() if j['status'] == 'running')}
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f'{COMFY_URL}/system_stats', timeout=aiohttp.ClientTimeout(total=3)) as resp:
                data = await resp.json()
        info['comfy'] = True
        info['comfy_version'] = data.get('system', {}).get('comfyui_version')
        dev = (data.get('devices') or [{}])[0]
        info['gpu'] = dev.get('name')
        info['vram_total_gb'] = round(dev.get('vram_total', 0) / 1024**3, 1)
        info['vram_free_gb'] = round(dev.get('vram_free', 0) / 1024**3, 1)
    except Exception:
        pass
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

async def handle_run_zip(request):
    name = request.query.get('run', '')
    target = run_dir_of(name)
    if target is None:
        raise web.HTTPNotFound(text='Прогон не найден')
    target = Path(target)
    tmp = _zip_tmp_path()
    try:
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(target.rglob('*')):
                if path.is_file():
                    zf.write(path, path.relative_to(target.parent))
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
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zf:
            for target in dirs:
                for path in sorted(target.rglob('*')):
                    if path.is_file():
                        zf.write(path, path.relative_to(target.parent))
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
    """Private /24 subnets of this machine (skip loopback, VPN 198.18/15)."""
    nets = set()
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
        ips = {i[4][0] for i in infos}
    except Exception:
        ips = set()
    ips.discard('127.0.0.1')
    for ip in ips:
        if ip.startswith('198.18.') or ip.startswith('169.254.'):
            continue
        first = int(ip.split('.')[0])
        if first == 10 or (first == 192 and ip.startswith('192.168.')) or \
           (first == 172 and 16 <= int(ip.split('.')[1]) <= 31):
            nets.add(ip.rsplit('.', 1)[0])
    return nets

async def handle_scan(request):
    own = set()
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
        own = {i[4][0] for i in infos} | {'127.0.0.1'}
    except Exception:
        own = {'127.0.0.1'}
    found = []

    async def probe(ip):
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f'http://{ip}:8788/api/server-info',
                                       timeout=aiohttp.ClientTimeout(total=1.2)) as resp:
                    data = await resp.json()
            if data.get('name'):
                found.append({'ip': ip, 'name': data.get('name'), 'gpu': data.get('gpu'),
                              'vram_gb': data.get('vram_total_gb'), 'pin': data.get('pin'),
                              'self': ip in own})
        except Exception:
            pass

    hosts = []
    for net in local_subnets():
        for n in range(1, 255):
            hosts.append(f'{net}.{n}')
    sem = asyncio.Semaphore(48)

    async def guarded(ip):
        async with sem:
            await probe(ip)

    await asyncio.wait_for(asyncio.gather(*(guarded(h) for h in hosts)), timeout=12)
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

async def handle_presets(request):
    return web.json_response([{'id': p, 'oneshot': p in ONE_SHOT} for p in PRESETS])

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
                graph = await asyncio.to_thread(build_workflow, source.name, spec['prompt'], spec['seed'], spec['run_base'],
                                       params['bg'], params['length'], params['fps'], params['loop'],
                                       end_input_name, params['scale'], params['engine'])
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
    preset = body.get('preset', 'walk')
    seed = int(body.get('seed', 19092026))
    bg = body.get('bg', 'green')
    custom_prompt = str(body.get('prompt') or '').strip()
    if custom_prompt and not 10 <= len(custom_prompt) <= 4000:
        raise web.HTTPBadRequest(text='Промпт: от 10 до 4000 символов')
    prompts_raw = body.get('prompts')
    if prompts_raw is not None:
        if not isinstance(prompts_raw, list) or not 1 <= len(prompts_raw) <= 20:
            raise web.HTTPBadRequest(text='Промпты: список из 1–20 штук')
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
    if prompts:
        preset = 'custom'
    elif preset == 'custom':
        raise web.HTTPBadRequest(text='Для «Своего описания» нужен хотя бы один промпт (кнопка «Промпты»)')
    elif preset not in PRESETS:
        raise web.HTTPBadRequest(text=f'Неизвестный пресет {preset}')
    if bg not in CHROMA:
        raise web.HTTPBadRequest(text=f'Неизвестный цвет фона {bg}')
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
    total_tasks = len(sources) * (len(prompts) if prompts else 1) * repeats
    if total_tasks > 500:
        raise web.HTTPBadRequest(text=f'Слишком много задач за один раз: {total_tasks} (максимум 500 — '
                                     f'{len(sources)} изобр. × {(len(prompts) if prompts else 1)} промптов × {repeats})')
    end_name = Path(body.get('end_image') or '').name
    end_source = ROOT/'inputs'/end_name if end_name else None
    if end_source and not end_source.is_file():
        raise web.HTTPBadRequest(text=f'inputs/{end_name} не найден')
    engine = body.get('engine', 'hunyuan')
    if engine not in ('hunyuan', 'wan'):
        raise web.HTTPBadRequest(text=f'Неизвестный движок {engine}')
    if engine == 'wan' and wan_missing():
        missing = ', '.join(wan_missing())
        raise web.HTTPBadRequest(text=f'Веса Wan 2.2 не скачаны ({missing}). '
                                     'Нажмите «Скачать» рядом с выбором движка (~36 ГБ) и дождитесь окончания.')
    # ComfyUI пишет файлы в outputs/{имя}-{seed} — run_name обязан совпадать с этим путём,
    # поэтому никаких суффиксов движка: engine виден в workflow-api.json и в карточке задачи.
    # Задачи = все изображения × все промпты × повторы; seed каждой — base+k (сквозной счётчик),
    # чтобы run_name не пересекались; итог = len(sources) * len(prompts) * repeats видео.
    # Задачи создаём сразу — очередь в UI видна мгновенно, а в ComfyUI их отправляет
    # фоновая submit_jobs_task: запрос не висит, кнопки и прелоадер свободны.
    preset_prompt = None
    if not prompts:
        try:
            preset_prompt = (ROOT/'workflows/prompts'/f'{preset}.txt').read_text(encoding='utf-8')
        except OSError:
            raise web.HTTPBadRequest(text=f'Пресет {preset} не найден')
        preset_prompt = preset_prompt.replace('{chroma}', CHROMA_TEXT[bg])
    specs, job_ids = [], []
    now = time.time()
    k = 0
    batch_id = uuid.uuid4().hex[:12]
    for img_idx, source in enumerate(sources):
        # Same image/preset/seed in two chats must never share output files.
        run_base = f'{source.stem}-{batch_id}-{preset}'
        for p_idx, text in enumerate(prompts or [None]):
            p_name = prompt_names[p_idx] if text else ''
            for r in range(repeats):
                seed_i = seed + k
                k += 1
                run_name = f'{run_base}-{seed_i}'
                job_id = uuid.uuid4().hex[:12]
                specs.append({'job_id': job_id, 'source': str(source), 'run_base': run_base,
                              'run_name': run_name, 'seed': seed_i,
                              'prompt': (text.replace('{chroma}', CHROMA_TEXT[bg]) + ' ' + CHROMA_TAIL[bg]) if text else preset_prompt})
                JOBS[job_id] = {'id': job_id, 'status': 'running', 'node': None, 'error': None, 'progress': None,
                                'run': run_name, 'mp4': None, 'suggestion': None, 'queue_pos': None,
                                'image': source.name, 'seed': seed_i, 'preset': preset, 'outdir': str(outdir),
                                'length': length, 'fps': fps, 'loop': loop, 'end': end_source.name if end_source else None,
                                'scale': scale, 'engine': engine, 'project': project, 'chat': chat,
                                'thumb': f'inputs/{source.name}', 'prompt_id': None,
                                'image_i': img_idx + 1, 'image_n': len(sources),
                                'prompt_i': p_idx + 1 if text else 0, 'prompt_n': len(prompts),
                                'prompt_name': p_name,
                                'repeat_i': r + 1, 'repeat_n': repeats,
                                'started': now, 'finished': None, 'cancelling': False}
                job_ids.append(job_id)
    asyncio.create_task(submit_jobs_task(
        specs, end_source,
        {'bg': bg, 'length': length, 'fps': fps, 'loop': loop, 'scale': scale, 'engine': engine}))
    return web.json_response({'jobs': job_ids, 'count': len(job_ids)})

async def handle_jobs(request):
    jobs = sorted(JOBS.values(), key=lambda j: j['started'], reverse=True)
    return web.json_response(jobs)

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
            async with aiohttp.ClientSession() as session:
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
        async with aiohttp.ClientSession() as session:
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

def delete_runs(names):
    """Delete run directories plus their registry/job entries; runs still generating are skipped."""
    deleted, skipped = [], []
    busy = {j['run'] for j in JOBS.values() if j['status'] == 'running'}
    entries = load_registry()
    for name in dict.fromkeys(names):
        target = run_dir_of(name) if safe_name(name) else None
        if name in busy or target is None:
            skipped.append(name)
            continue
        try:
            shutil.rmtree(target)
        except OSError:
            skipped.append(name)
            continue
        deleted.append(name)
        entries = [e for e in entries if e['name'] != name]
        for key in [k for k, v in JOBS.items() if v.get('run') == name and v['status'] != 'running']:
            del JOBS[key]
    save_registry(entries)
    return deleted, skipped

async def handle_run_delete(request):
    body = await request.json()
    name = str(body.get('run') or '')
    busy = {j['run'] for j in JOBS.values() if j['status'] == 'running'}
    if name in busy:
        raise web.HTTPBadRequest(text='Прогон сейчас генерируется — отмените его или дождитесь окончания')
    if not delete_runs([name])[0]:
        raise web.HTTPNotFound(text='Прогон не найден')
    return web.json_response({'ok': True, 'deleted': [name]})

async def handle_chat_clear(request):
    body = await request.json()
    keep_fav = bool(body.get('keep_fav'))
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
    deleted, skipped = delete_runs(names)
    return web.json_response({'ok': True, 'deleted': deleted, 'skipped': skipped})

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

async def handle_comfy_status(request):
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f'{COMFY_URL}/system_stats', timeout=aiohttp.ClientTimeout(total=3)) as resp:
                data = await resp.json()
        return web.json_response({'ok': True, 'version': data.get('system', {}).get('comfyui_version')})
    except Exception:
        return web.json_response({'ok': False})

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
    try:
        meta = await asyncio.to_thread(export, files, int(body['start']), int(body['end']),
                                       int(body.get('stride', 2)), 24.0, out, body.get('bg', 'green'))
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc))
    return web.json_response({**meta, 'run': run, 'dir': f'outputs/{name}',
                              'preview': f'outputs/{name}/walk-preview.webp',
                              'atlas': f'outputs/{name}/walk-atlas.png',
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
    headers = {'Content-Type': CONTENT_TYPES.get(target.suffix.lower(), 'application/octet-stream')}
    if request.query.get('dl'):
        headers['Content-Disposition'] = f'attachment; filename="{target.name}"'
    return web.FileResponse(target, headers=headers)

async def on_startup(app):
    (ROOT/'inputs').mkdir(parents=True, exist_ok=True)
    asyncio.create_task(shutdown_watcher())
    asyncio.create_task(ensure_comfy())
    await asyncio.sleep(0.5)
    webbrowser.open(f'http://127.0.0.1:{PORT}')

PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PNG → Анимация ходьбы</title>
<style>
:root { color-scheme: dark;
  --bg:#0d1117; --panel:#131a26; --panel2:#182131; --border:#232d3f; --input:#1a2230;
  --accent:#3b82f6; --accent2:#2f6fe0; --danger:#e5484d; --ok:#2f9e6e;
  --text:#f0f4f8; --muted:#8b95a5; --shadow:0 8px 24px rgba(0,0,0,.35); }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text);
  font-family:"Segoe UI",system-ui,sans-serif; font-size:14px; }
.wrap { flex:1; min-width:0; }
.shell { display:flex; gap:18px; width:100%; padding:20px 24px 48px; align-items:flex-start; }
body { font-family: Inter, 'SF Pro Display', 'SF Pro Text', 'Segoe UI', system-ui, sans-serif; }
.side { width:438px; flex:none; display:flex; flex-direction:column; overflow:hidden;
  height:calc(100vh - 28px); position:sticky; top:14px;
  border-radius:23px; border:1px solid #223047; padding:0 20px;
  background:linear-gradient(180deg, #121B29 0%, #0F1622 30%, #0D141F 100%);
  box-shadow:0 18px 50px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.02); }
.side-collapse { width:48px; height:48px; border-radius:14px; border:1px solid #32405A; cursor:pointer;
  display:flex; align-items:center; justify-content:center; color:#F3F6FC;
  background:linear-gradient(180deg, #26344C 0%, #182338 100%); transition:filter 140ms ease, transform 100ms ease; }
.side-collapse:hover { filter:brightness(1.15); }
.side-collapse:active { transform:scale(.97); }
.side-collapse svg { transition:transform 160ms ease; }
.side-tools { display:flex; gap:8px; align-items:center; flex:none; }
.side.collapsed { width:72px; padding:14px 12px; }
.side.collapsed .side-head { justify-content:center; min-height:0; }
.side.collapsed .side-title, .side.collapsed .side-tools .addbtn,
.side.collapsed .psearch, .side.collapsed .plist, .side.collapsed .archrow,
.side.collapsed .sdiv, .side.collapsed .side-head2, .side.collapsed .clist,
.side.collapsed .side-foot { display:none; }
.side.collapsed .side-collapse { width:100%; }
.side.collapsed .side-collapse svg { transform:rotate(180deg); }
@media (max-width: 1500px) { .side { width:360px; } }
.side-head { display:flex; align-items:center; justify-content:space-between; min-height:62px; flex:none; }
.side-title { font-size:28px; font-weight:700; color:#F3F6FC; letter-spacing:-.02em; }
.addbtn { width:48px; height:48px; border-radius:14px; border:none; cursor:pointer;
  display:flex; align-items:center; justify-content:center; color:#fff;
  background:linear-gradient(180deg, #4B91FF 0%, #1767ED 100%); transition:transform 100ms ease, filter 140ms ease; }
.addbtn:hover { filter:brightness(1.08); }
.addbtn:active { transform:scale(.97); }
.addbtn:focus-visible, .addbtn2:focus-visible { outline:2px solid #4A91FF; outline-offset:2px; }
.psearch { display:flex; align-items:center; gap:10px; height:54px; border-radius:15px;
  background:#182131; border:1px solid #32405A; margin:12px 0 16px; padding:0 14px; flex:none;
  transition:border-color 140ms ease, box-shadow 140ms ease; }
.psearch:focus-within { border-color:#397FEA; box-shadow:0 0 0 3px rgba(47,128,255,.12); }
.psearch svg { flex:none; color:#8192B4; }
.psearch input { flex:1; background:none; border:none; outline:none; color:#F3F6FC;
  font:inherit; font-size:17px; }
.psearch input::placeholder { color:#8192B4; font-size:17px; }
.plist { overflow-y:auto; max-height:42%; flex:none; padding:2px 0 4px; }
.pitem2 { display:flex; align-items:center; gap:18px; padding:14px; border-radius:14px; cursor:pointer;
  min-height:86px; border:1px solid transparent; transition:background-color 140ms ease, border-color 140ms ease; }
.pitem2:hover { background:rgba(255,255,255,.025); }
.pitem2.sel { background:linear-gradient(90deg, #142747 0%, #1B3764 100%);
  border-color:#2F80FF; box-shadow:inset 0 0 24px rgba(47,128,255,.08); }
.pico { width:62px; height:62px; border-radius:15px; flex:none; display:flex; align-items:center;
  justify-content:center; font-size:30px; }
.pmid { flex:1; min-width:0; }
.pname { display:block; font-size:20px; font-weight:600; color:#F3F6FC; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.pcount { display:block; font-size:16px; font-weight:400; color:#91A1C1; margin-top:4px; }
.pdots { width:40px; height:40px; flex:none; border:none; background:none; color:#91A1C1; cursor:pointer;
  display:flex; align-items:center; justify-content:center; border-radius:10px; position:relative; }
.pdots:hover { background:rgba(255,255,255,.05); color:#F3F6FC; }
.archrow { display:flex; align-items:center; gap:16px; min-height:62px; padding:8px 14px;
  border-radius:14px; cursor:pointer; color:#91A1C1; transition:background-color 140ms ease; }
.archrow:hover { background:rgba(255,255,255,.025); }
.archico { width:44px; height:44px; border-radius:12px; flex:none; background:rgba(255,255,255,.04);
  display:flex; align-items:center; justify-content:center; color:#8192B4; }
.archrow .atext { flex:1; font-size:19px; color:#91A1C1; }
.sdiv { height:1px; background:#253147; margin:12px 0 14px; flex:none; }
.side-head2 { display:flex; align-items:center; justify-content:space-between; min-height:52px; flex:none; margin-bottom:10px; }
.side-title2 { font-size:22px; font-weight:700; color:#F3F6FC; letter-spacing:-.01em; }
.addbtn2 { width:46px; height:46px; border-radius:13px; border:1px solid #32405A; cursor:pointer;
  display:flex; align-items:center; justify-content:center; color:#F3F6FC;
  background:linear-gradient(180deg, #26344C 0%, #182338 100%); transition:filter 140ms ease, transform 100ms ease; }
.addbtn2:hover:not(:disabled) { filter:brightness(1.15); }
.addbtn2:active:not(:disabled) { transform:scale(.97); }
.addbtn2:disabled { opacity:.4; cursor:default; }
.clist { flex:1; min-height:0; overflow-y:auto; padding:2px 0 6px; }
.citem2 { display:flex; align-items:center; gap:14px; padding:14px; border-radius:14px; cursor:pointer;
  min-height:80px; border:1px solid transparent; border-bottom:1px solid rgba(120,145,185,.08);
  transition:background-color 140ms ease, border-color 140ms ease; }
.citem2:hover { background:rgba(255,255,255,.025); }
.citem2.sel { background:linear-gradient(90deg, #142747 0%, #1B3764 100%);
  border-color:#2F80FF; border-bottom-color:#2F80FF; box-shadow:inset 0 0 24px rgba(47,128,255,.08); }
.cico { width:50px; height:50px; border-radius:14px; flex:none; display:flex; align-items:center;
  justify-content:center; color:#91A1C1; }
.citem2.sel .cico { background:#0E1E38; color:#CFE0FF; }
.cmid { flex:1; min-width:0; }
.cname2 { display:block; font-size:18px; font-weight:600; color:#F3F6FC; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.cprev { display:block; font-size:15px; color:#91A1C1; margin-top:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ctime { font-size:14.5px; color:#91A1C1; flex:none; font-variant-numeric:tabular-nums; align-self:flex-start; margin-top:6px; }
.side-foot { flex:none; border-top:1px solid #253147; padding:10px 0 12px; }
.allbtn { width:100%; background:none; border:1px solid transparent; color:#91A1C1; font-size:14px;
  padding:10px 12px; border-radius:10px; cursor:pointer; transition:background-color 140ms ease, color 140ms ease; }
.allbtn:hover { background:rgba(255,255,255,.04); color:#F3F6FC; }
.allbtn.active { background:#16233c; border-color:#2F80FF; color:#F3F6FC; }
.empty2 { padding:18px 14px; color:#91A1C1; font-size:15px; }
.empty2 b { display:block; color:#F3F6FC; font-size:17px; margin-bottom:4px; }
.emptybtn { margin-top:10px; background:linear-gradient(180deg, #26344C, #182338); border:1px solid #32405A;
  color:#F3F6FC; border-radius:10px; padding:9px 14px; cursor:pointer; font-size:14px; }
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
button { font:inherit; cursor:pointer; border:none; border-radius:8px; }
input, select { font:inherit; background:var(--input); color:var(--text);
  border:1px solid var(--border); border-radius:8px; padding:8px 10px; outline:none; }
input:focus, select:focus { border-color:var(--accent); }
.hidden { display:none !important; }

header { display:flex; align-items:center; justify-content:space-between; margin-bottom:20px; }
.brand { display:flex; align-items:center; gap:14px; }
.logo { width:44px; height:44px; border-radius:12px; display:flex; align-items:center; justify-content:center;
  background:linear-gradient(135deg,#3b82f6,#8b5cf6); color:#fff; font-weight:800; font-size:20px;
  box-shadow:var(--shadow); }
h1 { font-size:20px; margin:0; }
.sub { color:var(--muted); font-size:13px; margin-top:2px; }
.hdr-actions { display:flex; gap:8px; align-items:center; }
.srvbadge { display:inline-flex; align-items:center; gap:7px; background:var(--panel2);
  border:1px solid var(--border); border-radius:9px; padding:6px 11px; font-size:12.5px;
  color:var(--text); max-width:340px; white-space:nowrap; overflow:hidden; }
.srvbadge .dot2 { width:8px; height:8px; border-radius:50%; background:var(--ok); flex:none; }
.srvbadge .dot2.off { background:var(--danger); }
.btn-ghost { background:transparent; border:1px solid var(--border); color:var(--text); padding:7px 12px; }
.btn-ghost:hover { background:var(--panel2); }
.btn-round { width:34px; height:34px; border-radius:50%; background:transparent;
  border:1px solid var(--border); color:var(--text); font-size:15px; }
.btn-round:hover { background:var(--panel2); }

.top { display:flex; gap:20px; margin-bottom:20px; align-items:stretch; }
.panel { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; }
.preview { width:340px; flex:none; display:flex; flex-direction:column; gap:10px; }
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
  padding:9px 12px; width:100%; }
.btn-outlined:hover { border-color:var(--accent); }
.preview select { width:100%; }

.settings { flex:1; }
.settings h2 { font-size:15px; margin:0 0 12px; }
.presets { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:10px; margin-bottom:14px; }
.preset { background:var(--panel2); border:2px solid var(--border); border-radius:10px;
  padding:10px 12px; text-align:left; color:var(--text); display:flex; flex-direction:column; gap:2px; }
.preset .ic { font-size:20px; }
.preset small { color:var(--muted); }
.preset:hover { border-color:#34507c; }
.preset.active { border-color:var(--accent); background:#16233c; }
.form-row { display:flex; gap:14px; flex-wrap:wrap; align-items:flex-end; margin-bottom:12px; }
.field { display:flex; flex-direction:column; gap:5px; font-size:13px; color:var(--muted); }
.field select, .field input { min-width:180px; }
.seedrow { display:flex; gap:6px; }
.dice { width:38px; background:var(--input); border:1px solid var(--border); border-radius:8px; font-size:16px; }
.dice:hover { border-color:var(--accent); }
input[type="range"] { -webkit-appearance:none; appearance:none; width:100%; height:26px; background:transparent;
  border:none; padding:0; cursor:pointer; }
input[type="range"]::-webkit-slider-runnable-track { height:6px; border-radius:4px;
  background:linear-gradient(90deg, var(--accent) var(--fill, 50%), #232d3f var(--fill, 50%)); }
input[type="range"]::-webkit-slider-thumb { -webkit-appearance:none; width:16px; height:16px; margin-top:-5px;
  border-radius:50%; background:#fff; border:3px solid var(--accent); box-shadow:0 1px 4px rgba(0,0,0,.5); }
.slider { display:flex; flex-direction:column; gap:2px; min-width:150px; }
.slider .srow { display:flex; justify-content:space-between; align-items:baseline; }
.slider .sval { font-size:12.5px; color:var(--text); background:var(--panel2); border:1px solid var(--border);
  border-radius:6px; padding:1px 8px; font-weight:600; white-space:nowrap; }
.slider .sname { font-size:13px; color:var(--muted); }
.chkrow { display:flex; align-items:center; gap:6px; color:var(--text); font-size:13px;
  background:var(--input); border:1px solid var(--border); border-radius:8px; padding:0 10px; white-space:nowrap; }
.chkrow input { min-width:auto; }
.seg { display:flex; background:var(--input); border:1px solid var(--border); border-radius:8px; padding:3px; gap:3px; }
.seg button { flex:1; background:transparent; color:var(--muted); padding:6px 10px; border-radius:6px; font-size:13px; }
.seg button.active { background:var(--accent); color:#fff; }
select option { background-color:#1a2230; color:#f0f4f8; }
.btn-primary { background:var(--accent); color:#fff; padding:10px 22px; font-weight:600;
  box-shadow:0 4px 14px rgba(59,130,246,.35); }
.btn-primary:hover { background:var(--accent2); }
.btn-primary:disabled { background:#2a3a51; box-shadow:none; cursor:default; }
.caption { color:var(--muted); font-size:12.5px; }

.sdbanner { position:fixed; left:50%; transform:translateX(-50%); bottom:18px; z-index:400;
  display:flex; align-items:center; gap:14px; background:#1f1a0e; border:1px solid #a16207;
  color:var(--text); border-radius:12px; padding:10px 16px; font-size:13.5px;
  box-shadow:var(--shadow); max-width:min(92vw, 680px); white-space:nowrap; }

.qtabs { display:flex; gap:8px; align-items:center; margin-bottom:12px; }
.qtab { background:transparent; color:var(--muted); padding:7px 14px; border-radius:8px;
  border:1px solid transparent; }
.qtab.active { background:var(--panel2); color:var(--text); border-color:var(--border); }
.qtab .cnt { background:var(--accent); color:#fff; border-radius:10px; font-size:11px;
  padding:1px 7px; margin-left:6px; }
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
.preset .once { float:right; font-size:11px; color:#f0b45c; font-weight:700; }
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
.btn-cancel { background:var(--panel); border:1px solid var(--border); color:var(--danger); padding:7px 12px; }
.btn-cancel:hover { border-color:var(--danger); }
.btn-play-sm { background:var(--panel); border:1px solid var(--border); color:var(--text); padding:7px 10px; }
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

/* — боковая панель промптов — */
.spanel-wrap { position:fixed; inset:0; background:rgba(5,8,14,.55); z-index:220; }
.spanel { position:absolute; top:16px; bottom:16px; right:16px; width:min(440px,calc(100vw - 32px));
  background:#010919; border:1px solid var(--border); border-radius:14px; box-shadow:var(--shadow);
  display:flex; flex-direction:column; overflow:hidden; animation:spanel-in .18s ease-out; }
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
</style></head><body>
<div class="shell">
<aside class="side" id="sidePanel">
  <div class="side-head">
    <div class="side-title">Проекты</div>
    <div class="side-tools">
      <button class="side-collapse" id="sideToggle" aria-label="Свернуть панель" title="Свернуть панель">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 18l-6-6 6-6"/></svg>
      </button>
      <button class="addbtn" id="projAdd" aria-label="Создать проект" title="Создать проект">
        <svg width="25" height="25" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>
      </button>
    </div>
  </div>
  <div class="psearch">
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>
    <input id="projSearch" placeholder="Поиск проектов…" aria-label="Поиск проектов">
  </div>
  <div class="plist" id="projList"></div>
  <div class="archrow" id="archRow" title="Архив">
    <span class="archico"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="4" width="20" height="5" rx="1"/><path d="M4 9v9a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9M10 13h4"/></svg></span>
    <span class="atext">Архив</span>
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M9 18l6-6-6-6"/></svg>
  </div>
  <div class="sdiv"></div>
  <div class="side-head2">
    <div class="side-title2">Чаты</div>
    <button class="addbtn2" id="chatAdd3" aria-label="Новый чат" title="Новый чат">
      <svg width="23" height="23" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>
    </button>
  </div>
  <div class="clist" id="chatList"></div>
  <div class="side-foot">
    <button class="allbtn" id="allProjects">Показать все проекты</button>
  </div>
</aside>
<main class="wrap">

<header>
  <div class="brand">
    <div class="logo">A</div>
    <div>
      <h1>PNG → Анимация ходьбы</h1>
      <div class="sub">HunyuanVideo 1.5 · 480×480 · 97 кадров · хромакей-фон → прозрачность</div>
    </div>
  </div>
  <div class="hdr-actions">
    <span class="srvbadge hidden" id="srvBadge" title="Сервер генерации"></span>
    <button class="btn-ghost" id="btnSettings">⚙ Настройки</button>
    <button class="btn-round" id="btnHelp">?</button>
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
      <button class="close hidden" id="charClear" title="Убрать">×</button>
    </div>
    <input type="file" id="file" accept="image/png" class="hidden">
    <div class="batchrow">
      <button type="button" class="btn-outlined" id="btnBatch" style="flex:1">➕ Добавить несколько изображений</button>
      <button type="button" class="btn-ghost hidden" id="batchClear" title="Выйти из пакетного режима (вернуться к одному изображению)">×</button>
    </div>
    <div class="slider">
      <div class="srow"><span class="sname">масштаб персонажа</span><span class="sval" id="scaleVal">100%</span></div>
      <input type="range" id="scaleSel" min="40" max="110" step="1" value="100">
    </div>
    <div class="note" style="font-size:12px;line-height:1.4;margin-top:-4px">уменьшите, если анимация не помещается в кадр — по краям появится запас фона; перетащите другой PNG на превью, чтобы заменить картинку</div>
    <select id="existing"><option value="">…или выбрать из готовых в inputs</option></select>
    <div class="endtitle">последний кадр <span class="note">(опционально — анимация «от → до»: шипы, двери, сундуки)</span></div>
    <div class="checker end" id="endDrop">
      <div class="hint" id="endHint">Перетащите PNG конечного состояния<br>или кликните для выбора</div>
      <img id="endImg" class="hidden" alt="последний кадр">
      <button class="close hidden" id="endClear" title="Убрать">×</button>
    </div>
    <input type="file" id="endFile" accept="image/png" class="hidden">
  </div>

  <div class="panel settings">
    <h2>Настройки анимации</h2>
    <div class="presets" id="presets"></div>
    <div class="form-row hidden" id="customRow" style="width:100%">
      <label class="field" style="flex:1">
        промпты — что должен делать персонаж (по одному видео на каждый)
        <button type="button" class="btn-outlined" id="btnPrompts" style="width:100%">Промпты</button>
      </label>
    </div>
    <div class="form-row">
      <div class="slider">
        <div class="srow"><span class="sname">длительность</span><span class="sval" id="lengthVal">4 с</span></div>
        <input type="range" id="lengthSel" min="0.5" max="5" step="0.5" value="4">
      </div>
      <div class="slider" style="min-width:150px">
        <div class="srow"><span class="sname">цвет фона</span></div>
        <div class="seg" id="bgSeg">
          <button type="button" data-bg="green" class="active">🟢 Зелёный</button>
          <button type="button" data-bg="blue">🔵 Синий</button>
          <button type="button" data-bg="magenta">🟣 Пурпур</button>
        </div>
      </div>
      <label class="field" style="justify-content:flex-end;padding-bottom:2px">
        <span style="display:flex;align-items:center;gap:6px;color:var(--text);font-size:13px">
          <input type="checkbox" id="loopChk" style="min-width:auto"> 🔁 зациклить
        </span></label>
    </div>
    <div class="form-row">
      <div class="slider" style="min-width:150px">
        <div class="srow"><span class="sname">движок видео</span></div>
        <div class="seg" id="engineSeg">
          <button type="button" data-engine="hunyuan" class="active" title="HunyuanVideo 1.5 — дистиллированная, быстрая (~60 с на RTX 5080)">⚡ Hunyuan 1.5</button>
          <button type="button" data-engine="wan" title="Wan 2.2 14B — нативная анимация «первый → последний кадр», точнее границы, но медленнее и ~36 ГБ весов">🎯 Wan 2.2</button>
        </div>
      </div>
      <div class="note hidden" id="wanNote" style="flex:1;min-width:240px;font-size:12px;line-height:1.45;align-self:center;margin:0"></div>
    </div>
    <div class="form-row">
      <label class="field">Seed
        <span class="seedrow">
          <input id="seed" type="number" value="19092026" style="width:120px">
          <button class="dice" id="dice" title="Случайное значение в поле">🎲</button>
          <label class="chkrow"><input type="checkbox" id="seedRnd" checked> случайный</label>
        </span></label>
      <label class="field" title="Столько видео сделать на каждый промпт: 5 промптов × 5 = 25 видео">генераций
        <input id="repeatCnt" type="number" min="1" max="50" step="1" value="1" style="width:70px"></label>
      <button class="btn-primary" id="go" disabled>▶ Добавить в очередь</button>
    </div>
    <div class="form-row">
      <label class="field" style="flex:1;min-width:300px">папка вывода
        <span class="seedrow" style="flex:1">
          <input id="outDir" style="flex:1;min-width:240px" title="Куда переносить готовые прогоны">
          <button class="dice" id="pickDir" title="Выбрать папку">📂</button>
        </span></label>
      <label class="chkrow" id="sdRow" title="ПК выключится, когда все задачи очереди завершатся; до самого выключения можно передумать">
        <input type="checkbox" id="sdChk"> ⏻ выключить ПК после очереди</label>
    </div>
    <div class="caption">Задача будет поставлена в очередь; ходьба/бег/стояние — циклы, атака/урон/смерть — одноразовые. Прогон создаётся в outputs и по готовности переносится в выбранную папку. Длительность — с шагом 0,5 с (0,5–5 с): fps готового видео подбирается автоматически (24–26), генерация всегда 24 к/с.</div>
  </div>
</section>

<section class="panel">
  <div class="qtabs">
    <button class="qtab active" id="tabQueue">🕐 Очередь <span class="cnt zero" id="cntQueue">0</span></button>
    <button class="qtab" id="tabDone">✓ Готово <span class="cnt zero" id="cntDone">0</span></button>
    <span class="spacer"></span>
    <button class="btn-cancel hidden" id="btnCancelAll" title="Прервать текущую и убрать все задачи из очереди">⏹ Отменить все</button>
    <button class="btn-ghost" id="btnClear">🗑 Очистить завершённые</button>
  </div>
  <div id="queueList"></div>
</section>

<div class="res-head">
  <h2 id="resTitle">Последние результаты</h2>
  <button class="linkish hidden" id="chatBack">← все чаты проекта</button>
  <button class="linkish hidden" id="favZip" title="Скачать одним архивом все прогоны, помеченные ♥ (каждый — своя папка с mp4, кадрами и JSON)">⬇ Избранное · ZIP</button>
  <button class="linkish" id="showAll">Показать все →</button>
</div>
<div class="grid" id="resGrid"></div>

<section class="panel hidden" id="loopPanel">
  <h2 style="margin:0 0 10px;font-size:15px">Игровой цикл и экспорт · <span id="loopRunName" style="color:var(--muted);font-weight:400"></span></h2>
  <div id="loopSuggest" class="qstat"></div>
  <div class="seam">
    <div><div class="note" id="seamALabel">первый кадр цикла</div><img id="seamA"></div>
    <div><div class="note" id="seamBLabel">кадр сразу после цикла (должен совпадать)</div><img id="seamB"></div>
  </div>
  <div class="loopgrid">
    <div class="slider" style="min-width:210px">
      <div class="srow"><span class="sname">начало цикла</span><span class="sval" id="expStartVal">от 0</span></div>
      <input type="range" id="expStart" min="0" max="96" step="1" value="0">
    </div>
    <div class="slider" style="min-width:210px">
      <div class="srow"><span class="sname">конец цикла</span><span class="sval" id="expEndVal">до 97</span></div>
      <input type="range" id="expEnd" min="1" max="97" step="1" value="97">
    </div>
    <div class="slider" style="min-width:190px">
      <div class="srow"><span class="sname">шаг кадров</span><span class="sval" id="expStrideVal">шаг 2 · 12 fps</span></div>
      <input type="range" id="expStride" min="1" max="6" step="1" value="2">
    </div>
    <label class="field">имя экспорта <input id="expName" style="width:220px"></label>
    <button class="btn-primary" id="expGo">Экспортировать цикл</button>
  </div>
  <div class="qstat" id="expStatus"></div>
  <div id="expResult" class="hidden" style="margin-top:12px">
    <video id="expLoopVideo" controls loop muted style="width:420px;border-radius:6px;background:#000"></video><br>
    <img class="wide" id="expPreview"><br>
    <img class="wide" id="expAtlas" style="margin-top:10px">
    <div style="margin-top:8px">
      <button class="btn-ghost" id="expOpen">Открыть папку</button>
      <span class="path" id="expPath" style="margin-left:10px"></span></div>
  </div>
</section>

</main>
</div>

<div class="sdbanner hidden" id="sdBanner">
  <span id="sdText"></span>
  <button class="btn-ghost" id="sdCancel">Отменить</button>
</div>

<div class="modal hidden" id="playerModal">
  <div class="mbox">
    <button class="mclose" data-close>×</button>
    <h3 id="playerTitle"></h3>
    <video id="playerVideo" controls loop autoplay muted playsinline></video>
    <div class="mrow">
      <span class="path" id="playerPath"></span>
      <button class="btn-ghost" id="playerOpen">Открыть папку</button>
    </div>
  </div>
</div>

<div class="modal hidden" id="modeModal" style="z-index:250">
  <div class="mbox" style="max-width:800px;width:94vw">
    <h3 style="font-size:19px;margin-bottom:14px">Где генерировать анимации?</h3>
    <div class="modegrid">
      <button class="modecard" id="modeLocal">
        <span class="mc-ic">🖥</span>
        <span class="mc-t">Этот компьютер</span>
        <span class="mc-d">Генерация на этом ПК — нужна видеокарта NVIDIA</span>
      </button>
      <div class="modecard remote">
        <span class="mc-ic">🔗</span>
        <span class="mc-t">Другой компьютер</span>
        <span class="mc-d">Подключиться к ПК с видеокартой</span>
        <div class="moderow">
          <input id="modeHost" placeholder="192.168.1.122" style="flex:1">
          <button class="btn-primary" id="modeConnect">Подключить</button>
        </div>
        <button class="btn-ghost" id="modeScan" style="margin-top:8px">🔍 Найти компьютеры в сети</button>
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
  <div class="mbox" style="max-width:600px;width:92vw">
    <h3 id="setupTitle">Первоначальная настройка</h3>
    <div id="setupBody"></div>
  </div>
</div>

<div class="modal hidden" id="nameModal">
  <div class="mbox" style="max-width:380px;width:90vw">
    <button class="mclose" data-close>×</button>
    <h3 id="nameModalTitle"></h3>
    <input id="nameModalInput" style="width:100%" maxlength="60">
    <div class="mrow"><span></span><button class="btn-primary" id="nameModalOk">Сохранить</button></div>
  </div>
</div>

<div class="modal hidden" id="helpModal">
  <div class="mbox">
    <button class="mclose" data-close>×</button>
    <h3>Как пользоваться</h3>
    <ul>
      <li>Перетащите PNG персонажа с прозрачным фоном (или кликните по превью / выберите из inputs). «×» на превью убирает картинку; перетащенная новая — заменяет её (в пакетном режиме — добавляется в пакет).</li>
      <li>Кнопка «⟨» справа от заголовка «Проекты» сворачивает левую панель в узкую полоску (стрелка «⟩» разворачивает обратно); состояние запоминается.</li>
      <li>«➕ Добавить несколько изображений» — пакетный режим: превью делится на все загруженные картинки (2 → две рядом, 3–4 → 2×2, 5–9 → 3×3), каждая показывается так, как её увидит модель; «×» на картинке убирает её из пакета; генерация идёт по каждой.</li>
      <li>Пока сервер выполняет ваш запрос (загрузка файла, архив, поиск цикла, экспорт…), экран прикрывается плашкой «Обработка…» и блокируется — это нормально, дождитесь окончания.</li>
      <li>Выберите пресет анимации, при желании — seed, и нажмите «Добавить в очередь».</li>
      <li>«Промпты» (для «Своего описания»): каждому промпту можно дать название — например, «выпад мечом»; оно видно в очереди и на карточке прогона. Чекбокс слева от номера включает промпт в генерацию — снятый остаётся в списке (потускнеет), но видео по нему не делается; кнопка показывает «Промпты · 2/5».</li>
      <li>Генерация занимает 1–2 минуты; прогресс виден в очереди.</li>
      <li>В результатах: наведите мышь на карточку — видео заиграет прямо в ней (убрали мышь — остановилось); клик открывает большой плеер, ↻ — повторить с теми же настройками. Наверху карточки — метка: у пресетов своя («🏃 Бег», «💀 Смерть»…), у «Своего описания» — название промпта («✍️ шаман смерть»), а если названия нет — первые два слова промпта; наведите на метку, чтобы увидеть весь промпт.</li>
      <li>♥ в правом верхнем углу карточки — избранное: повторный клик убирает отметку; «⬇ Избранное (N) · ZIP» в шапке результатов скачивает все отмеченные прогоны одним архивом.</li>
      <li>Клик по чату (слева или по заголовку в результатах) показывает генерации только этого чата; «← все чаты проекта» возвращает полный список.</li>
      <li>Референсы у каждого чата свои: переключение чата подставляет его картинку/пакет в превью, загрузка новой — запоминается за открытым чатом.</li>
      <li>Карточку прогона можно перетащить мышью: в чат (слева в панели или на заголовок чата в результатах) — прогон переедет туда; наружу из окна — в папку/на рабочий стол ZIP скачается сам. В Telegram напрямую из браузера файл не перетащить — нажмите «⬇» на карточке: архив упадёт в папку загрузок, оттуда перетащите его в Telegram. Из результатов прогон при этом не исчезает.</li>
      <li>🗑 в меню карточки (⋯) удаляет один прогон, 🗑 у заголовка чата — все прогоны чата сразу, «♥🗑» рядом — все, кроме избранного; у секции «Без проекта» (в «Показать все проекты») — те же кнопки для прогонов без проекта. Файлы удаляются с диска.</li>
      <li>«Игровой цикл…» в меню карточки — подобрать зацикленный диапазон и экспортировать прозрачные кадры и атлас.</li>
      <li>Чекбокс «⏻ выключить ПК после очереди» — компьютер выключится, когда завершится последняя задача; внизу появляется плашка с отсчётом и кнопкой «Отменить».</li>
    </ul>
  </div>
</div>

<div class="modal hidden" id="settingsModal">
  <div class="mbox">
    <button class="mclose" data-close>×</button>
    <h3>Настройки</h3>
    <div class="kv" id="settingsBody"></div>
  </div>
</div>

<div class="busy-wrap" id="busyWrap" aria-hidden="true">
  <div class="busy-box">
    <div class="busy-spin"></div>
    <div class="busy-text" id="busyText">Обработка…</div>
  </div>
</div>

<div class="spanel-wrap hidden" id="promptWrap">
  <aside class="spanel" role="dialog" aria-label="Промпты">
    <div class="spanel-scroll">
      <div id="promptSections"></div>
      <button type="button" class="padd" id="promptAdd">Добавить промпт</button>
    </div>
    <div class="spanel-actions">
      <button type="button" class="sp-cancel" id="promptCancel">Отмена</button>
      <button type="button" class="sp-save" id="promptSave">Сохранить</button>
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
const PRESET_RU = {custom:'Своё', idle:'Стояние', walk:'Ходьба', run:'Бег', attack:'Атака', hit:'Урон', death:'Смерть',
                   jump:'Прыжок', fall:'Падение', block:'Блок', cast:'Каст', dash:'Рывок', crouch:'Присед', spawn:'Появление',
                   victory:'Победа', swim:'Плавание'};
const PRESET_ICON = {custom:'✍️', idle:'🧍', walk:'🚶', run:'🏃', attack:'⚔️', hit:'💥', death:'💀',
                     jump:'🦘', fall:'🪂', block:'🛡️', cast:'✨', dash:'💨', crouch:'🧎', spawn:'🌀',
                     victory:'🏆', swim:'🏊'};
const PRESET_DESC = {idle:'дыхание, лёгкое покачивание', walk:'шаги на месте, цикл', run:'быстрый бег, цикл',
                     attack:'один удар, без повтора', hit:'реакция на урон, без повтора', death:'падение, лежит в конце',
                     jump:'один прыжок вверх', fall:'падение с машущими руками, цикл', block:'защитная стойка, цикл',
                     cast:'произнесение заклинания', dash:'быстрый выпад вперёд', crouch:'сесть и сидеть, цикл',
                     spawn:'выход снизу в кадр, однократно', victory:'победный танец, цикл', swim:'гребки на месте, цикл'};
let oneshotIds = new Set();
let currentImage = null, endImage = null, preset = 'walk', tab = 'queue', selected = null, selectedBg = 'green', showAll = false;
let tree = {projects: []}, curProject = null, curChat = null, viewAllChats = false, chatFocus = false;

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
        $('pinHint').textContent = 'PIN показан на компьютере-сервере: ⚙ Настройки';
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
    .catch(e => alert('Не удалось скачать ZIP: ' + e.message))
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
    .catch(e => alert('Не удалось собрать архив: ' + e.message))
    .finally(() => busyHide());
};
function openFolder(path) {
  if (REMOTE) { downloadZip(runNameOf(path)); return; }
  api('/api/open', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ path }) })
    .catch(e => alert('Не удалось открыть папку: ' + e.message));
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
const PROJ_EMOJI = ['🏠', '🎮', '🚀', '🖥', '📁', '🎯', '🧪', '🎨'];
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
const SVG_DOTS = '<svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor"><circle cx="12" cy="5" r="1.7"/><circle cx="12" cy="12" r="1.7"/><circle cx="12" cy="19" r="1.7"/></svg>';
const SVG_MSG = '<svg width="29" height="29" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"/></svg>';
let projFilter = '';

function renderProjects() {
  document.querySelectorAll('.pmenu.open').forEach(m => m.remove());
  const q = projFilter.trim().toLowerCase();
  const list = q ? tree.projects.filter(p => p.name.toLowerCase().includes(q)) : tree.projects;
  let html = list.map(p => {
    const h = projColor(p.id);
    const sel = !viewAllChats && p.id === curProject;
    return `
    <div class="pitem2${sel ? ' sel' : ''}" data-p="${esc(p.id)}" role="button" tabindex="0"
         aria-label="Выбрать проект ${esc(p.name)}" ${sel ? 'aria-current="true"' : ''}>
      <span class="pico" style="background:${PROJ_COLORS[h % PROJ_COLORS.length]}22;border:1px solid ${PROJ_COLORS[h % PROJ_COLORS.length]}55">${PROJ_EMOJI[h % PROJ_EMOJI.length]}</span>
      <span class="pmid">
        <span class="pname">${esc(p.name)}</span>
        <span class="pcount">${p.chats.length} ${chatWord(p.chats.length)}</span>
      </span>
      <button class="pdots" data-menu="${esc(p.id)}" aria-label="Меню проекта ${esc(p.name)}" title="Действия">${SVG_DOTS}</button>
    </div>`;
  }).join('');
  if (!html) html = `<div class="empty2">${q ? 'Ничего не найдено' : '<b>Проектов пока нет</b>Создайте первый проект<button class="emptybtn" data-act="newproj">Создать проект</button>'}</div>`;
  $('projList').innerHTML = html;
  $('projList').querySelectorAll('.pdots[data-menu]').forEach(b => b.onclick = e => {
    e.stopPropagation();
    document.querySelectorAll('.pmenu.open').forEach(m => m.remove());
    const menu = document.createElement('div');
    menu.className = 'pmenu open';
    menu.innerHTML = '<button data-a="rename">✏️ Переименовать</button><button data-a="delete">🗑 Удалить</button>';
    document.body.appendChild(menu);
    const r = b.getBoundingClientRect();
    const mw = 180, mh = menu.offsetHeight || 92;
    let left = Math.max(8, r.right - mw), top = r.bottom + 6;
    if (top + mh > window.innerHeight - 8) top = Math.max(8, r.top - mh - 6);
    menu.style.left = left + 'px'; menu.style.top = top + 'px';
    menu.querySelector('[data-a="rename"]').onclick = async ev => {
      ev.stopPropagation();
      menu.remove();
      const proj = tree.projects.find(x => x.id === b.dataset.menu);
      const name = await askName('Переименовать проект', proj ? proj.name : '');
      if (name && proj && name !== proj.name) {
        await api('/api/rename', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({kind: 'project', project: proj.id, name})});
      }
      await loadTree(); loadRuns();
    };
    menu.querySelector('[data-a="delete"]').onclick = async ev => {
      ev.stopPropagation();
      menu.remove();
      const proj = tree.projects.find(x => x.id === b.dataset.menu);
      if (!proj || !confirm('Удалить проект «' + proj.name + '»? Файлы генераций останутся — прогоны будут видны в «Без проекта».')) return;
      await api('/api/project-delete', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({project: proj.id})});
      if (curProject === proj.id) {
        curProject = null; curChat = null;
        localStorage.removeItem('proj'); localStorage.removeItem('chat');
      }
      await loadTree(); loadRuns();
    };
  });
  $('projList').querySelectorAll('[data-act="newproj"]').forEach(b => b.onclick = () => $('projAdd').click());
}

function renderChats() {
  syncChatImages();   // смена чата → подставить его референсы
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
    const prev = latest ? ((PRESET_RU[latest.preset] || 'анимация') + ' · всего ' + runs.length) : 'нет генераций';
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
    menu.innerHTML = '<button data-a="rename">✏️ Переименовать</button><button data-a="del">🗑 Удалить</button>';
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
$('archRow').onclick = () => alert('Архив пока пуст');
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
  } catch (e) { alert('Не удалось переместить: ' + e.message); }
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
function thumbChip(r) {
  if (r.preset === 'custom') {
    let lead = (r.prompt_name || '').trim();
    if (!lead && r.prompt) {
      lead = r.prompt.trim().replace(/^[^A-Za-zА-Яа-яЁё0-9]+/, '').split(/\s+/).filter(Boolean).slice(0, 2).join(' ');
      if (lead) lead = lead.charAt(0).toUpperCase() + lead.slice(1);
    }
    if (lead) {
      if (lead.length > 26) lead = lead.slice(0, 25).trimEnd() + '…';
      return `<span class="chip onthumb" title="${r.prompt ? esc(r.prompt) : esc(lead)}">✍️ ${esc(lead)}</span>`;
    }
  }
  return r.preset ? presetChip(r.preset, 'onthumb') : '';
}
function runCard(r) { return `
    <div class="rcard" data-run="${esc(r.name)}"${r.mp4 ? ` data-play="${esc(r.mp4)}|${esc(r.name)}|${esc(r.preset || '')}"` : ''}>
      <div class="rthumb">${thumbChip(r)}${(r.loop || r.end) ? `<span class="chip onthumb" style="left:auto;right:46px">${r.loop ? '🔁' : '🎯'}</span>` : ''}<img src="${fileUrl(r.reference)}" loading="lazy" alt=""><span class="badge">${fmtDur(r.frames, r.fps)}</span><button class="favbtn${r.fav ? ' on' : ''}" data-fav="${esc(r.name)}" title="${r.fav ? 'Убрать из избранного' : 'Добавить в избранное'}" aria-label="${r.fav ? 'Убрать из избранного' : 'Добавить в избранное'}" aria-pressed="${r.fav ? 'true' : 'false'}">${SVG_HEART}</button></div>
      <div class="rbody">
        <div class="rtitle-row">
          <div class="rtitle" title="${esc(r.name)}">${esc(r.name)}</div>
          <div class="rmenu">
            <button title="меню">⋯</button>
            <div class="rmenu-items">
              <button data-loop="${esc(r.name)}|${esc(r.preset || '')}">🗡 Игровой цикл…</button>
              <button data-folder="${esc(r.mp4 || '')}">📂 Открыть папку</button>
              <button data-del="${esc(r.name)}" class="delitem">🗑 Удалить</button>
            </div>
          </div>
        </div>
        <div class="rmeta">${r.prompt_name ? '<b style="font-weight:600">' + esc(r.prompt_name) + '</b><br>' : ''}${fmtDate(r.modified)}<br>480×480 · ${r.frames} кадров · ${+((r.fps ?? 24)).toFixed(2)} fps${r.loop ? ' · зациклено' : ''}${r.end ? ' · от→до (' + esc(r.end) + ')' : ''}</div>
        <div class="rbtns">
          ${r.mp4 ? `<button class="btn-primary" data-play="${esc(r.mp4)}|${esc(r.name)}|${esc(r.preset || '')}">▶ Воспроизвести</button>` : ''}
          <button class="btn-re" data-zip="${esc(r.name)}" title="Скачать ZIP прогона (mp4, кадры, JSON) — в папку загрузок; оттуда можно перетащить в Telegram">⬇</button>
          <button class="btn-re" data-rerun="${esc(r.name)}" ${r.image ? '' : 'disabled title="исходный PNG не найден"'}>↻</button>
        </div>
      </div>
    </div>`;
}

function renderRuns() {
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
  $('favZip').textContent = favAll ? '⬇ Избранное' + scopeLbl + ' (' + favAll + ') · ZIP' : '⬇ Избранное · ZIP';
  $('favZip').title = 'Скачать одним архивом избранное (' + (viewAllChats ? 'всех проектов' : focusChat ? 'этого чата' : 'этого проекта') + ') — каждый прогон своей папкой с mp4, кадрами и JSON';
  let html = '';
  for (const proj of projs) {
    if (viewAllChats) html += `<div class="projlabel">${esc(proj.name)}</div>`;
    const chats = focusChat ? proj.chats.filter(c => c.id === focusChat.id) : proj.chats;
    for (const c of chats) {
      const runs = lastRuns.filter(r => r.project === proj.id && r.chat === c.id);
      const favCnt = runs.filter(r => r.fav).length;
      html += `<div class="chatsec" data-chat="${esc(c.id)}" data-proj="${esc(proj.id)}">
        <div class="chathead" title="Открыть чат: генерация и результаты — только он">
          ${(!viewAllChats && c.id === curChat) ? '<span class="dot" title="Активный чат — генерация идёт сюда"></span>' : ''}
          <h3>${esc(c.name)}</h3><span class="cnt2">${runs.length || ''}</span>
          ${runs.length > favCnt ? `<button class="chdel keepfav" data-clearchat="${esc(proj.id)}|${esc(c.id)}" data-keepfav="1" data-cnt="${runs.length - favCnt}" title="Удалить все прогоны этого чата, кроме избранного (останется ${favCnt})"><span style="color:#ff4d6d">♥</span>🗑</button>` : ''}
          ${runs.length ? `<button class="chdel" data-clearchat="${esc(proj.id)}|${esc(c.id)}" data-cnt="${runs.length}" title="Удалить все прогоны этого чата">🗑</button>` : ''}
        </div>
        <div class="chatrow">${runs.map(runCard).join('') ||
          '<div class="chatempty">пусто — сгенерируйте анимацию выше, она попадёт в этот чат</div>'}</div>
      </div>`;
    }
  }
  if (viewAllChats) {
    const un = lastRuns.filter(r => !r.project || !r.chat ||
      !tree.projects.some(p => p.id === r.project && p.chats.some(c => c.id === r.chat)));
    if (un.length) {
      const favUn = un.filter(r => r.fav).length;
      html += `<div class="projlabel">Без проекта</div><div class="chatsec" data-unassigned="1">
        <div class="chathead" title="Прогоны, чей проект или чат удалён (или созданные до проектов)">
          <span class="cnt2">${un.length}</span>
          ${un.length > favUn ? `<button class="chdel keepfav" data-clearun="1" data-keepfav="1" data-cnt="${un.length - favUn}" title="Удалить все прогоны без проекта, кроме избранного (останется ${favUn})"><span style="color:#ff4d6d">♥</span>🗑</button>` : ''}
          ${un.length ? `<button class="chdel" data-clearun="1" data-cnt="${un.length}" title="Удалить все прогоны без проекта">🗑</button>` : ''}
        </div>
        <div class="chatrow">${un.map(runCard).join('')}</div></div>`;
    }
  }
  $('resGrid').innerHTML = html || '<div class="empty">Создайте проект и чат, затем сгенерируйте первую анимацию</div>';
  bindRunCards();
}

function bindRunCards() {
  $('resGrid').querySelectorAll('.chathead').forEach(h => h.onclick = async e => {
    if (e.target.closest('.chdel')) return;
    const sec = h.closest('.chatsec');
    if (sec.dataset.unassigned) return;   // «Без проекта» — не чат, открывать нечего
    curProject = sec.dataset.proj; curChat = sec.dataset.chat; viewAllChats = false; chatFocus = true;
    localStorage.setItem('proj', curProject); localStorage.setItem('chat', curChat);
    renderNav(); renderRuns(); loadRuns();
  });
  const bind = (sel, fn) => $('resGrid').querySelectorAll(sel).forEach(b => b.onclick = e => { e.stopPropagation(); fn(b); });
  bind('[data-play]', b => { const [mp4, name, p] = b.dataset.play.split('|'); playVideo(name, mp4, p); });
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
      alert('Не удалось изменить избранное: ' + e.message);
    }
  });
  bind('[data-rerun]', b => rerun(b.dataset.rerun));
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
    if (!confirm('Удалить прогон «' + run + '»? Файлы на диске будут удалены безвозвратно.')) return;
    api('/api/run-delete', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({run})})
      .then(() => loadRuns())
      .catch(e => alert('Не удалось удалить: ' + e.message));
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
    if (!confirm('Удалить ' + what + ' (' + b.dataset.cnt + ' шт.)? Файлы на диске будут удалены безвозвратно.')) return;
    api('/api/chat-clear', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({project, chat, keep_fav: keepFav})})
      .then(() => { loadRuns(); pollJobs(); })
      .catch(e => alert('Не удалось удалить: ' + e.message));
  });
  bind('[data-clearun]', b => {
    const keepFav = b.hasAttribute('data-keepfav');
    const what = keepFav ? 'все прогоны без проекта, кроме избранного' : 'все прогоны без проекта';
    if (!confirm('Удалить ' + what + ' (' + b.dataset.cnt + ' шт.)? Файлы на диске будут удалены безвозвратно.')) return;
    api('/api/chat-clear', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({unassigned: true, keep_fav: keepFav})})
      .then(() => { loadRuns(); pollJobs(); })
      .catch(e => alert('Не удалось удалить: ' + e.message));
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
async function loadPresets() {
  const list = await api('/api/presets');
  oneshotIds = new Set(list.filter(p => p.oneshot).map(p => p.id));
  $('presets').innerHTML = list.map(p => `
    <button class="preset${p.id === preset ? ' active' : ''}" data-preset="${esc(p.id)}">
      <span class="ic">${PRESET_ICON[p.id] || '🎬'} ${p.oneshot ? '<span class="once">1×</span>' : ''}</span>
      <span>${PRESET_RU[p.id] || p.id}</span>
      <small>${PRESET_DESC[p.id] || ''}</small>
    </button>`).join('');
  const custom = document.createElement('button');
  custom.className = 'preset' + (preset === 'custom' ? ' active' : '');
  custom.dataset.preset = 'custom';
  custom.innerHTML = '<span class="ic">✍️</span><span>Своё описание</span><small>любой текст промпта</small>';
  $('presets').appendChild(custom);
  $('presets').querySelectorAll('.preset').forEach(b => b.onclick = () => {
    preset = b.dataset.preset;
    $('presets').querySelectorAll('.preset').forEach(x => x.classList.toggle('active', x === b));
    $('customRow').classList.toggle('hidden', preset !== 'custom');
  });
}
function presetChip(p, cls) {
  const one = oneshotIds.has(p);
  return `<span class="chip${one ? ' one' : ''}${cls ? ' ' + cls : ''}">${PRESET_ICON[p] || '🎬'} ${PRESET_RU[p] || p}</span>`;
}

async function loadPresets() {
  const list = await api('/api/presets');
  oneshotIds = new Set(list.filter(p => p.oneshot).map(p => p.id));
  $('presets').innerHTML = list.map(p => `
    <button class="preset${p.id === preset ? ' active' : ''}" data-preset="${esc(p.id)}">
      <span class="ic">${PRESET_ICON[p.id] || '🎬'} ${p.oneshot ? '<span class="once">1×</span>' : ''}</span>
      <span>${PRESET_RU[p.id] || p.id}</span>
      <small>${PRESET_DESC[p.id] || ''}</small>
    </button>`).join('');
  const custom = document.createElement('button');
  custom.className = 'preset' + (preset === 'custom' ? ' active' : '');
  custom.dataset.preset = 'custom';
  custom.innerHTML = '<span class="ic">✍️</span><span>Своё описание</span><small>любой текст промпта</small>';
  $('presets').appendChild(custom);
  $('presets').querySelectorAll('.preset').forEach(b => b.onclick = () => {
    preset = b.dataset.preset;
    $('presets').querySelectorAll('.preset').forEach(x => x.classList.toggle('active', x === b));
    $('customRow').classList.toggle('hidden', preset !== 'custom');
  });
}
function presetChip(p, cls) {
  const one = oneshotIds.has(p);
  return `<span class="chip${one ? ' one' : ''}${cls ? ' ' + cls : ''}">${PRESET_ICON[p] || '🎬'} ${PRESET_RU[p] || p}</span>`;
}

// — несколько промптов: кнопка вместо поля + боковая панель —
// каждый промпт — {name, text, on}; name необязательный, on=false исключает из генерации
let prompts = [];
try { prompts = JSON.parse(localStorage.getItem('prompts') || '[]'); } catch (e) {}
if (!Array.isArray(prompts)) prompts = [];
prompts = prompts.map(p => typeof p === 'string'
  ? { name: '', text: p, on: true }
  : { name: String((p && p.name) || '').slice(0, 60), text: String((p && p.text) || ''), on: !p || p.on !== false });
const PROMPT_PH = 'Опишите движение на английском, например: The character slowly draws a sword, swings it twice, then returns to a ready stance…';
const PROMPT_NAME_PH = 'Название — например, «выпад мечом» (для себя)';

function renderPromptBtn() {
  const withText = prompts.filter(p => (p.text || '').trim());
  const on = withText.filter(p => p.on !== false).length;
  $('btnPrompts').textContent = !on && !withText.length ? 'Промпты'
    : on === withText.length ? 'Промпты · ' + on
    : 'Промпты · ' + on + '/' + withText.length;
  $('btnPrompts').title = on === withText.length ? '' : 'Отключённые чекбоксами промпты не попадут в генерацию';
}
function renumberPromptSections() {
  [...$('promptSections').children].forEach((s, i) => { s.querySelector('.pnum').textContent = i + 1; });
}
function promptSection(item) {
  item = item || {};
  const sec = document.createElement('div');
  sec.className = 'psec' + (item.on === false ? ' off' : '');
  const head = document.createElement('div');
  head.className = 'psec-head';
  head.innerHTML = '<input type="checkbox" class="pon" checked title="Включить промпт в генерацию (сняли — останется в списке, но видео по нему не сделается)">' +
                   '<span class="pnum"></span>' +
                   '<input type="text" class="pnamein" maxlength="60" placeholder="' + PROMPT_NAME_PH + '">' +
                   '<button type="button" class="pdel" title="Удалить промпт">×</button>';
  const onBox = head.querySelector('.pon');
  onBox.checked = item.on !== false;
  onBox.onchange = () => sec.classList.toggle('off', !onBox.checked);
  head.querySelector('.pnamein').value = item.name || '';
  head.querySelector('.pdel').onclick = () => {
    sec.remove();
    if (!$('promptSections').children.length) $('promptSections').appendChild(promptSection());
    renumberPromptSections();
  };
  const ta = document.createElement('textarea');
  ta.rows = 4;
  ta.placeholder = PROMPT_PH;
  ta.value = item.text || '';
  sec.append(head, ta);
  return sec;
}
function promptItems() {
  return [...$('promptSections').children].map(s => ({
    name: (s.querySelector('.pnamein').value || '').trim().slice(0, 60),
    text: (s.querySelector('textarea').value || '').trim(),
    on: s.querySelector('.pon').checked
  })).filter(p => p.text);
}
function openPromptPanel() {
  const box = $('promptSections');
  box.innerHTML = '';
  (prompts.length ? prompts : [{}]).forEach(p => box.appendChild(promptSection(p)));
  renumberPromptSections();
  $('promptWrap').classList.remove('hidden');
  const first = box.querySelector('textarea');
  if (first) setTimeout(() => first.focus(), 60);
}
function closePromptPanel() { $('promptWrap').classList.add('hidden'); }
$('btnPrompts').onclick = openPromptPanel;
$('promptAdd').onclick = () => {
  const sec = promptSection();
  $('promptSections').appendChild(sec);
  renumberPromptSections();
  sec.querySelector('textarea').focus();
  sec.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
};
$('promptCancel').onclick = closePromptPanel;
$('promptWrap').onclick = e => { if (e.target === e.currentTarget) closePromptPanel(); };
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && !$('promptWrap').classList.contains('hidden')) closePromptPanel();
});
$('promptSave').onclick = () => {
  const items = promptItems();
  if (!items.length) { alert('Добавьте хотя бы один промпт'); return; }
  if (items.some(p => p.text.length < 10)) { alert('Каждый промпт — минимум 10 символов'); return; }
  if (items.length > 20) { alert('Максимум 20 промптов за раз'); return; }
  prompts = items;
  localStorage.setItem('prompts', JSON.stringify(prompts));
  renderPromptBtn();
  closePromptPanel();
};
renderPromptBtn();

// — пакет изображений: кнопка + боковая панель, генерация «все изображения × все промпты» —
let batchImages = [];
try { batchImages = JSON.parse(localStorage.getItem('batchImages') || '[]'); } catch (e) {}
if (!Array.isArray(batchImages)) batchImages = [];
let batchDraft = [];
let batchChatKey = null;
let batchBusy = 0;

function updateGoEnabled() { $('go').disabled = !chatImgKey() || !(currentImage || batchImages.filter(Boolean).length); }
function renderBatchRow() {
  const n = batchImages.filter(Boolean).length;
  $('btnBatch').textContent = n ? '🖼 Изображений: ' + n + ' — изменить' : '➕ Добавить несколько изображений';
  $('btnBatch').title = n ? 'Пакетный режим: по одному видео на каждое изображение × каждый промпт' : '';
  $('batchClear').classList.toggle('hidden', !n);
  drawChar();   // превью: сетка из N картинок или возврат к одиночному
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
  const okExt = /\.(png|jpe?g|webp)$/i;
  const list = [...files].filter(f => okExt.test(f.name));
  const skipped = files.length - list.length;
  if (skipped) alert('Пропущено файлов не в формате PNG/JPG/JPEG/WEBP: ' + skipped);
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
      alert('Не удалось загрузить ' + f.name + ': ' + e.message);
    } finally {
      batchBusy--; renderBatchGrid();
    }
  }
}
$('btnBatch').onclick = openImgPanel;
$('batchClear').onclick = () => { batchImages = []; localStorage.removeItem('batchImages'); renderBatchRow(); };
$('imgCancel').onclick = closeImgPanel;
$('imgWrap').onclick = e => { if (e.target === e.currentTarget) closeImgPanel(); };
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && !$('imgWrap').classList.contains('hidden')) closeImgPanel();
});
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
  saveChatImages();   // референсы — в память текущего чата
  updateGoEnabled();
}
$('drop').onclick = e => { if (e.target.id !== 'charClear') $('file').click(); };
$('charClear').onclick = e => { e.stopPropagation(); setImage(null); };
$('file').onchange = e => e.target.files[0] && upload(e.target.files[0]);
$('drop').ondragover = e => { e.preventDefault(); $('drop').classList.add('hover'); };
$('drop').ondragleave = () => $('drop').classList.remove('hover');
// перетаскивание на превью: одиночный режим — замена, пакетный — добавить в пакет
async function dropOnPreview(file) {
  if (!file) return;
  if (!batchImages.filter(Boolean).length) { upload(file); return; }
  if (!/\.(png|jpe?g|webp)$/i.test(file.name)) { alert('Нужен PNG/JPG/JPEG/WEBP'); return; }
  const fd = new FormData(); fd.append('file', file);
  const origin = chatImgKey();
  const images = batchImages.slice();
  try {
    const info = await api('/api/upload', { method: 'POST', body: fd, busyLabel: 'Загружаем файл…' });
    updateChatImages(origin, {images: [...images, info.name]});
  } catch (e) { alert('Ошибка загрузки: ' + e.message); }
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
  if (!file.name.toLowerCase().endsWith('.png')) { alert('Нужен PNG'); return; }
  const fd = new FormData(); fd.append('file', file);
  const origin = chatImgKey();
  try {
    const info = await api('/api/upload', { method: 'POST', body: fd, busyLabel:'Загружаем файл…' });
    updateChatImages(origin, {endImage: info.name});
  } catch (e) { alert('Ошибка загрузки: ' + e.message); }
}

async function upload(file) {
  if (!file.name.toLowerCase().endsWith('.png')) { alert('Нужен PNG'); return; }
  const fd = new FormData(); fd.append('file', file);
  const origin = chatImgKey();
  try {
    const info = await api('/api/upload', { method: 'POST', body: fd, busyLabel:'Загружаем файл…' });
    updateChatImages(origin, {image: info.name});
    loadInputs().then(() => { if (origin === chatImgKey()) $('existing').value = info.name; });
  } catch (e) { alert('Ошибка загрузки: ' + e.message); }
}

$('dice').onclick = () => { $('seed').value = Math.floor(Math.random() * 1e8); };
function syncSeed() {
  const rnd = $('seedRnd').checked;
  $('seed').disabled = rnd;
  $('dice').disabled = rnd;
}
$('seedRnd').onchange = syncSeed;
syncSeed();
let bgVal = 'green';
$('bgSeg').querySelectorAll('button').forEach(b => b.onclick = () => {
  bgVal = b.dataset.bg;
  $('bgSeg').querySelectorAll('button').forEach(x => x.classList.toggle('active', x === b));
  drawChar();
});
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
}
$('lengthSel').addEventListener('input', updLen);
updLen();
let engine = localStorage.getItem('engine') === 'wan' ? 'wan' : 'hunyuan';
let wanState = null;
function syncEngine() {
  $('engineSeg').querySelectorAll('button').forEach(b =>
    b.classList.toggle('active', b.dataset.engine === engine));
}
async function pollWan() {
  if (engine !== 'wan') return;
  try { wanState = await api('/api/wan-models', {quiet:true}); } catch (e) { return; }
  renderWan();
}
function renderWan() {
  const note = $('wanNote');
  if (engine !== 'wan') { note.classList.add('hidden'); return; }
  note.classList.remove('hidden');
  if (!wanState) { note.textContent = 'проверяю веса Wan…'; return; }
  if (!wanState.missing.length && !wanState.downloading) {
    note.textContent = '✓ веса Wan 2.2 на месте — генерация как обычно, только дольше';
    return;
  }
  if (wanState.downloading) {
    const last = wanState.lines && wanState.lines.length ? esc(wanState.lines[wanState.lines.length - 1]) : 'старт…';
    note.innerHTML = '<span class="spin"></span>качаю веса Wan (~36 ГБ): ' + last;
    return;
  }
  note.innerHTML = 'веса Wan не скачаны (' + wanState.missing.length + ' файла, ~36 ГБ). ' +
                   '<button class="btn-outlined" id="wanDl" style="padding:2px 10px;font-size:12px">⬇ Скачать</button>';
  const b = $('wanDl');
  if (b) b.onclick = async () => {
    b.disabled = true;
    try { await api('/api/wan-download', { method: 'POST' }); } catch (e) { alert(e.message); }
    pollWan();
  };
}
$('engineSeg').querySelectorAll('button').forEach(b => b.onclick = () => {
  engine = b.dataset.engine;
  localStorage.setItem('engine', engine);
  syncEngine(); renderWan();
  if (engine === 'wan') pollWan();
});
syncEngine();
setInterval(pollWan, 5000);
pollWan();
bindRange($('expStart'), $('expStartVal'), v => 'от ' + v);
bindRange($('expEnd'), $('expEndVal'), v => 'до ' + v);
bindRange($('expStride'), $('expStrideVal'), v => 'шаг ' + v + ' · ' + (24 / v).toFixed(0) + ' fps');
$('outDir').value = localStorage.getItem('outDir') || 'outputs';
$('repeatCnt').value = localStorage.getItem('repeatCnt') || '1';
$('pickDir').onclick = async () => {
  $('pickDir').disabled = true;
  $('pickDir').textContent = '⏳';
  try {
    const r = await api('/api/pick-folder', { method: 'POST' });
    if (r.path) { $('outDir').value = r.path; localStorage.setItem('outDir', r.path); }
    else { $('outDir').focus(); $('outDir').title = 'Можно ввести путь вручную, например D:\\\\MyGame\\\\anims'; }
  } catch (e) { alert('Не удалось открыть диалог: ' + e.message); }
  $('pickDir').disabled = false;
  $('pickDir').textContent = '📂';
};
$('go').onclick = async () => {
  const batchOn = batchImages.filter(Boolean).length > 0;
  const srcImages = batchOn ? batchImages.filter(Boolean) : (currentImage ? [currentImage] : []);
  if (!srcImages.length || !chatImgKey()) return;
  $('go').disabled = true;
  const outdir = $('outDir').value.trim() || 'outputs';
  localStorage.setItem('outDir', outdir);
  const customPrompts = preset === 'custom' ? prompts.filter(p => p.on !== false && (p.text || '').trim()) : [];
  if (preset === 'custom' && !customPrompts.length) {
    alert(prompts.length ? 'Все промпты отключены — включите хотя бы один чекбоксом в панели «Промпты»' : 'Нажмите «Промпты» и добавьте хотя бы один промпт');
    $('go').disabled = false; return;
  }
  const repeats = Math.min(50, Math.max(1, Math.round(+$('repeatCnt').value || 1)));
  $('repeatCnt').value = repeats;
  localStorage.setItem('repeatCnt', repeats);
  try {
    const res = await api('/api/generate', { method:'POST', busyLabel:'Добавляем в очередь…', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ image: batchOn ? undefined : currentImage, images: batchOn ? srcImages : undefined,
                             project: curProject, chat: curChat,
                             seed: $('seedRnd').checked ? Math.floor(Math.random() * 1e8) : (+$('seed').value || 0),
                             prompts: customPrompts.length ? customPrompts : undefined,
                             repeats,
                             preset, bg: bgVal, engine,
                             scale: +$('scaleSel').value / 100,
                             length: durFrames(), fps: durFrames() / +$('lengthSel').value,
                             loop: $('loopChk').checked, end_image: endImage || undefined, outdir }) });
    tab = 'queue'; syncTabs(); pollJobs();
  } catch (e) { alert(e.message); }
  updateGoEnabled();
};

function syncTabs() {
  $('tabQueue').classList.toggle('active', tab === 'queue');
  $('tabDone').classList.toggle('active', tab === 'done');
}
$('tabQueue').onclick = () => { tab = 'queue'; syncTabs(); renderJobs(); };
$('tabDone').onclick = () => { tab = 'done'; syncTabs(); renderJobs(); };
$('btnClear').onclick = async () => { await api('/api/clear', {method:'POST'}); renderJobs(); };
$('btnCancelAll').onclick = async () => {
  const n = lastJobs.filter(j => j.status === 'running').length;
  if (!n) return;
  if (!confirm('Отменить все задачи в очереди (' + n + ')? Текущая будет прервана, остальные убраны из очереди.')) return;
  try { await api('/api/cancel', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({all: true})}); }
  catch (e) { alert(e.message); }
  pollJobs();
};

let lastJobs = [];
let lastDoneCount = -1;
let jobsPolling = false;
async function pollJobs() {
  if (jobsPolling) return;
  jobsPolling = true;
  try {
    lastJobs = await api('/api/jobs', {quiet:true}); renderJobs();
    const done = lastJobs.filter(j => j.status !== 'running').length;
    if (lastDoneCount >= 0 && done !== lastDoneCount) loadRuns(true);
    lastDoneCount = done;
  } catch (e) {} finally { jobsPolling = false; }
}

let sdState = null;
async function pollShutdown() {
  try { sdState = await api('/api/shutdown', {quiet:true}); renderSd(); } catch (e) {}
}
function renderSd() {
  if (!sdState) return;
  $('sdChk').checked = !!sdState.armed && !sdState.fired;
  if (!sdState.armed && !sdState.fired) { $('sdBanner').classList.add('hidden'); return; }
  let text;
  if (sdState.fired) text = '⏻ Выключение ПК…';
  else if (sdState.at) text = '⏻ Очередь пуста — выключение ПК через ' + Math.max(0, Math.ceil(sdState.at - Date.now() / 1000)) + ' с';
  else text = sdState.running ? '⏻ ПК выключится, когда закончатся задачи очереди (в работе: ' + sdState.running + ')'
                              : '⏻ ПК выключится после завершения очереди';
  if (sdState.dry) text += ' · тест-режим: выключение отключено';
  $('sdText').textContent = text;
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
  } catch (e) { alert('Не удалось применить: ' + e.message); $('sdChk').checked = !want; return; }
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
  $('cntQueue').textContent = active.length;
  $('cntQueue').classList.toggle('zero', !active.length);
  $('btnCancelAll').classList.toggle('hidden', !active.length);
  $('cntDone').textContent = finished.length;
  $('cntDone').classList.toggle('zero', !finished.length);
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
    const meta = `${j.length ?? 97} кадров · ${+((j.fps ?? 24)).toFixed(2)} fps${j.engine === 'wan' ? ' · Wan 2.2' : ''}${j.loop ? ' · 🔁' : ''}${j.end ? ' · от→до' : ''}${j.scale && j.scale !== 1 ? ' · масштаб ' + Math.round(j.scale * 100) + '%' : ''}${j.image_n > 1 ? ' · 🖼 ' + j.image_i + '/' + j.image_n : ''}${pLbl}${j.repeat_n > 1 ? ' · повтор ' + j.repeat_i + '/' + j.repeat_n : ''} · seed: ${j.seed}`;
    const pct = j.progress && j.progress[1] ? Math.round(j.progress[0] / j.progress[1] * 100) : null;
    const elapsed = (Date.now() / 1000 - j.started);
    let stat, bar = '';
    if (j.status === 'running') {
      if (pct !== null) {
        bar = `<div class="prog"><div class="bar" style="width:${pct}%"></div></div>`;
        stat = `Генерация... ${pct}% · ${fmtEta(elapsed * (100 - pct) / Math.max(pct, 1))}`;
      } else if (j.queue_pos) {
        stat = `🕐 В очереди (позиция ${j.queue_pos})`;
      } else {
        bar = `<div class="prog"><div class="bar" style="width:8%"></div></div>`;
        stat = `<span class="spin"></span>${esc(j.node || 'Подготовка...')}`;
      }
    } else if (j.status === 'done') { stat = '✓ Готово'; }
    else if (j.status === 'cancelled') { stat = 'Отменено'; }
    else { stat = `<span class="err">${esc(j.error || 'Ошибка')}</span>`; }
    const actions = j.status === 'running'
      ? `<button class="btn-cancel" data-cancel="${j.id}">⏹ Отменить</button>`
      : (j.mp4 ? `<button class="btn-play-sm" data-play="${esc(j.mp4)}|${esc(j.run)}|${esc(j.preset)}">▶</button>
                 <button class="btn-play-sm" data-loop="${esc(j.run)}|${esc(j.preset)}">🗡</button>` : '');
    return `<div class="qrow">
      <img src="${fileUrl(j.thumb)}" loading="lazy" decoding="async" alt="">
      <div class="qmain">
        <div class="qname">${presetChip(j.preset)}<span class="ellip" title="${esc(j.run)}">${esc(j.run)}</span></div>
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

async function rerun(runName) {
  const r = lastRuns.find(x => x.name === runName);
  if (!r || !r.image) return;
  try {
    await api('/api/generate', { method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ image: r.image, seed: r.seed ?? 0, preset: r.preset || 'walk',
                             bg: r.bg || 'green', outdir: r.outdir || 'outputs', engine: r.engine || 'hunyuan',
                             project: r.project || curProject, chat: r.chat || curChat,
                             prompt: r.preset === 'custom' ? r.prompt : undefined,
                             length: r.frames || 97, fps: r.fps ?? 24, loop: !!r.loop, end_image: r.end || undefined }) });
    tab = 'queue'; syncTabs(); pollJobs();
  } catch (e) { alert(e.message); }
}

function playVideo(name, mp4, presetId) {
  $('playerTitle').innerHTML = esc(name) + (presetId ? presetChip(presetId, 'intitle') : '');
  $('playerVideo').src = fileUrl(mp4);
  $('playerVideo').poster = fileUrl(mp4.replace(/[^\\/]*\\.mp4$/, 'reference_00001_.png'));
  $('playerPath').textContent = mp4;
  $('playerOpen').onclick = () => openFolder(mp4);
  $('playerModal').classList.remove('hidden');
  $('playerVideo').play().catch(() => {});
}
document.querySelectorAll('[data-close]').forEach(b =>
  b.onclick = () => b.closest('.modal').classList.add('hidden'));
document.querySelectorAll('.modal').forEach(m =>
  m.addEventListener('click', e => { if (e.target === m && m.id !== 'setupModal' && m.id !== 'pinModal') m.classList.add('hidden'); }));
$('btnHelp').onclick = () => $('helpModal').classList.remove('hidden');
$('btnSettings').onclick = async () => {
  $('settingsModal').classList.remove('hidden');
  $('settingsBody').textContent = 'Проверяю ComfyUI…';
  const si = await fetch(BASE + '/api/server-info').then(r => r.ok ? r.json() : {}).catch(() => ({}));
  const st = await api('/api/comfy-status').catch(() => ({ ok: false }));
  const comfy = st.ok ? '✓ запущен (v' + esc(st.version) + ')' : '✗ не запущен — выполните start-comfyui.ps1';
  $('settingsBody').innerHTML =
    'ComfyUI: ' + comfy + '<br>' +
    'UI: start-ui.ps1 · http://127.0.0.1:8788<br>' +
    'Персонажи: inputs\\ · Результаты: outputs\\<br>' +
    'Пресеты: workflows\\prompts\\*.txt (свой пресет = новый txt-файл)' +
    '<br><br><button class="btn-ghost" id="switchSrv" style="padding:5px 10px">🔄 Сменить компьютер генерации</button>' +
    (si.pin_value ? '<br><br>PIN для подключения с других устройств: <b style="font-size:20px;letter-spacing:3px">' + esc(si.pin_value) + '</b> ' +
      '<button class="btn-ghost" id="pinRotate" style="padding:5px 10px">🔄 Обновить</button>' +
      '<div class="note" style="margin-top:6px">PIN виден только с этого компьютера. После обновления подключённые устройства спросят новый PIN.</div>' : '');
  const sw = document.getElementById('switchSrv');
  if (sw) sw.onclick = () => { localStorage.removeItem('srvBase'); location.reload(); };
  const rot = document.getElementById('pinRotate');
  if (rot) rot.onclick = async () => {
    try { await api('/api/pin/rotate', {method:'POST'}); $('btnSettings').click(); $('btnSettings').click(); }
    catch (e) { alert(e.message); }
  };
};

async function selectRun(run, presetHint) {
  selected = run;
  selectedBg = lastRuns.find(r => r.name === run)?.bg || 'green';
  $('loopPanel').classList.remove('hidden');
  $('loopRunName').textContent = run;
  $('expResult').classList.add('hidden');
  $('expStatus').textContent = '';
  $('loopPanel').scrollIntoView({ behavior: 'smooth', block: 'start' });
  const frames = lastRuns.find(r => r.name === run)?.frames ?? 97;
  const runDir = lastRuns.find(r => r.name === run)?.dir || ('outputs/' + run);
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
    $('loopSuggest').innerHTML = '🔁 Видео сгенерировано с привязкой последнего кадра к первому. ' +
      'Сравните пару: если позы совпадают достаточно — экспортируйте весь диапазон. ' +
      '<span class="spin"></span>Ищу и внутренний цикл…';
    try {
      const s = await api('/api/loop?run=' + encodeURIComponent(run), {busyLabel:'Ищем цикл…'});
      $('loopSuggest').innerHTML = '🔁 Видео сгенерировано с привязкой последнего кадра к первому. ' +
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
                             bg: selectedBg || 'green' }) });
    $('expStatus').textContent = `Готово: ${res.frames} кадров, ${res.fps} fps`;
    $('expLoopVideo').src = fileUrl(res.loopmp4);
    $('expPreview').src = fileUrl(res.preview);
    $('expAtlas').src = fileUrl(res.atlas);
    $('expPath').textContent = res.dir;
    $('expOpen').onclick = () => openFolder(res.dir);
    $('expResult').classList.remove('hidden');
  } catch (e) {
    $('expStatus').innerHTML = `<span class="err">${esc(e.message)}</span>`;
  }
  $('expGo').disabled = false;
};

let setupTimer = null;
async function checkSetup() {
  let r;
  try { r = await api('/api/readiness', {quiet:true}); } catch (e) { return; }
  if (r.comfy_starting) return;  // ComfyUI поднимается автоматически — окно настройки не нужно
  const allOk = r.all_models_ok && r.comfy_dir && r.server_up && r.deps && r.kitchen && r.custom_node;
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
  const allOk = r && r.all_models_ok && r.comfy_dir && r.server_up && r.deps && r.kitchen && r.custom_node;
  if (allOk && st && !st.running && !st.error) {
    $('setupModal').classList.add('hidden');
    clearInterval(setupTimer); setupTimer = null;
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
    : `${overall}% · ${fmtSetupBytes(current)} из ${fmtSetupBytes(total)}`;
  const items = visible.map(item => {
    const pct = Number(item.total) > 0 ? Math.max(0, Math.min(100, Number(item.percent || 0))) : null;
    const active = item.status === 'downloading' || item.status === 'verifying';
    const labels = {queued:'В очереди', downloading:pct === null ? 'Загрузка…' : `${Math.round(pct)}%`,
      verifying:'Проверка SHA-256', done:'Готово', error:'Ошибка'};
    const icon = item.status === 'done' ? '✓' : item.status === 'error' ? '!' : active ? '↓' : '·';
    const amount = item.status === 'downloading' && pct !== null
      ? `${fmtSetupBytes(item.current)} из ${fmtSetupBytes(item.total)}` : labels[item.status] || '';
    return `<div class="setup-item ${active ? 'active' : ''} ${item.status || 'queued'} ${pct === null && active ? 'indeterminate' : ''}">
      <div class="setup-item-top"><span class="setup-item-icon">${icon}</span>
        <span class="setup-item-name">${esc(setupFriendlyName(item))}</span>
        <span class="setup-item-state">${esc(amount)}</span></div>
      <div class="setup-item-track"><span class="setup-item-fill" style="width:${pct === null ? 38 : pct}%"></span></div>
      ${item.file && item.file !== item.name ? `<div class="setup-item-file">${esc(item.file)}</div>` : ''}
    </div>`;
  }).join('');
  const hidden = Math.max(0, completed.length - Math.min(completed.length, 3));
  return `<div class="setup-progress">
    <div class="setup-progress-head"><span class="setup-progress-title">Загрузка компонентов</span>
      <span class="setup-progress-summary">${summary}</span></div>
    <div class="setup-overall ${overall === null && st && st.running ? 'indeterminate' : ''}"><span style="width:${overall === null ? 38 : overall}%"></span></div>
    <div class="setup-items">${items}${hidden ? `<div class="note">Ещё ${hidden} уже загружено</div>` : ''}</div>
  </div>`;
}
function renderSetup(r, st) {
  const chipOk = '<span class="chip">✓</span>';
  const chipNo = '<span class="chip one">✗</span>';
  const chipRun = '<span class="chip one"><span class="spin"></span></span>';
  const stStep = id => st && st.steps[id];
  const rowState = (id, ok) => stStep(id) === 'run' ? chipRun : (stStep(id) === 'ok' || ok) ? chipOk : chipNo;
  const missingModels = r.models.filter(m => !m.ok);
  const modelsCell = !missingModels.length ? chipOk
    : (st && st.steps.models === 'run') ? chipRun
    : `<span class="chip one">${missingModels.length} из 5 отсутствуют</span>`;
  const depsRunning = stStep('torch') === 'run' || stStep('deps') === 'run';
  const depsState = depsRunning ? chipRun : ((r.deps && r.kitchen) ? chipOk : chipNo);
  const comfyStarting = r.comfy_starting && !r.server_up;
  const rows = [
    ['Python-окружение (.venv)', chipOk],
    ['Git', r.git ? chipOk : '<span class="chip one">не найден — установите с git-scm.com</span>'],
    ['ComfyUI (runtime/)', rowState('clone', r.comfy_dir)],
    ['Зависимости Python (PyTorch и др.)', depsState],
    ['Узел зацикливания', r.custom_node ? chipOk : chipNo],
    ['Модели (21,5 ГБ)', modelsCell],
    ['Сервер ComfyUI', comfyStarting ? chipRun + ' запускаем…' : rowState('server', r.server_up)],
  ].map(x => `<tr><td style="padding:5px 0">${x[0]}</td><td style="text-align:right">${x[1]}</td></tr>`).join('');
  let body = `<table style="width:100%;border-collapse:collapse;font-size:13.5px">${rows}</table>`;
  body += renderSetupDownloads(st);
  const allOk = r.all_models_ok && r.comfy_dir && r.server_up && r.deps && r.kitchen && r.custom_node;
  if (!allOk && comfyStarting) {
    body += `<div class="mrow"><span class="note">Запускаем ComfyUI (до минуты) — окно закроется само, ничего доустанавливать не нужно.</span></div>`;
  } else if (!allOk) {
    body += `<div class="mrow"><span class="note">${st && st.step ? esc(st.step) : 'Недостающее установится автоматически; можно свернуть окно — установка продолжится.'}</span>
      <button class="btn-primary" id="setupRun" ${st && st.running ? 'disabled' : ''}>${st && st.running ? 'Установка…' : (st && st.error ? 'Повторить' : 'Установить всё недостающее')}</button></div>`;
  }
  if (st && st.running) body += `<details class="setup-log"><summary>Технический журнал</summary><pre>${esc((st.lines || []).slice(-14).join('\\n'))}</pre></details>`;
  if (st && st.error) body += `<div class="qstat"><span class="err" style="white-space:pre-wrap">${esc(st.error)}</span></div>`;
  $('setupBody').innerHTML = body;
  const btn = document.getElementById('setupRun');
  if (btn) btn.onclick = async () => { btn.disabled = true; btn.textContent = 'Установка…';
    try { await api('/api/setup/run', {method:'POST'}); } catch (e) { alert(e.message); btn.disabled = false; } };
}
async function initServerBadge() {
  try {
    const r = await fetch(BASE + '/api/server-info').then(x => x.ok ? x.json() : null);
    if (!r) return;
    REMOTE = r.remote_client;
    const b = $('srvBadge');
    b.classList.remove('hidden');
    const gpu = r.gpu ? String(r.gpu).replace(/^cuda:\d+ /, '').replace('NVIDIA GeForce ', '').split(' : ')[0] : '';
    b.innerHTML = `<span class="dot2${r.comfy ? '' : ' off'}"></span>` +
      `${esc(r.name)}${gpu ? ' · ' + esc(gpu) + ' · ' + r.vram_total_gb + ' GB' : ''}`;
    b.title = (r.comfy ? 'ComfyUI готов' : 'ComfyUI не отвечает') + (r.models_ok ? ' · модели на месте' : ' · модели не найдены');
  } catch (e) {}
}
function initModeChooser() {
  if (localStorage.getItem('srvBase') !== null) return Promise.resolve();
  $('modeModal').classList.remove('hidden');
  $('modeHost').value = (location.hostname === '127.0.0.1' || location.hostname === 'localhost')
    ? '' : location.hostname;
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
          '<div class="note" style="margin:6px 0 10px">Запишите его — потом он в ⚙ Настройках и обновляется кнопкой 🔄.</div>' +
          '<button class="btn-primary" id="modeLocalGo">Понятно, продолжить</button>';
        document.getElementById('modeLocal').appendChild(box);
        document.getElementById('modeLocalGo').onclick = go;
        box.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    };
    $('modeScan').onclick = async () => {
      $('modeScan').disabled = true;
      $('modeScan').textContent = '🔍 Ищем…';
      $('scanResults').innerHTML = '';
      busyShow('Ищем компьютеры в сети…');
      try {
        const r = await fetch(BASE + '/api/scan', {method:'POST'}).then(x => x.ok ? x.json() : null);
        if (!r) throw new Error('HTTP ошибка');
        $('scanResults').innerHTML = (r.servers || []).map(sv =>
          `<button class="scanrow" data-svip="${esc(sv.ip)}">
            <span class="sn">${sv.self ? 'Этот сервер · ' : ''}${esc(sv.name)}</span>
            <span class="si">${esc(sv.ip)}${sv.gpu ? ' · ' + esc(String(sv.gpu).split(' : ')[0].replace('NVIDIA GeForce ', '')) : ''}${sv.pin ? ' · 🔒' : ''}</span>
          </button>`).join('') ||
          '<div class="note" style="margin-top:6px">Ничего не найдено. Проверьте, что на ПК запущен сервер и открыт порт (open-lan.ps1), или введите IP вручную.</div>';
        $('scanResults').querySelectorAll('[data-svip]').forEach(b => b.onclick = () => {
          $('modeHost').value = b.dataset.svip;
          $('modeConnect').click();
        });
      } catch (e) { $('modeErr').textContent = 'Сканирование не удалось: ' + e.message; }
      busyHide();
      $('modeScan').disabled = false;
      $('modeScan').textContent = '🔍 Найти компьютеры в сети';
    };
    $('modeConnect').onclick = async () => {
      const host = $('modeHost').value.trim().replace(/^https?:\/\//, '').replace(/:\d+$/, '');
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
    const si = await fetch(BASE + '/api/server-info', {headers: authToken ? {'X-Auth': authToken} : {}}).then(r => r.ok ? r.json() : null).catch(() => null);
    if (si && si.pin && !si.pin_ok) {
      await new Promise(res => {
        askPin();
        const t = setInterval(() => {
          if ($('pinModal').classList.contains('hidden')) { clearInterval(t); res(); }
        }, 300);
      });
    }
  })
  .then(() => { markBooted(); checkSetup(); loadPresets(); loadInputs(); pollJobs(); setInterval(pollJobs, 1500); pollShutdown(); setInterval(pollShutdown, 1500); setInterval(renderSd, 1000); setInterval(initServerBadge, 15000); loadTree().then(() => loadRuns()); });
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
    app.router.add_post('/api/chat-delete', handle_chat_delete)
    app.router.add_post('/api/chats', handle_chat_create)
    app.router.add_post('/api/rename', handle_rename)
    app.router.add_get('/api/inputs', handle_inputs)
    app.router.add_get('/api/presets', handle_presets)
    app.router.add_post('/api/upload', handle_upload)
    app.router.add_post('/api/generate', handle_generate)
    app.router.add_get('/api/wan-models', handle_wan_models)
    app.router.add_post('/api/wan-download', handle_wan_download)
    app.router.add_get('/api/jobs', handle_jobs)
    app.router.add_post('/api/cancel', handle_cancel)
    app.router.add_post('/api/clear', handle_clear)
    app.router.add_get('/api/shutdown', handle_shutdown)
    app.router.add_post('/api/shutdown', handle_shutdown)
    app.router.add_post('/api/run-delete', handle_run_delete)
    app.router.add_post('/api/chat-clear', handle_chat_clear)
    app.router.add_post('/api/run-move', handle_run_move)
    app.router.add_post('/api/fav', handle_fav)
    app.router.add_post('/api/pick-folder', handle_pick_folder)
    app.router.add_get('/api/comfy-status', handle_comfy_status)
    app.router.add_get('/api/runs', handle_runs)
    app.router.add_get('/api/loop', handle_loop)
    app.router.add_post('/api/export', handle_export)
    app.router.add_post('/api/open', handle_open)
    app.router.add_get('/files', handle_file)
    app.on_startup.append(on_startup)
    app.middlewares.append(cors_middleware)
    app.middlewares.append(auth_middleware)
    print(f'UI: http://127.0.0.1:{PORT}', flush=True)
    print(f'UI: http://127.0.0.1:{PORT} (LAN: http://{socket.gethostbyname(socket.gethostname())}:{PORT})', flush=True)
    print(f'PIN для подключения из сети: {ensure_pin()}', flush=True)
    web.run_app(app, host='0.0.0.0', port=PORT, print=None)

if __name__ == '__main__':
    main()
