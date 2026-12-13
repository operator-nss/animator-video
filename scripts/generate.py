"""Run a local video I2V job (Hunyuan, Wan 2.2/2.1, LTX-Video, or custom Hugging Face models)."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import time
import urllib.request

from PIL import Image
from models import get_model, FAMILY_INFO

ROOT = Path(__file__).resolve().parents[1]
PRESETS = sorted(p.stem for p in (ROOT / 'workflows/prompts').glob('*.txt'))
CANVAS = 480      # model-facing square canvas
DRAFT_CANVAS = 320  # fast draft canvas (~2.25x fewer pixels per frame)
FIT = CANVAS - 32  # source fits into this box, >=16 px margin on every side
CHROMA = {'green': 0x00FF00, 'blue': 0x0000FF, 'magenta': 0xFF00FF}
CHROMA_TEXT = {'green': 'green RGB(0,255,0)', 'blue': 'blue RGB(0,0,255)', 'magenta': 'magenta RGB(255,0,255)'}
VIEW_POSE = {
    'auto': 'maintaining the exact facing direction and angle from the reference image for the entire shot',
    'front': 'facing directly toward the camera for the entire shot',
    'side': 'in a strict side profile view facing the same direction as the reference image for the entire shot',
    'iso': 'in a consistent 3/4 isometric angle matching the reference image for the entire shot',
    'top': 'seen strictly from a top-down overhead view matching the reference image for the entire shot',
}
VIEW_CAMERA = {
    'auto': 'Fixed orthographic-like camera matching the reference angle',
    'front': 'Fixed front orthographic-like view',
    'side': 'Fixed 2D side-view orthographic camera',
    'iso': 'Fixed 3/4 isometric orthographic camera',
    'top': 'Fixed top-down overhead orthographic camera',
}
STABILITY_TAIL = (
    'Preserve the exact character identity, silhouette, face, details, proportions, colors and textures. '
    'The entire character remains fully visible and centered at a constant scale. '
    '{view_camera}, stationary camera, no zoom or rotation. '
    'Plain static background, no new objects, no ground shadows, constant lighting.'
)
# Appended to user-written prompts so chroma keying keeps working.
CHROMA_TAIL = {
    c: 'The background remains perfectly uniform solid chroma-key ' + t +
    ', without shadows, gradients, scenery or lighting changes. Keep a clear margin around the character throughout the movement.'
    for c, t in CHROMA_TEXT.items()
}


def compose_prompt(text, bg='green', view='auto', stabilize=False, append_chroma=True):
    """Expand {chroma}/{view_pose}/{view_camera} placeholders and optionally append stability + chroma tails."""
    v = view if view in VIEW_POSE else 'auto'
    b = bg if bg in CHROMA_TEXT else 'green'
    out = str(text or '').strip()
    out = out.replace('{chroma}', CHROMA_TEXT[b])
    out = out.replace('{view_pose}', VIEW_POSE[v])
    out = out.replace('{view_camera}', VIEW_CAMERA[v])
    if stabilize:
        stab = STABILITY_TAIL.replace('{view_camera}', VIEW_CAMERA[v])
        if 'preserve the exact character identity' not in out.lower():
            out = (out + ' ' + stab).strip()
    if append_chroma and 'chroma-key' not in out.lower():
        out = (out + ' ' + CHROMA_TAIL[b]).strip()
    return out


def request(base, path, data=None):
    encoded = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(base + path, data=encoded, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)


def fit_box(width, height, canvas_size=CANVAS):
    fit_size = max(64, round(canvas_size * FIT / CANVAS))
    scale = min(fit_size / width, fit_size / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def node(kind, **inputs):
    return {'class_type': kind, 'inputs': inputs}


# Стандартный негатив официального шаблона Wan 2.2 — модель обучена именно с ним
WAN_NEGATIVE = ('色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，'
                'JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，'
                '形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走')

LTX_NEGATIVE = 'low quality, worst quality, deformed, distorted, disfigured, motion smear, motion artifacts, fused fingers, bad anatomy, weird hand, ugly'


def _unet_loader(filename, weight_dtype='default'):
    if str(filename).lower().endswith('.gguf'):
        return node('UnetLoaderGGUF', unet_name=filename)
    return node('UNETLoader', unet_name=filename, weight_dtype=weight_dtype or 'default')


def _chain_loras(nodes, model_ref, loras, start_id=101, target_filter=None):
    """Chain LoraLoaderModelOnly nodes onto model_ref when LoRAs are attached.

    When target_filter is 'high' or 'low' (for Wan 2.2 MoE), LoRAs specifying
    target='high' or target='low' are only applied to their matching UNet branch.
    """
    cur = model_ref
    nid = start_id
    for lr in loras or []:
        if not isinstance(lr, dict) or not lr.get('name'):
            continue
        target = str(lr.get('target') or '').strip().lower()
        if target_filter and target in ('high', 'low') and target != target_filter:
            continue
        strength = float(lr.get('strength', 1.0))
        if strength == 0:
            continue
        nodes[str(nid)] = node('LoraLoaderModelOnly', model=cur, lora_name=lr['name'], strength_model=strength)
        cur = [str(nid), 0]
        nid += 1
    return cur


def _role_file(spec, role, default=''):
    for f in (spec.get('files') or []):
        if f.get('role') == role and f.get('name'):
            return f['name']
    return default


def canvas_prep(image, end_image, name, seed, bg, scale, canvas_size=CANVAS):
    """Общая для всех движков подготовка квадратного холста (480×480 или 320×320 в черновике):
    PNG на хромакей-подложке, вписывание с зумом и центрирование; конечный кадр — тем же масштабом."""
    chroma = CHROMA[bg]
    with Image.open(ROOT / 'runtime/ComfyUI/input' / image) as source:
        width, height = source.size
    fit_w, fit_h = fit_box(width, height, canvas_size)
    # User zoom relative to the auto-fit box; capped by the canvas so edges never clip
    fit_w, fit_h = min(canvas_size, max(1, round(fit_w * scale))), min(canvas_size, max(1, round(fit_h * scale)))
    x, y = (canvas_size - fit_w) // 2, (canvas_size - fit_h) // 2
    nodes = {
        '5': node('LoadImage', image=image),
        '16': node('InvertMask', mask=['5', 1]),
        '17': node('EmptyImage', width=width, height=height, batch_size=1, color=chroma),
        '18': node('ImageCompositeMasked', destination=['17', 0], source=['5', 0], mask=['16', 0], x=0, y=0, resize_source=False),
        '19': node('ImageScale', image=['18', 0], upscale_method='lanczos', width=fit_w, height=fit_h, crop='disabled'),
        '20': node('EmptyImage', width=canvas_size, height=canvas_size, batch_size=1, color=chroma),
        '21': node('ImageCompositeMasked', destination=['20', 0], source=['19', 0], x=x, y=y, resize_source=False),
        '22': node('SaveImage', images=['21', 0], filename_prefix=f'{name}-{seed}/reference'),
    }
    end_ref = None
    if end_image:
        with Image.open(ROOT / 'runtime/ComfyUI/input' / end_image) as source:
            end_w, end_h = source.size
        # Same scale as the start image, so a pair keeps the object's true relative size
        fit_size = max(64, round(canvas_size * FIT / CANVAS))
        fit_scale = min(fit_size / width, fit_size / height)
        end_fit_w, end_fit_h = min(canvas_size, max(1, round(end_w * fit_scale * scale))), min(canvas_size, max(1, round(end_h * fit_scale * scale)))
        end_x, end_y = (canvas_size - end_fit_w) // 2, (canvas_size - end_fit_h) // 2
        nodes.update({
            '23': node('LoadImage', image=end_image),
            '24': node('InvertMask', mask=['23', 1]),
            '25': node('EmptyImage', width=end_w, height=end_h, batch_size=1, color=chroma),
            '26': node('ImageCompositeMasked', destination=['25', 0], source=['23', 0], mask=['24', 0], x=0, y=0, resize_source=False),
            '27': node('ImageScale', image=['26', 0], upscale_method='lanczos', width=end_fit_w, height=end_fit_h, crop='disabled'),
            '28': node('EmptyImage', width=canvas_size, height=canvas_size, batch_size=1, color=chroma),
            '29': node('ImageCompositeMasked', destination=['28', 0], source=['27', 0], x=end_x, y=end_y, resize_source=False),
            '30': node('SaveImage', images=['29', 0], filename_prefix=f'{name}-{seed}/reference-end'),
        })
        end_ref = ['29', 0]
    return nodes, end_ref


def _substitute_placeholders(obj, mapping):
    if isinstance(obj, dict):
        return {k: _substitute_placeholders(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute_placeholders(v, mapping) for v in obj]
    if isinstance(obj, str):
        if obj in mapping:
            return mapping[obj]
        out = obj
        for key, val in mapping.items():
            if key in out:
                out = out.replace(key, str(val))
        return out
    return obj


def _resolve_model_spec(engine, model_spec=None):
    if isinstance(model_spec, dict) and model_spec.get('family'):
        return model_spec
    found = get_model(engine)
    if found:
        return found
    if engine == 'wan':
        return get_model('wan')
    return get_model('hunyuan')


def workflow(image, prompt, seed, name, bg='green', length=97, fps=24, loop=False,
             end_image=None, scale=1.0, engine='hunyuan', model_spec=None, loras=None, negative=None, draft=False):
    if (length - 1) % 4 or not 9 <= length <= 16384:
        raise ValueError('length must be 4k+1 frames (49, 97, 121, ...)')
    if not 0.2 <= scale <= 1.25:
        raise ValueError('scale must be between 0.2 and 1.25')

    spec = _resolve_model_spec(engine, model_spec)
    family = spec.get('family') or ('wan22_moe' if engine == 'wan' else 'hunyuan')
    defaults = FAMILY_INFO.get(family, {}).get('default_params', {})
    params = {**defaults, **(spec.get('params') or {})}
    active_loras = list(spec.get('loras') or [])
    if loras:
        seen_names = {lr.get('name') for lr in active_loras}
        for lr in loras:
            if isinstance(lr, dict) and lr.get('name') and lr['name'] not in seen_names:
                active_loras.append(lr)
                seen_names.add(lr['name'])

    canvas_size = DRAFT_CANVAS if draft else CANVAS
    prep, end_ref = canvas_prep(image, end_image, name, seed, bg, scale, canvas_size=canvas_size)
    end_input = end_ref or (['21', 0] if loop else None)

    steps = int(params.get('steps') or 20)
    if draft and steps > 6:
        steps = max(4, round(steps * 0.65))
    cfg = float(params.get('cfg') if params.get('cfg') is not None else 4.0)
    shift = float(params.get('shift') if params.get('shift') is not None else 8.0)
    sampler = str(params.get('sampler') or 'euler')
    scheduler = str(params.get('scheduler') or 'simple')
    weight_dtype = str(params.get('weight_dtype') or 'default')
    neg_custom = str(negative).strip() if negative is not None else ''

    if family == 'custom_workflow':
        wf = copy.deepcopy(spec.get('workflow_json') or {})
        if not isinstance(wf, dict) or not wf:
            raise ValueError('У модели не задан workflow_json')
        mapping = {
            '{{IMAGE}}': image,
            '{{END_IMAGE}}': end_image or image,
            '{{PROMPT}}': prompt,
            '{{NEGATIVE}}': neg_custom,
            '{{SEED}}': seed,
            '{{LENGTH}}': length,
            '{{FPS}}': fps,
            '{{WIDTH}}': canvas_size,
            '{{HEIGHT}}': canvas_size,
            '{{STEPS}}': steps,
            '{{PREFIX}}': f'{name}-{seed}',
            '{{UNET}}': _role_file(spec, 'unet') or _role_file(spec, 'unet_high') or _role_file(spec, 'checkpoint'),
            '{{UNET_HIGH}}': _role_file(spec, 'unet_high') or _role_file(spec, 'unet'),
            '{{UNET_LOW}}': _role_file(spec, 'unet_low') or _role_file(spec, 'unet'),
            '{{CHECKPOINT}}': _role_file(spec, 'checkpoint'),
            '{{CLIP}}': _role_file(spec, 'text_encoder'),
            '{{CLIP2}}': _role_file(spec, 'text_encoder2'),
            '{{VAE}}': _role_file(spec, 'vae'),
            '{{CLIP_VISION}}': _role_file(spec, 'clip_vision'),
            '{{LORA}}': active_loras[0]['name'] if active_loras else '',
        }
        wf = _substitute_placeholders(wf, mapping)
        # Merge canvas prep nodes if they don't overwrite user nodes
        merged = {**prep}
        merged.update(wf)
        return merged

    if family == 'wan22_moe':
        # Wan 2.2 14B FLF2V: high-noise (0..half) + low-noise (half..steps)
        unet_high = _role_file(spec, 'unet_high', 'wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors')
        unet_low = _role_file(spec, 'unet_low', 'wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors')
        clip_name = _role_file(spec, 'text_encoder', 'umt5_xxl_fp8_e4m3fn_scaled.safetensors')
        vae_name = _role_file(spec, 'vae', 'wan_2.1_vae.safetensors')
        split_step = max(1, steps // 2)
        i2v = node('WanFirstLastFrameToVideo', positive=['32', 0], negative=['33', 0], vae=['34', 0],
                   width=canvas_size, height=canvas_size, length=length, batch_size=1, start_image=['21', 0])
        if end_input:
            i2v['inputs']['end_image'] = end_input
        graph = {
            **prep,
            '31': node('CLIPLoader', clip_name=clip_name, type='wan', device='default'),
            '32': node('CLIPTextEncode', clip=['31', 0], text=prompt),
            '33': node('CLIPTextEncode', clip=['31', 0], text=(neg_custom + ', ' + WAN_NEGATIVE) if neg_custom else WAN_NEGATIVE),
            '34': node('VAELoader', vae_name=vae_name),
            '35': i2v,
            '36': _unet_loader(unet_high, weight_dtype),
            '37': _unet_loader(unet_low, weight_dtype),
        }
        high_ref = _chain_loras(graph, ['36', 0], active_loras, start_id=101, target_filter='high')
        low_ref = _chain_loras(graph, ['37', 0], active_loras, start_id=121, target_filter='low')
        graph.update({
            '38': node('ModelSamplingSD3', model=high_ref, shift=shift),
            '39': node('ModelSamplingSD3', model=low_ref, shift=shift),
            '40': node('KSamplerAdvanced', model=['38', 0], add_noise='enable', noise_seed=seed, steps=steps, cfg=cfg,
                       sampler_name=sampler, scheduler=scheduler, start_at_step=0, end_at_step=split_step,
                       return_with_leftover_noise='enable', positive=['35', 0], negative=['35', 1], latent_image=['35', 2]),
            '41': node('KSamplerAdvanced', model=['39', 0], add_noise='disable', noise_seed=0, steps=steps, cfg=cfg,
                       sampler_name=sampler, scheduler=scheduler, start_at_step=split_step, end_at_step=10000,
                       return_with_leftover_noise='disable', positive=['35', 0], negative=['35', 1], latent_image=['40', 0]),
            '42': node('VAEDecodeTiled', samples=['41', 0], vae=['34', 0], tile_size=256, overlap=64, temporal_size=4096, temporal_overlap=8),
            '43': node('SaveImage', images=['42', 0], filename_prefix=f'{name}-{seed}/frame'),
            '44': node('CreateVideo', images=['42', 0], fps=fps),
            '45': node('SaveVideo', video=['44', 0], filename_prefix=f'{name}-{seed}/walk', format='mp4', **{'format.codec': 'h264'}),
        })
        return graph

    if family == 'wan22_5b':
        unet_name = _role_file(spec, 'unet', 'wan2.2_ti2v_5B_fp16.safetensors')
        clip_name = _role_file(spec, 'text_encoder', 'umt5_xxl_fp8_e4m3fn_scaled.safetensors')
        vae_name = _role_file(spec, 'vae', 'wan2.2_vae.safetensors')
        graph = {
            **prep,
            '31': node('CLIPLoader', clip_name=clip_name, type='wan', device='default'),
            '32': node('CLIPTextEncode', clip=['31', 0], text=prompt),
            '33': node('CLIPTextEncode', clip=['31', 0], text=(neg_custom + ', ' + WAN_NEGATIVE) if neg_custom else WAN_NEGATIVE),
            '34': node('VAELoader', vae_name=vae_name),
            '35': node('Wan22ImageToVideoLatent', vae=['34', 0], width=canvas_size, height=canvas_size,
                       length=length, batch_size=1, start_image=['21', 0]),
            '36': _unet_loader(unet_name, weight_dtype),
        }
        model_ref = _chain_loras(graph, ['36', 0], active_loras, start_id=101)
        graph.update({
            '38': node('ModelSamplingSD3', model=model_ref, shift=shift),
            '40': node('KSampler', model=['38', 0], seed=seed, steps=steps, cfg=cfg,
                       sampler_name=sampler, scheduler=scheduler,
                       positive=['32', 0], negative=['33', 0], latent_image=['35', 0], denoise=1),
            '42': node('VAEDecodeTiled', samples=['40', 0], vae=['34', 0], tile_size=256, overlap=64, temporal_size=4096, temporal_overlap=8),
            '43': node('SaveImage', images=['42', 0], filename_prefix=f'{name}-{seed}/frame'),
            '44': node('CreateVideo', images=['42', 0], fps=fps),
            '45': node('SaveVideo', video=['44', 0], filename_prefix=f'{name}-{seed}/walk', format='mp4', **{'format.codec': 'h264'}),
        })
        return graph

    if family == 'wan21':
        unet_name = _role_file(spec, 'unet') or _role_file(spec, 'unet_high') or _role_file(spec, 'checkpoint')
        if not unet_name:
            raise ValueError('Не указан основной файл модели (UNet) для Wan I2V')
        clip_name = _role_file(spec, 'text_encoder', 'umt5_xxl_fp8_e4m3fn_scaled.safetensors')
        vae_name = _role_file(spec, 'vae', 'wan_2.1_vae.safetensors')
        clip_vision = _role_file(spec, 'clip_vision', '')
        i2v = node('WanFirstLastFrameToVideo', positive=['32', 0], negative=['33', 0], vae=['34', 0],
                   width=canvas_size, height=canvas_size, length=length, batch_size=1, start_image=['21', 0])
        if end_input:
            i2v['inputs']['end_image'] = end_input
        graph = {
            **prep,
            '31': node('CLIPLoader', clip_name=clip_name, type='wan', device='default'),
            '32': node('CLIPTextEncode', clip=['31', 0], text=prompt),
            '33': node('CLIPTextEncode', clip=['31', 0], text=(neg_custom + ', ' + WAN_NEGATIVE) if neg_custom else WAN_NEGATIVE),
            '34': node('VAELoader', vae_name=vae_name),
            '35': i2v,
            '36': _unet_loader(unet_name, weight_dtype),
        }
        if clip_vision:
            graph['46'] = node('CLIPVisionLoader', clip_name=clip_vision)
            graph['47'] = node('CLIPVisionEncode', clip_vision=['46', 0], image=['21', 0], crop='center')
            graph['35']['inputs']['clip_vision_start_image'] = ['47', 0]
        model_ref = _chain_loras(graph, ['36', 0], active_loras, start_id=101)
        graph.update({
            '38': node('ModelSamplingSD3', model=model_ref, shift=shift),
            '40': node('KSampler', model=['38', 0], seed=seed, steps=steps, cfg=cfg,
                       sampler_name=sampler, scheduler=scheduler,
                       positive=['35', 0], negative=['35', 1], latent_image=['35', 2], denoise=1),
            '42': node('VAEDecodeTiled', samples=['40', 0], vae=['34', 0], tile_size=256, overlap=64, temporal_size=4096, temporal_overlap=8),
            '43': node('SaveImage', images=['42', 0], filename_prefix=f'{name}-{seed}/frame'),
            '44': node('CreateVideo', images=['42', 0], fps=fps),
            '45': node('SaveVideo', video=['44', 0], filename_prefix=f'{name}-{seed}/walk', format='mp4', **{'format.codec': 'h264'}),
        })
        return graph

    if family == 'ltxv':
        ckpt_name = _role_file(spec, 'checkpoint', '')
        unet_name = _role_file(spec, 'unet', '')
        clip_name = _role_file(spec, 'text_encoder', 't5xxl_fp8_e4m3fn_scaled.safetensors')
        vae_name = _role_file(spec, 'vae', '')
        # LTXV requires 8k+1 frame length
        ltx_length = ((length - 1 + 7) // 8) * 8 + 1
        graph = {**prep}
        if ckpt_name:
            graph['51'] = node('CheckpointLoaderSimple', ckpt_name=ckpt_name)
            model_ref = ['51', 0]
            vae_ref = ['51', 2]
        elif unet_name:
            graph['51'] = _unet_loader(unet_name, weight_dtype)
            model_ref = ['51', 0]
            if not vae_name:
                raise ValueError('Для LTX-Video без чекпоинта нужен файл VAE')
            graph['62'] = node('VAELoader', vae_name=vae_name)
            vae_ref = ['62', 0]
        else:
            raise ValueError('Не указан чекпоинт или UNet для LTX-Video')
        if vae_name and ckpt_name:
            graph['62'] = node('VAELoader', vae_name=vae_name)
            vae_ref = ['62', 0]
        graph['52'] = node('CLIPLoader', clip_name=clip_name, type='ltxv', device='default')
        model_ref = _chain_loras(graph, model_ref, active_loras, start_id=101)
        graph.update({
            '53': node('CLIPTextEncode', clip=['52', 0], text=prompt),
            '54': node('CLIPTextEncode', clip=['52', 0], text=(neg_custom + ', ' + LTX_NEGATIVE) if neg_custom else LTX_NEGATIVE),
            '55': node('LTXVConditioning', positive=['53', 0], negative=['54', 0], frame_rate=float(fps)),
            '56': node('LTXVImgToVideo', positive=['55', 0], negative=['55', 1], vae=vae_ref,
                       image=['21', 0], width=canvas_size, height=canvas_size, length=ltx_length, batch_size=1, strength=1.0),
            '57': node('KSampler', model=model_ref, seed=seed, steps=steps, cfg=cfg,
                       sampler_name=sampler, scheduler=scheduler,
                       positive=['56', 0], negative=['56', 1], latent_image=['56', 2], denoise=1),
            '58': node('VAEDecode', samples=['57', 0], vae=vae_ref),
            '59': node('SaveImage', images=['58', 0], filename_prefix=f'{name}-{seed}/frame'),
            '60': node('CreateVideo', images=['58', 0], fps=fps),
            '61': node('SaveVideo', video=['60', 0], filename_prefix=f'{name}-{seed}/walk', format='mp4', **{'format.codec': 'h264'}),
        })
        return graph

    # Default: HunyuanVideo 1.5 I2V
    unet_name = _role_file(spec, 'unet', 'hunyuanvideo1.5_480p_i2v_step_distilled_fp8_scaled.safetensors')
    clip1 = _role_file(spec, 'text_encoder', 'qwen_2.5_vl_7b_fp8_scaled.safetensors')
    clip2 = _role_file(spec, 'text_encoder2', 'byt5_small_glyphxl_fp16.safetensors')
    vae_name = _role_file(spec, 'vae', 'hunyuanvideo15_vae_fp16.safetensors')
    clip_vision = _role_file(spec, 'clip_vision', 'sigclip_vision_patch14_384.safetensors')
    i2v_inputs = dict(positive=['7', 0], negative=['8', 0], vae=['3', 0], width=canvas_size, height=canvas_size,
                      length=length, batch_size=1, start_image=['21', 0], clip_vision_output=['6', 0])
    if end_input:
        i2v_inputs['end_image'] = end_input
    graph = {
        **prep,
        '1': _unet_loader(unet_name, weight_dtype),
        '2': node('DualCLIPLoader', clip_name1=clip1, clip_name2=clip2, type='hunyuan_video_15', device='default'),
        '3': node('VAELoader', vae_name=vae_name),
        '4': node('CLIPVisionLoader', clip_name=clip_vision),
        '6': node('CLIPVisionEncode', clip_vision=['4', 0], image=['21', 0], crop='center'),
        '7': node('CLIPTextEncode', clip=['2', 0], text=prompt),
        '8': node('CLIPTextEncode', clip=['2', 0], text=neg_custom),
        '9': node('HunyuanVideo15ImageToVideoLoop' if end_input else 'HunyuanVideo15ImageToVideo', **i2v_inputs),
    }
    model_ref = _chain_loras(graph, ['1', 0], active_loras, start_id=101)
    graph.update({
        '10': node('ModelSamplingSD3', model=model_ref, shift=shift),
        '11': node('KSampler', model=['10', 0], seed=seed, steps=steps, cfg=cfg,
                   sampler_name=sampler, scheduler=scheduler,
                   positive=['9', 0], negative=['9', 1], latent_image=['9', 2], denoise=1),
        '12': node('VAEDecodeTiled', samples=['11', 0], vae=['3', 0], tile_size=256, overlap=64, temporal_size=4096, temporal_overlap=8),
        '13': node('SaveImage', images=['12', 0], filename_prefix=f'{name}-{seed}/frame'),
        '14': node('CreateVideo', images=['12', 0], fps=fps),
        '15': node('SaveVideo', video=['14', 0], filename_prefix=f'{name}-{seed}/walk', format='mp4', **{'format.codec': 'h264'}),
    })
    return graph


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--preset', choices=PRESETS, default='walk')
    parser.add_argument('--prompt', type=Path, default=None, help='Override preset with a custom prompt file')
    parser.add_argument('--bg', choices=sorted(CHROMA), default='green', help='Chroma-key background color')
    parser.add_argument('--view', choices=sorted(VIEW_POSE), default='auto', help='Camera angle: auto, front, side, iso, top')
    parser.add_argument('--length', type=int, default=97, help='Frames, 4k+1 (49=2s, 73=3s, 97=4s, 121=5s)')
    parser.add_argument('--fps', type=float, default=24.0, help='Output video fps (playback speed)')
    parser.add_argument('--loop', action='store_true', help='Pin the last frame to the start image (custom node)')
    parser.add_argument('--end-image', type=Path, default=None, help='Optional PNG of the last frame (first->last animation; overrides --loop)')
    parser.add_argument('--scale', type=float, default=1.0, help='Source zoom on the canvas, 0.2-1.25 (below 1 leaves extra chroma margin so the animation is not clipped)')
    parser.add_argument('--engine', default='hunyuan',
                        help='Model ID: hunyuan, wan, wan22_5b, or any custom Hugging Face model ID from .ui-models.json')
    parser.add_argument('--seed', type=int, default=19092026)
    parser.add_argument('--draft', action='store_true', help='Fast 320px draft preview (~2.5x faster)')
    parser.add_argument('--url', default='http://127.0.0.1:8188')
    args = parser.parse_args()
    prompt_file = args.prompt or ROOT / 'workflows/prompts' / f'{args.preset}.txt'
    dest = ROOT / 'runtime/ComfyUI/input' / args.image.name
    if args.image.resolve() != dest.resolve():
        shutil.copy2(args.image, dest)
    end_name = None
    if args.end_image:
        end_dest = ROOT / 'runtime/ComfyUI/input' / args.end_image.name
        if args.end_image.resolve() != end_dest.resolve():
            shutil.copy2(args.end_image, end_dest)
        end_name = args.end_image.name
    name = f'{args.image.stem}-{args.preset}'
    prompt = compose_prompt(prompt_file.read_text(encoding='utf-8'), bg=args.bg, view=args.view, stabilize=False, append_chroma=True)
    graph = workflow(dest.name, prompt, args.seed, name, args.bg, args.length, args.fps, args.loop, end_name, args.scale, args.engine, draft=args.draft)
    run = ROOT / 'outputs' / f'{name}-{args.seed}'
    run.mkdir(parents=True, exist_ok=True)
    (run / 'workflow-api.json').write_text(json.dumps(graph, indent=2), encoding='utf-8')
    submitted = request(args.url, '/prompt', {'prompt': graph})
    (run / 'submission.json').write_text(json.dumps(submitted, indent=2))
    if submitted.get('node_errors'):
        raise RuntimeError(f'Validation failed: {json.dumps(submitted["node_errors"], indent=2)}')
    job = submitted['prompt_id']
    print(f'Submitted {job}', flush=True)
    while True:
        history = request(args.url, f'/history/{job}')
        if job in history:
            (run / 'history.json').write_text(json.dumps(history[job], indent=2))
            if history[job]['status']['status_str'] != 'success':
                raise RuntimeError(f'Generation failed: inspect {run / "history.json"}')
            print(f'Generation finished: {run}', flush=True)
            break
        time.sleep(10)
