"""Run a local HunyuanVideo I2V job; preserve workflow and execution evidence."""
import argparse
import json
from pathlib import Path
import shutil
import time
import urllib.request

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PRESETS = sorted(p.stem for p in (ROOT/'workflows/prompts').glob('*.txt'))
CANVAS = 480      # model-facing square canvas
FIT = CANVAS - 32  # source fits into this box, >=16 px blue margin on every side
CHROMA = {'green': 0x00FF00, 'blue': 0x0000FF, 'magenta': 0xFF00FF}
CHROMA_TEXT = {'green': 'green RGB(0,255,0)', 'blue': 'blue RGB(0,0,255)', 'magenta': 'magenta RGB(255,0,255)'}
# Appended to user-written prompts so chroma keying keeps working.
CHROMA_TAIL = {c: 'The background remains perfectly uniform solid chroma-key ' + t +
    ', without shadows, gradients, scenery or lighting changes. Keep a clear margin around the character throughout the movement.'
    for c, t in CHROMA_TEXT.items()}

def request(base, path, data=None):
    encoded = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(base + path, data=encoded, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)

def fit_box(width, height):
    scale = min(FIT / width, FIT / height)
    return max(1, round(width * scale)), max(1, round(height * scale))

def node(kind, **inputs):
    return {'class_type': kind, 'inputs': inputs}

def fit_box(width, height):
    scale = min(FIT / width, FIT / height)
    return max(1, round(width * scale)), max(1, round(height * scale))

# Стандартный негатив официального шаблона Wan 2.2 — модель обучена именно с ним
WAN_NEGATIVE = ('色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，'
                'JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，'
                '形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走')

def canvas_prep(image, end_image, name, seed, bg, scale):
    """Общая для обоих движков подготовка холста 480×480: PNG на хромакей-подложке,
    вписывание с зумом и центрирование; конечный кадр — тем же масштабом, что стартовый."""
    chroma = CHROMA[bg]
    with Image.open(ROOT/'runtime/ComfyUI/input'/image) as source:
        width, height = source.size
    fit_w, fit_h = fit_box(width, height)
    # User zoom relative to the auto-fit box; capped by the canvas so edges never clip
    fit_w, fit_h = min(CANVAS, max(1, round(fit_w * scale))), min(CANVAS, max(1, round(fit_h * scale)))
    x, y = (CANVAS - fit_w) // 2, (CANVAS - fit_h) // 2
    nodes = {
        '5': node('LoadImage', image=image),
        '16': node('InvertMask', mask=['5', 1]),
        '17': node('EmptyImage', width=width, height=height, batch_size=1, color=chroma),
        '18': node('ImageCompositeMasked', destination=['17', 0], source=['5', 0], mask=['16', 0], x=0, y=0, resize_source=False),
        '19': node('ImageScale', image=['18', 0], upscale_method='lanczos', width=fit_w, height=fit_h, crop='disabled'),
        '20': node('EmptyImage', width=CANVAS, height=CANVAS, batch_size=1, color=chroma),
        '21': node('ImageCompositeMasked', destination=['20', 0], source=['19', 0], x=x, y=y, resize_source=False),
        '22': node('SaveImage', images=['21', 0], filename_prefix=f'{name}-{seed}/reference'),
    }
    end_ref = None
    if end_image:
        with Image.open(ROOT/'runtime/ComfyUI/input'/end_image) as source:
            end_w, end_h = source.size
        # Same scale as the start image, so a pair keeps the object's true relative size
        fit_scale = min(FIT / width, FIT / height)
        end_fit_w, end_fit_h = min(CANVAS, max(1, round(end_w * fit_scale * scale))), min(CANVAS, max(1, round(end_h * fit_scale * scale)))
        end_x, end_y = (CANVAS - end_fit_w) // 2, (CANVAS - end_fit_h) // 2
        nodes.update({
            '23': node('LoadImage', image=end_image),
            '24': node('InvertMask', mask=['23', 1]),
            '25': node('EmptyImage', width=end_w, height=end_h, batch_size=1, color=chroma),
            '26': node('ImageCompositeMasked', destination=['25', 0], source=['23', 0], mask=['24', 0], x=0, y=0, resize_source=False),
            '27': node('ImageScale', image=['26', 0], upscale_method='lanczos', width=end_fit_w, height=end_fit_h, crop='disabled'),
            '28': node('EmptyImage', width=CANVAS, height=CANVAS, batch_size=1, color=chroma),
            '29': node('ImageCompositeMasked', destination=['28', 0], source=['27', 0], x=end_x, y=end_y, resize_source=False),
            '30': node('SaveImage', images=['29', 0], filename_prefix=f'{name}-{seed}/reference-end'),
        })
        end_ref = ['29', 0]
    return nodes, end_ref

def workflow(image, prompt, seed, name, bg='green', length=97, fps=24, loop=False, end_image=None, scale=1.0, engine='hunyuan'):
    if (length - 1) % 4 or not 9 <= length <= 16384:
        raise ValueError('length must be 4k+1 frames (49, 97, 121, ...)')
    if not 0.2 <= scale <= 1.25:
        raise ValueError('scale must be between 0.2 and 1.25')
    prep, end_ref = canvas_prep(image, end_image, name, seed, bg, scale)
    end_input = end_ref or (['21', 0] if loop else None)
    if engine == 'wan':
        # Wan 2.2 14B FLF2V: первый и последний кадр — обученное кондиционирование,
        # MoE-пара сэмплеров high-noise (шаги 0-10) / low-noise (10-20), как в официальном шаблоне
        i2v = node('WanFirstLastFrameToVideo', positive=['32', 0], negative=['33', 0], vae=['34', 0],
                   width=CANVAS, height=CANVAS, length=length, batch_size=1, start_image=['21', 0])
        if end_input:
            i2v['inputs']['end_image'] = end_input
        return {**prep,
            '31': node('CLIPLoader', clip_name='umt5_xxl_fp8_e4m3fn_scaled.safetensors', type='wan', device='default'),
            '32': node('CLIPTextEncode', clip=['31', 0], text=prompt),
            '33': node('CLIPTextEncode', clip=['31', 0], text=WAN_NEGATIVE),
            '34': node('VAELoader', vae_name='wan_2.1_vae.safetensors'),
            '35': i2v,
            '36': node('UNETLoader', unet_name='wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors', weight_dtype='default'),
            '37': node('UNETLoader', unet_name='wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors', weight_dtype='default'),
            '38': node('ModelSamplingSD3', model=['36', 0], shift=8),
            '39': node('ModelSamplingSD3', model=['37', 0], shift=8),
            '40': node('KSamplerAdvanced', model=['38', 0], add_noise='enable', noise_seed=seed, steps=20, cfg=4,
                       sampler_name='euler', scheduler='simple', start_at_step=0, end_at_step=10,
                       return_with_leftover_noise='enable', positive=['35', 0], negative=['35', 1], latent_image=['35', 2]),
            '41': node('KSamplerAdvanced', model=['39', 0], add_noise='disable', noise_seed=0, steps=20, cfg=4,
                       sampler_name='euler', scheduler='simple', start_at_step=10, end_at_step=10000,
                       return_with_leftover_noise='disable', positive=['35', 0], negative=['35', 1], latent_image=['40', 0]),
            '42': node('VAEDecodeTiled', samples=['41', 0], vae=['34', 0], tile_size=256, overlap=64, temporal_size=4096, temporal_overlap=8),
            '43': node('SaveImage', images=['42', 0], filename_prefix=f'{name}-{seed}/frame'),
            '44': node('CreateVideo', images=['42', 0], fps=fps),
            '45': node('SaveVideo', video=['44', 0], filename_prefix=f'{name}-{seed}/walk', format='mp4', **{'format.codec': 'h264'}),
        }
    i2v_inputs = dict(positive=['7', 0], negative=['8', 0], vae=['3', 0], width=CANVAS, height=CANVAS,
                      length=length, batch_size=1, start_image=['21', 0], clip_vision_output=['6', 0])
    if end_input:
        i2v_inputs['end_image'] = end_input
    return {**prep,
        '1': node('UNETLoader', unet_name='hunyuanvideo1.5_480p_i2v_step_distilled_fp8_scaled.safetensors', weight_dtype='default'),
        '2': node('DualCLIPLoader', clip_name1='qwen_2.5_vl_7b_fp8_scaled.safetensors', clip_name2='byt5_small_glyphxl_fp16.safetensors', type='hunyuan_video_15', device='default'),
        '3': node('VAELoader', vae_name='hunyuanvideo15_vae_fp16.safetensors'),
        '4': node('CLIPVisionLoader', clip_name='sigclip_vision_patch14_384.safetensors'),
        '6': node('CLIPVisionEncode', clip_vision=['4', 0], image=['21', 0], crop='center'),
        '7': node('CLIPTextEncode', clip=['2', 0], text=prompt),
        '8': node('CLIPTextEncode', clip=['2', 0], text=''),
        '9': node('HunyuanVideo15ImageToVideoLoop' if end_input else 'HunyuanVideo15ImageToVideo', **i2v_inputs),
        '10': node('ModelSamplingSD3', model=['1', 0], shift=7),
        '11': node('KSampler', model=['10', 0], seed=seed, steps=12, cfg=1, sampler_name='euler', scheduler='simple', positive=['9', 0], negative=['9', 1], latent_image=['9', 2], denoise=1),
        '12': node('VAEDecodeTiled', samples=['11', 0], vae=['3', 0], tile_size=256, overlap=64, temporal_size=4096, temporal_overlap=8),
        '13': node('SaveImage', images=['12', 0], filename_prefix=f'{name}-{seed}/frame'),
        '14': node('CreateVideo', images=['12', 0], fps=fps),
        '15': node('SaveVideo', video=['14', 0], filename_prefix=f'{name}-{seed}/walk', format='mp4', **{'format.codec': 'h264'}),
    }

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--preset', choices=PRESETS, default='walk')
    parser.add_argument('--prompt', type=Path, default=None, help='Override preset with a custom prompt file')
    parser.add_argument('--bg', choices=sorted(CHROMA), default='green', help='Chroma-key background color')
    parser.add_argument('--length', type=int, default=97, help='Frames, 4k+1 (49=2s, 73=3s, 97=4s, 121=5s)')
    parser.add_argument('--fps', type=float, default=24.0, help='Output video fps (playback speed)')
    parser.add_argument('--loop', action='store_true', help='Pin the last frame to the start image (custom node)')
    parser.add_argument('--end-image', type=Path, default=None, help='Optional PNG of the last frame (first->last animation; overrides --loop)')
    parser.add_argument('--scale', type=float, default=1.0, help='Source zoom on the canvas, 0.2-1.25 (below 1 leaves extra chroma margin so the animation is not clipped)')
    parser.add_argument('--engine', choices=['hunyuan', 'wan'], default='hunyuan',
                        help='hunyuan = HunyuanVideo 1.5 (fast), wan = Wan 2.2 14B FLF2V (native first->last frame, ~36 GB of weights)')
    parser.add_argument('--seed', type=int, default=19092026)
    parser.add_argument('--url', default='http://127.0.0.1:8188')
    args = parser.parse_args()
    prompt_file = args.prompt or ROOT/'workflows/prompts'/f'{args.preset}.txt'
    dest = ROOT/'runtime/ComfyUI/input'/args.image.name
    if args.image.resolve() != dest.resolve():
        shutil.copy2(args.image, dest)
    end_name = None
    if args.end_image:
        end_dest = ROOT/'runtime/ComfyUI/input'/args.end_image.name
        if args.end_image.resolve() != end_dest.resolve():
            shutil.copy2(args.end_image, end_dest)
        end_name = args.end_image.name
    name = f'{args.image.stem}-{args.preset}'
    prompt = prompt_file.read_text(encoding='utf-8').replace('{chroma}', CHROMA_TEXT[args.bg])
    graph = workflow(dest.name, prompt, args.seed, name, args.bg, args.length, args.fps, args.loop, end_name, args.scale, args.engine)
    run = ROOT/'outputs'/f'{name}-{args.seed}'
    run.mkdir(parents=True, exist_ok=True)
    (run/'workflow-api.json').write_text(json.dumps(graph, indent=2), encoding='utf-8')
    submitted = request(args.url, '/prompt', {'prompt': graph})
    (run/'submission.json').write_text(json.dumps(submitted, indent=2))
    if submitted.get('node_errors'):
        raise RuntimeError(f'Validation failed: {json.dumps(submitted["node_errors"], indent=2)}')
    job = submitted['prompt_id']
    print(f'Submitted {job}', flush=True)
    while True:
        history = request(args.url, f'/history/{job}')
        if job in history:
            (run/'history.json').write_text(json.dumps(history[job], indent=2))
            if history[job]['status']['status_str'] != 'success':
                raise RuntimeError(f'Generation failed: inspect {run / "history.json"}')
            print(f'Generation finished: {run}', flush=True)
            break
        time.sleep(10)
