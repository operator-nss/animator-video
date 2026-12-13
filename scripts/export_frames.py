"""Export a selected frame interval as transparent PNGs, atlas, and loop preview.

The selection is explicit: this script does not claim to discover a seamless loop.
Use lossless ComfyUI frame PNGs as the source, rather than an encoded MP4.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
import imageio_ffmpeg


def _remove_background_array(rgb_u8, color='green', tol=0.08, softness=0.55):
    rgb = rgb_u8.astype(np.float32) * (1.0 / 255.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # Chroma dominance isolates the deliberately flat backdrop; the character's
    # warm body colors stay far from the chosen key color.
    if color == 'green':
        dominance = g - np.maximum(r, b)
    elif color == 'blue':
        dominance = b - np.maximum(r, g)
    else:  # magenta
        dominance = np.minimum(r, b) - g
    softness = max(0.05, float(softness))
    alpha = 1.0 - np.clip((dominance - float(tol)) / softness, 0.0, 1.0)
    cleaned = rgb.copy()
    edge = alpha < 0.98
    if color == 'green':
        cleaned[..., 1] = np.where(edge, np.minimum(g, np.maximum(r, b)), g)
    elif color == 'blue':
        cleaned[..., 2] = np.where(edge, np.minimum(b, np.maximum(r, g)), b)
    else:  # suppress both magenta channels toward the remaining one
        cleaned[..., 0] = np.where(edge, np.minimum(r, g), r)
        cleaned[..., 2] = np.where(edge, np.minimum(b, g), b)
    rgba = np.concatenate([cleaned, alpha[..., None]], axis=-1)
    return Image.fromarray(np.round(rgba * 255.0).astype(np.uint8))


def remove_background(image, color='green', tol=0.08, softness=0.55):
    return _remove_background_array(np.asarray(image.convert('RGB')), color, tol=tol, softness=softness)


def _union_alpha_bbox(frames, alpha_threshold=10, pad=4):
    """Compute union non-transparent bbox across all frames so sprites stay aligned with zero jitter."""
    w, h = frames[0].size
    x0, y0, x1, y1 = w, h, 0, 0
    for frame in frames:
        alpha = np.asarray(frame.getchannel('A'))
        ys, xs = np.nonzero(alpha > alpha_threshold)
        if xs.size == 0:
            continue
        x0 = min(x0, int(xs.min()))
        y0 = min(y0, int(ys.min()))
        x1 = max(x1, int(xs.max()) + 1)
        y1 = max(y1, int(ys.max()) + 1)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, w, h)
    return (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))


def _fit_cell(frame, cell_size):
    """Fit frame proportionally into a square cell_size×cell_size canvas, centered."""
    w, h = frame.size
    if w == cell_size and h == cell_size:
        return frame
    scale = min(cell_size / w, cell_size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = frame.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new('RGBA', (cell_size, cell_size), (0, 0, 0, 0))
    canvas.paste(resized, ((cell_size - nw) // 2, (cell_size - nh) // 2))
    return canvas


def _build_engine_atlas_json(fmt, frames_count, width, height, columns, fps):
    """Generate Godot/Phaser/TexturePacker or Unity-friendly sprite sheet metadata."""
    rows = math.ceil(frames_count / columns)
    atlas_w, atlas_h = columns * width, rows * height
    if fmt == 'phaser':
        frame_map = {}
        for i in range(frames_count):
            fx, fy = (i % columns) * width, (i // columns) * height
            frame_map[f'walk_{i:03d}.png'] = {
                'frame': {'x': fx, 'y': fy, 'w': width, 'h': height},
                'rotated': False, 'trimmed': False,
                'spriteSourceSize': {'x': 0, 'y': 0, 'w': width, 'h': height},
                'sourceSize': {'w': width, 'h': height},
            }
        return {
            'frames': frame_map,
            'meta': {
                'app': 'animator-video', 'image': 'walk-atlas.png', 'format': 'RGBA8888',
                'size': {'w': atlas_w, 'h': atlas_h}, 'scale': '1', 'fps': fps,
            },
        }
    if fmt == 'unity':
        sprites = []
        for i in range(frames_count):
            fx = (i % columns) * width
            # Unity Sprite rects use bottom-left origin
            fy = atlas_h - ((i // columns) + 1) * height
            sprites.append({
                'name': f'walk_{i:03d}',
                'rect': {'x': fx, 'y': fy, 'width': width, 'height': height},
                'pivot': {'x': 0.5, 'y': 0.0},
            })
        return {'image': 'walk-atlas.png', 'fps': fps, 'cell': [width, height], 'sprites': sprites}
    return None


def export(files, start, end, stride, source_fps, output: Path, color='green',
           chroma_tol=0.08, trim=False, cell_size=0, atlas_format='standard'):
    """Write frames, atlas, preview and metadata; returns the metadata dict."""
    if not 0 <= start < end <= len(files) or stride < 1 or source_fps <= 0:
        raise ValueError('Invalid selection or FPS')
    chroma_tol = max(0.01, min(0.35, float(chroma_tol)))
    cell_size = int(cell_size or 0)
    if cell_size and not 16 <= cell_size <= 2048:
        raise ValueError('cell_size must be between 16 and 2048')
    output.mkdir(parents=True, exist_ok=False)
    selected = files[start:end:stride]

    def _decode_key(path):
        with Image.open(path) as original:
            rgb_u8 = np.asarray(original.convert('RGB'))
        frame = _remove_background_array(rgb_u8, color, tol=chroma_tol)
        return frame, rgb_u8

    workers = min(max(1, os.cpu_count() or 4), 8, len(selected))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        decoded = list(pool.map(_decode_key, selected))

    frames = [item[0] for item in decoded]
    rgb_frames = [item[1] for item in decoded]

    bbox = None
    if trim:
        bbox = _union_alpha_bbox(frames)
        frames = [f.crop(bbox) for f in frames]
    if cell_size:
        frames = [_fit_cell(f, cell_size) for f in frames]

    def _save_frame(item):
        index, frame = item
        frame.save(output / f'walk_{index:03d}.png', compress_level=1)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_save_frame, enumerate(frames)))

    width, height = frames[0].size
    columns = min(8, len(frames))
    atlas = Image.new('RGBA', (columns * width, math.ceil(len(frames) / columns) * height))
    for index, frame in enumerate(frames):
        # Direct RGBA copy avoids applying semi-transparent alpha twice.
        atlas.paste(frame, ((index % columns) * width, (index // columns) * height))
    atlas.save(output / 'walk-atlas.png', compress_level=1)

    fps = source_fps / stride
    frames[0].save(output / 'walk-preview.webp', save_all=True, append_images=frames[1:],
                   duration=round(1000 / fps), loop=0, lossless=True)

    # Looped mp4 encoded from the same in-memory lossless RGB frames (avoids reading PNGs twice).
    vh, vw = rgb_frames[0].shape[:2]
    writer = imageio_ffmpeg.write_frames(str(output / 'walk-loop.mp4'), (vw, vh), fps=fps, codec='libx264', quality=7)
    writer.send(None)
    for rgb_u8 in rgb_frames:
        writer.send(rgb_u8.tobytes())
    writer.close()

    meta = {
        'frames': len(frames), 'fps': fps, 'cell': [width, height], 'columns': columns,
        'source_start': start, 'source_end_exclusive': end, 'stride': stride,
        'background_removal': f'{color} dominance (tol={chroma_tol:.2f}); inspect edges visually',
        'trimmed': bool(trim), 'trim_bbox': list(bbox) if bbox else None,
        'atlas_format': atlas_format, 'loop_verified': False,
    }
    (output / 'animation.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    engine_atlas = _build_engine_atlas_json(atlas_format, len(frames), width, height, columns, fps)
    if engine_atlas is not None:
        (output / 'walk-atlas.json').write_text(json.dumps(engine_atlas, indent=2), encoding='utf-8')
    return meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--start', type=int, default=0, help='Inclusive zero-based frame')
    parser.add_argument('--end', type=int, required=True, help='Exclusive frame')
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--source-fps', type=float, default=24)
    parser.add_argument('--bg', choices=['green', 'blue', 'magenta'], default='green')
    parser.add_argument('--chroma-tol', type=float, default=0.08)
    parser.add_argument('--trim', action='store_true')
    parser.add_argument('--cell-size', type=int, default=0)
    parser.add_argument('--format', choices=['standard', 'phaser', 'unity'], default='standard')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.source.glob('frame_*.png'))
    export(files, args.start, args.end, args.stride, args.source_fps, args.output, args.bg,
           chroma_tol=args.chroma_tol, trim=args.trim, cell_size=args.cell_size, atlas_format=args.format)
    print(args.output.resolve())
