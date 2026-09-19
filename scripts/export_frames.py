"""Export a selected frame interval as transparent PNGs, atlas, and loop preview.

The selection is explicit: this script does not claim to discover a seamless loop.
Use lossless ComfyUI frame PNGs as the source, rather than an encoded MP4.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import imageio_ffmpeg

def remove_background(image, color='green'):
    rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 255
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # Chroma dominance isolates the deliberately flat backdrop; the character's
    # warm body colors stay far from the chosen key color.
    if color == 'green':
        dominance = g - np.maximum(r, b)
    elif color == 'blue':
        dominance = b - np.maximum(r, g)
    else:  # magenta
        dominance = np.minimum(r, b) - g
    alpha = 1 - np.clip((dominance - 0.08) / 0.55, 0, 1)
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
    return Image.fromarray(np.round(rgba*255).astype(np.uint8))

def export(files, start, end, stride, source_fps, output: Path, color='green'):
    """Write frames, atlas, preview and metadata; returns the metadata dict."""
    if not 0 <= start < end <= len(files) or stride < 1 or source_fps <= 0:
        raise ValueError('Invalid selection or FPS')
    output.mkdir(parents=True, exist_ok=False)
    selected = files[start:end:stride]
    frames = []
    for index, path in enumerate(selected):
        with Image.open(path) as original:
            frame = remove_background(original, color)
        frame.save(output/f'walk_{index:03d}.png')
        frames.append(frame)
    width, height = frames[0].size
    columns = min(8, len(frames))
    atlas = Image.new('RGBA', (columns*width, math.ceil(len(frames)/columns)*height))
    for index, frame in enumerate(frames):
        # Direct RGBA copy avoids applying semi-transparent alpha twice.
        atlas.paste(frame, ((index % columns)*width, (index // columns)*height))
    atlas.save(output/'walk-atlas.png')
    fps = source_fps/stride
    frames[0].save(output/'walk-preview.webp', save_all=True, append_images=frames[1:], duration=round(1000/fps), loop=0, lossless=True)
    # Looped mp4 encoded from the same lossless source frames (chroma background, no alpha).
    with Image.open(selected[0]) as probe:
        vw, vh = probe.size
    writer = imageio_ffmpeg.write_frames(str(output/'walk-loop.mp4'), (vw, vh), fps=fps, codec='libx264', quality=7)
    writer.send(None)
    for path in selected:
        with Image.open(path) as original:
            writer.send(np.asarray(original.convert('RGB')).tobytes())
    writer.close()
    meta = {'frames': len(frames), 'fps': fps, 'cell': [width, height], 'columns': columns, 'source_start': start, 'source_end_exclusive': end, 'stride': stride, 'background_removal': f'{color} dominance; inspect edges visually', 'loop_verified': False}
    (output/'animation.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--start', type=int, default=0, help='Inclusive zero-based frame')
    parser.add_argument('--end', type=int, required=True, help='Exclusive frame')
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--source-fps', type=float, default=24)
    parser.add_argument('--bg', choices=['green', 'blue', 'magenta'], default='green')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.source.glob('frame_*.png'))
    export(files, args.start, args.end, args.stride, args.source_fps, args.output, args.bg)
    print(args.output.resolve())
