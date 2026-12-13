"""Suggest a walk-cycle loop range for export_frames.py by pose similarity.

Compares downsampled grayscale frames F[i] and F[i+d] over candidate periods d
and prints the best seam. Suggestion only: check the listed frames by eye
before exporting.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

def _load_gray_thumb(path):
    with Image.open(path) as img:
        return np.asarray(img.convert('L').resize((96, 96)), dtype=np.float32)

def suggest(files, warmup=3, min_period=8, max_period=None):
    """Return {'period', 'start', 'seam', 'runners'} for lossless frame files,
    or None when the clip is too short for any period to fit (e.g. 0.5 s = 13 frames)."""
    if max_period is None:
        max_period = len(files)//2
    if len(files) < min_period + warmup + 2 or max_period < min_period:
        return None
    frames = np.stack([_load_gray_thumb(f) for f in files])
    candidates = []
    for d in range(min_period, min(max_period, len(files) - warmup - 1) + 1):
        diffs = np.abs(frames[warmup:-d] - frames[warmup+d:]).mean(axis=(1, 2))
        i = int(diffs.argmin()) + warmup
        candidates.append((float(diffs[i - warmup]), d, i))
    if not candidates:
        return None
    candidates.sort()
    seam, period, start = candidates[0]
    return {
        'period': period,
        'start': start,
        'seam': seam,
        'runners': [{'seam': round(s, 1), 'period': d, 'start': i} for s, d, i in candidates[1:4]],
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path, help='Directory with lossless frame_*.png')
    parser.add_argument('--min-period', type=int, default=8)
    parser.add_argument('--max-period', type=int, default=None, help='Default: half the frames')
    parser.add_argument('--warmup', type=int, default=3, help='Skip first frames where I2V settles')
    args = parser.parse_args()

    files = sorted(args.source.glob('frame_*.png'))
    result = suggest(files, args.warmup, args.min_period, args.max_period)
    if result is None:
        print('No loop period fits this clip (too few frames for a full cycle)')
        return
    period, start = result['period'], result['start']
    print(f"best period: {period} frames ({period/24:.2f} s at 24 fps), seam diff {result['seam']:.1f}")
    print(f'suggested export: --start {start} --end {start + period}')
    print(f'seam pair to eyeball: frame_{start+1:05d}_.png vs frame_{start+period+1:05d}_.png')
    print('runner-ups (period, start0, seam):', [(r['period'], r['start'], r['seam']) for r in result['runners']])

if __name__ == '__main__':
    main()
