"""Resumable HTTP range downloads for large files over buffering proxies."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess

def fetch(url, target, size, workers=8):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    chunks = target.with_suffix(target.suffix + '.parts')
    chunks.mkdir(exist_ok=True)
    block = 16 * 1024 * 1024
    count = (size + block - 1) // block
    def part(index):
        start = index * block
        end = min(size, start + block) - 1
        path = chunks / f'{index:05d}'
        if path.exists() and path.stat().st_size == end-start+1:
            return path
        url_part = url + ('&' if '?' in url else '?') + f'part={index}'
        subprocess.run([
            'curl.exe', '-L', '--fail', '--silent', '--show-error',
            '--retry', '8', '--retry-all-errors', '--retry-delay', '2',
            '--connect-timeout', '30', '--max-time', '300',
            '--range', f'{start}-{end}', '-o', str(path), url_part,
        ], check=True)
        if path.stat().st_size != end-start+1:
            raise RuntimeError(f'Unexpected range size: {path}')
        return path
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, path in enumerate(pool.map(part, range(count)), 1):
            if done % 8 == 0 or done == count:
                print(f'{target.name}: {done}/{count} chunks', flush=True)
    with target.open('wb') as out:
        for index in range(count):
            with (chunks/f'{index:05d}').open('rb') as source:
                while data := source.read(4*1024*1024):
                    out.write(data)
    for path in chunks.iterdir():
        path.unlink()
    chunks.rmdir()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('url')
    parser.add_argument('target')
    parser.add_argument('size', type=int)
    args = parser.parse_args()
    fetch(args.url, args.target, args.size)
