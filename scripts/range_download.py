"""Resumable HTTP range downloads for large files over buffering proxies."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess


def _curl_cmd(extra_args, token=''):
    cmd = [
        'curl.exe', '-L', '--fail', '--silent', '--show-error',
        '--retry', '8', '--retry-all-errors', '--retry-delay', '2',
        '--connect-timeout', '30', '--max-time', '600',
    ]
    if token:
        cmd.extend(['-K', '-'])
    cmd.extend(extra_args)
    return cmd


def _run_curl(extra_args, token=''):
    # Pass Authorization header through stdin (-K -) so tokens never leak to process lists.
    stdin_data = f'header = "Authorization: Bearer {token}"\n'.encode('utf-8') if token else None
    subprocess.run(_curl_cmd(extra_args, token=token), input=stdin_data, check=True)


def fetch(url, target, size=0, workers=6, token=''):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    token = str(token or os.environ.get('HF_TOKEN') or '').strip()

    block = 64 * 1024 * 1024
    # Unknown size or small file: single resumable curl call
    if not size or size <= block:
        _run_curl(['-C', '-', '-o', str(target), url], token=token)
        if size and target.stat().st_size != size:
            raise RuntimeError(f'Unexpected download size: {target} ({target.stat().st_size} != {size})')
        print(f'{target.name}: 1/1 chunks', flush=True)
        return

    chunks = target.with_suffix(target.suffix + '.parts')
    chunks.mkdir(exist_ok=True)
    count = (size + block - 1) // block

    def part(index):
        start = index * block
        end = min(size, start + block) - 1
        path = chunks / f'{index:05d}'
        if path.exists() and path.stat().st_size == end - start + 1:
            return path
        url_part = url + ('&' if '?' in url else '?') + f'part={index}'
        _run_curl(['--range', f'{start}-{end}', '-o', str(path), url_part], token=token)
        if path.stat().st_size != end - start + 1:
            raise RuntimeError(f'Unexpected range size: {path}')
        return path

    with ThreadPoolExecutor(max_workers=min(workers, count)) as pool:
        for done, _ in enumerate(pool.map(part, range(count)), 1):
            if done % 2 == 0 or done == count or count <= 32:
                print(f'{target.name}: {done}/{count} chunks', flush=True)
    with target.open('wb') as out:
        for index in range(count):
            with (chunks / f'{index:05d}').open('rb') as source:
                while data := source.read(4 * 1024 * 1024):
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
