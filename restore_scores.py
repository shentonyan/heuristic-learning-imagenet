"""Fetch only the archive parts needed to restore missing NPY files."""
import argparse
import gzip
import hashlib
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parent


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        while b := f.read(2**20):
            h.update(b)
    return h.hexdigest()


def valid(p, item):
    return p.is_file() and p.stat().st_size == item['size'] and digest(p) == item['sha256']


def simple(name):
    if name in ('', '.', '..') or Path(name).name != name or '/' in name or '\\' in name:
        raise ValueError(name)
    return name


def download(spec, part, directory, offline):
    name = simple(part['name'])
    path = directory / name
    if valid(path, part):
        return
    if offline:
        raise ValueError('Missing or corrupt asset: ' + name)
    for _ in range(3):
        cmd = ['gh', 'release', 'download', spec['release'], '--repo', spec['repository'],
               '--pattern', name, '--dir', str(directory), '--clobber']
        if subprocess.run(cmd).returncode == 0 and valid(path, part):
            return
    raise ValueError('Download failed: ' + name)


def spans(items, key):
    """Half-open byte ranges in the concatenated, uncompressed archive."""
    start = 0
    for item in items:
        size = item[key]
        if not isinstance(size, int) or size <= 0:
            raise ValueError('Invalid size: ' + item['name'])
        yield start, start + size
        start += size


def plan(spec, dest):
    files = list(spans(spec['files'], 'size'))
    parts = list(spans(spec['parts'], 'raw_size'))
    if not files or not parts or files[-1][1] != parts[-1][1]:
        raise ValueError('File and part sizes do not cover the same archive')

    missing = []
    for item, (start, end) in zip(spec['files'], files):
        output = dest / simple(item['name'])
        if output.exists():
            if not valid(output, item):
                raise ValueError('Refusing to overwrite ' + str(output))
            continue
        pieces = [(i, max(start, lo) - lo, min(end, hi) - lo)
                  for i, (lo, hi) in enumerate(parts) if start < hi and lo < end]
        missing.append((output, item, pieces))
    return missing


def restore(spec, directory, dest, offline=False):
    missing = plan(spec, dest)
    needed = sorted({i for _, _, pieces in missing for i, _, _ in pieces})
    print(f"Restoring {len(missing)} of {len(spec['files'])} files "
          f"using {len(needed)} of {len(spec['parts'])} parts.")
    if not missing:
        return
    dest.mkdir(parents=True, exist_ok=True)
    directory.mkdir(parents=True, exist_ok=True)

    def fetch(i):
        download(spec, spec['parts'][i], directory, offline)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, needed))

    # The output order follows the archive. Keep one raw part across file boundaries.
    cached = None
    for output, item, pieces in missing:
        tmp = tempfile.NamedTemporaryFile(dir=dest, suffix='.restoring', delete=False)
        path = Path(tmp.name)
        try:
            with tmp:
                for i, start, end in pieces:
                    if cached != i:
                        part = spec['parts'][i]
                        raw = None
                        with gzip.open(directory / part['name'], 'rb') as stream:
                            raw = stream.read(part['raw_size'] + 1)
                        if len(raw) != part['raw_size']:
                            raise ValueError('Incorrect decompressed size: ' + part['name'])
                        cached = i
                    tmp.write(memoryview(raw)[start:end])
            if not valid(path, item):
                raise ValueError('Reconstructed file mismatch: ' + item['name'])
            if output.exists():
                raise ValueError('Refusing to overwrite ' + str(output))
            path.replace(output)
        finally:
            path.unlink(missing_ok=True)
        print('Verified', item['name'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parts', type=Path, default=root / 'runtime/parts')
    parser.add_argument('--dest', type=Path, default=root / 'imagenet/extension/evaluation')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    spec = json.loads((root / 'results/score-archive.json').read_text(encoding='utf8'))
    restore(spec, args.parts, args.dest, args.offline)
    print('Verified', len(spec['files']), 'files with matching SHA-256.')
