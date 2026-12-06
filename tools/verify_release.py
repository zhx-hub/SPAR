"""Verify every distributed code, annotation, cache and checkpoint file."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    manifest = json.loads((ROOT / 'checksums.json').read_text())
    for name, record in manifest['files'].items():
        path = ROOT / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f'Missing regular release file: {path}')
        if path.stat().st_size != record['bytes'] or digest(path) != record['sha256']:
            raise ValueError(f'Release file differs: {path}')
    print(f'Verified {len(manifest["files"])} release files, including all checkpoint and teacher hashes.')


if __name__ == '__main__':
    main()
