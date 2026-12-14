"""Download immutable public benchmark assets and preserve their hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor


def fetch(task):
    name, entry, file, expected = task
    root = Path('.cache/assets') / name
    target = root / file
    target.parent.mkdir(parents=True, exist_ok=True)
    source = target
    if not target.exists():
        base = 'https://huggingface.co/' + ('datasets/' if name == 'imdb' else '')
        url = f"{base}{entry['repo']}/resolve/{entry['revision']}/{file}"
        source = target.with_name(target.name + '.partial')
        subprocess.run(['curl', '-fLsS', '--connect-timeout', '20', '--max-time', '300',
                        '--retry', '2', '-o', str(source), url], check=True)
    with source.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    size = source.stat().st_size
    if expected and (digest != expected['sha256'] or size != expected['bytes']):
        raise ValueError(f'Download checksum mismatch for {source}; retained for diagnosis')
    if source != target:
        source.replace(target)
    return {'asset': name, 'file': file, 'bytes': size, 'sha256': digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='+')
    args = parser.parse_args()
    manifest = json.loads(Path('configs/assets.json').read_text())
    checksums = json.loads(Path('configs/asset_checksums.json').read_text())
    tasks = [(name, manifest[name], file, checksums.get(f'{name}/{file}'))
             for name in args.names for file in manifest[name]['files']]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for record in pool.map(fetch, tasks):
            print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
