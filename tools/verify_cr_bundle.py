"""Import a pure research result archive after transport and per-artifact checks."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile
import tempfile


def verify(path, expected, output):
    if not re.fullmatch('[0-9a-f]{64}', expected) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Archive checksum mismatch')
    dest = output / ('verified_' + expected[:8])
    with tarfile.open(path, 'r:gz') as tar:
        names = set()
        size = 0
        for member in tar:
            key = member.name
            size += member.size
            if (not member.isfile() or size > 512*2**20 or member.size < 0 or key.lower() in names
                    or not re.fullmatch(r'(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+\.(?:json|csv|png|md|txt)', key)
                    or any(part.split('.')[0].upper() in {'CON', 'NUL', 'AUX', 'PRN'} or
                           re.match(r'(?i)^(?:COM|LPT)[0-9](?:\.|$)', part) for part in key.split('/'))):
                raise ValueError('Unexpected result member: ' + key)
            names.add(key.lower())
        data = json.load(tar.extractfile('DONE.json'))
        if not data or sorted(tar.getnames()) != sorted([*data, 'DONE.json']):
            raise ValueError('Archive inventory mismatch')
        for key, h in data.items():
            if hashlib.sha256(tar.extractfile(key).read()).hexdigest() != h:
                raise ValueError('Invalid artifact: ' + key)
        if 'test.json' in data and 'TEST_LOCK.json' not in data:
            raise ValueError('Missing formal test lock')
        output.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink():
            raise ValueError('A symlink cannot be a result directory')
        if dest.exists():
            for key in tar.getnames():
                file = dest/key
                if file.resolve() != file.absolute() or file.read_bytes() != tar.extractfile(key).read():
                    raise ValueError('Local results differ: ' + key)
        else:
            with tempfile.TemporaryDirectory(dir=output) as stage:
                part = Path(stage)/'bundle'
                for key in tar.getnames():
                    file = part/key
                    file.parent.mkdir(exist_ok=True, parents=True)
                    with file.open('xb') as f:
                        f.write(tar.extractfile(key).read())
                part.rename(dest)
    return dict(archive=expected, path=str(dest.resolve()), files=len(data)+1, bytes=size,
                test_lock='TEST_LOCK.json' in data, holdout='test.json' in data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('sha256')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.sha256, args.output)))
