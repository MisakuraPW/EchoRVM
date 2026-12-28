"""Server-only GEMS extension: verify two volumes, rebuild a separate cache, run one cohort."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import sys
import zipfile


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def join_volumes(first, last, target):
    # This delivery is a two-disk, non-ZIP64 archive with directory on disk 1.
    offset = first.stat().st_size
    with last.open('rb') as f:
        f.seek(-22, 2)
        end = struct.unpack('<4s4H2IH', f.read())
        check(end[:3] == (b'PK\x05\x06', 1, 1) and end[3] == end[4] < 65535
              and not end[-1] and sum(end[5:7])+22 == f.tell(), 'unexpected disk layout')
        f.seek(end[6])
        directory = bytearray(f.read(end[5]))
    pos = 0
    for _ in range(end[4]):
        check(directory[pos:pos+4] == b'PK\x01\x02', 'directory signature')
        name, extra, comment, disk = struct.unpack_from('<4H', directory, pos+28)
        check(disk in (0, 1), 'unexpected volume')
        local, = struct.unpack_from('<I', directory, pos+42)
        struct.pack_into('<H', directory, pos+34, 0)
        struct.pack_into('<I', directory, pos+42, local+offset*disk)
        pos += 46+name+extra+comment
    check(pos == len(directory), 'directory length')
    with target.open('xb') as out, first.open('rb') as a, last.open('rb') as b:
        shutil.copyfileobj(a, out)
        remaining = end[6]
        while remaining:
            block = b.read(min(1 << 20, remaining))
            check(block, 'truncated volume')
            out.write(block)
            remaining -= len(block)
        out.write(directory)
        out.write(struct.pack('<4s4H2IH', end[0], 0, 0, *end[3:6], end[6]+offset, 0))


def rows(z, path, cols):
    records = csv.DictReader(io.StringIO(z.read(path).decode('utf-8-sig')))
    result = {}
    for row in records:
        key = tuple(row[k] for k in cols)
        check(all(key) and key not in result, 'ambiguous identity')
        result[key] = row
    return result


def merge(old, videos, labels, output):
    with zipfile.ZipFile(old) as a, zipfile.ZipFile(videos) as b, zipfile.ZipFile(labels) as c:
        for z in (a,b,c):
            check(len(set(z.namelist())) == len(z.infolist()), 'duplicate member')
        check(c.testzip() is None, 'label CRC')
        updates = {}
        for sheet, cols, count in [('summary.csv', ('sample',),206),
                                   ('frames_matched.csv', ('sample','view','phase'),772)]:
            path = 'GEMS_LV/'+sheet
            src, = [k for k in c.namelist() if PurePosixPath(k).name == sheet]
            before, after = rows(a,path,cols), rows(c,src,cols)
            check(len(after)==count and all(after.get(k)==v for k,v in before.items()),
                  'old labels changed or missing')
            if sheet=='summary.csv':
                dirs = lambda t: {r['sample_dir'] for r in t.values()}
                new = dirs(after)-dirs(before)
                check(len(new)==36 and new=={p.split('/')[0] for p in b.namelist()}, 'supplement keys')
            updates[path] = src
        prefix, = {str(PurePosixPath(p).parents[2]) for p in a.namelist()
                   if p.count('/')==4 and p.endswith('.json') and not p.startswith('GEMS_LV/review/')}
        merged = set(a.namelist())
        for path in b.namelist():
            check('..' not in PurePosixPath(path).parts and prefix+'/'+path not in merged,
                  'overlapping content')
        with zipfile.ZipFile(output,'x',allowZip64=True) as dst:
            for path in a.namelist():
                # Keep original ordinals; refresh only the two consumed global sheets.
                dst.writestr(path,c.read(updates[path]) if path in updates else a.read(path))
            for path in b.namelist():
                dst.writestr(prefix+'/'+path,b.read(path))


def recipe(source, dest, hashes):
    # Pin v1 implementation, updating only its dataset-cardinality assertions.
    dest.mkdir(mode=0o700,exist_ok=True)
    for name, expected in hashes.items():
        p = source/name
        check(sha(p)==expected, 'recipe integrity')
        data = p.read_bytes()
        if name=='gems_index.py':
            for old,new,n in [(67453,78580,1),(335,407,2),(170,206,1),(628,772,1),
                              (676,820,2),(167,203,1),(63558,74001,1)]:
                token = str(old).encode()
                check(data.count(token)==n,'recipe version')
                data = data.replace(token,str(new).encode())
        (dest/name).write_bytes(data)


def prepare(base, root, hashes):
    upload = root/'upload'
    parts = [upload/k for k in ('part.z01','part.zip','labels.zip')]
    check([sha(p) for p in parts]==hashes,'transport integrity')
    print('Verified upload bytes', [p.stat().st_size for p in parts],flush=True)
    private = base/'private'
    old, = private.glob('*GEMS*.zip')
    prior = json.loads((private/'_cpu_cache_v1/GEMS_LV/format.json').read_text())
    check(sha(old)==prior['source_sha256'],'original source integrity')
    check(shutil.disk_usage(root).free>40*2**30,'disk reserve')
    code = root/'recipe'
    recipe(base/'_cpu_cache_v1/recipe',code,prior['recipe'])
    sys.path.insert(0,str(code))
    import prepare_gems
    supplement, full = root/'joined.zip', root/'full.zip'
    join_volumes(*parts[:2],supplement)
    merge(old,supplement,parts[2],full)
    signature = sha(full)
    cache = root/'cache/GEMS_LV'
    prepare_gems.cv2.setNumThreads(1)
    prepare_gems.run(full.resolve(),cache,signature)
    receipt = dict(source=signature,old=prior['source_sha256'],addition=hashes,
                   done=sha(cache/'DONE.json'),adapter=sha(Path(__file__)))
    (root/'receipt.json').write_text(json.dumps(receipt))


def train(root, output, smoke):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from tools import full_cohorts as data, run_full_cohort as job
    cache = root/'cache/GEMS_LV'
    receipt = json.loads((root/'receipt.json').read_text())
    check(receipt['done']==sha(cache/'DONE.json') and receipt['adapter']==sha(Path(__file__)),
          'cache identity')
    done = json.loads((cache/'DONE.json').read_text())
    check(done['complete'] and done['views']==407 and done['rows']==206,'incomplete cache')
    for k,v in done['files'].items():
        path = cache/k if (cache/k).is_file() else cache/'targets'/k
        check(sha(path)==v,'metadata integrity')
    data.PRIVATE = cache
    original = job.summary
    job.summary = lambda splits: dict(original(splits),cache_sha256=receipt['done'])
    check(output.name=='GEMS_LV' and bool('smoke' in output.parts)==smoke,'output mismatch')
    job.run('GEMS_LV',output,smoke)


if __name__=='__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','smoke','run'])
    parser.add_argument('root',type=Path)
    parser.add_argument('--hashes',nargs=3)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.action=='prepare':
        prepare(Path('/root/autodl-tmp/datasets'),args.root,args.hashes)
    else:
        train(args.root,args.output,args.action=='smoke')
