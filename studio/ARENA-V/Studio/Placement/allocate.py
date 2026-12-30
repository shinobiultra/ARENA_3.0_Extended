"""Reproduce the Placement trainval roster offline using Python 3.12.

From the extracted course's Studio directory, first follow Pets/Replay.md to
prepare WORK/pets.csv, WORK/pets/*.jpg and the two original archives. Then run

    python Placement/allocate.py WORK NEW_DIRECTORY

No model or saved predictions are read. Only the two old smoke-test photos
are reused. The new CSV uses UTF-8, LF, and 0-based ranks within each breed.
"""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import re
import runpy
import tarfile

HERE = Path(__file__).resolve().parent
STUDIO = HERE.parent
PETS = 'ca6becc3adecdfccfa5e01e3132cd523183705d847b42b154e8c05a3ddb20c26'
COALITIONS = '7877ee21efbac4ef4113c4e19ad868af3ca244c2395beccea025813b1a1361ae'
ORDERING = '9bec3748a200fbd6272e8b1372122104f063c63bf80f9743ff2808574c8936d0'
FIELDS = ['id','breed','label','rank','panel','sha256']


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prior(path, fingerprint):
    require(digest(path) == fingerprint, f'Unexpected file {path}')
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == FIELDS, 'Roster format')
        rows = list(reader)
    for row in rows:
        for field in ('breed','label','rank'):
            row[field] = int(row[field])
    return rows


def members(archive, wanted):
    """Stream selected JPEG bytes without extracting archive-supplied paths."""
    with tarfile.open(archive, 'r|gz') as a:
        for f in a:
            key = Path(f.name).stem
            if key in wanted and f.isfile() and f.name == f'images/{key}.jpg':
                yield key, a.extractfile(f).read()


def allocate(root, out, studio=STUDIO):
    if out.exists():
        raise FileExistsError('Choose a fresh output directory')
    source = studio/'Pets'/'roster.py'
    require(digest(source) == ORDERING, 'Changed ordering code')
    pets = runpy.run_path(str(source))
    order = pets['order']
    for stem, expected in pets['DIGESTS'].items():
        require(digest(root/(stem+'.tar.gz')) == expected, 'Unexpected '+stem+' archive')
    old = prior(root/'pets.csv', PETS)
    earlier = prior(studio/'Coalitions'/'assigned.csv', COALITIONS)
    smoke = [r for r in old if r['panel']=='smoke']
    require(Counter(r['panel'] for r in old+earlier) ==
            dict(smoke=2, primary=592, extension=3077, fit=74, hold=148), 'Old roster')
    prior_ids = {r['id'] for r in old+earlier}
    prior_hashes = {r['sha256'] for r in old+earlier}
    require(len(prior_ids)==len(prior_hashes)==3893, 'Duplicate prior case')
    for r in smoke:
        require(digest(root/'pets'/(r['id']+'.jpg')) == r['sha256'], 'Smoke image drift')

    train = {}
    with tarfile.open(root/'annotations.tar.gz') as a:
        for line in a.extractfile('annotations/trainval.txt'):
            key, breed, species, _ = line.decode().split()
            require(re.fullmatch(r'[a-zA-Z0-9_]+', key) and key not in train, 'Image ID')
            label = int(species)-1
            require(1<=int(breed)<=37 and label==int(key[0].islower()), 'Label')
            train[key] = int(breed), label
    require(len(train)==3680, 'Trainval size')
    require(set(train)&prior_ids == {r['id'] for r in smoke+earlier}, 'Trainval overlap')
    for r in smoke+earlier:
        require(train[r['id']] == (r['breed'],r['label']), 'Prior label mismatch')

    candidates = set(train)-prior_ids
    hashes = {}
    archive = root/'images.tar.gz'
    for key, data in members(archive, candidates):
        require(key not in hashes, 'Duplicate JPEG record')
        hashes[key] = hashlib.sha256(data).hexdigest()
    require(hashes.keys()==candidates, 'Missing trainval images')

    # All previous content hashes are excluded. If two remaining files are
    # identical, keep the first in breed then salted-ID order.
    seen = prior_hashes.copy()
    main = {}
    sizes = []
    for breed in range(1,38):
        eligible = sorted((k for k in candidates if train[k][0]==breed), key=order)
        rank = 0
        for key in eligible:
            fingerprint = hashes[key]
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            if rank < 64:
                main[key] = dict(id=key, breed=breed, label=train[key][1],
                                 rank=rank, panel='main', sha256=fingerprint)
            rank += 1
        require(rank>=64, f'Only {rank} eligible for breed {breed}')
        sizes.append(rank)
    require(len(main)==2368, 'Wrong panel size')
    require(len({(r['breed'],r['label']) for r in main.values()})==37, 'Ambiguous breed')
    require(Counter(r['label'] for r in main.values()) == {0:768,1:1600}, 'Species sizes')
    require(len({r['sha256'] for r in main.values()}-prior_hashes)==2368, 'Overlap')
    print('Eligible unique files after excluding IDs and hashes', sum(sizes),
          'range', min(sizes), max(sizes), flush=True)

    # A second pass limits peak memory. Write roster.csv last.
    out.mkdir(parents=True, exist_ok=False)
    images = out/'pets'
    images.mkdir()
    for r in smoke:
        fn = r['id']+'.jpg'
        (images/fn).write_bytes((root/'pets'/fn).read_bytes())
    for key, data in members(archive, main):
        with (images/(key+'.jpg')).open('xb') as f:
            f.write(data)
    rows = smoke+list(main.values())
    for r in rows:
        require(digest(images/(r['id']+'.jpg')) == r['sha256'], 'Output image mismatch')
    dest = out/'roster.csv'
    with dest.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Wrote 2 smoke and 2368 main photos.', dest, digest(dest))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--studio',type=Path,default=STUDIO)
    args = p.parse_args()
    allocate(args.root,args.out,args.studio)
