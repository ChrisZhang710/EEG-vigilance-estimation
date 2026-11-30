"""
Download the third-party pre-trained weights used in P4-2 (they are not redistributed in this repository).

  python scripts/download_pretrained.py            # both models
  python scripts/download_pretrained.py cbramod     # one of them

  CBraMod (Wang et al., ICLR 2025; MIT licence, licenses/CBraMod_MIT.txt)
    https://huggingface.co/weighting666/CBraMod/resolve/main/pretrained_weights.pth
    -> models/pretrained/cbramod/pretrained_weights.pth   (19.8 MB)
  LaBraM-Base (Jiang et al., ICLR 2024; MIT licence, licenses/LaBraM_MIT.txt)
    https://github.com/935963004/LaBraM/raw/main/checkpoints/labram-base.pth
    -> models/pretrained/labram/labram-base.pth           (96.6 MB; vig/labram.py extracts the student encoder)

Each file is checked against the SHA-256 of the copy used for the reported results; a mismatch stops with an error
(the upstream file may have changed: compare before using it).
"""
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    'cbramod': ('https://huggingface.co/weighting666/CBraMod/resolve/main/pretrained_weights.pth',
                ROOT / 'models' / 'pretrained' / 'cbramod' / 'pretrained_weights.pth',
                '0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178', 'CBraMod_MIT.txt'),
    'labram': ('https://github.com/935963004/LaBraM/raw/main/checkpoints/labram-base.pth',
               ROOT / 'models' / 'pretrained' / 'labram' / 'labram-base.pth',
               '7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c', 'LaBraM_MIT.txt'),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def fetch(name):
    url, dest, digest, lic = FILES[name]
    if dest.exists() and sha256(dest) == digest:
        print(f'{name}: already present, SHA-256 ok')
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + '.part')
    print(f'{name}: downloading {url}')
    req = urllib.request.Request(url, headers={'User-Agent': 'python-urllib (research download script)'})
    with urllib.request.urlopen(req) as r, open(tmp, 'wb') as f:
        shutil.copyfileobj(r, f)
    got = sha256(tmp)
    if got != digest:
        tmp.unlink()
        sys.exit(f'{name}: SHA-256 mismatch ({got}); the upstream file differs from the one used for the results')
    tmp.replace(dest)
    shutil.copy(ROOT / 'licenses' / lic, dest.parent / ('LICENSE_' + lic))
    print(f'{name}: saved to {dest.relative_to(ROOT)}, SHA-256 ok')


if __name__ == '__main__':
    for n in (sys.argv[1:] or list(FILES)):
        fetch(n)
