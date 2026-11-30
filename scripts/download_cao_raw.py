"""
TODO P7-5: download the raw (not artefact-cleaned) release of Cao et al. 2019, figshare 6427334 (CC BY 4.0, 62 .set files,
19.6 GB) to data/external/cao2019_raw/. Resumable; every file is checked against the MD5 that figshare reports.

  python scripts/download_cao_raw.py
Progress: runs/cao_raw_download.status
"""
import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data' / 'external' / 'cao2019_raw'
API = 'https://api.figshare.com/v2/articles/6427334/files?page_size=100'
UA = {'User-Agent': 'python-urllib (research download script)'}


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    st = ROOT / 'runs' / 'cao_raw_download.status'
    files = json.loads(urllib.request.urlopen(urllib.request.Request(API, headers=UA)).read())
    files = [f for f in files if f['name'].endswith('.set')]
    for i, f in enumerate(files):
        out = DEST / f['name']
        for attempt in range(5):
            if out.exists() and out.stat().st_size == f['size'] and md5(out) == f['computed_md5']:
                break
            tmp = out.with_suffix('.part')
            try:
                with urllib.request.urlopen(urllib.request.Request(f['download_url'], headers=UA), timeout=120) as r, \
                        open(tmp, 'wb') as g:
                    while True:
                        b = r.read(1 << 22)
                        if not b:
                            break
                        g.write(b)
                tmp.replace(out)
            except Exception as ex:                                # retry with a pause
                st.write_text(f'{time.strftime("%H:%M")} {f["name"]}: attempt {attempt + 1} failed: {ex}\n')
                time.sleep(30)
        ok = out.exists() and md5(out) == f['computed_md5']
        st.write_text(f'{time.strftime("%Y-%m-%d %H:%M")} {i + 1}/{len(files)} {f["name"]} {"ok" if ok else "FAILED"}\n')
    bad = [f['name'] for f in files if not ((DEST / f['name']).exists() and md5(DEST / f['name']) == f['computed_md5'])]
    st.write_text(f'{time.strftime("%Y-%m-%d %H:%M")} DONE: {len(files) - len(bad)}/{len(files)} ok; failed: {bad}\n')


if __name__ == '__main__':
    main()
