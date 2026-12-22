"""Fetch REID2019 through the British Library's public byte-range endpoint."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import urllib.request
import zipfile

URL = 'https://bl.iro.bl.uk/bitstreams/eaa28f8f-b0a7-4d3c-af44-7b667436e036/download'
ROOT = Path('data/raw')
TARGET = ROOT / 'reid2019.zip'


def download(start, end, total):
    path = ROOT / f'reid-range-{start}'
    if path.is_file() and path.stat().st_size == end-start+1:
        return path
    request = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{end}'})
    incomplete = path.with_suffix('.part')
    with urllib.request.urlopen(request, timeout=60) as response, incomplete.open('wb') as out:
        if response.headers.get('Content-Range') != f'bytes {start}-{end}/{total}':
            raise ValueError('Unexpected archive response')
        shutil.copyfileobj(response, out, 1024**2)
    if incomplete.stat().st_size != end-start+1:
        raise ValueError(f'Incomplete range {start}-{end}')
    incomplete.replace(path)
    return path


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    if TARGET.is_file():
        return
    request = urllib.request.Request(URL, headers={'Range': 'bytes=0-0'})
    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers['Content-Range'].split('/')[-1])
    step = 48 * 1024**2
    ranges = [(n, min(n+step, total)-1, total) for n in range(0, total, step)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        parts = list(pool.map(lambda r: download(*r), ranges))
    output = TARGET.with_suffix('.assembly')
    with output.open('wb') as out:
        for part in parts:
            with part.open('rb') as stream:
                shutil.copyfileobj(stream, out, 1024**2)
    with zipfile.ZipFile(output) as archive:
        invalid = archive.testzip()
        if invalid:
            raise ValueError(f'Failed member CRC check for {invalid}')
    os.replace(output, TARGET)
    for part in parts:
        part.unlink()


if __name__ == '__main__':
    main()
