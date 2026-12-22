"""Inventory public historical XML and optionally fetch a seeded subset of paired TIFFs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import tempfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile


SOURCES = {
    "reid": "https://bl.iro.bl.uk/bitstreams/eaa28f8f-b0a7-4d3c-af44-7b667436e036/download",
    "transkribus": "https://bl.iro.bl.uk/bitstreams/eb746468-28bc-43e4-8088-78a1bb0c61f5/download",
}


def range_bytes(url, spec):
    request = urllib.request.Request(url, headers={"Range": f"bytes={spec}"})
    for delay in (0, 1, 3):
        if delay:
            time.sleep(delay)
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status != 206:
                    raise ValueError("The repository did not return a byte range")
                return response.read(), response.headers["Content-Range"]
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or delay == 3:
                raise
        except (TimeoutError, urllib.error.URLError):
            if delay == 3:
                raise


def inventory(dataset, limit):
    url = SOURCES[dataset]
    tail, descriptor = range_bytes(url, "-131072")
    total = int(descriptor.split("/")[-1])
    root = Path("data/raw")
    root.mkdir(parents=True, exist_ok=True)
    member_dir = root / f"{dataset}-members"
    member_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryFile("w+b") as sparse:
        sparse.seek(total-len(tail))
        sparse.write(tail)
        sparse.flush()
        with zipfile.ZipFile(sparse) as indexed:
            infos = sorted(indexed.infolist(), key=lambda i: i.header_offset)
            ends = {i.filename: next_info.header_offset-1 for i, next_info in zip(infos, infos[1:])}
            ends[infos[-1].filename] = indexed.start_dir-1
            image = {Path(i.filename).stem.casefold(): i for i in infos if i.filename.lower().endswith((".tif", ".tiff"))}
            xml = {Path(i.filename).stem.casefold(): i for i in infos if i.filename.lower().endswith(".xml")}
    if len(image.keys() & xml.keys()) != (81 if dataset == "reid" else 74):
        raise ValueError("Unexpected historical archive inventory")

    def read_member(info):
        cache = member_dir / (hashlib.sha256(info.filename.encode()).hexdigest()+Path(info.filename).suffix)
        if cache.is_file():
            import zlib
            buf = cache.read_bytes()
            if zlib.crc32(buf) == info.CRC:
                return buf
        start, end = info.header_offset, ends[info.filename]
        block, content = range_bytes(url, f"{start}-{end}")
        if content != f"bytes {start}-{end}/{total}" or len(block) != end-start+1:
            raise ValueError("Incorrect archive member range")
        with tempfile.TemporaryFile("w+b") as sparse:
            sparse.seek(start)
            sparse.write(block)
            sparse.seek(total-len(tail))
            sparse.write(tail)
            sparse.flush()
            with zipfile.ZipFile(sparse) as archive:
                buf = archive.read(info.filename)
        staged = cache.with_suffix(".part")
        staged.write_bytes(buf)
        staged.replace(cache)
        return buf

    def inspect(name):
        buf = read_member(xml[name])
        root = ET.fromstring(buf)
        lines = root.findall(".//{*}TextLine")
        return name, len(lines), hashlib.sha256(buf).hexdigest(), f"{xml[name].CRC:08x}"

    with ThreadPoolExecutor(max_workers=6) as pool:
        entries = list(pool.map(inspect, sorted(image.keys() & xml.keys())))
        eligible = [name for name, lines, *_ in entries if lines]
        chosen = sorted(random.Random(207710).sample(eligible, min(limit, len(eligible))))
        report = dict(dataset=dataset, source=url, archive_size=total, paired_pages=len(entries),
                      eligible_pages=len(eligible), selected_pages=chosen,
                      annotations=[dict(page=name, text_lines=lines, sha256=sha, crc32=crc)
                                   for name, lines, sha, crc in entries])
        output = root / f"{dataset}-subset.zip"
        if chosen:
            with zipfile.ZipFile(output.with_suffix(".part"), "w") as archive:
                for name, buf in zip(chosen, pool.map(lambda name: read_member(image[name]), chosen)):
                    archive.writestr(Path(image[name].filename).name, buf)
                    annotation_name = Path(xml[name].filename).name
                    archive.writestr(annotation_name, read_member(xml[name]))
            output.with_suffix(".part").replace(output)
            report["image_members"] = [{"page": name, "crc32": f"{image[name].CRC:08x}"} for name in chosen]
        dest = Path("data") / f"{dataset}-inventory.json"
        dest.write_text(json.dumps(report, indent=2)+"\n")
    print(f"{dataset}: {len(entries)} pairs, {len(eligible)} with TextLine, {len(chosen)} TIFFs fetched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("--pages", type=int, default=24)
    args = parser.parse_args()
    inventory(args.dataset, args.pages)
