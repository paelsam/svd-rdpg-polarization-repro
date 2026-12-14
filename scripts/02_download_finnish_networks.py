"""Download the Finnish Twitter networks (Zenodo record 10.5281/zenodo.8434372).

The record (Salloum, Chen and Kivelä, 2021; licence CC BY 4.0) holds 183
``*.edgelist`` files (columns retweeter, retweeted, weight) and
``network_info.csv``. Every file is saved under data/TwitterNetworks/ and its
MD5 checksum is verified against the record; files already present with the
right checksum are not downloaded again. Standard library only.

Usage:
    uv run scripts/02_download_finnish_networks.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD_ID = 8434372
RECORD_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
HEADERS = {"User-Agent": "svd-rdpg-polarization-repro (urllib)"}


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as resp:
        return json.load(resp)


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=300) as resp, tmp.open("wb") as out:
        for chunk in iter(lambda: resp.read(1 << 20), b""):
            out.write(chunk)
    tmp.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "TwitterNetworks")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)

    record = fetch_json(RECORD_URL)
    files = record["files"]
    licence = record.get("metadata", {}).get("license", {}).get("id", "see Zenodo")
    print(f"Zenodo record {record['doi']}: {record['metadata']['title']} ({len(files)} files, licence {licence})")

    n_downloaded = n_skipped = 0
    for entry in files:
        name, url = entry["key"], entry["links"]["self"]
        expected = entry["checksum"].split(":", 1)[1]
        dest = args.data_dir / name
        if dest.exists() and md5sum(dest) == expected:
            n_skipped += 1
            continue
        print(f"downloading {name} ({entry['size']} bytes)")
        download(url, dest)
        got = md5sum(dest)
        if got != expected:
            dest.unlink()
            raise RuntimeError(f"checksum mismatch for {name}: expected {expected}, got {got}")
        n_downloaded += 1
    print(f"{n_downloaded} downloaded, {n_skipped} already present -> {args.data_dir}")


if __name__ == "__main__":
    main()
