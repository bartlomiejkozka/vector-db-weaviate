"""Download step: fetch dataset CSV files (train.csv, test.csv, ground_truth.csv) into /data/<dataset>/."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import requests

from wvbench import dataset as ds
from wvbench.settings import ConfigError

CHUNK = 8 * 1024 * 1024
DATASET_FILES = ["train.csv", "test.csv", "ground_truth.csv", "manifest.json"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def _download_file(url: str, dest: Path, expected_size: int | None = None, optional: bool = False) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        if expected_size is None or dest.stat().st_size == expected_size:
            print(f"  {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB), skipping download")
            return True

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {dest.name} from {url}")
    try:
        with requests.get(url, stream=True, timeout=60) as resp:
            if resp.status_code == 404 and optional:
                print(f"  {dest.name} not found on server (optional, skipping)")
                return False
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0)) or expected_size or 0
            done = 0
            with open(tmp, "wb") as f:
                for block in resp.iter_content(CHUNK):
                    f.write(block)
                    done += len(block)
                    if total:
                        print(f"\r    {done / 1e6:.1f} / {total / 1e6:.1f} MB ({done / total:.0%})",
                              end="", file=sys.stderr, flush=True)
            print(file=sys.stderr)
        tmp.rename(dest)
        return True
    except Exception:
        if tmp.exists():
            tmp.unlink()
        if optional:
            return False
        raise


def download(name: str) -> Path:
    reg = ds.registry()
    entry = reg.get("datasets", {}).get(name)
    if entry is None:
        raise ConfigError(f"unknown dataset {name!r}; known: {', '.join(reg.get('datasets', {}))}")

    base_url = reg.get("base_url", "https://huggingface.co/datasets/zuzaj/ADB/resolve/main")
    dir_path = ds.dataset_path(name)
    dir_path.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {name} -> {dir_path}")

    # 1. train.csv
    train_dest = dir_path / "train.csv"
    train_url = f"{base_url}/{name}/train.csv"
    _download_file(train_url, train_dest, expected_size=entry.get("bytes"))

    # 2. test.csv
    test_dest = dir_path / "test.csv"
    test_url = f"{base_url}/{name}/test.csv"
    _download_file(test_url, test_dest, expected_size=entry.get("test_bytes"))

    # 3. ground_truth.csv
    gt_dest = dir_path / "ground_truth.csv"
    gt_url = f"{base_url}/{name}/ground_truth.csv"
    _download_file(gt_url, gt_dest, expected_size=entry.get("gt_bytes"))

    # 4. manifest.json (optional)
    manifest_dest = dir_path / "manifest.json"
    manifest_url = f"{base_url}/{name}/manifest.json"
    _download_file(manifest_url, manifest_dest, optional=True)

    # Verification of train.csv
    train_size = train_dest.stat().st_size
    train_digest = sha256(train_dest)
    print(f"train.csv: size={train_size:,} bytes ({train_size / 1e9:.2f} GB)")
    print(f"train.csv sha256: {train_digest}")

    if entry.get("bytes") and train_size != entry["bytes"]:
        raise ConfigError(f"size mismatch for train.csv: expected {entry['bytes']}, got {train_size}")
    if entry.get("sha256") and train_digest != entry["sha256"]:
        raise ConfigError(f"checksum mismatch for train.csv: expected {entry['sha256']}")
    if entry.get("sha256"):
        print("checksum matches config/datasets.toml")

    return dir_path
