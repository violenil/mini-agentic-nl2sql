"""Download the BIRD Mini-Dev SQLite databases (~800 MB zip) into data/raw/.

    python -m nl2sql.download
"""
from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from . import config
from .data import find_db_root


def is_sqlite_member(name: str) -> bool:
    """Keep the SQLite databases and question files; skip the MySQL/PostgreSQL dumps and macOS junk."""
    parts = name.split("/")
    return "__MACOSX" not in parts and not any(p in ("MINIDEV_mysql", "MINIDEV_postgresql") for p in parts)


def download(dest: Path = config.RAW_DIR, url: str = config.DB_ZIP_URL, keep_zip: bool = False) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        return find_db_root(dest)
    except FileNotFoundError:
        pass
    zpath = dest / "minidev.zip"
    if not zpath.exists():
        print(f"Downloading {url} -> {zpath}")
        with urllib.request.urlopen(url) as r, open(zpath, "wb") as f:
            shutil.copyfileobj(r, f)
    print("Unzipping the SQLite part ...")
    with zipfile.ZipFile(zpath) as z:
        # The zip also holds MySQL and PostgreSQL dumps (~2 GB) that this project does not use.
        members = [m for m in z.namelist() if is_sqlite_member(m)]
        z.extractall(dest, members=members)
    if not keep_zip:
        zpath.unlink()
    root = find_db_root(dest)
    print(f"Databases at {root}")
    return root


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=config.RAW_DIR)
    ap.add_argument("--keep-zip", action="store_true")
    a = ap.parse_args()
    download(a.dest, keep_zip=a.keep_zip)
