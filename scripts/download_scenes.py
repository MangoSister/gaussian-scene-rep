"""Download the GSR example scenes and unpack them into data/scene/.

The configs in configs/ refer to scene files relative to data/, the default asset root of gsr.exe, so they work
as they are once the scenes are installed.

Usage:
    python scripts/download_scenes.py --list
    python scripts/download_scenes.py sir_frog color_tree
    python scripts/download_scenes.py all
    python scripts/download_scenes.py all --from-dir path/to/zips   (install zips you already have)

Needs only the Python standard library.
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
INDEX = SCRIPT_DIR / "scenes.json"
DEFAULT_DEST = SCRIPT_DIR.parent / "data"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dst: Path, size: int) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:
        done = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            print(f"\r  {done / 2**20:7.1f} / {size / 2**20:.1f} MiB", end="", flush=True)
    print()
    tmp.replace(dst)


def extract(zip_path: Path, name: str, dest: Path) -> None:
    prefix = f"scene/{name}/"
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            # Only accept plain relative paths under scene/<name>/.
            if not member.startswith(prefix) or ".." in Path(member).parts or Path(member).is_absolute():
                sys.exit(f"{zip_path.name}: unexpected entry {member!r}; not extracting")
        zf.extractall(dest)


def main():
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    scenes = index["scenes"]

    ap = argparse.ArgumentParser(description="Download the GSR example scenes into data/scene/.")
    ap.add_argument("names", nargs="*", help=f"Scenes to install, or 'all'. Available: {', '.join(scenes)}.")
    ap.add_argument("--list", action="store_true", help="List the scenes and their download sizes.")
    ap.add_argument("--from-dir", type=Path, help="Take the zips from this folder instead of downloading them.")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Asset root to install into (default: data/).")
    ap.add_argument("--force", action="store_true", help="Reinstall scenes that are already installed.")
    ap.add_argument("--keep-zips", action="store_true", help="Keep downloaded zips in <dest>/downloads/.")
    args = ap.parse_args()

    if args.list or not args.names:
        for name, s in scenes.items():
            print(f"{name:14s} {s['size'] / 2**20:7.1f} MiB  {s['description']}")
        if not args.names:
            print("\nPass scene names, or 'all', to install them.")
        return

    names = list(scenes) if args.names == ["all"] else args.names
    unknown = [n for n in names if n not in scenes]
    if unknown:
        sys.exit(f"unknown scene(s): {', '.join(unknown)}; available: {', '.join(scenes)}")

    dest = args.dest.resolve()
    downloads = dest / "downloads"
    for name in names:
        s = scenes[name]
        marker = dest / "scene" / name / ".installed"
        if marker.exists() and marker.read_text().strip() == s["sha256"] and not args.force:
            print(f"{name}: already installed")
            continue

        if args.from_dir:
            zip_path = args.from_dir / s["file"]
            if not zip_path.is_file():
                sys.exit(f"{name}: {zip_path} not found")
        else:
            downloads.mkdir(parents=True, exist_ok=True)
            zip_path = downloads / s["file"]
            if not (zip_path.is_file() and zip_path.stat().st_size == s["size"]):
                url = index["base_url"] + s["file"]
                print(f"{name}: downloading {url}")
                download(url, zip_path, s["size"])

        print(f"{name}: checking SHA-256")
        if sha256_of(zip_path) != s["sha256"]:
            sys.exit(f"{name}: {zip_path} does not match the expected SHA-256; delete it and try again")
        print(f"{name}: unpacking into {dest / 'scene' / name}")
        if marker.parent.exists():
            shutil.rmtree(marker.parent)
        extract(zip_path, name, dest)
        marker.write_text(s["sha256"] + "\n")
        if not args.from_dir and not args.keep_zips:
            zip_path.unlink()

    print("\nDone. The configs in configs/<scene>/ use these files, for example:")
    print(f"  gsr.exe -c configs/{names[0]}/render_cpu.toml")
    if dest != DEFAULT_DEST.resolve():
        print(f"Add  -r {dest}  since the scenes are not in the default data/ folder.")


if __name__ == "__main__":
    main()
