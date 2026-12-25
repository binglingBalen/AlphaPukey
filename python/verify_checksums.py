"""
Verify SHA-256 checksums of released AlphaPukey model weights (`weights/SHA256SUMS.txt`).
Usage:
    python python/verify_checksums.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    manifest = root / "weights" / "SHA256SUMS.txt"
    if not manifest.exists():
        print(f"Manifest not found: {manifest}")
        return 1
    checked = 0
    failed = 0
    for raw in manifest.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        expected, rel = parts[0].lower(), parts[1]
        target = root / "weights" / rel
        if not target.exists():
            print(f"[MISSING] {rel} (download from GitHub Releases into weights/)")
            failed += 1
            continue
        actual = sha256_file(target)
        checked += 1
        if actual == expected:
            print(f"[OK]      {rel}  {actual[:16]}...")
        else:
            print(f"[MISMATCH] {rel}\n  expected: {expected}\n  actual:   {actual}")
            failed += 1
    if checked == 0 and failed == 0:
        print("No weight entries listed in weights/SHA256SUMS.txt yet.")
        return 0
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
