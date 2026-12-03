#!/usr/bin/env python3
"""Verify the public metadata of the 2026 Riemann Hypothesis formal proof.

This script checks hashes, not proofs. It never downloads the 61.57 GB solution
export by default. Use it to confirm that the announcement, the archive, and the
official challenge export are the files the verification records describe.

Usage:
    python verify_challenge.py --check-announcement
    python verify_challenge.py --check-challenge
    python verify_challenge.py --check-archive
    python verify_challenge.py --check-statement
    python verify_challenge.py --compare-official
    python verify_challenge.py --all-small

The challenge export is zstd-compressed. Decompression needs either the
`zstandard` Python package (`pip install zstandard`) or the `zstd` CLI.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ANNOUNCEMENT_URL = "https://alpo.ge/remark.pdf"
ANNOUNCEMENT_SHA256 = "3fc97784b71ddd44ff8aa0a177e99622a1c61b13cfa843a0989ee4a7a0cfeb8d"

ARCHIVE_PARTS = 14
ARCHIVE_URL = "https://alpo.ge/lean.tar.gz.part{:02d}"
ARCHIVE_SHA256 = "9631b4f020199e580ba86178cb56c6e9b09f690c2369a80dc4334aa93f49c7fc"
ARCHIVE_SIZE = 239_275_554

CHALLENGE_URL = "https://math.mit.edu/~drew/grh/challenge.ndjson.zst"
CHALLENGE_SHA256 = "bd484ac9886a96f26b1d9a7a59ebd45b7a70d102c015d4f31f9302bbdd6ab2b9"
# The MIT page says the export "unpacks to 350,862,970 bytes", but the bytes whose
# SHA-256 is the published value are 350,862,311 bytes long (checked 2026-11-24 with
# zstd --long=27 equivalent, across all frames). The hash is authoritative; the page's
# size is 659 bytes off.
CHALLENGE_SIZE = 350_862_311

SOLUTION_SHA256 = "5ea74b912147c5c93cc2b6d70cc727cf908df2f62ac6a20480a3fa02f6be244e"
SOLUTION_SIZE = 61_570_595_788

OFFICIAL_CHALLENGE_URL = (
    "https://raw.githubusercontent.com/leanprover-community/riemann-hypothesis/main/src/Challenge.lean"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, *, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "riemann-2026-check/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        total = response.headers.get("Content-Length")
        total = int(total) if total and total.isdigit() else None
        seen = 0
        with dest.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                seen += len(chunk)
                if seen % (10 * 1024 * 1024) < 1024 * 1024:
                    if total:
                        print(f"  {seen / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="\r")
                    else:
                        print(f"  {seen / 1e6:,.0f} MB", end="\r")
    print()
    return dest


def report(label: str, path: Path, expected_sha: str, expected_size: int | None = None) -> bool:
    actual_size = path.stat().st_size
    actual_sha = sha256_file(path)
    size_ok = expected_size is None or actual_size == expected_size
    sha_ok = actual_sha == expected_sha
    print(f"{label}:")
    print(f"  path:     {path}")
    print(f"  size:     {actual_size:,} bytes" + ("" if size_ok else f"  (expected {expected_size:,})"))
    print(f"  sha256:   {actual_sha}")
    print(f"  expected: {expected_sha}")
    print(f"  verdict:  {'OK' if size_ok and sha_ok else 'MISMATCH'}")
    return size_ok and sha_ok


def check_announcement(dest: Path) -> bool:
    path = download(ANNOUNCEMENT_URL, dest / "remark.pdf")
    return report("announcement", path, ANNOUNCEMENT_SHA256)


def check_archive(dest: Path) -> bool:
    parts = []
    for i in range(1, ARCHIVE_PARTS + 1):
        parts.append(download(ARCHIVE_URL.format(i), dest / f"lean.tar.gz.part{i:02d}"))
    joined = dest / "lean.tar.gz"
    with joined.open("wb") as out:
        for part in parts:
            with part.open("rb") as fh:
                shutil.copyfileobj(fh, out)
    return report("joined archive", joined, ARCHIVE_SHA256, ARCHIVE_SIZE)


def _decompress_zstd(src: Path, dst: Path) -> bool:
    try:
        import zstandard  # type: ignore

        with src.open("rb") as fh_in, dst.open("wb") as fh_out:
            dctx = zstandard.ZstdDecompressor()
            dctx.copy_stream(fh_in, fh_out, read_size=1024 * 1024)
        return True
    except ImportError:
        pass

    zstd = shutil.which("zstd")
    if zstd:
        import subprocess

        subprocess.run([zstd, "-d", "-f", str(src), "-o", str(dst)], check=True)
        return True

    print("  cannot decompress: install `zstandard` (pip install zstandard) or the `zstd` CLI")
    return False


def check_challenge(dest: Path) -> bool:
    path = download(CHALLENGE_URL, dest / "challenge.ndjson.zst")
    print(f"compressed size: {path.stat().st_size:,} bytes")
    unpacked = dest / "challenge.ndjson"
    if not _decompress_zstd(path, unpacked):
        return False
    return report("challenge export", unpacked, CHALLENGE_SHA256, CHALLENGE_SIZE)


def check_statement() -> bool:
    here = Path(__file__).resolve().parent
    challenge = here / "Challenge.lean"
    if not challenge.exists():
        print(f"missing {challenge}")
        return False
    print(f"statement file: {challenge}")
    print(f"  sha256: {sha256_file(challenge)}")
    print("  note: this hash identifies our copy, not the official challenge; compare the text with")
    print("        https://github.com/leanprover-community/riemann-hypothesis/blob/main/src/Challenge.lean")
    return True


def _strip_lean_comments(text: str) -> str:
    """Remove nested block comments and line comments from Lean source."""
    out: list[str] = []
    i = 0
    depth = 0
    n = len(text)
    while i < n:
        if depth == 0 and text.startswith("/-", i):
            depth = 1
            i += 2
            continue
        if depth > 0:
            if text.startswith("/-", i):
                depth += 1
                i += 2
                continue
            if text.startswith("-/", i):
                depth -= 1
                i += 2
                continue
            i += 1
            continue
        if text.startswith("--", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _normalize_lean(text: str) -> str:
    lines = (line.strip() for line in _strip_lean_comments(text).splitlines())
    return "\n".join(line for line in lines if line)


def compare_official(dest: Path) -> bool:
    """Compare our copy of the five statements with the official challenge file."""
    import difflib

    path = download(OFFICIAL_CHALLENGE_URL, dest / "Challenge.official.lean")
    local = Path(__file__).resolve().parent / "Challenge.lean"
    ours = _normalize_lean(local.read_text(encoding="utf-8"))
    theirs = _normalize_lean(path.read_text(encoding="utf-8"))

    print("statement comparison (comments and blank lines ignored):")
    print(f"  local:    {local}")
    print(f"  official: {path}")
    if ours == theirs:
        print("  verdict:  IDENTICAL — our file reproduces the official declarations")
        return True

    print("  verdict:  DIFFERS")
    diff = difflib.unified_diff(
        theirs.splitlines(), ours.splitlines(), fromfile="official", tofile="local", lineterm=""
    )
    for line in diff:
        print(f"  {line}")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-announcement", action="store_true", help="download and hash the 4-page announcement PDF")
    parser.add_argument("--check-challenge", action="store_true", help="download, decompress, and hash the 47 MB challenge export")
    parser.add_argument("--check-archive", action="store_true", help="download the 14 archive parts (239 MB) and verify the joined hash")
    parser.add_argument("--check-statement", action="store_true", help="print the hash of the local Challenge.lean")
    parser.add_argument("--compare-official", action="store_true", help="download the official Challenge.lean and compare declarations")
    parser.add_argument("--all-small", action="store_true", help="announcement + statement + official comparison (no large downloads)")
    parser.add_argument("--dest", type=Path, default=None, help="download directory (default: a temporary directory)")
    args = parser.parse_args()

    if not any(vars(args)[k] for k in ("check_announcement", "check_challenge", "check_archive", "check_statement", "compare_official", "all_small")):
        parser.print_help()
        return 2

    dest = args.dest or Path(tempfile.mkdtemp(prefix="riemann2026_"))
    dest.mkdir(parents=True, exist_ok=True)
    print(f"download directory: {dest}\n")

    results = []
    if args.all_small:
        results.append(check_announcement(dest))
        results.append(check_statement())
        results.append(compare_official(dest))
    else:
        if args.check_announcement:
            results.append(check_announcement(dest))
        if args.check_challenge:
            results.append(check_challenge(dest))
        if args.check_archive:
            results.append(check_archive(dest))
        if args.check_statement:
            results.append(check_statement())
        if args.compare_official:
            results.append(compare_official(dest))

    print("\n" + ("all requested checks passed" if all(results) else "one or more checks failed"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
