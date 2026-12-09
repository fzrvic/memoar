#!/usr/bin/env python3
"""Download curated arXiv PDFs for Memoar's Research Paper Explorer."""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

PAPERS: list[tuple[str, str]] = [
    ("2005.11401_rag.pdf", "https://arxiv.org/pdf/2005.11401.pdf"),
    ("2212.10496_hyde.pdf", "https://arxiv.org/pdf/2212.10496.pdf"),
    ("2305.14283_rewrite_retrieve_read.pdf", "https://arxiv.org/pdf/2305.14283.pdf"),
    ("2310.11511_self_rag.pdf", "https://arxiv.org/pdf/2310.11511.pdf"),
]


def download_papers(output_dir: Path, *, force: bool = False) -> int:
    """Download arXiv PDFs into output_dir, skipping existing files unless force=True."""
    output_dir.mkdir(parents=True, exist_ok=True)
    failures = 0

    for filename, url in PAPERS:
        dest = output_dir / filename
        if dest.is_file() and dest.stat().st_size > 0 and not force:
            print(f"[skip] {dest} (already exists)")
            continue

        print(f"[download] {url} -> {dest}")
        req = urllib.request.Request(url, headers={"User-Agent": "memoar/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                raise ValueError(f"Unexpected non-PDF response from {url}")
            dest.write_bytes(data)
            print(f"[ok] {dest} ({len(data) / 1024:.1f} KiB)")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            print(f"[error] Failed to download {filename}: {exc}", file=sys.stderr)
            failures += 1

    return failures


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download curated arXiv PDFs for Memoar's Research Paper Explorer."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("papers"),
        help="Destination directory for downloaded PDFs (default: papers).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download PDFs even if they already exist.",
    )
    args = parser.parse_args(argv)
    failures = download_papers(args.output_dir, force=args.force)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
