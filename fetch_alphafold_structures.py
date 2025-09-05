#!/usr/bin/env python3
"""
Download AlphaFold PDB models listed in a manifest (download_summary.json).

Usage:
  python scripts/fetch_alphafold_structures.py \
    --manifest alphafold_structures/download_summary.json \
    --out alphafold_structures

Notes:
- Only downloads missing files (skips existing).
- Default base URL matches AlphaFold DB v4 file layout.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError


DEFAULT_BASE = os.environ.get(
    "ALPHAFOLD_BASE_URL", "https://alphafold.ebi.ac.uk/files"
)


def build_url(uniprot_id: str, base: str = DEFAULT_BASE) -> str:
    return f"{base}/AF-{uniprot_id}-F1-model_v4.pdb"


def download(url: str, dest: Path, retries: int = 3, backoff: float = 1.5) -> None:
    for attempt in range(retries):
        try:
            req = Request(url, headers={"User-Agent": "crosstalk-analysis-fetch/1.0"})
            with urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                f.write(r.read())
            return
        except (URLError, HTTPError) as e:
            if attempt == retries - 1:
                raise
            time.sleep(backoff ** attempt)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, help="Path to download_summary.json")
    p.add_argument("--out", required=True, help="Output directory for PDB files")
    p.add_argument(
        "--ids",
        nargs="*",
        help="Optional explicit list of UniProt IDs (overrides manifest)",
    )
    p.add_argument("--base", default=DEFAULT_BASE, help="Base URL for downloads")
    args = p.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.ids:
        ids = args.ids
    else:
        with open(args.manifest, "r") as f:
            m = json.load(f)
        # Prefer the manifest's successful list when available
        ids = m.get("successful_ids") or m.get("ids") or []
        if not ids:
            print("No IDs found in manifest.", file=sys.stderr)
            return 1

    downloaded = 0
    skipped = 0
    errors = 0

    for uid in ids:
        fname = f"AF-{uid}-F1-model_v4.pdb"
        dest = out_dir / fname
        if dest.exists():
            skipped += 1
            continue
        url = build_url(uid, args.base)
        try:
            download(url, dest)
            downloaded += 1
        except Exception as e:
            errors += 1
            print(f"Failed {uid}: {e}", file=sys.stderr)

    print(
        f"Done. downloaded={downloaded} skipped={skipped} errors={errors} -> {out_dir}")
    return 0 if errors == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

